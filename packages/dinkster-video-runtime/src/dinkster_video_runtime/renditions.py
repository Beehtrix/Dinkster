"""Bounded browser renditions on the edited video's presentation timeline."""

from __future__ import annotations

import io
import math
from collections.abc import Buffer, Callable, Mapping
from contextlib import closing
from contextvars import ContextVar
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO, cast

from dinkster_values import (
    MEDIA_DEFAULT_WINDOW_BYTES,
    MEDIA_MAX_BATCH,
    EditedImage,
    coerce_video,
    edit_video,
    effective_video_facts,
    open_media_window,
)
from dinkster_values.image_codec import render_image_png
from dinkster_values.media_work import check_media_work
from dinkster_values.registry import InvalidRenditionRequest, Rendition, RenditionUnavailable
from dinkster_values.video_edits import mapping

from ._temporal import has_temporal_edits, temporal_frame_timing
from .runtime import VideoFrameCursor, remux_streams, save_video_stream, select_video_pixels

FRAME_EDGE = 1024
PREVIEW_SECONDS = 120
PREVIEW_BYTES = 32 * 1024 * 1024
# An empty MP4 box distinguishes a completed stream from a truncated last fragment.
PREVIEW_END = b"\x00\x00\x00\x08free"
frame_inspector: ContextVar[
    Callable[[object, Mapping[str, str], bool], Rendition | None] | None
] = ContextVar("video_frame_inspector", default=None)
frame_png_reader: ContextVar[Callable[[BinaryIO], bytes] | None] = ContextVar(
    "video_frame_png_reader", default=None
)


class _PreviewOutput(io.BytesIO):
    limit_exceeded = False
    delivery_error: OSError | None = None

    def __init__(self, emit: Callable[[bytes], None] | None):
        super().__init__()
        self.emit = emit

    def seekable(self) -> bool:
        return self.emit is None

    def write(self, data: Buffer, /) -> int:
        check_media_work()
        reserved = len(PREVIEW_END) if self.emit is not None else 0
        if self.tell() + memoryview(data).nbytes + reserved > PREVIEW_BYTES:
            self.limit_exceeded = True
            raise RenditionUnavailable("video preview exceeds 32 MiB")
        size = super().write(data)
        if self.emit is not None:
            try:
                self.emit(bytes(data))
            except OSError as error:
                self.delivery_error = error
                raise
        return size


def render_preview(obj: object, *, emit: Callable[[bytes], None] | None = None) -> bytes:
    value = coerce_video(obj)
    facts = effective_video_facts(value)
    duration = cast(Fraction | None, facts["duration"])
    if (
        duration is None
        and "source" in value
        and mapping(value["probe"], "probe")["container"] == "mpegts"
    ):
        # A bounded read cannot infer the recording length from endpoint PTS.
        value = edit_video(value, {"trim": {"duration": PREVIEW_SECONDS}})
        duration = Fraction(PREVIEW_SECONDS)
    if duration is None and has_temporal_edits(value):
        duration = Fraction(0)
        with closing(temporal_frame_timing(value)) as frames:
            for index, (time, interval) in enumerate(frames):
                if index >= MEDIA_MAX_BATCH or interval is None:
                    raise RenditionUnavailable("video preview requires bounded frame timing")
                duration = time + interval
                if duration > PREVIEW_SECONDS:
                    break
    if duration is None or duration > PREVIEW_SECONDS:
        raise RenditionUnavailable("video preview requires a known duration of at most 120 seconds")
    width, height = cast(int, facts["width"]), cast(int, facts["height"])
    ratio = min(1, Fraction(FRAME_EDGE, max(width, height)))
    width, height = max(2, int(width * ratio) // 2 * 2), max(2, int(height * ratio) // 2 * 2)
    value = edit_video(value, {"scale": {"width": width, "height": height}})
    output = _PreviewOutput(emit)
    try:
        with output:
            _, mime = save_video_stream(
                value, output, container="mp4", codec="h264", crf=18, browser_preview=True
            )
            if mime != "video/mp4":
                raise RenditionUnavailable(
                    "video cannot be represented by the browser preview codec"
                )
            return output.getvalue()
    except Exception as error:
        # PyAV trailer cleanup can replace the exception raised by its write callback.
        if output.delivery_error is not None:
            raise output.delivery_error from error
        if output.limit_exceeded:
            raise RenditionUnavailable("video preview exceeds 32 MiB") from error
        if isinstance(error, (ImportError, OSError, ValueError)):
            raise RenditionUnavailable(f"video preview could not be encoded: {error}") from error
        raise


def index_preview(data: bytes, target: Path) -> None:
    """Give completed fragments a front sample table without re-encoding."""
    import av

    # The MP4 muxer reopens its output to relocate moov. Preserve negative
    # AAC priming timestamps and skip_samples; shifting to zero delays audio.
    with (
        av.open(io.BytesIO(data), "r", format="mp4") as source,
        av.open(str(target), "w", options={"movflags": "+faststart"}) as destination,
    ):
        remux_streams(source, destination)
    if target.stat().st_size > PREVIEW_BYTES:
        raise RenditionUnavailable("indexed preview exceeds 32 MiB")


def cached_frame_offset(
    frame: str, offset: int, read: Callable[[int], Rendition | None]
) -> Rendition | None:
    """Reuse a destination only when cached evidence proves its ordinal base exists."""
    if not offset or not frame.isdecimal():
        return None
    base = int(frame)
    known = read(base)
    if known is None or known.frame_index != base:
        return None
    return read(max(0, base + offset))


def normalize_frame(
    parameters: Mapping[str, str], _metadata: Mapping[str, object]
) -> Mapping[str, str]:
    selector = parameters.get("frame", "0")
    shift = parameters.get("offset", "0")
    try:
        offset = int(shift)
        if str(offset) != shift or not -(2**31) <= offset < 2**31:
            raise ValueError
    except (ValueError, OverflowError) as error:
        raise InvalidRenditionRequest("offset must be a signed 32-bit integer") from error
    try:
        if len(selector) > 64:
            raise ValueError
        if selector.endswith("s"):
            time = Fraction(selector[:-1])
            if not 0 <= time <= 2**53 - 1:
                raise ValueError
            return {"frame": f"{float(time)}s", "offset": str(offset)}
        index = int(selector)
        if str(index) != selector or not 0 <= index <= 2**53 - 1:
            raise ValueError
        return {"frame": str(index), "offset": str(offset)}
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise InvalidRenditionRequest(
            "frame must be a non-negative index or time in seconds"
        ) from error


def render_frame(
    obj: object, parameters: Mapping[str, str], *, cursor: VideoFrameCursor | None = None
) -> Rendition:
    return _picture(obj, parameters, source=False, cursor=cursor)


def render_source_frame(
    obj: object, parameters: Mapping[str, str], *, cursor: VideoFrameCursor | None = None
) -> Rendition:
    return _picture(obj, parameters, source=True, cursor=cursor)


def _picture(
    obj: object,
    parameters: Mapping[str, str],
    *,
    source: bool,
    cursor: VideoFrameCursor | None = None,
) -> Rendition:
    from PIL import Image

    check_media_work()
    inspector = frame_inspector.get()
    if cursor is None and inspector is not None:
        inspected = inspector(obj, parameters, source)
        if inspected is not None:
            return inspected
    selector = parameters["frame"]
    time = Fraction(selector[:-1]) if selector.endswith("s") else None
    target = int(selector) if time is None else None
    offset = int(parameters.get("offset", "0"))
    selected = None
    try:
        value = coerce_video(obj)
        if (
            "components" in value
            and not value["edits"]
            and isinstance(mapping(value["components"], "components")["images"], EditedImage)
        ):
            components = mapping(value["components"], "components")
            images = cast(EditedImage, components["images"])
            rate = cast(Fraction, components["fps"])
            batch = images.batch_size
            if batch is not None and batch > 0:
                if time is not None:
                    idx = min(batch - 1, max(0, math.floor(time * rate)))
                else:
                    assert target is not None
                    if target >= batch:
                        raise InvalidRenditionRequest("frame is outside the video's source frames")
                    idx = target
                idx = min(batch - 1, max(0, idx + offset))
                window_bytes = max(MEDIA_DEFAULT_WINDOW_BYTES, images.max_stage_frame_bytes)
                with open_media_window(images, max_window_bytes=window_bytes) as reader:
                    frame_batch = reader.read(idx, 1, normalize=True)
                selected = (idx, Fraction(idx) / rate, frame_batch[0])
        else:
            selected = (
                cursor.select(target, time, offset)
                if cursor is not None
                else select_video_pixels(value, target, time, offset)
            )
    except InvalidRenditionRequest:
        raise
    except (ImportError, OSError, ValueError) as error:
        raise RenditionUnavailable(f"video frame could not be decoded: {error}") from error
    if selected is None:
        raise RenditionUnavailable("video has no frames")
    check_media_work()
    index, timestamp, pixels = selected
    data = render_image_png(pixels)
    if not source:
        with Image.open(io.BytesIO(data)) as image:
            image.thumbnail((FRAME_EDGE, FRAME_EDGE), Image.Resampling.LANCZOS)
            output = io.BytesIO()
            image.save(output, "PNG")
            data = output.getvalue()
    check_media_work()
    return Rendition(
        kind="source-frame" if source else "frame",
        mime="image/png",
        data=data,
        frame_index=index,
        frame_time=float(timestamp),
    )


def render_poster(obj: object) -> bytes:
    return render_frame(obj, {"frame": "0"}).data
