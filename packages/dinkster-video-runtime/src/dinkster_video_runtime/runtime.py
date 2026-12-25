"""One ordered edit plan for explicit materialization and bounded saving."""

from __future__ import annotations

import heapq
import io
import itertools
import logging
import math
import os
import tempfile
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import ExitStack, closing
from contextvars import ContextVar
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from dinkster_values import (
    MEBIBYTE,
    MEDIA_DEFAULT_WINDOW_BYTES,
    MEDIA_MAX_BATCH,
    VIDEO_DECODE_WORKING_SET_LIMIT_BYTES,
    AudioWindowReader,
    EditedImage,
    annotate_image,
    append_audio_edit,
    audio_from_source,
    coerce_video,
    copy_media_semantics,
    edited_image_from_video,
    effective_audio_facts,
    effective_video_facts,
    image_array_meta,
    media_semantics,
    open_media_window,
    open_video_source,
    video_source,
)
from dinkster_values.audio_codec import coerce_audio
from dinkster_values.image_limits import check_image_decode_budget
from dinkster_values.media_edits import (
    FFmpegFrameResize,
    apply_flip_array,
    apply_resize_array,
    apply_rotate_90_array,
    validate_flip,
    validate_rotate_90,
)
from dinkster_values.media_work import check_media_work
from dinkster_values.registry import InvalidRenditionRequest
from dinkster_values.storage import image_input
from dinkster_values.transport_stream import transport_frames
from dinkster_values.video_codec import VideoInlineSource
from dinkster_values.video_edits import (
    crop_rectangle,
    frame_window,
    mapping,
    scale_geometry,
    seconds,
    trim_window,
)
from dinkster_values.video_probe import color_space_label, open_video_container

from ._temporal import (
    _measure_clip_span,  # pyright: ignore[reportPrivateUsage]
    deferred_frame_converter,
    deferred_frame_pixels,
    has_temporal_edits,
    temporal_audio_count,
    temporal_audio_frames,
    temporal_encode_frames,
    temporal_extract_audio,
    temporal_timed_frames,
    temporal_video_facts,
    temporal_video_frames,
)
from .formats import encoded_diagnostics
from .save_progress import SaveProgress

if TYPE_CHECKING:
    import numpy as np

_COLORS = {"sRGB": (1, 13, 1, 1), "HDR": (9, 18, 9, 1), "HDR PQ": (9, 16, 9, 1)}
_COLOR_KEYS = ("primaries", "transfer", "matrix", "range")
_MATRIX_FOR_PRIMARIES = {values[0]: values[2] for values in _COLORS.values()}
_ENCODERS = {
    "h264": "libx264",
    "hevc": "libx265",
    "av1": "libsvtav1",
    "vp9": "libvpx-vp9",
    "vp8": "libvpx",
}
_CONTAINERS = {"mkv": "matroska"}


def assemble_video(
    images: object,
    *,
    fps: object = 24,
    audio: object = None,
    bit_depth: str = "auto",
    color_space: str | None = None,
    chroma_subsampling: str | None = None,
) -> dict[str, object]:
    """Retain component storage or recorded edits; declaring a VIDEO never invokes an encoder."""
    import numpy as np

    if isinstance(images, EditedImage):
        if images.batch_size is None or images.batch_size < 1 or images.channels not in (3, 4):
            raise ValueError("images must be a [B,H,W,3|4] array or EditedImage")
    else:
        if not isinstance(images, np.ndarray) or images.ndim != 4:
            raise ValueError("images must be a [B,H,W,3|4] array")
        images = cast(np.ndarray, images)
    rate = seconds(fps, "fps")
    if rate <= 0:
        raise ValueError("fps must be positive")
    if (color_space is not None and color_space not in _COLORS) or bit_depth not in (
        "auto",
        "8",
        "10",
    ):
        raise ValueError("invalid bit_depth or color_space")
    carried = mapping(image_array_meta(images)["color"], "image color")
    if color_space is None:
        matrix = carried.get("matrix", 2)
        if matrix in (0, 2):
            matrix = _MATRIX_FOR_PRIMARIES.get(cast(int, carried["primaries"]), 2)
        color = {
            "primaries": carried["primaries"],
            "transfer": carried["transfer"],
            "matrix": matrix,
            "range": 1,
        }
        color_space = color_space_label(cast(int, color["transfer"]))
    else:
        color = dict(zip(_COLOR_KEYS, _COLORS[color_space], strict=True))
    depth = (
        int(cast(int, carried.get("bit_depth", 10 if color_space in ("HDR", "HDR PQ") else 8)))
        if bit_depth == "auto"
        else int(bit_depth)
    )
    return coerce_video(
        {
            "components": {
                "images": images,
                "audio": audio,
                "fps": rate,
                "bit_depth": depth,
                "color_space": color_space,
                "color": color,
                **({"chroma_subsampling": chroma_subsampling} if chroma_subsampling else {}),
            },
            "edits": [],
        }
    )


def concatenate_video(
    videos: Sequence[object], *, codec: str = "auto", complete_audio: object = None
) -> dict[str, object]:
    """Join one to one hundred clips without changing encoded clip compatibility rules."""
    supplied = list(videos)
    if not 1 <= len(supplied) <= 100:
        raise ValueError("concatenate_video requires between 1 and 100 videos")

    def encoded(value: object) -> dict[str, object]:
        clip = coerce_video(value)
        if "components" not in clip:
            return clip
        output = io.BytesIO()
        save_video_stream(clip, output, container="mkv", codec="h264" if codec == "auto" else codec)
        from dinkster_values import video_from_source

        return video_from_source(output.getvalue())

    inherited: object = None

    def flatten(value: dict[str, object]) -> list[dict[str, object]]:
        nonlocal inherited
        root = dict(value)
        if "complete_audio" in root and cast(int, root["complete_audio_start"]) < len(
            cast(list[object], root["edits"])
        ):
            return [root]
        soundtrack = root.pop("complete_audio", None)
        root.pop("complete_audio_start", None)
        edits: list[object] = []
        for raw in cast("list[object]", root["edits"]):
            edit = dict(mapping(raw, "VIDEO edit"))
            if "concat" in edit:
                edit["concat"] = [
                    leaf
                    for child in cast("list[object]", edit["concat"])
                    for leaf in flatten(cast(dict[str, object], child))
                ]
            edits.append(edit)
        root["edits"] = edits
        if soundtrack is not None:
            inherited = soundtrack
        if len(edits) == 1 and "concat" in mapping(edits[0], "VIDEO edit"):
            root["edits"] = []
            return [
                root,
                *cast("list[dict[str, object]]", mapping(edits[0], "VIDEO edit")["concat"]),
            ]
        return [root]

    clips: list[dict[str, object]] = []
    for raw in supplied:
        clips.extend(flatten(encoded(raw)))
    root = dict(clips[0])
    root["edits"] = [
        *cast("list[object]", root["edits"]),
        *([{"concat": clips[1:]}] if len(clips) > 1 else []),
    ]
    soundtrack = coerce_audio(complete_audio) if complete_audio is not None else inherited
    if soundtrack is not None:
        root["complete_audio"] = soundtrack
        root["complete_audio_start"] = len(cast(list[object], root["edits"]))
    return coerce_video(root)


@dataclass(frozen=True)
class _Segment:
    value: Mapping[str, object]
    start: Fraction
    duration: Fraction | None
    spatial: tuple[Mapping[str, object], ...] = ()
    samples: tuple[Fraction, ...] | None = None
    sample_rate: Fraction | None = None
    audio_duration: Fraction | None = None


def _plan(value: Mapping[str, object], *, audio: bool = False) -> list[_Segment]:
    if "timeline" in value:
        from dinkster_values.timeline_video import timeline_plan

        value = {**timeline_plan(value), "timeline_value": value}
    probe = mapping(value["probe"], "probe")
    duration = probe["duration"]
    segments = [_Segment(value, Fraction(0), cast("Fraction | None", duration))]
    current: dict[str, object] = {**value, "edits": []}
    for raw in cast("list[object]", value["edits"]):
        edit = mapping(raw, "edit")
        if "concat" in edit:
            for child in cast("list[object]", edit["concat"]):
                segments.extend(_plan(mapping(child, "concat clip"), audio=audio))
        elif "trim" in edit:
            params = mapping(edit["trim"], "trim")
            length = cast("Fraction | None", effective_video_facts(current)["duration"])
            start, selected = trim_window(
                length,
                params.get("start_time", 0),
                params.get("duration", 0),
                edit.get("strict_duration", False),
            )
            requested = seconds(params.get("duration", 0), "duration")
            end = (
                start + selected
                if selected is not None
                else (start + requested if requested else None)
            )
            offset = Fraction(0)
            kept: list[_Segment] = []
            for segment in segments:
                if segment.duration is None and len(segments) != 1:
                    raise ValueError("concat materialization requires known clip durations")
                segment_end = offset + segment.duration if segment.duration is not None else None
                first = max(offset, start)
                last = (
                    min(segment_end, end)
                    if segment_end is not None and end is not None
                    else segment_end or end
                )
                if last is None or first < last:
                    samples = segment.samples
                    if samples is not None:
                        sample_rate = cast(Fraction, segment.sample_rate)
                        samples = samples[
                            math.ceil((first - offset) * sample_rate) : math.ceil(
                                (last - offset) * sample_rate
                            )
                            if last is not None
                            else None
                        ]
                    kept.append(
                        replace(
                            segment,
                            start=segment.start + first - offset,
                            duration=last - first if last is not None else None,
                            samples=samples,
                            audio_duration=max(
                                Fraction(0),
                                min(segment.audio_duration, last - offset) - (first - offset),
                            )
                            if segment.audio_duration is not None and last is not None
                            else segment.audio_duration,
                        )
                    )
                if segment_end is not None:
                    offset = segment_end
            segments = kept
        elif "frames" in edit:
            facts = effective_video_facts(current)
            rate = cast(Fraction, facts["fps"])
            indices, selected_rate, start, length = frame_window(
                cast(int, facts["frame_count"]), rate, mapping(edit["frames"], "frames")
            )
            presentation_duration = Fraction(len(indices)) / selected_rate
            if audio:
                indices, selected_rate, start, length = frame_window(
                    cast(int, facts["frame_count"]),
                    rate,
                    {**mapping(edit["frames"], "frames"), "pick": {"kind": "every-nth", "nth": 1}},
                )
            offset = Fraction(0)
            kept = []
            cursor = 0
            for segment in segments:
                duration = cast(Fraction, segment.duration)
                selected_samples: list[Fraction] = []
                while (
                    cursor < len(indices) and Fraction(indices[cursor]) / rate < offset + duration
                ):
                    time = Fraction(indices[cursor]) / rate - offset
                    if time >= 0:
                        selected_samples.append(
                            segment.samples[
                                min(
                                    len(segment.samples) - 1,
                                    math.floor(time * cast(Fraction, segment.sample_rate)),
                                )
                            ]
                            if segment.samples is not None
                            else segment.start + time
                        )
                    cursor += 1
                if selected_samples:
                    kept.append(
                        replace(
                            segment,
                            start=segment.start + max(Fraction(0), start - offset),
                            duration=Fraction(len(selected_samples)) / selected_rate,
                            samples=tuple(selected_samples),
                            sample_rate=selected_rate,
                            audio_duration=min(
                                Fraction(len(selected_samples)) / selected_rate,
                                start + length - max(start, offset),
                                max(
                                    Fraction(0),
                                    (
                                        segment.audio_duration
                                        if segment.audio_duration is not None
                                        else duration
                                    )
                                    - max(Fraction(0), start - offset),
                                ),
                            ),
                        )
                    )
                offset += duration
            if audio and kept:
                kept[-1] = replace(
                    kept[-1],
                    duration=cast(Fraction, kept[-1].duration)
                    + presentation_duration
                    - sum(cast(Fraction, segment.duration) for segment in kept),
                )
            segments = kept
        elif "flip" in edit:
            params = validate_flip(mapping(edit["flip"], "flip"))
            if params["horizontal"] or params["vertical"]:
                segments = [replace(s, spatial=(*s.spatial, edit)) for s in segments]
        elif "rotate_90" in edit:
            params = validate_rotate_90(mapping(edit["rotate_90"], "rotate_90"))
            if params["clockwise"] != 0:
                segments = [replace(s, spatial=(*s.spatial, edit)) for s in segments]
        elif "resize" in edit:
            segments = [replace(s, spatial=(*s.spatial, edit)) for s in segments]
        else:
            facts = effective_video_facts(current)
            width, height = cast(int, facts["width"]), cast(int, facts["height"])
            noop = (
                crop_rectangle(width, height, mapping(edit["crop"], "crop"))
                == (0, 0, width, height)
                if "crop" in edit
                else scale_geometry(width, height, mapping(edit["scale"], "scale"))
                == (width, height, 0, 0, width, height)
            )
            if not noop:
                segments = [replace(s, spatial=(*s.spatial, edit)) for s in segments]
        current["edits"] = [*cast("list[object]", current["edits"]), edit]
    return segments


def source_trim_window(obj: object) -> tuple[Fraction, Fraction | None]:
    """Resolve the temporal window relative to the value's original encoded source."""
    value = coerce_video(obj)
    if has_temporal_edits(value):
        raise ValueError("VIDEO edits cannot be represented as one original-source trim window")
    segments = _plan(value)
    if (
        "source" not in value
        or len(segments) != 1
        or segments[0].value is not value
        or segments[0].samples is not None
    ):
        raise ValueError("VIDEO edits cannot be represented as one original-source trim window")
    return segments[0].start, segments[0].duration


def _alpha_pixels(frame: Any) -> np.ndarray:
    """Alpha is full-range coverage; swscale's bit-shift rescaling is not normalized coverage."""
    import numpy as np

    component = next(c for c in frame.format.components if c.is_alpha)
    if frame.format.is_planar:
        plane = frame.planes[component.plane]
        dtype = (
            "<f4"
            if "f32" in frame.format.name
            else "<f2"
            if "f16" in frame.format.name
            else "u1"
            if component.bits <= 8
            else ">u2"
            if frame.format.name.endswith("be")
            else "<u2"
        )
        array = np.frombuffer(plane, dtype=dtype).reshape(plane.height, -1)[:, : frame.width]
        return array.astype(np.float32) / (1 if "f" in dtype else 2**component.bits - 1)
    array = cast(np.ndarray, frame.to_ndarray(format="rgba64le"))
    return array[..., 3].astype(np.float32) / 65535


def _pixels(frame: Any, depth: int, alpha: bool) -> np.ndarray:
    import numpy as np

    packed = "rgba64le" if alpha else "rgb48le"
    if depth > 8 and frame.format.name == packed:
        return cast(np.ndarray, frame.to_ndarray())
    if depth > 8 and frame.format.name in ("gbrp16le", "gbrp16be", "gbrap16le", "gbrap16be"):
        # Integer RGB loses low-order bits in FFmpeg's planar float conversion.
        return cast(np.ndarray, frame.to_ndarray(format=packed))
    byte_output = depth <= 8 and (frame.format.is_rgb or frame.color_range == 2)
    fmt = (
        ("rgba" if alpha else "rgb24") if byte_output else ("gbrapf32le" if alpha else "gbrpf32le")
    )
    converted = (
        frame
        if frame.format.name == fmt
        else frame.reformat(
            format=fmt,
            src_colorspace=frame.colorspace if frame.colorspace not in (0, 2) else 5,
            # RGB's identity matrix also forces PyAV 16 to configure equal-range conversions.
            dst_colorspace=0,
            src_color_range=2 if frame.format.is_rgb else frame.color_range or 1,
            dst_color_range=2,
        )
    )
    # PyAV planar float conversion omits row alignment padding in to_ndarray.
    pixels = converted.to_ndarray()
    if alpha:
        alpha_pixels = _alpha_pixels(frame)
        if byte_output:
            pixels[..., 3] = np.rint(alpha_pixels * 255).astype(np.uint8)
        else:
            pixels[..., 3] = alpha_pixels
    if byte_output:
        return pixels
    maximum = 255 if depth <= 8 else 65535
    return np.rint(np.clip(pixels, 0, 1) * maximum).astype(np.uint8 if depth <= 8 else np.uint16)


def _frame(array: np.ndarray, depth: int) -> Any:
    import av
    import numpy as np

    alpha = array.shape[-1] == 4
    if depth <= 8 and array.dtype == np.uint8:
        return av.VideoFrame.from_ndarray(
            np.ascontiguousarray(array), format="rgba" if alpha else "rgb24"
        )
    if depth > 8 and not alpha and array.dtype == np.uint16:
        return av.VideoFrame.from_ndarray(
            np.ascontiguousarray(array, dtype="<u2"), format="rgb48le"
        )
    array = cast(np.ndarray, image_input(array))
    # Keep the float scratch hot in cache and lend PyAV the packed buffer directly.
    pixels = np.empty(array.shape, dtype="u1" if depth <= 8 else "<u2")
    rows = max(1, 256 * 1024 // array[0].nbytes)
    scratch = np.empty_like(array[:rows])
    for start in range(0, len(array), rows):
        band = array[start : start + rows]
        work = scratch[: len(band)]
        np.clip(band, 0, 1, out=work)
        work *= 255 if depth <= 8 else 65535
        np.rint(work, out=pixels[start : start + rows], casting="unsafe")
    fmt = ("rgba" if alpha else "rgb24") if depth <= 8 else ("rgba64le" if alpha else "rgb48le")
    return av.VideoFrame.from_numpy_buffer(pixels, format=fmt)


def _encoder_frame(array: np.ndarray, depth: int) -> Any:
    """Convert annotated IMAGE pixels to the straight-alpha representation encoders require."""
    import numpy as np

    if media_semantics(array).get("alpha") == "premultiplied":
        array = cast(np.ndarray, image_input(array)).copy()
        alpha = array[..., -1:]
        array[..., :-1] = np.divide(
            array[..., :-1], alpha, out=np.zeros_like(array[..., :-1]), where=alpha != 0
        )
    return _frame(array, depth)


def _transform(
    array: np.ndarray, segment: _Segment, depth: int, *, scale_converter: Any = None
) -> np.ndarray:
    import numpy as np

    probe = mapping(segment.value["probe"], "probe")
    premultiplied = media_semantics(array).get("alpha") == "premultiplied"
    rotation = int(cast(float, probe["rotation"]))
    if rotation:
        array = np.rot90(array, rotation // 90)
    for edit in segment.spatial:
        height, width = array.shape[:2]
        if "crop" in edit:
            x, y, w, h = crop_rectangle(width, height, mapping(edit["crop"], "crop"))
            array = array[y : y + h, x : x + w]
        elif "flip" in edit:
            flip_params = validate_flip(mapping(edit["flip"], "flip"))
            array = apply_flip_array(
                array,
                horizontal=flip_params["horizontal"],
                vertical=flip_params["vertical"],
                batched=False,
            )
        elif "rotate_90" in edit:
            rot_params = validate_rotate_90(mapping(edit["rotate_90"], "rotate_90"))
            array = apply_rotate_90_array(array, rot_params["clockwise"], batched=False)
        elif "resize" in edit:
            array = apply_resize_array(
                array[None], mapping(edit["resize"], "resize"), premultiplied=premultiplied
            )[0]
        else:
            params = mapping(edit["scale"], "scale")
            w, h, x, y, out_w, out_h = scale_geometry(width, height, params)
            interpolation = {
                "nearest": "POINT",
                "bilinear": "BILINEAR",
                "area": "AREA",
                "bicubic": "BICUBIC",
                "lanczos": "LANCZOS",
            }[str(params.get("interpolation", "bilinear"))]
            frame = _frame(array, depth)
            resized = (
                scale_converter.reformat(frame, width=w, height=h, interpolation=interpolation)
                if scale_converter is not None
                else frame.reformat(width=w, height=h, interpolation=interpolation)
            )
            array = _pixels(resized, depth, array.shape[-1] == 4)
            if params.get("fit") == "crop":
                array = array[y : y + out_h, x : x + out_w]
            elif params.get("fit") == "pad":
                color = list(cast("list[float]", params.get("pad_color", [0, 0, 0, 1])))
                if len(color) == 3:
                    color.append(1)
                if premultiplied and array.shape[-1] == 4:
                    color[:3] = [sample * color[3] for sample in color[:3]]
                padded = np.empty((out_h, out_w, array.shape[-1]), dtype=array.dtype)
                if np.issubdtype(array.dtype, np.integer):
                    padded[:] = np.rint(
                        np.asarray(color[: array.shape[-1]]) * np.iinfo(array.dtype).max
                    )
                else:
                    padded[:] = color[: array.shape[-1]]
                padded[y : y + h, x : x + w] = array
                array = padded
    return np.ascontiguousarray(array)


inspection_video_threads: ContextVar[int | None] = ContextVar(
    "inspection_video_threads", default=None
)


def _video_thread_count() -> int:
    inspection_limit = inspection_video_threads.get()
    if inspection_limit is not None:
        return inspection_limit
    return min(max(2, os.cpu_count() or 4), 16)


def _try_crop_planar_frame(frame: Any, box: tuple[int, int, int, int]) -> Any | None:
    """Slice true-planar VideoFrame planes directly without YUV->float32 RGB round-trips."""
    import av
    import numpy as np

    x, y, w, h = box
    if (x, y, w, h) == (0, 0, frame.width, frame.height):
        return frame
    fmt = frame.format
    if (
        not fmt.is_planar
        or fmt.name.endswith("be")
        or len(fmt.components) != len(frame.planes)
        or any(
            comp.plane != idx or comp.bits not in (8, 10, 12, 16)
            for idx, comp in enumerate(fmt.components)
        )
    ):
        return None
    plane_specs: list[tuple[Any, int, int, Any]] = []
    for idx, src_plane in enumerate(frame.planes):
        if src_plane.width <= 0 or src_plane.height <= 0:
            return None
        if frame.width % src_plane.width != 0 or frame.height % src_plane.height != 0:
            return None
        sub_x = frame.width // src_plane.width
        sub_y = frame.height // src_plane.height
        if x % sub_x != 0 or y % sub_y != 0 or w % sub_x != 0 or h % sub_y != 0:
            return None
        dtype = np.uint8 if fmt.components[idx].bits <= 8 else np.dtype("<u2")
        plane_specs.append((src_plane, sub_x, sub_y, dtype))
    cropped = av.VideoFrame(w, h, fmt.name)
    cropped.colorspace = frame.colorspace
    cropped.color_range = frame.color_range
    cropped.pts = frame.pts
    cropped.time_base = frame.time_base
    for dst_plane, (src_plane, sub_x, sub_y, dtype) in zip(
        cropped.planes, plane_specs, strict=True
    ):
        itemsize = int(np.dtype(dtype).itemsize)
        src_2d = np.frombuffer(src_plane, dtype=dtype).reshape(
            src_plane.height, src_plane.line_size // itemsize
        )
        dst_2d = np.frombuffer(dst_plane, dtype=dtype).reshape(
            dst_plane.height, dst_plane.line_size // itemsize
        )
        cw = w // sub_x
        ch = h // sub_y
        cx = x // sub_x
        cy = y // sub_y
        dst_2d[:ch, :cw] = src_2d[cy : cy + ch, cx : cx + cw]
    return cropped


class _FrameTransform:
    def __init__(self, segment: _Segment, depth: int) -> None:
        self._segment = segment
        self._depth = depth
        probe = mapping(segment.value["probe"], "probe")
        self._alpha = bool(probe["alpha"])
        rotation = int(cast(float, probe["rotation"]))
        self._pure_crop_box: tuple[int, int, int, int] | None = None
        if rotation == 0 and segment.spatial and all("crop" in edit for edit in segment.spatial):
            cur_x, cur_y = 0, 0
            cur_w, cur_h = int(cast(int, probe["width"])), int(cast(int, probe["height"]))
            valid_crop = True
            for edit in segment.spatial:
                params = mapping(edit["crop"], "crop")
                cx = int(cast(int, params.get("x", 0))) // 2 * 2
                cy = int(cast(int, params.get("y", 0))) // 2 * 2
                cw = min(int(cast(int, params["width"])), cur_w - cx) // 2 * 2
                ch = min(int(cast(int, params["height"])), cur_h - cy) // 2 * 2
                if cw <= 0 or ch <= 0 or cx < 0 or cy < 0 or cx + cw > cur_w or cy + ch > cur_h:
                    valid_crop = False
                    break
                cur_x += cx
                cur_y += cy
                cur_w, cur_h = cw, ch
            if valid_crop:
                self._pure_crop_box = (cur_x, cur_y, cur_w, cur_h)
        self._resizers: list[FFmpegFrameResize] = []
        for edit in segment.spatial:
            if "resize" not in edit:
                break
            params = mapping(edit["resize"], "resize")
            if params.get("kernel") != "ffmpeg":
                break
            self._resizers.append(FFmpegFrameResize(params, rotation=rotation))
            rotation = 0
        self._remaining = replace(
            segment,
            value={**segment.value, "probe": {**probe, "rotation": 0}},
            spatial=segment.spatial[len(self._resizers) :],
        )

    def apply(self, frame: Any) -> Any:
        import numpy as np

        is_array = isinstance(frame, np.ndarray)
        if not is_array and self._pure_crop_box is not None:
            planar_cropped = _try_crop_planar_frame(frame, self._pure_crop_box)
            if planar_cropped is not None:
                return planar_cropped
        if not self._resizers:
            pixels = (
                cast("np.ndarray", frame) if is_array else _pixels(frame, self._depth, self._alpha)
            )
            return _transform(pixels, self._segment, self._depth)
        for resizer in self._resizers:
            frame = resizer.apply_array(frame) if is_array else resizer.apply(frame)
        if is_array:
            pixels = frame
        else:
            channels = 4 if self._alpha else 3
            pixels = frame.to_ndarray()[..., :channels].astype(np.float32) / 65535.0
        return _transform(pixels, self._remaining, 16)


def _decoded_video(container: Any, stream: Any) -> Iterator[Any]:
    import av

    threads = _video_thread_count()
    stream.codec_context.thread_count = threads
    if container.format.name == "mpegts":
        yield from transport_frames(container, stream)
        return
    gif = stream.codec_context.codec.canonical_name == "gif"
    if gif:
        check_image_decode_budget(
            stream.codec_context.width,
            stream.codec_context.height,
            max_working_set_bytes=VIDEO_DECODE_WORKING_SET_LIMIT_BYTES // 2,
        )
    if (
        stream.codec_context.codec.canonical_name != "vp9"
        or stream.metadata.get("alpha_mode") != "1"
    ):
        for frame in container.decode(stream):
            check_media_work()
            if gif:
                check_image_decode_budget(
                    frame.width,
                    frame.height,
                    max_working_set_bytes=VIDEO_DECODE_WORKING_SET_LIMIT_BYTES // 2,
                )
            yield frame
        return
    decoder = cast(Any, av.CodecContext.create("libvpx-vp9", "r"))
    decoder.thread_count = threads
    decoder.extradata = stream.codec_context.extradata
    for packet in container.demux(stream):
        check_media_work()
        if packet.dts is not None:
            yield from decoder.decode(packet)
    yield from decoder.decode(None)


def decoded_segment_frames(
    container: Any,
    probe: Mapping[str, object],
    start: Fraction,
    end: Fraction | None,
    *,
    seek_before: Fraction | None = None,
) -> Iterator[tuple[Fraction, Any]]:
    """Decode a tick-bounded segment with container color metadata restored."""
    stream = container.streams.video[0]
    origin = cast(Fraction, probe["start_time"])
    start_pts = int((origin + start) / stream.time_base)
    end_pts = int((origin + end) / stream.time_base) if end is not None else None
    gif = probe["container"] == "gif"
    seek_time = max(start, seek_before) if seek_before is not None else start
    if seek_time and not gif and probe["container"] != "mpegts":
        container.seek(int((origin + seek_time) / stream.time_base), stream=stream)
    for frame in _decoded_video(container, stream):
        # VP8 cannot signal a matrix; the container outranks its decoder default.
        if stream.codec_context.codec.canonical_name == "vp8" and probe["matrix"] not in (None, 2):
            frame.colorspace = probe["matrix"]
        elif frame.colorspace in (0, 2) and probe["matrix"] not in (None, 2):
            frame.colorspace = probe["matrix"]
        if frame.color_range == 0 and probe["range"]:
            frame.color_range = probe["range"]
        if frame.pts is None:
            raise ValueError("video frame has no timestamp")
        if gif:
            # Disposal depends on earlier pictures. Keep the portion of a hold
            # crossing the cut, even when no new picture starts in the window.
            time = Fraction(frame.pts) * frame.time_base - origin
            if end is not None and time >= end:
                break
            if time + frame.duration * frame.time_base > start:
                yield max(start, time), frame
            continue
        # Selection uses truncated stream ticks, not rounded timeline bounds.
        if frame.pts < start_pts:
            continue
        if end_pts is not None and frame.pts >= end_pts:
            break
        time = Fraction(frame.pts) * frame.time_base - origin
        # A float trim can name this exact PTS with a different rational value.
        # Rebase equal public seconds at the cut, retaining real tick offsets.
        if float(time) == float(start):
            time = start
        yield time, frame


def frame_selection_time(time: Fraction, rate: Fraction | None, tick: Fraction | None) -> Fraction:
    if rate and tick:
        nominal = Fraction(round(time * rate)) / rate
        # Frame-index consumers recover boundaries rounded to container ticks;
        # variable-rate pictures retain their distinct presentation times.
        if abs(nominal - time) <= tick / 2:
            return nominal
    return time


def _video_frames(
    segments: list[_Segment],
    *,
    transform_pixels: bool = True,
    seek_time: Fraction | None = None,
) -> Generator[tuple[Fraction, Any]]:

    offset = Fraction(0)
    for segment in segments:
        check_media_work()
        value = segment.value
        probe = mapping(value["probe"], "probe")
        depth = int(cast(int, probe["bit_depth"]) or 8)
        if segment.samples is not None:
            if segment.samples:
                first, last = segment.samples[0], segment.samples[-1]
                source_rate = cast(Fraction, probe["fps"])
                source = replace(
                    segment,
                    start=first,
                    duration=last - first + 1 / source_rate,
                    samples=None,
                    sample_rate=None,
                )
                cursor = 0
                with closing(_video_frames([source], transform_pixels=transform_pixels)) as frames:
                    for timestamp, frame in frames:
                        time = frame_selection_time(
                            first + timestamp,
                            source_rate,
                            cast(Fraction | None, probe.get("time_base")),
                        )
                        while cursor < len(segment.samples) and segment.samples[cursor] <= time:
                            yield (
                                offset + Fraction(cursor) / cast(Fraction, segment.sample_rate),
                                frame,
                            )
                            cursor += 1
                        if cursor == len(segment.samples):
                            break
            offset += cast(Fraction, segment.duration)
            continue
        end = segment.start + segment.duration if segment.duration is not None else None
        transform = _FrameTransform(segment, depth)
        if "timeline_value" in value:
            from dinkster_values.timeline_video import TimelineVideo

            from .timeline import iter_timeline_frames
            from .timeline_runtime import CPUKernels, SourceMedia

            timeline = cast(TimelineVideo, value["timeline_value"])
            with closing(
                iter_timeline_frames(
                    timeline["timeline"],
                    SourceMedia(timeline.factory),
                    CPUKernels(),
                    start=segment.start,
                    end=end,
                )
            ) as frames:
                for time, pixels in frames:
                    yield offset + time - segment.start, transform.apply(pixels)
        elif "components" in value:
            components = mapping(value["components"], "components")
            rate = cast(Fraction, components["fps"])
            raw_images = components["images"]
            if isinstance(raw_images, EditedImage):
                total_frames = raw_images.batch_size
                if total_frames is None:
                    raise ValueError("EditedImage VIDEO component requires a known batch length")
                first_index = max(0, math.ceil(segment.start * rate))
                stop_index = (
                    min(total_frames, math.ceil(end * rate)) if end is not None else total_frames
                )
                if first_index < stop_index:
                    frame_bytes = max(1, raw_images.max_stage_frame_bytes)
                    window_bytes = max(MEDIA_DEFAULT_WINDOW_BYTES, frame_bytes)
                    chunk_size = max(1, MEDIA_DEFAULT_WINDOW_BYTES // frame_bytes)
                    with open_media_window(raw_images, max_window_bytes=window_bytes) as reader:
                        for chunk_start in range(first_index, stop_index, chunk_size):
                            check_media_work()
                            count = min(chunk_size, stop_index - chunk_start)
                            chunk = reader.read(chunk_start, count, normalize=False)
                            for local_idx in range(count):
                                index = chunk_start + local_idx
                                t = Fraction(index) / rate
                                if t >= segment.start and (end is None or t < end):
                                    array = copy_media_semantics(raw_images, chunk[local_idx])
                                    transformed = transform.apply(array)
                                    yield (
                                        offset + t - segment.start,
                                        copy_media_semantics(array, transformed),
                                    )
                            del chunk
            else:
                images = cast("np.ndarray", raw_images)
                for index, raw in enumerate(images):
                    t = Fraction(index) / rate
                    if t >= segment.start and (end is None or t < end):
                        array = copy_media_semantics(images, raw)
                        transformed = transform.apply(array)
                        yield offset + t - segment.start, copy_media_semantics(array, transformed)
        else:
            with (
                open_video_source(video_source(value)) as handle,
                open_video_container(handle) as opened,
            ):
                for t, frame in decoded_segment_frames(
                    opened,
                    probe,
                    segment.start,
                    end,
                    seek_before=(segment.start + seek_time - offset)
                    if seek_time is not None
                    else None,
                ):
                    if transform_pixels and (segment.spatial or probe["rotation"]):
                        yield offset + t - segment.start, transform.apply(frame)
                    else:
                        yield offset + t - segment.start, frame
        if segment.duration is not None:
            offset += segment.duration


def _audio_frames(segments: list[_Segment], index: int) -> Generator[tuple[Fraction, Any]]:
    import av
    import numpy as np

    offset = Fraction(0)
    for segment in segments:
        value = segment.value
        duration = (
            segment.audio_duration if segment.audio_duration is not None else segment.duration
        )
        end = segment.start + duration if duration is not None else None
        if "timeline_value" in value:
            from dinkster_values.timeline_video import TimelineVideo

            from .timeline import iter_timeline_audio
            from .timeline_runtime import CPUKernels, SourceMedia

            timeline = cast(TimelineVideo, value["timeline_value"])
            with closing(
                iter_timeline_audio(
                    timeline["timeline"],
                    SourceMedia(timeline.factory),
                    CPUKernels(),
                    start=segment.start,
                    end=end,
                )
            ) as frames:
                for time, samples in frames:
                    layout = {1: "mono", 2: "stereo"}.get(samples.shape[0])
                    if layout is None:
                        raise ValueError("timeline audio requires mono or stereo channels")
                    frame = av.AudioFrame.from_ndarray(
                        np.ascontiguousarray(samples), format="fltp", layout=layout
                    )
                    frame.sample_rate = 48000
                    yield offset + time - segment.start, frame
        elif "components" in value:
            audio = mapping(mapping(value["components"], "components")["audio"], "audio")
            facts = effective_audio_facts(audio)
            rate = facts["sample_rate"]
            start = math.ceil(segment.start * rate)
            last = facts["frames"]
            if end is not None:
                last = math.ceil(end * rate) if last is None else min(last, math.ceil(end * rate))
            with AudioWindowReader(audio, pcm_stop=last) as reader:
                while last is None or start < last:
                    count = 1024 if last is None else min(1024, last - start)
                    waveform = reader.read(start, count, batch_index=0)["waveform"][0]
                    if not waveform.shape[1]:
                        break
                    frame = av.AudioFrame.from_ndarray(
                        np.ascontiguousarray(waveform),
                        format="fltp",
                        layout=facts["layout"],
                    )
                    frame.sample_rate = rate
                    yield offset + Fraction(start, rate) - segment.start, frame
                    start += waveform.shape[1]
        else:
            with open_video_source(video_source(value)) as handle, av.open(handle) as opened:
                container = cast(Any, opened)
                stream = container.streams.audio[index]
                stream.codec_context.thread_count = _video_thread_count()
                origin = cast(Fraction, mapping(value["probe"], "probe")["start_time"])
                resampler = av.AudioResampler(
                    format="fltp", layout=stream.layout.name, rate=stream.rate
                )
                transport = container.format.name == "mpegts"
                if segment.start and not transport:
                    container.seek(int((origin + segment.start) / stream.time_base), stream=stream)
                finished = False
                audio_start = segment.start
                decoded_frames = (
                    transport_frames(container, stream) if transport else container.decode(stream)
                )
                for decoded in decoded_frames:
                    for frame in resampler.resample(decoded):
                        if frame.pts is None or frame.time_base is None:
                            raise ValueError("audio frame has no timestamp")
                        t = Fraction(frame.pts) * frame.time_base - origin
                        first = max(0, math.ceil((audio_start - t) * frame.sample_rate))
                        last = (
                            min(frame.samples, math.ceil((end - t) * frame.sample_rate))
                            if end is not None
                            else frame.samples
                        )
                        if end is not None and t >= end:
                            finished = True
                            break
                        if first >= last:
                            continue
                        array = frame.to_ndarray()[:, first:last]
                        result = av.AudioFrame.from_ndarray(
                            np.ascontiguousarray(array, dtype=np.float32),
                            format="fltp",
                            layout=frame.layout.name,
                        )
                        result.sample_rate = frame.sample_rate
                        if transport:
                            # Consecutive AAC encoders can overlap at a splice.
                            audio_start = t + Fraction(last, frame.sample_rate)
                        yield (
                            offset + t + Fraction(first, frame.sample_rate) - segment.start,
                            result,
                        )
                    if finished:
                        break
        if segment.duration is not None:
            offset += segment.duration


def _audio_count(value: Mapping[str, object]) -> int:
    if "timeline_value" in value or "timeline" in value:
        from .timeline import compile_timeline

        timeline = value if "timeline" in value else mapping(value["timeline_value"], "VIDEO")
        _, placements, _ = compile_timeline(timeline["timeline"])
        count = int(any(p.tracks and p.tracks[-1]["kind"] == "Audio" for p in placements))
    elif "components" in value:
        count = int(mapping(value["components"], "components").get("audio") is not None)
    else:
        count = len(cast(list[object], mapping(value["probe"], "probe")["audio"]))
    return temporal_audio_count(value, count)


def _extract_audio(
    segments: list[_Segment], measured_end: Fraction, complete_audio: object = None
) -> object:
    if complete_audio is not None:
        facts = effective_audio_facts(complete_audio)
        frames = facts["frames"]
        count = round(measured_end * facts["sample_rate"])
        if frames is not None:
            count = min(count, frames)
        return append_audio_edit(
            complete_audio, {"trim": {"start_sample": 0, "sample_count": count}}
        )
    selected: list[object] = []
    for segment in segments:
        value = segment.value
        if not _audio_count(value):
            continue
        shift = Fraction(0)
        if "timeline_value" in value:
            import numpy as np
            from dinkster_values.limits import VIDEO_AUDIO_COMPONENT_LIMIT_BYTES

            chunks: list[np.ndarray] = []
            size = 0
            with closing(_audio_frames([segment], 0)) as frames:
                for _, frame in frames:
                    samples = frame.to_ndarray()
                    size += samples.nbytes
                    if size > VIDEO_AUDIO_COMPONENT_LIMIT_BYTES:
                        raise ValueError("timeline audio exceeds the 256 MiB component limit")
                    chunks.append(samples)
            if chunks:
                selected.append(
                    {"waveform": np.concatenate(chunks, axis=1)[None], "sample_rate": 48000}
                )
            continue
        elif "components" in value:
            audio = mapping(value["components"], "components")["audio"]
        else:
            probe = mapping(value["probe"], "probe")
            streams = cast(list[object], probe["audio"])
            position = len(streams) - 1
            stream = mapping(streams[position], "audio stream")
            shift = cast(Fraction, probe["start_time"]) - cast(Fraction, stream["start_time"] or 0)
            source = video_source(value)
            if isinstance(source, (bytes, VideoInlineSource)):
                raise ValueError(
                    "VIDEO AUDIO extraction requires a published source; prepare inline VIDEO "
                    "with dinkster_assets.value.bind_video_value(..., for_audio_extraction=True)"
                )
            audio = audio_from_source(source, stream_index=position)
        duration = (
            segment.audio_duration if segment.audio_duration is not None else segment.duration
        )
        if duration is None:
            if len(segments) != 1:
                raise ValueError("concat extraction requires known clip durations")
            duration = measured_end
        facts = effective_audio_facts(audio)
        rate = facts["sample_rate"]
        start = max(0, math.ceil((shift + segment.start) * rate))
        end = max(0, math.ceil((shift + segment.start + duration) * rate))
        if facts["frames"] is not None:
            start, end = min(start, facts["frames"]), min(end, facts["frames"])
        if end > start:
            selected.append(
                append_audio_edit(
                    audio, {"trim": {"start_sample": start, "sample_count": end - start}}
                )
            )
    if not selected:
        return None
    return (
        append_audio_edit(selected[0], {"concat": selected[1:]})
        if len(selected) > 1
        else selected[0]
    )


def iter_export_frames(value: Mapping[str, object], depth: int) -> Generator[tuple[Fraction, Any]]:
    """Yield RGB frames for image-only exporters through the shared edit/decoder plan."""
    import numpy as np

    if value.get("complete_audio") is not None or _audio_count(value):
        raise ValueError(
            "animated images and PNG sequences cannot contain audio; detach it explicitly"
        )
    if has_temporal_edits(value):
        with closing(temporal_video_frames(value)) as frames:
            for timestamp, array in frames:
                frame = _encoder_frame(array, depth)
                del array
                yield timestamp, frame
        return
    probe = mapping(value["probe"], "probe")
    plan = _plan(value)
    _validate_concat(plan)
    with closing(_video_frames(plan)) as frames:
        for timestamp, item in frames:
            array = (
                cast(np.ndarray, item)
                if isinstance(item, np.ndarray)
                else _pixels(item, int(cast(int, probe["bit_depth"]) or 8), bool(probe["alpha"]))
            )
            frame = _encoder_frame(array, depth)
            del array
            yield timestamp, frame


def iter_video_pixels(obj: object) -> Generator[tuple[Fraction, Any]]:
    """Yield edited display-oriented pixels with bounded decoder ownership."""
    import numpy as np

    value = coerce_video(obj)
    if has_temporal_edits(value):
        with closing(temporal_video_frames(value)) as frames:
            for time, pixels in frames:
                yield time, cast(np.ndarray, image_input(cast(object, pixels)))
        return
    plan = _plan(value)
    probe = mapping(plan[0].value["probe"], "probe")
    with closing(_video_frames(plan)) as frames:
        for time, frame in frames:
            pixels = cast(
                np.ndarray,
                frame
                if isinstance(frame, np.ndarray)
                else _pixels(frame, int(cast(int, probe["bit_depth"]) or 8), bool(probe["alpha"])),
            )
            yield (
                time,
                cast(np.ndarray, image_input(cast(object, pixels))),
            )


class VideoFrameCursor:
    """Own a bounded presentation window without guessing source ordinals."""

    def __init__(self, value: Mapping[str, object]) -> None:
        self.value = value
        temporal = has_temporal_edits(value)
        self.convert = deferred_frame_converter(value) if temporal else None
        self.plan = [] if temporal else _plan(value)
        self.encoded = len(self.plan) == 1 and "source" in self.plan[0].value
        self.frames: Generator[tuple[Fraction, Any]] | None = None
        self.recent: list[tuple[int, Fraction, Any]] = []
        self.exhausted = False
        self.count = 0
        self.ordinal_origin: int | None = 0
        self.seek_time: Fraction | None = None
        self.anchors: dict[Fraction, None] = {}

    def close(self) -> None:
        if self.frames is not None:
            self.frames.close()
            self.frames = None
        self.recent.clear()
        self.count = 0
        self.exhausted = False
        self.ordinal_origin = 0
        self.seek_time = None

    def _seek(self, time: Fraction) -> None:
        self.close()
        self.seek_time = max(Fraction(0), time)
        observed = [
            stamp for stamp in self.anchors if self.seek_time - 1 <= stamp <= self.seek_time
        ]
        if observed:
            self.seek_time = max(observed)
        self.ordinal_origin = 0 if self.seek_time == 0 else None

    def _next(self) -> bool:
        check_media_work()
        if self.exhausted:
            return False
        if self.frames is None:
            if self.convert is not None:
                self.frames = deferred_frame_pixels(self.value)
            elif self.encoded:
                self.frames = _video_frames(
                    self.plan, transform_pixels=False, seek_time=self.seek_time
                )
            else:
                self.frames = iter_video_pixels(self.value)
        try:
            timestamp, item = next(self.frames)
        except StopIteration:
            self.exhausted = True
            return False
        # PTS anchors guide seeking, but do not prove an ordinal after a seek:
        # distinct pictures may carry equal timestamps.
        self.anchors[timestamp] = None
        if len(self.anchors) > 128:
            del self.anchors[next(iter(self.anchors))]
        self.recent.append(
            (
                self.count,
                timestamp,
                item if self.encoded or self.convert is not None else item.copy(),
            )
        )
        self.count += 1

        # Bound both native decoder pictures and component arrays. An ordinal
        # offset never controls retained allocation or causes a frame batch.
        def picture_bytes(frame: Any) -> int:
            return (
                int(frame.nbytes)
                if hasattr(frame, "nbytes")
                else sum(plane.buffer_size for plane in frame.planes)
            )

        while len(self.recent) > 2 and (
            len(self.recent) > 16
            or sum(picture_bytes(frame) for _, _, frame in self.recent) > 16 * 1024 * 1024
        ):
            del self.recent[0]
        return True

    def _ordinal(self, index: int) -> tuple[int, Fraction, Any] | None:
        if self.recent and index < self.recent[0][0]:
            seek_time, origin = self.seek_time, self.ordinal_origin
            self.close()
            self.seek_time, self.ordinal_origin = seek_time, origin
        while self.count <= index and self._next():
            pass
        return next((frame for frame in self.recent if frame[0] == index), None)

    def locate(
        self, target: int | None, time: Fraction | None, offset: int = 0
    ) -> tuple[int | None, Fraction, Any] | None:
        check_media_work()
        if target is not None:
            if self.ordinal_origin is None:
                self.close()
            assert self.ordinal_origin is not None
            if target < self.ordinal_origin:
                self.close()
            base = self._ordinal(target - self.ordinal_origin)
            if base is None and self.recent:
                raise InvalidRenditionRequest("frame is outside the video's source frames")
        else:
            assert time is not None
            look_behind = Fraction(1)
            seekable = self.encoded and self.plan[0].samples is None
            while True:
                if seekable and (
                    not self.recent
                    or float(self.recent[0][1]) > float(time)
                    or time - self.recent[-1][1] > 1
                ):
                    self._seek(time - look_behind)
                elif self.recent and self.recent[0][0] and float(self.recent[0][1]) > float(time):
                    self.close()
                if not self.recent:
                    self._next()
                while self.recent and float(self.recent[-1][1]) <= float(time) and self._next():
                    pass
                base = next(
                    (frame for frame in reversed(self.recent) if float(frame[1]) <= float(time)),
                    self.recent[0] if self.recent else None,
                )
                if (
                    base is None
                    or not seekable
                    or self.seek_time == 0
                    or base[0] + offset >= self.recent[0][0]
                ):
                    break
                # A long VFR hold or keyframe landing may not contain the
                # requested predecessor. Expand time, never infer its index.
                look_behind *= 2
                self._seek(time - look_behind)
        if base is None:
            return None
        destination = max(0, base[0] + offset)
        selected = self._ordinal(destination)
        if selected is None:
            # Only a valid relative base reaches this clamp. Bare invalid
            # ordinals were rejected above, even when an offset points back.
            selected = self.recent[-1]
        check_media_work()
        index, timestamp, frame = selected
        return (
            self.ordinal_origin + index if self.ordinal_origin is not None else None,
            timestamp,
            frame,
        )

    def pixels(
        self, selected: tuple[int | None, Fraction, Any] | None
    ) -> tuple[int | None, Fraction, Any] | None:
        import numpy as np

        if selected is None:
            return None
        check_media_work()
        index, timestamp, frame = selected
        if self.convert is not None:
            frame = self.convert(frame)
        elif self.encoded:
            segment = self.plan[0]
            probe = mapping(segment.value["probe"], "probe")
            tick = cast(Fraction | None, probe.get("time_base"))
            # A fractional cut can retain the opening picture within one
            # source tick before zero. Its displayed clip time starts at zero;
            # execution keeps the original PTS for exact temporal composition.
            if index == 0 and tick is not None and -tick < timestamp < 0:
                timestamp = Fraction(0)
            depth = int(cast(int, probe["bit_depth"]) or 8)
            if segment.spatial or probe["rotation"]:
                frame = _FrameTransform(segment, depth).apply(frame)
            if not isinstance(frame, np.ndarray):
                frame = _pixels(frame, depth, bool(probe["alpha"]))
        return index, timestamp, image_input(cast(object, frame))

    def select(
        self, target: int | None, time: Fraction | None, offset: int = 0
    ) -> tuple[int | None, Fraction, Any] | None:
        return self.pixels(self.locate(target, time, offset))


def select_video_pixels(
    value: Mapping[str, object], target: int | None, time: Fraction | None, offset: int = 0
) -> tuple[int | None, Fraction, Any] | None:
    """Select a picture without retaining a decoder beyond this read."""
    with closing(VideoFrameCursor(value)) as cursor:
        selected = cursor.locate(target, time, offset)
    # One-shot reads release codec threads before starting color conversion.
    return cursor.pixels(selected)


def iter_video_audio(obj: object, index: int = 0) -> Generator[tuple[Fraction, Any]]:
    """Yield edited audio frames without accumulating the complete waveform."""
    value = coerce_video(obj)
    if has_temporal_edits(value) or "complete_audio" in value:
        with closing(temporal_audio_frames(value, index)) as frames:
            yield from frames
        return
    with closing(_audio_frames(_plan(value, audio=True), index)) as frames:
        yield from frames


def disassemble_video(
    obj: object, *, images: bool = True, deferred: bool = False
) -> dict[str, object]:
    import numpy as np

    value = coerce_video(obj)
    if (
        deferred
        and images
        and "source" in value
        and "complete_audio" not in value
        and not has_temporal_edits(value)
        and any(
            mapping(edit, "edit").keys() & {"concat", "trim", "frames"}
            for edit in cast(list[object], value["edits"])
        )
        and all("source" in segment.value for segment in _plan(value))
    ):
        from dinkster_values.image_edits import VideoRecipeSource

        facts = effective_video_facts(value)
        if facts["frame_count"] and all(
            facts[key] is not None for key in ("duration", "fps", "frame_count")
        ):
            plan = _plan(value)
            _validate_concat(plan, video_only=value.get("complete_audio") is not None)
            count = cast(int, facts["frame_count"])
            from dinkster_values.video_probe import video_has_constant_frame_clock

            exact_samples = True
            for segment in plan:
                source_probe = dict(mapping(segment.value["probe"], "probe"))
                rate = cast(Fraction, source_probe["fps"])
                source_count = cast(int, source_probe["frame_count"])
                if (
                    segment.samples is None
                    or not rate
                    or not source_count
                    or not all(
                        (t * rate).denominator == 1 and 0 <= t * rate < source_count
                        for t in segment.samples
                    )
                    or not video_has_constant_frame_clock(video_source(segment.value), source_probe)
                ):
                    exact_samples = False
                    break
            if exact_samples:
                count = sum(len(cast(tuple[Fraction, ...], s.samples)) for s in plan)
            # PTS sampling can exhaust a VFR window before its nominal sample count.
            elif facts["frame_count_kind"] != "header" or any(s.samples is not None for s in plan):
                count = 0
                with closing(_video_frames(plan, transform_pixels=False)) as frames:
                    for _ in frames:
                        count += 1
                        if count > MEDIA_MAX_BATCH:
                            raise ValueError("video image batch exceeds MEDIA_MAX_BATCH")
                if count == 0:
                    raise ValueError("video selection contains no frames")
            probe = mapping(value["probe"], "probe")
            color = {"primaries": probe["primaries"], "transfer": probe["transfer"], "range": 2}
            if probe["matrix"] not in (0, 2):
                color["matrix"] = probe["matrix"]
            if probe["bit_depth"] is not None:
                color["bit_depth"] = probe["bit_depth"]
            edited = annotate_image(EditedImage(VideoRecipeSource(value, count)), color=color)
            duration = cast(Fraction, facts["duration"])
            audio = _extract_audio(_plan(value, audio=True), duration)
            return {
                "images": edited,
                "audio": audio,
                "frame_count": edited.batch_size,
                "fps": float(cast(Fraction, facts["fps"])),
                "duration": float(duration),
                "bit_depth": probe["bit_depth"],
                "color_space": probe["color_space"],
            }
    if has_temporal_edits(value) or "complete_audio" in value:
        facts = effective_video_facts(value)
        probe = mapping(
            value["probe"]
            if "probe" in value
            else {
                "bit_depth": 8,
                "color_space": "sRGB",
                "primaries": 1,
                "transfer": 13,
                "matrix": 1,
            },
            "probe",
        )
        if not images:
            facts = temporal_video_facts(value)
            if any(facts[key] is None for key in ("duration", "fps", "frame_count")):
                raise ValueError("decode-free extraction requires recorded timing and frame count")
            return {
                "audio": temporal_extract_audio(value, cast(Fraction, facts["duration"])),
                "frame_count": facts["frame_count"],
                "fps": float(cast(Fraction, facts["fps"])),
                "duration": float(cast(Fraction, facts["duration"])),
                "bit_depth": probe["bit_depth"],
                "color_space": probe["color_space"],
            }
        if (
            deferred
            and "complete_audio" not in value
            and not has_temporal_edits(value, include_frames=False)
        ):
            clips = [value]
            for clip in clips:
                for edit in cast(list[Mapping[str, object]], clip.get("edits", [])):
                    clips.extend(cast(list[dict[str, object]], edit.get("concat", [])))
            if all("source" in clip for clip in clips):
                from dinkster_values.image_edits import VideoRecipeSource

                facts = temporal_video_facts(value)
                count = cast(int, facts["frame_count"])
                color = {"primaries": probe["primaries"], "transfer": probe["transfer"], "range": 2}
                if probe["matrix"] not in (0, 2):
                    color["matrix"] = probe["matrix"]
                if probe["bit_depth"] is not None:
                    color["bit_depth"] = probe["bit_depth"]
                duration = cast(Fraction, facts["duration"])
                return {
                    "images": annotate_image(
                        EditedImage(VideoRecipeSource(value, count)), color=color
                    ),
                    "audio": temporal_extract_audio(value, duration),
                    "frame_count": count,
                    "fps": float(cast(Fraction, facts["fps"])),
                    "duration": float(duration),
                    "bit_depth": probe["bit_depth"],
                    "color_space": probe["color_space"],
                }
        arrays: list[np.ndarray] = []
        size = 0
        measured_end = Fraction(0)
        with closing(temporal_timed_frames(value)) as frames:
            for timestamp, packet_duration, array in frames:
                frame_duration = packet_duration or (
                    1 / cast(Fraction, facts["fps"]) if facts["fps"] is not None else Fraction(0)
                )
                measured_end = max(measured_end, timestamp + frame_duration)
                size += array.nbytes
                # Keep the retained frames and their stacked copy within one budget.
                if 2 * size > VIDEO_DECODE_WORKING_SET_LIMIT_BYTES:
                    raise ValueError("decoded video frames exceed the 512 MiB limit")
                arrays.append(array)
        if not arrays:
            raise ValueError("video selection contains no frames")
        duration = measured_end
        rate = cast("Fraction | None", temporal_video_facts(value)["fps"])
        if rate is None:
            if duration <= 0:
                raise ValueError("decoded VIDEO has no usable timing information")
            rate = Fraction(len(arrays)) / duration
        pixels = np.stack(arrays)
        if "components" in value:
            pixels = copy_media_semantics(
                mapping(value["components"], "components")["images"], pixels
            )
        color = {"primaries": probe["primaries"], "transfer": probe["transfer"], "range": 2}
        if probe["matrix"] not in (0, 2):
            color["matrix"] = probe["matrix"]
        if probe["bit_depth"] is not None:
            color["bit_depth"] = probe["bit_depth"]
        return {
            "images": annotate_image(pixels, color=color),
            "audio": temporal_extract_audio(value, duration),
            "frame_count": len(arrays),
            "fps": float(rate),
            "duration": float(duration),
            "bit_depth": probe["bit_depth"],
            "color_space": probe["color_space"],
        }
    plan = _plan(value)
    probe = mapping(plan[0].value["probe"], "probe")
    _validate_concat(plan, video_only=value.get("complete_audio") is not None)
    facts = effective_video_facts(value)
    if not images:
        if any(facts[key] is None for key in ("duration", "fps", "frame_count")):
            raise ValueError("decode-free extraction requires recorded timing and frame count")
        return {
            "audio": _extract_audio(
                _plan(value, audio=True),
                cast(Fraction, facts["duration"]),
                value.get("complete_audio"),
            ),
            "frame_count": facts["frame_count"],
            "fps": float(cast(Fraction, facts["fps"])),
            "duration": float(cast(Fraction, facts["duration"])),
            "bit_depth": probe["bit_depth"],
            "color_space": probe["color_space"],
        }
    if deferred and all(facts[key] is not None for key in ("duration", "fps", "frame_count")):
        if (
            "components" in value
            and not value["edits"]
            and isinstance(mapping(value["components"], "components")["images"], EditedImage)
        ):
            edited = cast(EditedImage, mapping(value["components"], "components")["images"])
            return {
                "images": edited,
                "audio": _extract_audio(
                    _plan(value, audio=True),
                    cast(Fraction, facts["duration"]),
                    value.get("complete_audio"),
                ),
                "frame_count": edited.batch_size,
                "fps": float(cast(Fraction, facts["fps"])),
                "duration": float(cast(Fraction, facts["duration"])),
                "bit_depth": probe["bit_depth"],
                "color_space": probe["color_space"],
            }
        # VIDEO trim/sampling selects by PTS, not the IMAGE bridge's ordinal indices.
        if "source" in value and not any(
            mapping(edit, "edit").keys() & {"concat", "trim", "frames"}
            for edit in cast("list[object]", value["edits"])
        ):
            exact_count: int | None = None
            if probe.get("frame_count_kind") == "estimated":
                import av

                with open_video_source(video_source(value)) as handle, av.open(handle) as opened:
                    stream = cast(Any, opened).streams.video[0]
                    count = sum(1 for pkt in cast(Any, opened).demux(stream) if pkt.size > 0)
                    if count > 0:
                        exact_count = count
            try:
                edited = edited_image_from_video(value, exact_frame_count=exact_count)
            except ValueError:
                pass
            else:
                return {
                    "images": edited,
                    "audio": _extract_audio(
                        _plan(value, audio=True),
                        cast(Fraction, facts["duration"]),
                        value.get("complete_audio"),
                    ),
                    "frame_count": edited.batch_size,
                    "fps": float(cast(Fraction, facts["fps"])),
                    "duration": float(cast(Fraction, facts["duration"])),
                    "bit_depth": probe["bit_depth"],
                    "color_space": probe["color_space"],
                }
    arrays: list[np.ndarray] = []
    size = 0
    measured_end = Fraction(0)
    for timestamp, array in _video_frames(plan):
        frame_duration = (
            Fraction(array.duration) * array.time_base
            if not isinstance(array, np.ndarray) and array.duration and array.time_base
            else 1 / cast(Fraction, probe["fps"])
            if probe["fps"] is not None
            else Fraction(0)
        )
        measured_end = max(measured_end, timestamp + frame_duration)
        if not isinstance(array, np.ndarray):
            array = _pixels(array, int(cast(int, probe["bit_depth"]) or 8), bool(probe["alpha"]))
        size += array.nbytes
        if 2 * size > VIDEO_DECODE_WORKING_SET_LIMIT_BYTES:
            raise ValueError("decoded video frames exceed the 512 MiB limit")
        arrays.append(cast(np.ndarray, array))
    if not arrays:
        raise ValueError("video selection contains no frames")
    duration = cast("Fraction | None", facts["duration"])
    rate = cast("Fraction | None", facts["fps"])
    if duration is None:
        duration = measured_end
    if rate is None:
        if duration <= 0:
            raise ValueError("decoded VIDEO has no usable timing information")
        rate = Fraction(len(arrays)) / duration
    pixels = np.stack(arrays)
    if "components" in value:
        pixels = copy_media_semantics(mapping(value["components"], "components")["images"], pixels)
    color = {"primaries": probe["primaries"], "transfer": probe["transfer"], "range": 2}
    if probe["matrix"] != 0:
        color["matrix"] = probe["matrix"]
    if probe["bit_depth"] is not None:
        color["bit_depth"] = probe["bit_depth"]
    return {
        "images": annotate_image(
            pixels, color=color, preserve_precision=probe["bit_depth"] is None
        ),
        "audio": _extract_audio(_plan(value, audio=True), duration, value.get("complete_audio")),
        "frame_count": len(arrays),
        "fps": float(rate),
        "duration": float(duration),
        "bit_depth": probe["bit_depth"],
        "color_space": probe["color_space"],
    }


def _templates(container: Any, *, video_only: bool = False) -> tuple[object, ...]:
    result: list[object] = []
    for stream in container.streams:
        if stream.type not in (("video",) if video_only else ("video", "audio")):
            continue
        context = stream.codec_context
        common = (
            stream.type,
            context.codec.canonical_name,
            context.extradata,
            context.profile,
            context.format.name if context.format else None,
            stream.time_base,
            stream.metadata.get("alpha_mode"),
        )
        if stream.type == "video":
            result.append(
                (
                    *common,
                    context.width,
                    context.height,
                    context.sample_aspect_ratio,
                    context.color_primaries,
                    context.color_trc,
                    context.colorspace,
                    context.color_range,
                )
            )
        else:
            result.append((*common, context.sample_rate, context.layout.name))
    return tuple(result)


def _validate_concat(segments: list[_Segment], *, video_only: bool = False) -> None:
    import av

    if len(segments) < 2:
        return
    template: tuple[object, ...] | None = None
    for segment in segments:
        if "source" not in segment.value:
            raise ValueError("identical-codec concat requires encoded source clips")
        probe = mapping(segment.value["probe"], "probe")
        with open_video_source(video_source(segment.value)) as handle, av.open(handle) as opened:
            actual = (_templates(opened, video_only=video_only), probe["rotation"], probe["alpha"])
        if template is None:
            template = actual
        elif template != actual:
            raise ValueError("concat requires identical video and audio stream templates")


def _independent_packet(packet: Any) -> bool:
    context = packet.stream.codec_context
    if not packet.is_keyframe:
        return False
    if context.codec.canonical_name in ("ffv1", "mjpeg", "png", "rawvideo"):
        return True
    if context.codec.canonical_name != "h264":
        return False
    extra = cast("bytes | None", context.extradata)
    if not extra or len(extra) < 5 or extra[0] != 1:
        return False
    width = (extra[4] & 3) + 1
    data = bytes(packet)
    offset = 0
    idr = False
    while offset + width <= len(data):
        size = int.from_bytes(data[offset : offset + width], "big")
        offset += width
        if size < 1 or offset + size > len(data):
            return False
        kind = data[offset] & 31
        if kind in (1, 2, 3, 4):
            return False
        idr |= kind == 5
        offset += size
    return idr and offset == len(data)


def _copy_preflight(segments: list[_Segment], *, video_only: bool = False) -> bool:
    """Prove exact closed cuts; a keyframe flag alone never establishes safety."""
    import av

    safe = True
    offset = Fraction(0)
    kinds = ("video",) if video_only else ("video", "audio")
    for segment in segments:
        value = segment.value
        if (
            "source" not in value
            or segment.spatial
            or segment.samples is not None
            or segment.duration is None
        ):
            return False
        probe = mapping(value["probe"], "probe")
        if probe["container"] == "mpegts":
            return False
        with open_video_source(video_source(value)) as handle, av.open(handle) as opened:
            source = cast(Any, opened)
            origin = cast(Fraction, probe["start_time"])
            start, end = segment.start, segment.start + segment.duration
            if any(
                s.time_base is None or ((offset - start - origin) / s.time_base).denominator != 1
                for s in source.streams
                if s.type in kinds
            ):
                return False
            spans: dict[int, tuple[Fraction, Fraction]] = {}
            for packet in source.demux():
                check_media_work()
                if packet.stream.type not in kinds or not packet.size:
                    continue
                if packet.pts is None or packet.dts is None or not packet.duration:
                    safe = False
                    continue
                t = Fraction(packet.pts) * packet.time_base - origin
                stop = t + Fraction(packet.duration) * packet.time_base
                if stop <= start or t >= end:
                    continue
                if t < start or stop > end or packet.pts != packet.dts:
                    safe = False
                index = packet.stream.index
                previous = spans.get(index)
                if previous is None:
                    if packet.stream.type == "video" and not _independent_packet(packet):
                        safe = False
                    spans[index] = (t, stop)
                else:
                    if t != previous[1]:
                        safe = False
                    spans[index] = (previous[0], stop)
            indexes = {s.index for s in source.streams if s.type in kinds}
            if set(spans) != indexes or any(span != (start, end) for span in spans.values()):
                safe = False
        offset += segment.duration
    return safe


def remux_streams(incoming: Any, outgoing: Any) -> None:
    streams = {
        s.index: outgoing.add_stream_from_template(s)
        for s in incoming.streams
        if s.type in ("video", "audio")
    }
    _set_movie_timescale(outgoing)
    for packet in incoming.demux():
        check_media_work()
        if packet.dts is not None and packet.stream.index in streams:
            packet.stream = streams[packet.stream.index]
            outgoing.mux(packet)


def _set_movie_timescale(output: Any) -> None:
    if output.format.name not in ("mp4", "mov") or not output.streams.audio:
        return
    # Edit-list durations use the movie clock, not the audio stream clock.
    # Represent whole samples and milliseconds exactly when the common clock
    # fits FFmpeg's int32 limit; otherwise use its finest supported clock.
    timescale = math.lcm(1000, *(stream.rate for stream in output.streams.audio))
    output.options["movie_timescale"] = str(min(timescale, 2**31 - 1))


def _copy_packets(
    segments: list[_Segment], output: Any, tags: Mapping[str, str], *, video_only: bool = False
) -> Generator[tuple[Fraction, Any]]:
    import av

    streams: list[Any] = []
    offset = Fraction(0)
    for segment in segments:
        probe = mapping(segment.value["probe"], "probe")
        origin = cast(Fraction, probe["start_time"])
        assert segment.duration is not None
        with open_video_source(video_source(segment.value)) as handle, av.open(handle) as opened:
            source = cast(Any, opened)
            incoming = [
                s
                for s in source.streams
                if s.type in (("video",) if video_only else ("video", "audio"))
            ]
            if not streams:
                output.metadata.update(source.metadata)
                output.metadata.update(tags)
                streams = [output.add_stream_from_template(s) for s in incoming]
                if not video_only:
                    _set_movie_timescale(output)
            destinations = {s.index: target for s, target in zip(incoming, streams, strict=True)}
            for packet in source.demux():
                check_media_work()
                if not packet.size or packet.stream.index not in destinations:
                    continue
                t = Fraction(packet.pts) * packet.time_base - origin
                if not segment.start <= t < segment.start + segment.duration:
                    continue
                shift = (offset - segment.start - origin) / packet.time_base
                if shift.denominator != 1:
                    raise ValueError(
                        "concat timestamps cannot be represented in the stream time base"
                    )
                packet.pts += int(shift)
                packet.dts += int(shift)
                packet.stream = destinations[packet.stream.index]
                yield t + offset - segment.start, packet
        offset += segment.duration


def _copy_segments(segments: list[_Segment], output: Any, tags: Mapping[str, str]) -> None:
    with closing(_copy_packets(segments, output, tags)) as packets:
        for _timestamp, packet in packets:
            output.mux(packet)


def _fit_audio(
    frames: Iterator[tuple[Fraction, Any]], duration: Fraction | None, *, pad: bool
) -> Generator[tuple[Fraction, Any]]:
    """Clip audio to the video and optionally fill gaps with bounded silence frames."""
    import av
    import numpy as np

    end = Fraction(0)
    last: Any = None

    def silence(until: Fraction, template: Any) -> Generator[tuple[Fraction, Any]]:
        nonlocal end
        rate = template.sample_rate
        while end < until:
            count = min(1024, math.ceil((until - end) * rate))
            blank = av.AudioFrame.from_ndarray(
                np.zeros((len(template.layout.channels), count), np.float32),
                format="fltp",
                layout=template.layout.name,
            )
            blank.sample_rate = rate
            yield end, blank
            end += Fraction(count, rate)

    for timestamp, frame in frames:
        if duration is not None and timestamp >= duration:
            break
        if pad and timestamp > end:
            yield from silence(timestamp, frame)
        count = frame.samples
        if duration is not None:
            count = min(count, math.ceil((duration - timestamp) * frame.sample_rate))
        if count < frame.samples:
            clipped = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(frame.to_ndarray()[:, :count]),
                format="fltp",
                layout=frame.layout.name,
            )
            clipped.sample_rate = frame.sample_rate
            frame = clipped
        yield timestamp, frame
        end = timestamp + Fraction(count, frame.sample_rate)
        last = frame
    if pad and duration is not None and last is not None:
        yield from silence(duration, last)


def _exact_component_audio_length(audio: object) -> bool:
    """Only validated PCM roots certify coverage; encoded durations are estimates."""
    value = coerce_audio(audio)
    source, probe = value["source"], mapping(value["probe"], "audio probe")
    if not (isinstance(source, Mapping) and "pcm" in source):
        if probe["codec"] != "pcm_npy":
            return False
        measured = mapping(
            audio_from_source(cast(Any, source), stream_index=cast(int, probe["stream_index"]))[
                "probe"
            ],
            "PCM probe",
        )
        if any(
            measured[key] != probe[key]
            for key in ("codec", "frames", "sample_rate", "channels", "batch")
        ):
            return False
    return all(
        _exact_component_audio_length(child)
        for edit in cast(list[dict[str, Any]], value["edits"])
        for child in edit.get("concat", [])
    )


def _repeat_frames(
    frames: Generator[tuple[Fraction, Any]],
    rate: Fraction,
    depth: int,
    alpha: bool,
    *,
    ping_pong: bool,
    loop_count: int,
) -> Generator[tuple[Fraction, Any]]:
    import numpy as np

    # Retain only a disk offset and timestamp per picture, not a second pixel batch.
    records: list[tuple[int, Fraction, Fraction | None, bool]] = []
    with tempfile.TemporaryFile(mode="w+b") as spool, closing(frames):
        for timestamp, item in frames:
            timed = isinstance(item, tuple)
            interval: Fraction | None = None
            if timed:
                interval, item = cast(tuple[Fraction | None, object], item)
            frame = (
                _encoder_frame(cast(np.ndarray, item), depth)
                if isinstance(item, np.ndarray)
                else item
            )
            pixels = _pixels(frame, depth, alpha)
            records.append((spool.tell(), timestamp, interval, timed))
            np.save(spool, pixels, allow_pickle=False)
            frame = _frame(pixels, depth)
            del pixels, item
            yield timestamp, (interval, frame) if timed else frame
            del frame
        if not records:
            return
        reverse = ping_pong and len(records) > 2
        last_interval = records[-1][2] or 1 / rate
        duration = records[-1][1] - records[0][1] + last_interval
        if reverse:
            duration += records[-1][1] - records[1][1]
        for cycle in range(loop_count + 1):
            if cycle:
                for offset, timestamp, interval, timed in records:
                    spool.seek(offset)
                    pixels = np.load(spool, allow_pickle=False)
                    frame = _frame(pixels, depth)
                    del pixels
                    yield timestamp + cycle * duration, (interval, frame) if timed else frame
                    del frame
            if reverse:
                timestamp = records[-1][1] + last_interval + cycle * duration
                for index in range(len(records) - 2, 0, -1):
                    spool.seek(records[index][0])
                    pixels = np.load(spool, allow_pickle=False)
                    frame = _frame(pixels, depth)
                    del pixels
                    interval = records[index + 1][1] - records[index][1]
                    yield timestamp, (interval, frame) if records[index][3] else frame
                    timestamp += interval
                    del frame


def _encoding_audio_layout(layout: str) -> str:
    import av

    channels = av.AudioLayout(layout).channels
    if layout == "2c" or len(channels) == 2 and all(c.name == "NONE" for c in channels):
        return "stereo"
    return layout


@encoded_diagnostics
def save_video_stream(
    obj: object,
    destination: BinaryIO,
    *,
    container: str = "auto",
    codec: str = "auto",
    crf: int | float | None = None,
    metadata: Mapping[str, object] | None = None,
    profile: str = "auto",
    audio_layout: str = "preserve",
    trim_to_audio: bool = False,
    on_diagnostic: Callable[[Mapping[str, object]], None] | None = None,
    source_components: bool = False,
    preset: str | None = None,
    browser_preview: bool = False,
    ping_pong: bool = False,
    loop_count: int = 0,
    bit_depth: str = "auto",
) -> tuple[str, str]:
    """Write one container; the caller owns bounded spooling and atomic publication."""
    import av
    import numpy as np
    from av.codec.codec import UnknownCodecError
    from av.error import FFmpegError
    from av.video.frame import PictureType

    from .formats import metadata_tags

    progress = SaveProgress(browser_preview=browser_preview)
    value = coerce_video(obj)
    if bit_depth not in ("auto", "8", "10", "16"):
        raise ValueError("bit_depth must be auto, 8, 10 or 16")
    if source_components and ("components" not in value or value["edits"]):
        raise ValueError("source component encoding requires an unedited component VIDEO")
    if preset is not None and not source_components:
        raise ValueError("preset requires source component encoding")
    timeline_stream: (
        tuple[dict[str, object], Generator[tuple[Fraction, Any]], Generator[tuple[Fraction, Any]]]
        | None
    ) = None
    temporal_mode = has_temporal_edits(value)
    if "timeline" in value:
        if temporal_mode:
            from dinkster_values.timeline_video import timeline_plan as _tl_plan

            base_probe = mapping(_tl_plan(value)["probe"], "probe")
            timeline_facts = {
                **base_probe,
                **effective_video_facts(value),
                "audio": bool(_audio_count(value)),
            }
            timeline_stream = (
                timeline_facts,
                ((t, (duration, pixels)) for t, duration, pixels in temporal_timed_frames(value)),
                temporal_audio_frames(value, 0),
            )
        else:
            timeline_plan = _plan(value)
            timeline_facts = {
                **mapping(timeline_plan[0].value["probe"], "probe"),
                **effective_video_facts(value),
                "audio": bool(_audio_count(timeline_plan[0].value)),
            }
            timeline_stream = (
                timeline_facts,
                _video_frames(timeline_plan),
                _audio_frames(_plan(value, audio=True), 0),
            )
        probe = {**timeline_stream[0], "container": None, "video_codec": None, "pix_fmt": None}
    else:
        probe = mapping(value["probe"], "probe")
    gif_preview = browser_preview and probe["container"] == "gif"
    # Carry packet durations through the encoder, including the final hold.
    temporal_mode = temporal_mode or gif_preview
    kind = str(probe["container"] or "mp4") if container == "auto" else container
    name = (
        str(
            probe["video_codec"] or ("vp9" if probe["alpha"] else "av1")
            if kind == "webm"
            else probe["video_codec"] or "h264"
        )
        if codec == "auto"
        else codec
    )
    name = "hevc" if name == "h265" else name
    if source_components and (
        kind not in ("mp4", "mkv", "webm", "mov") or name not in ("h264", "av1", "prores")
    ):
        raise ValueError("source component encoding requires MP4/MKV/WebM/MOV and H.264/AV1/ProRes")
    if source_components and kind == "webm" and name != "av1":
        raise ValueError("WebM output requires the AV1 codec")
    from dinkster_values.video_codec import VIDEO_CONTAINERS, video_rendition_mime

    from .formats import format_diagnostic, save_video_frames

    requested = {"container": kind, "codec": name, "profile": profile, "audio_layout": audio_layout}
    if any(token in name or token in kind for token in ("{", "[", "\n")):
        raise ValueError("custom FFmpeg command JSON is refused")
    if name in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
        raise ValueError("NVENC is refused until a hardware-encoder policy exists")
    alpha, depth = bool(probe["alpha"]), int(cast(int, probe["bit_depth"]) or 8)
    if kind not in VIDEO_CONTAINERS:
        kind = "mkv"
    tags = metadata_tags(metadata)
    if audio_layout not in ("preserve", "mono", "stereo"):
        audio_layout = "preserve"
    if type(trim_to_audio) is not bool:
        raise ValueError("trim_to_audio must be boolean")
    if type(loop_count) is not int or not 0 <= loop_count <= 100:
        raise ValueError("loop_count must be a whole number in 0..100")
    if profile not in ("auto", "lt", "standard", "hq", "4444", "4444xq"):
        profile = "auto"
    if profile != "auto" and name != "prores":
        profile = "auto"
    if name not in (*_ENCODERS, "prores", "ffv1", "gif", "mjpeg", "png", "rawvideo"):
        name = "ffv1"
    if (
        alpha
        and not gif_preview
        and kind != "gif"
        and (
            name in ("h264", "hevc", "av1", "vp8", "mjpeg")
            or name == "vp9"
            and depth > 8
            or name == "prores"
            and profile not in ("auto", "4444", "4444xq")
        )
    ):
        # An alpha channel alone must not change an opaque clip's requested format.
        # Replay the bounded frame reader so a later translucent frame is not lost.
        with closing(iter_video_pixels(value)) as frames:
            alpha = any(
                pixels.shape[-1] == 4 and not np.all(pixels[..., 3] == 1) for _, pixels in frames
            )
    flatten_alpha = alpha and (
        gif_preview
        or name in ("hevc", "av1")
        or name == "prores"
        and profile in ("lt", "standard", "hq")
    )
    if flatten_alpha:
        alpha = False
    if bit_depth != "auto":
        if name == "ffv1":
            if bit_depth not in ("8", "16"):
                raise ValueError("FFV1 bit_depth must be 8 or 16")
        elif name in ("hevc", "av1"):
            if bit_depth not in ("8", "10"):
                raise ValueError("H.265 and AV1 bit_depth must be 8 or 10")
        else:
            raise ValueError("explicit bit_depth requires FFV1, H.265 or AV1")
        depth = int(bit_depth)
    complete_audio = value.get("complete_audio")
    audio_count = (
        _audio_count(value)
        if complete_audio is not None
        else int(bool(probe["audio"]))
        if timeline_stream
        else _audio_count(value)
    )
    if kind == "gif":
        if alpha or depth > 8 or audio_count or probe["transfer"] in (16, 18):
            kind, name = "mkv", "ffv1"
        else:
            return save_video_frames(
                value,
                destination,
                format="gif_ffmpeg",
                metadata=metadata,
                on_diagnostic=on_diagnostic,
                ping_pong=ping_pong,
            )
    if name == "prores":
        kind = "mov"
        if alpha and profile not in ("auto", "4444", "4444xq"):
            profile = "4444"
    elif name == "ffv1":
        kind = "mkv"
    if kind == "webm" and name not in ("av1", "vp9", "vp8"):
        kind = "mkv"
    if not source_components and (
        alpha
        and name not in ("vp9", "prores", "ffv1", "png", "rawvideo")
        or alpha
        and depth > 8
        and name == "vp9"
    ):
        kind, name, profile = "mkv", "ffv1", "auto"
    if kind != probe["container"] or name != probe["video_codec"]:
        with av.open(io.BytesIO(), "w", format=_CONTAINERS.get(kind, kind)) as candidate:
            if name not in candidate.supported_codecs:
                kind = "mkv"
    effective = {"container": kind, "codec": name, "profile": profile, "audio_layout": audio_layout}
    if requested != effective:
        format_diagnostic(requested, effective, on_diagnostic)
    mime = video_rendition_mime({"container": kind})
    mux_options = {"movflags": "use_metadata_tags"} if kind in ("mp4", "mov") else {}
    fragmented = browser_preview and not destination.seekable()
    if fragmented:
        mux_options.update(
            movflags="delay_moov+default_base_moof+skip_trailer+frag_keyframe",
            frag_duration="125000",
            flush_packets="1",
        )
    plan = [] if (timeline_stream is not None or temporal_mode) else _plan(value)
    _validate_concat(plan, video_only=complete_audio is not None)
    facts = temporal_video_facts(value) if temporal_mode else effective_video_facts(value)
    unchanged = (
        not temporal_mode
        and len(plan) == 1
        and plan[0].value is value
        and plan[0].start == 0
        and plan[0].duration == probe["duration"]
        and not plan[0].spatial
        and plan[0].samples is None
    )
    copy_requested = (
        crf is None and profile == "auto" and audio_layout == "preserve" and bit_depth == "auto"
    )
    copy_requested = (
        copy_requested
        and not trim_to_audio
        and not ping_pong
        and not loop_count
        and not flatten_alpha
    )
    audio_layout_unchanged = all(
        _encoding_audio_layout(track["layout"]) == track["layout"]
        for segment in plan
        for track in cast(list[Any], mapping(segment.value["probe"], "probe")["audio"])
    )
    audio_aligned = timeline_stream is None and all(
        mapping(track, "audio")["duration"] == probe["duration"]
        and mapping(track, "audio")["start_time"] == probe["start_time"]
        for track in cast(list[object], probe["audio"])
    )
    if (
        "source" in value
        and complete_audio is None
        and unchanged
        and probe["container"] != "mpegts"
        and audio_aligned
        and name == probe["video_codec"]
        and copy_requested
        and audio_layout_unchanged
    ):
        with open_video_source(video_source(value)) as handle:
            if kind == probe["container"] and not tags:
                progress.stage("Copying video")
                while chunk := handle.read(MEBIBYTE):
                    check_media_work()
                    destination.write(chunk)
                progress.stage("Finalizing video")
                return "." + kind, mime
            progress.stage("Remuxing video")
            with (
                open_video_container(handle) as source,
                av.open(
                    destination, "w", format=_CONTAINERS.get(kind, kind), options=mux_options
                ) as target,
            ):
                incoming, outgoing = source, cast(Any, target)
                outgoing.metadata.update(incoming.metadata)
                outgoing.metadata.update(tags)
                remux_streams(incoming, outgoing)
                progress.stage("Finalizing video")
                return "." + kind, mime
    copy_video = (
        copy_requested
        and name == probe["video_codec"]
        and timeline_stream is None
        and not temporal_mode
        and _copy_preflight(plan, video_only=complete_audio is not None)
    )
    if complete_audio is None and copy_video and audio_layout_unchanged:
        progress.stage("Remuxing video")
        with av.open(
            destination, "w", format=_CONTAINERS.get(kind, kind), options=mux_options
        ) as opened:
            output = cast(Any, opened)
            _copy_segments(plan, output, tags)
            progress.stage("Finalizing video")
        return "." + kind, mime
    uncertain_audio_end = False
    for segment in plan:
        if complete_audio is not None:
            break
        if "components" in segment.value:
            component = mapping(segment.value["components"], "components").get("audio")
            tracks = [effective_audio_facts(component)] if component is not None else []
            if tracks:
                if segment.duration is None and tracks[0]["frames"] is None:
                    raise ValueError("component AUDIO requires a finite AUDIO or VIDEO read bound")
                if trim_to_audio and not _exact_component_audio_length(component):
                    uncertain_audio_end = True
        else:
            tracks = cast(list[Any], mapping(segment.value["probe"], "probe")["audio"])
        for track in tracks:
            try:
                layout_name = _encoding_audio_layout(str(track["layout"]))
                if layout_name.endswith("c") and layout_name[:-1].isdigit():
                    raise ValueError("channel count does not declare speaker positions")
                channels = av.AudioLayout(layout_name).channels
                if len(channels) > 8:
                    raise ValueError("PyAV planar audio conversion exceeds eight channels")
                if audio_layout != "preserve" and any(c.name == "NONE" for c in channels):
                    raise ValueError("discrete downmix requires an explicit matrix")
            except ValueError as error:
                raise ValueError(
                    "PyAV cannot safely encode this discrete audio layout; preserve the "
                    "source bytes or apply an explicit canonical AUDIO channel_map matrix"
                ) from error
    if complete_audio is not None:
        layout_name = _encoding_audio_layout(str(effective_audio_facts(complete_audio)["layout"]))
        if layout_name.endswith("c") and layout_name[:-1].isdigit():
            raise ValueError("PyAV cannot safely encode this discrete audio layout")
    if uncertain_audio_end:
        if facts["duration"] is None:
            raise ValueError(
                "trim_to_audio with unproven component AUDIO coverage requires finite VIDEO"
            )
        format_diagnostic(
            {"trim_to_audio": True},
            {"trim_to_audio": False},
            on_diagnostic,
            reason="component_audio_endpoint_unproven",
        )
        trim_to_audio = False
    encoder = _ENCODERS.get(name, "prores_ks" if name == "prores" else name)
    formats: set[str]
    try:
        encoder_formats = av.Codec(encoder, "w").video_formats or ()
        formats = {item.name for item in encoder_formats}
    except UnknownCodecError:
        encoder_formats = ()
        formats = set()
    pixel_format = (
        "yuva420p" if alpha and not source_components else "yuv420p10le" if depth > 8 else "yuv420p"
    )
    if name == "prores":
        profile = ("4444" if alpha else "hq") if profile == "auto" else profile
        pixel_format = (
            "yuva444p10le"
            if alpha
            else "yuv444p10le"
            if profile in ("4444", "4444xq")
            else "yuv422p10le"
        )
    elif name == "ffv1":
        pixel_format = (
            ("rgba64le" if alpha else "rgb48le") if depth > 8 else "bgra" if alpha else "bgr0"
        )
    chroma = mapping(value.get("components", {}), "components").get("chroma_subsampling")
    if bit_depth != "auto" and name in ("hevc", "av1"):
        chroma = None
    if chroma is None and source_components and name == "prores":
        chroma = "444"
    if chroma is not None and name in (*_ENCODERS, "prores"):
        order = ("444", "422", "420")
        supported = {
            mode: [
                item
                for item in encoder_formats
                if item.name.startswith((f"yuv{mode}p", f"yuva{mode}p"))
                and item.name.endswith(("p", "le"))
            ]
            for mode in order
        }
        supported = {mode: items for mode, items in supported.items() if items}
        selected = min(supported, key=lambda mode: abs(order.index(mode) - order.index(chroma)))
        if selected != chroma:
            logging.warning(
                "%s does not support %s chroma; saving as %s", encoder, chroma, selected
            )
        candidates = supported[selected]
        save_alpha = alpha and any(item.name.startswith("yuva") for item in candidates)
        by_depth = {
            item.components[0].bits: item.name
            for item in candidates
            if item.name.startswith("yuva") == save_alpha
        }
        selected_depth = max((bits for bits in by_depth if bits <= depth), default=min(by_depth))
        pixel_format = by_depth[selected_depth]
    source_format = probe["pix_fmt"]
    if (
        codec == "auto"
        and bit_depth == "auto"
        and isinstance(source_format, str)
        and source_format in formats
        and (not alpha or any(c.is_alpha for c in av.VideoFormat(source_format).components))
    ):
        pixel_format = source_format
    pixel = av.VideoFormat(pixel_format)
    width, height = cast(int, facts["width"]), cast(int, facts["height"])
    if not source_components and (
        pixel_format not in formats
        or max((component.bits for component in pixel.components), default=0) < depth
        or (alpha and not any(component.is_alpha for component in pixel.components))
        or (pixel.chroma_width(2) == 1 and width % 2)
        or (pixel.chroma_height(2) == 1 and height % 2)
        or (name == "av1" and min(width, height) < 64)
    ):
        if name == "ffv1":
            raise ValueError("CPU FFV1 cannot retain source pixel format, depth, and alpha")
        format_diagnostic(effective, {"container": "mkv", "codec": "ffv1"}, on_diagnostic)
        return save_video_stream(
            value,
            destination,
            container="mkv",
            codec="ffv1",
            metadata=metadata,
            audio_layout=audio_layout,
            trim_to_audio=trim_to_audio,
            on_diagnostic=on_diagnostic,
            ping_pong=ping_pong,
            loop_count=loop_count,
        )
    limit = 51 if name in ("h264", "hevc") else 63
    if crf is not None and name not in _ENCODERS:
        format_diagnostic({"crf": crf}, {"crf": None, "codec": name}, on_diagnostic)
        crf = None
    if crf is not None and (
        type(crf) not in (int, float) or not 0 <= crf <= limit or not math.isfinite(crf)
    ):
        raise ValueError(f"crf must be a finite number in 0..{limit}")
    rate = cast("Fraction | None", facts["fps"])
    if rate is None:
        if temporal_mode:
            rate = Fraction(30)
        else:
            raise ValueError("encoding requires a known frame rate")
    if source_components:
        rate = Fraction(round(rate * 1000), 1000)
    audio_plan = [] if (timeline_stream is not None or temporal_mode) else _plan(value, audio=True)
    audio_duration = cast("Fraction | None", facts["duration"])
    spatial_converter = deferred_frame_converter(value, browser_preview=browser_preview)
    if temporal_mode and audio_count:
        _, audio_duration = _measure_clip_span(value)
    if source_components:
        audio_duration = Fraction(cast(int, facts["frame_count"]), rate)
        audio_plan = [replace(plan[0], duration=audio_duration)]
    color = {key: probe[key] for key in _COLOR_KEYS}
    if "components" in value and all(
        color[key] == 2 for key in ("primaries", "transfer", "matrix")
    ):
        color.update(primaries=1, transfer=1, matrix=1, range=1)
    if pixel.is_rgb:
        color.update(matrix=0, range=2)
    elif color["matrix"] == 0:
        color["matrix"] = _MATRIX_FOR_PRIMARIES.get(cast(int, color["primaries"]), 2)
    if name == "prores":
        # ProRes writes limited-range YUV, including when the source is full-range RGB.
        color["range"] = 1
    destination_matrix = 0 if pixel.is_rgb else color["matrix"] if color["matrix"] != 2 else 5
    destination_range = color["range"] or 1
    with (
        av.open(
            destination, "w", format=_CONTAINERS.get(kind, kind), options=mux_options
        ) as opened,
        ExitStack() as readers,
    ):
        output = cast(Any, opened)
        output.metadata.update(tags)
        if copy_video:
            packets = readers.enter_context(
                closing(_copy_packets(plan, output, tags, video_only=True))
            )
            first_packet = next(packets)
            video = first_packet[1].stream
            video_items = itertools.chain([first_packet], packets)
        else:
            video = output.add_stream(encoder, rate=rate)
            video.width, video.height = facts["width"], facts["height"]
            video.pix_fmt = pixel_format
            if not source_components:
                video.codec_context.thread_count = _video_thread_count()
                video.codec_context.max_b_frames = 0
                video.codec_context.time_base = Fraction(1, 1_000_000)
            for key, attr in zip(
                _COLOR_KEYS,
                ("color_primaries", "color_trc", "colorspace", "color_range"),
                strict=True,
            ):
                setattr(video.codec_context, attr, color[key])
            if pixel.is_rgb:
                video.codec_context.colorspace, video.codec_context.color_range = 0, 2
            default_crf = 23
            if source_components or name in ("h264", "av1"):
                default_crf = 24 if name == "av1" else 18
            video.options = (
                {"crf": str(crf if crf is not None else default_crf)} if name in _ENCODERS else {}
            )
            if fragmented:
                video.options.update(tune="zerolatency", preset="veryfast")
                video.gop_size = 24
            if source_components:
                if name == "h264" and preset is not None:
                    video.options["preset"] = preset
                if name == "av1" and crf == 0:
                    video.options = {"svtav1-params": "lossless=1"}
            elif name == "hevc":
                video.codec_context.codec_tag = "hvc1"
                video.options.update(
                    {
                        "preset": "medium",
                        "tune": "zerolatency",
                        "x265-params": "log-level=error",
                    }
                )
            elif name == "prores":
                video.options = {"profile": profile, "alpha_bits": "16"}
            elif name == "ffv1":
                video.options = {
                    "level": "3",
                    "coder": "1",
                    "context": "1",
                    "slicecrc": "1",
                    "slices": "16",
                }
                video.gop_size = 1
            elif name in ("vp8", "vp9"):
                video.options["lag-in-frames"] = "0"
            elif name == "av1":
                parameters = "crf=0" if crf == 0 else ""
                video.options.update(
                    {"preset": "8", **({"svtav1-params": parameters} if parameters else {})}
                )
            video_items = readers.enter_context(
                closing(
                    timeline_stream[1]
                    if timeline_stream
                    else temporal_encode_frames(value, spatial_converter)
                    if temporal_mode
                    else (
                        (t, spatial_converter(frame))
                        for t, frame in _video_frames(plan, transform_pixels=False)
                    )
                    if spatial_converter is not None
                    else _video_frames(plan)
                )
            )
            if ping_pong or loop_count:
                video_items = readers.enter_context(
                    closing(
                        _repeat_frames(
                            video_items,
                            rate,
                            depth,
                            alpha or flatten_alpha,
                            ping_pong=ping_pong,
                            loop_count=loop_count,
                        )
                    )
                )
        streams = [video]
        iterators: list[Iterator[tuple[Fraction, object]]] = [video_items]
        resamplers: list[Any] = [None]
        for index in range(audio_count):
            decoded_audio = readers.enter_context(
                closing(
                    temporal_audio_frames(value, index)
                    if complete_audio is not None
                    else timeline_stream[2]
                    if timeline_stream
                    else temporal_audio_frames(value, index)
                    if temporal_mode
                    else _audio_frames(audio_plan, index)
                )
            )
            iterator = readers.enter_context(
                closing(
                    _fit_audio(
                        decoded_audio,
                        audio_duration,
                        pad=not trim_to_audio and not source_components,
                    )
                )
            )
            try:
                first = next(iterator)
            except StopIteration:
                if trim_to_audio:
                    raise ValueError("audio selection contains no samples") from None
                continue
            frame = first[1]
            layout = frame.layout.name if audio_layout == "preserve" else audio_layout
            if audio_layout == "preserve" and complete_audio is None and "source" in value:
                layout = cast(
                    str, mapping(cast(list[object], probe["audio"])[index], "audio")["layout"]
                )
            layout = _encoding_audio_layout(layout)
            audio_encoder = (
                "libopus"
                if kind == "webm"
                else "flac"
                if name == "ffv1"
                else "pcm_s16le"
                if name == "prores"
                else "aac"
            )
            try:
                if any(channel.name == "NONE" for channel in av.AudioLayout(layout).channels):
                    raise ValueError(
                        "discrete channels require a PCM container without speaker labels"
                    )
                candidate_audio = cast(Any, av.CodecContext.create(audio_encoder, "w"))
                candidate_audio.sample_rate = 48_000 if kind == "webm" else frame.sample_rate
                candidate_audio.layout = layout
                audio_formats = av.Codec(audio_encoder, "w").audio_formats
                assert audio_formats
                candidate_audio.format = audio_formats[0]
                candidate_audio.open()
            except (ValueError, FFmpegError):
                if source_components:
                    raise
                format_diagnostic(
                    {
                        "container": kind,
                        "codec": name,
                        "audio_codec": audio_encoder,
                        "layout": layout,
                    },
                    {
                        "container": "mkv",
                        "codec": name if kind == "mkv" else "ffv1",
                        "audio_codec": "pcm_f32le",
                        "layout": layout,
                    },
                    on_diagnostic,
                )
                if kind != "mkv":
                    return save_video_stream(
                        value,
                        destination,
                        container="mkv",
                        codec="ffv1",
                        metadata=metadata,
                        audio_layout=audio_layout,
                        trim_to_audio=trim_to_audio,
                        on_diagnostic=on_diagnostic,
                        ping_pong=ping_pong,
                        loop_count=loop_count,
                    )
                audio_encoder = "pcm_f32le"
            audio = output.add_stream(
                audio_encoder,
                rate=48_000 if kind == "webm" else frame.sample_rate,
            )
            audio.layout = layout
            if not source_components:
                audio.codec_context.thread_count = _video_thread_count()
            streams.append(audio)
            iterators.append(itertools.chain([first], iterator))
            resamplers.append(
                av.AudioResampler(
                    format=audio.codec_context.format.name,
                    layout=cast(Any, audio.layout).name,
                    rate=audio.rate,
                )
            )
        _set_movie_timescale(output)
        frame_intervals: dict[Fraction, Fraction] = {}

        def mux_packet(index: int, packet: Any) -> None:
            if index == 0 and packet.pts is not None and packet.time_base is not None:
                duration = frame_intervals.pop(Fraction(packet.pts) * packet.time_base, None)
                if duration is not None:
                    packet.duration = max(1, round(duration / packet.time_base))
            output.mux(packet)

        queue: list[tuple[Fraction, int, object]] = []
        progress.stage("Remuxing video" if copy_video else "Encoding video")
        if not trim_to_audio and facts.get("frame_count_kind") == "header":
            count = cast(int, facts["frame_count"])
            progress.total = (count + (max(0, count - 2) if ping_pong else 0)) * (loop_count + 1)
        for index, iterator in enumerate(iterators):
            item = next(iterator, None)
            if item is not None:
                heapq.heappush(queue, (item[0], index, item[1]))
        video_frames = 0
        stop_at: Fraction | None = None
        while queue:
            check_media_work()
            t, index, item = heapq.heappop(queue)
            if stop_at is not None and t >= stop_at:
                continue
            interval: Fraction | None = None
            if index == 0 and temporal_mode:
                interval, item = cast(tuple[Fraction | None, object], item)
            if index == 0:
                video_frames += 1
            if index == 0 and copy_video:
                output.mux(item)
                following = next(iterators[index], None)
                if following is not None:
                    heapq.heappush(queue, (following[0], index, following[1]))
                continue
            if index == 0 and flatten_alpha:
                source_item = cast(Any, item)
                samples = cast(
                    np.ndarray,
                    image_input(cast(np.ndarray, item))
                    if isinstance(source_item, np.ndarray)
                    else image_input(
                        _pixels(
                            source_item,
                            depth,
                            any(c.is_alpha for c in source_item.format.components),
                        )
                    ),
                )
                if samples.shape[-1] == 4:
                    item = (
                        samples[..., :3]
                        if media_semantics(cast(object, source_item)).get("alpha")
                        == "premultiplied"
                        else samples[..., :3] * samples[..., 3:]
                    )
            if index == 0 and source_components:
                if isinstance(item, np.ndarray):
                    samples = cast(np.ndarray, item)
                    if not np.issubdtype(samples.dtype, np.floating):
                        samples = cast(np.ndarray, image_input(samples))
                    save_alpha = any(component.is_alpha for component in pixel.components)
                    if not save_alpha:
                        samples = samples[..., :3]
                    if pixel.components[0].bits > 8:
                        pixels = np.rint(
                            np.clip(samples.astype(np.float32) * 65535, 0, 65535)
                        ).astype("<u2")
                        frame = av.VideoFrame.from_ndarray(
                            pixels, format="rgba64le" if save_alpha else "rgb48le"
                        )
                    else:
                        pixels = np.rint(np.clip(samples * 255, 0, 255)).astype(np.uint8)
                        frame = av.VideoFrame.from_ndarray(
                            pixels, format="rgba" if save_alpha else "rgb24"
                        )
                else:
                    frame = cast(Any, item)
                frame = frame.reformat(
                    format=pixel_format, dst_colorspace=cast(int, destination_matrix)
                )
                for key, attr in zip(
                    _COLOR_KEYS,
                    ("color_primaries", "color_trc", "colorspace", "color_range"),
                    strict=True,
                ):
                    setattr(frame, attr, color[key])
            else:
                frame = (
                    _encoder_frame(cast(np.ndarray, item), depth)
                    if isinstance(item, np.ndarray)
                    else cast(Any, item)
                )
            frame = cast(Any, frame)
            if index and _encoding_audio_layout(frame.layout.name) != frame.layout.name:
                # Declare the pair before resampling so no speaker matrix mixes its samples.
                sample_rate = frame.sample_rate
                frame = cast(
                    Any,
                    av.AudioFrame.from_ndarray(
                        frame.to_ndarray(), format=frame.format.name, layout="stereo"
                    ),
                )
                frame.sample_rate = sample_rate
            if index == 0 and not source_components:
                coverage = _alpha_pixels(frame) if alpha and pixel.is_planar else None
                frame = frame.reformat(
                    format=pixel_format,
                    src_colorspace=frame.colorspace if frame.colorspace not in (0, 2) else 5,
                    dst_colorspace=cast(int, destination_matrix),
                    src_color_range=2 if frame.format.is_rgb else frame.color_range or 1,
                    dst_color_range=cast(int, destination_range),
                )
                if coverage is not None:
                    component = next(c for c in pixel.components if c.is_alpha)
                    plane = frame.planes[component.plane]
                    dtype = np.dtype("u1" if component.bits <= 8 else "<u2")
                    samples = np.zeros((plane.height, plane.line_size // dtype.itemsize), dtype)
                    samples[:, : frame.width] = np.rint(coverage * (2**component.bits - 1))
                    plane.update(samples.tobytes())
            if index or not source_components or ping_pong or loop_count:
                frame.time_base = (
                    Fraction(1, 1_000_000) if index == 0 else Fraction(1, frame.sample_rate)
                )
                # Hold the first picture from zero instead of muxing a leading empty edit.
                # Browsers otherwise subtract that gap from the playable video timeline.
                frame.pts = (
                    0
                    if browser_preview and index == 0 and video_frames == 1
                    else round(t / frame.time_base)
                )
                if index == 0 and interval is not None:
                    frame_intervals[Fraction(frame.pts) * frame.time_base] = interval
            # Firefox needs a random access point after the fragment with AAC priming.
            if fragmented and index == 0 and video_frames == 2 and len(streams) > 1:
                frame.pict_type = PictureType.I
            frames = [frame] if index == 0 else resamplers[index].resample(frame)
            for converted in frames:
                for packet in streams[index].encode(converted):
                    mux_packet(index, packet)
            if index == 0:
                progress.encoded(video_frames, frame)
            following = next(iterators[index], None)
            if following is not None:
                heapq.heappush(queue, (following[0], index, following[1]))
            elif index and trim_to_audio:
                audio_end = t + Fraction(frame.samples, frame.sample_rate)
                stop_at = min(stop_at, audio_end) if stop_at is not None else audio_end
        if not video_frames:
            raise ValueError("video selection contains no frames")
        progress.stage("Finalizing video", 0 if copy_video else video_frames)
        for index, stream in enumerate(streams):
            if index == 0 and copy_video:
                continue
            if index:
                for frame in resamplers[index].resample(None):
                    for packet in stream.encode(frame):
                        output.mux(packet)
            for packet in stream.encode():
                check_media_work()
                mux_packet(index, packet)
    if flatten_alpha and on_diagnostic is not None:
        on_diagnostic(
            {
                "code": "transparency_over_black",
                "message": "See-through parts were saved over black in the chosen format.",
            }
        )
    return "." + kind, mime
