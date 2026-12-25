"""Digest-addressed media thumbnails shared by the engine and always-on process.

Media dependencies load on demand, never when the library helper starts.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from dinkster_store.primitives import open_read, read_bytes

from .asset_identity import digest_bytes, new_hasher
from .video_cache import VideoCache

if TYPE_CHECKING:
    from dinkster_values.registry import Rendition
    from PIL import Image

PREVIEW_EDGE = 512
PREVIEW_MEDIA_TYPE = "image/webp"
THUMBNAIL_SIZES = (128, 256, 512)
THUMBNAIL_VERSION = "media-v2"


class ContentMismatch(Exception):
    """The stored bytes no longer hash to their digest."""


class ThumbnailUnavailable(Exception):
    """The asset cannot be drawn by the installed media renderers."""


@dataclass(frozen=True)
class Thumbnail:
    image: bytes
    duration: float | None = None
    peaks: tuple[tuple[float, float], ...] | None = None
    #: The drawn source's width and height in pixels, for an image or video.
    source_size: tuple[int, int] | None = None

    @property
    def media_type(self) -> str:
        return "application/json" if self.peaks is not None else PREVIEW_MEDIA_TYPE

    @property
    def body(self) -> bytes:
        if self.peaks is None:
            return self.image
        return json.dumps(
            {"duration": self.duration, "peaks": self.peaks},
            separators=(",", ":"),
            allow_nan=False,
        ).encode()


@dataclass
class _VerifiedSource:
    path: Path
    digest: str
    size: int
    fingerprint: tuple[int, int, int, int, int] | None = None

    def open(self) -> BinaryIO:
        handle = open_read(self.path, "rb")
        if self.fingerprint is not None:
            try:
                if _stat_fingerprint(os.fstat(handle.fileno())) != self.fingerprint:
                    raise ContentMismatch(self.digest)
            except BaseException:
                handle.close()
                raise
        return handle

    def to_wire(self) -> dict[str, object]:
        return {"digest": self.digest, "size": self.size}


_cache: OrderedDict[tuple[str, int, str], Thumbnail] = OrderedDict()
_cache_lock = Lock()
_verified_stats: OrderedDict[tuple[int, int, int, int, int], str] = OrderedDict()
_verified_stats_lock = Lock()
_VERIFIED_STATS_LIMIT = 4096


def _reset_verified_stats_after_fork() -> None:
    global _verified_stats_lock
    _verified_stats_lock = Lock()
    _verified_stats.clear()


_register_at_fork = getattr(os, "register_at_fork", None)
if _register_at_fork is not None:
    _register_at_fork(after_in_child=_reset_verified_stats_after_fork)


def _stat_fingerprint(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _verify_file_identity(
    path: Path, digest: str, check: Callable[[], None] | None = None
) -> tuple[int, tuple[int, int, int, int, int] | None]:
    """Verify path holds digest, reusing POSIX descriptor fingerprints without /tmp copies."""
    with open_read(path, "rb") as handle:
        st = os.fstat(handle.fileno())
        fp = _stat_fingerprint(st)
        can_cache = os.name == "posix" and st.st_dev != 0 and st.st_ino != 0
        actual: str | None = None
        if can_cache:
            with _verified_stats_lock:
                actual = _verified_stats.get(fp)
                if actual is not None:
                    _verified_stats.move_to_end(fp)
        if actual is None:
            hasher = new_hasher()
            while chunk := handle.read(1024 * 1024):
                if check is not None:
                    check()
                hasher.update(chunk)
            after_fp = _stat_fingerprint(os.fstat(handle.fileno()))
            if after_fp != fp:
                raise ContentMismatch(digest)
            actual = "blake3:" + hasher.hexdigest()
            if can_cache:
                with _verified_stats_lock:
                    _verified_stats[after_fp] = actual
                    _verified_stats.move_to_end(after_fp)
                    while len(_verified_stats) > _VERIFIED_STATS_LIMIT:
                        _verified_stats.popitem(last=False)
        if actual != digest:
            raise ContentMismatch(digest)
        return st.st_size, (fp if can_cache else None)


def file_available(path: Path, digest: str) -> bool:
    """Check the same local bytes as a preview without decoding the media."""
    try:
        _verify_file_identity(path, digest)
    except (OSError, ContentMismatch):
        return False
    return True


def thumbnail_etag(digest: str, size: int, *, preview: bool = False) -> str:
    representation = "preview" if preview else "thumbnail"
    return f'"{digest}-{representation}-{size}-{THUMBNAIL_VERSION}"'


def _webp(image: bytes | Image.Image, size: int) -> bytes:
    from PIL import Image

    if isinstance(image, bytes):
        with Image.open(io.BytesIO(image)) as frame:
            return _webp(frame, size)
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, "WEBP", quality=82)
    return out.getvalue()


def _render(source: _VerifiedSource, size: int) -> Thumbnail:
    from dinkster_values.image_codec import decode_image_file, render_image_png
    from dinkster_values.image_limits import check_gif_decode_budget
    from dinkster_values.registry import RenditionUnavailable
    from PIL import Image

    try:
        with source.open() as handle:
            check_gif_decode_budget(handle)
    except ValueError as error:
        raise ThumbnailUnavailable(str(error)) from error
    try:
        with source.open() as handle, Image.open(handle):
            pass
    except (OSError, ValueError, Image.DecompressionBombError):
        pass
    else:
        try:
            with source.open() as handle, Image.open(handle) as frame:
                ordinary = frame.format == "JPEG"
                if frame.format == "PNG":
                    # IHDR bit depth: Pillow also exposes 16-bit RGB as RGB.
                    handle.seek(24)
                    ordinary = handle.read(1) == b"\x08"
                if ordinary and frame.mode == "RGB":
                    # PNG metadata can follow the pixels, so check after loading.
                    frame.load()
                    if (
                        not frame.getexif()
                        and not frame.info.get("icc_profile")
                        and "transparency" not in frame.info
                    ):
                        # The normal codec preserves these 8-bit RGB samples unchanged.
                        source_size = frame.size
                        return Thumbnail(_webp(frame, size), source_size=source_size)
            pixels = cast("Any", decode_image_file(source))
            return Thumbnail(
                _webp(render_image_png(pixels), size),
                source_size=(int(pixels.shape[-2]), int(pixels.shape[-3])),
            )
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ThumbnailUnavailable("this image cannot be drawn") from error

    from dinkster_values.video_codec import video_from_source

    try:
        video = video_from_source(source, preview_packets=0)
    except ImportError as error:
        raise ThumbnailUnavailable("the media thumbnail decoder is unavailable") from error
    except (OSError, ValueError):
        video = None
    if video is not None:
        try:
            from dinkster_values.video_edits import effective_video_facts
            from dinkster_video_runtime import iter_video_pixels

            facts = effective_video_facts(video)
            duration = facts["duration"]
            with closing(iter_video_pixels(video)) as frames:
                _, frame = next(frames)
                return Thumbnail(
                    _webp(render_image_png(frame), size),
                    float(cast(Fraction, duration)) if duration is not None else None,
                    source_size=(cast(int, facts["width"]), cast(int, facts["height"])),
                )
        except ImportError as error:
            raise ThumbnailUnavailable("the video thumbnail runtime is unavailable") from error
        except (OSError, ValueError, StopIteration) as error:
            raise ThumbnailUnavailable("this video cannot be drawn") from error

    try:
        from dinkster_values.audio_codec import audio_waveform_peaks, render_audio_waveform
        from dinkster_values.audio_lazy import audio_from_source, effective_audio_facts

        audio = audio_from_source(source)
        duration = effective_audio_facts(audio)["duration"]
        if duration is None:
            raise ThumbnailUnavailable("this audio's duration is unavailable")
        peaks = tuple(audio_waveform_peaks(audio, size))
        image = render_audio_waveform(audio, {"waveform": f"{size}x{size // 4}", "batch": "0"})
        return Thumbnail(_webp(image, size), float(duration), peaks)
    except (ImportError, OSError, ValueError, RenditionUnavailable) as error:
        raise ThumbnailUnavailable("this asset has no drawable image, video or audio") from error


@contextmanager
def _verified_snapshot(
    path: Path, digest: str, check: Callable[[], None] | None = None
) -> Generator[_VerifiedSource]:
    size, fp = _verify_file_identity(path, digest, check)
    if fp is not None:
        yield _VerifiedSource(path, digest, size, fp)
        return
    with tempfile.TemporaryDirectory(prefix="dinkster-thumbnail-") as directory:
        snapshot = Path(directory) / "asset"
        hasher = new_hasher()
        length = 0
        with open_read(path, "rb") as original, snapshot.open("wb") as target:
            while chunk := original.read(1024 * 1024):
                if check is not None:
                    check()
                hasher.update(chunk)
                target.write(chunk)
                length += len(chunk)
        if "blake3:" + hasher.hexdigest() != digest:
            raise ContentMismatch(digest)
        yield _VerifiedSource(snapshot, digest, length)


def file_video_rendition(
    path: Path,
    digest: str,
    cache_root: Path,
    frame: str | None = None,
    edits: Sequence[Mapping[str, object]] = (),
    *,
    offset: int = 0,
    source_frame: bool = False,
    emit: Callable[[bytes], None] | None = None,
) -> Rendition:
    """Retain browser pictures without executing a graph or changing source bytes."""
    from dinkster_values import MEDIA_MAX_BATCH, edit_video
    from dinkster_values.media_work import check_media_work
    from dinkster_values.registry import Rendition
    from dinkster_values.video_codec import video_from_source
    from dinkster_video_runtime.renditions import (
        PREVIEW_SECONDS,
        cached_frame_offset,
        render_frame,
        render_preview,
        render_source_frame,
    )

    key = "preview" if frame is None else f"frame-{frame}"
    if offset:
        key += f"-by{offset}"
    if emit is not None:
        key = "fragmented"
    cache = VideoCache(cache_root, digest, edits)
    with cache.producer(key):
        cached = None if source_frame else cache.read(key)
        if cached is None and frame is not None and not source_frame:
            cached = cached_frame_offset(frame, offset, lambda index: cache.read(f"frame-{index}"))
        if cached is not None:
            _verify_file_identity(path, digest, check_media_work)
            return cached
        with _verified_snapshot(path, digest, check_media_work) as source:
            # Only ordinal sampling needs a count before decoding starts.
            budget = MEDIA_MAX_BATCH if any("frames" in edit for edit in edits) else 0
            value = video_from_source(source, preview_packets=budget)
            for edit in edits:
                value = edit_video(value, edit)
            if frame is None:
                # Playback uses the existing bounded rendition; frame navigation
                # remains independent and can inspect the entire source.
                value = edit_video(value, {"trim": {"duration": PREVIEW_SECONDS}})
                result = Rendition("preview", "video/mp4", render_preview(value, emit=emit))
            elif source_frame:
                # Inspection reads must neither consume nor replace bounded strip pictures.
                return render_source_frame(value, {"frame": frame, "offset": str(offset)})
            else:
                result = render_frame(value, {"frame": frame, "offset": str(offset)})
        check_media_work()
        cache.store(key, result)
        return result


def completed_playback(
    path: Path,
    digest: str,
    cache_root: Path,
    edits: Sequence[Mapping[str, object]],
    playback: str | None,
) -> tuple[str, bytes] | None:
    """Resolve only completed video. Never start an encode for a range probe."""
    from dinkster_values.registry import Rendition, RenditionUnavailable
    from dinkster_video_runtime.renditions import index_preview

    cache = VideoCache(cache_root, digest, edits)
    if not edits:
        cached = cache.read("preview")
        if cached is None or len(cached.data) >= path.stat().st_size:
            return None
        _verify_file_identity(path, digest)
        identity = "preview-" + digest_bytes(cached.data)[7:]
        return (identity, cached.data) if playback in ("smaller", identity) else None
    with cache.producer("indexed"):
        for key in ("indexed", "preview"):
            if playback is not None and not playback.startswith(key + "-"):
                continue
            cached = cache.read(key)
            if cached is not None:
                _verify_file_identity(path, digest)
                identity = key + "-" + digest_bytes(cached.data)[7:]
                if playback is None or playback == identity:
                    return identity, cached.data
        if playback is not None:
            return None
        fragments = cache.read("fragmented")
        if fragments is None:
            return None
        _verify_file_identity(path, digest)
        try:
            with tempfile.TemporaryDirectory(prefix="dinkster-video-") as directory:
                target = Path(directory) / "preview.mp4"
                index_preview(fragments.data, target)
                data = read_bytes(target)
        except (OSError, ValueError, RenditionUnavailable):
            return None
        if not cache.store("indexed", Rendition("preview", "video/mp4", data)):
            return None
        return "indexed-" + digest_bytes(data)[7:], data


def file_thumbnail(path: Path, digest: str, size: int = 256) -> Thumbnail:
    """Verify a bounded-memory snapshot before rendering or reusing immutable bytes."""
    if size not in THUMBNAIL_SIZES:
        raise ValueError("thumbnail size must be 128, 256 or 512")
    key = (digest, size, THUMBNAIL_VERSION)
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
    if cached is not None:
        _verify_file_identity(path, digest)
        return cached
    # Decode the verified snapshot, not a reopened pathname that could have changed.
    with _verified_snapshot(path, digest) as source:
        with _cache_lock:
            cached = _cache.get(key)
            if cached is not None:
                _cache.move_to_end(key)
                return cached
        result = _render(source, size)
    with _cache_lock:
        _cache[key] = result
        _cache.move_to_end(key)
        while len(_cache) > 128:
            _cache.popitem(last=False)
    return result
