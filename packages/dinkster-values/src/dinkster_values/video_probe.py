"""Source-only VIDEO facts, with optional exact decoded frame counts."""

from __future__ import annotations

import io
import math
import mmap
import struct
from collections.abc import Generator
from contextlib import ExitStack, closing, contextmanager
from fractions import Fraction
from tempfile import SpooledTemporaryFile
from typing import Any, BinaryIO, Protocol, cast

from .image_limits import check_gif_decode_budget
from .limits import VIDEO_DECODE_WORKING_SET_LIMIT_BYTES
from .media_containers import (
    GIF_DEFAULT_DELAY,
    MediaBuffer,
    bmff_boxes,
    ebml_elements,
    gif_source_frames,
    transport_packet_size,
)
from .media_work import check_media_work
from .transport_stream import transport_packets


class VideoSource(Protocol):
    def open(self) -> BinaryIO: ...


@contextmanager
def open_video_source(source: bytes | VideoSource | BinaryIO) -> Generator[BinaryIO]:
    if hasattr(source, "read"):
        handle = cast(BinaryIO, source)
        handle.seek(0)
        check_gif_decode_budget(
            handle, max_working_set_bytes=VIDEO_DECODE_WORKING_SET_LIMIT_BYTES // 2
        )
        yield handle
        return
    opened = io.BytesIO(source) if isinstance(source, bytes) else cast(VideoSource, source).open()
    with opened as handle:
        check_gif_decode_budget(
            handle, max_working_set_bytes=VIDEO_DECODE_WORKING_SET_LIMIT_BYTES // 2
        )
        yield handle


@contextmanager
def open_video_container(handle: BinaryIO) -> Generator[Any]:
    """Use one GIF delay policy for probing, preview and execution decoders."""
    import av

    position = handle.tell()
    try:
        handle.seek(0)
        gif = handle.read(6) in (b"GIF87a", b"GIF89a")
    finally:
        handle.seek(position)
    options = {"min_delay": "1", "default_delay": str(GIF_DEFAULT_DELAY)} if gif else {}
    with ExitStack() as stack:
        decoder_source = handle
        controls: list[tuple[int, bytes]] = []
        if gif:
            gif_source_frames(handle, timing_controls=controls)
        if controls:
            # Keep the immutable source intact and bound encoded-copy memory as well as pixels.
            normalized = stack.enter_context(SpooledTemporaryFile(max_size=1024 * 1024))
            handle.seek(0)
            for offset, control in controls:
                while handle.tell() < offset:
                    check_media_work()
                    normalized.write(handle.read(min(65536, offset - handle.tell())))
                normalized.write(control)
            while chunk := handle.read(65536):
                check_media_work()
                normalized.write(chunk)
            normalized.seek(0)
            decoder_source = normalized
        with closing(av.open(decoder_source, mode="r", options=options)) as container:
            yield container


def _matrix_rotation(matrix: tuple[int, ...]) -> float:
    a, b, _, c, d, *_ = matrix
    sx, sy = math.hypot(a, c), math.hypot(b, d)
    if not sx or not sy:
        raise ValueError("singular video display matrix")
    rotation = -math.degrees(math.atan2(b / sy, a / sx))
    return 0.0 if rotation == 0 else rotation


def _bmff_rotation(data: MediaBuffer, track_id: int) -> float:
    for kind, movie_start, movie_end in bmff_boxes(data, 0, len(data)):
        if kind != b"moov":
            continue
        for kind, track_start, track_end in bmff_boxes(data, movie_start, movie_end):
            if kind != b"trak":
                continue
            for kind, start, end in bmff_boxes(data, track_start, track_end):
                if kind != b"tkhd":
                    continue
                if end - start < 84 or data[start] not in (0, 1):
                    raise ValueError("invalid video track header")
                extra = 12 if data[start] == 1 else 0
                if end - start < 84 + extra:
                    raise ValueError("truncated video track header")
                if struct.unpack_from(">I", data, start + 12 + (8 if extra else 0))[0] == track_id:
                    return _matrix_rotation(struct.unpack_from(">9i", data, start + 40 + extra))
    raise ValueError("video track has no display matrix header")


def _ebml_float(data: MediaBuffer, start: int, end: int) -> float:
    if end - start not in (4, 8):
        raise ValueError("invalid video projection float")
    result: float = struct.unpack_from(">f" if end - start == 4 else ">d", data, start)[0]
    if not math.isfinite(result):
        raise ValueError("video projection angles must be finite")
    return result


def _matroska_rotation(data: MediaBuffer, video_index: int) -> float:
    """Select accepted video TrackEntries in demuxer order, not AVStream.id."""
    ordinal = 0
    for kind, segment_start, segment_end in ebml_elements(data, 0, len(data)):
        if kind != 0x18538067:
            continue
        for kind, tracks_start, tracks_end in ebml_elements(data, segment_start, segment_end):
            if kind != 0x1654AE6B:
                continue
            for kind, start, end in ebml_elements(data, tracks_start, tracks_end):
                if kind != 0xAE:
                    continue
                fields = ebml_elements(data, start, end)
                types = [int.from_bytes(data[s:e], "big") for k, s, e in fields if k == 0x83]
                codecs = [data[s:e] for k, s, e in fields if k == 0x86 and e - s <= 64]
                if types != [1] or len(codecs) != 1 or not codecs[0].startswith(b"V_"):
                    continue
                if ordinal != video_index:
                    ordinal += 1
                    continue
                for kind, video_start, video_end in fields:
                    if kind != 0xE0:
                        continue
                    for kind, start, end in ebml_elements(data, video_start, video_end):
                        if kind != 0x7670:
                            continue
                        projection = dict[int, float]()
                        for k, s, e in ebml_elements(data, start, end):
                            if k == 0x7671:
                                projection[k] = int.from_bytes(data[s:e], "big")
                            elif k in (0x7673, 0x7674, 0x7675):
                                projection[k] = _ebml_float(data, s, e)
                        if projection.get(0x7671, 0) != 0 or projection.get(0x7674, 0) != 0:
                            return 0.0
                        yaw = projection.get(0x7673, 0)
                        if yaw not in (0, 180, -180):
                            return 0.0
                        return projection.get(0x7675, 0)
                return 0.0
    raise ValueError("video stream has no matching Matroska track")


def _container_facts(data: MediaBuffer, format_name: str, track_id: int) -> tuple[str, float]:
    if "mov" in format_name.split(","):
        brands = [
            data[s : s + 4]
            for k, s, e in bmff_boxes(data, 0, len(data))
            if k == b"ftyp" and e - s >= 8
        ]
        container = "mov" if not brands or brands[0] == b"qt  " else "mp4"
        return container, _bmff_rotation(data, track_id)
    if "matroska" in format_name.split(","):
        header = ebml_elements(data, 0, len(data))[0]
        if header[0] != 0x1A45DFA3:
            raise ValueError("Matroska source has no EBML header")
        types = [
            data[s:e].split(b"\x00", 1)[0]
            for k, s, e in ebml_elements(data, header[1], header[2])
            if k == 0x4282 and e - s <= 32
        ]
        if types not in ([b"webm"], [b"matroska"]):
            raise ValueError("unsupported EBML document type")
        return "webm" if types == [b"webm"] else "mkv", _matroska_rotation(data, 0)
    if format_name == "avi" and data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "avi", 0.0
    if format_name == "gif" and data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif", 0.0
    if format_name == "mpegts" and transport_packet_size(data):
        return "mpegts", 0.0
    raise ValueError(
        "unsupported video container; expected mp4, mkv, mov, webm, avi, gif, or mpegts"
    )


def _stream_seconds(stream: Any, field: str) -> Fraction | None:
    value = getattr(stream, field)
    return Fraction(value) * stream.time_base if value is not None and stream.time_base else None


def color_space_label(transfer: int) -> str:
    return {1: "sRGB", 13: "sRGB", 18: "HDR", 16: "HDR PQ"}.get(transfer, "unknown")


def _constant_bmff_clock(data: MediaBuffer, track_id: int, probe: dict[str, object]) -> bool:
    """Prove a uniform presentation clock from sample tables, without reading packets."""
    for kind, movie_start, movie_end in bmff_boxes(data, 0, len(data)):
        if kind != b"moov":
            continue
        for kind, start, end in bmff_boxes(data, movie_start, movie_end):
            if kind != b"trak":
                continue
            track = {k: (s, e) for k, s, e in bmff_boxes(data, start, end)}
            if b"tkhd" not in track or b"mdia" not in track:
                continue
            header, header_end = track[b"tkhd"]
            if header_end - header < 84 or data[header] not in (0, 1):
                return False
            if data[header] == 1 and header_end - header < 96:
                return False
            if (
                struct.unpack_from(">I", data, header + (20 if data[header] == 1 else 12))[0]
                != track_id
            ):
                continue
            boxes = track
            for child in (b"mdia", b"minf", b"stbl"):
                if child not in boxes:
                    return False
                boxes = {k: (s, e) for k, s, e in bmff_boxes(data, *boxes[child])}
            if b"stts" not in boxes:
                return False
            start, end = boxes[b"stts"]
            if end - start != 16 or struct.unpack_from(">I", data, start + 4)[0] != 1:
                return False
            count, delta = struct.unpack_from(">II", data, start + 8)
            tick = cast(Fraction, probe["time_base"])
            rate = cast(Fraction, probe["fps"])
            if not count or not delta or count != probe["frame_count"] or delta * tick * rate != 1:
                return False
            spans: list[tuple[int, int]] = [(0, count * delta)]
            if b"ctts" in boxes:
                start, end = boxes[b"ctts"]
                if end - start < 8 or data[start] not in (0, 1):
                    return False
                entries = struct.unpack_from(">I", data, start + 4)[0]
                if end - start != 8 + entries * 8:
                    return False
                spans = []
                cursor = 0
                for entry in range(entries):
                    length, offset = struct.unpack_from(
                        ">Ii" if data[start] == 1 else ">II", data, start + 8 + entry * 8
                    )
                    spans.append((cursor + offset, cursor + offset + length * delta))
                    cursor += length * delta
                if cursor != count * delta:
                    return False
                spans.sort()
            first = spans[0][0]
            cursor = first
            for start, end in spans:
                if start != cursor or (end - start) % delta:
                    return False
                cursor = end
            media_start = 0
            if b"edts" in track:
                edits = {k: (s, e) for k, s, e in bmff_boxes(data, *track[b"edts"])}
                if b"elst" not in edits:
                    return False
                start, end = edits[b"elst"]
                if end - start < 20:
                    return False
                version = data[start]
                if version not in (0, 1) or end - start != (28 if version else 20):
                    return False
                if struct.unpack_from(">I", data, start + 4)[0] != 1:
                    return False
                _, media_start, speed, fraction = struct.unpack_from(
                    ">Qqhh" if version else ">Iihh", data, start + 8
                )
                if media_start < 0 or (speed, fraction) != (1, 0):
                    return False
            return (first - media_start) * tick == probe[
                "start_time"
            ] and count * delta * tick == probe["duration"]
    return False


def video_has_constant_frame_clock(
    source: bytes | VideoSource | BinaryIO, probe: dict[str, object]
) -> bool:
    """Recognize exact MP4/MOV clocks; other sources still need timestamp counting."""
    import av

    if probe["container"] not in ("mp4", "mov") or not probe["fps"] or not probe["time_base"]:
        return False
    with open_video_source(source) as handle, av.open(handle) as container:
        track_id = container.streams.video[0].id
        if isinstance(handle, io.BytesIO):
            return _constant_bmff_clock(handle.getvalue(), track_id, probe)
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _constant_bmff_clock(data, track_id, probe)


def probe_video(
    source: bytes | VideoSource | BinaryIO,
    *,
    exact_frames: bool = False,
    check_first: bool = False,
    preview_packets: int | None = None,
) -> dict[str, object]:
    """Probe an admitted source; edits never call this function."""
    import av

    with open_video_source(source) as handle:
        with open_video_container(handle) as container:
            if not container.streams.video:
                raise ValueError("source has no video stream")
            stream = container.streams.video[0]
            codec = stream.codec_context
            if isinstance(handle, io.BytesIO):
                kind, rotation = _container_facts(
                    handle.getvalue(), container.format.name, stream.id
                )
            else:
                with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    kind, rotation = _container_facts(data, container.format.name, stream.id)
            rate = Fraction(stream.average_rate) if stream.average_rate else None
            frame_count = int(stream.frames) if stream.frames else None
            duration = _stream_seconds(stream, "duration")
            duration_kind = "stream" if duration is not None else "unknown"
            if duration is None and frame_count is not None and rate:
                duration, duration_kind = Fraction(frame_count) / rate, "frames"
            if duration is None and container.duration is not None:
                duration, duration_kind = Fraction(container.duration, av.time_base), "container"
            count_kind = "header" if frame_count is not None else "unknown"
            if kind == "mpegts":
                rate = Fraction(stream.guessed_rate) if stream.guessed_rate else rate
                # Endpoint subtraction is not a duration across clock changes.
                duration, duration_kind = None, "unknown"
                frame_count, count_kind = None, "unknown"
                if preview_packets != 0 and not check_first:
                    origin = stream.start_time or 0
                    frame_count = 0
                    stop = origin
                    for packet in transport_packets(container, stream):
                        if packet.size:
                            stop = max(stop, packet.pts + packet.duration)
                        frame_count += (
                            len(packet.decode()) if exact_frames else int(bool(packet.size))
                        )
                        if frame_count == preview_packets:
                            break
                    count_kind = "decoded" if exact_frames else "estimated"
                    if stop > origin:
                        duration, duration_kind = (
                            Fraction(stop - origin) * stream.time_base,
                            "stream",
                        )
            elif exact_frames:
                frame_count = 0
                for _ in container.decode(stream):
                    check_media_work()
                    frame_count += 1
                count_kind = "decoded"
            elif frame_count is None and duration is not None and rate:
                frame_count, count_kind = math.ceil(duration * rate), "estimated"
            if check_first and next(container.decode(stream), None) is None:
                raise ValueError("video has no readable frame")
            if kind == "gif":
                _, _, delays = gif_source_frames(handle)
                frame_count = len(delays)
                count_kind = "header"
                duration = Fraction(sum(delay or GIF_DEFAULT_DELAY for delay in delays), 100)
                duration_kind = "frames"
                # Derive the average from the exact effective delays, not rounded demuxer metadata.
                rate = Fraction(frame_count) / duration
            fmt = codec.format
            alpha = bool(fmt and any(c.is_alpha for c in fmt.components))
            alpha = alpha or stream.metadata.get("alpha_mode") == "1"
            depth = max((c.bits for c in fmt.components), default=8) if fmt else None
            transfer = int(codec.color_trc)
            return {
                "container": kind,
                "video_codec": codec.codec.canonical_name,
                "pix_fmt": fmt.name if fmt else None,
                "bit_depth": depth,
                "alpha": alpha,
                "color_space": color_space_label(transfer),
                "primaries": int(codec.color_primaries),
                "transfer": transfer,
                "matrix": int(codec.colorspace),
                "range": int(codec.color_range),
                "width": int(codec.width),
                "height": int(codec.height),
                "rotation": rotation,
                "fps": rate,
                "time_base": Fraction(stream.time_base) if stream.time_base else None,
                "start_time": _stream_seconds(stream, "start_time") or Fraction(0),
                "frame_count": frame_count,
                "frame_count_kind": count_kind,
                "duration": duration,
                "duration_kind": duration_kind,
                "audio": [
                    {
                        "index": int(s.index),
                        "codec": s.codec_context.codec.canonical_name,
                        "sample_rate": int(s.codec_context.sample_rate),
                        "channels": int(s.codec_context.channels),
                        "layout": s.codec_context.layout.name,
                        "time_base": Fraction(s.time_base) if s.time_base else None,
                        "start_time": _stream_seconds(s, "start_time") or Fraction(0),
                        "duration": _stream_seconds(s, "duration"),
                    }
                    for s in container.streams.audio
                ],
            }
