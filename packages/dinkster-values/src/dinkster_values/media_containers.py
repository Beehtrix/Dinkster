"""Bounded container framing shared by media admission and probing."""

from __future__ import annotations

import io
import mmap
import struct
from typing import BinaryIO

MediaBuffer = bytes | mmap.mmap
_STRUCTURE_ITEM_LIMIT = 100_000
GIF_DEFAULT_DELAY = 10  # Centiseconds, matching FFmpeg's GIF default.


def gif_source_frames(
    handle: BinaryIO, *, timing_controls: list[tuple[int, bytes]] | None = None
) -> tuple[int, int, tuple[int | None, ...]]:
    if isinstance(handle, io.BytesIO):
        return gif_frames(handle.getvalue(), timing_controls=timing_controls)
    with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return gif_frames(data, timing_controls=timing_controls)


def gif_frames(
    data: MediaBuffer, *, timing_controls: list[tuple[int, bytes]] | None = None
) -> tuple[int, int, tuple[int | None, ...]]:
    """Validate GIF framing and retain embedded delays without decoding pixels."""
    from .limits import MEDIA_MAX_DIMENSION
    from .media_work import check_media_work

    def palette_size(flags: int) -> int:
        return 3 << ((flags & 7) + 1) if flags & 128 else 0

    if len(data) < 13 or data[:6] not in (b"GIF87a", b"GIF89a"):
        raise ValueError("truncated GIF header")
    width, height, flags = struct.unpack_from("<HHB", data, 6)
    if not 1 <= min(width, height) <= max(width, height) <= MEDIA_MAX_DIMENSION:
        raise ValueError("invalid GIF dimensions")
    offset = 13 + palette_size(flags)
    delays: list[int | None] = []
    delay: int | None = None
    control = b"\x21\xf9\x04\x00\x00\x00\x00\x00"
    blocks = 0
    while offset < len(data):
        check_media_work()
        marker = data[offset]
        offset += 1
        if marker == 0x3B:
            if not delays or offset != len(data):
                raise ValueError("empty GIF or data after GIF trailer")
            return width, height, tuple(delays)
        if marker == 0x2C:
            if offset + 9 > len(data):
                raise ValueError("truncated GIF image descriptor")
            x, y, w, h, local = struct.unpack_from("<HHHHB", data, offset)
            if not w or not h or x + w > width or y + h > height:
                raise ValueError("GIF frame outside logical screen")
            if not delay and timing_controls is not None:
                patched = control[:4] + struct.pack("<H", GIF_DEFAULT_DELAY) + control[6:]
                timing_controls.append((offset - 1, patched))
            delays.append(delay)
            delay = None
            control = b"\x21\xf9\x04\x00\x00\x00\x00\x00"
            if len(delays) > 4096:
                raise ValueError("GIF exceeds the frame limit")
            offset += 9 + palette_size(local)
            if (
                not palette_size(flags | local)
                or offset + 1 >= len(data)
                or not 2 <= data[offset] <= 8
                or not data[offset + 1]
            ):
                raise ValueError("invalid GIF palette or image data")
            offset += 1
        elif marker == 0x21 and offset + 1 < len(data):
            label = data[offset]
            offset += 1
            if label == 0xF9:
                if data[offset] != 4 or offset + 5 >= len(data) or data[offset + 5]:
                    raise ValueError("invalid GIF graphic control extension")
                delay = struct.unpack_from("<H", data, offset + 2)[0]
                control = data[offset - 2 : offset + 6]
        else:
            raise ValueError("invalid GIF block")
        while offset < len(data):
            check_media_work()
            blocks += 1
            if blocks > _STRUCTURE_ITEM_LIMIT:
                raise ValueError("too many GIF sub-blocks")
            length = data[offset]
            offset += 1 + length
            if not length:
                break
    raise ValueError("truncated GIF data or missing trailer")


def transport_packet_size(data: MediaBuffer) -> int | None:
    """Require repeated TS headers and a video PES start, not just sync bytes."""
    for size in (188, 192):
        prefix = size - 188
        if len(data) < 3 * size or data[prefix] != 0x47:
            continue
        video = False
        for offset in range(0, min(len(data), 65536) - size + 1, size):
            start = offset + prefix
            control = data[start + 3] & 0x30
            if data[start] != 0x47 or not control:
                break
            if not (data[start + 1] & 0x40 and control & 0x10):
                continue
            payload = start + 4 + (1 + data[start + 4] if control & 0x20 else 0)
            if (
                payload + 9 <= offset + size
                and data[payload : payload + 3] == b"\x00\x00\x01"
                and data[payload + 3] & 0xF0 == 0xE0
                and data[payload + 6] & 0xC0 == 0x80
            ):
                video = True
        else:
            if video:
                return size
    return None


def bmff_boxes(data: MediaBuffer, start: int, end: int) -> list[tuple[bytes, int, int]]:
    boxes: list[tuple[bytes, int, int]] = []
    offset = start
    while offset < end:
        if offset + 8 > end:
            raise ValueError("truncated ISO BMFF box")
        size = struct.unpack_from(">I", data, offset)[0]
        header = 8
        if size == 1:
            if offset + 16 > end:
                raise ValueError("truncated ISO BMFF large box")
            size = struct.unpack_from(">Q", data, offset + 8)[0]
            header = 16
        elif size == 0:
            size = end - offset
        if size < header or offset + size > end:
            raise ValueError("invalid ISO BMFF box length")
        boxes.append((data[offset + 4 : offset + 8], offset + header, offset + size))
        if len(boxes) > _STRUCTURE_ITEM_LIMIT:
            raise ValueError("ISO BMFF contains too many boxes")
        offset += size
    return boxes


def _ebml_vint(data: MediaBuffer, offset: int, *, keep_marker: bool) -> tuple[int | None, int]:
    if offset >= len(data) or data[offset] == 0:
        raise ValueError("invalid EBML variable integer")
    width = 1
    marker = 0x80
    while not data[offset] & marker:
        marker >>= 1
        width += 1
        if width > 8:
            raise ValueError("EBML variable integer is too wide")
    if offset + width > len(data):
        raise ValueError("truncated EBML variable integer")
    value = int.from_bytes(data[offset : offset + width], "big")
    if keep_marker:
        return value, width
    value &= (1 << (7 * width)) - 1
    return (None if value == (1 << (7 * width)) - 1 else value), width


def ebml_elements(data: MediaBuffer, start: int, end: int) -> list[tuple[int, int, int]]:
    elements: list[tuple[int, int, int]] = []
    offset = start
    while offset < end:
        element_id, id_width = _ebml_vint(data, offset, keep_marker=True)
        size, size_width = _ebml_vint(data, offset + id_width, keep_marker=False)
        payload_start = offset + id_width + size_width
        payload_end = end if size is None else payload_start + size
        if payload_start > end or payload_end > end:
            raise ValueError("truncated EBML element")
        assert element_id is not None
        elements.append((element_id, payload_start, payload_end))
        if len(elements) > _STRUCTURE_ITEM_LIMIT:
            raise ValueError("EBML contains too many elements")
        offset = payload_end
    return elements
