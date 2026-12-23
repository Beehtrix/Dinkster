"""One presentation clock for local MPEG transport video and its audio."""

from __future__ import annotations

import io
import mmap
from collections import deque
from collections.abc import Iterator
from contextlib import nullcontext
from typing import Any

from .media_containers import MediaBuffer, transport_packet_size
from .media_work import check_media_work

_WRAP = 1 << 33


def _marked(data: MediaBuffer, position: int, size: int) -> bool:
    start = position + size - 188
    return bool(
        start + 6 <= len(data)
        and data[start] == 0x47
        and data[start + 3] & 0x20
        and data[start + 4]
        and data[start + 5] & 0x80
    )


def _shift(packet: Any, correction: int) -> Any:
    if packet.pts is not None:
        packet.pts += correction
    if packet.dts is not None:
        packet.dts += correction
    return packet


def transport_packets(container: Any, stream: Any) -> Iterator[Any]:
    """Correct timestamps before decode so B pictures retain their own epoch."""
    handle = container.file.file
    with (
        nullcontext(handle.getvalue())
        if isinstance(handle, io.BytesIO)
        else mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    ) as data:
        size = transport_packet_size(data)
        if not size:
            raise ValueError("invalid MPEG transport video framing")
        video = container.streams.video[0]
        streams = (video,) if stream == video else (video, stream)
        correction = previous_correction = boundary = 0
        last_dts: int | None = None
        end: int | None = None
        # The demuxer can finish an audio PES before an earlier video PES.
        # Hold it until the video clock covering its byte position is known.
        pending: deque[tuple[int, Any]] = deque()
        audio_position = pending_bytes = 0
        for packet in container.demux(*streams):
            check_media_work()
            if not packet.size:
                if packet.stream == stream:
                    for pos, audio in pending:
                        yield _shift(audio, correction if pos >= boundary else previous_correction)
                    yield packet
                continue
            if packet.stream != video:
                if packet.pos is not None:
                    audio_position = packet.pos
                pending.append((audio_position, packet))
                pending_bytes += packet.size
                if pending_bytes > 8 * 1024 * 1024:
                    raise ValueError("transport audio too far ahead of video")
                continue
            position = packet.pos
            if position is not None:
                while pending and pending[0][0] < position:
                    pos, audio = pending.popleft()
                    pending_bytes -= audio.size
                    yield _shift(audio, correction if pos >= boundary else previous_correction)
            if packet.pts is None:
                raise ValueError("transport video packet has no presentation timestamp")
            dts = packet.dts
            if last_dts is not None and dts is not None and end is not None:
                # DTS is in decode order. PTS may legitimately reverse within a GOP.
                wrap = round((last_dts - dts) / _WRAP) * _WRAP
                reset = dts + wrap < last_dts
                marked = position is not None and _marked(data, position, size)
                if wrap or reset or marked:
                    if position is None:
                        raise ValueError("transport clock change has no packet position")
                    previous_correction, boundary = correction, position
                    correction = end - packet.pts if reset or marked else correction + wrap
            last_dts = dts
            _shift(packet, correction)
            if not packet.duration and video.guessed_rate:
                packet.duration = round(90000 / video.guessed_rate)
            finish = packet.pts + packet.duration
            end = finish if end is None else max(end, finish)
            if stream == video:
                yield packet


def transport_frames(container: Any, stream: Any) -> Iterator[Any]:
    for packet in transport_packets(container, stream):
        yield from packet.decode()
