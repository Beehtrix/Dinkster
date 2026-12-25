"""Private inspection-child protocol; launched only after Linux hard limits."""

from __future__ import annotations

import json
import os
import select
import struct
import sys
from contextlib import closing
from typing import BinaryIO

from dinkster_values.registry import InvalidRenditionRequest, RenditionUnavailable
from dinkster_values.video_codec import VIDEO_HEADER_LIMIT, inspection_probe_evidence

from .inspection_buffers import SLICE_BYTES
from .inspection_handoff import SNAPSHOT_BYTES, InspectionAdmission
from .renditions import render_frame, render_source_frame
from .runtime import VideoFrameCursor, inspection_video_threads

MESSAGE_BYTES = 8 * 1024 * 1024
PICTURE_BYTES = 64 * 1024 * 1024


def read_packet(fd: int, limit: int) -> bytes:
    def exact(size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            chunk = os.read(fd, min(size - len(data), 64 * 1024))
            if not chunk:
                raise EOFError("inspection pipe closed")
            data.extend(chunk)
        return bytes(data)

    prefix = exact(4)
    size = struct.unpack("!I", prefix)[0]
    if size > limit:
        raise ValueError("inspection message exceeds its budget")
    return exact(size)


def write_packet(handle: BinaryIO, data: bytes) -> None:
    if len(data) > MESSAGE_BYTES:
        raise ValueError("inspection response exceeds its budget")
    handle.write(struct.pack("!I", len(data)))
    handle.write(data)
    handle.flush()


def main() -> None:
    incoming, outgoing = sys.stdin.fileno(), sys.stdout.buffer
    sequence = 0

    def read_component(digest: str, offset: int, size: int) -> bytes:
        if not 0 < size <= SLICE_BYTES:
            raise ValueError("component request exceeds its slice budget")
        write_packet(
            outgoing,
            json.dumps(
                {"read": digest, "offset": offset, "size": size, "sequence": sequence}
            ).encode(),
        )
        return read_packet(incoming, SLICE_BYTES)

    admission = InspectionAdmission(
        sys.argv[1], tuple(int(fd) for fd in sys.argv[2:]), read_component
    )
    header = read_packet(incoming, VIDEO_HEADER_LIMIT)
    value = admission.restore(header, read_packet(incoming, SNAPSHOT_BYTES))
    inspection_video_threads.set(2)
    with closing(VideoFrameCursor(value)) as cursor, inspection_probe_evidence(admission.probes):
        while select.select([incoming], [], [], 2.0)[0]:
            request = json.loads(read_packet(incoming, 4096))
            sequence += 1
            if request["sequence"] != sequence:
                raise ValueError("inspection request sequence disagrees")
            admission.check()
            try:
                render = render_source_frame if request["source"] else render_frame
                result = render(value, request["parameters"], cursor=cursor)
                picture_bytes = sum(
                    int(frame.nbytes)
                    if hasattr(frame, "nbytes")
                    else sum(plane.buffer_size for plane in frame.planes)
                    for _, _, frame in cursor.recent
                )
                if picture_bytes > PICTURE_BYTES:
                    raise RenditionUnavailable("inspection pictures exceed 64 MiB")
                if len(result.data) > MESSAGE_BYTES:
                    raise RenditionUnavailable("inspection response exceeds 8 MiB")
                admission.check()
                metadata = {
                    "sequence": sequence,
                    "kind": result.kind,
                    "mime": result.mime,
                    "frameIndex": result.frame_index,
                    "frameTime": result.frame_time,
                }
                write_packet(outgoing, json.dumps(metadata, allow_nan=False).encode())
                write_packet(outgoing, result.data)
            except (InvalidRenditionRequest, RenditionUnavailable) as error:
                write_packet(
                    outgoing,
                    json.dumps(
                        {
                            "sequence": sequence,
                            "error": str(error),
                            "invalid": isinstance(error, InvalidRenditionRequest),
                        }
                    ).encode(),
                )
                write_packet(outgoing, b"")


if __name__ == "__main__":
    main()
