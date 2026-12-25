"""Fan out one bounded MP4 encode to independently paced preview readers."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Awaitable, Callable
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from aiohttp import web
from dinkster_values.media_work import media_work

from .asset_stream import open_verified_sized, stream_verified

if TYPE_CHECKING:
    from dinkster_values import Value

    from .library import ServerLibrary

FRAGMENTED = "video/mp4;profile=fragmented"


async def original_value_video(
    request: web.Request,
    library: ServerLibrary,
    value: Value,
    scope: str,
    authorize: Callable[[], Awaitable[bool]],
) -> web.StreamResponse | None:
    """Select only private exact-value evidence; cold values keep bounded preview."""
    from contextlib import closing

    from dinkster_assets import AssetError
    from dinkster_assets.scratch import hold_produced_vault
    from dinkster_values import EncodedPayload

    from .library import require_asset_read, run_owned_thread

    proof = value.video_playback
    if proof is None or not isinstance(value.payload, EncodedPayload):
        return None
    with value.payload.borrow_data() as data:
        if not proof.matches(data):
            return None
    with closing(hold_produced_vault(library.vault.root)):
        async with library.video_delivery_slots:
            if not await authorize():
                raise AssetError("playback source is unavailable")
            await require_asset_read(request, proof.digest, scope=scope)
            resolution = await run_owned_thread(lambda: library.locate_resolution(proof.digest))
            if resolution is None:
                raise AssetError("playback source is unavailable")
            try:
                handle, size = await open_verified_sized(
                    resolution.path, proof.digest, record=resolution.verification
                )
            except OSError as error:
                raise AssetError("playback source is unavailable") from error
            return await stream_verified(
                request,
                handle,
                size,
                content_type=proof.mime,
                headers={
                    "Cache-Control": "no-store",
                    "Vary": "Authorization, Cookie",
                    "ETag": f'"{proof.payload}"',
                    "X-Dinkster-Type-Id": value.type_id,
                    "X-Dinkster-Fingerprint": value.fingerprint,
                    "X-Dinkster-Rendition": "original",
                },
            )


async def completed_video(
    request: web.Request, data: bytes, content_type: str, headers: dict[str, str]
) -> web.StreamResponse:
    return await stream_verified(
        request,
        BytesIO(data),
        len(data),
        content_type=content_type,
        headers={**headers, "Cache-Control": "no-store"},
    )


class VideoStream:
    def __init__(self) -> None:
        self.readers = 0
        self.reserved = False
        self.stopped = threading.Event()
        self.changed = asyncio.Event()
        self.chunks: list[bytes] = []
        self.cached: bytes | None = None
        self.job: asyncio.Task[None] | None = None

    def append(self, chunk: bytes) -> None:
        self.chunks.append(chunk)
        self.changed.set()

    async def produce(
        self, library: ServerLibrary, path: Path, digest: str, edits: list[dict[str, object]]
    ) -> None:
        from dinkster_library.previews import file_video_rendition
        from dinkster_video_runtime.renditions import PREVIEW_END

        from .library import run_owned_thread

        loop = asyncio.get_running_loop()

        def emit(chunk: bytes) -> None:
            if self.stopped.is_set():
                raise ConnectionAbortedError("no video readers remain")
            loop.call_soon_threadsafe(self.append, chunk)

        # A slow reader retains the replay buffer after encoding releases its worker.
        # Bound those buffers separately so blocked writes cannot starve stills.
        await library.video_delivery_slots.acquire()
        self.reserved = True
        async with library.video_rendition_slots:
            if self.stopped.is_set():
                return
            with media_work(self.stopped):
                result = await run_owned_thread(
                    lambda: file_video_rendition(
                        path,
                        digest,
                        library.vault.root / "video-renditions",
                        edits=edits,
                        emit=emit,
                    )
                )
            if not self.chunks:  # Atomic cache hit.
                self.cached = result.data + PREVIEW_END


async def stream_video(
    request: web.Request,
    library: ServerLibrary,
    path: Path,
    digest: str,
    edits: list[dict[str, object]],
    identity: str,
    authorize: Callable[[], Awaitable[object]],
) -> web.StreamResponse:
    from dinkster_values.registry import RenditionUnavailable
    from dinkster_video_runtime.renditions import PREVIEW_END

    key = (identity, json.dumps(edits, sort_keys=True, allow_nan=False))
    streams = library.video_streams
    stream = streams.get(key)
    if stream is None:
        stream = streams[key] = VideoStream()
        stream.job = asyncio.create_task(stream.produce(library, path, digest, edits))
        stream.job.add_done_callback(lambda _: stream.changed.set())
    job = stream.job
    assert job is not None
    stream.readers += 1
    response = web.StreamResponse(headers={"Content-Type": FRAGMENTED, "Cache-Control": "no-store"})
    index = 0
    try:
        while True:
            if request.transport is None or request.transport.is_closing():
                raise ConnectionResetError("video consumer disconnected")
            if index < len(stream.chunks):
                # The encode is shared, but each reader owns its current grant.
                await authorize()
                if not response.prepared:
                    await response.prepare(request)
                chunk = memoryview(stream.chunks[index])
                for start in range(0, len(chunk), 64 * 1024):
                    await response.write(chunk[start : start + 64 * 1024])
                index += 1
            elif job.done():
                job.result()
                await authorize()
                if stream.cached is not None:
                    return await completed_video(
                        request, stream.cached, FRAGMENTED, {"Vary": "Authorization, Accept"}
                    )
                await response.write_eof(PREVIEW_END)
                return response
            else:
                stream.changed.clear()
                # A disconnect during a long decode need not cancel the HTTP handler.
                try:
                    await asyncio.wait_for(stream.changed.wait(), 0.25)
                except TimeoutError:
                    continue
    except (OSError, ValueError, RenditionUnavailable, web.HTTPException):
        if not response.prepared:
            raise
        # Headers already went out. Never certify a partial file with the final box.
        response.force_close()
        return response
    finally:
        stream.readers -= 1
        if not stream.readers:
            del streams[key]
            stream.stopped.set()
            job.cancel()
            try:
                await asyncio.gather(job, return_exceptions=True)
            finally:
                if stream.reserved:
                    library.video_delivery_slots.release()
