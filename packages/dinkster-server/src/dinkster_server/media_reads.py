"""Keep a shared media worker alive only while HTTP readers need it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from functools import partial
from threading import Event

from aiohttp import web
from aiohttp.abc import AbstractStreamWriter
from aiohttp.payload import BytesPayload, Payload
from dinkster_store.http_policy import while_connected
from dinkster_values.media_work import media_work
from dinkster_values.model import EncodedPayload
from dinkster_video_runtime.inspection import FrameInspection, InspectionPNG
from dinkster_video_runtime.renditions import frame_inspector, frame_png_reader

INSPECTION_KEY: web.AppKey[FrameInspection] = web.AppKey("frame_inspection")


class _InspectionPayload(BytesPayload):
    def __init__(self, request: web.Request, data: InspectionPNG) -> None:
        super().__init__(data)
        self.transport = request.transport

    async def write(self, writer: AbstractStreamWriter) -> None:
        data = self._value
        assert isinstance(data, InspectionPNG)
        transport = self.transport
        if transport is None:
            raise ConnectionResetError("inspection reader disconnected")
        delivery = None
        try:
            while delivery is None:
                if transport.is_closing():
                    raise ConnectionResetError("inspection reader disconnected")
                delivery = data.reservation.credits.acquire(256 * 1024)
                if delivery is None:
                    await asyncio.sleep(0.02)
            # Two 64-KiB writes can precede a drain. Reserve their transport
            # copies, framing and scratch independently of the shared PNG.
            with memoryview(data) as view:
                for start in range(0, len(view), 64 * 1024):
                    # A transport may retain the slice after write returns.
                    await writer.write(view[start : start + 64 * 1024])
            while transport.get_write_buffer_size():
                if transport.is_closing():
                    raise ConnectionResetError("inspection reader disconnected")
                await writer.drain()
                if transport.get_write_buffer_size():
                    await asyncio.sleep(0.02)
        except BaseException:
            # Cancelling delivery must discard any charged transport copies.
            transport.abort()
            raise
        finally:
            if delivery is not None:
                delivery.close()

    def _close(self) -> None:
        # The HTTP response can outlive delivery on an idle connection. Drop
        # only its alias; caches and other readers still own the same PNG.
        self._value = b""


def media_body(request: web.Request, data: bytes) -> bytes | Payload:
    """Keep inspection credits through delivery without changing other bodies."""
    return _InspectionPayload(request, data) if isinstance(data, InspectionPNG) else data


@contextmanager
def read_video_payload(
    payload: EncodedPayload,
    loop: asyncio.AbstractEventLoop,
    check: Callable[[], None],
) -> Generator[object]:
    """Read worker storage only after the inspection thread owns admission."""
    future = asyncio.run_coroutine_threadsafe(payload.readable_here_async(), loop)
    try:
        while True:
            check()
            try:
                readable = future.result(timeout=0.02)
                break
            except TimeoutError:
                if future.done():
                    raise
                continue
        yield readable
    finally:
        future.cancel()


class MediaRead[T]:
    def __init__(self, render: Callable[[], Awaitable[T]]) -> None:
        self.readers = 0
        self.stopped = Event()
        self.task = asyncio.create_task(self.produce(render))

    async def produce(self, render: Callable[[], Awaitable[T]]) -> T:
        with media_work(self.stopped):
            return await render()


async def read_media[T](
    request: web.Request,
    pending: dict[str, MediaRead[T]],
    key: str,
    render: Callable[[], Awaitable[T]],
    *,
    ownership: str = "",
) -> T:
    key = json.dumps([ownership, key])
    read = pending.get(key)
    if read is None:

        async def produce() -> T:
            inspection = request.app.get(INSPECTION_KEY)
            token = frame_inspector.set(
                partial(inspection.inspect, ownership=ownership) if inspection is not None else None
            )
            png_token = frame_png_reader.set(
                inspection.read_png if inspection is not None and inspection.supported else None
            )
            try:
                return await render()
            finally:
                frame_png_reader.reset(png_token)
                frame_inspector.reset(token)

        read = pending[key] = MediaRead(produce)
    read.readers += 1
    try:
        # Cancelling one reader must not cancel another reader's worker.
        return await while_connected(request, asyncio.shield(read.task))
    finally:
        read.readers -= 1
        if not read.readers:
            del pending[key]
            read.stopped.set()
            if not read.task.done():
                read.task.cancel()
            await asyncio.gather(read.task, return_exceptions=True)
