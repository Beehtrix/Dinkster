"""Keep a shared media worker alive only while HTTP readers need it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from threading import Event

from aiohttp import web
from dinkster_store.http_policy import while_connected
from dinkster_values.media_work import media_work
from dinkster_values.registry import Rendition


class MediaRead:
    def __init__(self, render: Callable[[], Awaitable[Rendition]]) -> None:
        self.readers = 0
        self.stopped = Event()
        self.task = asyncio.create_task(self.produce(render))

    async def produce(self, render: Callable[[], Awaitable[Rendition]]) -> Rendition:
        with media_work(self.stopped):
            return await render()


async def read_media(
    request: web.Request,
    pending: dict[str, MediaRead],
    key: str,
    render: Callable[[], Awaitable[Rendition]],
) -> Rendition:
    read = pending.get(key)
    if read is None:
        read = pending[key] = MediaRead(render)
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
