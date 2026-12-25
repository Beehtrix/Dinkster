from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp import web
from dinkster_library import LibraryClient
from dinkster_server.projects import add_project_routes


def add_library_project_routes(app: web.Application, root: Path, *, engine_version: str) -> None:
    """Project routes on a library helper that closes after the app's cleanup."""
    helper = LibraryClient(root)

    async def close(_: web.Application) -> None:
        await asyncio.to_thread(helper.close)

    app.on_cleanup.append(close)
    add_project_routes(app, helper, engine_version=engine_version)
