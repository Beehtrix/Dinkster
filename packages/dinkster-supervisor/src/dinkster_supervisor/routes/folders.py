"""Home's folder chooser: the places to start from, a folder's child folders,
and a new child folder.

Only a caller on Home's machine browses or creates folders. Others get no
places, so the chooser stays hidden for them. Home supplies the behavior as
one ``FolderControls`` under ``FOLDER_CONTROLS_KEY``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from aiohttp import web
from dinkster_store.http_endpoints import Routes

routes = Routes("folders")


@dataclass(frozen=True)
class FolderQuery:
    path: str = ""
    nearest: bool = False


@dataclass(frozen=True)
class CreateFolderBody:
    parent: str
    name: str


@dataclass(frozen=True)
class FolderControls:
    """Home's answers to its folder routes."""

    places: Callable[[web.Request], Awaitable[web.Response]]
    listing: Callable[[FolderQuery], Awaitable[web.Response]]
    create: Callable[[CreateFolderBody], Awaitable[web.Response]]


FOLDER_CONTROLS_KEY: web.AppKey[FolderControls] = web.AppKey("folder_controls")


@routes.get("/supervisor/folders/places", audience={"frontend"}, capability=None)
async def places(request: web.Request) -> web.Response:
    return await request.app[FOLDER_CONTROLS_KEY].places(request)


@routes.get("/supervisor/folders", audience={"frontend"}, capability="loopback", query=FolderQuery)
async def listing(request: web.Request, *, query: FolderQuery) -> web.Response:
    return await request.app[FOLDER_CONTROLS_KEY].listing(query)


@routes.post(
    "/supervisor/folders/create",
    audience={"frontend"},
    capability="loopback",
    body=CreateFolderBody,
)
async def create(request: web.Request, *, body: CreateFolderBody) -> web.Response:
    return await request.app[FOLDER_CONTROLS_KEY].create(body)
