"""Home's installations: the ones it knows, and each one's name, facts, disk
space, project usage, history and folder.

A route that names an installation takes its absolute ``root``; Home answers
404 ``unknown-installation`` for a root it does not know. Home supplies the
behavior as one ``InstallationControls`` under ``INSTALLATION_CONTROLS_KEY``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from aiohttp import web
from dinkster_store.http_endpoints import Routes

routes = Routes("installations")


def _absolute(root: str) -> None:
    if not Path(root).is_absolute():
        raise ValueError("supply an absolute installation root")


@dataclass(frozen=True)
class InstallationRoot:
    root: str

    def __post_init__(self) -> None:
        _absolute(self.root)


@dataclass(frozen=True)
class InstallationName:
    root: str
    name: str

    def __post_init__(self) -> None:
        _absolute(self.root)


@dataclass(frozen=True)
class SpaceQuery:
    """An installation's space by ``root``, or a destination's free space."""

    root: str | None = None
    destination: str | None = None

    def __post_init__(self) -> None:
        if (self.root is None) == (self.destination is None):
            raise ValueError("supply root or destination")
        if self.root is not None:
            _absolute(self.root)


Answer = Callable[[web.Request, str], Awaitable[web.Response]]


@dataclass(frozen=True)
class InstallationControls:
    """Home's answers to its installation routes; ``root`` is as requested."""

    installations: Callable[[web.Request], Awaitable[web.Response]]
    rename: Callable[[web.Request, InstallationName], Awaitable[web.Response]]
    facts: Answer
    space: Callable[[web.Request, SpaceQuery], Awaitable[web.Response]]
    usage: Answer
    history: Answer
    open_folder: Answer


INSTALLATION_CONTROLS_KEY: web.AppKey[InstallationControls] = web.AppKey("installation_controls")


@routes.get("/supervisor/installations", audience={"frontend"}, capability=None)
async def list_installations(request: web.Request) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].installations(request)


@routes.put(
    "/supervisor/installations/name", audience={"frontend"}, capability=None, body=InstallationName
)
async def rename(request: web.Request, *, body: InstallationName) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].rename(request, body)


@routes.get(
    "/supervisor/installations/facts",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
)
async def facts(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].facts(request, query.root)


@routes.get(
    "/supervisor/installations/space", audience={"frontend"}, capability=None, query=SpaceQuery
)
async def space(request: web.Request, *, query: SpaceQuery) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].space(request, query)


@routes.get(
    "/supervisor/installations/usage",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
)
async def usage(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].usage(request, query.root)


@routes.get(
    "/supervisor/installations/history",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
)
async def history(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].history(request, query.root)


@routes.post(
    "/supervisor/installations/folder",
    audience={"frontend"},
    capability=None,
    body=InstallationRoot,
)
async def open_folder(request: web.Request, *, body: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].open_folder(request, body.root)
