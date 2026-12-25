"""Home's installations: the ones it knows, and each one's name, facts, disk
space, project usage, history, folder, packs, pack sandbox and pack internet
addresses, plus the branches and tags of a git address to build from.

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


@dataclass(frozen=True)
class EngineQuery:
    root: str
    engine: str = "main"

    def __post_init__(self) -> None:
        _absolute(self.root)


@dataclass(frozen=True)
class SandboxChoice:
    root: str
    sandbox_packs: bool

    def __post_init__(self) -> None:
        _absolute(self.root)


@dataclass(frozen=True)
class PackQuery:
    root: str
    pack: str
    engine: str = "main"

    def __post_init__(self) -> None:
        _absolute(self.root)
        if not self.pack:
            raise ValueError("supply a pack")


@dataclass(frozen=True)
class PackAddress:
    """One pack's internet address; DELETE sends it as the query."""

    root: str
    pack: str
    address: str
    engine: str = "main"

    def __post_init__(self) -> None:
        PackQuery(self.root, self.pack, self.engine)


@dataclass(frozen=True)
class GitAddress:
    address: str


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
    packs: Callable[[web.Request, EngineQuery], Awaitable[web.Response]]
    sandbox: Callable[[web.Request, str, bool], Awaitable[web.Response]]
    set_sandbox: Callable[[web.Request, SandboxChoice], Awaitable[web.Response]]
    pack_internet: Callable[
        [web.Request, PackQuery, PackAddress | None, bool], Awaitable[web.Response]
    ]
    git_refs: Callable[[str], Awaitable[web.Response]]


INSTALLATION_CONTROLS_KEY: web.AppKey[InstallationControls] = web.AppKey("installation_controls")


@routes.get("/supervisor/installations", audience={"frontend"}, capability=None)
async def list_installations(request: web.Request) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].installations(request)


@routes.put(
    "/supervisor/installations/name",
    audience={"frontend"},
    capability=None,
    body=InstallationName,
    strict=True,
)
async def rename(request: web.Request, *, body: InstallationName) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].rename(request, body)


@routes.get(
    "/supervisor/installations/facts",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
    strict=True,
)
async def facts(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].facts(request, query.root)


@routes.get(
    "/supervisor/installations/space",
    audience={"frontend"},
    capability=None,
    query=SpaceQuery,
    strict=True,
)
async def space(request: web.Request, *, query: SpaceQuery) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].space(request, query)


@routes.get(
    "/supervisor/installations/usage",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
    strict=True,
)
async def usage(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].usage(request, query.root)


@routes.get(
    "/supervisor/installations/history",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
    strict=True,
)
async def history(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].history(request, query.root)


@routes.post(
    "/supervisor/installations/folder",
    audience={"frontend"},
    capability=None,
    body=InstallationRoot,
    strict=True,
)
async def open_folder(request: web.Request, *, body: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].open_folder(request, body.root)


@routes.get(
    "/supervisor/installations/packs",
    audience={"frontend"},
    capability=None,
    query=EngineQuery,
    strict=True,
)
async def packs(request: web.Request, *, query: EngineQuery) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].packs(request, query)


@routes.get(
    "/supervisor/installations/sandbox",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
    strict=True,
)
async def sandbox(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].sandbox(request, query.root, False)


@routes.get(
    "/supervisor/installations/sandbox/readiness",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
    strict=True,
)
async def sandbox_readiness(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].sandbox(request, query.root, True)


@routes.put(
    "/supervisor/installations/sandbox",
    audience={"frontend"},
    capability=None,
    body=SandboxChoice,
    strict=True,
)
async def set_sandbox(request: web.Request, *, body: SandboxChoice) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].set_sandbox(request, body)


@routes.get(
    "/supervisor/installations/packs/internet",
    audience={"frontend"},
    capability=None,
    query=PackQuery,
    strict=True,
)
async def pack_internet(request: web.Request, *, query: PackQuery) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].pack_internet(request, query, None, False)


@routes.post(
    "/supervisor/installations/packs/internet",
    audience={"frontend"},
    capability=None,
    body=PackAddress,
    strict=True,
)
async def allow_pack_internet(request: web.Request, *, body: PackAddress) -> web.Response:
    pack = PackQuery(body.root, body.pack, body.engine)
    return await request.app[INSTALLATION_CONTROLS_KEY].pack_internet(request, pack, body, True)


@routes.delete(
    "/supervisor/installations/packs/internet",
    audience={"frontend"},
    capability=None,
    query=PackAddress,
    strict=True,
)
async def remove_pack_internet(request: web.Request, *, query: PackAddress) -> web.Response:
    pack = PackQuery(query.root, query.pack, query.engine)
    return await request.app[INSTALLATION_CONTROLS_KEY].pack_internet(request, pack, query, False)


@routes.get(
    "/supervisor/installations/git-refs",
    audience={"frontend"},
    capability=None,
    query=GitAddress,
    strict=True,
)
async def git_refs(request: web.Request, *, query: GitAddress) -> web.Response:
    return await request.app[INSTALLATION_CONTROLS_KEY].git_refs(query.address)
