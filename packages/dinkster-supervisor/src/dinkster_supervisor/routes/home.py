"""Home's own routes: the open engine, a project's installation and folder,
the provisional node table, and Home's shutdown and update marker.

Home also answers the shared protocol status and engine restart
(``routes.supervisor``). Home supplies this group's behavior as one
``HomeControls`` under ``HOME_CONTROLS_KEY``; each callable answers the
request or raises ``EndpointError``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from aiohttp import web
from dinkster_store.http_endpoints import Routes

routes = Routes("home")


def _non_empty(name: str, value: str) -> None:
    if not value:
        raise ValueError(f"'{name}' must be a non-empty string")


@dataclass(frozen=True)
class OpenEngineBody:
    root: str
    engine: str = "main"

    def __post_init__(self) -> None:
        _non_empty("root", self.root)
        _non_empty("engine", self.engine)


@dataclass(frozen=True)
class ProjectParams:
    project: str


@dataclass(frozen=True)
class ProjectInstallationBody:
    root: str
    revision: int

    def __post_init__(self) -> None:
        if not Path(self.root).is_absolute() or self.revision < 1:
            raise ValueError("supply an installation root and positive project revision")


@dataclass(frozen=True)
class ProvisionalNodesQuery:
    project: str | None = None


Answer = Callable[[web.Request], Awaitable[web.Response]]


@dataclass(frozen=True)
class HomeControls:
    """Home's answers to its own routes."""

    open_engine: Callable[[web.Request, OpenEngineBody], Awaitable[web.Response]]
    stop_engine: Answer
    engine_log: Answer
    shutdown: Answer
    mark_updating: Answer
    open_project_folder: Callable[[web.Request, str], Awaitable[web.Response]]
    project_installation: Callable[
        [web.Request, str, ProjectInstallationBody | None], Awaitable[web.Response]
    ]
    provisional_nodes: Callable[[web.Request, str | None], Awaitable[web.Response]]


HOME_CONTROLS_KEY: web.AppKey[HomeControls] = web.AppKey("home_controls")


@routes.post("/supervisor/engine", audience={"frontend"}, capability=None, body=OpenEngineBody)
async def open_engine(request: web.Request, *, body: OpenEngineBody) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].open_engine(request, body)


@routes.post("/supervisor/engine/stop", audience={"frontend"}, capability=None)
async def stop_engine(request: web.Request) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].stop_engine(request)


@routes.get("/supervisor/engine/log", audience={"frontend"}, capability=None)
async def engine_log(request: web.Request) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].engine_log(request)


@routes.post("/supervisor/shutdown", audience={"operator"}, capability=None)
async def shutdown(request: web.Request) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].shutdown(request)


@routes.post("/supervisor/updating", audience={"operator"}, capability="loopback")
async def updating(request: web.Request) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].mark_updating(request)


@routes.post(
    "/supervisor/projects/{project}/folder",
    audience={"frontend"},
    capability=None,
    params=ProjectParams,
)
async def open_project_folder(request: web.Request, *, params: ProjectParams) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].open_project_folder(request, params.project)


@routes.get(
    "/supervisor/projects/{project}/installation",
    audience={"frontend"},
    capability=None,
    params=ProjectParams,
)
async def project_installation(request: web.Request, *, params: ProjectParams) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].project_installation(request, params.project, None)


@routes.put(
    "/supervisor/projects/{project}/installation",
    audience={"frontend"},
    capability=None,
    params=ProjectParams,
    body=ProjectInstallationBody,
    strict=True,
)
async def set_project_installation(
    request: web.Request, *, params: ProjectParams, body: ProjectInstallationBody
) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].project_installation(request, params.project, body)


@routes.get(
    "/api/nodes/provisional",
    audience={"frontend"},
    capability=None,
    query=ProvisionalNodesQuery,
)
async def provisional_nodes(request: web.Request, *, query: ProvisionalNodesQuery) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].provisional_nodes(request, query.project)
