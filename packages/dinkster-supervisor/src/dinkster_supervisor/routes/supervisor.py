"""The supervisor protocol: status, engine restart, and the plain supervisor's shutdown.

Every supervisor program (the plain supervisor, Home, a station, an ingress)
answers status, and the plain supervisor and Home restart their engine.
Each program supplies that behavior as a ``Controls`` object under
``CONTROLS_KEY``; the declarations here are the one contract they share.
A program installs only the groups it can answer.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from aiohttp import web
from dinkster_store.http_endpoints import EndpointError, Routes


class Controls(Protocol):
    """One supervisor program's answers to the shared protocol routes."""

    async def status(self, request: web.Request, project: str | None) -> dict[str, object]:
        """The status wire; ``project`` scopes Home's execution facts."""
        ...

    async def restart_engine(self, request: web.Request) -> dict[str, object]:
        """Restart the engine and answer the status wire; refusals raise ``EndpointError``."""
        ...


CONTROLS_KEY: web.AppKey[Controls] = web.AppKey("supervisor_controls")
SHUTDOWN_KEY: web.AppKey[Callable[[], None] | None] = web.AppKey("supervisor_shutdown")

status_routes = Routes("supervisor")
"""Installed by every supervisor program."""
engine_routes = Routes("supervisor")
"""Installed by the programs that run one engine: the plain supervisor and Home."""
shutdown_routes = Routes("supervisor")
"""The plain supervisor's shutdown, asked by the process that launched it."""


@dataclass(frozen=True)
class StatusQuery:
    project: str | None = None


@status_routes.get(
    "/supervisor/status",
    audience={"frontend", "operator", "supervisor"},
    capability=None,
    query=StatusQuery,
)
async def status(request: web.Request, *, query: StatusQuery) -> web.Response:
    return web.json_response(await request.app[CONTROLS_KEY].status(request, query.project))


@engine_routes.post(
    "/supervisor/engine/restart", audience={"frontend", "supervisor"}, capability=None
)
async def restart_engine(request: web.Request) -> web.Response:
    return web.json_response(await request.app[CONTROLS_KEY].restart_engine(request))


@shutdown_routes.post("/supervisor/shutdown", audience={"supervisor"}, capability="shutdown-token")
async def shutdown(request: web.Request) -> web.Response:
    stop = request.app[SHUTDOWN_KEY]
    if stop is None:
        raise EndpointError(409, "shutdown-unavailable", "This supervisor cannot shut down.")
    asyncio.get_running_loop().call_soon(stop)
    return web.json_response({"state": "stopping"})
