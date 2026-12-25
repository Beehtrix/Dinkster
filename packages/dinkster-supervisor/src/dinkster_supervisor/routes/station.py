"""The station's management routes: its installs and their engines.

The station's port manages engines and proxies nothing; each install's
engine answers on its own port through the plain supervisor. The
``dinkster-installs`` command drives these routes. The station supplies
their behavior under ``INSTALLS_KEY`` and ``INSTALL_ACTION_KEY``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from aiohttp import web
from dinkster_store.http_endpoints import Routes

InstallAction = Literal["start", "stop", "restart"]

INSTALLS_KEY: web.AppKey[Callable[[], dict[str, object]]] = web.AppKey("station_installs")
"""Every install's config facts and engine status."""
INSTALL_ACTION_KEY: web.AppKey[Callable[[str, InstallAction], Awaitable[dict[str, object]]]] = (
    web.AppKey("station_install_action")
)
"""Start, stop or restart one install's engine; refusals raise ``EndpointError``."""

routes = Routes("station")


@dataclass(frozen=True)
class InstallParams:
    name: str


@routes.get("/supervisor/installs", audience={"operator"}, capability=None)
async def installs(request: web.Request) -> web.Response:
    return web.json_response(request.app[INSTALLS_KEY]())


@routes.post(
    "/supervisor/installs/{name}/start",
    audience={"operator"},
    capability=None,
    params=InstallParams,
)
async def start(request: web.Request, *, params: InstallParams) -> web.Response:
    return web.json_response(await request.app[INSTALL_ACTION_KEY](params.name, "start"))


@routes.post(
    "/supervisor/installs/{name}/stop", audience={"operator"}, capability=None, params=InstallParams
)
async def stop(request: web.Request, *, params: InstallParams) -> web.Response:
    return web.json_response(await request.app[INSTALL_ACTION_KEY](params.name, "stop"))


@routes.post(
    "/supervisor/installs/{name}/restart",
    audience={"operator"},
    capability=None,
    params=InstallParams,
)
async def restart(request: web.Request, *, params: InstallParams) -> web.Response:
    return web.json_response(await request.app[INSTALL_ACTION_KEY](params.name, "restart"))
