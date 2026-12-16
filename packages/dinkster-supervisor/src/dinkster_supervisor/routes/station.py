"""The station's management routes: its installs and their engines.

The station's port manages engines and proxies nothing; each install's
engine answers on its own port through the plain supervisor. The
``dinkster-installs`` command drives these routes.
"""

from __future__ import annotations

from dataclasses import dataclass

from aiohttp import web
from dinkster_store.http_endpoints import EndpointError, Routes

from ..station import MANAGED_KEY, RUNNING_STATES, ManagedInstall
from ..supervisor import PROTOCOL_VERSION

routes = Routes("station")


@dataclass(frozen=True)
class InstallParams:
    name: str


def _managed(request: web.Request, params: InstallParams) -> ManagedInstall:
    entry = request.app[MANAGED_KEY].get(params.name)
    if entry is None:
        raise EndpointError(404, "unknown-install", "The station has no install with that name.")
    return entry


@routes.get("/supervisor/installs", audience={"operator"}, capability=None)
async def installs(request: web.Request) -> web.Response:
    managed = request.app[MANAGED_KEY]
    return web.json_response(
        {
            "protocol": PROTOCOL_VERSION,
            "installs": {name: entry.wire() for name, entry in managed.items()},
        }
    )


@routes.post(
    "/supervisor/installs/{name}/start",
    audience={"operator"},
    capability=None,
    params=InstallParams,
)
async def start(request: web.Request, *, params: InstallParams) -> web.Response:
    entry = _managed(request, params)
    async with entry.lock:
        if entry.link.state in RUNNING_STATES:
            raise EndpointError(
                409,
                "already-running",
                "The install's engine is already running.",
                state=entry.link.state,
            )
        # restart(), not start(): it resets the process wrapper's closing
        # flag, so an engine stopped earlier starts cleanly again.
        await entry.engine.restart()
    return web.json_response({"ok": True, "state": entry.link.state})


@routes.post(
    "/supervisor/installs/{name}/stop", audience={"operator"}, capability=None, params=InstallParams
)
async def stop(request: web.Request, *, params: InstallParams) -> web.Response:
    entry = _managed(request, params)
    async with entry.lock:
        if entry.link.state == "stopped":
            raise EndpointError(
                409, "not-running", "The install's engine is not running.", state="stopped"
            )
        await entry.engine.close()
    return web.json_response({"ok": True, "state": entry.link.state})


@routes.post(
    "/supervisor/installs/{name}/restart",
    audience={"operator"},
    capability=None,
    params=InstallParams,
)
async def restart(request: web.Request, *, params: InstallParams) -> web.Response:
    entry = _managed(request, params)
    async with entry.lock:
        await entry.engine.restart()
    return web.json_response({"ok": True, "state": entry.link.state})
