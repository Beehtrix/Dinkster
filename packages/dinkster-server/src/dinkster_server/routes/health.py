"""Unauthenticated liveness and composition progress for host probes."""

from __future__ import annotations

from aiohttp import web
from dinkster_store.http_endpoints import Routes

from ..app import STATE_KEY

routes = Routes("health")


@routes.get("/api/health", audience={"operator", "supervisor"}, capability=None)
async def status(request: web.Request) -> web.Response:
    """Keep liveness at 200 while composition readiness changes in the body."""
    state = request.app[STATE_KEY]
    if not state.composition_started:
        body: dict[str, object] = {"ok": True}
        if state.composition_progress is not None:
            body["composition"] = dict(state.composition_progress)
        return web.json_response(body)
    failed = sum(entry.get("state") == "failed" for entry in state.composition_packs.values())
    composed = len(state.schemas)
    body = {
        "ok": composed > 0 and failed == 0,
        "compositionState": {
            "composed": composed,
            "failed": failed,
            "epoch": state.schema_epoch,
        },
    }
    if state.composition_progress is not None:
        body["composition"] = dict(state.composition_progress)
    return web.json_response(body)
