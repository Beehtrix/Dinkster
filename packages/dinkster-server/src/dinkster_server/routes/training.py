"""Scope-bound training inspection for operator observability and recovery."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from aiohttp import web
from dinkster_store.http_endpoints import EndpointError, Routes

from ..auth import LOCAL_PRINCIPAL, principal_for, resolve_scope
from ..training_sessions import TRAINING_SESSIONS_KEY, TrainingSessionRecord

routes = Routes("training", error_headers={"Cache-Control": "no-store"})


@dataclass(frozen=True)
class SessionParams:
    session_id: str


@dataclass(frozen=True)
class ScopeQuery:
    scope: str | None = None


@dataclass(frozen=True)
class EventsQuery(ScopeQuery):
    after: int = 0
    limit: int = 500

    def __post_init__(self) -> None:
        if self.after < 0:
            raise ValueError("after must be non-negative")


async def _scoped_session(
    request: web.Request, params: SessionParams, query: ScopeQuery
) -> TrainingSessionRecord:
    """Wrong scope and unknown session are indistinguishable."""
    principal = principal_for(request)
    scope = query.scope
    if principal.local:
        if scope is None or not scope.strip():
            raise EndpointError(400, "invalid-request", "scope is required (single-user: 'local')")
        scope = scope.strip()
    elif scope is None:
        scope = resolve_scope(principal, "training:read", None)
    elif not scope or scope != scope.strip() or any(ch.isspace() for ch in scope):
        raise EndpointError(
            400, "invalid-request", "scope must be a non-empty whitespace-free string"
        )
    if principal is not LOCAL_PRINCIPAL and not principal.allows_in(scope, "training:read"):
        raise EndpointError(404, "unknown-training-session", "no such training session")
    record = await asyncio.to_thread(
        request.app[TRAINING_SESSIONS_KEY].get_session, params.session_id
    )
    if record is None or record.scope != scope:
        raise EndpointError(404, "unknown-training-session", "no such training session")
    return record


@routes.get(
    "/api/training/sessions/{sessionId}",
    audience={"operator"},
    capability="training:read",
    params=SessionParams,
    query=ScopeQuery,
)
async def session(
    request: web.Request, *, params: SessionParams, query: ScopeQuery
) -> web.Response:
    record = await _scoped_session(request, params, query)
    wire = record.to_wire()
    wire["handle"] = record.handle().to_wire()
    return web.json_response(wire)


@routes.get(
    "/api/training/sessions/{sessionId}/events",
    audience={"operator"},
    capability="training:read",
    params=SessionParams,
    query=EventsQuery,
)
async def events(
    request: web.Request, *, params: SessionParams, query: EventsQuery
) -> web.Response:
    record = await _scoped_session(request, params, query)
    page = await asyncio.to_thread(
        request.app[TRAINING_SESSIONS_KEY].read_events,
        record.session_id,
        after=query.after,
        limit=min(1000, max(1, query.limit)),
    )
    return web.json_response(
        {
            "records": [event.to_wire() for event in page.records],
            "latestSeq": page.latest_seq,
            "coalescedBelow": page.coalesced_below,
            "handle": record.handle().to_wire(),
        }
    )


@routes.get(
    "/api/training/sessions/{sessionId}/checkpoints",
    audience={"operator"},
    capability="training:read",
    params=SessionParams,
    query=ScopeQuery,
)
async def checkpoints(
    request: web.Request, *, params: SessionParams, query: ScopeQuery
) -> web.Response:
    record = await _scoped_session(request, params, query)
    lineage = await asyncio.to_thread(
        request.app[TRAINING_SESSIONS_KEY].list_checkpoints, record.session_id
    )
    return web.json_response({"checkpoints": [checkpoint.to_wire() for checkpoint in lineage]})
