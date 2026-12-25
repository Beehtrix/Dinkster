"""Execution admission, queue controls, run history, and retained values."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from aiohttp import web
from dinkster_store.http_endpoints import (
    WORKFLOW_BODY_LIMIT,
    EndpointError,
    JsonBody,
    Routes,
    invalid_request,
)

from ..app import STATE_KEY, ServerState, handle_events, handle_submit, handle_value, job_to_wire
from ..auth import LOCAL_PRINCIPAL, principal_for, resolve_scope
from ..execution_journal import EXECUTION_JOURNAL_KEY
from ..history import HISTORY_KEY
from ..paging import decode_cursor, encode_cursor
from ..queue import Job

routes = Routes("execution")
history_routes = Routes("execution")
journal_routes = Routes("execution")
plan_routes = Routes("execution")
PLAN_WORKFLOW_KEY: web.AppKey[Callable[[web.Request, object], Awaitable[web.Response]]] = (
    web.AppKey("plan_workflow")
)


@plan_routes.post(
    "/api/workflows/plan",
    audience={"operator"},
    capability="assets:read",
    body=JsonBody,
    body_limit=WORKFLOW_BODY_LIMIT,
)
async def plan(request: web.Request, *, body: JsonBody) -> web.Response:
    return await request.app[PLAN_WORKFLOW_KEY](request, body.value)


@routes.post(
    "/api/jobs",
    audience={"frontend", "operator"},
    capability="jobs:submit",
    body=JsonBody,
    body_limit=WORKFLOW_BODY_LIMIT,
)
async def submit(request: web.Request, *, body: JsonBody) -> web.Response:
    # The graph, policies, and asset consent use their domain decoders at admission.
    return await handle_submit(request, body.value)


@routes.post(
    "/api/workflows/check",
    audience={"frontend", "operator"},
    capability="jobs:submit",
    body=JsonBody,
    body_limit=WORKFLOW_BODY_LIMIT,
)
async def check_workflow(request: web.Request, *, body: JsonBody) -> web.Response:
    return await handle_submit(request, body.value, check_only=True)


@dataclass(frozen=True)
class ValueQuery:
    client_id: str
    job_id: str
    node_id: str
    output_id: str
    element: str = ""
    rendition: str | None = None
    playback: str | None = None
    fingerprint: str | None = None
    parameters: dict[str, list[str]] = field(
        default_factory=dict[str, list[str]], metadata={"query_extra": True}
    )


@routes.get("/api/values", audience={"frontend"}, capability="jobs:read", query=ValueQuery)
async def value(request: web.Request, *, query: ValueQuery) -> web.StreamResponse:
    return await handle_value(request, query=query)


@dataclass(frozen=True)
class EventsQuery:
    client_id: str | None = None


@routes.get(
    "/api/events",
    audience={"frontend"},
    capability="jobs:read",
    query=EventsQuery,
    socket_ticket=True,
)
async def stream(request: web.Request, *, query: EventsQuery) -> web.WebSocketResponse:
    return await handle_events(request, query=query)


@dataclass(frozen=True)
class JobParams:
    client_id: str
    job_id: str


@dataclass(frozen=True)
class JobRefParams:
    job_ref: str


def _job(request: web.Request, params: JobParams | JobRefParams) -> Job:
    state = request.app[STATE_KEY]
    if isinstance(params, JobParams):
        job = state.queue.get(params.client_id, params.job_id)
    else:
        job = state.queue.job_for_run(params.job_ref)
        if job is None:
            # The by-ref URL overlaps the keyed route for clientId="by-ref".
            job = state.queue.get("by-ref", params.job_ref)
    if job is None or not principal_for(request).allows_in(job.scope, "jobs:read"):
        raise EndpointError(404, "unknown-job", "no such job")
    return job


def _job_response(state: ServerState, job: Job) -> web.Response:
    return web.json_response(job_to_wire(job, state.node_states(job.run_id), state.engine.registry))


@routes.get(
    "/api/jobs/by-ref/{jobRef}",
    audience={"frontend", "operator"},
    capability="jobs:read",
    params=JobRefParams,
)
async def job_by_ref(request: web.Request, *, params: JobRefParams) -> web.Response:
    return _job_response(request.app[STATE_KEY], _job(request, params))


@routes.get(
    "/api/jobs/{clientId}/{jobId}",
    audience={"frontend", "operator"},
    capability="jobs:read",
    params=JobParams,
)
async def job(request: web.Request, *, params: JobParams) -> web.Response:
    return _job_response(request.app[STATE_KEY], _job(request, params))


def _cancel(request: web.Request, job: Job) -> web.Response:
    if not principal_for(request).allows_in(job.scope, "jobs:cancel"):
        raise EndpointError(404, "unknown-job", "no such job")
    state = request.app[STATE_KEY]
    cancelled = state.queue.cancel(job.key.client_id, job.key.job_id)
    assert cancelled is job
    return _job_response(state, job)


@routes.delete(
    "/api/jobs/by-ref/{jobRef}",
    audience={"external"},
    capability="jobs:cancel",
    params=JobRefParams,
)
async def cancel_by_ref(request: web.Request, *, params: JobRefParams) -> web.Response:
    return _cancel(request, _job(request, params))


@routes.delete(
    "/api/jobs/{clientId}/{jobId}",
    audience={"frontend"},
    capability="jobs:cancel",
    params=JobParams,
)
async def cancel(request: web.Request, *, params: JobParams) -> web.Response:
    return _cancel(request, _job(request, params))


@dataclass(frozen=True)
class ReplayQuery:
    after: str = "0"

    def __post_init__(self) -> None:
        if not self.after.isdigit():
            raise ValueError("after must be a non-negative integer")


@routes.get(
    "/api/jobs/by-ref/{jobRef}/events",
    audience={"operator"},
    capability="jobs:read",
    params=JobRefParams,
    query=ReplayQuery,
)
async def events(request: web.Request, *, params: JobRefParams, query: ReplayQuery) -> web.Response:
    state = request.app[STATE_KEY]
    job = state.queue.job_for_run(params.job_ref)
    if job is None or not principal_for(request).allows_in(job.scope, "jobs:read"):
        raise EndpointError(404, "unknown-job", "no such job")
    events = state.replay_events(job.run_id, int(query.after))
    if events is None:
        raise EndpointError(410, "resync-required", "The job event cursor is no longer retained.")
    return web.json_response({"events": events, "latestSeq": state.latest_seq(job.run_id)})


@routes.get("/api/queue/idle", audience={"supervisor"}, capability="queue:control")
async def queue_idle(request: web.Request) -> web.Response:
    queue = request.app[STATE_KEY].queue
    return web.json_response({"idle": not queue.pending() and not queue.running()})


def _publish_queue_state(state: ServerState) -> None:
    # A paused queue that looks live is misleading; never shed control-state changes.
    wire: dict[str, object] = {"type": "queue_state"}
    wire.update(state.queue.status())
    state.hub.publish(wire, client_id=None, droppable=False)


@routes.post("/api/queue/pause", audience={"operator"}, capability="queue:control")
async def pause(request: web.Request) -> web.Response:
    state = request.app[STATE_KEY]
    state.queue.pause()
    _publish_queue_state(state)
    return web.json_response(state.queue.status())


@routes.post("/api/queue/resume", audience={"operator"}, capability="queue:control")
async def resume(request: web.Request) -> web.Response:
    state = request.app[STATE_KEY]
    try:
        state.queue.resume()
    except RuntimeError as error:
        raise EndpointError(409, "queue-unavailable", str(error)) from error
    _publish_queue_state(state)
    return web.json_response(state.queue.status())


@dataclass(frozen=True)
class ClearBody:
    client_id: str | None = None

    def __post_init__(self) -> None:
        if self.client_id == "":
            raise ValueError("'clientId' must be a non-empty string when present")


@routes.post(
    "/api/queue/clear",
    audience={"operator"},
    capability="queue:control",
    body=ClearBody,
    body_optional=True,
)
async def clear(request: web.Request, *, body: ClearBody) -> web.Response:
    cleared = request.app[STATE_KEY].queue.clear(body.client_id)
    # Each cleared job already emitted its cancelled job_state transition.
    return web.json_response(
        {"cleared": [{"clientId": job.key.client_id, "jobId": job.key.job_id} for job in cleared]}
    )


@dataclass(frozen=True)
class RunParams:
    run_id: str


@dataclass(frozen=True)
class ScopeQuery:
    scope: str | None = None


def _scope(request: web.Request, value: str | None, capability: str) -> str:
    principal = principal_for(request)
    if principal.local:
        if value is None or not value.strip():
            raise invalid_request("scope is required (single-user: 'local')")
        return value.strip()
    if value is None:
        return resolve_scope(principal, capability, None)
    if not value or value != value.strip() or any(ch.isspace() for ch in value):
        raise invalid_request("scope must be a non-empty whitespace-free string")
    return value


def _scope_allowed(request: web.Request, scope: str, capability: str) -> bool:
    principal = principal_for(request)
    return principal is LOCAL_PRINCIPAL or principal.allows_in(scope, capability)


@dataclass(frozen=True)
class HistoryQuery(ScopeQuery):
    client_id: str = ""
    source_document: str = ""
    state: str = ""
    limit: int = 50
    cursor: str | None = None


@history_routes.get(
    "/api/history", audience={"frontend"}, capability="history:read", query=HistoryQuery
)
async def history(request: web.Request, *, query: HistoryQuery) -> web.Response:
    store = request.app[HISTORY_KEY]
    scope = _scope(request, query.scope, "history:read")
    limit = min(200, max(1, query.limit))
    bound = {"s": scope, "c": query.client_id, "d": query.source_document, "t": query.state}
    after = None
    if query.cursor:
        after = decode_cursor(query.cursor, bound)
    records = (
        await asyncio.to_thread(
            lambda: store.query(
                scope,
                client_id=query.client_id,
                source_document=query.source_document,
                state=query.state,
                limit=limit + 1,
                after=after,
            )
        )
        if _scope_allowed(request, scope, "history:read")
        else []
    )
    wire: dict[str, object] = {"records": [record.to_wire() for record in records[:limit]]}
    if len(records) > limit:
        last = records[limit - 1]
        wire["cursor"] = encode_cursor(bound, (last.finished_at, last.run_id))
    return web.json_response(wire)


@history_routes.get(
    "/api/history/{runId}",
    audience={"frontend"},
    capability="history:read",
    params=RunParams,
    query=ScopeQuery,
)
async def history_record(
    request: web.Request, *, params: RunParams, query: ScopeQuery
) -> web.Response:
    scope = _scope(request, query.scope, "history:read")
    record = (
        await asyncio.to_thread(request.app[HISTORY_KEY].get, scope, params.run_id)
        if _scope_allowed(request, scope, "history:read")
        else None
    )
    if record is None:
        raise EndpointError(404, "unknown-run", "no such run")
    return web.json_response(record.to_wire())


@history_routes.delete(
    "/api/history/{runId}",
    audience={"frontend"},
    capability="jobs:cancel",
    params=RunParams,
    query=ScopeQuery,
)
async def delete_history_record(
    request: web.Request, *, params: RunParams, query: ScopeQuery
) -> web.Response:
    scope = _scope(request, query.scope, "jobs:cancel")
    deleted = (
        await asyncio.to_thread(request.app[HISTORY_KEY].delete, scope, params.run_id)
        if _scope_allowed(request, scope, "jobs:cancel")
        else False
    )
    if not deleted:
        raise EndpointError(404, "unknown-run", "no such run")
    return web.Response(status=204)


@dataclass(frozen=True)
class ClearHistoryQuery(ScopeQuery):
    client_id: str = ""
    source_document: str = ""
    state: str = ""
    before: float | None = None


@history_routes.delete(
    "/api/history", audience={"frontend"}, capability="jobs:cancel", query=ClearHistoryQuery
)
async def clear_history(request: web.Request, *, query: ClearHistoryQuery) -> web.Response:
    store = request.app[HISTORY_KEY]
    scope = _scope(request, query.scope, "jobs:cancel")
    deleted = (
        await asyncio.to_thread(
            lambda: store.delete_where(
                scope,
                client_id=query.client_id,
                source_document=query.source_document,
                state=query.state,
                before=query.before,
            )
        )
        if _scope_allowed(request, scope, "jobs:cancel")
        else 0
    )
    return web.json_response({"deleted": deleted})


@dataclass(frozen=True)
class JournalQuery(ScopeQuery):
    after: int = 0
    limit: int = 500

    def __post_init__(self) -> None:
        if self.after < 0:
            raise ValueError("after must be non-negative")


@journal_routes.get(
    "/api/runs/{runId}/journal",
    audience={"frontend"},
    capability="jobs:read",
    params=RunParams,
    query=JournalQuery,
)
async def journal(request: web.Request, *, params: RunParams, query: JournalQuery) -> web.Response:
    scope = _scope(request, query.scope, "jobs:read")
    page = (
        await asyncio.to_thread(
            request.app[EXECUTION_JOURNAL_KEY].read_scoped,
            params.run_id,
            scope,
            after=query.after,
            limit=min(1000, max(1, query.limit)),
        )
        if _scope_allowed(request, scope, "jobs:read")
        else None
    )
    if page is None:
        raise EndpointError(404, "unknown-run", "no such run")
    return web.json_response(
        {
            "records": [record.to_wire() for record in page.records],
            "latestSeq": page.latest_seq,
            "coalescedBelow": page.coalesced_below,
        }
    )
