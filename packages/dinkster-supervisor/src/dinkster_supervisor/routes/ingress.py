"""The fleet ingress's job routes: engine paths it answers by job ownership.

Each route is an engine route at the engine's own method and path; the
ingress finds the member engine that owns the job and forwards the request
there, or fans out across members. The group stays out of the route
catalog because a client reaches these routes through the engine's own
declarations. The models hold only the fields the ingress reads; the
engine decodes the rest from the forwarded request. The ingress supplies
the behavior under ``INGRESS_KEY``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from aiohttp import web
from dinkster_store.http_endpoints import BodyLimit, Routes

from ..limits import INGRESS_JOB_SUBMISSION_LIMIT_BYTES

routes = Routes("ingress")


@dataclass(frozen=True)
class JobKey:
    client_id: str
    job_id: str


@dataclass(frozen=True)
class JobRefParams:
    job_ref: str


@dataclass(frozen=True)
class RunParams:
    run_id: str


@dataclass(frozen=True)
class HistoryQuery:
    scope: str
    client_id: str = ""
    source_document: str = ""
    state: str = ""
    limit: int = 50
    cursor: str | None = None

    def __post_init__(self) -> None:
        if not self.scope.strip():
            raise ValueError("scope is required (single-user: 'local')")


Forward = Callable[[web.Request], Awaitable[web.StreamResponse]]


@dataclass(frozen=True)
class IngressControls:
    """The ingress's answers; a forward sends the request on unchanged."""

    submit: Callable[[web.Request, JobKey], Awaitable[web.StreamResponse]]
    events: Forward
    by_key: Callable[[web.Request, JobKey], Awaitable[web.StreamResponse]]
    by_ref: Callable[[web.Request, str, bool], Awaitable[web.StreamResponse]]
    history: Callable[[web.Request, HistoryQuery], Awaitable[web.StreamResponse]]
    health: Forward


INGRESS_KEY: web.AppKey[IngressControls] = web.AppKey("ingress_controls")


@routes.post(
    "/api/jobs",
    audience={"frontend", "operator"},
    capability=None,
    body=JobKey,
    body_limit=BodyLimit(INGRESS_JOB_SUBMISSION_LIMIT_BYTES, "job-body-too-large"),
)
async def submit(request: web.Request, *, body: JobKey) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].submit(request, body)


@routes.get("/api/events", audience={"frontend"}, capability=None)
async def events(request: web.Request) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].events(request)


# Declared before the job key routes, whose path also matches by-ref/<ref>.
# A by-ref status or cancel falls back to the job key ("by-ref", ref), as the
# engine's literal route does.
@routes.get(
    "/api/jobs/by-ref/{jobRef}",
    audience={"frontend", "operator"},
    capability=None,
    params=JobRefParams,
)
async def job_by_ref(request: web.Request, *, params: JobRefParams) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].by_ref(request, params.job_ref, True)


@routes.delete(
    "/api/jobs/by-ref/{jobRef}",
    audience={"external"},
    capability=None,
    params=JobRefParams,
)
async def cancel_by_ref(request: web.Request, *, params: JobRefParams) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].by_ref(request, params.job_ref, True)


@routes.get(
    "/api/jobs/by-ref/{jobRef}/events",
    audience={"operator"},
    capability=None,
    params=JobRefParams,
)
async def job_events(request: web.Request, *, params: JobRefParams) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].by_ref(request, params.job_ref, False)


@routes.get(
    "/api/jobs/{clientId}/{jobId}",
    audience={"frontend", "operator"},
    capability=None,
    params=JobKey,
)
async def job(request: web.Request, *, params: JobKey) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].by_key(request, params)


@routes.delete(
    "/api/jobs/{clientId}/{jobId}",
    audience={"frontend"},
    capability=None,
    params=JobKey,
)
async def cancel(request: web.Request, *, params: JobKey) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].by_key(request, params)


@routes.get("/api/values", audience={"frontend"}, capability=None, query=JobKey)
async def value(request: web.Request, *, query: JobKey) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].by_key(request, query)


@routes.get("/api/history/{runId}", audience={"frontend"}, capability=None, params=RunParams)
async def history_entry(request: web.Request, *, params: RunParams) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].by_ref(request, params.run_id, False)


@routes.get("/api/history", audience={"frontend"}, capability=None, query=HistoryQuery)
async def history(request: web.Request, *, query: HistoryQuery) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].history(request, query)


@routes.get("/api/health", audience={"operator", "supervisor"}, capability=None)
async def health(request: web.Request) -> web.StreamResponse:
    return await request.app[INGRESS_KEY].health(request)
