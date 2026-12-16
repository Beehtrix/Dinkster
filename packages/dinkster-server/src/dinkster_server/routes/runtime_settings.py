"""Runtime settings and operator security prompts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast
from uuid import UUID

from aiohttp import web
from dinkster_graph import GraphNode
from dinkster_library import LibraryError
from dinkster_library.http_routes import library_error_body
from dinkster_store.http_endpoints import EndpointError, JsonBody, Routes, install_routes

from ..app import STATE_KEY
from ..auth import principal_for
from ..settings import (
    SETTINGS_CATEGORIES,
    SETTINGS_KEY,
    ComfyArgumentError,
    RuntimeSettings,
    SettingsError,
)

routes = Routes("runtimeSettings")


def _library_error(exc: LibraryError, *, mutating: bool = False) -> EndpointError:
    body = library_error_body(exc, mutating=mutating)
    stale = mutating and exc.code == "stale"
    return EndpointError(
        409 if stale else 503,
        "settings-stale" if stale else "settings-unavailable",
        str(body["message"]),
    )


@routes.get("/api/settings", audience={"frontend", "operator"}, capability="settings:read")
async def settings(request: web.Request) -> web.Response:
    try:
        return web.json_response(request.app[SETTINGS_KEY].payload())
    except LibraryError as exc:
        raise _library_error(exc) from exc


@dataclass(frozen=True)
class CategoryParams:
    category: str


@dataclass(frozen=True)
class ClearQuery:
    field: str | None = None


def _writable(request: web.Request, category: str) -> RuntimeSettings:
    runtime = request.app[SETTINGS_KEY]
    if category not in SETTINGS_CATEGORIES:
        raise EndpointError(
            400, "invalid-settings", f"unknown settings category: {category!r}", category=category
        )
    if category not in runtime.granted:
        raise EndpointError(
            403,
            "settings-changes-disabled",
            "Runtime changes are disabled for this settings category.",
            category=category,
            granted=runtime.granted,
        )
    return runtime


def _invalid_settings(exc: SettingsError, category: str) -> EndpointError:
    fields: dict[str, object] = {"category": category}
    if isinstance(exc, ComfyArgumentError):
        fields.update(offendingFlag=exc.flag, owner=exc.owner)
    return EndpointError(400, "invalid-settings", str(exc), **fields)


@routes.put(
    "/api/settings/{category}",
    audience={"frontend", "operator"},
    capability="settings:write",
    params=CategoryParams,
    body=JsonBody,
)
async def update(request: web.Request, *, params: CategoryParams, body: JsonBody) -> web.Response:
    runtime = _writable(request, params.category)
    try:
        return web.json_response(runtime.update(params.category, body.value))
    except LibraryError as exc:
        raise _library_error(exc, mutating=True) from exc
    except SettingsError as exc:
        raise _invalid_settings(exc, params.category) from exc


@routes.delete(
    "/api/settings/{category}",
    audience={"frontend", "operator"},
    capability="settings:write",
    params=CategoryParams,
    query=ClearQuery,
)
async def clear(request: web.Request, *, params: CategoryParams, query: ClearQuery) -> web.Response:
    runtime = _writable(request, params.category)
    try:
        return web.json_response(runtime.clear(params.category, query.field))
    except LibraryError as exc:
        raise _library_error(exc, mutating=True) from exc
    except SettingsError as exc:
        raise _invalid_settings(exc, params.category) from exc


class SecurityAnswers(Protocol):
    """Host-owned verified notices and continuation decisions."""

    def answer(self, registry: str, notice: UUID, revision: int, *, approved: bool) -> None: ...

    def decision(self, registry: str, notice: UUID, revision: int) -> str: ...


@dataclass(frozen=True)
class SecurityPrompts:
    status: Callable[[], dict[str, object]]
    answers: SecurityAnswers | None


SECURITY_KEY: web.AppKey[SecurityPrompts] = web.AppKey("security_prompts")
security_routes = Routes("runtimeSettings")


@security_routes.get("/api/security", audience={"operator"}, capability="settings:read")
async def security(request: web.Request) -> web.Response:
    result = request.app[SECURITY_KEY].status()
    principal = principal_for(request)
    work = list(cast("list[dict[str, object]]", result.get("work", [])))
    for job in request.app[STATE_KEY].queue.jobs():
        if not principal.allows_in(job.scope, "jobs:read"):
            continue
        node_types: set[str] = set()
        graphs = [job.graph]
        while graphs:
            for node in graphs.pop().nodes.values():
                if isinstance(node, GraphNode):
                    node_types.add(node.node_type)
                else:
                    graphs.append(node.body)
        work.append(
            {
                "kind": "job",
                "clientId": job.key.client_id,
                "jobId": job.key.job_id,
                "runId": job.run_id,
                "state": job.state,
                "workflow": job.source_document or None,
                "nodeTypes": sorted(node_types),
                "extensionSnapshotDigest": (
                    job.execution.extension_snapshot_digest if job.execution is not None else None
                ),
            }
        )
    result["work"] = work
    result["workInventory"] = {
        "workers": "registered",
        "jobs": "visible-queue-and-retained-history",
        "attribution": "Submitted job graphs, not proof of execution or incident impact.",
    }
    return web.json_response(result)


@dataclass(frozen=True)
class SecurityAnswerBody:
    registry: str
    notice: str
    revision: int
    approved: bool

    def __post_init__(self) -> None:
        UUID(self.notice)
        if self.revision < 1:
            raise ValueError("revision must be a positive integer")


@security_routes.post(
    "/api/security/answers",
    audience={"operator"},
    capability="settings:write",
    body=SecurityAnswerBody,
)
async def answer_security(request: web.Request, *, body: SecurityAnswerBody) -> web.Response:
    if not principal_for(request).is_operator:
        raise EndpointError(
            403, "security-authority-required", "Security answers require human settings authority."
        )
    answers = request.app[SECURITY_KEY].answers
    if answers is None:
        raise EndpointError(
            409, "security-unavailable", "Security trust is not provisioned for this install."
        )
    notice = UUID(body.notice)
    try:
        answers.answer(body.registry, notice, body.revision, approved=body.approved)
    except (ValueError, TypeError) as exc:
        raise EndpointError(400, "invalid-request", str(exc)) from exc
    return web.json_response(
        {
            "registry": body.registry,
            "notice": str(notice),
            "revision": body.revision,
            "decision": answers.decision(body.registry, notice, body.revision),
            "automaticResume": False,
        }
    )


def add_security_routes(
    app: web.Application,
    status: Callable[[], dict[str, object]],
    answers: SecurityAnswers | None,
) -> None:
    app[SECURITY_KEY] = SecurityPrompts(status, answers)
    install_routes(app, security_routes)
