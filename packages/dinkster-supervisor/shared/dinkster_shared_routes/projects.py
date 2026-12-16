"""Project HTTP contracts; each host supplies its library and live engine facts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, cast

from aiohttp import web
from dinkster_library.client import MAX_MESSAGE
from dinkster_store.http_endpoints import BodyLimit, JsonBody, Routes, invalid_request

from . import library_errors


class ProjectCall(Protocol):
    async def __call__(
        self, request: web.Request, operation: str, **arguments: object
    ) -> dict[str, object]: ...


PROJECT_CALL_KEY: web.AppKey[ProjectCall] = web.AppKey("project_call")
routes = Routes("projects")


@dataclass(frozen=True)
class ProjectParams:
    project: str


@dataclass(frozen=True)
class ProjectsQuery:
    cursor: str | None = None
    limit: int | None = None
    environment: str | None = None
    include_deleted: str | None = None

    def __post_init__(self) -> None:
        if self.include_deleted not in (None, "true", "false"):
            raise ValueError("includeDeleted must be true or false")


@dataclass(frozen=True)
class OutputsQuery:
    limit: int = 24
    cursor: str | None = None


async def call(
    request: web.Request, operation: str, arguments: dict[str, object], *, mutating: bool = False
) -> web.Response:
    with library_errors(mutating=mutating):
        result = await request.app[PROJECT_CALL_KEY](request, operation, **arguments)
    headers = (
        {"Cache-Control": "no-store"}
        if operation in {"projects.needs", "projects.removal"}
        else None
    )
    return web.json_response(result, headers=headers)


def project_body(body: JsonBody) -> dict[str, object]:
    # Project documents (including startWith workflow content and patch fields)
    # belong to the helper's versioned domain decoder. Preserve absent vs null.
    raw = body.value
    if not isinstance(raw, dict):
        raise invalid_request("request body must be an object")
    return cast("dict[str, object]", raw)


@routes.get("/api/projects", audience={"frontend"}, capability="assets:read", query=ProjectsQuery)
async def list_projects(request: web.Request, *, query: ProjectsQuery) -> web.Response:
    arguments: dict[str, object] = {
        key: value
        for key, value in (
            ("cursor", query.cursor),
            ("limit", query.limit),
            ("environment", query.environment),
        )
        if value is not None
    }
    if query.include_deleted is not None:
        arguments["includeDeleted"] = query.include_deleted == "true"
    return await call(request, "projects.list", arguments)


@routes.post(
    "/api/projects",
    audience={"frontend"},
    capability="assets:write",
    body=JsonBody,
    body_limit=BodyLimit(MAX_MESSAGE),
)
async def register(request: web.Request, *, body: JsonBody) -> web.Response:
    return await call(request, "projects.register", project_body(body), mutating=True)


@routes.get(
    "/api/projects/{project}", audience={"frontend"}, capability="assets:read", params=ProjectParams
)
async def get_project(request: web.Request, *, params: ProjectParams) -> web.Response:
    return await call(request, "projects.get", {"id": params.project})


@routes.patch(
    "/api/projects/{project}",
    audience={"frontend"},
    capability="assets:write",
    params=ProjectParams,
    body=JsonBody,
)
async def patch(request: web.Request, *, params: ProjectParams, body: JsonBody) -> web.Response:
    value = project_body(body)
    patch = value.get("patch")
    if isinstance(patch, dict) and set(cast("dict[str, object]", patch)) - {
        "name",
        "packs",
        "environment",
    }:
        raise invalid_request("unknown or immutable project patch field")
    return await call(request, "projects.patch", {**value, "id": params.project}, mutating=True)


@routes.delete(
    "/api/projects/{project}",
    audience={"frontend"},
    capability="assets:write",
    params=ProjectParams,
    body=JsonBody,
)
async def delete(request: web.Request, *, params: ProjectParams, body: JsonBody) -> web.Response:
    return await call(
        request, "projects.delete", {**project_body(body), "id": params.project}, mutating=True
    )


@routes.get(
    "/api/projects/{project}/needs",
    audience={"frontend"},
    capability="assets:read",
    params=ProjectParams,
)
async def needs(request: web.Request, *, params: ProjectParams) -> web.Response:
    return await call(request, "projects.needs", {"id": params.project})


@routes.get(
    "/api/projects/{project}/usage",
    audience={"frontend"},
    capability="assets:read",
    params=ProjectParams,
)
async def usage(request: web.Request, *, params: ProjectParams) -> web.Response:
    return await call(request, "projects.usage", {"id": params.project})


@routes.get(
    "/api/projects/{project}/removal",
    audience={"frontend"},
    capability="assets:read",
    params=ProjectParams,
)
async def removal(request: web.Request, *, params: ProjectParams) -> web.Response:
    return await call(request, "projects.removal", {"id": params.project})


@routes.post(
    "/api/projects/{project}/opened",
    audience={"frontend"},
    capability="assets:write",
    params=ProjectParams,
)
async def opened(request: web.Request, *, params: ProjectParams) -> web.Response:
    return await call(request, "projects.opened", {"id": params.project})


@routes.get(
    "/api/projects/{project}/outputs",
    audience={"frontend"},
    capability="assets:read",
    params=ProjectParams,
    query=OutputsQuery,
)
async def outputs(
    request: web.Request, *, params: ProjectParams, query: OutputsQuery
) -> web.Response:
    arguments: dict[str, object] = {
        "scope": "local",
        "project": params.project,
        "origin": "produced",
        "ownedOnly": True,
        "limit": min(200, max(1, query.limit)),
    }
    if query.cursor is not None:
        arguments["cursor"] = query.cursor
    return await call(request, "assets.list", arguments)
