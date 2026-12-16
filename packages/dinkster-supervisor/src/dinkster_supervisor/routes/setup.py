"""Home's installation jobs: review a plan, start the reviewed plan, and
watch or cancel the job it runs.

Each operation has a plan route that reviews it and a start route that runs
the reviewed plan by its ``planId``: setup of a new installation, and an
installation's update, check, cleanup, restore, move, removal and
development build. Home runs one job at a time. Home supplies the behavior
as one ``SetupControls`` under ``SETUP_CONTROLS_KEY``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, cast

from aiohttp import web
from dinkster_store.http_endpoints import JsonBody, Routes, invalid_request

from .installations import InstallationRoot

routes = Routes("setup")

Operation = Literal[
    "setup", "update", "check", "cleanup", "restore", "move", "remove", "development"
]


@dataclass(frozen=True)
class SetupQuery:
    root: str | None = None
    channel: str = "nightly"
    variant: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.channel not in {"stable", "nightly"}:
            raise ValueError("Choose the stable or nightly channel.")


@dataclass(frozen=True)
class RestoreQuery:
    root: str
    entry: int

    def __post_init__(self) -> None:
        InstallationRoot(self.root)
        if self.entry < 1:
            raise ValueError("Choose a positive history entry.")


@dataclass(frozen=True)
class MoveForm:
    root: str
    destination: str


@dataclass(frozen=True)
class StartBody:
    plan_id: str


@dataclass(frozen=True)
class JobParams:
    id: str


@dataclass(frozen=True)
class SetupControls:
    """Home's answers to its job routes."""

    plan_setup: Callable[[web.Request, SetupQuery], Awaitable[web.Response]]
    plan_update: Callable[[web.Request, str], Awaitable[web.Response]]
    plan_maintenance: Callable[
        [web.Request, str, Literal["check", "cleanup"]], Awaitable[web.Response]
    ]
    plan_restore: Callable[[web.Request, RestoreQuery], Awaitable[web.Response]]
    plan_sources: Callable[
        [web.Request, Literal["move", "remove", "development"], dict[str, object]],
        Awaitable[web.Response],
    ]
    start: Callable[[web.Request, Operation, str], Awaitable[web.Response]]
    active_job: Callable[[web.Request], Awaitable[web.Response]]
    job: Callable[[web.Request, str, bool], Awaitable[web.Response]]


SETUP_CONTROLS_KEY: web.AppKey[SetupControls] = web.AppKey("setup_controls")


def _controls(request: web.Request) -> SetupControls:
    return request.app[SETUP_CONTROLS_KEY]


@routes.get(
    "/supervisor/setup", audience={"frontend"}, capability=None, query=SetupQuery, strict=True
)
async def plan_setup(request: web.Request, *, query: SetupQuery) -> web.Response:
    return await _controls(request).plan_setup(request, query)


@routes.get(
    "/supervisor/installations/update",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
    strict=True,
)
async def plan_update(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await _controls(request).plan_update(request, query.root)


@routes.get(
    "/supervisor/installations/check",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
    strict=True,
)
async def plan_check(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await _controls(request).plan_maintenance(request, query.root, "check")


@routes.get(
    "/supervisor/installations/cleanup",
    audience={"frontend"},
    capability=None,
    query=InstallationRoot,
    strict=True,
)
async def plan_cleanup(request: web.Request, *, query: InstallationRoot) -> web.Response:
    return await _controls(request).plan_maintenance(request, query.root, "cleanup")


@routes.get(
    "/supervisor/installations/restore",
    audience={"frontend"},
    capability=None,
    query=RestoreQuery,
    strict=True,
)
async def plan_restore(request: web.Request, *, query: RestoreQuery) -> web.Response:
    return await _controls(request).plan_restore(request, query)


@routes.post(
    "/supervisor/installations/move/plan",
    audience={"frontend"},
    capability=None,
    body=MoveForm,
    strict=True,
)
async def plan_move(request: web.Request, *, body: MoveForm) -> web.Response:
    form: dict[str, object] = {"root": body.root, "destination": body.destination}
    return await _controls(request).plan_sources(request, "move", form)


@routes.post(
    "/supervisor/installations/remove/plan",
    audience={"frontend"},
    capability=None,
    body=InstallationRoot,
    strict=True,
)
async def plan_remove(request: web.Request, *, body: InstallationRoot) -> web.Response:
    return await _controls(request).plan_sources(request, "remove", {"root": body.root})


@routes.post(
    "/supervisor/installations/development/plan",
    audience={"frontend"},
    capability=None,
    body=JsonBody,
)
async def plan_development(request: web.Request, *, body: JsonBody) -> web.Response:
    """The development form is domain input: each field's refusal is part of the plan."""
    value: object = body.value
    if not isinstance(value, dict):
        raise invalid_request("Supply a source form.")
    form = cast("dict[str, object]", value)
    if set(form) - {"root", "engine", "packs", "editor", "name"}:
        raise invalid_request("Unknown form field.")
    return await _controls(request).plan_sources(request, "development", form)


@routes.post(
    "/supervisor/setup", audience={"frontend"}, capability=None, body=StartBody, strict=True
)
async def start_setup(request: web.Request, *, body: StartBody) -> web.Response:
    return await _controls(request).start(request, "setup", body.plan_id)


@routes.post(
    "/supervisor/installations/update",
    audience={"frontend"},
    capability=None,
    body=StartBody,
    strict=True,
)
async def start_update(request: web.Request, *, body: StartBody) -> web.Response:
    return await _controls(request).start(request, "update", body.plan_id)


@routes.post(
    "/supervisor/installations/check",
    audience={"frontend"},
    capability=None,
    body=StartBody,
    strict=True,
)
async def start_check(request: web.Request, *, body: StartBody) -> web.Response:
    return await _controls(request).start(request, "check", body.plan_id)


@routes.post(
    "/supervisor/installations/cleanup",
    audience={"frontend"},
    capability=None,
    body=StartBody,
    strict=True,
)
async def start_cleanup(request: web.Request, *, body: StartBody) -> web.Response:
    return await _controls(request).start(request, "cleanup", body.plan_id)


@routes.post(
    "/supervisor/installations/restore",
    audience={"frontend"},
    capability=None,
    body=StartBody,
    strict=True,
)
async def start_restore(request: web.Request, *, body: StartBody) -> web.Response:
    return await _controls(request).start(request, "restore", body.plan_id)


@routes.post(
    "/supervisor/installations/move",
    audience={"frontend"},
    capability=None,
    body=StartBody,
    strict=True,
)
async def start_move(request: web.Request, *, body: StartBody) -> web.Response:
    return await _controls(request).start(request, "move", body.plan_id)


@routes.post(
    "/supervisor/installations/remove",
    audience={"frontend"},
    capability=None,
    body=StartBody,
    strict=True,
)
async def start_remove(request: web.Request, *, body: StartBody) -> web.Response:
    return await _controls(request).start(request, "remove", body.plan_id)


@routes.post(
    "/supervisor/installations/development",
    audience={"frontend"},
    capability=None,
    body=StartBody,
    strict=True,
)
async def start_development(request: web.Request, *, body: StartBody) -> web.Response:
    return await _controls(request).start(request, "development", body.plan_id)


@routes.get("/supervisor/setup/active", audience={"frontend"}, capability=None)
async def active_job(request: web.Request) -> web.Response:
    return await _controls(request).active_job(request)


@routes.get("/supervisor/setup/{id}", audience={"frontend"}, capability=None, params=JobParams)
async def setup_job(request: web.Request, *, params: JobParams) -> web.Response:
    return await _controls(request).job(request, params.id, False)


@routes.delete("/supervisor/setup/{id}", audience={"frontend"}, capability=None, params=JobParams)
async def cancel_setup_job(request: web.Request, *, params: JobParams) -> web.Response:
    return await _controls(request).job(request, params.id, True)


@routes.get(
    "/supervisor/installations/jobs/{id}", audience={"frontend"}, capability=None, params=JobParams
)
async def installation_job(request: web.Request, *, params: JobParams) -> web.Response:
    return await _controls(request).job(request, params.id, False)


@routes.delete(
    "/supervisor/installations/jobs/{id}", audience={"frontend"}, capability=None, params=JobParams
)
async def cancel_installation_job(request: web.Request, *, params: JobParams) -> web.Response:
    return await _controls(request).job(request, params.id, True)
