"""External native and OpenAI adapters over the engine's generation service."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from aiohttp import web
from dinkster_store.http_endpoints import JsonBody, Routes

routes = Routes("generation", error_headers={"Cache-Control": "no-store"})


@dataclass(frozen=True)
class SessionParams:
    session_id: str


@dataclass(frozen=True)
class ModelBody:
    model: str

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")


@dataclass(frozen=True)
class GenerationControls:
    native: Callable[[web.Request, JsonBody], Awaitable[web.StreamResponse]]
    models: Callable[[web.Request], Awaitable[web.Response]]
    load: Callable[[web.Request, ModelBody], Awaitable[web.Response]]
    unload: Callable[[web.Request, ModelBody], Awaitable[web.Response]]
    close_session: Callable[[web.Request, SessionParams], Awaitable[web.Response]]
    completions: Callable[[web.Request, JsonBody], Awaitable[web.StreamResponse]]
    chat_completions: Callable[[web.Request, JsonBody], Awaitable[web.StreamResponse]]
    responses: Callable[[web.Request, JsonBody], Awaitable[web.StreamResponse]]


CONTROLS_KEY: web.AppKey[GenerationControls] = web.AppKey("generation_controls")


# The three protocol documents have variant prompt/message, sampler and
# continuation shapes. Their domain adapters validate the decoded JSON value.
@routes.post("/api/generation", audience={"external"}, capability="jobs:submit", body=JsonBody)
async def native(request: web.Request, *, body: JsonBody) -> web.StreamResponse:
    return await request.app[CONTROLS_KEY].native(request, body)


@routes.get("/api/generation/models", audience={"external"}, capability=None)
async def models(request: web.Request) -> web.Response:
    return await request.app[CONTROLS_KEY].models(request)


@routes.post(
    "/api/generation/models/load",
    audience={"external"},
    capability="settings:write",
    body=ModelBody,
    strict=True,
)
async def load(request: web.Request, *, body: ModelBody) -> web.Response:
    return await request.app[CONTROLS_KEY].load(request, body)


@routes.post(
    "/api/generation/models/unload",
    audience={"external"},
    capability="settings:write",
    body=ModelBody,
    strict=True,
)
async def unload(request: web.Request, *, body: ModelBody) -> web.Response:
    return await request.app[CONTROLS_KEY].unload(request, body)


@routes.delete(
    "/api/generation/sessions/{sessionId}",
    audience={"external"},
    capability="sessions:write",
    params=SessionParams,
)
async def close_session(request: web.Request, *, params: SessionParams) -> web.Response:
    return await request.app[CONTROLS_KEY].close_session(request, params)


@routes.get("/v1/models", audience={"external"}, capability=None, error_envelope="openai")
async def openai_models(request: web.Request) -> web.Response:
    return await request.app[CONTROLS_KEY].models(request)


@routes.post(
    "/v1/completions",
    audience={"external"},
    capability="jobs:submit",
    body=JsonBody,
    error_envelope="openai",
)
async def completions(request: web.Request, *, body: JsonBody) -> web.StreamResponse:
    return await request.app[CONTROLS_KEY].completions(request, body)


@routes.post(
    "/v1/chat/completions",
    audience={"external"},
    capability="jobs:submit",
    body=JsonBody,
    error_envelope="openai",
)
async def chat_completions(request: web.Request, *, body: JsonBody) -> web.StreamResponse:
    return await request.app[CONTROLS_KEY].chat_completions(request, body)


@routes.post(
    "/v1/responses",
    audience={"external"},
    capability="jobs:submit",
    body=JsonBody,
    error_envelope="openai",
)
async def responses(request: web.Request, *, body: JsonBody) -> web.StreamResponse:
    return await request.app[CONTROLS_KEY].responses(request, body)
