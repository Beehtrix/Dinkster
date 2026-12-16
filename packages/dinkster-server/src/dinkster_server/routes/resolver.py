"""Resolver subscriptions and legacy asset-name lookup."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import cast

from aiohttp import web
from dinkster_assets import is_digest
from dinkster_store.http_endpoints import JsonBody, Routes

routes = Routes("resolver")
guess_routes = Routes("assetGuess")


@dataclass(frozen=True)
class SubscriptionParams:
    subscription_id: str


@dataclass(frozen=True)
class SubscribeBody:
    source: str


@dataclass(frozen=True)
class RefreshBody:
    id: str | None = None


@dataclass(frozen=True)
class GuessBody:
    names: list[str]
    project: str = field(default="default", metadata={"reject_null": True})
    digest_hints: JsonBody = field(default_factory=lambda: JsonBody({}))

    def __post_init__(self) -> None:
        if not self.names or any(not name.strip() for name in self.names):
            raise ValueError("'names' must be a non-empty list of strings")
        if len(self.names) > 64:
            raise ValueError("'names' accepts at most 64 entries")
        if any(len(name) > 1024 for name in self.names):
            raise ValueError("names must be at most 1024 characters")
        raw_hints = self.digest_hints.value
        if not isinstance(raw_hints, dict):
            raise ValueError("'digestHints' must be an object")
        hints = cast(dict[str, object], raw_hints)
        if len(hints) > 64:
            raise ValueError("'digestHints' accepts at most 64 entries")
        if any(name not in self.names for name in hints):
            raise ValueError("'digestHints' keys must exactly match a requested name")
        if any(not isinstance(digest, str) or not is_digest(digest) for digest in hints.values()):
            raise ValueError("'digestHints' values must be canonical lowercase BLAKE3 digests")


@dataclass(frozen=True)
class ResolverControls:
    list: Callable[[web.Request], Awaitable[web.Response]]
    subscribe: Callable[[web.Request, SubscribeBody], Awaitable[web.Response]]
    unsubscribe: Callable[[web.Request, SubscriptionParams], Awaitable[web.Response]]
    refresh: Callable[[web.Request, RefreshBody], Awaitable[web.Response]]


RESOLVER_CONTROLS_KEY: web.AppKey[ResolverControls] = web.AppKey("resolver_controls")
GUESS_KEY: web.AppKey[Callable[[web.Request, GuessBody], Awaitable[web.Response]]] = web.AppKey(
    "asset_guess"
)


@routes.get("/api/assets/resolver-indexes", audience={"operator"}, capability="assets:read")
async def list_subscriptions(request: web.Request) -> web.Response:
    return await request.app[RESOLVER_CONTROLS_KEY].list(request)


@routes.post(
    "/api/assets/resolver-indexes",
    audience={"operator"},
    capability="assets:write",
    body=SubscribeBody,
    strict="body",
)
async def subscribe(request: web.Request, *, body: SubscribeBody) -> web.Response:
    return await request.app[RESOLVER_CONTROLS_KEY].subscribe(request, body)


@routes.post(
    "/api/assets/resolver-indexes/refresh",
    audience={"operator"},
    capability="assets:write",
    body=RefreshBody,
    strict="body",
)
async def refresh(request: web.Request, *, body: RefreshBody) -> web.Response:
    return await request.app[RESOLVER_CONTROLS_KEY].refresh(request, body)


@routes.delete(
    "/api/assets/resolver-indexes/{subscriptionId}",
    audience={"operator"},
    capability="assets:write",
    params=SubscriptionParams,
)
async def unsubscribe(request: web.Request, *, params: SubscriptionParams) -> web.Response:
    return await request.app[RESOLVER_CONTROLS_KEY].unsubscribe(request, params)


@guess_routes.post(
    "/api/assets/guess",
    audience={"frontend"},
    capability="assets:read",
    body=GuessBody,
    strict="body",
)
async def guess(request: web.Request, *, body: GuessBody) -> web.Response:
    return await request.app[GUESS_KEY](request, body)
