"""Management API for persistent declarative resolver-index subscriptions."""

from __future__ import annotations

import asyncio

from aiohttp import web
from dinkster_assets import (
    ResolverIndexError,
    ResolverSubscriptionError,
    ResolverSubscriptionStore,
)
from dinkster_server import STATE_KEY
from dinkster_server.routes.resolver import (
    RESOLVER_CONTROLS_KEY,
    RefreshBody,
    ResolverControls,
    SubscribeBody,
    SubscriptionParams,
    routes,
)
from dinkster_store.http_endpoints import EndpointError, install_routes

__all__ = ["RESOLVER_INDEXES_KEY", "add_resolver_index_routes"]

RESOLVER_INDEXES_KEY: web.AppKey[ResolverSubscriptionStore] = web.AppKey(
    "dinkster_resolver_indexes"
)


def _publish(app: web.Application) -> None:
    app[STATE_KEY].hub.publish(
        {"type": "resolver_indexes_changed"},
        client_id=None,
        droppable=False,
    )


async def handle_resolver_indexes_list(request: web.Request) -> web.Response:
    store = request.app[RESOLVER_INDEXES_KEY]
    try:
        subscriptions = await asyncio.to_thread(store.subscriptions)
    except ResolverSubscriptionError as exc:
        raise EndpointError(503, "service-unavailable", str(exc)) from exc
    return web.json_response(
        {"subscriptions": [subscription.descriptor() for subscription in subscriptions]}
    )


async def handle_resolver_index_subscribe(
    request: web.Request, body: SubscribeBody
) -> web.Response:
    store = request.app[RESOLVER_INDEXES_KEY]
    try:
        subscription = await asyncio.to_thread(store.subscribe, body.source)
    except (ResolverIndexError, ResolverSubscriptionError) as exc:
        raise EndpointError(400, "invalid-request", str(exc)) from exc
    _publish(request.app)
    return web.json_response(subscription.descriptor(), status=201)


async def handle_resolver_index_unsubscribe(
    request: web.Request, params: SubscriptionParams
) -> web.Response:
    store = request.app[RESOLVER_INDEXES_KEY]
    subscription_id = params.subscription_id
    try:
        removed = await asyncio.to_thread(store.unsubscribe, subscription_id)
    except ResolverSubscriptionError as exc:
        raise EndpointError(503, "service-unavailable", str(exc)) from exc
    if not removed:
        raise EndpointError(
            404, "not-found", f"unknown resolver index subscription: {subscription_id}"
        )
    _publish(request.app)
    return web.json_response({"removed": subscription_id})


async def handle_resolver_indexes_refresh(request: web.Request, body: RefreshBody) -> web.Response:
    store = request.app[RESOLVER_INDEXES_KEY]
    try:
        refreshed = await asyncio.to_thread(
            store.refresh,
            body.id,
        )
    except ResolverSubscriptionError as exc:
        raise EndpointError(404, "not-found", str(exc)) from exc
    if refreshed:
        _publish(request.app)
    return web.json_response({"refreshed": refreshed})


def add_resolver_index_routes(
    app: web.Application,
    store: ResolverSubscriptionStore,
    *,
    official_url: str | None = None,
    official_provider_id: str | None = None,
) -> None:
    if not app[STATE_KEY].settings.features["resolver"]["enabled"]:
        return
    app[RESOLVER_INDEXES_KEY] = store
    app[RESOLVER_CONTROLS_KEY] = ResolverControls(
        list=handle_resolver_indexes_list,
        subscribe=handle_resolver_index_subscribe,
        unsubscribe=handle_resolver_index_unsubscribe,
        refresh=handle_resolver_indexes_refresh,
    )
    install_routes(app, routes)

    async def refresh_on_startup(app: web.Application) -> None:
        try:
            bootstrapped = await asyncio.to_thread(
                store.bootstrap_official, official_url, official_provider_id
            )
        except (OSError, ResolverIndexError, ResolverSubscriptionError) as exc:
            app.logger.warning("official resolver bootstrap refused: %s", exc)
        else:
            if bootstrapped is not None:
                _publish(app)
        try:
            refreshed = await asyncio.to_thread(store.refresh)
        except (OSError, ResolverSubscriptionError) as exc:
            app.logger.warning("resolver index startup refresh failed: %s", exc)
            return
        if refreshed:
            _publish(app)

    app.on_startup.append(refresh_on_startup)
