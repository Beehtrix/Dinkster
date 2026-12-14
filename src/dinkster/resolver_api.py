"""Management API for persistent declarative resolver-index subscriptions."""

from __future__ import annotations

import asyncio
import json
from typing import cast

from aiohttp import web
from dinkster_assets import (
    ResolverIndexError,
    ResolverSubscriptionError,
    ResolverSubscriptionStore,
)
from dinkster_security.auth import machine_access_enabled
from dinkster_server import STATE_KEY
from dinkster_server.auth import principal_for

__all__ = ["RESOLVER_INDEXES_KEY", "add_resolver_index_routes"]

RESOLVER_INDEXES_KEY: web.AppKey[ResolverSubscriptionStore] = web.AppKey(
    "dinkster_resolver_indexes"
)


def _json_error(status: int, message: str) -> web.Response:
    return web.json_response({"error": message}, status=status)


def _operation_error(request: web.Request, status: int, error: Exception) -> web.Response:
    message = (
        "Resolver index operation failed."
        if machine_access_enabled(request)
        and "see-machine-details" not in principal_for(request).machine_permissions
        else str(error)
    )
    return _json_error(status, message)


def _descriptor(request: web.Request, descriptor: dict[str, object]) -> dict[str, object]:
    if (
        machine_access_enabled(request)
        and "see-machine-details" not in principal_for(request).machine_permissions
    ):
        descriptor = dict(descriptor)
        if descriptor.get("sourceType") == "local":
            descriptor.pop("source", None)
        if descriptor.get("error"):
            descriptor["error"] = "Resolver index operation failed."
    return descriptor


async def _json_body(request: web.Request) -> dict[str, object] | web.Response:
    try:
        raw = cast("object", await request.json())
    except json.JSONDecodeError as exc:
        return _json_error(400, f"invalid JSON: {exc}")
    if not isinstance(raw, dict):
        return _json_error(400, "request body must be an object")
    return cast("dict[str, object]", raw)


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
        return _operation_error(request, 503, exc)
    return web.json_response(
        {
            "subscriptions": [
                _descriptor(request, subscription.descriptor()) for subscription in subscriptions
            ]
        }
    )


async def handle_resolver_index_subscribe(request: web.Request) -> web.Response:
    body = await _json_body(request)
    if isinstance(body, web.Response):
        return body
    if set(body) != {"source"} or not isinstance(body.get("source"), str):
        return _json_error(400, "request body requires only a string 'source' field")
    store = request.app[RESOLVER_INDEXES_KEY]
    try:
        subscription = await asyncio.to_thread(store.subscribe, cast("str", body["source"]))
    except (ResolverIndexError, ResolverSubscriptionError) as exc:
        return _operation_error(request, 400, exc)
    _publish(request.app)
    return web.json_response(_descriptor(request, subscription.descriptor()), status=201)


async def handle_resolver_index_unsubscribe(request: web.Request) -> web.Response:
    store = request.app[RESOLVER_INDEXES_KEY]
    subscription_id = request.match_info["subscriptionId"]
    try:
        removed = await asyncio.to_thread(store.unsubscribe, subscription_id)
    except ResolverSubscriptionError as exc:
        return _operation_error(request, 503, exc)
    if not removed:
        return _json_error(404, f"unknown resolver index subscription: {subscription_id}")
    _publish(request.app)
    return web.json_response({"removed": subscription_id})


async def handle_resolver_indexes_refresh(request: web.Request) -> web.Response:
    body = await _json_body(request)
    if isinstance(body, web.Response):
        return body
    unknown = set(body) - {"id"}
    subscription_id = body.get("id")
    if unknown or (subscription_id is not None and not isinstance(subscription_id, str)):
        return _json_error(400, "request body accepts only an optional string 'id' field")
    store = request.app[RESOLVER_INDEXES_KEY]
    try:
        refreshed = await asyncio.to_thread(
            store.refresh,
            cast("str | None", subscription_id),
        )
    except ResolverSubscriptionError as exc:
        return _operation_error(request, 404, exc)
    if refreshed:
        _publish(request.app)
    return web.json_response({"refreshed": [_descriptor(request, row) for row in refreshed]})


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
    app.router.add_get("/api/assets/resolver-indexes", handle_resolver_indexes_list)
    app.router.add_post("/api/assets/resolver-indexes", handle_resolver_index_subscribe)
    app.router.add_post("/api/assets/resolver-indexes/refresh", handle_resolver_indexes_refresh)
    app.router.add_delete(
        "/api/assets/resolver-indexes/{subscriptionId}", handle_resolver_index_unsubscribe
    )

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
