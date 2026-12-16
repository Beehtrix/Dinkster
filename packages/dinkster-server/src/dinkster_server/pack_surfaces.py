"""Host-owned HTTP adaptation for immutable pack extension declarations."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import cast

from aiohttp import web
from dinkster_protocol import ExtensionSnapshot, extension_behavior_hash
from dinkster_protocol.frontend_modules import FrontendModule
from dinkster_protocol.pack_surfaces import (
    PACK_ROUTE_TIMEOUT,
    PackRoute,
)
from dinkster_store.http_endpoints import (
    EndpointError,
    Handler,
    JsonBody,
    endpoint_for,
    install_routes,
)

PackRouteDispatch = Callable[
    [str, PackRoute, Mapping[str, object], str], Awaitable[dict[str, object]]
]
FrontendModuleRead = Callable[[str, FrontendModule], Awaitable[bytes]]


def install_pack_surfaces(
    app: web.Application,
    snapshot: Callable[[], ExtensionSnapshot],
    dispatch: PackRouteDispatch | None,
    read_module: FrontendModuleRead | None,
) -> None:
    """Static host paths resolve only entries selected by the current snapshot."""
    from .routes.pack_extensions import (
        SURFACES_KEY,
        ModuleParams,
        RouteParams,
        SurfaceControls,
        routes,
    )

    selected_key: web.RequestKey[tuple[str, PackRoute, str]] = web.RequestKey("selected_pack_route")

    async def guard(request: web.Request, handler: Handler) -> web.StreamResponse:
        endpoint = endpoint_for(request)
        assert endpoint is not None
        if endpoint.pack_surface != "route":
            return await handler(request)
        params = cast(RouteParams, endpoint.parameters(request))
        pack, route_id = params.pack_id, params.route_id
        selected = snapshot()
        digest = "sha256:" + extension_behavior_hash(selected)
        expected = request.headers.get("If-Match")
        if expected is not None and expected != digest:
            raise EndpointError(412, "precondition-failed", "The extension snapshot has changed.")
        declaration = next(
            (
                item
                for extension in selected.extensions
                if extension.id == pack
                for item in extension.routes
                if item.id == route_id
            ),
            None,
        )
        if declaration is None or dispatch is None:
            raise EndpointError(404, "not-found", "The pack route is not available.")
        if request.method != declaration.method:
            error = EndpointError(405, "method-not-allowed", "The pack route uses another method.")
            error.headers = {"Allow": declaration.method}
            raise error
        request[selected_key] = (pack, declaration, digest)
        return await handler(request)

    async def route(request: web.Request, params: RouteParams, body: JsonBody) -> web.Response:
        pack, declaration, digest = request[selected_key]
        assert dispatch is not None
        try:
            payload = declaration.request.validate(body.value)
        except ValueError:
            raise EndpointError(
                400,
                "pack-route-invalid-request",
                "The request does not match the pack route schema.",
            ) from None
        try:
            async with asyncio.timeout(PACK_ROUTE_TIMEOUT):
                result = await dispatch(pack, declaration, payload, digest)
            return web.json_response(
                declaration.response.validate(result),
                headers={"X-Dinkster-Extension-Snapshot": digest},
            )
        except TimeoutError:
            raise EndpointError(
                504, "pack-route-timeout", "The pack route exceeded its time limit."
            ) from None
        except KeyError:
            if "sha256:" + extension_behavior_hash(snapshot()) != digest:
                raise EndpointError(
                    412, "precondition-failed", "The extension snapshot has changed."
                ) from None
            raise EndpointError(404, "not-found", "The pack route is not available.") from None
        except Exception:
            raise EndpointError(
                502, "pack-route-failed", "The pack route could not return a valid answer."
            ) from None

    async def module(request: web.Request, params: ModuleParams) -> web.Response:
        pack, entry, digest = params.pack_id, params.entry_id, params.digest
        declaration = next(
            (
                item
                for extension in snapshot().extensions
                if extension.id == pack
                for item in extension.frontend_modules
                if item.id == entry and item.module_digest == digest
            ),
            None,
        )
        if declaration is None or read_module is None:
            raise EndpointError(404, "not-found", "The frontend module is not available.")
        try:
            body = await read_module(pack, declaration)
        except (OSError, ValueError, KeyError):
            raise EndpointError(404, "not-found", "The frontend module is not available.") from None
        return web.Response(
            body=body,
            content_type="text/javascript",
            charset="utf-8",
            headers={
                "Cache-Control": "private, max-age=31536000, immutable",
                "ETag": f'"{digest}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    app[SURFACES_KEY] = SurfaceControls(route, module)
    install_routes(app, routes, guard=guard)
