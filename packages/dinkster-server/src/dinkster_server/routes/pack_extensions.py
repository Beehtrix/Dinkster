"""Host-owned entry points for snapshot-selected pack extension surfaces."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from aiohttp import web
from dinkster_protocol.frontend_modules import FRONTEND_ASSET_PATH
from dinkster_protocol.lookups import (
    LOOKUP_REQUEST_MAX_BYTES,
    LOOKUPS_PATH,
    LookupRequest,
    lookup_request_from_wire,
)
from dinkster_protocol.pack_functions import (
    PACK_FUNCTION_PATH,
    PACK_FUNCTION_REQUEST_MAX_BYTES,
    PackFunctionRequest,
)
from dinkster_protocol.pack_surfaces import PACK_JSON_MAX_BYTES, PACK_ROUTE_PATH
from dinkster_store.http_endpoints import BodyLimit, JsonBody, Routes

lookup_routes = Routes("packExtensions")
function_routes = Routes("packExtensions")
routes = Routes("packExtensions")


@dataclass(frozen=True)
class RouteParams:
    pack_id: str = field(metadata={"wire_name": "pack_id"})
    route_id: str = field(metadata={"wire_name": "route_id"})


@dataclass(frozen=True)
class ModuleParams:
    pack_id: str = field(metadata={"wire_name": "pack_id"})
    digest: str
    entry_id: str = field(metadata={"wire_name": "entry_id"})


@dataclass(frozen=True)
class SurfaceControls:
    route: Callable[[web.Request, RouteParams, JsonBody], Awaitable[web.Response]]
    module: Callable[[web.Request, ModuleParams], Awaitable[web.Response]]


SURFACES_KEY: web.AppKey[SurfaceControls] = web.AppKey("pack_extension_surfaces")
LOOKUP_KEY: web.AppKey[Callable[[web.Request, LookupRequest], Awaitable[web.Response]]] = (
    web.AppKey("pack_extension_lookup")
)
FUNCTION_KEY: web.AppKey[
    Callable[[web.Request, PackFunctionRequest], Awaitable[web.StreamResponse]]
] = web.AppKey("pack_extension_function")


@lookup_routes.post(
    LOOKUPS_PATH,
    audience={"frontend"},
    capability="jobs:read",
    body=LookupRequest,
    body_decoder=lookup_request_from_wire,
    body_limit=BodyLimit(LOOKUP_REQUEST_MAX_BYTES),
    require_json=True,
    pack_surface="lookup",
)
async def lookup(request: web.Request, *, body: LookupRequest) -> web.Response:
    return await request.app[LOOKUP_KEY](request, body)


@function_routes.post(
    PACK_FUNCTION_PATH,
    audience={"frontend"},
    capability="jobs:submit",
    person_only=True,
    body=PackFunctionRequest,
    body_decoder=PackFunctionRequest.from_wire,
    body_limit=BodyLimit(PACK_FUNCTION_REQUEST_MAX_BYTES),
    require_json=True,
    pack_surface="function",
    response_format="ndjson",
)
async def call_function(request: web.Request, *, body: PackFunctionRequest) -> web.StreamResponse:
    return await request.app[FUNCTION_KEY](request, body)


@routes.get(
    PACK_ROUTE_PATH,
    audience={"frontend"},
    capability="jobs:read",
    params=RouteParams,
    strict=True,
    allow_head=False,
    pack_surface="route",
)
async def get_route(request: web.Request, *, params: RouteParams) -> web.Response:
    return await request.app[SURFACES_KEY].route(request, params, JsonBody({}))


@routes.post(
    PACK_ROUTE_PATH,
    audience={"frontend"},
    capability="jobs:submit",
    params=RouteParams,
    body=JsonBody,
    body_limit=BodyLimit(PACK_JSON_MAX_BYTES),
    strict="query",
    require_json=True,
    pack_surface="route",
)
async def post_route(request: web.Request, *, params: RouteParams, body: JsonBody) -> web.Response:
    return await request.app[SURFACES_KEY].route(request, params, body)


@routes.get(
    FRONTEND_ASSET_PATH,
    audience={"frontend"},
    capability="jobs:read",
    params=ModuleParams,
    pack_surface="frontend-module",
    response_format="javascript",
)
async def frontend_module(request: web.Request, *, params: ModuleParams) -> web.Response:
    return await request.app[SURFACES_KEY].module(request, params)
