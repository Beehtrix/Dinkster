"""Private federated catalog operations with configurable fixed host paths."""

from __future__ import annotations

from aiohttp import web
from dinkster_store.http_endpoints import Routes

from .. import federated_assets_v1 as dto

routes = Routes("federatedAssets")


@routes.post(
    "/api/catalog",
    path_config="catalog",
    audience={"peer"},
    capability="assets:read",
    body=dto.CatalogRequestV1,
    body_decoder=dto.decode_catalog_request,
)
async def catalog(request: web.Request, *, body: dto.CatalogRequestV1) -> web.Response:
    from .._federated_asset_catalog import handle_catalog

    return await handle_catalog(request, body)


@routes.post(
    "/api/catalog/candidates",
    path_config="candidates",
    audience={"peer"},
    capability="assets:read",
    body=dto.CandidatesRequestV1,
    body_decoder=dto.decode_candidates_request,
)
async def candidates(request: web.Request, *, body: dto.CandidatesRequestV1) -> web.Response:
    from .._federated_asset_catalog import handle_candidates

    return await handle_candidates(request, body)
