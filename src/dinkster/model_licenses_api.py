"""Administrator model license rules and model details."""

from __future__ import annotations

import asyncio
import sqlite3

from aiohttp import web
from dinkster_assets import AssetError
from dinkster_server.auth import principal_for, resolve_scope
from dinkster_server.routes.models import (
    MODEL_LICENSE_KEY,
    ModelLicenseBody,
    ModelLicenseControls,
    ModelReviewBody,
    license_routes,
)
from dinkster_store.http_endpoints import EndpointError, install_routes
from dinkster_values.asset_folders import use_asset_folders

from .model_downloads import ModelDownloads
from .project_folders import ProjectFolders


def add_model_license_routes(app: web.Application, downloads: ModelDownloads) -> None:
    rules = downloads.licenses

    def authority(request: web.Request, capability: str) -> None:
        principal = principal_for(request)
        resolve_scope(principal, capability, None)

    async def settings(request: web.Request) -> web.Response:
        authority(request, "settings:read")
        try:
            result = await asyncio.to_thread(rules.settings)
        except sqlite3.Error:
            raise EndpointError(
                503, "model-licenses-unavailable", "Model license rules are unavailable."
            ) from None
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def save_settings(request: web.Request, body: ModelLicenseBody) -> web.Response:
        authority(request, "settings:write")
        principal = principal_for(request)
        # An agent's acceptance is recorded as its own, with the owner it acts for.
        changed_by = {"principalId": principal.principal_id, "kind": principal.kind}
        if principal.owner_id is not None:
            changed_by["ownerId"] = principal.owner_id
        try:
            result = await asyncio.to_thread(
                rules.update, body.rules.value, body.revision, changed_by
            )
        except ValueError as error:
            raise EndpointError(409, "model-license-rules-refused", str(error)) from error
        except sqlite3.Error:
            raise EndpointError(
                503, "model-licenses-unavailable", "Model license rules are unavailable."
            ) from None
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def review(request: web.Request, body: ModelReviewBody) -> web.Response:
        principal = principal_for(request)
        try:
            resolve_scope(principal, "assets:read", body.scope)
            project = body.project
            ProjectFolders.validate_project(project)

            def read() -> list[dict[str, object]]:
                with use_asset_folders(downloads.mounts.project_context(project)):
                    result: list[dict[str, object]] = []
                    for model in body.models:
                        result.extend(
                            {**decision, "kind": model.kind}
                            for decision in rules.review_selection(
                                model.name, model.kind, principal.authority_id
                            )
                        )
                    return result

            result = await asyncio.to_thread(read)
        except (ValueError, AssetError) as error:
            raise EndpointError(400, "invalid-request", str(error)) from error
        except sqlite3.Error:
            raise EndpointError(
                503, "model-licenses-unavailable", "Model license rules are unavailable."
            ) from None
        return web.json_response({"models": result}, headers={"Cache-Control": "no-store"})

    app[MODEL_LICENSE_KEY] = ModelLicenseControls(settings, save_settings, review)
    install_routes(app, license_routes)
