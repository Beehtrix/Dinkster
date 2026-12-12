"""Administrator model license rules and model details."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from typing import cast

from aiohttp import web
from dinkster_assets import AssetError
from dinkster_server.auth import principal_for, resolve_scope
from dinkster_values.asset_folders import use_asset_folders

from .model_downloads import ModelDownloads
from .project_folders import ProjectFolders


def add_model_license_routes(app: web.Application, downloads: ModelDownloads) -> None:
    rules = downloads.licenses

    async def settings(request: web.Request) -> web.Response:
        principal = principal_for(request)
        if not principal.is_operator:
            raise web.HTTPForbidden()
        resolve_scope(
            principal, "settings:read" if request.method == "GET" else "settings:write", None
        )
        try:
            if request.method == "GET":
                result = await asyncio.to_thread(rules.settings)
            else:
                body = await request.json()
                if not isinstance(body, dict) or set(body) != {"rules", "revision"}:
                    raise ValueError("expected model license rules and their revision")
                result = await asyncio.to_thread(rules.update, body["rules"], body["revision"])
        except ValueError as error:
            return web.json_response({"error": str(error)}, status=409)
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    async def review(request: web.Request) -> web.Response:
        principal = principal_for(request)
        try:
            body = await request.json()
            if not isinstance(body, dict) or set(body) != {"models", "project", "scope"}:
                raise ValueError("expected models, project and scope")
            resolve_scope(principal, "assets:read", body["scope"])
            project = body["project"]
            if not isinstance(project, str):
                raise ValueError("expected a project")
            ProjectFolders.validate_project(project)
            models = body["models"]
            if not isinstance(models, list) or not 1 <= len(models) <= 256:
                raise ValueError("expected 1 to 256 models")
            wanted: list[tuple[str, str]] = []
            for raw in cast("list[object]", models):
                if not isinstance(raw, dict) or set(raw) != {"name", "kind"}:
                    raise ValueError("expected model name and kind")
                name, kind = raw["name"], raw["kind"]
                if (
                    not isinstance(name, str)
                    or not isinstance(kind, str)
                    or not kind.startswith("model/")
                ):
                    raise ValueError("expected model name and kind")
                wanted.append((name, kind))

            def read() -> list[dict[str, object]]:
                with use_asset_folders(downloads.mounts.project_context(project)):
                    result: list[dict[str, object]] = []
                    for name, kind in wanted:
                        result.extend(
                            {**decision, "kind": kind}
                            for decision in rules.review_selection(
                                name, kind, principal.principal_id
                            )
                        )
                    return result

            result = await asyncio.to_thread(read)
        except (ValueError, AssetError) as error:
            return web.json_response({"error": str(error)}, status=400)
        return web.json_response({"models": result}, headers={"Cache-Control": "no-store"})

    @web.middleware
    async def unavailable(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        try:
            return await handler(request)
        except sqlite3.Error:
            if request.path.startswith("/api/models/licenses"):
                return web.json_response(
                    {"error": "Model license rules are unavailable"}, status=503
                )
            raise

    app.middlewares.append(unavailable)
    app.router.add_get("/api/models/licenses", settings)
    app.router.add_put("/api/models/licenses", settings)
    app.router.add_post("/api/models/licenses/review", review)
