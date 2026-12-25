"""Operator-owned temporary storage accounting and collection policy."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from aiohttp import web
from dinkster_assets import AssetError
from dinkster_library import LibraryError
from dinkster_store.http_endpoints import EndpointError, Routes

from ..cleanup import POLICY_KEY, POLICY_WAKE_KEY, RECOVERY_KEY, inspect_engine_temporary
from ..library import LIBRARY_KEY, run_owned_thread
from ..lookups import announce_asset_kinds

routes = Routes("storageCleanup", error_headers={"Cache-Control": "no-store"})


@routes.get(
    "/api/library/storage",
    audience={"frontend"},
    capability="assets:read",
    operator=True,
    strict=True,
)
async def status(request: web.Request) -> web.Response:
    library = request.app[LIBRARY_KEY]
    result = inspect_engine_temporary(request.app)
    result["lastPublicationRecovery"] = request.app.get(RECOVERY_KEY)
    result["lastPolicyCollection"] = request.app[POLICY_KEY] or None
    try:
        result["limitBytes"] = await run_owned_thread(library.storage_policy.cleanup_limit)
        result["policyAvailable"] = True
    except (AssetError, sqlite3.Error, LibraryError):
        result["limitBytes"] = None
        result["policyAvailable"] = False
    return web.json_response(result, headers={"Cache-Control": "no-store"})


@dataclass(frozen=True)
class PolicyBody:
    limit_bytes: int | None = field(metadata={"required": True})

    def __post_init__(self) -> None:
        if self.limit_bytes is not None and not 0 < self.limit_bytes <= 2**53 - 1:
            raise ValueError("limitBytes must be a positive safe integer or null")


@routes.put(
    "/api/library/storage/policy",
    audience={"frontend"},
    capability="assets:write",
    operator=True,
    body=PolicyBody,
    strict=True,
)
async def policy(request: web.Request, *, body: PolicyBody) -> web.Response:
    try:
        await run_owned_thread(
            lambda: request.app[LIBRARY_KEY].storage_policy.set_cleanup_limit(body.limit_bytes)
        )
    except LibraryError as exc:
        if exc.code == "stale":
            raise EndpointError(
                409, "cleanup-policy-changed", "cleanup policy changed; read it again before saving"
            ) from None
        raise EndpointError(
            503, "cleanup-policy-unavailable", "asset cleanup policy is unavailable"
        ) from None
    except (AssetError, sqlite3.Error):
        raise EndpointError(
            503, "cleanup-policy-unavailable", "asset cleanup policy is unavailable"
        ) from None
    request.app[POLICY_KEY].clear()
    request.app[POLICY_WAKE_KEY].set()
    return web.json_response(
        {"limitBytes": body.limit_bytes, "collectionEnabled": False},
        headers={"Cache-Control": "no-store"},
    )


@dataclass(frozen=True)
class EmptyBody:
    """Collection accepts an empty object and no filesystem targets."""


@routes.post(
    "/api/library/storage/clear",
    audience={"frontend"},
    capability="assets:write",
    operator=True,
    body=EmptyBody,
    strict=True,
)
async def clear(request: web.Request, *, body: EmptyBody) -> web.Response:
    result = inspect_engine_temporary(request.app, collect=True)
    if result.get("reclaimedFiles"):
        announce_asset_kinds(request.app, None)
    return web.json_response(
        result,
        status=200 if result["collectionEnabled"] else 409,
        headers={"Cache-Control": "no-store"},
    )
