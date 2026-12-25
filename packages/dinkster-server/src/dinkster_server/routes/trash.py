"""Deletion authority belongs to a specific file location, not a digest."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from aiohttp import web
from dinkster_assets import AssetError, AssetRef, MountsError
from dinkster_assets.model import AssetResolution
from dinkster_store.http_endpoints import EndpointError, Routes

from ..auth import LOCAL_PRINCIPAL, principal_for, resolve_scope
from ..library import LIBRARY_KEY, run_owned_thread
from ..output_trash import Output, TrashConflict
from ..projects import validate_project

routes = Routes("trash", error_headers={"Cache-Control": "no-store"})
CHANGED = web.AppKey[Callable[[str | None], Awaitable[None]]]("trash_changed")
_ERRORS = (TrashConflict, OSError, AssetError, MountsError, sqlite3.Error)


@dataclass(frozen=True, kw_only=True)
class Context:
    project: str
    scope: str | None = None


@dataclass(frozen=True, kw_only=True)
class Inspect(Context):
    location: str
    digest: str


@dataclass(frozen=True, kw_only=True)
class Move(Inspect):
    id: str
    confirmed: bool


@dataclass(frozen=True, kw_only=True)
class FolderPolicy(Inspect):
    id: str
    physical: bool


@dataclass(frozen=True, kw_only=True)
class Restore(Context):
    id: str


@dataclass(frozen=True, kw_only=True)
class Purge(Context):
    ids: list[str]
    confirmed: bool


@dataclass(frozen=True, kw_only=True)
class Retention(Context):
    seconds: int | None


@routes.get(
    "/api/trash", audience={"frontend"}, capability="assets:read", query=Context, strict="query"
)
async def trash(request: web.Request, *, query: Context) -> web.Response:
    return await _execute(request, query)


@routes.post(
    "/api/trash/inspect", audience={"frontend"}, capability="assets:read", body=Inspect, strict=True
)
async def inspect_output(request: web.Request, *, body: Inspect) -> web.Response:
    return await _execute(request, body)


@routes.post(
    "/api/trash/move", audience={"frontend"}, capability="assets:delete", body=Move, strict=True
)
async def move_output(request: web.Request, *, body: Move) -> web.Response:
    return await _execute(request, body, "assets:delete")


@routes.post(
    "/api/trash/delete", audience={"frontend"}, capability="assets:purge", body=Move, strict=True
)
async def delete_output(request: web.Request, *, body: Move) -> web.Response:
    return await _execute(request, body, "assets:purge")


@routes.post(
    "/api/trash/restore",
    audience={"frontend"},
    capability="assets:restore",
    body=Restore,
    strict=True,
)
async def restore_output(request: web.Request, *, body: Restore) -> web.Response:
    return await _execute(request, body, "assets:restore")


@routes.post(
    "/api/trash/purge", audience={"frontend"}, capability="assets:purge", body=Purge, strict=True
)
async def purge_trash(request: web.Request, *, body: Purge) -> web.Response:
    return await _execute(request, body, "assets:purge")


@routes.post(
    "/api/trash/retention",
    audience={"frontend"},
    capability="settings:write",
    body=Retention,
    strict=True,
)
async def trash_retention(request: web.Request, *, body: Retention) -> web.Response:
    if not principal_for(request).is_operator:
        raise EndpointError(403, "operator-required", "Only operators can set retention.")
    if body.seconds is not None and not 1 <= body.seconds <= 315360000:
        raise EndpointError(
            400, "invalid-retention", "Use a positive duration up to ten years or Never."
        )
    return await _execute(request, body, "settings:write")


@routes.post(
    "/api/trash/folder",
    audience={"frontend"},
    capability="settings:write",
    body=FolderPolicy,
    strict=True,
)
async def trash_folder(request: web.Request, *, body: FolderPolicy) -> web.Response:
    if not principal_for(request).is_operator:
        raise EndpointError(403, "operator-required", "Only operators can change folder policy.")
    return await _execute(request, body, "settings:write")


async def _access(request: web.Request, body: Context, action: str):
    principal = principal_for(request)
    scope = resolve_scope(principal, "assets:read", body.scope)
    resolve_scope(principal, action, scope)
    rights = {
        key: principal.allows_in(scope, f"assets:{key}") for key in ("delete", "restore", "purge")
    }
    if not any(rights.values()) and not principal.is_operator:
        raise EndpointError(403, "trash-forbidden", "No Trash permission.")
    uid = await validate_project(request, body.project)
    library = request.app[LIBRARY_KEY]
    storage = library.trash
    if storage is None or uid is None:
        raise EndpointError(404, "trash-unavailable", "Trash is unavailable.")

    def visible(row: Output) -> bool:
        if (
            row.scope != scope
            or row.project != body.project
            or row.project_uid != uid
            or (not principal.is_person and not row.publication)
            or (principal is not LOCAL_PRINCIPAL and row.owner != principal.authority_id)
            or not library.store.has_asset_grant(scope, row.proof.digest)
        ):
            return False
        try:
            storage.original(row)
        except _ERRORS:
            return False
        return True

    return storage, rights, visible, uid


async def media_sources(
    request: web.Request, scope: str | None, keys: list[str]
) -> dict[str, tuple[str, AssetResolution]]:
    # These identities are valid only for display. Never add a Trash resolver
    # to the library, where a workflow could acquire the last copy by digest.
    by_project: dict[str, list[str]] = {}
    for key in keys:
        _, project, identifier = key.split(":")
        by_project.setdefault(project, []).append(identifier)
    sources: dict[str, tuple[str, AssetResolution]] = {}

    async def read_project(project: str, identifiers: list[str]) -> None:
        try:
            storage, rights, visible, _ = await _access(
                request, Context(project=project, scope=scope), "assets:read"
            )
        except (EndpointError, web.HTTPException):
            return
        if not any(rights.values()):
            return

        def resolve() -> None:
            with storage.locked() as db:
                for identifier in identifiers:
                    result = db.execute(
                        "SELECT document FROM outputs WHERE id=? AND state='trash'", (identifier,)
                    ).fetchone()
                    with contextlib.suppress(*_ERRORS):
                        if (
                            result
                            and visible(row := Output.decode(result[0]))
                            and row.id == identifier
                        ):
                            sources[f"trash:{project}:{identifier}"] = (
                                row.proof.digest,
                                storage.media(row),
                            )

        with contextlib.suppress(*_ERRORS):
            await run_owned_thread(resolve)

    for project, identifiers in by_project.items():
        await read_project(project, identifiers)
    return sources


async def _execute(
    request: web.Request, body: Context, action: str = "assets:read"
) -> web.Response:
    storage, rights, visible, uid = await _access(request, body, action)
    library = request.app[LIBRARY_KEY]
    principal = principal_for(request)
    scope = resolve_scope(principal, "assets:read", body.scope)

    def other_copy(row: Output) -> bool:
        # A retained vault original is independent of the selected location. Never
        # infer another copy from a grant, a rendition or an unverified index hit.
        try:
            with AssetRef(row.proof.digest, "", row.proof.size, resolver=library.vault).open():
                return True
        except (AssetError, OSError):
            return False

    def perform() -> tuple[dict[str, object], str | None]:
        with storage.locked() as db:
            if isinstance(body, Retention):
                db.execute("UPDATE policy SET seconds=? WHERE id=1", (body.seconds,))
                return {"seconds": body.seconds}, None
            if isinstance(body, Inspect):
                candidates = db.execute(
                    "SELECT document FROM outputs WHERE location=? AND state='live'",
                    (body.location,),
                )
                selected = next(
                    (
                        item
                        for (raw,) in candidates
                        if (item := Output.decode(raw)).proof.digest == body.digest
                        and item.publication
                        and visible(item)
                    ),
                    None,
                )
                if selected is None and principal.is_person:
                    with contextlib.suppress(*_ERRORS):
                        candidate = storage.inspect(
                            db,
                            principal.authority_id,
                            scope,
                            body.project,
                            uid,
                            body.location,
                            body.digest,
                        )
                        if visible(candidate):
                            selected = candidate
                grant = storage.grant(body.project, selected.mount) if selected else None
                configurable = bool(
                    grant
                    and not storage.managed(grant)
                    and grant.mode == "readwrite"
                    and selected
                    and selected.root_device == storage.library.stat().st_dev
                    and principal.is_operator
                    and principal.allows_in(scope, "settings:write")
                )
                if isinstance(body, FolderPolicy):
                    if not selected or selected.id != body.id or not configurable:
                        raise TrashConflict
                    db.execute(
                        "INSERT OR IGNORE INTO linked_trash VALUES (?)"
                        if body.physical
                        else "DELETE FROM linked_trash WHERE folder=?",
                        (storage.folder(selected),),
                    )
                    return {}, None
                if not isinstance(body, Move):
                    return {
                        **rights,
                        "item": selected.public() if selected else None,
                        "retained": selected is not None and other_copy(selected),
                        "removeOnly": bool(selected and selected.exclude),
                        "configureFolder": configurable,
                    }, None
                if not selected or selected.id != body.id:
                    raise TrashConflict
                if action == "assets:purge" and selected.exclude:
                    raise TrashConflict
                if action == "assets:purge" and not body.confirmed:
                    raise EndpointError(
                        409, "confirmation-required", "Confirm this location first."
                    )
                moved = storage.move(db, selected)
                if action == "assets:purge":
                    storage.purge(db, moved)
                    return {}, moved.mount
                return {"item": moved.public()}, moved.mount

            def get(identifier: str) -> Output:
                result = db.execute(
                    "SELECT document FROM outputs WHERE id=? "
                    "AND (state='trash' OR (state='excluded' AND ?))",
                    (identifier, isinstance(body, Restore)),
                ).fetchone()
                if not result or not visible(row := Output.decode(result[0])):
                    raise TrashConflict
                return row

            if isinstance(body, Restore):
                restored = storage.restore(db, get(body.id))
                return {"item": restored.public()}, restored.mount
            if isinstance(body, Purge):
                if not body.confirmed or not body.ids or len(set(body.ids)) != len(body.ids):
                    raise EndpointError(
                        400, "confirmation-required", "Confirm the selected Trash items."
                    )
                rows = [get(identifier) for identifier in body.ids]
                for row in rows:
                    if not visible(row):
                        raise TrashConflict
                    storage.purge(db, row)
                return {"count": len(rows)}, None
            documents = db.execute(
                "SELECT document FROM outputs WHERE state='trash' ORDER BY rowid DESC"
            )
            items = (
                [row.public() for (raw,) in documents if visible(row := Output.decode(raw))]
                if any(rights.values())
                else []
            )
            return {
                **rights,
                "items": items,
                "seconds": storage.retention(db),
                "configure": principal.is_operator and principal.allows_in(scope, "settings:write"),
            }, None

    try:
        response, mount = await run_owned_thread(perform)
    except FileExistsError:
        raise EndpointError(
            409, "location-occupied", "The original location is occupied."
        ) from None
    except _ERRORS:
        raise EndpointError(
            409, "trash-conflict", "File or access changed. Refresh and try again."
        ) from None
    if action != "assets:read":
        await request.app[CHANGED](mount)
    return web.json_response(response, headers={"Cache-Control": "no-store"})


async def lifetime(app: web.Application) -> AsyncIterator[None]:
    storage = app[LIBRARY_KEY].trash
    assert storage is not None

    async def run() -> None:
        while True:
            with contextlib.suppress(*_ERRORS):
                if await run_owned_thread(storage.maintain):
                    await app[CHANGED](None)
            await asyncio.sleep(60)

    task = asyncio.create_task(run())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
