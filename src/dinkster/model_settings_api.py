"""Operator model locations and project switches over shared filesystem grants.

GET /api/models/locations/{location}/children?revision=...&project=default
reads the configured settings snapshot, never a caller-supplied path. The
revision is the one advertised by GET /api/models/settings. Saved authority
is checked before and after discovery; changes require refreshing settings.
Legacy file rewrites conservatively require refresh even if only formatting
changed. children is {status: "available" | "truncated", entries:
[{name, kinds, state}]} or {status: "unavailable", reason}. kinds contains
recognized canonical/alias kinds, otherwise an empty list. Entry state is
available, unavailable or symlink; links are listed without reading targets.
knownKinds lists the built-in model kinds accepted for child assignment.
Only immediate directories, unreadable entries and link boundaries appear.
Enumeration runs off-loop and stops after 4096 entries or one second; an OS
call can outlast that cooperative budget. Truncated results are incomplete.
POSIX reads pin the opened root descriptor. Windows pins all ancestors against
renames, refuses reparse ancestors and enumerates the root handle. Other
platforms return unavailable with reason unsupported, never a path-based fallback.
No byte total is inferred from discovery; GET /api/mounts owns folderSize.

POST /api/models/inspect with {"path": ...} is the operator exception to
"never a caller-supplied path": it reads a folder the operator names before
adding it, so the add form can say what is inside. Adding a folder already
lets the operator name any path, so inspecting it first grants nothing new;
the children listing above stays configured-only because project callers
reach it. It takes the same authorization (operator, model changes allowed)
and the same path checks as adding, runs the same one-level read with the
same limits, and returns {path, children, knownKinds} in the same shape.
It writes nothing and never reads file contents.

GET /api/models/settings reports changesNeedRestart: true when the engine runs
pack workers in a sandbox, whose readable folders are fixed at start, so a
saved folder change waits for a restart (restartRequired then turns true).
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from aiohttp import web
from dinkster_assets import AssetError, AssetRef, LocalAssetRef, MountsError
from dinkster_assets.model import model_visibility_ids
from dinkster_assets.mounts import folder_failure_code
from dinkster_library import LibraryError
from dinkster_server.library import run_owned_thread
from dinkster_server.projects import validate_project
from dinkster_server.routes.models import (
    MODEL_SETTINGS_KEY,
    ModelChildrenQuery,
    ModelHiddenBody,
    ModelInspectBody,
    ModelLocationParams,
    ModelLocationProjectParams,
    ModelProjectBody,
    ModelProjectParams,
    ModelProjectQuery,
    ModelSettingsBody,
    ModelSettingsControls,
    ModelUnhideQuery,
    settings_routes,
)
from dinkster_store.http_endpoints import EndpointError, install_routes
from dinkster_values.asset_folders import use_asset_folders

from .model_settings import (
    MODEL_FOLDERS,
    ModelSettings,
    ModelSettingsConflict,
    filesystem_space,
    folder_children,
    location_path,
)
from .project_folders import HiddenModelPreference, ProjectFolders
from .storelock import StoreLockTimeout

if TYPE_CHECKING:
    from .mounts_api import MountService


def add_model_settings_routes(app: web.Application, service: MountService) -> None:
    def endpoint_error(error: Exception) -> EndpointError:
        cause = error.__cause__
        status = (409 if cause.code == "stale" else 503) if isinstance(cause, LibraryError) else 400
        code = {
            400: "invalid-request",
            409: "model-settings-changed",
            503: "model-settings-unavailable",
        }[status]
        folder_code = folder_failure_code(error)
        return EndpointError(
            status,
            code,
            str(error),
            **({"folderErrorCode": folder_code} if folder_code is not None else {}),
        )

    def require_settings_access(request: web.Request, *, write: bool = False) -> None:
        if not service.shared_models or write and not service.allow_changes:
            raise EndpointError(403, "model-settings-disabled", "Model settings are disabled.")

    def settings_document(project: str) -> dict[str, object]:
        ProjectFolders.validate_project(project)
        service.refresh_models()
        settings = ModelSettings.load(service.library)
        document = settings.to_wire()
        live_settings = service.model_settings()
        live_modes = service.model_modes()
        saved_modes = service.model_modes(settings=True)
        for row, location in zip(
            cast("list[dict[str, object]]", document["locations"]), settings.locations, strict=True
        ):
            mounts = location.mounts(0)
            row["mounts"] = [mount.id for mount in mounts]
            choices = tuple(mount.id for mount in location.mounts(0, include_absent=True))
            selected = service.projects.ordered(
                project, choices, modes=dict.fromkeys(choices, location.visibility)
            )
            row["enabled"] = len(selected) == len(choices)
            row["active"] = (
                live_settings is not None
                and location in live_settings.locations
                and all(
                    service.table.get(mount.id) is not None
                    and service.table.get(mount.id) == service.settings_table.get(mount.id)
                    and live_modes.get(mount.id) == saved_modes.get(mount.id)
                    for mount in mounts
                )
            )
            row["space"] = filesystem_space(location.path)
            try:
                with os.scandir(location.path) as entries:
                    next(entries, None)
            except OSError as exc:
                row["readError"] = str(exc)
                if (code := folder_failure_code(exc)) is not None:
                    row["readErrorCode"] = code
        return {
            "settings": settings.to_wire(),
            "locations": document["locations"],
            "revision": settings.revision,
            "project": project,
            "changesAllowed": service.allow_changes,
            "changesNeedRestart": service.restart_for_changes,
            "hiddenModels": service.projects.hidden_model_preferences(project),
            **service.pending_changes(),
        }

    async def response(project: str) -> web.Response:
        result = await run_owned_thread(lambda: settings_document(project))
        for mount_id in service.table.pending():
            if service.table.source(mount_id) == "shared-models":
                service.scan_soon(app, mount_id)
        return web.json_response(
            result,
            headers={"Cache-Control": "no-store"},
        )

    async def handle_get(request: web.Request, query: ModelProjectQuery) -> web.Response:
        require_settings_access(request)
        project = query.project
        await validate_project(request, project)
        try:
            return await response(project)
        except MountsError as exc:
            raise endpoint_error(exc) from exc

    async def handle_children(
        request: web.Request, params: ModelLocationParams, query: ModelChildrenQuery
    ) -> web.Response:
        require_settings_access(request)
        project = query.project[0]
        await validate_project(request, project)
        settings = service.model_settings(settings=True)
        if settings is None or settings.revision != query.revision[0]:
            raise EndpointError(409, "model-settings-changed", "Model settings changed; refresh.")
        location = next((row for row in settings.locations if row.id == params.location), None)
        if location is None:
            raise EndpointError(404, "unknown-model-location", "Unknown model location.")
        try:
            if not await run_owned_thread(settings.is_current):
                raise EndpointError(
                    409, "model-settings-changed", "Model settings changed; refresh."
                )
            children = await run_owned_thread(location.children)
            if not await run_owned_thread(settings.is_current):
                raise EndpointError(
                    409, "model-settings-changed", "Model settings changed; refresh."
                )
        except MountsError as exc:
            raise endpoint_error(exc) from exc
        require_settings_access(request)
        await validate_project(request, project)
        current = service.model_settings(settings=True)
        if current is None or current.revision != settings.revision:
            raise EndpointError(409, "model-settings-changed", "Model settings changed; refresh.")
        return web.json_response(
            {
                "location": location.id,
                "revision": settings.revision,
                "children": children,
                "knownKinds": sorted(MODEL_FOLDERS),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def handle_inspect(request: web.Request, body: ModelInspectBody) -> web.Response:
        require_settings_access(request, write=True)
        try:
            path = location_path(body.path)
            children = await run_owned_thread(lambda: folder_children(path))
        except ValueError as exc:
            raise endpoint_error(exc) from exc
        require_settings_access(request, write=True)
        return web.json_response(
            {"path": str(path), "children": children, "knownKinds": sorted(MODEL_FOLDERS)},
            headers={"Cache-Control": "no-store"},
        )

    async def handle_put(
        request: web.Request, query: ModelProjectQuery, body: ModelSettingsBody
    ) -> web.Response:
        require_settings_access(request, write=True)
        try:
            project = query.project
            ProjectFolders.validate_project(project)
            await validate_project(request, project)
            settings = replace(
                ModelSettings.from_wire(body.settings.value), library=service.library
            )
            desired = {mount.id: mount for mount in settings.mounts()}
            for mount in settings.mounts(include_absent=True):
                mount_id = mount.id
                if service.settings_table.source(mount_id) not in {None, "shared-models"}:
                    raise MountsError("model location conflicts with an existing filesystem grant")
            for row in service.settings_table.descriptors():
                mount_id = str(row["id"])
                if row["source"] != "shared-models" or service.settings_table.get(
                    mount_id
                ) == desired.get(mount_id):
                    continue
                if (
                    mount_id == service.settings_table.output_mount
                    or service.projects.output_projects(mount_id)
                ):
                    raise MountsError(
                        "select replacement output folders before changing this location"
                    )
            await asyncio.to_thread(settings.save, body.revision)
            result = await response(project)
            service.publish(app, mount_ids=service.mount_ids())
            return result
        except ModelSettingsConflict as exc:
            raise EndpointError(409, "model-settings-changed", str(exc)) from exc
        except StoreLockTimeout:
            raise EndpointError(
                409, "model-settings-busy", "Model settings are being edited; retry."
            ) from None
        except (MountsError, ValueError) as exc:
            raise endpoint_error(exc) from exc
        except OSError:
            raise EndpointError(
                500, "model-settings-save-failed", "Model settings could not be saved."
            ) from None

    async def handle_project(
        request: web.Request, params: ModelLocationProjectParams, body: ModelProjectBody
    ) -> web.Response:
        require_settings_access(request, write=True)
        try:
            project = params.project
            ProjectFolders.validate_project(project)
            await validate_project(request, project)
            for mount_id in service.refresh_models():
                service.scan_soon(app, mount_id)
            settings = ModelSettings.load(service.library)
            location = next(
                (row for row in settings.locations if row.id == params.location),
                None,
            )
            if location is None:
                raise EndpointError(404, "unknown-model-location", "Unknown model location.")
            if location.visibility == "always-on" and not body.enabled:
                raise MountsError("always-on model folders cannot be disabled for a project")
            selected = list(
                service.projects.ordered(
                    project,
                    service.mount_ids(settings=True),
                    modes=service.model_modes(settings=True),
                )
            )
            ids = {mount.id for mount in location.mounts(0)}
            selected = [mount_id for mount_id in selected if mount_id not in ids]
            if body.enabled:
                selected.extend(mount.id for mount in location.mounts(0))
            output = service.projects.output(project, service.settings_table.output_mount)
            service.update_project(
                project,
                selected,
                output,
                group_choice=(
                    tuple(mount.id for mount in location.mounts(0, include_absent=True)),
                    body.enabled,
                ),
            )
            service.publish(app, mount_ids=service.mount_ids())
            return await response(project)
        except ModelSettingsConflict as exc:
            raise EndpointError(409, "model-settings-changed", str(exc)) from exc
        except (MountsError, ValueError) as exc:
            raise endpoint_error(exc) from exc

    async def handle_unhide(
        request: web.Request, params: ModelProjectParams, query: ModelUnhideQuery
    ) -> web.Response:
        require_settings_access(request, write=True)
        try:
            project = params.project
            await validate_project(request, project)
            preference = next(
                (
                    row
                    for row in service.projects.hidden_model_preferences(project)
                    if query.identity in cast("list[str]", row["identities"])
                ),
                None,
            )
            if preference is None:
                raise EndpointError(404, "unknown-hidden-model", "Unknown hidden model.")
            selected = HiddenModelPreference(
                str(preference["name"]),
                str(preference["kind"]),
                tuple(cast("list[str]", preference["identities"])),
            )
            service.projects.set_model_hidden(project, selected, False)
            service.publish(app, kinds=(selected.kind,))
            return await response(project)
        except (AssetError, MountsError, ValueError) as exc:
            raise endpoint_error(exc) from exc
        except OSError:
            raise EndpointError(
                500, "model-preference-save-failed", "Model preference could not be saved."
            ) from None

    async def handle_hide(
        request: web.Request, params: ModelProjectParams, body: ModelHiddenBody
    ) -> web.Response:
        require_settings_access(request, write=True)
        try:
            project = params.project
            await validate_project(request, project)
            context = service.project_context(project)
            if not isinstance(body.asset.value, dict):
                raise ValueError("expected model asset and kind")
            wire = cast("dict[str, object]", body.asset.value)
            virtual = wire.get("virtualPath")
            if not isinstance(virtual, str):
                raise ValueError("model asset requires virtualPath")
            parts = virtual.split("/", 2)
            if (
                len(parts) != 3
                or parts[1] not in context.mounts
                or service.table.kind(parts[1]) != body.kind
            ):
                raise ValueError("model is outside project folders")
            with use_asset_folders(replace(context, hidden_models=())):
                if parts[0] == "model-files":
                    ref = service.table.ref(virtual)
                elif parts[0] == "mounts":
                    mount = service.table.get(parts[1])
                    if mount is None:
                        raise ValueError("model folder is unavailable")
                    ref = service.table.bind_relative_file(body.kind, mount.path, parts[2])
                else:
                    raise ValueError("model is outside project folders")
                identity = "digest" if isinstance(ref, AssetRef) else "localBinding"
                if ref.to_wire()[identity] != wire.get(identity):
                    raise ValueError("model changed; select it again")
                path = (
                    ref.local_path()
                    if isinstance(ref, LocalAssetRef)
                    else service.table.resolve_location(ref.virtual_path, ref.digest)
                )
                if path is None:
                    raise ValueError("model is unavailable")
                selected = HiddenModelPreference(
                    ref.name,
                    body.kind,
                    model_visibility_ids(path, ref.digest if isinstance(ref, AssetRef) else ""),
                )
            service.projects.set_model_hidden(project, selected, True)
            service.publish(app, kinds=(selected.kind,))
            return await response(project)
        except (AssetError, MountsError, ValueError) as exc:
            raise endpoint_error(exc) from exc
        except OSError:
            raise EndpointError(
                500, "model-preference-save-failed", "Model preference could not be saved."
            ) from None

    app[MODEL_SETTINGS_KEY] = ModelSettingsControls(
        handle_get,
        handle_put,
        handle_children,
        handle_inspect,
        handle_project,
        handle_hide,
        handle_unhide,
    )
    install_routes(app, settings_routes)
