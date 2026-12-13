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

POST /api/models/inspect with {"path": ...} requires the same storage authority
as adding a folder: it reads a folder the caller names before adding it,
so the add form can say what is inside. Adding a folder already lets the
caller name any path, so inspecting it first grants nothing new;
the children listing above stays configured-only because project callers
reach it. It takes the same authorization (legacy operator or Manage storage)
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
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aiohttp import web
from dinkster_assets import AssetError, AssetRef, LocalAssetRef, MountsError
from dinkster_assets.model import model_visibility_ids
from dinkster_library import LibraryError
from dinkster_security.auth import machine_access_enabled
from dinkster_server.auth import principal_for
from dinkster_server.library import run_owned_thread
from dinkster_server.projects import validate_project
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
    def error_response(request: web.Request, error: Exception) -> web.Response:
        cause = error.__cause__
        status = (409 if cause.code == "stale" else 503) if isinstance(cause, LibraryError) else 400
        message = (
            "Model settings operation failed."
            if machine_access_enabled(request)
            and "see-machine-details" not in principal_for(request).machine_permissions
            else str(error)
        )
        return web.json_response({"error": message}, status=status)

    def require_operator(request: web.Request, *, write: bool = False) -> None:
        if (write or not machine_access_enabled(request)) and not principal_for(
            request
        ).is_operator:
            raise web.HTTPForbidden(
                text='{"error":"operator-required"}', content_type="application/json"
            )
        if not service.shared_models or write and not service.allow_changes:
            raise web.HTTPForbidden(
                text='{"error":"model-settings-disabled"}', content_type="application/json"
            )

    def require_storage(request: web.Request) -> None:
        require_operator(request, write=not machine_access_enabled(request))

    def settings_document(project: str) -> dict[str, object]:
        ProjectFolders.validate_project(project)
        service.refresh_models()
        settings = ModelSettings.load(service.library)
        document = settings.to_wire()
        live_settings = service.model_settings()
        live_modes = service.model_modes()
        saved_modes = service.model_modes(settings=True)
        saved_locations: list[dict[str, object]] = []
        parents = {
            location.path: location.id for location in settings.locations if not location.kind
        }
        folder_mounts: dict[Path, list[str]] = {}
        for descriptor in service.settings_table.descriptors():
            mount_id = str(descriptor["id"])
            grant = service.settings_table.get(mount_id)
            if grant is not None:
                folder_mounts.setdefault(grant.path, []).append(mount_id)
        for row, location in zip(
            cast("list[dict[str, object]]", document["locations"]), settings.locations, strict=True
        ):
            row["folderName"] = location.path.name
            parent = parents.get(location.path.parent) if location.kind else None
            if parent is not None:
                row["relativeTo"] = {"location": parent, "name": location.path.name}
            saved_locations.append(dict(row))
            row["folderMounts"] = folder_mounts.get(location.path, [])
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
        return {
            "settings": {**settings.to_wire(), "locations": saved_locations},
            "locations": document["locations"],
            "revision": settings.revision,
            "project": project,
            "changesAllowed": service.allow_changes,
            "changesNeedRestart": service.restart_for_changes,
            "hiddenModels": service.projects.hidden_model_preferences(project),
            **service.pending_changes(),
        }

    def scan_pending_models() -> None:
        for mount_id in service.table.pending():
            if service.table.source(mount_id) == "shared-models":
                service.scan_soon(app, mount_id)

    async def response(project: str, request: web.Request) -> web.Response:
        result = await run_owned_thread(lambda: settings_document(project))
        if machine_access_enabled(request):
            permissions = principal_for(request).machine_permissions
            result["changesAllowed"] = "manage-storage" in permissions
            if "see-machine-details" not in permissions:
                settings = cast("dict[str, object]", result["settings"])
                for rows in (settings["locations"], result["locations"]):
                    for row in cast("list[dict[str, object]]", rows):
                        row.pop("path", None)
                        if "readError" in row:
                            row["readError"] = "Folder could not be read."
        scan_pending_models()
        return web.json_response(
            result,
            headers={"Cache-Control": "no-store"},
        )

    async def handle_get(request: web.Request) -> web.Response:
        require_operator(request)
        project = request.query.get("project", "default")
        await validate_project(request, project)
        try:
            return await response(project, request)
        except MountsError as exc:
            return error_response(request, exc)

    async def handle_inventory(request: web.Request) -> web.Response:
        project = request.query.get("project", "default")
        await validate_project(request, project)

        def inventory() -> dict[str, object]:
            ProjectFolders.validate_project(project)
            service.refresh_models()
            settings = service.model_settings(settings=True)
            locations = []
            for location in settings.locations if settings is not None else ():
                mounts = location.mounts(0)
                choices = tuple(mount.id for mount in location.mounts(0, include_absent=True))
                selected = service.projects.ordered(
                    project, choices, modes=dict.fromkeys(choices, location.visibility)
                )
                locations.append(
                    {
                        "id": location.id,
                        "mounts": [mount.id for mount in mounts],
                        "mountPaths": {
                            mount.id: (
                                ""
                                if mount.path == location.path
                                else mount.path.relative_to(location.path).as_posix()
                            )
                            for mount in mounts
                        },
                        "enabled": len(selected) == len(choices),
                    }
                )
            return {
                "project": project,
                "locations": locations,
                "hiddenModels": service.projects.hidden_model_preferences(project),
            }

        try:
            document = await run_owned_thread(inventory)
            scan_pending_models()
            return web.json_response(document, headers={"Cache-Control": "no-store"})
        except (MountsError, ValueError) as exc:
            return error_response(request, exc)

    async def handle_children(request: web.Request) -> web.Response:
        require_operator(request)
        if (
            set(request.query) - {"project", "revision"}
            or "revision" not in request.query
            or any(len(request.query.getall(key)) != 1 for key in request.query)
        ):
            return web.json_response(
                {"error": "expected project and settings revision"}, status=400
            )
        project = request.query.get("project", "default")
        await validate_project(request, project)
        settings = service.model_settings(settings=True)
        if settings is None or settings.revision != request.query["revision"]:
            return web.json_response({"error": "model settings changed; refresh"}, status=409)
        location = next(
            (row for row in settings.locations if row.id == request.match_info["location"]), None
        )
        if location is None:
            return web.json_response({"error": "unknown model location"}, status=404)
        try:
            if not await run_owned_thread(settings.is_current):
                return web.json_response({"error": "model settings changed; refresh"}, status=409)
            children = await run_owned_thread(location.children)
            if not await run_owned_thread(settings.is_current):
                return web.json_response({"error": "model settings changed; refresh"}, status=409)
        except MountsError as exc:
            return error_response(request, exc)
        require_operator(request)
        await validate_project(request, project)
        current = service.model_settings(settings=True)
        if current is None or current.revision != settings.revision:
            return web.json_response({"error": "model settings changed; refresh"}, status=409)
        return web.json_response(
            {
                "location": location.id,
                "revision": settings.revision,
                "children": children,
                "knownKinds": sorted(MODEL_FOLDERS),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def handle_inspect(request: web.Request) -> web.Response:
        require_storage(request)
        try:
            body = await request.json()
            if not isinstance(body, dict) or set(body) != {"path"}:
                raise ValueError("expected path")
            path = location_path(body["path"])
            children = await run_owned_thread(lambda: folder_children(path))
        except ValueError as exc:
            return error_response(request, exc)
        require_storage(request)
        return web.json_response(
            {
                **(
                    {"path": str(path)}
                    if not machine_access_enabled(request)
                    or "see-machine-details" in principal_for(request).machine_permissions
                    else {}
                ),
                "folderName": path.name,
                "children": children,
                "knownKinds": sorted(MODEL_FOLDERS),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def handle_put(request: web.Request) -> web.Response:
        require_storage(request)
        try:
            project = request.query.get("project", "default")
            ProjectFolders.validate_project(project)
            await validate_project(request, project)
            body = await request.json()
            if (
                not isinstance(body, dict)
                or set(body) != {"settings", "revision"}
                or not isinstance(body["revision"], str)
            ):
                raise MountsError("expected model settings and revision")
            raw = body["settings"]
            if isinstance(raw, dict) and isinstance(raw.get("locations"), list):
                locations: list[object] = []
                retained: ModelSettings | None = None
                for item in cast("list[object]", raw["locations"]):
                    if isinstance(item, dict):
                        row = {
                            key: value
                            for key, value in cast("dict[str, object]", item).items()
                            if key not in {"folderName", "relativeTo"}
                        }
                        if "path" not in row:
                            if retained is None:
                                retained = await run_owned_thread(
                                    lambda: ModelSettings.load(service.library)
                                )
                                if retained.revision != body["revision"]:
                                    raise ModelSettingsConflict("model settings changed; refresh")
                            existing = next(
                                (item for item in retained.locations if item.id == row.get("id")),
                                None,
                            )
                            if existing is not None:
                                row["path"] = str(existing.path)
                            elif "relativeTo" in item:
                                reference = item["relativeTo"]
                                if (
                                    not isinstance(reference, dict)
                                    or set(reference) != {"location", "name"}
                                    or not isinstance(reference["location"], str)
                                    or not isinstance(reference["name"], str)
                                    or not reference["name"]
                                    or reference["name"] in {".", ".."}
                                    or any(char in reference["name"] for char in "/\\\0")
                                    or os.name == "nt"
                                    and ":" in reference["name"]
                                ):
                                    raise MountsError("expected an immediate model child folder")
                                parent = next(
                                    (
                                        location
                                        for location in retained.locations
                                        if location.id == reference["location"]
                                        and not location.kind
                                    ),
                                    None,
                                )
                                if parent is None:
                                    raise MountsError("unknown parent model location")
                                row["path"] = str(parent.path / reference["name"])
                        item = row
                    locations.append(item)
                raw = {**raw, "locations": locations}
            settings = replace(ModelSettings.from_wire(raw), library=service.library)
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
            await asyncio.to_thread(settings.save, body["revision"])
            result = await response(project, request)
            service.publish(app, mount_ids=service.mount_ids())
            return result
        except ModelSettingsConflict as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except StoreLockTimeout:
            return web.json_response(
                {"error": "model settings are being edited; retry"}, status=409
            )
        except (MountsError, ValueError) as exc:
            return error_response(request, exc)
        except OSError:
            return web.json_response({"error": "model settings could not be saved"}, status=500)

    async def handle_project(request: web.Request) -> web.Response:
        require_storage(request)
        try:
            project = request.match_info["project"]
            ProjectFolders.validate_project(project)
            await validate_project(request, project)
            body = await request.json()
            if (
                not isinstance(body, dict)
                or set(body) != {"enabled"}
                or type(body["enabled"]) is not bool
            ):
                raise MountsError("expected enabled boolean")
            for mount_id in service.refresh_models():
                service.scan_soon(app, mount_id)
            settings = ModelSettings.load(service.library)
            location = next(
                (row for row in settings.locations if row.id == request.match_info["location"]),
                None,
            )
            if location is None:
                return web.json_response({"error": "unknown model location"}, status=404)
            if location.visibility == "always-on" and not body["enabled"]:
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
            if body["enabled"]:
                selected.extend(mount.id for mount in location.mounts(0))
            output = service.projects.output(project, service.settings_table.output_mount)
            service.update_project(
                project,
                selected,
                output,
                group_choice=(
                    tuple(mount.id for mount in location.mounts(0, include_absent=True)),
                    body["enabled"],
                ),
            )
            service.publish(app, mount_ids=service.mount_ids())
            return await response(project, request)
        except ModelSettingsConflict as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except (MountsError, ValueError) as exc:
            return error_response(request, exc)

    async def handle_hidden(request: web.Request) -> web.Response:
        if not machine_access_enabled(request):
            require_operator(request, write=True)
        try:
            project = request.match_info["project"]
            await validate_project(request, project)
            context = service.project_context(project)
            body = await request.json()
            if request.method == "DELETE":
                if not isinstance(body, dict) or set(body) != {"identity"}:
                    raise ValueError("expected hidden model identity")
                preference = next(
                    (
                        row
                        for row in service.projects.hidden_model_preferences(project)
                        if body["identity"] in cast("list[str]", row["identities"])
                    ),
                    None,
                )
                if preference is None:
                    return web.json_response({"error": "unknown hidden model"}, status=404)
                selected = HiddenModelPreference(
                    str(preference["name"]),
                    str(preference["kind"]),
                    tuple(cast("list[str]", preference["identities"])),
                )
            else:
                if (
                    not isinstance(body, dict)
                    or set(body) != {"asset", "kind"}
                    or not isinstance(body["kind"], str)
                    or not body["kind"].startswith("model/")
                    or not isinstance(body["asset"], dict)
                ):
                    raise ValueError("expected model asset and kind")
                wire = cast("dict[str, object]", body["asset"])
                virtual = wire.get("virtualPath")
                if not isinstance(virtual, str):
                    raise ValueError("model asset requires virtualPath")
                parts = virtual.split("/", 2)
                if (
                    len(parts) != 3
                    or parts[1] not in context.mounts
                    or service.table.kind(parts[1]) != body["kind"]
                ):
                    raise ValueError("model is outside project folders")
                with use_asset_folders(replace(context, hidden_models=())):
                    if parts[0] == "model-files":
                        ref = service.table.ref(virtual)
                    elif parts[0] == "mounts":
                        mount = service.table.get(parts[1])
                        if mount is None:
                            raise ValueError("model folder is unavailable")
                        ref = service.table.bind_relative_file(body["kind"], mount.path, parts[2])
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
                        body["kind"],
                        model_visibility_ids(path, ref.digest if isinstance(ref, AssetRef) else ""),
                    )
            service.projects.set_model_hidden(project, selected, request.method == "PUT")
            service.publish(app, kinds=(selected.kind,))
            if not machine_access_enabled(request):
                return await response(project, request)
            scan_pending_models()
            return web.json_response(
                {"hiddenModels": service.projects.hidden_model_preferences(project)},
                headers={"Cache-Control": "no-store"},
            )
        except (AssetError, MountsError, ValueError) as exc:
            return error_response(request, exc)
        except OSError:
            return web.json_response({"error": "model preference could not be saved"}, status=500)

    app.router.add_put("/api/models/hidden/{project}", handle_hidden)
    app.router.add_delete("/api/models/hidden/{project}", handle_hidden)
    app.router.add_get("/api/models/inventory", handle_inventory)
    app.router.add_get("/api/models/settings", handle_get)
    app.router.add_put("/api/models/settings", handle_put)
    app.router.add_get("/api/models/locations/{location}/children", handle_children)
    app.router.add_post("/api/models/inspect", handle_inspect)
    app.router.add_put("/api/models/locations/{location}/projects/{project}", handle_project)
