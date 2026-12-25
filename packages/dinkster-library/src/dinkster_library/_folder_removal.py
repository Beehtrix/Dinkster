"""Known-folder removal uses grants, project use and explicit confirmation."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ._records import object_value
from ._settings import (
    model_preferences,
    model_settings_lock,
    preference,
    project_folder_names,
    project_mount_ids,
    selected_directories,
)
from .client import LibraryError
from .model_folders import model_mounts
from .produced_scratch import is_link_or_junction

if TYPE_CHECKING:
    from ._records import Records


def _unlinked(path: Path) -> bool:
    return not any(is_link_or_junction(part) for part in (path, *path.parents))


@contextmanager
def _directory(path: Path) -> Generator[int]:
    if sys.platform == "win32":
        raise LibraryError("invalid", "descriptor-based folder traversal is unavailable")
    descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts[1:]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


def _walk(descriptor: int, *, remove: bool = False) -> tuple[int, int]:
    if sys.platform == "win32":
        raise LibraryError("invalid", "descriptor-based folder traversal is unavailable")
    files = size = 0
    for name in os.listdir(descriptor):
        identity = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        if stat.S_ISDIR(identity.st_mode):
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            try:
                count, length = _walk(child, remove=remove)
            finally:
                os.close(child)
            files += count
            size += length
            if remove:
                os.rmdir(name, dir_fd=descriptor)
        else:
            files += 1
            if stat.S_ISREG(identity.st_mode):
                size += identity.st_size
            if remove:
                os.unlink(name, dir_fd=descriptor)
    return files, size


def _contents(path: Path) -> tuple[int, int]:
    if shutil.rmtree.avoids_symlink_attacks:
        with _directory(path) as descriptor:
            return _walk(descriptor)
    files = size = 0
    with os.scandir(path) as entries:
        for entry in entries:
            child = Path(entry.path)
            if is_link_or_junction(child):
                files += 1
            elif entry.is_dir(follow_symlinks=False):
                count, length = _contents(child)
                files += count
                size += length
            else:
                files += 1
                size += entry.stat(follow_symlinks=False).st_size
    return files, size


def _overlaps(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _folders(records: Records) -> tuple[dict[str, object], dict[str, object]]:
    grants = object_value(preference(records, "folders.grants.get", {})["folders"], "grants")
    projects = object_value(
        preference(records, "folders.projects.get", {})["folders"], "project folders"
    )
    return grants, projects


def _remove_empty_project_directory(records: Records, path: Path) -> None:
    owner = records.db.execute(
        "SELECT project,device,inode FROM created_project_directories WHERE path=?", (str(path),)
    ).fetchone()
    if owner is None:
        return
    if records.db.execute(
        "SELECT 1 FROM projects WHERE json_extract(document,'$.uid')=?", (owner[0],)
    ).fetchone():
        return
    # A mount is a selected folder even when it is missing or no project uses it.
    grants, _ = _folders(records)
    mounts = object_value(object_value(grants["values"], "grants").get("mounts", {}), "mounts")
    models = object_value(model_preferences("folders.models.get", {})["folders"], "models")
    locations = object_value(
        object_value(models["values"], "models").get("locations", {}), "locations"
    )
    if any(
        _overlaps(path, Path(cast(str, object_value(raw, "folder")["path"])).resolve())
        for raw in (*mounts.values(), *locations.values())
    ) or any(_overlaps(path, selected) for selected in selected_directories()):
        return
    original = (int(owner[1], 0), int(owner[2], 0))
    try:
        if not _unlinked(path):
            return
        if shutil.rmtree.avoids_symlink_attacks:
            with _directory(path.parent) as parent:
                identity = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                if (identity.st_dev, identity.st_ino) != original:
                    return
                os.rmdir(path.name, dir_fd=parent)
        else:
            identity = path.stat(follow_symlinks=False)
            if (identity.st_dev, identity.st_ino) != original:
                return
            path.rmdir()
    except OSError:
        # rmdir never removes other contents, including a concurrent writer's file.
        return
    records.db.execute("DELETE FROM created_project_directories WHERE path=?", (str(path),))


def folder_rows(
    records: Records,
    *,
    inspect: str | None = None,
    for_project: dict[str, object] | None = None,
    include_models: bool = False,
    inspect_contents: bool = True,
) -> list[dict[str, object]]:
    grants, projects = _folders(records)
    mounts = object_value(object_value(grants["values"], "grants").get("mounts", {}), "mounts")
    memberships = object_value(projects["values"], "project folders")
    outputs = object_value(memberships.get("outputs", {}), "outputs")
    inputs = object_value(memberships.get("inputs", {}), "inputs")
    mount_paths = {
        mount: Path(cast(str, object_value(raw, "mount")["path"])).resolve()
        for mount, raw in mounts.items()
    }
    model_record = object_value(model_preferences("folders.models.get", {})["folders"], "models")
    model_values = object_value(model_record["values"], "models")
    locations = object_value(
        model_values.get(
            "locations", {"models": {"path": str(Path.home() / "Dinkster" / "Models")}}
        ),
        "model locations",
    )
    model_paths: dict[str, tuple[Path, str]] = {}
    for location_id, raw_location in locations.items():
        location = object_value(raw_location, "model location")
        for mount_id, model_path, _, _ in model_mounts(
            location_id,
            Path(cast(str, location["path"])).expanduser(),
            cast(str, location.get("kind", "")),
            include_absent=True,
        ):
            model_paths[mount_id] = (
                model_path.resolve(),
                cast(str, location.get("visibility", "default-on")),
            )
    users: list[tuple[dict[str, object], list[Path]]] = []
    for (raw,) in records.db.execute("SELECT document FROM projects"):
        project = object_value(json.loads(raw), "project")
        if project["deleted"]:
            continue
        identifier = cast(str, project["id"])
        ids = project_mount_ids(memberships, mounts, identifier)
        ids.update(
            value
            for value in (outputs.get(identifier), inputs.get(identifier))
            if isinstance(value, str)
        )
        selected = set(
            cast(
                "list[str]",
                object_value(memberships.get("projects", {}), "projects").get(identifier, []),
            )
        )
        excluded = set(
            cast(
                "list[str]",
                object_value(memberships.get("excluded", {}), "excluded").get(identifier, []),
            )
        )
        shared = set(cast("list[str]", memberships.get("shared", [])))
        enabled_models = [
            model_path
            for mount_id, (model_path, visibility) in model_paths.items()
            if visibility == "always-on"
            or mount_id not in excluded
            and (
                mount_id in selected
                if visibility == "opt-in"
                else visibility == "default-on" or mount_id in selected | shared
            )
        ]
        users.append(
            (
                {"id": identifier, "name": project["name"]},
                enabled_models + [mount_paths[mount] for mount in ids if mount in mounts],
            )
        )
    parents = {
        path: frozenset(path.parents) for path in {path for _, paths in users for path in paths}
    }
    made = {
        mount: (project, path, device, inode)
        for mount, project, path, device, inode in records.db.execute(
            "SELECT mount,project,path,device,inode FROM created_project_folders"
        )
    }
    mounts = dict(mounts)
    if include_models:
        for location_id, raw_location in locations.items():
            location = object_value(raw_location, "model location")
            mounts[f"model:{location_id}"] = location
    names = project_folder_names(records)
    protected_paths = {
        parent for selected in selected_directories() for parent in (selected, *selected.parents)
    }
    rows: list[dict[str, object]] = []
    for identifier, raw in mounts.items():
        mount = object_value(raw, "mount")
        path = Path(cast(str, mount["path"]))
        resolved_path = path.resolve()
        ancestors = frozenset(resolved_path.parents)
        owner = made.get(identifier)
        used_by = [
            project
            for project, paths in users
            if any(
                resolved_path == other or resolved_path in parents[other] or other in ancestors
                for other in paths
            )
        ]
        if for_project is not None and not (
            owner is not None
            and owner[0] == for_project["uid"]
            or identifier == inputs.get(cast(str, for_project["id"]))
            or str(path) == for_project.get("folder")
        ):
            continue
        created = (
            owner is not None and str(path) == owner[1] and resolved_path not in protected_paths
        )
        files = size = None
        try:
            identity = path.stat(follow_symlinks=False)
            safe = _unlinked(path) and stat.S_ISDIR(identity.st_mode)
            created = (
                created
                and owner is not None
                and (identity.st_dev, identity.st_ino)
                == (int(str(owner[2]), 0), int(str(owner[3]), 0))
            )
            if (
                inspect_contents
                and safe
                and (created or identifier == inspect or for_project is not None)
            ):
                files, size = _contents(path)
        except OSError:
            safe = False
        rows.append(
            {
                "id": identifier,
                "path": str(path),
                "name": names.get(identifier, identifier),
                "writable": mount.get("mode", "read") == "readwrite",
                "createdByProject": owner[0] if created and owner is not None else None,
                "usedBy": used_by,
                "files": files,
                "bytes": size,
                "available": safe,
            }
        )
    return rows


def folder_operation(
    records: Records,
    operation: str,
    arguments: dict[str, object],
    *,
    created_by_project: str | None = None,
) -> dict[str, object]:
    if operation not in (
        "folders.removal.list",
        "folders.removal.delete",
        "folders.removal.forget",
    ):
        raise LibraryError("operation", f"unknown library operation: {operation}")
    deleting = operation != "folders.removal.list"
    allowed = {"id"} if deleting else {"id", "includeModels"}
    if deleting:
        allowed |= (
            {"revision", "location"}
            if operation.endswith(".forget")
            else {"revision", "confirmation"}
        )
    if set(arguments) - allowed:
        raise LibraryError("invalid", "invalid folder removal arguments")
    identifier = arguments.get("id")
    if identifier is not None and not isinstance(identifier, str):
        raise LibraryError("invalid", "folder id must be a string")
    with records.db, ExitStack() as locks:
        # Acquire the library before account settings, as project deletion does.
        records.db.execute("BEGIN IMMEDIATE" if deleting else "BEGIN")
        if deleting:
            locks.enter_context(model_settings_lock())
        grants, _ = _folders(records)
        rows = folder_rows(
            records,
            inspect=identifier,
            include_models=arguments.get("includeModels") is True
            or operation.endswith(".forget")
            or isinstance(identifier, str)
            and identifier.startswith("model:"),
            inspect_contents=not operation.endswith(".forget"),
        )
        if not deleting:
            return {"folders": rows, "revision": grants["revision"]}
        if (
            type(arguments.get("revision")) is not int
            or arguments["revision"] != grants["revision"]
        ):
            raise LibraryError("stale", "folder grants changed; read them again before deleting")
        row = next((row for row in rows if row["id"] == identifier), None)
        if row is None:
            raise LibraryError("missing", "folder is not known")
        if created_by_project is not None and row["createdByProject"] != created_by_project:
            raise LibraryError("denied", "the folder was not made by this project")
        if operation == "folders.removal.forget":
            if row["usedBy"]:
                raise LibraryError("busy", "a project still uses this folder")
            location_id = arguments.get("location")
            if location_id is not None and not isinstance(location_id, str):
                raise LibraryError("invalid", "model location id must be a string")
            if isinstance(identifier, str) and identifier.startswith("model:"):
                location_id = identifier.removeprefix("model:")
            if location_id is not None:
                models = object_value(
                    model_preferences("folders.models.get", {})["folders"], "models"
                )
                values = object_value(models["values"], "models")
                locations = object_value(
                    values.get(
                        "locations", {"models": {"path": str(Path.home() / "Dinkster" / "Models")}}
                    ),
                    "model locations",
                )
                location = object_value(locations.get(location_id, {}), "model location")
                if (
                    not isinstance(location.get("path"), str)
                    or Path(cast(str, location["path"])).resolve()
                    != Path(cast(str, row["path"])).resolve()
                ):
                    raise LibraryError("stale", "model location changed; refresh before removing")
                model_preferences(
                    "folders.models.patch",
                    {
                        "revision": models["revision"],
                        "patch": {
                            "locations": {
                                key: value for key, value in locations.items() if key != location_id
                            },
                            "order": [
                                key
                                for key in cast("list[str]", values.get("order", list(locations)))
                                if key != location_id
                            ],
                            **(
                                {"downloadLocation": None}
                                if values.get("downloadLocation") == location_id
                                else {}
                            ),
                        },
                        "remove": [["locations", location_id]],
                    },
                )
            values = object_value(grants["values"], "grants")
            settings = object_value(values.get("settings", {}), "settings")
            if not cast(str, identifier).startswith("model:"):
                preference(
                    records,
                    "folders.grants.patch",
                    {
                        "revision": grants["revision"],
                        "remove": [["mounts", row["id"]]],
                        "patch": {"settings": {"output-mount": None}}
                        if settings.get("output-mount") == row["id"]
                        else {},
                    },
                )
            records.db.execute("DELETE FROM created_project_folders WHERE mount=?", (row["id"],))
            return {"removed": True, "remainingFiles": 0}
        if not row["writable"]:
            raise LibraryError("denied", "Dinkster can only read this folder")
        if row["usedBy"]:
            raise LibraryError("busy", "a project still uses this folder")
        if row["createdByProject"] is None:
            raise LibraryError(
                "denied", "Dinkster did not make this folder; remove it from the list instead"
            )
        if not row["available"] or row["files"] is None:
            raise LibraryError("invalid", "the folder cannot be verified")
        path = Path(cast(str, row["path"]))
        before = path.stat(follow_symlinks=False)
        original = (before.st_dev, before.st_ino)
        failures: list[BaseException] = []

        def failed(function: object, name: str, error: BaseException) -> None:
            failures.append(error)

        try:
            if shutil.rmtree.avoids_symlink_attacks:
                with _directory(path.parent) as parent, _directory(path) as descriptor:
                    identity = os.fstat(descriptor)
                    if (identity.st_dev, identity.st_ino) != original:
                        raise LibraryError("invalid", "the folder changed")
                    if row["createdByProject"] is not None:
                        created_identity = records.db.execute(
                            "SELECT device,inode FROM created_project_folders WHERE mount=?",
                            (identifier,),
                        ).fetchone()
                        if original != tuple(int(str(value), 0) for value in created_identity):
                            raise LibraryError("invalid", "the original folder changed")
                    _walk(descriptor, remove=True)
                    current = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                    if (current.st_dev, current.st_ino) != original:
                        raise LibraryError("invalid", "the original folder moved")
                    os.rmdir(path.name, dir_fd=parent)
            else:
                if not _unlinked(path):
                    raise LibraryError("invalid", "the folder must not be linked")
                shutil.rmtree(path, onexc=failed)
        except OSError as error:
            failures.append(error)
        if failures or path.exists():
            try:
                remaining, _ = _contents(path) if _unlinked(path) else (row["files"], 0)
            except OSError:
                remaining = row["files"]
            return {"removed": False, "remainingFiles": remaining}
        grants, _ = _folders(records)
        values = object_value(grants["values"], "grants")
        settings = object_value(values.get("settings", {}), "settings")
        preference(
            records,
            "folders.grants.patch",
            {
                "revision": grants["revision"],
                "remove": [["mounts", row["id"]]],
                "patch": (
                    {"settings": {"output-mount": None}}
                    if settings.get("output-mount") == row["id"]
                    else {}
                ),
            },
        )
        records.db.execute("DELETE FROM created_project_folders WHERE mount=?", (row["id"],))
        _remove_empty_project_directory(records, path.parent)
        return {"removed": True, "remainingFiles": 0}
