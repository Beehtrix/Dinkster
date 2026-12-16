"""Revision-checked preferences, patched without replacing unseen fields."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Generator, Iterable
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast

from dinkster_store.primitives import open_sqlite
from filelock import FileLock, Timeout

from ._legacy_records import legacy_store_exists
from ._records import object_value
from ._workflows import text
from .client import LibraryError

if TYPE_CHECKING:
    from ._records import Records

MAX_SETTINGS_REPLY = 1024 * 1024


def project_folder_names(records: Records) -> dict[str, str]:
    grants = object_value(preference(records, "folders.grants.get", {})["folders"], "grants")
    mounts = object_value(object_value(grants["values"], "grants").get("mounts", {}), "mounts")
    by_path = {object_value(raw, "mount")["path"]: mount for mount, raw in mounts.items()}
    names: dict[str, str] = {}
    active: set[str] = set()
    for (raw,) in records.db.execute("SELECT document FROM projects"):
        project = object_value(json.loads(raw), "project")
        active.add(cast(str, project["id"]))
        parent = project.get("filesFolder")
        if isinstance(parent, str):
            for kind in ("input", "output"):
                mount = by_path.get(str(Path(parent) / kind))
                if mount is not None:
                    names[mount] = f"{project['name']} {kind}"
    deleted = {
        identifier for (identifier,) in records.db.execute("SELECT id FROM deleted_project_ids")
    }
    identifier = re.compile(r"(?:p-)?[0-9a-f]{8}(?:-?[0-9a-f]{4}){3}-?[0-9a-f]{12}", re.IGNORECASE)
    for raw_path, mount in by_path.items():
        path = Path(cast(str, raw_path))
        kind = path.name
        if mount in names or kind not in ("input", "output"):
            continue
        owner, separator, suffix = mount.rpartition(f"-{kind}")
        if not separator or suffix and re.fullmatch(r"-[0-9]+", suffix) is None:
            continue
        if owner in active or owner not in deleted and identifier.fullmatch(owner) is None:
            continue
        parent_name = path.parent.name
        if not parent_name or identifier.fullmatch(parent_name):
            parent_name = "Deleted project"
        names[mount] = f"{parent_name} {kind}"
    return names


def project_mount_ids(
    values: dict[str, object], mounts: dict[str, object], project: str
) -> set[str]:
    shared = cast("list[str]", values.get("shared", list(mounts)))
    selected = object_value(values.get("projects", {}), "projects")
    excluded = object_value(values.get("excluded", {}), "excluded")
    return (set(shared) | set(cast("list[str]", selected.get(project, [])))) - set(
        cast("list[str]", excluded.get(project, []))
    )


def _merge(current: dict[str, object], patch: dict[str, object]) -> None:
    for name, value in patch.items():
        previous = current.get(name)
        if isinstance(value, dict) and isinstance(previous, dict):
            _merge(cast("dict[str, object]", previous), cast("dict[str, object]", value))
        else:
            current[name] = value


@contextmanager
def model_settings_lock() -> Generator[None]:
    home = Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    lock = FileLock(
        home / "model-settings.lock", timeout=3, preserve_lock_file=True, is_singleton=True
    )
    try:
        lock.acquire()
    except Timeout as error:
        raise LibraryError("busy", "Account model settings are in use") from error
    try:
        yield
    finally:
        lock.release()


def model_preferences(operation: str, arguments: dict[str, object]) -> dict[str, object]:
    if operation not in ("folders.models.get", "folders.models.patch"):
        raise LibraryError("operation", f"unknown library operation: {operation}")
    home = Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
    writing = operation.endswith(".patch")
    if set(arguments) - ({"revision", "patch", "remove"} if writing else set()):
        raise LibraryError("invalid", "unknown model preference field")
    patch, paths = _changes(arguments, writing=writing)
    with model_settings_lock():
        if any(
            os.path.lexists(home / name)
            for name in (
                "model-settings.json",
                "model-file-selections.json",
                "model-settings-migration.json",
            )
        ):
            raise LibraryError(
                "migration", "Finish the complete account model settings migration first"
            )
        db_path = home / "model-settings.sqlite"
        if not writing and db_path.exists():
            with closing(open_sqlite(db_path, timeout=30)) as db:
                db.execute("BEGIN")
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, 1):
                    raise LibraryError("format", f"Unsupported model settings format: {version}")
                if version == 1:
                    row = db.execute(
                        "SELECT revision,document FROM preferences WHERE id=1"
                    ).fetchone()
                    revision = row[0] if row else 0
                    values = (
                        object_value(json.loads(row[1]), "stored model settings") if row else {}
                    )
                    return {"folders": {"revision": revision, "values": values}}
        with closing(open_sqlite(db_path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise LibraryError("format", f"Unsupported model settings format: {version}")
            db.execute(
                "CREATE TABLE IF NOT EXISTS preferences "
                "(id INTEGER PRIMARY KEY CHECK(id=1), "
                "revision INTEGER NOT NULL, document TEXT NOT NULL)"
            )
            if version != 1:
                db.execute("PRAGMA user_version=1")
            row = db.execute("SELECT revision,document FROM preferences WHERE id=1").fetchone()
            revision = row[0] if row else 0
            values = object_value(json.loads(row[1]), "stored model settings") if row else {}
            if writing:
                expected = arguments.get("revision")
                if type(expected) is not int or expected != revision:
                    raise LibraryError(
                        "stale", "model settings changed; read them again before saving"
                    )
                selected = [
                    object_value(raw, "location").get("path")
                    for raw in object_value(values.get("locations", {}), "locations").values()
                ]
                _apply(values, patch, paths)
                selected.extend(
                    object_value(raw, "location").get("path")
                    for raw in object_value(values.get("locations", {}), "locations").values()
                )
                _remember_directories(db, selected)
                revision += 1
                db.execute(
                    "INSERT INTO preferences VALUES (1,?,?) ON CONFLICT(id) DO UPDATE SET "
                    "revision=excluded.revision,document=excluded.document",
                    (revision, json.dumps(values, allow_nan=False)),
                )
        return {"folders": {"revision": revision, "values": values}}


def _remember_directories(db: sqlite3.Connection, paths: Iterable[object]) -> None:
    # Account-wide selections remain protected after removal or helper restart.
    db.execute("CREATE TABLE IF NOT EXISTS selected_directories (path TEXT PRIMARY KEY)")
    for path in paths:
        if isinstance(path, str):
            db.execute(
                "INSERT OR IGNORE INTO selected_directories VALUES (?)",
                (str(Path(path).expanduser().resolve()),),
            )


def selected_directories() -> list[Path]:
    home = Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
    with model_settings_lock(), closing(open_sqlite(home / "model-settings.sqlite")) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='selected_directories'"
        ).fetchone():
            return []
        return [Path(row[0]) for row in db.execute("SELECT path FROM selected_directories")]


def remember_selected_directories(paths: Iterable[object]) -> None:
    home = Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
    with model_settings_lock(), closing(open_sqlite(home / "model-settings.sqlite")) as db, db:
        _remember_directories(db, paths)


def _changes(
    arguments: dict[str, object], *, writing: bool
) -> tuple[dict[str, object], list[list[str]]]:
    patch = object_value(arguments.get("patch", {}), "settings patch") if writing else {}
    raw_remove = arguments.get("remove", [])
    if not isinstance(raw_remove, list):
        raise LibraryError("invalid", "removed settings paths must be a list")
    paths: list[list[str]] = []
    for raw_path in cast("list[object]", raw_remove):
        if not isinstance(raw_path, list) or not raw_path:
            raise LibraryError("invalid", "removed settings paths must be nonempty lists")
        paths.append(
            [text(part, "settings path component") for part in cast("list[object]", raw_path)]
        )
    return patch, paths


def _apply(values: dict[str, object], patch: dict[str, object], paths: list[list[str]]) -> None:
    # Null is a stored value. Removal is explicit, so unknown fields survive.
    _merge(values, patch)
    for path in paths:
        current = values
        for name in path[:-1]:
            child = current.get(name)
            if not isinstance(child, dict):
                raise LibraryError("invalid", "removed settings parent must be an object")
            current = cast("dict[str, object]", child)
        current.pop(path[-1], None)


def preferences(
    records: Records, operation: str, arguments: dict[str, object]
) -> dict[str, object]:
    paired = operation in ("folders.get", "folders.patch")
    writing = operation.endswith(".patch")
    if paired and set(arguments) != ({"grants", "projects"} if writing else set()):
        raise LibraryError("invalid", "folder patch requires grants and projects changes")
    with records.db:
        # Paired reads need one snapshot; paired writes must roll back both records.
        records.db.execute("BEGIN IMMEDIATE" if writing else "BEGIN")
        selected: list[object] = []
        grants_patch = arguments.get("grants", {}) if paired else arguments
        if writing and (paired or operation == "folders.grants.patch"):
            patch, removed = _changes(object_value(grants_patch, "grants"), writing=True)
            changed = object_value(patch.get("mounts", {}), "mounts")
            old = object_value(preference(records, "folders.grants.get", {})["folders"], "grants")
            mounts = object_value(object_value(old["values"], "grants").get("mounts", {}), "mounts")
            for identifier in changed:
                selected.append(object_value(mounts.get(identifier, {}), "mount").get("path"))
            for path in removed:
                if path[0] == "mounts":
                    identifiers = [path[1]] if len(path) > 1 else mounts
                    selected.extend(
                        object_value(mounts.get(identifier, {}), "mount").get("path")
                        for identifier in identifiers
                    )
            # Only explicit selections count; project creation calls preference directly.
            for identifier, raw in changed.items():
                mount = {
                    **object_value(mounts.get(identifier, {}), "mount"),
                    **object_value(raw, "mount"),
                }
                selected.append(mount.get("path"))
        if paired:
            result = {
                name: preference(
                    records,
                    f"folders.{name}.{'patch' if writing else 'get'}",
                    object_value(arguments[name], f"{name} changes") if writing else {},
                )["folders"]
                for name in ("grants", "projects")
            }
            names = project_folder_names(records)
            if names:
                result["names"] = names
        else:
            result = preference(records, operation, arguments)
        if selected:
            remember_selected_directories(selected)
        return result


def preference(records: Records, operation: str, arguments: dict[str, object]) -> dict[str, object]:
    """Read or patch one settings record within the caller's transaction."""
    prefix = operation.rsplit(".", 1)[0]
    if prefix not in (
        "settings",
        "folders.projects",
        "folders.grants",
        "cleanup.policy",
    ) or operation not in (
        f"{prefix}.get",
        f"{prefix}.patch",
    ):
        raise LibraryError("operation", f"unknown library operation: {operation}")
    folders = prefix.startswith("folders.")
    policy = prefix == "cleanup.policy"
    legacy = {
        "settings": ("settings.json", "pack-settings"),
        "folders.projects": ("project-folders.json",),
        "folders.grants": ("mounts.toml",),
        "cleanup.policy": (),
    }[prefix]
    if any(legacy_store_exists(records.root, name) for name in ("library.sqlite", *legacy)):
        raise LibraryError("migration", "Finish the complete library migration first")
    writing = operation.endswith(".patch")
    allowed: set[str] = {"environment", "pack"} if prefix == "settings" else set()
    if writing:
        allowed |= {"revision", "patch", "remove"}
    if set(arguments) - allowed:
        raise LibraryError("invalid", "unknown preference record field")
    identity: dict[str, object] = {}
    if policy:
        key = ("cleanup", "policy")
    elif folders:
        key = ("folders", prefix.split(".")[1])
    else:
        if ("environment" in arguments) == ("pack" in arguments):
            raise LibraryError("invalid", "settings require exactly one environment or pack")
        kind = "environment" if "environment" in arguments else "pack"
        identifier = text(arguments[kind], f"settings {kind}")
        key = (kind, identifier)
        identity[kind] = identifier
    result_key = "policy" if policy else "folders" if folders else "settings"
    patch, paths = _changes(arguments, writing=writing)
    row = records.db.execute(
        "SELECT revision,document FROM settings_records WHERE kind=? AND id=?", key
    ).fetchone()
    revision = row[0] if row else 0
    values: dict[str, object] = (
        object_value(json.loads(row[1]), "stored settings")
        if row
        else {"limitBytes": 10000000000}
        if policy
        else {}
    )
    if writing:
        expected = arguments.get("revision")
        if type(expected) is not int or expected != revision:
            raise LibraryError("stale", "settings changed; read them again before saving")
        _apply(values, patch, paths)
    if policy:
        limit = values.get("limitBytes")
        if "limitBytes" not in values or (
            limit is not None and (type(limit) is not int or not 0 < limit <= 2**53 - 1)
        ):
            raise LibraryError("invalid", "limitBytes must be a positive safe integer or null")
    if writing:
        revision += 1
        result = {result_key: {**identity, "revision": revision, "values": values}}
        # Folder records can exceed a line; negotiated framing carries them intact.
        if not folders and (
            len(json.dumps({"result": result}, allow_nan=False).encode("utf-8")) + 1
            > MAX_SETTINGS_REPLY
        ):
            raise LibraryError("invalid", "settings reply exceeds the 1 MiB limit")
        records.db.execute(
            "INSERT INTO settings_records VALUES (?,?,?,?) "
            "ON CONFLICT(kind,id) DO UPDATE SET "
            "revision=excluded.revision,document=excluded.document",
            (*key, revision, json.dumps(values, allow_nan=False)),
        )
        records.db.execute(
            "INSERT INTO changes(kind,id,revision) VALUES (?,?,?)",
            (result_key, json.dumps(key, separators=(",", ":")), revision),
        )
    return {result_key: {**identity, "revision": revision, "values": values}}
