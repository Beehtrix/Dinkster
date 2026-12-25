"""Helper-owned project transactions. Engines never import this module."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from dinkster_store.primitives import open_read, open_sqlite

from ._helper_locks import Coordination, database_identity
from ._references import References
from .client import LibraryError

FORMAT = 2
CODE_VERSION = 4
UNSUPPORTED_FORMAT = "The library format is not supported by these tools."


def direct_engine_library(root: Path) -> bool:
    """A library written before the helper format, which these tools do not read."""
    if os.path.lexists(root / "library-format.json") or os.path.lexists(
        root / "record-migration.json"
    ):
        return False
    return any(
        os.path.lexists(root / name)
        for name in ("library.sqlite", "history.sqlite", "principals.sqlite")
    )


def object_value(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise LibraryError("invalid", f"{name} must be an object")
    return cast("dict[str, object]", value)


def project_id(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", value) is None:
        raise LibraryError("invalid", "project id must match [a-z0-9][a-z0-9-]{0,63}")
    return value


def make_directory(path: Path, created: list[Path]) -> None:
    missing: list[Path] = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        try:
            directory.mkdir()
        except FileExistsError:
            if not directory.is_dir():
                raise
        else:
            created.append(directory)
    if not path.is_dir():
        raise NotADirectoryError(str(path))


class Records:
    def __init__(
        self,
        root: Path,
        *,
        environment: Mapping[str, str] | None = None,
        retire_deleted: bool = True,
        wait_noticed: bool = False,
    ) -> None:
        if direct_engine_library(root):
            raise LibraryError("format", UNSUPPORTED_FORMAT)
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self._references = References(root)
        from ._resolvers import Resolvers

        self._resolvers = Resolvers(self)
        self._coordination = Coordination(root, environment=environment, wait_noticed=wait_noticed)
        self._connection: sqlite3.Connection | None = None
        try:
            with self._coordination.admission():
                marker = root / "library-format.json"
                if marker.exists():
                    with open_read(marker, encoding="utf-8") as stream:
                        required = object_value(json.load(stream), "library format")
                    if required != {
                        "format": "dinkster.library-format/1",
                        "requiredCapabilities": ["library-helper/1"],
                        "libraryApi": 1,
                    }:
                        raise LibraryError("format", "This library requires newer library code")
                before = None
                if os.path.lexists(root / "records.sqlite"):
                    self._coordination.shared()
                    before = database_identity(root)
                else:
                    self._coordination.exclusive("update")
                self._connection = open_sqlite(
                    root / "records.sqlite",
                    timeout=max(0, self._coordination.deadline - time.monotonic()),
                )
                db = self._connection
                current = db.execute("PRAGMA user_version").fetchone()[0]
                if current not in (0, 1, FORMAT):
                    raise LibraryError(
                        "format",
                        f"This library needs format {current}; this helper carries {FORMAT}.",
                    )
                if current:
                    minimum = db.execute("SELECT minimum_code FROM metadata").fetchone()[0]
                    if minimum > CODE_VERSION:
                        raise LibraryError(
                            "format",
                            f"This library needs library code {minimum} or later. "
                            f"This helper carries {CODE_VERSION}.",
                        )
                    initialized = (
                        db.execute(
                            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
                            "AND name IN ('coordination_schema','deleted_project_ids',"
                            "'created_project_folders','created_project_directories')"
                        ).fetchone()[0]
                        == 4
                    )
                    pending_retirement = (
                        retire_deleted
                        and db.execute(
                            "SELECT 1 FROM projects "
                            "WHERE json_extract(document,'$.deleted')=1 LIMIT 1"
                        ).fetchone()
                        is not None
                    )
                    if (
                        current == FORMAT
                        and minimum == CODE_VERSION
                        and initialized
                        and not pending_retirement
                        and self._coordination.state.get("state") in {"ordinary", "prepared"}
                        and not self._coordination.state.get("backupsPending")
                    ):
                        self.identity = database_identity(root)
                        if before is not None and self.identity[:2] != before[:2]:
                            raise LibraryError(
                                "binding", "The library database changed while opening"
                            )
                        return
                # Drain never waits for admission while holding database handles.
                db.close()
                self._connection = None
                if self._coordination.lifetime.shared:
                    self._coordination.exclusive("update")
                before = (
                    database_identity(root) if os.path.lexists(root / "records.sqlite") else None
                )
                self._connection = open_sqlite(
                    root / "records.sqlite",
                    timeout=max(0, self._coordination.deadline - time.monotonic()),
                )
                db = self._connection
                current = db.execute("PRAGMA user_version").fetchone()[0]
                if current not in (0, 1, FORMAT):
                    raise LibraryError("format", "This library requires newer library code")
                if current == 0:
                    db.executescript(
                        "BEGIN IMMEDIATE;"
                        "CREATE TABLE metadata (minimum_code INTEGER NOT NULL);"
                        "INSERT INTO metadata VALUES (1);"
                        "CREATE TABLE projects (id TEXT PRIMARY KEY, document TEXT NOT NULL);"
                        "CREATE TABLE changes (sequence INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "kind TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL);"
                        "CREATE TABLE workflow_facts (scope TEXT NOT NULL, id TEXT NOT NULL, "
                        "project TEXT NOT NULL, document TEXT NOT NULL, PRIMARY KEY(scope,id));"
                        "CREATE TABLE engines (environment TEXT NOT NULL, snapshot TEXT NOT NULL, "
                        "document TEXT NOT NULL, PRIMARY KEY(environment,snapshot));"
                        "PRAGMA user_version=1; COMMIT;"
                    )
                minimum = db.execute("SELECT minimum_code FROM metadata").fetchone()[0]
                if minimum > CODE_VERSION:
                    raise LibraryError(
                        "format",
                        f"This library needs library code {minimum} or later. "
                        f"This helper carries {CODE_VERSION}.",
                    )
                if current != FORMAT:
                    if current != 0:
                        backup_root = (
                            root
                            / "backups"
                            / (
                                "before-format-2-"
                                + datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
                                + "-"
                                + uuid.uuid4().hex
                            )
                        )
                        backup_root.mkdir(parents=True)
                        backup = open_sqlite(backup_root / "records.sqlite")
                        try:
                            db.backup(backup)
                        finally:
                            backup.close()
                    db.executescript(
                        "BEGIN IMMEDIATE;"
                        "CREATE UNIQUE INDEX projects_uid "
                        "ON projects(json_extract(document,'$.uid'));"
                        "CREATE INDEX workflow_project ON workflow_facts(project);"
                        "UPDATE metadata SET minimum_code=2;"
                        "PRAGMA user_version=2; COMMIT;"
                    )
                # Backup readers can prevent Windows deletion. Keep the library
                # usable and retry maintenance on the next attachment.
                backups_pending = False
                try:
                    backups = sorted(
                        (root / "backups").glob("before-format-*/records.sqlite"),
                        key=lambda path: path.stat().st_mtime_ns,
                    )
                    for obsolete in backups[:-3]:
                        obsolete.unlink()
                        obsolete.parent.rmdir()
                except OSError:
                    backups_pending = True
                db.execute("PRAGMA journal_mode=WAL")
                retiring = (
                    retire_deleted
                    and db.execute(
                        "SELECT 1 FROM projects WHERE json_extract(document,'$.deleted')=1 LIMIT 1"
                    ).fetchone()
                    is not None
                )
                with self._references.writing() if retiring else nullcontext(), db:
                    db.execute("BEGIN IMMEDIATE")
                    # Additive tables do not change saved project documents.
                    # When a project was last opened lives beside its document, so
                    # recording an opening never advances its revision.
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS project_openings ("
                        "id TEXT PRIMARY KEY,opened TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS deleted_project_ids (id TEXT PRIMARY KEY)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS created_project_folders ("
                        "mount TEXT PRIMARY KEY,project TEXT NOT NULL,path TEXT NOT NULL,"
                        "device INTEGER NOT NULL,inode INTEGER NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS created_project_directories ("
                        "path TEXT PRIMARY KEY,project TEXT NOT NULL,"
                        "device TEXT NOT NULL,inode TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS resolver_configuration ("
                        "id INTEGER PRIMARY KEY CHECK(id=1),document TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS resolver_subscriptions ("
                        "id TEXT PRIMARY KEY,source TEXT NOT NULL,"
                        "revision INTEGER NOT NULL,payload BLOB)"
                    )
                    db.execute(
                        "CREATE UNIQUE INDEX IF NOT EXISTS resolver_source "
                        "ON resolver_subscriptions(source) WHERE payload IS NOT NULL"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS provenance_layers ("
                        "position INTEGER PRIMARY KEY AUTOINCREMENT,source TEXT NOT NULL UNIQUE)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS provenance_records ("
                        "source TEXT NOT NULL,digest TEXT NOT NULL,document TEXT NOT NULL,"
                        "PRIMARY KEY(source,digest))"
                    )
                    db.execute(
                        "CREATE INDEX IF NOT EXISTS provenance_digest ON provenance_records(digest)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS acquisition_receipts ("
                        "id TEXT PRIMARY KEY,digest TEXT NOT NULL,fetched REAL NOT NULL,"
                        "document TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE INDEX IF NOT EXISTS receipts_order "
                        "ON acquisition_receipts(fetched,id)"
                    )
                    db.execute(
                        "CREATE INDEX IF NOT EXISTS receipts_digest "
                        "ON acquisition_receipts(digest,fetched,id)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS permission_records ("
                        "principal TEXT PRIMARY KEY,revision INTEGER NOT NULL,"
                        "document TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS delegation_records ("
                        "id TEXT PRIMARY KEY,principal TEXT NOT NULL,agent TEXT NOT NULL UNIQUE,"
                        "credential TEXT NOT NULL UNIQUE,created REAL NOT NULL,"
                        "document TEXT NOT NULL,"
                        "revoked REAL,revision INTEGER NOT NULL)"
                    )
                    db.execute(
                        "CREATE INDEX IF NOT EXISTS delegations_principal "
                        "ON delegation_records(principal,created,id)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS settings_records ("
                        "kind TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,"
                        "document TEXT NOT NULL,PRIMARY KEY(kind,id))"
                    )
                    for table in (
                        "retention_universes",
                        "retention_clients",
                        "retention_quarantine",
                        "retained_owners",
                    ):
                        db.execute(f"DROP TABLE IF EXISTS {table}")
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS terminal_results ("
                        "engine TEXT NOT NULL,scope TEXT NOT NULL,job_ref TEXT NOT NULL,"
                        "document TEXT NOT NULL,PRIMARY KEY(engine,scope,job_ref))"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS claimed_result_offers ("
                        "engine TEXT NOT NULL,token TEXT NOT NULL,PRIMARY KEY(engine,token))"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS result_offers ("
                        "engine TEXT NOT NULL,scope TEXT NOT NULL,token TEXT NOT NULL,"
                        "document TEXT NOT NULL,PRIMARY KEY(engine,token))"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS result_renditions ("
                        "engine TEXT NOT NULL,scope TEXT NOT NULL,token TEXT NOT NULL,"
                        "cache_key TEXT NOT NULL,document TEXT NOT NULL,"
                        "PRIMARY KEY(engine,token,cache_key))"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS media_grants ("
                        "scope TEXT NOT NULL,digest TEXT NOT NULL,kind TEXT NOT NULL,"
                        "document TEXT NOT NULL,PRIMARY KEY(scope,digest,kind))"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS asset_grant_sources ("
                        "scope TEXT NOT NULL,digest TEXT NOT NULL,source TEXT NOT NULL,"
                        "PRIMARY KEY(scope,digest,source))"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS asset_observations ("
                        "id TEXT PRIMARY KEY,scope TEXT NOT NULL,digest TEXT NOT NULL,"
                        "original_name TEXT NOT NULL,stored_name TEXT NOT NULL,kind TEXT NOT NULL,"
                        "media_type TEXT NOT NULL,byte_size INTEGER NOT NULL,"
                        "virtual_path TEXT NOT NULL,origin TEXT NOT NULL,project TEXT NOT NULL,"
                        "created REAL NOT NULL,document TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE INDEX IF NOT EXISTS asset_observations_scope_digest "
                        "ON asset_observations(scope,project,digest,created)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS saved_records ("
                        "id TEXT PRIMARY KEY,scope TEXT NOT NULL,project TEXT NOT NULL,"
                        "modified REAL NOT NULL,revision INTEGER NOT NULL,document TEXT NOT NULL,"
                        "deleted INTEGER NOT NULL DEFAULT 0)"
                    )
                    db.execute(
                        "CREATE INDEX IF NOT EXISTS saved_records_scope "
                        "ON saved_records(scope,modified DESC,id DESC)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS dependency_manifests ("
                        "digest TEXT PRIMARY KEY,document TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS derivation_manifests ("
                        "digest TEXT PRIMARY KEY,document TEXT NOT NULL,asset_digests TEXT)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS engine_reference_manifests ("
                        "engine TEXT PRIMARY KEY,document TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS finished_history ("
                        "run_id TEXT PRIMARY KEY,scope TEXT NOT NULL,project TEXT NOT NULL,"
                        "finished REAL NOT NULL,document TEXT NOT NULL,"
                        "deleted INTEGER NOT NULL DEFAULT 0)"
                    )
                    db.execute(
                        "CREATE INDEX IF NOT EXISTS finished_history_scope "
                        "ON finished_history(scope,finished DESC,run_id DESC)"
                    )
                    if self.get_project("default") is None:
                        self.register_project("default", "Default")
                    if retiring:
                        from ._project_removal import retire_deleted_projects

                        retire_deleted_projects(self)
                    db.execute("CREATE TABLE IF NOT EXISTS coordination_schema (version INTEGER)")
                    db.execute("DELETE FROM coordination_schema")
                    db.execute("INSERT INTO coordination_schema VALUES (1)")
                    db.execute("UPDATE metadata SET minimum_code=?", (CODE_VERSION,))
                self.identity = database_identity(root)
                if before is not None and self.identity[:2] != before[:2]:
                    raise LibraryError("binding", "The library database changed while opening")
                self._coordination.resume(backupsPending=backups_pending)
        except BaseException:
            self.close()
            raise

    @property
    def db(self) -> sqlite3.Connection:
        assert self._connection is not None
        return self._connection

    def needs_drain(self) -> bool:
        if self._connection is None or self._references.reserved:
            return False
        try:
            return database_identity(self.root) != self.identity or self._coordination.needs_drain()
        except (OSError, LibraryError):
            return True

    def observe_identity(self) -> None:
        current = database_identity(self.root)
        if current[:2] != self.identity[:2]:
            raise LibraryError("binding", "The library database changed during the operation")
        self.identity = current

    @property
    def paused(self) -> bool:
        return self._connection is None

    def drain(self) -> None:
        try:
            self._references.suspend(self.db)
            self.db.close()
        except Exception as error:
            # An uncertain close must terminate the helper, not release ownership.
            raise RuntimeError("library handles could not be closed") from error
        self._connection = None
        self._coordination.lifetime.release()

    def reopen(self) -> None:
        replacement = Records(
            self.root,
            environment=self._coordination.environment,
            wait_noticed=self._coordination.wait_noticed,
        )
        self._coordination = replacement._coordination
        self._connection = replacement._connection
        self.identity = replacement.identity
        replacement._connection = None
        try:
            self._references.resume(self.db)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            self._references.close()
            if self._connection is not None:
                self._connection.close()
                self._connection = None
        except Exception as error:
            raise RuntimeError("library handles could not be closed") from error
        # A failed close retains native ownership until the helper exits.
        self._coordination.lifetime.release()

    def get_project(self, identifier: str) -> dict[str, object] | None:
        row = self.db.execute(
            "SELECT p.document,o.opened FROM projects p "
            "LEFT JOIN project_openings o ON o.id=p.id WHERE p.id=?",
            (identifier,),
        ).fetchone()
        return self._project_wire(row, self._output_folders()) if row else None

    def _output_folders(self) -> Callable[[str], str | None]:
        """Each project's output folder, chosen as the engine chooses where outputs
        go: the grant the project selected, else the library's default output grant
        (else a writable grant named "output"), and only while the project includes
        that grant; None when outputs have nowhere to go."""
        stored: dict[str, dict[str, object]] = {}
        for identifier, document in self.db.execute(
            "SELECT id,document FROM settings_records WHERE kind='folders' "
            "AND id IN ('projects','grants')"
        ):
            stored[identifier] = object_value(json.loads(document), "folder settings")
        grants = stored.get("grants", {})
        mounts = cast("dict[str, dict[str, object]]", grants.get("mounts", {}))
        default = cast("dict[str, object]", grants.get("settings", {})).get("output-mount")
        if default is None and mounts.get("output", {}).get("mode") == "readwrite":
            default = "output"
        # Before any project decides, the engine shares every grant on start.
        memberships = stored.get("projects", {"shared": list(mounts)})
        nothing: dict[str, object] = {}

        def listed(key: str, project: str) -> list[object]:
            entries = cast("dict[str, object]", memberships.get(key, nothing))
            return cast("list[object]", entries.get(project, []))

        def folder(project: str) -> str | None:
            outputs = cast("dict[str, object]", memberships.get("outputs", nothing))
            mount = outputs.get(project, default)
            shared = cast("list[object]", memberships.get("shared", []))
            if (
                not isinstance(mount, str)
                or mount not in (*shared, *listed("projects", project))
                or mount in listed("excluded", project)
            ):
                return None
            path = mounts.get(mount, nothing).get("path")
            return path if isinstance(path, str) else None

        return folder

    @staticmethod
    def _project_wire(
        row: tuple[str, str | None], folder: Callable[[str], str | None]
    ) -> dict[str, object]:
        """A stored project document with its output folder and when it was last
        opened, None when never."""
        document = object_value(json.loads(row[0]), "project")
        document["folder"] = folder(cast(str, document["id"]))
        document["lastOpenedAt"] = row[1]
        return document

    def save_project(self, document: dict[str, object]) -> dict[str, object]:
        stored = {
            key: value for key, value in document.items() if key not in ("folder", "lastOpenedAt")
        }
        self.db.execute(
            "INSERT INTO projects VALUES (?,?) ON CONFLICT(id) "
            "DO UPDATE SET document=excluded.document",
            (document["id"], json.dumps(stored, allow_nan=False)),
        )
        document["folder"] = self._output_folders()(cast(str, document["id"]))
        document["lastOpenedAt"] = document.get("lastOpenedAt")
        self.db.execute(
            "INSERT INTO changes(kind,id,revision) VALUES ('project',?,?)",
            (document["id"], document["revision"]),
        )
        return document

    def register_project(
        self,
        identifier: str,
        name: object,
        *,
        files_folder: object = None,
        created_folders: list[Path] | None = None,
        default_files_folder: bool = False,
    ) -> dict[str, object]:
        if not isinstance(name, str) or not name.strip():
            raise LibraryError("invalid", "project name must be nonempty")
        uid = str(uuid.uuid4())
        parent: Path | None = None
        if files_folder is not None:
            from ._settings import preference, remember_selected_directories

            if not isinstance(files_folder, str) or not Path(files_folder).is_absolute():
                raise LibraryError("invalid", "filesFolder must be an absolute folder path")
            try:
                parent = Path(files_folder).resolve()
                grants = cast(
                    "dict[str, object]", preference(self, "folders.grants.get", {})["folders"]
                )
                projects = cast(
                    "dict[str, object]", preference(self, "folders.projects.get", {})["folders"]
                )
                grant_values = cast("dict[str, object]", grants["values"])
                mounts = cast("dict[str, dict[str, object]]", grant_values.get("mounts", {}))
                reserved = set(mounts) | {
                    mount
                    for (mount,) in self.db.execute("SELECT mount FROM created_project_folders")
                }
                additions: dict[str, object] = {}
                selections: dict[str, str] = {}
                for kind in ("output", "input"):
                    folder = parent / kind
                    if any(
                        Path(cast(str, mount["path"])).resolve() == folder.resolve()
                        for mount in mounts.values()
                    ):
                        raise LibraryError(
                            "invalid", f"project {kind} folder is already a known folder"
                        )
                    mount_id = f"{identifier}-{kind}"
                    suffix = 2
                    while mount_id in reserved:
                        mount_id = f"{identifier}-{kind}-{suffix}"
                        suffix += 1
                    additions[mount_id] = {"path": str(folder), "mode": "readwrite"}
                    selections[f"{kind}s"] = mount_id
                for kind in ("output", "input"):
                    make_directory(
                        parent / kind, created_folders if created_folders is not None else []
                    )
                    folder = parent / kind
                    if created_folders is not None and folder in created_folders:
                        identity = folder.stat(follow_symlinks=False)
                        # Windows file IDs exceed SQLite's signed integer range; hex stays text.
                        self.db.execute(
                            "INSERT INTO created_project_folders VALUES (?,?,?,?,?)",
                            (
                                selections[f"{kind}s"],
                                uid,
                                str(folder),
                                hex(identity.st_dev),
                                hex(identity.st_ino),
                            ),
                        )
                if (
                    default_files_folder
                    and created_folders is not None
                    and parent in created_folders
                ):
                    identity = parent.stat(follow_symlinks=False)
                    self.db.execute(
                        "INSERT INTO created_project_directories VALUES (?,?,?,?) "
                        "ON CONFLICT(path) DO UPDATE SET project=excluded.project,"
                        "device=excluded.device,inode=excluded.inode",
                        (str(parent), uid, hex(identity.st_dev), hex(identity.st_ino)),
                    )
                elif not default_files_folder:
                    remember_selected_directories([str(parent)])
                    self.db.execute(
                        "DELETE FROM created_project_directories WHERE path=?", (str(parent),)
                    )
            except (OSError, ValueError) as exc:
                raise LibraryError("invalid", f"cannot create project folders: {exc}") from exc
            values = cast("dict[str, object]", projects["values"])
            defaults: dict[str, object] = {
                "version": 1,
                "shared": list(mounts),
                "projects": {},
                "excluded": {},
                "outputs": {},
                "inputs": {},
            }
            membership = cast("dict[str, list[str]]", values.get("projects", {}))
            preference(
                self,
                "folders.grants.patch",
                {
                    "revision": grants["revision"],
                    "patch": {"mounts": additions},
                },
            )
            preference(
                self,
                "folders.projects.patch",
                {
                    "revision": projects["revision"],
                    "patch": {
                        **{key: value for key, value in defaults.items() if key not in values},
                        "projects": {identifier: [*membership.get(identifier, []), *additions]},
                        **{key: {identifier: mount_id} for key, mount_id in selections.items()},
                    },
                },
            )
        now = datetime.now(UTC).isoformat()
        return self.save_project(
            {
                "id": identifier,
                "uid": uid,
                "name": name,
                "created": now,
                "modified": now,
                "revision": 1,
                "packs": {"extra": [], "allInstalled": True},
                "environment": None,
                "accountProject": None,
                "deleted": False,
                **({"filesFolder": str(parent)} if parent is not None else {}),
            }
        )

    def engines(self, operation: str, arguments: dict[str, object]) -> dict[str, object]:
        if operation == "engines.seen":
            from ._workflows import text

            identity = {
                key: text(arguments.get(key), key)
                for key in ("environment", "snapshot", "engineVersion")
            }
            api = arguments.get("apiVersion")
            if type(api) is not int or api < 1:
                raise LibraryError("invalid", "apiVersion must be a positive integer")
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                previous = self.db.execute(
                    "SELECT document FROM engines WHERE environment=? AND snapshot=?",
                    (identity["environment"], identity["snapshot"]),
                ).fetchone()
                document = object_value(json.loads(previous[0]), "engine") if previous else {}
                document.update(identity)
                document.update(apiVersion=api, lastSeen=datetime.now(UTC).isoformat())
                self.db.execute(
                    "INSERT INTO engines VALUES (?,?,?) ON CONFLICT(environment,snapshot) "
                    "DO UPDATE SET document=excluded.document",
                    (identity["environment"], identity["snapshot"], json.dumps(document)),
                )
            return {"engine": document}
        cursor = arguments.get("cursor", ["", ""])
        limit = arguments.get("limit", 100)
        if (
            not isinstance(cursor, list)
            or len(cast("list[object]", cursor)) != 2
            or any(not isinstance(value, str) for value in cast("list[object]", cursor))
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise LibraryError("invalid", "invalid engine cursor or page size")
        rows = self.db.execute(
            "SELECT environment,snapshot,document FROM engines WHERE (environment,snapshot)>(?,?) "
            "ORDER BY environment,snapshot LIMIT ?",
            (*cast("list[str]", cursor), limit + 1),
        ).fetchall()
        return {
            "items": [json.loads(row[2]) for row in rows[:limit]],
            "cursor": list(rows[limit - 1][:2]) if len(rows) > limit else None,
        }

    def dispatch(
        self,
        operation: str,
        arguments: dict[str, object],
        *,
        progress: Callable[[], None] | None = None,
    ) -> dict[str, object]:
        if operation.startswith("sources.resolvers."):
            return self._resolvers.dispatch(operation, arguments)
        if operation.startswith("sources.provenance."):
            from ._provenance import provenance

            return provenance(self, operation, arguments)
        if operation.startswith("sources.receipts."):
            from ._receipts import receipts

            return receipts(self, operation, arguments)
        if operation.startswith(("permissions.", "delegations.")):
            from ._permissions import permissions

            return permissions(self, operation, arguments)
        if operation.startswith("folders.models."):
            from ._settings import model_preferences

            return model_preferences(operation, arguments)
        if operation.startswith("folders.removal."):
            from ._folder_removal import folder_operation

            with self._references.writing():
                return folder_operation(self, operation, arguments)
        if operation.startswith(("settings.", "folders.", "cleanup.policy.")):
            from ._settings import preferences

            return preferences(self, operation, arguments)
        if operation.startswith("references."):
            return self._references.dispatch(self.db, operation, arguments, progress=progress)
        if operation.startswith("results."):
            from ._results import results

            engine = self._references.engine_id
            if operation.endswith(".get"):
                return results(self, engine, operation, arguments)
            with self._references.writing():
                return results(self, engine, operation, arguments)
        if operation.startswith(("dependencies.", "derivations.")):
            from ._manifests import manifests

            if operation.endswith(".put"):
                with self._references.writing():
                    return manifests(self, operation, arguments)
            return manifests(self, operation, arguments)
        if operation.startswith("history."):
            from ._history import history

            if operation in ("history.append", "history.delete", "history.clear"):
                with self._references.writing():
                    return history(self, operation, arguments)
            return history(self, operation, arguments)
        if operation in ("grants.get", "grants.has", "grants.put", "grants.sources"):
            from .media import grants

            if operation != "grants.put":
                return grants(self, operation, arguments)
            with self._references.writing(), self.db:
                self.db.execute("BEGIN IMMEDIATE")
                return grants(self, operation, arguments)
        if operation == "assets.record":
            from .catalog import record_asset

            with self._references.writing():
                return record_asset(self, arguments)
        if operation == "assets.recorded":
            from .catalog import recorded_assets

            return recorded_assets(self, arguments)
        if operation == "assets.list":
            from ._browse import list_assets

            return list_assets(self, arguments)
        if operation == "assets.served":
            from ._browse import served_asset
            from ._manifests import asset_digest

            return served_asset(self, asset_digest(arguments.get("digest")))
        if operation == "projects.usage":
            from ._browse import project_usage

            return project_usage(self, project_id(arguments.get("id")))
        if operation == "projects.removal":
            from ._project_removal import project_removal

            if set(arguments) != {"id"}:
                raise LibraryError("invalid", "project removal requires an id")
            with self.db:
                self.db.execute("BEGIN")
                return project_removal(self, project_id(arguments["id"]))
        if operation == "records.list":
            from ._browse import list_records

            return list_records(self, arguments)
        if operation in ("records.create", "records.get", "records.patch", "records.delete"):
            from ._saved import saved

            if operation == "records.get":
                return saved(self, operation, arguments)
            with self._references.writing(), self.db:
                self.db.execute("BEGIN IMMEDIATE")
                return saved(self, operation, arguments)
        if operation == "compatibility.affected":
            from ._compatibility import affected

            return affected(self, arguments)
        if operation.startswith("workflows."):
            from ._workflows import workflow

            return workflow(self, operation, arguments)
        if operation == "projects.needs":
            from ._workflows import needs

            return needs(
                self,
                project_id(arguments.get("id")),
                include_workflows=arguments.get("includeWorkflows", False),
            )
        if operation in ("engines.seen", "engines.list"):
            return self.engines(operation, arguments)
        if operation == "projects.list":
            cursor = arguments.get("cursor", "")
            limit = arguments.get("limit", 100)
            if not isinstance(cursor, str) or type(limit) is not int or not 1 <= limit <= 1000:
                raise LibraryError("invalid", "invalid project cursor or page size")
            environment = arguments.get("environment")
            include_deleted = arguments.get("includeDeleted", False)
            if environment is not None and not isinstance(environment, str):
                raise LibraryError("invalid", "environment filter must be a string")
            if type(include_deleted) is not bool:
                raise LibraryError("invalid", "includeDeleted must be a boolean")
            rows = self.db.execute(
                "SELECT p.document,o.opened FROM projects p "
                "LEFT JOIN project_openings o ON o.id=p.id WHERE p.id>? "
                "AND (? OR json_extract(p.document,'$.deleted')=0) "
                "AND (? IS NULL OR json_extract(p.document,'$.environment.id')=?) "
                "ORDER BY p.id LIMIT ?",
                (cursor, include_deleted, environment, environment, limit + 1),
            ).fetchall()
            folder = self._output_folders()
            documents = [self._project_wire(row, folder) for row in rows]
            page = documents[:limit]
            return {"items": page, "cursor": page[-1]["id"] if len(documents) > limit else None}
        if operation == "projects.get":
            return {"project": self.get_project(project_id(arguments.get("id")))}
        if operation == "projects.register":
            from ._creation import create_project

            if arguments.get("startWith", {"kind": "empty"}) == {"kind": "empty"}:
                return create_project(self, arguments)
            with self._references.writing():
                return create_project(self, arguments)
        if operation == "projects.opened":
            identifier = project_id(arguments.get("id"))
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                document = self.get_project(identifier)
                if document is None or document["deleted"]:
                    raise LibraryError("missing", "project is unavailable")
                document["lastOpenedAt"] = datetime.now(UTC).isoformat()
                self.db.execute(
                    "INSERT INTO project_openings VALUES (?,?) "
                    "ON CONFLICT(id) DO UPDATE SET opened=excluded.opened",
                    (identifier, document["lastOpenedAt"]),
                )
            return {"project": document}
        if operation == "changes.head":
            return {
                "cursor": self.db.execute(
                    "SELECT COALESCE(MAX(sequence),0) FROM changes"
                ).fetchone()[0]
            }
        if operation == "changes":
            after = arguments.get("cursor", 0)
            limit = arguments.get("limit", 100)
            if (
                type(after) is not int
                or after < 0
                or type(limit) is not int
                or not 1 <= limit <= 1000
            ):
                raise LibraryError("invalid", "invalid change cursor or page size")
            rows = self.db.execute(
                "SELECT sequence,kind,id,revision FROM changes WHERE sequence>? "
                "ORDER BY sequence LIMIT ?",
                (after, limit),
            ).fetchall()
            return {
                "items": [
                    dict(zip(("cursor", "kind", "id", "revision"), row, strict=True))
                    for row in rows
                ],
                "cursor": rows[-1][0] if rows else after,
            }
        if operation not in (
            "projects.patch",
            "projects.delete",
        ):
            raise LibraryError("operation", f"unknown library operation: {operation}")
        identifier = project_id(arguments.get("id"))
        with (
            self._references.writing() if operation == "projects.delete" else nullcontext(),
            self.db,
        ):
            self.db.execute("BEGIN IMMEDIATE")
            document = self.get_project(identifier)
            if document is None:
                raise LibraryError("missing", "project does not exist")
            if "expectedUid" in arguments and arguments["expectedUid"] != document["uid"]:
                raise LibraryError("missing", "project identity changed")
            revision = arguments.get("revision")
            if type(revision) is not int or revision != document["revision"]:
                raise LibraryError("stale", "project changed; read it again before saving")
            if operation == "projects.delete":
                if identifier == "default":
                    raise LibraryError("invalid", "the default project cannot be deleted")
                from ._project_removal import delete_project

                return delete_project(self, document, arguments)
            else:
                patch = object_value(arguments.get("patch"), "project patch")
                if set(patch) - {"name", "packs", "environment", "accountProject"}:
                    raise LibraryError("invalid", "unknown or immutable project patch field")
                if "name" in patch and (
                    not isinstance(patch["name"], str) or not patch["name"].strip()
                ):
                    raise LibraryError("invalid", "project name must be nonempty")
                if "packs" in patch:
                    packs = object_value(patch["packs"], "packs patch")
                    extra = packs.get("extra")
                    if (
                        set(packs) - {"extra", "allInstalled"}
                        or not isinstance(extra, list)
                        or type(packs.get("allInstalled", False)) is not bool
                        or any(
                            not isinstance(pack, str) or not pack
                            for pack in cast("list[object]", extra)
                        )
                    ):
                        raise LibraryError(
                            "invalid",
                            "packs patch requires an extra list and optional allInstalled boolean",
                        )
                    previous_packs = object_value(document["packs"], "packs")
                    patch["packs"] = {
                        **previous_packs,
                        **packs,
                        "allInstalled": packs.get(
                            "allInstalled",
                            previous_packs.get("allInstalled", not previous_packs["extra"]),
                        ),
                    }
                for field, required in (
                    ("environment", {"id", "lastSnapshot", "lastRunAt"}),
                    ("accountProject", {"issuer", "id"}),
                ):
                    if field not in patch or patch[field] is None:
                        continue
                    nested = object_value(patch[field], field)
                    allowed = required | {"displayName"} if field == "accountProject" else required
                    if set(nested) - allowed:
                        raise LibraryError("invalid", f"invalid {field} patch")
                    previous = document.get(field)
                    base = object_value(previous, field) if previous else {}
                    if field == "accountProject" and any(
                        nested.get(key, base.get(key)) != base.get(key) for key in required
                    ):
                        base = {key: value for key, value in base.items() if key != "displayName"}
                    if field == "environment" and nested.get("id", base.get("id")) != base.get(
                        "id"
                    ):
                        base = {"lastSnapshot": None, "lastRunAt": None}
                    merged = {**base, **nested}
                    if not required <= merged.keys():
                        raise LibraryError("invalid", f"{field} requires {sorted(required)}")
                    if field == "environment":
                        identity = merged["id"]
                        run = (merged["lastSnapshot"], merged["lastRunAt"])
                        valid = (
                            isinstance(identity, str)
                            and bool(identity)
                            and (
                                run == (None, None)
                                or all(isinstance(value, str) and value for value in run)
                            )
                        )
                    else:
                        valid = all(isinstance(value, str) and value for value in nested.values())
                        name = merged.get("displayName")
                        valid = valid and (
                            name is None
                            or isinstance(name, str)
                            and bool(name.strip())
                            and len(name) <= 2048
                        )
                    if not valid:
                        raise LibraryError("invalid", f"invalid {field} patch")
                    patch[field] = merged
            document.update(patch)
            document["revision"] = revision + 1
            document["modified"] = datetime.now(UTC).isoformat()
            return {"project": self.save_project(document)}
