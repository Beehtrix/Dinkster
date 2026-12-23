"""Filesystem mounts API: the operator's directory-grant surface.

Umbrella-owned wiring like reload_api: the MountTable is
composed in dinkster-serve, dinkster-server stays mount-agnostic, and this
module is the seam.

- GET    /api/mounts                     every mount: id, mode, source,
                                         state, entryCount, folderSize, scanProgress,
                                         kinds (the entry kinds a ready mount holds),
                                         error/saveError; operator mounts include real path,
                                         semantic model mounts include kind instead
- GET    /api/mounts/{id}/list?path=     one level of a mount's virtual
                                         tree (file-picker navigation)
- GET    /api/mounts/{id}/entries?q=&path=&recursive=&cursor=&limit=
                                         query-first, cursor-paged catalog
                                         browse; the cursor binds every
                                         result-shaping filter (400 on
                                         mismatch)
- POST   /api/mounts                     {id, path, mode?, priority?} grant a
                                         directory at runtime
- PUT    /api/mounts/{id}/access         {mode, revision} change save access
- DELETE /api/mounts/{id}                revoke a config-sourced grant

The mutation half is policy-gated (--allow-mount-changes): the routes
are always registered but answer 403 {"error": "mount-changes-disabled"}
when the operator did not opt in - a machine-readable refusal in the
engine-not-ready mold, so a client can tell "disabled by policy" from
"no such endpoint". Runtime changes are DURABLE:
config-sourced mounts rewrite mounts.toml atomically, or use joint helper
records when explicitly configured, so a folder granted from the desktop
shell survives a restart. Derived mounts (a ComfyUI
install's own directories) are re-derived each boot: they never persist
and cannot be deleted here - re-point the config instead.

Every mutation and every finished scan publishes a non-droppable
mounts_changed ping. Unchanged catalogs and startup discoveries advance
progress without revoking access to already displayed files.

folderSize is {status: "available", bytes: N, folder: "opaque identity"} or
{status: "unavailable"}. It observes logical regular-file bytes in finished
grants without hashing, excluding hidden/ignored files, partial downloads,
indexes and child symlinks. Each file identity counts once per grant. Optional
hardlinks maps opaque file identities to byte sizes for multiply-linked files;
clients combining grants subtract repeated identities within each total.
Alias grants share a canonical-folder identity;
overlapping parent/child grants are separate observations, not additive disk
usage. Reads share a cooperative one-second budget, with at most 100,000
entries and 64 directory levels per grant; an OS call can outlast that budget.
Failed, incomplete, pending and restart-required observations have no byte
count. Empty is zero.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import stat
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from threading import RLock
from typing import cast

from aiohttp import web
from dinkster_assets import (
    AssetEntry,
    AssetError,
    AssetScanProgress,
    MountDef,
    MountsError,
    MountTable,
    dump_mounts,
    is_asset_kind,
    load_mounts,
    load_output_mount,
)
from dinkster_assets.catalog import FolderListing
from dinkster_assets.identity import require_digest
from dinkster_assets.integrity import verified_local_path
from dinkster_assets.kind import canonical_asset_kind, file_asset_kind
from dinkster_assets.model import AssetRef, model_ref_is_hidden
from dinkster_assets.mounts import folder_failure_code
from dinkster_assets.places import check_place_folder, count_place_files, place_mount_fits
from dinkster_assets.resolution import MountMaterialization, ResolutionStore
from dinkster_library import LibraryClient, LibraryError
from dinkster_library.media import grant_change_id
from dinkster_protocol import AssetFolderContext
from dinkster_schema import core_logger
from dinkster_server import STATE_KEY, decode_cursor, encode_cursor
from dinkster_server.auth import principal_for, resolve_scope
from dinkster_server.library import ASSET_GRANTS_KEY, LIBRARY_KEY, import_file, run_owned_thread
from dinkster_server.lookups import announce_asset_kinds
from dinkster_server.projects import PROJECTS_KEY, STARTUP_GRANTS_KEY, validate_project
from dinkster_server.routes.mounts import (
    MOUNT_CONTROLS_KEY,
    AccessBody,
    AddMountBody,
    EntriesQuery,
    FolderQuery,
    ForgetFolderBody,
    ImportFileBody,
    ImportFileQuery,
    LocationsBody,
    LocationsQuery,
    MountControls,
    MountParams,
    OutputBody,
    PlaceCountQuery,
    ProjectBody,
    ProjectParams,
    ProjectQuery,
    RemoveFolderQuery,
    ResolvePathBody,
    routes,
)
from dinkster_store.http_endpoints import EndpointError, install_routes
from dinkster_store.primitives import replace_file
from dinkster_values.asset_folders import use_asset_folders

from .model_settings import (
    MODEL_FOLDER_ALIASES,
    MODEL_FOLDERS,
    ModelSettings,
    ModelSettingsConflict,
)
from .model_settings_api import add_model_settings_routes
from .project_folders import ProjectFolders
from .storelock import StoreLockTimeout, hold_lock

__all__ = ["MountService", "add_mount_routes"]

MOUNTS_KEY: web.AppKey[MountService] = web.AppKey("dinkster_mounts")

_log = core_logger("mounts")

_SCAN_PROGRESS_INTERVAL = 1.0


class MountSettingsConflict(MountsError):
    """A different writer changed filesystem grants after this edit was opened."""


def _mount_revision(
    mounts: Sequence[MountDef], output: str | None, revision: int | None = None
) -> str:
    configuration = dump_mounts(mounts, output_mount=output)
    return hashlib.sha256(f"{revision}:{configuration}".encode()).hexdigest()


def _folder_error(
    error: MountsError, *, invalid_status: int = 400, invalid_code: str = "invalid-mount-settings"
) -> EndpointError:
    cause = error.__cause__
    if isinstance(cause, LibraryError):
        if cause.code == "stale":
            return EndpointError(409, "stale-mount-revision", str(error))
        return EndpointError(503, "mount-settings-unavailable", str(error))
    folder_code = folder_failure_code(error)
    return EndpointError(
        invalid_status,
        invalid_code,
        str(error),
        **({"folderErrorCode": folder_code} if folder_code is not None else {}),
    )


class MountService:
    """The mount coordinator: one table, one persistence file, one scan
    lane. Scans run one at a time on a thread (hashing a model library
    is hours of IO in the worst case; two scans at once would just fight
    over the disk) and each completion publishes mounts_changed."""

    def __init__(
        self,
        table: MountTable,
        config_path: Path | None = None,
        *,
        allow_changes: bool = False,
        restart_for_changes: bool = False,
        shared_models: bool = False,
        library: LibraryClient | None = None,
    ) -> None:
        self.library = library
        self._folder_revision: int | None = None
        self.shared_models = shared_models
        self._model_settings: ModelSettings | None = None
        self._live_model_settings = ModelSettings.load(self.library) if shared_models else None
        self._model_root_signatures: tuple[tuple[str, int, int, int] | None, ...] = ()
        self._live_folder_modes: dict[str, str] | None = (
            self._live_model_settings.folder_modes()
            if self._live_model_settings is not None
            else None
        )
        self._settings_folder_modes: dict[str, str] | None = self._live_folder_modes
        self._cached_file_selections_key: object = None
        self._mounts_list_cache: dict[tuple[str, bool], tuple[tuple[object, ...], bytes]] = {}
        self._model_lock = RLock()
        self.table = table
        self.allow_changes = allow_changes
        self.restart_for_changes = restart_for_changes
        self.settings_table = table
        self._config_path = config_path
        self._scan_lock = asyncio.Lock()
        self._folder_size_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()
        self._queued_scans: set[str] = set()
        self._scan_retries: set[str] = set()
        self._startup_pending: set[str] = set()
        self._resolution_store: ResolutionStore | None = None
        self._resolution_scopes: tuple[str, ...] = ()
        self.projects = ProjectFolders(
            library
            if library is not None
            else (
                config_path.with_name("project-folders.json") if config_path is not None else None
            ),
            shared_grants=library is not None,
        )
        if library is not None:
            configuration = self.projects.grants
            selected = configuration.output_mount
            if selected is None and table.source(table.output_mount or "") != "config":
                selected = table.output_mount
            table.apply_configuration(configuration.mounts, output_mount=selected)
        if restart_for_changes:
            self.settings_table = self.copy_settings(refresh=False)
        self.projects.initialize(self.mount_ids())
        self.refresh_grants()

    def refresh_grants(self) -> None:
        if self.library is None:
            return
        configuration = self.projects.grants
        if configuration.revision == self._folder_revision:
            return
        selected = configuration.output_mount
        if (
            selected is None
            and self.settings_table.source(self.settings_table.output_mount or "") != "config"
        ):
            selected = self.settings_table.output_mount
        if {mount.id: mount for mount in self.settings_table.config_defs()} == {
            mount.id: mount for mount in configuration.mounts
        } and selected == self.settings_table.output_mount:
            self._folder_revision = configuration.revision
            return
        candidate = self.copy_settings(refresh=False)
        candidate.apply_configuration(configuration.mounts, output_mount=selected)
        if self.restart_for_changes:
            self.settings_table = candidate
        else:
            self.table.apply_configuration(configuration.mounts, output_mount=selected)
            self.settings_table = self.table
            self.refresh_resolution_store()
        self._folder_revision = configuration.revision

    def copy_settings(self, *, refresh: bool = True) -> MountTable:
        if refresh:
            self.refresh_grants()
        table = MountTable(
            output_mount=self.settings_table.output_mount, private_root=self.table.private_root
        )
        for row in self.settings_table.descriptors():
            mount_id = str(row["id"])
            mount = self.settings_table.get(mount_id)
            assert mount is not None
            table.add(mount, source=str(row["source"]), kind=self.settings_table.kind(mount_id))
        return table

    def mount_ids(self, *, settings: bool = False) -> tuple[str, ...]:
        table = self.settings_table if settings else self.table
        rows = sorted(
            table.descriptors(), key=lambda row: (cast(int, row["priority"]), str(row["id"]))
        )
        return tuple(str(row["id"]) for row in rows)

    def settings_descriptors(self) -> list[dict[str, object]]:
        live = {str(row["id"]): row for row in self.table.descriptors()}
        rows = self.settings_table.descriptors()
        for row in rows:
            mount_id = str(row["id"])
            if self.table.get(mount_id) == self.settings_table.get(mount_id):
                row.update(live[mount_id])
            else:
                row["state"] = "restart-required"
            if mount_id in self.projects.names:
                row["name"] = self.projects.names[mount_id]
        return rows

    def pending_changes(self) -> dict[str, object]:
        removed = sorted(set(self.mount_ids()) - set(self.mount_ids(settings=True)))
        changed = self.restart_for_changes and (
            any(
                self.table.get(mount_id) != self.settings_table.get(mount_id)
                for mount_id in set(self.mount_ids()) | set(self.mount_ids(settings=True))
            )
            or self.table.output_mount != self.settings_table.output_mount
            or self.model_modes() != self.model_modes(settings=True)
            or self.model_settings() != self.model_settings(settings=True)
        )
        return {"restartRequired": changed, "pendingRemovals": removed}

    @staticmethod
    def _root_signatures(settings: ModelSettings) -> tuple[tuple[str, int, int, int] | None, ...]:
        signatures: list[tuple[str, int, int, int] | None] = []
        for location in settings.locations:
            try:
                st = location.path.stat()
                signatures.append((str(location.path), st.st_dev, st.st_ino, st.st_mtime_ns))
            except OSError:
                signatures.append(None)
        return tuple(signatures)

    @staticmethod
    def _file_selections_key(settings: ModelSettings) -> object:
        return ("shared", settings.revision)

    def invalidate_mounts_cache(self) -> None:
        self._mounts_list_cache.clear()

    def output_root(self, project: str, mount: str) -> Path | None:
        self.refresh_grants()
        if mount not in self.project_context(project).mounts:
            return None
        grant = self.settings_table.get(mount)
        if (
            grant is None
            or grant != self.table.get(mount)
            or grant.mode != "readwrite"
            or self.table.source(mount) != "config"
            or self.table.kind(mount).startswith("model/")
        ):
            return None
        return grant.path

    def has_active_scans(self) -> bool:
        return any(row["state"] in ("pending", "scanning") for row in self.table.descriptors())

    def refresh_models(self) -> tuple[str, ...]:
        self.refresh_grants()
        if not self.shared_models:
            return ()
        with self._model_lock:
            if (
                self._model_settings is not None
                and self._model_settings.is_current()
                and self._root_signatures(self._model_settings) == self._model_root_signatures
            ):
                return ()
            settings = ModelSettings.load(self.library)
            desired = {mount.id: mount for mount in settings.prepare()}
            signatures = self._root_signatures(settings)
            if settings == self._model_settings and desired == {
                str(row["id"]): self.settings_table.get(str(row["id"]))
                for row in self.settings_table.descriptors()
                if row["source"] == "shared-models"
            }:
                self._model_settings = settings
                self._model_root_signatures = signatures
                self._settings_folder_modes = settings.folder_modes()
                if not self.restart_for_changes:
                    self._live_model_settings = settings
                    self._live_folder_modes = self._settings_folder_modes
                self._cached_file_selections_key = None
                self.invalidate_mounts_cache()
                return ()
            live_settings = self._live_model_settings if self.restart_for_changes else settings
            assert live_settings is not None
            # Finish fallible directory reads before changing either grant table.
            declared = settings.mounts(include_absent=True)
            shared_defaults = tuple(mount.id for mount in live_settings.mounts(include_absent=True))
            groups = tuple(
                tuple(
                    mount.id for mount in replace(location, kind="").mounts(0, include_absent=True)
                )
                for location in live_settings.locations
            )
            candidate = self.copy_settings()
            for mount in declared:
                mount_id = mount.id
                if (
                    candidate.get(mount_id) is not None
                    and candidate.source(mount_id) != "shared-models"
                ):
                    raise MountsError("model location conflicts with an existing filesystem grant")
            for row in candidate.descriptors():
                mount_id = str(row["id"])
                if row["source"] == "shared-models" and candidate.get(mount_id) != desired.get(
                    mount_id
                ):
                    candidate.remove(mount_id)
            for mount_id, mount in desired.items():
                if candidate.get(mount_id) is None:
                    candidate.add(mount, source="shared-models")
            if self.restart_for_changes:
                self.settings_table = candidate
                changed = ()
            else:
                for row in self.table.descriptors():
                    mount_id = str(row["id"])
                    if row["source"] == "shared-models" and self.table.get(mount_id) != desired.get(
                        mount_id
                    ):
                        self.table.remove(mount_id)
                added: list[str] = []
                for mount_id, mount in desired.items():
                    if self.table.get(mount_id) is None:
                        self.table.add(mount, source="shared-models")
                        added.append(mount_id)
                changed = tuple(added)
                self._live_model_settings = settings
                self.refresh_resolution_store()
            self.projects.initialize(
                self.mount_ids(),
                shared_defaults=shared_defaults,
                groups=tuple(
                    tuple(
                        mount_id
                        for mount_id in group
                        if self.table.get(mount_id) is None
                        or self.table.source(mount_id) == "shared-models"
                    )
                    for group in groups
                ),
            )
            self.refresh_grants()
            self._model_settings = settings
            self._model_root_signatures = signatures
            self._settings_folder_modes = settings.folder_modes()
            if not self.restart_for_changes:
                self._live_folder_modes = self._settings_folder_modes
            self._cached_file_selections_key = None
            self.invalidate_mounts_cache()
            return changed

    def model_settings(self, *, settings: bool = False) -> ModelSettings | None:
        return (
            (self._model_settings or self._live_model_settings)
            if settings
            else self._live_model_settings
        )

    def model_modes(self, *, settings: bool = False) -> dict[str, str]:
        document = self.model_settings(settings=settings)
        if document is None:
            return {}
        cached = self._settings_folder_modes if settings else self._live_folder_modes
        modes = cached if cached is not None else document.folder_modes()
        table = self.settings_table if settings else self.table
        return {
            mount_id: modes.get(mount_id, "disabled")
            for mount_id in self.mount_ids(settings=settings)
            if table.source(mount_id) == "shared-models"
        }

    def update_project(
        self,
        project: str,
        mounts: object,
        output: str | None,
        *,
        input_mount: str | None = None,
        group_choice: tuple[tuple[str, ...], bool] | None = None,
    ) -> None:
        with self._model_lock:
            self.refresh_models()
            if input_mount is not None:
                mount = self.settings_table.get(input_mount)
                if mount is None or mount.mode != "readwrite":
                    raise MountsError("inputMount must name a writable grant")
                mount.require_writable()
            if output is not None:
                mount = self.settings_table.get(output)
                if mount is None or mount.mode != "readwrite":
                    raise MountsError("outputMount must name a writable grant or be null")
                mount.require_writable()
            if (
                self.restart_for_changes
                and self.model_settings(settings=True) != self.model_settings()
            ):
                raise ModelSettingsConflict(
                    "restart before changing project folders with pending model settings"
                )
            settings = ModelSettings.load(self.library) if self.shared_models else None
            self.projects.update(
                project,
                mounts,
                available=self.mount_ids(settings=True),
                output=output,
                input_mount=input_mount,
                required=tuple(
                    mount_id
                    for mount_id, mode in self.model_modes(settings=True).items()
                    if mode == "always-on"
                ),
                groups=tuple(
                    tuple(mount.id for mount in location.mounts(0, include_absent=True))
                    for location in settings.locations
                )
                if settings is not None
                else (),
                group_choice=group_choice,
                grant_revision=self._folder_revision,
                preserve_output=self.library is not None,
            )

    def project_response(self, project: str, *, refresh: bool = True) -> dict[str, object]:
        if refresh:
            self.refresh_models()
            if self.library is None:
                self.projects.sync()
        order = self.projects.ordered(
            project,
            self.mount_ids(settings=True),
            modes=self.model_modes(settings=True),
            sync=False,
        )
        rows = {str(row["id"]): row for row in self.settings_descriptors()}
        selected = self.projects.output(project, self.settings_table.output_mount, sync=False)
        return {
            "project": project,
            "revision": self.mount_revision(),
            "mounts": [rows[mount_id] for mount_id in order],
            "outputMount": selected
            if selected in order and not rows[selected].get("saveError")
            else None,
            "inputMount": self.projects.input(project, None, sync=False),
            "activeOutputMount": self.project_context(project, refresh=False).output_mount,
            "mountChangesAllowed": self.allow_changes,
            **self.pending_changes(),
        }

    def mount_revision(self) -> str:
        return _mount_revision(
            self.settings_table.config_defs(),
            self.settings_table.output_mount
            if self.settings_table.source(self.settings_table.output_mount or "") == "config"
            else None,
            self._folder_revision,
        )

    def project_context(self, project: str, *, refresh: bool = True) -> AssetFolderContext:
        if refresh:
            self.refresh_models()
            if self.library is None:
                self.projects.sync()
        settings = self.model_settings()
        if settings is not None:
            selection_key = self._file_selections_key(settings)
            if selection_key != self._cached_file_selections_key:
                self.table.set_model_file_selections(settings.file_selections())
                self._cached_file_selections_key = selection_key
        order = self.projects.ordered(
            project, self.mount_ids(), modes=self.model_modes(), sync=False
        )
        output = self.projects.output(project, self.table.output_mount, sync=False)
        unavailable = {str(row["id"]) for row in self.table.descriptors() if row.get("saveError")}
        return AssetFolderContext(
            order,
            output if output in order and output not in unavailable else None,
            self.projects.hidden_models(project, sync=False),
        )

    def attach_resolution_store(self, store: ResolutionStore, scopes: tuple[str, ...]) -> None:
        if scopes != tuple(sorted(set(scopes))) or any(not scope.strip() for scope in scopes):
            raise AssetError("resolution scopes must be sorted, unique, and nonempty")
        self._resolution_store = store
        self._resolution_scopes = scopes
        self.refresh_resolution_store()

    def refresh_resolution_store(self) -> None:
        if self._resolution_store is None:
            return
        ready = self.table.ready_snapshot()
        rows = tuple(
            MountMaterialization(
                scope,
                mount.mount_id,
                mount.priority,
                mount.asset_kind,
                ref,
            )
            for scope in self._resolution_scopes
            for mount in ready
            for ref in mount.refs
        )
        self._resolution_store.replace_mount_snapshot(self._resolution_scopes, rows)

    def persist(
        self,
        table: MountTable | None = None,
        *,
        registration: tuple[str, str, bool] | None = None,
        expected_revision: str | None = None,
    ) -> None:
        """Durably replace settings before publishing changed live grants."""
        table = self.settings_table if table is None else table
        mounts = table.config_defs()
        configured_ids = {mount.id for mount in mounts}
        selected = table.output_mount
        if self.library is not None:
            assert self._folder_revision is not None
            self.projects.save_grants(
                mounts,
                output_mount=selected if selected in configured_ids else None,
                revision=self._folder_revision,
                registration=registration,
            )
            # Revisions are advanced by exactly one in the joint write response.
            self._folder_revision += 1
            return
        if self._config_path is None:
            return
        text = dump_mounts(
            mounts,
            output_mount=selected if selected in configured_ids else None,
        )
        tmp = self._config_path.with_name(self._config_path.name + f".tmp-{os.getpid()}")
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        with hold_lock(self._config_path.with_suffix(".lock"), timeout=5):
            if expected_revision is not None:
                current = _mount_revision(
                    load_mounts(self._config_path), load_output_mount(self._config_path)
                )
                if current != expected_revision:
                    raise MountSettingsConflict(
                        "mount settings changed on disk; restart before editing"
                    )
            try:
                with tmp.open("w", encoding="utf-8", newline="\n") as file:
                    file.write(text)
                    file.flush()
                    os.fsync(file.fileno())
                replace_file(tmp, self._config_path, durable=False)
            finally:
                tmp.unlink(missing_ok=True)

    def _scan_index(
        self,
        helper: LibraryClient,
        root: Path,
        output: Path,
        report: Callable[[AssetScanProgress], None] | None = None,
        *,
        relative: str | None = None,
    ) -> None:
        try:
            result = helper.call(
                "index.scan",
                root=str(root.absolute()),
                output=str(output.absolute()),
                relative=relative,
            )
            delay = 0.01
            while True:
                if report is not None:
                    report(
                        AssetScanProgress(
                            cast(int, result["filesDone"]),
                            cast(int, result["filesTotal"]),
                            cast(int, result["bytesDone"]),
                            cast(int, result["bytesTotal"]),
                            cast(float, result["elapsed"]),
                            result["state"] == "waiting",
                        )
                    )
                if result["state"] == "complete":
                    return
                if result["state"] == "failed":
                    raise AssetError(str(result["error"]))
                time.sleep(delay)
                delay = min(delay * 2, _SCAN_PROGRESS_INTERVAL)
                result = helper.call("index.progress", id=result["id"])
        except LibraryError as error:
            raise AssetError(str(error)) from error

    async def scan(
        self, app: web.Application, mount_id: str, *, pending_only: bool = False
    ) -> None:
        """Scan one mount off-loop and announce the change. A failed scan
        is recorded on the mount's row (state "failed" + error), never
        raised past here - one unreadable directory must not take down
        the scan lane."""
        async with self._scan_lock:
            if pending_only and mount_id not in self.table.pending():
                return
            loop = asyncio.get_running_loop()
            announced_progress = (0, False)
            mount = self.table.get(mount_id)
            store = app.get(ASSET_GRANTS_KEY)
            startup = pending_only and mount_id in self._startup_pending
            startup_grants = app.get(STARTUP_GRANTS_KEY) if startup else None
            granted: set[str] = set()

            def publish_progress(progress: AssetScanProgress) -> None:
                _log.info(
                    "mount %s scan: %d/%d files, %d/%d bytes, %.1fs elapsed",
                    mount_id,
                    progress.files_done,
                    progress.files_total,
                    progress.bytes_done,
                    progress.bytes_total,
                    progress.elapsed_seconds,
                )

                def announce() -> None:
                    nonlocal announced_progress
                    current = (progress.files_done, progress.waiting_for_run)
                    if current == announced_progress:
                        return
                    announced_progress = current
                    self.refresh_resolution_store()
                    self.publish(app, progress_only=True)

                try:
                    loop.call_soon_threadsafe(announce)
                except RuntimeError:
                    pass  # the hashing thread may outlive server shutdown

            def admit_progress(progress: AssetScanProgress) -> None:
                if (
                    progress.files_done
                    and store is not None
                    and mount is not None
                    and self.table.get(mount_id) is mount
                ):
                    for entry in self.table.entries(mount_id):
                        if entry.digest not in granted:
                            # The relay may see the commit before grant_asset returns.
                            change = grant_change_id("local", entry.digest, "asset/file")
                            tracked = startup_grants is not None and change in startup_grants
                            if startup_grants is not None and not tracked:
                                startup_grants.add(change)
                            created = store.grant_asset(
                                "local",
                                entry.digest,
                                entry.ref(resolver=self.table),
                                mount=(mount_id, str(mount.path.absolute())),
                            )
                            if startup_grants is not None and not tracked and not created:
                                startup_grants.discard(change)
                            granted.add(entry.digest)
                publish_progress(progress)

            helper = app.get(PROJECTS_KEY)

            def scan_index(
                root: Path, output: Path, report: Callable[[AssetScanProgress], None]
            ) -> None:
                assert helper is not None
                self._scan_index(helper.sync, root, output, report)

            def scan_catalog() -> tuple[int, bool]:
                # Compare before the first progress update replaces the live index.
                # A count alone misses replacements, renames and new missing records.
                entries = self.table.entries(mount_id)
                missing = () if startup else self.table.missing_entries(mount_id)
                count = self.table.scan(
                    mount_id,
                    on_progress=admit_progress,
                    progress_interval=_SCAN_PROGRESS_INTERVAL,
                    scan_index=scan_index if helper is not None else None,
                )
                current = self.table.entries(mount_id)
                if startup:
                    # A partial index can also grant reads before the final refresh.
                    if granted and not granted.issubset(e.digest for e in current):
                        return count, True
                    # Restore excludes files changed offline. Only losing a live
                    # path/digest can revoke a read made since reconnect. The
                    # final observation covers new files and missing history.
                    if not entries or entries == current:
                        return count, False
                    live = {entry.virtual_path: entry.digest for entry in current}
                    return count, any(live.get(e.virtual_path) != e.digest for e in entries)
                return count, entries != current or missing != self.table.missing_entries(mount_id)

            scan_task: asyncio.Task[tuple[int, bool]] | None = None
            try:
                scan_task = asyncio.create_task(asyncio.to_thread(scan_catalog))
                while not scan_task.done():
                    done, _ = await asyncio.wait({scan_task}, timeout=_SCAN_PROGRESS_INTERVAL)
                    if not done:
                        progress = self.table.scan_progress(mount_id)
                        if progress is not None:
                            publish_progress(progress)
                count, invalidate = await scan_task
            except asyncio.CancelledError:
                if scan_task is not None:
                    scan_task.add_done_callback(
                        lambda task: None if task.cancelled() else task.exception()
                    )
                raise
            except MountsError:
                return  # removed while queued: nothing to narrate
            except Exception as exc:  # noqa: BLE001 - recorded on the row
                _log.warning("mount %s scan failed: %s", mount_id, exc)
                self.refresh_resolution_store()
                self.publish(app, mount_ids=(mount_id,), catalog_only=True)
                return
            _log.info(
                "mount %s: %d entr%s cataloged",
                mount_id,
                count,
                "y" if count == 1 else "ies",
            )
            self.refresh_resolution_store()
            if invalidate:
                self.publish(app, mount_ids=(mount_id,), catalog_only=True)
            else:
                self.publish(app, progress_only=True)

    def scan_soon(self, app: web.Application, mount_id: str, *, pending_only: bool = False) -> None:
        """Queue a scan behind whatever is already scanning (POST path)."""
        if mount_id in self._queued_scans:
            if not pending_only:
                self._scan_retries.add(mount_id)
            return
        self._queued_scans.add(mount_id)

        async def scan_current() -> None:
            try:
                await self.scan(app, mount_id, pending_only=pending_only)
                # Retry must observe changes made after an in-flight scan read the folder.
                # Settings changes can also replace its row with a pending generation.
                while mount_id in self._scan_retries or mount_id in self.table.pending():
                    retry = mount_id in self._scan_retries
                    self._scan_retries.discard(mount_id)
                    await self.scan(app, mount_id, pending_only=not retry)
            finally:
                self._queued_scans.discard(mount_id)
                self._scan_retries.discard(mount_id)

        task = asyncio.create_task(scan_current())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def scan_all(self, app: web.Application) -> None:
        async with self._scan_lock:
            await asyncio.to_thread(self.table.restore_indexes)
            self.refresh_resolution_store()
            pending = self.table.pending()
            # Lookups may have read the empty catalog before index restoration.
            restored = (str(row["id"]) for row in self.table.descriptors() if row.get("entryCount"))
            self.publish(app, mount_ids=restored, progress_only=True)
            # A mounts listing can queue the same pending scans ahead of this loop.
            self._startup_pending = set(pending)
        try:
            for mount_id in pending:
                await self.scan(app, mount_id, pending_only=True)
        finally:
            self._startup_pending.clear()
            if STARTUP_GRANTS_KEY in app:
                app[STARTUP_GRANTS_KEY].clear()
        if pending:
            self.publish(app, mount_ids=pending, progress_only=True)
            # Locations require ready mounts even for restored entries. Discover
            # them once without retiring positive availability or in-flight bytes.
            app[STATE_KEY].hub.publish(
                {"type": "library_changed", "kinds": ["observation"]},
                client_id=None,
                droppable=False,
            )

    async def close(self) -> None:
        """Cancel and await queued POST-path scans so shutdown never
        leaves orphaned tasks (the hashing thread itself runs to its next
        completion point; its result is simply discarded)."""
        for task in tuple(self._tasks):
            task.cancel()
        for task in tuple(self._tasks):
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        self._queued_scans.clear()
        self._scan_retries.clear()
        self._mounts_list_cache.clear()
        self.table.close()

    def publish(
        self,
        app: web.Application,
        *,
        mount_ids: Iterable[str] = (),
        kinds: Iterable[str] = (),
        progress_only: bool = False,
        catalog_only: bool = False,
    ) -> None:
        """Announce that GET /api/mounts changed - a ping, never a diff.

        ``mount_ids`` and ``kinds`` name the assets whose set the change
        committed, so the lookups that watch those kinds are asked again.
        Progress does not revoke authority or retire pending file reads."""
        self.invalidate_mounts_cache()
        event = {"type": "mounts_changed", **({"progressOnly": True} if progress_only else {})}
        if catalog_only:
            event["catalogOnly"] = True
        app[STATE_KEY].hub.publish(event, client_id=None, droppable=False)
        changed = set(kinds)
        for mount_id in mount_ids:
            changed.update(mount_asset_kinds(self.table.kind(mount_id)))
        if changed:
            announce_asset_kinds(app, changed)


async def handle_mounts_list(request: web.Request, query: ProjectQuery) -> web.Response:
    service = request.app[MOUNTS_KEY]
    project = query.project
    await validate_project(request, project)
    is_operator = _is_operator(request)
    library = request.app.get(LIBRARY_KEY)
    try:
        service.refresh_models()
        if service.library is None:
            service.projects.sync()
        import_mount = (
            library.import_mount_for(project)
            if library is not None and library.upload_writer is not None
            else None
        )
        active_scans = service.has_active_scans()
        model_rev = (
            service._model_settings.revision if service._model_settings is not None else None
        )
        settings_catalog_ver = (
            service.settings_table.catalog_version
            if service.settings_table is not service.table
            else service.table.catalog_version
        )
        cache_key = (
            import_mount,
            service.table.catalog_version,
            settings_catalog_ver,
            service.table.folder_size_version,
            service._folder_revision,
            service.projects.revision,
            tuple(sorted(service.projects.names.items())),
            model_rev,
            service.restart_for_changes,
            service.allow_changes,
        )
        cache_slot = (project, is_operator)
        if not active_scans:
            cached = service._mounts_list_cache.get(cache_slot)
            if cached is not None and cached[0] == cache_key:
                return web.Response(body=cached[1], content_type="application/json")
        async with service._folder_size_lock:
            catalog_before = service.table.catalog_version
            body = service.project_response(project, refresh=False)
            rows = cast(list[dict[str, object]], body["mounts"])
            grants = {
                str(row["id"]): service.table.get(str(row["id"]))
                for row in rows
                if row["state"] == "ready"
            }
            sizes = await run_owned_thread(lambda: service.table.folder_sizes(tuple(grants)))
        if service.table.catalog_version != catalog_before:
            await validate_project(request, project)
            body = service.project_response(project, refresh=False)
            rows = cast(list[dict[str, object]], body["mounts"])
        ready_ids = [str(row["id"]) for row in rows if row["state"] == "ready"]
        mount_kinds = service.table.mount_entry_kinds(ready_ids, _plain_entry_kind)
        if service.table.catalog_version != catalog_before:
            await validate_project(request, project)
            body = service.project_response(project, refresh=False)
            rows = cast(list[dict[str, object]], body["mounts"])
        if import_mount is not None:
            body["importMount"] = import_mount
        for row in rows:
            mount_id = str(row["id"])
            row["folderSize"] = (
                sizes.get(mount_id, {"status": "unavailable"})
                if row["state"] == "ready" and service.table.get(mount_id) == grants.get(mount_id)
                else {"status": "unavailable"}
            )
            if row["state"] == "ready":
                row["kinds"] = mount_kinds.get(mount_id, [])
        for mount_id in service.table.pending():
            source = service.table.source(mount_id)
            if source == "shared-models" or (service.library is not None and source == "config"):
                service.scan_soon(request.app, mount_id, pending_only=True)
    except MountsError as exc:
        raise _folder_error(exc) from exc
    if not is_operator:
        body["mountChangesAllowed"] = False
        for row in cast(list[dict[str, object]], body["mounts"]):
            row.pop("path", None)
            row.pop("errorCode", None)
            row.pop("saveErrorCode", None)
            if "error" in row:
                row["error"] = "mount unavailable"
            if "saveError" in row:
                row["saveError"] = "Cannot save here"
    payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
    if (
        not active_scans
        and not service.has_active_scans()
        and service.table.all_mounts_watched(ready_ids)
    ):
        final_key = (
            import_mount,
            service.table.catalog_version,
            service.settings_table.catalog_version
            if service.settings_table is not service.table
            else service.table.catalog_version,
            service.table.folder_size_version,
            service._folder_revision,
            service.projects.revision,
            tuple(sorted(service.projects.names.items())),
            service._model_settings.revision if service._model_settings is not None else None,
            service.restart_for_changes,
            service.allow_changes,
        )
        if len(service._mounts_list_cache) >= 32:
            service._mounts_list_cache.clear()
        service._mounts_list_cache[cache_slot] = (final_key, payload)
    return web.Response(body=payload, content_type="application/json")


async def _resolve_digest_locations(
    service: MountService,
    library: object,
    scope: str,
    project: str,
    digests: Sequence[str],
) -> dict[str, list[dict[str, object]]]:
    from dinkster_server.library import ServerLibrary

    server_library = cast(ServerLibrary | None, library)
    context = service.project_context(project)
    unique_digests = tuple(dict.fromkeys(digests))
    resolved: dict[str, list[dict[str, object]]] = {digest: [] for digest in unique_digests}
    if server_library is None or not unique_digests:
        return resolved

    def mount_candidates() -> dict[str, dict[str, MountDef]]:
        # Refresh writer entries once per project mount for the entire batch.
        candidates: dict[str, dict[str, MountDef]] = {}
        for mount_id in context.mounts:
            mount = service.table.get(mount_id)
            if mount is None or not service.table.ready(mount_id):
                continue
            try:
                for entry in service.table.entries(mount_id):
                    if entry.digest in resolved:
                        candidates.setdefault(entry.digest, {})[entry.virtual_path] = mount
            except (AssetError, MountsError, OSError):
                continue
        return candidates

    grouped_by_digest = {}
    for offset in range(0, len(unique_digests), 200):
        chunk = unique_digests[offset : offset + 200]
        groups = await asyncio.to_thread(
            server_library.store.query_assets,
            scope,
            project=project,
            digests=chunk,
            limit=len(chunk),
        )
        for group in groups:
            if group:
                grouped_by_digest[group[0].asset.digest] = group
    candidates = await asyncio.to_thread(mount_candidates)
    for digest in unique_digests:
        matched_group = grouped_by_digest.get(digest, ())
        locations = resolved[digest]
        if matched_group:
            asset = matched_group[-1].asset
            try:
                root = server_library.vault.root.resolve()
                path = server_library.vault.resolve(asset.digest)
                if path is not None and path.resolve().is_relative_to(root):
                    path = await asyncio.to_thread(
                        AssetRef(
                            asset.digest, asset.name, asset.size, resolver=server_library.vault
                        ).local_path
                    )
                    path = path.resolve()
                    if path.is_relative_to(root):
                        locations.append({"storage": "vault", "path": str(path)})
            except (AssetError, OSError):
                pass
        # Native drops and same-folder reuse grant bytes without recording an observation.
        mounts = candidates.get(digest, {})
        paths = dict.fromkeys(item.asset.virtual_path for item in matched_group)
        if mounts.keys() - paths.keys() and await asyncio.to_thread(
            server_library.store.has_asset_grant, scope, digest
        ):
            paths.update(dict.fromkeys(mounts))
        for virtual_path in paths:
            mount = mounts.get(virtual_path)
            parts = virtual_path.split("/", 2)
            if mount is None or len(parts) != 3 or parts[:2] != ["mounts", mount.id]:
                continue
            try:
                if service.table.get(mount.id) is not mount:
                    continue
                root = mount.path.resolve()
                path = (root / parts[2]).resolve()
                if not path.is_relative_to(root):
                    continue
                path = await asyncio.to_thread(verified_local_path, path, digest)
                if (
                    service.table.get(mount.id) is not mount
                    or not service.table.ready(mount.id)
                    or mount.id not in service.project_context(project).mounts
                    or not path.resolve().is_relative_to(root)
                ):
                    continue
            except (AssetError, MountsError, OSError):
                continue
            locations.append(
                {
                    "storage": "mount",
                    "mount": mount.id,
                    "virtualPath": virtual_path,
                    "path": str(path),
                }
            )
    return resolved


async def handle_mount_locations(request: web.Request, query: LocationsQuery) -> web.Response:
    service = request.app[MOUNTS_KEY]
    project = query.project
    await validate_project(request, project)
    body: dict[str, object] = {
        "importMount": None,
        "resolvePath": True,
        "importFile": False,
        "importProgress": False,
    }
    library = request.app.get(LIBRARY_KEY)
    if library is not None:
        body["vault"] = str(library.vault.root.resolve())
        if library.upload_writer is not None and library.project_folders_for is not None:
            body["importMount"] = library.import_mount_for(project)
            body["importFile"] = service.allow_changes
            body["importProgress"] = service.allow_changes
    if query.digest is not None:
        scope = resolve_scope(principal_for(request), "assets:read", query.scope)
        try:
            digest = require_digest(query.digest)
            resolved = await _resolve_digest_locations(service, library, scope, project, (digest,))
        except (AssetError, MountsError):
            raise EndpointError(
                400, "invalid-asset-location", "Invalid project or asset digest."
            ) from None
        body["locations"] = resolved.get(digest, [])
        return web.json_response(body, headers={"Cache-Control": "no-store"})
    async with service._folder_size_lock:
        grants = {
            str(row["id"]): service.table.get(str(row["id"]))
            for row in service.table.descriptors()
            if row["state"] == "ready"
        }
        sizes = await run_owned_thread(lambda: service.table.folder_sizes(tuple(grants)))
    await validate_project(request, project)
    service.refresh_grants()
    table = service.settings_table
    rows = service.settings_descriptors()
    active_rows = service.table.descriptors()
    for current_table, current_rows in ((table, rows), (service.table, active_rows)):
        for row in current_rows:
            mount_id = str(row["id"])
            mount = current_table.get(mount_id)
            if mount is not None:
                row["path"] = str(mount.path)
            row["folderSize"] = (
                sizes.get(mount_id, {"status": "unavailable"})
                if row["state"] == "ready" and mount == grants.get(mount_id)
                else {"status": "unavailable"}
            )
    body.update(mounts=rows, activeMounts=active_rows, **service.pending_changes())
    return web.json_response(body, headers={"Cache-Control": "no-store"})


async def handle_mount_locations_batch(request: web.Request, body: LocationsBody) -> web.Response:
    """Resolve file locations for a batch of digests without repeating the mount table."""
    service = request.app[MOUNTS_KEY]
    scope = resolve_scope(principal_for(request), "assets:read", body.scope)
    await validate_project(request, body.project)
    try:
        digests = tuple(dict.fromkeys(require_digest(item) for item in body.digests))
        resolved = await _resolve_digest_locations(
            service, request.app.get(LIBRARY_KEY), scope, body.project, digests
        )
    except (AssetError, MountsError):
        raise EndpointError(
            400, "invalid-asset-location", "Invalid project or asset digest."
        ) from None
    return web.json_response({"locationsByDigest": resolved}, headers={"Cache-Control": "no-store"})


async def handle_mount_import_file(
    request: web.Request, query: ImportFileQuery, body: ImportFileBody
) -> web.StreamResponse:
    service = request.app[MOUNTS_KEY]
    if not service.allow_changes:
        raise EndpointError(403, "mount-changes-disabled", "Mount changes are disabled.")
    if LIBRARY_KEY not in request.app:
        raise EndpointError(503, "file-import-unavailable", "Native file import is unavailable.")
    resolve_scope(principal_for(request), "assets:write", query.scope)
    try:
        if (
            "\0" in body.path
            or not Path(body.path).is_absolute()
            or re.fullmatch(r"[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+", body.media_type) is None
        ):
            raise EndpointError(
                400, "invalid-file-import", "Expected an absolute file path and media type."
            )
        descriptor = os.open(
            body.path,
            os.O_RDONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOFOLLOW", 0),
        )
        with os.fdopen(descriptor, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise EndpointError(
                    400, "invalid-file-import", "The import source must be a regular file."
                )
            return await import_file(request, source, body.media_type, query)
    except (ValueError, OSError):
        raise EndpointError(
            400, "file-import-failed", "The native file could not be imported."
        ) from None


async def handle_mount_resolve_path(request: web.Request, body: ResolvePathBody) -> web.Response:
    def respond(body: dict[str, object]) -> web.Response:
        return web.json_response(body, headers={"Cache-Control": "no-store"})

    try:
        if (
            not body.path
            or not body.project
            or not body.scope
            or "\0" in body.path
            or any(char.isspace() for char in body.scope)
        ):
            raise EndpointError(400, "invalid-path-request", "Invalid native path request.")
        project, native_path = body.project, body.path
        ProjectFolders.validate_project(project)
        path = Path(native_path)
        if not path.is_absolute() and not (
            PureWindowsPath(native_path).is_absolute() or PurePosixPath(native_path).is_absolute()
        ):
            raise EndpointError(400, "invalid-path-request", "Invalid native path request.")
    except (ValueError, MountsError):
        raise EndpointError(400, "invalid-path-request", "Invalid native path request.") from None
    resolve_scope(principal_for(request), "assets:read", body.scope)
    await validate_project(request, project)
    refused: dict[str, object] = {"status": "refused", "reason": "not-resolvable"}
    if not path.is_absolute():
        return respond(refused)
    service = request.app[MOUNTS_KEY]
    try:
        # Exact-file indexing and whole-mount scans must not replace each other's indexes.
        async with service._scan_lock:
            context = service.project_context(project)
            grants = {mount_id: service.table.get(mount_id) for mount_id in context.mounts}
            helper = request.app.get(PROJECTS_KEY)

            def index_file(root: Path, output: Path, relative: str) -> None:
                assert helper is not None
                service._scan_index(helper.sync, root, output, relative=relative)

            ref = await run_owned_thread(
                lambda: service.table.ref_path(
                    path, context.mounts, index_file=index_file if helper is not None else None
                )
            )
            if ref is None:
                return respond(refused)
            mount_id = ref.virtual_path.split("/", 2)[1]
            if mount_id not in service.project_context(project).mounts or service.table.get(
                mount_id
            ) is not grants.get(mount_id):
                return respond(refused)
            store = request.app.get(ASSET_GRANTS_KEY)
            if store is not None and body.scope == "local":
                mount = grants[mount_id]
                assert mount is not None
                await run_owned_thread(
                    lambda: store.grant_asset(
                        "local", ref.digest, ref, mount=(mount_id, str(mount.path.absolute()))
                    )
                )
            service.refresh_resolution_store()
            service.publish(request.app, mount_ids=(mount_id,))
            return respond({"status": "resolved", "asset": ref.to_wire()})
    except Exception:
        raise EndpointError(500, "mount-resolution-failed", "Mount resolution failed.") from None


async def handle_mount_folder(
    request: web.Request, params: MountParams, query: FolderQuery
) -> web.Response:
    service = request.app[MOUNTS_KEY]
    mount_id = params.mount_id
    project = query.project
    await validate_project(request, project)
    try:
        context = service.project_context(project)
    except MountsError as exc:
        raise _folder_error(exc) from exc
    if service.table.get(mount_id) is None:
        raise EndpointError(404, "unknown-mount", f"Unknown mount: {mount_id}.")
    if mount_id not in context.mounts:
        raise EndpointError(
            403, "folder-not-enabled", "The folder is not enabled for this project."
        )
    path = query.path
    try:
        listing = service.table.list_folder(mount_id, path)
    except (AssetError, MountsError) as exc:
        raise EndpointError(400, "invalid-mount-path", str(exc)) from exc
    with use_asset_folders(context):
        kinds = service.table.entry_kinds(context.mounts, _plain_entry_kind)
        entries = [
            _entry_wire(entry, kinds.get(entry.virtual_path, ""))
            for entry in listing.entries
            if not model_ref_is_hidden(replace(entry.ref(), resolver=service.table))
        ]
    return web.json_response({"folders": list(listing.folders), "entries": entries})


async def handle_place_count(
    request: web.Request, params: MountParams, query: PlaceCountQuery
) -> web.Response:
    """Count a place's files from the mount's catalog, the files a node lists from disk.

    The catalog is held in memory, so the count never walks the folder; it
    stops at ``atMost``. The count is null, unknown, while the catalog is
    incomplete or the mount does not hold files of the accepted kind; the
    node's own run-time refusal covers those."""
    service = request.app[MOUNTS_KEY]
    mount_id = params.mount_id
    await validate_project(request, query.project)
    try:
        context = service.project_context(query.project)
    except MountsError as exc:
        raise _folder_error(exc) from exc
    if service.table.get(mount_id) is None:
        raise EndpointError(404, "unknown-mount", f"Unknown mount: {mount_id}.")
    if mount_id not in context.mounts:
        raise EndpointError(
            403, "folder-not-enabled", "The folder is not enabled for this project."
        )
    try:
        check_place_folder(query.path)
    except AssetError as exc:
        raise EndpointError(400, "invalid-mount-path", str(exc)) from exc
    scope = f"mounts/{mount_id}/" + (f"{query.path}/" if query.path else "")

    def count() -> int | None:
        if not service.table.ready(mount_id) or not place_mount_fits(
            service.table.kind(mount_id), query.accept
        ):
            return None
        return count_place_files(
            (
                entry.virtual_path[len(scope) :]
                for entry in service.table.entries(mount_id)
                if entry.virtual_path.startswith(scope)
            ),
            accept=query.accept,
            recursive=query.recursive,
            at_most=query.at_most,
        )

    return web.json_response({"count": await run_owned_thread(count)})


MEDIA_KINDS = ("media/audio", "media/image", "media/video")
TEXT_KIND = "document/text"
LATENT_KIND = "data/latent"
MODEL3D_KIND = "media/model3d"
OTHER_MODEL_KIND = "model/other"
# The 3D formats ComfyUI's Load3D reads, whose media type is often unknown.
_MODEL3D_SUFFIXES = frozenset({".glb", ".gltf", ".obj", ".fbx", ".stl", ".ply", ".spz", ".splat"})
# ComfyUI's model file suffixes, plus GGUF and ONNX weights.
_MODEL_SUFFIXES = frozenset(
    {".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft", ".gguf", ".onnx"}
)
_MODEL_FOLDER_KINDS: dict[str, str] = {}
for _kind, _folder in MODEL_FOLDERS.items():
    _MODEL_FOLDER_KINDS.setdefault(_folder, canonical_asset_kind(_kind))
_MODEL_FOLDER_KINDS.update(
    {folder: canonical_asset_kind(kind) for folder, kind in MODEL_FOLDER_ALIASES.items()}
)
# Every kind an entry of a mount without its own kind can have.
GENERIC_MOUNT_KINDS = tuple(
    sorted(
        {
            *MEDIA_KINDS,
            TEXT_KIND,
            LATENT_KIND,
            MODEL3D_KIND,
            OTHER_MODEL_KIND,
            *_MODEL_FOLDER_KINDS.values(),
        }
    )
)


def mount_asset_kinds(mount_kind: str) -> tuple[str, ...]:
    """The kinds a mount's entries can have: its own, or every generic kind when it has none."""
    return (mount_kind,) if mount_kind else GENERIC_MOUNT_KINDS


def _plain_entry_kind(entry: AssetEntry) -> str:
    """The kind of a file on a mount without a kind, read from its media type, suffix and folders.

    A model file takes its type from the first ComfyUI model folder name on
    its path, such as ``checkpoints``."""
    major, _, minor = entry.media_type.partition("/")
    if major in {"audio", "image", "video"}:
        return f"media/{major}"
    suffix = PurePosixPath(entry.name).suffix.lower()
    if major == "model" or suffix in _MODEL3D_SUFFIXES:
        return MODEL3D_KIND
    if minor == "x-comfy-latent" or suffix == ".latent":
        return LATENT_KIND
    if major == "text" or entry.media_type == "application/json":
        return TEXT_KIND
    if suffix in _MODEL_SUFFIXES:
        folders = entry.virtual_path.split("/")[2:-1]
        return next(
            (_MODEL_FOLDER_KINDS[name] for name in folders if name in _MODEL_FOLDER_KINDS),
            OTHER_MODEL_KIND,
        )
    return ""


def _entry_wire(entry: AssetEntry, mount_kind: str = "") -> dict[str, object]:
    """The browse row a client turns into an AssetRef literal: the same
    fields the upload path returns, plus the virtual path for display."""
    wire: dict[str, object] = {
        "virtualPath": entry.virtual_path,
        "name": entry.name,
        "digest": entry.digest,
        "size": entry.size,
        "mediaType": entry.media_type,
        "modifiedAt": entry.modified_at,
    }
    kind = file_asset_kind(entry.name, entry.media_type, mount_kind)
    if kind:
        wire["kind"] = kind
    return wire


async def handle_mount_entries(
    request: web.Request, filters: EntriesQuery, mount_id: str | None
) -> web.Response:
    """Browse enabled mount catalogs by path, name or newest modification time.

    Cursors bind scope and ordering, with the virtual path breaking ties.
    ``path`` and ``recursive`` optionally scope a single mount's traversal.
    Repeated ``mount`` values restrict the all-mount route to enabled mounts.
    A single mount's first page names each immediate folder with its
    descendant file count, using the same kind and project visibility as the
    entries. Without ``folders=true`` only a shallow page does. With it and
    ``q``, a first page instead names the folders whose own name matches,
    relative to ``path`` (prefixed by the mount id on the all-mount route),
    at any depth when recursive.
    """
    service = request.app[MOUNTS_KEY]
    project = filters.project
    await validate_project(request, project)
    try:
        context = service.project_context(project)
    except MountsError as exc:
        raise _folder_error(exc) from exc
    if mount_id is not None and service.table.get(mount_id) is None:
        raise EndpointError(404, "unknown-mount", f"Unknown mount: {mount_id}.")
    if mount_id is not None and mount_id not in context.mounts:
        raise EndpointError(
            403, "folder-not-enabled", "The folder is not enabled for this project."
        )
    mount_ids = (mount_id,) if mount_id is not None else context.mounts
    requested_mounts = filters.mount
    if requested_mounts:
        if mount_id is not None:
            raise EndpointError(
                400, "invalid-mount-selection", "Mount selection requires the all-mount route."
            )
        for item in requested_mounts:
            if not item:
                raise EndpointError(400, "invalid-mount-selection", "Mount must not be empty.")
            if service.table.get(item) is None:
                raise EndpointError(404, "unknown-mount", f"Unknown mount: {item}.")
            if item not in context.mounts:
                raise EndpointError(
                    403, "folder-not-enabled", "The folder is not enabled for this project."
                )
        mount_ids = tuple(item for item in context.mounts if item in requested_mounts)
    query = filters.q.strip()
    kind_raw = filters.kind.strip()
    kind_prefix = ""
    if kind_raw.endswith("/*") and re.fullmatch(
        r"[a-z0-9][a-z0-9-]*(/[a-z0-9][a-z0-9-]*)*", kind_raw[:-2]
    ):
        kind = kind_raw
        kind_prefix = kind_raw[:-1]
    else:
        kind = canonical_asset_kind(kind_raw)
        if kind and not is_asset_kind(kind):
            raise EndpointError(400, "invalid-asset-kind", "Kind must be a namespaced asset kind.")
    sort = filters.sort
    path = filters.path
    if mount_id is None and path:
        raise EndpointError(400, "invalid-mount-selection", "Path requires a single mount.")
    recursive = filters.recursive
    limit = filters.limit
    first_page = filters.cursor is None
    shallow = mount_id is not None and not recursive
    needle = query.lower()
    matched_folders = filters.folders and bool(needle)
    include_folders = first_page and (
        shallow or (filters.folders and (mount_id is not None or matched_folders))
    )
    need_listings = (
        bool(path)
        or not recursive
        or (include_folders and mount_id is not None and not matched_folders)
    )
    listings: dict[str, FolderListing] = {}
    if need_listings:
        try:
            # This is also the /list route's validation and normalization seam.
            # Keep it before all paging state, even for recursive traversal.
            listings = {item: service.table.list_folder(item, path) for item in mount_ids}
        except (AssetError, MountsError) as exc:
            raise EndpointError(400, "invalid-mount-path", str(exc)) from exc
    bound = {
        "mount": mount_id or "",
        "mounts": hashlib.sha256(json.dumps(mount_ids).encode("utf-8")).hexdigest(),
        "enabledMounts": hashlib.sha256(json.dumps(context.mounts).encode("utf-8")).hexdigest(),
        "project": project,
        "q": query.lower(),
        "kind": kind,
        "accept": hashlib.sha256(json.dumps(filters.accept).encode()).hexdigest(),
        "excludeModels": str(filters.exclude_models).lower(),
        "path": path,
        "recursive": str(recursive).lower(),
        "sort": sort,
        "hiddenModels": hashlib.sha256(
            json.dumps(context.hidden_models).encode("utf-8")
        ).hexdigest(),
    }
    cursor = filters.cursor
    after = decode_cursor(cursor, bound) if cursor else None

    def order_key(entry: AssetEntry) -> tuple[float, str]:
        if sort == "newest":
            return (-entry.modified_at, entry.virtual_path)
        if sort == "name":
            return (0.0, f"{entry.name.lower()}\0{entry.virtual_path}")
        return (0.0, entry.virtual_path)

    rows: list[tuple[AssetEntry, str]] = []
    # A shallow first page of one mount always names its immediate folders.
    # With folders=true any first page does: without a search, a single
    # mount's immediate folders; with one, the folders whose own name
    # matches, at any depth the entries reach, across every listed mount.
    folder_counts: dict[str, int] = (
        {name: 0 for name in listings[mount_id].folders}
        if include_folders and mount_id is not None and not matched_folders
        else {}
    )
    has_hidden = bool(context.hidden_models)
    exact = set(filters.accept)
    families = tuple(mime[:-1] for mime in exact if mime.endswith("/*"))
    with use_asset_folders(context):
        kinds = service.table.entry_kinds(context.mounts, _plain_entry_kind)
        mount_kinds = (
            service.table.mount_entry_kinds(context.mounts, _plain_entry_kind) if kind else {}
        )
        for item in mount_ids:
            if kind:
                present = mount_kinds.get(item)
                if not present:
                    continue
                if kind_prefix:
                    if not any(candidate.startswith(kind_prefix) for candidate in present):
                        continue
                elif kind not in present:
                    continue
            scope = f"mounts/{item}/" + (f"{path}/" if path else "")
            entries = (
                service.table.entries(item)
                if recursive or include_folders
                else listings[item].entries
            )
            for entry in entries:
                entry_kind = kinds.get(entry.virtual_path, "")
                if (
                    not entry.virtual_path.startswith(scope)
                    or (needle and needle not in entry.virtual_path.lower())
                    or (
                        exact
                        and entry.media_type not in exact
                        and not entry.media_type.startswith(families)
                    )
                    or (filters.exclude_models and entry_kind.startswith("model/"))
                    or (
                        kind
                        and (
                            not entry_kind.startswith(kind_prefix)
                            if kind_prefix
                            else entry_kind != kind
                        )
                    )
                    or (
                        has_hidden
                        and model_ref_is_hidden(replace(entry.ref(), resolver=service.table))
                    )
                ):
                    continue
                folders = entry.virtual_path[len(scope) :].split("/")[:-1]
                if include_folders:
                    if not matched_folders:
                        if folders:
                            folder_counts[folders[0]] = folder_counts.get(folders[0], 0) + 1
                    else:
                        prefix = "" if mount_id is not None else f"{item}/"
                        for depth, name in enumerate(folders[: None if recursive else 1]):
                            if needle in name.lower():
                                matched = prefix + "/".join(folders[: depth + 1])
                                folder_counts[matched] = folder_counts.get(matched, 0) + 1
                if not recursive and folders:
                    continue
                rows.append((entry, entry_kind))
    total = len(rows)
    rows.sort(key=lambda row: order_key(row[0]))
    if after is not None:
        rows = [row for row in rows if order_key(row[0]) > after]
    page, remainder = rows[:limit], rows[limit:]
    body: dict[str, object] = {
        "entries": [_entry_wire(entry, mount_kind) for entry, mount_kind in page],
        "total": total,
    }
    if include_folders:
        body["folders"] = (
            sorted(folder_counts) if matched_folders else list(listings[mount_id or ""].folders)
        )
        body["folderCounts"] = folder_counts
    if remainder:
        body["cursor"] = encode_cursor(bound, order_key(page[-1][0]))
    return web.json_response(body)


async def handle_mount_add(request: web.Request, body: AddMountBody) -> web.Response:
    service = request.app[MOUNTS_KEY]
    if not service.allow_changes:
        raise EndpointError(403, "mount-changes-disabled", "Mount changes are disabled.")
    mount_id, path, mode, priority, kind = (
        body.id,
        body.path,
        body.mode,
        body.priority,
        body.kind,
    )
    if not path:
        raise EndpointError(
            400, "invalid-mount-definition", "Mount id and path must be non-empty strings."
        )
    project = body.project
    shared = body.shared
    await validate_project(request, project)
    try:
        service.projects.validate_project(project)
        mount = MountDef(
            id=mount_id,
            path=Path(path),
            mode=mode,
            priority=priority,
            kind=kind,
        )
    except MountsError as exc:
        raise EndpointError(400, "invalid-mount-definition", str(exc)) from exc
    # Add-time directory validation is a POST-only courtesy: the grant
    # gesture deserves immediate feedback, while a config mount whose
    # drive is unplugged degrades to a failed row instead.
    try:
        if not stat.S_ISDIR(mount.path.stat().st_mode):
            raise NotADirectoryError(f"Not a directory: {mount.path}.")
    except OSError as exc:
        raise EndpointError(
            400,
            "mount-directory-missing",
            str(exc),
            **({"folderErrorCode": code} if (code := folder_failure_code(exc)) else {}),
        ) from exc
    try:
        if mount.mode == "readwrite":
            mount.require_writable()
    except MountsError as exc:
        raise _folder_error(exc, invalid_code="mount-not-writable") from exc
    try:
        candidate = service.copy_settings()
        if service.restart_for_changes and service.table.get(mount.id) is not None:
            raise EndpointError(
                409, "mount-id-active-until-restart", "The mount id remains active until restart."
            )
        if candidate.get(mount.id) is not None:
            raise EndpointError(409, "mount-id-in-use", "The mount id is already configured.")
        candidate.add(mount, source="config")
    except MountsError as exc:
        raise _folder_error(
            exc, invalid_status=409, invalid_code="mount-definition-conflict"
        ) from exc
    try:
        if service.library is None:
            service.persist(candidate)
            service.projects.register(mount.id, project=project, shared=shared)
        else:
            service.persist(candidate, registration=(mount.id, project, shared))
    except MountsError as exc:
        raise _folder_error(exc) from exc
    except OSError:
        service.persist()
        raise
    if service.restart_for_changes:
        service.settings_table = candidate
    else:
        service.table.add(mount, source="config")
    service.publish(request.app)
    # Fixed sandbox grants cannot be rebound; only live additions are scanned.
    if not service.restart_for_changes:
        service.scan_soon(request.app, mount.id)
    descriptor = next(row for row in service.settings_descriptors() if row["id"] == mount.id)
    descriptor.update(service.pending_changes())
    return web.json_response(descriptor, status=201)


async def handle_mount_access(
    request: web.Request, params: MountParams, query: ProjectQuery, body: AccessBody
) -> web.Response:
    service = request.app[MOUNTS_KEY]
    if not service.allow_changes:
        raise EndpointError(403, "mount-changes-disabled", "Mount changes are disabled.")
    project = query.project
    await validate_project(request, project)
    mount_id = params.mount_id
    try:
        service.refresh_grants()
        if service.mount_revision() != body.revision:
            raise EndpointError(
                409, "stale-mount-revision", "Mount settings changed; refresh before saving."
            )
        current = service.settings_table.get(mount_id)
        if current is None:
            raise EndpointError(404, "unknown-mount", f"Unknown mount: {mount_id}.")
        if service.settings_table.source(mount_id) != "config":
            raise EndpointError(
                409,
                "mount-configuration-required",
                "Only configured mounts can change save access.",
            )
        if body.mode == "read" and (
            mount_id == service.settings_table.output_mount
            or service.projects.output_projects(mount_id)
        ):
            raise EndpointError(
                409,
                "replacement-output-required",
                "Select replacement output folders before stopping saving.",
            )
        if current.mode == body.mode:
            return web.json_response(service.project_response(project))
        candidate = service.copy_settings(refresh=False)
        mounts = tuple(
            replace(mount, mode=body.mode) if mount.id == mount_id else mount
            for mount in candidate.config_defs()
        )
        if body.mode == "readwrite":
            current.require_writable()
        candidate.apply_configuration(mounts, output_mount=candidate.output_mount)
        service.persist(candidate, expected_revision=body.revision)
        if service.restart_for_changes:
            service.settings_table = candidate
        else:
            service.table.apply_configuration(mounts, output_mount=candidate.output_mount)
            service.scan_soon(request.app, mount_id)
        service.refresh_resolution_store()
        service.publish(request.app, mount_ids=(mount_id,))
        return web.json_response(service.project_response(project))
    except MountSettingsConflict as exc:
        raise EndpointError(409, "mount-settings-restart-required", str(exc)) from exc
    except StoreLockTimeout as exc:
        raise EndpointError(409, "mount-settings-busy", str(exc)) from exc
    except MountsError as exc:
        raise _folder_error(exc) from exc


async def handle_mount_remove(request: web.Request, params: MountParams) -> web.Response:
    service = request.app[MOUNTS_KEY]
    if not service.allow_changes:
        raise EndpointError(403, "mount-changes-disabled", "Mount changes are disabled.")
    mount_id = params.mount_id
    try:
        service.refresh_grants()
    except MountsError as exc:
        raise _folder_error(exc) from exc
    source = service.settings_table.source(mount_id)
    if source is None:
        raise EndpointError(404, "unknown-mount", f"Unknown mount: {mount_id}.")
    if source != "config":
        raise EndpointError(
            409,
            "mount-configuration-required",
            f"mount {mount_id!r} is derived from server configuration "
            f"(source {source!r}); re-point the configuration instead.",
        )
    removed_kinds = mount_asset_kinds(service.settings_table.kind(mount_id))
    try:
        affected = service.projects.output_projects(mount_id)
        if affected:
            raise EndpointError(
                409,
                "replacement-output-required",
                f"Select replacement output folders for projects: {', '.join(affected)}.",
            )
        candidate = service.copy_settings(refresh=False)
        if candidate.output_mount == mount_id:
            raise EndpointError(
                409,
                "replacement-output-required",
                "Select a replacement output folder before revoking its grant.",
            )
        candidate.remove(mount_id)
        service.persist(candidate)
    except MountsError as exc:
        raise _folder_error(
            exc, invalid_status=409, invalid_code="mount-definition-conflict"
        ) from exc
    if service.restart_for_changes:
        service.settings_table = candidate
    else:
        service.table.remove(mount_id)
    service.refresh_resolution_store()
    service.publish(request.app, kinds=() if service.restart_for_changes else removed_kinds)
    return web.json_response({"removed": mount_id, **service.pending_changes()})


async def handle_folder_removal(
    request: web.Request,
    mount_id: str | None,
    action: RemoveFolderQuery | ForgetFolderBody | None,
) -> web.Response:
    """Inspect or remove a known folder through the shared helper's safety checks."""
    service = request.app[MOUNTS_KEY]
    if not service.allow_changes:
        raise EndpointError(403, "mount-changes-disabled", "Mount changes are disabled.")
    if service.library is None:
        raise EndpointError(
            503, "folder-removal-unavailable", "Folder removal requires updated library tools."
        )
    deleting = isinstance(action, RemoveFolderQuery)
    forgetting = isinstance(action, ForgetFolderBody)
    try:
        service.refresh_grants()
        if (
            mount_id is not None
            and service.settings_table.source(mount_id) != "config"
            and not (not deleting and mount_id.startswith("model:"))
        ):
            raise EndpointError(
                409, "mount-configuration-required", "Only configured known folders can be deleted."
            )
        arguments: dict[str, object] = {} if mount_id is None else {"id": mount_id}
        if not deleting and not forgetting:
            arguments["includeModels"] = True
        if action is not None:
            arguments["revision"] = action.revision
            if isinstance(action, RemoveFolderQuery) and action.confirmation is not None:
                arguments["confirmation"] = action.confirmation
            if isinstance(action, ForgetFolderBody) and action.location is not None:
                arguments["location"] = action.location
        result = await asyncio.to_thread(
            service.library.call,
            "folders.removal.forget"
            if forgetting
            else "folders.removal.delete"
            if deleting
            else "folders.removal.list",
            **arguments,
        )
        if (deleting or forgetting) and result["removed"]:
            service.refresh_grants()
            service.refresh_resolution_store()
            service.publish(request.app)
        return web.json_response(result, headers={"Cache-Control": "no-store"})
    except LibraryError as error:
        status, code = {
            "invalid": (400, "invalid-folder-removal"),
            "denied": (403, "folder-removal-denied"),
            "stale": (409, "stale-mount-revision"),
            "busy": (409, "folder-removal-busy"),
            "missing": (404, "unknown-mount"),
        }.get(error.code, (503, "folder-removal-unavailable"))
        raise EndpointError(status, code, str(error)) from error
    except MountsError as error:
        raise _folder_error(error) from error


async def handle_output_mount_update(request: web.Request, body: OutputBody) -> web.Response:
    service = request.app[MOUNTS_KEY]
    if not service.allow_changes:
        raise EndpointError(403, "mount-changes-disabled", "Mount changes are disabled.")
    mount_id = body.id
    try:
        candidate = service.copy_settings()
        mount = candidate.get(mount_id)
        if mount is None:
            raise EndpointError(400, "unknown-mount", f"Unknown mount: {mount_id}.")
        if mount.mode != "readwrite":
            raise EndpointError(400, "mount-not-writable", "The output mount must be writable.")
        if candidate.source(mount_id) != "config":
            raise EndpointError(
                400, "mount-configuration-required", "The output mount must be a configured grant."
            )
        mount.require_writable()
        candidate.select_output_mount(mount_id)
        service.persist(candidate)
    except MountsError as exc:
        raise _folder_error(exc) from exc
    if service.restart_for_changes:
        service.settings_table = candidate
    else:
        service.table.select_output_mount(mount_id)
    service.publish(request.app)
    return web.json_response({"outputMount": mount_id, **service.pending_changes()})


def _is_operator(request: web.Request) -> bool:
    return principal_for(request).is_operator


async def handle_project_update(
    request: web.Request, params: ProjectParams, body: ProjectBody
) -> web.Response:
    service = request.app[MOUNTS_KEY]
    if not service.allow_changes:
        raise EndpointError(403, "mount-changes-disabled", "Mount changes are disabled.")
    project = params.project
    await validate_project(request, project)
    output = body.output_mount
    try:
        service.refresh_grants()
        if output is not None:
            mount = service.settings_table.get(output)
            if mount is None or mount.mode != "readwrite":
                raise EndpointError(
                    400,
                    "invalid-output-mount",
                    "outputMount must name a writable grant or be null.",
                )
        if output is None and service.project_response(project)["outputMount"] is not None:
            raise EndpointError(
                409,
                "replacement-output-required",
                "Select a replacement output folder for the project.",
            )
        service.update_project(project, body.mounts, output, input_mount=body.input_mount)
    except ModelSettingsConflict as exc:
        raise EndpointError(409, "model-settings-restart-required", str(exc)) from exc
    except MountsError as exc:
        raise _folder_error(exc) from exc
    service.publish(request.app, mount_ids=service.mount_ids())
    return web.json_response(service.project_response(project))


async def handle_mount_retry(request: web.Request, params: MountParams) -> web.Response:
    service = request.app[MOUNTS_KEY]
    if not service.allow_changes:
        raise EndpointError(403, "mount-changes-disabled", "Mount changes are disabled.")
    mount_id = params.mount_id
    if service.table.get(mount_id) is None:
        raise EndpointError(404, "unknown-mount", f"Unknown mount: {mount_id}.")
    service.scan_soon(request.app, mount_id)
    return web.json_response({"queued": mount_id}, status=202)


def add_mount_routes(app: web.Application, service: MountService) -> None:
    from dinkster_server.routes import trash

    app[MOUNTS_KEY] = service
    add_model_settings_routes(app, service)
    if LIBRARY_KEY in app and app[LIBRARY_KEY].trash is not None:

        async def changed(mount: str | None) -> None:
            if mount is not None:
                await service.scan(app, mount)
            service.publish(app, mount_ids=(mount,) if mount else ())

        app[trash.CHANGED] = changed
        app.cleanup_ctx.append(trash.lifetime)
        install_routes(app, trash.routes)
    app[MOUNT_CONTROLS_KEY] = MountControls(
        list=handle_mounts_list,
        locations=handle_mount_locations,
        batch_locations=handle_mount_locations_batch,
        entries=handle_mount_entries,
        resolve_path=handle_mount_resolve_path,
        import_file=handle_mount_import_file,
        folder=handle_mount_folder,
        place_count=handle_place_count,
        output=handle_output_mount_update,
        project=handle_project_update,
        access=handle_mount_access,
        removal=handle_folder_removal,
        retry=handle_mount_retry,
        add=handle_mount_add,
        remove=handle_mount_remove,
    )
    install_routes(app, routes)
