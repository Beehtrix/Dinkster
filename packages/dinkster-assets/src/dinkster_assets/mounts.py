"""Filesystem mounts: N explicit directory grants, not one input dir.

A mount is the unit of filesystem authority (DESIGN 3.12 extension): a
real directory the operator granted, with an id, a mode, and nothing
implicit. ComfyUI's single input-directory / single output-directory
model is the failure this replaces - users work with files all over a
machine, and "the one blessed folder" forces copies. Real paths never
enter workflows: a mount's files are cataloged under the virtual
namespace ``mounts/<id>/<relative-path>`` and referenced by content
digest, so granting, revoking, or moving a mount never invalidates a
document.

Three pieces, one file:

- ``MountDef`` + ``parse_mounts``/``dump_mounts``: the ``mounts.toml``
  config contract, strict like the installs registry (typos fail loudly,
  never default). ``MountConfiguration`` uses the same validation for
  revision-checked helper records while preserving unknown stored fields.
- ``MountTable``: the LIVE, engine-owned table. Mounts are runtime state
  with config persistence underneath - the desktop "grant a folder while
  running" flow mutates the table first and the TOML is the durable
  record, so add/remove never needs a restart. Each mount wraps a
  scanning :class:`LocalAssetLibrary`; scans are blocking by design
  (callers thread them off) and publish a worker-facing SNAPSHOT file
  after every change.
- ``MountSnapshotResolver``: the worker side. Stdlib-only, env-pointed
  at the snapshot; re-checks the file per resolve and rebuilds its
  per-mount resolvers when it changed. This is what makes runtime mount
  changes visible to long-lived workers without a control-channel
  message or a worker restart (an idle torch process holds real VRAM;
  restarting workers to grant a folder would be absurd).
"""

from __future__ import annotations

import ctypes
import errno
import glob
import hashlib
import json
import logging
import os
import re
import stat
import struct
import sys
import tempfile
import threading
import time
import tomllib
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

from dinkster_library import LibraryClient, LibraryError
from dinkster_store.primitives import open_read, replace_file
from dinkster_values.asset_folders import current_asset_folders, use_asset_folders

from .catalog import AssetEntry, FolderListing, validate_virtual_path
from .identity import AssetError, require_digest
from .integrity import AssetVerificationRecord
from .kind import KIND_MODEL_EMBEDDING, canonical_asset_kind, file_asset_kind, require_asset_kind
from .library import (
    WRITES_SIDECAR_NAME,
    AssetScanProgress,
    IndexedAssetResolver,
    LocalAssetLibrary,
)
from .model import (
    AssetRef,
    AssetResolution,
    LocalAssetRef,
    LocalFileSignature,
    ModelHidden,
    local_file_signature,
    model_is_hidden,
    model_ref_is_hidden,
)
from .revision import mount_revision_capability, require_local_revision

__all__ = [
    "MOUNT_MODES",
    "MOUNT_NAMESPACE",
    "EmbeddingNameIndex",
    "MountDef",
    "MountConfiguration",
    "MountSnapshotResolver",
    "MountTable",
    "MountsError",
    "dump_mounts",
    "load_output_mount",
    "load_mounts",
    "parse_mounts",
]

MOUNT_NAMESPACE = "mounts"
MOUNT_MODES = ("read", "readwrite")

MOUNT_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
"""The mount id grammar - shared with save targets, which name mounts."""
_ENTRY_KEYS = frozenset({"path", "mode", "priority", "kind"})
_SETTINGS_KEYS = frozenset({"output-mount"})


class MountsError(Exception):
    """A mount is misconfigured or unknown - named loudly, never defaulted."""


def folder_failure_code(error: BaseException) -> str | None:
    """Classify filesystem failures without interpreting platform-localized detail."""
    while True:
        if isinstance(error, NotADirectoryError):
            return "not-a-folder"
        if isinstance(error, PermissionError):
            return "permission-denied"
        if isinstance(error, FileNotFoundError):
            return "folder-missing"
        if isinstance(error, OSError) and error.errno is not None:
            code = {
                errno.ENOTDIR: "not-a-folder",
                errno.EACCES: "permission-denied",
                errno.EPERM: "permission-denied",
                errno.EROFS: "read-only-volume",
                errno.ENOENT: "folder-missing",
            }.get(error.errno)
            if code is not None:
                return code
        cause = error.__cause__
        if cause is None:
            break
        error = cause
    return None


@dataclass(frozen=True)
class _ExactIndexedPathResolver:
    root: Path
    relative: str
    digest: str
    size: int
    mtime_ns: int
    verification: AssetVerificationRecord | None

    def resolve(self, digest: str) -> Path | None:
        if digest != self.digest:
            return None
        path = self.root / self.relative
        try:
            stat = path.stat()
        except OSError:
            return None
        actual = (stat.st_size, stat.st_mtime_ns)
        return path if actual == (self.size, self.mtime_ns) else None

    def resolve_asset(self, digest: str) -> AssetResolution | None:
        if digest != self.digest:
            return None
        path = self.root / self.relative
        return AssetResolution(path, self.verification) if path.is_file() else None


class EmbeddingNameIndex:
    """Immutable textual-inversion namespace captured from one snapshot."""

    _UNSUPPORTED = frozenset({".pt", ".bin", ".ckpt", ".pth", ".zip", ".pickle", ".pkl"})

    def __init__(self, snapshot_path: Path | str) -> None:
        path = Path(snapshot_path)
        try:
            with open_read(path, encoding="utf-8") as handle:
                loaded: object = json.load(handle)
        except (OSError, ValueError) as exc:
            raise MountsError(f"malformed configured mounts snapshot {path}: {exc}") from exc
        snapshot = cast("dict[str, object]", loaded) if isinstance(loaded, dict) else {}
        if (
            not isinstance(loaded, dict)
            or "mounts" not in snapshot
            or set(snapshot) - {"mounts", "outputMount", "localBindings"}
            or not isinstance(snapshot["mounts"], list)
        ):
            raise MountsError(f"malformed configured mounts snapshot {path}")
        aliases: dict[str, list[AssetRef]] = {}
        unsupported: set[str] = set()
        state: list[tuple[str, str, str, str]] = []
        rows = cast("list[object]", snapshot["mounts"])
        for raw_row in rows:
            if not isinstance(raw_row, dict):
                raise MountsError(f"malformed mount row in {path}")
            raw = cast("dict[str, object]", raw_row)
            if raw.get("kind", "") != KIND_MODEL_EMBEDDING:
                continue
            mount_id = raw.get("id")
            root = raw.get("root")
            index = raw.get("index")
            if index == "" and raw.get("scanProgress") == "pending":
                continue
            if not all(isinstance(value, str) and value for value in (mount_id, root, index)):
                raise MountsError(f"malformed embedding mount row in {path}")
            root_path, index_path = Path(cast("str", root)), Path(cast("str", index))
            try:
                with open_read(index_path, encoding="utf-8") as handle:
                    document: object = json.load(handle)
            except (OSError, ValueError) as exc:
                raise MountsError(f"malformed embedding asset index {index_path}: {exc}") from exc
            if not isinstance(document, dict):
                raise MountsError(f"malformed embedding asset index {index_path}")
            entries = cast("dict[object, object]", document)
            for relative, raw_entry in entries.items():
                entry_keys: set[object] = (
                    set(cast("dict[object, object]", raw_entry))
                    if isinstance(raw_entry, dict)
                    else set()
                )
                if (
                    not isinstance(relative, str)
                    or not isinstance(raw_entry, dict)
                    or entry_keys != {"digest", "size", "mtimeNs"}
                ):
                    raise MountsError(f"malformed embedding asset index {index_path}")
                entry = cast("dict[str, object]", raw_entry)
                if (
                    not relative
                    or Path(relative).is_absolute()
                    or "\\" in relative
                    or any(ord(c) < 32 or ord(c) == 127 for c in relative)
                    or re.match(r"^[A-Za-z]:", relative)
                    or any(part in ("", ".", "..") for part in relative.split("/"))
                ):
                    raise MountsError(f"unsafe path in embedding asset index {index_path}")
                digest = entry["digest"]
                size = entry["size"]
                mtime_ns = entry["mtimeNs"]
                try:
                    if not isinstance(digest, str):
                        raise AssetError("digest is not a string")
                    require_digest(digest)
                except AssetError as exc:
                    raise MountsError(
                        f"malformed embedding asset index {index_path}: {exc}"
                    ) from exc
                if type(size) is not int or size < 0 or type(mtime_ns) is not int or mtime_ns < 0:
                    raise MountsError(f"malformed embedding asset index {index_path}")
                suffix = Path(relative).suffix.lower()
                if suffix == ".safetensors":
                    names = (relative, relative[: -len(suffix)])
                    row_state = "safe"
                elif suffix in self._UNSUPPORTED:
                    names = (
                        (relative, relative[: -len(suffix)])
                        if suffix in {".pt", ".bin"}
                        else (relative,)
                    )
                    row_state = "unsupported"
                else:
                    names = (relative,)
                    row_state = "unsupported"
                for name in names:
                    state.append((name, row_state, cast("str", mount_id), digest))
                if row_state == "unsupported":
                    unsupported.update(names)
                    continue
                if row_state != "safe":
                    continue
                ref = AssetRef(
                    digest,
                    Path(relative).name,
                    size,
                    virtual_path=f"mounts/{mount_id}/{relative}",
                    resolver=_ExactIndexedPathResolver(
                        root_path,
                        relative,
                        digest,
                        size,
                        mtime_ns,
                        AssetVerificationRecord.from_json(digest, entry.get("verification")),
                    ),
                )
                for name in names:
                    aliases.setdefault(name, []).append(ref)
        self._aliases = {name: tuple(refs) for name, refs in aliases.items()}
        self._unsupported = frozenset(unsupported)
        canonical = json.dumps(sorted(state), ensure_ascii=True, separators=(",", ":"))
        self.binding_digest = hashlib.sha256(canonical.encode()).hexdigest() if state else None

    def resolve(self, name: str) -> AssetRef | None:
        if (
            not name
            or name.startswith("/")
            or "\\" in name
            or any(ord(c) < 32 or ord(c) == 127 for c in name)
            or re.match(r"^[A-Za-z]:", name)
            or any(part in ("", ".", "..") for part in name.split("/"))
        ):
            raise AssetError(f"unsafe embedding name: {name!r}")
        refs = self._aliases.get(name, ())
        if refs and name in self._unsupported:
            locations = sorted(ref.virtual_path for ref in refs)
            raise AssetError(
                f"ambiguous embedding name {name!r}: unsupported exact name "
                f"collides with {locations}"
            )
        if len(refs) > 1:
            locations = sorted(ref.virtual_path for ref in refs)
            raise AssetError(f"ambiguous embedding name {name!r}: {locations}")
        if refs:
            return refs[0]
        if name in self._unsupported:
            raise AssetError(
                f"unsupported textual-inversion format: {name!r}; only safetensors is accepted"
            )
        return None


@dataclass(frozen=True)
class MountDef:
    """One granted directory, as configured."""

    id: str
    path: Path
    mode: str = "read"
    priority: int = 0
    kind: str = ""

    def __post_init__(self) -> None:
        if not MOUNT_ID_PATTERN.match(self.id):
            raise MountsError(
                f"mount ids are lowercase alphanumerics and hyphens, "
                f"starting alphanumeric: {self.id!r}"
            )
        if self.mode not in MOUNT_MODES:
            raise MountsError(
                f"mount {self.id!r}: mode must be one of {MOUNT_MODES}, got {self.mode!r}"
            )
        priority = cast("object", self.priority)
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise MountsError(f"mount {self.id!r}: priority must be an integer, got {priority!r}")
        kind = cast("object", self.kind)
        if not isinstance(kind, str):
            raise MountsError(f"mount {self.id!r}: kind must be a string")
        if kind:
            try:
                require_asset_kind(kind)
            except AssetError as exc:
                raise MountsError(f"mount {self.id!r}: {exc}") from exc
        object.__setattr__(self, "kind", canonical_asset_kind(self.kind))

    def require_writable(self) -> None:
        """Test actual create/write/remove access, including ACLs and read-only filesystems."""
        try:
            with tempfile.NamedTemporaryFile(prefix=".dinkster-write-", dir=self.path) as probe:
                probe.write(b"\0")
                probe.flush()
        except OSError as exc:
            raise MountsError(f"Cannot save here: {exc}") from exc


@dataclass(frozen=True)
class ModelFileSelection:
    """One verified file admitted by an existing model mount, not a directory grant."""

    mount_id: str
    mount_root: Path
    kind: str
    root: Path
    relative: str
    ref: AssetRef
    verification: AssetVerificationRecord
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_asset_kind(self.kind)
        object.__setattr__(self, "kind", canonical_asset_kind(self.kind))
        validate_virtual_path(self.relative)
        for alias in self.aliases:
            validate_virtual_path(alias)
            if re.match(r"^[A-Za-z]:", alias) or any(
                ord(char) < 32 or ord(char) == 127 for char in alias
            ):
                raise AssetError("invalid model selection alias")
        if (
            not self.kind.startswith("model/")
            or not MOUNT_ID_PATTERN.fullmatch(self.mount_id)
            or self.verification.digest != self.ref.digest
            or self.verification.size != self.ref.size
            or self.ref.virtual_path != f"model-files/{self.mount_id}/{self.relative}"
            or not self.root.is_absolute()
            or not self.mount_root.is_absolute()
            or not self.mount_root.is_relative_to(self.root)
            or re.match(r"^[A-Za-z]:", self.relative)
            or any(ord(char) < 32 or ord(char) == 127 for char in self.relative)
        ):
            raise AssetError("invalid exact model file selection")

    def resolve(self) -> AssetResolution | None:
        path = self.root / self.relative
        try:
            if path.resolve(strict=True) != path or not path.is_file():
                return None
            if not self.verification.matches(path):
                return None
        except (AssetError, OSError, RuntimeError):
            return None
        return AssetResolution(path, self.verification)

    def to_wire(self) -> dict[str, object]:
        return {
            "mount": self.mount_id,
            "mountRoot": str(self.mount_root),
            "kind": self.kind,
            "root": str(self.root),
            "relative": self.relative,
            "asset": self.ref.to_wire(),
            "verification": self.verification.to_json(),
            "aliases": list(self.aliases),
        }

    @classmethod
    def from_wire(cls, raw: object) -> ModelFileSelection:
        if not isinstance(raw, dict):
            raise AssetError("invalid model file selection")
        row = cast("dict[str, object]", raw)
        fields = [row.get(key) for key in ("mount", "mountRoot", "kind", "root", "relative")]
        asset = row.get("asset")
        if not all(isinstance(value, str) for value in fields) or not isinstance(asset, dict):
            raise AssetError("invalid model file selection")
        mount, mount_root, kind, root, relative = cast("list[str]", fields)
        ref = AssetRef.from_wire(cast("dict[str, object]", asset))
        verification = AssetVerificationRecord.from_json(ref.digest, row.get("verification"))
        if verification is None:
            raise AssetError("model file selection has no ingest verification")
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list) or not all(
            isinstance(alias, str) for alias in cast("list[object]", aliases)
        ):
            raise AssetError("invalid model selection aliases")
        return cls(
            mount,
            Path(mount_root),
            kind,
            Path(root),
            relative,
            ref,
            verification,
            tuple(cast("list[str]", aliases)),
        )


@dataclass(frozen=True)
class ReadyMountSnapshot:
    mount_id: str
    priority: int
    asset_kind: str
    refs: tuple[AssetRef, ...]


def _parse_mount_config(text: str, source: str) -> tuple[tuple[MountDef, ...], str | None]:
    try:
        data: dict[str, object] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise MountsError(f"{source}: invalid TOML: {exc}") from exc
    return _mount_config(data, source)


def _mount_config(
    data: dict[str, object], source: str, *, extensions: bool = False
) -> tuple[tuple[MountDef, ...], str | None]:
    unknown_top = set(data) - {"settings", "mounts"}
    if unknown_top and not extensions:
        raise MountsError(
            f"{source}: unknown top-level keys {sorted(unknown_top)} "
            f"(expected [settings] or [mounts.<id>])"
        )
    settings_raw = data.get("settings", {})
    if not isinstance(settings_raw, dict):
        raise MountsError(f"{source}: 'settings' must be a table")
    settings = cast("dict[object, object]", settings_raw)
    unknown_settings = {str(key) for key in settings} - _SETTINGS_KEYS
    if unknown_settings and not extensions:
        raise MountsError(f"{source}: [settings]: unknown keys {sorted(unknown_settings)}")
    output_mount = settings.get("output-mount")
    if output_mount is not None and (
        not isinstance(output_mount, str) or not MOUNT_ID_PATTERN.match(output_mount)
    ):
        raise MountsError(f"{source}: [settings]: 'output-mount' must be a mount id")
    tables = data.get("mounts", {})
    if not isinstance(tables, dict):
        raise MountsError(f"{source}: 'mounts' must be a table of mounts")
    mounts: list[MountDef] = []
    paths: dict[str, str] = {}
    for id_raw, entry_raw in cast("dict[object, object]", tables).items():
        mount_id = str(id_raw)
        where = f"{source}: [mounts.{mount_id}]"
        if not isinstance(entry_raw, dict):
            raise MountsError(f"{where}: must be a table")
        entry = cast("dict[object, object]", entry_raw)
        unknown = {str(key) for key in entry} - _ENTRY_KEYS
        if unknown and not extensions:
            raise MountsError(f"{where}: unknown keys {sorted(unknown)}")
        path = entry.get("path")
        if not isinstance(path, str) or not path:
            raise MountsError(f"{where}: 'path' must be a non-empty path string")
        holder = paths.get(path)
        if holder is not None:
            raise MountsError(
                f"{where}: path {path!r} is already mounted as "
                f"[mounts.{holder}] - one directory, one mount"
            )
        paths[path] = mount_id
        mode = entry.get("mode", "read")
        if not isinstance(mode, str):
            raise MountsError(f"{where}: 'mode' must be a string")
        priority = entry.get("priority", 0)
        try:
            mounts.append(
                MountDef(
                    id=mount_id,
                    path=Path(path),
                    mode=mode,
                    priority=cast("int", priority),
                    kind=cast("str", entry.get("kind", "")),
                )
            )
        except MountsError as exc:
            raise MountsError(f"{where}: {exc}") from None
    if output_mount is not None:
        selected = next((mount for mount in mounts if mount.id == output_mount), None)
        if selected is None:
            raise MountsError(f"{source}: output mount {output_mount!r} is not configured")
        if selected.mode != "readwrite":
            raise MountsError(f"{source}: output mount {output_mount!r} must be readwrite")
    return tuple(mounts), output_mount


def parse_mounts(text: str, source: str = "mounts config") -> tuple[MountDef, ...]:
    """Decode and validate mounts config text. Order follows the file."""
    mounts, _ = _parse_mount_config(text, source)
    return mounts


def load_mounts(path: Path) -> tuple[MountDef, ...]:
    """Parse the mounts config file; a missing file is an empty table
    (an install with no grants is valid, not an error)."""
    if not path.is_file():
        return ()
    with open_read(path, encoding="utf-8") as handle:
        return parse_mounts(handle.read(), str(path))


def load_output_mount(path: Path) -> str | None:
    """Read the configured default output mount, if one is selected."""
    if not path.is_file():
        return None
    with open_read(path, encoding="utf-8") as handle:
        _, output_mount = _parse_mount_config(handle.read(), str(path))
    return output_mount


def _toml_string(value: str) -> str:
    """A TOML basic string. JSON string escaping is a subset of TOML's
    basic-string escapes, so this is exact, including Windows paths."""
    return json.dumps(value)


def dump_mounts(mounts: Sequence[MountDef], *, output_mount: str | None = None) -> str:
    """Deterministic config text (sorted by id); ``parse_mounts`` of the
    output round-trips exactly. Default mode and priority are omitted."""
    chunks: list[str] = []
    if output_mount is not None:
        selected = next((mount for mount in mounts if mount.id == output_mount), None)
        if selected is None or selected.mode != "readwrite":
            raise MountsError("output mount must name a configured readwrite mount")
        chunks.append(f"[settings]\noutput-mount = {_toml_string(output_mount)}")
    for mount in sorted(mounts, key=lambda entry: entry.id):
        lines = [
            f"[mounts.{mount.id}]",
            f"path = {_toml_string(str(mount.path))}",
        ]
        if mount.mode != "read":
            lines.append(f"mode = {_toml_string(mount.mode)}")
        if mount.priority != 0:
            lines.append(f"priority = {mount.priority}")
        if mount.kind:
            lines.append(f"kind = {_toml_string(mount.kind)}")
        chunks.append("\n".join(lines))
    return "\n\n".join(chunks) + ("\n" if chunks else "")


@dataclass(frozen=True)
class MountConfiguration:
    """A revision-bound grant configuration, not a live table or worker snapshot."""

    mounts: tuple[MountDef, ...]
    output_mount: str | None
    revision: int
    _helper: LibraryClient = field(repr=False, compare=False)

    @classmethod
    def from_record(cls, helper: LibraryClient, raw: object) -> MountConfiguration:
        record = cast("dict[str, object]", raw)
        mounts, output = _mount_config(
            cast("dict[str, object]", record["values"]), "library mount grants", extensions=True
        )
        return cls(mounts, output, cast(int, record["revision"]), helper)

    @classmethod
    def load(cls, helper: LibraryClient) -> MountConfiguration:
        if "folders.grants" not in cast("list[str]", helper.hello["capabilities"]):
            raise MountsError("library helper does not support filesystem grant settings")
        try:
            return cls.from_record(helper, helper.call("folders.grants.get")["folders"])
        except LibraryError as exc:
            raise MountsError(f"cannot load filesystem grant settings: {exc}") from exc

    def changes(
        self, mounts: Sequence[MountDef], *, output_mount: str | None = None
    ) -> dict[str, object]:
        """Validate and prepare a revision-bound patch without publishing it."""
        rows: dict[str, object] = {
            mount.id: {
                "path": str(mount.path),
                "mode": mount.mode,
                "priority": mount.priority,
                "kind": mount.kind,
            }
            for mount in mounts
        }
        if len(rows) != len(mounts):
            raise MountsError("duplicate filesystem grant ids")
        patch: dict[str, object] = {
            "mounts": rows,
            "settings": {"output-mount": output_mount},
        }
        _mount_config(patch, "filesystem grant settings")
        previous = {mount.id: mount for mount in self.mounts}
        patch["mounts"] = {
            mount.id: rows[mount.id] for mount in mounts if mount != previous.get(mount.id)
        }
        if output_mount == self.output_mount:
            patch.pop("settings")
        remove = [["mounts", mount.id] for mount in self.mounts if mount.id not in rows]
        return {"revision": self.revision, "patch": patch, "remove": remove}

    def save(
        self, mounts: Sequence[MountDef], *, output_mount: str | None = None
    ) -> MountConfiguration:
        changes = self.changes(mounts, output_mount=output_mount)
        try:
            record = self._helper.call("folders.grants.patch", **changes)["folders"]
            return self.from_record(self._helper, record)
        except LibraryError as exc:
            raise MountsError(f"cannot save filesystem grant settings: {exc}") from exc


class _Ambiguous:
    """More than one file answers a model name, so the name binds none of them."""


_AMBIGUOUS = _Ambiguous()


class _MountRow:
    """Live state for one mount. States: pending (registered, not yet
    scanned), scanning (publishing entries as they are indexed), ready, failed
    (directory missing/unreadable - recorded, never silently dropped)."""

    def __init__(self, mount: MountDef, source: str, kind: str) -> None:
        self.mount = mount
        self.source = source
        self.kind = kind
        self.state = "pending"
        self.error: str | None = None
        self.error_code: str | None = None
        self.save_error: str | None = None
        self.save_error_code: str | None = None
        self.library: LocalAssetLibrary | None = None
        self.known_digests: frozenset[str] = frozenset()
        self.entry_count: int | None = None
        self.missing_entry_count: int | None = None
        self.progress: AssetScanProgress | None = None
        self.scan_started: float | None = None
        self.local_binding_capability = mount_revision_capability(mount.path)


_IN_NONBLOCK = 0x00000800
_IN_CLOEXEC = 0x00080000
_IN_WATCH_MASK = (
    0x00000002  # IN_MODIFY
    | 0x00000004  # IN_ATTRIB
    | 0x00000008  # IN_CLOSE_WRITE
    | 0x00000040  # IN_MOVED_FROM
    | 0x00000080  # IN_MOVED_TO
    | 0x00000100  # IN_CREATE
    | 0x00000200  # IN_DELETE
    | 0x00000400  # IN_DELETE_SELF
    | 0x00000800  # IN_MOVE_SELF
)
_IN_Q_OVERFLOW = 0x00004000
_IN_IGNORED = 0x00008000
_IN_EVENT_STRUCT = struct.Struct("iIII")
_MAX_TOTAL_WATCHES = 8192
_MAX_WATCHES_PER_ROOT = 4096


class _DirectoryWatcher:
    """Bounded Linux inotify watcher used to invalidate cached folder sizes.

    Events are queued synchronously by the kernel before VFS syscalls return,
    so draining the non-blocking descriptor before reading the cache observes
    external writes, unlinks and renames without polling the filesystem.
    Non-Linux platforms return False from ``watch_root`` so unwatched mounts
    never serve stale cached observations.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fd: int | None = None
        self._libc: ctypes.CDLL | None = None
        self._initialized = False
        self._wd_to_roots: dict[int, set[tuple[int, int]]] = {}
        self._root_to_wds: dict[tuple[int, int], set[int]] = {}

    def _initialize_locked(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        if sys.platform == "linux":
            try:
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                libc.inotify_init1.argtypes = [ctypes.c_int]
                libc.inotify_init1.restype = ctypes.c_int
                libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
                libc.inotify_add_watch.restype = ctypes.c_int
                libc.inotify_rm_watch.argtypes = [ctypes.c_int, ctypes.c_int]
                libc.inotify_rm_watch.restype = ctypes.c_int
                fd = int(libc.inotify_init1(_IN_NONBLOCK | _IN_CLOEXEC))
                if fd >= 0:
                    self._libc = libc
                    self._fd = fd
            except (OSError, AttributeError):
                self._fd = None
                self._libc = None

    @property
    def active(self) -> bool:
        with self._lock:
            self._initialize_locked()
            return self._fd is not None and self._libc is not None

    def watch_root(self, root_identity: tuple[int, int], dirs: Sequence[Path]) -> bool:
        with self._lock:
            self._initialize_locked()
            if self._fd is None or self._libc is None:
                return False
            if not dirs or len(dirs) > _MAX_WATCHES_PER_ROOT:
                return False
            self._unwatch_root_locked(root_identity)
            added: set[int] = set()
            for directory in dirs:
                if len(self._wd_to_roots) >= _MAX_TOTAL_WATCHES:
                    self._remove_root_wds_locked(root_identity, added)
                    return False
                raw = os.fsencode(directory)
                wd = int(self._libc.inotify_add_watch(self._fd, raw, _IN_WATCH_MASK))
                if wd < 0:
                    self._remove_root_wds_locked(root_identity, added)
                    return False
                self._wd_to_roots.setdefault(wd, set()).add(root_identity)
                added.add(wd)
            self._root_to_wds[root_identity] = added
            return True

    def drain_dirty(self) -> tuple[bool, set[tuple[int, int]]]:
        with self._lock:
            if self._fd is None:
                return (False, set())
            overflow = False
            dirty: set[tuple[int, int]] = set()
            while True:
                try:
                    data = os.read(self._fd, 65536)
                except BlockingIOError:
                    break
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        break
                    overflow = True
                    break
                if not data:
                    break
                offset = 0
                total = len(data)
                while offset + _IN_EVENT_STRUCT.size <= total:
                    wd, mask, _cookie, name_len = _IN_EVENT_STRUCT.unpack_from(data, offset)
                    offset += _IN_EVENT_STRUCT.size + name_len
                    if mask & _IN_Q_OVERFLOW:
                        overflow = True
                        continue
                    roots = self._wd_to_roots.get(wd)
                    if roots:
                        dirty.update(roots)
                    if mask & _IN_IGNORED:
                        removed = self._wd_to_roots.pop(wd, None)
                        if removed:
                            for root in removed:
                                wds = self._root_to_wds.get(root)
                                if wds is not None:
                                    wds.discard(wd)
            if overflow:
                self._clear_locked()
                return (True, set())
            for root in dirty:
                self._unwatch_root_locked(root)
            return (False, dirty)

    def unwatch_root(self, root_identity: tuple[int, int]) -> None:
        with self._lock:
            self._unwatch_root_locked(root_identity)

    def clear(self) -> None:
        with self._lock:
            self._clear_locked()

    def _clear_locked(self) -> None:
        if self._fd is not None and self._libc is not None:
            for wd in tuple(self._wd_to_roots):
                self._libc.inotify_rm_watch(self._fd, wd)
        self._wd_to_roots.clear()
        self._root_to_wds.clear()

    def _remove_root_wds_locked(self, root_identity: tuple[int, int], wds: set[int]) -> None:
        for wd in wds:
            roots = self._wd_to_roots.get(wd)
            if roots is not None:
                roots.discard(root_identity)
                if not roots:
                    del self._wd_to_roots[wd]
                    if self._fd is not None and self._libc is not None:
                        self._libc.inotify_rm_watch(self._fd, wd)

    def _unwatch_root_locked(self, root_identity: tuple[int, int]) -> None:
        wds = self._root_to_wds.pop(root_identity, None)
        if wds is not None:
            self._remove_root_wds_locked(root_identity, wds)

    def close(self) -> None:
        with self._lock:
            self._initialized = True
            fd = self._fd
            if fd is not None:
                self._fd = None
                self._wd_to_roots.clear()
                self._root_to_wds.clear()
                try:
                    os.close(fd)
                except OSError:
                    pass

    def __del__(self) -> None:
        self.close()


class MountTable:
    """The engine-owned live mount table.

    Mutations (``add``/``remove``) are event-loop-cheap; ``scan`` is the
    blocking piece (hashing a model library is real work) and is meant to
    run on a thread - a lock guards row state so a scan finishing off-loop
    never races an add/remove on it. Every state change that affects what
    workers can resolve rewrites the snapshot file atomically.
    """

    def __init__(
        self,
        snapshot_path: Path | str | None = None,
        *,
        index_root: Path | str | None = None,
        output_mount: str | None = None,
        private_root: Path | None = None,
    ) -> None:
        self.private_root = private_root
        self.exclusions: Callable[[MountDef], frozenset[str]] | None = None
        self._rows: dict[str, _MountRow] = {}
        self._lock = threading.RLock()
        self._snapshot_path = Path(snapshot_path) if snapshot_path is not None else None
        self._index_root = (
            Path(index_root)
            if index_root is not None
            else self._snapshot_path.parent / "asset-indexes"
            if self._snapshot_path is not None
            else None
        )
        self._output_mount = output_mount
        self._local_bindings: dict[str, tuple[MountDef, str, LocalFileSignature]] = {}
        self._model_files: tuple[ModelFileSelection, ...] = ()
        self._catalog_version = 0
        self._folder_size_version = 0
        self._folder_size_cache: dict[tuple[int, int], dict[str, object]] = {}
        self._mount_root_identity: dict[str, tuple[_MountRow, tuple[int, int]]] = {}
        self._folder_size_watcher = _DirectoryWatcher()
        self._entry_kinds_cache: dict[
            tuple[tuple[str, ...], object],
            tuple[tuple[object, ...], dict[str, str], dict[str, list[str]]],
        ] = {}

    @property
    def catalog_version(self) -> int:
        with self._lock:
            return self._catalog_version

    def _drain_folder_watches_locked(self) -> None:
        overflow, dirty = self._folder_size_watcher.drain_dirty()
        if overflow:
            if self._folder_size_cache or self._mount_root_identity:
                self._folder_size_cache.clear()
                self._mount_root_identity.clear()
                self._folder_size_version += 1
            return
        if dirty:
            for ident in dirty:
                self._folder_size_cache.pop(ident, None)
            self._mount_root_identity = {
                mid: pair for mid, pair in self._mount_root_identity.items() if pair[1] not in dirty
            }
            self._folder_size_version += 1

    @property
    def folder_size_version(self) -> int:
        with self._lock:
            self._drain_folder_watches_locked()
            return self._folder_size_version

    def all_mounts_watched(self, mount_ids: Sequence[str]) -> bool:
        with self._lock:
            if not self._folder_size_watcher.active:
                return False
            self._drain_folder_watches_locked()
            for mount_id in mount_ids:
                row = self._rows.get(mount_id)
                if row is None or row.state != "ready":
                    continue
                cached = self._mount_root_identity.get(mount_id)
                if (
                    cached is None
                    or cached[0] is not row
                    or cached[1] not in self._folder_size_cache
                ):
                    return False
            return True

    def invalidate_folder_sizes(self, mount_id: str | None = None) -> None:
        with self._lock:
            if mount_id is None:
                self._folder_size_cache.clear()
                self._mount_root_identity.clear()
                self._folder_size_watcher.clear()
                self._folder_size_version += 1
                return
            entry = self._mount_root_identity.pop(mount_id, None)
            if entry is not None:
                ident = entry[1]
                self._folder_size_cache.pop(ident, None)
                self._folder_size_watcher.unwatch_root(ident)
                self._mount_root_identity = {
                    mid: pair for mid, pair in self._mount_root_identity.items() if pair[1] != ident
                }
            else:
                self._folder_size_cache.clear()
                self._mount_root_identity.clear()
                self._folder_size_watcher.clear()
            self._folder_size_version += 1

    def _bump_catalog_locked(self, *, invalidate_sizes: str | None | bool = False) -> None:
        self._catalog_version += 1
        self._entry_kinds_cache.clear()
        if invalidate_sizes is True:
            self.invalidate_folder_sizes()
        elif isinstance(invalidate_sizes, str):
            self.invalidate_folder_sizes(invalidate_sizes)

    def close(self) -> None:
        self._folder_size_watcher.close()

    @property
    def output_mount(self) -> str | None:
        with self._lock:
            return self._output_mount

    def select_output_mount(self, mount_id: str, *, require_config: bool = True) -> None:
        with self._lock:
            row = self._rows.get(mount_id)
            if row is None:
                raise MountsError(f"unknown mount: {mount_id!r}")
            if row.mount.mode != "readwrite":
                raise MountsError(f"mount {mount_id!r} is not writable")
            if require_config and row.source != "config":
                raise MountsError(f"mount {mount_id!r} is not persisted in mounts.toml")
            self._output_mount = mount_id
            self._bump_catalog_locked()
        self.write_snapshot()

    def _overlaps_private(self, path: Path) -> bool:
        if self.private_root is None:
            return False
        root = path.resolve()
        return root.is_relative_to(self.private_root) or self.private_root.is_relative_to(root)

    def add(self, mount: MountDef, *, source: str = "config", kind: str = "") -> None:
        """Register a mount (state "pending"; call ``scan`` to catalog it).
        A missing directory is not an add-time error - a config mount whose
        drive is unplugged should surface as a failed row, not take the
        whole server down - but a duplicate id is always a refusal."""
        if self._overlaps_private(mount.path):
            raise MountsError("folder overlaps private library storage")
        kind = canonical_asset_kind(kind)
        if kind and mount.kind and kind != mount.kind:
            raise MountsError(f"mount {mount.id!r}: conflicting purpose kinds")
        kind = kind or mount.kind
        if kind:
            try:
                require_asset_kind(kind)
            except AssetError as exc:
                raise MountsError(f"mount {mount.id!r}: {exc}") from exc
        with self._lock:
            if mount.id in self._rows:
                raise MountsError(f"mount id {mount.id!r} already exists")
            self._rows[mount.id] = _MountRow(mount, source, kind)
            self._bump_catalog_locked(invalidate_sizes=True)

    def remove(self, mount_id: str) -> MountDef:
        """Drop a mount and republish the snapshot without it. Documents
        referencing its assets stay valid (identity is the digest); they
        just stop being materializable here until re-granted."""
        with self._lock:
            if self._output_mount == mount_id:
                raise MountsError(f"mount {mount_id!r} is the selected output mount")
            row = self._rows.pop(mount_id, None)
            self._local_bindings = {
                token: registered
                for token, registered in self._local_bindings.items()
                if registered[0].id != mount_id
            }
            if row is not None:
                self._bump_catalog_locked(invalidate_sizes=mount_id)
        if row is None:
            raise MountsError(f"unknown mount: {mount_id!r}")
        self.write_snapshot()
        return row.mount

    def apply_configuration(self, mounts: Sequence[MountDef], *, output_mount: str | None) -> None:
        """Replace config grants together, retaining unchanged scans and derived mounts."""
        with self._lock:
            candidate = MountTable(private_root=self.private_root)
            for row in self._rows.values():
                if row.source != "config":
                    candidate.add(row.mount, source=row.source, kind=row.kind)
            for mount in mounts:
                candidate.add(mount)
            if output_mount is not None:
                candidate.select_output_mount(output_mount, require_config=False)
            rows = {
                mount_id: self._rows[mount_id]
                if mount_id in self._rows
                and self._rows[mount_id].mount == row.mount
                and self._rows[mount_id].source == row.source
                and self._rows[mount_id].kind == row.kind
                else row
                for mount_id, row in candidate._rows.items()
            }
            self._rows = rows
            self._output_mount = output_mount
            self._local_bindings = {
                token: binding
                for token, binding in self._local_bindings.items()
                if binding[0].id in rows and rows[binding[0].id].mount == binding[0]
            }
            self._bump_catalog_locked(invalidate_sizes=True)
        self.write_snapshot()

    def get(self, mount_id: str) -> MountDef | None:
        with self._lock:
            row = self._rows.get(mount_id)
        return row.mount if row is not None else None

    def source(self, mount_id: str) -> str | None:
        with self._lock:
            row = self._rows.get(mount_id)
        return row.source if row is not None else None

    def kind(self, mount_id: str) -> str:
        """The mount-wide semantic asset kind, or empty when unclassified."""
        with self._lock:
            row = self._rows.get(mount_id)
        return row.kind if row is not None else ""

    def mounts_for_kind(self, kind: str) -> tuple[str, ...]:
        """Mount ids for a semantic kind in authoritative priority order."""
        kind = canonical_asset_kind(kind)
        with self._lock:
            return tuple(
                row.mount.id
                for row in sorted(
                    (row for row in self._rows.values() if row.kind == kind),
                    key=lambda row: (row.mount.priority, row.mount.id),
                )
            )

    def pending(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(mount_id for mount_id, row in self._rows.items() if row.state == "pending")

    def config_defs(self) -> tuple[MountDef, ...]:
        """The mounts that belong in ``mounts.toml``: config-sourced only.
        Derived mounts (e.g. a ComfyUI install's directories) are re-derived
        every boot and never persisted."""
        with self._lock:
            return tuple(row.mount for row in self._rows.values() if row.source == "config")

    def folder_sizes(self, mount_ids: Sequence[str]) -> dict[str, dict[str, object]]:
        """Observe finished grants off-loop, sharing a one-second read budget.

        Canonical-root identities let clients count alias grants once. Pending,
        failed, replaced or incompletely observed grants have no byte count.
        Observations covered by active directory watches are reused until a
        watch event, scan or mount change invalidates them.
        """
        deadline = time.monotonic() + 1.0
        with self._lock:
            self._drain_folder_watches_locked()
            rows = {mount_id: self._rows.get(mount_id) for mount_id in mount_ids}
            cached_identities = dict(self._mount_root_identity)
            cached_sizes = dict(self._folder_size_cache)
        observations: dict[tuple[int, int], dict[str, object]] = {}
        fresh_cache: dict[tuple[int, int], tuple[dict[str, object], list[Path]]] = {}
        fresh_mount_identities: dict[str, tuple[_MountRow, tuple[int, int]]] = {}
        result: dict[str, dict[str, object]] = {}
        for mount_id, row in rows.items():
            observation: dict[str, object] = {"status": "unavailable"}
            # A failing rescan clears the row's library while this read runs.
            library = row.library if row is not None and row.state == "ready" else None
            if row is not None and library is not None:
                try:
                    cached = cached_identities.get(mount_id)
                    if cached is not None and cached[0] is row:
                        ident = cached[1]
                        cached_obs = cached_sizes.get(ident)
                        if cached_obs is not None:
                            current_stat = row.mount.path.stat()
                            if (current_stat.st_dev, current_stat.st_ino) == ident:
                                with self._lock:
                                    if self._rows.get(mount_id) is row and row.state == "ready":
                                        result[mount_id] = cached_obs
                                        continue
                    if time.monotonic() >= deadline:
                        result[mount_id] = observation
                        continue
                    root = row.mount.path.resolve(strict=True)
                    original = root.stat()
                    identity = original.st_dev, original.st_ino
                    if not original.st_ino:
                        result[mount_id] = observation
                        continue
                    if identity in cached_sizes and identity not in observations:
                        observations[identity] = cached_sizes[identity]
                        fresh_mount_identities[mount_id] = (row, identity)
                    elif identity not in observations:
                        visited_dirs: list[Path] = []
                        size = library.folder_size(
                            deadline=deadline,
                            visited_dirs=visited_dirs if self._folder_size_watcher.active else None,
                        )
                        current = row.mount.path.stat()
                        if row.mount.path.resolve(strict=True) != root or (
                            original.st_dev,
                            original.st_ino,
                        ) != (current.st_dev, current.st_ino):
                            size = None
                        obs: dict[str, object] = (
                            {
                                "status": "available",
                                "bytes": size[0],
                                "files": size[2],
                                **(
                                    {
                                        "hardlinks": {
                                            hashlib.sha256(
                                                f"{device}:{inode}".encode("ascii")
                                            ).hexdigest(): byte_count
                                            for (device, inode), byte_count in size[1].items()
                                        }
                                    }
                                    if size[1]
                                    else {}
                                ),
                                "folder": hashlib.sha256(
                                    f"{original.st_dev}:{original.st_ino}".encode("ascii")
                                ).hexdigest(),
                            }
                            if size is not None
                            else {"status": "unavailable"}
                        )
                        observations[identity] = obs
                        if size is not None and visited_dirs:
                            fresh_cache[identity] = (obs, visited_dirs)
                            fresh_mount_identities[mount_id] = (row, identity)
                    else:
                        if identity in fresh_cache or identity in cached_sizes:
                            fresh_mount_identities[mount_id] = (row, identity)
                    observation = observations[identity]
                except (OSError, RuntimeError):
                    pass
                with self._lock:
                    if self._rows.get(mount_id) is not row or row.state != "ready":
                        observation = {"status": "unavailable"}
                        fresh_mount_identities.pop(mount_id, None)
            result[mount_id] = observation
        if fresh_cache or fresh_mount_identities:
            with self._lock:
                self._drain_folder_watches_locked()
                watched_identities: set[tuple[int, int]] = set(self._folder_size_cache)
                for ident, (obs, visited_dirs) in fresh_cache.items():
                    if self._folder_size_watcher.watch_root(ident, visited_dirs):
                        self._folder_size_cache[ident] = obs
                        watched_identities.add(ident)
                for mount_id, (row, ident) in fresh_mount_identities.items():
                    if (
                        ident in watched_identities
                        and self._rows.get(mount_id) is row
                        and row.state == "ready"
                    ):
                        self._mount_root_identity[mount_id] = (row, ident)
        return result

    def descriptors(self) -> list[dict[str, object]]:
        """Wire rows for GET /api/mounts, sorted by id.

        Operator-granted and conventional derived mounts expose their real
        paths on this settings surface. Semantic model mounts are picker
        infrastructure derived from ComfyUI's live folder table, not grants;
        they expose only stable ids and kinds so an arbitrary number of roots
        remains addressable without publishing host paths or path-bearing
        failure text.
        """
        with self._lock:
            rows = sorted(self._rows.values(), key=lambda row: row.mount.id)
            out: list[dict[str, object]] = []
            for row in rows:
                hidden_semantic_root = row.source == "derived" and bool(row.kind)
                wire: dict[str, object] = {
                    "id": row.mount.id,
                    "mode": row.mount.mode,
                    "priority": row.mount.priority,
                    "source": row.source,
                    "state": row.state,
                }
                if row.kind:
                    wire["kind"] = row.kind
                if not hidden_semantic_root:
                    wire["path"] = str(row.mount.path)
                if row.entry_count is not None:
                    wire["entryCount"] = row.entry_count
                if row.missing_entry_count is not None:
                    wire["missingEntryCount"] = row.missing_entry_count
                if os.name == "nt":
                    wire["localBindingCapability"] = row.local_binding_capability
                progress = self._current_progress(row)
                if progress is not None:
                    wire["scanProgress"] = {
                        "filesDone": progress.files_done,
                        "filesTotal": progress.files_total,
                        "bytesDone": progress.bytes_done,
                        "bytesTotal": progress.bytes_total,
                        "elapsedSeconds": progress.elapsed_seconds,
                        **({"waitingForRun": True} if progress.waiting_for_run else {}),
                    }
                if row.error is not None:
                    wire["error"] = "model root unavailable" if hidden_semantic_root else row.error
                    if not hidden_semantic_root and row.error_code is not None:
                        wire["errorCode"] = row.error_code
                if row.save_error is not None:
                    wire["saveError"] = (
                        "Cannot save here" if hidden_semantic_root else row.save_error
                    )
                    if not hidden_semantic_root and row.save_error_code is not None:
                        wire["saveErrorCode"] = row.save_error_code
                out.append(wire)
            return out

    @staticmethod
    def _current_progress(row: _MountRow) -> AssetScanProgress | None:
        progress = row.progress
        if progress is None or row.scan_started is None:
            return progress
        return AssetScanProgress(
            progress.files_done,
            progress.files_total,
            progress.bytes_done,
            progress.bytes_total,
            max(progress.elapsed_seconds, time.monotonic() - row.scan_started),
            progress.waiting_for_run,
        )

    def scan_progress(self, mount_id: str) -> AssetScanProgress | None:
        with self._lock:
            row = self._rows.get(mount_id)
            return self._current_progress(row) if row is not None else None

    def scan(
        self,
        mount_id: str,
        *,
        on_progress: Callable[[AssetScanProgress], None] | None = None,
        progress_interval: float = 1.0,
        scan_index: Callable[[Path, Path, Callable[[AssetScanProgress], None]], None] | None = None,
    ) -> int:
        """(Re)catalog one mount. BLOCKING - hashes new/changed files - so
        run it on a thread. On success the mount is "ready" and enters the
        worker snapshot; on failure it is "failed" with the error recorded
        (never silently absent). Returns the entry count."""
        with self._lock:
            row = self._rows.get(mount_id)
            if row is None:
                raise MountsError(f"unknown mount: {mount_id!r}")
            row.state = "scanning"
            row.error = None
            row.error_code = None
            row.progress = None
            row.scan_started = time.monotonic()
            row.local_binding_capability = mount_revision_capability(row.mount.path)
            self._bump_catalog_locked()
            logging.getLogger(__name__).info(
                "Mount %s local binding capability: %s", mount_id, row.local_binding_capability
            )
            self.write_snapshot()
        try:
            try:
                if not stat.S_ISDIR(row.mount.path.stat().st_mode):
                    raise NotADirectoryError(
                        errno.ENOTDIR, "asset library root is not a directory", str(row.mount.path)
                    )
            except OSError as exc:
                raise AssetError(
                    f"asset library root is not a directory: {row.mount.path}: {exc}"
                ) from exc
            # Recursive globbing suppresses read errors, including at the granted root.
            with os.scandir(row.mount.path) as children:
                next(children, None)
            save_error = None
            save_error_code = None
            if row.mount.mode == "readwrite":
                try:
                    row.mount.require_writable()
                except MountsError as exc:
                    save_error = str(exc)
                    save_error_code = folder_failure_code(exc)
            with self._lock:
                row.save_error = save_error
                row.save_error_code = save_error_code
                library = self._library_for(row)

            with self._lock:
                if self._rows.get(mount_id) is row:
                    row.library = library

            def progress(update: AssetScanProgress) -> None:
                with self._lock:
                    if self._rows.get(mount_id) is not row:
                        return
                    previous_files_done = row.progress.files_done if row.progress is not None else 0
                    row.progress = update
                    row.entry_count = len(library.entries())
                    if update.files_done > previous_files_done:
                        self._bump_catalog_locked()
                if update.files_done > previous_files_done:
                    self.write_snapshot()
                if on_progress is not None:
                    on_progress(update)

            if scan_index is None or not library.can_persist_index or library.excluded:
                count = library.scan(
                    on_progress=progress,
                    progress_interval=progress_interval,
                )
            else:

                def published(update: AssetScanProgress) -> None:
                    if not update.waiting_for_run:
                        library.refresh_index()
                    progress(update)

                scan_index(row.mount.path, library.index_path, published)
                count = library.refresh_index()
        except (AssetError, OSError) as exc:
            with self._lock:
                if self._rows.get(mount_id) is row:
                    row.state = "failed"
                    row.error = str(exc)
                    row.error_code = folder_failure_code(exc)
                    if row.library is not None:
                        row.known_digests |= row.library.known_digests()
                    row.library = None
                    row.entry_count = None
                    row.progress = None
                    row.scan_started = None
                    self._bump_catalog_locked(invalidate_sizes=mount_id)
                    self.write_snapshot()
            raise
        with self._lock:
            if self._rows.get(mount_id) is not row:
                # Removed while scanning: the removal already republished
                # the snapshot; this scan's result is nobody's state.
                return count
            row.library = library
            row.entry_count = count
            row.missing_entry_count = len(library.missing_entries())
            row.state = "ready"
            row.progress = None
            row.scan_started = None
            self._bump_catalog_locked(invalidate_sizes=mount_id)
            self.write_snapshot()
        return count

    def _library_for(self, row: _MountRow) -> LocalAssetLibrary:
        if self._overlaps_private(row.mount.path):
            raise AssetError("folder overlaps private library storage")
        if row.library is None:
            index_path = (
                self._index_root / f"{row.mount.id}.json" if self._index_root is not None else None
            )
            row.library = LocalAssetLibrary(
                row.mount.path,
                namespace=f"{MOUNT_NAMESPACE}/{row.mount.id}",
                index_path=index_path,
                root_writable=row.mount.mode == "readwrite",
            )
        if self.exclusions is not None:
            row.library.excluded = self.exclusions(row.mount)
        return row.library

    def location_proof(
        self, mount: str, relative: str, digest: str
    ) -> AssetVerificationRecord | None:
        with self._lock:
            row = self._rows.get(mount)
            library = row.library if row is not None else None
        return library.location_proof(relative, digest) if library else None

    def restore_indexes(self) -> None:
        """Restore verified, unchanged files without waiting for queued scans.

        This performs filesystem reads and belongs off the event loop. Missing
        roots stay pending so their scan can report the failure normally.
        """
        with self._lock:
            rows = tuple(self._rows.values())
        for row in rows:
            try:
                with self._lock:
                    if self._rows.get(row.mount.id) is not row or row.state != "pending":
                        continue
                    library = self._library_for(row)
                count = library.refresh_index()
            except (AssetError, OSError):
                continue
            with self._lock:
                if self._rows.get(row.mount.id) is row:
                    row.entry_count = count
                    self._bump_catalog_locked()
        self.write_snapshot()

    def refresh_publication(self, mount_id: str) -> None:
        """Expose verified writer records without waiting for the mount's full scan."""
        with self._lock:
            row = self._rows.get(mount_id)
            if row is None:
                raise MountsError(f"unknown mount: {mount_id!r}")
            library = self._library_for(row)
            library.refresh_writes()
            library.persist_index(only_if_missing=True)
            row.entry_count = len(library.entries())
            self._bump_catalog_locked(invalidate_sizes=mount_id)
        self.write_snapshot()

    def entries(self, mount_id: str) -> tuple[AssetEntry, ...]:
        """Entries restored or indexed so far for one mount."""
        with self._lock:
            row = self._rows.get(mount_id)
            if row is None:
                raise MountsError(f"unknown mount: {mount_id!r}")
            library = row.library
        return library.entries() if library is not None else ()

    def ready(self, mount_id: str) -> bool:
        """Whether the mount's catalog holds all of its files."""
        with self._lock:
            row = self._rows.get(mount_id)
        return row is not None and row.state == "ready"

    def asset_access(self, digest: str, sources: Sequence[str]) -> str:
        """Authorize retained identities only through still-granted mount roots.

        Catalog failure or replacement changes availability, not the operator's
        folder grant. Sources bind roots, so another alias can preserve access
        but reusing an id for a different folder cannot resurrect authority.
        """
        states: set[str] = set()
        roots = {json.loads(source)[1] for source in sources if source}
        with self._lock:
            for row in self._rows.values():
                known = str(row.mount.path.absolute()) in roots
                if not sources:
                    known = digest in row.known_digests or (
                        row.library is not None and row.library.knows_digest(digest)
                    )
                if known:
                    states.add(row.state)
            selections = self._model_files
            for selected in selections:
                row = self._rows.get(selected.mount_id)
                if (
                    selected.ref.digest == digest
                    and row is not None
                    and row.mount.path.resolve() == selected.mount_root
                ):
                    states.add(row.state)
        if "scanning" in states:
            return "scanning"
        if "pending" in states:
            return "pending"
        return "unavailable" if states else "denied"

    def missing_entries(self, mount_id: str) -> tuple[AssetEntry, ...]:
        """Previously indexed identities retained after disappearance or replacement."""
        with self._lock:
            row = self._rows.get(mount_id)
            if row is None:
                raise MountsError(f"unknown mount: {mount_id!r}")
            library = row.library
        return library.missing_entries() if library is not None else ()

    def _compute_entry_kinds(
        self,
        mount_ids: Sequence[str],
        plain_kind: Callable[[AssetEntry], str] | None = None,
    ) -> tuple[dict[str, str], dict[str, list[str]]]:
        key = (tuple(mount_ids), plain_kind)
        with self._lock:
            rows = [self._rows[item] for item in mount_ids if item in self._rows]
            # Writers publish sidecars without mutating this table's catalog generation.
            publications: list[tuple[int, int, int, int] | None] = []
            for row in rows:
                try:
                    stat = (row.mount.path / WRITES_SIDECAR_NAME).stat()
                    publications.append(
                        (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                    )
                except OSError:
                    publications.append(None)
            version = (self._catalog_version, tuple(publications))
            cached = self._entry_kinds_cache.get(key)
            if cached is not None and cached[0] == version:
                return cached[1], cached[2]
        kinds: dict[str, str] = {}
        models: dict[str, list[tuple[AssetEntry, Path, Path, str, int]]] = {}
        plain_models: dict[str, list[AssetEntry]] = {}
        entry_counts: dict[str, int] = {}
        for order, row in enumerate(rows):
            root = row.mount.path.resolve()
            entries = row.library.entries() if row.library is not None else ()
            entry_counts[row.mount.id] = len(entries)
            for entry in entries:
                if not row.kind and plain_kind is not None:
                    kind = plain_kind(entry)
                    kinds[entry.virtual_path] = kind
                    if kind.startswith("model/"):
                        plain_models.setdefault(entry.digest, []).append(entry)
                    continue
                kind = file_asset_kind(entry.name, entry.media_type, row.kind)
                kinds[entry.virtual_path] = kind
                if kind.startswith("model/"):
                    relative = entry.virtual_path.split("/", 2)[2]
                    models.setdefault(entry.digest, []).append(
                        (entry, root, root / relative, kind, order)
                    )
        generic = {"model/diffusion", "model/checkpoint", "model/diffusers"}
        for candidates in models.values():
            owners = [
                candidate
                for candidate in candidates
                if not any(
                    other[1] != candidate[1]
                    and other[1].is_relative_to(candidate[1])
                    and candidate[2].is_relative_to(other[1])
                    for other in candidates
                )
            ]
            winner = min(owners, key=lambda item: (item[3] in generic, item[4]))
            for entry, _root, _path, _kind, _order in candidates:
                kinds[entry.virtual_path] = winner[3]
            for entry in plain_models.get(winner[0].digest, ()):
                kinds[entry.virtual_path] = winner[3]
        per_mount_sets: dict[str, set[str]] = {}
        for path, kind in kinds.items():
            if not kind:
                continue
            parts = path.split("/", 2)
            if len(parts) == 3 and parts[0] == MOUNT_NAMESPACE:
                per_mount_sets.setdefault(parts[1], set()).add(kind)
        per_mount = {mount_id: sorted(found) for mount_id, found in per_mount_sets.items()}
        with self._lock:
            if self._catalog_version == version[0]:
                changed = False
                for mount_id, count in entry_counts.items():
                    row = self._rows[mount_id]
                    if row.state == "ready" and row.entry_count != count:
                        row.entry_count = count
                        changed = True
                if changed:
                    self._bump_catalog_locked()
                    version = (self._catalog_version, version[1])
                if len(self._entry_kinds_cache) >= 16:
                    self._entry_kinds_cache.clear()
                self._entry_kinds_cache[key] = (version, kinds, per_mount)
        return kinds, per_mount

    def entry_kinds(
        self,
        mount_ids: Sequence[str],
        plain_kind: Callable[[AssetEntry], str] | None = None,
    ) -> dict[str, str]:
        """Classify the enabled inventory once per content identity, retaining every path.

        A nested typed root owns its contained files. Across sibling roots a
        specialized kind wins over a generic model kind, then grant order wins.
        ``plain_kind`` reads an entry of a mount without a kind; such an
        entry takes the typed winner's kind when the same file is in a typed
        model folder, and never decides it.
        This changes browse metadata, never the authority of an execution grant.
        """
        kinds, _per_mount = self._compute_entry_kinds(mount_ids, plain_kind)
        return kinds

    def mount_entry_kinds(
        self,
        mount_ids: Sequence[str],
        plain_kind: Callable[[AssetEntry], str] | None = None,
    ) -> dict[str, list[str]]:
        """Sorted distinct classified entry kinds grouped by mount id."""
        _kinds, per_mount = self._compute_entry_kinds(mount_ids, plain_kind)
        return per_mount

    def ready_snapshot(self) -> tuple[ReadyMountSnapshot, ...]:
        """Capture indexed mount rows and their exact catalog generation."""
        with self._lock:
            return tuple(
                ReadyMountSnapshot(
                    row.mount.id,
                    row.mount.priority,
                    row.kind,
                    tuple(entry.ref() for entry in row.library.entries()),
                )
                for row in sorted(
                    self._rows.values(),
                    key=lambda row: (row.mount.priority, row.mount.id),
                )
                if row.library is not None
            )

    def list_folder(self, mount_id: str, path: str = "") -> FolderListing:
        """One level of a mount's virtual tree (file-picker navigation).
        ``path`` is relative to the mount ("" = its root)."""
        with self._lock:
            row = self._rows.get(mount_id)
            if row is None:
                raise MountsError(f"unknown mount: {mount_id!r}")
            library = row.library
        if library is None:
            return FolderListing(folders=(), entries=())
        prefix = f"{MOUNT_NAMESPACE}/{mount_id}"
        if path:
            prefix = f"{prefix}/{path}"
        return library.list_folder(prefix)

    def writable_root(self, mount_id: str) -> Path:
        """Require a writable grant without waiting for unrelated catalog scans.

        Probe unscanned destinations directly; active non-model scans and failed
        destinations retain their readiness gate.
        """
        with self._lock:
            row = self._rows.get(mount_id)
            if row is None:
                raise AssetError(f"no mount {mount_id!r}: it was never granted or was revoked")
            if row.mount.mode != "readwrite":
                raise AssetError(
                    f"mount {mount_id!r} is granted read-only; saving needs a readwrite mount"
                )
            if row.save_error is not None:
                raise AssetError(row.save_error)
            if row.state == "pending" and not row.kind.startswith("model/"):
                try:
                    row.mount.require_writable()
                except MountsError as exc:
                    raise AssetError(str(exc)) from exc
                self._library_for(row)
                return row.mount.path
            if row.state != "ready" and not (
                row.kind.startswith("model/")
                and row.state in {"pending", "scanning"}
                and row.mount.path.is_dir()
            ):
                raise AssetError(
                    f"mount {mount_id!r} is not ready (state {row.state!r}"
                    + (f": {row.error}" if row.error else "")
                    + ")"
                )
            return row.mount.path

    def resolve(self, digest: str) -> Path | None:
        """AssetResolver across mounts with indexed entries (engine-side)."""
        with self._lock:
            libraries = [
                cast("LocalAssetLibrary", row.library)
                for row in sorted(
                    (row for row in self._rows.values() if row.library is not None),
                    key=lambda row: (row.mount.priority, row.mount.id),
                )
            ]
        for library in libraries:
            path = library.resolve(digest)
            if path is not None:
                return path
        resolution = self._model_file_resolution(digest)
        return resolution.path if resolution is not None else None

    def _rows_for_kind(self, kind: str) -> list[_MountRow]:
        require_asset_kind(kind)
        kind = canonical_asset_kind(kind)
        with self._lock:
            rows = sorted(
                (row for row in self._rows.values() if row.kind == kind),
                key=lambda row: (row.mount.priority, row.mount.id),
            )
            context = current_asset_folders()
            if context is not None:
                by_id = {row.mount.id: row for row in rows}
                rows = [by_id[mount_id] for mount_id in context.mounts if mount_id in by_id]
            return rows

    def roots_for_kind(self, kind: str) -> tuple[Path, ...]:
        """Exact-kind granted roots in the current project's selection order."""
        return tuple(row.mount.path for row in self._rows_for_kind(kind))

    def set_model_file_selections(self, selections: Sequence[ModelFileSelection]) -> None:
        with self._lock:
            updated = tuple(selections)
            if self._model_files == updated:
                return
            self._model_files = updated
            self._bump_catalog_locked()
        self.write_snapshot()

    def model_file_refs(
        self, kind: str, *, include_unavailable: bool = False
    ) -> tuple[AssetRef, ...]:
        kind = canonical_asset_kind(kind)
        rows = {row.mount.id: row for row in self._rows_for_kind(kind)}
        with self._lock:
            selections = self._model_files
        return tuple(
            replace(selected.ref, name=name, resolver=self)
            for selected in selections
            for name in dict.fromkeys((selected.ref.name, *selected.aliases))
            if selected.kind == kind
            and (row := rows.get(selected.mount_id)) is not None
            and row.mount.path.resolve() == selected.mount_root
            and (
                include_unavailable
                or (
                    not model_is_hidden(selected.root / selected.relative, selected.ref.digest)
                    and selected.resolve() is not None
                )
            )
        )

    def _model_file_resolution(self, digest: str) -> AssetResolution | None:
        with self._lock:
            selections = self._model_files
        for selected in selections:
            if selected.ref.digest == digest and any(
                ref.virtual_path == selected.ref.virtual_path
                for ref in self.model_file_refs(selected.kind)
            ):
                return selected.resolve()
        return None

    def bind_relative_file(self, kind: str, root: Path, relative: str) -> AssetRef | LocalAssetRef:
        """Issue a revision-bound grant for one contained file in an exact root."""
        if (
            not relative
            or "\\" in relative
            or re.match(r"^[A-Za-z]:", relative)
            or any(part in {"", ".", ".."} for part in relative.split("/"))
            or any(ord(char) < 32 or ord(char) == 127 for char in relative)
        ):
            raise AssetError("selected file requires a safe relative name")
        root = root.resolve()
        for row in self._rows_for_kind(kind):
            if row.mount.path.resolve() == root:
                ref = self._bind_file(row, root / relative, relative)
                if ref is not None and model_ref_is_hidden(ref):
                    raise ModelHidden()
                if ref is None:
                    raise AssetError("selected file is outside its grant or unavailable")
                return ref
        raise AssetError("selected file root is not granted for this kind")

    def bind_name(self, name: str, kind: str) -> AssetRef | LocalAssetRef | None:
        """Bind a basename or text-encoder/model3d relative file in exact-kind roots."""
        found = self._find_name(name, kind)
        return None if isinstance(found, _Ambiguous) else found

    def name_is_ambiguous(self, name: str, kind: str) -> bool:
        """Whether bind_name finds no file only because more than one file has the name."""
        return isinstance(self._find_name(name, kind), _Ambiguous)

    def _find_name(self, name: str, kind: str) -> AssetRef | LocalAssetRef | _Ambiguous | None:
        require_asset_kind(kind)
        context = current_asset_folders()
        if context is not None and context.hidden_models:
            with use_asset_folders(replace(context, hidden_models=())):
                ref = self._find_name(name, kind)
            if ref is None or isinstance(ref, _Ambiguous):
                return ref
            return None if model_ref_is_hidden(ref) else ref
        relative_name = "/" in name
        if (
            not name
            or "\\" in name
            or re.match(r"^[A-Za-z]:", name)
            or any(ord(char) < 32 or ord(char) == 127 for char in name)
            or any(part in {"", ".", ".."} for part in name.split("/"))
            or (relative_name and kind not in {"model/text-encoder", "media/model3d"})
        ):
            return None
        matches = {ref.virtual_path: ref for ref in self.model_file_refs(kind) if ref.name == name}
        known = any(
            ref.name == name for ref in self.model_file_refs(kind, include_unavailable=True)
        )
        if known:
            if len(matches) > 1:
                return _AMBIGUOUS
            return next(iter(matches.values()), None)
        for row in self._rows_for_kind(kind):
            try:
                root = row.mount.path.resolve()
                candidates = (root / name,) if relative_name else root.rglob(glob.escape(name))
                paths = [
                    path
                    for path in candidates
                    if (relative_name or path.name == name)
                    and path.is_file()
                    and path.resolve().is_relative_to(root)
                ]
                if not paths:
                    continue
                if len(paths) != 1:
                    return _AMBIGUOUS
                path = paths[0]
            except (OSError, RuntimeError):
                continue
            return self._bind_file(row, path, name)
        return None

    def _bind_file(self, row: _MountRow, path: Path, name: str) -> AssetRef | LocalAssetRef | None:
        if path.name.endswith(":Zone.Identifier"):
            return None
        try:
            root = row.mount.path.resolve()
            if not path.is_file() or not path.resolve(strict=True).is_relative_to(root):
                return None
            relative = path.relative_to(root).as_posix()
        except (OSError, RuntimeError, ValueError):
            return None
        if row.library is not None:
            try:
                ref = row.library.ref(f"mounts/{row.mount.id}/{relative}")
                resolution = row.library.resolve_asset(ref.digest)
                if resolution and resolution.verification and resolution.verification.matches(path):
                    with self._lock:
                        if self._rows.get(row.mount.id) is not row:
                            return None
                    return replace(ref, resolver=self)
            except (AssetError, OSError):
                pass
        if row.local_binding_capability.get("supported") is not True:
            row.local_binding_capability = mount_revision_capability(root)
        require_local_revision(
            row.mount.id,
            row.local_binding_capability,
            self._current_progress(row)
            or f"missingEntryCount={row.missing_entry_count}, state={row.state}",
        )
        try:
            signature = local_file_signature(path.stat(), path)
        except OSError as error:
            require_local_revision(
                row.mount.id,
                {
                    **row.local_binding_capability,
                    "supported": False,
                    "reason": error.strerror or str(error),
                },
                self._current_progress(row) or f"missingEntryCount={row.missing_entry_count}",
            )
            raise
        with self._lock:
            if self._rows.get(row.mount.id) is not row:
                return None
            binding = None
            for candidate, registered in self._local_bindings.items():
                if registered == (row.mount, relative, signature):
                    binding = candidate
                    break
            if binding is None:
                binding = uuid.uuid4().hex
                self._local_bindings[binding] = (row.mount, relative, signature)
        verified = self.reconcile_local(binding)
        if verified is not None:
            return verified
        self.write_snapshot()
        return LocalAssetRef(
            binding, name, signature[0], f"mounts/{row.mount.id}/{relative}", resolver=self
        )

    def resolve_local(self, binding: str) -> tuple[Path, LocalFileSignature] | None:
        with self._lock:
            registered = self._local_bindings.get(binding)
            if registered is None:
                return None
            mount, relative, signature = registered
            row = self._rows.get(mount.id)
            if (
                row is None
                or row.mount is not mount
                or row.local_binding_capability.get("supported") is not True
            ):
                return None
        try:
            root = mount.path.resolve()
            path = root / relative
            if (
                path.resolve().is_relative_to(root)
                and local_file_signature(path.stat(), path) == signature
            ):
                return path, signature
        except OSError:
            pass
        return None

    def reconcile_local(self, binding: str) -> AssetRef | None:
        location = self.resolve_local(binding)
        if location is None:
            return None
        with self._lock:
            registered = self._local_bindings.get(binding)
            if registered is None:
                return None
            mount, relative, _signature = registered
            row = self._rows.get(mount.id)
            library = row.library if row is not None else None
        if library is None:
            return None
        try:
            ref = library.ref(f"mounts/{mount.id}/{relative}")
            resolution = library.resolve_asset(ref.digest)
            if (
                resolution
                and resolution.verification
                and resolution.verification.matches(location[0])
            ):
                return ref
        except (AssetError, OSError):
            pass
        return None

    def resolve_asset(self, digest: str) -> AssetResolution | None:
        with self._lock:
            libraries = [
                cast("LocalAssetLibrary", row.library)
                for row in sorted(
                    (row for row in self._rows.values() if row.library is not None),
                    key=lambda row: (row.mount.priority, row.mount.id),
                )
            ]
        for library in libraries:
            resolution = library.resolve_asset(digest)
            if resolution is not None:
                return resolution
        return self._model_file_resolution(digest)

    def ref(self, virtual_path: str) -> AssetRef:
        """Mint a resolver-bound AssetRef for a currently admitted file."""
        if virtual_path.startswith("model-files/"):
            with self._lock:
                kinds = {selected.kind for selected in self._model_files}
            for kind in kinds:
                for ref in self.model_file_refs(kind):
                    if ref.virtual_path == virtual_path:
                        return ref
            raise AssetError("model file selection is no longer granted")
        parts = virtual_path.split("/", 2)
        if len(parts) < 3 or parts[0] != MOUNT_NAMESPACE:
            raise AssetError(
                f"not a mount virtual path (expected 'mounts/<id>/...'): {virtual_path!r}"
            )
        with self._lock:
            row = self._rows.get(parts[1])
            library = row.library if row is not None else None
        if library is None:
            raise AssetError(
                f"asset {virtual_path!r} is not indexed because its mount is not ready"
            )
        try:
            ref = library.ref(virtual_path)
        except AssetError as exc:
            raise AssetError(f"asset {virtual_path!r} is not indexed yet") from exc
        if row is not None and row.state == "scanning":
            available = len(library.entries())
            with self._lock:
                publish = self._rows.get(parts[1]) is row and available > (row.entry_count or 0)
                if publish:
                    row.entry_count = available
                    self._bump_catalog_locked()
            if publish:
                self.write_snapshot()
        return replace(ref, resolver=self)

    def resolve_location(self, virtual_path: str, digest: str) -> Path | None:
        """Locate the admitted selected file, not another copy of the same digest."""
        parts = virtual_path.split("/", 2)
        context = current_asset_folders()
        if len(parts) != 3 or context is not None and parts[1] not in context.mounts:
            return None
        if parts[0] == "model-files":
            with self._lock:
                selections = self._model_files
            for selected in selections:
                if (
                    selected.ref.virtual_path == virtual_path
                    and selected.ref.digest == digest
                    and any(
                        row.mount.id == selected.mount_id
                        and row.mount.path.resolve() == selected.mount_root
                        for row in self._rows_for_kind(selected.kind)
                    )
                ):
                    resolution = selected.resolve()
                    return resolution.path if resolution is not None else None
            return None
        if parts[0] != MOUNT_NAMESPACE:
            return None
        with self._lock:
            row = self._rows.get(parts[1])
            library = row.library if row is not None else None
        if row is None or library is None:
            return None
        try:
            ref = library.ref(virtual_path)
            path = row.mount.path / parts[2]
            if ref.digest == digest and path.resolve(strict=True).is_relative_to(
                row.mount.path.resolve()
            ):
                return path
        except (AssetError, OSError, RuntimeError):
            pass
        return None

    def ref_path(
        self,
        path: Path,
        mount_ids: Sequence[str],
        *,
        index_file: Callable[[Path, Path, str], None] | None = None,
    ) -> AssetRef | None:
        """Bind exactly one local file under the selected live mount grants."""
        with self._lock:
            rows = [self._rows[mount_id] for mount_id in mount_ids if mount_id in self._rows]
        for row in rows:
            library = row.library
            if library is None or row.state != "ready":
                continue
            try:
                root = row.mount.path.resolve(strict=True)
                lexical_root = row.mount.path.absolute()
                if path.is_relative_to(lexical_root):
                    relative = path.relative_to(lexical_root).as_posix()
                elif path.is_relative_to(root):
                    relative = path.relative_to(root).as_posix()
                else:
                    continue
                selected = path.resolve(strict=True)
                if not selected.is_relative_to(root):
                    return None
            except (OSError, RuntimeError):
                continue
            ref = library.index_file(relative, publish_index=index_file)
            if ref is None:
                return None
            with self._lock:
                if self._rows.get(row.mount.id) is not row:
                    return None
                row.entry_count = len(library.entries())
                row.missing_entry_count = len(library.missing_entries())
                self._bump_catalog_locked(invalidate_sizes=row.mount.id)
            try:
                if path.resolve(strict=True) != selected or not ref.local_path().samefile(selected):
                    return None
            except (AssetError, OSError, RuntimeError):
                return None
            self.write_snapshot()
            return replace(ref, resolver=self)
        return None

    def write_snapshot(self) -> None:
        """Publish granted roots, indexed paths and engine-issued local revisions.

        Unscanned mounts participate only when they carry engine-bound local files.
        Atomic replacement keeps workers from observing a torn snapshot.
        """
        if self._snapshot_path is None:
            return
        with self._lock:
            rows = [
                {
                    "id": row.mount.id,
                    "root": str(row.mount.path),
                    "index": str(row.library.index_path) if row.library is not None else "",
                    "mode": row.mount.mode,
                    "state": row.state,
                    "saveError": row.save_error,
                    "kind": row.kind,
                    "priority": row.mount.priority,
                    "localBindingCapability": row.local_binding_capability,
                    "missingEntryCount": row.missing_entry_count,
                    "scanProgress": str(self._current_progress(row) or row.state),
                    "modelFiles": [
                        selected.to_wire()
                        for selected in self._model_files
                        if selected.mount_id == row.mount.id
                        and selected.kind == row.kind
                        and selected.mount_root == row.mount.path.resolve()
                    ],
                }
                for row in sorted(
                    self._rows.values(),
                    key=lambda row: (row.mount.priority, row.mount.id),
                )
                if row.library is not None
                or any(selected.mount_id == row.mount.id for selected in self._model_files)
                or any(
                    mount is row.mount
                    for mount, _relative, _signature in self._local_bindings.values()
                )
            ]
            local_bindings: dict[str, object] = {}
            for binding, (mount, relative, signature) in self._local_bindings.items():
                location = self.resolve_local(binding)
                if location is None:
                    continue
                verified = self.reconcile_local(binding)
                local_bindings[binding] = {
                    "root": str(mount.path.resolve()),
                    "relative": relative,
                    "signature": signature,
                    **({"verified": verified.to_wire()} if verified else {}),
                }
            serialized = json.dumps(
                {
                    "mounts": rows,
                    "outputMount": self._output_mount,
                    **({"localBindings": local_bindings} if local_bindings else {}),
                },
                indent=1,
            )
            tmp = self._snapshot_path.with_name(
                self._snapshot_path.name + f".tmp-{os.getpid()}-{threading.get_ident()}"
            )
            self._snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(serialized, "utf-8")
            replace_file(tmp, self._snapshot_path, durable=False)


class MountSnapshotResolver:
    """AssetResolver over the engine-published mount snapshot, stdlib-only.

    The worker half of runtime mounts: bound once at type registration,
    it re-checks the snapshot file (mtime+size) on every resolve and
    rebuilds its per-mount :class:`IndexedAssetResolver` chain when the
    engine rewrote it - so a folder granted mid-session materializes in a
    live worker with no restart and no control-channel message. A missing
    or empty snapshot resolves nothing (the engine simply has not scanned
    yet); a mount whose index vanished is skipped, not fatal.
    """

    def __init__(self, snapshot_path: Path | str) -> None:
        self._path = Path(snapshot_path)
        self._lock = threading.Lock()
        self._stamp: tuple[int, int] | None = None
        self._resolvers: list[tuple[str, str, Path, IndexedAssetResolver]] = []
        self._model_files: tuple[ModelFileSelection, ...] = ()
        self._roots: tuple[tuple[str, str, Path], ...] = ()
        self._local_bindings: dict[str, object] = {}
        self._selected_files: dict[str, tuple[str, Path, str, LocalFileSignature]] = {}
        self._mount_status: dict[Path, dict[str, object]] = {}

    def roots_for_kind(self, kind: str) -> tuple[Path, ...]:
        """Authorized directory roots in priority then mount-id order.

        Directory grants do not require a readable file index. Only exact
        kind matches in the current snapshot participate; an empty kind selects
        general-purpose mounts. Nothing is discovered.
        """
        if kind:
            require_asset_kind(kind)
        kind = canonical_asset_kind(kind)
        with self._lock:
            self._refresh_locked()
            roots = [
                (mount_id, root) for mount_id, row_kind, root in self._roots if row_kind == kind
            ]
            context = current_asset_folders()
            if context is None:
                return tuple(root for _, root in roots)
            by_id = dict(roots)
            return tuple(by_id[mount_id] for mount_id in context.mounts if mount_id in by_id)

    def indexed_names_for_kind(self, kind: str) -> tuple[str, ...]:
        """Live directory-index names in grant order, without discovering files.

        Exact-file aliases are not paths beneath the granted tokenizer roots.
        Missing indexes stay empty; callers never fall back to scanning.
        """
        require_asset_kind(kind)
        kind = canonical_asset_kind(kind)
        rows = {
            mount_id: (root, resolver)
            for mount_id, row_kind, root, resolver in self._refresh()
            if row_kind == kind
        }
        context = current_asset_folders()
        order = rows if context is None else context.mounts
        names: dict[str, None] = {}
        for mount_id in order:
            if mount_id not in rows:
                continue
            root, resolver = rows[mount_id]
            for ref in resolver.refs():
                if not model_is_hidden(root / ref.virtual_path, ref.digest):
                    names.setdefault(ref.virtual_path, None)
        return tuple(names)

    def model_file_refs(
        self, kind: str, *, include_unavailable: bool = False
    ) -> tuple[AssetRef, ...]:
        require_asset_kind(kind)
        kind = canonical_asset_kind(kind)
        self._refresh()
        with self._lock:
            selections = self._model_files
        context = current_asset_folders()
        return tuple(
            replace(selected.ref, name=name, resolver=self)
            for selected in selections
            for name in dict.fromkeys((selected.ref.name, *selected.aliases))
            if selected.kind == kind
            and (context is None or selected.mount_id in context.mounts)
            and (
                include_unavailable
                or (
                    not model_is_hidden(selected.root / selected.relative, selected.ref.digest)
                    and selected.resolve() is not None
                )
            )
        )

    def _model_file_resolution(
        self, digest: str, kind: str | None = None
    ) -> AssetResolution | None:
        self._refresh()
        with self._lock:
            selections = self._model_files
        context = current_asset_folders()
        for selected in selections:
            if (
                selected.ref.digest == digest
                and (kind is None or selected.kind == kind)
                and (context is None or selected.mount_id in context.mounts)
                and (resolved := selected.resolve()) is not None
            ):
                return resolved
        return None

    def resolve_location(self, virtual_path: str, digest: str) -> Path | None:
        parts = virtual_path.split("/", 2)
        context = current_asset_folders()
        if len(parts) != 3 or context is not None and parts[1] not in context.mounts:
            return None
        self._refresh()
        if parts[0] == "model-files":
            with self._lock:
                selections = self._model_files
            for selected in selections:
                if selected.ref.virtual_path == virtual_path and selected.ref.digest == digest:
                    resolution = selected.resolve()
                    return resolution.path if resolution is not None else None
            return None
        if parts[0] != MOUNT_NAMESPACE:
            return None
        for mount_id, _kind, root, resolver in self._refresh():
            if mount_id != parts[1]:
                continue
            try:
                if resolver.ref(parts[2]).digest == digest:
                    return root / parts[2]
            except AssetError:
                pass
        return None

    def model_file_hidden(self, path: Path) -> bool:
        if model_is_hidden(path):
            return True
        context = current_asset_folders()
        if context is None or not context.hidden_models:
            return False
        for mount_id, kind, root, resolver in self._refresh():
            if (
                not kind.startswith("model/")
                or mount_id not in context.mounts
                or not path.is_relative_to(root.resolve())
            ):
                continue
            try:
                ref = resolver.ref(path.relative_to(root.resolve()).as_posix())
            except AssetError:
                continue
            if model_is_hidden(path, ref.digest):
                return True
        return False

    def bind_relative_file(
        self, kind: str, root: Path, relative: str, *, require_host_grant: bool = False
    ) -> AssetRef | LocalAssetRef:
        """Bind an indexed file, an engine grant, or an invocation-local member.

        Reusing an engine-issued revision grant lets unindexed files return to
        that engine. Newly selected files without such a grant stay invocation-local.
        """
        kind = canonical_asset_kind(kind)
        if (
            not relative
            or "\\" in relative
            or re.match(r"^[A-Za-z]:", relative)
            or any(part in {"", ".", ".."} for part in relative.split("/"))
            or any(ord(char) < 32 or ord(char) == 127 for char in relative)
        ):
            raise AssetError("selected file requires a safe relative name")
        root = root.resolve()
        if not any(granted.resolve() == root for granted in self.roots_for_kind(kind)):
            raise AssetError("selected file root is not granted for this kind")
        path = root / relative
        if self.model_file_hidden(path):
            raise ModelHidden()
        try:
            if not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
                raise AssetError("selected file is outside its grant or unavailable")
        except (OSError, RuntimeError) as error:
            raise AssetError("selected file is outside its grant or unavailable") from error
        for mount_id, row_kind, row_root, resolver in self._refresh():
            if row_kind == kind and row_root.resolve() == root:
                try:
                    ref = resolver.ref(relative)
                    return replace(ref, virtual_path=f"mounts/{mount_id}/{relative}", resolver=self)
                except AssetError:
                    pass
        with self._lock:
            status = self._mount_status.get(root)
        if status is None:
            raise AssetError("selected file root was revoked")
        capability = cast("dict[str, object]", status["localBindingCapability"])
        progress = (
            status.get("scanProgress")
            or f"missingEntryCount={status.get('missingEntryCount')}, "
            f"state={status.get('state', 'pending')}"
        )
        require_local_revision(str(status["id"]), capability, progress)
        try:
            signature = local_file_signature(path.stat(), path)
        except OSError as error:
            require_local_revision(
                str(status["id"]),
                {**capability, "supported": False, "reason": error.strerror or str(error)},
                progress,
            )
            raise
        with self._lock:
            bindings = tuple(self._local_bindings.items())
        for binding, raw in bindings:
            if not isinstance(raw, dict):
                continue
            entry = cast("dict[str, object]", raw)
            if (
                entry.get("root") == str(root)
                and entry.get("relative") == relative
                and self.resolve_local(binding) == (path, signature)
            ):
                return LocalAssetRef(
                    binding,
                    path.name,
                    signature[0],
                    f"mounts/{status['id']}/{relative}",
                    resolver=self,
                )
        if require_host_grant:
            raise AssetError("selected adjacent resource must be indexed or have a host grant")
        binding = uuid.uuid4().hex
        with self._lock:
            self._selected_files[binding] = (kind, root, relative, signature)
        ref = LocalAssetRef(binding, path.name, signature[0], relative, resolver=self)
        return ref.verified() or ref

    def resolve(self, digest: str) -> Path | None:
        for _mount_id, _kind, _root, resolver in self._refresh():
            path = resolver.resolve(digest)
            if path is not None:
                return path
        resolution = self._model_file_resolution(digest)
        return resolution.path if resolution is not None else None

    def resolve_asset(self, digest: str) -> AssetResolution | None:
        for _mount_id, _kind, _root, resolver in self._refresh():
            resolution = resolver.resolve_asset(digest)
            if resolution is not None:
                return resolution
        return self._model_file_resolution(digest)

    def resolve_local(self, binding: str) -> tuple[Path, LocalFileSignature] | None:
        self._refresh()
        with self._lock:
            selected = self._selected_files.get(binding)
            raw = self._local_bindings.get(binding)
        if selected is not None:
            kind, root, relative, signature = selected
            if not any(granted.resolve() == root for granted in self.roots_for_kind(kind)):
                return None
            with self._lock:
                status = self._mount_status.get(root)
            if status is None:
                return None
            capability = cast("dict[str, object]", status["localBindingCapability"])
            if capability.get("supported") is not True:
                return None
            path = root / relative
            try:
                if (
                    path.resolve(strict=True).is_relative_to(root)
                    and local_file_signature(path.stat(), path) == signature
                ):
                    return path, signature
            except (OSError, RuntimeError):
                pass
            return None
        if not isinstance(raw, dict):
            return None
        entry = cast("dict[str, object]", raw)
        root, relative, signature = entry.get("root"), entry.get("relative"), entry.get("signature")
        if (
            not isinstance(root, str)
            or not isinstance(relative, str)
            or not isinstance(signature, list)
            or len(cast("list[object]", signature)) != (6 if os.name == "nt" else 5)
            or any(type(value) is not int for value in cast("list[object]", signature))
        ):
            return None
        expected = cast("LocalFileSignature", tuple(cast("list[object]", signature)))
        try:
            root_path = Path(root).resolve()
            path = root_path / relative
            if (
                path.resolve().is_relative_to(root_path)
                and local_file_signature(path.stat(), path) == expected
            ):
                return path, expected
        except OSError:
            pass
        return None

    def reconcile_local(self, binding: str) -> AssetRef | None:
        location = self.resolve_local(binding)
        if location is None:
            return None
        with self._lock:
            raw = self._local_bindings.get(binding)
            selected = self._selected_files.get(binding)
        if selected is not None:
            kind, root, relative, signature = selected
            for mount_id, row_kind, row_root, resolver in self._refresh():
                if row_kind != kind or row_root.resolve() != root:
                    continue
                try:
                    ref = resolver.ref(relative)
                    if local_file_signature(location[0].stat(), location[0]) != signature:
                        return None
                    return replace(ref, virtual_path=f"mounts/{mount_id}/{relative}", resolver=self)
                except (AssetError, OSError):
                    return None
        if isinstance(raw, dict):
            verified = cast("dict[str, object]", raw).get("verified")
            if isinstance(verified, dict):
                return AssetRef.from_wire(cast("dict[str, object]", verified), resolver=self)
        return None

    def resolve_for_kind(self, digest: str, kind: str) -> Path | None:
        """Resolve in the first ranked mount carrying ``kind``.

        Model widgets use this instead of the general vault/mount chain so
        an equal digest in a vault or another model category cannot redirect
        execution. Equal content in multiple roots is resolved by the
        snapshot's authoritative priority and mount-id order.
        """
        require_asset_kind(kind)
        kind = canonical_asset_kind(kind)
        for _mount_id, row_kind, _root, resolver in self._refresh():
            if row_kind != kind:
                continue
            path = resolver.resolve(digest)
            if path is not None:
                return path
        resolution = self._model_file_resolution(digest, kind)
        return resolution.path if resolution is not None else None

    def resolve_asset_for_kind(self, digest: str, kind: str) -> AssetResolution | None:
        require_asset_kind(kind)
        kind = canonical_asset_kind(kind)
        for _mount_id, row_kind, _root, resolver in self._refresh():
            if row_kind != kind:
                continue
            resolution = resolver.resolve_asset(digest)
            if resolution is not None:
                return resolution
        return self._model_file_resolution(digest, kind)

    def _refresh(self) -> tuple[tuple[str, str, Path, IndexedAssetResolver], ...]:
        with self._lock:
            self._refresh_locked()
            return tuple(self._resolvers)

    def _refresh_locked(self) -> None:
        try:
            stat = self._path.stat()
            stamp: tuple[int, int] | None = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            stamp = None
        if stamp == self._stamp:
            return
        self._stamp = stamp
        self._resolvers = []
        self._model_files = ()
        self._roots = ()
        self._local_bindings = {}
        self._mount_status = {}
        if stamp is None:
            return
        try:
            with open_read(self._path, encoding="utf-8") as handle:
                loaded: object = json.load(handle)
        except (OSError, ValueError):
            return
        if not isinstance(loaded, dict):
            return
        bindings = cast("dict[str, object]", loaded).get("localBindings")
        if isinstance(bindings, dict):
            self._local_bindings = cast("dict[str, object]", bindings)
        rows = cast("dict[str, object]", loaded).get("mounts")
        if not isinstance(rows, list):
            return
        prepared: list[tuple[int, str, str, str, str]] = []
        for row in cast("list[object]", rows):
            if not isinstance(row, dict):
                continue
            entry = cast("dict[str, object]", row)
            mount_id, root, index, kind, priority = (
                entry.get("id"),
                entry.get("root"),
                entry.get("index"),
                entry.get("kind", ""),
                entry.get("priority", 0),
            )
            if (
                not isinstance(mount_id, str)
                or not isinstance(root, str)
                or not isinstance(index, str)
                or isinstance(priority, bool)
                or not isinstance(priority, int)
            ):
                continue
            if not isinstance(kind, str):
                kind = ""
            kind = canonical_asset_kind(kind)
            capability = entry.get("localBindingCapability")
            self._mount_status[Path(root).resolve()] = {
                **entry,
                "localBindingCapability": capability
                if isinstance(capability, dict)
                else mount_revision_capability(Path(root)),
            }
            model_files = entry.get("modelFiles", [])
            if isinstance(model_files, list):
                for raw in cast("list[object]", model_files):
                    try:
                        selected = ModelFileSelection.from_wire(raw)
                    except (AssetError, ValueError, KeyError, TypeError):
                        continue
                    if (
                        selected.mount_id == mount_id
                        and selected.kind == kind
                        and selected.mount_root == Path(root).resolve()
                    ):
                        self._model_files += (selected,)
            prepared.append((priority, mount_id, kind, root, index))
        ordered = sorted(prepared)
        self._roots = tuple(
            (mount_id, kind, Path(root)) for _, mount_id, kind, root, _ in ordered if root
        )
        for _priority, mount_id, kind, root, index in ordered:
            if not index:
                continue
            try:
                self._resolvers.append(
                    (mount_id, kind, Path(root), IndexedAssetResolver(root, index_path=index))
                )
            except AssetError:
                continue  # index gone since the snapshot: that mount is dark
