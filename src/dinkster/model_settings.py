"""Machine-wide model locations, independent of project libraries and credentials."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import struct
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from dinkster_assets import AssetError, MountDef, MountsError
from dinkster_assets.kind import is_asset_kind
from dinkster_assets.mounts import ModelFileSelection
from dinkster_library import LibraryClient, LibraryError
from dinkster_library.model_folders import MODEL_FOLDER_ALIASES, MODEL_FOLDERS, model_mounts
from dinkster_store.primitives import read_text, replace_file

from .storelock import hold_lock

FOLDER_MODES = frozenset({"always-on", "default-on", "opt-in"})


def filesystem_space(path: Path) -> dict[str, object]:
    """Observe a configured destination's filesystem, without creating missing folders."""
    try:
        resolved = path.resolve()
        for candidate in (resolved, *resolved.parents):
            try:
                device = candidate.stat().st_dev
                identity = f"device:{device}"
                if sys.platform == "win32":
                    import ctypes
                    from ctypes import wintypes

                    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                    kernel.GetDiskFreeSpaceExW.argtypes = (
                        wintypes.LPCWSTR,
                        ctypes.POINTER(ctypes.c_ulonglong),
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                    )
                    kernel.GetDiskFreeSpaceExW.restype = wintypes.BOOL
                    available = ctypes.c_ulonglong()
                    if not kernel.GetDiskFreeSpaceExW(
                        str(candidate), ctypes.byref(available), None, None
                    ):
                        raise ctypes.WinError(ctypes.get_last_error())
                    free = available.value
                else:
                    if sys.platform == "linux":
                        import errno
                        import fcntl

                        descriptor = os.open(candidate, os.O_RDONLY | os.O_DIRECTORY)
                        try:
                            info = bytearray(1024)
                            try:
                                # BTRFS_IOC_FS_INFO identifies the pool, unlike subvolume st_dev.
                                fcntl.ioctl(descriptor, 0x8400941F, info, True)
                            except OSError as error:
                                if error.errno != errno.ENOTTY:
                                    raise
                            else:
                                identity = f"btrfs:{info[16:32].hex()}"
                        finally:
                            os.close(descriptor)
                    free = shutil.disk_usage(candidate).free
            except FileNotFoundError:
                continue
            return {
                "status": "available",
                "filesystem": hashlib.sha256(identity.encode("ascii")).hexdigest(),
                "freeBytes": free,
            }
    except (OSError, RuntimeError):
        pass
    return {"status": "unavailable"}


class ModelSettingsConflict(MountsError):
    """A different project changed shared settings after this edit was opened."""


def folder_children(path: Path) -> dict[str, object]:
    """List one folder's immediate sub-folders with recognised model kinds.

    Reads one level only: links are reported as boundaries and never followed,
    files are skipped, and the read stops after 4096 entries or one second.
    """
    if sys.platform == "win32":
        return _windows_children(path)
    if os.name != "posix":
        return {"status": "unavailable", "reason": "unsupported"}
    rows: list[dict[str, object]] = []
    deadline = time.monotonic() + 1.0
    status = "available"
    descriptor: int | None = None
    try:
        before = path.stat()
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        opened = os.fstat(descriptor)
        if (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
            return {"status": "unavailable", "reason": "changed"}
        with os.scandir(descriptor) as entries:
            for index, entry in enumerate(entries):
                if index >= 4096 or time.monotonic() >= deadline:
                    status = "truncated"
                    break
                try:
                    metadata = entry.stat(follow_symlinks=False)
                except OSError:
                    state = "unavailable"
                else:
                    if stat.S_ISLNK(metadata.st_mode):
                        state = "symlink"
                    elif stat.S_ISDIR(metadata.st_mode):
                        state = "available"
                    else:
                        continue
                kinds = [kind for kind, folder in MODEL_FOLDERS.items() if folder == entry.name]
                if entry.name in MODEL_FOLDER_ALIASES:
                    kinds.append(MODEL_FOLDER_ALIASES[entry.name])
                rows.append({"name": entry.name, "kinds": kinds, "state": state})
        if time.monotonic() >= deadline:
            status = "truncated"
        after = path.stat()
        if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
            return {"status": "unavailable", "reason": "changed"}
    except FileNotFoundError:
        return {"status": "unavailable", "reason": "missing"}
    except PermissionError:
        return {"status": "unavailable", "reason": "permission-denied"}
    except OSError:
        return {"status": "unavailable", "reason": "read-failed"}
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return {"status": status, "entries": sorted(rows, key=lambda row: str(row["name"]))}


def location_path(raw: object) -> Path:
    """The path checks for a model folder an operator names, when added or inspected."""
    if not isinstance(raw, str) or not raw:
        raise ValueError("model location path must not be empty")
    if "\0" in raw:
        raise ValueError("model location path must not contain a NUL character")
    try:
        path = Path(raw).expanduser()
    except RuntimeError:
        raise ValueError("model location path must be absolute") from None
    if not path.is_absolute():
        raise ValueError("model location path must be absolute")
    return path


def _windows_children(path: Path) -> dict[str, object]:
    import ctypes
    from ctypes import wintypes

    kernel: Any = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetFileInformationByHandleEx.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    handles: list[Any] = []
    rows: list[dict[str, object]] = []
    deadline = time.monotonic() + 1.0
    count = 0
    try:
        # Deny renames and reject reparses from the volume down before enumerating.
        for part in (*reversed(path.parents), path):
            if time.monotonic() >= deadline:
                return {"status": "truncated", "entries": []}
            handle = kernel.CreateFileW(str(part), 0x81, 3, None, 3, 0x02200000, None)
            if handle == ctypes.c_void_p(-1).value:
                raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())  # noqa: B009
            handles.append(handle)
            attributes = ctypes.create_string_buffer(8)
            if not kernel.GetFileInformationByHandleEx(handle, 9, attributes, len(attributes)):
                raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())  # noqa: B009
            flags = struct.unpack_from("=I", attributes.raw)[0]
            if flags & 0x400 or not flags & 0x10:
                return {"status": "unavailable", "reason": "changed"}
        restart = True
        while time.monotonic() < deadline:
            buffer = ctypes.create_string_buffer(65536)
            if not kernel.GetFileInformationByHandleEx(
                handles[-1], 15 if restart else 14, buffer, len(buffer)
            ):
                error = getattr(ctypes, "get_last_error")()  # noqa: B009
                if error == 18:  # ERROR_NO_MORE_FILES
                    return {
                        "status": "available",
                        "entries": sorted(rows, key=lambda row: str(row["name"])),
                    }
                raise getattr(ctypes, "WinError")(error)  # noqa: B009
            restart = False
            data = buffer.raw
            offset = 0
            while True:
                if count >= 4096 or time.monotonic() >= deadline:
                    return {
                        "status": "truncated",
                        "entries": sorted(rows, key=lambda row: str(row["name"])),
                    }
                following = struct.unpack_from("=I", data, offset)[0]
                flags, length = struct.unpack_from("=II", data, offset + 56)
                if length % 2 or offset + 68 + length > len(data):
                    raise OSError("invalid Windows directory entry")
                name = data[offset + 68 : offset + 68 + length].decode("utf-16-le", "surrogatepass")
                count += 1
                if name not in {".", ".."}:
                    if not name or "/" in name or "\\" in name or "\x00" in name:
                        raise OSError("invalid Windows directory entry name")
                    if flags & 0x400 or flags & 0x10:
                        kinds = [kind for kind, folder in MODEL_FOLDERS.items() if folder == name]
                        if name in MODEL_FOLDER_ALIASES:
                            kinds.append(MODEL_FOLDER_ALIASES[name])
                        rows.append(
                            {
                                "name": name,
                                "kinds": kinds,
                                "state": "symlink" if flags & 0x400 else "available",
                            }
                        )
                if not following:
                    break
                if following % 8 or following < 68 + length or offset + following + 68 > len(data):
                    raise OSError("invalid Windows directory entry offset")
                offset += following
        return {"status": "truncated", "entries": sorted(rows, key=lambda row: str(row["name"]))}
    except OSError as error:
        code = getattr(error, "winerror", None)
        reason = (
            "missing" if code in {2, 3} else "permission-denied" if code == 5 else "read-failed"
        )
        return {"status": "unavailable", "reason": reason}
    finally:
        for handle in reversed(handles):
            kernel.CloseHandle(handle)


@dataclass(frozen=True)
class ModelLocation:
    id: str
    path: Path
    mode: str
    visibility: str = "default-on"
    kind: str = ""

    def children(self) -> dict[str, object]:
        """Observe one level only; child links remain untraversed boundaries."""
        return folder_children(self.path)

    def mounts(self, priority: int, *, include_absent: bool = False) -> tuple[MountDef, ...]:
        try:
            return tuple(
                MountDef(identifier, path, self.mode, priority=priority + offset, kind=kind)
                for identifier, path, kind, offset in model_mounts(
                    self.id, self.path, self.kind, include_absent=include_absent
                )
            )
        except LibraryError as error:
            raise MountsError(str(error)) from None


@dataclass(frozen=True)
class ModelSettings:
    locations: tuple[ModelLocation, ...]
    download_location: str | None
    library: LibraryClient | None = field(default=None, compare=False, repr=False)
    _shared_revision: int | None = field(default=None, compare=False, repr=False)
    read_folders_while_running: bool = field(default=False, compare=False)
    _legacy_document: str | None = field(default=None, compare=False, repr=False)

    @staticmethod
    def _shared(library: LibraryClient, **changes: object) -> dict[str, object]:
        try:
            if "folders.models" not in cast("list[str]", library.hello["capabilities"]):
                raise LibraryError("api", "library helper does not support account model settings")
            return cast(
                "dict[str, object]",
                library.call(
                    "folders.models.patch" if changes else "folders.models.get", **changes
                )["folders"],
            )
        except LibraryError as exc:
            error = ModelSettingsConflict if exc.code == "stale" else MountsError
            raise error(str(exc)) from exc

    @staticmethod
    def path() -> Path:
        return (
            Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
            / "model-settings.json"
        )

    @classmethod
    def load(cls, library: LibraryClient | None = None) -> ModelSettings:
        if library is not None:
            record = cls._shared(library)
            values = cast("dict[str, object]", record["values"])
            if "locations" not in values:
                result = cls(
                    (ModelLocation("models", Path.home() / "Dinkster" / "Models", "readwrite"),),
                    "models",
                    read_folders_while_running=values.get("readFoldersWhileRunning", False) is True,
                )
            else:
                try:
                    locations = values["locations"]
                    if not isinstance(locations, dict):
                        raise ValueError("model locations must be an object")
                    rows = cast("dict[str, object]", locations)
                    order = values.get("order", list(rows))
                    if (
                        not isinstance(order, list)
                        or any(not isinstance(key, str) for key in cast("list[object]", order))
                        or len(order) != len(rows)
                        or set(cast("list[str]", order)) != set(rows)
                    ):
                        raise ValueError("model location order must contain every location once")
                    projected: list[dict[str, object]] = []
                    for key in cast("list[str]", order):
                        row = rows[key]
                        if not isinstance(row, dict):
                            raise ValueError("model location must be an object")
                        projected.append(
                            {
                                "id": key,
                                **{
                                    name: value
                                    for name, value in cast("dict[str, object]", row).items()
                                    if name in {"path", "mode", "visibility", "kind"}
                                },
                            }
                        )
                    result = cls.from_wire(
                        {
                            "version": 1,
                            "locations": projected,
                            "downloadLocation": values.get("downloadLocation"),
                            "readFoldersWhileRunning": values.get("readFoldersWhileRunning", False),
                        }
                    )
                except (TypeError, ValueError) as exc:
                    raise MountsError(f"invalid shared model settings: {exc}") from exc
            return replace(result, library=library, _shared_revision=cast(int, record["revision"]))
        with hold_lock(cls.path().with_suffix(".lock"), timeout=5):
            return cls._load_legacy()

    @classmethod
    def _load_legacy(cls) -> ModelSettings:
        settings = cls.path()
        if any(
            settings.with_name(name).exists()
            for name in ("model-settings.sqlite", "model-settings-migration.json")
        ):
            raise MountsError(
                "account model settings require a library helper; JSON writes refused"
            )
        if not settings.exists():
            settings.parent.mkdir(parents=True, exist_ok=True)
            default = cls(
                (ModelLocation("models", Path.home() / "Dinkster" / "Models", "readwrite"),),
                "models",
            )
            descriptor, temporary = tempfile.mkstemp(prefix=".model-settings-", dir=settings.parent)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                    json.dump(default.to_wire(), output, indent=2)
                    output.flush()
                    os.fsync(output.fileno())
                try:
                    os.link(temporary, settings)
                except FileExistsError:
                    pass
            finally:
                Path(temporary).unlink(missing_ok=True)
        try:
            document = read_text(settings, "utf-8")
            return replace(cls.from_wire(json.loads(document)), _legacy_document=document)
        except (OSError, ValueError) as exc:
            raise MountsError(f"cannot load shared model settings: {exc}") from exc

    @classmethod
    def from_wire(cls, raw: object) -> ModelSettings:
        try:
            if not isinstance(raw, dict) or set(raw) - {"readFoldersWhileRunning"} != {
                "version",
                "downloadLocation",
                "locations",
            }:
                raise ValueError("expected version, downloadLocation and locations")
            data = cast("dict[str, object]", raw)
            rows = data["locations"]
            if (
                type(data["version"]) is not int
                or data["version"] != 1
                or not isinstance(rows, list)
            ):
                raise ValueError("expected version 1 model locations")
            download_location = data["downloadLocation"]
            if download_location is not None and not isinstance(download_location, str):
                raise ValueError("expected a default download location id or null")
            read_while_running = data.get("readFoldersWhileRunning", False)
            if not isinstance(read_while_running, bool):
                raise ValueError("readFoldersWhileRunning must be a boolean")
            locations: list[ModelLocation] = []
            for item in cast("list[object]", rows):
                if not isinstance(item, dict) or set(item) - {
                    "id",
                    "path",
                    "mode",
                    "visibility",
                    "kind",
                }:
                    raise ValueError("expected model location fields")
                row = cast("dict[str, object]", item)
                location, root, mode = row["id"], row["path"], row["mode"]
                visibility, kind = row.get("visibility", "default-on"), row.get("kind", "")
                if not all(
                    isinstance(value, str) for value in (location, root, mode, visibility, kind)
                ):
                    raise ValueError("model location fields must be strings")
                root = location_path(root)
                if visibility not in FOLDER_MODES:
                    raise ValueError(
                        "model folder visibility must be always-on, default-on or opt-in"
                    )
                kind = cast("str", kind)
                if kind and (not kind.startswith("model/") or not is_asset_kind(kind)):
                    raise ValueError("model location kind must be a valid model kind")
                locations.append(
                    ModelLocation(
                        cast("str", location),
                        root,
                        cast("str", mode),
                        cast("str", visibility),
                        cast("str", kind),
                    )
                )
            result = cls(
                tuple(locations), download_location, read_folders_while_running=read_while_running
            )
            mounts = result.mounts(include_absent=True)
            if len({mount.id for mount in mounts}) != len(mounts):
                raise ValueError("duplicate model location ids")
            if len({location.id for location in locations}) != len(locations):
                raise ValueError("duplicate model location ids")
            if len({location.path.resolve() for location in locations}) != len(locations):
                raise ValueError("duplicate model location paths")
            writable = {row.id for row in locations if row.mode == "readwrite"}
            if download_location not in writable and (writable or download_location is not None):
                raise ValueError("default download location must name a writable model location")
            return result
        except (OSError, ValueError, KeyError) as exc:
            raise MountsError(f"invalid shared model settings: {exc}") from exc

    def to_wire(self) -> dict[str, object]:
        return {
            "version": 1,
            "downloadLocation": self.download_location,
            **({"readFoldersWhileRunning": True} if self.read_folders_while_running else {}),
            "locations": [
                {
                    "id": location.id,
                    "path": str(location.path),
                    "mode": location.mode,
                    "visibility": location.visibility,
                    **({"kind": location.kind} if location.kind else {}),
                }
                for location in self.locations
            ],
        }

    @property
    def revision(self) -> str:
        if self._shared_revision is not None:
            return f"shared:{self._shared_revision}"
        return hashlib.sha256(json.dumps(self.to_wire(), sort_keys=True).encode()).hexdigest()

    def is_current(self) -> bool:
        """Check saved authority without expanding grants or enumerating model roots."""
        if self.library is not None:
            return self._shared(self.library)["revision"] == self._shared_revision
        settings = self.path()
        try:
            if any(
                settings.with_name(name).exists()
                for name in ("model-settings.sqlite", "model-settings-migration.json")
            ):
                return False
            return self._legacy_document is not None and (
                read_text(settings, "utf-8") == self._legacy_document
            )
        except (OSError, UnicodeError):
            return False

    def save(self, expected_revision: str) -> None:
        if self.library is not None:
            current = self.load(self.library)
            if current.revision != expected_revision:
                raise ModelSettingsConflict("model settings changed; refresh before saving")
            self.prepare()
            locations = {
                str(row["id"]): {key: value for key, value in row.items() if key != "id"}
                for row in cast("list[dict[str, object]]", self.to_wire()["locations"])
            }
            removed = [
                ["locations", row.id] for row in current.locations if row.id not in locations
            ]
            removed.extend(["locations", row.id, "kind"] for row in self.locations if not row.kind)
            self._shared(
                self.library,
                revision=current._shared_revision,
                patch={
                    "locations": locations,
                    "order": list(locations),
                    "downloadLocation": self.download_location,
                    "readFoldersWhileRunning": self.read_folders_while_running,
                },
                remove=removed,
            )
            return
        settings = self.path()
        with hold_lock(settings.with_suffix(".lock"), timeout=5):
            if self._load_legacy().revision != expected_revision:
                raise ModelSettingsConflict("model settings changed; refresh before saving")
            self.prepare()
            descriptor, temporary = tempfile.mkstemp(prefix=".model-settings-", dir=settings.parent)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                    json.dump(self.to_wire(), output, indent=2)
                    output.write("\n")
                    output.flush()
                    os.fsync(output.fileno())
                replace_file(Path(temporary), settings, durable=False)
            finally:
                Path(temporary).unlink(missing_ok=True)

    def file_selections(self) -> tuple[ModelFileSelection, ...]:
        """Read engine-established file authority, never imported provenance."""
        if self.library is not None:
            values = cast("dict[str, object]", self._shared(self.library)["values"])
            rows = values.get("files", {})
            if not isinstance(rows, dict):
                raise MountsError("invalid shared model file selections")
            raw: object = list(cast("dict[str, object]", rows).values())
        else:
            path = self.path().with_name("model-file-selections.json")
            try:
                raw = json.loads(read_text(path, "utf-8"))
            except (OSError, ValueError):
                return ()
        if not isinstance(raw, list):
            return ()
        selected: list[ModelFileSelection] = []
        for row in cast("list[object]", raw):
            try:
                entry = ModelFileSelection.from_wire(row)
            except (AssetError, KeyError, TypeError, ValueError):
                continue
            if any(
                location.path.resolve() == entry.root
                and any(
                    mount.id == entry.mount_id
                    and mount.path.resolve() == entry.mount_root
                    and mount.kind == entry.kind
                    for mount in location.mounts(0)
                )
                for location in self.locations
            ):
                selected.append(entry)
        return tuple(selected)

    def remember_file_selection(self, selected: ModelFileSelection) -> None:
        if self.library is not None:
            current = self.load(self.library)
            if current.to_wire() != self.to_wire() or selected.resolve() is None:
                raise ModelSettingsConflict("model location or selected file changed")
            prior = next(
                (
                    row
                    for row in current.file_selections()
                    if row.ref.virtual_path == selected.ref.virtual_path
                ),
                None,
            )
            if prior is not None and prior.ref.digest == selected.ref.digest:
                selected = replace(
                    selected, aliases=tuple(dict.fromkeys((*prior.aliases, *selected.aliases)))
                )
            self._shared(
                self.library,
                revision=current._shared_revision,
                patch={"files": {selected.ref.virtual_path: selected.to_wire()}},
            )
            return
        path = self.path().with_name("model-file-selections.json")
        with hold_lock(self.path().with_suffix(".lock"), timeout=5):
            current = self._load_legacy()
            if current.revision != self.revision or selected.resolve() is None:
                raise ModelSettingsConflict("model location or selected file changed")
            rows = {row.ref.virtual_path: row for row in current.file_selections()}
            prior = rows.get(selected.ref.virtual_path)
            if prior is not None and prior.ref.digest == selected.ref.digest:
                selected = replace(
                    selected, aliases=tuple(dict.fromkeys((*prior.aliases, *selected.aliases)))
                )
            rows[selected.ref.virtual_path] = selected
            descriptor, temporary = tempfile.mkstemp(prefix=".model-files-", dir=path.parent)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                    json.dump([row.to_wire() for row in rows.values()], output)
                    output.flush()
                    os.fsync(output.fileno())
                replace_file(Path(temporary), path, durable=False)
            finally:
                Path(temporary).unlink(missing_ok=True)

    def mounts(self, *, include_absent: bool = False) -> tuple[MountDef, ...]:
        return tuple(
            mount
            for index, location in enumerate(self.locations)
            for mount in location.mounts(
                0 if location.id == self.download_location else 2 * (index + 1),
                include_absent=include_absent,
            )
        )

    def folder_modes(self) -> dict[str, str]:
        return {
            mount.id: location.visibility
            for location in self.locations
            for mount in location.mounts(0)
        }

    def prepare(self) -> tuple[MountDef, ...]:
        for location in self.locations:
            if location.kind and location.mode == "read":
                continue
            for mount in location.mounts(0, include_absent=True):
                try:
                    mount.path.mkdir(parents=location.mode == "readwrite", exist_ok=True)
                except OSError:
                    # Missing optional kinds stay absent; existing failures remain scannable.
                    pass
        return self.mounts()
