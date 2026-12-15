"""AssetWriter: the one gate through which node output bytes reach disk.

Writes are scoped by MOUNTS, never by paths (DESIGN 3.12 extension): a
node hands the writer a :class:`SaveTarget` (mount id + relative prefix)
and bytes; the writer checks the mount is currently granted readwrite,
derives a safe location under its root, lands the file atomically with a
collision-free counter name, and returns an :class:`AssetRef` - digest
identity, virtual path, no host path. Everything ComfyUI's save path got
wrong is structural here: no traversal (the prefix grammar cannot express
it), no symlink escape (resolved containment is checked), no torn files
(same-directory temp + atomic link), no counter races (names are published
with no-replace link semantics, which are atomic across processes).

Authority comes from a :class:`MountWriteAuthority`. Workers use
:class:`MountSnapshotWriter` over the engine-published snapshot file
(``DINKSTER_MOUNTS_SNAPSHOT``), re-read per save: a mount granted mid-session
becomes writable in a live worker with no restart, and the very next save
to a revoked mount goes to the default output mount. The engine side can pass a
:class:`MountTable` method directly.

Every landed file is recorded in the writes sidecar (library.py), so its
digest resolves immediately - the engine can stream it to a client before
any rescan of the mount.
"""

from __future__ import annotations

import errno
import hashlib
import importlib
import json
import logging
import os
import re
import stat
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from dinkster_values import MEBIBYTE
from dinkster_values.asset_folders import current_asset_folders

from .file3d import validate_resource_name
from .identity import DIGEST_PREFIX, AssetError, new_hasher, require_digest
from .integrity import digest_file_with_record, verification_record_for_publication
from .library import INDEX_NAME, append_write_record, load_write_records
from .model import AssetRef, model_is_hidden
from .mounts import MOUNT_NAMESPACE, ModelFileSelection
from .privacy import SecretOutputStream, check_secret_text
from .revision import open_local_file, windows_file_revision
from .save_target import SaveTarget, coerce_save_target

__all__ = ["AssetWriter", "MountSnapshotWriter", "MountWriteAuthority"]

_SUFFIX_RE = re.compile(r"^_?\.[A-Za-z0-9][A-Za-z0-9.]*$")
_WRITER_PATH_LOCKS_GUARD = threading.Lock()
_WRITER_PATH_LOCKS: dict[str, threading.RLock] = {}
_log = logging.getLogger("dinkster.assets")


def _mount(target: SaveTarget) -> str:
    # Save paths resolve a missing mount and named-file paths refuse one
    # before any of these internals run.
    if target.mount is None:
        raise AssetError("save target names no mount")
    return target.mount


class _BoundedWriteStream:
    def __init__(self, inner: BinaryIO, limit: int) -> None:
        self._inner = inner
        self._limit = limit

    def write(self, data: bytes | bytearray | memoryview) -> int:
        pos = self._inner.tell()
        if pos + len(data) > self._limit:
            raise AssetError("save source exceeds limit")
        return self._inner.write(data)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        return self._inner.seek(offset, whence)

    def tell(self) -> int:
        return self._inner.tell()

    def flush(self) -> None:
        self._inner.flush()

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True


class _Fcntl(Protocol):
    LOCK_EX: int
    LOCK_UN: int

    def flock(self, fd: int, operation: int, /) -> None: ...


class _Msvcrt(Protocol):
    LK_NBLCK: int
    LK_UNLCK: int

    def locking(self, fd: int, mode: int, nbytes: int, /) -> None: ...

    def open_osfhandle(self, handle: int, flags: int, /) -> int: ...


class MountWriteAuthority(Protocol):
    """Where mount ids become writable roots. Raises AssetError for an
    unknown, revoked, not-ready, or read-only mount - the refusal carries
    the reason, never a silent fallback directory."""

    def writable_root(self, mount_id: str) -> Path: ...


class MountSnapshotWriter:
    """Write authority over the engine-published mount snapshot.

    Stdlib-only and stateless: the snapshot is re-read on every call, so
    grants and revokes made while this process runs apply to the next
    save with no restart and no control-channel message (the same
    contract MountSnapshotResolver gives reads). Catalog presence does not
    grant write readiness: failed destinations and active non-model scans
    refuse even when previously indexed files remain readable."""

    def __init__(self, snapshot_path: Path | str) -> None:
        self._path = Path(snapshot_path)

    def writable_root(self, mount_id: str) -> Path:
        return Path(cast("str", self._writable_mount(mount_id)["root"]))

    def publication_record(self, mount_id: str, relative: str) -> dict[str, object] | None:
        """Find writer evidence before or after its absorption into the mount index."""
        mount = self._writable_mount(mount_id)
        root = Path(cast("str", mount["root"]))
        record = load_write_records(root).get(relative)
        if record is not None:
            return record
        index = mount.get("index", str(root / INDEX_NAME))
        if not isinstance(index, str):
            raise AssetError("mount index must be a path")
        try:
            loaded: object = json.loads(Path(index).read_text("utf-8"))
        except (OSError, ValueError):
            return None
        row = cast("dict[str, object]", loaded).get(relative) if isinstance(loaded, dict) else None
        return cast("dict[str, object]", row) if isinstance(row, dict) else None

    def has_mount(self, mount_id: str) -> bool:
        """Whether the engine published this mount, whatever its mode."""
        return any(entry.get("id") == mount_id for entry in self._rows())

    def _rows(self) -> list[dict[str, object]]:
        try:
            loaded: object = json.loads(self._path.read_text("utf-8"))
        except (OSError, ValueError):
            raise AssetError(
                f"no readable mounts snapshot at {self._path}; this process "
                "has no filesystem write grants"
            ) from None
        rows: object = (
            cast("dict[str, object]", loaded).get("mounts") if isinstance(loaded, dict) else None
        )
        if not isinstance(rows, list):
            raise AssetError(f"malformed mounts snapshot at {self._path}")
        return [
            cast("dict[str, object]", row)
            for row in cast("list[object]", rows)
            if isinstance(row, dict)
        ]

    def _writable_mount(self, mount_id: str) -> dict[str, object]:
        for entry in self._rows():
            if entry.get("id") != mount_id:
                continue
            root = entry.get("root")
            if not isinstance(root, str):
                continue
            if entry.get("mode") != "readwrite":
                raise AssetError(
                    f"mount {mount_id!r} is granted read-only; saving needs a readwrite mount"
                )
            if entry.get("saveError"):
                raise AssetError(str(entry["saveError"]))
            state = entry.get("state", "ready")
            if state not in {"ready", "pending"} and not (
                str(entry.get("kind", "")).startswith("model/") and state == "scanning"
            ):
                raise AssetError(f"mount {mount_id!r} is not ready (state {state!r})")
            return entry
        raise AssetError(
            f"no ready mount {mount_id!r}: it was never granted, was "
            "revoked, or has not finished scanning"
        )

    def output_mount(self) -> str:
        context = current_asset_folders()
        if context is not None:
            if context.output_mount is None:
                raise AssetError("no default output mount is configured for this project")
            return context.output_mount
        try:
            loaded: object = json.loads(self._path.read_text("utf-8"))
        except (OSError, ValueError):
            raise AssetError(f"no readable mounts snapshot at {self._path}") from None
        selected = (
            cast("dict[str, object]", loaded).get("outputMount")
            if isinstance(loaded, dict)
            else None
        )
        if not isinstance(selected, str) or not selected:
            raise AssetError("no default output mount is configured")
        return selected


class AssetWriter:
    """Save bytes into a readwrite mount and get back an AssetRef."""

    def __init__(self, authority: MountWriteAuthority) -> None:
        self._authority = authority
        self._warned_missing: set[str] = set()

    def output_target(
        self,
        prefix: str,
        mount: str | None = None,
        *,
        image_width: int = 0,
        image_height: int = 0,
    ) -> dict[str, str]:
        """Combine separate node inputs without resolving a host path or granting writes."""
        if mount is None:
            if not isinstance(self._authority, MountSnapshotWriter):
                raise AssetError("default output selection requires a mounts snapshot")
            mount = self._authority.output_mount()
        if "%" in prefix:
            now = time.localtime()
            variables = {
                "width": str(image_width),
                "height": str(image_height),
                "year": str(now.tm_year),
                "month": f"{now.tm_mon:02}",
                "day": f"{now.tm_mday:02}",
                "hour": f"{now.tm_hour:02}",
                "minute": f"{now.tm_min:02}",
                "second": f"{now.tm_sec:02}",
            }
            for name, value in variables.items():
                prefix = prefix.replace(f"%{name}%", value)
        return {"mount": mount, "prefix": prefix}

    def save_bytes(
        self,
        target: object,
        data: bytes,
        *,
        suffix: str,
        media_type: str = "application/octet-stream",
    ) -> AssetRef:
        """Land ``data`` under ``target`` as ``<stem>_<NNNNN><suffix>``.

        ``target`` is a SaveTarget or its wire mapping. ``suffix`` is the
        node-owned extension (".png"); the caller decided the encoding, so
        the caller names it. Returns the ref whose digest resolves
        immediately (writes sidecar) wherever this mount is readable."""
        import io

        return self.save_stream(
            target, io.BytesIO(data), suffix=suffix, media_type=media_type, limit=len(data)
        )

    def save_stream(
        self,
        target: object,
        source: BinaryIO,
        *,
        suffix: str,
        media_type: str = "application/octet-stream",
        limit: int,
        counter_position: str = "after the name",
        counter_digits: int = 5,
    ) -> AssetRef:
        """Boundedly copy a held seekable source and atomically publish it."""
        if counter_position not in {"after the name", "before the name"}:
            raise AssetError("counter position must be before or after the name")
        if type(counter_digits) is not int or not 1 <= counter_digits <= 12:
            raise AssetError("counter digits must be between 1 and 12")
        parsed = self._validated_target(target, suffix, limit)
        _, folder = self._writable_folder(parsed)
        with self._directory_claim(folder):
            ref, _ = self._write_stream(
                parsed,
                source,
                suffix=suffix,
                media_type=media_type,
                limit=limit,
                counter_position=counter_position,
                counter_digits=counter_digits,
            )
        return ref

    def save_named_stream(
        self,
        target: object,
        source: BinaryIO,
        *,
        media_type: str = "application/octet-stream",
        limit: int,
        before_publish: Callable[[AssetRef], None] | None = None,
    ) -> AssetRef:
        """Import bytes under the target's full filename, numbering collisions only."""
        parsed = self._validated_named_target(target, limit)
        suffix = Path(parsed.stem).suffix
        named = SaveTarget(
            parsed.mount, parsed.prefix.removesuffix(suffix) if suffix else parsed.prefix
        )
        root, folder = self._writable_folder(named)
        with self._directory_claim(folder):
            ref, _ = self._write_stream(
                named,
                source,
                suffix=suffix,
                media_type=media_type,
                limit=limit,
                expected_root=root,
                prefer_exact_name=True,
                before_publish=before_publish,
            )
        return ref

    def find_identical(
        self, target: object, digest: str, *, size: int, media_type: str
    ) -> AssetRef | None:
        """The file already in the target's folder whose bytes have this digest."""
        require_digest(digest)
        parsed = self._validated_named_target(target, size)
        root = self._authority.writable_root(_mount(parsed))
        folder = root.joinpath(*Path(parsed.subfolder).parts)
        if not folder.is_dir():
            return None
        self._require_contained(root, folder, parsed)
        for path in sorted(folder.iterdir()):
            if path.name.startswith(".") or path.is_symlink() or not path.is_file():
                continue
            try:
                if path.stat().st_size != size or digest_file_with_record(path)[0] != digest:
                    continue
            except (AssetError, OSError):
                continue
            return AssetRef(
                digest,
                path.name,
                size,
                media_type,
                f"{MOUNT_NAMESPACE}/{parsed.mount}/{path.relative_to(root).as_posix()}",
            )
        return None

    def save_model_stream(
        self,
        target: object,
        source: BinaryIO,
        *,
        sha256: str,
        size: int,
        digest: str | None = None,
        before_publish: Callable[[AssetRef], None] | None = None,
        progress: Callable[[str, int], None] | None = None,
    ) -> AssetRef:
        """Verify a provider stream and publish its filename without overwriting bytes."""
        if re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
            raise AssetError("model download requires a full SHA-256")
        if digest is not None:
            require_digest(digest)
        parsed = self._validated_named_target(target, size)
        root, folder = self._writable_folder(parsed)
        with self._directory_claim(folder):
            ref, _ = self._write_stream(
                parsed,
                source,
                suffix="",
                media_type="application/octet-stream",
                limit=size,
                expected_root=root,
                expected_sha256=sha256,
                expected_digest=digest or "",
                before_publish=before_publish,
                progress=progress,
            )
        return ref

    @staticmethod
    def _validated_named_target(target: object, limit: int) -> SaveTarget:
        if type(limit) is not int or limit < 0:
            raise AssetError("limit must be a non-negative integer")
        parsed = coerce_save_target(target)
        if parsed.mount is None:
            raise AssetError("import and model targets must name a mount")
        reserved = {"con", "prn", "aux", "nul"} | {
            f"{prefix}{index}" for prefix in ("com", "lpt") for index in range(1, 10)
        }
        for segment in parsed.prefix.split("/"):
            if (
                len(segment) > 255
                or segment.endswith((".", " "))
                or segment.casefold().startswith(".dinkster-")
                or segment.split(".", 1)[0].casefold() in reserved
                or any(ord(character) < 32 or character in '<>:"|?*\x7f' for character in segment)
            ):
                raise AssetError("import target must use portable folder and file names")
        return parsed

    def save_named_streams(
        self,
        target: object,
        sources: Mapping[str, BinaryIO],
        *,
        limit: int,
        media_types: Mapping[str, str] | None = None,
    ) -> dict[str, AssetRef]:
        """Keep related relative filenames together in one collision-free export directory.

        Validate the entire name set before writing. A later stream failure returns
        no group result; already published members remain complete and resolvable.
        """
        parsed = self._validated_named_target(target, limit)
        sources = dict(sources)
        if not sources:
            raise AssetError("named stream exports require at least one file")
        canonical: dict[str, str] = {}
        files: set[str] = set()
        folders: set[str] = set()
        for name in sources:
            validate_resource_name(name)
            self._validated_named_target(SaveTarget(parsed.mount, name), limit)
            parts = name.split("/")
            for index in range(1, len(parts) + 1):
                path = "/".join(parts[:index])
                folded = path.casefold()
                if folded in canonical and canonical[folded] != path:
                    raise AssetError("named stream exports contain case-insensitive collisions")
                canonical[folded] = path
                (files if index == len(parts) else folders).add(folded)
        if files & folders:
            raise AssetError("named stream exports contain file and directory collisions")
        root, folder = self._writable_folder(parsed)
        with self._directory_claim(folder):
            counter = self._next_counter(folder, parsed.stem)
            while True:
                export = folder / f"{parsed.stem}_{counter:05d}"
                self._require_contained(root, folder, parsed)
                if self._authority.writable_root(_mount(parsed)).resolve() != root.resolve():
                    raise AssetError("export mount changed its root before allocation")
                try:
                    export.mkdir()
                except FileExistsError:
                    counter += 1
                else:
                    break
            refs: dict[str, AssetRef] = {}
            for name, source in sources.items():
                member = SaveTarget(parsed.mount, f"{export.relative_to(root).as_posix()}/{name}")
                ref, _ = self._write_stream(
                    member,
                    source,
                    suffix="",
                    media_type=(media_types or {}).get(name, "application/octet-stream"),
                    limit=limit,
                    expected_root=root,
                    prefer_exact_name=True,
                    strict_counter=True,
                )
                refs[name] = ref
        return refs

    def reuse_model(
        self,
        target: SaveTarget,
        *,
        sha256: str,
        size: int,
        digest: str | None = None,
        before_publish: Callable[[AssetRef], None],
        progress: Callable[[str, int], None] | None = None,
        search_root: Path | None = None,
        kind: str = "",
        admit_file: Callable[[ModelFileSelection], None] | None = None,
    ) -> AssetRef | None:
        """Verify existing files without widening the destination mount's authority."""
        if re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
            raise AssetError("model reuse requires a full SHA-256")
        if digest is not None:
            require_digest(digest)
        parsed = self._validated_named_target(target, size)
        root, _ = self._writable_folder(parsed)
        root = root.resolve()
        scan_root = search_root.resolve() if search_root is not None else root
        if not root.is_relative_to(scan_root):
            raise AssetError("model reuse root does not contain the selected category")
        if scan_root != root and (admit_file is None or not kind.startswith("model/")):
            raise AssetError("model location reuse requires exact-file admission")
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
        if os.name != "nt":
            fields += ("st_ctime_ns",)
        for folder, subfolders, names in os.walk(scan_root, followlinks=False):
            subfolders[:] = [name for name in subfolders if not name.startswith(".dinkster-")]
            for name in names:
                if progress is not None:
                    progress("checking-existing", 0)
                path = Path(folder) / name
                if (
                    name.startswith(".dinkster-")
                    or path.is_symlink()
                    or model_is_hidden(path, digest or "")
                ):
                    continue
                relative = path.relative_to(scan_root).as_posix()
                candidate = SaveTarget(parsed.mount, relative)
                try:
                    self._require_contained(scan_root, path, candidate)
                    initial = path.stat()
                    if not stat.S_ISREG(initial.st_mode) or initial.st_size != size:
                        continue
                    with open_local_file(path) as handle:
                        before = os.fstat(handle.fileno())
                        revision = windows_file_revision(handle.fileno()) if os.name == "nt" else 0
                        provider_hash = hashlib.sha256()
                        content_hash = new_hasher()
                        received = 0
                        while chunk := handle.read(8 * MEBIBYTE):
                            received += len(chunk)
                            if received > size:
                                break
                            provider_hash.update(chunk)
                            content_hash.update(chunk)
                            if progress is not None:
                                progress("checking-existing", received)
                        after = os.fstat(handle.fileno())
                    current = path.stat()
                except (AssetError, OSError):
                    continue
                actual_digest = DIGEST_PREFIX + content_hash.hexdigest()
                if (
                    received != size
                    or provider_hash.hexdigest() != sha256
                    or (digest is not None and actual_digest != digest)
                    or model_is_hidden(path, actual_digest)
                    or any(
                        getattr(initial, field) != getattr(before, field)
                        or getattr(before, field) != getattr(after, field)
                        or getattr(after, field) != getattr(current, field)
                        for field in fields
                    )
                ):
                    continue
                in_category = path.is_relative_to(root)
                exact_selection = not in_category or (
                    admit_file is not None and name != Path(parsed.prefix).name
                )
                virtual_path = (
                    f"{MOUNT_NAMESPACE}/{parsed.mount}/{path.relative_to(root).as_posix()}"
                    if not exact_selection
                    else f"model-files/{parsed.mount}/{relative}"
                )
                ref = AssetRef(actual_digest, name, size, "application/octet-stream", virtual_path)
                before_publish(ref)
                self._writable_folder(parsed, expected_root=root)
                self._require_contained(scan_root, path, candidate)
                published = path.stat()
                if any(
                    getattr(current, field) != getattr(published, field) for field in fields
                ) or (os.name == "nt" and windows_file_revision(path) != revision):
                    raise AssetError("existing model changed before reuse")
                record = verification_record_for_publication(actual_digest, after, path)
                if in_category:
                    append_write_record(
                        root,
                        path.relative_to(root).as_posix(),
                        actual_digest,
                        size,
                        published.st_mtime_ns,
                        record,
                    )
                if exact_selection:
                    if record is None or admit_file is None:
                        raise AssetError("existing model has no stable file verification")
                    admit_file(
                        ModelFileSelection(
                            _mount(parsed),
                            root,
                            kind,
                            scan_root,
                            relative,
                            ref,
                            record,
                            (parsed.prefix,),
                        )
                    )
                if progress is not None:
                    progress("reusing", size)
                return ref
        return None

    def recover_named_asset(self, ref: AssetRef) -> Path | None:
        """Verify a journaled publication under current authority without creating bytes."""
        namespace, mount, relative = ref.virtual_path.split("/", 2)
        if namespace != MOUNT_NAMESPACE:
            raise AssetError("recovery requires a mounted asset")
        target = SaveTarget(mount, relative)
        root = self._authority.writable_root(mount)
        path = root / relative
        self._require_contained(root, path, target)
        if not path.is_file():
            return None
        from .integrity import AssetVerificationRecord, open_verified, verification_record

        existing_row = (
            self._authority.publication_record(mount, relative)
            if isinstance(self._authority, MountSnapshotWriter)
            else load_write_records(root).get(relative)
        )
        existing_record = (
            AssetVerificationRecord.from_json(ref.digest, existing_row.get("verification"))
            if isinstance(existing_row, Mapping)
            else None
        )
        if existing_record is not None and not existing_record.matches(path):
            existing_record = None
        with open_verified(path, ref.digest, existing_record) as handle:
            observed = os.fstat(handle.fileno())
            if observed.st_size != ref.size:
                raise AssetError("journaled asset size changed")
        if self._authority.writable_root(mount).resolve() != root.resolve():
            raise AssetError("journaled mount changed its root")
        self._require_contained(root, path, target)
        record = (
            existing_record
            if existing_record is not None and existing_record.matches(observed)
            else verification_record(ref.digest, observed)
        )
        published_at_ns = (
            cast("int", existing_row["publishedAtNs"])
            if isinstance(existing_row, Mapping)
            and isinstance(existing_row.get("publishedAtNs"), int)
            else None
        )
        append_write_record(
            root,
            relative,
            ref.digest,
            ref.size,
            observed.st_mtime_ns,
            record,
            published_at_ns=published_at_ns,
        )
        return path

    def save_direct(
        self,
        target: object,
        encoder: Callable[[BinaryIO], tuple[str, str]],
        *,
        limit: int,
    ) -> AssetRef:
        """Encode directly into a temp file on the target mount without intermediate spooling."""
        if type(limit) is not int or limit < 0:
            raise AssetError("limit must be a non-negative integer")
        parsed = self._destination(coerce_save_target(target))
        check_secret_text(parsed.prefix)
        check_secret_text(parsed.mount or "")
        check_secret_text(parsed.stem)
        root, folder = self._writable_folder(parsed)
        tmp = folder / f".dinkster-save-{uuid.uuid4().hex}"
        final: Path | None = None
        try:
            with tmp.open("w+b") as raw_handle:
                bounded = _BoundedWriteStream(raw_handle, limit)
                suffix, media_type = encoder(cast("BinaryIO", bounded))
                if not _SUFFIX_RE.match(suffix):
                    raise AssetError(
                        f"save suffix must be a bare extension like '.png' or '_.png': {suffix!r}"
                    )
                check_secret_text(suffix)
                check_secret_text(media_type)
                raw_handle.flush()
                os.fsync(raw_handle.fileno())
                verified_stat = os.fstat(raw_handle.fileno())
                size = verified_stat.st_size
                if size > limit:
                    raise AssetError("save source exceeds limit")
                raw_handle.seek(0)
                guard = SecretOutputStream()
                hasher = new_hasher()
                while chunk := raw_handle.read(8 * MEBIBYTE):
                    guard.write(chunk)
                    hasher.update(chunk)
                guard.finish()
                after_stat = os.fstat(raw_handle.fileno())
                if (
                    after_stat.st_dev,
                    after_stat.st_ino,
                    after_stat.st_size,
                    after_stat.st_mtime_ns,
                ) != (
                    verified_stat.st_dev,
                    verified_stat.st_ino,
                    verified_stat.st_size,
                    verified_stat.st_mtime_ns,
                ):
                    raise AssetError("save source changed while it was verified")
                digest = DIGEST_PREFIX + hasher.hexdigest()
            final, _ = self._claim_and_land(
                folder,
                parsed.stem,
                suffix,
                tmp,
                None,
            )
        finally:
            tmp.unlink(missing_ok=True)
        assert final is not None
        record = verification_record_for_publication(digest, verified_stat, final)
        final_stat = final.stat()
        relative = final.relative_to(root).as_posix()
        try:
            append_write_record(
                root,
                relative,
                digest,
                size,
                final_stat.st_mtime_ns,
                record,
                published_at_ns=time.time_ns(),
            )
        except OSError:
            pass
        return AssetRef(
            digest=digest,
            name=final.name,
            size=size,
            media_type=media_type,
            virtual_path=f"{MOUNT_NAMESPACE}/{parsed.mount}/{relative}",
        )

    def save_encoded(
        self,
        target: object,
        encoder: Callable[[str, int], BinaryIO],
        *,
        suffix: str,
        media_type: str = "application/octet-stream",
        limit: int,
    ) -> AssetRef:
        """Reserve a source-compatible name while an encoder records it.

        ``encoder`` receives the filename stem and integer counter, never a
        host path or an output placeholder. It owns its returned stream; the
        writer reads it without closing it. A pre-existing final name after
        encoding is an error rather than a renamed publication, because the
        encoded metadata may carry that selected name.
        """
        parsed = self._validated_target(target, suffix, limit)
        root, folder = self._writable_folder(parsed)
        with self._directory_claim(folder):
            counter = self._next_counter(folder, parsed.stem)
            source = encoder(parsed.stem, counter)
            ref, _ = self._write_stream(
                parsed,
                source,
                suffix=suffix,
                media_type=media_type,
                limit=limit,
                counter=counter,
                expected_root=root,
                strict_counter=True,
            )
        return ref

    def save_stream_batch(
        self,
        target: object,
        sources: Iterable[BinaryIO],
        *,
        suffix: str,
        media_type: str = "application/octet-stream",
        limit: int,
    ) -> list[AssetRef]:
        """Publish a source-ordered batch with one source-compatible counter.

        ``%batch_num%`` expands in the filename stem after the initial
        counter is selected from the unexpanded target. ``suffix`` may start
        with ``_`` (``_.png``) when the caller needs the source filename tail.
        Files already published before a later source fails remain complete.
        """
        parsed = self._validated_target(target, suffix, limit)
        root, folder = self._writable_folder(parsed)
        with self._directory_claim(folder):
            counter = self._next_counter(folder, parsed.stem)
            refs: list[AssetRef] = []
            for batch_num, source in enumerate(sources):
                stem = parsed.stem.replace("%batch_num%", str(batch_num))
                ref, counter = self._write_stream(
                    parsed,
                    source,
                    suffix=suffix,
                    media_type=media_type,
                    limit=limit,
                    counter=counter,
                    stem=stem,
                    expected_root=root,
                )
                refs.append(ref)
        return refs

    def _validated_target(self, target: object, suffix: str, limit: int) -> SaveTarget:
        if type(limit) is not int or limit < 0:
            raise AssetError("limit must be a non-negative integer")
        parsed = coerce_save_target(target)
        if not _SUFFIX_RE.match(suffix):
            raise AssetError(
                f"save suffix must be a bare extension like '.png' or '_.png': {suffix!r}"
            )
        return self._destination(parsed)

    def _destination(self, parsed: SaveTarget) -> SaveTarget:
        """Name the mount a save lands in.

        A target without a mount, or naming a mount this machine does not
        have, saves into the project's default output mount, so a workflow
        shared from another machine still runs; the second case warns on the
        saving node, once per writer, so a node saving a batch warns once. A
        mount that exists but refuses writes still fails."""
        authority = self._authority
        if parsed.mount is not None and (
            not isinstance(authority, MountSnapshotWriter) or authority.has_mount(parsed.mount)
        ):
            return parsed
        if not isinstance(authority, MountSnapshotWriter):
            raise AssetError("default output selection requires a mounts snapshot")
        try:
            default = authority.output_mount()
        except AssetError as exc:
            if parsed.mount is None:
                raise
            raise AssetError(f"mount {parsed.mount!r} is not on this machine and {exc}") from None
        if parsed.mount is not None and parsed.mount not in self._warned_missing:
            self._warned_missing.add(parsed.mount)
            _log.warning(
                "mount %r is not on this machine; saving to the default output mount %r instead",
                parsed.mount,
                default,
            )
        return SaveTarget(default, parsed.prefix)

    def _writable_folder(
        self, parsed: SaveTarget, *, expected_root: Path | None = None
    ) -> tuple[Path, Path]:
        check_secret_text(parsed.prefix)
        check_secret_text(parsed.mount or "")
        root = self._authority.writable_root(_mount(parsed))
        if expected_root is not None and root.resolve() != expected_root.resolve():
            raise AssetError(f"mount {parsed.mount!r} changed its root during batch save")
        if not root.is_dir():
            raise AssetError(f"output mount {parsed.mount!r} is unavailable at {root}")
        folder = root
        for part in Path(parsed.subfolder).parts:
            folder = folder / part
            self._require_contained(root, folder, parsed)
            folder.mkdir(exist_ok=True)
        return root, folder

    def _write_stream(
        self,
        parsed: SaveTarget,
        source: BinaryIO,
        *,
        suffix: str,
        media_type: str,
        limit: int,
        counter: int | None = None,
        stem: str | None = None,
        expected_root: Path | None = None,
        strict_counter: bool = False,
        prefer_exact_name: bool = False,
        before_publish: Callable[[AssetRef], None] | None = None,
        expected_sha256: str = "",
        expected_digest: str = "",
        progress: Callable[[str, int], None] | None = None,
        counter_position: str = "after the name",
        counter_digits: int = 5,
    ) -> tuple[AssetRef, int]:
        stem = parsed.stem if stem is None else stem
        for text in (parsed.prefix, parsed.mount or "", stem, suffix, media_type):
            check_secret_text(text)
        guard = SecretOutputStream()
        root, folder = self._writable_folder(parsed, expected_root=expected_root)
        tmp = folder / f".dinkster-save-{uuid.uuid4().hex}"
        final: Path | None = None
        used_counter: int | None = None
        try:
            try:
                source.seek(0)
                before = os.fstat(source.fileno())
            except (AttributeError, OSError):
                before = None
                try:
                    source.seek(0)
                except (AttributeError, OSError) as exc:
                    if not expected_sha256:
                        raise AssetError("save source must be seekable binary input") from exc
            hasher = new_hasher()
            provider_hasher = hashlib.sha256() if expected_sha256 else None
            size = 0
            with tmp.open("xb") as output:
                if progress is not None:
                    progress("downloading", size)
                while chunk := source.read(8 * MEBIBYTE):
                    size += len(chunk)
                    if size > limit:
                        raise AssetError("save source exceeds limit")
                    hasher.update(chunk)
                    if provider_hasher is not None:
                        provider_hasher.update(chunk)
                    output.write(guard.write(chunk))
                    if progress is not None:
                        progress("downloading", size)
                output.write(guard.finish())
                if progress is not None:
                    progress("verifying", size)
                output.flush()
                os.fsync(output.fileno())
                verified_stat = os.fstat(output.fileno())
            if before is not None:
                after = os.fstat(source.fileno())
                fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
                if any(getattr(before, field) != getattr(after, field) for field in fields):
                    raise AssetError("save source changed while it was copied")
            digest = DIGEST_PREFIX + hasher.hexdigest()
            if provider_hasher is not None:
                if size != limit or provider_hasher.hexdigest() != expected_sha256:
                    raise AssetError("model download size or SHA-256 did not verify")
                if expected_digest and digest != expected_digest:
                    raise AssetError("model download does not match its declared digest")
            if prefer_exact_name or expected_sha256:
                self._writable_folder(parsed, expected_root=root)

            def prepare(final: Path) -> None:
                if before_publish is not None:
                    before_publish(
                        AssetRef(
                            digest,
                            final.name,
                            size,
                            media_type,
                            f"{MOUNT_NAMESPACE}/{parsed.mount}/{final.relative_to(root).as_posix()}",
                        )
                    )
                if self._authority.writable_root(_mount(parsed)).resolve() != root.resolve():
                    raise AssetError("import mount changed its root before publication")
                self._require_contained(root, final, parsed)

            if progress is not None:
                progress("checking-existing", size)
            final, used_counter = self._claim_and_land(
                folder,
                stem,
                suffix,
                tmp,
                counter,
                strict_counter=strict_counter,
                prefer_exact_name=prefer_exact_name,
                before_publish=prepare if before_publish is not None or expected_sha256 else None,
                model_sha256=expected_sha256,
                counter_position=counter_position,
                counter_digits=counter_digits,
            )
        finally:
            tmp.unlink(missing_ok=True)
        assert final is not None and used_counter is not None
        stat = final.stat()
        if expected_sha256 and (verified_stat.st_dev, verified_stat.st_ino) != (
            stat.st_dev,
            stat.st_ino,
        ):
            existing_digest, record = digest_file_with_record(final)
            if existing_digest != digest:
                raise AssetError("existing model changed before reuse")
            if progress is not None:
                progress("reusing", size)
        else:
            record = verification_record_for_publication(digest, verified_stat, final)
        relative = final.relative_to(root).as_posix()
        try:
            append_write_record(
                root,
                relative,
                digest,
                size,
                stat.st_mtime_ns,
                record,
                published_at_ns=time.time_ns(),
            )
        except OSError:
            pass  # resolvability degrades to next-scan; the save itself stood
        return (
            AssetRef(
                digest=digest,
                name=final.name,
                size=size,
                media_type=media_type,
                virtual_path=f"{MOUNT_NAMESPACE}/{parsed.mount}/{relative}",
            ),
            used_counter + 1,
        )

    @staticmethod
    def _require_contained(root: Path, folder: Path, target: SaveTarget) -> None:
        """The prefix grammar already forbids traversal; this catches the
        remaining escape - a symlinked subfolder inside the mount pointing
        outside it."""
        resolved_root = root.resolve()
        resolved_folder = folder.resolve()
        if resolved_folder != resolved_root and not resolved_folder.is_relative_to(resolved_root):
            raise AssetError(
                f"save target {target.mount}/{target.prefix} escapes its "
                f"mount (symlinked folder leaves {resolved_root})"
            )

    @contextmanager
    def _directory_claim(self, folder: Path) -> Generator[None]:
        lock_path = folder / ".dinkster-asset-writer.lock"
        with self._path_lock(lock_path), self._open_lock_file(lock_path) as handle:
            handle.seek(0)
            if os.name == "nt":  # pragma: no cover - exercised on Windows CI
                msvcrt = cast("_Msvcrt", importlib.import_module("msvcrt"))
                while True:
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    except OSError as exc:
                        if (
                            exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}
                            and getattr(exc, "winerror", None) != 33
                        ):
                            raise
                        time.sleep(0.05)
                    else:
                        break
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl = cast("_Fcntl", importlib.import_module("fcntl"))
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _open_lock_file(lock_path: Path) -> BinaryIO:
        if os.name == "nt":  # pragma: no cover - exercised on Windows CI
            return AssetWriter._open_windows_lock_file(lock_path)
        nofollow = getattr(os, "O_NOFOLLOW", None)
        if nofollow is None:
            raise AssetError("safe writer lock opening is unavailable on this platform")
        try:
            descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | nofollow, 0o600)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise AssetError(f"unsafe writer lock path: {lock_path}") from None
            raise
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_nlink != 1:
            os.close(descriptor)
            raise AssetError(f"unsafe writer lock path: {lock_path}")
        return os.fdopen(descriptor, "r+b")

    @staticmethod
    def _open_windows_lock_file(lock_path: Path) -> BinaryIO:
        ctypes = importlib.import_module("ctypes")
        wintypes = importlib.import_module("ctypes.wintypes")
        msvcrt = cast("_Msvcrt", importlib.import_module("msvcrt"))
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        create_file = kernel32.CreateFileW
        create_file.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        create_file.restype = wintypes.HANDLE
        get_file_information = kernel32.GetFileInformationByHandle
        get_file_information.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
        get_file_information.restype = wintypes.BOOL
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL

        class FileInformation(ctypes.Structure):
            _fields_ = [
                ("attributes", wintypes.DWORD),
                ("creation_time", wintypes.FILETIME),
                ("last_access_time", wintypes.FILETIME),
                ("last_write_time", wintypes.FILETIME),
                ("volume_serial_number", wintypes.DWORD),
                ("file_size_high", wintypes.DWORD),
                ("file_size_low", wintypes.DWORD),
                ("number_of_links", wintypes.DWORD),
                ("file_index_high", wintypes.DWORD),
                ("file_index_low", wintypes.DWORD),
            ]

        generic_read_write = 0xC0000000
        share_all = 0x00000007
        create_new = 1
        open_always = 4
        file_attribute_normal = 0x00000080
        file_flag_open_reparse_point = 0x00200000
        file_attribute_reparse_point = 0x00000400
        invalid_handle_value = wintypes.HANDLE(-1).value
        while True:
            handle = create_file(
                str(lock_path),
                generic_read_write,
                0,
                None,
                create_new,
                file_attribute_normal | file_flag_open_reparse_point,
                None,
            )
            if handle != invalid_handle_value:
                with AssetWriter._windows_file_from_handle(handle, msvcrt, close_handle) as created:
                    created.write(b"\0")
                    created.flush()
                continue
            error = ctypes.get_last_error()
            if error != 80:
                raise OSError(error, f"cannot create writer lock {lock_path}")
            handle = create_file(
                str(lock_path),
                generic_read_write,
                share_all,
                None,
                open_always,
                file_attribute_normal | file_flag_open_reparse_point,
                None,
            )
            if handle != invalid_handle_value:
                break
            if ctypes.get_last_error() != 32:
                raise OSError(ctypes.get_last_error(), f"cannot open writer lock {lock_path}")
            time.sleep(0.05)
        information = FileInformation()
        try:
            if not get_file_information(handle, ctypes.byref(information)):
                raise OSError(ctypes.get_last_error(), f"cannot inspect writer lock {lock_path}")
            if (
                information.attributes & file_attribute_reparse_point
                or information.number_of_links != 1
            ):
                raise AssetError(f"unsafe writer lock path: {lock_path}")
        except BaseException:
            close_handle(handle)
            raise
        return AssetWriter._windows_file_from_handle(handle, msvcrt, close_handle)

    @staticmethod
    def _windows_file_from_handle(
        handle: int,
        msvcrt: _Msvcrt,
        close_handle: Callable[[int], object],
    ) -> BinaryIO:
        try:
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDWR)
        except BaseException:
            close_handle(handle)
            raise
        try:
            return os.fdopen(descriptor, "r+b")
        except BaseException:
            os.close(descriptor)
            raise

    @staticmethod
    def _path_lock(path: Path) -> threading.RLock:
        key = str(path.absolute())
        with _WRITER_PATH_LOCKS_GUARD:
            return _WRITER_PATH_LOCKS.setdefault(key, threading.RLock())

    @staticmethod
    def _next_counter(folder: Path, stem: str) -> int:
        """Match ComfyUI's ``get_save_image_path`` filename scan exactly."""
        counters: list[int] = []
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    prefix = f"{stem}_"
                    if not entry.name.startswith(prefix):
                        continue
                    try:
                        counter = int(entry.name[len(prefix) :].split(".", 1)[0].split("_", 1)[0])
                    except ValueError:
                        counter = 0
                    counters.append(counter)
        except OSError:
            pass
        return max(counters, default=0) + 1

    @staticmethod
    def _next_counter_for_suffix(folder: Path, stem: str, suffix: str) -> int:
        pattern = re.compile(rf"^{re.escape(stem)}_(\d+){re.escape(suffix)}$")
        counter = 1
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    match = pattern.match(entry.name)
                    if match:
                        counter = max(counter, int(match.group(1)) + 1)
        except OSError:
            pass
        return counter

    @staticmethod
    def _claim_and_land(
        folder: Path,
        stem: str,
        suffix: str,
        tmp: Path,
        counter: int | None = None,
        *,
        strict_counter: bool = False,
        prefer_exact_name: bool = False,
        before_publish: Callable[[Path], None] | None = None,
        model_sha256: str = "",
        counter_position: str = "after the name",
        counter_digits: int = 5,
    ) -> tuple[Path, int]:
        """Publish the temp file under the next free counter name.

        A hard link publishes the already-complete same-directory temp with
        atomic no-replace semantics. Concurrent savers therefore get distinct
        names, without exposing an empty placeholder to readers.
        """
        if model_sha256:
            original = Path(stem + suffix)
            candidates = (
                original.name,
                *(
                    f"{original.stem}-{model_sha256[:length]}{original.suffix}"
                    for length in range(8, 65, 4)
                ),
            )
            for name in candidates:
                final = folder / name
                if model_is_hidden(final):
                    continue
                if before_publish is not None:
                    before_publish(final)
                try:
                    os.link(tmp, final)
                except FileExistsError:
                    if final.is_symlink() or not final.is_file():
                        continue
                    with open_local_file(final) as existing:
                        before = os.fstat(existing.fileno())
                        provider_hash = hashlib.sha256()
                        while chunk := existing.read(8 * MEBIBYTE):
                            provider_hash.update(chunk)
                        matches = provider_hash.hexdigest() == model_sha256
                        after = os.fstat(existing.fileno())
                        current = final.lstat()
                        # Windows creation times can differ by query; the handle excludes writers.
                        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
                        if os.name != "nt":
                            fields += ("st_ctime_ns",)
                        if matches and all(
                            getattr(before, field)
                            == getattr(after, field)
                            == getattr(current, field)
                            for field in fields
                        ):
                            return final, 0
                else:
                    return final, 0
            raise AssetError("no unoccupied model filename for the verified download")
        if prefer_exact_name:
            final = folder / f"{stem}{suffix}"
            if before_publish is not None:
                before_publish(final)
            try:
                os.link(tmp, final)
            except FileExistsError:
                if strict_counter:
                    raise AssetError("selected save name was claimed before publication") from None
            else:
                return final, 0
        if counter is None:
            counter = AssetWriter._next_counter_for_suffix(folder, stem, suffix)
        while True:
            number = f"{counter:0{counter_digits}d}"
            name = (
                f"{number}_{stem}{suffix}"
                if counter_position == "before the name"
                else f"{stem}_{number}{suffix}"
            )
            final = folder / name
            if before_publish is not None:
                before_publish(final)
            try:
                os.link(tmp, final)
            except FileExistsError:
                if strict_counter:
                    raise AssetError("selected save name was claimed before publication") from None
                counter += 1
                continue
            return final, counter
