"""Durable project pointers and immutable environment generation records."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import cast

from dinkster_store import StorePathError, relative_path
from dinkster_store.primitives import _windows_file_api  # pyright: ignore[reportPrivateUsage]
from dinkster_store.primitives import atomic_write as atomic_write

from .environment_progress import preparation_progress

_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_CONTROL_CHARACTER = re.compile(r"[\x00-\x1f]")
LEGACY_TOOLS_REFUSAL = "update-dinkster-supervisor-to-0.0.13.json"
LEGACY_TOOLS_REFUSAL_BYTES = b'"Update dinkster-supervisor to 0.0.13 or newer."\n'


def journal_paths(root: Path) -> Iterator[Path]:
    """Ignore only the exact sentinel that released tools reject before dispatch."""
    for path in (root / "journal").glob("*.json"):
        if path.name == LEGACY_TOOLS_REFUSAL:
            if (
                path.is_symlink()
                or path.is_junction()
                or path.read_bytes() != LEGACY_TOOLS_REFUSAL_BYTES
            ):
                raise EnvironmentError("environment tools refusal sentinel changed")
            continue
        yield path


class EnvironmentError(ValueError):
    """An environment cannot be safely read or changed."""

    def __init__(self, message: str, *, reason: dict[str, str] | None = None) -> None:
        self.reason = reason
        super().__init__(message)


class SandboxUnavailable(EnvironmentError):
    """Saved pack sandboxing cannot start with the selected engine's prerequisites."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(
            f"pack sandbox unavailable: {detail}",
            reason={"code": "sandbox-unavailable", "detail": detail},
        )


writer_operation: ContextVar[str] = ContextVar("writer_operation", default="environment")
_MAINTENANCE_WAIT_SECONDS = 30.0


@contextmanager
def writer_lock(root: Path, *, wait: bool = False, operation: str | None = None) -> Generator[None]:
    """Hold a persistent inode; wait only for maintenance, never replay a transaction."""
    operation = operation or writer_operation.get()
    started = time.monotonic()
    deadline = started + _MAINTENANCE_WAIT_SECONDS
    with (root / ".lock").open("a+b", buffering=0) as handle:
        if os.name == "nt":
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()

        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise
                # Windows locks byte zero; metadata starts after it and remains readable.
                handle.seek(1)
                holder: dict[str, object] = {}
                try:
                    value: object = json.loads(handle.read(4096))
                    if isinstance(value, dict) and value:
                        holder = cast("dict[str, object]", value)
                except (OSError, ValueError):
                    pass
                if not holder and time.monotonic() < started + 0.1:
                    # A new holder publishes its record immediately after taking the OS lock.
                    time.sleep(0.01)
                    continue
                maintenance = (
                    operation != "maintenance" and holder.get("operation") == "maintenance"
                )
                if wait or (maintenance and time.monotonic() < deadline):
                    time.sleep(0.05)
                    continue
                detail = (
                    f"operation={holder.get('operation', 'unknown')}, "
                    f"pid={holder.get('pid', 'unknown')}, "
                    f"acquiredAt={holder.get('acquiredAt', 'unknown')}"
                )
                reason = "timed out waiting for maintenance; " if maintenance else ""
                raise EnvironmentError(
                    f"{reason}another environment writer holds {root} ({detail})"
                ) from exc
        try:
            handle.seek(1)
            handle.truncate(1)
            handle.write(
                json.dumps(
                    {
                        "operation": operation,
                        "pid": os.getpid(),
                        "acquiredAt": datetime.now(UTC).isoformat(),
                    }
                ).encode("ascii")
            )
            handle.flush()
            token = writer_operation.set(operation)
            try:
                yield
            finally:
                writer_operation.reset(token)
        finally:
            handle.truncate(1)
            handle.flush()
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def content_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value: object) -> str:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise EnvironmentError("expected a sha256: content digest")
    return value


def relative_file(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise EnvironmentError("expected a portable relative file path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or _CONTROL_CHARACTER.search(value) is not None
    ):
        raise EnvironmentError("expected a portable relative file path")
    return value


def read_document(path: Path) -> dict[str, object]:
    try:
        if os.name == "nt":
            import ctypes
            import msvcrt

            kernel = _windows_file_api()
            # A rename needs DELETE access, including while its new name is readable.
            handle = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x80, None)
            if handle == ctypes.c_void_p(-1).value:
                error = getattr(ctypes, "get_last_error")()  # noqa: B009 - Linux stubs omit it
                raise getattr(ctypes, "WinError")(error)  # noqa: B009 - Linux stubs omit it
            try:
                fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            except BaseException:
                kernel.CloseHandle(handle)
                raise
            with os.fdopen(fd, "r", encoding="utf-8") as stream:
                text = stream.read()
        else:
            text = path.read_text(encoding="utf-8")
        value: object = json.loads(text)
    except (OSError, ValueError) as exc:
        raise EnvironmentError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise EnvironmentError(f"{path.name}: expected a JSON object")
    return cast("dict[str, object]", value)


def dinkster_home() -> Path:
    """The per-user Dinkster home folder: ``$DINKSTER_HOME``, else ``~/.dinkster``."""
    return Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()


def shared_library() -> Path:
    """The one library new installations bind to and the always-on process serves.

    ``$DINKSTER_LIBRARY_ROOT`` when set, else ``library`` in the Dinkster home folder.
    """
    configured = os.environ.get("DINKSTER_LIBRARY_ROOT")
    return Path(configured).resolve() if configured else (dinkster_home() / "library").resolve()


def library_engine(library: Path) -> str | None:
    """The engine using ``library``, as its engine lock names it; None when none does.

    An engine writes its name after byte 0 of ``.engine.lock`` while it holds that
    byte and clears it on release, so the lock is probed only when a name is present.
    """
    path = library / ".engine.lock"
    try:
        with path.open("rb") as handle:
            handle.seek(1)
            record: object = json.loads(handle.read(8192) or b"null")
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    name = cast("dict[str, object]", record).get("name")
    if not isinstance(name, str):
        return None
    with path.open("r+b", buffering=0) as handle:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                return name
            raise
    return None  # left by an engine that ended without releasing


def library_root(root: Path) -> str:
    """Keep a fork's library binding independent of the launching process."""
    settings = root / "environment.json"
    document = read_document(settings) if settings.is_file() else {}
    if "libraryRoot" not in document:
        return os.environ.get("DINKSTER_LIBRARY_ROOT", str(root / "dinkster-library"))
    selected = document["libraryRoot"]
    if not isinstance(selected, str) or not selected or not Path(selected).is_absolute():
        raise EnvironmentError("environment libraryRoot must be an absolute directory")
    configured = os.environ.get("DINKSTER_LIBRARY_ROOT")
    if configured is not None and (
        not configured or Path(configured).resolve() != Path(selected).resolve()
    ):
        raise EnvironmentError("configured library differs from the environment's library binding")
    return selected


def read_environment_identity(root: Path) -> str | None:
    """Read an existing managed identity without adopting a legacy environment."""
    path = root / "environment-id"
    if path.is_symlink() or path.is_junction():
        raise EnvironmentError("environment identity must not be linked")
    if not path.exists():
        return None
    if path.stat().st_nlink != 1:
        raise EnvironmentError("environment identity must not be linked")
    identity = path.read_text("ascii").strip()
    if re.fullmatch(r"[0-9a-f]{32}", identity) is None:
        raise EnvironmentError("invalid environment identity; restore the original environment-id")
    return identity


def write_document(path: Path, value: dict[str, object]) -> None:
    atomic_write(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


def durable_rename(source: Path, destination: Path, *, replace_existing: bool = True) -> None:
    """Publish a same-volume move and flush both affected directory entries."""
    if replace_existing:
        os.rename(source, destination)
    else:
        import ctypes
        import sys

        if os.name == "nt":
            from ctypes import wintypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            move = kernel.MoveFileExW
            move.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
            move.restype = wintypes.BOOL
            # WRITE_THROUGH without REPLACE_EXISTING or COPY_ALLOWED.
            if not move(str(source), str(destination), 0x8):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            native = ctypes.CDLL(None, use_errno=True)
            if sys.platform == "linux":
                rename = getattr(native, "renameat2", None)
                arguments = (-100, os.fsencode(source), -100, os.fsencode(destination), 1)
                types = [
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_uint,
                ]
            elif sys.platform == "darwin":
                rename = getattr(native, "renamex_np", None)
                arguments = (os.fsencode(source), os.fsencode(destination), 0x4)
                types = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
            else:
                rename = None
            if rename is None:
                raise EnvironmentError("atomic no-replace directory publication is unavailable")
            rename.argtypes = types
            rename.restype = ctypes.c_int
            if rename(*arguments):
                number = ctypes.get_errno()
                raise OSError(number, os.strerror(number), str(destination))
    if os.name != "nt":
        for parent in {source.parent, destination.parent}:
            directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)


def durable_unlink(path: Path) -> None:
    """Flush removal even when retrying an interrupted, unsynced unlink."""
    path.unlink(missing_ok=True)
    if os.name != "nt":
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def generation_number(value: object) -> int:
    if type(value) is not int or value < 1:
        raise EnvironmentError("snapshot must be a positive integer")
    return value


@dataclass(frozen=True)
class ArtifactLocation:
    kind: str
    path: str = ""
    repository: str = ""
    tag: str = ""
    asset: str = ""

    @classmethod
    def read(cls, value: object, expected_path: str) -> ArtifactLocation:
        if not isinstance(value, dict):
            raise EnvironmentError("artifact location must be an object")
        row = cast("dict[str, object]", value)
        if row.get("type") == "mirror":
            path = relative_file(row.get("path"))
            if path != expected_path:
                prefix, sha, asset = expected_path.rsplit("/", 2)
                label = (
                    r"[0-9]{4}-[0-9]{2}-[0-9]{2}-py[0-9][A-Za-z0-9.]*"
                    r"-torch[0-9][A-Za-z0-9.]*?(?:-cu[0-9]+)?"
                    if prefix.startswith("base/")
                    else r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9][A-Za-z0-9._+\-]*"
                )
                labelled_path = rf"{re.escape(prefix)}/{label}-{sha[:8]}/{re.escape(asset)}"
                if re.fullmatch(labelled_path, path) is None:
                    raise EnvironmentError(
                        "mirror manifest path must name its exact content digest or labelled hash8"
                    )
            return cls("mirror", path=path)
        if row.get("type") == "github":
            repository = row.get("repository")
            if (
                not isinstance(repository, str)
                or re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", repository) is None
            ):
                raise EnvironmentError("GitHub location must name owner/repository")
            tag = relative_file(row.get("tag"))
            if tag in {"latest", "stable", "main"}:
                raise EnvironmentError("GitHub manifest locations must not use alias tags")
            asset = relative_file(row.get("asset"))
            if asset != expected_path.rsplit("/", 1)[-1]:
                raise EnvironmentError("GitHub location must name the expected manifest asset")
            return cls("github", repository=repository, tag=tag, asset=asset)
        raise EnvironmentError("unsupported artifact location type")


def _locations(value: object, expected_path: str) -> tuple[ArtifactLocation, ...]:
    if not isinstance(value, list) or not value:
        raise EnvironmentError("artifact locations must be a nonempty ordered array")
    return tuple(ArtifactLocation.read(row, expected_path) for row in cast("list[object]", value))


@dataclass(frozen=True)
class Channel:
    engine_version: str
    engine_release: str
    bases: tuple[tuple[str, str], ...]
    minimum_desktop_version: str
    engine_locations: tuple[ArtifactLocation, ...]
    base_locations: tuple[tuple[str, tuple[ArtifactLocation, ...]], ...]

    @classmethod
    def read(cls, path: Path) -> Channel:
        return cls.parse(read_document(path))

    @classmethod
    def parse(cls, value: dict[str, object]) -> Channel:
        if value.get("format") != "dinkster.channel/1":
            raise EnvironmentError("unsupported channel format")
        engine, bases = value.get("engine"), value.get("base")
        minimum = value.get("minimumDesktopVersion")
        if not isinstance(engine, dict) or not isinstance(bases, dict) or not bases:
            raise EnvironmentError("channel must name an engine and at least one base")
        engine = cast("dict[str, object]", engine)
        bases = cast("dict[str, object]", bases)
        version = engine.get("version")
        if not isinstance(version, str) or not version:
            raise EnvironmentError("channel engine version must be a nonempty string")
        if not isinstance(minimum, str) or re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", minimum) is None:
            raise EnvironmentError("minimumDesktopVersion must be X.Y.Z")
        if value.get("signature") is not None:
            raise EnvironmentError("signed channel verification is not supported")
        release = digest(engine.get("release"))
        base_ids: list[tuple[str, str]] = []
        base_locations: list[tuple[str, tuple[ArtifactLocation, ...]]] = []
        for name, entry in sorted(bases.items()):
            if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) is None:
                raise EnvironmentError("channel variant must be a portable variant name")
            if not isinstance(entry, dict):
                raise EnvironmentError("channel base must name id and locations")
            row = cast("dict[str, object]", entry)
            sha = digest(row.get("id"))
            base_ids.append((name, sha))
            base_locations.append(
                (name, _locations(row.get("locations"), f"base/{name}/{sha[7:]}/manifest.json"))
            )
        return cls(
            version,
            release,
            tuple(base_ids),
            minimum,
            _locations(engine.get("locations"), f"engine/{release[7:]}/release-manifest.json"),
            tuple(base_locations),
        )

    def base_for(self, variant: str) -> str:
        for name, sha in self.bases:
            if name == variant:
                return sha
        supported = ", ".join(sorted(name for name, _ in self.bases))
        raise EnvironmentError(
            f"channel does not provide variant {variant}; supported published variants: "
            f"{supported}. Choose a published variant explicitly; "
            "--from-scratch is an explicit development option, never an automatic fallback."
        )


@dataclass(frozen=True)
class Generation:
    number: int
    base: str
    engine_version: str
    engine_release: str
    constraints: str
    variant: str
    worker_protocol: int
    files: tuple[tuple[str, str], ...]
    in_process_packs: tuple[str, ...] = ()
    source: str = "published"
    isolated_inference_packs: tuple[str, ...] = ()

    @classmethod
    def read(cls, path: Path) -> Generation:
        value = read_document(path)
        if value.get("format") != "dinkster.generation/1":
            raise EnvironmentError("unsupported snapshot format")
        engine = value.get("engine")
        if not isinstance(engine, dict):
            raise EnvironmentError("snapshot engine must name version and release")
        engine = cast("dict[str, object]", engine)
        version, variant = engine.get("version"), value.get("variant")
        if not isinstance(version, str) or not version:
            raise EnvironmentError("snapshot engine version must be a nonempty string")
        if (
            not isinstance(variant, str)
            or re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", variant) is None
        ):
            raise EnvironmentError("snapshot variant must be a portable variant name")
        protocol = value.get("workerProtocol")
        if type(protocol) is not int or protocol < 1:
            raise EnvironmentError("workerProtocol must be a positive integer")
        files = value.get("files")
        if not isinstance(files, dict) or not files:
            raise EnvironmentError("snapshot must record its file hashes")
        hashes = cast("dict[str, object]", files)
        constraints = digest(value.get("constraints"))
        if hashes.get("constraints.txt") != constraints:
            raise EnvironmentError("constraints digest must match its recorded file hash")
        hosting = value.get("inProcessPacks", [])
        if not isinstance(hosting, list):
            raise EnvironmentError("inProcessPacks must be an array of pack ids")
        entries = cast("list[object]", hosting)
        if any(
            not isinstance(pack, str)
            or re.fullmatch(r"[a-z0-9][a-z0-9_-]*(?:~(?!main$)[a-z0-9][a-z0-9-]*)?", pack) is None
            for pack in entries
        ):
            raise EnvironmentError("inProcessPacks must be an array of pack ids")
        packs = cast("list[str]", entries)
        if len(set(packs)) != len(packs):
            raise EnvironmentError("inProcessPacks must not repeat a pack")
        isolated = value.get("isolatedInferencePacks", [])
        if not isinstance(isolated, list) or any(
            not isinstance(pack, str) or re.fullmatch(r"[a-z0-9][a-z0-9_-]*", pack) is None
            for pack in cast("list[object]", isolated)
        ):
            raise EnvironmentError("isolatedInferencePacks must be an array of pack ids")
        isolated_packs = cast("list[str]", isolated)
        if len(set(isolated_packs)) != len(isolated_packs):
            raise EnvironmentError("isolatedInferencePacks must not repeat a pack")
        source = value.get("source", "published")
        if source not in ("published", "local", "source"):
            raise EnvironmentError("snapshot source must be published, local or source")
        return cls(
            generation_number(value.get("generation")),
            digest(value.get("base")),
            version,
            digest(engine.get("release")),
            constraints,
            variant,
            protocol,
            tuple(sorted((relative_file(name), digest(sha)) for name, sha in hashes.items())),
            tuple(packs),
            cast("str", source),
            tuple(isolated_packs),
        )

    def write(self, path: Path) -> None:
        write_document(
            path,
            {
                "format": "dinkster.generation/1",
                "generation": self.number,
                "base": self.base,
                "engine": {"version": self.engine_version, "release": self.engine_release},
                "constraints": self.constraints,
                "variant": self.variant,
                "workerProtocol": self.worker_protocol,
                "files": dict(self.files),
                "inProcessPacks": list(self.in_process_packs),
                **(
                    {"isolatedInferencePacks": list(self.isolated_inference_packs)}
                    if self.isolated_inference_packs
                    else {}
                ),
                **({"source": self.source} if self.source != "published" else {}),
                **(
                    {"kind": "source", "published": False, "reproducible": False}
                    if self.source == "source"
                    else {}
                ),
            },
        )

    def drift(self, root: Path) -> tuple[str, ...]:
        """Compare the complete owned tree, not just installed package versions."""
        expected = dict(self.files)
        changes: list[str] = []
        metadata, legacy = root / "build.json", root / "generation.json"
        if metadata.is_file() and legacy.is_file() and metadata.read_bytes() != legacy.read_bytes():
            changes.append("modified: generation.json compatibility copy")
        for index, (name, sha) in enumerate(expected.items()):
            if index % 128 == 0:
                preparation_progress("checking-software", index, len(expected))
            path = root / name
            if not path.is_file():
                changes.append(f"missing: {name}")
            elif path.is_symlink() or content_digest(path) != sha:
                changes.append(f"modified: {name}")
        preparation_progress("checking-software", len(expected), len(expected))
        unexpected: list[Path] = []
        for index, (directory, directories, filenames) in enumerate(os.walk(root)):
            preparation_progress("checking-unexpected-files", index, 0)
            relative = Path(directory).relative_to(root).as_posix()
            # Pack venvs have their own doctor; do not traverse their runtime output.
            directories[:] = [
                name
                for name in directories
                if name != "__pycache__"
                and not (relative == "." and name in {"packs", "inference"})
            ]
            prefix = "" if relative == "." else relative + "/"
            for filename in filenames:
                name = prefix + filename
                if (
                    filename == "__pycache__"
                    or name in {"generation.json", "build.json"}
                    or name in expected
                ):
                    continue
                path = root / name
                if path.is_file():
                    unexpected.append(path)
        changes.extend(
            f"unexpected: {path.relative_to(root).as_posix()}" for path in sorted(unexpected)
        )
        return tuple(changes)


def read_current(root: Path) -> int | None:
    path = root / "current"
    if not path.exists():
        return None
    text = path.read_text(encoding="ascii")
    if re.fullmatch(r"[1-9][0-9]*\n", text) is None:
        raise EnvironmentError("current must contain an ASCII snapshot number and newline")
    return int(text)


def update_selection_identity(root: Path) -> str:
    """Bind an update approval to the recorded selection, not just its number."""
    current = read_current(root)
    if current is None:
        raise EnvironmentError("environment has no active snapshot; run setup first")
    identity = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                {
                    "root": str(root.resolve()),
                    "current": current,
                    "settings": content_digest(root / "environment.json"),
                    "store": content_digest(root / "store"),
                    "build": content_digest(root / "builds" / str(current) / "build.json"),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
    )
    if read_current(root) != current:
        raise EnvironmentError("environment changed while reviewing update")
    return identity


def set_current(root: Path, number: int) -> None:
    generation_number(number)
    path = root / "builds" / str(number) / "build.json"
    if Generation.read(path).number != number:
        raise EnvironmentError("snapshot directory and recorded number disagree")
    atomic_write(root / "current", f"{number}\n")


def interpreter(generation: Path) -> Path:
    return generation / "python" / ("python.exe" if os.name == "nt" else "bin/python3")


@dataclass(frozen=True)
class Journal:
    operation: str
    previous: int | None
    target: int
    stage: str
    error: str | None = None
    bindings: tuple[dict[str, object], ...] = ()
    setup_registration: dict[str, object] | None = None
    project_settings: dict[str, str] | None = None
    collected_generations: tuple[int, ...] = ()
    collection_store: str | None = None
    collected_store_paths: tuple[str, ...] = ()
    relocation: dict[str, object] | None = None
    history_entry: dict[str, object] | None = None
    restored_from: int | None = None

    @classmethod
    def read(cls, path: Path) -> Journal:
        value = read_document(path)
        if value.get("format") != "dinkster.journal/1":
            raise EnvironmentError("unsupported journal format")
        operation, stage, error = value.get("operation"), value.get("stage"), value.get("error")
        if not isinstance(operation, str) or operation not in {
            "setup",
            "update",
            "rollback",
            "restore",
            "move",
            "repair",
            "gc",
        }:
            raise EnvironmentError("unsupported journal operation")
        if not isinstance(stage, str) or stage not in {
            "planned",
            "building",
            "starting",
            "switching",
            "complete",
            "rolled-back",
        }:
            raise EnvironmentError("unsupported journal stage")
        if error is not None and not isinstance(error, str):
            raise EnvironmentError("journal error must be a string")
        bindings = value.get("bindings", [])
        if not isinstance(bindings, list):
            raise EnvironmentError("journal bindings must be an array")
        checked: list[dict[str, object]] = []
        names: set[str] = set()
        ports: set[int] = set()
        for entry in cast("list[object]", bindings):
            if not isinstance(entry, dict):
                raise EnvironmentError("journal binding must be an object")
            binding = cast("dict[str, object]", entry)
            name, port, target_port, gpus, running = (
                binding.get("name"),
                binding.get("port"),
                binding.get("targetPort"),
                binding.get("gpus"),
                binding.get("running"),
            )
            if (
                not isinstance(name, str)
                or re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) is None
                or name in names
                or type(port) is not int
                or not 1 <= port <= 65535
                or type(target_port) is not int
                or not 1 <= target_port <= 65535
                or target_port in ports
                or not isinstance(gpus, list)
                or type(running) is not bool
                or type(binding.get("sandboxPacks", False)) is not bool
            ):
                raise EnvironmentError("invalid journal binding")
            if any(
                not isinstance(gpu, str)
                or re.fullmatch(r"(?:[0-9]+|GPU-[0-9A-Fa-f-]+)", gpu) is None
                for gpu in cast("list[object]", gpus)
            ):
                raise EnvironmentError("invalid journal GPU assignment")
            names.add(name)
            ports.add(target_port)
            checked.append(binding)
        previous = value.get("previous")
        if previous == value.get("target") and operation in {
            "update",
            "rollback",
            "repair",
            "restore",
        }:
            raise EnvironmentError("activation journal must name distinct snapshots")
        collected = value.get("collectedGenerations", [])
        if not isinstance(collected, list):
            raise EnvironmentError("collectedGenerations must be an array")
        numbers = tuple(generation_number(number) for number in cast("list[object]", collected))
        if numbers and (
            operation != "gc"
            or previous != value.get("target")
            or previous in numbers
            or len(set(numbers)) != len(numbers)
        ):
            raise EnvironmentError("collection must name distinct non-current snapshots")
        store = value.get("collectionStore")
        paths = value.get("collectedStorePaths", [])
        if not isinstance(paths, list):
            raise EnvironmentError("collectedStorePaths must be an array")
        store_paths = tuple(store_cache_path(entry) for entry in cast("list[object]", paths))
        if store is not None or store_paths:
            if (
                operation != "gc"
                or previous != value.get("target")
                or not isinstance(store, str)
                or not Path(store).is_absolute()
                or len(set(store_paths)) != len(store_paths)
            ):
                raise EnvironmentError(
                    "store collection requires a distinct cache set and absolute store"
                )
        settings = value.get("projectSettings")
        if settings is not None:
            if operation not in {"update", "rollback"} or not isinstance(settings, dict):
                raise EnvironmentError(
                    "environment settings snapshot requires update or restore previous"
                )
            settings = cast("dict[str, object]", settings)
            if set(settings) != {"previous", "target"}:
                raise EnvironmentError("environment settings snapshot requires previous and target")
            for text in settings.values():
                if not isinstance(text, str):
                    raise EnvironmentError("environment settings snapshots must be JSON text")
                try:
                    document: object = json.loads(text)
                except ValueError as exc:
                    raise EnvironmentError(
                        "environment settings snapshots must be JSON text"
                    ) from exc
                if (
                    not isinstance(document, dict)
                    or cast("dict[str, object]", document).get("format") != "dinkster.project/1"
                ):
                    raise EnvironmentError(
                        "environment settings snapshots require environment documents"
                    )
        registration = value.get("setupRegistration")
        if registration is not None:
            if (
                operation not in {"setup", "move"}
                or (operation == "setup" and previous is not None)
                or not isinstance(registration, dict)
            ):
                raise EnvironmentError("registration snapshot requires initial setup")
            registration = cast("dict[str, object]", registration)
            for key in ("store", "registry"):
                text = registration.get(key)
                if not isinstance(text, str) or not Path(text).is_absolute():
                    raise EnvironmentError("registration snapshot requires absolute paths")
            for key in ("project", "pointer"):
                if key not in registration or (
                    registration[key] is not None and not isinstance(registration[key], str)
                ):
                    raise EnvironmentError("registration snapshot requires prior metadata text")
            for key in ("addedProject", "addedVolume", "hadProjects", "hadRegistry"):
                if type(registration.get(key)) is not bool:
                    raise EnvironmentError("registration snapshot requires reference flags")
        relocation = value.get("relocation")
        if relocation is not None:
            if (
                operation != "move"
                or previous != value.get("target")
                or not isinstance(relocation, dict)
            ):
                raise EnvironmentError("relocation requires a move of the active snapshot")
            relocation = cast("dict[str, object]", relocation)
            for key in ("sourceRoot", "targetRoot", "sourceStore", "targetStore"):
                text = relocation.get(key)
                if not isinstance(text, str) or not Path(text).is_absolute():
                    raise EnvironmentError("relocation requires absolute roots and stores")
            source_root = Path(cast("str", relocation["sourceRoot"]))
            target_root = Path(cast("str", relocation["targetRoot"]))
            if source_root.is_relative_to(target_root) or target_root.is_relative_to(source_root):
                raise EnvironmentError("relocation roots must be separate trees")
            if "sourceLibrary" in relocation or "targetLibrary" in relocation:
                for key in ("sourceLibrary", "targetLibrary"):
                    selected = relocation.get(key)
                    if not isinstance(selected, str) or not Path(selected).is_absolute():
                        raise EnvironmentError("relocation requires absolute library bindings")
                source_library = Path(cast("str", relocation["sourceLibrary"]))
                target_library = Path(cast("str", relocation["targetLibrary"]))
                if source_library != target_library and (
                    not source_library.is_relative_to(source_root)
                    or target_library != target_root / source_library.relative_to(source_root)
                ):
                    raise EnvironmentError("relocated library must follow its installation")
            if "transaction" in relocation:
                transaction = relocation["transaction"]
                if (
                    not isinstance(transaction, str)
                    or re.fullmatch(r"[0-9a-f]{32}", transaction) is None
                    or relocation.get("sourceLibrary") == relocation.get("targetLibrary")
                ):
                    raise EnvironmentError("invalid library move transaction")
                for key in ("sourceLibraryIdentity", "targetLibraryIdentity"):
                    identity = relocation.get(key)
                    if (
                        identity is None
                        and stage in {"planned", "building", "rolled-back"}
                        and not any(
                            name in relocation
                            for name in ("sourceLibraryIdentity", "targetLibraryIdentity")
                        )
                    ):
                        continue
                    if (
                        not isinstance(identity, list)
                        or len(cast("list[object]", identity)) != 2
                        or any(
                            type(part) is not int or part < 0
                            for part in cast("list[object]", identity)
                        )
                    ):
                        raise EnvironmentError("invalid library move directory identity")
            for key in ("sourceFiles", "targetFiles"):
                files = relocation.get(key, {})
                if not isinstance(files, dict):
                    raise EnvironmentError(f"relocation {key} must be an object")
                for name, identity in cast("dict[str, object]", files).items():
                    relative_file(name)
                    if not isinstance(identity, str):
                        raise EnvironmentError("relocation file identities must be strings")
        entry = value.get("historyEntry")
        if entry is not None:
            if not isinstance(entry, dict):
                raise EnvironmentError("journal historyEntry must be an object")
            entry = cast("dict[str, object]", entry)
            if (
                entry.get("format") != "dinkster.install-history/1"
                or entry.get("generation") != value.get("target")
                or operation not in {"setup", "update", "rollback", "repair", "restore"}
            ):
                raise EnvironmentError("journal history entry must describe its activation")
            generation_number(entry.get("id"))
        restored_from = value.get("restoredFrom")
        if restored_from is not None:
            if operation not in {"restore", "rollback"}:
                raise EnvironmentError(
                    "restoredFrom requires a restore or restore previous journal"
                )
            restored_from = generation_number(restored_from)
        return cls(
            operation,
            None if previous is None else generation_number(previous),
            generation_number(value.get("target")),
            stage,
            error,
            tuple(checked),
            registration,
            cast("dict[str, str] | None", settings),
            numbers,
            store,
            store_paths,
            relocation,
            entry,
            restored_from,
        )

    @property
    def incomplete(self) -> bool:
        return self.stage not in {"complete", "rolled-back"}

    def write(self, path: Path) -> None:
        value: dict[str, object] = {
            "format": "dinkster.journal/1",
            "operation": self.operation,
            "previous": self.previous,
            "target": self.target,
            "stage": self.stage,
        }
        if self.error is not None:
            value["error"] = self.error
        if self.bindings:
            value["bindings"] = list(self.bindings)
        if self.setup_registration is not None:
            value["setupRegistration"] = self.setup_registration
        if self.project_settings is not None:
            value["projectSettings"] = self.project_settings
        if self.collected_generations:
            value["collectedGenerations"] = list(self.collected_generations)
        if self.collection_store is not None:
            value["collectionStore"] = self.collection_store
            value["collectedStorePaths"] = list(self.collected_store_paths)
        if self.relocation is not None:
            value["relocation"] = self.relocation
        if self.history_entry is not None:
            value["historyEntry"] = self.history_entry
        if self.restored_from is not None:
            value["restoredFrom"] = self.restored_from
        write_document(path, value)


def store_cache_path(value: object) -> str:
    try:
        path = relative_path(value)
    except StorePathError as exc:
        raise EnvironmentError("store collection paths must name disposable cache entries") from exc
    if path == "uv-cache":
        return path
    parts = path.split("/")
    depths = {"bases": {2, 3}, "downloads": {2, 3}, "engines": {2}, "wheels": {2}}
    if len(parts) not in depths.get(parts[0], set()):
        raise EnvironmentError("store collection paths must name disposable cache entries")
    if parts[0] in {"bases", "downloads"} and len(parts) == 2:
        if re.fullmatch(r"[0-9a-f]{64}", parts[1]) is None:
            raise EnvironmentError("store collection paths must name disposable cache entries")
    return path
