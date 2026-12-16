"""Permanent native admission and shared/exclusive library ownership."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
import sys
import time
from collections.abc import Generator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Self, cast

from dinkster_store.primitives import lock_file, open_read

from .client import LibraryError

WAIT_SECONDS = 30.0
MOVE_ENV = "DINKSTER_LIBRARY_MOVE"
WAIT_NOTICE_ENV = "DINKSTER_LIBRARY_WAIT_NOTICE"
COORDINATION_NAMES = frozenset({"records-format.lock", "records-lifetime.lock"})
_HISTORICAL = re.compile(r"helper-(?:owned-)?[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\.lock")


class NativeLock:
    """A retained regular inode; native errors never switch to marker locking."""

    def __init__(self, path: Path, *, shared: bool = False) -> None:
        self.path = path
        self.shared = shared
        self.fd: int | None = None
        self._held = ExitStack()

    def acquire(self, deadline: float, *, existing: bool = False) -> Self:
        if self.fd is not None:
            raise RuntimeError("native lock is already held")
        if self.path.is_symlink() or self.path.is_junction():
            raise LibraryError("storage", "Library coordination must not use linked files")
        if self.path.exists():
            entry = self.path.stat(follow_symlinks=False)
            if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
                raise LibraryError(
                    "storage", "Library coordination requires regular unshared files"
                )
        try:
            handle = self._held.enter_context(
                lock_file(
                    self.path,
                    shared=self.shared,
                    timeout=max(0, deadline - time.monotonic()),
                    existing=existing,
                )
            )
        except FileNotFoundError as error:
            if not existing:
                raise
            raise LibraryError("recovery", "An established coordination file is missing") from error
        except TimeoutError as error:
            raise LibraryError(
                "busy", "The library is still in use by another operation"
            ) from error
        except OSError as error:
            raise LibraryError(
                "locking",
                "This library cannot be opened because native file locking is unavailable: "
                f"{str(error).rstrip('.')}.",
            ) from error
        try:
            entry = os.fstat(handle.fileno())
            current = self.path.stat(follow_symlinks=False)
            if (entry.st_dev, entry.st_ino) != (current.st_dev, current.st_ino):
                raise LibraryError("storage", "Library coordination identity changed")
            self.fd = handle.fileno()
            return self
        except BaseException:
            self._held.close()
            raise

    def release(self) -> None:
        if self.fd is not None:
            self._held.close()
            self.fd = None

    def __enter__(self) -> Self:
        return self.acquire(time.monotonic() + WAIT_SECONDS)

    def __exit__(self, *_: object) -> None:
        self.release()


def _windows_open(path: Path, *, existing: bool, writable: bool = True) -> int:
    """Open coordination files with full Windows sharing so probes and readers do not conflict."""
    if sys.platform != "win32":
        raise OSError(errno.ENOSYS, "Windows native file access is unavailable")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    access = 0xC0000000 if writable else 0x80000000
    handle = create(str(path), access, 0x7, None, 3 if existing else 4, 0x00200080, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        flags = os.O_BINARY if writable else (os.O_RDONLY | os.O_BINARY)
        return msvcrt.open_osfhandle(handle, flags)
    except BaseException:
        kernel.CloseHandle(handle)
        raise


def _open_readonly(path: Path) -> int:
    if path.is_symlink() or path.is_junction():
        raise LibraryError("storage", "Library coordination must not use linked files")
    if os.name == "nt":
        return _windows_open(path, existing=True, writable=False)
    return os.open(
        path,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0),
    )


def database_identity(root: Path) -> tuple[int, int, int, int]:
    entry = (root / "records.sqlite").stat(follow_symlinks=False)
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        raise LibraryError("storage", "Library database must be a regular unshared file")
    return entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns


def read_state(fd: int) -> dict[str, object] | None:
    return read_move_state(fd)[0]


def _control_frame(document: dict[str, object]) -> bytes:
    raw = json.dumps(document, ensure_ascii=True, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest().encode() + b" " + raw + b"\n"


def _move_history(
    fd: int, records: list[dict[str, object]], move: dict[str, object], root: Path
) -> str:
    try:
        journal = Path(cast("str", move["journal"]))
        with open_read(journal, encoding="utf-8") as stream:
            document = json.load(stream)
        relocation = document["relocation"]
        if (
            document.get("format") != "dinkster.journal/1"
            or document.get("operation") != "move"
            or journal.parent != Path(relocation["sourceRoot"]) / "journal"
            or journal.resolve() != journal
            or any(relocation[key] != value for key, value in move.items() if key != "journal")
            or re.fullmatch("[0-9a-f]{32}", cast("str", move["transaction"])) is None
        ):
            raise ValueError("changed move authority")
        libraries = {
            key: Path(cast("str", move[key])) for key in ("sourceLibrary", "targetLibrary")
        }
        destination = libraries["targetLibrary"]
        if not destination.exists() or move["targetLibraryIdentity"] != [
            destination.stat(follow_symlinks=False).st_dev,
            destination.stat(follow_symlinks=False).st_ino,
        ]:
            target = Path(relocation["targetRoot"])
            reservation = target.parent / (".dinkster-move-" + journal.stem)
            marker = reservation / "journal" / journal.name
            with open_read(marker, encoding="utf-8") as stream:
                claimed = json.load(stream)
            if (
                document["stage"] == "complete"
                or marker.resolve() != marker
                or any(
                    claimed.get(key) != document.get(key)
                    for key in (
                        "format",
                        "operation",
                        "previous",
                        "target",
                        "bindings",
                        "setupRegistration",
                    )
                )
                or any(
                    claimed["relocation"].get(key) != value
                    for key, value in relocation.items()
                    if key not in {"sourceFiles", "rollbackComplete", "cleanupComplete"}
                )
                or claimed.get("stage")
                not in {
                    "planned": {"planned"},
                    "building": {"planned", "building"},
                    "starting": {"planned", "building", "starting"},
                    "rolled-back": {"planned", "building", "starting", "rolled-back"},
                }.get(document["stage"], set())
            ):
                raise ValueError("unproven unpublished destination")
            libraries["targetLibrary"] = reservation / destination.relative_to(target)
        for key, library in libraries.items():
            entry = library.stat(follow_symlinks=False)
            if library.resolve() != library or move[key + "Identity"] != [
                entry.st_dev,
                entry.st_ino,
            ]:
                raise ValueError("changed move identity")
        if root not in libraries.values():
            raise ValueError("unrelated library")
        gate = (root / "records-format.lock").stat(follow_symlinks=False)
        held = os.fstat(fd)
        if (gate.st_dev, gate.st_ino) != (held.st_dev, held.st_ino):
            raise ValueError("changed coordination identity")
        decision = document["stage"]
        if decision not in {"planned", "building", "starting", "complete", "rolled-back"}:
            raise ValueError("unsupported move decision")
        source = root == Path(cast("str", move["sourceLibrary"]))
        current = False
        pending_predecessor: tuple[dict[str, object], str | None] | None = None
        for record in records:
            previous = record.get("move")
            state = record.get("state")
            if pending_predecessor is not None and previous != pending_predecessor[0]:
                if pending_predecessor[1] not in {"ordinary", "rolled-back", "maintenance"}:
                    raise ValueError("incomplete predecessor move")
                pending_predecessor = None
            if previous is None:
                if (
                    current
                    or pending_predecessor is not None
                    or not source
                    or state
                    not in {
                        "ordinary",
                        "maintenance",
                    }
                ):
                    raise ValueError("destination was already admitted")
            elif previous != move:
                if current or not isinstance(previous, dict):
                    raise ValueError("invalid predecessor")
                previous = cast("dict[str, object]", previous)
                outcome = _move_history(fd, [record], previous, root)
                if outcome == "rolled-back":
                    pass
                elif outcome == "complete" and root == Path(cast("str", previous["targetLibrary"])):
                    prior_source = Path(cast("str", previous["sourceLibrary"]))
                    descriptor = os.open(
                        prior_source / "records-format.lock",
                        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0),
                    )
                    try:
                        retired = read_state(descriptor)
                    finally:
                        os.close(descriptor)
                    if (
                        retired is None
                        or retired.get("state") != "retired"
                        or retired.get("move") != previous
                    ):
                        raise ValueError("unretired completed predecessor")
                else:
                    raise ValueError("unproven predecessor outcome")
                pending_predecessor = (previous, cast("str | None", state))
            elif state in {"ordinary", "retired", "rolled-back"}:
                expected = (
                    ("retired" if source else "ordinary")
                    if decision == "complete"
                    else ("ordinary" if source else "rolled-back")
                )
                if decision not in {"complete", "rolled-back"} or state != expected:
                    raise ValueError("conflicting move outcome")
            elif state != ("moving" if source else "prepared") and not (
                state == "maintenance"
                and (
                    (decision == "rolled-back" and source)
                    or (decision == "complete" and not source)
                )
            ):
                raise ValueError("unsupported move state")
            if previous == move:
                current = True
        if pending_predecessor is not None and pending_predecessor[1] not in {
            "ordinary",
            "rolled-back",
            "maintenance",
        }:
            raise ValueError("incomplete predecessor move")
        return cast("str", decision)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise LibraryError(
            "recovery",
            "Library move did not finish: library coordination history cannot be verified. "
            "It must be recovered first.",
        ) from error


def _move_checkpoint(data: bytes, move: dict[str, object], root: Path) -> dict[str, object]:
    return {
        "format": "dinkster.library-coordination/1",
        "state": "moving" if root == Path(cast("str", move["sourceLibrary"])) else "prepared",
        "move": move,
        "library": str(root),
        "checkpoint": {"length": len(data), "sha256": hashlib.sha256(data).hexdigest()},
    }


def _check_fragments(
    fd: int,
    data: bytes,
    fragments: list[tuple[int, bytes]],
    records: list[dict[str, object]],
    move: dict[str, object],
    root: Path,
) -> None:
    decision = _move_history(fd, records, move, root)
    source = root == Path(cast("str", move["sourceLibrary"]))
    states: list[dict[str, object]] = [{"state": "moving" if source else "prepared", "move": move}]
    if not source:
        states.extend(
            [
                {"state": "prepared", "move": move, "operation": "update"},
                {"state": "prepared", "move": move, "backupsPending": False},
            ]
        )
    if decision in {"complete", "rolled-back"}:
        outcome = (
            ("retired" if source else "ordinary")
            if decision == "complete"
            else ("ordinary" if source else "rolled-back")
        )
        states.append({"state": outcome, "move": move, "target": move["targetLibrary"]})
    authority = b'"move": ' + json.dumps(move, ensure_ascii=True, sort_keys=True).encode()
    for offset, fragment in fragments:
        if not fragment:
            continue
        candidates = [
            _control_frame({"format": "dinkster.library-coordination/1", **state})
            for state in states
        ]
        candidates.append(_control_frame(_move_checkpoint(data[:offset], move, root)))
        if authority not in fragment or not any(frame.startswith(fragment) for frame in candidates):
            raise LibraryError(
                "recovery",
                "Library move did not finish: library coordination has an unproven damaged record. "
                "It must be recovered first.",
            )


def read_move_state(
    fd: int, *, move: dict[str, object] | None = None, root: Path | None = None
) -> tuple[dict[str, object] | None, bool]:
    """Only explicit move recovery may inspect an eligible uncheckpointed tail."""
    os.lseek(fd, 1, os.SEEK_SET)
    pending = bytearray()
    while chunk := os.read(fd, 64 * 1024):
        pending.extend(chunk)
    data = bytes(pending)
    records: list[dict[str, object]] = []
    fragments: list[tuple[int, bytes]] = []
    state: dict[str, object] | None = None
    checkpoint_root: Path | None = None
    offset = 0
    for line in data.splitlines(keepends=True):
        try:
            digest, raw = line[:-1].split(b" ", 1)
            if not line.endswith(b"\n") or hashlib.sha256(raw).hexdigest().encode() != digest:
                raise ValueError("incomplete frame")
        except ValueError:
            fragments.append((offset, line[:-1] if line.endswith(b"\n") else line))
            offset += len(line)
            continue
        try:
            value: object = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("invalid control record")
            document = cast("dict[str, object]", value)
            if document.get("format") != "dinkster.library-coordination/1":
                raise ValueError("invalid control record")
            if "checkpoint" in document:
                if document["checkpoint"] != {
                    "length": offset,
                    "sha256": hashlib.sha256(data[:offset]).hexdigest(),
                }:
                    raise ValueError("invalid checkpoint boundary or hash")
                authority = document.get("move")
                if not isinstance(authority, dict):
                    raise ValueError("invalid checkpoint authority")
                library = Path(cast("str", document["library"]))
                checkpoint_root = library
                _check_fragments(
                    fd,
                    data,
                    fragments,
                    records + [document],
                    cast("dict[str, object]", authority),
                    library,
                )
                fragments.clear()
            records.append(document)
            state = document
            offset += len(line)
        except (ValueError, TypeError, KeyError) as error:
            raise LibraryError(
                "recovery",
                "Library move did not finish: coordination state is damaged. "
                "It must be recovered first.",
            ) from error
    if fragments:
        if move is None or root is None:
            raise LibraryError(
                "recovery",
                "Library move did not finish: coordination state is incomplete. "
                "It must be recovered first.",
            )
        _check_fragments(fd, data, fragments, records, move, root)
    elif move is not None and root is not None:
        _move_history(fd, records, move, root)
    elif checkpoint_root is not None and state is not None:
        authority = state.get("move")
        if not isinstance(authority, dict):
            raise LibraryError(
                "recovery",
                "Library move did not finish: checkpoint lost its move authority. "
                "It must be recovered first.",
            )
        _move_history(fd, records, cast("dict[str, object]", authority), checkpoint_root)
    return state, bool(fragments)


def _lock_held(path: Path) -> bool:
    probe = NativeLock(path)
    try:
        probe.acquire(time.monotonic(), existing=True)
    except LibraryError as error:
        return error.code == "busy"
    except OSError:
        return False
    else:
        probe.release()
        return False


def _active_move_lock(state: dict[str, object]) -> bool:
    move = state.get("move")
    if not isinstance(move, dict):
        return False
    move = cast("dict[str, object]", move)
    try:
        journal = Path(cast("str", move["journal"]))
        if not journal.is_absolute() or journal.is_symlink():
            return False
        with open_read(journal, encoding="utf-8") as stream:
            document = json.load(stream)
        if document.get("stage") not in {
            "planned",
            "building",
            "starting",
            "complete",
            "rolled-back",
        }:
            return False
        source_root = Path(cast("str", document["relocation"]["sourceRoot"]))
        if journal.parent != source_root / "journal":
            return False
        return _lock_held(source_root / ".lock")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def inspect_pause(root: Path) -> str | None:
    """Return 'updating' or 'moving' while a live maintenance owner holds the library."""
    gate_path = root / "records-format.lock"
    if not os.path.lexists(gate_path):
        return None
    try:
        fd = _open_readonly(gate_path)
        try:
            state = read_state(fd) or {}
        finally:
            os.close(fd)
    except (OSError, LibraryError):
        return None
    kind = state.get("state")
    if kind in {"moving", "prepared"}:
        if (
            _lock_held(gate_path)
            or _lock_held(root / "records-lifetime.lock")
            or _active_move_lock(state)
        ):
            return "moving"
        return None
    if kind == "maintenance" and state.get("operation") in {"update", "migration"}:
        if (
            _lock_held(gate_path)
            or _lock_held(root / "records-lifetime.lock")
            or _lock_held(root / ".engine.lock")
        ):
            return "updating"
    return None


def pause_holder_name(root: Path) -> str | None:
    kind = inspect_pause(root)
    if kind == "updating":
        return "the library update"
    if kind == "moving":
        return "the library move"
    return None


def _incomplete_migration(root: Path) -> bool:
    journal = root / "record-migration.json"
    if not os.path.lexists(journal) or journal.is_symlink() or journal.is_junction():
        return False
    try:
        with open_read(journal, encoding="utf-8") as stream:
            raw: object = json.load(stream)
    except (OSError, ValueError):
        return True
    return not isinstance(raw, dict) or cast("dict[str, object]", raw).get("complete") is not True


def update_busy_error(root: Path, *, self_holds_gate: bool = False) -> LibraryError:
    holder = None if self_holds_gate else pause_holder_name(root)
    if _incomplete_migration(root):
        subject = holder or "another operation"
        return LibraryError(
            "busy",
            f"Library update failed: {subject} is still using the library. "
            "Your data and backup are kept.",
        )
    if holder == "the library move":
        return LibraryError("busy", "The library is still in use by the library move.")
    return LibraryError(
        "busy",
        "Library update did not start: it is still in use. Nothing was changed.",
    )


class Coordination:
    def __init__(
        self,
        root: Path,
        *,
        environment: Mapping[str, str] | None = None,
        deadline: float | None = None,
        wait_noticed: bool = False,
    ) -> None:
        self.root = root
        self.environment = os.environ if environment is None else environment
        self.gate = NativeLock(root / "records-format.lock")
        self.lifetime = NativeLock(root / "records-lifetime.lock", shared=True)
        self.deadline = 0.0
        self._preset_deadline = deadline
        self.state: dict[str, object] = {}
        self._gate_identity: tuple[int, int] | None = None
        self.wait_noticed = wait_noticed

    def _current_pause(self, kind: str | None = None) -> str | None:
        if kind is not None:
            return kind
        detected = inspect_pause(self.root)
        if (
            detected is None
            and "move" in self.state
            and self.state.get("state")
            in {
                "moving",
                "prepared",
            }
        ):
            return "moving"
        return detected

    def _notify_wait(self, kind: str | None = None) -> str | None:
        resolved = self._current_pause(kind)
        if self.wait_noticed or self.environment.get(WAIT_NOTICE_ENV) != "1":
            return resolved
        line = (
            "Waiting for the library move to finish...\n"
            if resolved == "moving"
            else "Waiting for the library update to finish...\n"
        )
        sys.stderr.write(line)
        sys.stderr.flush()
        self.wait_noticed = True
        return resolved

    def _busy_timeout(self, kind: str | None = None) -> LibraryError:
        resolved = self._current_pause(kind)
        if resolved == "updating":
            return LibraryError("busy", "The library is still in use by the library update.")
        if resolved == "moving":
            return LibraryError("busy", "The library is still in use by the library move.")
        return LibraryError("busy", "The library is still in use.")

    def _acquire_with_notice(self, lock: NativeLock) -> None:
        try:
            lock.acquire(time.monotonic())
        except LibraryError as error:
            if error.code != "busy":
                raise
            kind = self._notify_wait()
            try:
                lock.acquire(self.deadline)
            except LibraryError as timeout_error:
                if timeout_error.code == "busy":
                    raise self._busy_timeout(kind) from timeout_error
                raise

    @contextmanager
    def admission(self, *, migration: bool = False) -> Generator[Self]:
        self.deadline = (
            self._preset_deadline
            if self._preset_deadline is not None
            else time.monotonic() + WAIT_SECONDS
        )
        self.root.mkdir(parents=True, exist_ok=True)
        while True:
            self._acquire_with_notice(self.gate)
            released = False
            try:
                assert self.gate.fd is not None
                entry = os.fstat(self.gate.fd)
                self._gate_identity = (entry.st_dev, entry.st_ino)
                self.state = read_state(self.gate.fd) or {}
                if (
                    MOVE_ENV not in self.environment
                    and self.state.get("state") in {"moving", "prepared"}
                    and _active_move_lock(self.state)
                ):
                    self._notify_wait("moving")
                    if time.monotonic() >= self.deadline:
                        raise self._busy_timeout("moving")
                    self.gate.release()
                    released = True
                    time.sleep(min(0.05, max(0.0, self.deadline - time.monotonic())))
                    continue
                self.validate(migration=migration)
                yield self
                return
            finally:
                if not released:
                    self.gate.release()

    def validate(self, *, migration: bool = False) -> None:
        state = self.state.get("state")
        if MOVE_ENV in self.environment and state != "prepared":
            raise LibraryError("recovery", "Library move health authorization is no longer valid")
        if "move" in self.state:
            self._validate_move()
        if state == "retired":
            raise LibraryError(
                "moved", f"This library moved to {self.state.get('target')}. Use that path instead."
            )
        prepared = state == "prepared" and "move" in self.state
        if state in {"moving", "prepared", "rolled-back"} and not prepared:
            raise LibraryError(
                "recovery",
                "Library move did not finish: interrupted relocation. It must be recovered first.",
            )
        if state not in {None, "ordinary", "maintenance"} and not prepared:
            raise LibraryError(
                "recovery",
                "Library move did not finish: coordination state is incomplete. "
                "It must be recovered first.",
            )
        if state == "maintenance" and self.state.get("operation") == "cutover":
            raise LibraryError("cutover", "Finish the stopped library tools cutover first")
        journal = self.root / "record-migration.json"
        if journal.exists():
            with open_read(journal, encoding="utf-8") as stream:
                document = json.load(stream)
            if not migration and document.get("complete") is not True:
                raise LibraryError("migration", "Finish the interrupted library migration first")
        if not self.state and os.path.lexists(self.root / "records.sqlite"):
            raise LibraryError(
                "cutover", "Stop and update the library tools before the first library open"
            )
        if not self.state and any(_HISTORICAL.fullmatch(path.name) for path in self.root.iterdir()):
            raise LibraryError("cutover", "Finish the stopped library tools cutover first")

    def _validate_move(self) -> None:
        try:
            move = self.state["move"]
            if not isinstance(move, dict):
                raise ValueError("invalid library move authority")
            move = cast("dict[str, object]", move)
            transaction = move.get("transaction")
            if (
                not isinstance(transaction, str)
                or re.fullmatch("[0-9a-f]{32}", transaction) is None
            ):
                raise ValueError("invalid library move transaction")
            journal = Path(cast("str", move["journal"]))
            if not journal.is_absolute() or journal.is_symlink():
                raise ValueError("invalid library move journal")
            with open_read(journal, encoding="utf-8") as stream:
                document = json.load(stream)
            if (
                document.get("format") != "dinkster.journal/1"
                or document.get("operation") != "move"
            ):
                raise ValueError("invalid library move journal")
            relocation = document["relocation"]
            if journal.parent != Path(relocation["sourceRoot"]) / "journal":
                raise ValueError("library move journal is not authoritative")
            for key in (
                "transaction",
                "sourceLibrary",
                "targetLibrary",
                "sourceLibraryIdentity",
                "targetLibraryIdentity",
            ):
                if relocation[key] != move[key]:
                    raise ValueError("library move authority changed")
            source = Path(cast("str", move["sourceLibrary"]))
            target = Path(cast("str", move["targetLibrary"]))
            root = self.root.resolve()
            if not source.is_absolute() or not target.is_absolute() or source == target:
                raise ValueError("invalid library move roots")
            if root not in {source, target}:
                raise ValueError("library move belongs to another library")
            entry = root.stat()
            identity = move["sourceLibraryIdentity" if root == source else "targetLibraryIdentity"]
            if identity != [entry.st_dev, entry.st_ino]:
                raise ValueError("library move directory identity changed")
            decision = document["stage"]
            if decision not in {"planned", "building", "starting", "complete", "rolled-back"}:
                raise ValueError("invalid library move decision")
            if root == source:
                if decision == "complete":
                    raise LibraryError(
                        "moved", f"This library moved to {target}. Use that path instead."
                    )
                if decision != "rolled-back" or self.state.get("state") not in {
                    "ordinary",
                    "maintenance",
                }:
                    raise LibraryError(
                        "recovery",
                        "Library move did not finish: interrupted relocation. "
                        "It must be recovered first.",
                    )
                return
            if self.state.get("state") == "prepared" and decision not in {
                "complete",
                "rolled-back",
            }:
                if json.loads(self.environment.get(MOVE_ENV, "null")) == move:
                    return
            if self.state.get("state") in {"ordinary", "maintenance"} and decision == "complete":
                descriptor = os.open(
                    source / "records-format.lock",
                    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0),
                )
                try:
                    retired = read_state(descriptor)
                finally:
                    os.close(descriptor)
                if (
                    retired is not None
                    and retired.get("state") == "retired"
                    and retired.get("move") == move
                ):
                    return
            raise LibraryError(
                "recovery",
                "Library move did not finish: interrupted relocation. It must be recovered first.",
            )
        except LibraryError:
            raise
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            detail = str(error).rstrip(".")
            raise LibraryError(
                "recovery",
                f"Library move did not finish: {detail}. It must be recovered first.",
            ) from error

    @contextmanager
    def maintenance(self, operation: str) -> Generator[Self]:
        admission = self.admission(migration=operation == "migration")
        try:
            admission.__enter__()
        except LibraryError as error:
            if error.code == "busy" and operation in {"update", "migration"}:
                raise update_busy_error(self.root) from error
            raise
        try:
            try:
                self.exclusive(operation)
                yield self
                self.validate(migration=operation == "migration")
                journal = self.root / "record-migration.json"
                if journal.exists():
                    with open_read(journal, encoding="utf-8") as stream:
                        if json.load(stream).get("complete") is not True:
                            return
                self.publish("ordinary")
            finally:
                self.lifetime.release()
        except BaseException as exc:
            admission.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            admission.__exit__(None, None, None)

    def repair_move(self, move: dict[str, object]) -> None:
        """Append a checkpoint only while both move lifetimes are held exclusively."""
        assert self.gate.fd is not None
        assert self.lifetime.fd is not None and not self.lifetime.shared
        state, damaged = read_move_state(self.gate.fd, move=move, root=self.root)
        self.state = state or {}
        if not damaged:
            return
        if time.monotonic() >= self.deadline:
            raise LibraryError("busy", "Library recovery ownership deadline expired")
        os.lseek(self.gate.fd, 1, os.SEEK_SET)
        prefix = bytearray()
        while chunk := os.read(self.gate.fd, 64 * 1024):
            prefix.extend(chunk)
        os.lseek(self.gate.fd, 0, os.SEEK_END)
        os.write(self.gate.fd, b"\n")
        document = _move_checkpoint(bytes(prefix) + b"\n", move, self.root)
        self.publish(
            cast("str", document["state"]),
            move=move,
            library=str(self.root),
            checkpoint=document["checkpoint"],
        )

    def publish(self, state: str, **fields: object) -> None:
        assert self.gate.fd is not None
        if "move" in self.state and "move" not in fields:
            fields["move"] = self.state["move"]
            if self.state.get("state") == "prepared" and state in {"ordinary", "maintenance"}:
                state = "prepared"
        document = {"format": "dinkster.library-coordination/1", "state": state, **fields}
        frame = _control_frame(document)
        end = os.lseek(self.gate.fd, 0, os.SEEK_END)
        if end == 0:
            os.write(self.gate.fd, b"\0")
        view = memoryview(frame)
        while view:
            view = view[os.write(self.gate.fd, view) :]
        os.fsync(self.gate.fd)
        if os.name != "nt":
            descriptor = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        self.state = document

    def shared(self) -> None:
        self.lifetime.shared = True
        self._acquire_with_notice(self.lifetime)

    def exclusive(self, operation: str) -> None:
        previous = dict(self.state)
        self.lifetime.release()
        self.publish("maintenance", operation=operation)
        self.lifetime.shared = False
        try:
            try:
                self.lifetime.acquire(time.monotonic())
            except LibraryError as error:
                if error.code != "busy":
                    raise
                self._notify_wait("updating" if operation in {"update", "migration"} else None)
                self.lifetime.acquire(self.deadline)
        except LibraryError as error:
            if previous.get("state") in {None, "ordinary"} and operation in {
                "update",
                "migration",
            }:
                extra = {
                    key: value for key, value in previous.items() if key not in {"format", "state"}
                }
                if not _incomplete_migration(self.root):
                    self.publish("ordinary", **extra)
            if error.code == "busy" and operation in {"update", "migration"}:
                raise update_busy_error(self.root, self_holds_gate=True) from error
            raise

    def resume(self, **fields: object) -> None:
        self.publish("ordinary", **fields)
        self.lifetime.release()
        self.shared()

    def needs_drain(self) -> bool:
        try:
            fd = _open_readonly(self.gate.path)
            try:
                entry = os.fstat(fd)
                if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
                    return True
                current = self.gate.path.stat(follow_symlinks=False)
                if (entry.st_dev, entry.st_ino) != (current.st_dev, current.st_ino):
                    return True
                if (
                    self._gate_identity is not None
                    and (entry.st_dev, entry.st_ino) != self._gate_identity
                ):
                    return True
                state = read_state(fd) or {}
            finally:
                os.close(fd)
            if state != self.state:
                return True
            if self.state.get("state") == "prepared":
                self.validate()
            return False
        except (OSError, LibraryError):
            return True


def stopped_cutover(root: Path, *, environment: Mapping[str, str] | None = None) -> None:
    """Called only behind the selected tools' stopped update/launch boundary."""
    coordination = Coordination(root, environment=environment)
    root.mkdir(parents=True, exist_ok=True)
    coordination.deadline = time.monotonic() + WAIT_SECONDS
    coordination.gate.acquire(coordination.deadline)
    try:
        assert coordination.gate.fd is not None
        current = read_state(coordination.gate.fd)
        if current is not None and not (
            current.get("state") == "maintenance" and current.get("operation") == "cutover"
        ):
            coordination.state = current
            coordination.validate(migration=True)
            return
        coordination.exclusive("cutover")
        # Listing errors are not an empty census. Old tools must already be stopped.
        candidates = list(root.iterdir())
        for path in candidates:
            if not _HISTORICAL.fullmatch(path.name):
                continue
            before = path.lstat()
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size:
                continue
            lock = NativeLock(path)
            lock.acquire(coordination.deadline)
            assert lock.fd is not None
            held = os.fstat(lock.fd)
            lock.release()
            after = path.lstat()
            if (before.st_dev, before.st_ino) != (held.st_dev, held.st_ino) or before != after:
                raise LibraryError("cutover", "Historical helper identity changed during cutover")
            path.unlink()
        coordination.publish("ordinary")
    finally:
        coordination.lifetime.release()
        coordination.gate.release()
