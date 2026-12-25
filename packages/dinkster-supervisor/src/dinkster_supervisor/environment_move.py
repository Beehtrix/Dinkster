"""Relocate a project without abandoning its original data before destination health."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import time
import uuid
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from dinkster_library import LibraryError
from dinkster_library._helper_locks import (
    COORDINATION_NAMES,
    Coordination,
    pause_holder_name,
    read_move_state,
    read_state,
)
from dinkster_store import object_path
from dinkster_store.primitives import read_text

from .environment_collection import recover_store_collection
from .environment_constraints import requirement_hashes
from .environment_generations import build_generation, link_file, pack_operation, verify_base_inputs
from .environment_progress import preparation_progress
from .environment_runtime import (
    engine_assignments,
    record_stopped_engine,
    require_idle,
    start_engine,
    stop_engine,
)
from .environment_state import (
    EnvironmentError,
    Generation,
    Journal,
    atomic_write,
    content_digest,
    digest,
    durable_rename,
    interpreter,
    journal_paths,
    library_root,
    read_current,
    read_document,
    write_document,
    writer_lock,
)
from .environment_stores import (
    register_project,
    registered_stores,
    registry_path,
    restore_setup_registration,
    select_store,
    setup_registration,
    store_projects,
    unregister_project,
    volume,
)


def copy_tree(
    source: Path,
    target: Path,
    *,
    dirs_exist_ok: bool = False,
    ignore: Callable[[str, list[str]], set[str]] | None = None,
    copy_function: Callable[[str, str], str] = shutil.copy2,
) -> None:
    """Copy a tree without following links or losing Windows directory-link types."""
    entries = list(source.iterdir())
    ignored: set[str] = set() if ignore is None else ignore(str(source), [p.name for p in entries])
    target.mkdir(parents=True, exist_ok=dirs_exist_ok)
    for first in entries:
        if first.name in ignored:
            continue
        second = target / first.name
        if first.is_symlink():
            # CPython 3.12 copytree(symlinks=True) loses Windows directory-link types.
            os.symlink(os.readlink(first), second, target_is_directory=first.is_dir())
            shutil.copystat(first, second, follow_symlinks=False)
        elif first.is_dir():
            copy_tree(
                first,
                second,
                dirs_exist_ok=dirs_exist_ok,
                ignore=ignore,
                copy_function=copy_function,
            )
        else:
            copy_function(str(first), str(second))
    shutil.copystat(source, target)


def _retained_lock(name: str) -> bool:
    return (
        name
        in COORDINATION_NAMES | {".lock", ".engine.lock", ".state.lock", "records-references.lock"}
        or re.fullmatch(
            r"(?:\.working|engine-lifetime|engine-references)-[a-f0-9]{32}(?:-[a-f0-9]{32})?\.lock",
            name,
        )
        is not None
    )


def _files(root: Path, journal: str = "", *, exclude: Path | None = None) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if (
            _retained_lock(path.name)
            or (exclude is not None and path.is_relative_to(exclude))
            or name == journal
            or name.startswith("runtime/")
        ):
            continue
        if path.is_symlink():
            if Path(os.readlink(path)).is_absolute() or not path.resolve().is_relative_to(root):
                raise EnvironmentError("move requires relative links within the environment")
            files[name] = "link:" + os.readlink(path)
        elif path.is_file():
            files[name] = content_digest(path)
    return files


@dataclass(frozen=True)
class MovePlan:
    source: Path
    target: Path
    source_store: Path
    target_store: Path
    current: int
    files: dict[str, str]
    source_library: Path
    target_library: Path

    @property
    def cross_volume(self) -> bool:
        return volume(self.source) != volume(self.target)


class MoveRefused(EnvironmentError):
    def __init__(self, code: str, detail: str, *, needed_bytes: int | None = None) -> None:
        super().__init__(detail)
        self.code = code
        self.needed_bytes = needed_bytes


def _library_binding(source: Path, target: Path) -> tuple[Path, Path]:
    library = Path(library_root(source)).resolve()
    if not library.is_relative_to(source):
        return library, library
    for store in registered_stores().values():
        for name in store_projects(Path(store)):
            other = Path(name).resolve()
            if other == source:
                continue
            if not other.is_dir():
                raise EnvironmentError("cannot verify a registered installation's library binding")
            if Path(library_root(other)).resolve() == library:
                return library, library
    return library, target / library.relative_to(source)


@contextmanager
def _library_ownership(
    path: Path,
    journal: Journal,
    *,
    prepare: bool = False,
    unpublished: Path | None = None,
    reuse: bool = False,
) -> Generator[dict[str, Coordination]]:
    _checked_move(path, journal)
    authorization = _move_authorization(path, journal)
    if authorization is None:
        yield {}
        return
    deadline = time.monotonic() + 30
    owners = {
        key: Coordination(
            unpublished
            if key == "targetLibrary" and unpublished is not None
            else Path(cast("str", authorization[key]))
        )
        for key in ("sourceLibrary", "targetLibrary")
    }
    ordered = [
        owners[key]
        for key in sorted(owners, key=lambda key: os.path.normcase(cast("str", authorization[key])))
    ]
    damaged: set[Path] = set()
    try:
        for owner in ordered:
            entry = owner.root.stat(follow_symlinks=False)
            key = (
                "sourceLibraryIdentity"
                if owner is owners["sourceLibrary"]
                else "targetLibraryIdentity"
            )
            if owner.root.resolve() != owner.root or authorization[key] != [
                entry.st_dev,
                entry.st_ino,
            ]:
                raise EnvironmentError("move library directory identity changed")
            owner.deadline = deadline
            try:
                owner.gate.acquire(deadline, existing=not prepare or reuse)
            except LibraryError as error:
                if prepare and error.code == "busy":
                    holder = pause_holder_name(owner.root)
                    relocation = cast("dict[str, object]", journal.relocation)
                    target_root = Path(cast("str", relocation["targetRoot"]))
                    reservation = target_root.parent / (".dinkster-move-" + path.stem)
                    rolled = replace(
                        journal,
                        stage="rolled-back",
                        relocation=relocation | {"rollbackComplete": True},
                    )
                    rolled.write(path)
                    if reuse:
                        rolled.write(target_root / "journal" / path.name)
                    elif unpublished is not None and reservation.exists():
                        shutil.rmtree(reservation)
                    raise MoveRefused(
                        "library-busy",
                        f"Library move did not start: {holder or 'it'} is still in use. "
                        "Nothing was moved.",
                    ) from error
                raise
            assert owner.gate.fd is not None
            if prepare:
                owner.state = read_state(owner.gate.fd) or {}
            else:
                state, torn = read_move_state(owner.gate.fd, move=authorization, root=owner.root)
                owner.state = state or {}
                if torn:
                    damaged.add(owner.root)
        _checked_move(path, journal)
        if prepare:
            owners["sourceLibrary"].validate()
            target = owners["targetLibrary"]
            if reuse:
                previous = target.state.get("move")
                if not isinstance(previous, dict) or target.state.get("state") != "rolled-back":
                    raise EnvironmentError("retained move destination ownership cannot be verified")
                assert target.gate.fd is not None
                read_move_state(
                    target.gate.fd, move=cast("dict[str, object]", previous), root=target.root
                )
            if (
                owners["targetLibrary"].state
                and owners["targetLibrary"].state.get("state") != "rolled-back"
            ):
                raise EnvironmentError("move destination library was already admitted")
        else:
            for key, owner in owners.items():
                if owner.root in damaged:
                    continue
                if owner.state.get("move") != authorization:
                    if journal.stage == "complete":
                        raise EnvironmentError("move library ownership cannot be verified")
                    if key == "sourceLibrary":
                        owner.validate()
                    elif owner.state and owner.state.get("state") != "rolled-back":
                        raise EnvironmentError("move destination library was already admitted")
        for key, state in (("sourceLibrary", "moving"), ("targetLibrary", "prepared")):
            if owners[key].root not in damaged:
                owners[key].publish(state, move=authorization)
        for owner in ordered:
            owner.lifetime.shared = False
            try:
                owner.lifetime.acquire(deadline, existing=not prepare or reuse)
            except LibraryError as error:
                if prepare and error.code == "busy":
                    relocation = cast("dict[str, object]", journal.relocation)
                    target_root = Path(cast("str", relocation["targetRoot"]))
                    marker_root = (
                        target_root
                        if reuse
                        else target_root.parent / (".dinkster-move-" + path.stem)
                    )
                    marker = marker_root / "journal" / path.name
                    rolled = replace(journal, stage="rolled-back")
                    rolled.write(path)
                    rolled.write(marker)
                    _publish_move_outcome(path, rolled, owners, committed=False)
                    finished = replace(rolled, relocation=relocation | {"rollbackComplete": True})
                    finished.write(path)
                    finished.write(marker)
                    raise MoveRefused(
                        "library-busy",
                        "Library move did not start: it is still in use. Nothing was moved.",
                    ) from error
                raise
        _checked_move(path, journal)
        for key, owner in owners.items():
            entry = owner.root.stat(follow_symlinks=False)
            if owner.root.resolve() != owner.root or authorization[key + "Identity"] != [
                entry.st_dev,
                entry.st_ino,
            ]:
                raise EnvironmentError("move library directory identity changed")
        if not prepare:
            for owner in ordered:
                assert owner.gate.fd is not None
                read_move_state(owner.gate.fd, move=authorization, root=owner.root)
            for owner in ordered:
                owner.repair_move(authorization)
        yield owners
    finally:
        for owner in reversed(ordered):
            owner.lifetime.release()
            owner.gate.release()


def _publish_move_outcome(
    path: Path, journal: Journal, owners: dict[str, Coordination], *, committed: bool
) -> None:
    authorization = _move_authorization(path, journal)
    if authorization is None:
        return
    for key, state in (
        ("sourceLibrary", "retired" if committed else "ordinary"),
        ("targetLibrary", "ordinary" if committed else "rolled-back"),
    ):
        owner = owners[key]
        owner.state = {"state": state, "move": authorization}
        owner.publish(state, move=authorization, target=authorization["targetLibrary"])


def _remove_data(root: Path, *, retained: set[Path], files: dict[str, str]) -> None:
    directories: set[Path] = {root}
    for name in files:
        entry = root / name
        if any(entry == path or entry.is_relative_to(path) for path in retained):
            continue
        if entry.is_symlink() or entry.exists():
            entry.unlink()
        directories.update(
            parent for parent in entry.parents if parent.is_relative_to(root) and parent != root
        )
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        if not directory.exists():
            continue
        if os.name != "nt":
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        if directory != root and not any(directory.iterdir()):
            directory.rmdir()


def _verified_rolled_back_markers(target: Path, pending: Path | None = None) -> set[str]:
    verified: set[str] = set()
    for marker in journal_paths(target):
        if marker == pending:
            continue
        journal = Journal.read(marker)
        if journal.stage != "rolled-back" or journal.relocation is None:
            continue
        if journal.relocation.get("targetRoot") != str(target):
            continue
        source = Path(cast("str", journal.relocation["sourceRoot"]))
        authority = Journal.read(source / "journal" / marker.name)
        if authority.stage == "rolled-back" and authority.relocation == journal.relocation:
            verified.add(marker.relative_to(target).as_posix())
    return verified


def _reusable_target(target: Path, *, pending: Path | None = None) -> bool:
    if target.is_symlink() or not target.is_dir():
        return False
    markers = [marker for marker in journal_paths(target) if marker != pending]
    if not markers:
        return False
    if len(_verified_rolled_back_markers(target, pending=pending)) != len(markers):
        return False
    return all(
        _retained_lock(entry.name) or entry.is_relative_to(target / "journal")
        for entry in target.rglob("*")
        if entry.is_file() or entry.is_symlink()
    )


def _source_files(source: Path, path: Path, journal: Journal) -> dict[str, str]:
    relocation = cast("dict[str, object]", journal.relocation)
    if "sourceLibrary" not in relocation:
        return _files(source, "journal/" + path.name)
    library = Path(cast("str", relocation["sourceLibrary"]))
    stationary = relocation["sourceLibrary"] == relocation["targetLibrary"]
    return _files(source, "journal/" + path.name, exclude=library if stationary else None)


def _required_cache(source: Path, store: Path) -> dict[str, set[str]]:
    required: dict[str, set[str]] = {"bases": set(), "engines": set(), "wheels": set()}
    for tree in (source / "builds").iterdir():
        record = Generation.read(tree / "build.json")
        required["bases"].add(record.base[7:])
        required["engines"].add(record.engine_release[7:])
        required["wheels"].update(requirement_hashes(read_text(tree / "constraints.txt")))
        if (tree / "packs").exists():
            references = pack_operation(
                "references",
                generation=tree,
                store=store,
                variant=record.variant,
                worker_protocol=record.worker_protocol,
                own_environment_size=0,
                in_process_packs=record.in_process_packs,
            )
            hashes = references.get("wheelHashes")
            if not isinstance(hashes, list):
                raise EnvironmentError("pack references require wheelHashes")
            required["wheels"].update(
                digest("sha256:" + str(sha))[7:] for sha in cast("list[object]", hashes)
            )
    return required


def plan_move(source: Path, target: Path, data: Path | None) -> MovePlan:
    if not target.is_absolute() or target.is_symlink():
        raise EnvironmentError("move destination must be absolute and unlinked")
    target = target.resolve()
    source = source.resolve()
    if target.is_relative_to(source):
        raise MoveRefused("inside-installation", "destination is inside the installation")
    if target.exists() and not _reusable_target(target):
        raise MoveRefused("destination-exists", "destination already exists")
    if source.is_relative_to(target):
        raise EnvironmentError("move requires a new destination outside the environment")
    if not target.parent.is_dir():
        raise MoveRefused("parent-missing", "move destination parent must exist")
    current = read_current(source)
    if current is None:
        raise EnvironmentError("environment has no active snapshot")
    store = Path(read_text(source / "store", encoding="utf-8").strip())
    if not store.is_absolute() or store.is_symlink() or (source / "store").is_symlink():
        raise EnvironmentError("move requires an absolute unlinked store")
    destination_store = select_store(
        target, data or (store if volume(source) == volume(target) else None)
    )
    if str(source) not in store_projects(store):
        raise EnvironmentError("move source is not registered with its store")
    for path in journal_paths(source):
        if Journal.read(path).incomplete:
            raise EnvironmentError("incomplete environment operation requires recovery first")
    for tree in (source / "builds").iterdir():
        generation = Generation.read(tree / "build.json")
        if tree.is_symlink() or str(generation.number) != tree.name or generation.drift(tree):
            raise EnvironmentError("move requires intact retained snapshots")
        if generation.number != current and any(
            row["running"] for row in engine_assignments(source, generation.number)
        ):
            raise EnvironmentError("stop engines in inactive snapshots before move")
    require_idle(source)
    needed = sum(p.stat().st_size for p in source.rglob("*") if p.is_file())
    if destination_store != store:
        for category, identities in _required_cache(source, store).items():
            for identity in identities:
                entry = object_path(store / category, "sha256:" + identity)
                if (
                    entry.exists()
                    and not object_path(destination_store / category, "sha256:" + identity).exists()
                ):
                    needed += sum(p.stat().st_size for p in entry.rglob("*") if p.is_file())
    if shutil.disk_usage(target.parent).free < needed:
        raise MoveRefused(
            "insufficient-space", "destination has insufficient space", needed_bytes=needed
        )
    first, second = _library_binding(source, target)
    return MovePlan(
        source,
        target,
        store,
        destination_store,
        current,
        _files(source, exclude=first if first == second else None),
        first,
        second,
    )


def moved_to(root: Path) -> Path | None:
    for path in sorted(journal_paths(root)):
        record = Journal.read(path)
        if record.relocation is not None and record.stage == "complete":
            if record.relocation["sourceRoot"] == str(root.resolve()):
                return Path(cast("str", record.relocation["targetRoot"]))
    return None


def moved_library_to(root: Path) -> Path | None:
    for path in sorted(journal_paths(root)):
        record = Journal.read(path)
        if record.relocation is not None and record.stage == "complete":
            if record.relocation["sourceRoot"] == str(root.resolve()):
                source_lib = record.relocation.get("sourceLibrary")
                target_lib = record.relocation.get("targetLibrary")
                if (
                    not isinstance(source_lib, str)
                    or not isinstance(target_lib, str)
                    or not source_lib
                    or not target_lib
                    or source_lib == target_lib
                ):
                    return None
                if (Path(source_lib) / "records-format.lock").is_file():
                    with Coordination(
                        Path(source_lib),
                        environment={**os.environ, "DINKSTER_LIBRARY_WAIT_NOTICE": "1"},
                    ).admission():
                        pass
                return Path(target_lib)
    return None


def _resume(root: Path, journal: Journal) -> None:
    for binding in journal.bindings:
        if binding["running"]:
            start_engine(
                root,
                journal.target,
                cast("str", binding["name"]),
                cast("int", binding["port"]),
                tuple(cast("list[str]", binding["gpus"])),
                sandbox_packs=binding.get("sandboxPacks") is True,
            )
        elif not binding.get("healthProbe"):
            record_stopped_engine(
                root,
                journal.target,
                cast("str", binding["name"]),
                cast("int", binding["port"]),
                tuple(cast("list[str]", binding["gpus"])),
                sandbox_packs=binding.get("sandboxPacks") is True,
            )


def _move_authorization(path: Path, journal: Journal) -> dict[str, object] | None:
    relocation = cast("dict[str, object]", journal.relocation)
    if (
        "transaction" not in relocation
        or "sourceLibraryIdentity" not in relocation
        or "targetLibraryIdentity" not in relocation
        or relocation["sourceLibrary"] == relocation["targetLibrary"]
    ):
        return None
    return {"journal": str(path)} | {
        key: relocation[key]
        for key in (
            "transaction",
            "sourceLibrary",
            "targetLibrary",
            "sourceLibraryIdentity",
            "targetLibraryIdentity",
        )
    }


def _move_identity(journal: Journal) -> tuple[object, ...]:
    if journal.operation != "move" or journal.relocation is None:
        raise EnvironmentError("move journal authority cannot be verified")
    return (
        journal.operation,
        journal.previous,
        journal.target,
        journal.bindings,
        journal.setup_registration,
        *(
            journal.relocation.get(key)
            for key in (
                "sourceRoot",
                "targetRoot",
                "sourceStore",
                "targetStore",
                "transaction",
                "sourceLibrary",
                "targetLibrary",
                "sourceLibraryIdentity",
                "targetLibraryIdentity",
            )
        ),
    )


def _checked_move(path: Path, expected: Journal, *, allow_progress: bool = False) -> Journal:
    current = Journal.read(path)
    if _move_identity(current) != _move_identity(expected):
        raise EnvironmentError("move journal authority changed; retry recovery")
    relocation = cast("dict[str, object]", current.relocation)
    source = Path(cast("str", relocation["sourceRoot"]))
    target = Path(cast("str", relocation["targetRoot"]))
    if (
        path.parent != source / "journal"
        or path.is_symlink()
        or path.is_junction()
        or path.resolve() != path
        or source.resolve() != source
        or target.resolve() != target
    ):
        raise EnvironmentError("move journal is not at its authoritative unlinked path")
    predecessors = {
        "planned": {"planned"},
        "building": {"planned", "building"},
        "starting": {"planned", "building", "starting"},
        "complete": {"planned", "building", "starting", "complete"},
        "rolled-back": {"planned", "building", "starting", "rolled-back"},
    }.get(current.stage, set())
    if expected.stage not in predecessors or (
        not allow_progress and current.stage != expected.stage
    ):
        raise EnvironmentError("move journal decision changed; retry recovery")
    if not target.exists():
        if current.stage == "complete":
            raise EnvironmentError("committed move destination disappeared")
        target = target.parent / (".dinkster-move-" + path.stem)
        if not target.exists():
            return current
    marker = target / "journal" / path.name
    if marker.is_symlink() or marker.is_junction() or marker.resolve() != marker:
        raise EnvironmentError("move destination journal must not be linked")
    claimed = Journal.read(marker)
    if _move_identity(claimed) != _move_identity(current):
        raise EnvironmentError("move destination journal authority cannot be verified")
    if claimed.stage not in predecessors:
        raise EnvironmentError("move destination journal decision conflicts with source")
    return current


def _clean_source(path: Path, journal: Journal) -> None:
    with _library_ownership(path, journal) as owners:
        try:
            _clean_source_data(path, journal)
        finally:
            _publish_move_outcome(path, journal, owners, committed=True)
        relocation = cast("dict[str, object]", journal.relocation)
        journal = replace(journal, relocation=relocation | {"cleanupComplete": True})
        journal.write(path)
        target = Path(cast("str", relocation["targetRoot"]))
        journal.write(target / "journal" / path.name)


def _clean_source_data(path: Path, journal: Journal) -> None:
    relocation = cast("dict[str, object]", journal.relocation)
    source = Path(cast("str", relocation["sourceRoot"]))
    target = Path(cast("str", relocation["targetRoot"]))
    copied = cast("dict[str, str]", relocation["sourceFiles"])
    remaining = _source_files(source, path, journal)
    if any(copied.get(name) != identity for name, identity in remaining.items()):
        raise EnvironmentError("source changed after move; refusing source cleanup")
    if any(row["running"] for row in engine_assignments(source, journal.target)):
        raise EnvironmentError("source engine restarted; refusing source cleanup")
    journal.write(target / "journal" / path.name)
    store = Path(cast("str", relocation["sourceStore"]))
    unregister_project(source, store)
    retained = {source / "journal"}
    if relocation.get("sourceLibrary") == relocation.get("targetLibrary"):
        retained.add(Path(cast("str", relocation["sourceLibrary"])))
    _remove_data(source, retained=retained, files=remaining)


def _relocated_library_files(target: Path, target_library: Path) -> set[str]:
    relative = target_library.relative_to(target)
    return {
        (relative / name).as_posix()
        for name in (
            "records.sqlite",
            "records.sqlite-wal",
            "records.sqlite-shm",
            "records.sqlite-journal",
            "library-format.json",
            "mounts.toml",
            "vault/.produced-assets.sqlite",
            "vault/.produced-assets.sqlite-wal",
            "vault/.produced-assets.sqlite-shm",
            "vault/.produced-assets.sqlite-journal",
            "vault/.leases/.produced-collection/gate.lock",
        )
    }


def _owned_target_file(
    name: str,
    identity: str,
    journal: Journal,
    target: Path,
    *,
    retained_markers: set[str],
) -> bool:
    if name in retained_markers:
        return True
    relocation = cast("dict[str, object]", journal.relocation)
    relocating = "targetLibrary" in relocation and relocation.get(
        "sourceLibrary"
    ) != relocation.get("targetLibrary")
    library_files: set[str] = (
        _relocated_library_files(target, Path(cast("str", relocation["targetLibrary"])))
        if relocating
        else set()
    )
    recorded = relocation.get("targetFiles")
    if isinstance(recorded, dict):
        expected = cast("dict[str, str]", recorded)
        if expected.get(name) == identity:
            return True
        if name == "environment-id" and name not in expected:
            return True
        started = {
            cast("str", binding["name"])
            for binding in journal.bindings
            if binding["running"] or binding.get("healthProbe")
        }
        if Path(name).is_relative_to(f"engine-state/{journal.target}") or any(
            Path(name).is_relative_to(f"engine-state/{engine}")
            or name in {f"node-tables/{engine}.json", f"node-tables/.{engine}.json.pending"}
            for engine in started
        ):
            return True
        if relocating:
            leases = (
                Path(cast("str", relocation["targetLibrary"])).relative_to(target)
                / "vault/.leases/.produced-collection"
            )
            if (
                Path(name).parent == leases
                and re.fullmatch(r"owner-[a-f0-9]{32}\.lock", Path(name).name) is not None
            ):
                return True
        return name in library_files
    source_files = cast("dict[str, str]", relocation.get("sourceFiles", {}))
    if source_files.get(name) == identity:
        return True
    if name in {"environment.json", "store", "current"} | library_files:
        return True
    parts = Path(name).parts
    if name in source_files and (
        (parts[:1] == ("builds",) and parts[-1] == "pyvenv.cfg")
        or (parts[:1] == ("engine-state",) and parts[-1] in {"state.json", "owner.json"})
    ):
        return True
    if relocation.get("sourceStore") != relocation.get("targetStore") and len(parts) > 1:
        builds = {
            Path(entry).parts[1]
            for entry in source_files
            if Path(entry).parts[:1] == ("builds",) and len(Path(entry).parts) > 1
        }
        if parts[:1] == ("builds",) and parts[1] in builds:
            return True
    return False


def _recover(path: Path) -> None:
    journal = Journal.read(path)
    journal = _checked_move(path, journal)
    relocation = cast("dict[str, object]", journal.relocation)
    source = Path(cast("str", relocation["sourceRoot"]))
    target = Path(cast("str", relocation["targetRoot"]))
    if (
        relocation.get("sourceLibrary") != relocation.get("targetLibrary")
        and _move_authorization(path, journal) is None
        and target.exists()
    ):
        # Publication may have preceded fencing; even a matching marker cannot
        # prove that data subsequently written here belongs to the move.
        raise EnvironmentError("move destination library ownership cannot be verified")
    if journal.stage == "complete":
        with _library_ownership(path, journal) as owners:
            _publish_move_outcome(path, journal, owners, committed=True)
            register_project(target, Path(cast("str", relocation["targetStore"])))
        try:
            _clean_source(path, journal)
        finally:
            _resume(target, journal)
        return
    if journal.stage == "rolled-back" and relocation.get("rollbackComplete") is True:
        return
    reservation = target.parent / (".dinkster-move-" + path.stem)
    if target.exists():
        if reservation.exists() or reservation.is_symlink():
            raise EnvironmentError("published move has an unexpected reservation")
        _checked_move(path, journal)
        marker = target / "journal" / path.name
        for binding in journal.bindings:
            stop_engine(target, cast("str", binding["name"]), generation=journal.target)
        with _library_ownership(path, journal) as owners:
            files = _files(target, "journal/" + path.name)
            retained_markers = _verified_rolled_back_markers(target, pending=marker)
            if any(
                not _owned_target_file(
                    name, identity, journal, target, retained_markers=retained_markers
                )
                for name, identity in files.items()
            ):
                raise EnvironmentError("move destination changed; refusing rollback cleanup")
            if journal.setup_registration is not None:
                restore_setup_registration(target, journal.setup_registration)
            retained = {marker, *(target / entry for entry in retained_markers)}
            if "targetLibrary" in relocation and relocation.get("sourceLibrary") == relocation.get(
                "targetLibrary"
            ):
                retained.add(Path(cast("str", relocation["targetLibrary"])))
            runtime = target / "runtime"
            runtime_files: dict[str, str] = {}
            if os.path.lexists(runtime):
                for entry in (runtime, *runtime.rglob("*")):
                    if entry.is_symlink() or entry.is_junction():
                        raise EnvironmentError("move destination runtime must not be linked")
                    if entry.is_file() and not _retained_lock(entry.name):
                        runtime_files[entry.relative_to(target).as_posix()] = ""
            _remove_data(target, retained=retained, files=files | runtime_files)
            if runtime.is_dir():
                for directory in sorted(
                    (runtime, *(entry for entry in runtime.rglob("*") if entry.is_dir())),
                    key=lambda entry: len(entry.parts),
                    reverse=True,
                ):
                    if not any(directory.iterdir()):
                        directory.rmdir()
            journal = replace(journal, stage="rolled-back")
            journal.write(path)
            journal.write(marker)
            _publish_move_outcome(path, journal, owners, committed=False)
            journal = replace(journal, relocation=relocation | {"rollbackComplete": True})
            journal.write(path)
            journal.write(marker)
    else:
        if _move_authorization(path, journal) is not None:
            library = reservation / Path(cast("str", relocation["targetLibrary"])).relative_to(
                target
            )
            marker = reservation / "journal" / path.name
            with _library_ownership(path, journal, unpublished=library) as owners:
                # Unpublished preparation owns only its marker and native skeleton.
                # Retain them: waiters may already have opened these same inodes.
                retained = {
                    marker,
                    library / "records-format.lock",
                    library / "records-lifetime.lock",
                }
                directories = {reservation, *marker.parents, *library.parents, library}
                if any(
                    entry.is_symlink()
                    or entry.is_junction()
                    or entry not in (directories if entry.is_dir() else retained)
                    for entry in reservation.rglob("*")
                ):
                    raise EnvironmentError("unpublished move reservation contains unexpected data")
                journal = replace(journal, stage="rolled-back")
                journal.write(path)
                journal.write(marker)
                _publish_move_outcome(path, journal, owners, committed=False)
                journal = replace(journal, relocation=relocation | {"rollbackComplete": True})
                journal.write(path)
                journal.write(marker)
        else:
            if reservation.exists() or reservation.is_symlink():
                raise EnvironmentError("unpublished move reservation ownership cannot be verified")
            journal = replace(journal, stage="rolled-back")
            journal.write(path)
    _resume(source, journal)


def recover_moves(root: Path) -> None:
    for local in sorted(journal_paths(root)):
        record = Journal.read(local)
        if record.relocation is None:
            continue
        if record.stage == "rolled-back" and (
            record.relocation.get("rollbackComplete") is True
            or "sourceLibrary" not in record.relocation
        ):
            continue
        source = Path(cast("str", record.relocation["sourceRoot"]))
        path = source / "journal" / local.name
        if root.resolve() not in {source, Path(cast("str", record.relocation["targetRoot"]))}:
            if not record.incomplete:
                continue
            raise EnvironmentError("move journal belongs to another environment")
        discovered = Journal.read(path)
        if _move_identity(discovered) != _move_identity(record):
            raise EnvironmentError("move destination journal authority cannot be verified")
        stores = {
            Path(cast("str", cast("dict[str, object]", discovered.relocation)[key]))
            for key in ("sourceStore", "targetStore")
        }
        registry_path().parent.mkdir(parents=True, exist_ok=True)
        with ExitStack() as locks:
            locks.enter_context(writer_lock(registry_path().parent))
            for store in sorted(stores, key=lambda path: os.path.normcase(str(path))):
                if store.exists():
                    locks.enter_context(writer_lock(store))
                    recover_store_collection(store)
            locks.enter_context(writer_lock(source))
            authoritative = _checked_move(path, discovered, allow_progress=True)
            if (
                authoritative.relocation is None
                or authoritative.relocation.get("cleanupComplete") is not True
            ):
                _recover(path)
        if authoritative.stage == "complete" and source == root.resolve():
            raise EnvironmentError(f"environment moved to {record.relocation['targetRoot']}")


def _prepare(plan: MovePlan, path: Path, journal: Journal) -> None:
    source, target = plan.source, plan.target
    relocating = plan.source_library != plan.target_library
    if relocating and not cast("dict[str, object]", journal.relocation).get("transaction"):
        raise EnvironmentError("move preparation requires a library transaction")
    reuse = target.exists()
    reservation = target if reuse else target.parent / (".dinkster-move-" + path.stem)
    if reuse:
        if not _reusable_target(target):
            raise EnvironmentError("move destination appeared after planning")
    else:
        reservation.mkdir()
    unpublished = None
    if relocating:
        plan.source_library.mkdir(parents=True, exist_ok=True)
        library = reservation / plan.target_library.relative_to(target)
        library.mkdir(parents=True, exist_ok=True)
        first, second = plan.source_library.stat(), library.stat()
        unpublished = None if reuse else library
        journal = replace(
            journal,
            relocation=cast("dict[str, object]", journal.relocation)
            | {
                "sourceLibraryIdentity": [first.st_dev, first.st_ino],
                "targetLibraryIdentity": [second.st_dev, second.st_ino],
            },
        )
        journal.write(path)
    journal.write(reservation / "journal" / path.name)
    with _library_ownership(
        path, journal, prepare=True, unpublished=unpublished, reuse=reuse
    ) as owners:
        if reuse:
            if not _reusable_target(target, pending=target / "journal" / path.name):
                raise EnvironmentError("retained move destination changed during preparation")
        else:
            marker = reservation / "journal" / path.name
            staged = Journal.read(marker)
            if (
                marker.resolve() != marker
                or _move_identity(staged) != _move_identity(journal)
                or staged.stage != journal.stage
            ):
                raise EnvironmentError("unpublished move reservation authority changed")
            for owner in owners.values():
                for lock in (owner.gate, owner.lifetime):
                    assert lock.fd is not None
                    os.fsync(lock.fd)
            _sync_tree(reservation)
            held_identities: dict[str, tuple[int, int]] = {}
            if relocating and os.name == "nt":
                owner = owners["targetLibrary"]
                for name, lock in (("gate", owner.gate), ("lifetime", owner.lifetime)):
                    assert lock.fd is not None
                    before = os.fstat(lock.fd)
                    held_identities[name] = (before.st_dev, before.st_ino)
                # Windows forbids renaming an ancestor directory while any child handle is open.
                owner.lifetime.release()
                owner.gate.release()
            durable_rename(reservation, target, replace_existing=False)
            if relocating:
                owner = owners["targetLibrary"]
                owner.root = plan.target_library
                owner.gate.path = owner.root / "records-format.lock"
                owner.lifetime.path = owner.root / "records-lifetime.lock"
                if os.name == "nt":
                    owner.gate.acquire(owner.deadline, existing=True)
                    owner.lifetime.acquire(owner.deadline, existing=True)
                    assert owner.gate.fd is not None
                    if read_state(owner.gate.fd) != owner.state:
                        raise EnvironmentError("published library coordination state changed")
                for name, lock in (("gate", owner.gate), ("lifetime", owner.lifetime)):
                    assert lock.fd is not None
                    held, current = os.fstat(lock.fd), lock.path.stat(follow_symlinks=False)
                    identity = (held.st_dev, held.st_ino)
                    if identity != (current.st_dev, current.st_ino) or (
                        name in held_identities and identity != held_identities[name]
                    ):
                        raise EnvironmentError("published library coordination identity changed")
            _checked_move(path, journal)
        journal = replace(
            journal,
            relocation=cast("dict[str, object]", journal.relocation)
            | {"sourceFiles": _source_files(source, path, journal)},
        )
        journal.write(path)
        journal.write(target / "journal" / path.name)
        _copy_installation(plan, path, journal)
    _prepare_library(plan, path, journal)
    journal = Journal.read(path)
    with _library_ownership(path, journal):
        relocation = cast("dict[str, object]", journal.relocation)
        files = _files(target, "journal/" + path.name)
        owned = (
            set(cast("dict[str, str]", relocation["sourceFiles"]))
            | {"environment.json", "store", "current"}
            | _verified_rolled_back_markers(target, pending=target / "journal" / path.name)
        )
        if plan.cross_volume:
            builds = {
                Path(entry).parts[1]
                for entry in cast("dict[str, str]", relocation["sourceFiles"])
                if Path(entry).parts[:1] == ("builds",) and len(Path(entry).parts) > 1
            }
            owned.update(
                entry
                for entry in files
                if len(Path(entry).parts) > 1
                and Path(entry).parts[0] == "builds"
                and Path(entry).parts[1] in builds
            )
        if relocating:
            owned.update(_relocated_library_files(target, plan.target_library))
        if set(files) - owned:
            raise EnvironmentError("move destination contains unexpected files after preparation")
        journal = replace(journal, relocation=relocation | {"targetFiles": files})
        journal.write(path)
        journal.write(target / "journal" / path.name)


def _sync_tree(root: Path) -> None:
    for entry in root.rglob("*"):
        if entry.is_file() and not entry.is_symlink() and not _retained_lock(entry.name):
            with entry.open("r+b" if os.name == "nt" else "rb") as stream:
                os.fsync(stream.fileno())
    if os.name != "nt":
        directories = [root, *(p for p in root.rglob("*") if p.is_dir() and not p.is_symlink())]
        for directory in sorted(directories, key=lambda entry: len(entry.parts), reverse=True):
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


def _copy_installation(plan: MovePlan, path: Path, journal: Journal) -> None:
    source, target = plan.source, plan.target

    def ignore(directory: str, names: list[str]) -> set[str]:
        parent = Path(directory)
        ignored = {name for name in names if _retained_lock(name)}
        if plan.source_library == plan.target_library:
            ignored.update(name for name in names if parent / name == plan.source_library)
        if parent == source:
            ignored.update({"runtime", "builds", "current"} if plan.cross_volume else {"runtime"})
        if parent == source / "journal":
            ignored.add(path.name)
        return ignored

    def copy_file(first: str, second: str) -> str:
        nonlocal completed
        preparation_progress("moving", completed, total)
        relative = Path(first).relative_to(source)
        if not plan.cross_volume and relative.parts[0] == "builds" and "python" in relative.parts:
            result = link_file(first, second)
        else:
            result = shutil.copy2(first, second)
        completed += 1
        preparation_progress("moving", completed, total)
        return result

    completed = 0
    total = sum(
        1
        for item in source.rglob("*")
        if item.is_file()
        and not item.is_symlink()
        and item != path
        and item != source / ".lock"
        and (
            not plan.cross_volume
            or (not item.is_relative_to(source / "builds") and item != source / "current")
        )
    )
    copy_tree(source, target, dirs_exist_ok=True, ignore=ignore, copy_function=copy_file)
    atomic_write(target / "store", str(plan.target_store) + "\n")
    if plan.cross_volume:
        required = _required_cache(source, plan.source_store)
        for category, identities in required.items():
            for identity in sorted(identities):
                preparation_progress("moving-software")
                source_root = plan.source_store / category
                entry = object_path(source_root, "sha256:" + identity)
                if not entry.exists() and category in {"wheels", "engines"}:
                    continue
                destination = object_path(
                    plan.target_store / category,
                    "sha256:" + identity,
                    label=entry.relative_to(source_root).as_posix(),
                )
                if entry.is_symlink() or not entry.is_dir():
                    raise EnvironmentError("move requires unlinked local cache directories")
                if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
                    raise EnvironmentError("move requires unlinked local cache directories")
                if not destination.exists():
                    staging = (
                        plan.target_store
                        / ".garbage"
                        / path.stem
                        / "transfer"
                        / category
                        / identity
                    )
                    if staging.exists():
                        shutil.rmtree(staging)

                    def copy_software(first: str, second: str) -> str:
                        preparation_progress("moving-software")
                        return shutil.copy2(first, second)

                    copy_tree(entry, staging, copy_function=copy_software)
                    if any(
                        p.is_symlink()
                        and (category != "bases" or not p.is_relative_to(staging / "python"))
                        for p in staging.rglob("*")
                    ):
                        raise EnvironmentError("move refuses linked cache inputs")
                    _sync_tree(staging)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    durable_rename(staging, destination)
    for tree in sorted((source / "builds").iterdir()):
        preparation_progress("checking-moved-snapshots")
        generation = Generation.read(tree / "build.json")
        destination = target / "builds" / tree.name
        if plan.cross_volume:
            base = object_path(plan.target_store / "bases", generation.base) / "python"
            expected = dict(generation.files)
            verify_base_inputs(base, expected, operation="move")
            release = object_path(plan.target_store / "engines", generation.engine_release)
            build_generation(
                root=target,
                number=generation.number,
                store=plan.target_store,
                base=generation.base,
                engine_version=generation.engine_version,
                engine_release=generation.engine_release,
                constraints=tree / "constraints.txt",
                variant=generation.variant,
                worker_protocol=generation.worker_protocol,
                source_generation=tree if (tree / "packs").exists() else None,
                in_process_packs=generation.in_process_packs,
                isolated_inference_packs=generation.isolated_inference_packs,
                own_environment_size=sum(
                    p.stat().st_size for p in (tree / "python").rglob("*") if p.is_file()
                ),
                catalog_lock=tree / "dinkster.lock" if (tree / "dinkster.lock").exists() else None,
                artifacts=release / "artifacts" if (tree / "dinkster.lock").exists() else None,
                refresh_cache=True,
                source_kind=generation.source,
                artifact_sources=read_document(tree / "artifact-sources.json")
                if "artifact-sources.json" in expected
                else None,
            )
        else:
            for cfg in (
                *(destination / "packs").glob("*/pyvenv.cfg"),
                *(destination / "inference").glob("*/pyvenv.cfg"),
            ):
                home = destination / "python" / ("" if os.name == "nt" else "bin")
                lines = read_text(cfg, encoding="utf-8").splitlines()
                atomic_write(
                    cfg,
                    "\n".join(
                        f"home = {home}" if line.startswith("home = ") else line for line in lines
                    )
                    + "\n",
                )
        checked = Generation.read(destination / "build.json")
        if plan.cross_volume:
            if set(dict(checked.files)) != set(dict(generation.files)):
                raise EnvironmentError("moved file inventory differs from the retained snapshot")
            for name, sha in generation.files:
                if not name.startswith("python/") and dict(checked.files)[name] != sha:
                    raise EnvironmentError(f"moved retained input differs: {name}")
        if checked.drift(destination):
            raise EnvironmentError("moved snapshot has drift")
        if (destination / "packs").exists():
            pack_operation(
                "doctor",
                generation=destination,
                store=plan.target_store,
                variant=generation.variant,
                worker_protocol=generation.worker_protocol,
                own_environment_size=0,
                in_process_packs=generation.in_process_packs,
                offline=True,
            )
    if plan.cross_volume:
        atomic_write(target / "current", f"{plan.current}\n")
    _sync_tree(target)


def _prepare_library(plan: MovePlan, path: Path, journal: Journal) -> None:
    source, target = plan.source, plan.target
    source_library, moved_library = plan.source_library, plan.target_library
    settings = target / "environment.json"
    document = read_document(settings) if settings.is_file() else {}
    document["libraryRoot"] = str(moved_library)
    write_document(settings, document)
    library = moved_library
    for marker in (target / "engine-state").glob("*/state.json"):
        record = read_document(marker)
        if (
            record.get("format") != "dinkster.engine-state-selection/1"
            or not isinstance(record.get("library"), str)
            or not Path(cast("str", record["library"])).samefile(source_library)
        ):
            raise EnvironmentError("engine state belongs to another library")
        record["library"] = str(moved_library)
        write_document(marker, record)
        for owner in marker.parent.glob("working-*/owner.json"):
            binding = read_document(owner)
            if (
                binding.get("format") != "dinkster.engine-state/1"
                or not isinstance(binding.get("library"), str)
                or not Path(cast("str", binding["library"])).samefile(source_library)
            ):
                raise EnvironmentError("engine working state belongs to another library")
            binding["library"] = str(moved_library)
            write_document(owner, binding)
    if source_library != moved_library and (library / "records.sqlite").is_file():
        from dinkster_library import LibraryClient

        from .environment_tools import library_command

        command = library_command(
            target,
            read_document(target / "builds" / str(plan.current) / "engine-manifest.json"),
            acquire=False,
        )
        environment = dict(os.environ)
        environment.pop("DINKSTER_LIBRARY_MOVE", None)
        authorization = _move_authorization(path, journal)
        if authorization is not None:
            environment["DINKSTER_LIBRARY_MOVE"] = json.dumps(authorization)
        with LibraryClient(library, command=command, environment=environment) as helper:
            record = cast("dict[str, object]", helper.call("folders.grants.get")["folders"])
            values = cast("dict[str, object]", record["values"])
            grants = cast("dict[str, dict[str, object]]", values.get("mounts", {}))
            changes: dict[str, object] = {}
            for name, grant in grants.items():
                original = Path(cast("str", grant["path"]))
                resolved = (source / original).resolve()
                relocated = (
                    target / resolved.relative_to(source)
                    if resolved.is_relative_to(source)
                    else resolved
                )
                if relocated != original:
                    changes[name] = {"path": str(relocated)}
            if changes:
                helper.call(
                    "folders.grants.patch", revision=record["revision"], patch={"mounts": changes}
                )
    mounts = library / "mounts.toml"
    if source_library != moved_library and mounts.is_file():
        # The engine owns the mount schema; standalone tools do not import engine packages.
        result = subprocess.run(
            [
                str(interpreter(target / "builds" / str(plan.current))),
                "-I",
                "-B",
                "-c",
                """
import sys
from dataclasses import replace
from pathlib import Path
from dinkster_assets import mounts as schema
config, source, target = map(Path, sys.argv[1:])
original = schema.load_mounts(config)
mounts = []
for mount in original:
    resolved = (source / mount.path).resolve()
    if resolved.is_relative_to(source):
        mount = replace(mount, path=target / resolved.relative_to(source))
    elif not mount.path.is_absolute():
        mount = replace(mount, path=resolved)
    mounts.append(mount)
if tuple(mounts) != original:
    output = getattr(schema, 'load_output_mount', None)
    settings = {'output_mount': output(config)} if output is not None else {}
    sys.stdout.write(schema.dump_mounts(mounts, **settings))
""",
                str(mounts),
                str(source),
                str(target),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if result.returncode:
            raise EnvironmentError(f"library mount relocation failed: {result.stderr.strip()}")
        if result.stdout:
            atomic_write(mounts, result.stdout)


def execute_move(plan: MovePlan) -> None:
    source, target = plan.source, plan.target
    registry_path().parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        locks.enter_context(writer_lock(registry_path().parent))
        for store in sorted(
            {plan.source_store, plan.target_store}, key=lambda path: os.path.normcase(str(path))
        ):
            store.mkdir(parents=True, exist_ok=True)
            locks.enter_context(writer_lock(store))
            recover_store_collection(store)
        locks.enter_context(writer_lock(source))
        if plan_move(source, target, plan.target_store) != plan:
            raise EnvironmentError("environment changed after planning; request a new plan")
        bindings = engine_assignments(source, plan.current)
        if not any(binding["running"] for binding in bindings):
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            bindings.append(
                {
                    "name": f"move-health-{time.time_ns()}",
                    "port": port,
                    "gpus": [],
                    "running": False,
                    "healthProbe": True,
                }
            )
        journal = Journal(
            "move",
            plan.current,
            plan.current,
            "planned",
            bindings=tuple(binding | {"targetPort": binding["port"]} for binding in bindings),
            setup_registration=setup_registration(target, plan.target_store),
            relocation={
                "sourceRoot": str(source),
                "targetRoot": str(target),
                "sourceStore": str(plan.source_store),
                "targetStore": str(plan.target_store),
                "sourceLibrary": str(plan.source_library),
                "targetLibrary": str(plan.target_library),
                **(
                    {"transaction": uuid.uuid4().hex}
                    if plan.source_library != plan.target_library
                    else {}
                ),
            },
        )
        path = source / "journal" / f"{time.time_ns()}.json"
        journal.write(path)
        try:
            preparation_progress("stopping-engines")
            for binding in bindings:
                stop_engine(source, cast("str", binding["name"]), generation=plan.current)
            journal = replace(
                journal,
                stage="building",
                relocation=cast("dict[str, object]", journal.relocation)
                | {"sourceFiles": _source_files(source, path, journal)},
            )
            journal.write(path)
            _prepare(plan, path, journal)
            journal = Journal.read(path)
            preparation_progress("starting-moved-engines")
            register_project(target, plan.target_store)
            journal = replace(journal, stage="starting")
            journal.write(path)
            for binding in journal.bindings:
                if binding["running"] or binding.get("healthProbe"):
                    name = cast("str", binding["name"])
                    try:
                        start_engine(
                            target,
                            journal.target,
                            name,
                            cast("int", binding["port"]),
                            tuple(cast("list[str]", binding["gpus"])),
                            sandbox_packs=binding.get("sandboxPacks") is True,
                            library_move=_move_authorization(path, journal),
                            move_health=True,
                        )
                    finally:
                        stop_engine(target, name, generation=journal.target)
                    if binding.get("healthProbe"):
                        (target / "runtime" / str(journal.target) / f"{name}.json").unlink()
            with _library_ownership(path, journal) as owners:
                if (
                    _source_files(source, path, journal)
                    != cast("dict[str, object]", journal.relocation)["sourceFiles"]
                ):
                    raise EnvironmentError("source changed while preparing move")
                preparation_progress("committing-move", 1, 1)
                journal = replace(journal, stage="complete")
                journal.write(path)
                _publish_move_outcome(path, journal, owners, committed=True)
                register_project(target, plan.target_store)
        except Exception as exc:
            current_journal = Journal.read(path)
            replace(current_journal, error=str(exc)).write(path)
            if (
                current_journal.stage == "rolled-back"
                and isinstance(current_journal.relocation, dict)
                and current_journal.relocation.get("rollbackComplete") is True
            ):
                _resume(source, current_journal)
            else:
                _recover(path)
            if isinstance(exc, LibraryError):
                raise EnvironmentError(str(exc)) from exc
            raise
        try:
            _clean_source(path, journal)
        finally:
            _resume(target, journal)
