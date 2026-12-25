"""Retained software plans for a host-owned project installation prompt."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import cast

from dinkster_store import object_path
from dinkster_store.primitives import read_bytes, read_text

from .environment_constraints import (
    requirement_hashes,
    selected_wheel_requirements,
    wheel_compatibility,
)
from .environment_generations import (
    build_generation,
    pack_operation,
    prepare_engine_interpreter,
    restore_pack_sources,
    retained_pack_archive,
)
from .environment_history import history, is_software_metadata
from .environment_library import project_environment, project_software_review
from .environment_progress import preparation_progress
from .environment_restore import fork_configuration
from .environment_runtime import engine_status
from .environment_state import (
    EnvironmentError,
    Generation,
    Journal,
    atomic_write,
    content_digest,
    interpreter,
    read_current,
    read_document,
    relative_file,
    write_document,
    writer_lock,
)
from .environment_stores import register_project, registry_path, setup_registration
from .environment_transactions import (
    activate,
    begin_activation,
    begin_setup,
    next_generation,
    recover_activation,
)
from .security.documents import Release as SecurityRelease
from .security.policy import Artifact as SecurityArtifact
from .security.policy import assess
from .security.store import SecurityStore


def _approval(record: dict[str, object]) -> str:
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()
    )


def _project_inputs(root: Path) -> dict[str, str | None]:
    inputs: dict[str, str | None] = {}
    for name in ("current", "store", "environment.json", "registries.toml"):
        path = root / name
        if path.is_symlink():
            raise EnvironmentError("pack installation refuses linked environment metadata")
        inputs[name] = content_digest(path) if path.exists() else None
    return inputs


def current_software(
    root: Path, *, allow_metadata_drift: bool = False, allow_runtime_drift: bool = False
) -> tuple[Path, Generation, Path]:
    number = read_current(root)
    if number is None:
        raise EnvironmentError("pack installation requires an active snapshot")
    source = root / "builds" / str(number)
    generation = Generation.read(source / "build.json")
    pointer = root / "store"
    store = Path(read_text(pointer, encoding="utf-8").strip())
    allowed_drift: set[str] = (
        {
            f"{kind}: {name}"
            for name, _ in generation.files
            if is_software_metadata(name)
            for kind in ("missing", "modified")
        }
        if allow_metadata_drift
        else set()
    )
    if (
        generation.number != number
        or pointer.is_symlink()
        or not store.is_absolute()
        or store.is_symlink()
        or source.is_symlink()
        or (
            not allow_runtime_drift
            and any(change not in allowed_drift for change in generation.drift(source))
        )
    ):
        raise EnvironmentError("pack installation requires intact current software and store")
    return source, generation, store


def _metadata_text(
    entries: list[dict[str, object]],
    source: Path,
    generation: Generation,
    name: str,
    errors: list[str] | None = None,
) -> str:
    """Read sealed current or history bytes without repairing retained software."""
    expected = dict(generation.files).get(name)
    path = source / name
    if path.is_file() and not path.is_symlink():
        data = read_bytes(path)
        if "sha256:" + hashlib.sha256(data).hexdigest() == expected:
            return data.decode("utf-8")
    for entry in reversed(entries):
        if entry.get("generation") != generation.number:
            continue
        snapshot = cast("dict[str, object]", entry["snapshot"])
        metadata = snapshot.get("metadata")
        text = cast("dict[str, object]", metadata).get(name) if isinstance(metadata, dict) else None
        if (
            isinstance(text, str)
            and "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest() == expected
        ):
            return text
    message = f"recorded software input unavailable: {name}"
    if errors is None:
        raise EnvironmentError(message)
    errors.append(message)
    return ""


def inspect_pack_install(
    root: Path,
    selections: tuple[str, ...],
    *,
    updates: tuple[str, ...] | None = None,
    registry_arguments: tuple[str, ...] = (),
    diagnostic_python: Path | None = None,
    security_pack: str | None = None,
    security_all: bool = False,
) -> dict[str, object]:
    """Inspect published metadata against sealed target identities without acquiring payloads."""
    root = root.resolve()
    if security_pack is not None and security_all:
        raise EnvironmentError("security repair selects one pack or all packs, not both")
    source, generation, store = current_software(
        root, allow_metadata_drift=True, allow_runtime_drift=diagnostic_python is not None
    )
    drift = generation.drift(source)
    inputs = _project_inputs(root)
    registry_inputs: dict[str, str] = {}
    for flag, value in zip(registry_arguments[::2], registry_arguments[1::2], strict=True):
        if flag == "--registries":
            path = Path(value)
            if path.is_symlink():
                raise EnvironmentError("pack installation refuses linked registry configuration")
            registry_inputs[str(path)] = content_digest(path)
    software = content_digest(source / "build.json")
    command = [
        str(diagnostic_python or interpreter(source)),
        "-I",
        "-B",
        "-m",
        "dinkster.manager",
        "--root",
        str(root),
        *registry_arguments,
        "plan-registry-sources",
        "--engine-manifest",
        str(source / "engine-manifest.json"),
        "--engine-release",
        generation.engine_release,
        "--installed-lock",
        str(source / "dinkster.lock"),
        "--variant",
        generation.variant,
        "--base-id",
        generation.base,
    ]
    if security_pack is not None or security_all:
        if selections or updates is not None or diagnostic_python is not None:
            raise EnvironmentError("security repair cannot be combined with other pack changes")
        command = [
            str(interpreter(source)),
            "-I",
            "-B",
            "-m",
            "dinkster.manager",
            "--root",
            str(root),
            *registry_arguments,
            "plan-security-repair",
            "--generation",
            str(source),
            *(["--pack", security_pack] if security_pack is not None else ["--all"]),
        ]
    for selection in selections:
        command.extend(["--add", selection])
    if updates is not None:
        command.extend(["--update", *updates])
    preparation_progress("checking-registry-metadata")
    errors: list[str] = []
    try:
        entries = history(root)
    except (OSError, ValueError) as exc:
        if diagnostic_python is None:
            raise
        errors.append(f"recorded software history unavailable: {exc}")
        entries = []
    if diagnostic_python is not None:
        command.extend(["--collect-errors", "--engine-version", generation.engine_version])
    from .environment_scratch import project_scratch_storage

    scratch_root = project_scratch_storage(root)
    with tempfile.TemporaryDirectory(
        prefix="dinkster-pack-metadata-", dir=scratch_root / "staging" if scratch_root else None
    ) as directory:
        for flag, name in (
            ()
            if security_pack is not None or security_all
            else (
                ("--engine-manifest", "engine-manifest.json"),
                ("--installed-lock", "dinkster.lock"),
            )
        ):
            path = Path(directory) / name
            path.write_bytes(
                _metadata_text(
                    entries, source, generation, name, errors if diagnostic_python else None
                ).encode("utf-8")
            )
            command[command.index(flag) + 1] = str(path)
        if security_pack is not None or security_all:
            with subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            ) as process:
                deadline = time.monotonic() + 120
                try:
                    while True:
                        preparation_progress("checking-registry-metadata")
                        try:
                            stdout, stderr = process.communicate(timeout=0.25)
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= deadline:
                                raise EnvironmentError(
                                    "Security repair search timed out; no change was made."
                                ) from None
                except BaseException:
                    process.kill()
                    process.communicate()
                    raise
                result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        else:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
    if result.returncode:
        errors.append(result.stderr.strip() or result.stdout.strip())
        raise EnvironmentError("published pack review refused:\n" + "\n".join(errors))
    try:
        raw: object = json.loads(result.stdout)
        if not isinstance(raw, dict):
            raise ValueError("expected an object")
        metadata = cast("dict[str, object]", raw)
        if security_pack is not None or security_all:
            repair = metadata
            if repair.get("pack") != security_pack:
                raise ValueError("target engine returned another security repair")
            if repair.get("status") != "approval-required":
                if repair.get("status") not in {
                    "not-required",
                    "no-compatible-fix",
                    "search-incomplete",
                }:
                    raise ValueError("target engine returned an invalid security repair status")
                if (
                    _project_inputs(root) != inputs
                    or content_digest(source / "build.json") != software
                    or generation.drift(source)
                ):
                    raise EnvironmentError("environment changed after planning; request a new plan")
                return {
                    "current": generation.number,
                    "status": repair["status"],
                    "securityRepair": repair,
                    "plan": [],
                }
            offer = repair.get("offer")
            if not isinstance(offer, dict):
                raise ValueError("target engine returned no security repair offer")
            metadata = cast("dict[str, object]", offer)
            if (
                metadata.get("generation") != generation.number
                or metadata.get("software") != software
            ):
                raise ValueError("target engine returned a stale security repair")
        if (
            metadata.get("engineRelease") != generation.engine_release
            or metadata.get("engineVersion") != generation.engine_version
            or metadata.get("variant") != generation.variant
            or metadata.get("baseId") != generation.base
            or not isinstance(metadata.get("sources"), dict)
            or not isinstance(metadata.get("dependencyLocks"), dict)
            or not isinstance(metadata.get("plan"), list)
        ):
            raise ValueError("target engine returned inconsistent identities")
    except ValueError as exc:
        raise EnvironmentError(f"published pack review returned invalid metadata: {exc}") from exc
    metadata["constraints"] = _metadata_text(
        entries, source, generation, "constraints.txt", errors if diagnostic_python else None
    )
    compatibility: dict[str, object] | None = None
    if diagnostic_python is not None:
        if all(is_software_metadata(change.split(": ", 1)[1]) for change in drift):
            try:
                compatibility = wheel_compatibility(interpreter(source))
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                errors.append(f"target interpreter unavailable: {exc}")
        if compatibility is None:
            for entry in reversed(entries):
                if entry.get("generation") != generation.number:
                    continue
                host = cast("dict[str, object]", entry["snapshot"]).get("host")
                if not isinstance(host, dict):
                    continue
                host = cast("dict[str, object]", host)
                tags, markers = host.get("wheelTags"), host.get("markers")
                if (
                    isinstance(tags, list)
                    and bool(cast("list[object]", tags))
                    and all(isinstance(tag, str) for tag in cast("list[object]", tags))
                    and isinstance(markers, dict)
                    and all(
                        isinstance(key, str) and isinstance(value, str)
                        for key, value in cast("dict[object, object]", markers).items()
                    )
                    and isinstance(
                        cast("dict[str, object]", markers).get("python_full_version"), str
                    )
                ):
                    compatibility = {"tags": tags, "markers": markers}
                    break
            if compatibility is None:
                errors.append("recorded target wheel compatibility unavailable")
    metadata["compatibility"] = compatibility
    cast("list[str]", metadata.setdefault("errors", [])).extend(errors)
    cast("list[str]", metadata.setdefault("errors", [])).extend(
        change for change in drift if "/pack-lock.json" not in change
    )
    base = object_path(store / "bases", generation.base) / "python"
    if not base.is_dir() or base.is_symlink():
        cast("list[str]", metadata.setdefault("errors", [])).append(
            f"retained base {generation.base} is missing or linked"
        )
    elif not interpreter(base.parent).is_file():
        cast("list[str]", metadata.setdefault("errors", [])).append(
            f"retained base {generation.base} interpreter unavailable: {interpreter(base.parent)}"
        )
    source_costs: list[dict[str, object]] = []
    for entry in cast(
        "list[dict[str, object]]", cast("dict[str, object]", metadata["sources"])["packs"]
    ):
        name, identity = cast("str", entry["pack"]), cast("str", entry["artifactDigest"])
        cached = retained_pack_archive(store, identity)
        wheel = cast("dict[str, dict[str, object]]", metadata["sourceWheels"]).get(name)
        source_costs.append(
            {
                "pack": name,
                "cached": cached is not None,
                "bytes": cached.stat().st_size
                if cached is not None
                else wheel["size"]
                if wheel
                else None,
            }
        )
    metadata["sourceCosts"] = source_costs
    dependency_costs: dict[tuple[str, str], dict[str, object]] = {}
    retained_locks: dict[str, dict[str, object]] = {}
    lock_paths = {
        name
        for name, _ in generation.files
        if name.startswith("packs/") and name.endswith("/pack-lock.json")
    } | {
        path.relative_to(source).as_posix() for path in (source / "packs").glob("*/pack-lock.json")
    }
    for name in sorted(lock_paths):
        path = source / name
        try:
            if (
                not path.is_file()
                or path.is_symlink()
                or content_digest(path) != dict(generation.files).get(name)
            ):
                raise EnvironmentError("recorded dependency lock missing or modified")
            lock = read_document(path)
            if lock.get("pack") in cast("dict[str, object]", metadata["dependencyLocks"]):
                continue
            retained_locks[path.parent.name] = lock
        except (OSError, ValueError) as exc:
            cast("list[str]", metadata.setdefault("errors", [])).append(
                f"pack {path.parent.name}: {exc}"
            )
    metadata["retainedDependencyLocks"] = retained_locks
    retained_locks = retained_locks | cast(
        "dict[str, dict[str, object]]", metadata["dependencyLocks"]
    )
    for lock in retained_locks.values():
        for package in cast("list[dict[str, object]]", lock["packages"]):
            for wheel in cast("list[dict[str, object]]", package["wheels"]):
                identity, filename = cast("str", wheel["sha256"]), cast("str", wheel["filename"])
                cached = any(
                    path.is_file()
                    and not path.is_symlink()
                    and path.stat().st_size == wheel["size"]
                    and content_digest(path) == "sha256:" + identity
                    for path in (
                        object_path(store / "wheels", "sha256:" + identity) / filename,
                        store / "wheels" / filename,
                    )
                )
                dependency_costs[identity, filename] = {**wheel, "cached": cached}
    metadata["dependencyCosts"] = list(dependency_costs.values())
    metadata["packChanges"] = (
        None
        if metadata.get("errors")
        else _pack_changes(
            root, source, generation, cast("dict[str, object]", metadata["sources"]), retained_locks
        )
    )
    metadata["maximumPackPayloadBytes"] = sum(
        cast("int", row["size"]) for row in dependency_costs.values()
    )
    if (
        _project_inputs(root) != inputs
        or any(content_digest(Path(path)) != digest for path, digest in registry_inputs.items())
        or content_digest(source / "build.json") != software
        or generation.drift(source) != drift
    ):
        raise EnvironmentError("environment changed after planning; request a new plan")
    return {
        "root": str(root),
        "store": str(store),
        "current": generation.number,
        "next": next_generation(root),
        "software": software,
        "softwareDrift": list(drift),
        "projectInputs": inputs,
        "registryInputs": registry_inputs,
        "metadata": metadata,
        "ownEnvironmentBytes": sum(
            path.stat().st_size for path in base.rglob("*") if path.is_file()
        ),
    }


def _pack_changes(
    root: Path,
    source: Path,
    generation: Generation,
    sources: dict[str, object],
    locks: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    entries = history(root)
    installed = cast(
        "dict[str, object]",
        json.loads(_metadata_text(entries, source, generation, "dinkster.lock")),
    )
    before = {
        cast("str", entry["pack"]): entry
        for entry in cast("list[dict[str, object]]", installed["packs"])
    }
    after = {
        cast("str", entry["pack"]): entry
        for entry in cast("list[dict[str, object]]", sources["packs"])
    }
    old_locks = [
        cast("dict[str, object]", json.loads(_metadata_text(entries, source, generation, name)))
        for name, _ in generation.files
        if name.startswith("packs/") and name.endswith("/pack-lock.json")
    ]
    before_locks = {
        (cast("str", lock["pack"]), cast("str | None", lock.get("part"))): lock
        for lock in old_locks
    }
    after_locks = {
        (cast("str", lock["pack"]), cast("str | None", lock.get("part"))): lock
        for lock in locks.values()
    }
    dependency_changes = {
        pack
        for pack, part in before_locks.keys() | after_locks.keys()
        if before_locks.get((pack, part)) != after_locks.get((pack, part))
    }
    return [
        {
            "pack": pack,
            "kind": "added"
            if pack not in before
            else "removed"
            if pack not in after
            else "changed",
            "sourceChanged": before.get(pack) != after.get(pack),
            "dependenciesChanged": pack in dependency_changes,
        }
        for pack in sorted(before.keys() | after.keys() | dependency_changes)
        if before.get(pack) != after.get(pack) or pack in dependency_changes
    ]


def plan_pack_install(
    root: Path,
    selections: tuple[str, ...],
    output: Path,
    *,
    updates: tuple[str, ...] | None = None,
    registry_arguments: tuple[str, ...] = (),
    diagnostic_python: Path | None = None,
    security_pack: str | None = None,
    security_all: bool = False,
    project: str | None = None,
    revision: int | None = None,
    destination: Path | None = None,
) -> dict[str, object]:
    """Retain verified inputs in a new host-owned disposable directory, without activation."""
    root, output = root.resolve(), output.absolute()
    if (project is None) != (revision is None):
        raise EnvironmentError("project pack review requires both project ID and revision")
    project_review = (
        project_software_review(root, project, revision)
        if project is not None and revision is not None
        else None
    )
    if (
        security_pack is None
        and not security_all
        and updates is None
        and (not selections or len(selections) > 64)
    ):
        raise EnvironmentError("pack installation requires 1 to 64 exact selections")
    source, generation, store = current_software(
        root, allow_metadata_drift=True, allow_runtime_drift=diagnostic_python is not None
    )
    fork: dict[str, object] | None = None
    if destination is not None:
        if project_review is None:
            raise EnvironmentError("separate environment requires a project-bound pack review")
        settings = fork_configuration(root, store, destination)
        settings["variant"] = generation.variant
        fork = {"destination": str(destination.resolve()), "settings": settings}
        if output.is_relative_to(destination.resolve()) or destination.resolve().is_relative_to(
            output
        ):
            raise EnvironmentError("fork destination overlaps retained review inputs")
    if output.is_relative_to(root) or output.is_relative_to(store):
        raise EnvironmentError("pack review inputs must be outside environment and shared store")
    review = inspect_pack_install(
        root,
        selections,
        updates=updates,
        registry_arguments=registry_arguments,
        diagnostic_python=diagnostic_python,
        security_pack=security_pack,
        security_all=security_all,
    )
    if "metadata" not in review:
        return review
    metadata = cast("dict[str, object]", review["metadata"])
    with writer_lock(store), writer_lock(root):
        source, generation, actual_store = current_software(
            root, allow_metadata_drift=True, allow_runtime_drift=diagnostic_python is not None
        )
        if actual_store != store:
            raise EnvironmentError("environment changed after planning; request a new plan")
        inputs = _project_inputs(root)
        software = content_digest(source / "build.json")
        if (
            inputs != review["projectInputs"]
            or software != review["software"]
            or generation.number != review["current"]
            or list(generation.drift(source)) != review["softwareDrift"]
        ):
            raise EnvironmentError("environment changed after planning; request a new plan")
        size = cast("int", review["ownEnvironmentBytes"])
        with tempfile.TemporaryDirectory(dir=store, prefix=".pack-inputs-") as directory:
            scratch = Path(directory)
            catalog, artifacts = scratch / "dinkster.lock", scratch / "artifacts"
            write_document(catalog, cast("dict[str, object]", metadata["sources"]))
            lock_root = scratch / "locks"
            lock_root.mkdir()
            for name, lock in cast("dict[str, object]", metadata["dependencyLocks"]).items():
                write_document(lock_root / f"{name}.json", cast("dict[str, object]", lock))
            locks = tuple(sorted(lock_root.glob("*.json")))
            errors = list(cast("list[str]", metadata.get("errors", [])))
            constraints = cast("str", metadata["constraints"])
            (scratch / "constraints.txt").write_bytes(constraints.encode("utf-8"))
            try:
                if diagnostic_python is not None and metadata["compatibility"] is None:
                    raise EnvironmentError("recorded target wheel compatibility unavailable")
                selected_wheel_requirements(
                    interpreter(source),
                    constraints,
                    [
                        store / "wheels",
                        *(
                            object_path(store / "wheels", "sha256:" + identity)
                            for identity in requirement_hashes(constraints)
                        ),
                    ],
                    errors=errors,
                    compatibility=cast("dict[str, object] | None", metadata["compatibility"]),
                )
            except (OSError, ValueError) as exc:
                errors.append(f"engine {generation.engine_release}: {exc}")
            preparation_progress("preparing-pack-sources")
            try:
                restore_pack_sources(
                    source,
                    catalog_lock=catalog,
                    artifacts=artifacts,
                    project=root,
                    store=store,
                    registry_arguments=registry_arguments,
                    python=diagnostic_python,
                )
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
            wheels = scratch / "store" / "wheels"
            wheels.mkdir(parents=True)
            all_locks = cast(
                "dict[str, dict[str, object]]", metadata["retainedDependencyLocks"]
            ) | cast("dict[str, dict[str, object]]", metadata["dependencyLocks"])
            for lock in all_locks.values():
                for package in cast("list[dict[str, object]]", lock["packages"]):
                    for wheel in cast("list[dict[str, object]]", package["wheels"]):
                        identity, filename = (
                            cast("str", wheel["sha256"]),
                            cast("str", wheel["filename"]),
                        )
                        cached = object_path(store / "wheels", "sha256:" + identity) / filename
                        if not cached.is_file():
                            cached = store / "wheels" / filename
                        if cached.is_file() and content_digest(cached) == "sha256:" + identity:
                            target = wheels / identity / filename
                            target.parent.mkdir(exist_ok=True)
                            shutil.copyfile(cached, target)
            if diagnostic_python is not None:
                preparation_progress("acquiring-pack-inputs")
                try:
                    if metadata["compatibility"] is None:
                        raise EnvironmentError("recorded target wheel compatibility unavailable")
                    pack_operation(
                        "collect",
                        generation=source,
                        store=scratch / "store",
                        variant=generation.variant,
                        worker_protocol=generation.worker_protocol,
                        own_environment_size=size,
                        source_generation=source,
                        constraints=scratch / "constraints.txt",
                        collection_python=diagnostic_python,
                        compatibility=cast("dict[str, object] | None", metadata["compatibility"]),
                        locks=locks,
                        in_process_packs=generation.in_process_packs,
                    )
                except (OSError, ValueError) as exc:
                    errors.append(str(exc))
            if errors:
                raise EnvironmentError("pack inputs unavailable:\n" + "\n".join(errors))
            engine = scratch / "engine"
            preparation_progress("preparing-runtime")
            prepare_engine_interpreter(
                engine,
                store=store,
                base=generation.base,
                constraints=source / "constraints.txt",
                uv_cache=scratch / "uv-cache",
            )
            preparation_progress("checking-pack-requirements")
            preflight = pack_operation(
                "preflight",
                generation=engine,
                store=store,
                variant=generation.variant,
                worker_protocol=generation.worker_protocol,
                own_environment_size=size,
                source_generation=source,
                locks=locks,
                in_process_packs=generation.in_process_packs,
            )
            if diagnostic_python is None:
                preparation_progress("acquiring-pack-inputs")
                pack_operation(
                    "acquire",
                    generation=engine,
                    store=scratch / "store",
                    variant=generation.variant,
                    worker_protocol=generation.worker_protocol,
                    own_environment_size=size,
                    source_generation=source,
                    locks=locks,
                    in_process_packs=generation.in_process_packs,
                )
            preparation_progress("checking-pack-admission")
            admitted = subprocess.run(
                [
                    str(interpreter(engine)),
                    "-I",
                    "-B",
                    "-c",
                    """
import sys
from pathlib import Path
from dinkster_registry import Lockfile
from dinkster_store import pack_archive_path
from dinkster.registries import registry_source_lock
lock = Lockfile.from_record_json(Path(sys.argv[1]).read_text())
entries = [registry_source_lock(entry, pack_archive_path(Path(sys.argv[2]), entry.artifact_digest),
                               engine_version=sys.argv[3])
           if entry.source == 'registry' or entry.source.startswith('registry:') else entry
           for entry in lock.packs]
print(Lockfile.of(entries).record_json())
""",
                    str(catalog),
                    str(artifacts),
                    generation.engine_version,
                ],
                capture_output=True,
                text=True,
            )
            if admitted.returncode:
                raise EnvironmentError("pack admission refused: " + admitted.stderr.strip())
            write_document(catalog, cast("dict[str, object]", json.loads(admitted.stdout)))
            if (
                _project_inputs(root) != inputs
                or content_digest(source / "build.json") != software
                or generation.drift(source)
            ):
                raise EnvironmentError("environment changed after planning; request a new plan")
            if (
                project_review is not None
                and project_software_review(root, cast(str, project), cast(int, revision))
                != project_review
            ):
                raise EnvironmentError(
                    "projects changed during planning; request a new pack review"
                )
            preparation_progress("retaining-review")
            output.mkdir()
            try:
                shutil.copyfile(catalog, output / "dinkster.lock")
                shutil.copytree(artifacts, output / "artifacts")
                shutil.copytree(wheels, output / "wheels")
                (output / "locks").mkdir()
                for lock in locks:
                    shutil.copyfile(lock, output / "locks" / lock.name)
                record: dict[str, object] = {
                    "format": "dinkster.project-pack-plan/1",
                    "root": str(root),
                    "store": str(store),
                    "current": generation.number,
                    "software": software,
                    "projectInputs": inputs,
                    **({"projectReview": project_review} if project_review is not None else {}),
                    **({"fork": fork} if fork is not None else {}),
                    "expires": time.time() + 900,
                    "engine": {
                        "version": generation.engine_version,
                        "release": generation.engine_release,
                    },
                    "base": generation.base,
                    "constraints": generation.constraints,
                    "inProcessPacks": list(generation.in_process_packs),
                    "sources": read_document(catalog),
                    "packChanges": _pack_changes(
                        root, source, generation, read_document(catalog), all_locks
                    ),
                    "securityRegistries": metadata["securityRegistries"],
                    "dependencyLocks": all_locks,
                    "preflight": preflight,
                    "ownEnvironmentBytes": size,
                    "files": {
                        path.relative_to(output).as_posix(): content_digest(path)
                        for path in sorted(output.rglob("*"))
                        if path.is_file()
                    },
                }
                write_document(output / "plan.json", record)
            except BaseException:
                shutil.rmtree(output)
                raise
    return {
        "current": generation.number,
        "status": "planned",
        "plan": cast("list[str]", metadata["plan"])
        if security_pack is not None or security_all
        else [f"select {selection}" for selection in selections]
        + ["retain engine, base, unselected pack locks and placement; preserve project data"]
        + (
            [
                f"build a new stopped environment at {destination}",
                "select it only for the reviewed project; preserve the original environment",
            ]
            if fork is not None
            else []
        ),
        "packPlan": record,
        "approval": _approval(record),
        "expiresInSeconds": 900,
    }


def apply_pack_install(
    root: Path, inputs: Path, approval: str, *, scope: str | None = None
) -> dict[str, object]:
    """Apply the exact host-approved plan once, refusing stale software before journaling."""
    root, inputs = root.resolve(), inputs.absolute()
    record = read_document(inputs / "plan.json")
    if record.get("format") != "dinkster.project-pack-plan/1" or _approval(record) != approval:
        raise EnvironmentError("pack installation approval does not match the reviewed plan")
    if record.get("root") != str(root):
        raise EnvironmentError("pack installation plan belongs to another environment")
    project_review = cast("dict[str, object] | None", record.get("projectReview"))
    fork = cast("dict[str, object] | None", record.get("fork"))
    if project_review is not None:
        expected_scope = "only-project" if fork is not None else "every-project"
        if scope != expected_scope:
            choice = "Only this project" if fork is not None else "Every project on it"
            raise EnvironmentError(f"project pack installation requires explicit {choice} approval")
    elif scope is not None or fork is not None:
        raise EnvironmentError("project scope requires a project-bound pack review")
    source, generation, store = current_software(root)
    review_root = root
    target_inputs: dict[str, str | None] | None = None
    fork_identity: str | None = None

    def revalidate() -> None:
        if project_review is not None:
            project = cast("dict[str, object]", project_review["project"])
            if (
                project_software_review(
                    review_root, cast(str, project["id"]), cast(int, project["revision"])
                )
                != project_review
            ):
                raise EnvironmentError("projects changed after planning; request a new pack review")
        if (
            read_current(review_root) != record["current"]
            or str(store) != record["store"]
            or _project_inputs(review_root) != record["projectInputs"]
            or content_digest(source / "build.json") != record["software"]
            or generation.drift(source)
        ):
            raise EnvironmentError("environment changed after planning; request a new plan")
        if target_inputs is not None and (
            _project_inputs(root) != target_inputs
            or (root / "environment-id").is_symlink()
            or read_text(root / "environment-id", encoding="ascii") != fork_identity
        ):
            raise EnvironmentError("fork destination changed during construction")
        files = cast("dict[str, str]", record["files"])
        actual = {
            path.relative_to(inputs).as_posix()
            for path in inputs.rglob("*")
            if path.is_file()
            and path.relative_to(inputs).as_posix() not in {"plan.json", "consumed"}
        }
        if actual != set(files):
            raise EnvironmentError("reviewed pack inputs changed; request a new plan")
        for name, expected in files.items():
            path = inputs / relative_file(name)
            if (
                path.is_symlink()
                or any(parent.is_symlink() for parent in path.parents)
                or content_digest(path) != expected
            ):
                raise EnvironmentError("reviewed pack inputs changed; request a new plan")
        database = review_root / "security.sqlite3"
        if database.is_file():
            retained: set[tuple[object, ...]] = set()
            for path in (review_root / "builds").glob("*/dinkster.lock"):
                if root == review_root and path.parent.name == str(target):
                    continue
                sealed = Generation.read(path.parent / "build.json")
                if (
                    path.is_symlink()
                    or path.parent.is_symlink()
                    or content_digest(path) != dict(sealed.files).get(path.name)
                ):
                    raise EnvironmentError("security requires intact retained source locks")
                for entry in cast("list[dict[str, object]]", read_document(path)["packs"]):
                    retained.add(
                        tuple(entry[key] for key in ("pack", "version", "artifactDigest", "source"))
                    )
            security = SecurityStore(database)
            registries = cast("dict[str, str]", record["securityRegistries"])
            for entry in cast(
                "list[dict[str, object]]", cast("dict[str, object]", record["sources"])["packs"]
            ):
                artifact = SecurityArtifact(
                    registries[cast("str", entry["source"])],
                    SecurityRelease.model_validate(
                        {key: entry[key] for key in ("pack", "version", "artifactDigest")}
                    ),
                )
                result = assess(
                    security,
                    (artifact,),
                    installing=tuple(
                        entry[key] for key in ("pack", "version", "artifactDigest", "source")
                    )
                    not in retained,
                )
                if not result.allowed:
                    finding = next(item for item in result.findings if not item.allowed)
                    raise EnvironmentError(
                        f"security {finding.state}: {entry['pack']}=={entry['version']} "
                        f"({entry['artifactDigest']}), notice {finding.notice.id} "
                        f"revision {finding.notice.revision}, decision {finding.decision}"
                    )

    with ExitStack() as locks:
        if fork is not None:
            locks.enter_context(writer_lock(registry_path().parent))
        locks.enter_context(writer_lock(store))
        locks.enter_context(writer_lock(root))
        target = next_generation(root)
        preparation_progress("checking-reviewed-inputs")
        revalidate()
        if time.time() >= cast("float", record["expires"]) or (inputs / "consumed").exists():
            raise EnvironmentError("pack installation confirmation expired or was already used")
        fork_settings: dict[str, object] | None = None
        if fork is not None:
            candidate = Path(cast("str", fork["destination"]))
            fork_settings = fork_configuration(root, store, candidate)
            fork_settings["variant"] = generation.variant
            if fork_settings != fork["settings"]:
                raise EnvironmentError("fork configuration changed; request a new pack review")
        for wheel in (inputs / "wheels").rglob("*.whl"):
            identity = content_digest(wheel)
            destination = object_path(store / "wheels", identity) / wheel.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(wheel, destination)
        with (inputs / "consumed").open("x", encoding="ascii") as handle:
            handle.write(approval)
        if fork is not None:
            root = Path(cast("str", fork["destination"]))
            root.mkdir()
            locks.enter_context(writer_lock(root))
            target = 1
            assert fork_settings is not None
            journal = begin_setup(
                root,
                target,
                cast("int", fork_settings["port"]),
                registration=setup_registration(root, store),
                start=False,
            )
        else:
            journal = begin_activation(root, target, "update")
        try:
            if fork_settings is not None:
                register_project(root, store)
                write_document(root / "environment.json", fork_settings)
                atomic_write(root / "store", str(store) + "\n")
                fork_identity = secrets.token_hex(16) + "\n"
                atomic_write(root / "environment-id", fork_identity)
                target_inputs = _project_inputs(root)
            replace(Journal.read(journal), stage="building").write(journal)
            build_generation(
                root=root,
                number=target,
                store=store,
                base=generation.base,
                engine_version=generation.engine_version,
                engine_release=generation.engine_release,
                constraints=source / "constraints.txt",
                variant=generation.variant,
                worker_protocol=generation.worker_protocol,
                source_generation=source,
                pack_locks=tuple(sorted((inputs / "locks").glob("*.json"))),
                in_process_packs=generation.in_process_packs,
                own_environment_size=cast("int", record["ownEnvironmentBytes"]),
                catalog_lock=inputs / "dinkster.lock",
                artifacts=inputs / "artifacts",
                acquire_pack_wheels=False,
                source_kind=generation.source,
                artifact_sources=read_document(source / "artifact-sources.json")
                if (source / "artifact-sources.json").exists()
                else None,
            )
            preparation_progress("activating-reviewed-generation")
            activate(root, journal, revalidate=revalidate)
        except Exception as exc:
            replace(Journal.read(journal), error=str(exc)).write(journal)
            recover_activation(root, journal)
            raise
        selection: dict[str, object] = {}
        if fork is not None:
            assert project_review is not None
            project = cast("dict[str, object]", project_review["project"])
            try:
                if (
                    project_software_review(
                        review_root, cast(str, project["id"]), cast(int, project["revision"])
                    )
                    != project_review
                ):
                    raise EnvironmentError("projects changed after planning")
                selection = project_environment(
                    root,
                    cast(str, project["id"]),
                    revision=cast(int, project["revision"]),
                    apply=True,
                )
            except (OSError, ValueError) as exc:
                raise EnvironmentError(
                    f"stopped environment built at {root}; "
                    f"project selection requires readback: {exc}"
                ) from exc
    admission = root / "builds" / str(target) / "inference-process.json"
    return {
        **selection,
        **({"destination": str(root)} if fork is not None else {}),
        "current": target,
        "status": "applied",
        "plan": [],
        "engines": list(engine_status(root)),
        **({"inferenceAdmission": read_document(admission)} if admission.is_file() else {}),
    }
