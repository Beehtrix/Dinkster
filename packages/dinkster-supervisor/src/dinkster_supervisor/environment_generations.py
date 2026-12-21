"""Construct complete generations exclusively from verified local store inputs."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from blake3 import blake3
from dinkster_store import object_entries, object_path, pack_archive_path, pack_label
from dinkster_store.primitives import filesystem_path, open_read, read_bytes, read_text

from .environment_constraints import (
    installed_wheel_origins,
    requirement_hashes,
    selected_wheel_requirements,
)
from .environment_downloads import fetch_artifact
from .environment_frontend import validate_installed_frontend
from .environment_state import (
    EnvironmentError,
    Generation,
    atomic_write,
    content_digest,
    digest,
    generation_number,
    interpreter,
    library_root,
    read_document,
    write_document,
)
from .limits import ENVIRONMENT_STREAM_CHUNK_BYTES


def verify_base_inputs(base: Path, expected: dict[str, str], *, operation: str) -> None:
    """Check retained interpreter payloads and internal aliases before rebuilding."""
    if not base.is_dir():
        raise EnvironmentError(f"{operation} requires the retained base in the local store")
    if base.is_symlink():
        raise EnvironmentError(f"{operation} refuses linked local base inputs")
    boundary = base.resolve(strict=True)

    def verify_directory(directory: Path, ancestors: tuple[Path, ...]) -> None:
        resolved = directory.resolve(strict=True)
        if resolved in ancestors:
            raise EnvironmentError(f"{operation} refuses cyclic local base inputs")
        entries = list(directory.iterdir())
        for path in entries:
            if path.is_symlink() and (
                Path(os.readlink(path)).is_absolute()
                or not path.resolve(strict=True).is_relative_to(boundary)
            ):
                raise EnvironmentError(f"{operation} refuses linked local base inputs")
        for path in entries:
            if (
                path.name == "__pycache__"
                or "__pycache__" in path.resolve().relative_to(boundary).parts
            ):
                continue
            if path.is_dir():
                verify_directory(path, (*ancestors, resolved))
            elif path.is_file():
                name = "python/" + path.relative_to(base).as_posix()
                if content_digest(path) != expected.get(name):
                    raise EnvironmentError(f"{operation} requires intact local base input: {name}")

    try:
        verify_directory(base, ())
    except (OSError, RuntimeError) as exc:
        raise EnvironmentError(f"{operation} cannot verify local base inputs: {exc}") from exc


def link_file(source: str, destination: str) -> str:
    # Dereference interpreter-internal aliases so every generation is self-contained.
    original = Path(source).resolve(strict=True)
    if sys.platform == "darwin":
        import ctypes

        # macOS can resolve hardlinked executables to another generation's prefix.
        clonefile = ctypes.CDLL(None, use_errno=True).clonefile
        clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        clonefile.restype = ctypes.c_int
        if clonefile(os.fsencode(original), os.fsencode(destination), 0) == 0:
            return destination
        error = ctypes.get_errno()
        if error not in {errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL, errno.EXDEV}:
            raise OSError(error, os.strerror(error), destination)
        return shutil.copy2(original, destination)
    if sys.platform == "linux":
        import fcntl

        try:
            with open_read(original, "rb") as source_file, open(destination, "xb") as target_file:
                fcntl.ioctl(target_file.fileno(), 0x40049409, source_file.fileno())  # FICLONE
            shutil.copymode(original, destination)
            return destination
        except OSError as exc:
            if exc.errno not in {errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL, errno.EXDEV}:
                raise
            Path(destination).unlink(missing_ok=True)
    os.link(original, destination)
    return destination


def pack_operation(
    operation: str,
    *,
    generation: Path,
    store: Path,
    variant: str,
    worker_protocol: int,
    own_environment_size: int,
    source_generation: Path | None = None,
    constraints: Path | None = None,
    collection_python: Path | None = None,
    compatibility: dict[str, object] | None = None,
    locks: tuple[Path, ...] = (),
    in_process_packs: tuple[str, ...] = (),
    offline: bool = False,
    uv: str = "uv",
) -> dict[str, object]:
    """Run locked pack lifecycle tools without importing engine packages into the supervisor."""
    if operation not in {"preflight", "collect", "acquire", "rebuild", "doctor", "references"}:
        raise EnvironmentError(f"unsupported pack lifecycle operation: {operation}")
    if operation != "collect" and (collection_python is not None or compatibility is not None):
        raise EnvironmentError("host-owned diagnostics cannot construct pack environments")
    command = [
        str(collection_python or interpreter(generation)),
        "-I",
        "-B",
        "-m",
        "dinkster_workers.pack_environment",
        operation,
        "--generation",
        str(generation),
        "--generation-python",
        str(interpreter(generation)),
        "--constraints",
        str(constraints if constraints is not None else generation / "constraints.txt"),
        "--variant",
        variant,
        "--worker-protocol",
        str(worker_protocol),
        "--wheel-store",
        str(store / "wheels"),
        "--uv-cache",
        str(store / "uv-cache"),
        "--own-environment-size",
        str(own_environment_size),
        "--uv",
        uv,
    ]
    if source_generation is not None:
        command.extend(["--source-generation", str(source_generation)])
    if compatibility is not None:
        command.extend(["--compatibility", json.dumps(compatibility)])
    if offline:
        command.append("--offline")
    for lock in locks:
        command.extend(["--lock", str(lock)])
    for pack in in_process_packs:
        command.extend(["--in-process-pack", pack])
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    if operation == "acquire" and result.returncode and not result.stdout.strip():
        raise EnvironmentError(
            "selected engine cannot acquire missing pack wheels; "
            f"select a release supporting pack acquisition: {result.stderr.strip()}"
        )
    try:
        raw: object = json.loads(result.stdout)
        if not isinstance(raw, dict):
            raise ValueError("expected an object")
        document = cast("dict[str, object]", raw)
        packs, changes = document.get("packs"), document.get("changes")
        if not isinstance(packs, list) or not isinstance(changes, list):
            raise ValueError("packs and changes must be arrays")
        messages = cast("list[object]", changes)
        if any(not isinstance(message, str) for message in messages):
            raise ValueError("changes must contain strings")
        errors = (
            list(cast("list[str]", messages))
            if operation in {"doctor", "references", "collect"}
            else []
        )
        names: set[str] = set()
        for raw_pack in cast("list[object]", packs):
            if not isinstance(raw_pack, dict):
                raise ValueError("pack summary must be an object")
            row = cast("dict[str, object]", raw_pack)
            name, conflicts = row.get("pack"), row.get("conflicts")
            part = row.get("part")
            if not isinstance(name, str) or not name:
                raise ValueError("pack summaries must have distinct nonempty ids")
            if part is not None:
                if (
                    not isinstance(part, str)
                    or re.fullmatch(r"[a-z0-9][a-z0-9-]*", part) is None
                    or part == "main"
                ):
                    raise ValueError("pack summary has an invalid execution part")
                name = f"{name}~{part}"
            if name in names:
                raise ValueError("pack summaries must have distinct nonempty ids")
            names.add(name)
            if not isinstance(conflicts, list):
                raise ValueError("pack conflicts must be an array")
            conflicts = cast("list[object]", conflicts)
            if any(not isinstance(conflict, str) for conflict in conflicts):
                raise ValueError("pack conflicts must contain strings")
            for key in ("downloadBytes", "ownEnvironmentBytes"):
                size = row.get(key)
                if type(size) is not int or size < 0:
                    raise ValueError(f"{key} must be a nonnegative integer")
            errors.extend(f"{name}: {conflict}" for conflict in conflicts)
    except ValueError as exc:
        raise EnvironmentError(f"pack {operation}: invalid provisioner result: {exc}") from exc
    if result.returncode or errors:
        details = errors or cast("list[str]", messages)
        raise EnvironmentError(
            f"pack {operation} refused: {'; '.join(details) or 'provisioner failed'}"
        )
    return document


def project_operation(
    root: Path,
    *,
    generation: Path,
    variant: str,
    catalog_lock: Path | None = None,
    artifacts: Path | None = None,
    approved: dict[str, object] | None = None,
    target_generation: Path | None = None,
    requirements_only: bool = False,
    target_device: str | None = None,
) -> dict[str, object]:
    """Plan or apply workflow requirements through the generation's core adapter."""
    if requirements_only and approved is not None:
        raise EnvironmentError("requirements snapshot cannot apply a workflow plan")
    if target_device is not None and (
        approved is not None
        or requirements_only
        or target_generation is None
        or catalog_lock is None
        or artifacts is None
    ):
        raise EnvironmentError("target device requires acquired target inputs for planning only")
    command = [
        str(interpreter(generation)),
        "-I",
        "-B",
        "-m",
        "dinkster.workflow_requirements",
        "project-apply" if approved is not None else "project-plan",
        "--project-root",
        str(root),
        "--source-generation",
        str(generation),
        "--variant",
        variant,
        "--json",
    ]
    if catalog_lock is not None:
        command.extend(["--catalog-lock", str(catalog_lock)])
    if artifacts is not None:
        command.extend(["--artifacts", str(artifacts)])
    if target_generation is not None:
        command[0] = str(interpreter(target_generation))
        command.extend(["--generation", str(target_generation)])
    if target_device is not None:
        command.extend(["--target-device", target_device])
    if approved is not None:
        if target_generation is None:
            raise EnvironmentError("workflow execution requires a target snapshot")
        command.append("--yes")
    if requirements_only:
        command = [
            str(interpreter(generation)),
            "-I",
            "-B",
            "-c",
            "import json, sys\n"
            "from pathlib import Path\n"
            "from dinkster.project_requirements import load_project_requirements\n"
            "requirements, inputs = load_project_requirements(Path(sys.argv[1]))\n"
            "print(json.dumps({'requirements': requirements.to_wire(), 'inputs': list(inputs), "
            "'plan': {'packs': [], 'assets': [], 'errors': []}}))\n",
            str(root),
        ]
    from .environment_tools import library_command

    result = subprocess.run(
        command,
        input=json.dumps(approved) if approved is not None else None,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "DINKSTER_LIBRARY_COMMAND": json.dumps(library_command(root, {})),
            "DINKSTER_LIBRARY_ROOT": library_root(root),
        },
    )
    try:
        raw: object = json.loads(result.stdout)
        if not isinstance(raw, dict):
            raise ValueError("expected an object")
        document = cast("dict[str, object]", raw)
        requirements, plan, inputs = (
            document.get("requirements"),
            document.get("plan"),
            document.get("inputs"),
        )
        if not isinstance(requirements, dict) or not isinstance(plan, dict):
            raise ValueError("requirements and plan must be objects")
        if not isinstance(inputs, list):
            raise ValueError("inputs must be an array")
        actions = cast("dict[str, object]", plan)
        for kind in ("packs", "assets", "errors"):
            if not isinstance(actions.get(kind), list):
                raise ValueError(f"plan {kind} must be an array")
        errors = cast("list[object]", actions["errors"])
        if any(not isinstance(error, str) for error in errors):
            raise ValueError("plan errors must contain strings")
    except ValueError as exc:
        detail = result.stderr.strip() or str(exc)
        raise EnvironmentError(f"workflow planning failed: {detail}") from exc
    if result.returncode and not errors:
        raise EnvironmentError(f"workflow planning failed: {result.stderr.strip()}")
    return document


def retained_pack_archive(store: Path, identity: str, artifacts: Path | None = None) -> Path | None:
    """Locate selected, digest-verified software bytes without populating any cache."""
    if re.fullmatch(r"blake3:[0-9a-f]{64}", identity) is None:
        raise EnvironmentError("restore requires digest-pinned pack sources")
    if artifacts is not None and any(
        (path.is_symlink() or path.is_junction())
        for path in (artifacts, *artifacts.parents)
        if path == artifacts or path.is_relative_to(store)
    ):
        raise EnvironmentError("restore refuses a linked source archive cache")
    engines = store / "engines"
    if engines.is_symlink() or engines.is_junction():
        raise EnvironmentError("restore refuses a linked engine cache")
    caches = ([artifacts] if artifacts is not None else []) + [
        path / "artifacts" for _, path in object_entries(engines)
    ]
    candidates = [pack_archive_path(cache, identity) for cache in caches]
    for archive in candidates:
        if any(
            (path.is_symlink() or path.is_junction())
            for path in (archive, *archive.parents)
            if path in (archive, artifacts) or path.is_relative_to(store)
        ):
            raise EnvironmentError("restore refuses linked source archives")
        if not archive.is_file():
            continue
        retained = blake3()
        with open_read(archive, "rb") as source:
            for chunk in iter(lambda: source.read(ENVIRONMENT_STREAM_CHUNK_BYTES), b""):
                retained.update(chunk)
        if retained.hexdigest() == identity[7:]:
            return archive
    return None


ACQUIRE_PACK_SOURCES = """
import json, os, sys
from pathlib import Path
from dinkster.installer import Installer
from dinkster.registries import (
    RegistryConfig, load_registries, routing_registry_fetcher, select_registry,
)
from dinkster_registry import Lockfile
project = Path(sys.argv[1])
arguments = dict(zip(sys.argv[2::2], sys.argv[3::2], strict=True))
config_path = project / 'registries.toml'
if '--registries' in arguments:
    config = load_registries(Path(arguments['--registries']))
elif config_path.is_file():
    config = load_registries(config_path)
elif os.environ.get('DINKSTER_REGISTRIES'):
    config = load_registries(Path(os.environ['DINKSTER_REGISTRIES']))
else:
    config = RegistryConfig()
selector = arguments.get('--registry', os.environ.get('DINKSTER_REGISTRY', ''))
if (not selector and not config_path.is_file()
        and not os.environ.get('DINKSTER_REGISTRIES') and '--registries' not in arguments):
    selector = 'https://registry.dinkster.org'
selected = select_registry(config, selector) if selector else None
installer = Installer(
    Path.cwd(), accelerator='cpu', registry_fetch=routing_registry_fetcher(config, selected),
)
missing = {}
mirrors = json.loads(arguments.get('--git-mirrors', '{}'))
for entry in Lockfile.from_record_json(sys.stdin.read()).packs:
    try:
        if mirrors.get(entry.pack):
            installer.acquire(entry, git_mirror=mirrors[entry.pack])
        else:
            installer.acquire(entry)
    except Exception as exc:
        missing[entry.artifact_digest] = str(exc)
print(json.dumps(missing))
"""


def restore_pack_sources(
    generation: Path,
    *,
    catalog_lock: Path,
    artifacts: Path,
    project: Path,
    store: Path,
    registry_arguments: tuple[str, ...] = (),
    python: Path | None = None,
) -> None:
    """Acquire exact source bytes in scratch without provisioning or activating packs."""
    lock = read_document(catalog_lock)
    if not lock["packs"]:
        return
    provenance = generation / "artifact-sources.json"
    mirrors = {
        name: row["gitMirror"]
        for name, row in cast(
            "dict[str, dict[str, object]]",
            read_document(provenance).get("packs", {}) if provenance.is_file() else {},
        ).items()
        if row.get("gitMirror")
    }
    with tempfile.TemporaryDirectory(prefix="dinkster-pack-restore-") as directory:
        scratch = Path(directory).resolve()
        cache = scratch / "artifacts"
        cache.mkdir()
        for row in cast("list[dict[str, object]]", lock["packs"]):
            identity = row.get("artifactDigest")
            if not isinstance(identity, str):
                raise EnvironmentError("restore requires digest-pinned pack sources")
            archive = retained_pack_archive(store, identity, artifacts)
            if archive is not None:
                # Older target engines still consume flat digest-named archives.
                shutil.copyfile(archive, cache / f"{identity[7:]}.zip")
        completed = subprocess.run(
            [
                str(python or interpreter(generation)),
                "-I",
                "-B",
                "-c",
                ACQUIRE_PACK_SOURCES,
                str(project),
                *(["--git-mirrors", json.dumps(mirrors)] if mirrors else []),
                *registry_arguments,
            ],
            cwd=scratch,
            input=json.dumps(lock),
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "DINKSTER_SHARED_STORE": ""},
        )
        if completed.returncode:
            raise EnvironmentError(
                "target exact source restore refused: "
                + (completed.stderr.strip() or completed.stdout.strip())
            )
        try:
            missing: object = json.loads(completed.stdout)
            if not isinstance(missing, dict) or any(
                not isinstance(identity, str) or not isinstance(reason, str)
                for identity, reason in cast("dict[object, object]", missing).items()
            ):
                raise ValueError("expected source identities and errors")
        except ValueError as exc:
            raise EnvironmentError(f"invalid source acquisition result: {exc}") from exc
        if missing:
            raise EnvironmentError(
                "target exact source restore refused:\n"
                + "\n".join(
                    f"{identity}: {reason}"
                    for identity, reason in cast("dict[str, str]", missing).items()
                )
            )
        for row in cast("list[dict[str, object]]", lock["packs"]):
            identity = cast("str", row["artifactDigest"])
            archive = pack_archive_path(cache, identity)
            if archive.is_symlink():
                raise EnvironmentError("restore refuses linked source archives")
            fetch_artifact(
                (str(archive.parent),),
                archive.name,
                pack_archive_path(
                    artifacts,
                    identity,
                    label=pack_label(cast("str", row["pack"]), cast("str", row["version"])),
                ),
                content_digest(archive)[7:],
                archive.stat().st_size,
            )


def stage_pack_sources(generation: Path, *, catalog_lock: Path, artifacts: Path) -> tuple[str, ...]:
    """Run source admission in the unsealed target, never in the supervisor interpreter."""
    if not all(path.is_absolute() for path in (generation, catalog_lock, artifacts)):
        raise EnvironmentError("source staging requires absolute snapshot, lock and cache paths")
    result = subprocess.run(
        [
            str(interpreter(generation)),
            "-I",
            "-B",
            "-m",
            "dinkster.generation_packs",
            "--generation",
            str(generation),
            "--catalog-lock",
            str(catalog_lock),
            "--artifacts",
            str(artifacts),
            "--json",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    try:
        raw: object = json.loads(result.stdout)
        if not isinstance(raw, dict):
            raise ValueError("expected an object")
        document = cast("dict[str, object]", raw)
        packs, errors = document.get("packs"), document.get("errors")
        if not isinstance(packs, list) or not isinstance(errors, list):
            raise ValueError("packs and errors must be arrays")
        names, messages = cast("list[object]", packs), cast("list[object]", errors)
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("packs must contain nonempty ids")
        if len(set(cast("list[str]", names))) != len(names):
            raise ValueError("packs must not repeat an id")
        if any(not isinstance(message, str) for message in messages):
            raise ValueError("errors must contain strings")
    except ValueError as exc:
        raise EnvironmentError(f"pack source staging: invalid admission result: {exc}") from exc
    if result.returncode or messages:
        details = "; ".join(cast("list[str]", messages)) or "admission failed"
        raise EnvironmentError(f"pack source staging refused: {details}")
    if not (generation / "dinkster.lock").is_file():
        raise EnvironmentError("pack source staging did not write the installed source lock")
    return tuple(cast("list[str]", names))


def prepare_pack_catalogs(generation: Path, in_process_packs: tuple[str, ...]) -> None:
    """Prepare admitted pack catalogs in the target before sealing its file inventory."""
    command = [
        str(interpreter(generation)),
        "-I",
        "-B",
        "-m",
        "dinkster.manager",
        "--root",
        "",
        "prepare-catalogs",
        "--generation",
        str(generation),
    ]
    for pack in in_process_packs:
        command.extend(["--in-process-pack", pack])
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    if result.returncode:
        raise EnvironmentError(
            f"pack catalog preparation failed: {result.stderr.strip() or result.stdout.strip()}"
        )


def prepare_engine_interpreter(
    destination: Path,
    *,
    store: Path,
    base: str,
    constraints: Path,
    uv: str = "uv",
    refresh_cache: bool = False,
    uv_cache: Path | None = None,
) -> Path:
    """Prepare acquired engine inputs in a new caller-owned, unsealed directory.

    The caller holds the store writer lock and owns destination cleanup on both
    success and failure. No project, journal, pack or generation record is written.
    """
    digest(base)
    source = object_path(store / "bases", base) / "python"
    if destination.exists():
        raise EnvironmentError(f"interpreter destination already exists: {destination}")
    if not source.is_dir():
        raise EnvironmentError(f"base {base} is not in the local store")
    parent = destination.parent
    while not parent.exists():
        parent = parent.parent
    if source.stat().st_dev != parent.stat().st_dev:
        raise EnvironmentError("environment and wheel store must be on the same volume")
    if not constraints.is_file():
        raise EnvironmentError("effective constraints.txt is missing")

    def ignore_bytecode(directory: str, names: list[str]) -> set[str]:
        return {
            name
            for name in names
            if name == "__pycache__"
            or "__pycache__"
            in (Path(directory) / name).resolve().relative_to(source.resolve()).parts
        }

    destination.mkdir(parents=True)
    shutil.copytree(
        source,
        destination / "python",
        copy_function=link_file,
        ignore=ignore_bytecode,
    )
    shutil.copyfile(constraints, destination / "constraints.txt")
    python = interpreter(destination)
    if not python.is_file():
        raise EnvironmentError(f"base has no snapshot interpreter: {python}")
    base_python = source / python.relative_to(destination / "python")
    link_mode = "hardlink" if python.samefile(base_python) else "clone"
    wheels = store / "wheels"
    hashes = requirement_hashes(read_text(constraints, encoding="utf-8"))
    links = [
        wheels,
        *sorted(
            path
            for identity in hashes
            if (path := object_path(wheels, "sha256:" + identity)).is_dir()
        ),
    ]
    command = [
        uv,
        "pip",
        "sync",
        "--python",
        str(python),
        # Standalone bases may carry a manager marker; only this owned target is writable.
        "--break-system-packages",
        "--offline",
        "--no-index",
        "--require-hashes",
        # A same-version base distribution need not have come from the selected wheel.
        "--reinstall",
        "--only-binary",
        ":all:",
        "--link-mode",
        link_mode,
        "-",
    ]
    # Keep selected local wheel URLs off Windows' bounded command line.
    requirements, selected = selected_wheel_requirements(
        python, read_text(constraints, encoding="utf-8"), links
    )
    environment = {
        **os.environ,
        "UV_CACHE_DIR": str(uv_cache if uv_cache is not None else store / "uv-cache"),
        "UV_OFFLINE": "1",
        "UV_NO_INDEX": "1",
        "UV_PYTHON_DOWNLOADS": "never",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if refresh_cache:
        # A hand-edited hardlink can also corrupt uv's extracted cache.
        cleaned = subprocess.run(
            [uv, "cache", "clean"], env=environment, capture_output=True, text=True
        )
        if cleaned.returncode:
            raise EnvironmentError(f"cannot refresh snapshot cache: {cleaned.stderr.strip()}")
    result = subprocess.run(
        command, input=requirements, env=environment, capture_output=True, text=True
    )
    if result.returncode:
        raise EnvironmentError(f"offline snapshot sync failed: {result.stderr.strip()}")
    validate_installed_frontend(destination)
    write_document(
        destination / "installed-wheels.json",
        {"format": "dinkster.installed-wheels/1", "wheels": selected, "inherited": []},
    )
    return python


@contextmanager
def prepare_registry_inputs(
    *,
    store: Path,
    base: str,
    constraints: Path,
    variant: str,
    engine_version: str,
    project: Path,
    installed_lock: Path | None = None,
    additions: tuple[str, ...] = (),
    pack_locks: tuple[Path, ...] = (),
    prepare_locks: Callable[[Path, Path, Path, Path], tuple[Path, ...]] | None = None,
    preflight: Callable[[Path, Path, Path], None] | None = None,
) -> Generator[tuple[Path, Path, tuple[Path, ...], dict[str, str]]]:
    """Keep target-owned registry inputs alive through candidate construction.

    The caller holds the store lock and has acquired engine/base inputs. No
    candidate generation or activation journal has been created. Inputs are removed
    on refusal, failed construction and successful activation alike.

    ``prepare_locks`` receives the scratch engine directory (with effective
    constraints), selected catalog, archive cache and new lock output directory.
    It replaces published lock retrieval, including when it returns no locks.
    Explicit ``pack_locks`` take precedence over either automatic producer.
    ``preflight`` checks the scratch engine, catalog and archives before locks
    are prepared; it also runs when explicit locks override automatic preparation.
    ``additions`` retains installed sources and acquires published dependency locks
    only for exact new selections. Construction inherits the old dependency locks
    from its source generation instead of retrieving them from the registry again.
    """
    if additions and installed_lock is None:
        raise EnvironmentError("additive registry preparation requires installed sources")
    with tempfile.TemporaryDirectory(dir=store, prefix=".registry-") as directory:
        scratch = Path(directory)
        python = prepare_engine_interpreter(
            scratch / "engine", store=store, base=base, constraints=constraints
        )
        catalog = scratch / "dinkster.lock"
        artifacts = scratch / "artifacts"
        output = scratch / "locks"
        command = [str(python), "-I", "-B", "-m", "dinkster.manager", "--root", str(project)]

        def run(arguments: list[str]) -> dict[str, object]:
            completed = subprocess.run([*command, *arguments], capture_output=True, text=True)
            if completed.returncode:
                raise EnvironmentError(
                    "target registry preparation refused: "
                    + (completed.stderr.strip() or completed.stdout.strip())
                )
            try:
                raw: object = json.loads(completed.stdout)
                if not isinstance(raw, dict):
                    raise ValueError("expected an object")
            except ValueError as exc:
                raise EnvironmentError(
                    f"target registry preparation: invalid result: {exc}"
                ) from exc
            return cast("dict[str, object]", raw)

        selection = (
            ["--installed-lock", str(installed_lock), "--retain-sources"]
            if installed_lock is not None
            else ["--allow-missing"]
        )
        for addition in additions:
            selection.extend(["--add", addition])
        snapshot: list[str] = []
        if not pack_locks and prepare_locks is None:
            # Historical target engines do not expose operation-owned snapshots.
            help_result = subprocess.run(
                [*command, "prepare-registry-sources", "--help"],
                capture_output=True,
                text=True,
            )
            if help_result.returncode:
                raise EnvironmentError(
                    "target registry preparation refused: "
                    + (help_result.stderr.strip() or help_result.stdout.strip())
                )
            if "--index-snapshot" in help_result.stdout:
                snapshot = ["--index-snapshot", str(scratch / "index")]
            if "--base-id" in help_result.stdout:
                snapshot.extend(["--variant", variant, "--base-id", base])
        sources = run(
            [
                "prepare-registry-sources",
                "--catalog-lock",
                str(catalog),
                "--artifacts",
                str(artifacts),
                *selection,
                *snapshot,
            ]
        )
        unavailable = sources.get("unavailable")
        if (
            sources.get("engineVersion") != engine_version
            or sources.get("catalogLock") != str(catalog)
            or sources.get("artifacts") != str(artifacts)
            or not catalog.is_file()
            or not artifacts.is_dir()
            or not isinstance(unavailable, dict)
            or any(
                not isinstance(k, str) or not isinstance(v, str)
                for k, v in cast("dict[object, object]", unavailable).items()
            )
            or (installed_lock is not None and unavailable)
        ):
            raise EnvironmentError(
                "target registry preparation returned inconsistent source inputs"
            )
        if preflight is not None:
            preflight(scratch / "engine", catalog, artifacts)
        if pack_locks:
            yield catalog, artifacts, pack_locks, cast("dict[str, str]", unavailable)
            return
        if prepare_locks is not None:
            raw_locks: object = [
                str(path) for path in prepare_locks(scratch / "engine", catalog, artifacts, output)
            ]
        else:
            prepared = run(
                [
                    "prepare-registry-locks",
                    "--catalog-lock",
                    str(catalog),
                    "--output",
                    str(output),
                    "--variant",
                    variant,
                    "--base-id",
                    base,
                    "--registry-only",
                    *snapshot,
                    *[
                        argument
                        for addition in additions
                        for argument in ("--pack", addition.partition("@")[0])
                    ],
                ]
            )
            raw_locks = prepared.get("locks")
        if not isinstance(raw_locks, list) or not output.is_dir() or output.is_symlink():
            raise EnvironmentError("target registry preparation returned invalid lock paths")
        paths: list[Path] = []
        for value in cast("list[object]", raw_locks):
            if not isinstance(value, str):
                raise EnvironmentError("target registry preparation returned invalid lock paths")
            path = Path(value)
            if (
                not path.is_absolute()
                or path.parent != output
                or path.is_symlink()
                or not path.is_file()
                or path in paths
            ):
                raise EnvironmentError("target registry preparation returned invalid lock paths")
            paths.append(path)
        yield catalog, artifacts, tuple(paths), cast("dict[str, str]", unavailable)


def build_generation(
    *,
    root: Path,
    number: int,
    store: Path,
    base: str,
    engine_version: str,
    engine_release: str,
    constraints: Path,
    variant: str,
    worker_protocol: int,
    in_process_packs: tuple[str, ...] = (),
    isolated_inference_packs: tuple[str, ...] | None = None,
    source_generation: Path | None = None,
    pack_locks: tuple[Path, ...] = (),
    own_environment_size: int | None = None,
    catalog_lock: Path | None = None,
    artifacts: Path | None = None,
    prepare_packs: Callable[[Path], None] | None = None,
    acquire_pack_wheels: bool = False,
    acquire_pack_sources: bool = False,
    refresh_cache: bool = False,
    uv: str = "uv",
    source_kind: str = "published",
    artifact_sources: dict[str, object] | None = None,
) -> Generation:
    """Build a target without activating it or touching another generation.

    The caller has already verified/extracted the base and fetched the engine
    artifacts, and holds the project/store writer locks. ``constraints`` is
    the effective hashed requirements assembled for the selected base variant.
    Pack preflight, optional acquisition, offline rebuild and doctor run before
    source admission and inventory. Repair and move use only retained local wheels.
    Additional staging may run through ``prepare_packs``; any failure removes the
    incomplete target.
    """
    generation_number(number)
    digest(base)
    digest(engine_release)
    if isolated_inference_packs is None:
        previous = source_generation / "build.json" if source_generation else None
        isolated_inference_packs = (
            Generation.read(previous).isolated_inference_packs
            if previous is not None and previous.is_file()
            else ()
        )
    if (catalog_lock is None) != (artifacts is None):
        raise EnvironmentError("source staging requires both catalog lock and artifact cache")
    source = object_path(store / "bases", base) / "python"
    destination = root / "builds" / str(number)
    if destination.exists():
        raise EnvironmentError(f"snapshot {number} already exists")
    from .environment_tools import library_command

    engine_manifest = object_path(store / "engines", engine_release) / "release-manifest.json"
    library_command(
        root,
        read_document(engine_manifest) if engine_manifest.is_file() else {},
        sources=artifact_sources,
    )
    try:
        prepare_engine_interpreter(
            destination,
            store=store,
            base=base,
            constraints=constraints,
            uv=uv,
            refresh_cache=refresh_cache,
        )
        if source_kind == "local" or (source.parent / "manifest.json").is_file():
            shutil.copyfile(source.parent / "manifest.json", destination / "base-manifest.json")
        engine_manifest = object_path(store / "engines", engine_release) / "release-manifest.json"
        try:
            engine_manifest.lstat()
        except FileNotFoundError:
            # Legacy and direct local callers may have no retained release manifest.
            pass
        else:
            retained = destination / "engine-manifest.json"
            shutil.copyfile(engine_manifest, retained)
            manifest_identity = (
                "sha256:"
                + hashlib.sha256(
                    json.dumps(read_document(retained), sort_keys=True).encode()
                ).hexdigest()
                if read_document(retained).get("source") in {"local", "git"}
                else content_digest(retained)
            )
            if manifest_identity != engine_release:
                raise EnvironmentError("retained engine manifest does not match engine release")
        receipt = read_document(destination / "installed-wheels.json")
        receipt["wheels"] = installed_wheel_origins(
            cast("list[dict[str, object]]", receipt["wheels"]),
            read_document(destination / "base-manifest.json")
            if (destination / "base-manifest.json").is_file()
            else {},
            read_document(destination / "engine-manifest.json")
            if (destination / "engine-manifest.json").is_file()
            else {},
            cast("str", (artifact_sources or {}).get("dependencyVariant", variant)),
            cast("dict[str, object] | None", (artifact_sources or {}).get("channel")),
            cast("dict[str, object] | None", (artifact_sources or {}).get("inference")),
        )
        write_document(destination / "installed-wheels.json", receipt)
        if artifact_sources is not None:
            write_document(destination / "artifact-sources.json", artifact_sources)
        provisioned: set[str] = set()
        if (
            (source_generation is not None and (source_generation / "packs").is_dir())
            or pack_locks
            or (in_process_packs and prepare_packs is None)
        ):
            if own_environment_size is None:
                raise EnvironmentError("pack planning requires the measured own-environment size")
            operations = (
                ("preflight", "acquire", "rebuild", "doctor")
                if acquire_pack_wheels
                else ("preflight", "rebuild", "doctor")
            )
            missing_pack_wheels = False
            for operation in operations:
                if operation == "acquire" and not missing_pack_wheels:
                    continue
                provision = pack_operation(
                    operation,
                    generation=destination,
                    store=store,
                    variant=variant,
                    worker_protocol=worker_protocol,
                    own_environment_size=own_environment_size,
                    source_generation=source_generation if operation != "doctor" else None,
                    locks=pack_locks if operation != "doctor" else (),
                    in_process_packs=in_process_packs,
                    # Online compatibility planning may fetch verified wheel metadata.
                    offline=not acquire_pack_wheels or operation not in {"preflight", "acquire"},
                    uv=uv,
                )
                if operation == "preflight":
                    missing_pack_wheels = any(
                        cast("int", row["downloadBytes"]) > 0
                        for row in cast("list[dict[str, object]]", provision["packs"])
                    )
                provisioned = {
                    cast("str", row["pack"])
                    for row in cast("list[dict[str, object]]", provision["packs"])
                }
        if prepare_packs is None and source_generation is not None:
            development = source_generation / "development-sources.json"
            if development.is_file():
                shutil.copyfile(development, destination / development.name)
        if catalog_lock is not None and artifacts is not None:
            if acquire_pack_sources:
                restore_pack_sources(
                    destination,
                    catalog_lock=catalog_lock,
                    artifacts=artifacts,
                    project=root,
                    store=store,
                )
            selected = stage_pack_sources(
                destination, catalog_lock=catalog_lock, artifacts=artifacts
            )
            retained = object_path(store / "engines", engine_release) / "artifacts"
            if any(
                path.is_symlink() for path in (retained, retained.parent, retained.parent.parent)
            ):
                raise EnvironmentError("source archives require an unlinked engine cache")
            if artifacts != retained:
                lock = read_document(catalog_lock)
                for row in cast("list[dict[str, object]]", lock["packs"]):
                    identity = cast("str", row["artifactDigest"])
                    archive = pack_archive_path(artifacts, identity)
                    if archive.is_symlink():
                        raise EnvironmentError("source archives must not be linked")
                    fetch_artifact(
                        (str(archive.parent),),
                        archive.name,
                        pack_archive_path(
                            retained,
                            identity,
                            label=pack_label(cast("str", row["pack"]), cast("str", row["version"])),
                        ),
                        content_digest(archive)[7:],
                        archive.stat().st_size,
                    )
            missing = set(selected) - provisioned
            if missing:
                raise EnvironmentError(
                    f"selected packs have no dependency lock: {', '.join(sorted(missing))}"
                )
            prepare_pack_catalogs(destination, in_process_packs)
        if prepare_packs is not None:
            prepare_packs(destination)
        if prepare_packs is None and (destination / "development-sources.json").is_file():
            from .environment_development import install_live_sources

            install_live_sources(
                destination, read_document(destination / "development-sources.json")
            )
        if (destination / "engine-manifest.json").is_file() and read_document(
            destination / "engine-manifest.json"
        ).get("source") == "git":
            from .environment_sources import install_source_editables

            install_source_editables(destination, store, engine_release)
        if (destination / "dinkster.lock").is_file():
            manager = [
                str(interpreter(destination)),
                "-I",
                "-B",
                "-m",
                "dinkster.manager",
                "--root",
                "",
            ]
            command = [
                *manager,
                "prepare-inference",
                "--generation",
                str(destination),
            ]
            for pack in in_process_packs:
                command.extend(["--in-process-pack", pack])
            for pack in isolated_inference_packs:
                command.extend(["--isolated-inference-pack", pack])
            if source_kind == "local":
                command.append("--local-build")
            # Exact restore must not add metadata to older engine releases.
            available = subprocess.run([*manager, "--help"], capture_output=True, text=True)
            if available.returncode:
                raise EnvironmentError(
                    "inference preparation capability check failed: "
                    + (available.stderr.strip() or available.stdout.strip())
                )
            if "prepare-inference" in available.stdout:
                options = subprocess.run(
                    [*manager, "prepare-inference", "--help"], capture_output=True, text=True
                )
                if options.returncode:
                    raise EnvironmentError("inference preparation option discovery failed")
                if "--wheel-store" in options.stdout:
                    command.extend(
                        [
                            "--wheel-store",
                            str(store / "wheels"),
                            "--uv-cache",
                            str(store / "uv-cache"),
                            "--uv",
                            uv,
                        ]
                    )
                    if source_generation is not None:
                        command.extend(["--source-generation", str(source_generation)])
                    if acquire_pack_wheels:
                        command.append("--online")
                result = subprocess.run(command, capture_output=True, text=True)
                if result.returncode:
                    raise EnvironmentError(
                        "inference process preparation failed: "
                        + (result.stderr.strip() or result.stdout.strip())
                    )
        # Extend before traversal: even is_file() can silently omit a deep wheel member.
        destination = filesystem_path(destination)
        files = tuple(
            (path.relative_to(destination).as_posix(), content_digest(path))
            for path in sorted(destination.rglob("*"))
            if path.is_file()
            and (
                path.relative_to(destination).parts[0] not in {"packs", "inference"}
                or (
                    len(path.relative_to(destination).parts) == 3
                    and path.name in {"pack-lock.json", "installed-wheels.json"}
                )
            )
            and (
                "__pycache__" not in path.relative_to(destination).parts
                or "dinkster-schema-catalog" in path.relative_to(destination).parts
            )
        )
        generation = Generation(
            number,
            base,
            engine_version,
            engine_release,
            content_digest(destination / "constraints.txt"),
            variant,
            worker_protocol,
            files,
            in_process_packs,
            source_kind,
            isolated_inference_packs,
        )
        generation.write(destination / "build.json")
        manifest = destination / "engine-manifest.json"
        capabilities = read_document(manifest).get("capabilities") if manifest.is_file() else None
        if not isinstance(capabilities, list) or "build-metadata/1" not in capabilities:
            atomic_write(destination / "generation.json", read_bytes(destination / "build.json"))
        return generation
    except BaseException:
        if destination.exists():
            shutil.rmtree(filesystem_path(destination))
        raise
