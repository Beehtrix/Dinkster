"""Install reviewed dependency locks into pack venvs or a fresh snapshot."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from dinkster_store.primitives import read_text
from packaging.requirements import Requirement
from packaging.tags import parse_tag
from packaging.utils import canonicalize_name, parse_wheel_filename

from .boundary import PROTOCOL_VERSION
from .pack_lock import GenerationPackages, PackLock, PackPlan, plan_pack
from .provision import ProvisionError
from .wheel_download import fetch_wheel as fetch_wheel
from .wheel_download import verify_wheel


def venv_python(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _require_fresh_generation(generation: Path) -> None:
    current = generation.parent.parent / "current"
    if (
        (generation / "build.json").exists()
        or (generation / "generation.json").exists()
        or (current.is_file() and read_text(current).strip() == generation.name)
    ):
        raise ProvisionError("packs require a fresh, inactive target snapshot")


def _run(command: list[str], cache: Path) -> str:
    environment = {**os.environ, "UV_CACHE_DIR": str(cache)}
    result = subprocess.run(command, capture_output=True, text=True, env=environment)
    if result.returncode:
        raise ProvisionError((result.stderr or result.stdout).strip())
    return result.stdout


def _create_layered_venv(generation_python: Path, directory: Path, uv_cache: Path, uv: str) -> Path:
    _run(
        [
            uv,
            "venv",
            "--python",
            str(generation_python),
            "--system-site-packages",
            "--relocatable",
            str(directory),
        ],
        uv_cache,
    )
    python = venv_python(directory)
    if python.is_symlink():
        python.unlink()
        python.symlink_to(os.path.relpath(generation_python.absolute(), python.parent.absolute()))
    return python


def fetch_pack_wheels(plan: PackPlan, store: Path, *, offline: bool = False) -> tuple[Path, ...]:
    """Acquire only selected locked wheels, with actionable pack and source diagnostics."""
    plan.require_layering()
    paths: list[Path] = []
    errors: list[str] = []
    for wheel in plan.wheels:
        try:
            paths.append(fetch_wheel(wheel, store, offline=offline))
        except (ProvisionError, OSError, ValueError) as exc:
            errors.append(
                f"pack {plan.lock.execution_id}: {wheel.url}: download/verification failed: {exc}"
            )
    if errors:
        raise ProvisionError("\n".join(errors))
    return tuple(paths)


def provision_pack(
    plan: PackPlan,
    *,
    generation_python: Path,
    packs: Path,
    wheel_store: Path,
    uv_cache: Path,
    variant: str,
    uv: str = "uv",
    in_process: bool = False,
    offline: bool = False,
) -> Path:
    """Recheck the plan and stage hashed wheels before recording the pack lock."""
    _require_fresh_generation(packs.parent)
    plan.require_layering()
    parent_packages = GenerationPackages.inspect(generation_python)
    current_plan = plan_pack(
        plan.lock,
        parent_packages,
        variant=variant,
        own_environment_size=plan.own_environment_size,
        wheel_store=wheel_store,
        offline=offline,
        overrides=plan.overrides,
    )
    current_plan.require_layering()
    if current_plan != plan:
        raise ProvisionError(
            f"pack {plan.lock.execution_id}: snapshot changed; review the plan again"
        )
    destination = packs / plan.lock.execution_id
    if destination.exists():
        raise ProvisionError(f"pack venv already exists: {destination}; rebuild from its lock")
    if in_process:
        if plan.overrides:
            raise ProvisionError("dependency overrides require a child environment")
        generation = packs.parent
        if not generation_python.resolve().is_relative_to((generation / "python").resolve()):
            raise ProvisionError(
                "in-process interpreter must belong to the target snapshot's python directory"
            )
    wheels = fetch_pack_wheels(plan, wheel_store, offline=offline)
    try:
        if in_process:
            destination.mkdir(parents=True)
            python = generation_python
        else:
            python = _create_layered_venv(generation_python, destination, uv_cache, uv)
        if wheels:
            with tempfile.TemporaryDirectory(prefix="dinkster-wheel-pins-") as temporary:
                requirements = Path(temporary) / "requirements.txt"
                pins: list[str] = []
                for wheel, path in zip(plan.wheels, wheels, strict=True):
                    name, _, _, _ = parse_wheel_filename(wheel.filename)
                    pins.append(f"{name} @ {path.resolve().as_uri()} --hash=sha256:{wheel.sha256}")
                requirements.write_text("\n".join(pins) + "\n", encoding="ascii")
                _run(
                    [
                        uv,
                        "pip",
                        "install",
                        "--python",
                        str(python),
                        "--no-config",
                        "--no-deps",
                        "--require-hashes",
                        "--only-binary",
                        ":all:",
                        "--offline",
                        "--no-index",
                        *(["--break-system-packages"] if in_process else []),
                        "--requirements",
                        str(requirements),
                    ],
                    uv_cache,
                )
        plan.lock.write(destination / "pack-lock.json")
        (destination / "installed-wheels.json").write_text(
            json.dumps(
                {
                    "format": "dinkster.installed-wheels/1",
                    "wheels": [
                        {
                            "filename": wheel.filename,
                            "size": wheel.size,
                            "sha256": wheel.sha256,
                            "registry": wheel.registry,
                        }
                        for wheel in plan.wheels
                    ],
                    "inherited": sorted(
                        {
                            package.name
                            for package in plan.lock.packages
                            if package.name in parent_packages.versions
                            and package.name not in plan.overrides
                        }
                        | ({"dinkster-api"} if plan.lock.engine is not None else set())
                    ),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="ascii",
        )
        return python
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def pack_drift(
    python: Path,
    lock: PackLock,
    generation: GenerationPackages,
    *,
    overrides: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Report extra, missing, or changed local distributions and offer a lock rebuild."""
    script = """
import importlib.metadata as m, json, sysconfig
print(json.dumps({d.metadata['Name']: d.version for d in m.distributions(
    path=[sysconfig.get_path('purelib'), sysconfig.get_path('platlib')]) if d.metadata['Name']}))
"""
    try:
        result = subprocess.run([str(python), "-c", script], capture_output=True, text=True)
    except OSError:
        return (f"{lock.execution_id}: interpreter unavailable; rebuild from pack-lock.json",)
    if result.returncode:
        return (f"{lock.execution_id}: interpreter unavailable; rebuild from pack-lock.json",)
    actual: dict[str, str] = {canonicalize_name(k): v for k, v in json.loads(result.stdout).items()}
    expected = {
        package.name: package.version
        for package in lock.packages
        if package.name not in generation.versions or package.name in overrides
    }
    return tuple(
        f"{lock.execution_id}: {name}: expected {expected.get(name, 'absent')}, "
        f"found {actual.get(name, 'absent')}; rebuild from pack-lock.json"
        for name in sorted(actual.keys() | expected.keys())
        if actual.get(name) != expected.get(name)
    )


def scratch_venv(
    *, generation_python: Path, directory: Path, uv_cache: Path, uv: str = "uv"
) -> Path:
    """Return a disposable terminal interpreter, never the immutable generation."""
    if not venv_python(directory).is_file():
        return _create_layered_venv(generation_python, directory, uv_cache, uv)
    return venv_python(directory)


@dataclass(frozen=True)
class GenerationContext:
    generation: Path
    generation_python: Path
    constraints: Path
    variant: str
    worker_protocol: int
    wheel_store: Path
    uv_cache: Path
    own_environment_size: int
    uv: str = "uv"
    in_process_packs: tuple[str, ...] = ()
    offline: bool = False

    def validate(self) -> None:
        if self.worker_protocol != PROTOCOL_VERSION:
            raise ProvisionError(
                f"workerProtocol mismatch: snapshot declares {self.worker_protocol}, "
                f"provisioner speaks {PROTOCOL_VERSION}"
            )
        if not self.constraints.is_file():
            raise ProvisionError(f"snapshot constraints missing: {self.constraints}")
        if self.own_environment_size < 0:
            raise ProvisionError("own-environment size must not be negative")


def _generation_locks(
    source_generation: Path | None,
    overrides: Sequence[Path],
    *,
    errors: list[str] | None = None,
) -> tuple[PackLock, ...]:
    locks: dict[str, PackLock] = {}
    failures: list[str] = []
    replacements: dict[str, PackLock] = {}
    for path in overrides:
        try:
            lock = PackLock.read(path)
            if lock.execution_id in replacements:
                raise ProvisionError(
                    "more than one supplied dependency lock for the same pack execution part"
                )
            replacements[lock.execution_id] = lock
        except (ProvisionError, OSError, ValueError) as exc:
            failures.append(f"dependency lock {path}: {exc}")
    if source_generation is not None:
        if not source_generation.is_dir():
            failures.append(f"source snapshot missing: {source_generation}")
        packs = source_generation / "packs"
        if packs.is_dir():
            for directory in sorted(packs.iterdir()):
                if not directory.is_dir():
                    continue
                path = directory / "pack-lock.json"
                if directory.name in replacements:
                    locks[directory.name] = replacements[directory.name]
                else:
                    try:
                        if not path.is_file():
                            raise ProvisionError("recorded dependency lock missing")
                        lock = PackLock.read(path)
                        if lock.execution_id != directory.name:
                            raise ProvisionError(f"recorded lock names {lock.execution_id}")
                        if lock.part is None or lock.pack not in replacements:
                            locks[lock.execution_id] = lock
                    except (ProvisionError, OSError, ValueError) as exc:
                        failures.append(f"pack {directory.name}: {exc}")
    locks.update(replacements)
    if errors is not None:
        errors.extend(failures)
    elif failures:
        raise ProvisionError("\n".join(failures))
    return tuple(locks[name] for name in sorted(locks))


def preflight_generation(
    context: GenerationContext,
    *,
    source_generation: Path | None = None,
    locks: Sequence[Path] = (),
    engine_only: bool = False,
    errors: list[str] | None = None,
    facts: GenerationPackages | None = None,
) -> tuple[PackPlan, ...]:
    """Plan recorded packs, verifying private-wheel metadata for shared version changes."""
    context.validate()
    if source_generation is None and (context.generation.parent.parent / "current").exists():
        raise ProvisionError("source snapshot is required for an existing environment")
    recorded = _generation_locks(source_generation, locks, errors=errors)
    missing = set(context.in_process_packs) - {lock.execution_id for lock in recorded}
    if missing:
        message = f"in-process packs have no dependency lock: {', '.join(sorted(missing))}"
        if errors is None:
            raise ProvisionError(message)
        errors.append(message)
    if not recorded:
        return ()
    facts = facts if facts is not None else GenerationPackages.inspect(context.generation_python)
    if engine_only:
        versions: dict[str, str] = {}
        for line in read_text(context.constraints).replace("\\\n", "").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            requirement = Requirement(re.sub(r"\s+--hash=sha256:[0-9a-f]{64}", "", line))
            if requirement.marker and not requirement.marker.evaluate(dict(facts.markers)):
                continue
            pins = list(requirement.specifier)
            if requirement.url or len(pins) != 1 or pins[0].operator != "==":
                raise ProvisionError("engine constraints require exact version pins")
            versions[canonicalize_name(requirement.name)] = pins[0].version
        facts = replace(facts, versions=versions)
    plans: list[PackPlan] = []
    for lock in sorted(
        recorded, key=lambda lock: lock.execution_id not in context.in_process_packs
    ):
        plan = plan_pack(
            lock,
            facts,
            variant=context.variant,
            own_environment_size=context.own_environment_size,
            wheel_store=context.wheel_store,
            offline=context.offline,
        )
        plans.append(plan)
        if lock.execution_id in context.in_process_packs and not plan.conflicts:
            facts = replace(
                facts,
                versions={
                    **{package.name: package.version for package in lock.packages},
                    **facts.versions,
                },
            )
    return tuple(plans)


def rebuild_generation(context: GenerationContext, plans: Sequence[PackPlan]) -> tuple[str, ...]:
    """Build every target pack before its owner starts or activates the generation."""
    context.validate()
    _require_fresh_generation(context.generation)
    for plan in plans:
        plan.require_layering()
    packs = context.generation / "packs"
    if packs.is_dir() and any(packs.iterdir()):
        raise ProvisionError("target already has pack venvs; rebuild into a fresh snapshot")
    created: list[Path] = []
    try:
        for plan in plans:
            provision_pack(
                plan,
                generation_python=context.generation_python,
                packs=packs,
                wheel_store=context.wheel_store,
                uv_cache=context.uv_cache,
                variant=context.variant,
                uv=context.uv,
                in_process=plan.lock.execution_id in context.in_process_packs,
                offline=context.offline,
            )
            created.append(packs / plan.lock.execution_id)
    except BaseException:
        for directory in created:
            shutil.rmtree(directory)
        raise
    return tuple(
        f"rebuilt pack {plan.lock.execution_id} from its dependency lock" for plan in plans
    )


def doctor_generation(
    context: GenerationContext, *, plans: Sequence[PackPlan] | None = None
) -> tuple[str, ...]:
    """Read-only inspection; repair is an explicitly confirmed generation rebuild."""
    if plans is None:
        plans = preflight_generation(context, source_generation=context.generation)
    facts = GenerationPackages.inspect(context.generation_python)
    changes: list[str] = []
    for plan in plans:
        changes.extend(f"{plan.lock.execution_id}: {message}" for message in plan.conflicts)
        if plan.lock.execution_id in context.in_process_packs:
            changes.extend(
                f"{plan.lock.execution_id}: {package.name}: expected {package.version}, "
                f"found {facts.versions.get(package.name, 'absent')}; rebuild from pack-lock.json"
                for package in plan.lock.packages
                if facts.versions.get(package.name) != package.version
            )
            continue
        changes.extend(
            pack_drift(
                venv_python(context.generation / "packs" / plan.lock.execution_id),
                plan.lock,
                facts,
            )
        )
    shared = context.generation / "inference/shared-inference/pack-lock.json"
    if shared.is_file():
        lock = PackLock.read(shared)
        overrides = tuple(
            package.name
            for package in lock.packages
            if package.name in facts.versions and package.version != facts.versions[package.name]
        )
        changes.extend(pack_drift(venv_python(shared.parent), lock, facts, overrides=overrides))
    return tuple(changes)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=("preflight", "collect", "acquire", "rebuild", "doctor", "terminal", "references"),
    )
    parser.add_argument("--generation", type=Path, required=True, metavar="SNAPSHOT")
    parser.add_argument("--generation-python", type=Path, required=True, metavar="SNAPSHOT_PYTHON")
    parser.add_argument("--constraints", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--worker-protocol", type=int, required=True)
    parser.add_argument("--wheel-store", type=Path, required=True)
    parser.add_argument("--uv-cache", type=Path, required=True)
    parser.add_argument("--own-environment-size", type=int, required=True)
    parser.add_argument("--uv", default="uv")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--source-generation", type=Path, metavar="SOURCE_SNAPSHOT")
    parser.add_argument("--compatibility", type=json.loads)
    parser.add_argument("--lock", type=Path, action="append", default=[])
    parser.add_argument("--in-process-pack", action="append", default=[])
    parser.add_argument("--pack")
    parser.add_argument("--part")
    args = parser.parse_args(argv)
    context = GenerationContext(
        args.generation,
        args.generation_python,
        args.constraints,
        args.variant,
        args.worker_protocol,
        args.wheel_store,
        args.uv_cache,
        args.own_environment_size,
        args.uv,
        tuple(args.in_process_pack),
        args.offline,
    )
    plans: tuple[PackPlan, ...] = ()
    changes: tuple[str, ...] = ()
    wheel_hashes: set[str] = set()
    code = 0
    try:
        context.validate()
        if args.operation == "references":
            packs = context.generation / "packs"
            if packs.is_symlink() or (packs.exists() and not packs.is_dir()):
                raise ProvisionError("dependency references require an unlinked packs directory")
            if packs.exists() and any(
                entry.is_symlink() or not entry.is_dir() or (entry / "pack-lock.json").is_symlink()
                for entry in packs.iterdir()
            ):
                raise ProvisionError("dependency references require readable pack directories")
            recorded = _generation_locks(context.generation, ())
            shared = context.generation / "inference/shared-inference/pack-lock.json"
            if shared.exists():
                if any(path.is_symlink() for path in (shared, shared.parent, shared.parent.parent)):
                    raise ProvisionError("dependency references refuse linked inference locks")
                recorded = (*recorded, PackLock.read(shared))
            if set(context.in_process_packs) - {lock.execution_id for lock in recorded}:
                raise ProvisionError("in-process packs have no recorded dependency lock")
            wheel_hashes = {
                wheel.sha256
                for lock in recorded
                for package in lock.packages
                for wheel in package.wheels
            }
        elif args.operation == "doctor":
            plans = preflight_generation(context, source_generation=context.generation)
            changes = doctor_generation(context, plans=plans)
            code = int(bool(changes))
        elif args.operation == "terminal":
            selected = None
            if args.part and not args.pack:
                raise ProvisionError("--part requires --pack")
            if args.pack:
                available = _generation_locks(context.generation, ())
                selected = next(
                    (
                        lock
                        for lock in available
                        if lock.pack == args.pack and lock.part == args.part
                    ),
                    None,
                )
                if selected is None:
                    raise ProvisionError(
                        f"pack {args.pack}: no installed dependency lock for selected part"
                    )
            if selected is not None and selected.execution_id not in context.in_process_packs:
                python = venv_python(context.generation / "packs" / selected.execution_id)
                if not python.is_file():
                    raise ProvisionError(
                        f"pack {selected.execution_id}: venv missing; rebuild from lock"
                    )
            else:
                python = scratch_venv(
                    generation_python=context.generation_python,
                    directory=context.generation.parent.parent
                    / "scratch"
                    / context.generation.name,
                    uv_cache=context.uv_cache,
                    uv=context.uv,
                )
            changes = (str(python),)
        else:
            errors: list[str] = []
            facts = None
            if args.compatibility is not None:
                if args.operation != "collect":
                    raise ProvisionError("recorded compatibility is only valid for collection")
                compatibility = args.compatibility
                facts = GenerationPackages(
                    {},
                    compatibility["markers"]["python_full_version"],
                    frozenset(tag for text in compatibility["tags"] for tag in parse_tag(text)),
                    compatibility["markers"],
                )
            plans = preflight_generation(
                context,
                source_generation=args.source_generation,
                locks=args.lock,
                engine_only=args.operation == "collect",
                errors=errors if args.operation == "collect" else None,
                facts=facts,
            )
            code = int(any(plan.conflicts for plan in plans))
            if args.operation == "collect":
                for plan in plans:
                    for wheel in plan.wheels:
                        try:
                            fetch_wheel(wheel, context.wheel_store, offline=context.offline)
                        except (ProvisionError, OSError, ValueError) as exc:
                            errors.append(f"pack {plan.lock.execution_id}: {wheel.filename}: {exc}")
                if errors:
                    raise ProvisionError("\n".join(errors))
            if not code and args.operation == "acquire":
                _require_fresh_generation(context.generation)
                errors: list[str] = []
                for plan in plans:
                    try:
                        fetch_pack_wheels(plan, context.wheel_store, offline=context.offline)
                    except (ProvisionError, OSError, ValueError) as exc:
                        errors.append(str(exc))
                if errors:
                    raise ProvisionError("\n".join(errors))
            if not code and args.operation == "rebuild":
                changes = rebuild_generation(context, plans)
    except (ProvisionError, OSError, ValueError) as exc:
        changes = (str(exc),)
        print(str(exc), file=sys.stderr)
        code = 1
    print(
        json.dumps(
            {
                "packs": [
                    {
                        "pack": plan.lock.pack,
                        **({"part": plan.lock.part} if plan.lock.part is not None else {}),
                        "conflicts": list(plan.conflicts),
                        "downloadBytes": sum(
                            wheel.size
                            for wheel in plan.wheels
                            if not any(
                                verify_wheel(path, wheel)
                                for path in (
                                    context.wheel_store / wheel.sha256 / wheel.filename,
                                    context.wheel_store / wheel.filename,
                                )
                            )
                        ),
                        "ownEnvironmentBytes": plan.own_environment_size,
                    }
                    for plan in plans
                ],
                "changes": list(changes),
                **({"wheelHashes": sorted(wheel_hashes)} if args.operation == "references" else {}),
            }
        )
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
