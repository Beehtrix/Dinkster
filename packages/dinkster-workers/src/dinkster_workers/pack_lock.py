"""Hashed per-variant dependency locks and snapshot-layering plans."""

from __future__ import annotations

import argparse
import email
import hashlib
import json
import os
import re
import subprocess
import tempfile
import tomllib
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urlparse

from dinkster_store.primitives import read_bytes, read_text
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import Tag
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from .manifest import load_manifest
from .provision import ProvisionError
from .wheel_download import download_wheel, fetch_wheel

OPENCV_ALIASES = {
    "opencv-python": "opencv-contrib-python-headless",
    "opencv-python-headless": "opencv-contrib-python-headless",
    "opencv-contrib-python": "opencv-contrib-python-headless",
    "opencv-contrib-python-headless": "opencv-contrib-python-headless",
}


def normalize_requirement(text: str) -> str:
    requirement = Requirement(text)
    name = canonicalize_name(requirement.name)
    if name in OPENCV_ALIASES:
        requirement.name = OPENCV_ALIASES[name]
        requirement.extras.discard("ffmpeg")
    return str(requirement)


@dataclass(frozen=True)
class LockedWheel:
    filename: str
    size: int
    sha256: str
    url: str
    registry: str | None = None

    def __post_init__(self) -> None:
        if Path(self.filename).name != self.filename or "\\" in self.filename:
            raise ProvisionError("wheel filename must be a basename")
        parse_wheel_filename(self.filename)
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256) or self.size < 0:
            raise ProvisionError(f"invalid wheel hash or size: {self.filename}")
        if urlparse(self.url).scheme not in {"https", "http", "file"}:
            raise ProvisionError(f"unsupported wheel URL: {self.filename}")
        if self.registry is not None:
            registry = cast(object, self.registry)
            issuer = urlparse(registry) if isinstance(registry, str) else None
            if (
                issuer is None
                or issuer.scheme not in {"https", "http"}
                or not issuer.hostname
                or issuer.username
                or issuer.password
                or issuer.query
                or issuer.fragment
            ):
                raise ProvisionError(f"invalid wheel issuing registry: {self.filename}")


@dataclass(frozen=True)
class LockedDistribution:
    name: str
    version: str
    wheels: tuple[LockedWheel, ...]

    def __post_init__(self) -> None:
        if canonicalize_name(self.name) != self.name or self.name in OPENCV_ALIASES.keys() - {
            "opencv-contrib-python-headless"
        }:
            raise ProvisionError(f"noncanonical lock package: {self.name}")
        version = Version(self.version)
        wheels: dict[tuple[str, str, int], LockedWheel] = {}
        for wheel in self.wheels:
            wheel_name, wheel_version, _, _ = parse_wheel_filename(wheel.filename)
            if wheel_name != self.name or wheel_version != version:
                raise ProvisionError(f"wheel identity disagrees with {self.name}=={self.version}")
            wheels.setdefault((wheel.filename, wheel.sha256, wheel.size), wheel)
        # Location aliases must not change the selected wheel's provenance.
        object.__setattr__(self, "wheels", tuple(wheels.values()))


@lru_cache(maxsize=512)
def _wheel_requirements(wheel: LockedWheel, source: Path | None = None) -> tuple[str, ...]:
    """Read dependency metadata from verified bytes, once per publication artifact."""
    with tempfile.TemporaryDirectory(prefix="dinkster-wheel-metadata-") as directory:
        path = source if source is not None else Path(directory) / wheel.filename
        if source is None:
            download_wheel(wheel.url, path, max_size=wheel.size)
        with path.open("rb") as stream:
            if (
                path.stat().st_size != wheel.size
                or hashlib.file_digest(stream, "sha256").hexdigest() != wheel.sha256
            ):
                raise ProvisionError(f"resolved wheel hash mismatch: {wheel.url}")
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive:
                names = [
                    name
                    for name in archive.namelist()
                    if name.endswith(".dist-info/METADATA") and len(name.split("/")) == 2
                ]
                if len(names) != 1:
                    raise ProvisionError(
                        f"wheel requires one distribution metadata: {wheel.filename}"
                    )
                metadata = email.message_from_bytes(archive.read(names[0]))
        return tuple(metadata.get_all("Requires-Dist", []))


@dataclass(frozen=True)
class PackLock:
    pack: str
    variant: str
    requires_python: str
    requirements: tuple[str, ...]
    indexes: tuple[str, ...]
    packages: tuple[LockedDistribution, ...]
    engine: str | None = None
    part: str | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", self.pack):
            raise ProvisionError("invalid pack identity")
        if self.part is not None and (
            re.fullmatch(r"[a-z0-9][a-z0-9-]*", self.part) is None or self.part == "main"
        ):
            raise ProvisionError("invalid pack execution part")
        SpecifierSet(self.requires_python)
        if self.engine is not None:
            if not self.engine:
                raise ProvisionError("engine API requires a nonempty compatibility range")
            SpecifierSet(self.engine)
            if any(package.name == "dinkster-api" for package in self.packages):
                raise ProvisionError("engine API must not also be an exact lock package")
        names = [package.name for package in self.packages]
        if len(names) != len(set(names)):
            raise ProvisionError("duplicate package in dependency lock")
        for requirement in self.requirements:
            parsed = Requirement(requirement)
            if self.engine is not None and canonicalize_name(parsed.name) == "dinkster-api":
                if parsed.url or parsed.extras or parsed.marker:
                    raise ProvisionError(
                        "engine API requirements must be unconditional version ranges"
                    )

    def write(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="ascii")

    @property
    def execution_id(self) -> str:
        """Internal environment key, distinct from the published pack identity."""
        return self.pack if self.part is None else f"{self.pack}~{self.part}"

    def to_json(self) -> str:
        data = asdict(self)
        for package in data["packages"]:
            for wheel in package["wheels"]:
                if wheel["registry"] is None:
                    wheel.pop("registry")
        data["format"] = (
            "dinkster.pack-lock/3"
            if self.part is not None
            else "dinkster.pack-lock/2"
            if self.engine is not None
            else "dinkster.pack-lock/1"
        )
        if self.part is None:
            data.pop("part")
        if self.engine is None:
            data.pop("engine")
        data["requiresPython"] = data.pop("requires_python")
        return json.dumps(data, indent=2, sort_keys=True) + "\n"

    @classmethod
    def read(cls, path: Path) -> PackLock:
        try:
            return cls.from_json(read_text(path, encoding="utf-8"))
        except (ProvisionError, UnicodeError) as exc:
            raise ProvisionError(f"{path}: {exc}") from exc

    @classmethod
    def from_json(cls, payload: str | bytes) -> PackLock:
        try:
            raw = json.loads(payload)
            if not isinstance(raw, dict):
                raise ValueError("dependency lock must be an object")
            data = cast("dict[str, Any]", raw)
            format = data.pop("format")
            if format not in {
                "dinkster.pack-lock/1",
                "dinkster.pack-lock/2",
                "dinkster.pack-lock/3",
            }:
                raise ValueError("unsupported dependency lock format")
            engine = (
                data["engine"]
                if format == "dinkster.pack-lock/2"
                else data.get("engine")
                if format == "dinkster.pack-lock/3"
                else None
            )
            if (format == "dinkster.pack-lock/2" or engine is not None) and not isinstance(
                engine, str
            ):
                raise ValueError("engine compatibility range must be a string")
            part = data["part"] if format == "dinkster.pack-lock/3" else None
            if format == "dinkster.pack-lock/3" and not isinstance(part, str):
                raise ValueError("execution part must be a string")
            return cls(
                pack=data["pack"],
                variant=data["variant"],
                requires_python=data["requiresPython"],
                requirements=tuple(data["requirements"]),
                indexes=tuple(data["indexes"]),
                packages=tuple(
                    LockedDistribution(
                        item["name"],
                        item["version"],
                        tuple(LockedWheel(**wheel) for wheel in item["wheels"]),
                    )
                    for item in data["packages"]
                ),
                engine=engine,
                part=part,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProvisionError(f"invalid dependency lock: {exc}") from exc


@dataclass(frozen=True)
class GenerationPackages:
    """Facts read from the interpreter that will parent a pack venv."""

    versions: Mapping[str, str]
    python_version: str
    tags: frozenset[Tag]
    markers: Mapping[str, str]
    requirements: Mapping[str, tuple[str, ...]] = field(default_factory=dict[str, tuple[str, ...]])

    @classmethod
    def inspect(cls, python: Path) -> GenerationPackages:
        script = """
import importlib.metadata as m, json, platform
from packaging.tags import sys_tags
from packaging.markers import default_environment
from packaging.utils import canonicalize_name
distributions = {}
for distribution in m.distributions():
    name = distribution.metadata["Name"]
    if name:
        distributions.setdefault(canonicalize_name(name), distribution)
print(json.dumps({"versions": {name: d.version for name, d in distributions.items()},
                  "requirements": {name: d.requires or [] for name, d in distributions.items()},
                  "python": platform.python_version(),
                  "tags": [str(t) for t in sys_tags()], "markers": default_environment()}))
"""
        try:
            result = subprocess.run(
                [str(python), "-I", "-B", "-c", script], capture_output=True, text=True
            )
        except OSError as exc:
            raise ProvisionError(f"cannot inspect snapshot interpreter {python}: {exc}") from exc
        if result.returncode:
            raise ProvisionError(f"cannot inspect snapshot interpreter: {result.stderr.strip()}")
        data = json.loads(result.stdout)
        return cls(
            {canonicalize_name(k): v for k, v in data["versions"].items()},
            data["python"],
            frozenset(Tag(*tag.split("-")) for tag in data["tags"]),
            data["markers"],
            {canonicalize_name(k): tuple(v) for k, v in data["requirements"].items()},
        )


@dataclass(frozen=True)
class PackPlan:
    lock: PackLock
    wheels: tuple[LockedWheel, ...]
    conflicts: tuple[str, ...]
    own_environment_size: int
    overrides: tuple[str, ...] = ()

    @property
    def download_size(self) -> int:
        return sum(wheel.size for wheel in self.wheels)

    def require_layering(self) -> None:
        if self.conflicts:
            raise ProvisionError(
                f"pack {self.lock.execution_id}: {'; '.join(self.conflicts)}. "
                f"Use an own environment ({self.own_environment_size} bytes)."
            )


def plan_pack(
    lock: PackLock,
    generation: GenerationPackages,
    *,
    variant: str,
    own_environment_size: int,
    wheel_store: Path | None = None,
    offline: bool = False,
    overrides: tuple[str, ...] = (),
    verify_dependencies: bool = False,
) -> PackPlan:
    """Check requirements, optionally shadowing selected parent packages in a child."""
    generation = replace(
        generation,
        versions={
            name: version for name, version in generation.versions.items() if name not in overrides
        },
    )
    conflicts: list[str] = []
    wheels: list[LockedWheel] = []
    if lock.variant != variant:
        conflicts.append(f"variant {lock.variant} does not match {variant}")
    if not SpecifierSet(lock.requires_python).contains(generation.python_version):
        conflicts.append(
            f"Python {generation.python_version} does not satisfy {lock.requires_python}"
        )
    versions = {package.name: package.version for package in lock.packages}
    shared_changes = {
        name
        for name, version in versions.items()
        if name in generation.versions and Version(generation.versions[name]) != Version(version)
    }
    versions.update(
        {name: version for name, version in generation.versions.items() if name in versions}
    )
    if lock.engine is not None:
        api_version = generation.versions.get("dinkster-api")
        if api_version is None or not SpecifierSet(lock.engine).contains(
            api_version, prereleases=True
        ):
            conflicts.append(
                f"dinkster-api: snapshot has {api_version or 'absent'}, engine needs {lock.engine}"
            )
        if api_version is not None:
            versions["dinkster-api"] = api_version
    for package in lock.packages:
        if package.name in generation.versions:
            continue
        compatible = [
            wheel
            for wheel in package.wheels
            if parse_wheel_filename(wheel.filename)[3] & generation.tags
        ]
        if not compatible:
            conflicts.append(
                f"{package.name}=={package.version}: no compatible wheel for {variant}"
            )
        else:
            wheels.append(compatible[0])
    selected = {
        canonicalize_name(parse_wheel_filename(wheel.filename)[0]): wheel for wheel in wheels
    }
    check_dependencies = bool(shared_changes or overrides) or verify_dependencies
    pending: list[tuple[str, str]] = [(name, "") for name in selected] if check_dependencies else []
    pending.extend((text, "") for text in lock.requirements)
    visited: set[tuple[str, str]] = set()
    while pending:
        text, extra = pending.pop()
        if (text, extra) in visited:
            continue
        visited.add((text, extra))
        try:
            requirement = Requirement(normalize_requirement(text))
        except ValueError as exc:
            conflicts.append(f"invalid dependency requirement {text}: {exc}")
            continue
        if requirement.marker and not requirement.marker.evaluate(
            {**generation.markers, "extra": extra}
        ):
            continue
        name = canonicalize_name(requirement.name)
        version = versions.get(name, generation.versions.get(name))
        if (
            version is None
            or not requirement.specifier.contains(version, prereleases=True)
            or requirement.url is not None
            and name in generation.versions
        ):
            conflicts.append(
                f"{text}: {name}=={version or 'absent'} does not satisfy the requirement"
            )
        if not check_dependencies or conflicts:
            continue
        if name in selected:
            try:
                wheel = selected[name]
                if offline and wheel_store is None:
                    raise ProvisionError("offline dependency metadata requires a wheel store")
                source = (
                    fetch_wheel(wheel, wheel_store, offline=offline)
                    if wheel_store is not None
                    else None
                )
                dependencies = _wheel_requirements(wheel, source)
            except (ProvisionError, OSError, ValueError, zipfile.BadZipFile) as exc:
                conflicts.append(f"{name}: cannot verify dependency requirements: {exc}")
                continue
        elif verify_dependencies or overrides:
            # Child overrides must also satisfy the inherited runtime's closure.
            dependencies = generation.requirements.get(name, ())
        else:
            continue
        pending.extend(
            (dependency, context)
            for dependency in dependencies
            for context in ("", *sorted(requirement.extras))
        )
    return PackPlan(lock, tuple(wheels), tuple(conflicts), own_environment_size, overrides)


def plan_inference(
    locks: Sequence[PackLock],
    *,
    python: Path,
    variant: str,
    indexes: Sequence[str] = (),
    find_links: Sequence[Path] = (),
    wheel_store: Path | None = None,
    uv: str = "uv",
    offline: bool = False,
) -> PackPlan:
    """Plan a shared closure from requirements, not incompatible publication pins."""
    if not locks or len({lock.execution_id for lock in locks}) != len(locks):
        raise ProvisionError(
            "shared inference requires distinct, nonempty pack execution selections"
        )
    if any(lock.variant != variant for lock in locks):
        raise ProvisionError("shared inference dependency locks must match the snapshot variant")
    generation = GenerationPackages.inspect(python)
    protected = ("torch", "dinkster-inference", "comfy-aimdo")
    missing = set(protected) - generation.versions.keys()
    if missing:
        raise ProvisionError(
            "shared inference baseline is missing protected dependencies: "
            + ", ".join(sorted(missing))
        )
    api = generation.versions.get("dinkster-api")
    requirements = tuple(
        dict.fromkeys(
            (
                *(f"{name}=={generation.versions[name]}" for name in protected),
                *((f"dinkster-api=={api}",) if api is not None else ()),
                *(text for lock in locks for text in lock.requirements),
                *(f"dinkster-api{lock.engine}" for lock in locks if lock.engine is not None),
            )
        )
    )
    requires_python = ",".join(dict.fromkeys(lock.requires_python for lock in locks))
    if not SpecifierSet(requires_python).contains(generation.python_version):
        raise ProvisionError(
            f"shared inference Python {generation.python_version} "
            f"does not satisfy {requires_python}"
        )
    packages: dict[str, LockedDistribution] = {}
    compatible = True
    for member in locks:
        for package in member.packages:
            if package.name == "dinkster-api" and api is not None:
                continue
            if package.name in protected:
                package = LockedDistribution(package.name, generation.versions[package.name], ())
            previous = packages.get(package.name)
            if previous is not None and previous != package:
                compatible = False
            packages[package.name] = package
    if compatible:
        retained = PackLock(
            "shared-inference",
            variant,
            requires_python,
            requirements,
            tuple(dict.fromkeys(url for member in locks for url in member.indexes)),
            tuple(sorted(packages.values(), key=lambda package: package.name)),
            f"=={api}" if api is not None else None,
        )
        plan = plan_pack(
            retained,
            generation,
            variant=variant,
            own_environment_size=0,
            wheel_store=wheel_store,
            offline=offline,
            verify_dependencies=True,
            overrides=tuple(
                package.name
                for package in retained.packages
                if package.name not in {*protected, "dinkster-api"}
                and package.name in generation.versions
                and Version(package.version) != Version(generation.versions[package.name])
            ),
        )
        if not plan.conflicts:
            return plan
    constraints = [f"{name}=={generation.versions[name]}" for name in protected]
    if api is not None:
        constraints.append(f"dinkster-api=={api}")
    with tempfile.TemporaryDirectory(prefix="dinkster-inference-lock-") as directory:
        constraint_path = Path(directory) / "constraints.txt"
        constraint_path.write_text("\n".join(constraints) + "\n", encoding="ascii")
        lock = resolve_pack_lock(
            pack="shared-inference",
            variant=variant,
            requirements=requirements,
            python=python,
            constraints=constraint_path,
            indexes=tuple(
                dict.fromkeys((*indexes, *(url for lock in locks for url in lock.indexes)))
            ),
            find_links=find_links,
            requires_python=requires_python,
            engine=f"=={api}" if api is not None else None,
            uv=uv,
            offline=offline,
        )
    for package in lock.packages:
        if package.name in protected and Version(package.version) != Version(
            generation.versions[package.name]
        ):
            raise ProvisionError(
                f"shared inference cannot change {package.name} "
                f"from {generation.versions[package.name]} to {package.version}"
            )
    return plan_pack(
        lock,
        generation,
        variant=variant,
        own_environment_size=0,
        overrides=tuple(
            package.name
            for package in lock.packages
            if package.name in generation.versions
            and Version(package.version) != Version(generation.versions[package.name])
        ),
    )


def resolve_pack_lock(
    *,
    pack: str,
    variant: str,
    requirements: Sequence[str],
    python: Path,
    constraints: Path,
    indexes: Sequence[str] = (),
    find_links: Sequence[Path] = (),
    requires_python: str = ">=3.12",
    engine: str | None = None,
    part: str | None = None,
    uv: str = "uv",
    offline: bool = False,
) -> PackLock:
    """Resolve explicit requirements to hashed wheels before dependency provisioning."""
    normalized = tuple(normalize_requirement(text) for text in requirements)
    with tempfile.TemporaryDirectory(prefix="dinkster-pack-lock-") as directory:
        root = Path(directory)
        source = root / "requirements.in"
        output = root / "pylock.toml"
        sources = "".join(f"--find-links {path.resolve().as_uri()}\n" for path in find_links)
        source.write_text(sources + "\n".join(normalized) + "\n", encoding="ascii")
        resolved_indexes = tuple(indexes) or (() if find_links else ("https://pypi.org/simple",))
        command = [
            uv,
            "pip",
            "compile",
            "--no-config",
            str(source),
            "--python",
            str(python),
            "--constraints",
            str(constraints),
            "--only-binary",
            ":all:",
            "--format",
            "pylock.toml",
            "--output-file",
            str(output),
            "--no-header",
        ]
        if offline:
            command.append("--offline")
        if resolved_indexes:
            command.extend(["--default-index", resolved_indexes[0]])
            for index in resolved_indexes[1:]:
                command.extend(["--index", index])
        else:
            command.append("--no-index")
        environment = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                "UV_INDEX",
                "UV_INDEX_URL",
                "UV_EXTRA_INDEX_URL",
                "UV_DEFAULT_INDEX",
                "UV_FIND_LINKS",
                "UV_TORCH_BACKEND",
                "UV_CONSTRAINT",
                "UV_OVERRIDE",
                "UV_CONFIG_FILE",
            }
        }
        result = subprocess.run(command, capture_output=True, text=True, env=environment)
        if result.returncode:
            raise ProvisionError(f"pack {pack} dependency conflict: {result.stderr.strip()}")
        index_origin = (
            resolved_indexes[0]
            if len(resolved_indexes) == 1
            and not any(
                line.lstrip().startswith("-") and not line.lstrip().startswith("--hash=")
                for line in read_text(constraints, encoding="utf-8").splitlines()
            )
            else None
        )
        data = tomllib.loads(read_text(output, encoding="utf-8"))
        packages: list[LockedDistribution] = []
        for item in cast("list[dict[str, Any]]", data.get("packages", [])):
            candidates: list[LockedWheel] = []
            archives: list[dict[str, Any]] = []
            if "archive" in item:
                archive = cast("dict[str, Any]", item["archive"])
                location = cast("str", archive.get("url", archive.get("path", "")))
                if ("path" in archive and Path(archive["path"]).suffix == ".whl") or (
                    urlparse(location).path.endswith(".whl")
                ):
                    archives.append(archive)
            for wheel in [*item.get("wheels", []), *archives]:
                url = wheel.get("url")
                if url is None:
                    path = Path(wheel["path"])
                    if not path.is_absolute():
                        path = output.parent / path
                    url = path.resolve().as_uri()
                if offline and urlparse(url).scheme != "file":
                    raise ProvisionError(
                        f"pack {pack}: offline resolution requires a local wheel: {url}"
                    )
                size = wheel.get("size")
                digest = wheel.get("hashes", {}).get("sha256")
                if size is None or digest is None or wheel in archives:
                    # uv omits integrity metadata for local find-links artifacts.
                    downloaded = root / "resolved-wheel"
                    try:
                        download_wheel(url, downloaded, max_size=size)
                    except ProvisionError as exc:
                        raise ProvisionError(f"pack {pack}: {exc}") from exc
                    content = read_bytes(downloaded)
                    measured = hashlib.sha256(content).hexdigest()
                    if digest is not None and digest != measured:
                        raise ProvisionError(f"resolved wheel hash mismatch: {url}")
                    if size is not None and size != len(content):
                        raise ProvisionError(f"resolved wheel size mismatch: {url}")
                    size, digest = len(content), measured
                candidates.append(
                    LockedWheel(
                        unquote(urlparse(url).path.rsplit("/", 1)[-1]),
                        size,
                        digest,
                        url,
                        # uv's pylock omits the index; only one configured index is unambiguous.
                        index_origin
                        if wheel not in archives and urlparse(url).scheme in {"https", "http"}
                        else None,
                    )
                )
            if not candidates:
                raise ProvisionError(
                    f"pack {pack}: {item['name']}=={item['version']}: "
                    "source-only closure has no wheel candidates"
                )
            packages.append(
                LockedDistribution(
                    canonicalize_name(item["name"]),
                    item["version"],
                    tuple(candidates),
                )
            )
    if engine is not None and any(package.name == "dinkster-api" for package in packages):
        # Preserve transitive API constraints when replacing the resolved build
        # with the generation's API. Other dependencies stay exactly locked.
        api = next(package for package in packages if package.name == "dinkster-api")
        if not SpecifierSet(engine).contains(api.version, prereleases=True):
            raise ProvisionError(
                f"resolved dinkster-api {api.version} does not satisfy engine {engine}"
            )
        api_requirements: set[str] = set()
        for package in packages:
            if package.name == "dinkster-api":
                continue
            for wheel in package.wheels:
                try:
                    wheel_requirements = _wheel_requirements(wheel)
                except ProvisionError as exc:
                    raise ProvisionError(f"pack {pack}: {exc}") from exc
                for text in wheel_requirements:
                    if canonicalize_name(Requirement(text).name) == "dinkster-api":
                        api_requirements.add(normalize_requirement(text))
        normalized = tuple(dict.fromkeys((*normalized, *sorted(api_requirements))))
        packages = [package for package in packages if package.name != "dinkster-api"]
    else:
        engine = None
    return PackLock(
        pack, variant, requires_python, normalized, tuple(indexes), tuple(packages), engine, part
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve a publisher or local checkout once, not during published installation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack_root", type=Path)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--part")
    parser.add_argument("--generation-python", type=Path, required=True, metavar="SNAPSHOT_PYTHON")
    parser.add_argument("--constraints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", action="append", default=[])
    parser.add_argument("--find-links", type=Path, action="append", default=[])
    parser.add_argument("--requires-python", default=">=3.12")
    parser.add_argument("--accelerator")
    parser.add_argument("--uv", default="uv")
    args = parser.parse_args(argv)
    manifest = load_manifest(args.pack_root / "dinkster-pack.toml", part=args.part)
    lock = resolve_pack_lock(
        pack=manifest.name,
        part=manifest.part,
        variant=args.variant,
        requirements=(
            manifest.requires_for(args.accelerator) if args.accelerator else manifest.requires
        ),
        python=args.generation_python,
        constraints=args.constraints,
        indexes=args.index,
        find_links=args.find_links,
        requires_python=args.requires_python,
        engine=manifest.compatibility.engine if manifest.compatibility else None,
        uv=args.uv,
    )
    lock.write(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
