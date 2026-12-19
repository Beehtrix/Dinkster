"""Build the versioned wheel release contract from locked sources."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import urlopen

from scripts.download_frontend import verify_and_extract

TAG_PATTERN = re.compile(r"v(?P<version>[0-9]+\.[0-9]+\.[0-9]+)")
PUBLISHED_PROJECTS = ("dinkster", "dinkster-api", "dinkster-engine", "dinkster-supervisor")
LINUX_PLATFORMS = [f"manylinux_2_{n}_x86_64" for n in range(28, 4, -1)] + [
    "manylinux2014_x86_64",
    "manylinux2010_x86_64",
    "manylinux1_x86_64",
    "linux_x86_64",
]


def project_metadata(path: Path) -> tuple[str, str]:
    project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
    return project["name"], project["version"]


def git_head(root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def workspace_projects(root: Path) -> dict[str, Path]:
    projects = [root / "pyproject.toml", *sorted((root / "packages").glob("*/pyproject.toml"))]
    result: dict[str, Path] = {}
    for path in projects:
        name, _ = project_metadata(path)
        if name in result:
            raise ValueError(f"duplicate workspace project name: {name}")
        result[name] = path
    return result


def inputs_changed(root: Path, before: str, after: str = "HEAD") -> bool:
    """Supervisor-only changes do not publish another engine."""
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", before, after], cwd=root, text=True
    ).splitlines()
    tools_inputs = {
        ".github/workflows/release-tools.yml",
        "scripts/build_environment_tools.py",
        "scripts/build_native_tools.py",
        "scripts/build_tools_release.py",
        "scripts/publish_tools_release.py",
    }
    if any(
        name != "uv.lock"
        and name not in tools_inputs
        and (
            not name.startswith("packages/dinkster-supervisor/")
            or name.startswith("packages/dinkster-supervisor/shared/")
        )
        for name in changed
    ):
        return True
    if "uv.lock" not in changed:
        return False

    def engine_lock(revision: str) -> dict:
        lock = tomllib.loads(
            subprocess.check_output(["git", "show", f"{revision}:uv.lock"], cwd=root, text=True)
        )
        lock["package"] = [
            package for package in lock["package"] if package["name"] != "dinkster-supervisor"
        ]
        return lock

    return engine_lock(before) != engine_lock(after)


def is_official_library(project: dict) -> bool:
    """Read the independent publication opt-in without loading engine packages."""
    return project.get("tool", {}).get("dinkster", {}).get("official-library") is True


def uses_engine_version(path: Path) -> bool:
    return project_metadata(path)[0] != "dinkster-supervisor" and not is_official_library(
        tomllib.loads(path.read_text(encoding="utf-8"))
    )


def release_version(root: Path, tag: str) -> str:
    match = TAG_PATTERN.fullmatch(tag)
    if match is None:
        raise ValueError("release tag must match vX.Y.Z")
    version = match["version"]
    mismatches = [
        f"{name}={project_metadata(path)[1]}"
        for name, path in workspace_projects(root).items()
        if uses_engine_version(path) and project_metadata(path)[1] != version
    ]
    if mismatches:
        raise ValueError(
            f"release tag {tag} does not match workspace metadata: {', '.join(mismatches)}"
        )
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    api = project.get("tool", {}).get("dinkster", {}).get("library-api")
    if api is not None:
        register = tomllib.loads((root / "docs/library-api.toml").read_text(encoding="utf-8"))
        if str(api) not in register.get("versions", {}):
            raise ValueError(f"Stable library API {api} is not in docs/library-api.toml")
    return version


def development_version(root: Path, project: str | None = None) -> str:
    path = root / "pyproject.toml" if project is None else workspace_projects(root)[project]
    _, version = project_metadata(path)
    major, minor, patch = (int(part) for part in version.split("."))
    # Main only advances by descendants; tags must not reset its version counter.
    count = subprocess.check_output(
        ["git", "-C", str(root), "rev-list", "--count", "HEAD"], text=True
    ).strip()
    return f"{major}.{minor}.{patch + 1}.dev{count}"


@contextmanager
def versioned_sources(
    root: Path, version: str, *, supervisor_version: str | None = None
) -> Iterator[Path]:
    """Build exact workspace dependencies without changing the checkout or lock."""
    from packaging.version import Version

    with tempfile.TemporaryDirectory(prefix="dinkster-wheel-source-") as directory:
        staged = Path(directory)
        archive = subprocess.check_output(
            ["git", "-C", str(root), "archive", "--format=tar", "HEAD"]
        )
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(staged, filter="data")
        projects = workspace_projects(staged)
        commit = git_head(root)
        versions = {
            name: version if uses_engine_version(path) else project_metadata(path)[1]
            for name, path in projects.items()
        }
        if Version(version).is_devrelease:
            versions["dinkster-supervisor"] = supervisor_version or development_version(
                root, "dinkster-supervisor"
            )
        for name, path in projects.items():
            text = path.read_text(encoding="utf-8")
            text += (
                "\n[project.urls]\n"
                f'Source = "https://github.com/Kosinkadink/Dinkster/tree/{commit}"\n'
            )
            text = re.sub(
                r'(?m)^version = "[^"]+"$', f'version = "{versions[name]}"', text, count=1
            )
            project = tomllib.loads(text)["project"]
            dependencies = list(project.get("dependencies", []))
            for optional in project.get("optional-dependencies", {}).values():
                dependencies.extend(optional)
            for dependency in dependencies:
                match = re.fullmatch(r"([A-Za-z0-9_-]+)(\[[^]]+\])?[^;]*(;.*)?", dependency)
                if match is not None and match[1] in projects:
                    pinned = f"{match[1]}{match[2] or ''}=={versions[match[1]]}{match[3] or ''}"
                    text = text.replace(json.dumps(dependency), json.dumps(pinned))
            if path == staged / "pyproject.toml":
                module = staged / "src/dinkster/__init__.py"
                module.write_text(
                    re.sub(
                        r'(?m)^__version__ = "[^"]+"$',
                        f'__version__ = "{version}"',
                        module.read_text(encoding="utf-8"),
                        count=1,
                    ),
                    encoding="utf-8",
                )
            path.write_text(text, encoding="utf-8")
        yield staged


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def wheel_metadata(path: Path) -> tuple[str, str]:
    with zipfile.ZipFile(path) as wheel:
        metadata_paths = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise ValueError(f"wheel has no unique METADATA file: {path.name}")
        fields = {}
        for line in wheel.read(metadata_paths[0]).decode("utf-8").splitlines():
            if ": " in line:
                key, value = line.split(": ", 1)
                fields.setdefault(key, value)
        return fields["Name"].lower(), fields["Version"]


def validate_engine_wheels(wheels: list[Path]) -> None:
    """Engine and graph source have one owner and lockstep companion pins."""
    from email.parser import Parser

    from packaging.requirements import Requirement
    from packaging.version import Version

    for path in wheels:
        name, version = wheel_metadata(path)
        if Version(version).local is not None:
            raise ValueError(f"release wheel requires a public version: {path.name}")
        with zipfile.ZipFile(path) as wheel:
            files = set(wheel.namelist())
            engine_files = {
                entry
                for entry in files
                if entry.startswith(("dinkster_engine/", "dinkster_graph/"))
            }
            if name != "dinkster-engine" and engine_files:
                raise ValueError(
                    f"engine/graph modules must ship only in dinkster-engine: {path.name}"
                )
            if (
                name == "dinkster-engine"
                and not {
                    "dinkster_engine/__init__.py",
                    "dinkster_engine/testing.py",
                    "dinkster_graph/__init__.py",
                }
                <= files
            ):
                raise ValueError(
                    f"engine wheel is missing graph, engine or testing exports: {path.name}"
                )
            companion = {"dinkster": "dinkster-engine", "dinkster-engine": "dinkster-api"}.get(name)
            if companion is not None:
                [metadata] = [entry for entry in files if entry.endswith(".dist-info/METADATA")]
                fields = Parser().parsestr(wheel.read(metadata).decode("utf-8"))
                requirements = [Requirement(value) for value in fields.get_all("Requires-Dist", [])]
                pins = [
                    requirement for requirement in requirements if requirement.name == companion
                ]
                if len(pins) != 1 or str(pins[0].specifier) != f"=={version}" or pins[0].marker:
                    raise ValueError(f"{name} must require {companion}=={version}")


def build_source_archive(root: Path, version: str, output: Path) -> Path:
    archive = output / f"dinkster-source-{version}.zip"
    with tempfile.TemporaryDirectory(prefix="dinkster-source-") as directory:
        original = Path(directory) / "tracked.zip"
        subprocess.run(
            ["git", "-C", str(root), "archive", "--format=zip", f"--output={original}", "HEAD"],
            check=True,
        )
        with (
            zipfile.ZipFile(original) as source,
            zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as target,
        ):
            for name in source.namelist():
                parts = tuple(part.lower() for part in Path(name).parts)
                directories = parts if name.endswith("/") else parts[:-1]
                if "src" not in directories and any(
                    part in {"tests", "tools", "benchmarks"} or "benchmark" in part
                    for part in directories
                ):
                    continue
                target.writestr(name, source.read(name))
    return archive


def write_constraints(
    root: Path,
    output: Path,
    wheels: list[Path],
    uv: str,
) -> Path:
    constraints = output / "constraints.txt"
    with tempfile.TemporaryDirectory(prefix="dinkster-external-") as directory:
        temporary = Path(directory) / "constraints.txt"
        subprocess.run(
            [
                uv,
                "export",
                "--locked",
                "--all-packages",
                "--extra",
                "inference",
                "--no-dev",
                "--group",
                "engine-base",
                "--no-emit-project",
                "--no-emit-workspace",
                "--no-annotate",
                "--no-header",
                "--output-file",
                str(temporary),
            ],
            cwd=root,
            check=True,
        )
        external = temporary.read_text(encoding="utf-8").rstrip()
    local = []
    for wheel in sorted(wheels):
        name, version = wheel_metadata(wheel)
        local.append(f"{name}=={version} --hash=sha256:{sha256(wheel)}")
    constraints.write_text(external + "\n" + "\n".join(local) + "\n", encoding="utf-8")
    return constraints


def base_environment(manifest: dict) -> dict[str, str]:
    platform = manifest["platform"]
    windows = platform["os"] == "windows"
    return {
        "implementation_name": "cpython",
        "implementation_version": manifest["python"],
        "os_name": "nt" if windows else "posix",
        "platform_machine": "AMD64" if windows else platform["arch"],
        "platform_release": "",
        "platform_system": {"windows": "Windows", "linux": "Linux", "macos": "Darwin"}[
            platform["os"]
        ],
        "platform_version": "",
        "python_full_version": manifest["python"],
        "platform_python_implementation": "CPython",
        "python_version": ".".join(manifest["python"].split(".")[:2]),
        "sys_platform": {"windows": "win32", "linux": "linux", "macos": "darwin"}[platform["os"]],
        "extra": "",
    }


def engine_base_interfaces(lock: dict, base: dict) -> dict[str, set[str]]:
    """Find target-applicable non-base -> base edges using producer-owned membership."""
    from packaging.markers import Marker
    from packaging.utils import canonicalize_name

    environment = base_environment(base)
    owned = set(base["replaces"])
    packages: dict[str, list[dict]] = {}
    for package in lock["package"]:
        markers = package.get("resolution-markers", [])
        if not markers or any(Marker(marker).evaluate(environment) for marker in markers):
            packages.setdefault(canonicalize_name(package["name"]), []).append(package)
    interfaces = set()
    for name, entries in packages.items():
        if name in owned:
            continue
        for package in entries:
            groups = {"": package.get("dependencies", [])}
            groups.update(package.get("optional-dependencies", {}))
            for extra, dependencies in groups.items():
                for dependency in dependencies:
                    dependency_name = canonicalize_name(dependency["name"])
                    if dependency_name in owned and (
                        "marker" not in dependency
                        or Marker(dependency["marker"]).evaluate(dict(environment, extra=extra))
                    ):
                        interfaces.add(dependency_name)
    return {name: {entry["version"] for entry in packages.get(name, [])} for name in interfaces}


def select_dependency_wheels(root: Path, uv: str, base_manifests: list[Path]) -> dict:
    """Record exact variant wheels without downloading or republishing third-party bytes."""
    from packaging.requirements import Requirement
    from packaging.tags import compatible_tags, cpython_tags, mac_platforms
    from packaging.utils import canonicalize_name, parse_wheel_filename
    from packaging.version import Version

    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    if not base_manifests:
        raise ValueError("select at least one published base manifest before selecting wheels")
    with tempfile.TemporaryDirectory(prefix="dinkster-wheel-export-") as directory:
        requirements = write_constraints(root, Path(directory), [], uv).read_text()
    variants = {}
    for path in base_manifests:
        manifest = read_base_manifest(path)
        variant = manifest["variant"]
        if variant in variants:
            raise ValueError(f"duplicate base variant: {variant}")
        owned = set(manifest["replaces"])
        selected = {
            wheel["name"]: {
                **{
                    key: wheel[key]
                    for key in ("name", "version", "filename", "size", "sha256", "index", "url")
                },
                **({"source": wheel["source"]} if "source" in wheel else {}),
            }
            for wheel in manifest["wheels"]
        }
        if not selected.keys() <= owned:
            raise ValueError("base wheels must belong to its replacement names")
        python = Version(manifest["python"])
        platform = manifest["platform"]
        if platform == {"os": "windows", "arch": "x86_64"}:
            platforms = ["win_amd64"]
        elif platform == {"os": "linux", "arch": "x86_64"}:
            platforms = LINUX_PLATFORMS
        elif platform == {"os": "macos", "arch": "arm64"}:
            platforms = list(mac_platforms((14, 0), "arm64"))
        else:
            raise ValueError(f"unsupported published base platform: {platform!r}")
        tags = list(cpython_tags((python.major, python.minor), platforms=platforms)) + list(
            compatible_tags(
                (python.major, python.minor),
                interpreter=f"cp{python.major}{python.minor}",
                platforms=platforms,
            )
        )
        priority = {}
        for index, tag in enumerate(tags):
            priority.setdefault(tag, index)
        environment = base_environment(manifest)
        for line in requirements.replace("\\\n", "").splitlines():
            if not line.strip():
                continue
            requirement = Requirement(line.split(" --hash=", 1)[0].strip())
            if requirement.marker is not None and not requirement.marker.evaluate(environment):
                continue
            if requirement.url is None and not re.fullmatch(
                r"==[^*,]+", str(requirement.specifier)
            ):
                raise ValueError(
                    f"external requirement must be an exact registry pin: {requirement.name}"
                )
            if requirement.url is not None:
                raise ValueError(f"unsupported direct wheel requirement: {requirement.name}")
            if canonicalize_name(requirement.name) in owned:
                continue
            hashes = set(re.findall(r"--hash=sha256:([0-9a-f]{64})", line))
            candidates = []
            for package in lock["package"]:
                if canonicalize_name(package["name"]) != canonicalize_name(
                    requirement.name
                ) or not requirement.specifier.contains(package["version"], prereleases=True):
                    continue
                if package.get("source", {}).get("url") != requirement.url:
                    continue
                for wheel in package.get("wheels", []):
                    name = unquote(urlsplit(wheel["url"]).path).rsplit("/", 1)[-1]
                    wheel_name, wheel_version, _, wheel_tags = parse_wheel_filename(name)
                    if wheel_name != canonicalize_name(
                        requirement.name
                    ) or not requirement.specifier.contains(wheel_version, prereleases=True):
                        raise ValueError(f"wheel identity disagrees with locked package: {name}")
                    ranks = [priority[tag] for tag in wheel_tags if tag in priority]
                    if ranks and wheel.get("hash", "").removeprefix("sha256:") in hashes:
                        candidates.append((min(ranks), name, package, wheel))
            if not candidates:
                raise ValueError(
                    f"no locked cp{python.major}{python.minor} wheel for "
                    f"{requirement.name} on {platforms[0]}"
                )
            _, name, package, wheel = min(candidates, key=lambda item: (item[0], item[1]))
            distribution = canonicalize_name(package["name"])
            row = {
                "name": distribution,
                "version": package["version"],
                "filename": name,
                "size": wheel["size"],
                "sha256": wheel["hash"].removeprefix("sha256:"),
                "index": package["source"]["registry"],
                "url": wheel["url"],
            }
            if distribution in selected and selected[distribution] != row:
                raise ValueError(f"conflicting locked artifact: {name}")
            selected[distribution] = row
        variants[variant] = {
            "base": manifest["id"],
            "wheels": sorted(selected.values(), key=lambda row: row["filename"]),
        }
    return variants


def read_base_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != "dinkster.base/1":
        raise ValueError(f"unsupported base manifest format: {path}")
    archive = manifest.get("archive")
    if (
        "parts" in manifest
        or not isinstance(archive, dict)
        or set(archive) != {"format", "parts"}
        or archive["format"] != "tar+zstd"
        or not isinstance(archive["parts"], list)
    ):
        raise ValueError(f"unsupported base archive contract: {path}")
    for number, part in enumerate(archive["parts"], 1):
        if (
            not isinstance(part, dict)
            or set(part) != {"filename", "size", "sha256"}
            or part["filename"] != f"base.tar.zst.{number:03d}"
            or type(part["size"]) is not int
            or not 0 < part["size"] < 2_000_000_000
            or not isinstance(part["sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", part["sha256"]) is None
        ):
            raise ValueError(f"invalid base archive part identity: {path}")
    identity_fields = (
        "format",
        "variant",
        "platform",
        "python",
        "interpreter",
        "wheels",
        "replaces",
        "workerProtocol",
        "nvidia",
    )
    payload = {key: manifest[key] for key in identity_fields}
    for key in ("amd", "intel", "displayName"):
        if key in manifest:
            payload[key] = manifest[key]
    payload["archive"] = {"format": archive["format"]}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    if manifest.get("id") != "sha256:" + hashlib.sha256(canonical).hexdigest():
        raise ValueError(f"base manifest id does not match its payload: {path}")
    return manifest


def build_supervisor_wheel(
    root: Path,
    output: Path,
    tag: str | None = None,
    uv: str = "uv",
    *,
    preview_tag: str | None = None,
) -> Path:
    """Use identical supervisor bytes in engine and independent tools publications."""
    if tag and preview_tag:
        raise ValueError("stable and preview tags are mutually exclusive")
    supervisor_version = tools_preview_version(root, preview_tag) if preview_tag else None
    version = release_version(root, tag) if tag else development_version(root)
    with versioned_sources(root, version, supervisor_version=supervisor_version) as staged:
        subprocess.run(
            [uv, "build", "--package", "dinkster-supervisor", "--wheel", "--out-dir", str(output)],
            cwd=staged,
            check=True,
        )
    [wheel] = output.glob("*.whl")
    (output / "release-provenance.json").write_text(
        json.dumps(
            {
                "version": wheel_metadata(wheel)[1],
                "sourceCommit": git_head(root),
                "sha256": sha256(wheel),
            }
        )
        + "\n",
        encoding="ascii",
    )
    return wheel


def tools_preview_version(root: Path, tag: str) -> str:
    """Keep feature tools distinct from main even when commit counts coincide."""
    version = (
        development_version(root, "dinkster-supervisor") + "+node.declaration." + git_head(root)
    )
    if tag != f"tools-node-declaration-preview-{version}":
        raise ValueError(f"preview tag must be tools-node-declaration-preview-{version}")
    return version


def build(
    root: Path,
    output: Path,
    tag: str | None,
    frontend_artifact: Path,
    *,
    uv: str = "uv",
    base_manifests: list[Path] | None = None,
    payload_artifacts: list[Path] | None = None,
) -> dict[str, object]:
    from tools.verify_pinned_inference import pinned_requirement

    pinned_requirement(root)
    version = release_version(root, tag) if tag else development_version(root)
    sources = json.loads((root / "scripts/release_sources.json").read_text(encoding="utf-8"))
    if output.exists() and any(output.iterdir()):
        raise ValueError("release output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    with versioned_sources(root, version) as staged:
        frontend = verify_and_extract(
            frontend_artifact.read_bytes(), sources, staged / "src/dinkster/frontend_bundle/static"
        )
        if "workflowVersion" in frontend:
            # Managed snapshots install the lock's selected wheels without resolving pip metadata.
            groups = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
                "dependency-groups"
            ]
            requirement = f"dinkster-workflow=={frontend['version']}"
            if requirement not in groups["engine-base"]:
                raise ValueError(
                    f"Pin the managed compiler with uv add --group engine-base {requirement}"
                )
        schema = (root / "packages/dinkster-schema/src/dinkster_schema/wire.py").read_text()
        schema_api = re.search(r"(?m)^SCHEMA_WIRE_VERSION = ([0-9]+)$", schema)
        if schema_api is None:
            raise ValueError("engine schema must declare SCHEMA_WIRE_VERSION")
        api = int(schema_api[1])
        if not frontend["engineApi"]["min"] <= api <= frontend["engineApi"]["max"]:
            raise ValueError(
                f"frontend {sources['version']} does not support engine schema API {api}"
            )
        for name in PUBLISHED_PROJECTS:
            subprocess.run(
                [uv, "build", "--package", name, "--wheel", "--out-dir", str(output)],
                cwd=staged,
                check=True,
            )
    wheels = sorted(output.glob("*.whl"))
    expected = set(PUBLISHED_PROJECTS)
    actual = {wheel_metadata(wheel)[0] for wheel in wheels}
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"wheel set mismatch: missing={missing}, extra={extra}")
    validate_engine_wheels(wheels)
    dependencies = select_dependency_wheels(root, uv, base_manifests) if base_manifests else {}
    constraints = write_constraints(root, output, wheels, uv)
    source = build_source_archive(root, version, output)
    artifacts = sorted([*wheels, constraints, source], key=lambda path: path.name)
    stage_payloads(output, artifacts, payload_artifacts or [])
    boundary = (root / "packages/dinkster-workers/src/dinkster_workers/boundary.py").read_text()
    protocol = re.search(r"(?m)^PROTOCOL_VERSION = ([0-9]+)$", boundary)
    if protocol is None:
        raise ValueError("worker boundary must declare PROTOCOL_VERSION")
    built_at = datetime.now(UTC)
    manifest: dict[str, object] = {
        "format": "dinkster.engine/1",
        "repository": "Kosinkadink/Dinkster",
        "builtAt": built_at.isoformat().replace("+00:00", "Z"),
        "label": f"{built_at.date().isoformat()}-{version}",
        "commit": git_head(root),
        "version": version,
        "workerProtocol": int(protocol[1]),
        "baseWorkerProtocols": tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        .get("tool", {})
        .get("dinkster", {})
        .get("base-worker-protocols", [int(protocol[1])]),
        "libraryApi": tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        .get("tool", {})
        .get("dinkster", {})
        .get("library-api"),
        "libraryCapabilities": tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        .get("tool", {})
        .get("dinkster", {})
        .get("library-capabilities", []),
        "capabilities": tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        .get("tool", {})
        .get("dinkster", {})
        .get("engine-capabilities", []),
        "schemaApi": api,
        "frontend": sources,
        "workspaceWheels": [wheel.name for wheel in wheels],
        "dependencies": dependencies,
        "defaultPacks": tomllib.loads(
            (root / "src/dinkster/default-packs.toml").read_text(encoding="utf-8")
        )["packs"],
    }
    write_manifest(output, manifest, artifacts)
    return manifest


def stage_payloads(output: Path, artifacts: list[Path], candidates: list[Path]) -> None:
    reserved = {path.name.casefold() for path in artifacts} | {
        "release-manifest.json",
        "sha256sums",
    }
    for candidate in candidates:
        name = candidate.name
        if (
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", name) is None
            or name.casefold() in reserved
            or candidate.suffix.casefold() == ".whl"
        ):
            raise ValueError(f"invalid or duplicate release payload name: {name}")
        reserved.add(name.casefold())
    for candidate in candidates:
        target = output / candidate.name
        shutil.copyfile(candidate, target)
        artifacts.append(target)
    artifacts.sort(key=lambda path: path.name)


def write_manifest(output: Path, manifest: dict[str, object], artifacts: list[Path]) -> None:
    manifest["artifacts"] = [
        {"name": path.name, "sha256": sha256(path), "size": path.stat().st_size}
        for path in artifacts
    ]
    manifest_path = output / "release-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    checksummed = [*artifacts, manifest_path]
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in checksummed), encoding="utf-8"
    )


def check_pypi_wheels(wheels: list[Path], *, allow_unpublished: bool = False) -> dict[str, dict]:
    """Reject immutable PyPI collisions before upload; only a missing version is admissible."""
    publications: dict[str, dict] = {}
    for wheel in wheels:
        name, version = wheel_metadata(wheel)
        try:
            with urlopen(
                f"https://pypi.org/pypi/{quote(name, safe='')}/{quote(version, safe='')}/json",
                timeout=120,
            ) as response:
                publication = json.load(response)
        except HTTPError as error:
            if allow_unpublished and error.code == 404:
                continue
            raise
        matches = [file for file in publication["urls"] if file["filename"] == wheel.name]
        if len(matches) != 1:
            raise ValueError(f"PyPI has no unique published wheel: {wheel.name}")
        file = matches[0]
        url = urlsplit(file["url"])
        if (
            file["digests"]["sha256"] != sha256(wheel)
            or file["size"] != wheel.stat().st_size
            or file.get("yanked")
            or url.scheme != "https"
            or url.netloc != "files.pythonhosted.org"
            or unquote(url.path.rsplit("/", 1)[-1]) != wheel.name
            or url.query
            or url.fragment
        ):
            raise ValueError(f"PyPI wheel differs from release input: {wheel.name}")
        publications[wheel.name] = file
    return publications


def bind_pypi_wheels(output: Path) -> dict:
    """Finalize immutable manifest identity only after PyPI serves the exact wheel bytes."""
    check_release(output, 100_000_000)
    manifest_path = output / "release-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    rows = [row for row in manifest["artifacts"] if row["name"] in manifest["workspaceWheels"]]
    for row in rows:
        wheel = output / row["name"]
        if sha256(wheel) != row["sha256"] or wheel.stat().st_size != row["size"]:
            raise ValueError(f"release wheel differs from manifest: {row['name']}")
    publications = check_pypi_wheels([output / row["name"] for row in rows])
    for row in rows:
        row["url"] = publications[row["name"]]["url"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (output / "SHA256SUMS").write_text(
        "".join(
            f"{sha256(output / name)}  {name}\n"
            for name in [*[row["name"] for row in manifest["artifacts"]], manifest_path.name]
        ),
        encoding="utf-8",
    )
    return manifest


def extend_release(output: Path, candidates: list[Path]) -> dict[str, object]:
    """Finalize an existing release only after checking every original asset."""
    manifest_path = output / "release-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "dinkster.engine/1":
        raise ValueError("unsupported engine manifest format")
    artifacts: list[Path] = []
    names = {"release-manifest.json", "sha256sums"}
    for row in manifest["artifacts"]:
        name = row["name"]
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", name) is None or name.casefold() in names:
            raise ValueError(f"invalid or duplicate release artifact: {name}")
        names.add(name.casefold())
        path = output / name
        if path.stat().st_size != row["size"] or sha256(path) != row["sha256"]:
            raise ValueError(f"release artifact size or SHA256 mismatch: {name}")
        artifacts.append(path)
    checksummed = [*artifacts, manifest_path]
    expected = {path.name: sha256(path) for path in checksummed}
    lines = (output / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    if len(lines) != len(expected) or dict(line.split("  ", 1)[::-1] for line in lines) != expected:
        raise ValueError("release SHA256SUMS mismatch")
    if {path.name for path in output.iterdir()} != {*expected, "SHA256SUMS"}:
        raise ValueError("release contains unlisted artifacts")
    stage_payloads(output, artifacts, candidates)
    write_manifest(output, manifest, artifacts)
    return manifest


def check_release(output: Path, maximum_bytes: int) -> int:
    """Check the engine payload allowlist and its complete byte budget."""
    from packaging.utils import parse_wheel_filename

    manifest = json.loads((output / "release-manifest.json").read_text(encoding="utf-8"))
    names = {row["name"] for row in manifest["artifacts"]}
    wheels = {name for name in names if name.endswith(".whl")}
    if (
        wheels != set(manifest["workspaceWheels"])
        or len(wheels) != len(PUBLISHED_PROJECTS)
        or {parse_wheel_filename(name)[0] for name in wheels} != set(PUBLISHED_PROJECTS)
    ):
        raise ValueError("release must contain only the four Dinkster workspace wheels")
    validate_engine_wheels([output / name for name in sorted(wheels)])
    if {path.name for path in output.iterdir()} != names | {"release-manifest.json", "SHA256SUMS"}:
        raise ValueError("release contains unlisted artifacts")
    allowed = wheels | {"constraints.txt"}
    for name in names - allowed:
        if name == f"dinkster-source-{manifest.get('version')}.zip":
            continue
        raise ValueError(f"unexpected release payload: {name}")
    total = sum(path.stat().st_size for path in output.iterdir())
    if total > maximum_bytes:
        raise ValueError(f"release size {total} bytes exceeds budget {maximum_bytes} bytes")
    print(f"Release size: {total} / {maximum_bytes} bytes")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="vX.Y.Z; omit for a commit-identified development build")
    parser.add_argument("--frontend-artifact", type=Path)
    parser.add_argument("--check", action="store_true", help="Check finalized contents and size")
    parser.add_argument("--bind-pypi", action="store_true", help="Verify and bind published wheels")
    parser.add_argument("--supervisor-only", action="store_true")
    parser.add_argument("--tools-preview-tag")
    parser.add_argument("--max-bytes", type=int, default=100_000_000)
    parser.add_argument(
        "--extend", action="store_true", help="Verify and extend an existing release"
    )
    parser.add_argument("--output", type=Path, default=Path("dist"))
    parser.add_argument("--uv", default="uv")
    parser.add_argument("--base-manifest", type=Path, action="append", default=[])
    parser.add_argument("--artifact", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.check:
        check_release(args.output.resolve(), args.max_bytes)
    elif args.supervisor_only:
        build_supervisor_wheel(
            Path(__file__).resolve().parents[1],
            args.output.resolve(),
            args.tag,
            args.uv,
            preview_tag=args.tools_preview_tag,
        )
    elif args.bind_pypi:
        bind_pypi_wheels(args.output.resolve())
    elif args.extend:
        extend_release(args.output.resolve(), args.artifact)
    elif args.frontend_artifact is None:
        parser.error("--frontend-artifact is required when building a release")
    else:
        build(
            Path(__file__).resolve().parent.parent,
            args.output.resolve(),
            args.tag,
            args.frontend_artifact.resolve(),
            uv=args.uv,
            base_manifests=args.base_manifest,
            payload_artifacts=args.artifact,
        )
