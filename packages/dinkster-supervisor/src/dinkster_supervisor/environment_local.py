"""Explicit development-only resolution from a checkout, never a channel fallback."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

from dinkster_store import object_path, readable_label
from dinkster_store.primitives import read_text
from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags, platform_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

from .environment_artifacts import base_label, engine_label
from .environment_constraints import effective_constraints
from .environment_downloads import fetch_artifact
from .environment_state import (
    EnvironmentError,
    content_digest,
    read_document,
    write_document,
)

DEFAULT_VARIANTS = Path(__file__).with_name("local_variants.toml")


def run_local_command(command: list[str], *, cwd: Path, input: str | None = None) -> str:
    environment = os.environ.copy()
    for name in ("UV_PROJECT", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH", "PYTHONHOME"):
        environment.pop(name, None)
    result = subprocess.run(
        command, cwd=cwd, input=input, env=environment, capture_output=True, text=True
    )
    if result.returncode:
        raise EnvironmentError(f"local environment command failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _relocate_framework(prefix: Path, runtime: Path, framework: str, *, cwd: Path) -> None:
    executable = prefix / f"Resources/{framework}.app/Contents/MacOS/{framework}"
    binaries = {executable.resolve(): runtime / "bin/python3"}
    binaries.update(
        (path.resolve(), runtime / path.relative_to(prefix))
        for path in (prefix / "lib").glob("python*/lib-dynload/*.so")
    )
    pending = list(binaries)
    while pending:
        original = pending.pop()
        target = binaries[original]
        shutil.copy2(original, target)
        dependencies = run_local_command(["otool", "-L", str(target)], cwd=cwd)
        for reference in sorted(set(re.findall(r"^\s+(.+?) \(", dependencies, re.MULTILINE))):
            if reference.startswith(("/usr/lib/", "/System/")):
                continue
            dependency = Path(reference.replace("@loader_path", str(original.parent))).resolve()
            if dependency == original:
                continue
            if not dependency.is_file():
                raise EnvironmentError(f"cannot locate framework dependency: {reference}")
            if dependency not in binaries:
                destination = runtime / "lib" / dependency.name
                if destination in binaries.values():
                    raise EnvironmentError(f"conflicting framework dependency: {reference}")
                binaries[dependency] = destination
                pending.append(dependency)
            relative = os.path.relpath(binaries[dependency], target.parent)
            run_local_command(
                [
                    "install_name_tool",
                    "-change",
                    reference,
                    f"@loader_path/{relative}",
                    str(target),
                ],
                cwd=cwd,
            )
        # Relocated signed payloads need signatures for their new load commands.
        run_local_command(["codesign", "--force", "--sign", "-", str(target)], cwd=cwd)


def local_selection(
    source: Path, variant: str, variants: Path, python: Path | None
) -> dict[str, Any]:
    """Validate local inputs without resolving or modifying the prospective project."""
    config = tomllib.loads(read_text(variants, encoding="utf-8"))
    lock = tomllib.loads(read_text(source / "uv.lock", encoding="utf-8"))
    project = tomllib.loads(read_text(source / "pyproject.toml", encoding="utf-8"))
    row = config["variants"].get(variant)
    if row is None and python is not None:
        row = tomllib.loads(read_text(DEFAULT_VARIANTS, encoding="utf-8"))["variants"].get(variant)
    if row is None:
        raise EnvironmentError(
            f"missing variants.toml row: variants.{variant}; "
            "use --from-scratch --python PATH for an explicit host interpreter override"
        )
    host = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}[platform.system()]
    arch = {"AMD64": "x86_64", "aarch64": "arm64"}.get(platform.machine(), platform.machine())
    matches = row["os"] == host and row.get("arch", "x86_64") == arch
    if not matches:
        raise EnvironmentError(f"variant {variant} does not match host {host}/{arch}")
    if python is None and host not in config.get("interpreters", {}):
        raise EnvironmentError(
            f"missing variants.toml interpreter row for {host}/{arch} ({variant}); "
            "use --python PATH with --from-scratch to select a host interpreter explicitly"
        )
    if python is not None and not python.is_file():
        raise EnvironmentError(f"explicit interpreter does not exist: {python}")
    boundary = read_text(source / "packages/dinkster-workers/src/dinkster_workers/boundary.py")
    protocol = re.search(r"(?m)^PROTOCOL_VERSION = ([0-9]+)$", boundary)
    if protocol is None:
        raise EnvironmentError("source worker protocol is missing")
    return {
        "variant": variant,
        "platform": {"os": host, "arch": arch},
        "python": str(python) if python is not None else config["base"]["python"],
        "override": python is not None,
        "interpreter": config.get("interpreters", {}).get(host),
        "release": config["base"].get("release"),
        "index": row["torch-index"],
        "packages": config["base"]["packages"],
        "lock": lock,
        "lockDigest": content_digest(source / "uv.lock"),
        "version": project["project"]["version"],
        "workerProtocol": int(protocol[1]),
        "capabilities": project.get("tool", {}).get("dinkster", {}).get("engine-capabilities", []),
        "libraryApi": project.get("tool", {}).get("dinkster", {}).get("library-api"),
        "libraryCapabilities": project.get("tool", {})
        .get("dinkster", {})
        .get("library-capabilities", []),
    }


def resolve_wheels(
    requirements: Path,
    constraints: Path,
    output: Path,
    *,
    python: Path,
    index: str,
    source: Path,
    overrides: Path | None = None,
    package_index: str | None = None,
    find_links: tuple[Path, ...] = (),
) -> dict[str, Any]:
    run_local_command(
        [
            "uv",
            "pip",
            "compile",
            str(requirements),
            "--constraints",
            str(constraints),
            *(["--overrides", str(overrides)] if overrides is not None else []),
            "--python",
            str(python),
            "--only-binary",
            ":all:",
            "--format",
            "pylock.toml",
            "--generate-hashes",
            "--output-file",
            str(output),
            "--index",
            index,
            *(["--default-index", package_index] if package_index is not None else []),
            *[argument for path in find_links for argument in ("--find-links", str(path))],
            "--index-strategy",
            "unsafe-best-match",
            "--no-header",
        ],
        cwd=source,
    )
    return tomllib.loads(read_text(output, encoding="utf-8"))


def retain_wheels(
    resolution: dict[str, Any], python: Path, store: Path, source: Path
) -> list[dict[str, Any]]:
    version = json.loads(
        run_local_command(
            [
                str(python),
                "-I",
                "-B",
                "-c",
                "import sys,json; print(json.dumps(list(sys.version_info[:2])))",
            ],
            cwd=source,
        )
    )
    platforms = list(platform_tags())
    tags = [
        *cpython_tags(tuple(version), platforms=platforms),
        *compatible_tags(
            tuple(version), interpreter=f"cp{version[0]}{version[1]}", platforms=platforms
        ),
    ]
    rank = {tag: index for index, tag in enumerate(tags)}
    rows: list[dict[str, Any]] = []
    for package in resolution.get("packages", []):
        candidates: list[tuple[int, str, str, dict[str, Any]]] = []
        archives = [package["archive"]] if "archive" in package else []
        for wheel in [*package.get("wheels", []), *archives]:
            url = wheel.get("url")
            if url is None:
                url = Path(wheel["path"]).resolve().as_uri()
            filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
            _, _, _, wheel_tags = parse_wheel_filename(filename)
            compatible = [rank[tag] for tag in wheel_tags if tag in rank]
            if compatible:
                candidates.append((min(compatible), filename, url, wheel))
        if not candidates:
            raise EnvironmentError(f"no compatible locked wheel for {package['name']}")
        _, filename, url, wheel = min(candidates, key=lambda row: (row[0], row[1]))
        sha = wheel.get("hashes", {}).get("sha256")
        size = wheel.get("size")
        if sha is None and urlsplit(url).scheme in {"https", "http"}:
            with tempfile.TemporaryDirectory(prefix="dinkster-local-wheel-") as directory:
                downloaded = Path(directory) / filename
                with urlopen(url, timeout=60) as response, downloaded.open("wb") as output:
                    shutil.copyfileobj(response, output)
                sha, size = content_digest(downloaded)[7:], downloaded.stat().st_size
                destination = (
                    object_path(
                        store / "wheels", "sha256:" + sha, label=readable_label(Path(filename).stem)
                    )
                    / filename
                )
                fetch_artifact((directory,), filename, destination, sha, size)
        source_path = unquote(urlsplit(url).path)
        if os.name == "nt":
            source_path = source_path.removeprefix("/")
        local = Path(source_path)
        if urlsplit(url).scheme == "file":
            sha = sha or content_digest(local)[7:]
            size = size if size is not None else local.stat().st_size
        if sha is None:
            raise EnvironmentError(f"resolver omitted wheel integrity: {filename}")
        destination = (
            object_path(
                store / "wheels", "sha256:" + sha, label=readable_label(Path(filename).stem)
            )
            / filename
        )
        mirror = str(local.parent) if urlsplit(url).scheme == "file" else url.rsplit("/", 1)[0]
        fetch_artifact((mirror,), filename, destination, sha, size)
        rows.append(
            {
                "name": package["name"],
                "version": package["version"],
                "filename": filename,
                "sha256": sha,
                "size": destination.stat().st_size,
                "url": "local" if urlsplit(url).scheme == "file" else url,
            }
        )
    return rows


def prepare_local(
    source: Path,
    selection: dict[str, Any],
    store: Path,
    *,
    library_wheels: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Resolve once, retain exact wheels, and return ordinary generation build inputs."""
    if content_digest(source / "uv.lock") != selection["lockDigest"]:
        raise EnvironmentError("checkout lock changed after planning; request a new plan")
    with tempfile.TemporaryDirectory(prefix="dinkster-local-") as directory:
        work = Path(directory)
        if selection["override"]:
            python = Path(selection["python"]).resolve()
        elif os.name == "nt":
            run_local_command(
                [
                    sys.executable,
                    str(source / "scripts/prepare_windows_python.py"),
                    "--output",
                    str(work / "runtime"),
                ],
                cwd=source,
            )
            python = work / "runtime/python/python.exe"
        else:
            definition = selection["interpreter"]
            archive = fetch_artifact(
                (
                    f"https://github.com/astral-sh/python-build-standalone/releases/download/{selection['release']}",
                ),
                definition["filename"],
                store / "downloads" / definition["sha256"] / definition["filename"],
                definition["sha256"],
                definition["size"],
            )
            with tarfile.open(archive) as payload:
                payload.extractall(work / "runtime", filter="data")
            python = work / "runtime" / definition["executable"]
        contributor = selection.get("development", {}).get("contributor", False)
        exported = work / "export.txt"
        run_local_command(
            [
                "uv",
                "export",
                "--locked",
                "--all-packages",
                *(["--extra", "inference"] if contributor else ["--no-dev"]),
                "--group",
                "engine-base",
                "--no-emit-workspace",
                "--no-header",
                "--no-annotate",
                "--output-file",
                str(exported),
            ],
            cwd=source,
        )
        lock = selection["lock"]
        packages: dict[str, list[dict[str, Any]]] = {}
        for package in lock["package"]:
            packages.setdefault(package["name"], []).append(package)
        # All backend-specific descendants must be replaced, including remove-only CUDA rows.
        replaces: set[str] = set()
        visited: set[tuple[str, tuple[str, ...]]] = set()
        pending: list[tuple[str, tuple[str, ...]]] = [(name, ()) for name in selection["packages"]]
        while pending:
            name, extras = pending.pop()
            if (name, extras) in visited:
                continue
            visited.add((name, extras))
            replaces.add(name)
            for package in packages.get(name, []):
                dependencies = list(package.get("dependencies", []))
                for extra in extras:
                    dependencies.extend(package.get("optional-dependencies", {}).get(extra, []))
                pending.extend(
                    (dep["name"], tuple(sorted(dep.get("extra", [])))) for dep in dependencies
                )
        pins = work / "pins.txt"
        pins.write_text(
            "\n".join(
                re.sub(r"\s+--hash=sha256:[0-9a-f]{64}", "", line)
                for line in read_text(exported).replace("\\\n", "").splitlines()
                if line.strip()
            )
            + "\n"
        )
        base_requirements = work / "base.in"
        base_requirements.write_text(
            "\n".join(f"{name}=={packages[name][0]['version']}" for name in selection["packages"])
            + "\n"
        )
        resolved = resolve_wheels(
            base_requirements,
            pins,
            work / "pylock.base.toml",
            python=python,
            index=selection["index"],
            source=source,
        )
        base_wheels = retain_wheels(resolved, python, store, source)
        base: dict[str, Any] = {
            "format": "dinkster.base/1",
            "source": "local",
            "variant": selection["variant"],
            "platform": selection["platform"],
            "lock": selection["lockDigest"],
            "workerProtocol": selection["workerProtocol"],
            "wheels": base_wheels,
            "replaces": sorted(replaces | {row["name"] for row in base_wheels}),
            "interpreter": {
                "executable": "python/python.exe" if os.name == "nt" else "python/bin/python3"
            },
        }
        effective = work / "effective.txt"
        engine_constraints = effective_constraints(read_text(exported), base)
        selected_libraries = {parse_wheel_filename(path.name)[0] for path in library_wheels}
        lines: list[str] = []
        for line in engine_constraints.replace("\\\n", "").splitlines():
            if not line.strip():
                continue
            requirement = Requirement(re.sub(r"\s+--hash=sha256:[0-9a-f]{64}", "", line))
            if canonicalize_name(requirement.name) not in selected_libraries:
                lines.append(line)
        engine_constraints = "\n".join(lines) + "\n"
        overrides = None
        if "development" in selection:
            inference = [
                path
                for path in library_wheels
                if parse_wheel_filename(path.name)[0] == "dinkster-inference"
            ]
            if len(inference) > 1:
                raise EnvironmentError("duplicate development library: dinkster-inference")
            if inference and "inference" in selection:
                raise EnvironmentError("choose --inference or a local inference library, not both")
            if inference:
                wheel = inference[0]
                version = str(parse_wheel_filename(wheel.name)[1])
                project = tomllib.loads(read_text(source / "pyproject.toml"))["project"]
                requirements = [
                    *project.get("dependencies", []),
                    *project.get("optional-dependencies", {}).get("inference", []),
                ]
                for value in requirements:
                    requirement = Requirement(value)
                    if canonicalize_name(requirement.name) != "dinkster-inference":
                        continue
                    pins = list(requirement.specifier)
                    if (
                        len(pins) == 1
                        and pins[0].operator == "=="
                        and version not in requirement.specifier
                    ):
                        notice = (
                            f"development overrides dinkster-inference pin {pins[0].version} "
                            f"with local version {version}"
                        )
                        selection["development"]["inferenceOverride"] = {
                            "pinnedVersion": pins[0].version,
                            "localVersion": version,
                            "notice": notice,
                        }
                        print(notice, file=sys.stderr, flush=True)
                overrides = work / "inference-override.txt"
                overrides.write_text(f"dinkster-inference @ {wheel.resolve().as_uri()}\n")
        if "inference" in selection:
            overrides = work / "inference-override.txt"
            overrides.write_text(f"dinkster-inference=={selection['inference']['version']}\n")
        if overrides is not None:
            # uv overrides replace dependency requirements, not exported constraints.
            engine_constraints = (
                "\n".join(
                    line
                    for line in engine_constraints.replace("\\\n", "").splitlines()
                    if not re.match(r"(?i)^dinkster[-_.]inference(?:\s|[=<>!~@])", line)
                )
                + "\n"
            )
        effective.write_text(engine_constraints)
        if "engineVersion" in selection.get("development", {}):
            from .environment_development import stamp_engine_projects

            engine_source = selection["development"]["sources"][0]
            live = Path(engine_source["path"]) if engine_source["live"] else None
            stamp_engine_projects(source, selection["version"], live)
        built = work / "built"
        for package in ("dinkster", "dinkster-api", "dinkster-engine", "dinkster-supervisor"):
            run_local_command(
                ["uv", "build", "--package", package, "--wheel", "--out-dir", str(built)],
                cwd=source,
            )
        engine_requirements = work / "engine.in"
        engine_requirements.write_text(
            "\n".join(
                path.resolve().as_uri() for path in (*sorted(built.glob("*.whl")), *library_wheels)
            )
            + "\n"
            + (engine_constraints if contributor else "")
            + (
                f"dinkster-inference=={selection['inference']['version']}\n"
                if "inference" in selection
                else ""
            )
        )
        engine = resolve_wheels(
            engine_requirements,
            effective,
            work / "pylock.engine.toml",
            python=python,
            index=selection["index"],
            source=source,
            overrides=overrides,
            package_index=selection.get("packageIndex"),
        )
        wheels = retain_wheels(engine, python, store, source)
        prefix = Path(
            run_local_command(
                [str(python), "-I", "-c", "import sys; print(sys.base_prefix)"], cwd=source
            )
        )
        staging = work / "base"
        ignored = shutil.ignore_patterns("site-packages", "__pycache__")
        if selection["override"] and os.name != "nt":
            layout = json.loads(
                run_local_command(
                    [
                        str(python),
                        "-I",
                        "-c",
                        "import json,sysconfig; print(json.dumps({"
                        "'stdlib':sysconfig.get_path('stdlib'),"
                        "'library':sysconfig.get_config_var('LDLIBRARY'),"
                        "'libdir':sysconfig.get_config_var('LIBDIR'),"
                        "'version':sysconfig.get_python_version(),"
                        "'framework':sysconfig.get_config_var('PYTHONFRAMEWORK')}))",
                    ],
                    cwd=source,
                )
            )
            (staging / "python/bin").mkdir(parents=True)
            shutil.copy2(python, staging / "python/bin/python3")
            shutil.copytree(
                layout["stdlib"],
                staging / "python/lib" / f"python{layout['version']}",
                ignore=ignored,
            )
            if layout["framework"]:
                _relocate_framework(prefix, staging / "python", layout["framework"], cwd=source)
            elif layout["library"] and layout["libdir"]:
                library = Path(layout["libdir"]) / layout["library"]
                if library.is_file():
                    for name in {library.name, library.resolve().name}:
                        shutil.copy2(library, staging / "python/lib" / name)
            paths = json.loads(
                run_local_command(
                    [
                        str(staging / "python/bin/python3"),
                        "-I",
                        "-c",
                        "import json,sys,sysconfig; print(json.dumps([sys.prefix,sys.exec_prefix,"
                        "*[sysconfig.get_path(key) for key in "
                        "('stdlib','platstdlib','purelib','platlib','scripts')]]))",
                    ],
                    cwd=source,
                )
            )
            if any(
                not Path(path).resolve().is_relative_to((staging / "python").resolve())
                for path in paths
            ):
                raise EnvironmentError(
                    "explicit interpreter has installation paths outside its copied runtime; "
                    "select a relocatable interpreter or use the configured standalone interpreter"
                )
        else:
            shutil.copytree(prefix, staging / "python", symlinks=False, ignore=ignored)
        base["interpreter"]["files"] = {
            path.relative_to(staging).as_posix(): content_digest(path)
            for path in sorted((staging / "python").rglob("*"))
            if path.is_file()
        }
        base["python"] = run_local_command(
            [str(python), "-I", "-c", "import platform; print(platform.python_version())"],
            cwd=source,
        )
        identity = "sha256:" + hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
        base["id"] = identity
        base_root = object_path(store / "bases", identity, label=base_label(base))
        if base_root.exists():
            cached_files = {
                path.relative_to(base_root).as_posix(): content_digest(path)
                for path in sorted((base_root / "python").rglob("*"))
                if path.is_file() and "__pycache__" not in path.relative_to(base_root).parts
            }
            if (
                read_document(base_root / "manifest.json") != base
                or cached_files != base["interpreter"]["files"]
                or any(path.is_symlink() for path in (base_root / "python").rglob("*"))
            ):
                raise EnvironmentError("cached local base differs from its recorded manifest")
        else:
            write_document(staging / "manifest.json", base)
            base_root.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging), base_root)
        release: dict[str, Any] = {
            "format": "dinkster.engine/1",
            "source": "local",
            "version": selection["version"],
            "workerProtocol": selection["workerProtocol"],
            "capabilities": selection.get("capabilities", []),
            "libraryApi": selection.get("libraryApi"),
            "libraryCapabilities": selection.get("libraryCapabilities", []),
            "lock": selection["lockDigest"],
            "wheels": wheels,
        }
        if "development" in selection:
            release["development"] = selection["development"]
        if "inference" in selection:
            release["inference"] = selection["inference"]
        release_id = (
            "sha256:" + hashlib.sha256(json.dumps(release, sort_keys=True).encode()).hexdigest()
        )
        engine_root = object_path(store / "engines", release_id, label=engine_label(release))
        engine_root.mkdir(parents=True, exist_ok=True)
        write_document(engine_root / "release-manifest.json", release)
        constraints = engine_root / f"constraints-{selection['variant']}.txt"
        constraints.write_text(
            "\n".join(
                f"{row['name']}=={row['version']} --hash=sha256:{row['sha256']}" for row in wheels
            )
            + "\n"
        )
        return {
            "base": identity,
            "engine_release": release_id,
            "constraints": constraints,
            "engine_version": selection["version"],
            "variant": selection["variant"],
            "worker_protocol": selection["workerProtocol"],
            "source_kind": "local",
        }
