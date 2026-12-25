"""Capture explicitly selected working folders without changing their contents."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

from dinkster_store.library_paths import resolved_library_root
from dinkster_store.primitives import read_text

from .development_version import development_version
from .environment_state import EnvironmentError, content_digest

ENGINE_PROJECTS = (".", "packages/dinkster-api", "packages/dinkster-engine")
DEVELOPMENT_DESCRIPTION = (
    "development: built from explicitly selected sources, not reviewed by the registry; "
    "dependency ranges resolved at build time, not reproducible from ranges; "
    "captured runtime artifacts remain restorable"
)
_EXCLUDED = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".amp",
        ".run",
        ".evidence-source",
        ".coverage-inputs",
        ".frontend-validation",
        ".venv",
        ".tox",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".pyright",
        "__pycache__",
        "node_modules",
        "build",
        "dist",
    }
)


def frontend_development_url(value: str, *, allow_remote: bool = False) -> str:
    """Require an explicit origin and keep remote development servers opt-in."""
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        port = parsed.port
        if (
            parsed.scheme not in {"http", "https"}
            or not host
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or "?" in value
            or "#" in value
            or any(character.isspace() or ord(character) < 32 for character in value)
            or "\\" in value
            or port == 0
        ):
            raise ValueError
    except ValueError:
        raise EnvironmentError(
            "frontend dev server requires a credential-free HTTP(S) origin"
        ) from None
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if not loopback and not allow_remote:
        raise EnvironmentError(
            "non-loopback frontend dev server requires --allow-frontend-dev-remote"
        )
    return value.rstrip("/")


def _ignored(path: Path, library: Path | None) -> bool:
    return (
        path == library
        or path.name in _EXCLUDED
        or path.name.endswith((".egg-info", ".pyc", ".pyo"))
    )


def source_files(root: Path) -> dict[str, str]:
    if root.is_symlink():
        raise EnvironmentError(f"development source must not be a symlink: {root}")
    if root.is_file():
        if root.suffix != ".whl":
            raise EnvironmentError(f"development library input must be a folder or wheel: {root}")
        return {root.name: content_digest(root)}
    if not root.is_dir():
        raise EnvironmentError(f"development source folder is missing: {root}")
    root = root.resolve()
    library = resolved_library_root(root)
    files: dict[str, str] = {}
    for directory, folders, names in os.walk(root, followlinks=False):
        parent = Path(directory)
        folders[:] = sorted(name for name in folders if not _ignored(parent / name, library))
        for name in (*folders, *sorted(names)):
            if _ignored(parent / name, library):
                continue
            path = parent / name
            if path.is_symlink():
                raise EnvironmentError(f"development source contains a symlink: {path}")
            if path.is_file():
                files[path.relative_to(root).as_posix()] = content_digest(path)
    return files


def source_identity(document: object) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


def _git_state(root: Path) -> dict[str, object]:
    if shutil.which("git") is None:
        return {"commit": None, "dirty": None}
    directory = root if root.is_dir() else root.parent
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}

    def read(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(directory), *arguments],
            capture_output=True,
            text=True,
            env=environment,
        )

    commit = read("rev-parse", "HEAD")
    if commit.returncode or read("check-ignore", "--quiet", "--", str(root)).returncode == 0:
        return {"commit": None, "dirty": None}
    status = read("status", "--porcelain", "--untracked-files=all", "--", str(root))
    if status.returncode:
        raise EnvironmentError(f"cannot inspect development git state: {root}")
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout)}


@contextmanager
def acquired_development_sources(args: Any) -> Generator[Any]:
    """Keep fetched folders alive only for this explicit development operation."""
    import copy

    from .git_sources import fetched_git_source

    selected = copy.copy(args)
    git_origins: dict[str, dict[str, object]] = {}
    selected.git_origins = git_origins
    with ExitStack() as stack:

        def acquire(value: str | Path) -> Path:
            text = str(value)
            if "://" not in text and not text.startswith("git+"):
                return Path(value)
            folder, origin = stack.enter_context(
                fetched_git_source(text, mirror=getattr(args, "git_mirror", None))
            )
            git_origins[str(folder.resolve())] = origin
            return folder

        selected.source = acquire(args.source)
        selected.pack_source = [acquire(value) for value in args.pack_source]
        selected.library_source = [acquire(value) for value in args.library_source]
        if getattr(args, "frontend_source", None) is not None:
            selected.frontend_source = acquire(args.frontend_source)
            if str(selected.frontend_source.resolve()) not in git_origins:
                raise EnvironmentError("--frontend-source requires a public HTTPS Git source")
        if args.inference and "://" in args.inference:
            inference = acquire(args.inference)
            project = tomllib.loads(read_text(inference / "pyproject.toml"))["project"]
            if project.get("name", "").replace("_", "-").lower() != "dinkster-inference":
                raise EnvironmentError("--inference git source must build dinkster-inference")
            selected.library_source.append(inference)
            selected.inference = None
        yield selected


def development_description(selection: dict[str, Any]) -> str:
    live = [row["path"] for row in selection["sources"] if row.get("live")]
    if live:
        description = (
            "development: runs from these folders, changes with them, cannot be restored exactly: "
            + ", ".join(live)
        )
    else:
        description = DEVELOPMENT_DESCRIPTION
    if selection.get("frontendDev"):
        description += f"; live frontend dev server: {selection['frontendDev']}"
        if selection.get("allowFrontendDevRemote"):
            description += " (non-loopback explicitly allowed)"
    return description


def development_selection(
    source: Path,
    packs: tuple[Path, ...],
    libraries: tuple[Path, ...],
    *,
    git_origins: dict[str, dict[str, object]] | None = None,
    live_engine: bool = False,
    live_packs: tuple[Path, ...] = (),
    live_libraries: tuple[Path, ...] = (),
    contributor: bool = False,
    frontend: Path | None = None,
) -> dict[str, Any]:
    """Read source identities for a plan without creating a project or cache."""
    live_paths: dict[str, set[Path]] = {
        "engine": {source.resolve()} if live_engine or contributor else set(),
        "pack": {path.resolve() for path in live_packs},
        "library": {path.resolve() for path in live_libraries},
        "frontend": set(),
    }
    for kind, selected, live in (
        ("pack", packs, live_packs),
        ("library", libraries, live_libraries),
    ):
        if any(path.is_symlink() for path in live):
            raise EnvironmentError(f"live {kind} must not be a symlink")
        if not live_paths[kind] <= {path.resolve() for path in selected}:
            raise EnvironmentError(f"live {kind} must also be an explicitly selected source")
        if any(not path.is_dir() for path in live):
            raise EnvironmentError(f"live {kind} requires a local folder, not a wheel")
    rows: list[dict[str, Any]] = []
    for kind, paths in (
        ("engine", (source,)),
        ("pack", packs),
        ("library", libraries),
        ("frontend", (frontend,) if frontend is not None else ()),
    ):
        for path in paths:
            if path.is_symlink():
                raise EnvironmentError(f"development source must not be a symlink: {path}")
            root = path.resolve()
            if git_origins and str(root) in git_origins and root in live_paths[kind]:
                raise EnvironmentError(f"live {kind} requires a local folder, not a git source")
            files = source_files(root)
            required = (
                "dinkster-pack.toml"
                if kind == "pack"
                else "frontend-release.json"
                if kind == "frontend"
                else "pyproject.toml"
            )
            if not root.is_file() and required not in files:
                raise EnvironmentError(f"development {kind} requires {root / required}")
            if kind != "library" and root.is_file():
                raise EnvironmentError(f"development {kind} requires a folder: {root}")
            if any(row["path"] == str(root) for row in rows):
                raise EnvironmentError(f"duplicate development source: {root}")
            rows.append(
                {
                    "kind": kind,
                    "path": str(root),
                    "live": root in live_paths[kind],
                    "packageRoots": (
                        [
                            ".",
                            *[
                                project.parent.relative_to(root).as_posix()
                                for project in sorted(root.glob("packages/*/pyproject.toml"))
                            ],
                        ]
                        if contributor
                        else [*ENGINE_PROJECTS, "packages/dinkster-supervisor"]
                    )
                    if kind == "engine"
                    else ["."],
                    "contentDigest": source_identity(files),
                    "files": files,
                    **(
                        {
                            "commit": git_origins[str(root)]["commit"],
                            "dirty": False,
                            "git": {
                                **git_origins[str(root)],
                                "contentDigest": source_identity(files),
                            },
                        }
                        if git_origins and str(root) in git_origins
                        else _git_state(root)
                    ),
                }
            )
    if frontend is not None:
        from .environment_frontend_sources import frontend_ci_artifact

        try:
            api = json.loads(read_text(frontend / "frontend-release.json"))["engineApi"]
        except (KeyError, TypeError, ValueError) as exc:
            raise EnvironmentError(f"invalid Git frontend metadata: {exc}") from exc
        wire = read_text(source / "packages/dinkster-schema/src/dinkster_schema/wire.py")
        schema = re.search(r"(?m)^SCHEMA_WIRE_VERSION = ([0-9]+)$", wire)
        if (
            not isinstance(api, dict)
            or type(cast("dict[str, Any]", api).get("min")) is not int
            or type(cast("dict[str, Any]", api).get("max")) is not int
            or schema is None
            or not 1 <= api["min"] <= int(schema[1]) <= api["max"]
        ):
            raise EnvironmentError("Git frontend does not support the selected engine schema API")
        row = rows[-1]
        artifact = frontend_ci_artifact(row["git"])
        row["frontendArtifact"] = (
            {key: artifact[key] for key in ("id", "run", "name", "digest", "size_in_bytes")}
            if artifact is not None
            else None
        )
    selection: dict[str, Any] = {
        "format": "dinkster.development-sources/1",
        "sources": rows,
        "contributor": contributor,
    }
    # Only the engine's own history counts, never a containing repository.
    engine = rows[0]
    if "git" not in engine and (source / ".git").exists() and engine["commit"]:
        from .environment_local import run_local_command

        if run_local_command(["git", "rev-parse", "--is-shallow-repository"], cwd=source) == "true":
            raise EnvironmentError(
                "development versions require full history; git fetch --unshallow"
            )
        project = tomllib.loads(read_text(source / "pyproject.toml"))["project"]
        selection["engineVersion"] = development_version(
            source, project["version"], engine["commit"]
        )
    return selection


def stamp_engine_projects(capture: Path, version: str, live: Path | None) -> None:
    """Stamp the private copy after locked export, including exact companion requirements."""
    for relative in ENGINE_PROJECTS:
        project = capture / relative / "pyproject.toml"
        text = read_text(project)
        text = re.sub(r'(?m)^version = "[^"]+"$', f'version = "{version}"', text, count=1)
        text = re.sub(r'"(dinkster-api|dinkster-engine)==[^"]+"', rf'"\1=={version}"', text)
        if live is not None:
            hook = "[tool.hatch.build.targets.wheel.hooks.custom]"
            text = text.replace(hook, f"{hook}\nlive-root = {json.dumps(str(live / relative))}")
        project.write_text(text, encoding="utf-8")


def verify_development_sources(selection: dict[str, Any]) -> None:
    """Refuse changed author inputs before any generation is built."""
    if (
        "frontendRoot" in selection
        and source_identity(source_files(Path(selection["frontendRoot"])))
        != selection["frontendDigest"]
    ):
        raise EnvironmentError("development editor changed after planning; request a new plan")
    for row in selection["sources"]:
        if source_identity(source_files(Path(row["path"]))) != row["contentDigest"]:
            raise EnvironmentError(
                f"development source changed after planning: {row['path']}; request a new plan"
            )


@contextmanager
def captured_development_sources(
    selection: dict[str, Any], store: Path
) -> Generator[tuple[Path, tuple[Path, ...], tuple[Path, ...]]]:
    """Build from verified copies, including dirty and untracked selected files."""
    verify_development_sources(selection)
    with tempfile.TemporaryDirectory(dir=store, prefix=".development-") as directory:
        work = Path(directory)
        roots: dict[str, list[Path]] = {"engine": [], "pack": [], "library": [], "frontend": []}
        for number, row in enumerate(selection["sources"]):
            source = Path(row["path"]).resolve()
            target = work / str(number)
            if source.is_file():
                target.mkdir()
                target /= source.name
                shutil.copyfile(source, target)
            else:
                library = resolved_library_root(source)
                shutil.copytree(
                    source,
                    target,
                    symlinks=True,
                    ignore=lambda directory, names, library=library: [
                        name for name in names if _ignored(Path(directory) / name, library)
                    ],
                )
            if source_identity(source_files(target)) != row["contentDigest"]:
                raise EnvironmentError(f"development source changed during capture: {source}")
            roots[row["kind"]].append(target)
        from .environment_local import run_local_command

        libraries: list[Path] = []
        for number, source in enumerate(roots["library"]):
            if source.is_file():
                libraries.append(source)
                continue
            output = work / "library-wheels" / str(number)
            run_local_command(
                ["uv", "build", "--wheel", "--no-sources", "--out-dir", str(output), str(source)],
                cwd=source,
            )
            wheels = list(output.glob("*.whl"))
            if len(wheels) != 1:
                raise EnvironmentError(f"expected one development library wheel: {source}")
            libraries.append(wheels[0])
        if roots["frontend"]:
            from zipfile import BadZipFile

            from .environment_frontend_sources import prepare_frontend_wheel

            row = next(row for row in selection["sources"] if row["kind"] == "frontend")
            try:
                wheel, build = prepare_frontend_wheel(
                    roots["frontend"][0],
                    row["git"],
                    work / "frontend-wheel",
                    row["frontendArtifact"],
                )
            except (BadZipFile, KeyError, TypeError) as exc:
                raise EnvironmentError(f"invalid Git frontend build metadata: {exc}") from exc
            row["build"] = build
            libraries.append(wheel)
        yield roots["engine"][0], tuple(roots["pack"]), tuple(libraries)


def live_source_status(selection: dict[str, Any]) -> list[dict[str, Any]]:
    """Observe author folders now, not the identities captured at build time."""
    rows: list[dict[str, Any]] = []
    for row in selection["sources"]:
        if not row.get("live"):
            continue
        root = Path(row["path"])
        observed = {"kind": row["kind"], "path": str(root), **_git_state(root)}
        if row["kind"] != "pack":
            project = tomllib.loads(read_text(root / "pyproject.toml", encoding="utf-8"))
            observed.update(
                name=project["project"]["name"], version=project["project"].get("version")
            )
        rows.append(observed)
    return rows


def install_live_sources(
    generation: Path, selection: dict[str, Any], captured_engine: Path | None = None
) -> None:
    """Replace only explicitly marked distributions; never re-resolve dependencies."""
    from .environment_local import run_local_command
    from .environment_state import interpreter

    paths: list[Path] = []
    for row in selection["sources"]:
        if not row.get("live") or row["kind"] == "pack":
            continue
        for relative in row["packageRoots"]:
            root = Path(row["path"])
            if captured_engine and row["kind"] == "engine" and relative in ENGINE_PROJECTS:
                root = captured_engine
            paths.append(root / relative)
    if paths:
        suffix = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        interpreters = [interpreter(generation)]
        if (generation / "packs").is_dir():
            interpreters.extend(
                root / suffix
                for root in sorted((generation / "packs").iterdir())
                if (root / suffix).is_file()
            )
        for python in interpreters:
            run_local_command(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(python),
                    "--break-system-packages",
                    "--no-deps",
                    "--no-sources",
                    *[argument for path in paths for argument in ("--editable", str(path))],
                ],
                cwd=generation,
            )


def prepare_development_packs(
    generation: Path,
    *,
    packs: tuple[Path, ...],
    libraries: tuple[Path, ...],
    store: Path,
    release: str,
    selection: dict[str, Any],
    captured_engine: Path | None = None,
    in_process: tuple[str, ...] = (),
) -> None:
    """Use the ordinary pack provisioner with captured, generation-built inputs."""
    from dinkster_store import object_path

    from .environment_generations import pack_operation, prepare_pack_catalogs, stage_pack_sources
    from .environment_local import run_local_command
    from .environment_state import interpreter, write_document

    for row in selection["development"]["sources"]:
        if row["kind"] == "pack" and row.get("live"):
            manifest = tomllib.loads(
                read_text(Path(row["path"]) / "dinkster-pack.toml", encoding="utf-8")
            )
            if manifest["pack"]["name"] in in_process:
                raise EnvironmentError(
                    "live packs require isolated hosting; omit --in-process-pack"
                )

    artifacts = object_path(store / "engines", release) / "artifacts"
    result = json.loads(
        run_local_command(
            [
                str(interpreter(generation)),
                "-I",
                "-B",
                "-m",
                "dinkster_workers.development_sources",
            ],
            cwd=generation,
            input=json.dumps(
                {
                    "packs": [str(path) for path in packs],
                    "packPaths": [
                        row["path"]
                        for row in selection["development"]["sources"]
                        if row["kind"] == "pack"
                    ],
                    "libraries": [str(path) for path in libraries],
                    "store": str(store),
                    "artifacts": str(artifacts),
                    "generation": str(generation),
                    "variant": selection["variant"],
                    "accelerator": "cpu"
                    if selection["variant"].endswith("cpu")
                    else "mps"
                    if selection["platform"]["os"] == "macos"
                    else "cuda",
                    "index": "https://pypi.org/simple",
                }
            ),
        )
    )
    locks = tuple(Path(path) for path in result["locks"])
    for operation in ("preflight", "acquire", "rebuild", "doctor"):
        pack_operation(
            operation,
            generation=generation,
            store=store,
            variant=selection["variant"],
            worker_protocol=selection["workerProtocol"],
            own_environment_size=0,
            locks=locks if operation != "doctor" else (),
            source_generation=generation,
            in_process_packs=in_process,
            offline=operation not in {"preflight", "acquire"},
        )
    stage_pack_sources(
        generation, catalog_lock=artifacts / "development-packs.lock", artifacts=artifacts
    )
    write_document(
        generation / "development-sources.json",
        {**selection["development"], "builtWheels": result["builtWheels"]},
    )
    install_live_sources(
        generation,
        selection["development"],
        captured_engine if "engineVersion" in selection["development"] else None,
    )
    prepare_pack_catalogs(generation, in_process)
