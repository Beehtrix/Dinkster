"""Generation construction uses real offline wheel installation and interpreter trees."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import sysconfig
import zipfile
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from dinkster_store import object_path, pack_archive_path
from dinkster_supervisor.environment_generations import (
    build_generation,
    prepare_engine_interpreter,
    prepare_registry_inputs,
)
from dinkster_supervisor.environment_state import (
    EnvironmentError,
    interpreter,
    read_current,
    set_current,
)

from tests.fixtures.environments.build import channel_json, read_channel

pytestmark = pytest.mark.usefixtures("signed_channels")


def _wheel(
    directory: Path, name: str, version: str, value: int, *, metadata_headers: str = ""
) -> tuple[Path, str]:
    path = directory / f"{name}-{version}-py3-none-any.whl"
    metadata = f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr(f"{name}.py", f"VALUE = {value}\n")
        wheel.writestr(
            f"{metadata}/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{metadata_headers}",
        )
        wheel.writestr(
            f"{metadata}/WHEEL",
            "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        wheel.writestr(f"{metadata}/RECORD", "")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_additive_registry_preparation_retains_sources_and_only_fetches_new_locks(
    tmp_path: Path,
) -> None:
    from dinkster_registry import LockedPack, Lockfile, artifact_digest, build_artifact
    from dinkster_workers.pack_lock import LockedDistribution, LockedWheel, PackLock
    from test_installer import _serve_artifacts, _static_indexes, _static_release, write_pack

    from dinkster.pack_archive import build_pack_archive
    from tests.fixtures.environments.build import wheel

    store = tmp_path / "store"
    base = "sha256:" + "a" * 64
    _workspace_tree(store / "bases" / base[7:] / "python")
    wheels = store / "wheels"
    wheels.mkdir()
    engine = wheel(wheels, "fixture_engine", "1.0", 73, engine=True, pack_tools=True)
    constraints = tmp_path / "constraints.txt"
    constraints.write_text(
        f"fixture-engine==1.0 --hash=sha256:{hashlib.sha256(engine.read_bytes()).hexdigest()}\n"
    )
    project = tmp_path / "project"
    current = project / "builds/7"
    current.mkdir(parents=True)
    (project / "current").write_text("7\n")
    entries = []
    payloads = {}
    for name in ("retained", "added"):
        source = write_pack(current / "pack-sources" / name, name)
        (source / "dinkster-pack.toml").write_text(
            f'[pack]\nname="{name}"\npublisher="dinkster"\nversion="1.2"\n'
            f'engine=">=0"\nnamespaces=["{name}"]\n'
            f'[pack.entry]\nnodes="{name}:NODES"\n'
        )
        archive = tmp_path / f"{name}.zip"
        if name == "added":
            (source / "__init__.py").write_text("NODES = []\n")
            (source / "pyproject.toml").write_text('[project]\nname="added"\nversion="1.2"\n')
            archive = tmp_path / "added-1.2-py3-none-any.whl"
            build_pack_archive(source, archive)
            identity = artifact_digest(archive.read_bytes())
        else:
            identity = build_artifact(source, archive)
        payloads[name] = archive.read_bytes()
        entries.append(LockedPack(name, "1.2", identity, "dinkster", (name,), "git:retained"))
    retained, added = entries
    installed = current / "dinkster.lock"
    installed.write_text(Lockfile.of([retained]).record_json())
    dependency = PackLock("added", "linux-cpu", ">=3.12", (), (), ())
    dependency_path = tmp_path / "added.pack-lock.json"
    dependency.write(dependency_path)
    lock_bytes = dependency_path.read_bytes()
    lock_url = "locks/" + artifact_digest(lock_bytes).replace(":", "/") + ".json"
    release = {
        **_static_release(added, payloads["added"]),
        "engine": ">=0",
        "installLocks": {
            "linux-cpu": {
                "baseId": base,
                "artifactDigest": added.artifact_digest,
                "digest": artifact_digest(lock_bytes),
                "size": len(lock_bytes),
                "url": lock_url,
            }
        },
    }
    wheel_record = release["wheels"][0]
    files = {
        **_static_indexes([release]),
        "/static/" + lock_url: lock_bytes,
        "/static/" + wheel_record["url"]: payloads["added"],
    }
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(files, requests)
    (project / "registries.toml").write_text(
        f'[registries.official]\nendpoint="http://127.0.0.1:{server.server_port}"\ndefault=true\n'
    )
    before = {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}
    try:
        with prepare_registry_inputs(
            store=store,
            base=base,
            constraints=constraints,
            variant="linux-cpu",
            engine_version="1.0",
            project=project,
            installed_lock=installed,
            additions=("added@1.2",),
        ) as (catalog, artifacts, locks, unavailable):
            selected = Lockfile.from_record_json(catalog.read_text())
            assert next(entry for entry in selected.packs if entry.pack == "retained") == retained
            assert [(entry.pack, entry.version) for entry in selected.packs] == [
                ("added", "1.2"),
                ("retained", "1.2"),
            ]
            assert unavailable == {} and len(locks) == 1
            endpoint = f"http://127.0.0.1:{server.server_port}"
            assert PackLock.read(locks[0]) == replace(
                dependency,
                indexes=(endpoint + "/static/linux-cpu/simple/",),
                packages=(
                    LockedDistribution(
                        "added",
                        "1.2",
                        (
                            LockedWheel(
                                wheel_record["filename"],
                                len(payloads["added"]),
                                hashlib.sha256(payloads["added"]).hexdigest(),
                                endpoint + "/static/" + wheel_record["url"],
                                endpoint,
                            ),
                        ),
                    ),
                ),
            )
            assert (
                pack_archive_path(artifacts, retained.artifact_digest).read_bytes()
                == payloads["retained"]
            )
            assert (
                pack_archive_path(artifacts, added.artifact_digest).read_bytes()
                == payloads["added"]
            )
        assert not catalog.exists() and not artifacts.exists() and not locks[0].exists()
        assert requests == [
            ("/static/packs/index.json", None),
            ("/static/packs/added/index.json", None),
            ("/static/" + wheel_record["url"], None),
            ("/static/" + lock_url, None),
        ]
        assert {p: p.read_bytes() for p in project.rglob("*") if p.is_file()} == before
        assert not list(store.glob(".registry-*"))
    finally:
        server.shutdown()


@pytest.mark.parametrize("location", ["default", "relative", "absolute", "outside", "empty"])
def test_development_capture_ignores_root_library_state_but_checks_library_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    location: str,
) -> None:
    from dinkster_supervisor.environment_development import (
        captured_development_sources,
        development_selection,
        source_files,
        verify_development_sources,
    )

    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "pyproject.toml").write_text('[project]\nname="fixture-engine"\n')
    package = engine / "packages/dinkster-library/src/library.py"
    package.parent.mkdir(parents=True)
    package.write_text("VALUE = 17\n")
    monkeypatch.chdir(engine)
    monkeypatch.delenv("DINKSTER_LIBRARY_ROOT", raising=False)
    runtime = engine / "dinkster-library"
    working = engine / "working/source.txt"
    if location == "empty":
        monkeypatch.setenv("DINKSTER_LIBRARY_ROOT", "")
        working.parent.mkdir()
        working.write_text("working source\n")
        monkeypatch.chdir(working.parent)
        assert working.relative_to(engine).as_posix() in source_files(engine)
    elif location != "default":
        runtime = (
            tmp_path / "external-library" if location == "outside" else engine / "data/library"
        )
        monkeypatch.setenv(
            "DINKSTER_LIBRARY_ROOT",
            "data/library" if location == "relative" else str(runtime),
        )
        ordinary = engine / "dinkster-library/source.txt"
        ordinary.parent.mkdir()
        ordinary.write_text("ordinary source\n")
    selection = development_selection(engine, (), ())
    if location == "default":
        selection["sources"][0]["path"] = "."

    if location != "empty":
        runtime.mkdir(parents=True)
        (runtime / ("engine-lifetime-" + "a" * 32 + ".lock")).write_bytes(b"runtime")
    verify_development_sources(selection)
    store = tmp_path / "store"
    store.mkdir()
    with captured_development_sources(selection, store) as (captured, _, _):
        if location == "empty":
            assert (captured / working.relative_to(engine)).read_text() == "working source\n"
        elif runtime.is_relative_to(engine):
            assert not (captured / runtime.relative_to(engine)).exists()
        if location not in {"default", "empty"}:
            assert (captured / "dinkster-library/source.txt").read_text() == "ordinary source\n"
        assert (captured / package.relative_to(engine)).read_text() == "VALUE = 17\n"

    package.write_text("VALUE = 29\n")
    with pytest.raises(EnvironmentError, match="development source changed after planning"):
        verify_development_sources(selection)


@pytest.mark.parametrize("mode", ["captured", "live", "contributor", "git"])
def test_development_inference_override_runs_selected_library_but_ordinary_install_refuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    mode: str,
    request: pytest.FixtureRequest,
) -> None:
    """Developers can run their local inference version without loosening ordinary installs."""
    from dinkster_supervisor.environment_development import (
        captured_development_sources,
        development_selection,
        install_live_sources,
    )
    from dinkster_supervisor.environment_local import (
        DEFAULT_VARIANTS,
        local_selection,
        prepare_local,
    )
    from dinkster_supervisor.environment_state import content_digest

    index, source, library, pack, store = (
        tmp_path / name for name in ("index", "engine", "inference", "pack", "wheel store")
    )
    for path in (index, source, library, pack, store):
        path.mkdir()
    _wheel(index, "fixture_base", "1.0", 37)
    _wheel(index, "fixture_tool", "1.0", 59)
    _wheel(index, "dinkster_inference", "0.1.1", 11)
    universal_index = tmp_path / "universal-index"
    shutil.copytree(index, universal_index)
    _wheel(
        universal_index,
        "fixture_base",
        "1.0",
        37,
        metadata_headers="Requires-Dist: fixture-toolkit[accelerator]==1.0\n",
    )
    _wheel(
        universal_index,
        "fixture_toolkit",
        "1.0",
        41,
        metadata_headers=(
            'Provides-Extra: accelerator\nRequires-Dist: fixture-gpu==1.0; extra == "accelerator"\n'
        ),
    )
    _wheel(universal_index, "fixture_gpu", "1.0", 43)
    live = mode in {"live", "contributor"}
    contributor = mode == "contributor"
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("UV_FIND_LINKS", str(index))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    build_system = '\n[build-system]\nrequires=["hatchling"]\nbuild-backend="hatchling.build"\n'

    def project(path: Path, name: str, version: str, extra: str = "") -> None:
        module = name.replace("-", "_")
        (path / module).mkdir(parents=True)
        (path / module / "__init__.py").write_text("VALUE = 83\n")
        (path / "pyproject.toml").write_text(
            f'[project]\nname="{name}"\nversion="{version}"\nrequires-python=">=3.12"\n'
            + extra
            + build_system
        )

    project(
        source,
        "dinkster",
        "1.0",
        'dependencies=["dinkster-inference==0.1.1"]\n'
        "[project.optional-dependencies]\ninference=[]\n"
        '[dependency-groups]\nengine-base=["fixture-base==1.0"]\ndev=["fixture-tool==1.0"]\n'
        '[tool.uv.workspace]\nmembers=["packages/*"]\n',
    )
    for name in ("dinkster-api", "dinkster-engine", "dinkster-supervisor", "dinkster-workers"):
        project(source / "packages" / name, name, "1.0")
    boundary = source / "packages/dinkster-workers/src/dinkster_workers/boundary.py"
    boundary.parent.mkdir(parents=True)
    boundary.write_text("PROTOCOL_VERSION = 1\n")
    monkeypatch.setenv("UV_FIND_LINKS", str(universal_index))
    subprocess.run(["uv", "lock", "--offline"], cwd=source, check=True, capture_output=True)
    monkeypatch.setenv("UV_FIND_LINKS", str(index))
    lock = source / "uv.lock"
    # Retain universal wheel metadata while selecting the CPU-only fixture index.
    locked = lock.read_text().replace(
        f'registry = "{universal_index.as_posix()}"', f'registry = "{index.as_posix()}"'
    )
    for wheel in universal_index.glob("*.whl"):
        locked = locked.replace(
            f'path = "{wheel.as_posix()}"',
            f'path = "{wheel.as_posix()}", hash = "{content_digest(wheel)}"',
        )
    lock.write_text(locked)
    project(library, "dinkster-inference", "0.1.2.dev3")
    (pack / "dinkster-pack.toml").write_text('[pack]\nname="example"\n')
    variant = {"win32": "win-cpu", "darwin": "mac-arm64"}.get(sys.platform, "linux-cpu")
    selection = local_selection(source, variant, DEFAULT_VARIANTS, Path(sys.executable))
    selection["packages"] = ["fixture-base"]
    validation = source / ".evidence-source/packages"
    validation.mkdir(parents=True)
    (validation / "not-engine-source.py").write_text("raise RuntimeError('validation only')\n")
    if os.name != "nt":
        (validation / "dinkster-inference-torch").symlink_to(library, target_is_directory=True)
    selected_library = library
    git_origins = None
    acquisition = server = commit = None
    if mode == "git":
        from contextlib import ExitStack
        from types import SimpleNamespace

        import pygit2
        from dinkster_supervisor.environment_development import acquired_development_sources

        server = request.getfixturevalue("git_server")
        repository = pygit2.Repository(server["root"] / "source.git")
        tree = pygit2.Index()
        for path in library.rglob("*"):
            if path.is_file():
                payload = b"VALUE = 173\n" if path.name == "__init__.py" else path.read_bytes()
                tree.add(
                    pygit2.IndexEntry(
                        path.relative_to(library).as_posix(),
                        repository.create_blob(payload),
                        pygit2.enums.FileMode.BLOB,
                    )
                )
        signature = pygit2.Signature("Fixture", "fixture@example.invalid")
        commit = str(
            repository.create_commit(
                "refs/heads/inference-capture",
                signature,
                signature,
                "inference capture",
                tree.write_tree(repository),
                [],
            )
        )
        repository.free()
        acquisition = ExitStack()
        request.addfinalizer(acquisition.close)
        with monkeypatch.context() as no_git:
            no_git.setenv("PATH", "")
            acquired = acquisition.enter_context(
                acquired_development_sources(
                    SimpleNamespace(
                        source=source,
                        pack_source=[pack],
                        library_source=[],
                        inference=f"{server['url']}#ref={commit}",
                    )
                )
            )
        selected_library = acquired.library_source[0]
        git_origins = acquired.git_origins
    selection["development"] = development_selection(
        source,
        () if contributor else (pack,),
        (selected_library,),
        git_origins=git_origins,
        live_engine=mode == "live",
        live_libraries=(library,) if live else (),
        contributor=contributor,
    )
    with captured_development_sources(selection["development"], store) as (engine, _, wheels):
        assert not (engine / ".evidence-source").exists()
        inputs = prepare_local(engine, selection, store, library_wheels=wheels)
        constraints = inputs["constraints"]
        generation = tmp_path / "generation"
        python = prepare_engine_interpreter(
            generation,
            store=store,
            base=inputs["base"],
            constraints=constraints,
        )
        output = subprocess.check_output(
            [str(python), "-I", "-c", "import dinkster_inference; print(dinkster_inference.VALUE)"],
            text=True,
        )
        assert output.strip() == ("173" if mode == "git" else "83")
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                "import importlib.util; assert importlib.util.find_spec('fixture_gpu') is None",
            ],
            check=True,
        )
        tool = subprocess.run(
            [str(python), "-I", "-c", "import fixture_tool; print(fixture_tool.VALUE)"],
            capture_output=True,
            text=True,
        )
        if contributor:
            assert tool.returncode == 0 and tool.stdout.strip() == "59"
            without_tools = {
                **selection,
                "development": {**selection["development"], "contributor": False},
            }
            other = prepare_local(engine, without_tools, store, library_wheels=wheels)
            other_python = prepare_engine_interpreter(
                tmp_path / "other-generation",
                store=store,
                base=inputs["base"],
                constraints=other["constraints"],
            )
            subprocess.run(
                [
                    str(other_python),
                    "-I",
                    "-c",
                    "import importlib.util; "
                    "assert importlib.util.find_spec('fixture_tool') is None",
                ],
                check=True,
            )
            assert subprocess.check_output(tool.args, text=True).strip() == "59"
        else:
            assert tool.returncode != 0 and "No module named" in tool.stderr
        install_live_sources(generation, selection["development"])
        (library / "dinkster_inference/__init__.py").write_text("VALUE = 149\n")
        (source / "dinkster/__init__.py").write_text("VALUE = 257\n")
        output = subprocess.check_output(
            [
                str(python),
                "-I",
                "-B",
                "-c",
                "import dinkster, dinkster_inference; "
                "print(dinkster.VALUE, dinkster_inference.VALUE)",
            ],
            text=True,
        )
        assert output.strip() == ("257 149" if live else "83 173" if mode == "git" else "83 83")
        assert "dinkster-inference==0.1.2.dev3" in constraints.read_text()
        notice = capsys.readouterr().err
        assert "overrides dinkster-inference pin 0.1.1 with local version 0.1.2.dev3" in notice
        if mode == "captured":
            _wheel(index, "dinkster_inference", "0.1.3", 97)
            explicit = {
                **selection,
                "inference": {"version": "0.1.3", "requested": "0.1.3", "fallback": False},
            }
            selected = prepare_local(engine, explicit, store)
            selected_python = prepare_engine_interpreter(
                tmp_path / "selected-generation",
                store=store,
                base=selected["base"],
                constraints=selected["constraints"],
            )
            assert (
                subprocess.check_output(
                    [
                        str(selected_python),
                        "-I",
                        "-c",
                        "import dinkster_inference as i; print(i.VALUE)",
                    ],
                    text=True,
                ).strip()
                == "97"
            )
            manifest = json.loads(
                (
                    object_path(store / "engines", selected["engine_release"])
                    / "release-manifest.json"
                ).read_text()
            )
            assert manifest["inference"] == explicit["inference"]
            assert "dinkster-inference==0.1.3" in selected["constraints"].read_text()
        ordinary = {key: value for key, value in selection.items() if key != "development"}
        with pytest.raises(EnvironmentError, match="No solution found"):
            prepare_local(engine, ordinary, store, library_wheels=wheels)
    assert content_digest(source / "uv.lock") == selection["lockDigest"]
    if mode == "git":
        from dinkster_supervisor.environment_history import history, prepare_entry, publish_entry
        from dinkster_supervisor.environment_restore import restore_entry
        from dinkster_supervisor.environment_state import Journal

        assert acquisition is not None and server is not None and commit is not None
        root = tmp_path / "recovery-project"
        build_generation(root=root, number=1, store=store, **inputs)
        (root / "store").write_text(str(store))
        (root / "environment.json").write_text(json.dumps({"format": "dinkster.project/1"}))
        set_current(root, 1)
        first = prepare_entry(root, root / "builds/1", operation="1", reason="setup")
        publish_entry(root, first)
        Journal("setup", None, 1, "complete", history_entry=first).write(root / "journal/1.json")
        acquisition.close()
        assert not selected_library.exists()
        shutil.rmtree(source)
        shutil.rmtree(library)
        shutil.rmtree(index)
        monkeypatch.delenv("UV_FIND_LINKS")
        shutil.rmtree(root / "builds/1/python")
        (server["root"] / "source.git").rename(server["root"] / "unavailable.git")
        try:
            restored = restore_entry(root, 1, apply=True)
        finally:
            (server["root"] / "unavailable.git").rename(server["root"] / "source.git")
        assert restored["exact"] is True
        rebuilt = root / "builds" / str(restored["current"])
        assert (
            subprocess.check_output(
                [
                    str(interpreter(rebuilt)),
                    "-I",
                    "-c",
                    "import dinkster_inference; print(dinkster_inference.VALUE)",
                ],
                text=True,
            ).strip()
            == "173"
        )
        assert history(root)[-1]["snapshot"] == first["snapshot"]
        manifest = json.loads((rebuilt / "engine-manifest.json").read_text())
        origin = next(row for row in manifest["development"]["sources"] if row["kind"] == "library")
        assert origin["git"]["commit"] == commit
        assert origin["git"]["contentDigest"] == origin["contentDigest"]


def test_pack_lock_resolution_does_not_expand_wheel_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_workers.pack_lock import resolve_pack_lock

    store = tmp_path / ("x" * max(1, 200 - len(str(tmp_path)) - 1))
    generation = tmp_path / "generation"
    generation.mkdir()
    constraints = generation / "constraints.txt"
    constraints.write_text(
        "\n".join(f"fixture-{number}==1.0 --hash=sha256:{number:064x}" for number in range(500))
        + "\n"
    )
    links = [store / "wheels" / f"{number:064x}" for number in range(500)]

    def captured(command, **kwargs):
        assert len(subprocess.list2cmdline(command).encode("utf-16-le")) // 2 < 2048
        source = Path(command[command.index("--no-config") + 1]).read_text()
        assert all(f"--find-links {path.as_uri()}\n" in source for path in links)
        assert "--no-index" in command
        raise RuntimeError("command inspected")

    monkeypatch.setattr(subprocess, "run", captured)
    with pytest.raises(RuntimeError, match="command inspected"):
        resolve_pack_lock(
            pack="fixture",
            variant="win-cpu",
            requirements=["fixture-0==1.0"],
            python=interpreter(generation),
            constraints=constraints,
            find_links=links,
        )


def test_local_pack_locks_resolve_helpers_only_from_each_recorded_registry(tmp_path: Path) -> None:
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from dinkster_registry import LockedPack, Lockfile, build_artifact
    from dinkster_workers.pack_lock import PackLock
    from test_installer import write_pack

    from dinkster.generation_packs import prepare_pack_locks

    generation = tmp_path / "generation"
    generation.mkdir()
    (generation / "constraints.txt").write_text("")
    entries, artifacts, servers = [], {}, []
    try:
        for name, version in (("first", "1.0"), ("second", "2.0")):
            wheels = tmp_path / name
            wheels.mkdir()
            helper, digest = _wheel(wheels, "registry_helper", version, 73)
            index = wheels / "static/linux-cpu/simple/registry-helper"
            index.mkdir(parents=True)
            (index / "index.html").write_text(
                f'<a href="/{helper.name}#sha256={digest}">{helper.name}</a>'
            )
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(wheels))
            )
            servers.append(server)
            Thread(target=server.serve_forever, daemon=True).start()
            source = write_pack(tmp_path / f"source-{name}", name)
            manifest = source / "dinkster-pack.toml"
            manifest.write_text(
                manifest.read_text().replace(
                    "[pack.entry]", 'requires = ["registry-helper>=1"]\n[pack.entry]'
                )
            )
            archive = tmp_path / f"{name}.zip"
            identity = build_artifact(source, archive)
            entries.append(
                LockedPack(
                    name,
                    "0.1.0",
                    identity,
                    "",
                    (name,),
                    f"registry:http://127.0.0.1:{server.server_port}",
                )
            )
            artifacts[name] = archive
        paths = prepare_pack_locks(
            generation, Lockfile.of(entries), artifacts, tmp_path / "locks", variant="linux-cpu"
        )
        locks = [PackLock.from_json(path.read_text()) for path in paths]
        assert {
            lock.pack: [(package.name, package.version) for package in lock.packages]
            for lock in locks
        } == {"first": [("registry-helper", "1.0")], "second": [("registry-helper", "2.0")]}
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def _standalone_tree(root: Path) -> None:
    source = Path(sys.base_prefix)
    if os.name == "nt":
        root.mkdir(parents=True)
        for path in source.iterdir():
            if path.suffix in {".exe", ".dll"}:
                shutil.copy2(path, root / path.name)
        shutil.copytree(source / "DLLs", root / "DLLs")
        shutil.copytree(
            source / "Lib", root / "Lib", ignore=shutil.ignore_patterns("site-packages")
        )
    else:
        (root / "bin").mkdir(parents=True)
        shutil.copy2(Path(sys.executable).resolve(), root / "bin/python3")
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        shutil.copytree(
            Path(sysconfig.get_path("stdlib")),
            root / "lib" / version,
            ignore=shutil.ignore_patterns("site-packages", "__pycache__"),
        )
        library = sysconfig.get_config_var("LDLIBRARY")
        if library:
            path = Path(sysconfig.get_config_var("LIBDIR")) / library
            if path.is_file():
                shutil.copy2(path.resolve(), root / "lib" / path.name)


def _workspace_tree(root: Path) -> Path:
    _standalone_tree(root)
    site = Path(
        subprocess.check_output(
            [
                str(interpreter(root.parent)),
                "-I",
                "-B",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    site.mkdir(parents=True, exist_ok=True)
    (site / "fixture.pth").write_text(
        "\n".join(str(Path(path).resolve()) for path in sys.path if path) + "\n"
    )
    return site


def _assert_shared(first: Path, second: Path) -> None:
    if first.samefile(second):
        return
    if sys.platform == "linux":
        import fcntl

        extents = []
        for path in (first, second):
            # FIEMAP with SYNC: one extent suffices to distinguish clones from plain copies.
            mapping = bytearray(struct.pack("=QQIIII", 0, 2**64 - 1, 1, 0, 1, 0) + bytes(56))
            with path.open("rb") as handle:
                fcntl.ioctl(handle.fileno(), 0xC020660B, mapping, True)
            assert struct.unpack_from("=I", mapping, 20)[0] == 1
            physical = struct.unpack_from("=Q", mapping, 40)[0]
            flags = struct.unpack_from("=I", mapping, 72)[0]
            assert physical > 0 and flags & 0x2000, "expected a shared CoW extent"
            extents.append(physical)
        assert extents[0] == extents[1]
    elif sys.platform == "darwin":
        import ctypes

        getattrlist = ctypes.CDLL(None, use_errno=True).getattrlist
        getattrlist.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_ulong,
        ]
        getattrlist.restype = ctypes.c_int
        # ATTR_CMNEXT_CLONEID identifies the shared APFS data stream, not its inode.
        attributes = ctypes.create_string_buffer(struct.pack("=HHIIIII", 5, 0, 0, 0, 0, 0, 0x100))
        clones = []
        for path in (first, second):
            result = ctypes.create_string_buffer(12)
            assert getattrlist(os.fsencode(path), attributes, result, len(result), 0x20) == 0
            length, clone = struct.unpack("=IQ", result.raw)
            assert length == 12 and clone > 0, "expected a shared APFS data stream"
            clones.append(clone)
        assert first.stat().st_dev == second.stat().st_dev and clones[0] == clones[1]
    else:
        pytest.fail("expected shared inode, Linux CoW extents or APFS data stream")


@pytest.mark.parametrize("provisioner", ["current", "cached-without-acquire", "without-acquire"])
def test_public_setup_acquires_pack_wheel_absent_from_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provisioner: str
) -> None:
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from dinkster_workers import pack_environment
    from dinkster_workers.boundary import PROTOCOL_VERSION
    from dinkster_workers.pack_environment import venv_python
    from dinkster_workers.pack_lock import LockedDistribution, LockedWheel, PackLock
    from test_environment_cli import _run
    from test_environment_runtime import free_port

    from tests.fixtures.environments import build as publisher

    original = publisher.standalone_tree
    encode = publisher.canonical_json

    def canonical_json(document: dict) -> bytes:
        if "workerProtocol" in document:
            document["workerProtocol"] = PROTOCOL_VERSION
        return encode(document)

    def standalone(root: Path) -> None:
        original(root)
        python = root / ("python.exe" if os.name == "nt" else "bin/python3")
        site = Path(
            subprocess.check_output(
                [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True,
            ).strip()
        )
        site.mkdir(parents=True, exist_ok=True)
        (site / "fixture.pth").write_text(
            "\n".join(str(Path(path).resolve()) for path in sys.path if path) + "\n"
        )
        if provisioner != "current":
            target = site / "dinkster_workers"
            shutil.copytree(
                Path(pack_environment.__file__).parent,
                target,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            module = target / "pack_environment.py"
            text = module.read_text()
            start = text.index("choices=(")
            end = text.index(")", start)
            choices = text[start:end]
            assert '"acquire", ' in choices
            module.write_text(text[:start] + choices.replace('"acquire", ', "") + text[end:])

    monkeypatch.setattr(publisher, "standalone_tree", standalone)
    monkeypatch.setattr(publisher, "canonical_json", canonical_json)
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    fixture = publisher.build(tmp_path / "release", "fixture-cpu", free_port())
    mirror = Path(fixture["mirror"])
    index = tmp_path / "pypi"
    index.mkdir()
    wheel, sha = _wheel(index, "fixture_flatbuffers", "25.12.19", 73)
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(index))
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    root, store = Path(fixture["root"]), Path(fixture["store"])
    if provisioner == "cached-without-acquire":
        cache = store / "wheels" / sha / wheel.name
        cache.parent.mkdir(parents=True)
        shutil.copyfile(wheel, cache)
    try:
        channel_path = mirror / "channels/nightly.json"
        channel = read_channel(channel_path)
        release = mirror / "engine" / channel["engine"]["release"][7:]
        lock_path = release / "example-1.0-fixture-cpu.pack-lock.json"
        PackLock(
            "example",
            "fixture-cpu",
            ">=3.12",
            ("fixture-flatbuffers==25.12.19",),
            (),
            (
                LockedDistribution(
                    "fixture-flatbuffers",
                    "25.12.19",
                    (
                        LockedWheel(
                            wheel.name,
                            wheel.stat().st_size,
                            sha,
                            f"http://127.0.0.1:{server.server_port}/{wheel.name}",
                        ),
                    ),
                ),
            ),
        ).write(lock_path)
        manifest = json.loads((release / "release-manifest.json").read_bytes())
        manifest["artifacts"].append(publisher.artifact(lock_path.name, lock_path.read_bytes()))
        assert wheel.name not in {row["name"] for row in manifest["artifacts"]}
        data = publisher.canonical_json(manifest) + b"\n"
        (release / "release-manifest.json").write_bytes(data)
        identity = hashlib.sha256(data).hexdigest()
        release.rename(release.parent / identity)
        channel["engine"]["release"] = "sha256:" + identity
        channel["engine"]["locations"][0]["path"] = f"engine/{identity}/release-manifest.json"
        channel_path.write_bytes(channel_json(channel))
        # Windows setup took 24s and was still starting at 30s; allow composite-work margin.
        code, result = _run(
            root,
            *fixture["commands"]["setup"][5:],
            "--pack-lock",
            str(release.parent / identity / lock_path.name),
            "--inference-pack",
            "example=isolated",
            "--yes",
            timeout=120,
        )
        if provisioner == "without-acquire":
            assert code == 1, result
            assert "selected engine cannot acquire missing pack wheels" in result["error"]
            assert result["current"] is None
            assert not (root / "builds/1").exists()
            return
        assert code == 0, result
        assert result["current"] == 1
        from dinkster_supervisor.environment_state import Generation

        assert Generation.read(root / "builds/1/build.json").isolated_inference_packs == (
            "example",
        )
        assert (
            object_path(store / "wheels", "sha256:" + sha) / wheel.name
        ).read_bytes() == wheel.read_bytes()
        python = venv_python(root / "builds/1/packs/example")
        assert (
            subprocess.check_output(
                [str(python), "-c", "import fixture_flatbuffers; print(fixture_flatbuffers.VALUE)"],
                text=True,
            ).strip()
            == "73"
        )
    finally:
        _run(root, "stop", "--yes")
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize(
    "problem",
    [
        None,
        "update",
        "catalog-failure",
        "restore",
        "extra",
        "acquire",
        "missing",
        "variant",
        "wheel",
        "custom",
        "repair",
        "repair-extra",
        "repair-missing",
        "move",
        "move-interrupted",
        "move-running-interrupted",
        "move-cross-volume-plain",
        "move-cross-volume-aliases",
        "move-cross-volume-cached-aliases",
        "move-cross-volume-missing-resource",
        "move-cross-volume-corrupt-wheel-cache",
    ],
)
def test_generation_requires_dependency_locks_for_the_complete_admitted_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    problem: str | None,
) -> None:
    from dinkster_registry import LockedPack, Lockfile, build_artifact
    from dinkster_workers import load_manifest
    from dinkster_workers.boundary import PROTOCOL_VERSION
    from dinkster_workers.catalog import read_catalog
    from dinkster_workers.pack_environment import venv_python
    from dinkster_workers.pack_lock import LockedDistribution, LockedWheel, PackLock
    from test_doctor import HEALTHY_MANIFEST, HEALTHY_NODES

    root, store = tmp_path / "project", tmp_path / "store"
    root.mkdir()
    base = store / "bases" / ("a" * 64) / "python"
    _standalone_tree(base)
    cross_volume = problem is not None and problem.startswith("move-cross-volume-")
    aliases = problem in {"move-cross-volume-aliases", "move-cross-volume-cached-aliases"}
    executable = Path("python.exe") if os.name == "nt" else Path("bin/python3")
    if cross_volume:
        request.addfinalizer(partial(shutil.rmtree, tmp_path, ignore_errors=True))
        resources = base / "share" / "fixture"
        resources.mkdir(parents=True)
        (resources / "resource.txt").write_bytes(b"sealed non-startup resource")
    if aliases:
        try:
            (base / "executable-alias").symlink_to(executable)
            (base / "resource-alias").symlink_to(Path("share/fixture/resource.txt"))
            (base / "directory-alias").symlink_to(Path("share/fixture"), target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"internal interpreter aliases require symlink support: {exc}")
    site = Path(
        subprocess.check_output(
            [
                str(interpreter(base.parent)),
                "-B",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    site.mkdir(parents=True, exist_ok=True)
    (site / "fixture.pth").write_text(
        "\n".join(str(Path(path).resolve()) for path in sys.path if path) + "\n"
    )
    wheels = store / "wheels"
    wheels.mkdir()
    _, sha = _wheel(wheels, "stable_fixture", "1.0", 40)
    constraints = tmp_path / "constraints.txt"
    constraints.write_text(f"stable-fixture==1.0 --hash=sha256:{sha}\n")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    entries, locks = [], []
    wheel_sha: str | None = None
    variant = (
        "studio-cuda" if problem == "custom" else "win-cpu" if os.name == "nt" else "linux-cpu"
    )
    for name in ("healthy", "other"):
        source = tmp_path / name
        source.mkdir()
        manifest_text = (
            HEALTHY_MANIFEST.replace("healthy-nodes", "healthy")
            .replace('publisher = "dinkster"\n', "")
            .replace("healthy", name)
        )
        if problem == "custom":
            manifest_text = manifest_text.replace("numpy>=1.26", "stable-fixture>=1")
            if name == "healthy":
                manifest_text = manifest_text.replace('requires = ["stable-fixture>=1"]', "")
                manifest_text += (
                    '\n[pack.extra-requires]\ncpu = ["stable-fixture>=1"]\n'
                    'cuda = ["unavailable-cuda-fixture>=1"]\n'
                )
        (source / "dinkster-pack.toml").write_text(manifest_text)
        nodes = HEALTHY_NODES.replace("healthy", name)
        if problem == "catalog-failure":
            nodes = f"raise RuntimeError('{name} catalog refused')\n" + nodes
        (source / f"{name}_nodes.py").write_text(nodes)
        archive = artifacts / "staging.zip"
        identity = build_artifact(source, archive)
        archive.rename(artifacts / f"{identity.removeprefix('blake3:')}.zip")
        entries.append(
            LockedPack(
                name, "1.0.0", identity, "registry" if problem == "restore" else "local", (name,)
            )
        )
        if name == "healthy" or problem != "missing":
            path = tmp_path / f"{name}-1.0.0-{variant}.pack-lock.json"
            locked_variant = (
                "wrong-variant" if problem == "variant" and name == "other" else variant
            )
            packages = ()
            if problem in {"wheel", "extra", "acquire"} and name == "other":
                wheel, wheel_sha = _wheel(
                    wheels if problem == "extra" else tmp_path,
                    "unavailable_extra",
                    "1.0",
                    73,
                    metadata_headers="Requires-Dist: stable-fixture>=1\n"
                    if problem == "acquire"
                    else "",
                )
                packages = (
                    LockedDistribution(
                        "unavailable-extra",
                        "1.0",
                        (LockedWheel(wheel.name, wheel.stat().st_size, wheel_sha, wheel.as_uri()),),
                    ),
                )
            if problem == "acquire" and name == "other":
                shared, shared_sha = _wheel(tmp_path, "stable_fixture", "0.9", 19)
                packages += (
                    LockedDistribution(
                        "stable-fixture",
                        "0.9",
                        (
                            LockedWheel(
                                shared.name, shared.stat().st_size, shared_sha, shared.as_uri()
                            ),
                        ),
                    ),
                )
            PackLock(name, locked_variant, ">=3.12", (), (), packages).write(path)
            locks.append(path)
    catalog = tmp_path / "official-packs.lock"
    catalog.write_text(Lockfile.of(entries).record_json())
    engine_manifest = {
        "format": "dinkster.engine/1",
        "version": "1.0.0",
        "commit": "d" * 40,
        "workerProtocol": PROTOCOL_VERSION,
        "capabilities": ["bound-endpoint/1", "library-helper/1", "library-move-health/2"],
        "libraryApi": 1,
        "artifacts": [
            {
                "name": "constraints.txt",
                "size": constraints.stat().st_size,
                "sha256": hashlib.sha256(constraints.read_bytes()).hexdigest(),
            }
        ],
    }
    manifest_bytes = json.dumps(engine_manifest).encode()
    engine_release = "sha256:" + hashlib.sha256(manifest_bytes).hexdigest()
    engine_cache = object_path(store / "engines", engine_release)
    engine_cache.mkdir(parents=True)
    (engine_cache / "release-manifest.json").write_bytes(manifest_bytes)
    previous = None
    prior_generation = None
    number = 1
    if problem in {"update", "catalog-failure"}:
        previous = root / "builds/1"
        prior_generation = build_generation(
            root=root,
            number=1,
            store=store,
            base="sha256:" + "a" * 64,
            engine_version="1.0.0",
            engine_release=engine_release,
            constraints=constraints,
            variant=variant,
            worker_protocol=PROTOCOL_VERSION,
        )
        assert not (previous / "packs").exists()
        set_current(root, 1)
        number = 2
    invoke = partial(
        build_generation,
        root=root,
        number=number,
        store=store,
        base="sha256:" + "a" * 64,
        engine_version="1.0.0",
        engine_release=engine_release,
        constraints=constraints,
        variant=variant,
        worker_protocol=PROTOCOL_VERSION,
        in_process_packs=("healthy",),
        isolated_inference_packs=("other",),
        pack_locks=tuple(locks),
        own_environment_size=1000,
        catalog_lock=catalog,
        artifacts=artifacts,
        source_generation=previous,
    )
    if problem == "acquire":
        with pytest.raises(EnvironmentError, match="offline pack wheel missing or corrupt"):
            invoke()
        assert not (root / "builds/1").exists()
        invoke = partial(invoke, acquire_pack_wheels=True)
    if problem == "catalog-failure":
        assert previous is not None
        assert prior_generation is not None
        metadata = (previous / "build.json").read_bytes()
        with pytest.raises(EnvironmentError, match="pack catalog preparation failed") as error:
            invoke()
        for name in ("healthy", "other"):
            assert f"{name} catalog refused" in str(error.value)
        assert read_current(root) == 1
        assert (previous / "build.json").read_bytes() == metadata
        assert prior_generation.drift(previous) == ()
        assert not (root / "builds/2").exists()
        return
    custom = None
    if problem == "custom":
        from dinkster_supervisor.environment_custom import prepare_custom_pack_locks
        from dinkster_supervisor.environment_state import write_document

        custom = {
            "source": "user-defined",
            "variant": variant,
            "workerProtocol": PROTOCOL_VERSION,
            "localBuild": {"extrasIndex": "https://pypi.org/simple"},
        }
        write_document(base.parent / "manifest.json", custom)
        monkeypatch.setenv("UV_OFFLINE", "1")
        monkeypatch.setenv("DINKSTER_ACCELERATOR", "cpu")
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        shutil.copytree(base, scratch / "python", copy_function=os.link)
        shutil.copyfile(constraints, scratch / "constraints.txt")
        (scratch / "dinkster.py").write_text(
            "raise RuntimeError('custom pack preparation imported the working directory')\n"
        )
        resolved = prepare_custom_pack_locks(
            scratch,
            store=store,
            base=custom,
            catalog_lock=catalog,
            artifacts=artifacts,
            output=tmp_path / "custom-locks",
        )
        assert sorted(path.name for path in scratch.iterdir()) == [
            "constraints.txt",
            "dinkster.py",
            "python",
        ]
        invoke = partial(invoke, pack_locks=resolved)
    repairs = {"repair", "repair-extra", "repair-missing"}
    moves = {
        "move",
        "move-interrupted",
        "move-running-interrupted",
        "move-cross-volume-plain",
        "move-cross-volume-aliases",
        "move-cross-volume-cached-aliases",
        "move-cross-volume-missing-resource",
        "move-cross-volume-corrupt-wheel-cache",
    }
    if (
        problem is not None
        and problem not in {"update", "restore", "extra", "custom", "acquire"} | repairs | moves
    ):
        message = {
            "missing": "selected packs have no dependency lock: other",
            "variant": "variant wrong-variant does not match",
            "wheel": "offline pack wheel missing or corrupt",
        }[problem]
        with pytest.raises(EnvironmentError, match=message):
            invoke()
        assert not (root / "builds/1").exists()
    else:
        generation = invoke()
        target = root / "builds" / str(number)
        assert generation.drift(target) == ()
        assert generation.isolated_inference_packs == ("other",)
        assert {
            f"{entry.artifact_digest[7:]}.zip": pack_archive_path(
                engine_cache / "artifacts", entry.artifact_digest
            ).read_bytes()
            for entry in entries
        } == {path.name: path.read_bytes() for path in artifacts.glob("*.zip")}
        if problem == "restore":
            from test_installer import _serve_artifacts, _static_indexes, _static_release

            retained = engine_cache / "artifacts"
            responses: dict[str, bytes] = {}
            releases = []
            wheel_urls = {}
            for entry in entries:
                filename = f"{entry.artifact_digest[7:]}.zip"
                data = (artifacts / filename).read_bytes()
                archive = pack_archive_path(retained, entry.artifact_digest)
                assert archive.read_bytes() == data
                archive.unlink()
                releases.append(_static_release(entry, data))
                wheel_urls[entry.pack] = (
                    f"/static/wheels/{hashlib.sha256(data).hexdigest()}/"
                    f"{entry.pack}-{entry.version}-py3-none-any.whl"
                )
                responses[wheel_urls[entry.pack]] = data
            responses.update(_static_indexes(releases))
            before = (target / "build.json").read_bytes()
            requests: list[tuple[str, str | None]] = []
            server = _serve_artifacts(responses, requests)
            try:
                monkeypatch.setenv("DINKSTER_REGISTRY", f"http://127.0.0.1:{server.server_port}")
                rebuilt = invoke(number=2, artifacts=retained, acquire_pack_sources=True)
                assert [path for path, _ in requests] == [
                    "/static/packs/index.json",
                    *(
                        path
                        for entry in entries
                        for path in (
                            f"/static/packs/{entry.pack}/index.json",
                            wheel_urls[entry.pack],
                        )
                    ),
                ]
                assert rebuilt.drift(root / "builds/2") == ()
                assert (root / "builds/2/dinkster.lock").read_bytes() == (
                    target / "dinkster.lock"
                ).read_bytes()
                assert (target / "build.json").read_bytes() == before
                assert read_current(root) is None
                entry = entries[0]
                pack_archive_path(retained, entry.artifact_digest).unlink()
                url = wheel_urls[entry.pack]
                responses[url] = b"x" * len(responses[url])
                with pytest.raises(EnvironmentError, match="target exact source restore refused"):
                    invoke(number=3, artifacts=retained, acquire_pack_sources=True)
                assert not (root / "builds/3").exists()
                assert (target / "build.json").read_bytes() == before
                assert rebuilt.drift(root / "builds/2") == ()
                assert read_current(root) is None
            finally:
                server.shutdown()
                server.server_close()
        assert not (target / "packs/healthy/bin").exists()
        assert venv_python(target / "packs/other").is_file()
        if problem == "acquire":
            assert (
                subprocess.check_output(
                    [
                        str(venv_python(target / "packs/other")),
                        "-I",
                        "-c",
                        "import stable_fixture, unavailable_extra; "
                        "print(stable_fixture.VALUE + unavailable_extra.VALUE)",
                    ],
                    text=True,
                ).strip()
                == "113"
            )
            incompatible = tmp_path / "incompatible.pack-lock.json"
            replace(PackLock.read(locks[-1]), requirements=("stable-fixture>=2",)).write(
                incompatible
            )
            with pytest.raises(EnvironmentError, match="does not satisfy the requirement"):
                invoke(number=2, pack_locks=(*locks[:-1], incompatible))
            assert not (root / "builds/2").exists()
            assert generation.drift(target) == ()
        if problem == "custom":
            assert json.loads((target / "base-manifest.json").read_text()) == custom
            assert json.loads((target / "dinkster.lock").read_text()) == json.loads(
                catalog.read_text()
            )
            set_current(root, 1)
            next(artifacts.glob("*.zip")).write_bytes(b"damaged selected archive")
            with pytest.raises(EnvironmentError, match="pack source staging refused"):
                invoke(number=2, source_generation=target)
            assert read_current(root) == 1
            assert not (root / "builds/2").exists()
            assert generation.drift(target) == ()
        for name in ("healthy", "other"):
            assert f"packs/{name}/pack-lock.json" in dict(generation.files)
            recorded = PackLock.read(target / "packs" / name / "pack-lock.json")
            assert recorded.variant == variant
            assert tuple(package.name for package in recorded.packages) == (
                ("stable-fixture",)
                if problem == "custom"
                else ("unavailable-extra", "stable-fixture")
                if problem == "acquire" and name == "other"
                else ("unavailable-extra",)
                if problem == "extra" and name == "other"
                else ()
            )
            manifest = load_manifest(target / "pack-sources" / name / "dinkster-pack.toml")
            prepared = read_catalog(manifest)
            assert prepared is not None
            assert set(prepared.schemas) == {f"{name}.doubler", f"{name}.tagger"}
        assert sum("dinkster-schema-catalog" in name for name, _ in generation.files) == 2
        if problem in moves:
            from dinkster_supervisor import environment_move, environment_stores
            from dinkster_supervisor.environment_runtime import (
                engine_assignments,
                start_engine,
                stop_engine,
            )
            from dinkster_supervisor.environment_state import (
                Generation,
                Journal,
                content_digest,
                write_document,
            )
            from test_environment_cli import _run

            monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user-data"))
            monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user-data"))
            model_home = tmp_path / "model-settings"
            model_home.mkdir()
            (model_home / "model-settings.json").write_text(
                json.dumps({"version": 1, "downloadLocation": None, "locations": []})
            )
            monkeypatch.setenv("DINKSTER_HOME", str(model_home))
            set_current(root, 1)
            (root / "store").write_text(str(store) + "\n")
            write_document(
                root / "environment.json",
                {
                    "format": "dinkster.project/1",
                    "channel": "nightly",
                    "variant": variant,
                    "mirrors": [str(tmp_path / "unavailable-mirror")],
                    "port": 3639,
                },
            )
            write_document(
                store / "projects.json", {"format": "dinkster.store/1", "projects": [str(root)]}
            )
            for cached in wheels.glob("*.whl"):
                directory = wheels / hashlib.sha256(cached.read_bytes()).hexdigest()
                directory.mkdir()
                cached.rename(directory / cached.name)
            (root / "library").mkdir()
            (root / "library/asset").write_bytes(b"preserve this project asset")
            (root / "environment-id").write_text("0123456789abcdef" * 2 + "\n")
            destination = tmp_path / "moved project"
            again = destination.parent / "moved again"
            target_store = store
            missing = Path("python/share/fixture/resource.txt")

            def wait_for_mounts(url: str) -> None:
                import time
                from urllib.request import urlopen

                # Every engine restart republishes background indexes after health readiness.
                deadline = time.monotonic() + 30
                while True:
                    with urlopen(f"{url}/api/mounts", timeout=5) as response:  # noqa: S310
                        mounts = {row["id"]: row for row in json.load(response)["mounts"]}
                    if all(row["state"] not in {"pending", "scanning"} for row in mounts.values()):
                        break
                    assert time.monotonic() < deadline, mounts
                    time.sleep(0.02)
                assert mounts["imports"]["state"] == mounts["output"]["state"] == "ready", mounts

            def move(source: Path, target: Path) -> None:
                if problem == "move-running-interrupted":
                    wait_for_mounts(str(running["url"]))
                if cross_volume:
                    plan = environment_move.plan_move(source, target, target_store)
                    assert plan.cross_volume == (source == root)
                    environment_move.execute_move(plan)
                else:
                    code, result = _run(source, "move", str(target), "--yes")
                    assert code == 0 and result["status"] == "applied", result
                if problem == "move-running-interrupted":
                    wait_for_mounts(str(running["url"]))
                if problem in {"move-running-interrupted", "move-cross-volume-plain"}:
                    from dinkster_assets.mounts import MountConfiguration
                    from dinkster_library import LibraryClient

                    with LibraryClient(target / "dinkster-library") as helper:
                        grants = MountConfiguration.load(helper)
                    assert sorted(grants.mounts, key=lambda mount: mount.id) == [
                        MountDef("external", external, "readwrite", priority=11),
                        MountDef("external-relative", relative_external, priority=13),
                        MountDef("imports", target / "dinkster-library/imports", "readwrite"),
                        MountDef("internal", target / "library", priority=7),
                        MountDef("output", target / "dinkster-library/output", "readwrite"),
                    ]
                    assert grants.output_mount == "output"
                    assert (external / "retained.txt").read_bytes() == b"external grant stays put"
                    assert (target / "library/asset").read_bytes() == b"preserve this project asset"

            if cross_volume:
                shm = Path("/dev/shm")
                if (
                    sys.platform == "linux"
                    and shm.is_dir()
                    and os.access(shm, os.W_OK)
                    and shm.stat().st_dev != tmp_path.stat().st_dev
                    and shutil.disk_usage(shm).free >= 2 * 1024**3
                ):
                    import tempfile

                    other_volume = Path(tempfile.mkdtemp(prefix="dinkster-xvol-", dir=shm))
                    request.addfinalizer(partial(shutil.rmtree, other_volume, ignore_errors=True))
                    destination = other_volume / "moved project"
                    again = other_volume / "moved again"
                    target_store = other_volume / "destination-store"
                else:
                    # Exercise volume-dependent branches when only one filesystem is writable.
                    def volume(path: Path) -> str:
                        return (
                            "1"
                            if path.resolve().is_relative_to(root)
                            or path.resolve().is_relative_to(store)
                            else "2"
                        )

                    monkeypatch.setattr(environment_move, "volume", volume)
                    monkeypatch.setattr(environment_stores, "volume", volume)
                    target_store = tmp_path / "destination-store"
                if problem == "move-cross-volume-plain":
                    label = "stable_fixture-1.0-py3-none-any"
                    transfer = tmp_path / "wheel-transfer"
                    (wheels / sha).rename(transfer)
                    source_wheel = object_path(wheels, "sha256:" + sha, label=label)
                    transfer.rename(source_wheel)
                    occupied = object_path(
                        target_store / "wheels", "sha256:" + "f" * 64, label=label
                    )
                    occupied.mkdir(parents=True)
                    (occupied / "retained.txt").write_bytes(b"different wheel with the same label")
                if problem in {
                    "move-cross-volume-cached-aliases",
                    "move-cross-volume-missing-resource",
                    "move-cross-volume-corrupt-wheel-cache",
                }:
                    for category in ("bases", "engines", "wheels"):
                        environment_move.copy_tree(store / category, target_store / category)
                if problem == "move-cross-volume-corrupt-wheel-cache":
                    warm = target_store.with_name("warm-cache-project")
                    warm.mkdir()
                    invoke(root=warm, store=target_store)
                    cached = next((target_store / "uv-cache").rglob("stable_fixture.py"))
                    cached.write_text("VALUE = 999\n")
                    assert cached.read_text() == "VALUE = 999\n"
                    assert (
                        next((root / "builds/1").rglob("stable_fixture.py")).read_text()
                        == "VALUE = 40\n"
                    )
                if problem == "move-cross-volume-missing-resource":
                    assert missing.as_posix() in dict(generation.files)
                    (target_store / "bases" / ("a" * 64) / missing).unlink()

                if problem == "move-cross-volume-missing-resource":
                    with pytest.raises(EnvironmentError):
                        move(root, destination)
                    assert read_current(root) == 1
                    assert generation.drift(root / "builds/1") == ()
                    assert (root / "library/asset").read_bytes() == b"preserve this project asset"
                    assert (
                        root / "builds/1" / missing
                    ).read_bytes() == b"sealed non-startup resource"
                    assert environment_move._reusable_target(destination)
                    assert all(
                        not Journal.read(path).incomplete
                        for path in (root / "journal").glob("*.json")
                    )
                    return
            assignments = None
            if problem in {"move-running-interrupted", "move-cross-volume-plain"}:
                from dinkster_assets import MountDef
                from dinkster_assets.mounts import MountConfiguration
                from dinkster_library import LibraryClient

                library = root / "dinkster-library"
                external = root.with_name(root.name + "-external")
                external.mkdir()
                (external / "retained.txt").write_bytes(b"external grant stays put")
                relative_external = tmp_path / "relative-shared"
                relative_external.mkdir()
                if problem == "move-cross-volume-plain":
                    # No engine starts before this move; publish as an earlier start would.
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "dinkster_library",
                            "--library",
                            str(library),
                            "--migrate-records",
                            "--engine",
                            "12" * 16,
                            "--engine-state",
                            str(tmp_path / "seed-engine-state"),
                        ],
                        check=True,
                        timeout=60,
                    )
                # Seeding must not create account preferences before an engine publishes them.
                seeding = dict(os.environ, DINKSTER_HOME=str(tmp_path / "seed-account"))
                # Engines add the default output and imports grants when they start.
                with LibraryClient(library, environment=seeding) as helper:
                    MountConfiguration.load(helper).save(
                        (
                            MountDef("external", external, "readwrite", priority=11),
                            MountDef("external-relative", relative_external, priority=13),
                            MountDef("internal", root / "library", priority=7),
                        )
                    )
            if problem == "move-running-interrupted":
                import time

                from test_environment_runtime import free_port

                for location in (root, destination, again):
                    for name in ("main", "spare"):
                        request.addfinalizer(partial(stop_engine, location, name, generation=1))
                start_engine(root, 1, "spare", free_port())
                stop_engine(root, "spare")
                started = time.time_ns()
                running = start_engine(root, 1, "main", free_port())
                wait_for_mounts(str(running["url"]))
                # Startup maintenance publishes diagnostics independently of engine readiness.
                deadline = time.monotonic() + 30
                while True:
                    attempt = root / "runtime/maintenance/cleanup"
                    observed = json.loads(attempt.read_bytes()) if attempt.exists() else {}
                    if observed.get("attemptedAt", 0) >= started and not observed.get("busy"):
                        break
                    assert time.monotonic() < deadline, observed
                    time.sleep(0.02)
                assignments = engine_assignments(root, 1)
                assert {row["name"]: row["running"] for row in assignments} == {
                    "main": True,
                    "spare": False,
                }
            before = {
                p.relative_to(root): content_digest(p)
                for p in root.rglob("*")
                if p.is_file()
                and not environment_move._retained_lock(p.name)
                and not (p.is_relative_to(root / "runtime") and p.name.endswith((".log", ".lock")))
            }
            for flags in ((), ("--plan",)):
                if cross_volume:
                    assert environment_move.plan_move(root, destination, target_store).cross_volume
                else:
                    code, planned = _run(root, "move", str(destination), *flags)
                    assert code == 0 and planned["status"] == "planned", planned
                assert not destination.exists()
                assert before == {
                    p.relative_to(root): content_digest(p)
                    for p in root.rglob("*")
                    if p.is_file()
                    and not environment_move._retained_lock(p.name)
                    and not (
                        p.is_relative_to(root / "runtime") and p.name.endswith((".log", ".lock"))
                    )
                }
            if problem in {"move-interrupted", "move-running-interrupted"}:
                script = """
import os, sys
from dinkster_supervisor import environment, environment_move
hook = sys.argv[3]
original = getattr(environment_move, hook)
def interrupt(*args, **kwargs):
    original(*args, **kwargs)
    os._exit(73)
setattr(environment_move, hook, interrupt)
sys.argv = ['dinkster-env', '--root', sys.argv[1], 'move', sys.argv[2], '--yes', '--json']
environment.main()
"""
                child = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        script,
                        str(root),
                        str(destination),
                        "start_engine" if assignments is not None else "_prepare",
                    ],
                    timeout=60,
                )
                assert child.returncode == 73
                assert (root / "library/asset").read_bytes() == b"preserve this project asset"
                code, stop_result = _run(root, "stop", "--engine", "spare", "--yes")
                assert code == 0, stop_result
                assert environment_move._reusable_target(destination)
                assert read_current(root) == 1
                if assignments is not None:
                    assert engine_assignments(root, 1) == assignments
                assert all(
                    not Journal.read(p).incomplete for p in (root / "journal").glob("*.json")
                )
            move(root, destination)
            assert (destination / "environment-id").read_text() == "0123456789abcdef" * 2 + "\n"
            assert read_current(destination) == 1 and read_current(root) is None
            if assignments is not None:
                assert engine_assignments(destination, 1) == assignments
            assert (destination / "library/asset").read_bytes() == b"preserve this project asset"
            moved_store = Path((destination / "store").read_text().strip())
            assert json.loads((moved_store / "projects.json").read_bytes())["projects"] == [
                str(destination)
            ]
            if moved_store != store:
                assert json.loads((store / "projects.json").read_bytes())["projects"] == []
            assert _run(destination, "doctor")[1]["status"] == "clean"
            assert "environment moved to" in _run(root, "start", "--yes")[1]["error"]
            moved_tree = destination / "builds/1"
            moved_record = Generation.read(moved_tree / "build.json")
            assert moved_record.drift(moved_tree) == ()
            assert moved_record.isolated_inference_packs == ("other",)
            if problem == "move-cross-volume-plain":
                resolved = object_path(moved_store / "wheels", "sha256:" + sha)
                assert resolved.name == "stable_fixture-1.0-py3-none-any--2"
                assert (
                    hashlib.sha256(
                        (resolved / "stable_fixture-1.0-py3-none-any.whl").read_bytes()
                    ).hexdigest()
                    == sha
                )
                retained = object_path(moved_store / "wheels", "sha256:" + "f" * 64)
                assert (
                    retained / "retained.txt"
                ).read_bytes() == b"different wheel with the same label"
            if cross_volume:
                moved_generation = Generation.read(moved_tree / "build.json")
                assert dict(moved_generation.files).keys() == dict(generation.files).keys()
                assert (
                    moved_tree / "python/share/fixture/resource.txt"
                ).read_bytes() == b"sealed non-startup resource"
            if aliases:
                for alias, original in (
                    ("executable-alias", executable.as_posix()),
                    ("resource-alias", "share/fixture/resource.txt"),
                    ("directory-alias/resource.txt", "share/fixture/resource.txt"),
                ):
                    retained = moved_tree / "python" / alias
                    assert not retained.is_symlink()
                    assert retained.read_bytes() == (moved_tree / "python" / original).read_bytes()
            assert (
                subprocess.check_output(
                    [
                        str(venv_python(moved_tree / "packs/other")),
                        "-c",
                        "import stable_fixture,sys; print(stable_fixture.VALUE); print(sys.prefix)",
                    ],
                    text=True,
                ).strip()
                == f"40\n{moved_tree / 'packs/other'}"
            )
            assert (
                f"home = {moved_tree / 'python' / ('' if os.name == 'nt' else 'bin')}"
                in (moved_tree / "packs/other/pyvenv.cfg").read_text()
            )
            _assert_shared(
                next(moved_tree.rglob("stable_fixture.py")),
                next((moved_store / "uv-cache").rglob("stable_fixture.py")),
            )
            move(destination, again)
            if assignments is not None:
                assert engine_assignments(again, 1) == assignments
            assert _run(again, "stop", "--yes")[0] == 0
            assert _run(again, "doctor")[1]["status"] == "clean"
            return
        if problem in repairs:
            from dinkster_supervisor.environment_state import write_document
            from test_environment_cli import _run

            monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user-data"))
            monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user-data"))
            legacy_files = {
                name: sha for name, sha in generation.files if not name.startswith("packs/")
            }
            if problem == "repair-extra":
                del legacy_files["pack-sources/other/other_nodes.py"]
            elif problem == "repair-missing":
                (target / "recorded.txt").write_bytes(b"retained input")
                from dinkster_supervisor.environment_state import content_digest

                legacy_files["recorded.txt"] = content_digest(target / "recorded.txt")
            replace(generation, files=tuple(sorted(legacy_files.items()))).write(
                target / "build.json"
            )
            set_current(root, number)
            (root / "store").write_text(str(store) + "\n")
            write_document(
                root / "environment.json",
                {
                    "format": "dinkster.project/1",
                    "channel": "nightly",
                    "variant": variant,
                    "mirrors": [str(tmp_path / "unavailable-mirror")],
                    "port": 3639,
                },
            )
            code, result = _run(root, "doctor", "--repair", "--yes")
            if problem == "repair":
                assert code == 0 and result["current"] == 2, result
                from dinkster_supervisor.environment_state import Generation

                repaired = Generation.read(root / "builds/2/build.json")
                assert repaired.drift(root / "builds/2") == ()
                assert repaired.isolated_inference_packs == ("other",)
                assert all(
                    f"packs/{name}/pack-lock.json" in dict(repaired.files)
                    for name in ("healthy", "other")
                )
                assert (
                    subprocess.check_output(
                        [
                            str(venv_python(root / "builds/2/packs/other")),
                            "-c",
                            "import stable_fixture, sys; "
                            "print(stable_fixture.VALUE); print(sys.prefix)",
                        ],
                        text=True,
                    ).strip()
                    == f"40\n{root / 'builds/2/packs/other'}"
                )
                for name in ("healthy", "other"):
                    manifest = load_manifest(
                        root / "builds/2/pack-sources" / name / "dinkster-pack.toml"
                    )
                    prepared = read_catalog(manifest)
                    assert prepared is not None
                    assert set(prepared.schemas) == {f"{name}.doubler", f"{name}.tagger"}
            else:
                assert code == 1 and "repaired file inventory differs" in result["error"], result
                assert read_current(root) == 1
                assert not (root / "builds/2").exists()
            return
        if problem == "extra":
            from dinkster_supervisor.environment_collection import store_collection_plan
            from dinkster_supervisor.environment_state import write_document

            (root / "store").write_text(str(store) + "\n")
            for cached in wheels.glob("*.whl"):
                directory = wheels / hashlib.sha256(cached.read_bytes()).hexdigest()
                directory.mkdir(exist_ok=True)
                cached.rename(directory / cached.name)
            write_document(
                store / "projects.json", {"format": "dinkster.store/1", "projects": [str(root)]}
            )
            plan = store_collection_plan(root, store, ())
            assert wheel_sha is not None
            assert f"wheels/{wheel_sha}" not in plan
            pack_tree = target / "packs/other"
            parked = tmp_path / "parked-pack"
            pack_tree.rename(parked)
            pack_tree.write_text("not a readable pack reference")
            with pytest.raises(EnvironmentError, match="recorded dependency locks"):
                store_collection_plan(root, store, ())
            pack_tree.unlink()
            with pytest.raises(EnvironmentError, match="recorded dependency locks"):
                store_collection_plan(root, store, ())
            parked.rename(pack_tree)
            assert (
                subprocess.check_output(
                    [
                        str(venv_python(target / "packs/other")),
                        "-c",
                        "import unavailable_extra; print(unavailable_extra.VALUE)",
                    ]
                ).strip()
                == b"73"
            )
    assert read_current(root) == (1 if problem in {"update", "custom"} else None)


@pytest.mark.parametrize("base_owned", [False, True])
def test_selected_root_wheel_origin_respects_base_replacement_ownership(base_owned: bool) -> None:
    from dinkster_supervisor.environment_constraints import installed_wheel_origins

    wheel = {"filename": "helper-1.0-py3-none-any.whl", "size": 7, "sha256": "a" * 64}
    base: dict[str, object] = {
        "replaces": ["helper"] if base_owned else [],
        "wheels": [{**wheel, "index": "https://base-issuer.example.test/simple"}],
    }
    engine: dict[str, object] = {
        "dependencies": {
            "cpu": {"wheels": [{**wheel, "index": "https://engine-issuer.example.test/simple"}]}
        }
    }
    assert installed_wheel_origins([wheel], base, engine, "cpu") == [
        {
            **wheel,
            "registry": "https://base-issuer.example.test/simple"
            if base_owned
            else "https://engine-issuer.example.test/simple",
        }
    ]


@pytest.mark.parametrize("origin", ["base", "engine", "custom-engine"])
def test_engine_wheel_receipt_records_selected_bytes_not_alternatives_or_existing_version(
    tmp_path: Path,
    origin: str,
) -> None:
    store = tmp_path / "store"
    base = store / "bases" / ("a" * 64) / "python"
    _standalone_tree(base)
    original = tmp_path / "original"
    original.mkdir()
    existing, _ = _wheel(original, "selected_fixture", "1.0", -999)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(interpreter(base.parent)),
            "--break-system-packages",
            "--offline",
            "--no-index",
            str(existing),
        ],
        check=True,
        capture_output=True,
    )
    wheels = store / "wheels"
    wheels.mkdir()
    selected, sha = _wheel(wheels, "selected_fixture", "1.0", 73)
    alternative, other_sha = _wheel(original, "selected_fixture", "1.0", 444)
    alternative.rename(wheels / "selected_fixture-1.0-cp999-cp999-any.whl")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text(
        f"selected-fixture==1.0 --hash=sha256:{sha} --hash=sha256:{other_sha}\n"
        'inactive-fixture==1.0; sys_platform == "not-a-platform" --hash=sha256:' + "0" * 64 + "\n"
    )
    wheel_row = {
        "filename": selected.name,
        "size": selected.stat().st_size,
        "sha256": sha,
        "index": "https://issuer.example.test/simple",
    }
    (base.parent / "manifest.json").write_text(
        json.dumps({"wheels": [wheel_row] if origin == "base" else []})
    )
    engine_manifest = json.dumps(
        {"dependencies": {"linux-cpu": {"wheels": [wheel_row] if origin != "base" else []}}}
    ).encode()
    engine_sha = hashlib.sha256(engine_manifest).hexdigest()
    engine = store / "engines" / engine_sha
    engine.mkdir(parents=True)
    (engine / "release-manifest.json").write_bytes(engine_manifest)
    root = tmp_path / "project"
    generation = root / "builds/1"
    sealed = build_generation(
        root=root,
        number=1,
        store=store,
        base="sha256:" + "a" * 64,
        engine_version="1.0",
        engine_release="sha256:" + engine_sha,
        constraints=constraints,
        variant="custom-base" if origin == "custom-engine" else "linux-cpu",
        worker_protocol=1,
        artifact_sources={"dependencyVariant": "linux-cpu"},
    )
    python = interpreter(generation)
    assert (
        subprocess.check_output(
            [str(python), "-I", "-c", "import selected_fixture; print(selected_fixture.VALUE)"]
        ).strip()
        == b"73"
    )
    assert (
        subprocess.check_output(
            [
                str(interpreter(base.parent)),
                "-I",
                "-c",
                "import selected_fixture; print(selected_fixture.VALUE)",
            ]
        ).strip()
        == b"-999"
    )
    assert json.loads((generation / "installed-wheels.json").read_text()) == {
        "format": "dinkster.installed-wheels/1",
        "wheels": [
            {
                "filename": selected.name,
                "size": selected.stat().st_size,
                "sha256": sha,
                "registry": "https://issuer.example.test/simple",
            }
        ],
        "inherited": [],
    }
    assert dict(sealed.files)["installed-wheels.json"] == (
        "sha256:" + hashlib.sha256((generation / "installed-wheels.json").read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("metadata_capability", [None, False, True])
def test_offline_generations_share_unchanged_wheels_and_failed_sync_preserves_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata_capability: bool | None
) -> None:
    root, store = tmp_path / "project", tmp_path / "data with space # %"
    root.mkdir()
    base = store / "bases" / ("a" * 64) / "python"
    _standalone_tree(base)
    manifest = base.parent / "manifest.json"
    manifest.write_text(json.dumps({"source": "user-defined", "variant": "studio-cuda"}))
    wheels = store / "wheels"
    wheels.mkdir()
    _, stable_hash = _wheel(wheels, "stable_fixture", "1.0", 40)
    _, first_hash = _wheel(wheels, "changed_fixture", "1.0", 2)
    _, second_hash = _wheel(wheels, "changed_fixture", "2.0", 7)
    for path in wheels.glob("*.whl"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        destination = wheels / digest / path.name
        destination.parent.mkdir()
        path.rename(destination)
    other_build = tmp_path / "other-build"
    other_build.mkdir()
    stale, stale_hash = _wheel(other_build, "changed_fixture", "2.0", 999)
    (wheels / stale_hash).mkdir()
    stale.rename(wheels / stale_hash / stale.name)
    decoy, decoy_hash = _wheel(other_build, "changed_fixture", "3.0", 101)
    (wheels / ("d" * 64)).mkdir()
    shutil.copyfile(decoy, wheels / ("d" * 64) / decoy.name)
    (wheels / ("f" * 64)).mkdir()
    decoy.rename(wheels / ("f" * 64) / decoy.name)
    constraints = tmp_path / "constraints.txt"
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("UV_INDEX_URL", "http://127.0.0.1:1/unreachable")
    (tmp_path / "catalog.lock").write_text('{"format":"dinkster.lock/1","packs":[]}\n')

    def build(
        number: int,
        version: str,
        sha: str,
        *,
        reject_packs: bool = False,
        source_inputs: bool = False,
    ):
        constraints.write_text(
            f"stable-fixture==1.0 --hash=sha256:{stable_hash}\n"
            f"changed-fixture=={version} --hash=sha256:{sha}\n"
        )

        def prepare_packs(target: Path) -> None:
            if metadata_capability is not None:
                (target / "engine-manifest.json").write_text(
                    json.dumps(
                        {"capabilities": ["build-metadata/1"] if metadata_capability else []}
                    )
                )
            site = next(target.rglob("stable_fixture.py")).parent
            value = 97 if reject_packs else 11
            (site / "in_process_fixture.py").write_text(f"VALUE = {value}\n")
            catalog = target / "pack-sources/fixture/__pycache__/dinkster-schema-catalog/pack.json"
            catalog.parent.mkdir(parents=True)
            catalog.write_text('{"prepared": true}\n')
            if reject_packs:
                staged = subprocess.check_output(
                    [
                        str(interpreter(target)),
                        "-B",
                        "-c",
                        "import in_process_fixture; print(in_process_fixture.VALUE)",
                    ]
                )
                assert staged.strip() == b"97"
                raise EnvironmentError("later pack refused after interpreter staging")

        return build_generation(
            root=root,
            number=number,
            store=store,
            base="sha256:" + "a" * 64,
            engine_version=version,
            engine_release="sha256:" + str(number) * 64,
            constraints=constraints,
            variant="win-cpu" if os.name == "nt" else "linux-cpu",
            worker_protocol=1,
            catalog_lock=tmp_path / "catalog.lock" if source_inputs else None,
            artifacts=tmp_path / "artifacts" if source_inputs else None,
            prepare_packs=prepare_packs,
            in_process_packs=("fixture",),
        )

    first = build(1, "1.0", first_hash)
    assert first.in_process_packs == ("fixture",)
    first_dir = root / "builds" / "1"
    if metadata_capability:
        assert not (first_dir / "generation.json").exists()
    else:
        assert (first_dir / "generation.json").read_bytes() == (
            first_dir / "build.json"
        ).read_bytes()
    set_current(root, 1)
    constraints.write_text(
        f"stable-fixture==1.0 --hash=sha256:{stable_hash}\n"
        f"changed-fixture==2.0 --hash=sha256:{second_hash}\n"
    )
    scratch = store / "preflight"
    target = prepare_engine_interpreter(
        scratch, store=store, base="sha256:" + "a" * 64, constraints=constraints
    )
    assert (
        subprocess.check_output(
            [
                str(target),
                "-B",
                "-c",
                "import stable_fixture,changed_fixture; "
                "print(stable_fixture.VALUE+changed_fixture.VALUE)",
            ]
        ).strip()
        == b"47"
    )
    assert {path.name for path in scratch.iterdir()} == {
        "python",
        "constraints.txt",
        "installed-wheels.json",
    }
    assert read_current(root) == 1
    assert first.drift(first_dir) == ()
    assert not list(base.rglob("stable_fixture.py"))
    assert not list(base.rglob("changed_fixture.py"))
    with pytest.raises(EnvironmentError, match="destination already exists"):
        prepare_engine_interpreter(
            scratch, store=store, base="sha256:" + "a" * 64, constraints=constraints
        )
    assert target.is_file()
    shutil.rmtree(scratch)
    second = build(2, "2.0", second_hash)
    second_dir = root / "builds" / "2"
    assert read_current(root) == 1
    script = (
        "import stable_fixture,changed_fixture,in_process_fixture; "
        "print(stable_fixture.VALUE+changed_fixture.VALUE+in_process_fixture.VALUE)"
    )
    for directory, expected in [(first_dir, "53"), (second_dir, "58")]:
        result = subprocess.run(
            [str(interpreter(directory)), "-B", "-c", script],
            check=True,
            capture_output=True,
            text=True,
        )
        assert result.stdout.strip() == expected
    stable_relative = next(name for name, _ in first.files if name.endswith("stable_fixture.py"))
    _assert_shared(first_dir / stable_relative, second_dir / stable_relative)
    _assert_shared(interpreter(first_dir), interpreter(second_dir))
    assert first.drift(first_dir) == ()
    assert second.drift(second_dir) == ()
    for directory in (first_dir, second_dir):
        assert (directory / "base-manifest.json").read_bytes() == manifest.read_bytes()
    assert any(name.endswith("in_process_fixture.py") for name, _ in first.files)
    catalog_name = "pack-sources/fixture/__pycache__/dinkster-schema-catalog/pack.json"
    assert catalog_name in dict(first.files)
    catalog = first_dir / catalog_name
    catalog.unlink()
    assert first.drift(first_dir) == (f"missing: {catalog_name}",)
    catalog.write_text('{"prepared": true}\n')
    set_current(root, 2)
    set_current(root, 1)
    assert read_current(root) == 1

    for digest in (decoy_hash, "f" * 64):
        with pytest.raises(EnvironmentError, match="offline snapshot wheel missing or corrupt"):
            build(3, "3.0", digest)
    assert read_current(root) == 1
    assert not (root / "builds" / "3").exists()
    with pytest.raises(EnvironmentError, match="later pack refused after interpreter staging"):
        build(4, "2.0", second_hash, reject_packs=True)
    assert read_current(root) == 1
    assert not (root / "builds" / "4").exists()
    run = subprocess.run

    def refused_sources(command, *args, **kwargs):
        if command[1:5] == ["-I", "-B", "-m", "dinkster.generation_packs"]:
            target = Path(command[command.index("--generation") + 1])
            sources = target / "pack-sources"
            sources.mkdir()
            (sources / "partial-source.py").write_text("partial source admission\n")
            return subprocess.CompletedProcess(
                command, 0, '{"packs": [], "errors": ["source hash mismatch"]}', ""
            )
        return run(command, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", refused_sources)
        with pytest.raises(EnvironmentError, match="source hash mismatch"):
            build(5, "2.0", second_hash, source_inputs=True)
    assert read_current(root) == 1
    assert not (root / "builds" / "5").exists()

    def refused_catalog(command, *args, **kwargs):
        if command[1:5] == ["-I", "-B", "-m", "dinkster.generation_packs"]:
            target = Path(command[command.index("--generation") + 1])
            (target / "dinkster.lock").write_text("admitted source inventory\n")
            return subprocess.CompletedProcess(command, 0, '{"packs": [], "errors": []}', "")
        if command[1:5] == ["-I", "-B", "-m", "dinkster.manager"]:
            return subprocess.CompletedProcess(command, 1, "", "pack import failed")
        return run(command, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", refused_catalog)
        with pytest.raises(EnvironmentError, match="pack catalog preparation failed: pack import"):
            build(6, "2.0", second_hash, source_inputs=True)
    assert read_current(root) == 1
    assert not (root / "builds" / "6").exists()

    def missing_lock(command, *args, **kwargs):
        if command[1:5] == ["-I", "-B", "-m", "dinkster.generation_packs"]:
            target = Path(command[command.index("--generation") + 1])
            (target / "dinkster.lock").write_text("admitted source inventory\n")
            return subprocess.CompletedProcess(
                command, 0, '{"packs": ["example"], "errors": []}', ""
            )
        return run(command, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", missing_lock)
        with pytest.raises(
            EnvironmentError, match="selected packs have no dependency lock: example"
        ):
            build(7, "2.0", second_hash, source_inputs=True)
    assert read_current(root) == 1
    assert not (root / "builds" / "7").exists()
    assert first.drift(first_dir) == ()
    assert (
        subprocess.check_output([str(interpreter(first_dir)), "-B", "-c", script]).strip() == b"53"
    )
    shutil.rmtree(base.parent)
    shutil.rmtree(second_dir)
    assert (
        subprocess.check_output([str(interpreter(first_dir)), "-B", "-c", script]).strip() == b"53"
    )


@pytest.mark.parametrize("inference_override", [False, True])
def test_source_engine_reuses_release_base_and_locked_wheels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inference_override: bool
) -> None:
    from dinkster_supervisor.environment_artifacts import acquire, discover
    from dinkster_supervisor.environment_sources import prepare_source_engine
    from dinkster_supervisor.environment_state import content_digest

    from tests.fixtures.environments.build import build, wheel

    variant = {"win32": "win-cpu", "darwin": "mac-arm64"}.get(sys.platform, "linux-cpu")
    fixture = build(tmp_path / "fixture", variant, 31977)
    store = tmp_path / "store"
    catalog = discover((fixture["mirror"],), "nightly", store=store)
    constraints = acquire(catalog, variant, store)
    base = catalog.bases[variant]
    assert isinstance(base["id"], str)
    index = tmp_path / "index"
    index.mkdir()
    paths = [
        wheel(index, name, "1.0", value)
        for name, value in (("fixture_cached", 41), ("fixture_new", 79))
    ]
    base_wheel = next((object_path(store / "bases", base["id"]) / "wheels").glob("*.whl"))
    shutil.copyfile(base_wheel, index / base_wheel.name)
    paths.append(index / base_wheel.name)
    source = tmp_path / "source"
    source.mkdir()
    (source / "dinkster").mkdir()
    (source / "dinkster/__init__.py").write_text("VALUE = 853\n")
    (source / "pyproject.toml").write_text(
        '[project]\nname="dinkster"\nversion="1.1"\nrequires-python=">=3.12"\n'
        'dependencies=["fixture-base==1.0","fixture-cached==1.0","fixture-new==1.0"]\n'
        '[tool.dinkster]\nlibrary-api=1\nlibrary-capabilities=["index.scan.selected"]\n'
        "base-worker-protocols=[11,12]\n"
        '[dependency-groups]\nengine-base=["fixture-base==1.0"]\n'
        '[build-system]\nrequires=["hatchling"]\nbuild-backend="hatchling.build"\n'
    )
    boundary = source / "packages/dinkster-workers/src/dinkster_workers/boundary.py"
    boundary.parent.mkdir(parents=True)
    boundary.write_text("PROTOCOL_VERSION = 12\n")
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("UV_FIND_LINKS", str(index))
    monkeypatch.setenv("UV_OFFLINE", "1")
    subprocess.run(
        ["uv", "lock", "--offline", "--python", sys.executable],
        cwd=source,
        check=True,
        capture_output=True,
    )
    lock = source / "uv.lock"
    text = lock.read_text()
    for path in paths:
        text = text.replace(
            f'path = "{path.as_posix()}"',
            f'path = "{path.as_posix()}", hash = "{content_digest(path)}"',
        )
    lock.write_text(text)
    cached = paths[0]
    target = object_path(store / "wheels", content_digest(cached)) / cached.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(cached.read_bytes())
    cached.unlink()
    paths[2].unlink()
    inference = wheel(index, "dinkster_inference", "1.0", 113)
    inference_digest = content_digest(inference)
    retained_inference = object_path(store / "wheels", inference_digest) / inference.name
    retained_inference.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(inference, retained_inference)
    constraints.write_text(
        constraints.read_text() + f"dinkster-inference==1.0 --hash={inference_digest}\n"
    )
    inference.unlink()
    library_wheels = (wheel(index, "dinkster_inference", "2.0", 127),) if inference_override else ()
    before = {
        path.relative_to(store): content_digest(path)
        for parent in ("bases", "wheels")
        for path in (store / parent).rglob("*")
        if path.is_file() and path.name != ".objects.json"
    }
    inputs = prepare_source_engine(
        source,
        store=store,
        base_id=base["id"],
        published_release=catalog.channel.engine_release,
        published_constraints=constraints,
        variant=variant,
        sources={"sources": []},
        library_wheels=library_wheels,
    )
    assert inputs["base"] == base["id"]
    assert inputs["worker_protocol"] == 12
    assert {path: content_digest(store / path) for path in before} == before
    assert "fixture-new==1.0" in inputs["constraints"].read_text()
    root = tmp_path / "project"
    generation = build_generation(
        root=root,
        number=1,
        store=store,
        base=base["id"],
        engine_version=inputs["engine_version"],
        engine_release=inputs["engine_release"],
        constraints=inputs["constraints"],
        variant=variant,
        worker_protocol=inputs["worker_protocol"],
        source_kind="source",
    )
    generation_root = root / "builds/1"
    manifest = json.loads((generation_root / "engine-manifest.json").read_bytes())
    assert manifest["workerProtocol"] == 12
    assert json.loads((generation_root / "base-manifest.json").read_bytes())["workerProtocol"] == 11
    assert manifest["libraryApi"] == 1
    assert manifest["libraryCapabilities"] == ["index.scan.selected"]
    assert generation.source == "source"
    assert generation.drift(generation_root) == ()
    python = interpreter(generation_root)
    output = subprocess.check_output(
        [
            str(python),
            "-I",
            "-B",
            "-c",
            "import dinkster,fixture_base,fixture_cached,fixture_new,dinkster_inference; "
            "print(dinkster.VALUE,fixture_base.VALUE,fixture_cached.VALUE,fixture_new.VALUE,"
            "dinkster_inference.VALUE)",
        ],
        text=True,
    )
    assert output.strip() == f"853 37 41 79 {127 if inference_override else 113}"
    loaded = subprocess.check_output(
        [str(python), "-I", "-B", "-c", "import dinkster; print(dinkster.__file__)"], text=True
    ).strip()
    assert Path(loaded).is_relative_to(
        object_path(store / "engines", inputs["engine_release"]) / "checkout"
    )
    assert {path: content_digest(store / path) for path in before} == before
    (source / "pyproject.toml").write_text(
        (source / "pyproject.toml").read_text().replace("base-worker-protocols=[11,12]\n", "")
    )
    with pytest.raises(EnvironmentError, match="protocol does not match"):
        prepare_source_engine(
            source,
            store=store,
            base_id=base["id"],
            published_release=catalog.channel.engine_release,
            published_constraints=constraints,
            variant=variant,
            sources={"sources": []},
        )
