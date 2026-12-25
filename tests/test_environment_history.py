"""Installation history survives materialization loss and cannot replace earlier entries."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from dinkster_store import object_path, pack_archive_path
from dinkster_supervisor.environment_history import (
    capture_software,
    generation_history_coverage,
    history,
    prepare_entry,
    publish_entry,
)
from dinkster_supervisor.environment_runtime import engine_status
from dinkster_supervisor.environment_state import (
    EnvironmentError,
    Generation,
    Journal,
    content_digest,
    interpreter,
    set_current,
)
from supervisor_subprocess import digest_files
from supervisor_subprocess import run as run_with_diagnostics
from test_environment_cli import _run
from test_environment_runtime import free_port
from test_environment_state import _generation

from tests.fixtures.environments.build import (
    build_base,
    canonical_json,
    channel_json,
    executable_release,
    read_channel,
    wheel,
)

pytestmark = pytest.mark.usefixtures("signed_channels")


@pytest.mark.timeout(600)
def test_installed_wheel_pack_add_and_update_without_index_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    from dinkster_registry import LockedPack, Lockfile, artifact_digest
    from dinkster_supervisor.environment_constraints import requirement_hashes
    from dinkster_workers.boundary import PROTOCOL_VERSION
    from dinkster_workers.pack_lock import LockedDistribution, LockedWheel, PackLock
    from packaging.utils import parse_wheel_filename
    from test_doctor import HEALTHY_MANIFEST, HEALTHY_NODES
    from test_environment_generations import _workspace_tree
    from test_installer import _serve_artifacts, _static_indexes, _static_release

    from dinkster.pack_archive import build_pack_archive
    from tests.fixtures.environments import build as publisher

    checkout = Path(__file__).resolve().parents[1]
    wheels = tmp_path / "wheels"
    for project in ("dinkster", "dinkster-api", "dinkster-engine", "dinkster-supervisor"):
        subprocess.run(
            ["uv", "build", "--package", project, "--wheel", "--out-dir", str(wheels)],
            cwd=checkout,
            check=True,
        )
    host = tmp_path / "host"
    subprocess.run(["uv", "venv", "--python", sys.executable, str(host)], check=True)
    python = host / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--no-sources",
            *map(str, wheels.glob("*.whl")),
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            "import dinkster, dinkster_api, dinkster_engine, dinkster_supervisor; "
            "from pathlib import Path; "
            f"assert all(Path(m.__file__).is_relative_to({str(host)!r}) for m in "
            "(dinkster, dinkster_api, dinkster_engine, dinkster_supervisor))",
        ],
        cwd=tmp_path,
        check=True,
    )
    original_wheel, encode = publisher.wheel, publisher.canonical_json
    monkeypatch.setattr(
        publisher, "wheel", lambda *args, **kwargs: original_wheel(*args, **kwargs, pack_tools=True)
    )
    monkeypatch.setattr(publisher, "standalone_tree", _workspace_tree)

    def encoded(document):
        if "workerProtocol" in document:
            document["workerProtocol"] = PROTOCOL_VERSION
        return encode(document)

    monkeypatch.setattr(publisher, "canonical_json", encoded)
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    fixture = publisher.build(tmp_path / "fixture", "fixture-cpu", free_port())
    root = Path(fixture["root"])
    initial = read_channel(Path(fixture["initialChannel"]), "nightly")
    empty = tmp_path / "empty.lock"
    empty.write_text(Lockfile.of([]).record_json())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    setup = fixture["commands"]["setup"]
    code, result = _run(
        root,
        *setup[setup.index("setup") : -1],
        "--catalog-lock",
        str(empty),
        "--artifacts",
        str(artifacts),
        timeout=120,
    )
    assert code == 0 and result["current"] == 1, result
    assert _run(root, "stop", "--yes")[0] == 0
    files: dict[str, bytes] = {}
    releases, entries = [], []
    for name, version, value in (
        ("healthy", "1.0.0", 31),
        ("healthy", "1.1.0", 79),
        ("a-unlocked", "2.0.0", 53),
        ("z-badlock", "3.0.0", 97),
    ):
        module = name.replace("-", "_")
        pack = tmp_path / f"{name}-{version}"
        pack.mkdir()
        (pack / "dinkster-pack.toml").write_text(
            HEALTHY_MANIFEST.replace('name = "healthy-nodes"', f'name = "{name}"')
            .replace("healthy_nodes:", f"{module}:")
            .replace('requires = ["numpy>=1.26"]', 'requires = ["fixture-helper>=1"]')
            .replace("[pack]\n", f'[pack]\nversion = "{version}"\nengine = ">=1,<3"\n')
        )
        (pack / module).mkdir()
        (pack / module / "__init__.py").write_text(HEALTHY_NODES + f"\nVALUE = {value}\n")
        if name == "healthy":
            with (pack / "dinkster-pack.toml").open("a") as stream:
                stream.write(
                    '\n[[pack.parts]]\nname = "shared"\nrequires = ["fixture-helper>=1"]\n'
                    'namespaces = ["healthy"]\ntype-namespaces = ["healthy"]\n'
                    '[pack.parts.entry]\nnodes = "healthy.shared:NODES"\n'
                    'types = "healthy.shared:register_types"\n'
                )
            (pack / module / "shared.py").write_text(
                HEALTHY_NODES.replace('"healthy.', '"healthy.shared-')
                + f"\nVALUE = {value + 101}\n"
            )
        (pack / "pyproject.toml").write_text(f'[project]\nname="{name}"\nversion="{version}"\n')
        archive = tmp_path / f"{module}-{version}-py3-none-any.whl"
        build_pack_archive(pack, archive)
        payload = archive.read_bytes()
        entry = LockedPack(
            name,
            version,
            artifact_digest(payload),
            "dinkster",
            (module,),
            "registry:official",
        )
        entries.append(entry)
        lock_path = tmp_path / f"{name}-{version}.pack-lock.json"
        dependency = wheel(tmp_path, "fixture_helper", version, value + 7)
        PackLock(
            name,
            "fixture-cpu",
            ">=3.12",
            ("fixture-helper>=1",),
            (),
            (
                LockedDistribution(
                    "fixture-helper",
                    version,
                    (
                        LockedWheel(
                            dependency.name,
                            dependency.stat().st_size,
                            hashlib.sha256(dependency.read_bytes()).hexdigest(),
                            dependency.as_uri(),
                        ),
                    ),
                ),
            ),
        ).write(lock_path)
        lock = lock_path.read_bytes()
        lock_url = "locks/" + artifact_digest(lock).replace(":", "/") + ".json"
        release = {
            **_static_release(entry, payload),
            "engine": ">=1,<3",
            "installLocks": {
                "fixture-cpu": {
                    "baseId": initial["base"]["fixture-cpu"]["id"],
                    "artifactDigest": entry.artifact_digest,
                    "digest": artifact_digest(lock),
                    "size": len(lock),
                    "url": lock_url,
                }
            },
        }
        if name == "healthy":
            sibling_version = "9.0" if version == "1.0.0" else "9.1"
            sibling_wheel = wheel(tmp_path, "fixture_helper", sibling_version, value + 108)
            sibling_lock = (
                PackLock(
                    name,
                    "fixture-cpu",
                    ">=3.12",
                    ("fixture-helper>=1",),
                    (),
                    (
                        LockedDistribution(
                            "fixture-helper",
                            sibling_version,
                            (
                                LockedWheel(
                                    sibling_wheel.name,
                                    sibling_wheel.stat().st_size,
                                    content_digest(sibling_wheel)[7:],
                                    sibling_wheel.as_uri(),
                                ),
                            ),
                        ),
                    ),
                    part="shared",
                )
                .to_json()
                .encode()
            )
            sibling_url = "locks/" + artifact_digest(sibling_lock).replace(":", "/") + ".json"
            release["installLocks"]["fixture-cpu"]["parts"] = {
                "shared": {
                    "baseId": initial["base"]["fixture-cpu"]["id"],
                    "artifactDigest": entry.artifact_digest,
                    "digest": artifact_digest(sibling_lock),
                    "size": len(sibling_lock),
                    "url": sibling_url,
                }
            }
            files["/static/" + sibling_url] = sibling_lock
        releases.append(release)
        files["/static/" + lock_url] = lock
        files["/static/" + release["wheels"][0]["url"]] = payload
    files.update(_static_indexes(releases))
    requests = []
    server = _serve_artifacts(files, requests)
    trap = tmp_path / "trap"
    trap.mkdir()
    uv = shutil.which("uv")
    assert uv is not None
    log = trap / "uv.jsonl"
    wrapper = (
        "import json,os,subprocess,sys\n"
        "from pathlib import Path\n"
        "def main():\n"
        f"    with open({str(log)!r},'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
        "    a=sys.argv[1:]\n"
        "    fault=os.environ.get('DINKSTER_TEST_FAIL_PACK')\n"
        "    if a[:1]==['venv'] and fault and Path(a[-1]).name==fault:\n"
        "        sys.exit('injected pack environment failure: '+fault)\n"
        "    assert a[:1] in (['pip'],['venv'],['cache']), 'unexpected uv operation'\n"
        "    if a[:1]==['pip']:\n"
        "        assert a[1] in ('install','sync'), 'package index resolver attempted'\n"
        "        assert '--offline' in a and '--no-index' in a, 'package index access attempted'\n"
        "        assert '--require-hashes' in a, 'unhashed install attempted'\n"
        "        if a[1]=='install': assert '--no-deps' in a, 'dependency resolution attempted'\n"
        f"    return subprocess.call([{uv!r},*a])\n"
    )
    guard = trap / "resolver_guard-1.0.0-py3-none-any.whl"
    metadata = "resolver_guard-1.0.0.dist-info"
    # A wheel entry point supplies uv.exe, which Windows CreateProcess finds unlike uv.cmd.
    with zipfile.ZipFile(guard, "w") as archive:
        archive.writestr("resolver_guard.py", wrapper)
        archive.writestr(
            f"{metadata}/METADATA", "Metadata-Version: 2.1\nName: resolver-guard\nVersion: 1.0.0\n"
        )
        archive.writestr(
            f"{metadata}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        archive.writestr(
            f"{metadata}/entry_points.txt", "[console_scripts]\nuv = resolver_guard:main\n"
        )
        archive.writestr(f"{metadata}/RECORD", "")
    subprocess.run(
        [uv, "pip", "install", "--python", str(python), "--no-deps", str(guard)], check=True
    )
    monkeypatch.setenv("PATH", str(python.parent) + os.pathsep + os.environ["PATH"])
    control = subprocess.run(["uv", "pip", "compile", "absent"], capture_output=True, text=True)
    assert control.returncode != 0 and "package index resolver attempted" in control.stderr
    log.write_text("")
    (root / "registries.toml").write_text(
        f'[registries.official]\nendpoint="http://127.0.0.1:{server.server_port}"\ndefault=true\n'
    )

    def assert_part_values(generation: Path, value: int):
        for identity, module, part, offset in (
            ("healthy", "healthy", None, 0),
            ("healthy~shared", "healthy.shared", "shared", 101),
        ):
            pack_python = (
                generation
                / "packs"
                / identity
                / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            )
            imported = run_with_diagnostics(
                [
                    str(pack_python),
                    "-I",
                    "-c",
                    f"import {module}, fixture_helper; print({module}.VALUE, fixture_helper.VALUE)",
                ],
                label=f"generation {generation}: {identity} exact import",
                timeout=None,
            )
            assert imported.returncode == 0, imported.stdout + imported.stderr
            assert imported.stdout.strip() == f"{value + offset} {value + offset + 7}"
            retained_lock = PackLock.read(generation / "packs" / identity / "pack-lock.json")
            assert retained_lock.pack == "healthy" and retained_lock.part == part

    # Linux tmpfs exercises a system TEMP on a different volume from the managed store.
    review_temp = tempfile.TemporaryDirectory(
        dir="/dev/shm" if sys.platform == "linux" and Path("/dev/shm").is_dir() else None
    )
    try:
        for args, number, entry, value in (
            (("install", "healthy@1.0.0"), 2, entries[0], 31),
            (("update", "healthy"), 3, entries[1], 79),
        ):
            store = Path((root / "store").read_text().strip())

            def retained_snapshot(
                store=store,
                label=f"pack {args[0]} generation {number}: retained tree snapshot",
            ):
                return digest_files(
                    (
                        path
                        for directory in (root, store)
                        for path in directory.rglob("*")
                        if path.is_file() and not path.is_symlink()
                    ),
                    label=label,
                )

            base_id = initial["base"]["fixture-cpu"]["id"]
            base = object_path(store / "bases", base_id)
            unavailable_base = tmp_path / f"unavailable-base-{number}"
            source_url = "/static/" + releases[entries.index(entry)]["wheels"][0]["url"]
            source_bytes = files[source_url]
            dependency = tmp_path / f"fixture_helper-{entry.version}-py3-none-any.whl"
            dependency_bytes = dependency.read_bytes()
            constraints = (root / "builds" / str(number - 1) / "constraints.txt").read_text()
            engine_hashes = requirement_hashes(constraints)
            wheel_digests = digest_files(
                (store / "wheels").rglob("*.whl"),
                label=f"pack {args[0]} generation {number}: wheel candidates",
            )
            engine_wheels = [
                path for path, digest in wheel_digests.items() if digest[7:] in engine_hashes
            ][:2]
            assert len(engine_wheels) == 2
            held_wheels = tmp_path / f"unavailable-engine-wheels-{number}"
            held_wheels.mkdir()
            for index, path in enumerate(engine_wheels):
                path.rename(held_wheels / str(index))
            base.rename(unavailable_base)
            files[source_url] = bytes([source_bytes[0] ^ 1]) + source_bytes[1:]
            dependency.write_bytes(bytes([dependency_bytes[0] ^ 1]) + dependency_bytes[1:])
            before = retained_snapshot()
            try:
                refused = run_with_diagnostics(
                    [
                        str(python),
                        "-I",
                        "-m",
                        "dinkster.cli",
                        "pack",
                        "--root",
                        str(root),
                        *args,
                        "--yes",
                    ],
                    label=f"pack {args[0]} generation {number}: combined unavailable inputs",
                    cwd=tmp_path,
                    stdin=subprocess.DEVNULL,
                    timeout=120,
                )
                assert refused.returncode != 0
                assert retained_snapshot() == before
                diagnostic = refused.stdout + refused.stderr
                assert f"retained base {base_id} is missing or linked" in diagnostic, diagnostic
                assert "target exact source restore refused:" in diagnostic, diagnostic
                assert entry.artifact_digest in diagnostic, diagnostic
                assert f"pack healthy: {dependency.name}:" in diagnostic, diagnostic
                for path in engine_wheels:
                    name = parse_wheel_filename(path.name)[0]
                    assert f"offline snapshot wheel missing or corrupt: {name}" in diagnostic, (
                        diagnostic
                    )
                if number == 2:
                    external_plan = tmp_path / "refused-pack-plan"
                    external_refusal = run_with_diagnostics(
                        [
                            str(python),
                            "-I",
                            "-c",
                            "import sys; from pathlib import Path; "
                            "from dinkster_supervisor.environment_pack_install import "
                            "plan_pack_install; "
                            "plan_pack_install(Path(sys.argv[1]), ('healthy@1.0.0',), "
                            "Path(sys.argv[2]), diagnostic_python=Path(sys.executable))",
                            str(root),
                            str(external_plan),
                        ],
                        label=f"pack {args[0]} generation {number}: external planner refusal",
                        cwd=tmp_path,
                        stdin=subprocess.DEVNULL,
                        timeout=120,
                    )
                    assert external_refusal.returncode != 0
                    assert not external_plan.exists()
                    assert retained_snapshot() == before
                    diagnostic = external_refusal.stdout + external_refusal.stderr
                    assert f"retained base {base_id} is missing or linked" in diagnostic, diagnostic
                    assert entry.artifact_digest in diagnostic, diagnostic
                    assert f"pack healthy: {dependency.name}:" in diagnostic, diagnostic
                    unavailable_base.rename(base)
                    base_python = interpreter(base)
                    held_base_python = tmp_path / "unavailable-base-python"
                    base_python.rename(held_base_python)
                    partial_before = retained_snapshot()
                    try:
                        partial_base = run_with_diagnostics(
                            refused.args,
                            label=f"pack {args[0]} generation {number}: base interpreter missing",
                            cwd=tmp_path,
                            stdin=subprocess.DEVNULL,
                            timeout=120,
                        )
                        assert partial_base.returncode != 0
                        diagnostic = partial_base.stdout + partial_base.stderr
                        assert f"retained base {base_id} interpreter unavailable" in diagnostic, (
                            diagnostic
                        )
                        assert entry.artifact_digest in diagnostic, diagnostic
                        assert f"pack healthy: {dependency.name}:" in diagnostic, diagnostic
                        for path in engine_wheels:
                            name = parse_wheel_filename(path.name)[0]
                            assert (
                                f"offline snapshot wheel missing or corrupt: {name}" in diagnostic
                            ), diagnostic
                        assert retained_snapshot() == partial_before
                    finally:
                        held_base_python.rename(base_python)
                        base.rename(unavailable_base)
                    engine_python = interpreter(root / "builds/1")
                    held_python = tmp_path / "unavailable-generation-python"
                    engine_python.rename(held_python)
                    engine_before = retained_snapshot()
                    try:
                        unavailable_engine = run_with_diagnostics(
                            refused.args,
                            label=f"pack {args[0]} generation {number}: target interpreter missing",
                            cwd=tmp_path,
                            stdin=subprocess.DEVNULL,
                            timeout=120,
                        )
                        assert unavailable_engine.returncode != 0
                        diagnostic = unavailable_engine.stdout + unavailable_engine.stderr
                        assert retained_snapshot() == engine_before
                        assert (
                            "missing: " + engine_python.relative_to(root / "builds/1").as_posix()
                            in diagnostic
                        ), diagnostic
                        assert f"retained base {base_id} is missing or linked" in diagnostic, (
                            diagnostic
                        )
                        assert entry.artifact_digest in diagnostic, diagnostic
                        assert f"pack healthy: {dependency.name}:" in diagnostic, diagnostic
                        for path in engine_wheels:
                            name = parse_wheel_filename(path.name)[0]
                            assert (
                                f"offline snapshot wheel missing or corrupt: {name}" in diagnostic
                            ), diagnostic
                        history_paths = list((root / "history").glob("*.json"))
                        history_bytes = {path: path.read_bytes() for path in history_paths}
                        try:
                            for path in history_paths:
                                document = json.loads(history_bytes[path])
                                document["snapshot"]["host"] = {"wheelTags": 0, "markers": {}}
                                path.write_text(json.dumps(document))
                            malformed_before = retained_snapshot()
                            malformed_host = run_with_diagnostics(
                                refused.args,
                                label=f"pack {args[0]} generation {number}: malformed host",
                                cwd=tmp_path,
                                stdin=subprocess.DEVNULL,
                                timeout=120,
                            )
                            assert malformed_host.returncode != 0
                            diagnostic = malformed_host.stdout + malformed_host.stderr
                            assert "recorded target wheel compatibility unavailable" in diagnostic
                            assert f"retained base {base_id} is missing or linked" in diagnostic
                            assert entry.artifact_digest in diagnostic, diagnostic
                            assert "TypeError" not in diagnostic, diagnostic
                            assert retained_snapshot() == malformed_before
                        finally:
                            for path, data in history_bytes.items():
                                path.write_bytes(data)
                    finally:
                        held_python.rename(engine_python)
                metadata_paths = [
                    root / "builds" / str(number - 1) / name
                    for name in ("engine-manifest.json", "constraints.txt", "dinkster.lock")
                ]
                metadata_bytes = {path: path.read_bytes() for path in metadata_paths}
                for path in metadata_paths:
                    if number == 2:
                        path.unlink()
                    else:
                        path.write_bytes(b"corrupt metadata")
                damaged_before = retained_snapshot()
                try:
                    damaged = run_with_diagnostics(
                        refused.args,
                        label=f"pack {args[0]} generation {number}: damaged metadata",
                        cwd=tmp_path,
                        stdin=subprocess.DEVNULL,
                        timeout=120,
                    )
                    assert damaged.returncode != 0
                    assert retained_snapshot() == damaged_before
                    diagnostic = damaged.stdout + damaged.stderr
                    for path in metadata_paths:
                        change = "missing" if number == 2 else "modified"
                        assert f"{change}: {path.name}" in diagnostic, diagnostic
                    assert f"retained base {base_id} is missing or linked" in diagnostic, diagnostic
                    assert entry.artifact_digest in diagnostic, diagnostic
                    assert f"pack healthy: {dependency.name}:" in diagnostic, diagnostic
                    for path in engine_wheels:
                        name = parse_wheel_filename(path.name)[0]
                        assert f"offline snapshot wheel missing or corrupt: {name}" in diagnostic, (
                            diagnostic
                        )
                    if number == 2:
                        for path in metadata_paths[1:]:
                            path.write_bytes(metadata_bytes[path])
                        held_history = tmp_path / "unavailable-history"
                        (root / "history").rename(held_history)
                        no_history_before = retained_snapshot()
                        try:
                            no_history = run_with_diagnostics(
                                refused.args,
                                label=f"pack {args[0]} generation {number}: history absent",
                                cwd=tmp_path,
                                stdin=subprocess.DEVNULL,
                                timeout=120,
                            )
                            assert no_history.returncode != 0
                            diagnostic = no_history.stdout + no_history.stderr
                            assert (
                                "recorded software input unavailable: engine-manifest.json"
                                in diagnostic
                            )
                            assert f"retained base {base_id} is missing or linked" in diagnostic
                            assert entry.artifact_digest in diagnostic, diagnostic
                            assert f"pack healthy: {dependency.name}:" in diagnostic, diagnostic
                            for path in engine_wheels:
                                name = parse_wheel_filename(path.name)[0]
                                assert (
                                    f"offline snapshot wheel missing or corrupt: {name}"
                                    in diagnostic
                                )
                            assert retained_snapshot() == no_history_before
                        finally:
                            held_history.rename(root / "history")
                        history_file = next((root / "history").glob("*.json"))
                        history_bytes = history_file.read_bytes()
                        history_file.write_bytes(b"{")
                        corrupt_history_before = retained_snapshot()
                        try:
                            corrupt_history = run_with_diagnostics(
                                refused.args,
                                label=f"pack {args[0]} generation {number}: corrupt history",
                                cwd=tmp_path,
                                stdin=subprocess.DEVNULL,
                                timeout=120,
                            )
                            assert corrupt_history.returncode != 0
                            diagnostic = corrupt_history.stdout + corrupt_history.stderr
                            assert "recorded software history unavailable:" in diagnostic, (
                                diagnostic
                            )
                            assert f"retained base {base_id} is missing or linked" in diagnostic
                            assert entry.artifact_digest in diagnostic, diagnostic
                            assert f"pack healthy: {dependency.name}:" in diagnostic, diagnostic
                            for path in engine_wheels:
                                name = parse_wheel_filename(path.name)[0]
                                assert (
                                    f"offline snapshot wheel missing or corrupt: {name}"
                                    in diagnostic
                                )
                            assert retained_snapshot() == corrupt_history_before
                        finally:
                            history_file.write_bytes(history_bytes)
                finally:
                    for path, data in metadata_bytes.items():
                        path.write_bytes(data)
                lock_url = (
                    "/static/"
                    + releases[entries.index(entry)]["installLocks"]["fixture-cpu"]["url"]
                )
                lock_bytes = files.pop(lock_url)
                try:
                    missing_lock = run_with_diagnostics(
                        refused.args,
                        label=f"pack {args[0]} generation {number}: requested lock absent",
                        cwd=tmp_path,
                        stdin=subprocess.DEVNULL,
                        timeout=120,
                    )
                    assert missing_lock.returncode != 0
                    assert retained_snapshot() == before
                    diagnostic = missing_lock.stdout + missing_lock.stderr
                    assert "healthy@" + entry.version + " dependency lock" in diagnostic, diagnostic
                    assert "target exact source restore refused:" in diagnostic, diagnostic
                    assert entry.artifact_digest in diagnostic, diagnostic
                    if number == 3:
                        assert "select healthy@1.0.0 from registry:" not in diagnostic, diagnostic
                    assert f"retained base {base_id} is missing or linked" in diagnostic, diagnostic
                    for path in engine_wheels:
                        name = parse_wheel_filename(path.name)[0]
                        assert f"offline snapshot wheel missing or corrupt: {name}" in diagnostic, (
                            diagnostic
                        )
                finally:
                    files[lock_url] = lock_bytes
                if number == 2:
                    missing_url, corrupt_url = (
                        "/static/" + sibling["installLocks"]["fixture-cpu"]["url"]
                        for sibling in releases[2:]
                    )
                    missing_bytes = files.pop(missing_url)
                    corrupt_bytes = files[corrupt_url]
                    files[corrupt_url] = b"x" * len(corrupt_bytes)
                    try:
                        siblings = run_with_diagnostics(
                            [
                                *refused.args[:-1],
                                "a-unlocked@2.0.0",
                                "z-badlock@3.0.0",
                                "--yes",
                            ],
                            label=f"pack {args[0]} generation {number}: sibling locks unavailable",
                            cwd=tmp_path,
                            stdin=subprocess.DEVNULL,
                            timeout=120,
                        )
                        assert siblings.returncode != 0
                        diagnostic = siblings.stdout + siblings.stderr
                        assert "a-unlocked@2.0.0 dependency lock" in diagnostic, diagnostic
                        assert "z-badlock@3.0.0 dependency lock" in diagnostic, diagnostic
                        assert entry.artifact_digest in diagnostic, diagnostic
                        assert f"pack healthy: {dependency.name}:" in diagnostic, diagnostic
                        assert f"retained base {base_id} is missing or linked" in diagnostic, (
                            diagnostic
                        )
                        assert retained_snapshot() == before
                    finally:
                        files[missing_url] = missing_bytes
                        files[corrupt_url] = corrupt_bytes
                if number == 3:
                    retained_lock = root / "builds/2/packs/healthy/pack-lock.json"
                    retained_bytes = retained_lock.read_bytes()
                    try:
                        for damaged in (b"invalid lock", None):
                            if damaged is None:
                                retained_lock.unlink()
                            else:
                                retained_lock.write_bytes(damaged)
                            damaged_before = retained_snapshot()
                            retained_failure = run_with_diagnostics(
                                refused.args,
                                label=(
                                    f"pack {args[0]} generation {number}: retained lock "
                                    + ("absent" if damaged is None else "invalid")
                                ),
                                cwd=tmp_path,
                                stdin=subprocess.DEVNULL,
                                timeout=120,
                            )
                            assert retained_failure.returncode != 0
                            diagnostic = retained_failure.stdout + retained_failure.stderr
                            assert (
                                "pack healthy: recorded dependency lock missing or modified"
                                in diagnostic
                            ), diagnostic
                            assert entry.artifact_digest in diagnostic, diagnostic
                            assert f"pack healthy: {dependency.name}:" in diagnostic, diagnostic
                            assert f"retained base {base_id} is missing or linked" in diagnostic, (
                                diagnostic
                            )
                            for path in engine_wheels:
                                name = parse_wheel_filename(path.name)[0]
                                assert (
                                    f"offline snapshot wheel missing or corrupt: {name}"
                                    in diagnostic
                                ), diagnostic
                            assert retained_snapshot() == damaged_before
                    finally:
                        retained_lock.write_bytes(retained_bytes)
            finally:
                unavailable_base.rename(base)
                for index, path in enumerate(engine_wheels):
                    (held_wheels / str(index)).rename(path)
                files[source_url] = source_bytes
                dependency.write_bytes(dependency_bytes)
            binding = releases[entries.index(entry)]["installLocks"]["fixture-cpu"]
            for part, part_binding in (("main", binding), ("shared", binding["parts"]["shared"])):
                fault_url = "/static/" + part_binding["url"]
                valid_lock = files[fault_url]
                fault_before = retained_snapshot()
                files[fault_url] = b"x" * len(valid_lock)
                try:
                    part_failure = run_with_diagnostics(
                        refused.args,
                        label=f"pack {args[0]} generation {number}: {part} lock corrupt",
                        cwd=tmp_path,
                        stdin=subprocess.DEVNULL,
                        timeout=120,
                    )
                    assert part_failure.returncode != 0
                    assert "dependency lock" in part_failure.stdout + part_failure.stderr
                    assert retained_snapshot() == fault_before
                finally:
                    files[fault_url] = valid_lock
            for identity in ("healthy", "healthy~shared"):
                previous_history = history(root)
                previous = root / "builds" / str(number - 1)
                previous_record = Generation.read(previous / "build.json")
                failed_build = run_with_diagnostics(
                    refused.args,
                    label=f"pack {args[0]} generation {number}: {identity} build failure",
                    cwd=tmp_path,
                    stdin=subprocess.DEVNULL,
                    timeout=120,
                    env={**os.environ, "DINKSTER_TEST_FAIL_PACK": identity},
                )
                assert failed_build.returncode != 0
                assert "injected pack environment failure: " + identity in (
                    failed_build.stdout + failed_build.stderr
                )
                assert (root / "current").read_text() == f"{number - 1}\n"
                assert history(root) == previous_history
                assert previous_record.drift(previous) == ()
                if number == 3:
                    assert_part_values(previous, 31)
                assert not (root / "builds" / str(number)).exists()
            command = run_with_diagnostics(
                [
                    str(python),
                    "-I",
                    "-m",
                    "dinkster.cli",
                    "pack",
                    "--root",
                    str(root),
                    *args,
                    "--yes",
                ],
                label=f"pack {args[0]} generation {number}: healthy command",
                cwd=tmp_path,
                stdin=subprocess.DEVNULL,
                timeout=120,
                env={
                    **os.environ,
                    "TMPDIR": review_temp.name,
                    "TEMP": review_temp.name,
                    "TMP": review_temp.name,
                },
            )
            assert command.returncode == 0, command.stdout + command.stderr
            assert f"activated snapshot {number}" in command.stdout
            assert (root / "current").read_text() == f"{number}\n"
            generation = root / "builds" / str(number)
            software = Generation.read(generation / "build.json")
            assert software.engine_release == initial["engine"]["release"]
            assert software.base == initial["base"]["fixture-cpu"]["id"]
            locked = Lockfile.from_record_json((generation / "dinkster.lock").read_text())
            assert locked.get("healthy") == replace(
                entry, source=f"registry:http://127.0.0.1:{server.server_port}"
            )
            assert_part_values(generation, value)
            assert len(locked.packs) == 1
            assert _run(root, "stop", "--yes")[0] == 0
        for identity, version in (("healthy", "1.0.0"), ("healthy~shared", "9.0")):
            filename = f"fixture_helper-{version}-py3-none-any.whl"
            wheel_paths = {tmp_path / filename, *store.joinpath("wheels").rglob(filename)}
            intact = {path: path.read_bytes() for path in wheel_paths}
            try:
                for path, payload in intact.items():
                    path.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
                restore_before = retained_snapshot()
                refused_restore = run_with_diagnostics(
                    [
                        str(python),
                        "-I",
                        "-m",
                        "dinkster_supervisor.environment",
                        "--root",
                        str(root),
                        "restore",
                        "2",
                        "--yes",
                        "--json",
                    ],
                    label=f"installed restore: {identity} dependency corrupt",
                    cwd=tmp_path,
                    stdin=subprocess.DEVNULL,
                    timeout=120,
                )
                assert refused_restore.returncode == 0, (
                    refused_restore.stdout + refused_restore.stderr
                )
                refusal = json.loads(refused_restore.stdout)
                assert refusal["status"] == "approval-required"
                assert any(
                    row.get("identity") == identity for row in refusal["restorePlan"]["missing"]
                ), refusal
                assert (root / "current").read_text() == "3\n"
                assert retained_snapshot() == restore_before
            finally:
                for path, payload in intact.items():
                    path.write_bytes(payload)
        restore_command = [
            str(python),
            "-I",
            "-m",
            "dinkster_supervisor.environment",
            "--root",
            str(root),
            "restore",
            "2",
            "--yes",
            "--json",
        ]
        for identity in ("healthy", "healthy~shared"):
            previous_history = history(root)
            previous = root / "builds/3"
            previous_record = Generation.read(previous / "build.json")
            failed_restore = run_with_diagnostics(
                restore_command,
                label=f"installed restore: {identity} build failure",
                cwd=tmp_path,
                stdin=subprocess.DEVNULL,
                timeout=120,
                env={**os.environ, "DINKSTER_TEST_FAIL_PACK": identity},
            )
            assert failed_restore.returncode != 0
            assert "injected pack environment failure: " + identity in (
                failed_restore.stdout + failed_restore.stderr
            )
            assert (root / "current").read_text() == "3\n"
            assert history(root) == previous_history
            assert previous_record.drift(previous) == ()
            assert_part_values(previous, 79)
            assert not (root / "builds/4").exists()
        restored = run_with_diagnostics(
            restore_command,
            label="installed public restore of both parts",
            cwd=tmp_path,
            stdin=subprocess.DEVNULL,
            timeout=120,
        )
        assert restored.returncode == 0, restored.stdout + restored.stderr
        assert json.loads(restored.stdout)["current"] == 4
        assert (root / "current").read_text() == "4\n"
        assert_part_values(root / "builds/4", 31)
        code, diagnosis = _run(root, "doctor")
        assert code == 0 and diagnosis["status"] == "clean", diagnosis
        for identity, version in (("healthy", "1.0.0"), ("healthy~shared", "9.0")):
            metadata = next(
                (root / "builds/4/packs" / identity).rglob(
                    f"fixture_helper-{version}.dist-info/METADATA"
                )
            )
            intact_metadata = metadata.read_bytes()
            try:
                metadata.write_bytes(
                    intact_metadata.replace(f"Version: {version}".encode(), b"Version: 99.0")
                )
                code, drift = _run(root, "doctor")
                assert code != 0 and drift["status"] == "drift", drift
                assert any(
                    identity + ": fixture-helper: expected " in change
                    for change in drift["changes"]
                ), drift
            finally:
                metadata.write_bytes(intact_metadata)
        assert _run(root, "doctor")[1]["status"] == "clean"
        from dinkster_supervisor.environment_collection import store_collection_plan

        collected = store_collection_plan(root, store, ())
        for version in ("1.0.0", "1.1.0", "9.0", "9.1"):
            filename = f"fixture_helper-{version}-py3-none-any.whl"
            retained = tuple(store.joinpath("wheels").rglob(filename))
            assert retained
            assert all(
                path.parent.relative_to(store).as_posix() not in collected for path in retained
            )
        destination = tmp_path / "relocated-project"
        code, relocation = _run(root, "move", str(destination), "--yes")
        assert code == 0, relocation
        root = destination
        assert (root / "current").read_text() == "4\n"
        assert _run(root, "doctor")[1]["status"] == "clean"
        assert_part_values(root / "builds/4", 31)
        commands = [json.loads(line) for line in log.read_text().splitlines()]
        assert any(row[:2] == ["pip", "sync"] for row in commands), commands
        assert not any(row[:2] == ["pip", "compile"] for row in commands)
        assert requests and all(path.startswith("/static/") for path, _ in requests), requests
        request.node.add_report_section(
            "call",
            "Published pack resolver trap",
            f"launcher: {shutil.which('uv')}\n"
            f"compile negative control: {control.stderr}\n"
            f"guarded public lifecycle uv calls: {json.dumps(commands)}\n"
            "one parent item: install/update snapshots 2/3, exact restore snapshot 4; "
            "main/shared lock and construction faults preserved prior state; "
            "both dependency versions survived restore and relocation; "
            "doctor detected drift in either part and collection retained both wheel closures",
        )
    finally:
        _run(root, "stop", "--yes")
        server.shutdown()
        review_temp.cleanup()


@pytest.mark.parametrize(
    ("notice_state", "repair_action"),
    [("vulnerable", "fix-one"), ("vulnerable", "fix-all"), ("malicious", "fix-one")],
)
def test_managed_pack_install_requires_exact_security_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    notice_state: str,
    repair_action: str,
):
    import tomllib
    from importlib.metadata import version
    from uuid import UUID

    import test_installer
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_registry import LockedPack, Lockfile, artifact_digest
    from dinkster_security.store import SecurityStore
    from dinkster_workers.pack_lock import LockedDistribution, LockedWheel, PackLock
    from test_security_notices import NOTICE, _feed, _signed, _trust

    from dinkster.pack_archive import build_pack_archive

    engine_range = f">={version('dinkster-api')},<3"
    original_run = _run
    original_server = test_installer._serve_artifacts
    registry_files: dict[str, bytes] = {}

    def serve(files, requests):
        nonlocal registry_files
        registry_files = files
        return original_server(files, requests)

    class Observed(Exception):
        pass

    def run(root: Path, *arguments, **kwargs):
        if not arguments or arguments[0] != "packs-apply":
            return original_run(root, *arguments, **kwargs)
        registry = tomllib.loads((root / "registries.toml").read_text())["registries"]["official"][
            "endpoint"
        ]
        identity = artifact_digest((tmp_path / "healthy-1.0.0-py3-none-any.whl").read_bytes())
        key = Ed25519PrivateKey.generate()
        trust = _trust(key)
        trust["registry"] = registry
        security = SecurityStore(root / "security.sqlite3")
        security.provision_trust(json.dumps(trust).encode())
        feed = _feed(notice_state)
        feed["registry"] = registry
        feed["notices"][0]["release"].update(
            pack="healthy", version="1.0.0", artifactDigest=identity
        )
        security.import_feed(registry, _signed(feed, key))
        review = Path(arguments[arguments.index("--input") + 1])
        store = Path((root / "store").read_text().strip())
        for decision in ("pending", "denied") if notice_state == "vulnerable" else ("blocked",):
            if decision == "denied":
                security.answer(registry, UUID(NOTICE), 1, approved=False)
            before = {
                path: content_digest(path)
                for directory in (root, store)
                for path in directory.rglob("*")
                if path.is_file() and not path.is_symlink()
            }
            code, result = original_run(root, *arguments, **kwargs)
            assert code != 0, result
            diagnostic = json.dumps(result)
            for expected in ("healthy", "1.0.0", identity, NOTICE, "revision 1", decision):
                assert expected in diagnostic, diagnostic
            assert (root / "current").read_text() == "2\n"
            assert not (root / "builds/3").exists()
            assert not (review / "consumed").exists()
            assert {
                path: content_digest(path)
                for directory in (root, store)
                for path in directory.rglob("*")
                if path.is_file() and not path.is_symlink()
            } == before
        if notice_state == "malicious":
            raise Observed
        security.answer(registry, UUID(NOTICE), 1, approved=True)
        code, result = original_run(root, *arguments, **kwargs)
        assert code == 0 and result["current"] == 3, result

        feed["revision"] = 2
        feed["notices"][0].update(revision=2, previousRevision=1)
        security.import_feed(registry, _signed(feed, key))
        assert security.decision(registry, UUID(NOTICE), 2) == "pending"
        sibling = tmp_path / "sibling"
        shutil.copytree(tmp_path / "pack", sibling)
        manifest = sibling / "dinkster-pack.toml"
        manifest.write_text(manifest.read_text().replace("healthy", "sibling"))
        (sibling / "healthy").rename(sibling / "sibling")
        nodes = sibling / "sibling/__init__.py"
        nodes.write_text(nodes.read_text().replace("healthy.", "sibling."))
        (sibling / "pyproject.toml").write_text('[project]\nname="sibling"\nversion="1.0.0"\n')
        archive = tmp_path / "sibling-1.0.0-py3-none-any.whl"
        build_pack_archive(sibling, archive)
        payload = archive.read_bytes()
        entry = LockedPack(
            "sibling",
            "1.0.0",
            artifact_digest(payload),
            "dinkster",
            ("sibling",),
            "registry:official",
        )
        lock_path = tmp_path / "sibling-lock.json"
        PackLock("sibling", "fixture-cpu", ">=3.12", (), (), ()).write(lock_path)
        lock = lock_path.read_bytes()
        lock_url = "locks/" + artifact_digest(lock).replace(":", "/") + ".json"
        index = json.loads(registry_files["/static/packs/healthy/index.json"])
        release = {
            **test_installer._static_release(entry, payload),
            "engine": engine_range,
            "installLocks": {
                "fixture-cpu": {
                    **index["items"][0]["installLocks"]["fixture-cpu"],
                    "artifactDigest": entry.artifact_digest,
                    "digest": artifact_digest(lock),
                    "size": len(lock),
                    "url": lock_url,
                }
            },
        }
        registry_files.update(test_installer._static_indexes([*index["items"], release]))
        registry_files["/static/" + lock_url] = lock
        registry_files["/static/" + release["wheels"][0]["url"]] = payload
        retained_review = tmp_path / "retained-review"
        code, plan = original_run(
            root, "packs-plan", "sibling@1.0.0", "--output", str(retained_review)
        )
        assert code == 0, plan
        code, result = original_run(
            root,
            "packs-apply",
            "--input",
            str(retained_review),
            "--approval",
            plan["approval"],
            timeout=120,
        )
        assert code == 0 and result["current"] == 4, result
        assert security.decision(registry, UUID(NOTICE), 2) == "pending"
        assert {
            entry.pack
            for entry in Lockfile.from_record_json(
                (root / "builds/4/dinkster.lock").read_text()
            ).packs
        } == {"healthy", "sibling"}
        repair_pack = tmp_path / "repair-pack"
        shutil.copytree(tmp_path / "pack", repair_pack)
        for name in ("dinkster-pack.toml", "pyproject.toml"):
            path = repair_pack / name
            path.write_text(path.read_text().replace("1.0.0", "1.1.0"))
        repair_archive = tmp_path / "healthy-1.1.0-py3-none-any.whl"
        build_pack_archive(repair_pack, repair_archive)
        repair_payload = repair_archive.read_bytes()
        repaired = replace(
            entry,
            pack="healthy",
            version="1.1.0",
            artifact_digest=artifact_digest(repair_payload),
            claims=("healthy",),
        )
        repair_lock = PackLock("healthy", "fixture-cpu", ">=3.12", (), (), ()).to_json().encode()
        repair_url = "locks/" + artifact_digest(repair_lock).replace(":", "/") + ".json"
        repair_release = {
            **test_installer._static_release(repaired, repair_payload),
            "engine": engine_range,
            "installLocks": {
                "fixture-cpu": {
                    **release["installLocks"]["fixture-cpu"],
                    "artifactDigest": repaired.artifact_digest,
                    "digest": artifact_digest(repair_lock),
                    "size": len(repair_lock),
                    "url": repair_url,
                }
            },
        }
        registry_files.update(
            test_installer._static_indexes([*index["items"], release, repair_release])
        )
        registry_files["/static/" + repair_url] = repair_lock
        registry_files["/static/" + repair_release["wheels"][0]["url"]] = repair_payload
        registry_files["/v1/packs/healthy/versions/1.1.0"] = json.dumps(
            {
                "packName": "healthy",
                "version": "1.1.0",
                "state": "active",
                "artifact": {"digest": repaired.artifact_digest},
                "manifest": {
                    "dinkster": engine_range,
                    "pythonRequirements": [],
                    "pythonExtraRequirements": {},
                    "dependencies": [],
                },
            }
        ).encode()

        sibling_repaired = None
        sibling_notice = None
        if repair_action == "fix-all":
            from copy import deepcopy
            from uuid import uuid4

            for name in ("dinkster-pack.toml", "pyproject.toml"):
                path = sibling / name
                path.write_text(path.read_text().replace("1.0.0", "1.1.0"))
            sibling_archive = tmp_path / "sibling-1.1.0-py3-none-any.whl"
            build_pack_archive(sibling, sibling_archive)
            sibling_payload = sibling_archive.read_bytes()
            sibling_repaired = replace(
                entry, version="1.1.0", artifact_digest=artifact_digest(sibling_payload)
            )
            sibling_lock = (
                PackLock("sibling", "fixture-cpu", ">=3.12", (), (), ()).to_json().encode()
            )
            sibling_url = "locks/" + artifact_digest(sibling_lock).replace(":", "/") + ".json"
            sibling_release = {
                **test_installer._static_release(sibling_repaired, sibling_payload),
                "engine": engine_range,
                "installLocks": {
                    "fixture-cpu": {
                        **release["installLocks"]["fixture-cpu"],
                        "artifactDigest": sibling_repaired.artifact_digest,
                        "digest": artifact_digest(sibling_lock),
                        "size": len(sibling_lock),
                        "url": sibling_url,
                    }
                },
            }
            registry_files.update(
                test_installer._static_indexes(
                    [*index["items"], release, repair_release, sibling_release]
                )
            )
            registry_files["/static/" + sibling_url] = sibling_lock
            registry_files["/static/" + sibling_release["wheels"][0]["url"]] = sibling_payload
            registry_files["/v1/packs/sibling/versions/1.1.0"] = json.dumps(
                {
                    "packName": "sibling",
                    "version": "1.1.0",
                    "state": "active",
                    "artifact": {"digest": sibling_repaired.artifact_digest},
                    "manifest": {
                        "dinkster": engine_range,
                        "pythonRequirements": [],
                        "pythonExtraRequirements": {},
                        "dependencies": [],
                    },
                }
            ).encode()
            sibling_notice = deepcopy(feed["notices"][0])
            sibling_notice.update(id=str(uuid4()), revision=1)
            sibling_notice.pop("previousRevision", None)
            sibling_notice["release"].update(pack="sibling", artifactDigest=entry.artifact_digest)
            feed["revision"] = 3
            feed["notices"].append(sibling_notice)
            security.import_feed(registry, _signed(feed, key))

        after_build = ""
        security_command = [
            sys.executable,
            "-m",
            "dinkster_supervisor.environment",
            "--root",
            str(root),
            "security",
            "--json",
        ]

        def repair(*arguments: str):
            if repair_action == "fix-all" and "--pack" in arguments:
                assert arguments[:2] == ("--pack", "healthy")
                arguments = arguments[2:]
            command = [*security_command, repair_action, *arguments]
            if after_build:
                command[1:3] = [
                    "-c",
                    f"""
from pathlib import Path
import sys
from dinkster_supervisor import environment, environment_pack_install
from dinkster_supervisor.environment_state import Generation
build = environment_pack_install.build_generation
def interrupt(**kwargs):
    generation = build(**kwargs)
    target = kwargs['root'] / 'builds' / str(kwargs['number'])
    sealed = Generation.read(target / 'build.json')
    assert sealed.number == kwargs['number']
    assert not sealed.drift(target)
    Path({str(tmp_path / "built-replacement")!r}).write_text(str(generation.number))
    if {after_build!r} == 'failed':
        lock = Path(sys.argv[sys.argv.index('--input') + 1]) / 'locks/healthy.json'
        lock.write_bytes(lock.read_bytes() + b' ')
    elif {after_build!r} == 'interrupted':
        import os
        os._exit(74)
    elif {after_build!r} == 'activation-cancelled':
        activate = environment_pack_install.activate
        def cancel_before_selection(root, journal, *, revalidate):
            def cancel():
                Path({str(tmp_path / "repair-progress.json.cancel")!r}).touch()
                revalidate()
            activate(root, journal, revalidate=cancel)
        environment_pack_install.activate = cancel_before_selection
    else:
        Path({str(tmp_path / "repair-progress.json.cancel")!r}).touch()
    return generation
environment_pack_install.build_generation = interrupt
environment.main()
""",
                ]
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if after_build == "interrupted" and completed.returncode == 74:
                return completed.returncode, {}
            assert completed.stdout, completed.stderr
            return completed.returncode, json.loads(completed.stdout)

        current = root / "builds/4"
        original_sources = (current / "dinkster.lock").read_bytes()
        original_lock = (current / "packs/healthy/pack-lock.json").read_bytes()
        code, preview = repair("--pack", "healthy")
        assert code == 0 and preview["status"] == "planned", preview
        expected_lock = (
            PackLock(
                "healthy",
                "fixture-cpu",
                ">=3.12",
                (),
                (registry + "/static/fixture-cpu/simple/",),
                (
                    LockedDistribution(
                        "healthy",
                        "1.1.0",
                        (
                            LockedWheel(
                                repair_archive.name,
                                len(repair_payload),
                                hashlib.sha256(repair_payload).hexdigest(),
                                registry + "/static/" + repair_release["wheels"][0]["url"],
                                registry,
                            ),
                        ),
                    ),
                ),
            )
            .to_json()
            .encode()
        )
        assert preview["metadata"]["dependencyLocks"]["healthy"] == json.loads(expected_lock)
        repaired_review = tmp_path / "security-review"
        if notice_state == "malicious":
            human = subprocess.run(
                [
                    *security_command[:-1],
                    "fix-one",
                    "--pack",
                    "healthy",
                    "--output",
                    str(repaired_review),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert human.returncode == 0, human.stderr
            for expected in (
                repaired.artifact_digest,
                hashlib.sha256(repair_payload).hexdigest(),
                "Exact dependency locks:",
                "Engine and base are retained",
                "Workflow impacts are unavailable offline",
                str(repaired_review),
                "--input DIR --approval DIGEST",
            ):
                assert expected in human.stdout
            approval = next(
                line.removeprefix("Approval digest: ")
                for line in human.stdout.splitlines()
                if line.startswith("Approval digest: ")
            )
            code, planned = 0, {"status": "planned", "approval": approval}
        else:
            code, planned = repair("--pack", "healthy", "--output", str(repaired_review))
        assert code == 0 and planned["status"] == "planned", planned
        assert (repaired_review / "locks/healthy.json").read_bytes() == expected_lock
        assert (root / "current").read_text() == "4\n"
        code, refused = repair("--input", str(repaired_review), "--approval", "sha256:" + "0" * 64)
        assert code != 0 and "approval" in refused["error"], refused
        assert not (repaired_review / "consumed").exists()
        reviewed_lock = repaired_review / "locks/healthy.json"
        reviewed_lock.write_bytes(expected_lock + b"\n")
        try:
            code, refused = repair(
                "--input", str(repaired_review), "--approval", planned["approval"]
            )
            assert code != 0 and "inputs changed" in refused["error"], refused
        finally:
            reviewed_lock.write_bytes(expected_lock)
        registry_path = root / "registries.toml"
        registry_bytes = registry_path.read_bytes()
        registry_path.write_bytes(registry_bytes + b"\n# changed registry inputs\n")
        try:
            code, refused = repair(
                "--input", str(repaired_review), "--approval", planned["approval"]
            )
            assert code != 0 and "environment changed" in refused["error"], refused
        finally:
            registry_path.write_bytes(registry_bytes)
        assert not (repaired_review / "consumed").exists()
        assert (root / "current").read_text() == "4\n"
        progress = tmp_path / "repair-progress.json"
        cancellation = progress.with_name(progress.name + ".cancel")
        cancellation.write_text("cancel")
        code, cancelled = repair(
            "--input",
            str(repaired_review),
            "--approval",
            planned["approval"],
            "--progress",
            str(progress),
        )
        assert code != 0 and "cancelled" in cancelled["error"], cancelled
        assert (root / "current").read_text() == "4\n"
        assert not (root / "builds/5").exists()
        assert not (repaired_review / "consumed").exists()
        cancellation.unlink()
        if repair_action == "fix-all":
            preserved = {
                path: content_digest(path)
                for path in (root / "builds").rglob("*")
                if path.is_file() and not path.is_symlink()
            }
            for outcome in ("failed", "cancelled", "activation-cancelled"):
                after_build = outcome
                code, refused = repair(
                    "--input",
                    str(repaired_review),
                    "--approval",
                    planned["approval"],
                    "--progress",
                    str(progress),
                )
                assert code != 0, refused
                assert (tmp_path / "built-replacement").read_text() == "5"
                assert refused["current"] == 4
                assert refused["recovery"]["state"] == (
                    "failed" if outcome == "failed" else "cancelled"
                ), refused
                assert refused["recovery"]["previous"] == 4
                assert refused["recovery"]["target"] == 5
                assert "new repair plan" in refused["recovery"]["action"]
                assert (root / "current").read_text() == "4\n"
                assert not (root / "builds/5").exists()
                assert {
                    path: content_digest(path)
                    for path in (root / "builds").rglob("*")
                    if path.is_file() and not path.is_symlink()
                } == preserved
                assert security.decision(registry, UUID(NOTICE), 2) == "pending"
                (tmp_path / "built-replacement").unlink()
                cancellation.unlink(missing_ok=True)
                observation = subprocess.run(
                    [*security_command, "list"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                inspected = json.loads(observation.stdout)
                assert observation.returncode == 0, inspected
                assert inspected["security"]["recovery"] == refused["recovery"]
                repaired_review = tmp_path / (outcome + "-new-review")
                after_build = ""
                code, planned = repair("--pack", "healthy", "--output", str(repaired_review))
                assert code == 0, planned
            after_build = "interrupted"
            code, interrupted = repair(
                "--input", str(repaired_review), "--approval", planned["approval"]
            )
            assert code == 74, interrupted
            assert (tmp_path / "built-replacement").read_text() == "5"
            assert (root / "builds/5/build.json").is_file()
            after_build = ""
            code, refused = repair(
                "--input", str(repaired_review), "--approval", planned["approval"]
            )
            assert code != 0, refused
            assert refused["recovery"]["state"] == "interrupted", refused
            assert refused["recovery"]["previous"] == 4
            assert refused["recovery"]["target"] == 5
            assert refused["recovery"]["current"] == 4
            assert "explicit environment repair" in refused["recovery"]["action"]
            observation = subprocess.run(
                [*security_command, "list"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            inspected = json.loads(observation.stdout)
            assert observation.returncode == 0, inspected
            assert inspected["security"]["recovery"] == refused["recovery"]
            assert {
                path: content_digest(path)
                for path in (root / "builds").rglob("*")
                if path.is_file()
                and not path.is_symlink()
                and not path.is_relative_to(root / "builds/5")
            } == preserved
            assert security.decision(registry, UUID(NOTICE), 1) == "approved"
            assert security.decision(registry, UUID(NOTICE), 2) == "pending"
            code, recovered = original_run(root, "start", "--yes")
            assert code == 0 and recovered["current"] == 4, recovered
            assert not (root / "builds/5").exists()
            repaired_review = tmp_path / "interrupted-new-review"
            code, planned = repair("--output", str(repaired_review))
            assert code == 0, planned
        code, applied = repair(
            "--input",
            str(repaired_review),
            "--approval",
            planned["approval"],
            "--progress",
            str(progress),
        )
        assert code == 0 and applied["current"] == 5, applied
        assert applied["recovery"]["state"] == "applied"
        if repair_action == "fix-all":
            assert sibling_repaired is not None and sibling_notice is not None
            selected_sources = Lockfile.from_record_json(
                (root / "builds/5/dinkster.lock").read_text()
            )
            selected_sibling = selected_sources.get("sibling")
            assert selected_sibling is not None
            assert selected_sibling.version == "1.1.0"
            assert selected_sibling.artifact_digest == sibling_repaired.artifact_digest
            sibling_result = root / "builds/5/packs/sibling/pack-lock.json"
            assert (
                sibling_result.read_bytes() == (repaired_review / "locks/sibling.json").read_bytes()
            )
            assert (
                current / "packs/sibling/pack-lock.json"
            ).read_bytes() != sibling_result.read_bytes()
            assert security.decision(registry, UUID(sibling_notice["id"]), 1) == "pending"
        selected = Lockfile.from_record_json((root / "builds/5/dinkster.lock").read_text())
        selected_pack = selected.get("healthy")
        assert selected_pack is not None
        assert selected_pack.artifact_digest == repaired.artifact_digest
        assert (root / "builds/5/packs/healthy/pack-lock.json").read_bytes() == expected_lock
        assert (current / "dinkster.lock").read_bytes() == original_sources
        assert (current / "packs/healthy/pack-lock.json").read_bytes() == original_lock
        assert security.decision(registry, UUID(NOTICE), 2) == "pending"
        raise Observed

    monkeypatch.setattr(test_installer, "_serve_artifacts", serve)
    monkeypatch.setattr(sys.modules[__name__], "_run", run)
    with pytest.raises(Observed):
        test_fresh_install_engine_update_pack_install_and_exact_restore(
            tmp_path, monkeypatch, capsys, "supervisor", "pack"
        )


@pytest.mark.parametrize(
    ("pack_route", "notice_kind"),
    [
        ("supervisor", "pack"),
        ("command", "pack"),
        ("supervisor", "dependency"),
        ("project", "pack"),
        ("project-fork", "pack"),
    ],
)
def test_fresh_install_engine_update_pack_install_and_exact_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pack_route: str,
    notice_kind: str,
):
    from importlib.metadata import version

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_registry import LockedPack, Lockfile, artifact_digest
    from dinkster_security.store import SecurityStore
    from dinkster_workers.boundary import PROTOCOL_VERSION
    from dinkster_workers.pack_lock import LockedDistribution, LockedWheel, PackLock
    from test_doctor import HEALTHY_MANIFEST, HEALTHY_NODES
    from test_environment_generations import _workspace_tree
    from test_installer import _serve_artifacts, _static_indexes, _static_release, run_cli
    from test_security_notices import _feed, _signed, _trust

    from dinkster.pack_archive import build_pack_archive
    from tests.fixtures.environments import build as publisher

    original_wheel, encode = publisher.wheel, publisher.canonical_json
    engine_range = f">={version('dinkster-api')},<3"
    api_wheels = tmp_path / "api-wheels"
    subprocess.run(
        ["uv", "build", "--package", "dinkster-api", "--wheel", "--out-dir", str(api_wheels)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    api_wheel = next(api_wheels.glob("*.whl"))

    def published_wheel(*args, **kwargs):
        path = original_wheel(*args, **kwargs, pack_tools=True)
        if path.name.startswith("fixture_base-"):
            shutil.copy2(api_wheel, path.parent / api_wheel.name)
        return path

    def canonical_json(document: dict) -> bytes:
        if "workerProtocol" in document:
            document["workerProtocol"] = PROTOCOL_VERSION
        if (
            document.get("format") == "dinkster.base/1"
            and "dinkster-api" not in document["replaces"]
        ):
            # Shared children inherit the API; its bytes need sealed parent provenance.
            document["wheels"].append(
                {
                    **publisher.artifact(api_wheel.name, api_wheel.read_bytes(), key="filename"),
                    "name": "dinkster-api",
                    "version": version("dinkster-api"),
                    "lockedVersion": version("dinkster-api"),
                    "index": "https://pypi.org/simple",
                    "url": "https://example.invalid/" + api_wheel.name,
                    "verification": "lock",
                }
            )
            document["replaces"].append("dinkster-api")
        return encode(document)

    monkeypatch.setattr(publisher, "wheel", published_wheel)
    monkeypatch.setattr(publisher, "standalone_tree", _workspace_tree)
    monkeypatch.setattr(publisher, "canonical_json", canonical_json)
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    fixture = publisher.build(tmp_path / "fixture", "fixture-cpu", free_port())
    root, mirror = Path(fixture["root"]), Path(fixture["mirror"])
    initial = read_channel(Path(fixture["initialChannel"]), "nightly")
    updated = read_channel(Path(fixture["updatedChannel"]), "nightly")
    empty_catalog = tmp_path / "empty.lock"
    empty_catalog.write_text(Lockfile.of([]).record_json())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    catalog_flags = ("--catalog-lock", str(empty_catalog), "--artifacts", str(artifacts))
    pack = tmp_path / "pack"
    pack.mkdir()
    dependency = wheel(tmp_path, "fixture_helper", "1.0", 38)
    requirements = ("fixture-helper>=1",) if notice_kind == "dependency" else ()
    (pack / "dinkster-pack.toml").write_text(
        HEALTHY_MANIFEST.replace('name = "healthy-nodes"', 'name = "healthy"')
        .replace("healthy_nodes:", "healthy:")
        .replace('requires = ["numpy>=1.26"]', f"requires = {list(requirements)!r}")
        .replace("[pack]\n", f'[pack]\nversion = "1.0.0"\nengine = "{engine_range}"\n')
    )
    (pack / "healthy").mkdir()
    marker = tmp_path / "healthy-imported"
    (pack / "healthy/__init__.py").write_text(
        ("import fixture_helper\nassert fixture_helper.VALUE == 38\n" if requirements else "")
        + f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        + (
            "import os\nif os.environ.get('DINKSTER_TEST_FAIL_PACK') == 'healthy':\n"
            "    raise RuntimeError('injected pack environment failure')\n"
            if pack_route == "project-fork"
            else ""
        )
        + HEALTHY_NODES.replace(
            '        "healthy.tag",', '        "healthy.tag",\n        may_hold_resident=True,'
        )
    )
    (pack / "pyproject.toml").write_text('[project]\nname="healthy"\nversion="1.0.0"\n')
    archive = tmp_path / "healthy-1.0.0-py3-none-any.whl"
    build_pack_archive(pack, archive)
    payload = archive.read_bytes()
    entry = LockedPack(
        "healthy", "1.0.0", artifact_digest(payload), "dinkster", ("healthy",), "registry:official"
    )
    lock_path = tmp_path / "healthy.pack-lock.json"
    PackLock(
        "healthy",
        "fixture-cpu",
        ">=3.12",
        requirements,
        (),
        (
            LockedDistribution(
                "fixture-helper",
                "1.0",
                (
                    LockedWheel(
                        dependency.name,
                        dependency.stat().st_size,
                        content_digest(dependency)[7:],
                        dependency.as_uri(),
                        "https://registry.example.test",
                    ),
                ),
            ),
        )
        if requirements
        else (),
    ).write(lock_path)
    lock = lock_path.read_bytes()
    lock_url = "locks/" + artifact_digest(lock).replace(":", "/") + ".json"
    release = {
        **_static_release(entry, payload),
        "engine": engine_range,
        "installLocks": {
            "fixture-cpu": {
                "baseId": initial["base"]["fixture-cpu"]["id"],
                "artifactDigest": entry.artifact_digest,
                "digest": artifact_digest(lock),
                "size": len(lock),
                "url": lock_url,
            }
        },
    }
    registry_files: dict[str, bytes | Callable[[], bytes]] = {
        **_static_indexes([release]),
        "/static/" + lock_url: lock,
        "/static/" + release["wheels"][0]["url"]: payload,
    }
    registry_requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(registry_files, registry_requests)
    try:
        setup = fixture["commands"]["setup"]
        code, result = _run(
            root,
            *setup[setup.index("setup") : -1],
            *catalog_flags,
            "--inference-pack",
            "healthy=isolated",
            timeout=120,
        )
        assert code == 0 and result["current"] == 1, result
        admissions = [(root / "builds/1/inference-process.json").read_text()]
        assert _run(root, "stop", "--yes")[0] == 0
        shutil.copyfile(fixture["updatedChannel"], mirror / "channels/nightly.json")
        admission_flags = ("--inference-pack", "healthy=auto") if pack_route == "command" else ()
        code, result = _run(root, "update", *catalog_flags, *admission_flags, "--yes", timeout=120)
        assert code == 0 and result["current"] == 2, result
        admissions.append((root / "builds/2/inference-process.json").read_text())
        assert _run(root, "stop", "--yes")[0] == 0
        (root / "registries.toml").write_text(
            "[registries.official]\n"
            f'endpoint="http://127.0.0.1:{server.server_port}"\ndefault=true\n'
        )
        review = tmp_path / "review"
        if pack_route == "command":
            store = Path((root / "store").read_text().strip())
            before = {
                path: content_digest(path)
                for directory in (root, store)
                for path in directory.rglob("*")
                if path.is_file()
            }
            registry_config = tmp_path / "external-registries.toml"
            registry_text = (root / "registries.toml").read_text()
            registry_config.write_text(registry_text)
            command = (
                "--root",
                str(root),
                "--registries",
                str(registry_config),
                "install",
                "healthy@1.0.0",
            )
            with monkeypatch.context() as terminal:
                terminal.setattr(sys, "stdin", io.StringIO())
                with pytest.raises(SystemExit):
                    run_cli(*command)
                refusal = capsys.readouterr()
                assert "--yes" in refusal.err
                assert "Pack payload upper bound:" in refusal.out
                assert "proposed snapshot: 3" in refusal.out
                assert "healthy: absent -> 1.0.0" in refusal.out
                assert "Source healthy: download required" in refusal.out
                terminal.setattr(sys.stdin, "isatty", lambda: True)
                terminal.setattr("builtins.input", lambda _: "no")
                run_cli(*command)
                assert "nothing changed" in capsys.readouterr().out
            assert {
                path: content_digest(path)
                for directory in (root, store)
                for path in directory.rglob("*")
                if path.is_file()
            } == before
            run_cli(*command, "--plan", str(review))
            capsys.readouterr()
            assert registry_requests and all(
                "/wheels/" not in path for path, _ in registry_requests
            ), registry_requests
            saved = json.loads(review.read_bytes())
            registry_config.write_text(registry_text + "\n# changed configuration\n")
            with pytest.raises(SystemExit):
                run_cli("--root", str(root), "apply", str(review))
            assert "stale" in capsys.readouterr().err
            registry_config.write_text(registry_text)
            tampered = tmp_path / "tampered.json"
            malformed = {**saved, "registryArguments": ["--help"]}
            tampered.write_text(json.dumps(malformed))
            with pytest.raises(SystemExit):
                run_cli("--root", str(root), "apply", str(tampered))
            assert "invalid pack plan" in capsys.readouterr().err
            saved["review"]["current"] = 999
            tampered.write_text(json.dumps(saved))
            with pytest.raises(SystemExit):
                run_cli("--root", str(root), "apply", str(tampered))
            assert "stale" in capsys.readouterr().err
            run_cli("--root", str(root), "apply", str(review))
            output = capsys.readouterr().out
            assert "activated snapshot 3" in output
            assert "Shared inference members: healthy" in output
        else:
            from dinkster_library import LibraryClient

            project_arguments: tuple[str, ...] = ()
            scope_arguments: tuple[str, ...] = ()
            library = tmp_path / "bound-library"
            identity = (root / "environment-id").read_text().strip()
            sibling: object = None
            fork_destination = tmp_path / "separate-environment"
            if pack_route in {"project", "project-fork"}:
                settings = json.loads((root / "environment.json").read_bytes())
                settings["libraryRoot"] = str(library)
                (root / "environment.json").write_text(json.dumps(settings))
                monkeypatch.delenv("DINKSTER_LIBRARY_ROOT", raising=False)
                with LibraryClient(library) as helper:
                    for identifier in (
                        "film",
                        "sibling",
                        *(f"shared-{index:03}" for index in range(199)),
                    ):
                        helper.call("projects.register", id=identifier)
                        helper.call(
                            "projects.patch",
                            id=identifier,
                            revision=1,
                            patch={"environment": {"id": identity}},
                        )
                project_arguments = ("--project", "film", "--revision", "2")
                scope_arguments = ("--scope", "every-project")
                if pack_route == "project-fork":
                    (root / "credentials.json").write_text('{"testOnly": "not copied"}')
                    project_arguments += ("--destination", str(fork_destination))
                    scope_arguments = ("--scope", "only-project")
            progress = tmp_path / "progress.json"
            code, planned = _run(
                root,
                "packs-plan",
                "healthy@1.0.0",
                "--output",
                str(review),
                "--progress",
                str(progress),
                *project_arguments,
            )
            assert code == 0, planned
            assert planned["packPlan"]["packChanges"] == [
                {
                    "pack": "healthy",
                    "kind": "added",
                    "sourceChanged": True,
                    "dependenciesChanged": True,
                }
            ]
            assert (
                json.loads((review / "plan.json").read_text())["packChanges"]
                == planned["packPlan"]["packChanges"]
            )
            observation = json.loads(progress.read_text())
            assert observation["sequence"] > 1
            assert observation["stage"] == "retaining-review"
            assert "approval" not in observation
            assert len(history(root)) == 2
            progress.with_name(progress.name + ".cancel").touch()
            cancelled_review = tmp_path / "cancelled-review"
            code, refused = _run(
                root,
                "packs-plan",
                "healthy@1.0.0",
                "--output",
                str(cancelled_review),
                "--progress",
                str(progress),
            )
            assert code != 0 and "cancelled" in refused["error"], refused
            assert not cancelled_review.exists()
            assert len(history(root)) == 2
            if pack_route in {"project", "project-fork"}:
                project_review = planned["packPlan"]["projectReview"]
                assert project_review["environment"] == identity
                assert project_review["library"] == str(library)
                assert [item["project"]["id"] for item in project_review["projects"]] == [
                    "film",
                    *(f"shared-{index:03}" for index in range(199)),
                    "sibling",
                ]
                apply_args = (
                    "packs-apply",
                    "--input",
                    str(review),
                    "--approval",
                    planned["approval"],
                )
                code, refused = _run(root, *apply_args)
                assert code == 1 and "requires explicit" in refused["error"], refused
                assert not (review / "consumed").exists()
                if pack_route == "project-fork":
                    code, refused = _run(root, *apply_args, "--scope", "every-project")
                    assert code == 1 and "Only this project" in refused["error"], refused
                    assert not fork_destination.exists()
                    fork_destination.mkdir()
                    code, refused = _run(root, *apply_args, *scope_arguments)
                    assert code == 1 and "new destination" in refused["error"], refused
                    assert not (review / "consumed").exists()
                    fork_destination.rmdir()
                with LibraryClient(library) as helper:
                    sibling = helper.call(
                        "projects.patch", id="sibling", revision=2, patch={"name": "Other film"}
                    )["project"]
                code, refused = _run(root, *apply_args, *scope_arguments)
                assert code == 1 and "projects changed" in refused["error"], refused
                assert not (review / "consumed").exists()
                assert len(history(root)) == 2
                review = tmp_path / "refreshed-project-review"
                code, planned = _run(
                    root, "packs-plan", "healthy@1.0.0", "--output", str(review), *project_arguments
                )
                assert code == 0, planned
            source_history = history(root)
            protected = {
                name: (root / name).read_bytes()
                for name in ("current", "environment.json", "environment-id", "store")
            }
            if pack_route == "project-fork":
                saved_plan = (review / "plan.json").read_bytes()
                substituted = json.loads(saved_plan)
                substituted["fork"]["destination"] = str(tmp_path / "substituted-environment")
                (review / "plan.json").write_text(json.dumps(substituted))
                code, refused = _run(
                    root,
                    "packs-apply",
                    "--input",
                    str(review),
                    "--approval",
                    planned["approval"],
                    *scope_arguments,
                )
                assert code == 1 and "approval does not match" in refused["error"], refused
                assert not (review / "consumed").exists()
                (review / "plan.json").write_bytes(saved_plan)
                with monkeypatch.context() as fault:
                    fault.setenv("DINKSTER_TEST_FAIL_PACK", "healthy")
                    code, refused = _run(
                        root,
                        "packs-apply",
                        "--input",
                        str(review),
                        "--approval",
                        planned["approval"],
                        *scope_arguments,
                    )
                assert code == 1 and "injected pack environment failure" in refused["error"], (
                    refused
                )
                assert not (fork_destination / "current").exists()
                assert not (fork_destination / "environment.json").exists()
                assert history(root) == source_history
                assert {name: (root / name).read_bytes() for name in protected} == protected
                with LibraryClient(library) as helper:
                    film = cast(
                        dict[str, object], helper.call("projects.get", id="film")["project"]
                    )
                    assert film["revision"] == 2
                    assert cast(dict[str, object], film["environment"])["id"] == identity
                    assert helper.call("projects.get", id="sibling")["project"] == sibling
                review = tmp_path / "retried-fork-review"
                fork_destination = tmp_path / "retried-separate-environment"
                project_arguments = (
                    *project_arguments[:-2],
                    "--destination",
                    str(fork_destination),
                )
                code, planned = _run(
                    root, "packs-plan", "healthy@1.0.0", "--output", str(review), *project_arguments
                )
                assert code == 0, planned
            code, result = _run(
                root,
                "packs-apply",
                "--input",
                str(review),
                "--approval",
                planned["approval"],
                *scope_arguments,
                timeout=120,
            )
            if pack_route == "project-fork":
                assert code == 0 and result["current"] == 1, result
                assert result["destination"] == str(fork_destination)
                fork_id = (fork_destination / "environment-id").read_text().strip()
                assert fork_id != identity
                assert history(root) == source_history
                assert {name: (root / name).read_bytes() for name in protected} == protected
                assert Generation.read(root / "builds/2/build.json").drift(root / "builds/2") == ()
                assert not (root / "builds/3").exists()
                assert not (fork_destination / "credentials.json").exists()
                assert json.loads((fork_destination / "environment.json").read_bytes())[
                    "libraryRoot"
                ] == str(library)
                with LibraryClient(library) as helper:
                    selected = cast(
                        dict[str, object], helper.call("projects.get", id="film")["project"]
                    )
                    assert selected["revision"] == 3
                    assert selected["environment"] == {
                        "id": fork_id,
                        "lastSnapshot": None,
                        "lastRunAt": None,
                    }
                    assert helper.call("projects.get", id="sibling")["project"] == sibling
                    shared = helper.call("projects.list", environment=identity, limit=200)
                    assert len(cast(list[object], shared["items"])) == 200
                    assert shared["cursor"] is None
                assert (
                    Lockfile.from_record_json(
                        (fork_destination / "builds/1/dinkster.lock").read_text()
                    ).get("healthy")
                    is not None
                )
                assert (
                    Generation.read(fork_destination / "builds/1/build.json").drift(
                        fork_destination / "builds/1"
                    )
                    == ()
                )
                assert not any(row["running"] for row in engine_status(fork_destination))
                assert result["inferenceAdmission"] == json.loads(
                    (fork_destination / "builds/1/inference-process.json").read_text()
                )
                return
            if pack_route == "project":
                with LibraryClient(library) as helper:
                    assert helper.call("projects.get", id="sibling")["project"] == sibling
                    assert cast(
                        dict[str, object], helper.call("projects.get", id="film")["project"]
                    )["environment"] == {
                        "id": identity,
                        "lastSnapshot": None,
                        "lastRunAt": None,
                    }
            assert code == 0 and result["current"] == 3, result
            assert result["inferenceAdmission"] == json.loads(
                (root / "builds/3/inference-process.json").read_text()
            )
        admissions.append((root / "builds/3/inference-process.json").read_text())
        code, listed = _run(root, "history")
        assert code == 0, listed
        records = listed["history"]
        assert [row["id"] for row in records] == [1, 2, 3]
        assert [row["generation"] for row in records] == [1, 2, 3]
        assert [row["reason"] for row in records] == ["setup", "update", "update"]
        snapshots = [row["snapshot"] for row in records]
        assert [row["engine"]["release"] for row in snapshots] == [
            initial["engine"]["release"],
            updated["engine"]["release"],
            updated["engine"]["release"],
        ]
        assert snapshots[0]["base"] == {
            "id": initial["base"]["fixture-cpu"]["id"],
            "variant": "fixture-cpu",
        }
        assert all(row["base"] == snapshots[0]["base"] for row in snapshots)
        assert all(row["tools"] == {"version": version("dinkster-supervisor")} for row in snapshots)
        assert all(row["inProcessPacks"] == [] for row in snapshots)
        assert [row["isolatedInferencePacks"] for row in snapshots] == (
            [["healthy"], [], []] if pack_route == "command" else [["healthy"]] * 3
        )
        assert [row["metadata"]["inference-process.json"] for row in snapshots] == admissions
        assert [json.loads(admission) for admission in admissions] == [
            {"format": "dinkster.inference-process/1", "members": [], "environment": None},
            {"format": "dinkster.inference-process/1", "members": [], "environment": None},
            {
                "format": "dinkster.inference-process/2",
                "members": ["healthy"],
                "environment": "inference/shared-inference",
                "parentVersions": {
                    name: version(name)
                    for name in ("torch", "dinkster-inference", "comfy-aimdo", "dinkster-api")
                },
            }
            if pack_route == "command"
            else {
                "format": "dinkster.inference-process/1",
                "members": [],
                "environment": None,
                "refusals": {
                    "healthy": {
                        "reason": "Pack 'healthy' is not admitted to shared inference: "
                        "'healthy': kept isolated by the per-pack inference switch",
                        "nodes": ["healthy.tagger"],
                    }
                },
            },
        ]
        assert all(
            json.loads(row["metadata"]["dinkster.lock"])["packs"] == [] for row in snapshots[:2]
        )
        assert Lockfile.from_record_json(snapshots[2]["metadata"]["dinkster.lock"]) == Lockfile.of(
            [replace(entry, source=f"registry:http://127.0.0.1:{server.server_port}")]
        )
        assert (
            snapshots[2]["metadata"]["packs/healthy/pack-lock.json"].encode("utf-8")
            == (root / "builds/3/packs/healthy/pack-lock.json").read_bytes()
        )
        if pack_route == "command":
            from dinkster_supervisor.environment_generations import restore_pack_sources

            transport = tmp_path / "restored-archives"
            restore_pack_sources(
                root / "builds/3",
                catalog_lock=root / "builds/3/dinkster.lock",
                artifacts=transport,
                project=root,
                store=tmp_path / "empty-store",
            )
            assert pack_archive_path(transport, entry.artifact_digest).read_bytes() == payload
            registry_files["/static/" + release["wheels"][0]["url"]] = b"x" * len(payload)
            unavailable = replace(entry, pack="missing-pack", artifact_digest="blake3:" + "a" * 64)
            failed_lock = tmp_path / "missing-sources.lock"
            failed_lock.write_text(Lockfile.of([entry, unavailable]).record_json())
            with pytest.raises(EnvironmentError) as missing_sources:
                restore_pack_sources(
                    root / "builds/3",
                    catalog_lock=failed_lock,
                    artifacts=tmp_path / "failed-archives",
                    project=root,
                    store=tmp_path / "empty-store",
                )
            assert entry.artifact_digest in str(missing_sources.value)
            assert unavailable.artifact_digest in str(missing_sources.value)
            assert not (tmp_path / "failed-archives").exists()
            registry_files["/static/" + release["wheels"][0]["url"]] = payload
        receipt_name = "packs/healthy/installed-wheels.json"
        assert (
            snapshots[2]["metadata"][receipt_name].encode("utf-8")
            == (root / "builds/3" / receipt_name).read_bytes()
        )
        generation = Generation.read(root / "builds/3/build.json")
        receipt = root / "builds/3" / receipt_name
        assert dict(generation.files)[receipt_name] == content_digest(receipt)
        original_receipt = receipt.read_bytes()
        receipt.write_bytes(b"{}\n")
        with pytest.raises(EnvironmentError, match="intact software metadata"):
            capture_software(receipt.parent.parent.parent, inspect_wheel_tags=False)
        receipt.write_bytes(original_receipt)
        assert "packs/healthy/pack-lock.json" not in snapshots[0]["metadata"]
        code, shown = _run(root, "history", "show", "2")
        assert code == 0 and shown["entry"] == records[1], shown
        assert {"field": "engine.version", "before": "1.0", "after": "2.0"} in records[1]["diff"]
        assert {
            "field": "metadata.dinkster.lock",
            "before": snapshots[1]["metadata"]["dinkster.lock"],
            "after": snapshots[2]["metadata"]["dinkster.lock"],
        } in records[2]["diff"]
        preserved = {path: path.read_bytes() for path in (root / "history").glob("*.json")}
        assert _run(root, "stop", "--yes")[0] == 0
        code, result = _run(root, "restore", "1", "--yes", timeout=120)
        assert code == 0 and result["current"] == 4 and result["exact"] is True, result
        code, listed = _run(root, "history")
        assert code == 0 and len(listed["history"]) == 4, listed
        restored = listed["history"][-1]
        assert listed["history"][:3] == records
        assert restored["generation"] == 4 and restored["restoredFrom"] == 1
        assert restored["reason"] == "restore" and restored["exact"] is True
        assert restored["substitutions"] == []
        assert restored["snapshot"] == snapshots[0]
        assert restored["recordedTools"] == snapshots[0]["tools"]
        assert (root / "current").read_text() == "4\n"
        assert not (root / "builds/4/packs/healthy").exists()
        materialized = Generation.read(root / "builds/4/build.json")
        assert materialized.in_process_packs == ()
        assert materialized.isolated_inference_packs == ("healthy",)
        assert materialized.engine_release == initial["engine"]["release"]
        assert materialized.engine_version == "1.0"
        assert materialized.base == initial["base"]["fixture-cpu"]["id"]
        assert materialized.variant == "fixture-cpu"
        assert materialized.constraints == snapshots[0]["constraints"]
        for name, content in snapshots[0]["metadata"].items():
            assert (root / "builds/4" / name).read_bytes() == content.encode("utf-8")
        assert all(path.read_bytes() == payload for path, payload in preserved.items())
        assert _run(root, "stop", "--yes")[0] == 0
        marker.unlink()
        registry = f"http://127.0.0.1:{server.server_port}"
        key = Ed25519PrivateKey.generate()
        trust = _trust(key)
        trust["registry"] = registry
        SecurityStore(root / "security.sqlite3").provision_trust(json.dumps(trust).encode())
        feed = _feed("malicious")
        feed["registry"] = registry
        feed["notices"][0]["release"].update(
            pack="fixture-helper" if requirements else entry.pack,
            version="1.0" if requirements else entry.version,
            artifactDigest=content_digest(dependency) if requirements else entry.artifact_digest,
        )
        (root / "security.toml").write_text(
            f'[feed_urls]\n"{registry}" = "{registry}/security/index.json"\n'
        )
        registry_files["/security/index.json"] = lambda: _signed(feed, key)
        code, result = _run(root, "restore", "3", "--yes", timeout=120)
        assert code != 0 and ("security affected" if requirements else "security malicious") in str(
            result
        ), result
        assert not marker.exists()
        assert (root / "current").read_text() == "4\n"
        assert len(history(root)) == 4
        feed["revision"] = 2
        feed["notices"][0].update(revision=2, previousRevision=1, status="cleared")
        code, result = _run(root, "restore", "3", "--yes", timeout=120)
        assert code == 0 and result["exact"] is True, result
        assert marker.exists()
        restored_generation = root / "builds" / str(result["current"])
        assert json.loads((restored_generation / "inference-process.json").read_text()) == (
            json.loads(snapshots[2]["metadata"]["inference-process.json"])
        )
    finally:
        _run(root, "stop", "--yes")
        server.shutdown()


@pytest.mark.parametrize(
    "engine_requirement",
    [None, ">=0", ">999"],
    ids=["exact-api", "compatible-api", "incompatible-api"],
)
@pytest.mark.parametrize(
    "in_process,shared_inference,part",
    [(False, False, None), (True, False, None), (False, True, None), (True, False, "shared")],
    ids=["isolated", "shared-in-process", "shared-inference", "named-part"],
)
def test_restore_plan_reports_only_required_pack_wheels_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_process: bool,
    shared_inference: bool,
    part: str | None,
    engine_requirement: str | None,
):
    from dinkster_supervisor.environment_state import content_digest
    from dinkster_workers.pack_lock import LockedDistribution, LockedWheel, PackLock

    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    fixture = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(Path(__file__).parent / "fixtures/environments/build.py"),
                "--output",
                str(tmp_path / "fixture"),
            ],
            text=True,
            timeout=120,
        )
    )
    root, store = Path(fixture["root"]), Path(fixture["store"])
    setup = fixture["commands"]["setup"]
    code, result = _run(root, *setup[setup.index("setup") : -1])
    assert code == 0, (
        result,
        {
            str(path.relative_to(root)): path.read_text(encoding="utf-8", errors="replace")
            for path in (root / "runtime").glob("*/*.log")
        },
    )
    assert _run(root, "stop", "--yes")[0] == 0
    source = wheel(tmp_path, "required_extra", "1.0", 73, requirements=("fixture-base>=1,<2",))
    payload = source.read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    required = LockedWheel(source.name, len(payload), sha, source.as_uri())
    incompatible = replace(
        required,
        filename="required_extra-1.0-cp999-cp999-any.whl",
        url=(tmp_path / "required_extra-1.0-cp999-cp999-any.whl").as_uri(),
    )
    generation = root / "builds/1"
    lock_name = "inference/shared-inference" if shared_inference else "packs/example"
    identity = "shared-inference" if shared_inference else "example"
    path = generation / lock_name / "pack-lock.json"
    path.parent.mkdir(parents=True)
    PackLock(
        identity,
        Generation.read(generation / "build.json").variant,
        ">=3.12",
        ("fixture-base>=1,<2",),
        (),
        (
            LockedDistribution("fixture-base", "1.0" if shared_inference else "0.9", ()),
            LockedDistribution("required-extra", "1.0", (incompatible, required)),
        ),
        engine=engine_requirement,
    ).write(path)
    recorded_lock = json.loads(path.read_text())
    candidates = recorded_lock["packages"][1]["wheels"]
    candidates.append(
        {
            **candidates[-1],
            "url": f"https://example.org/{source.name}",
            "registry": "https://example.org/simple",
        }
    )
    path.write_text(json.dumps(recorded_lock))
    record = Generation.read(generation / "build.json")
    files = [*record.files, (f"{lock_name}/pack-lock.json", content_digest(path))]
    shared_name = f"zzz~{part}" if part else "zzz"
    if in_process:
        shared = generation / "packs" / shared_name / "pack-lock.json"
        shared.parent.mkdir()
        replace(PackLock.read(path), pack="zzz", part=part).write(shared)
        files.append((f"packs/{shared_name}/pack-lock.json", content_digest(shared)))
    replace(
        record, files=tuple(files), in_process_packs=(shared_name,) if in_process else ()
    ).write(generation / "build.json")
    entry = prepare_entry(root, generation, operation="pack-fixture", reason="pack-install")
    publish_entry(root, entry)
    assert "py3-none-any" in cast("dict", entry["snapshot"])["host"]["wheelTags"]
    preserved = (root / "history/00000000000000000002.json").read_bytes()
    source.unlink()
    before = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and path.name != ".lock" and "runtime" not in path.relative_to(root).parts
    }
    code, unavailable = _run(root, "restore", "2", "--yes")
    if engine_requirement == ">999":
        assert code == 1 and "engine requirement differs" in unavailable["error"], unavailable
        assert {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
            and path.name != ".lock"
            and "runtime" not in path.relative_to(root).parts
        } == before
        return
    assert code == 0 and unavailable["status"] == "approval-required", unavailable
    assert unavailable["restorePlan"]["missing"] == [
        {
            "kind": "pack dependency",
            "identity": identity if name == "example" else name,
            "artifact": source.name,
            "sha256": sha,
            "locations": [source.as_uri()],
        }
        for name in ([shared_name, "example"] if in_process else ["example"])
    ]
    assert {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and path.name != ".lock" and "runtime" not in path.relative_to(root).parts
    } == before
    cached = object_path(store / "wheels", "sha256:" + sha) / source.name
    cached.parent.mkdir()
    for content, exact in ((b"x" * len(payload), False), (payload, True)):
        cached.write_bytes(content)
        code, planned = _run(root, "restore", "2", "--plan")
        assert code == 0, planned
        assert planned["restorePlan"]["exact"] is exact
        assert (root / "current").read_text() == "1\n"
        assert (root / "history/00000000000000000002.json").read_bytes() == preserved

    if part:
        from dinkster_supervisor.environment_restore_plan import missing_inputs

        for invalid in (None, "other"):
            candidate = json.loads(json.dumps(entry["snapshot"]))
            selected = f"packs/{shared_name}/pack-lock.json"
            recorded = json.loads(candidate["metadata"][selected])
            recorded["part"] = invalid
            candidate["metadata"][selected] = json.dumps(recorded)
            with pytest.raises(EnvironmentError, match="execution-part lock identity"):
                missing_inputs(candidate, store)

    if shared_inference and engine_requirement == ">=0":
        from dinkster_supervisor.environment_restore_plan import missing_inputs

        override = wheel(tmp_path, "fixture_base", "1.5", 91)
        override_row = LockedWheel(
            override.name,
            override.stat().st_size,
            hashlib.sha256(override.read_bytes()).hexdigest(),
            override.as_uri(),
        )
        candidate = json.loads(json.dumps(entry["snapshot"]))
        private = replace(
            PackLock.read(path),
            requirements=("fixture-base>=1.2,<2",),
            packages=(
                LockedDistribution("fixture-base", "1.5", (override_row,)),
                LockedDistribution("required-extra", "1.0", (required,)),
            ),
        )
        candidate["metadata"][f"{lock_name}/pack-lock.json"] = private.to_json()
        receipt = {
            "format": "dinkster.installed-wheels/1",
            "wheels": [
                {key: getattr(row, key) for key in ("filename", "size", "sha256", "registry")}
                for row in (override_row, required)
            ],
            "inherited": ["dinkster-api"],
        }
        receipt_path = f"{lock_name}/installed-wheels.json"
        candidate["metadata"][receipt_path] = json.dumps(receipt)
        duplicated = json.loads(private.to_json())
        aliases = duplicated["packages"][1]["wheels"]
        aliases.append(
            {
                **aliases[0],
                "url": f"https://example.org/{source.name}",
                "registry": "https://example.org/simple",
            }
        )
        candidate["metadata"][f"{lock_name}/pack-lock.json"] = json.dumps(duplicated)
        missing = missing_inputs(candidate, store)
        assert not missing, json.dumps(missing, indent=2)
        for field, value in (
            ("sha256", "f" * 64),
            ("size", required.size + 1),
            ("filename", required.filename.replace("required_extra", "Required_extra")),
        ):
            original = aliases[-1][field]
            aliases[-1][field] = value
            candidate["metadata"][f"{lock_name}/pack-lock.json"] = json.dumps(duplicated)
            with pytest.raises(EnvironmentError, match="distinct portable basenames"):
                missing_inputs(candidate, store)
            aliases[-1][field] = original
        candidate["metadata"][f"{lock_name}/pack-lock.json"] = replace(
            private, requirements=("fixture-base<1.2",)
        ).to_json()
        assert any(
            "does not satisfy" in str(item.get("error", ""))
            for item in missing_inputs(candidate, store)
        )
        candidate["metadata"][f"{lock_name}/pack-lock.json"] = private.to_json()
        receipt["inherited"] = ["dinkster-api", "fixture-base"]
        candidate["metadata"][receipt_path] = json.dumps(receipt)
        assert any(
            "receipt differs" in str(item.get("error", ""))
            for item in missing_inputs(candidate, store)
        )

    if not in_process and not shared_inference and engine_requirement == ">=0":
        from dinkster_supervisor.environment_restore_plan import missing_inputs

        for direct, transitive, platform, allowed in (
            ((), "fixture-base>=1,<2", "win32", True),
            (("fixture-base<1",), "fixture-base>=1,<2", "win32", False),
            ((), "fixture-base<1", "win32", False),
            ((), 'fixture-base<1; sys_platform == "win32"', "win32", False),
            ((), 'fixture-base<1; sys_platform == "win32"', "linux", True),
            (("required-extra[gpu]",), 'fixture-base<1; extra == "gpu"', "win32", False),
            (("required-extra",), 'fixture-base<1; extra == "gpu"', "win32", True),
            (("fixture-base @ https://example.org/base.whl",), "fixture-base>=1", "win32", False),
        ):
            candidate = json.loads(json.dumps(entry["snapshot"]))
            candidate["host"]["markers"]["sys_platform"] = platform
            source = wheel(tmp_path, "required_extra", "1.0", 73, requirements=(transitive,))
            payload = source.read_bytes()
            candidate_lock = replace(
                PackLock.read(path),
                requirements=direct,
                packages=(
                    LockedDistribution("fixture-base", "0.9", ()),
                    LockedDistribution(
                        "required-extra",
                        "1.0",
                        (
                            LockedWheel(
                                source.name,
                                len(payload),
                                hashlib.sha256(payload).hexdigest(),
                                source.as_uri(),
                            ),
                        ),
                    ),
                ),
            )
            candidate["metadata"]["packs/example/pack-lock.json"] = candidate_lock.to_json()
            before_store = {
                item.relative_to(store).as_posix(): item.read_bytes()
                for item in store.rglob("*")
                if item.is_file()
            }
            missing = missing_inputs(candidate, store)
            assert (not missing) is allowed, (direct, transitive, platform, missing)
            if not allowed:
                assert any("does not satisfy" in str(item.get("error", "")) for item in missing)
            assert {
                item.relative_to(store).as_posix(): item.read_bytes()
                for item in store.rglob("*")
                if item.is_file()
            } == before_store

        receipt_path = "packs/example/installed-wheels.json"
        receipt = {
            "format": "dinkster.installed-wheels/1",
            "wheels": [
                {key: getattr(required, key) for key in ("filename", "size", "sha256", "registry")}
            ],
            "inherited": ["dinkster-api", "fixture-base"],
        }
        candidate = json.loads(json.dumps(entry["snapshot"]))
        candidate["metadata"][receipt_path] = json.dumps(receipt)
        assert not missing_inputs(candidate, store)
        # Replacement parents must preserve the recorded private/inherited partition.
        former_private = wheel(tmp_path, "fixture_base", "0.9", 21)
        cast("list[dict]", receipt["wheels"]).append(
            {
                "filename": former_private.name,
                "size": former_private.stat().st_size,
                "sha256": hashlib.sha256(former_private.read_bytes()).hexdigest(),
                "registry": None,
            }
        )
        receipt["inherited"] = ["dinkster-api"]
        candidate["metadata"][receipt_path] = json.dumps(receipt)
        assert any(
            "receipt differs" in str(item.get("error", ""))
            for item in missing_inputs(candidate, store)
        )

        frontend = wheel(tmp_path, "dinkster_frontend", "0.2.0", 22)
        frontend_sha = hashlib.sha256(frontend.read_bytes()).hexdigest()
        frontend_cached = object_path(store / "wheels", "sha256:" + frontend_sha) / frontend.name
        frontend_cached.parent.mkdir(parents=True)
        frontend_cached.write_bytes(frontend.read_bytes())
        candidate = json.loads(json.dumps(entry["snapshot"]))
        provenance = json.loads(candidate["metadata"]["artifact-sources.json"])
        provenance["channel"]["frontend"] = {
            "version": "0.2.0",
            "sha256": frontend_sha,
            "size": frontend.stat().st_size,
            "url": f"https://files.pythonhosted.org/packages/{frontend.name}",
            "engineApi": {"min": 1, "max": 1},
        }
        candidate["metadata"]["artifact-sources.json"] = json.dumps(provenance)
        engine = json.loads(candidate["metadata"]["engine-manifest.json"])
        engine["schemaApi"] = 1
        candidate["metadata"]["engine-manifest.json"] = json.dumps(engine)
        candidate["engine"]["release"] = (
            "sha256:"
            + hashlib.sha256(
                candidate["metadata"]["engine-manifest.json"].encode("utf-8")
            ).hexdigest()
        )
        recorded = json.loads(candidate["metadata"]["packs/example/pack-lock.json"])
        recorded["requirements"].append("dinkster-frontend>=0.2,<0.3")
        recorded["packages"].append(
            {
                "name": "dinkster-frontend",
                "version": "0.2.0",
                "wheels": [
                    {
                        "filename": frontend.name,
                        "size": frontend.stat().st_size,
                        "sha256": frontend_sha,
                        "url": frontend.as_uri(),
                    }
                ],
            }
        )
        candidate["metadata"]["packs/example/pack-lock.json"] = json.dumps(recorded)
        receipt["wheels"] = [
            {key: getattr(required, key) for key in ("filename", "size", "sha256", "registry")}
        ]
        receipt["inherited"] = ["dinkster-api", "dinkster-frontend", "fixture-base"]
        candidate["metadata"][receipt_path] = json.dumps(receipt)
        assert not missing_inputs(candidate, store)

        from test_environment_downloads import artifact_server

        query = "/required_extra-1.0-py3-none-any.whl?token=a/b"
        query_payload = cached.read_bytes()
        cached.unlink()
        with artifact_server(query_payload, head_path=query) as mirror:
            candidate = json.loads(json.dumps(entry["snapshot"]))
            recorded = json.loads(candidate["metadata"]["packs/example/pack-lock.json"])
            recorded["packages"][1]["wheels"] = [
                {
                    "filename": required.filename,
                    "size": required.size,
                    "sha256": required.sha256,
                    "url": mirror + query,
                }
            ]
            candidate["metadata"]["packs/example/pack-lock.json"] = json.dumps(recorded)
            assert not missing_inputs(candidate, store)
            assert not cached.exists()
            with monkeypatch.context() as offline:
                offline.setattr(
                    "dinkster_supervisor.environment_downloads.build_opener",
                    lambda *args: pytest.fail("offline planning contacted a remote source"),
                )
                assert missing_inputs(candidate, store, offline=True)

    journal = next((root / "journal").glob("*.json"))
    replace(Journal.read(journal), history_entry=None).write(journal)
    for path in (root / "history").glob("*.json"):
        path.unlink()
    code, result = _run(root, "import", "1", "--yes")
    assert code == 0, result
    imported = result["entry"]
    assert imported["snapshot"]["host"] == {
        "system": "unknown",
        "machine": "unknown",
        "python": "unknown",
    }
    assert "wheelTags" not in imported["observedWith"]["host"]
    original = (root / "history/00000000000000000001.json").read_bytes()
    code, result = _run(root, "restore", "1", "--yes")
    assert code == 1 and "wheel compatibility tags" in result["error"], result
    assert (root / "current").read_text() == "1\n"
    assert (root / "history/00000000000000000001.json").read_bytes() == original


@pytest.mark.parametrize(
    ("combined", "older_base"),
    [(False, False), (False, True), (True, False)],
    ids=["base-only", "older-compatible-base", "engine-and-base"],
)
def test_missing_base_offers_minimal_compatible_replacements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, combined: bool, older_base: bool
):
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    fixture = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(Path(__file__).parent / "fixtures/environments/build.py"),
                "--output",
                str(tmp_path / "fixture"),
            ],
            text=True,
            timeout=120,
        )
    )
    root, store, mirror = Path(fixture["root"]), Path(fixture["store"]), Path(fixture["mirror"])
    if older_base:
        executable_release(
            mirror,
            json.loads(Path(fixture["baseManifest"]).read_bytes()),
            "1.0",
            41,
            base_protocols=[10, 11],
        )
    setup = fixture["commands"]["setup"]
    code, result = _run(root, *setup[setup.index("setup") : -1])
    assert code == 0, result
    try:
        first = history(root)[0]
        snapshot = cast("dict", first["snapshot"])
        base_record = snapshot["base"]
        original = json.loads(snapshot["metadata"]["base-manifest.json"])
        published = mirror / "base" / base_record["variant"] / base_record["id"][7:]
        index = [{"id": "sha256:" + "f" * 64, "path": f"base/{base_record['variant']}/missing"}]
        replacement_id = None
        for compatible in (False, True):
            base = json.loads(json.dumps(original))
            base["interpreter"]["release"] = "replacement" if compatible else "incompatible"
            if older_base:
                base["workerProtocol"] = 10
            if not compatible:
                base["python"] = "3.99.1"
            identity_fields = {
                key: value for key, value in base.items() if key not in {"id", "signature"}
            }
            identity_fields["archive"] = {"format": "tar+zstd"}
            identity = hashlib.sha256(canonical_json(identity_fields)).hexdigest()
            base["id"] = "sha256:" + identity
            destination = published.parent / identity
            shutil.copytree(published, destination)
            (destination / "manifest.json").write_bytes(canonical_json(base))
            index.append({"id": base["id"], "path": f"base/{base_record['variant']}/{identity}"})
            if compatible:
                replacement_id = base["id"]
        (published.parent / "index.json").write_text(json.dumps(index))
        shutil.copyfile(fixture["updatedChannel"], mirror / "channels/nightly.json")
        code, result = _run(root, "update", "--yes")
        assert code == 0 and result["current"] == 2, result
        expected_engine = snapshot["engine"]
        if combined:
            scratch = tmp_path / "replacement-base"
            scratch.mkdir()
            base = build_base(mirror, scratch, base_record["variant"], version="1.1")
            replacement_id = base["id"]
            index.append(
                {
                    "id": replacement_id,
                    "path": f"base/{base_record['variant']}/{replacement_id[7:]}",
                }
            )
            (published.parent / "index.json").write_text(json.dumps(index))
            executable_release(mirror, base, "3.0", 73)
            channel_path = mirror / "channels/nightly.json"
            channel = read_channel(channel_path)
            expected_engine = {key: channel["engine"][key] for key in ("version", "release")}
            channel["base"][base_record["variant"]] = {
                "id": replacement_id,
                "locations": [
                    {
                        "type": "mirror",
                        "path": f"base/{base_record['variant']}/{replacement_id[7:]}/manifest.json",
                    }
                ],
            }
            channel_path.write_bytes(channel_json(channel))
            # Neither replacement works with its historical counterpart.
            for item in index[1:-1]:
                shutil.rmtree(mirror / item["path"])
            old_release = snapshot["engine"]["release"][7:]
            shutil.rmtree(mirror / "engine" / old_release)
            manifest = json.loads(snapshot["metadata"]["engine-manifest.json"])
            for row in manifest["artifacts"]:
                if row["name"].endswith(".whl"):
                    shutil.rmtree(object_path(store / "wheels", "sha256:" + row["sha256"]))
        preserved = {path.name: path.read_bytes() for path in (root / "history").glob("*.json")}
        shutil.rmtree(published)
        shutil.rmtree(object_path(store / "bases", base_record["id"]))
        shutil.rmtree(object_path(store / "downloads", base_record["id"]))
        before = {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
            and path.name != ".lock"
            and "runtime" not in path.relative_to(root).parts
        }
        code, result = _run(root, "restore", "1", "--yes")
        assert code == 0 and result["status"] == "approval-required", result
        alternatives = result["restorePlan"]["alternatives"]
        assert len(alternatives) == 1
        chosen = alternatives[0]
        assert chosen["snapshot"]["engine"] == expected_engine
        assert chosen["snapshot"]["base"]["id"] == replacement_id
        expected_wheels = []
        base_manifest = json.loads(chosen["snapshot"]["metadata"]["base-manifest.json"])
        expected_wheels.extend(
            {
                **{key: row[key] for key in ("filename", "size", "sha256")},
                "registry": row.get("index"),
            }
            for row in base_manifest["wheels"]
        )
        engine_manifest = json.loads(chosen["snapshot"]["metadata"]["engine-manifest.json"])
        repository = engine_manifest.get("repository")
        release = mirror / "engine" / expected_engine["release"][7:]
        for path in release.glob("*.whl"):
            expected_wheels.append(
                {
                    "filename": path.name,
                    "size": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "registry": f"https://github.com/{repository}" if repository else None,
                }
            )
        expected_receipt = {
            "format": "dinkster.installed-wheels/1",
            "wheels": sorted(expected_wheels, key=lambda row: row["filename"]),
            "inherited": [],
        }
        assert (
            json.loads(chosen["snapshot"]["metadata"]["installed-wheels.json"]) == expected_receipt
        )
        base_change = {
            "field": "base",
            "before": base_record,
            "after": {"id": replacement_id, "variant": base_record["variant"]},
        }
        assert base_change in chosen["substitutions"]
        assert {row["field"] for row in chosen["substitutions"]} == (
            {"engine", "base", "constraints"} if combined else {"base"}
        )
        if combined:
            assert next(row for row in chosen["substitutions"] if row["field"] == "engine") == {
                "field": "engine",
                "before": snapshot["engine"],
                "after": expected_engine,
            }
        else:
            assert chosen["substitutions"] == [base_change]
        assert {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
            and path.name != ".lock"
            and "runtime" not in path.relative_to(root).parts
        } == before
        code, result = _run(root, "restore", "1", "--approve", chosen["approval"])
        assert code == 0 and result["current"] == 3 and result["exact"] is False, result
        restored = history(root)[-1]
        assert cast("dict", restored["snapshot"])["engine"] == expected_engine
        assert cast("dict", restored["snapshot"])["base"]["id"] == replacement_id
        assert (
            json.loads(cast("dict", restored["snapshot"])["metadata"]["installed-wheels.json"])
            == expected_receipt
        )
        assert restored["substitutions"] == chosen["substitutions"]
        assert {
            path.name: path.read_bytes()
            for path in (root / "history").glob("*.json")
            if path.name in preserved
        } == preserved
    finally:
        _run(root, "stop", "--yes")


@pytest.mark.parametrize("readable", [False, True], ids=["legacy", "readable"])
def test_local_restore_reuses_retained_inputs_without_checkout_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, readable: bool
):
    from dinkster_supervisor.environment_generations import build_generation
    from dinkster_supervisor.environment_state import content_digest, write_document
    from dinkster_supervisor.environment_transactions import activate, begin_activation

    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    monkeypatch.setenv("DINKSTER_TEST_FORBID_RESOLUTION", "1")
    fixture = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(Path(__file__).parent / "fixtures/environments/build.py"),
                "--output",
                str(tmp_path / "fixture"),
            ],
            text=True,
            timeout=120,
        )
    )
    root, store = Path(fixture["root"]), Path(fixture["store"])
    setup = fixture["commands"]["setup"]
    code, result = _run(root, *setup[setup.index("setup") : -1])
    assert code == 0, result
    try:
        first = Generation.read(root / "builds/1/build.json")
        old_base = object_path(store / "bases", first.base)
        staging = tmp_path / "local-base"
        shutil.copytree(old_base / "python", staging / "python", symlinks=False)
        base = json.loads((old_base / "manifest.json").read_bytes())
        base.pop("id")
        base.pop("archive")
        base.update(source="local")
        base["interpreter"]["files"] = {
            path.relative_to(staging).as_posix(): content_digest(path)
            for path in (staging / "python").rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        }
        base_id = "sha256:" + hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
        base["id"] = base_id
        write_document(staging / "manifest.json", base)
        shutil.move(
            str(staging),
            object_path(store / "bases", base_id, label="local-base" if readable else None),
        )
        published = json.loads((root / "builds/1/engine-manifest.json").read_bytes())
        engine = {
            "format": "dinkster.engine/1",
            "source": "local",
            "version": first.engine_version,
            "workerProtocol": first.worker_protocol,
            "wheels": [
                {**row, "filename": row["name"], "url": "local"}
                for row in published["artifacts"]
                if row["name"].endswith(".whl")
            ],
        }
        engine_id = (
            "sha256:" + hashlib.sha256(json.dumps(engine, sort_keys=True).encode()).hexdigest()
        )
        write_document(
            object_path(store / "engines", engine_id, label="local-engine" if readable else None)
            / "release-manifest.json",
            engine,
        )
        journal = begin_activation(root, 2, "update")
        build_generation(
            root=root,
            number=2,
            store=store,
            base=base_id,
            engine_version=first.engine_version,
            engine_release=engine_id,
            constraints=root / "builds/1/constraints.txt",
            variant=first.variant,
            worker_protocol=first.worker_protocol,
            source_kind="local",
            prepare_packs=lambda destination: write_document(
                destination / "development-sources.json",
                {
                    "format": "dinkster.development-sources/1",
                    "sources": [
                        {
                            "kind": "engine",
                            "path": str(tmp_path / "absent-author-source"),
                            "live": False,
                        }
                    ],
                },
            ),
        )
        activate(root, journal, revalidate=lambda: None)
        before = history(root)
        assert cast("dict[str, object]", before[-1]["snapshot"])["source"] == "local"
        from dinkster_supervisor.environment_restore_plan import missing_inputs
        from dinkster_workers.pack_lock import LockedDistribution, PackLock

        candidate = json.loads(json.dumps(before[-1]["snapshot"]))
        assert "artifact-sources.json" not in candidate["metadata"]
        candidate["metadata"]["packs/example/pack-lock.json"] = PackLock(
            "example",
            first.variant,
            ">=3.12",
            ("fixture-base>=1,<2",),
            (),
            (LockedDistribution("fixture-base", "1.0", ()),),
        ).to_json()
        candidate["metadata"]["packs/example/installed-wheels.json"] = json.dumps(
            {
                "format": "dinkster.installed-wheels/1",
                "wheels": [],
                "inherited": ["fixture-base"],
            }
        )
        assert not missing_inputs(candidate, store, offline=True)
        code, result = _run(root, "restore", "1", "--yes")
        assert code == 0 and result["current"] == 3, result
        shutil.rmtree(root / "builds/2")
        code, planned = _run(root, "restore", "2", "--plan")
        assert code == 0 and planned["restorePlan"]["exact"] is True, planned
        code, restored = _run(root, "restore", "2", "--yes")
        assert code == 0 and restored["current"] == 4 and restored["exact"] is True, restored
        assert history(root)[-1]["snapshot"] == before[-1]["snapshot"]
        assert history(root)[:2] == before
        for path, kind in (
            (
                object_path(store / "bases", base_id) / next(iter(base["interpreter"]["files"])),
                "local base",
            ),
            (
                object_path(store / "wheels", "sha256:" + engine["wheels"][0]["sha256"])
                / engine["wheels"][0]["filename"],
                "local wheel",
            ),
        ):
            payload = path.read_bytes()
            path.unlink()
            code, unavailable = _run(root, "restore", "2", "--yes")
            assert code == 0 and unavailable["status"] == "approval-required", unavailable
            assert any(item["kind"] == kind for item in unavailable["restorePlan"]["missing"])
            assert (root / "current").read_text() == "4\n"
            assert len(history(root)) == 4
            path.write_bytes(payload)
    finally:
        _run(root, "stop", "--yes")


def test_history_preserves_software_and_diffs_after_generation_is_pruned(tmp_path: Path):
    first_generation = _generation(tmp_path, 1).parent
    for name in ("workflows", "models", "outputs"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "private").write_bytes(b"user data must not enter the software snapshot")
    first = prepare_entry(tmp_path, first_generation, operation="install", reason="setup")
    publish_entry(tmp_path, first)
    initial_bytes = (tmp_path / "history/00000000000000000001.json").read_bytes()
    second_generation = _generation(tmp_path, 2).parent
    record = Generation.read(second_generation / "build.json")
    replace(record, engine_version="0.4.2", engine_release="sha256:" + "d" * 64).write(
        second_generation / "build.json"
    )
    second = prepare_entry(tmp_path, second_generation, operation="update", reason="update")
    publish_entry(tmp_path, second)
    shutil.rmtree(first_generation)
    code, result = _run(tmp_path, "history")
    assert code == 0
    assert result["history"] == [first, second]
    assert second["diff"] == [
        {"field": "engine.release", "before": "sha256:" + "b" * 64, "after": "sha256:" + "d" * 64},
        {"field": "engine.version", "before": "0.3.1", "after": "0.4.2"},
    ]
    code, result = _run(tmp_path, "history", "show", "1")
    assert code == 0 and result["entry"] == first
    snapshot = cast("dict[str, object]", first["snapshot"])
    assert snapshot["metadata"] == {"constraints.txt": "demo==1\n"}
    assert b"user data must not enter" not in initial_bytes
    for name in ("workflows", "models", "outputs"):
        assert (tmp_path / name / "private").read_bytes() == (
            b"user data must not enter the software snapshot"
        )
    publish_entry(tmp_path, first)
    assert (tmp_path / "history/00000000000000000001.json").read_bytes() == initial_bytes
    with pytest.raises(EnvironmentError, match="cannot replace"):
        publish_entry(tmp_path, {**first, "reason": "rewritten"})
    assert history(tmp_path) == [first, second]
    assert _run(tmp_path, "history", "show", "99")[0] == 1


@pytest.mark.parametrize(
    "change", ["none", "addition", "source", "dependency", "shared-part", "removal", "unavailable"]
)
def test_pack_review_reports_source_and_dependency_changes_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
):
    from dinkster_supervisor.environment_pack_install import inspect_pack_install

    record = _generation(tmp_path / "environment", 1)
    source, root = record.parent, record.parent.parent.parent
    store = tmp_path / "store"
    store.mkdir()
    set_current(root, 1)
    (root / "store").write_text(str(store))
    before_sources = {
        "packs": [
            {"pack": "alpha", "version": "1.0.0", "artifactDigest": "blake3:" + "a" * 64},
            {"pack": "beta", "version": "1.0.0", "artifactDigest": "blake3:" + "b" * 64},
        ]
    }
    old_locks = {
        "alpha": {"pack": "alpha", "packages": []},
        "beta": {"pack": "beta", "packages": []},
        "beta~shared": {"pack": "beta", "part": "shared", "packages": []},
    }
    files = {"engine-manifest.json": {}, "dinkster.lock": before_sources}
    files.update({f"packs/{name}/pack-lock.json": lock for name, lock in old_locks.items()})
    document = json.loads(record.read_text())
    for name, value in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        document["files"][name] = content_digest(path)
    record.write_text(json.dumps(document))
    base_python = interpreter(object_path(store / "bases", document["base"]))
    base_python.parent.mkdir(parents=True)
    base_python.touch()
    sources = json.loads(json.dumps(before_sources))
    locks = {}
    expected: list[dict[str, object]] | None = []
    if change == "unavailable":
        base_python.unlink()
        expected = None
    elif change == "addition":
        sources["packs"].append(
            {"pack": "gamma", "version": "2.0.0", "artifactDigest": "blake3:" + "c" * 64}
        )
        locks["gamma"] = {"pack": "gamma", "packages": []}
        expected = [
            {"pack": "gamma", "kind": "added", "sourceChanged": True, "dependenciesChanged": True}
        ]
    elif change == "removal":
        sources["packs"].pop(1)
        expected = [
            {"pack": "beta", "kind": "removed", "sourceChanged": True, "dependenciesChanged": False}
        ]
    elif change != "none":
        locks = {name: dict(lock) for name, lock in old_locks.items() if name.startswith("beta")}
        if change == "source":
            sources["packs"][1]["artifactDigest"] = "blake3:" + "d" * 64
        elif change == "dependency":
            locks["beta"]["packages"] = [{"name": "dependency", "version": "2.0", "wheels": []}]
        else:
            del locks["beta~shared"]
        expected = [
            {
                "pack": "beta",
                "kind": "changed",
                "sourceChanged": change == "source",
                "dependenciesChanged": change != "source",
            }
        ]
    metadata = {
        "engineRelease": document["engine"]["release"],
        "engineVersion": document["engine"]["version"],
        "variant": document["variant"],
        "baseId": document["base"],
        "sources": sources,
        "dependencyLocks": locks,
        "sourceWheels": {},
        "plan": [],
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess([], 0, json.dumps(metadata), ""),
    )
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    result = inspect_pack_install(root, ("gamma@2.0.0",))
    reviewed = cast("dict[str, object]", result["metadata"])
    if change == "unavailable":
        assert "retained base" in str(reviewed["errors"])
    else:
        assert reviewed["errors"] == []
    assert reviewed["packChanges"] == expected
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


def test_pack_review_refuses_history_metadata_that_differs_from_sealed_input(tmp_path: Path):
    from dinkster_supervisor.environment_pack_install import inspect_pack_install

    record = _generation(tmp_path, 1)
    source = record.parent
    manifest = source / "engine-manifest.json"
    manifest.write_bytes(b'{"version":"0.3.1"}')
    document = json.loads(record.read_bytes())
    document["files"][manifest.name] = content_digest(manifest)
    record.write_text(json.dumps(document))
    set_current(tmp_path, 1)
    (tmp_path / "store").write_text(str(tmp_path / "shared-store"))
    entry = prepare_entry(tmp_path, source, operation="install", reason="setup")
    cast("dict", entry["snapshot"])["metadata"][manifest.name] = '{"version":"9.9.9"}'
    publish_entry(tmp_path, entry)
    manifest.unlink()
    before = {path: content_digest(path) for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(
        EnvironmentError, match="recorded software input unavailable: engine-manifest.json"
    ):
        inspect_pack_install(tmp_path, ("healthy@1.0.0",))
    assert {path: content_digest(path) for path in tmp_path.rglob("*") if path.is_file()} == before


def test_snapshot_refuses_modified_metadata_and_linked_pack_parents(tmp_path: Path):
    generation = _generation(tmp_path, 1).parent
    (generation / "constraints.txt").write_bytes(b"demo==2\n")
    with pytest.raises(EnvironmentError, match="intact software metadata: constraints.txt"):
        prepare_entry(tmp_path, generation, operation="install", reason="setup")
    assert history(tmp_path) == []
    assert not (tmp_path / "history").exists()
    (generation / "constraints.txt").write_bytes(b"demo==1\n")
    target = tmp_path / "user-files"
    target.mkdir()
    (target / "private").write_text("not software")
    if sys.platform == "win32":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(generation / "packs"), str(target)],
            capture_output=True,
            check=True,
        )
    else:
        (generation / "packs").symlink_to(target, target_is_directory=True)
    document = json.loads((generation / "build.json").read_bytes())
    document["files"]["packs/private/pack-lock.json"] = "sha256:" + "e" * 64
    (generation / "build.json").write_text(json.dumps(document))
    with pytest.raises(EnvironmentError, match="intact software metadata: packs/private"):
        prepare_entry(tmp_path, generation, operation="install", reason="setup")
    assert (target / "private").read_text() == "not software"


@pytest.mark.parametrize("scope", ["every-project", "only-project"])
def test_project_restore_binds_scope_and_rechecks_affected_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    from dinkster_library import LibraryClient

    from tests.fixtures.environments import build as publisher

    encode = publisher.canonical_json

    def canonical_json(document: dict) -> bytes:
        if document.get("format") == "dinkster.engine/1":
            document["capabilities"].append("library-helper/1")
            document["libraryApi"] = 1
        return encode(document)

    monkeypatch.setattr(publisher, "canonical_json", canonical_json)
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    monkeypatch.delenv("DINKSTER_LIBRARY_ROOT", raising=False)
    monkeypatch.setenv("DINKSTER_TEST_FORBID_RESOLUTION", "1")
    fixture = publisher.build(tmp_path / "fixture", "fixture-cpu", free_port())
    source, target = Path(fixture["root"]), tmp_path / "isolated"
    setup = fixture["commands"]["setup"]
    code, installed = _run(source, *setup[setup.index("setup") : -1])
    assert code == 0, installed
    try:
        shutil.copyfile(
            fixture["updatedChannel"], Path(fixture["mirror"]) / "channels/nightly.json"
        )
        code, updated = _run(source, "update", "--yes")
        assert code == 0 and updated["current"] == 2, updated
        identity = (source / "environment-id").read_text().strip()
        library = Path(json.loads((source / "environment.json").read_text())["libraryRoot"])
        with LibraryClient(library) as helper:
            projects = {}
            for identifier in ("film", "sibling"):
                helper.call("projects.register", id=identifier, name=identifier)
                projects[identifier] = helper.call(
                    "projects.patch",
                    id=identifier,
                    revision=1,
                    patch={"environment": {"id": identity}},
                )["project"]
        original_history = history(source)
        operation = ("restore", "1") if scope == "every-project" else ("fork", "1", str(target))
        context = ("--project", "film", "--revision", "2")
        scoped = (*context, "--scope", scope)
        code, refused = _run(source, *operation, *context, "--plan")
        assert code == 1 and "requires explicit" in refused["error"], refused
        code, planned = _run(source, *operation, *scoped, "--yes")
        assert code == 0 and planned["status"] == "approval-required", planned
        assert planned["restorePlan"]["exact"] is True
        review = planned["restorePlan"]["projectReview"]
        assert review["project"] == projects["film"]
        assert [item["project"] for item in review["projects"]] == list(projects.values())
        assert planned["restorePlan"]["scope"] == scope
        approval = planned["restorePlan"]["alternatives"][0]["approval"]
        other_operation = (
            ("fork", "1", str(tmp_path / "other")) if scope == "every-project" else ("restore", "1")
        )
        other_scope = "only-project" if scope == "every-project" else "every-project"
        code, refused = _run(
            source, *other_operation, *context, "--scope", other_scope, "--approve", approval
        )
        assert code == 1 and "approval is stale" in refused["error"], refused
        if scope == "only-project":
            code, refused = _run(
                source, "fork", "1", str(tmp_path / "other"), *scoped, "--approve", approval
            )
            assert code == 1 and "approval is stale" in refused["error"], refused
        with LibraryClient(library) as helper:
            sibling = helper.call(
                "projects.patch", id="sibling", revision=2, patch={"name": "Other film"}
            )["project"]
        code, refused = _run(source, *operation, *scoped, "--approve", approval)
        assert code == 1 and "approval is stale" in refused["error"], refused
        assert history(source) == original_history
        assert not target.exists() and not (tmp_path / "other").exists()
        assert engine_status(source)[0]["state"] == "ready"
        code, planned = _run(source, *operation, *scoped, "--plan")
        assert code == 0 and planned["status"] == "approval-required", planned
        approval = planned["restorePlan"]["alternatives"][0]["approval"]
        code, restored = _run(source, *operation, *scoped, "--approve", approval)
        assert code == 0 and restored["status"] == "applied" and restored["exact"], restored
        with LibraryClient(library) as helper:
            film = helper.call("projects.get", id="film")["project"]
            assert isinstance(film, dict)
            assert helper.call("projects.get", id="sibling")["project"] == sibling
        if scope == "only-project":
            assert restored["engines"] == []
            assert engine_status(source)[0]["state"] == "ready"
            assert history(source) == original_history
            assert restored["current"] == 1
            assert film["uid"] == projects["film"]["uid"] and film["revision"] == 3
            assert film["environment"] == {
                "id": (target / "environment-id").read_text().strip(),
                "lastSnapshot": None,
                "lastRunAt": None,
            }
            assert film["environment"]["id"] != identity
            assert history(target)[0]["snapshot"] == original_history[0]["snapshot"]
        else:
            assert restored["current"] == 3
            assert len(history(source)) == 3 and history(source)[-1]["restoredFrom"] == 1
            assert film == projects["film"]
            assert engine_status(source)[0]["state"] == "ready"
    finally:
        _run(target, "stop", "--yes")
        _run(source, "stop", "--yes")


def test_snapshot_fork_preserves_source_and_reuses_its_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library import LibraryClient

    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    monkeypatch.delenv("DINKSTER_LIBRARY_ROOT", raising=False)
    monkeypatch.setenv("DINKSTER_TEST_FORBID_RESOLUTION", "1")
    fixture = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(Path(__file__).parent / "fixtures/environments/build.py"),
                "--output",
                str(tmp_path / "fixture"),
            ],
            text=True,
            timeout=120,
        )
    )
    source, target = Path(fixture["root"]), tmp_path / "fork"
    setup = fixture["commands"]["setup"]
    code, installed = _run(source, *setup[setup.index("setup") : -1])
    assert code == 0, installed
    try:
        shutil.copyfile(
            fixture["updatedChannel"], Path(fixture["mirror"]) / "channels/nightly.json"
        )
        code, updated = _run(source, "update", "--yes")
        assert code == 0 and updated["current"] == 2, updated
        shutil.rmtree(source / "builds/1")
        library = Path(json.loads((source / "environment.json").read_text())["libraryRoot"])
        with LibraryClient(library) as helper:
            helper.call("projects.register", id="short-film", name="Short film")
        (source / "private-token").write_text("source-only credential")
        settings = json.loads((source / "environment.json").read_bytes())
        (tmp_path / "scratch").mkdir()
        settings["scratchStorage"] = {"directory": str(tmp_path / "scratch")}
        (source / "environment.json").write_text(json.dumps(settings))
        retained = {
            path.relative_to(source): path.read_bytes()
            for path in (
                source / "environment.json",
                source / "store",
                source / "environment-id",
                source / "current",
                source / "private-token",
                *source.glob("history/*.json"),
                *source.glob("builds/*/build.json"),
            )
        }
        initial_history = history(source)
        source_identity = (source / "environment-id").read_bytes()
        for refused in (source / "nested", Path(fixture["store"]) / "nested", library / "nested"):
            code, result = _run(source, "fork", "1", str(refused), "--plan")
            assert code == 1 and "overlaps" in result["error"], result
            assert not refused.exists()
        code, planned = _run(source, "fork", "1", str(target), "--plan")
        assert code == 0 and planned["status"] == "planned", planned
        assert not target.exists()
        code, forked = _run(source, "fork", "1", str(target), "--yes")
        assert code == 0 and forked["status"] == "applied" and forked["current"] == 1, forked
        assert forked["engines"] == []
        assert engine_status(source)[0]["state"] == "ready"
        assert history(source) == initial_history
        assert all((source / name).read_bytes() == data for name, data in retained.items())
        assert (target / "environment-id").read_bytes() != source_identity
        assert not (target / "private-token").exists()
        target_settings = json.loads((target / "environment.json").read_bytes())
        assert target_settings["libraryRoot"] == str(library)
        assert "scratchStorage" not in target_settings
        assert len(history(target)) == 1
        assert history(target)[0]["snapshot"] == initial_history[0]["snapshot"]
        assert generation_history_coverage(target, 1) == 1
        code, projects = _run(target, "library-list", "projects")
        assert code == 0, projects
        assert "short-film" in [item["id"] for item in projects["library"]["items"]]
        monkeypatch.setenv("DINKSTER_LIBRARY_ROOT", str(tmp_path / "wrong-library"))
        code, refused = _run(target, "start", "--yes")
        assert code == 1 and "differs" in refused["error"], refused
        assert engine_status(source)[0]["state"] == "ready"
        assert not (tmp_path / "wrong-library").exists()
        monkeypatch.delenv("DINKSTER_LIBRARY_ROOT")
        assert _run(source, "stop", "--yes")[0] == 0
        code, started = _run(target, "start", "--yes")
        assert code == 0 and started["status"] == "applied", started
        assert _run(target, "stop", "--yes")[0] == 0
        assert _run(source, "start", "--yes")[0] == 0
        monkeypatch.setenv("DINKSTER_FIXTURE_REGISTRY_PROBLEM", "refuse")
        failed_target = tmp_path / "failed-fork"
        code, failed = _run(source, "fork", "1", str(failed_target), "--yes")
        assert code == 1 and failed["status"] == "error", failed
        assert not (failed_target / "current").exists()
        assert not (failed_target / "environment.json").exists()
        assert (
            str(failed_target)
            not in json.loads((Path(fixture["store"]) / "projects.json").read_bytes())["projects"]
        )
        assert engine_status(source)[0]["state"] == "ready"
        assert history(source) == initial_history
        monkeypatch.delenv("DINKSTER_FIXTURE_REGISTRY_PROBLEM")
        interrupted_target = tmp_path / "interrupted-fork"
        interrupted = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os,sys; from pathlib import Path; "
                "from dinkster_supervisor import environment,environment_restore; "
                "environment_restore.build_generation=lambda **kwargs: os._exit(73); "
                "sys.argv=['dinkster-env','--root',sys.argv[1],'fork','1',sys.argv[2],'--yes']; "
                "environment.main()",
                str(source),
                str(interrupted_target),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert interrupted.returncode == 73, interrupted.stderr
        assert not (interrupted_target / "current").exists()
        code, recovered = _run(interrupted_target, "stop", "--yes")
        assert code == 0, recovered
        assert not (interrupted_target / "environment.json").exists()
        assert (
            str(interrupted_target)
            not in json.loads((Path(fixture["store"]) / "projects.json").read_bytes())["projects"]
        )
        assert engine_status(source)[0]["state"] == "ready"
        assert all((source / name).read_bytes() == data for name, data in retained.items())
    finally:
        _run(target, "stop", "--yes")
        _run(source, "stop", "--yes")


@pytest.mark.parametrize(
    "operation,interrupted_update", [("restore", False), ("rollback", False), ("rollback", True)]
)
def test_restore_rebuilds_pruned_software_without_changing_user_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, interrupted_update: bool
):
    for variable in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(variable, str(tmp_path / "user-data"))
    monkeypatch.setenv("DINKSTER_TEST_FORBID_RESOLUTION", "1")
    fixture = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(Path(__file__).parent / "fixtures/environments/build.py"),
                "--output",
                str(tmp_path / "fixture"),
            ],
            text=True,
            timeout=120,
        )
    )
    root = Path(fixture["root"])
    setup = fixture["commands"]["setup"]
    code, result = _run(root, *setup[setup.index("setup") : -1])
    assert code == 0, result
    try:
        first = history(root)[0]
        preserved = (root / "history/00000000000000000001.json").read_bytes()
        code, preference = _run(root, "cleanup", "--automatic", "off", "--yes")
        assert code == 0 and preference["cleanup"]["policy"]["automatic"] is False, preference
        cleanup_policy = (root / "cleanup.json").read_bytes()
        for name in ("workflows", "models", "outputs"):
            directory = root / name
            directory.mkdir(exist_ok=True)
            (directory / "sentinel").write_bytes(name.encode("ascii") + b" private data")
        shutil.copyfile(
            fixture["updatedChannel"], Path(fixture["mirror"]) / "channels/nightly.json"
        )
        if interrupted_update:
            script = """
import os, sys
from dinkster_supervisor import environment, environment_transactions
original = environment_transactions.publish_entry
def interrupt(root, entry):
    if entry['id'] == 2:
        os._exit(74)
    original(root, entry)
environment_transactions.publish_entry = interrupt
sys.argv = ['dinkster-env', '--root', sys.argv[1], 'update', '--yes', '--json']
environment.main()
"""
            completed = run_with_diagnostics([sys.executable, "-c", script, str(root)], timeout=120)
            assert completed.returncode == 74, completed.stderr
            assert (root / "current").read_text() == "2\n"
            assert len(history(root)) == 1
            code, result = _run(root, "rollback", "--plan")
            assert code == 0 and result["status"] == "planned", result
            assert len(history(root)) == 2
            assert (root / "current").read_text() == "2\n"
        else:
            code, result = _run(root, "update", "--yes")
            assert code == 0 and result["current"] == 2, result
        second = (root / "history/00000000000000000002.json").read_bytes()
        assert generation_history_coverage(root, 1) == 1
        assert generation_history_coverage(root, 2) == 2
        parked_port = free_port()
        assert _run(root, "stop", "--engine", "main", "--yes")[0] == 0
        assert (
            _run(root, "start", "--engine", "parked", "--port", str(parked_port), "--yes")[0] == 0
        )
        assert _run(root, "stop", "--engine", "parked", "--yes")[0] == 0
        assert _run(root, "start", "--engine", "main", "--yes")[0] == 0
        shutil.rmtree(root / "builds/1")
        project = json.loads((root / "environment.json").read_bytes())
        project.update(channel="stable", custom={"preserve": "edited after engine update"})
        (root / "environment.json").write_text(json.dumps(project))
        settings = (root / "environment.json").read_bytes()
        command = ("restore", "1") if operation == "restore" else ("rollback",)
        code, result = _run(root, *command, "--plan")
        assert code == 0 and result["status"] == "planned", result
        assert len(history(root)) == 2 and not (root / "builds/3").exists()
        code, result = _run(root, *command, "--yes")
        assert code == 0 and result["current"] == 3 and result["exact"] is True, result
        entries = history(root)
        assert len(entries) == 3 and entries[-1]["restoredFrom"] == 1
        assert entries[-1]["reason"] == operation
        assert entries[-1]["snapshot"] == first["snapshot"]
        assert entries[-1]["recordedTools"] == cast("dict", first["snapshot"])["tools"]
        assert generation_history_coverage(root, 3) == 3
        assert engine_status(root)[1] == {
            "name": "parked",
            "generation": 3,
            "state": "stopped",
            "url": f"http://127.0.0.1:{parked_port}",
            "gpus": [],
        }
        assert (root / "history/00000000000000000001.json").read_bytes() == preserved
        assert (root / "history/00000000000000000002.json").read_bytes() == second
        assert (root / "environment.json").read_bytes() == settings
        assert (root / "cleanup.json").read_bytes() == cleanup_policy
        code, status = _run(root, "status")
        assert code == 0 and status["cleanup"]["policy"]["automatic"] is False, status
        monkeypatch.setenv("DINKSTER_FIXTURE_REGISTRY_PROBLEM", "refuse")
        code, failed = _run(root, *command, "--yes")
        assert code == 1 and "recorded by tools" in failed["error"], failed
        assert (root / "current").read_text() == "3\n"
        assert history(root) == entries and not (root / "builds/4").exists()
        code, queried = _run(root, "history")
        assert code == 0 and len(queried["attempts"]) == 1
        failed_source = 1 if operation == "restore" else 2
        assert queried["attempts"][0]["restoredFrom"] == failed_source
        assert queried["attempts"][0]["error"] == failed["error"]
        monkeypatch.delenv("DINKSTER_FIXTURE_REGISTRY_PROBLEM")
        interrupt_restore = """
import os
import sys
from dinkster_supervisor import environment, environment_restore
built = sys.argv[2] == 'built'
original = environment_restore.build_generation
def interrupt(**kwargs):
    if built:
        original(**kwargs)
    os._exit(73)
environment_restore.build_generation = interrupt
command = ['restore', '1'] if sys.argv[3] == 'restore' else ['rollback']
sys.argv = ['dinkster-env', '--root', sys.argv[1], *command, '--yes', '--json']
environment.main()
"""
        for count, stage in enumerate(("building", "built"), 2):
            interrupted = subprocess.run(
                [sys.executable, "-c", interrupt_restore, str(root), stage, operation], timeout=120
            )
            assert interrupted.returncode == 73
            assert (root / "current").read_text() == "3\n" and history(root) == entries
            if stage == "building":
                interrupted_recovery = """
import os
import sys
from dinkster_supervisor import environment, environment_transactions
original = environment_transactions.record_failed_restore
def interrupt(*args, **kwargs):
    original(*args, **kwargs)
    os._exit(74)
environment_transactions.record_failed_restore = interrupt
sys.argv = ['dinkster-env', '--root', sys.argv[1], 'stop', '--yes', '--json']
environment.main()
"""
                recovered_once = subprocess.run(
                    [sys.executable, "-c", interrupted_recovery, str(root)], timeout=120
                )
                assert recovered_once.returncode == 74
                assert len(_run(root, "history")[1]["attempts"]) == count
            assert _run(root, "stop", "--yes")[0] == 0
            assert not (root / "builds/4").exists()
            code, recovered = _run(root, "history")
            assert code == 0 and len(recovered["attempts"]) == count
            assert recovered["attempts"][-1]["restoredFrom"] == failed_source
            assert "interrupted" in recovered["attempts"][-1]["error"]
            assert history(root) == entries
            assert _run(root, "stop", "--yes")[0] == 0
            assert _run(root, "history")[1]["attempts"] == recovered["attempts"]
        old_snapshot = cast("dict[str, object]", first["snapshot"])
        old_engine = cast("dict[str, str]", old_snapshot["engine"])
        old_metadata = cast("dict[str, str]", old_snapshot["metadata"])
        old_manifest = json.loads(old_metadata["engine-manifest.json"])
        store = Path(fixture["store"])
        mirror = Path(fixture["mirror"])
        executable_release(
            mirror, json.loads(Path(fixture["baseManifest"]).read_bytes()), "3.0", 73
        )
        shutil.copyfile(fixture["updatedChannel"], mirror / "channels/nightly.json")
        shutil.rmtree(mirror / "engine" / old_engine["release"][7:])
        (mirror / "engine/index.json").write_text(
            json.dumps(
                [
                    {
                        "path": f"engine/{old_engine['release'][7:]}",
                        "sha256": old_engine["release"][7:],
                    },
                    *[
                        {"path": f"engine/{path.parent.name}", "sha256": path.parent.name}
                        for path in sorted((mirror / "engine").glob("*/release-manifest.json"))
                    ],
                ]
            )
        )
        for artifact in old_manifest["artifacts"]:
            if artifact["name"].endswith(".whl"):
                cached = object_path(store / "wheels", "sha256:" + artifact["sha256"])
                if cached.exists():
                    shutil.rmtree(cached)
        prior_files = {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
            and path.parts[-1] != ".lock"
            and "runtime" not in path.relative_to(root).parts
        }
        for flags in (("--plan",), (), ("--yes",)):
            code, proposed = _run(root, "restore", "1", *flags)
            assert code == 0 and proposed["status"] == "approval-required", proposed
            assert any(
                item["identity"] == old_engine["release"]
                for item in proposed["restorePlan"]["missing"]
            )
            assert {
                path.relative_to(root).as_posix(): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
                and path.parts[-1] != ".lock"
                and "runtime" not in path.relative_to(root).parts
            } == prior_files
        alternatives = proposed["restorePlan"]["alternatives"]
        assert len(alternatives) == 2
        assert {item["snapshot"]["engine"]["version"] for item in alternatives} == {"2.0", "3.0"}
        for item in alternatives:
            assert {change["field"] for change in item["substitutions"]} == {
                "engine",
                "constraints",
            }
        chosen = next(
            item for item in alternatives if item["snapshot"]["engine"]["version"] == "2.0"
        )
        approval = chosen["approval"]
        (root / "environment.json").write_bytes(settings + b"\n")
        code, stale = _run(root, "restore", "1", "--approve", approval)
        assert code == 1 and "stale" in stale["error"], stale
        assert (root / "current").read_text() == "3\n"
        (root / "environment.json").write_bytes(settings)
        code, restored = _run(root, "restore", "1", "--approve", approval)
        assert code == 0 and restored["current"] == 4 and restored["exact"] is False, restored
        assert len(history(root)) == 4
        approximate = history(root)[-1]
        assert approximate["exact"] is False and approximate["restoredFrom"] == 1
        assert approximate["substitutions"] == chosen["substitutions"]
        assert cast("dict[str, object]", approximate["snapshot"])["base"] == old_snapshot["base"]
        for name in ("workflows", "models", "outputs"):
            assert (root / name / "sentinel").read_bytes() == name.encode(
                "ascii"
            ) + b" private data"
        assert _run(root, "doctor")[1]["status"] == "clean"
    finally:
        _run(root, "stop", "--yes")
