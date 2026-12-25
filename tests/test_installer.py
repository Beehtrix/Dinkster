"""The host installer: an install root on disk.

What this proves: applying a lockfile stages artifacts content-addressed
and provisions venvs BEFORE the one-file pointer swap (a staging failure
leaves the previous generation active and untouched), rollback re-activates
prior content as a new generation, gc removes only unreferenced content,
and the current generation surfaces as compose-ready PackSpecs whose
manifests live in the immutable store.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast

import pytest
from dinkster_registry import (
    InstallError,
    LockedPack,
    Lockfile,
    PlanRecord,
    build_artifact,
)
from dinkster_store import pack_archive_path
from dinkster_workers import DoctorReport, Finding, PackManifest
from dinkster_workers.provision import ProvisionError
from packaging.version import Version

import dinkster.installer as installer_module
from dinkster import __version__
from dinkster.installer import (
    Installer,
    VenvSpec,
    http_registry_fetcher,
    lock_git_pack,
    lock_local_pack,
)
from tests.fixtures.environments.build import standalone_tree

MANIFEST_TEMPLATE = '[pack]\nname = "{name}"\n\n[pack.entry]\nnodes = "{name}_nodes:NODES"\n'


def venv_python(venv_dir: Path) -> Path:
    return venv_dir / "Scripts" / "python.exe" if os.name == "nt" else venv_dir / "bin" / "python"


def venv_metadata_glob(root: Path, pack: str, filename: str) -> list[Path]:
    scripts = "Scripts" if os.name == "nt" else "bin"
    return list((root / "venvs").glob(f"**/{pack}/{scripts}/{filename}"))


@pytest.fixture(autouse=True)
def _no_host_runtime_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every installer test hermetic: the default runtime probe
    shells out to the host's vendor status tool (nvidia-smi), which must
    never run under tests. Tests that WANT runtime facts inject their
    own probe or re-monkeypatch this name."""

    class AcquisitionClock:
        @staticmethod
        def now(_timezone: object) -> datetime:
            return datetime(2026, 11, 3, tzinfo=UTC)

    monkeypatch.setattr("dinkster_store.datetime", AcquisitionClock)
    monkeypatch.setattr(installer_module, "detect_runtime", lambda _accelerator: ())
    monkeypatch.setattr(
        installer_module,
        "diagnose",
        lambda manifest, **_kwargs: DoctorReport(
            pack_name=Path(manifest).parent.name,
            manifest_path=str(manifest),
            findings=(),
        ),
    )


def write_pack(directory: Path, name: str, body: str = "NODES = []\n") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "dinkster-pack.toml").write_text(MANIFEST_TEMPLATE.format(name=name))
    (directory / f"{name}_nodes.py").write_text(body)
    return directory


def write_publishable_pack(directory: Path) -> Path:
    package = directory / "src/demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("NODES = []\n")
    (directory / "dinkster-pack.toml").write_text(
        '[pack]\nname = "demo"\nversion = "1.2.3"\nengine = ">=0.0.2.dev0,<1"\n'
        'publisher = "acme"\n[pack.entry]\nnodes = "demo:NODES"\n'
    )
    (directory / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "1.2.3"\n')
    return directory


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing-main",
        "missing-part",
        "undeclared",
        "substitution",
        "malformed",
        "removed-parts",
    ],
)
def test_generation_loading_requires_exact_execution_locks(
    tmp_path: Path, fault: str | None
) -> None:
    from dinkster_workers.pack_lock import PackLock

    from dinkster.compose import CompositionError
    from dinkster.generation_packs import generation_pack_specs, stage_generation_packs

    generation = tmp_path / "generation"
    generation.mkdir()
    sources = []
    artifacts = {}
    for name in ("before", "multipart"):
        root = write_pack(tmp_path / name, name)
        if name == "multipart" and fault != "removed-parts":
            with (root / "dinkster-pack.toml").open("a") as stream:
                stream.write(
                    '[[pack.parts]]\nname="face"\n[pack.parts.entry]\nnodes="face:NODES"\n'
                    '[[pack.parts]]\nname="plain"\n[pack.parts.entry]\nnodes="plain:NODES"\n'
                )
        archive = tmp_path / f"{name}.zip"
        digest = build_artifact(root, archive)
        sources.append(LockedPack(name, "1.0", digest, "", (name,), "local:fixture"))
        artifacts[name] = archive
    expected = (None,) if fault == "removed-parts" else (None, "face", "plain")
    provided = (*expected, "face") if fault == "removed-parts" else expected
    for part in (*provided, *(("extra",) if fault == "undeclared" else ())):
        if (part is None and fault == "missing-main") or (
            part == "face" and fault == "missing-part"
        ):
            continue
        lock = PackLock("multipart", "linux-cpu", ">=3.12", (), (), (), part=part)
        path = generation / "packs" / lock.execution_id / "pack-lock.json"
        path.parent.mkdir(parents=True)
        if part == "face" and fault == "substitution":
            lock = replace(lock, part="plain")
        lock.write(path)
        if part == "face" and fault == "malformed":
            path.write_text("{}")
    source_lock = Lockfile.of(sources)
    stage_generation_packs(generation, source_lock, artifacts)
    if fault is not None:
        with pytest.raises(CompositionError, match="execution lock"):
            generation_pack_specs(generation, ("before", "multipart"))
        for directory in (generation / "packs").iterdir():
            shutil.rmtree(directory)
        for part in expected:
            lock = PackLock("multipart", "linux-cpu", ">=3.12", (), (), (), part=part)
            path = generation / "packs" / lock.execution_id / "pack-lock.json"
            path.parent.mkdir()
            lock.write(path)
    assert Lockfile.from_record_json((generation / "dinkster.lock").read_text()) == source_lock
    specs = generation_pack_specs(generation, ("before", "multipart"))
    assert {pack for spec in specs for pack in spec.packs or {}} == {"before", "multipart"}
    if fault != "removed-parts":
        (generation / "packs/multipart~face/pack-lock.json").unlink()
        with pytest.raises(CompositionError, match="cannot read execution lock"):
            generation_pack_specs(generation, ("before", "multipart"))


@pytest.mark.parametrize("live", [False, True])
def test_generation_worker_imports_declared_src_layout_dependency(
    tmp_path: Path, live: bool
) -> None:
    from dinkster.generation_packs import generation_pack_specs, stage_generation_packs

    generation = tmp_path / "generation"
    entries = []
    artifacts = {}
    sources = []
    for name in ("helper-provider", "consumer", "unrelated"):
        root = tmp_path / name
        root.mkdir()
        module = name.replace("-", "_")
        (root / "dinkster-pack.toml").write_text(
            f'[pack]\nname="{name}"\nversion="1.0"\npublisher="example"\n'
            f'engine=">=0"\nnamespaces=["{name}"]\n[pack.entry]\nnodes="{module}:NODES"\n'
            + ('[pack.dependencies]\nhelper-provider=">=1,<2"\n' if name == "consumer" else ""),
            encoding="ascii",
        )
        if name == "consumer":
            (root / "consumer.py").write_text(
                "from helper_provider import VALUE\nNODES = []\n", encoding="ascii"
            )
        else:
            package = root / "src" / module
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("VALUE = 37\nNODES = []\n", encoding="ascii")
        archive = tmp_path / f"{name}.zip"
        digest = build_artifact(root, archive)
        source = "local-build:" + str(root)
        entries.append(LockedPack(name, "1.0", digest, "example", (name,), source))
        artifacts[name] = archive
        sources.append({"kind": "pack", "path": str(root), "live": live})
        python = venv_python(generation / "packs" / name)
        python.parent.mkdir(parents=True)
        python.write_text("prepared-interpreter", encoding="ascii")
    stage_generation_packs(generation, Lockfile.of(entries), artifacts)
    (generation / "development-sources.json").write_text(
        json.dumps({"format": "dinkster.development-sources/1", "sources": sources}),
        encoding="ascii",
    )
    specs = generation_pack_specs(generation)
    consumer = next(spec for spec in specs if Path(spec.manifest).parent.name == "consumer")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import consumer, importlib.util; print(consumer.VALUE); "
            "print(importlib.util.find_spec('unrelated'))",
        ],
        env={**os.environ, **consumer.env},
        cwd=generation,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["37", "None"]


def test_explicit_generation_sources_preserve_locks_hosting_and_retained_versions(
    tmp_path: Path,
) -> None:
    from dinkster.compose import CompositionError
    from dinkster.generation_packs import load_generation_packs, stage_generation_packs

    pack = write_pack(tmp_path / "source", "example")
    archive = tmp_path / "example.zip"
    digest = build_artifact(pack, archive)
    generations = []
    for number, version in ((1, "1.2.3"), (2, "2.0.0")):
        generation = tmp_path / "generations" / str(number)
        dependency = generation / "packs" / "example" / "pack-lock.json"
        dependency.parent.mkdir(parents=True)
        dependency.write_text('"dependency-lock-kept-verbatim"')
        entry = LockedPack("example", version, digest, "local", ("example",), "registry")
        stage_generation_packs(generation, Lockfile.of([entry]), {"example": archive})
        assert dependency.read_text() == '"dependency-lock-kept-verbatim"'
        in_process = number == 1
        python = venv_python(dependency.parent)
        if not in_process:
            python.parent.mkdir(parents=True)
            python.write_text("prepared-interpreter")
        (generation / "build.json").write_text(
            json.dumps(
                {
                    "format": "dinkster.generation/1",
                    "variant": "linux-cpu" if in_process else "win-cpu",
                    "inProcessPacks": ["example"] if in_process else [],
                }
            )
        )
        variant, (spec,) = load_generation_packs(generation)
        assert variant == ("linux-cpu" if in_process else "win-cpu")
        assert spec.in_process is in_process
        assert spec.python == (None if in_process else str(python))
        assert spec.packs is not None
        assert spec.packs["example"].version == version
        assert spec.packs["example"].artifact_digest == digest
        assert spec.trust_reserved is False
        assert Path(spec.manifest) == generation / "pack-sources/example/dinkster-pack.toml"
        generations.append(generation)
    variant, (retained,) = load_generation_packs(generations[0])
    assert variant == "linux-cpu"
    assert retained.packs is not None
    assert retained.packs["example"].version == "1.2.3"
    python.unlink()
    with pytest.raises(CompositionError, match="interpreter is missing"):
        load_generation_packs(generations[1])
    python.write_text("prepared-interpreter")
    with pytest.raises(CompositionError, match="fresh, unsealed"):
        stage_generation_packs(generations[0], Lockfile.of([entry]), {"example": archive})
    changed = generations[1] / "pack-sources/example/example_nodes.py"
    changed.write_text("NODES = ['tampered']")
    with pytest.raises(CompositionError, match="artifact digest"):
        load_generation_packs(generations[1])


@pytest.mark.parametrize(
    ("source", "publisher", "generation_source", "trusted"),
    [
        ("local-build:git:Kosinkadink/Dinkster@" + "a" * 40, "dinkster", "local", True),
        ("local-build:git:Kosinkadink/Dinkster@" + "a" * 40, "dinkster", "published", False),
        ("local-build:git:Kosinkadink/Dinkster@invalid", "dinkster", "local", False),
        ("git:Kosinkadink/Dinkster@" + "a" * 40, "dinkster", "local", False),
        ("local:fixture", "dinkster", "local", False),
        ("pip:fixture", "dinkster", "local", False),
        ("registry:official", "dinkster", "published", True),
    ],
)
def test_generation_reserved_composition_requires_local_build_or_registry(
    tmp_path: Path, source: str, publisher: str, generation_source: str, trusted: bool
) -> None:
    import asyncio

    from dinkster_workers.doctor import prepare_catalog
    from test_doctor import HEALTHY_MANIFEST, HEALTHY_NODES

    from dinkster.compose import CompositionError, compose_serving
    from dinkster.generation_packs import load_generation_packs, stage_generation_packs

    root = tmp_path / "source"
    root.mkdir()
    (root / "dinkster-pack.toml").write_text(
        HEALTHY_MANIFEST.replace('["healthy"]', '["dinkster.fixture"]').replace(
            'publisher = "dinkster"', f'publisher = "{publisher}"'
        )
    )
    (root / "healthy_nodes.py").write_text(HEALTHY_NODES.replace("healthy.", "dinkster.fixture."))
    archive = tmp_path / "pack.zip"
    digest = build_artifact(root, archive)
    generation = tmp_path / "generation"
    generation.mkdir()
    entry = LockedPack("healthy-nodes", "1.0.0", digest, publisher, ("dinkster-fixture",), source)
    stage_generation_packs(generation, Lockfile.of([entry]), {entry.pack: archive})
    manifest = generation / "pack-sources" / entry.pack / "dinkster-pack.toml"
    report = prepare_catalog(manifest, interpreter=sys.executable)
    assert report.ok, report.findings
    (generation / "build.json").write_text(
        json.dumps(
            {
                "format": "dinkster.generation/1",
                "variant": "linux-cpu",
                "source": generation_source,
                "inProcessPacks": [entry.pack],
            }
        )
    )
    _, specs = load_generation_packs(generation)

    async def compose() -> None:
        composition = await compose_serving(specs, include_default_packs=False)
        try:
            assert set(composition.schemas) == {
                "dinkster.fixture.doubler",
                "dinkster.fixture.tagger",
            }
        finally:
            await composition.close()

    if trusted:
        asyncio.run(compose())
    else:
        with pytest.raises(CompositionError, match="reserved"):
            asyncio.run(compose())


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        (None, ""),
        ("missing", ".zip"),
        ("tampered", "digest mismatch"),
        ("identity", "manifest names"),
        ("claims", "claims differ"),
        ("lock", "unsupported lockfile format"),
        ("sealed", "fresh, unsealed"),
        ("legacy-sealed", "fresh, unsealed"),
        ("relative", "absolute paths"),
        (
            "engine-below",
            f"pack example@1.2.3 declares engine >{__version__}; "
            f"engine {__version__} is incompatible",
        ),
        (
            "engine-above",
            f"pack example@1.2.3 declares engine <{__version__}; "
            f"engine {__version__} is incompatible",
        ),
    ],
)
def test_generation_source_staging_cli(tmp_path: Path, problem: str | None, message: str) -> None:
    pack = write_pack(tmp_path / "source", "example", "raise RuntimeError('must not import')\n")
    engine = {"engine-below": f">{__version__}", "engine-above": f"<{__version__}"}.get(
        problem or "", ">=0.0.2.dev0,<0.1"
    )
    manifest = pack / "dinkster-pack.toml"
    manifest.write_text(
        manifest.read_text().replace(
            "[pack]\n", f'[pack]\nversion = "1.2.3"\nengine = "{engine}"\n'
        )
    )
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    archive = artifacts / "temporary.zip"
    digest = build_artifact(pack, archive)
    archive = archive.rename(artifacts / f"{digest.removeprefix('blake3:')}.zip")
    entry = LockedPack("example", "1.2.3", digest, "local", ("example",), "registry")
    if problem == "identity":
        entry = replace(entry, pack="other")
    elif problem == "claims":
        entry = replace(entry, claims=("other",))
    lock = Lockfile.of([entry])
    catalog = tmp_path / "official-packs.lock"
    catalog.write_text(lock.record_json(), encoding="utf-8")
    generation = tmp_path / "generation"
    dependency = generation / "packs/example/pack-lock.json"
    dependency.parent.mkdir(parents=True)
    dependency.write_bytes(b"preserve prepared dependency state")
    if problem == "missing":
        archive.rename(artifacts / "example-1.2.3.zip")
    elif problem == "tampered":
        archive.write_bytes(b"changed archive")
    elif problem == "lock":
        catalog.write_text('{"format":"wrong"}', encoding="utf-8")
    elif problem in {"sealed", "legacy-sealed"}:
        name = "generation.json" if problem == "legacy-sealed" else "build.json"
        (generation / name).write_text("sealed", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "dinkster.generation_packs",
            "--generation",
            "relative-generation" if problem == "relative" else str(generation),
            "--catalog-lock",
            str(catalog),
            "--artifacts",
            str(artifacts),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    record = json.loads(result.stdout)
    assert result.returncode == (0 if problem is None else 1), result.stderr
    assert dependency.read_bytes() == b"preserve prepared dependency state"
    if problem is not None:
        assert record["packs"] == []
        assert message in record["errors"][0]
        assert not (generation / "dinkster.lock").exists()
    else:
        assert record == {"packs": ["example"], "errors": []}
        assert result.stderr == ""
        assert (generation / "dinkster.lock").read_text() == lock.record_json() + "\n"
        source = generation / "pack-sources/example/example_nodes.py"
        assert source.read_bytes() == (pack / "example_nodes.py").read_bytes()
        assert not list(generation.rglob("*.pyc"))
    assert not (generation / "official-packs.lock").exists()


@pytest.mark.parametrize(
    "problem",
    [
        None,
        "isolated",
        "host-contamination",
        "missing",
        "tampered",
        "sealed",
        "legacy-sealed",
        "import",
    ],
)
def test_unsealed_generation_catalog_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str | None
) -> None:
    from dinkster_supervisor.environment_generations import prepare_pack_catalogs
    from dinkster_supervisor.environment_state import EnvironmentError, interpreter
    from dinkster_workers import load_manifest
    from dinkster_workers.catalog import catalog_path, read_catalog
    from test_doctor import HEALTHY_MANIFEST, HEALTHY_NODES

    from dinkster.generation_packs import stage_generation_packs

    generation = tmp_path / "generation"
    hosted = problem not in {"isolated", "missing"}
    pack_python = generation / "python" if hosted else generation / "packs/healthy"
    body = (
        "import sys\nfrom pathlib import Path\n"
        f"assert Path(sys.prefix) == Path({str(pack_python)!r})\n" + HEALTHY_NODES
    )
    if problem == "import":
        body = "raise RuntimeError('catalog import refused')\n" + body
    source = tmp_path / "source"
    source.mkdir()
    (source / "dinkster-pack.toml").write_text(
        HEALTHY_MANIFEST.replace("healthy-nodes", "healthy").replace('publisher = "dinkster"\n', "")
    )
    (source / "healthy_nodes.py").write_text(body)
    archive = tmp_path / "healthy.zip"
    digest = build_artifact(source, archive)
    entry = LockedPack("healthy", "1.0.0", digest, "local", ("healthy",))
    generation.mkdir()
    stage_generation_packs(generation, Lockfile.of([entry]), {"healthy": archive})
    for environment in {generation / "python", pack_python}:
        if environment == generation / "python":
            standalone_tree(environment)
        else:
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True
            )
        python = (
            interpreter(generation) if environment.name == "python" else venv_python(environment)
        )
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
    manifest = generation / "pack-sources/healthy/dinkster-pack.toml"
    if problem == "missing":
        venv_python(pack_python).unlink()
    elif problem == "tampered":
        (manifest.parent / "healthy_nodes.py").write_text("NODES = []\n")
    elif problem in {"sealed", "legacy-sealed"}:
        name = "generation.json" if problem == "legacy-sealed" else "build.json"
        (generation / name).write_text("already sealed\n")

    def invoke() -> None:
        prepare_pack_catalogs(generation, ("healthy",) if hosted else ())

    if problem in {"missing", "tampered", "sealed", "legacy-sealed", "import"}:
        with pytest.raises(EnvironmentError, match="pack catalog preparation failed"):
            invoke()
        assert not catalog_path(manifest).exists()
    else:
        with monkeypatch.context() as host:
            if problem == "host-contamination":
                shadow = tmp_path / "host-packages"
                (shadow / "dinkster").mkdir(parents=True)
                (shadow / "dinkster/__init__.py").write_text(
                    "raise RuntimeError('host package shadow imported')\n"
                )
                host.setenv("PYTHONPATH", str(shadow))
                host.chdir(shadow)
            invoke()
        catalog = read_catalog(load_manifest(manifest))
        assert catalog is not None
        assert set(catalog.schemas) == {"healthy.doubler", "healthy.tagger"}
        assert build_artifact(manifest.parent, tmp_path / "prepared.zip") == digest
        assert not (generation / "build.json").exists()
        if hosted:
            catalog_path(manifest).unlink()
            direct = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "dinkster.manager",
                    "--root",
                    "",
                    "prepare-catalogs",
                    "--generation",
                    str(generation),
                    "--in-process-pack",
                    "healthy",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert direct.returncode == 0, direct.stdout + direct.stderr
            catalog = read_catalog(load_manifest(manifest))
            assert catalog is not None
            assert set(catalog.schemas) == {"healthy.doubler", "healthy.tagger"}


def fake_provision(manifest: PackManifest, venv_root: Path, spec: VenvSpec | None = None) -> Path:
    """Stand-in for ensure_pack_venv: same layout, no uv, same
    reuse-if-present behavior. Records the spec it was handed so
    snapshot-restore tests can assert exactness/constraints."""
    python = venv_python(venv_root / manifest.name)
    if python.exists():
        return python  # mirror ensure_pack_venv: staged venvs are reused
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!fake\n")
    if spec is not None and spec.exact is not None:
        content = "\n".join(spec.exact)
    elif spec is not None and spec.constraints:
        content = "RANGES-CONSTRAINED:" + ",".join(spec.constraints)
    else:
        content = "RANGES"
    (python.parent / "pins.txt").write_text(content)
    return python


def fake_freeze(python: Path) -> tuple[str, ...]:
    """Stand-in for freeze_venv: reads what fake_provision recorded, so a
    venv 'contains' exactly what it was provisioned with."""
    recorded = (python.parent / "pins.txt").read_text()
    if recorded.startswith("RANGES"):
        return ("numpy==1.0", "torch==2.0")  # what 'range resolution' found
    return tuple(recorded.splitlines()) if recorded else ()


def fake_group_provision(
    manifests: Sequence[PackManifest],
    group_name: str,
    venv_root: Path,
    spec: VenvSpec | None = None,
) -> Path:
    python = venv_python(venv_root / group_name)
    if python.exists():
        return python
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!fake-group\n")
    pins = spec.exact if spec is not None and spec.exact is not None else ("shared==1.0",)
    (python.parent / "pins.txt").write_text("\n".join(pins))
    (python.parent / "members.txt").write_text(
        "\n".join(sorted(manifest.name for manifest in manifests))
    )
    return python


def make_installer(tmp_path: Path) -> Installer:
    return Installer(
        tmp_path / "root",
        provision=fake_provision,
        group_provision=fake_group_provision,
        freeze=fake_freeze,
    )


def local_lockfile(installer: Installer, *packs: Path) -> Lockfile:
    return Lockfile.of([lock_local_pack(pack, installer.artifacts_dir)[0] for pack in packs])


def write_hosting(installer: Installer, body: str) -> None:
    (installer.root / "hosting.toml").write_text(body)


def test_apply_activates_and_is_idempotent(tmp_path: Path) -> None:
    installer = make_installer(tmp_path)
    assert installer.current_lockfile() is None
    assert installer.packs_for_serving() == []
    target = local_lockfile(installer, write_pack(tmp_path / "demo", "demo"))
    number, steps = installer.apply(target)
    assert number == 1
    assert [step.action for step in steps.steps] == ["add"]
    assert installer.current_number() == 1
    assert installer.current_lockfile() == target
    # identical content: no new generation, empty plan
    again, replan = installer.apply(target)
    assert again == 1
    assert replan.empty
    assert installer.generation_numbers() == (1,)


def test_packs_for_serving_reads_the_immutable_store(tmp_path: Path) -> None:
    installer = make_installer(tmp_path)
    pack_dir = write_pack(tmp_path / "demo", "demo")
    installer.apply(local_lockfile(installer, pack_dir))
    specs = installer.packs_for_serving()
    assert len(specs) == 1
    manifest = Path(specs[0].manifest)
    assert manifest.is_file()
    assert installer.root / "store" in manifest.parents  # not the source dir
    assert specs[0].python is not None
    assert Path(specs[0].python).read_text() == "#!fake\n"
    # editing the source pack after install changes nothing served
    (pack_dir / "demo_nodes.py").write_text("NODES = [1]\n")
    assert (manifest.parent / "demo_nodes.py").read_text() == "NODES = []\n"
    # Lockfile provenance reaches the spec's packs-table entry: the digest
    # is the real pin; a local install has no release version, so none is
    # surfaced (the 0.0.0 sentinel never masquerades as a pin).
    entry = installer.current_lockfile().packs[0]  # type: ignore[union-attr]
    info = specs[0].packs["demo"]  # type: ignore[index]
    assert info.artifact_digest == entry.artifact_digest
    assert info.source.startswith("local:")
    assert info.publisher == "local"
    assert info.version == ""
    registry_entry = replace(entry, version="1.2.3", publisher="alice", source="registry")
    with pytest.raises(InstallError, match="registry.managed-generation-required"):
        installer.apply(Lockfile.of([registry_entry]))
    assert installer.current_lockfile() == Lockfile.of([entry])


@pytest.mark.parametrize("engine", ["0.4", "0.5", "0.6"])
@pytest.mark.parametrize("source", ["external", "cached", "staged", "grouped"])
def test_apply_checks_pack_engine_range_before_staging_or_identical_lock_return(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    engine: str,
    source: str,
) -> None:
    installer = make_installer(tmp_path)
    baseline = local_lockfile(installer, write_pack(tmp_path / "safe", "safe"))
    installer.apply(baseline)
    pack = write_pack(tmp_path / "demo", "demo", "raise RuntimeError('must not import')\n")
    (pack / "dinkster-pack.toml").write_text(
        '[pack]\nname = "demo"\nversion = "2.3.1"\nengine = ">=0.5,<0.6"\n'
        '[pack.entry]\nnodes = "demo_nodes:NODES"\n'
    )
    artifacts = tmp_path / "external" if source == "external" else installer.artifacts_dir
    entry, archive = lock_local_pack(pack, artifacts)
    target = Lockfile.of([entry])
    groups = ()
    if source == "grouped":
        target = Lockfile.of([entry, *baseline.packs])
        groups = (("shared", ("demo", "safe")),)
    if source == "staged":
        monkeypatch.setattr(installer_module, "dinkster_version", "0.5")
        installer.apply(target)
    number = installer.current_number()
    current = installer.current_lockfile()
    protected = {
        str(path.relative_to(installer.root)): path.read_bytes()
        for part in ("store", "venvs", "generations")
        for path in (installer.root / part).rglob("*")
        if path.is_file()
    }
    pointer = (installer.root / "current").read_bytes()
    monkeypatch.setattr(installer_module, "dinkster_version", engine)
    if engine == "0.5":
        installer.apply(target, {entry.artifact_digest: archive}, hosting_groups=groups)
        assert installer.current_lockfile() == target
        if source == "staged":
            assert installer.current_number() == number
    else:
        with pytest.raises(InstallError) as refusal:
            installer.apply(target, {entry.artifact_digest: archive}, hosting_groups=groups)
        assert (
            f"pack demo@2.3.1 declares engine >=0.5,<0.6; engine {engine} is incompatible"
            in str(refusal.value)
        )
        if source == "staged":
            with pytest.raises(SystemExit):
                run_cli("--root", str(installer.root), "install", str(pack), "--no-venv", "--yes")
            assert f"engine {engine} is incompatible" in capsys.readouterr().err
        assert installer.current_number() == number
        assert installer.current_lockfile() == current
        assert (installer.root / "current").read_bytes() == pointer
        assert {
            str(path.relative_to(installer.root)): path.read_bytes()
            for part in ("store", "venvs", "generations")
            for path in (installer.root / part).rglob("*")
            if path.is_file()
        } == protected


def test_upgrade_creates_generation_and_rollback_restores(tmp_path: Path) -> None:
    installer = make_installer(tmp_path)
    pack_dir = write_pack(tmp_path / "demo", "demo")
    installer.apply(local_lockfile(installer, pack_dir))
    (pack_dir / "demo_nodes.py").write_text("NODES = [2]\n")
    second = local_lockfile(installer, pack_dir)
    number, steps = installer.apply(second)
    assert number == 2
    assert [step.action for step in steps.steps] == ["reinstall"]  # local: same version
    served = Path(installer.packs_for_serving()[0].manifest).parent
    assert (served / "demo_nodes.py").read_text() == "NODES = [2]\n"
    # rollback: generation 1's content, as NEW generation 3
    assert installer.rollback() == 3
    assert installer.generation_numbers() == (1, 2, 3)
    assert installer.current_lockfile() == installer.lockfile_of(1)
    served = Path(installer.packs_for_serving()[0].manifest).parent
    assert (served / "demo_nodes.py").read_text() == "NODES = []\n"


def test_rollback_requires_history(tmp_path: Path) -> None:
    installer = make_installer(tmp_path)
    with pytest.raises(InstallError, match="nothing to restore"):
        installer.rollback()
    installer.apply(local_lockfile(installer, write_pack(tmp_path / "demo", "demo")))
    with pytest.raises(InstallError, match="no earlier snapshot"):
        installer.rollback()


def test_staging_failure_leaves_current_generation_active(tmp_path: Path) -> None:
    """Activation is all-or-nothing: a failing pack aborts BEFORE the
    pointer swap, and the running installation is untouched."""
    installer = make_installer(tmp_path)
    first = local_lockfile(installer, write_pack(tmp_path / "demo", "demo"))
    installer.apply(first)

    def failing_provision(
        manifest: PackManifest, venv_root: Path, spec: VenvSpec | None = None
    ) -> Path:
        if manifest.name == "other":
            raise RuntimeError("dependency resolution failed")
        return fake_provision(manifest, venv_root, spec)

    breaking = Installer(installer.root, provision=failing_provision)
    target = local_lockfile(
        breaking,
        write_pack(tmp_path / "demo", "demo"),
        write_pack(tmp_path / "other", "other"),
    )
    with pytest.raises(RuntimeError, match="dependency resolution"):
        breaking.apply(target)
    assert breaking.current_number() == 1
    assert breaking.current_lockfile() == first
    assert breaking.generation_numbers() == (1,)


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        ('[venv-groups]\nsolo = ["alpha"]\n', "at least 2"),
        ('[venv-groups]\nbad = ["alpha", "ghost"]\n', "not in the lockfile"),
        (
            '[venv-groups]\none = ["alpha", "beta"]\ntwo = ["beta", "gamma"]\n',
            "belongs to both",
        ),
    ],
)
def test_invalid_hosting_groups_refuse_before_activation(
    tmp_path: Path, policy: str, message: str
) -> None:
    installer = make_installer(tmp_path)
    target = local_lockfile(
        installer,
        write_pack(tmp_path / "alpha", "alpha"),
        write_pack(tmp_path / "beta", "beta"),
        write_pack(tmp_path / "gamma", "gamma"),
    )
    write_hosting(installer, policy)
    with pytest.raises(InstallError, match=message):
        installer.apply(target)
    assert installer.current_number() is None


def test_group_resolution_conflict_leaves_current_generation_active(
    tmp_path: Path,
) -> None:
    installer = make_installer(tmp_path)
    first = local_lockfile(installer, write_pack(tmp_path / "alpha", "alpha"))
    installer.apply(first)
    target = local_lockfile(
        installer,
        write_pack(tmp_path / "alpha", "alpha"),
        write_pack(tmp_path / "beta", "beta"),
    )
    write_hosting(installer, '[venv-groups]\nmodels = ["alpha", "beta"]\n')

    def conflict(
        _manifests: Sequence[PackManifest],
        _name: str,
        _root: Path,
        _spec: VenvSpec | None,
    ) -> Path:
        raise ProvisionError("requirements are unsatisfiable")

    failing = Installer(
        installer.root,
        provision=fake_provision,
        group_provision=conflict,
        freeze=fake_freeze,
    )
    with pytest.raises(InstallError, match="requirements are unsatisfiable"):
        failing.apply(target)
    assert failing.current_lockfile() == first
    assert failing.generation_numbers() == (1,)


def test_install_doctor_refusal_leaves_generation_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installer = make_installer(tmp_path)
    pack_dir = write_pack(tmp_path / "demo", "demo")
    first = local_lockfile(installer, pack_dir)
    installer.apply(first)
    (pack_dir / "demo_nodes.py").write_text("BROKEN = True\n")
    target = local_lockfile(installer, pack_dir)
    failing = DoctorReport(
        pack_name="demo",
        manifest_path="dinkster-pack.toml",
        findings=(Finding("error", "entry.unresolvable", "broken import"),),
    )
    monkeypatch.setattr(installer_module, "diagnose", lambda *_args, **_kwargs: failing)

    with pytest.raises(InstallError, match="entry.unresolvable"):
        installer.apply(target, venvs=False)
    assert installer.current_number() == 1
    assert installer.current_lockfile() == first


def test_apply_requires_staged_or_provided_artifacts(tmp_path: Path) -> None:
    installer = make_installer(tmp_path)
    pack_dir = write_pack(tmp_path / "demo", "demo")
    entry, archive = lock_local_pack(pack_dir, tmp_path / "elsewhere")
    target = Lockfile.of([entry])
    with pytest.raises(InstallError, match="no artifact was provided"):
        installer.apply(target)
    assert installer.current_number() is None
    # explicit artifact mapping works from any location
    number, _ = installer.apply(target, {entry.artifact_digest: archive})
    assert number == 1


def test_gc_removes_only_unreferenced_content(tmp_path: Path) -> None:
    installer = make_installer(tmp_path)
    pack_dir = write_pack(tmp_path / "demo", "demo")
    first = local_lockfile(installer, pack_dir)
    installer.apply(first)
    (pack_dir / "demo_nodes.py").write_text("NODES = [2]\n")
    installer.apply(local_lockfile(installer, pack_dir))
    # both generations exist, so both digests stay referenced
    assert installer.gc() == ()
    # orphan content: an artifact never locked by any generation
    orphan_dir = installer.root / "store" / "feedface"
    orphan_dir.mkdir()
    (installer.artifacts_dir / "feedface.zip").write_bytes(b"zzz")
    removed = installer.gc()
    assert "store/feedface" in removed
    assert "artifacts/feedface.zip" in removed
    assert installer.packs_for_serving()  # current generation intact


def test_corrupt_pointer_and_missing_generation_fail_loudly(tmp_path: Path) -> None:
    installer = make_installer(tmp_path)
    with pytest.raises(InstallError, match="no snapshot 5"):
        installer.lockfile_of(5)
    (installer.root / "current").write_text("banana\n")
    with pytest.raises(InstallError, match="corrupt current-snapshot pointer"):
        installer.current_number()


# ---------------------------------------------------------------------------
# snapshots: lockfile + per-venv freezes as one restorable record
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# dinkster-pack CLI (the shell surface over the same transaction)
# ---------------------------------------------------------------------------


def run_cli(*argv: str) -> None:
    import sys

    from dinkster import manager

    old = sys.argv
    sys.argv = ["dinkster-pack", *argv]
    try:
        manager.main()
    finally:
        sys.argv = old


@pytest.mark.parametrize("restore_command", ["restore-previous", "rollback"])
def test_cli_install_status_remove_rollback_gc(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], restore_command: str
) -> None:
    root = str(tmp_path / "root")
    demo = write_pack(tmp_path / "demo", "demo")
    other = write_pack(tmp_path / "other", "other")

    run_cli("--root", root, "install", "--no-venv", "--yes", str(demo), str(other))
    out = capsys.readouterr().out
    assert "plan (empty root -> new snapshot" in out
    assert "add: demo" in out and "add: other" in out
    assert "isolation:" in out  # the per-pack process cost is in the plan
    assert "activated snapshot 1" in out

    run_cli("--root", root, "status")
    out = capsys.readouterr().out
    assert "current snapshot: 1" in out
    assert "demo 0.0.0" in out and "other 0.0.0" in out

    # identical re-install: empty plan, no prompt, no new generation
    run_cli("--root", root, "install", "--no-venv", str(demo))
    assert "nothing to do" in capsys.readouterr().out

    run_cli("--root", root, "remove", "--no-venv", "--yes", "other")
    out = capsys.readouterr().out
    assert "remove: other (was 0.0.0)" in out and "activated snapshot 2" in out

    run_cli("--root", root, restore_command, "--no-venv", "--yes")
    out = capsys.readouterr().out
    assert "add: other" in out  # rollback plans like any mutation
    assert "activated snapshot 3" in out
    installer = Installer(Path(root))
    assert installer.current_lockfile() == installer.lockfile_of(1)

    run_cli("--root", root, "gc")
    assert "0 unreferenced" in capsys.readouterr().out  # history still references all


def test_cli_refuses_unconfirmed_mutation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan/apply hard requirement: noninteractive mutation without an
    explicit opt-in refuses loudly - and still shows the plan first, so
    the refusal message is reviewable, not a dead end."""
    root = str(tmp_path / "root")
    demo = write_pack(tmp_path / "demo", "demo")
    with pytest.raises(SystemExit):
        run_cli("--root", root, "install", "--no-venv", str(demo))
    captured = capsys.readouterr()
    assert "plan (empty root -> new snapshot" in captured.out
    assert "refusing to mutate without confirmation" in captured.err
    assert Installer(Path(root)).current_number() is None  # nothing changed


def test_cli_interactive_confirmation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interactive plans apply on yes and do nothing on anything else."""
    root = str(tmp_path / "root")
    demo = write_pack(tmp_path / "demo", "demo")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    run_cli("--root", root, "install", "--no-venv", str(demo))
    assert "plan not applied; nothing changed" in capsys.readouterr().out
    assert Installer(Path(root)).current_number() is None

    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    run_cli("--root", root, "install", "--no-venv", str(demo))
    assert "activated snapshot 1" in capsys.readouterr().out
    assert Installer(Path(root)).current_number() == 1


def test_cli_plan_file_and_apply(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--plan writes the reviewable record WITHOUT mutating; apply
    executes exactly that plan; and once the installation moves past the
    plan's base, the same file is stale and refused - replanned, never
    partially applied."""
    root = str(tmp_path / "root")
    demo = write_pack(tmp_path / "demo", "demo")
    plan_file = tmp_path / "install.plan.json"

    run_cli("--root", root, "install", "--no-venv", "--plan", str(plan_file), str(demo))
    out = capsys.readouterr().out
    assert "add: demo" in out and f"plan written to {plan_file}" in out
    installer = Installer(Path(root))
    assert installer.current_number() is None  # planning never mutates
    # The plan-time archive is staged content-addressed, inert until applied.
    assert list(installer.artifacts_dir.rglob("*.zip"))

    run_cli("--root", root, "apply", str(plan_file))
    out = capsys.readouterr().out
    assert "add: demo" in out and "activated snapshot 1" in out
    assert installer.current_number() == 1

    # Same file again: the base (empty root) no longer matches.
    with pytest.raises(SystemExit):
        run_cli("--root", root, "apply", str(plan_file))
    assert "plan is stale" in capsys.readouterr().err
    assert installer.generation_numbers() == (1,)


def test_cli_apply_refuses_when_artifacts_reclaimed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An abandoned plan's artifacts are gc-able (they are referenced by
    no generation); applying the plan afterwards refuses UP FRONT, naming
    the packs, instead of failing mid-stage."""
    root = str(tmp_path / "root")
    demo = write_pack(tmp_path / "demo", "demo")
    plan_file = tmp_path / "install.plan.json"
    run_cli("--root", root, "install", "--no-venv", "--plan", str(plan_file), str(demo))
    capsys.readouterr()

    run_cli("--root", root, "gc", "--yes")
    out = capsys.readouterr().out
    assert "would remove: artifacts/" in out and "1 unreferenced item(s) removed" in out

    with pytest.raises(SystemExit):
        run_cli("--root", root, "apply", str(plan_file))
    err = capsys.readouterr().err
    assert "no longer available" in err and "demo" in err


def test_cli_gc_requires_confirmation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = str(tmp_path / "root")
    demo = write_pack(tmp_path / "demo", "demo")
    plan_file = tmp_path / "plan.json"
    run_cli("--root", root, "install", "--no-venv", "--plan", str(plan_file), str(demo))
    capsys.readouterr()

    with pytest.raises(SystemExit):
        run_cli("--root", root, "gc")
    captured = capsys.readouterr()
    assert "would remove: artifacts/" in captured.out
    assert "refusing to mutate" in captured.err
    assert list(Installer(Path(root)).artifacts_dir.rglob("*.zip"))  # still there


def test_cli_snapshot_and_restore(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """snapshot is read-only capture; restore is the same plan/apply
    discipline as every mutation and reproduces the captured lockfile."""
    root = str(tmp_path / "root")
    demo = write_pack(tmp_path / "demo", "demo")
    other = write_pack(tmp_path / "other", "other")
    snap = tmp_path / "env.snapshot.json"

    run_cli("--root", root, "install", "--no-venv", "--yes", str(demo), str(other))
    capsys.readouterr()
    run_cli("--root", root, "snapshot", str(snap))
    out = capsys.readouterr().out
    assert "snapshot: 2 pack(s)" in out and f"snapshot written to {snap}" in out
    assert "unpinned (no venv staged): demo, other" in out  # --no-venv honesty
    installer = Installer(Path(root))
    assert installer.generation_numbers() == (1,)  # capture mutated nothing

    # drift the installation, then restore the snapshot
    run_cli("--root", root, "remove", "--no-venv", "--yes", "other")
    capsys.readouterr()
    run_cli("--root", root, "restore", "--no-venv", "--yes", str(snap))
    out = capsys.readouterr().out
    assert "add: other" in out and "activated snapshot 3" in out
    assert installer.current_lockfile() == installer.lockfile_of(1)

    # restoring what already matches plans nothing and mutates nothing
    run_cli("--root", root, "restore", "--no-venv", str(snap))
    assert "already matches" in capsys.readouterr().out
    assert installer.generation_numbers() == (1, 2, 3)

    # unconfirmed noninteractive restore refuses like any mutation
    run_cli("--root", root, "remove", "--no-venv", "--yes", "other")
    capsys.readouterr()
    with pytest.raises(SystemExit):
        run_cli("--root", root, "restore", "--no-venv", str(snap))
    assert "refusing to mutate" in capsys.readouterr().err


def test_cli_plan_shows_platform_and_accelerator_compat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan shows the selected accelerator, the extra requirements it
    pulls in, and a LOUD (but advisory - the user decides) warning when a
    pack declares platforms excluding this host. The written plan record
    pins the accelerator so apply installs what was reviewed."""
    root = str(tmp_path / "root")
    pack_dir = tmp_path / "compat"
    pack_dir.mkdir()
    foreign = "darwin" if sys.platform != "darwin" else "linux"
    (pack_dir / "dinkster-pack.toml").write_text(
        f'[pack]\nname = "compat"\nplatforms = ["{foreign}"]\nrequires = ["numpy"]\n'
        '[pack.entry]\nnodes = "compat_nodes:NODES"\n'
        '[pack.extra-requires]\ncuda = ["torch==2.5.1", "nvidia-ml-py"]\n'
    )
    (pack_dir / "compat_nodes.py").write_text("NODES = []\n")
    plan_file = tmp_path / "plan.json"

    run_cli(
        "--root",
        root,
        "--accelerator",
        "cuda",
        "install",
        "--no-venv",
        "--plan",
        str(plan_file),
        str(pack_dir),
    )
    out = capsys.readouterr().out
    assert "accelerator: cuda" in out
    assert "+2 cuda requirement(s)" in out
    assert f"WARNING: compat declares platforms {foreign}" in out
    assert f"this host is {sys.platform}" in out
    assert PlanRecord.from_record_json(plan_file.read_text()).accelerator == "cuda"

    # the matching accelerator without extras shows no extras and no warning
    run_cli(
        "--root",
        root,
        "--accelerator",
        "cpu",
        "install",
        "--no-venv",
        "--plan",
        str(tmp_path / "plan2.json"),
        str(pack_dir),
    )
    out = capsys.readouterr().out
    assert "accelerator: cpu" in out and "requirement(s)" not in out


def test_cli_restore_reacquires_missing_artifacts_from_provenance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A snapshot restored on a machine WITHOUT the pack bytes re-fetches
    them from the recorded provenance (here a local: source), shows that
    in the plan, and digest-verifies what it fetched - never a silent
    substitution."""
    root = str(tmp_path / "root")
    demo = write_pack(tmp_path / "demo", "demo")
    snap = tmp_path / "env.snapshot.json"
    run_cli("--root", root, "install", "--no-venv", "--yes", str(demo))
    capsys.readouterr()
    run_cli("--root", root, "snapshot", str(snap))
    capsys.readouterr()

    fresh = str(tmp_path / "fresh-root")
    run_cli("--root", fresh, "restore", "--no-venv", "--yes", str(snap))
    out = capsys.readouterr().out
    assert f"re-acquire demo from local:{demo.resolve()}" in out
    assert "re-acquired demo: digest verified" in out
    assert "activated snapshot 1" in out

    # source tree changed since capture: acquisition refuses loudly
    (demo / "demo_nodes.py").write_text("NODES = [999]\n")
    with pytest.raises(SystemExit):
        run_cli("--root", str(tmp_path / "root2"), "restore", "--no-venv", "--yes", str(snap))
    err = capsys.readouterr().err
    assert "refusing to substitute different bytes" in err

    # Unknown provenance refuses before any acquisition.
    document = json.loads(snap.read_text())
    for entry in document["lockfile"]["packs"]:
        entry["source"] = "unavailable:fixture"
    snap.write_text(json.dumps(document))
    with pytest.raises(SystemExit):
        run_cli("--root", str(tmp_path / "root3"), "restore", "--no-venv", "--yes", str(snap))
    err = capsys.readouterr().err
    assert "not available locally" in err and "demo" in err
    assert "cannot be re-acquired" in err


def _stamped_workflow(path: Path, packs: dict[str, dict[str, str]], dinkster: str = "") -> Path:
    """A minimal workflow document carrying an environment stamp - the
    shape a saving client writes from the live packs table."""
    environment: dict[str, object] = {"packs": packs}
    if dinkster:
        environment["dinkster"] = {"version": dinkster}
    path.write_text(json.dumps({"graphs": {}, "environment": environment}))
    return path


def test_cli_reproduce_rebuilds_from_environment_stamp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """dinkster-pack reproduce: a workflow's environment stamp - elsewhere
    an advisory record - becomes an explicit install target. Bytes are
    re-acquired from stamped provenance digest-verified, claims come
    from the acquired manifests, and the new generation contains
    EXACTLY the stamped packs (extras are removed, shown in the plan)."""
    source_root = tmp_path / "source-root"
    demo = write_pack(tmp_path / "demo", "demo")
    other = write_pack(tmp_path / "other", "other")
    run_cli("--root", str(source_root), "install", "--no-venv", "--yes", str(demo), str(other))
    capsys.readouterr()
    lockfile = Installer(source_root).current_lockfile()
    assert lockfile is not None
    entry = lockfile.get("demo")
    assert entry is not None
    workflow = _stamped_workflow(
        tmp_path / "workflow.json",
        {"demo": {"artifactDigest": entry.artifact_digest, "source": entry.source}},
        dinkster="9.9.9",
    )

    # fresh machine: bytes re-acquired from provenance, then installed
    fresh = tmp_path / "fresh-root"
    run_cli("--root", str(fresh), "reproduce", "--no-venv", "--yes", str(workflow))
    out = capsys.readouterr().out
    assert "note: workflow was stamped by dinkster 9.9.9" in out
    assert f"acquire demo from {entry.source}" in out
    assert "acquired demo: digest verified" in out
    assert "environment stamps pin pack bytes, not python dists" in out
    assert "add: demo" in out and "activated snapshot 1" in out
    reproduced = Installer(fresh).current_lockfile()
    assert reproduced is not None and len(reproduced.packs) == 1
    rebuilt = reproduced.get("demo")
    assert rebuilt is not None
    assert rebuilt.artifact_digest == entry.artifact_digest
    assert rebuilt.claims  # derived from the acquired manifest, never empty

    # existing root with an extra pack: the plan says so, then removes it
    run_cli("--root", str(source_root), "reproduce", "--no-venv", "--yes", str(workflow))
    out = capsys.readouterr().out
    assert "remove: other" in out and "activated snapshot" in out
    after = Installer(source_root).current_lockfile()
    assert after is not None and [e.pack for e in after.packs] == ["demo"]

    # already matching: nothing to do, no new generation
    run_cli("--root", str(fresh), "reproduce", "--no-venv", "--yes", str(workflow))
    assert "nothing to do" in capsys.readouterr().out


def test_cli_reproduce_plan_is_read_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without confirmation, reproduce fetches NOTHING: the plan narrates
    the acquisition it would perform, refuses to mutate noninteractively,
    and leaves the target root without artifacts or a generation."""
    source_root = tmp_path / "source-root"
    demo = write_pack(tmp_path / "demo", "demo")
    run_cli("--root", str(source_root), "install", "--no-venv", "--yes", str(demo))
    capsys.readouterr()
    lockfile = Installer(source_root).current_lockfile()
    assert lockfile is not None
    entry = lockfile.get("demo")
    assert entry is not None
    workflow = _stamped_workflow(
        tmp_path / "workflow.json",
        {"demo": {"artifactDigest": entry.artifact_digest, "source": entry.source}},
    )

    fresh = tmp_path / "fresh-root"
    with pytest.raises(SystemExit):
        run_cli("--root", str(fresh), "reproduce", "--no-venv", str(workflow))
    captured = capsys.readouterr()
    assert f"acquire demo from {entry.source}" in captured.out
    assert "add: demo" in captured.out
    assert "refusing to mutate without confirmation" in captured.err
    fresh_installer = Installer(fresh)
    assert fresh_installer.current_lockfile() is None
    assert not list(fresh_installer.artifacts_dir.rglob("*.zip"))


def test_cli_reproduce_refuses_bad_stamps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = str(tmp_path / "root")
    demo = write_pack(tmp_path / "demo", "demo")
    run_cli("--root", root, "install", "--no-venv", "--yes", str(demo))
    capsys.readouterr()
    lockfile = Installer(Path(root)).current_lockfile()
    assert lockfile is not None
    entry = lockfile.get("demo")
    assert entry is not None

    # no stamp at all
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"graphs": {}}))
    with pytest.raises(SystemExit):
        run_cli("--root", root, "reproduce", "--no-venv", "--yes", str(bare))
    assert "no environment stamp" in capsys.readouterr().err

    # an unpinned stamp entry refuses by default, --skip-unpinned proceeds
    mixed = _stamped_workflow(
        tmp_path / "mixed.json",
        {
            "demo": {"artifactDigest": entry.artifact_digest, "source": entry.source},
            "devpack": {"source": "local:/dev/devpack"},
        },
    )
    with pytest.raises(SystemExit):
        run_cli("--root", root, "reproduce", "--no-venv", "--yes", str(mixed))
    err = capsys.readouterr().err
    assert "no digest pin for: devpack" in err and "--skip-unpinned" in err
    run_cli("--root", root, "reproduce", "--no-venv", "--yes", "--skip-unpinned", str(mixed))
    out = capsys.readouterr().out
    assert "skipping devpack" in out

    # a stamp that pins nothing has nothing to reproduce
    with pytest.raises(SystemExit):
        run_cli(
            "--root",
            root,
            "reproduce",
            "--no-venv",
            "--yes",
            "--skip-unpinned",
            str(_stamped_workflow(tmp_path / "none.json", {"devpack": {}})),
        )
    assert "pins no packs" in capsys.readouterr().err

    # unavailable bytes with un-refetchable provenance
    ghost = _stamped_workflow(
        tmp_path / "ghost.json",
        {"ghost": {"artifactDigest": "blake3:" + "0" * 64, "source": "unavailable:fixture"}},
    )
    with pytest.raises(SystemExit):
        run_cli("--root", root, "reproduce", "--no-venv", "--yes", str(ghost))
    err = capsys.readouterr().err
    assert "not available locally" in err and "cannot be re-fetched" in err

    # a stamp that pairs a pack id with some OTHER pack's digest
    mislabeled = _stamped_workflow(
        tmp_path / "mislabeled.json",
        {"impostor": {"artifactDigest": entry.artifact_digest, "source": entry.source}},
    )
    with pytest.raises(SystemExit):
        run_cli("--root", root, "reproduce", "--no-venv", "--yes", str(mislabeled))
    assert "mislabeled stamp" in capsys.readouterr().err

    # malformed digest strings are named before anything is fetched
    invalid = _stamped_workflow(
        tmp_path / "invalid.json", {"demo": {"artifactDigest": "sha256:nope"}}
    )
    with pytest.raises(SystemExit):
        run_cli("--root", root, "reproduce", "--no-venv", "--yes", str(invalid))
    assert "stamped digest for pack 'demo'" in capsys.readouterr().err


def test_cli_errors_exit_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = str(tmp_path / "root")
    with pytest.raises(SystemExit):
        run_cli("--root", "", "status")
    assert "no install root" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run_cli("--root", root, "remove", "--no-venv", "ghost")
    assert "nothing is installed" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run_cli("--root", root, "install", "--no-venv", str(tmp_path / "nowhere"))
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["raw", "locks", "refused", "missing"])
def test_cli_publishes_exact_archive_with_optional_published_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    from email import policy
    from email.parser import BytesParser

    from dinkster_registry import artifact_digest
    from dinkster_workers.pack_wheel import build_pack_archive

    pack = write_publishable_pack(tmp_path / "demo")
    expected_archive = tmp_path / "demo-1.2.3-py3-none-any.whl"
    build_pack_archive(pack, expected_archive)
    digest = artifact_digest(expected_archive.read_bytes())
    locks = tmp_path / "locks.json"
    lock_bytes = (
        json.dumps(
            {
                variant: {
                    "baseId": "sha256:" + identity * 64,
                    "artifactDigest": digest,
                    "lock": {
                        "format": "dinkster.pack-lock/1",
                        "pack": "demo",
                        "variant": variant,
                        "requiresPython": ">=3.12",
                        "requirements": [],
                        "indexes": [],
                        "packages": [],
                    },
                }
                for variant, identity in (("linux-cpu", "a"), ("win-cpu", "b"))
            }
        ).encode()
        + b"\n"
    )
    if mode != "missing":
        locks.write_bytes(lock_bytes)
    requests: list[tuple[str, str | None, str, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            requests.append(
                (
                    self.path,
                    self.headers.get("Authorization"),
                    self.headers["Content-Type"],
                    self.rfile.read(int(self.headers["Content-Length"])),
                )
            )
            self.send_response(400 if mode == "refused" else 202)
            self.end_headers()
            self.wfile.write(
                b'{"error":{"message":"lock binding refused"}}'
                if mode == "refused"
                else b'{"status":"queued","candidateId":"candidate-1"}'
            )

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    config = tmp_path / "registries.toml"
    config.write_text(
        "[registries.test]\n"
        f'endpoint = "http://127.0.0.1:{server.server_port}"\n'
        'token-env = "DINKSTER_TEST_PUBLISH_TOKEN"\n'
    )
    monkeypatch.setenv("DINKSTER_TEST_PUBLISH_TOKEN", "test-publish-token")
    arguments = [
        "--registries",
        str(config),
        "--registry",
        "test",
        "publish",
        "--no-preflight",
        "--version",
        "1.2.3",
        str(pack),
    ]
    if mode != "raw":
        arguments.extend(["--locks", str(locks)])
    try:
        if mode in {"refused", "missing"}:
            with pytest.raises(SystemExit) as error:
                run_cli(*arguments)
            assert error.value.code == 2
            detail = capsys.readouterr().err
            if mode == "refused":
                assert "lock binding refused" in detail
            else:
                assert "cannot read publication input" in detail and "locks.json" in detail
        else:
            run_cli(*arguments)
            assert "as candidate candidate-1" in capsys.readouterr().out
        if mode == "missing":
            assert requests == []
            return
        assert len(requests) == 1
        path, authorization, content_type, body = requests[0]
        assert path == "/v1/publish/demo/versions/1.2.3"
        assert authorization == "Bearer test-publish-token"
        if mode == "raw":
            assert (
                content_type == "application/octet-stream" and body == expected_archive.read_bytes()
            )
        else:
            message = BytesParser(policy=policy.default).parsebytes(
                f"Content-Type: {content_type}\r\n\r\n".encode() + body
            )
            parts = list(message.iter_parts())
            assert [part.get_param("name", header="content-disposition") for part in parts] == [
                "archive",
                "locks",
            ]
            assert parts[0].get_filename() == expected_archive.name
            assert parts[0].get_content_type() == "application/octet-stream"
            assert parts[0].get_payload(decode=True) == expected_archive.read_bytes()
            assert parts[1].get_filename() is None
            assert parts[1].get_payload(decode=True) == lock_bytes
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


# ---------------------------------------------------------------------------
# git install sources (same artifact path, provenance-pinned commits)
# ---------------------------------------------------------------------------


@pytest.fixture
def git_pack(tmp_path: Path, git_server) -> tuple[Path, str]:
    directory = git_server["root"] / tmp_path.name
    write_pack(directory, "demo")
    _git(directory, "init", "-q")
    # The archive assertion compares committed bytes with the original worktree.
    _git(directory, "config", "core.autocrlf", "false")
    _commit(directory, "init")
    return directory, git_server["url"].replace("source.git", f"{directory.name}/.git")


def _git(repo: Path, *args: str) -> str:
    import subprocess

    env = {
        **os.environ,
        # fixture-repo identity only; never touches any real repo config
        "GIT_AUTHOR_NAME": "Fixture",
        "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
        "GIT_COMMITTER_NAME": "Fixture",
        "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
    }
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


def test_lock_git_pack_pins_the_commit(tmp_path: Path, git_pack: tuple[Path, str]) -> None:
    repo, url = git_pack
    head = _git(repo, "rev-parse", "HEAD")
    entry, archive = lock_git_pack(url, tmp_path / "artifacts")
    assert entry.pack == "demo"
    assert entry.publisher == "local"
    assert entry.source == f"git:{url}@{head}"
    assert archive.is_file()
    # the clone archives to the same digest as the worktree itself
    # (.git is excluded from artifacts, so the trees are identical)
    rebuilt = build_artifact(repo, tmp_path / "worktree.zip")
    assert rebuilt == entry.artifact_digest


def test_lock_git_pack_ref_selects_history(tmp_path: Path, git_pack: tuple[Path, str]) -> None:
    repo, url = git_pack
    _git(repo, "tag", "v1")
    (repo / "demo_nodes.py").write_text("NODES = [2]\n")
    _commit(repo, "change")
    at_tag, _ = lock_git_pack(url, tmp_path / "artifacts", ref="v1")
    at_head, _ = lock_git_pack(url, tmp_path / "artifacts")
    assert at_tag.artifact_digest != at_head.artifact_digest
    assert at_tag.source.endswith(_git(repo, "rev-parse", "v1"))


def test_lock_git_pack_fails_loudly(tmp_path: Path, git_pack: tuple[Path, str]) -> None:
    _, url = git_pack
    with pytest.raises(InstallError, match="cannot fetch public git source"):
        lock_git_pack(url.replace("/.git", "/nowhere.git"), tmp_path / "artifacts")
    with pytest.raises(InstallError, match="cannot fetch public git source"):
        lock_git_pack(url, tmp_path / "artifacts", ref="no-such-ref")


# ---------------------------------------------------------------------------
# artifact re-acquisition from recorded provenance (digest-verified)
# ---------------------------------------------------------------------------


def test_acquire_refuses_changed_or_vanished_local_source(tmp_path: Path) -> None:
    installer = make_installer(tmp_path)
    demo = write_pack(tmp_path / "demo", "demo")
    entry, archive = lock_local_pack(demo, installer.artifacts_dir)
    archive.unlink()
    (demo / "demo_nodes.py").write_text("NODES = [999]\n")
    with pytest.raises(InstallError, match="refusing to substitute different bytes"):
        installer.acquire(entry)
    # the mismatched candidate was discarded, not admitted
    assert not installer.artifact_available(entry)
    assert not list(installer.artifacts_dir.rglob("*.zip"))
    assert not list(installer.artifacts_dir.glob("acquire-*"))
    shutil.rmtree(demo)
    with pytest.raises(InstallError, match="no longer exists"):
        installer.acquire(entry)


def test_acquire_refetches_git_source_at_the_recorded_commit(
    tmp_path: Path, git_pack: tuple[Path, str]
) -> None:
    """git: provenance pins the exact commit, so re-acquisition succeeds
    even after the branch moves on - the recorded commit is checked out,
    not HEAD."""
    installer = make_installer(tmp_path)
    repo, url = git_pack
    entry, archive = lock_git_pack(url, installer.artifacts_dir)
    (repo / "demo_nodes.py").write_text("NODES = [2]\n")
    _commit(repo, "moved on")
    archive.unlink()
    installer.acquire(entry)
    assert installer.artifact_available(entry) and archive.is_file()


def test_acquire_registry_source_downloads_digest_verified(tmp_path: Path) -> None:
    """Registry acquisition is a content-addressed download: the fetcher
    only moves bytes, and the entry's recorded digest decides admission.
    Exact bytes are admitted (once - present bytes never re-fetch); wrong
    bytes or a failed download refuse and leave the store untouched."""
    staging = make_installer(tmp_path)
    demo = write_pack(tmp_path / "demo", "demo")
    entry, archive = lock_local_pack(demo, staging.artifacts_dir)
    data = archive.read_bytes()
    archive.unlink()
    release = replace(entry, source="registry", version="1.0.0")

    calls: list[str] = []

    def fetch(requested: LockedPack) -> bytes:
        calls.append(requested.artifact_digest)
        return data

    installer = Installer(
        tmp_path / "root", provision=fake_provision, freeze=fake_freeze, registry_fetch=fetch
    )
    assert installer.acquirable(release)
    assert installer.acquirable(replace(release, source="registry:main"))
    installer.acquire(release)
    assert installer.artifact_available(release)
    assert calls == [release.artifact_digest]
    installer.acquire(release)  # idempotent: present bytes never re-fetch
    assert calls == [release.artifact_digest]

    # a lying registry: bytes that hash differently are refused, store untouched
    lying = Installer(
        tmp_path / "lying-root",
        provision=fake_provision,
        freeze=fake_freeze,
        registry_fetch=lambda _entry: b"not the recorded bytes",
    )
    with pytest.raises(InstallError, match="refusing to\\s+substitute different bytes"):
        lying.acquire(release)
    assert not list(lying.artifacts_dir.rglob("*.zip"))

    # a failed download propagates and admits nothing
    def broken(_entry: LockedPack) -> bytes:
        raise InstallError("registry download of demo from nowhere failed: down")

    offline = Installer(
        tmp_path / "offline-root",
        provision=fake_provision,
        freeze=fake_freeze,
        registry_fetch=broken,
    )
    with pytest.raises(InstallError, match="failed: down"):
        offline.acquire(release)
    assert not list(offline.artifacts_dir.rglob("*.zip"))


def _serve_artifacts(
    files: Mapping[str, bytes | Callable[[], bytes]], requests: list[tuple[str, str | None]]
) -> ThreadingHTTPServer:
    """A registry stand-in: plain HTTP GET of hosted paths, recording
    (path, Authorization header) per request. Caller must shutdown()."""

    class Handler(BaseHTTPRequestHandler):
        def respond(self) -> None:
            requests.append((self.path, self.headers.get("Authorization")))
            blob = files.get(self.path)
            if blob is None:
                self.send_response(404)
                self.end_headers()
                return
            if callable(blob):
                blob = blob()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "application/octet-stream" if self.path.endswith(".whl") else "text/html",
            )
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(blob)

        def do_HEAD(self) -> None:
            self.respond()

        def do_GET(self) -> None:
            self.respond()

        def do_POST(self) -> None:
            # Finish receiving the upload before closing the response connection.
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.respond()

        def log_message(self, format: str, *args: object) -> None:
            pass  # keep test output clean

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _static_release(entry: LockedPack, data: bytes) -> dict[str, object]:
    filename = f"{entry.pack.replace('-', '_')}-{entry.version}-py3-none-any.whl"
    sha256 = hashlib.sha256(data).hexdigest()
    return {
        "name": entry.pack,
        "version": entry.version,
        "publisher": entry.publisher,
        "library": False,
        "requires": [],
        "engine": ">=0.0.2.dev0,<1",
        "wheels": [
            {
                "filename": filename,
                "sha256": sha256,
                "url": f"wheels/{sha256}/{filename}",
                "size": len(data),
                "digest": entry.artifact_digest,
                "tags": ["py3-none-any"],
            }
        ],
        "installLocks": {},
    }


def _static_indexes(releases: Sequence[Mapping[str, object]]) -> dict[str, bytes]:
    packs: dict[str, list[Mapping[str, object]]] = {}
    for row in releases:
        packs.setdefault(str(row["name"]), []).append(row)
    catalog = []
    files = {}
    for name, rows in packs.items():
        latest = max(rows, key=lambda row: Version(str(row["version"])))
        catalog.append(
            {
                "name": name,
                "publisher": latest["publisher"],
                "latestVersion": latest["version"],
                "library": latest.get("library", False),
                "url": f"packs/{name}/index.json",
            }
        )
        files[f"/static/packs/{name}/index.json"] = json.dumps(
            {"schemaVersion": 2, "name": name, "items": rows}
        ).encode()
    files["/static/packs/index.json"] = json.dumps({"schemaVersion": 2, "items": catalog}).encode()
    return files


def test_exact_library_release_resolves_and_downloads_without_node_discovery(
    tmp_path: Path,
) -> None:
    from dinkster.registries import (
        NamedRegistry,
        StaticPackIndex,
        resolve_compatible_release,
        resolve_release,
    )

    installer = make_installer(tmp_path)
    demo = write_pack(tmp_path / "demo", "demo")
    entry, archive = lock_local_pack(demo, installer.artifacts_dir)
    data = archive.read_bytes()
    entry = replace(entry, source="registry", version="1.0.0")
    record = {**_static_release(entry, data), "library": True}
    wheel = cast("list[dict[str, object]]", record["wheels"])[0]
    files = {
        **_static_indexes([record]),
        f"/static/{wheel['url']}": data,
    }
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(files, requests)
    try:
        registry = NamedRegistry("", f"http://127.0.0.1:{server.server_port}")
        index = StaticPackIndex()
        selected = resolve_release(registry, "demo", "1.0.0", engine_version="0.5", index=index)
        assert selected.artifact_digest == entry.artifact_digest
        assert selected.version == "1.0.0"
        assert selected.pack == "demo"
        assert http_registry_fetcher(registry.endpoint, index=index)(selected) == data
        with pytest.raises(InstallError, match="no release demo@2.0.0"):
            resolve_release(registry, "demo", "2.0.0", index=index)
        with pytest.raises(InstallError, match="engine"):
            resolve_release(registry, "demo", "1.0.0", engine_version="2.0", index=index)
        assert index.catalog(registry) == ()
        assert index.releases(registry, "demo") == ()
        with pytest.raises(InstallError, match="demo"):
            resolve_compatible_release(registry, "demo", "1.0.0", "0.5", index=index)
    finally:
        server.shutdown()


def test_http_registry_fetcher_uses_verified_static_wheel(tmp_path: Path) -> None:
    """Index and wheel requests stay under the static prefix with exact hash checks."""
    installer = make_installer(tmp_path)
    demo = write_pack(tmp_path / "demo", "demo")
    entry, archive = lock_local_pack(demo, installer.artifacts_dir)
    data = archive.read_bytes()
    release = replace(entry, source="registry", version="1.0.0")

    requests: list[tuple[str, str | None]] = []
    record = _static_release(release, data)
    index_path = "/static/packs/index.json"
    wheel = cast("list[dict[str, object]]", record["wheels"])[0]
    artifact_path = f"/static/{wheel['url']}"
    server = _serve_artifacts(
        {
            **_static_indexes([record]),
            artifact_path: data,
        },
        requests,
    )
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        fetch = http_registry_fetcher(endpoint + "/")  # trailing slash normalized
        assert fetch(release) == data
        assert requests == [
            (index_path, None),
            ("/static/packs/demo/index.json", None),
            (artifact_path, None),
        ]

        authed = http_registry_fetcher(endpoint, token="s3cret")
        assert authed(release) == data
        assert requests[-3:] == [
            (index_path, "Bearer s3cret"),
            ("/static/packs/demo/index.json", "Bearer s3cret"),
            (artifact_path, "Bearer s3cret"),
        ]

        missing = replace(release, artifact_digest="blake3:" + "0" * 64)
        with pytest.raises(InstallError, match=r"registry download of demo@1\.0\.0 .* failed"):
            fetch(missing)
    finally:
        server.shutdown()

    with pytest.raises(InstallError, match="must be an http\\(s\\) URL"):
        http_registry_fetcher("file:///etc")
    with pytest.raises(InstallError, match="failed"):
        http_registry_fetcher("http://127.0.0.1:1")(release)  # connection refused


@pytest.mark.parametrize("target", ["index", "wheel"])
@pytest.mark.parametrize(
    "outcome",
    [
        "timeout",
        "disconnect",
        "exhausted",
        "http",
        "corrupt",
        "retry-corrupt",
        "handshake",
        "certificate",
    ],
)
def test_registry_download_retries_only_transport(
    target: str,
    outcome: str,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ssl
    import urllib.error
    from collections import Counter

    from dinkster_registry import artifact_digest

    data = b"verified registry wheel bytes"
    release = LockedPack("demo", "1.0.0", artifact_digest(data), "acme", ())
    record = _static_release(release, data)
    index_path = "/static/packs/index.json"
    wheel = cast("list[dict[str, object]]", record["wheels"])[0]
    wheel_path = f"/static/{wheel['url']}"
    indexes = _static_indexes([record])
    target_path = index_path if target == "index" else wheel_path
    counts: Counter[str] = Counter()
    release_stalled = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            counts[self.path] += 1
            attempt = counts[self.path]
            if self.path == target_path:
                if outcome == "exhausted" or attempt == 1 and outcome == "disconnect":
                    self.close_connection = True
                    return
                if outcome == "http":
                    self.send_error(503)
                    return
                if attempt == 1 and outcome in ("timeout", "retry-corrupt"):
                    self.send_response(200)
                    self.send_header("Content-Length", "100")
                    self.end_headers()
                    self.wfile.flush()
                    release_stalled.wait(30)
                    self.close_connection = True
                    return
                release_stalled.set()
            payload = indexes.get(self.path, data)
            if self.path == target_path and outcome in ("corrupt", "retry-corrupt"):
                payload = b"not valid JSON" if target == "index" else b"x" * len(data)
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    if outcome in ("handshake", "certificate"):
        original = installer_module.urllib.request.urlopen
        interrupted = False

        def handshake(request, *args, **kwargs):
            nonlocal interrupted
            if request.full_url.endswith(target_path) and not interrupted:
                interrupted = True
                error = (
                    TimeoutError("TLS handshake timed out")
                    if outcome == "handshake"
                    else ssl.SSLCertVerificationError("certificate verify failed")
                )
                raise urllib.error.URLError(error)
            return original(request, *args, **kwargs)

        monkeypatch.setattr(installer_module.urllib.request, "urlopen", handshake)
    try:
        fetch = http_registry_fetcher(f"http://127.0.0.1:{server.server_port}", timeout=1)
        if outcome in ("timeout", "disconnect", "handshake"):
            assert fetch(release) == data
        else:
            reason = {
                "exhausted": "failed",
                "http": "HTTP Error 503" if target == "wheel" else "HTTP 503",
                "corrupt": "invalid JSON" if target == "index" else "wheel.hash-mismatch",
                "retry-corrupt": "invalid JSON" if target == "index" else "wheel.hash-mismatch",
                "certificate": "certificate verify failed",
            }[outcome]
            with pytest.raises(InstallError, match=reason):
                fetch(release)
        attempts = (
            3
            if outcome == "exhausted"
            else 1
            if outcome in ("http", "corrupt", "certificate")
            else 2
        )
        received = attempts - 1 if outcome in ("handshake", "certificate") else attempts
        expected = (
            {index_path: 1, wheel_path: received} if target == "wheel" else {index_path: received}
        )
        if received == 0:
            del expected[target_path]
        if target == "index" and outcome in ("timeout", "disconnect", "handshake"):
            expected[wheel_path] = 1
        if target == "wheel" or outcome in ("timeout", "disconnect", "handshake"):
            expected["/static/packs/demo/index.json"] = 1
        assert counts == expected
        if attempts > 1:
            assert "attempt 1/3" in caplog.text
            assert f"attempt {attempts}/3" in caplog.text
    finally:
        release_stalled.set()
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize(
    ("size", "malformed"),
    [
        (None, True),
        ("missing", True),
        (True, True),
        (False, True),
        (-1, True),
        ("2", True),
        (2.5, True),
        (0, False),
        (1, False),
        (3, False),
    ],
)
def test_http_registry_fetcher_rejects_invalid_wheel_size(size: object, malformed: bool) -> None:
    release = LockedPack("demo", "1.0.0", "blake3:" + "1" * 64, "acme", ())
    data = b"ab"
    record = _static_release(release, data)
    wheel = cast("list[dict[str, object]]", record["wheels"])[0]
    if size == "missing":
        del wheel["size"]
    else:
        wheel["size"] = size
    index_path = "/static/packs/index.json"
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(
        {
            **_static_indexes([record]),
            f"/static/{wheel['url']}": data,
        },
        requests,
    )
    try:
        reason = "invalid wheel" if malformed else "wheel.hash-mismatch"
        with pytest.raises(InstallError, match=reason) as refusal:
            http_registry_fetcher(f"http://127.0.0.1:{server.server_port}")(release)
        assert "demo@1.0.0" in str(refusal.value)
        if malformed:
            assert requests == [(index_path, None), ("/static/packs/demo/index.json", None)]
    finally:
        server.shutdown()


@pytest.mark.parametrize("route", ["restore", "apply", "reproduce", "rollback"])
def test_cli_published_restore_routes_require_managed_generation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], route: str
) -> None:
    source_root = tmp_path / "source-root"
    demo = write_pack(tmp_path / "demo", "demo")
    snap = tmp_path / "env.snapshot.json"
    run_cli("--root", str(source_root), "install", "--no-venv", "--yes", str(demo))
    run_cli("--root", str(source_root), "snapshot", str(snap))
    capsys.readouterr()
    document = json.loads(snap.read_text())
    [entry_record] = document["lockfile"]["packs"]
    entry_record["source"] = "registry"
    snap.write_text(json.dumps(document))
    target = Lockfile.from_record_json(json.dumps(document["lockfile"]))
    installer = Installer(source_root)
    current = installer.current_lockfile()
    assert current is not None
    if route == "apply":
        saved = tmp_path / "plan.json"
        saved.write_text(
            PlanRecord(target, current.record_digest(), venvs=False, acquire=True).record_json()
        )
        command = ("apply", str(saved))
    elif route == "reproduce":
        workflow = tmp_path / "workflow.json"
        workflow.write_text(json.dumps({"environment": {"packs": {"demo": entry_record}}}))
        command = ("reproduce", str(workflow), "--no-venv", "--yes")
    elif route == "rollback":
        (source_root / "generations/1.json").write_text(target.record_json())
        (source_root / "generations/2.json").write_text(current.record_json())
        (source_root / "current").write_text("2\n")
        command = ("rollback", "--no-venv", "--yes")
    else:
        command = ("restore", str(snap), "--no-venv", "--yes")
    before = {p: p.read_bytes() for p in source_root.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit):
        run_cli("--root", str(source_root), "--registry", "http://127.0.0.1:1", *command)
    assert "registry.managed-generation-required" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in source_root.rglob("*") if p.is_file()} == before


def test_cli_git_install_and_update(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], git_pack: tuple[Path, str]
) -> None:
    root = str(tmp_path / "root")
    repo, url = git_pack

    run_cli("--root", root, "install", "--no-venv", "--yes", f"git+{url}")
    out = capsys.readouterr().out
    assert "add: demo" in out and "activated snapshot 1" in out
    assert "development: local/git sources are not reviewed by the registry" in out
    assert "not reproducible from ranges" in out
    installer = Installer(Path(root))
    lockfile = installer.current_lockfile()
    assert lockfile is not None
    assert lockfile.packs[0].source.startswith(f"git:{url}@")

    # nothing changed upstream: update is a no-op, no new generation
    run_cli("--root", root, "update", "--no-venv")
    assert "nothing to do" in capsys.readouterr().out
    assert installer.generation_numbers() == (1,)

    # upstream moves: update re-locks the new commit as generation 2
    (repo / "demo_nodes.py").write_text("NODES = [3]\n")
    new_head = _commit(repo, "upstream change")
    run_cli("--root", root, "update", "--no-venv", "--yes")
    out = capsys.readouterr().out
    assert "reinstall: demo" in out and "activated snapshot 2" in out
    lockfile = installer.current_lockfile()
    assert lockfile is not None
    assert lockfile.packs[0].source == f"git:{url}@{new_head}"
    served = Path(installer.packs_for_serving()[0].manifest).parent
    assert (served / "demo_nodes.py").read_text() == "NODES = [3]\n"

    with pytest.raises(SystemExit):
        run_cli("--root", root, "update", "--no-venv", "ghost")
    assert "not installed" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Named registries: config, selection, routing, and pack@version resolution
# ---------------------------------------------------------------------------


def write_registries(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


def test_registries_config_loads_and_refuses_loudly(tmp_path: Path) -> None:
    """The registries table parses strictly: canonical names only, http(s)
    endpoints, at most one default, no unknown keys - config is
    configuration, never best-effort."""
    from dinkster.registries import load_registries

    config = load_registries(
        write_registries(
            tmp_path / "registries.toml",
            '[registries.public]\nendpoint = "https://reg.example.org/"\ndefault = true\n\n'
            '[registries.corp]\nendpoint = "http://reg.corp.internal"\n'
            'token-env = "CORP_TOKEN"\n',
        )
    )
    assert config.names == ("public", "corp")
    public = config.default_registry()
    assert public is not None and public.name == "public"
    assert public.endpoint == "https://reg.example.org"  # trailing slash normalized
    corp = config.get("corp")
    assert corp is not None and corp.token_env == "CORP_TOKEN"
    assert corp.source == "registry:http://reg.corp.internal"
    assert config.get("Corp") is corp  # canonical lookup, one grammar

    for body, complaint in (
        ('[registries.corp]\nendpoint = "ftp://x"\n', "http\\(s\\)"),
        ('[registries.corp]\ntoken-env = "T"\n', "requires an endpoint"),
        ('[registries.Corp]\nendpoint = "http://x"\n', "lowercase"),  # one name grammar
        (
            # distinct TOML keys, one canonical identity
            '[registries."corp.x"]\nendpoint = "http://a"\n\n'
            '[registries.corp-x]\nendpoint = "http://b"\n',
            "names 'corp-x' twice",
        ),
        (
            '[registries.a]\nendpoint = "http://a"\ndefault = true\n\n'
            '[registries.b]\nendpoint = "http://b"\ndefault = true\n',
            "multiple defaults",
        ),
        ('[registries.a]\nendpoint = "http://a"\nurl = "http://b"\n', "unknown keys"),
        ("[other]\nx = 1\n", "unknown top-level"),
        ("not toml [", "not valid TOML"),
    ):
        with pytest.raises(InstallError, match=complaint):
            load_registries(write_registries(tmp_path / "bad.toml", body))

    with pytest.raises(InstallError, match="cannot read"):
        load_registries(tmp_path / "missing.toml")


def test_resolve_release_is_exact_or_refusal(tmp_path: Path) -> None:
    """Resolution asks one registry for the exact (pack, version) and
    cross-checks the answer: a 404 names the miss, a substituted or
    malformed record refuses - the index can confess or refuse, never
    redirect."""
    from dinkster.registries import NamedRegistry, RegistryConfig, resolve_release

    installer = make_installer(tmp_path)
    demo = write_pack(tmp_path / "demo", "demo")
    entry, _ = lock_local_pack(demo, installer.artifacts_dir)
    release = replace(entry, version="1.0.0", publisher="acme")
    good = "/static/packs/demo/index.json"
    record = _static_release(release, b"wheel")
    files = _static_indexes([record])
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(files, requests)
    try:
        registry = NamedRegistry(
            name="corp", endpoint=f"http://127.0.0.1:{server.server_port}", token_env="RESOLVE_T"
        )
        resolved = resolve_release(registry, "Demo", "1.0.0")
        assert resolved.pack == "demo" and resolved.version == "1.0.0"
        assert resolved.artifact_digest == entry.artifact_digest
        assert resolved.publisher == "acme"
        assert resolved.source == "registry:" + registry.endpoint
        retained = Lockfile.from_record_json(Lockfile.of([resolved]).record_json())
        rebound = RegistryConfig((NamedRegistry("corp", "https://another.example.test"),))
        assert rebound.registry_for(retained.packs[0]).endpoint == registry.endpoint
        assert RegistryConfig().registry_for(retained.packs[0]).endpoint == registry.endpoint
        assert requests[-1] == (good, None)  # token env unset: no header

        with pytest.raises(InstallError, match="publishes no release demo@0.0.1"):
            resolve_release(registry, "demo", "0.0.1")
        with pytest.raises(InstallError, match="publishes no release demo@2.0.0"):
            resolve_release(registry, "demo", "2.0.0")
        wheel = cast("list[dict[str, object]]", record["wheels"])[0]
        wheel["digest"] = "md5:1"
        files.update(_static_indexes([record]))
        with pytest.raises(InstallError, match="invalid wheel fields"):
            resolve_release(registry, "demo", "1.0.0")
        files[good] = b"not json"
        with pytest.raises(InstallError, match="invalid JSON"):
            resolve_release(registry, "demo", "1.0.0")
        record = _static_release(release, b"wheel")
        record["publisher"] = 7
        files[good] = json.dumps({"schemaVersion": 2, "name": "demo", "items": [record]}).encode()
        with pytest.raises(InstallError, match="malformed release record"):
            resolve_release(registry, "demo", "1.0.0")
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("inference", "numpy", "platform", "expected"),
    [
        ("0.1.2", "2.0", "linux", "1.0"),
        ("0.1.3", "2.0", "linux", "2.0"),
        ("0.1.3", "2.1", "linux", "3.0"),
        ("0.1.3", "2.1", "win32", "4.0"),
        ("0.1.3rc1", "2.0", "linux", "1.0"),
        (None, "2.1", "linux", None),
    ],
)
def test_registry_selects_pack_against_engine_provided_packages(
    inference: str | None, numpy: str, platform: str, expected: str | None
) -> None:
    from dinkster.registries import NamedRegistry, resolve_compatible_release, resolve_release

    requirements = {
        "1.0": ["dinkster-inference>=0.1.2", "private-helper>=99"],
        "2.0": ["dinkster-inference>=0.1.3"],
        "3.0": ["dinkster-inference>=0.1.3", "numpy>=2.1"],
        "4.0": ["dinkster-inference>=0.1.3", "numpy>=2.2; sys_platform == 'linux'"],
    }
    rows = [
        {
            **_static_release(
                LockedPack("demo", version, "blake3:" + str(i) * 64, "dinkster", ()), b"wheel"
            ),
            "requires": values,
        }
        for i, (version, values) in enumerate(requirements.items(), start=1)
    ]
    server = _serve_artifacts(_static_indexes(rows), [])
    try:
        registry = NamedRegistry(name="", endpoint=f"http://127.0.0.1:{server.server_port}")
        packages = {"dinkster-api": "0.5", "numpy": numpy}
        if inference is not None:
            packages["dinkster-inference"] = inference
        skipped: list[str] = []
        if expected is None:
            with pytest.raises(InstallError, match="dinkster-inference==absent"):
                resolve_compatible_release(
                    registry,
                    "demo",
                    "1.0",
                    "0.5",
                    skipped=skipped,
                    engine_packages=packages,
                    markers={"sys_platform": platform},
                )
        else:
            selected = resolve_compatible_release(
                registry,
                "demo",
                "1.0",
                "0.5",
                skipped=skipped,
                engine_packages=packages,
                markers={"sys_platform": platform},
            )
            assert selected.version == expected
            assert len(skipped) == 4 - int(expected.split(".")[0])
            if skipped:
                assert "demo@4.0 skipped" in skipped[0]
                assert "engine provides" in skipped[0]
                assert "upgrade the engine" in skipped[0]
        if expected != "4.0":
            with pytest.raises(InstallError, match="upgrade the engine or select an older"):
                resolve_release(
                    registry,
                    "demo",
                    "4.0",
                    engine_version="0.5",
                    engine_packages=packages,
                    markers={"sys_platform": platform},
                )
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("compatible", "2.0"),
        ("variant", "1.0"),
        ("base", "2.0"),
        ("python", "1.0"),
        ("inference", "1.0"),
        ("missing", None),
        ("corrupt", None),
        ("invalid-json", None),
    ],
)
def test_registry_update_distinguishes_incompatible_and_unavailable_locks(
    condition: str,
    expected: str | None,
) -> None:
    from dinkster_registry import artifact_digest
    from dinkster_workers.pack_lock import PackLock

    from dinkster.registries import (
        NamedRegistry,
        RegistryConfig,
        StaticPackIndex,
        plan_registry_changes,
    )

    base = "sha256:" + "a" * 64
    entries, rows = [], []
    files: dict[str, bytes] = {}
    for version, digit in (("1.0", "1"), ("2.0", "2")):
        entry = LockedPack("demo", version, "blake3:" + digit * 64, "dinkster", ())
        lock = (
            PackLock(
                "demo",
                "fixture-cpu",
                ">=99" if version == "2.0" and condition == "python" else ">=3.12",
                ("dinkster-inference>=9",)
                if version == "2.0" and condition == "inference"
                else ("private-helper>=" + version,),
                (),
                (),
            )
            .to_json()
            .encode()
        )
        if version == "2.0" and condition == "invalid-json":
            lock = b"{"
        digest = artifact_digest(lock)
        url = "locks/" + digest.replace(":", "/") + ".json"
        binding = {
            "baseId": "sha256:" + "b" * 64 if version == "2.0" and condition == "base" else base,
            "artifactDigest": entry.artifact_digest,
            "digest": digest,
            "size": len(lock),
            "url": url,
        }
        rows.append(
            {
                **_static_release(entry, b"wheel"),
                "installLocks": {}
                if version == "2.0" and condition == "variant"
                else {"fixture-cpu": binding},
            }
        )
        entries.append(entry)
        if version != "2.0" or condition != "missing":
            files["/static/" + url] = (
                b"x" * len(lock) if version == "2.0" and condition == "corrupt" else lock
            )
    files.update(_static_indexes(rows))
    server = _serve_artifacts(files, [])
    try:
        registry = NamedRegistry(name="", endpoint=f"http://127.0.0.1:{server.server_port}")
        installed = Lockfile.of((replace(entries[0], source="registry:" + registry.endpoint),))
        errors: list[str] = []
        sources, locks = plan_registry_changes(
            RegistryConfig(),
            installed,
            updates=("demo",),
            engine_version="0.5",
            variant="fixture-cpu",
            base_id=base,
            selected=registry,
            engine_packages={"dinkster-api": "0.5", "dinkster-inference": "0.1"},
            markers={"python_full_version": "3.12.1"},
            errors=errors,
            index=StaticPackIndex(),
        )
        if expected is None:
            assert sources.packs[0].version == "2.0"
            assert not locks
            assert any("demo@2.0 dependency lock" in error for error in errors)
            with pytest.raises(InstallError, match="demo@2.0 dependency lock"):
                plan_registry_changes(
                    RegistryConfig(),
                    installed,
                    updates=("demo",),
                    engine_version="0.5",
                    variant="fixture-cpu",
                    base_id=base,
                    selected=registry,
                    engine_packages={"dinkster-api": "0.5", "dinkster-inference": "0.1"},
                    markers={"python_full_version": "3.12.1"},
                    index=StaticPackIndex(),
                )
        else:
            assert not errors
            assert sources.packs[0].version == expected
            assert locks[0].packages[-1].version == expected
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    ("minimum", "engine", "expected"),
    [
        ("1.0", "0.5", "10.0"),
        ("1.0", "0.6", "2.8rc1"),
        ("1.0", "0.4", "1.5"),
        ("1.5", "0.4", "1.5"),
        ("2.0", "0.4", None),
        ("1.0", "0.3", None),
    ],
)
def test_registry_resolves_newest_compatible_pack_across_all_pages(
    minimum: str, engine: str, expected: str | None
) -> None:
    from dinkster.registries import NamedRegistry, resolve_compatible_release

    versions = [
        ("12.0", ">=0.7,<0.9"),
        ("10.0", ">=0.5,<0.6"),
        ("2.8rc1", ">=0.6,<0.7"),
        ("2.7", ">=0.5,<0.6"),
        ("1.5", ">=0.4,<0.5"),
    ]
    digests = {
        version: "blake3:" + f"{index:064x}" for index, (version, _) in enumerate(versions, start=1)
    }
    rows = []
    for version, bounds in versions:
        entry = LockedPack("demo", version, digests[version], "dinkster", ())
        rows.append({**_static_release(entry, b"wheel"), "engine": bounds})
    files = _static_indexes(rows)
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(files, requests)
    try:
        registry = NamedRegistry(name="", endpoint=f"http://127.0.0.1:{server.server_port}")
        if expected is None:
            with pytest.raises(InstallError, match=f"demo.*{minimum}.*{engine}"):
                resolve_compatible_release(registry, "demo", minimum, engine)
        else:
            selected = resolve_compatible_release(registry, "demo", minimum, engine)
            assert selected.version == expected
            assert selected.artifact_digest == digests[expected]
            assert selected.pack == "demo"
            assert selected.source == registry.source
        assert requests == [
            ("/static/packs/index.json", None),
            ("/static/packs/demo/index.json", None),
        ]
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    "problem", [None, "url", "name", "duplicate", "identity", "substitution", "missing", "schema"]
)
def test_split_registry_reads_only_selected_packs_and_refuses_substitution(
    problem: str | None,
) -> None:
    from dinkster.registries import NamedRegistry, StaticPackIndex, resolve_release

    entry = LockedPack("demo", "1.0", "blake3:" + "b" * 64, "acme", ())
    row = _static_release(entry, b"wheel")
    catalog_row = {
        "name": "demo",
        "latestVersion": "1.0",
        "publisher": "acme",
        "library": False,
        "url": "packs/demo/index.json",
    }
    other = {**catalog_row, "name": "other", "url": "packs/other/index.json"}
    if problem == "url":
        catalog_row["url"] = "../private/index.json"
    if problem == "name":
        catalog_row["name"] = "Demo"
    catalog = {"schemaVersion": 2, "items": [catalog_row, other]}
    if problem == "duplicate":
        catalog["items"] = [catalog_row, catalog_row]
    document = {
        "schemaVersion": 9 if problem == "schema" else 2,
        "name": "other" if problem == "identity" else "demo",
        "items": []
        if problem == "missing"
        else [
            _static_release(replace(entry, pack="other"), b"wheel")
            if problem == "substitution"
            else row
        ],
    }
    files = {
        "/static/packs/index.json": json.dumps(catalog).encode(),
        "/static/packs/demo/index.json": json.dumps(document).encode(),
    }
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(files, requests)
    try:
        registry = NamedRegistry("", f"http://127.0.0.1:{server.server_port}")
        index = StaticPackIndex()
        if problem:
            with pytest.raises(
                InstallError,
                match={
                    "url": "invalid pack fields",
                    "name": "invalid pack fields",
                    "duplicate": "repeats demo",
                    "identity": "identity differs",
                    "substitution": "substitutes another pack",
                    "missing": "publishes no release demo@1.0",
                    "schema": "unsupported schema 9; update Dinkster",
                }[problem],
            ):
                resolve_release(registry, "demo", "1.0", index=index)
        else:
            assert [row["name"] for row in index.catalog(registry)] == ["demo", "other"]
            assert requests == [("/static/packs/index.json", None)]
            assert (
                resolve_release(registry, "demo", "1.0", index=index).artifact_digest
                == entry.artifact_digest
            )
            assert resolve_release(registry, "demo", "1.0", index=index).version == "1.0"
            assert requests == [
                ("/static/packs/index.json", None),
                ("/static/packs/demo/index.json", None),
            ]
        assert all(path.startswith("/static/packs/") for path, _ in requests)
        assert not any("other/index.json" in path for path, _ in requests)
    finally:
        server.shutdown()


def test_registry_preparation_snapshot_isolates_endpoints_and_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinkster.registries import NamedRegistry, StaticPackIndex, resolve_release

    entry = LockedPack("demo", "1.0", "blake3:" + "b" * 64, "acme", ())
    files = _static_indexes([_static_release(entry, b"wheel")])
    requests: list[tuple[str, str | None]] = []
    path = "/static/packs/index.json"
    pack_path = "/static/packs/demo/index.json"
    first = _serve_artifacts(files, requests)
    second = _serve_artifacts(files, requests)
    snapshot = tmp_path / "operation-index"
    try:
        registry = NamedRegistry("", f"http://127.0.0.1:{first.server_port}", "FIXTURE_TOKEN")
        monkeypatch.setenv("FIXTURE_TOKEN", "first-fixture-credential")
        for _ in range(2):
            assert (
                resolve_release(
                    registry, "demo", "1.0", index=StaticPackIndex(snapshot)
                ).artifact_digest
                == entry.artifact_digest
            )
        monkeypatch.setenv("FIXTURE_TOKEN", "second-fixture-credential")
        resolve_release(registry, "demo", "1.0", index=StaticPackIndex(snapshot))
        resolve_release(
            replace(registry, endpoint=f"http://127.0.0.1:{second.server_port}"),
            "demo",
            "1.0",
            index=StaticPackIndex(snapshot),
        )
        assert requests == [
            (path, "Bearer first-fixture-credential"),
            (pack_path, "Bearer first-fixture-credential"),
            (path, "Bearer second-fixture-credential"),
            (pack_path, "Bearer second-fixture-credential"),
            (path, "Bearer second-fixture-credential"),
            (pack_path, "Bearer second-fixture-credential"),
        ]
        assert len(list(snapshot.iterdir())) == 6
        assert all("fixture-credential" not in p.name + p.read_text() for p in snapshot.iterdir())
        resolve_release(registry, "demo", "1.0", index=StaticPackIndex(tmp_path / "next-operation"))
        assert len(requests) == 8
    finally:
        first.shutdown()
        second.shutdown()


@pytest.mark.parametrize(
    "problem",
    [None, "digest", "path", "name", "version", "publisher", "declaration", "below", "above"],
)
def test_registry_source_identity_comes_from_verified_archive(
    tmp_path: Path, problem: str | None
) -> None:
    import zipfile

    from dinkster_registry import artifact_digest

    from dinkster.compose import CompositionError
    from dinkster.generation_packs import stage_generation_packs
    from dinkster.registries import NamedRegistry, registry_source_lock, resolve_compatible_release

    pack = write_pack(tmp_path / "source", "demo", "raise RuntimeError('must not import')\n")
    name = "other" if problem == "name" else "demo"
    version = "2.3.2" if problem == "version" else "2.3.1"
    publisher = "" if problem == "publisher" else "audit-actor"
    declaration = (
        "" if problem == "declaration" else f'version = "{version}"\nengine = ">=0.0.2.dev0,<0.7"\n'
    )
    (pack / "dinkster-pack.toml").write_text(
        f'[pack]\nname = "{name}"\npublisher = "{publisher}"\n'
        + declaration
        + 'namespaces = ["demo.tools"]\n[pack.entry]\nnodes = "demo_nodes:NODES"\n'
    )
    archive = tmp_path / "published.zip"
    digest = build_artifact(pack, archive)
    if problem == "path":
        with zipfile.ZipFile(archive, "a") as unsafe:
            unsafe.writestr("../escape.txt", "must not be extracted")
        digest = artifact_digest(archive.read_bytes())
    release = LockedPack("demo", "2.3.1", digest, "audit-actor", ())
    record = {**_static_release(release, archive.read_bytes()), "engine": ">=0.0.2.dev0,<0.7"}
    wheel = cast("list[dict[str, object]]", record["wheels"])[0]
    files = {
        **_static_indexes([record]),
        f"/static/{wheel['url']}": archive.read_bytes(),
    }
    server = _serve_artifacts(files, [])
    try:
        registry = NamedRegistry(name="official", endpoint=f"http://127.0.0.1:{server.server_port}")
        selected = resolve_compatible_release(registry, "demo", "2.0", "0.5")
        cached = tmp_path / f"{digest[7:]}.zip"
        cached.write_bytes(http_registry_fetcher(registry.endpoint)(selected))
        if problem == "digest":
            cached.write_bytes(b"x" * cached.stat().st_size)
        engine = {"below": "0.0.1", "above": "0.7"}.get(problem or "", "0.5")
        if problem:
            reason = {
                "digest": "digest mismatch",
                "path": "escapes the destination",
                "name": "archive manifest names 'other'",
                "version": "archive manifest version is 2.3.2",
                "publisher": "archive manifest has no publisher",
                "declaration": "archive manifest has no pack version and engine range",
                "below": "declares engine >=0.0.2.dev0,<0.7; engine 0.0.1 is incompatible",
                "above": "declares engine >=0.0.2.dev0,<0.7; engine 0.7 is incompatible",
            }[problem]
            with pytest.raises(InstallError, match="demo@2.3.1") as refusal:
                registry_source_lock(selected, cached, engine_version=engine)
            assert reason in str(refusal.value)
        else:
            entry = registry_source_lock(selected, cached, engine_version=engine)
            assert entry == LockedPack(
                "demo", "2.3.1", digest, "audit-actor", ("demo-tools",), registry.source
            )
            assert entry.publisher == selected.publisher
            assert cached.read_bytes() == archive.read_bytes()
            generation = tmp_path / "generation"
            generation.mkdir()
            stage_generation_packs(generation, Lockfile.of([entry]), {"demo": cached})
            assert Lockfile.from_record_json(
                (generation / "dinkster.lock").read_text()
            ) == Lockfile.of([entry])
            for tampered, field in (
                (replace(entry, claims=("other",)), "claims"),
                (replace(entry, publisher="another-publisher"), "publisher"),
            ):
                rejected = tmp_path / field
                rejected.mkdir()
                with pytest.raises(CompositionError, match="claims differ|publisher differs"):
                    stage_generation_packs(rejected, Lockfile.of([tampered]), {"demo": cached})
                assert not (rejected / "dinkster.lock").exists()
    finally:
        server.shutdown()


@pytest.mark.parametrize("issuer", [None, "https://dependency-issuer.example.test/simple"])
@pytest.mark.parametrize("multipart", [False, True])
def test_published_dependency_origins_are_not_replaced_by_pack_registry(
    tmp_path: Path, issuer: str | None, multipart: bool
) -> None:
    from dinkster_registry import artifact_digest
    from dinkster_workers.pack_lock import LockedDistribution, LockedWheel, PackLock

    from dinkster.registries import RegistryConfig, read_registry_pack_locks

    entry = LockedPack("demo", "1.2.3", "blake3:" + "a" * 64, "publisher", ())
    dependency = LockedWheel(
        "helper-1.0-py3-none-any.whl",
        7,
        "b" * 64,
        "https://mirror.example.test/helper-1.0-py3-none-any.whl",
        issuer,
    )
    payload = (
        PackLock(
            "demo",
            "linux-cpu",
            ">=3.12",
            ("helper>=1",),
            (),
            (LockedDistribution("helper", "1.0", (dependency,)),),
        )
        .to_json()
        .encode()
    )
    identity = artifact_digest(payload)
    lock_path = "locks/" + identity.replace(":", "/") + ".json"
    release = _static_release(entry, b"pack archive")
    main_binding: dict[str, object] = {
        "baseId": "sha256:" + "f" * 64,
        "artifactDigest": entry.artifact_digest,
        "digest": identity,
        "size": len(payload),
        "url": lock_path,
    }
    release["installLocks"] = {"linux-cpu": main_binding}
    files = {**_static_indexes([release]), "/static/" + lock_path: payload}
    part_lock = replace(
        PackLock.from_json(payload),
        part="face",
        requirements=("helper==2",),
        packages=(
            LockedDistribution(
                "helper", "2.0", (replace(dependency, filename="helper-2.0-py3-none-any.whl"),)
            ),
        ),
    )
    part_payload = part_lock.to_json().encode()
    part_digest = artifact_digest(part_payload)
    part_path = "locks/" + part_digest.replace(":", "/") + ".json"
    binding: dict[str, object] = {
        **main_binding,
        "digest": part_digest,
        "size": len(part_payload),
        "url": part_path,
    }
    if multipart:
        main_binding["parts"] = {"face": binding}
        files.update(_static_indexes([release]))
        files["/static/" + part_path] = part_payload
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(files, requests)
    endpoint = f"http://127.0.0.1:{server.server_port}"
    try:
        locks = read_registry_pack_locks(
            RegistryConfig(),
            Lockfile.of([replace(entry, source="registry:" + endpoint)]),
            variant="linux-cpu",
            base_id="sha256:" + "c" * 64,
        )
        helper = next(package for package in locks[0].packages if package.name == "helper")
        assert helper.wheels == (dependency,)
        outer = next(package for package in locks[0].packages if package.name == "demo")
        assert outer.wheels[0].registry == endpoint
        assert requests == [
            ("/static/packs/index.json", None),
            ("/static/packs/demo/index.json", None),
            ("/static/" + lock_path, None),
            *([("/static/" + part_path, None)] if multipart else []),
        ]
        assert [lock.part for lock in locks] == ([None, "face"] if multipart else [None])
        if multipart:
            from dinkster.registries import prepare_registry_pack_locks

            selected = Lockfile.of([replace(entry, source="registry:" + endpoint)])
            paths = prepare_registry_pack_locks(
                RegistryConfig(),
                selected,
                tmp_path / "locks",
                variant="linux-cpu",
                base_id="sha256:" + "c" * 64,
            )
            assert [path.name for path in paths] == [
                "demo.pack-lock.json",
                "demo~face.pack-lock.json",
            ]
            assert PackLock.read(paths[1]).part == "face"
            assert PackLock.read(paths[1]).requirements == ("helper==2",)
            assert PackLock.read(paths[0]).requirements == ("helper>=1",)
            incompatible = []
            assert (
                read_registry_pack_locks(
                    RegistryConfig(),
                    selected,
                    variant="linux-cpu",
                    base_id="sha256:" + "c" * 64,
                    engine_packages={"helper": "1.0"},
                    incompatible=incompatible,
                )
                == ()
            )
            assert len(incompatible) == 1 and "part face" in incompatible[0]
            for key, value in (
                ("baseId", "sha256:" + "d" * 64),
                ("artifactDigest", "blake3:" + "e" * 64),
                ("size", len(part_payload) + 1),
                ("url", lock_path),
            ):
                original = binding[key]
                binding[key] = value
                files.update(_static_indexes([release]))
                failures = []
                assert (
                    read_registry_pack_locks(
                        RegistryConfig(),
                        selected,
                        variant="linux-cpu",
                        base_id="sha256:" + "c" * 64,
                        errors=failures,
                    )
                    == ()
                )
                assert len(failures) == 1 and "part face" in failures[0]
                binding[key] = original
            main_binding["parts"] = {"other": binding}
            files.update(_static_indexes([release]))
            failures = []
            assert (
                read_registry_pack_locks(
                    RegistryConfig(),
                    selected,
                    variant="linux-cpu",
                    base_id="sha256:" + "c" * 64,
                    errors=failures,
                )
                == ()
            )
            assert len(failures) == 1 and "part differs" in failures[0]
            with pytest.raises(InstallError, match="part differs"):
                prepare_registry_pack_locks(
                    RegistryConfig(),
                    selected,
                    tmp_path / "refused-locks",
                    variant="linux-cpu",
                    base_id="sha256:" + "c" * 64,
                )
            assert not (tmp_path / "refused-locks").exists()
            for invalid in ("../face", "main", "Face", ""):
                main_binding["parts"] = {invalid: binding}
                files.update(_static_indexes([release]))
                with pytest.raises(InstallError, match="invalid execution-part lock bindings"):
                    read_registry_pack_locks(
                        RegistryConfig(),
                        selected,
                        variant="linux-cpu",
                        base_id="sha256:" + "c" * 64,
                    )
            main_binding["parts"] = {"face": binding}
            files.update(_static_indexes([release]))
            del files["/static/" + part_path]
            with pytest.raises(InstallError, match="part face"):
                prepare_registry_pack_locks(
                    RegistryConfig(),
                    selected,
                    tmp_path / "unavailable-locks",
                    variant="linux-cpu",
                    base_id="sha256:" + "c" * 64,
                )
            assert not (tmp_path / "unavailable-locks").exists()
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "problem",
    [
        None,
        "existing",
        "duplicate",
        "third-party",
        "publisher-mismatch",
        "replacement",
        "corrupt",
        "retained-corrupt",
        "retained-missing",
        "update-retained-missing",
        "development",
        "development-corrupt",
        "not-a-pack",
    ],
)
def test_cli_adds_exact_pack_without_reresolving_installed_sources(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], problem: str | None
) -> None:
    from dinkster_registry import artifact_digest

    from dinkster.generation_packs import stage_generation_packs
    from dinkster.pack_archive import build_pack_archive

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    entries = []
    archives = {}
    for name, version in (("retained", "1.0"), ("added", "1.2")):
        source = tmp_path / name
        (source / name).mkdir(parents=True)
        (source / name / "__init__.py").write_text("raise RuntimeError('must not import')\n")
        manifest_publisher = (
            "third-party"
            if (name == "retained" and problem == "update-retained-missing")
            or (name == "added" and problem == "third-party")
            else "dinkster"
        )
        (source / "dinkster-pack.toml").write_text(
            f'[pack]\nname="{name}"\npublisher="{manifest_publisher}"\n'
            f'version="{version}"\nengine=">=0"\nnamespaces=["{name}"]\n'
            f'[pack.entry]\nnodes="{name}:NODES"\n'
        )
        (source / "pyproject.toml").write_text(f'[project]\nname="{name}"\nversion="{version}"\n')
        archive = tmp_path / f"{name}-{version}-py3-none-any.whl"
        build_pack_archive(source, archive)
        publisher = (
            "third-party"
            if (name == "added" and problem in {"third-party", "publisher-mismatch"})
            or (name == "retained" and problem == "update-retained-missing")
            else "dinkster"
        )
        entries.append(
            LockedPack(name, version, artifact_digest(archive.read_bytes()), publisher, (name,))
        )
        archives[name] = archive.read_bytes()
    old, added = entries
    if problem in {"development", "development-corrupt", "not-a-pack"}:
        old = replace(old, source="local-build:" + str(tmp_path / "retained"))
    release = {**_static_release(added, archives["added"]), "engine": ">=0"}
    wheel = cast("list[dict[str, object]]", release["wheels"])[0]
    files = {
        **_static_indexes([release]),
        f"/static/{wheel['url']}": (
            b"x" * len(archives["added"]) if problem == "corrupt" else archives["added"]
        ),
    }
    if problem in {"retained-missing", "update-retained-missing"}:
        old_release = {**_static_release(old, archives["retained"]), "engine": ">=0"}
        old_wheel = cast("list[dict[str, object]]", old_release["wheels"])[0]
        files["/static/packs/index.json"] = json.dumps(
            {
                "schemaVersion": 2,
                "items": [
                    {
                        "name": row["name"],
                        "publisher": row["publisher"],
                        "latestVersion": row["version"],
                        "library": False,
                        "url": f"packs/{row['name']}/index.json",
                    }
                    for row in (old_release, release)
                ],
            }
        ).encode()
        for row in (old_release, release):
            files[f"/static/packs/{row['name']}/index.json"] = json.dumps(
                {"schemaVersion": 2, "name": row["name"], "items": [row]}
            ).encode()
        files[f"/static/{old_wheel['url']}"] = archives["retained"]
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(files, requests)
    generation = tmp_path / "generation"
    generation.mkdir()
    updating = problem in {"update-retained-missing", "development", "development-corrupt"}
    installed_entries = [old, added] if updating else [old]
    if problem == "replacement":
        prior_source = tmp_path / "added-prior"
        shutil.copytree(tmp_path / "added", prior_source)
        for filename in ("dinkster-pack.toml", "pyproject.toml"):
            path = prior_source / filename
            path.write_text(path.read_text().replace('version="1.2"', 'version="1.1"'))
        prior_archive = tmp_path / "added-1.1-py3-none-any.whl"
        build_pack_archive(prior_source, prior_archive)
        installed_entries.append(
            replace(
                added,
                version="1.1",
                artifact_digest=artifact_digest(prior_archive.read_bytes()),
                source="registry:original",
            )
        )
        (generation / "registries.toml").write_text(
            f'[registries.original]\nendpoint="http://127.0.0.1:{server.server_port}"\n'
            '[registries.unrelated]\nendpoint="http://127.0.0.1:1"\ndefault=true\n'
        )
    stage_generation_packs(
        generation,
        Lockfile.of(installed_entries),
        {
            "retained": tmp_path / "retained-1.0-py3-none-any.whl",
            "added": tmp_path
            / (
                "added-1.1-py3-none-any.whl"
                if problem == "replacement"
                else "added-1.2-py3-none-any.whl"
            ),
        },
    )
    installed = generation / "dinkster.lock"
    original = installed.read_bytes()
    if problem in {"retained-corrupt", "development-corrupt"}:
        (generation / "pack-sources/retained.whl").write_bytes(b"corrupt retained wheel")
    elif problem in {"retained-missing", "update-retained-missing", "not-a-pack"}:
        (generation / "pack-sources/retained.whl").unlink()
    if problem == "not-a-pack":
        retained_source = generation / "pack-sources/retained"
        shutil.rmtree(retained_source)
        retained_source.mkdir()
        (retained_source / "README.txt").write_text("Not a node pack.\n")
    before = {p: p.read_bytes() for p in generation.rglob("*") if p.is_file()}
    # Only a missing retained archive permits retrieval of the pinned old release.
    output = tmp_path / "candidate.lock"
    requested = "retained@2.0" if problem == "existing" else "added@1.2"
    args = [
        "--root",
        str(generation) if problem == "replacement" else "",
        *(
            []
            if problem == "replacement"
            else ["--registry", f"http://127.0.0.1:{server.server_port}"]
        ),
        "prepare-registry-sources",
        "--installed-lock",
        str(installed),
        "--retain-sources",
        "--catalog-lock",
        str(output),
        "--artifacts",
        str(artifacts),
    ]
    if not updating:
        args.extend(["--add", requested])
    if problem == "duplicate":
        args.extend(["--add", requested])
    try:
        if problem is not None and problem not in {
            "retained-missing",
            "update-retained-missing",
            "third-party",
            "replacement",
            "development",
        }:
            with pytest.raises(SystemExit):
                run_cli(*args)
            error = capsys.readouterr().err
            expected = {
                "existing": "publishes no release retained@2.0",
                "duplicate": "distinct pack",
                "publisher-mismatch": "publisher differs from lock",
                "corrupt": "sha256",
                "retained-corrupt": "digest mismatch",
                "development-corrupt": "digest mismatch",
                "not-a-pack": (
                    f"{generation / 'pack-sources/retained'}: no dinkster-pack.toml; not a pack"
                ),
            }
            assert expected[problem] in error
            assert not output.exists()
        else:
            run_cli(*args)
            assert json.loads(capsys.readouterr().out)["packs"] == ["added", "retained"]
            result = Lockfile.from_record_json(output.read_text())
            assert result.packs == (
                replace(
                    added,
                    source=f"registry:http://127.0.0.1:{server.server_port}",
                ),
                old,
            )
            assert (
                pack_archive_path(artifacts, added.artifact_digest).read_bytes()
                == archives["added"]
            )
            assert (
                pack_archive_path(artifacts, old.artifact_digest).read_bytes()
                == archives["retained"]
            )
            if problem in {"retained-missing", "update-retained-missing"}:
                paths = [path for path, _ in requests]
                assert paths.count("/static/packs/index.json") == 1
                assert paths.count("/static/packs/added/index.json") == 1
                assert paths.count("/static/packs/retained/index.json") == 1
                assert len(paths) == 5
        assert installed.read_bytes() == original
        assert {p: p.read_bytes() for p in generation.rglob("*") if p.is_file()} == before
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    "mode",
    [
        "upgrade",
        "url",
        "bare",
        "compatible",
        "lower-only",
        "offline",
        "unknown",
        "optional",
        "in-place",
        "empty",
    ],
)
def test_cli_reresolves_installed_sources_without_mutating_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    from dinkster import __version__

    pack_name = "dinkster-nodes-foundation"
    source = write_pack(tmp_path / "source", "demo", "raise RuntimeError('must not import')\n")
    bounds = ">=0.0.2.dev0,<0.1"
    (source / "dinkster-pack.toml").write_text(
        f'[pack]\nname = "{pack_name}"\npublisher = "dinkster"\n'
        f'version = "0.0.3"\nengine = "{bounds}"\nnamespaces = ["std"]\n'
        '[pack.entry]\nnodes = "demo_nodes:NODES"\n'
    )
    archive = tmp_path / "published.zip"
    digest = build_artifact(source, archive)
    release = LockedPack(pack_name, "0.0.3", digest, "dinkster", ())
    rows = [
        {
            **_static_release(replace(release, version=version), archive.read_bytes()),
            "engine": engine,
        }
        for version, engine in (
            ("0.0.4", ">=0.2"),
            ("0.0.3", bounds),
            ("0.0.2", bounds if mode == "compatible" else ">=0.2"),
            ("0.0.1", bounds),
        )
    ]
    wheel = cast("list[dict[str, object]]", rows[1]["wheels"])[0]
    files = {
        **_static_indexes(
            [row for row in rows if mode != "lower-only" or row["version"] != "0.0.3"]
        ),
        f"/static/{wheel['url']}": archive.read_bytes(),
    }
    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts({} if mode == "offline" else files, requests)
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        root = tmp_path / "project"
        root.mkdir()
        (root / "current").write_text("7\n")
        (root / "project.json").write_text('{"unchanged": true}\n')
        registry_source = {
            "url": f"registry:{endpoint}",
            "bare": "registry",
            "unknown": "registry:missing",
        }.get(mode, "registry:official")
        old = replace(release, version="0.0.2", source=registry_source, publisher="dinkster")
        local = LockedPack("my-local", "0.0.1", "blake3:" + "a" * 64, "dinkster", (), "local:/pack")
        git = replace(local, pack="my-git", source="git:repo")
        third_party = replace(local, pack="third-party", publisher="acme", source="registry:other")
        installed = Lockfile.of([] if mode == "empty" else [old, local, git, third_party])
        retained = root / "dinkster.lock"
        retained.write_text(installed.record_json())
        before = {path.name: path.read_bytes() for path in root.iterdir()}
        config = tmp_path / "registries.toml"
        config.write_text(
            f'[registries.official]\nendpoint = "{endpoint}"\n'
            f'[registries.other]\nendpoint = "{endpoint}/other"\ndefault = true\n'
        )
        output = tmp_path / "candidate.lock"
        output.write_text("previous candidate\n")
        args = [
            "--root",
            str(root),
            "--registries",
            str(config),
            "--registry",
            "official" if mode == "bare" else "other",
            "prepare-registry-sources",
            "--installed-lock",
            str(retained),
            "--catalog-lock",
            str(retained if mode == "in-place" else output),
            "--artifacts",
            str(tmp_path / "artifacts"),
        ]
        if mode == "optional":
            args.append("--allow-missing")
        if mode in {"lower-only", "offline", "unknown", "optional", "in-place"}:
            with pytest.raises(SystemExit):
                run_cli(*args)
            error = capsys.readouterr().err
            if mode == "optional":
                assert "--allow-missing is only valid for fresh" in error
            elif mode == "in-place":
                assert "candidate source lock must differ" in error
            else:
                assert f"updating installed {pack_name}@0.0.2 for engine {__version__}" in error
                assert {
                    "lower-only": "declares engine >=0.2",
                    "offline": "HTTP 404",
                    "unknown": "not configured",
                }[mode] in error
            assert output.read_text() == "previous candidate\n"
        else:
            run_cli(*args)
            report = json.loads(capsys.readouterr().out)
            result = Lockfile.from_record_json(output.read_text())
            expected = Lockfile.of(
                []
                if mode == "empty"
                else [
                    replace(
                        release,
                        publisher="dinkster",
                        claims=("std",),
                        source=f"registry:{endpoint}",
                    ),
                    local,
                    git,
                    third_party,
                ]
            )
            assert result == expected
            assert report["packs"] == [entry.pack for entry in expected.packs]
            assert report["unavailable"] == {}
        assert {path.name: path.read_bytes() for path in root.iterdir()} == before
        assert not any(path.startswith("/other/") for path, _ in requests)
        if mode in {"empty", "unknown", "optional", "in-place"}:
            assert not requests
    finally:
        server.shutdown()


def test_routing_fetcher_dispatches_on_recorded_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One fetcher, routed by each entry's source: bare 'registry' means
    the selected/default registry, registry:<name> the configured one
    (its credential riding along), registry:<url> that endpoint;
    unrouteable sources refuse naming the fix."""
    from dinkster.registries import load_registries, routing_registry_fetcher

    installer = make_installer(tmp_path)
    demo = write_pack(tmp_path / "demo", "demo")
    entry, archive = lock_local_pack(demo, installer.artifacts_dir)
    data = archive.read_bytes()
    release = replace(entry, source="registry:corp")
    record = _static_release(release, data)
    index_path = "/static/packs/index.json"
    wheel = cast("list[dict[str, object]]", record["wheels"])[0]
    artifact_path = f"/static/{wheel['url']}"

    requests: list[tuple[str, str | None]] = []
    server = _serve_artifacts(
        {
            **_static_indexes([record]),
            artifact_path: data,
        },
        requests,
    )
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("CORP_TOKEN", "corp-secret")
        config = load_registries(
            write_registries(
                tmp_path / "registries.toml",
                f'[registries.corp]\nendpoint = "{endpoint}"\n'
                f'token-env = "CORP_TOKEN"\ndefault = true\n',
            )
        )
        fetch = routing_registry_fetcher(config, None)

        assert fetch(release) == data
        assert requests[-3:] == [
            (index_path, "Bearer corp-secret"),
            ("/static/packs/demo/index.json", "Bearer corp-secret"),
            (artifact_path, "Bearer corp-secret"),
        ]
        assert fetch(replace(release, source="registry")) == data  # default
        assert fetch(replace(release, source=f"registry:{endpoint}")) == data
        assert requests == [
            (index_path, "Bearer corp-secret"),
            ("/static/packs/demo/index.json", "Bearer corp-secret"),
            (artifact_path, "Bearer corp-secret"),
            (artifact_path, "Bearer corp-secret"),
            (artifact_path, "Bearer corp-secret"),
        ]

        with pytest.raises(InstallError, match="registry 'ghost'.*not configured.*corp"):
            fetch(replace(release, source="registry:ghost"))
    finally:
        server.shutdown()

    from dinkster.registries import RegistryConfig

    with pytest.raises(InstallError, match="names no specific registry"):
        routing_registry_fetcher(RegistryConfig(), None)(replace(release, source="registry"))


# -- shared content store ----------------------------------------------


def make_shared_installer(
    tmp_path: Path, name: str, shared: Path, *, accelerator: str = "cpu"
) -> Installer:
    return Installer(
        tmp_path / name,
        provision=fake_provision,
        freeze=fake_freeze,
        accelerator=accelerator,
        shared_store=shared,
    )


def test_shared_store_two_roots_share_one_copy(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    first = make_shared_installer(tmp_path, "root-a", shared)
    second = make_shared_installer(tmp_path, "root-b", shared)
    pack_dir = write_pack(tmp_path / "demo", "demo")
    target_a = local_lockfile(first, pack_dir)
    first.apply(target_a)
    second.apply(local_lockfile(second, pack_dir))
    label = "demo/2026-11-03-0.0.0"
    # one copy of the content, under the shared store - never under a root
    assert (shared / "store" / label / "dinkster-pack.toml").is_file()
    assert (shared / "artifacts" / label / "pack.zip").is_file()
    assert not (first.root / "store").exists()
    assert not (second.root / "store").exists()
    # per-root state stays per root
    assert first.current_number() == 1
    assert second.current_number() == 1
    assert (first.root / "generations" / "1.json").is_file()
    assert (second.root / "generations" / "1.json").is_file()
    # serving manifests come from the shared store (managed classification
    # via store_root keeps working for live activation)
    spec = first.packs_for_serving()[0]
    assert Path(spec.manifest).is_relative_to(first.store_root)
    assert first.store_root == shared / "store"


def test_shared_store_pointer_persists_and_refuses_switch(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    make_shared_installer(tmp_path, "root-a", shared)
    # later constructions - dinkster-serve passes no flag - pick up the pointer
    resumed = Installer(tmp_path / "root-a", provision=fake_provision, freeze=fake_freeze)
    assert resumed.shared_store == shared.resolve()
    # a DIFFERENT store is a migration, not a flag: refuse loudly
    with pytest.raises(InstallError, match="refusing to silently switch"):
        make_shared_installer(tmp_path, "root-a", tmp_path / "other-store")


def test_shared_gc_unions_references_across_registered_roots(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    first = make_shared_installer(tmp_path, "root-a", shared)
    second = make_shared_installer(tmp_path, "root-b", shared)
    only_b = local_lockfile(second, write_pack(tmp_path / "solo", "solo"))
    second.apply(only_b)
    # orphans: content no generation in ANY root references
    (shared / "store" / "feedface").mkdir()
    (shared / "artifacts" / "feedface.zip").write_bytes(b"zzz")
    (shared / "venvs" / "cpu" / "feedface").mkdir(parents=True)
    removed = first.gc()  # run from the root that references NOTHING
    assert set(removed) == {
        "store/feedface",
        "artifacts/feedface.zip",
        "venvs/cpu/feedface",
    }
    # root B's content survived a gc run from root A
    assert (shared / "store" / "solo/2026-11-03-0.0.0" / "dinkster-pack.toml").is_file()
    assert second.packs_for_serving()


def test_shared_gc_counts_old_generations_of_other_roots(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    first = make_shared_installer(tmp_path, "root-a", shared)
    second = make_shared_installer(tmp_path, "root-b", shared)
    pack_dir = write_pack(tmp_path / "demo", "demo")
    old = local_lockfile(second, pack_dir)
    second.apply(old)
    (pack_dir / "demo_nodes.py").write_text("NODES = [2]\n")
    second.apply(local_lockfile(second, pack_dir))
    # B's generation 1 content is rollback material - A's gc must keep it
    assert first.gc() == ()
    assert (shared / "store" / "demo/2026-11-03-0.0.0").is_dir()


def test_shared_gc_refuses_when_a_registered_root_is_missing(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    first = make_shared_installer(tmp_path, "root-a", shared)
    second = make_shared_installer(tmp_path, "root-b", shared)
    target = local_lockfile(second, write_pack(tmp_path / "demo", "demo"))
    second.apply(target)
    shutil.rmtree(second.root)  # unmounted? deleted? gc cannot tell
    with pytest.raises(InstallError, match="registered install root"):
        first.gc()
    with pytest.raises(InstallError, match="registered install root"):
        first.gc_candidates()
    # nothing was deleted
    assert (shared / "store" / "demo/2026-11-03-0.0.0").is_dir()
    # forgetting the root is explicit: delete its registry entry, then gc
    roots_dir = shared / "roots"
    entries = [entry for entry in roots_dir.iterdir() if entry.is_file()]
    for entry in entries:
        if entry.read_text().strip() == str(second.root.resolve()):
            entry.unlink()
    removed = first.gc()
    assert "store/demo/2026-11-03-0.0.0" in removed


@pytest.mark.parametrize("legacy", [False, True])
def test_pack_identity_reuses_paths_and_separates_same_label_updates(
    tmp_path: Path, legacy: bool
) -> None:
    installer = make_installer(tmp_path)
    source = write_pack(tmp_path / "demo", "demo")
    if legacy:
        entry, archive = lock_local_pack(source, tmp_path / "external")
        old_archive = installer.artifacts_dir / f"{entry.artifact_digest[7:]}.zip"
        shutil.copyfile(archive, old_archive)
        (installer.store_root / entry.artifact_digest[7:]).mkdir()
        (installer.root / "venvs" / entry.artifact_digest[7:]).mkdir()
    else:
        entry, old_archive = lock_local_pack(source, installer.artifacts_dir)
    first = Lockfile.of([entry])
    installer.apply(first)
    first_spec = installer.packs_for_serving()[0]
    first_manifest = Path(first_spec.manifest)
    assert first_spec.python is not None
    first_python = Path(first_spec.python)
    if legacy:
        assert first_manifest.parent == installer.store_root / entry.artifact_digest[7:]
        assert first_python == venv_python(
            installer.root / "venvs" / entry.artifact_digest[7:] / "demo"
        )
    before = old_archive.read_bytes(), first_manifest.read_bytes(), first_python.read_bytes()
    installer.apply(Lockfile.of([replace(entry, version="9.0.0")]))
    assert installer.packs_for_serving()[0].manifest == first_spec.manifest
    assert installer.packs_for_serving()[0].python == first_spec.python
    assert pack_archive_path(installer.artifacts_dir, entry.artifact_digest) == old_archive
    (source / "demo_nodes.py").write_text("NODES = [99]\n")
    newer, new_archive = lock_local_pack(source, installer.artifacts_dir)
    assert newer.artifact_digest != entry.artifact_digest
    expected = "2026-11-03-0.0.0" + ("" if legacy else "--2")
    assert new_archive == installer.artifacts_dir / "demo" / expected / "pack.zip"
    installer.apply(Lockfile.of([newer]))
    latest = installer.packs_for_serving()[0]
    assert Path(latest.manifest).parent == installer.store_root / "demo" / expected
    assert latest.python == str(venv_python(installer.root / "venvs" / "demo" / expected / "demo"))
    assert before == (
        old_archive.read_bytes(),
        first_manifest.read_bytes(),
        first_python.read_bytes(),
    )
    installer.rollback()
    assert installer.packs_for_serving()[0].python == first_spec.python
    assert installer.gc() == ()
