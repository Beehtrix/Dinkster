"""Requirements come from used nodes and semantic assets, not ambient installs."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import (
    AssetError,
    AssetRef,
    AssetVault,
    LibraryStore,
    MountDef,
    MountTable,
    PackagedSource,
    ProvenanceRecord,
    ProvenanceStore,
    RemoteSource,
    digest_bytes,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_nodes_dev import PACK_NODES
from dinkster_registry.artifact import build_artifact
from dinkster_registry.install import LockedPack, Lockfile
from dinkster_schema import schema_signature
from dinkster_server import PackInfo, ServerLibrary, create_app
from dinkster_values import TypeRegistry
from dinkster_workers import InProcessWorker, PackSandboxNeeds, VisionProvider, load_manifest

from dinkster.mounts_api import MountService, add_mount_routes
from dinkster.packs import template_assets
from dinkster.project_requirements import load_project_requirements, plan_project_requirements
from dinkster.workflow_requirements import (
    PackRequirement,
    RequirementError,
    WorkflowRequirements,
    derive_workflow_requirements,
    plan_workflow_requirements,
    project_requirements,
)
from dinkster.workflow_requirements_api import add_workflow_requirement_routes
from tests.async_scenarios import run_scenario
from tests.platform_support import symlink_or_skip
from tests.test_settings import settings


def workflow() -> dict[str, object]:
    first = AssetRef(digest_bytes(b"first"), "first.bin", 5).to_wire()
    second = AssetRef(digest_bytes(b"second"), "second.bin", 6).to_wire()
    return {
        "format": "dinkster-workflow",
        "formatVersion": 1,
        "root": "root",
        "graphs": {
            "root": {
                "nodes": {
                    "one": {"type": "a.load", "values": {"asset": first}},
                    "sub": {"type": "#nested", "values": {}},
                },
                "valueSources": {"shared": {"value": [first, {"nested": second}]}},
                "ext": {"unrelated": AssetRef(digest_bytes(b"ignored"), "ignore", 7).to_wire()},
            },
            "nested": {"nodes": {"two": {"type": "b.save", "values": {}}}},
        },
        "environment": {
            "nodes": {
                "a.load": {"pack": "tools-a", "signature": "a"},
                "b.save": {"pack": "tools-b", "signature": "b"},
                "unused": {"pack": "unused", "signature": "unused"},
            },
            "packs": {
                "tools-a": {"version": "1.2.3"},
                "tools-b": {"version": "4.5.6"},
                "unused": {"version": "9.9.9"},
            },
        },
        "view": {"digest": digest_bytes(b"view")},
    }


def test_derive_used_packs_versions_and_deduplicated_semantic_assets() -> None:
    document = workflow()
    before = json.dumps(document)
    requirements = derive_workflow_requirements(document)
    assert requirements.packs == (
        PackRequirement("tools-a", "1.2.3", ("a.load",)),
        PackRequirement("tools-b", "4.5.6", ("b.save",)),
    )
    assert {asset.digest for asset in requirements.assets} == {
        digest_bytes(b"first"),
        digest_bytes(b"second"),
    }
    assert requirements.unattributed_nodes == ()
    assert json.dumps(document) == before


def test_unstamped_workflow_does_not_guess_pack_namespace_or_versions() -> None:
    document = workflow()
    document.pop("environment")
    requirements = derive_workflow_requirements(document)
    assert requirements.packs == ()
    assert requirements.unattributed_nodes == ("a.load", "b.save")
    document["environment"] = {"nodes": {"a.load": {"pack": "not-the-namespace"}}}
    requirements = derive_workflow_requirements(document)
    assert requirements.packs == (PackRequirement("not-the-namespace", None, ("a.load",)),)
    assert requirements.unattributed_nodes == ("b.save",)


@pytest.mark.parametrize("template_id", ["dev-gallery", "node-features"])
def test_shipped_template_public_bytes_identify_requirements(
    tmp_path: Path, template_id: str
) -> None:
    manifest = load_manifest(
        Path(__file__).parents[1] / "packages/dinkster-nodes-dev/dinkster-pack.toml"
    )
    assert manifest.compatibility is not None
    version = manifest.compatibility.version
    store = LibraryStore(tmp_path / "library.sqlite")
    library = ServerLibrary(AssetVault(tmp_path / "vault"), store)

    async def scenario() -> None:
        registry = TypeRegistry()
        app = create_app(
            lambda listener: Engine(
                schemas={},
                registry=registry,
                worker=InProcessWorker({}, registry),
                cache=MemoryLRUCache(),
                on_event=listener,
            ),
            {},
            library=library,
            settings=settings(features={"templates": {"enabled": True}}),
            packs={
                manifest.name: PackInfo(
                    manifest.name,
                    version=version,
                    templates=template_assets(manifest.templates),
                )
            },
        )
        add_workflow_requirement_routes(
            app, manifests=lambda: {manifest.name: manifest}, engine_variant="linux-cpu"
        )
        async with TestClient(TestServer(app)) as client:
            response = await client.get(f"/api/packs/{manifest.name}/templates/{template_id}")
            assert response.status == 200
            data = await response.read()
            template = next(item for item in manifest.templates if item.id == template_id)
            assert data == template.path.read_bytes()
            assert template.digest == f"sha256:{hashlib.sha256(data).hexdigest()}"
            assert response.headers["ETag"] == f'"{template.digest}"'
            document = json.loads(data)
            requirements = derive_workflow_requirements(document)
            assert requirements.unattributed_nodes == ()
            assert requirements.to_wire() == {
                "packs": [{"pack": "dinkster-nodes-dev", "version": version}],
                "assets": [],
                "unattributedNodes": [],
            }
            schemas = {
                schema.node_type: schema for schema in (node.define_schema() for node in PACK_NODES)
            }
            for node_type in requirements.packs[0].node_types:
                assert document["environment"]["nodes"][node_type]["signature"] == schema_signature(
                    schemas[node_type]
                )
            response = await client.post("/api/workflows/plan", json={"workflows": [document]})
            assert response.status == 200
            assert await response.json() == {"packs": [], "assets": [], "errors": []}

    try:
        run_scenario(scenario())
    finally:
        store.close()


def test_project_union_preserves_workflows_and_explicit_additions() -> None:
    document = workflow()
    second = copy.deepcopy(document)
    before = json.dumps([document, second])
    extra = AssetRef(digest_bytes(b"user"), "user.bin", 4)
    requirements = project_requirements(
        [document, second],
        additions=WorkflowRequirements((PackRequirement("user-added", "7.0.0"),), (extra,)),
    )
    assert requirements.packs == (
        PackRequirement("tools-a", "1.2.3", ("a.load",)),
        PackRequirement("tools-b", "4.5.6", ("b.save",)),
        PackRequirement("user-added", "7.0.0"),
    )
    assert {asset.digest for asset in requirements.assets} == {
        digest_bytes(b"first"),
        digest_bytes(b"second"),
        extra.digest,
    }
    assert json.dumps([document, second]) == before
    with pytest.raises(RequirementError, match="conflicting saved versions for tools-b"):
        project_requirements(
            [document], additions=WorkflowRequirements((PackRequirement("tools-b", "0.1.0"),))
        )


def test_missing_plan_and_verified_present_control() -> None:
    requirements = derive_workflow_requirements(workflow())
    source = "https://models.example.test/first.bin"
    plan = plan_workflow_requirements(
        requirements,
        installed_packs={"unused": "9.9.9", "tools-b": "0.1.0"},
        asset_available=lambda asset: False,
        sources_for=lambda digest: (
            [RemoteSource(source), RemoteSource(source), PackagedSource("starter", "first.bin")]
            if digest == digest_bytes(b"first")
            else []
        ),
        pack_unavailable=lambda pack: None,
    )
    assert plan.to_wire() == {
        "packs": [
            {"pack": "tools-a", "version": "1.2.3"},
            {"pack": "tools-b", "version": "4.5.6"},
        ],
        "assets": [
            {
                **asset.to_wire(),
                "sources": [source] if asset.digest == digest_bytes(b"first") else [],
                **({"packagedFrom": ["starter"]} if asset.digest == digest_bytes(b"first") else {}),
            }
            for asset in requirements.assets
        ],
        "errors": [],
    }
    assert not plan.empty
    present = plan_workflow_requirements(
        requirements,
        installed_packs={"tools-a": "1.2.3", "tools-b": "4.5.6", "unused": "9.9.9"},
        asset_available=lambda asset: True,
        sources_for=lambda digest: pytest.fail("present assets must not need resolver leads"),
        pack_unavailable=lambda pack: None,
    )
    assert present.empty
    assert present.to_wire() == {"packs": [], "assets": [], "errors": []}


def test_missing_version_is_not_silently_satisfied_by_unknown_installed_version() -> None:
    requirements = WorkflowRequirements((PackRequirement("unknown-version", None),))
    plan = plan_workflow_requirements(
        requirements,
        installed_packs={"unknown-version": None},
        asset_available=lambda asset: True,
        sources_for=lambda digest: [],
        pack_unavailable=lambda pack: None,
    )
    assert not plan.empty
    assert plan.to_wire()["errors"] == ["pack unknown-version: no saved version"]


def custom_generation(root: Path, device: str) -> Path:
    from dinkster_supervisor.environment_state import Generation, content_digest

    generation = root / "generation"
    generation.mkdir()
    version_file = generation / "python/lib/python3.14/site-packages/torch/version.py"
    version_file.parent.mkdir(parents=True)
    version_file.write_text(
        "__version__ = '2.5.0'\n"
        + f"cuda: str | None = {repr('12.4') if device == 'cuda' else 'None'}\n"
        + f"hip = {repr('6.0') if device == 'rocm' else 'None'}\n"
        + f"xpu = {repr('2025.0') if device == 'xpu' else 'None'}\n"
    )
    base = {
        "format": "dinkster.base/1",
        "variant": "user-target",
        "platform": {"os": "macos" if device == "mps" else "linux", "arch": "x86_64"},
        "python": "3.14.10",
        "interpreter": {"executable": "python/bin/python3"},
        "wheels": [
            {
                "name": "torch",
                "version": "2.5.0",
                "lockedVersion": None,
                "filename": "torch-2.5.0-py3-none-any.whl",
                "size": 1,
                "sha256": "a" * 64,
                "index": "https://example.test/simple",
                "url": "https://example.test/torch.whl",
                "verification": "index",
            }
        ],
        "replaces": ["torch"],
        "workerProtocol": 1,
        "nvidia": None,
        "archive": {"format": "tar+zstd"},
    }
    base_id = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(base, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
                "ascii"
            )
        ).hexdigest()
    )
    base["id"] = base_id
    base["archive"]["parts"] = [{"filename": "base.tar.zst.001", "size": 1, "sha256": "b" * 64}]
    (generation / "base-manifest.json").write_text(json.dumps(base))
    (generation / "constraints.txt").write_text("torch==2.5.0\n")
    constraints = content_digest(generation / "constraints.txt")
    Generation(
        1,
        base_id,
        "0.0.2",
        "sha256:" + "c" * 64,
        constraints,
        "user-target",
        1,
        (
            ("base-manifest.json", content_digest(generation / "base-manifest.json")),
            ("constraints.txt", constraints),
            (version_file.relative_to(generation).as_posix(), content_digest(version_file)),
        ),
    ).write(generation / "build.json")
    (generation / "dinkster.lock").write_text(Lockfile().record_json())
    return generation


@pytest.mark.parametrize(
    ("engine_variant", "device"),
    [
        (None, None),
        ("linux-cpu", "cpu"),
        ("win-nvidia", "cuda"),
        ("linux-nvidia", "cuda"),
        ("user-target", "cpu"),
        ("user-target", "cuda"),
    ],
)
def test_public_plan_is_read_only_project_filtered_and_verified(
    tmp_path: Path, engine_variant: str | None, device: str | None
) -> None:
    generation = (
        custom_generation(tmp_path, cast("str", device))
        if engine_variant == "user-target"
        else None
    )
    store = LibraryStore(tmp_path / "library.sqlite")
    vault = AssetVault(tmp_path / "vault")
    provenance = ProvenanceStore(tmp_path / "provenance.json")
    first_digest = digest_bytes(b"first")
    second_digest = digest_bytes(b"second")
    url = "https://models.example.test/first.bin"
    provenance.add(ProvenanceRecord(first_digest, (url,)))
    mounted = tmp_path / "mounted"
    mounted.mkdir()
    first_path = mounted / "first.bin"
    first_path.write_bytes(b"first")
    (mounted / "second.bin").write_bytes(b"second")
    table = MountTable(tmp_path / "snapshot.json")
    table.add(MountDef("models", mounted))
    table.scan("models")
    mounts = MountService(table)
    mounts.projects.update("excluded", [], available=("models",), output=None)

    class ForbiddenFetchingResolver:
        def resolve(self, digest: str) -> Path | None:
            pytest.fail("read-only plans must not call a potentially fetching resolver")

    library = ServerLibrary(
        vault, store, resolver=ForbiddenFetchingResolver(), provenance=provenance
    )
    manifest = load_manifest(Path(__file__).parent / "fixtures/pack-testing/dinkster-pack.toml")
    declared = {"tools-a": manifest, "tools-b": manifest}
    snapshot = (tmp_path / "snapshot.json").read_bytes()

    async def scenario() -> None:
        registry = TypeRegistry()
        app = create_app(
            lambda listener: Engine(
                schemas={},
                registry=registry,
                worker=InProcessWorker({}, registry),
                cache=MemoryLRUCache(),
                on_event=listener,
            ),
            {},
            library=library,
            packs={
                "tools-a": PackInfo("A", version="1.2.3"),
                "tools-b": PackInfo("B", version="4.5.6"),
            },
        )
        add_mount_routes(app, mounts)
        add_workflow_requirement_routes(
            app,
            manifests=lambda: declared,
            engine_variant=engine_variant,
            generation=generation,
        )
        async with TestClient(TestServer(app)) as client:
            body = {"workflows": [workflow()], "variant": "linux-cpu", "project": "excluded"}
            response = await client.post(
                "/api/workflows/plan", json={"workflows": [workflow()], "project": "included"}
            )
            if engine_variant is None:
                assert response.status == 400
                assert "engine variant is undeclared" in (await response.json())["message"]
            else:
                assert response.status == 200
                assert await response.json() == {"packs": [], "assets": [], "errors": []}
            response = await client.post("/api/workflows/plan", json=body)
            assert response.status == 200
            assert response.headers["Cache-Control"] == "no-store"
            excluded = await response.json()
            assert excluded["packs"] == []
            assert excluded["errors"] == []
            assert {asset["digest"] for asset in excluded["assets"]} == {
                first_digest,
                second_digest,
            }
            assert next(asset for asset in excluded["assets"] if asset["digest"] == first_digest)[
                "sources"
            ] == [url]
            response = await client.post(
                "/api/workflows/plan", json={**body, "project": "included"}
            )
            assert await response.json() == {"packs": [], "assets": [], "errors": []}
            first_path.write_bytes(b"wrong")
            response = await client.post(
                "/api/workflows/plan", json={**body, "project": "included"}
            )
            corrupt = await response.json()
            assert [asset["digest"] for asset in corrupt["assets"]] == [first_digest]
            assert not vault.digests()
            outside = tmp_path / "outside.bin"
            outside.write_bytes(b"first")
            first_path.unlink()
            symlink_or_skip(first_path, outside)
            response = await client.post(
                "/api/workflows/plan", json={**body, "project": "included"}
            )
            assert [asset["digest"] for asset in (await response.json())["assets"]] == [
                first_digest
            ]
            with vault.writer(first_digest) as writer:
                writer.write(b"first")
                vault_path = writer.commit()
            response = await client.post(
                "/api/workflows/plan", json={**body, "project": "included"}
            )
            assert await response.json() == {"packs": [], "assets": [], "errors": []}
            vault_path.write_bytes(b"wrong")
            response = await client.post(
                "/api/workflows/plan", json={**body, "project": "included"}
            )
            assert [asset["digest"] for asset in (await response.json())["assets"]] == [
                first_digest
            ]
            response = await client.post(
                "/api/workflows/plan", json={**body, "acquireAssets": [first_digest]}
            )
            assert response.status == 400
            response = await client.post(
                "/api/workflows/plan", json=body, headers={"X-Dinkster-Actor-Kind": "agent"}
            )
            assert response.status == 403
            assert (await response.json())["error"] == "local-operator-required"
            with vault.writer(first_digest) as writer:
                writer.write(b"first")
                writer.commit()
            declared["tools-a"] = replace(manifest, sandbox=PackSandboxNeeds(gpu=True))
            response = await client.post("/api/workflows/plan", json={"workflows": [workflow()]})
            if engine_variant is not None:
                assert (await response.json())["errors"] == []
            response = await client.post(
                "/api/workflows/plan", json={**body, "project": "included"}
            )
            assert await response.json() == {"packs": [], "assets": [], "errors": []}
            declared["tools-a"] = replace(
                declared["tools-a"],
                vision_providers=(
                    VisionProvider("cuda-only", "a.load", ("cuda",), ("float32",), "none", ()),
                ),
            )
            response = await client.post(
                "/api/workflows/plan", json={**body, "project": "included"}
            )
            assert await response.json() == {
                "packs": [],
                "assets": [],
                "errors": ["pack tools-a: node a.load declares devices cuda; cpu is not supported"],
            }
            response = await client.post(
                "/api/workflows/plan", json={**body, "variant": "win-nvidia"}
            )
            assert (await response.json())["errors"] == []
            declared["tools-a"] = manifest
            if generation is not None:
                response = await client.post(
                    "/api/workflows/plan",
                    json={**body, "variant": "another-custom"},
                )
                assert response.status == 400
                metadata = generation / "python/lib/python3.14/site-packages/torch/version.py"
                original_metadata = metadata.read_bytes()
                metadata.write_text("cuda = '99.0'\n")
                response = await client.post(
                    "/api/workflows/plan", json={"workflows": [workflow()]}
                )
                assert response.status == 400
                assert "differs from its inventory" in (await response.json())["message"]
                metadata.write_bytes(original_metadata)
                base_path = generation / "base-manifest.json"
                base = json.loads(base_path.read_bytes())
                base["python"] = "3.12.0"
                base_path.write_text(json.dumps(base))
                response = await client.post(
                    "/api/workflows/plan", json={"workflows": [workflow()]}
                )
                assert response.status == 400
                assert (
                    "base manifest differs from its inventory" in (await response.json())["message"]
                )

    try:
        run_scenario(scenario())
        assert (tmp_path / "snapshot.json").read_bytes() == snapshot
        assert provenance.sources(first_digest) == (url,)
    finally:
        store.close()


def test_project_registered_records_are_scoped_verified_and_read_only(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    scratch = tmp_path_factory.mktemp("workflow-plan-scratch")
    library = tmp_path / "dinkster-library"
    vault = AssetVault(library / "vault")
    store = LibraryStore(library / "library.sqlite")
    data = json.dumps(workflow()).encode()
    digest = digest_bytes(data)
    with vault.writer(digest) as writer:
        writer.write(data)
        blob = writer.commit()
    try:
        record = store.create(
            "local", "Saved workflow", digest, "application/x-dinkster-workflow+json"
        )
        other = store.create("local", "Not a workflow", digest, "application/json")
    finally:
        store.close()
    project = {
        "format": "dinkster.project/1",
        "workflows": [{"scope": "local", "id": record.id}],
        "additions": {"packs": [{"pack": "user-added", "version": "7.0.0"}]},
    }
    path = tmp_path / "environment.json"
    path.write_text(json.dumps(project))
    database = (library / "library.sqlite").read_bytes()
    before = path.read_bytes()
    requirements, inputs = load_project_requirements(tmp_path)
    assert requirements.packs == (
        PackRequirement("tools-a", "1.2.3", ("a.load",)),
        PackRequirement("tools-b", "4.5.6", ("b.save",)),
        PackRequirement("user-added", "7.0.0"),
    )
    assert {asset.digest for asset in requirements.assets} == {
        digest_bytes(b"first"),
        digest_bytes(b"second"),
    }
    assert inputs == (
        {"scope": "local", "id": record.id, "revision": record.revision, "digest": digest},
    )
    assert (library / "library.sqlite").read_bytes() == database
    assert path.read_bytes() == before
    assert blob.read_bytes() == data

    source = tmp_path / "source"
    source.mkdir()
    staging = tmp_path / "staged-release"
    staging.mkdir()
    artifacts = staging / "artifacts"
    artifacts.mkdir()
    catalog = staging / "official-packs.lock"

    def stage_artifacts(*, gpu: bool = False) -> list[LockedPack]:
        packs: list[LockedPack] = []
        for pack, version in (("tools-a", "1.2.3"), ("tools-b", "4.5.6"), ("user-added", "7.0.0")):
            manifest = tmp_path / "fixture-packs" / pack / "dinkster-pack.toml"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            name = "user_added" if pack == "user-added" else pack
            manifest.write_text(
                f'[pack]\nname = "{name}"\n[pack.entry]\nnodes = "never_import:NODES"\n'
                + ("\n[pack.sandbox]\ngpu = true\n" if gpu and pack == "tools-a" else "")
                + (
                    '\n[[pack.assets]]\nid = "first"\nname = "First asset"\n'
                    f'digest = "{digest_bytes(b"first")}"\n'
                    'urls = ["https://models.example.test/first.bin"]\n'
                    if pack == "tools-a"
                    else ""
                )
            )
            archive = artifacts / "building.zip"
            digest = build_artifact(manifest.parent, archive)
            archive.replace(artifacts / f"{digest.split(':')[1]}.zip")
            packs.append(LockedPack(pack, version, digest, "author", ()))
        catalog.write_text(Lockfile.of(packs).record_json())
        return packs

    target_packs = stage_artifacts()
    inventory = source / "dinkster.lock"
    inventory.write_text(
        Lockfile.of(
            [
                replace(pack, version="0.1.0") if pack.pack == "tools-b" else pack
                for pack in target_packs
            ]
        ).record_json()
    )

    def run_plan(
        variant: str, *extra: str, source_generation: Path = source
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "dinkster.workflow_requirements",
                "project-plan",
                "--project-root",
                str(tmp_path),
                "--source-generation",
                str(source_generation),
                "--catalog-lock",
                str(catalog),
                "--artifacts",
                str(artifacts),
                "--variant",
                variant,
                "--json",
                *extra,
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
            env={**os.environ, "TMPDIR": str(scratch)},
        )

    catalog_bytes = catalog.read_bytes()
    cached_bytes = {path.name: path.read_bytes() for path in artifacts.iterdir()}
    cpu = run_plan("linux-cpu")
    nvidia = run_plan("win-nvidia")
    assert cpu.returncode == nvidia.returncode == 0, (cpu.stderr, nvidia.stderr)
    assert cpu.stdout == nvidia.stdout
    linux_nvidia = run_plan("linux-nvidia")
    assert linux_nvidia.returncode == 0, linux_nvidia.stderr
    assert linux_nvidia.stdout == cpu.stdout
    result = json.loads(cpu.stdout)
    assert result["requirements"] == requirements.to_wire()
    assert result["inputs"] == list(inputs)
    assert result["plan"]["packs"] == [{"pack": "tools-b", "version": "4.5.6"}]
    assert {row["digest"] for row in result["plan"]["assets"]} == {
        digest_bytes(b"first"),
        digest_bytes(b"second"),
    }
    assert next(row for row in result["plan"]["assets"] if row["digest"] == digest_bytes(b"first"))[
        "sources"
    ] == ["https://models.example.test/first.bin"]
    assert catalog.read_bytes() == catalog_bytes
    assert {path.name: path.read_bytes() for path in artifacts.iterdir()} == cached_bytes

    for content in (b"first", b"second"):
        with vault.writer(digest_bytes(content)) as writer:
            writer.write(content)
            writer.commit()
    inventory.write_text(Lockfile.of(target_packs).record_json())
    present = run_plan("win-nvidia")
    assert present.returncode == 0, present.stderr
    assert json.loads(present.stdout)["plan"] == {"packs": [], "assets": [], "errors": []}
    archive = artifacts / f"{target_packs[0].artifact_digest.split(':')[1]}.zip"
    original = archive.read_bytes()
    archive.unlink()
    missing_archive = run_plan("win-nvidia")
    assert missing_archive.returncode == 1 and archive.name in missing_archive.stderr
    archive.write_bytes(original + b"changed")
    corrupted = run_plan("win-nvidia")
    assert corrupted.returncode == 1 and "digest mismatch" in corrupted.stderr
    assert corrupted.stdout == ""
    archive.write_bytes(original)
    manifest = tmp_path / "fixture-packs/tools-a/dinkster-pack.toml"
    manifest.write_text(manifest.read_text().replace('name = "tools-a"', 'name = "impostor"'))
    wrong_archive = artifacts / "building.zip"
    wrong_digest = build_artifact(manifest.parent, wrong_archive)
    wrong_archive.replace(artifacts / f"{wrong_digest.split(':')[1]}.zip")
    catalog.write_text(
        Lockfile.of(
            [
                replace(pack, artifact_digest=wrong_digest) if pack.pack == "tools-a" else pack
                for pack in target_packs
            ]
        ).record_json()
    )
    wrong_identity = run_plan("win-nvidia")
    assert (
        wrong_identity.returncode == 1
        and "identity does not match pack tools-a" in wrong_identity.stderr
    )
    assert wrong_identity.stdout == ""
    target_packs = stage_artifacts(gpu=True)
    permitted = run_plan("linux-cpu")
    assert permitted.returncode == 0, permitted.stderr
    assert json.loads(permitted.stdout)["plan"]["errors"] == []
    assert run_plan("win-nvidia").returncode == 0
    for device in ("cpu", "cuda"):
        custom_root = tmp_path / device
        custom_root.mkdir()
        selected = custom_generation(custom_root, device)
        (selected / "dinkster.lock").write_text(Lockfile.of(target_packs).record_json())
        custom = run_plan("user-target", source_generation=selected)
        assert custom.returncode == 0, custom.stderr
        assert json.loads(custom.stdout)["plan"]["errors"] == []
        selected_target = run_plan("user-target", "--generation", str(selected))
        assert selected_target.returncode == custom.returncode, selected_target.stderr
        assert selected_target.stdout, selected_target.stderr
        assert json.loads(selected_target.stdout) == json.loads(custom.stdout)
    for device in ("cpu", "cuda"):
        selected = tmp_path / device / "generation"
        previous = tmp_path / ("cuda" if device == "cpu" else "cpu") / "generation"
        switched = run_plan(
            "user-target", "--generation", str(selected), source_generation=previous
        )
        assert switched.returncode == 0, switched.stderr
        assert json.loads(switched.stdout)["plan"]["errors"] == []
    absent_target = tmp_path / "not-created"
    absent = run_plan("win-nvidia", "--generation", str(absent_target))
    assert absent.returncode == 0 and absent.stdout == run_plan("win-nvidia").stdout
    assert not absent_target.exists()
    catalog.write_text(
        Lockfile.of(
            [
                replace(pack, version="9.9.9") if pack.pack == "tools-b" else pack
                for pack in target_packs
            ]
        ).record_json()
    )
    wrong_version = run_plan("win-nvidia")
    assert wrong_version.returncode == 1
    assert json.loads(wrong_version.stdout)["plan"]["errors"] == [
        "pack tools-b: saved version is unavailable in the selected target release"
    ]
    inventory.unlink()
    assert run_plan("win-nvidia").returncode == 1
    assert list(scratch.iterdir()) == []
    assert (library / "library.sqlite").read_bytes() == database
    assert path.read_bytes() == before
    assert blob.read_bytes() == data

    project["workflows"] = [{"scope": "other", "id": record.id}]
    path.write_text(json.dumps(project))
    with pytest.raises(RequirementError, match="workflow record other/.* is unavailable"):
        load_project_requirements(tmp_path)
    project["workflows"] = [{"scope": "local", "id": other.id}]
    path.write_text(json.dumps(project))
    with pytest.raises(RequirementError, match="is not a workflow"):
        load_project_requirements(tmp_path)
    path.write_bytes(before)
    blob.write_bytes(b"x" * len(data))
    with pytest.raises(AssetError):
        load_project_requirements(tmp_path)


def test_confirmed_project_apply_revalidates_and_materializes_only_approved_assets(
    tmp_path: Path,
) -> None:
    from dinkster_supervisor.environment_generations import project_operation
    from dinkster_supervisor.environment_state import EnvironmentError
    from test_environment_generations import _workspace_tree

    from dinkster.generation_packs import stage_generation_packs

    root, source, target = tmp_path / "project", tmp_path / "source", tmp_path / "target"
    root.mkdir()
    source.mkdir()
    target.mkdir()
    (source / "dinkster.lock").write_text(Lockfile().record_json())
    pack = tmp_path / "pack"
    pack.mkdir()
    payload = b"approved packaged asset"
    (pack / "model.bin").write_bytes(payload)
    identity = digest_bytes(payload)
    (pack / "dinkster-pack.toml").write_text(
        '[pack]\nname = "example"\n[pack.entry]\nnodes = "poison:NODES"\n'
        '\n[[pack.assets]]\nid = "model"\nname = "Model"\n'
        f'digest = "{identity}"\nfile = "model.bin"\n'
    )
    (pack / "poison.py").write_text('raise RuntimeError("planning must not import node code")\n')
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    archive = artifacts / "building.zip"
    artifact_digest = build_artifact(pack, archive)
    archive = archive.rename(artifacts / f"{artifact_digest.split(':')[1]}.zip")
    lock = Lockfile.of([LockedPack("example", "1.0.0", artifact_digest, "author", ("example",))])
    catalog = tmp_path / "official-packs.lock"
    catalog.write_text(lock.record_json())
    stage_generation_packs(target, lock, {"example": archive})
    (target / "build.json").write_text(
        json.dumps(
            {
                "format": "dinkster.generation/1",
                "variant": "linux-cpu",
                "inProcessPacks": ["example"],
            }
        )
    )
    for directory in (source, target):
        packages = _workspace_tree(directory / "python")
        assert packages.is_relative_to(directory / "python")
    project = root / "environment.json"
    settings = {
        "format": "dinkster.project/1",
        "additions": {
            "packs": [{"pack": "example", "version": "1.0.0"}],
            "assets": [AssetRef(identity, "model.bin", len(payload)).to_wire()],
        },
    }
    project.write_text(json.dumps(settings))
    arguments = {
        "generation": source,
        "variant": "linux-cpu",
        "catalog_lock": catalog,
        "artifacts": artifacts,
    }
    approved = project_operation(root, **arguments)
    actions = cast(dict, approved["plan"])
    assert actions["packs"] == [{"pack": "example", "version": "1.0.0"}]
    assert actions["assets"][0]["packagedFrom"] == ["example"]
    assert not (root / "dinkster-library").exists()
    original_settings = project.read_bytes()
    settings["additions"]["packs"][0]["version"] = "2.0.0"
    project.write_text(json.dumps(settings))
    with pytest.raises(EnvironmentError, match="plan changed"):
        project_operation(root, **arguments, approved=approved, target_generation=target)
    assert not (root / "dinkster-library").exists()
    project.write_bytes(original_settings)
    failed = target / "pack-sources/example/model.bin"
    verified = failed.read_bytes()
    failed.write_bytes(b"corrupt packaged content")
    with pytest.raises(EnvironmentError, match="digest differs from lock"):
        project_operation(root, **arguments, approved=approved, target_generation=target)
    assert not (root / "dinkster-library").exists()
    failed.write_bytes(verified)
    target_lock = target / "dinkster.lock"
    target_lock.write_text(
        Lockfile.of([replace(lock.packs[0], publisher="different")]).record_json()
    )
    with pytest.raises(EnvironmentError, match="differs from selected catalog"):
        project_operation(root, **arguments, approved=approved, target_generation=target)
    assert not (root / "dinkster-library").exists()
    target_lock.write_text(lock.record_json())
    applied = project_operation(root, **arguments, approved=approved, target_generation=target)
    assert applied["plan"] == {"packs": [], "assets": [], "errors": []}
    assert applied["requirements"] == approved["requirements"]
    vault = AssetVault(root / "dinkster-library/vault")
    assert AssetRef(identity, "model.bin", len(payload), resolver=vault).read_bytes() == payload
    assert project.read_bytes() == original_settings
    assert (source / "dinkster.lock").read_text() == Lockfile().record_json()


def test_project_plan_preserves_migrated_provenance(tmp_path: Path) -> None:
    from dinkster_library import LibraryClient

    library = tmp_path / "dinkster-library"
    payload = b"missing model bytes"
    identity = digest_bytes(payload)
    source = "https://example.invalid/original-model.bin"
    ProvenanceStore(library / "provenance.json").add(ProvenanceRecord(identity, sources=(source,)))
    (tmp_path / "environment.json").write_text(
        json.dumps(
            {
                "format": "dinkster.project/1",
                "additions": {"assets": [AssetRef(identity, "model.bin", len(payload)).to_wire()]},
            }
        )
    )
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
            str(tmp_path / "engine"),
            "--environment",
            "example",
        ],
        env=dict(os.environ, DINKSTER_HOME=str(tmp_path / "account")),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert not (library / "provenance.json").exists()
    with LibraryClient(library) as helper:
        assert ProvenanceStore(helper).sources(identity) == (source,)
    plan = cast(dict, plan_project_requirements(tmp_path, variant="linux-cpu")["plan"])
    assert plan["errors"] == []
    assert [(asset["digest"], asset["sources"]) for asset in plan["assets"]] == [
        (identity, [source])
    ]


def test_project_apply_does_not_publish_after_registered_workflow_changes(tmp_path: Path) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from dinkster_assets.vault import AssetPublicationError
    from dinkster_library import LibraryClient

    from dinkster.project_requirements import apply_project_requirements

    requested, release = threading.Event(), threading.Event()
    payload = b"download approved before a concurrent workflow edit"
    identity = digest_bytes(payload)
    vault = AssetVault(tmp_path / "dinkster-library/vault")
    document = {
        "format": "dinkster-workflow",
        "formatVersion": 1,
        "graphs": {
            "main": {
                "nodes": {},
                "valueSources": {
                    "asset": {"value": AssetRef(identity, "model.bin", len(payload)).to_wire()}
                },
            }
        },
    }
    data = json.dumps(document).encode()
    workflow_digest = digest_bytes(data)
    with vault.writer(workflow_digest) as writer:
        writer.write(data)
        writer.commit()
    helper = LibraryClient(tmp_path / "dinkster-library")
    library = LibraryStore(helper)
    record = library.create(
        "local", "Workflow", workflow_digest, "application/x-dinkster-workflow+json"
    )
    (tmp_path / "environment.json").write_text(
        json.dumps(
            {"format": "dinkster.project/1", "workflows": [{"scope": "local", "id": record.id}]}
        )
    )
    target = tmp_path / "generation"
    target.mkdir()
    (target / "dinkster.lock").write_text(Lockfile().record_json())
    (target / "build.json").write_text(
        json.dumps({"format": "dinkster.generation/1", "variant": "linux-cpu"})
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested.set()
            if not release.wait(30):
                self.send_error(500)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        ProvenanceStore(helper).add(
            ProvenanceRecord(identity, sources=(f"http://127.0.0.1:{server.server_port}/asset",))
        )
        approved = plan_project_requirements(tmp_path, variant="linux-cpu")
        with ThreadPoolExecutor() as executor:
            future = executor.submit(
                apply_project_requirements,
                tmp_path,
                approved=approved,
                generation=target,
                variant="linux-cpu",
            )
            try:
                assert requested.wait(30), "confirmed asset download did not begin"
                updated = library.update("local", record.id, record.revision, name="Renamed")
            finally:
                release.set()
            with pytest.raises(AssetPublicationError):
                future.result(timeout=30)
        assert library.get("local", record.id) == updated
        with pytest.raises(AssetError):
            AssetRef(identity, "model.bin", len(payload), resolver=vault).read_bytes()
        assert (
            AssetRef(workflow_digest, "workflow.json", len(data), resolver=vault).read_bytes()
            == data
        )
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=30)
        library.close()
        helper.close()


def test_acquired_target_device_is_plan_only_and_sealed_inventory_remains_authoritative(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from functools import partial

    from dinkster.project_requirements import plan_project_requirements
    from dinkster.workflow_requirements import main

    root, scratch, artifacts = tmp_path / "project", tmp_path / "scratch", tmp_path / "artifacts"
    root.mkdir()
    scratch.mkdir()
    artifacts.mkdir()
    (root / "environment.json").write_text(
        json.dumps(
            {
                "format": "dinkster.project/1",
                "additions": {"packs": [{"pack": "example", "version": "1.0.0"}]},
            }
        )
    )
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "dinkster-pack.toml").write_text(
        '[pack]\nname="example"\n[pack.entry]\nnodes="poison:NODES"\n[pack.sandbox]\ngpu=true\n'
    )
    (pack / "poison.py").write_text('raise RuntimeError("must not execute")\n')
    archive = artifacts / "building.zip"
    digest = build_artifact(pack, archive)
    archive.rename(artifacts / f"{digest[7:]}.zip")
    catalog = tmp_path / "selected.lock"
    catalog.write_text(
        Lockfile.of([LockedPack("example", "1.0.0", digest, "author", ("example",))]).record_json()
    )
    plan = partial(
        plan_project_requirements,
        root,
        variant="user-target",
        catalog_lock=catalog,
        artifacts=artifacts,
    )
    cpu = cast("dict[str, object]", plan(target_generation=scratch, target_device="cpu")["plan"])
    cuda = cast("dict[str, object]", plan(target_generation=scratch, target_device="cuda")["plan"])
    assert cpu["errors"] == []
    assert cuda["errors"] == []
    assert cuda["packs"] == [{"pack": "example", "version": "1.0.0"}]
    with pytest.raises(RequirementError, match="unsupported acquired target device"):
        plan(target_generation=scratch, target_device="invented")
    with pytest.raises(RequirementError, match="requires target, catalog and artifacts"):
        plan_project_requirements(root, variant="user-target", target_device="cuda")
    with pytest.raises(FileNotFoundError):
        plan(target_generation=scratch)
    sealed = custom_generation(tmp_path, "cpu")
    observed = cast("dict[str, object]", plan(target_generation=sealed)["plan"])
    assert observed["errors"] == cpu["errors"]
    assert (
        main(
            [
                "project-apply",
                "--project-root",
                str(root),
                "--generation",
                str(sealed),
                "--variant",
                "user-target",
                "--target-device",
                "cuda",
                "--yes",
                "--json",
            ]
        )
        == 1
    )
    assert "cannot override the sealed target device" in capsys.readouterr().err
    assert not (root / "dinkster-library").exists()


def test_empty_project_requirements_do_not_create_library(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from dinkster.workflow_requirements import main

    path = tmp_path / "environment.json"
    path.write_text('{"format":"dinkster.project/1"}')
    requirements, inputs = load_project_requirements(tmp_path)
    assert requirements == WorkflowRequirements()
    assert inputs == ()
    args = ["project-plan", "--project-root", str(tmp_path), "--variant", "linux-cpu", "--json"]
    assert main(args) == 0
    output = capsys.readouterr()
    assert output.err == ""
    assert json.loads(output.out) == {
        "requirements": {"packs": [], "assets": [], "unattributedNodes": []},
        "plan": {"packs": [], "assets": [], "errors": []},
        "inputs": [],
    }
    path.write_text(
        json.dumps(
            {
                "format": "dinkster.project/1",
                "additions": {"packs": [{"pack": "added", "version": "1.0.0"}]},
            }
        )
    )
    assert main(args) == 1
    output = capsys.readouterr()
    assert output.out == "" and "trusted target pack catalog is unavailable" in output.err
    assert sorted(child.name for child in tmp_path.iterdir()) == ["environment.json"]
