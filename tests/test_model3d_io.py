"""Native asset-backed 3D model I/O contracts."""

from __future__ import annotations

import json
import os
import shutil
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from dinkster_api.v1 import (
    ASSET_TYPE,
    CORE_STRING,
    FILE_3D_GLB_TYPE,
    FILE_3D_GLTF_TYPE,
    FILE_3D_TYPE,
    AssetWidget,
    Input,
    Node,
    NodeSchema,
    Output,
    SourceFilenameSpec,
    TypeExpr,
)
from dinkster_assets import (
    AssetError,
    AssetRef,
    AssetVault,
    LibraryStore,
    LocalAssetRef,
    MountDef,
    MountSnapshotResolver,
    MountTable,
    digest_bytes,
    load_file3d,
    register_asset_type,
    register_file3d_types,
    resolver_from_env,
)
from dinkster_assets.declared import produced_output_scratch
from dinkster_assets.value import value_asset_references
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker

from dinkster.compose import PackSpec, ServingComposer
from tests.async_scenarios import run_scenario

pytestmark = pytest.mark.usefixtures("saved_artifact_context")

FILE_SOURCE_SCHEMA = NodeSchema(
    "fixture.file3d-source",
    body=(
        Input(
            "model_file",
            TypeExpr.concrete(ASSET_TYPE),
            default="none",
            widget=AssetWidget(kind="media/model3d", allow_upload=True),
            source_filename=SourceFilenameSpec("media/model3d", "input"),
        ),
    ),
)


def test_load_file3d_binds_only_declared_adjacent_files_and_roundtrips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (root / "data").mkdir()
    primary = (
        b'{"asset":{"version":"2.0"},"buffers":[{"uri":"data/mesh.bin"}],'
        b'"images":[{"uri":"albedo.png"},{"uri":"data:image/png;base64,AA=="}]}'
    )
    (root / "scene.gltf").write_bytes(primary)
    (root / "data/mesh.bin").write_bytes(b"\x01\x03\x09")
    (root / "albedo.png").write_bytes(b"different texture bytes")
    (root / "unused.bin").write_bytes(b"not declared")
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot)
    table.add(MountDef(id="models", path=root), kind="media/model3d")
    table.scan("models")
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    source = table.bind_name("scene.gltf", "media/model3d")
    assert isinstance(source, AssetRef)
    packet = load_file3d(source)
    assert packet is not None and packet["source"] is source and packet["format"] == "gltf"
    refs = cast("dict[str, AssetRef]", packet["resources"])
    assert {name: ref.read_bytes() for name, ref in refs.items()} == {
        "data/mesh.bin": b"\x01\x03\x09",
        "albedo.png": b"different texture bytes",
    }
    registry = TypeRegistry()
    register_file3d_types(registry, MountSnapshotResolver(snapshot))
    value = registry.wrap(FILE_3D_GLTF_TYPE, packet)
    manifest = json.loads(registry.render(value, "manifest").data)
    assert set(manifest["resources"]) == {"data/mesh.bin", "albedo.png"}
    assert source.read_bytes() == primary
    payload = registry.spec(FILE_3D_GLTF_TYPE).encode(packet)
    table.remove("models")
    restored = cast("dict[str, object]", registry.spec(FILE_3D_GLTF_TYPE).decode(payload))
    with pytest.raises(AssetError):
        cast(AssetRef, restored["source"]).read_bytes()
    with pytest.raises(AssetError):
        cast("dict[str, AssetRef]", restored["resources"])["data/mesh.bin"].read_bytes()
    with pytest.raises(AssetError):
        load_file3d(source)


@pytest.mark.parametrize("format_id", ["gltf", "glb", "obj"])
@pytest.mark.parametrize("scanned", [False, True])
def test_load_file3d_engine_grants_unindexed_companions_to_worker(
    tmp_path: Path, format_id: str, scanned: bool
) -> None:
    root = tmp_path / "models"
    root.mkdir()
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot, index_root=tmp_path / "indexes")
    table.add(MountDef("models", root, kind="media/model3d"))
    if scanned:
        table.scan("models")
    (root / "nested").mkdir()
    if format_id == "obj":
        primary = b"mtllib nested/material.mtl\nv 3 5 7\n"
        dependencies = {
            "nested/material.mtl": b"newmtl surface\nmap_Kd color map.png\n",
            "nested/color map.png": b"distinct texture bytes",
        }
    else:
        document = (
            b'{"asset":{"version":"2.0"},"buffers":[{"uri":"nested/mesh.bin"}],'
            b'"images":[{"uri":"nested/color%20map.png"}]}'
        )
        if format_id == "glb":
            document += b" " * (-len(document) % 4)
            primary = struct.pack(
                "<4sIIII", b"glTF", 2, 20 + len(document), len(document), 0x4E4F534A
            )
            primary += document
        else:
            primary = document
        dependencies = {
            "nested/mesh.bin": b"different buffer bytes",
            "nested/color map.png": b"distinct texture bytes",
        }
    (root / f"scene.{format_id}").write_bytes(primary)
    for name, data in dependencies.items():
        (root / name).write_bytes(data)
    (root / "unrelated.bin").write_bytes(b"never granted")
    source = table.bind_name(f"scene.{format_id}", "media/model3d")
    assert isinstance(source, LocalAssetRef)
    packet = load_file3d(source)
    assert packet is not None
    worker = MountSnapshotResolver(snapshot)
    worker_source = LocalAssetRef.from_wire(source.to_wire(), worker)
    worker_packet = load_file3d(worker_source)
    assert worker_packet is not None
    registry = TypeRegistry()
    register_file3d_types(registry, table)
    spec = registry.spec(FILE_3D_TYPE)
    returned = cast("dict[str, object]", spec.decode(spec.encode(worker_packet)))
    assert cast(LocalAssetRef, returned["source"]).read_bytes() == primary
    resources = cast("dict[str, LocalAssetRef]", returned["resources"])
    assert {name: ref.read_bytes() for name, ref in resources.items()} == dependencies
    assert all(isinstance(ref, LocalAssetRef) for ref in resources.values())
    snapshot_data = json.loads(snapshot.read_text())
    assert {entry["relative"] for entry in snapshot_data["localBindings"].values()} == {
        f"scene.{format_id}",
        *dependencies,
    }
    table.remove("models")
    for ref in (cast(LocalAssetRef, returned["source"]), *resources.values()):
        with pytest.raises(AssetError, match="unavailable, revoked or changed"):
            ref.read_bytes()


@pytest.mark.parametrize("preview_union", [False, True])
def test_file3d_submission_rejects_missing_companions_as_client_error(
    tmp_path: Path, preview_union: bool
) -> None:
    from aiohttp.test_utils import TestClient, TestServer
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_engine import EventListener
    from dinkster_graph import graph_to_wire
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller
    from dinkster_server import create_app
    from dinkster_server.auth import Principal
    from dinkster_server.library import ServerLibrary

    root = tmp_path / "input"
    root.mkdir()
    (root / "scene.gltf").write_bytes(
        b'{"asset":{"version":"2.0"},"buffers":[{"uri":"missing.bin"}]}'
    )
    table = MountTable(tmp_path / "mounts.json")
    table.add(MountDef("models", root, kind="media/model3d"))
    schema = FILE_SOURCE_SCHEMA
    input_name = "model" if preview_union else "model_file"
    if preview_union:
        schema = NodeSchema(
            "preview-file", body=(Input("model", TypeExpr.union(CORE_STRING, FILE_3D_TYPE)),)
        )
    schemas = {schema.node_type: schema}
    library = ServerLibrary(
        AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library.sqlite"), resolver=table
    )

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, table)
        register_file3d_types(registry, table)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker({}, registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        signer = Ed25519PrivateKey.generate()
        client = TestClient(
            TestServer(
                create_app(
                    factory,
                    schemas,
                    library=library,
                    forwarded_by=signer.public_key().public_bytes_raw(),
                )
            )
        )
        await client.start_server()
        try:
            for managed, details in ((True, False), (True, True), (True, False), (False, False)):
                response = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "file3d-test",
                        "jobId": "missing-companion",
                        "graph": graph_to_wire(
                            Graph({"load": GraphNode(schema.node_type, {input_name: "scene.gltf"})})
                        ),
                        "targets": ["load"],
                    },
                    headers={
                        CALLER_HEADER: sign_caller(
                            signer,
                            Principal(
                                "runner",
                                {"local": frozenset({"jobs:submit", "assets:read"})},
                                machine_permissions=frozenset({"see-machine-details"})
                                if details
                                else frozenset(),
                            ),
                            method="POST",
                            target="/api/jobs",
                            local_to_machine=False,
                            machine_access_enabled=managed,
                        )
                    },
                )
                assert response.status == 400
                assert await response.json() == {
                    "error": "selected file is outside its grant or unavailable"
                }
        finally:
            await client.close()

    run_scenario(scenario())


def test_load_file3d_worker_requires_indexed_or_host_granted_contained_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "models"
    root.mkdir()
    (root / "scene.obj").write_bytes(b"mtllib surface.mtl\nv 1 3 7\n")
    snapshot = tmp_path / "mounts.json"
    table = MountTable(snapshot)
    table.add(MountDef(id="models", path=root), kind="media/model3d")
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    source = table.bind_name("scene.obj", "media/model3d")
    assert isinstance(source, LocalAssetRef)
    source = LocalAssetRef.from_wire(source.to_wire(), MountSnapshotResolver(snapshot))
    with pytest.raises(AssetError, match="outside its grant or unavailable"):
        load_file3d(source)
    table.scan("models")
    (root / "surface.mtl").write_bytes(b"newmtl material\nKd 0.1 0.3 0.7\n")
    with pytest.raises(AssetError, match="must be indexed"):
        load_file3d(source)
    granted = table.bind_name("surface.mtl", "media/model3d")
    assert isinstance(granted, LocalAssetRef)
    packet = load_file3d(source)
    assert packet is not None
    registry = TypeRegistry()
    register_file3d_types(registry, table)
    spec = registry.spec(FILE_3D_TYPE)
    received = cast("dict[str, object]", spec.decode(spec.encode(packet)))
    local_material = cast("dict[str, LocalAssetRef]", received["resources"])["surface.mtl"]
    assert local_material.binding == granted.binding
    assert local_material.read_bytes() == b"newmtl material\nKd 0.1 0.3 0.7\n"
    table.scan("models")
    packet = load_file3d(source)
    assert packet is not None
    material = cast("dict[str, AssetRef]", packet["resources"])["surface.mtl"]
    assert material.read_bytes() == b"newmtl material\nKd 0.1 0.3 0.7\n"
    if os.name != "nt":
        outside = tmp_path / "outside.mtl"
        outside.write_bytes(b"not granted")
        (root / "surface.mtl").unlink()
        (root / "surface.mtl").symlink_to(outside)
        with pytest.raises(AssetError, match="outside its grant"):
            load_file3d(source)


@pytest.mark.parametrize("continuation", [b"", b"\\\r\n"])
@pytest.mark.parametrize(
    "declaration",
    [
        "textures/red  wood.png",
        '"textures/red  wood.png"',
        "-s 1 2 3 -mm 0.2 0.8 textures/red  wood.png",
        '-o -1 .5 -t 2 -clamp on -bm .4 -s 1 2 3 "textures/red  wood.png"',
        "-s 1 2 \\\r\n3 textures/red  wood.png # an inline comment",
        (
            "-blendu on -blendv off -boost 1 -texres 512 -imfchan r "
            "-type sphere -cc on textures/red  wood.png"
        ),
    ],
)
def test_load_file3d_obj_material_options_preserve_filename_remainder(
    tmp_path: Path, declaration: str, continuation: bytes
) -> None:
    vault = AssetVault(tmp_path / "assets")

    def publish(data: bytes, name: str) -> AssetRef:
        with vault.writer(digest_bytes(data)) as writer:
            writer.write(data)
            writer.commit()
        return AssetRef(digest_bytes(data), name, len(data), resolver=vault)

    primary = b"mtllib " + continuation + b'"materials/surface file.mtl"\r\nv 3 5 7\r\n'
    material_bytes = (
        "newmtl surface\nmap_Kd " + declaration + "\nrefl -type sphere textures/reflection.png\n"
    ).encode()
    source = publish(primary, "scene.obj")
    material = publish(material_bytes, "surface file.mtl")
    texture = publish(b"asymmetric texture bytes", "red  wood.png")
    reflection = publish(b"different reflection bytes", "reflection.png")
    resources = {
        "materials/surface file.mtl": material,
        "materials/textures/red  wood.png": texture,
        "materials/textures/reflection.png": reflection,
    }
    packet = load_file3d(source, resources=resources)
    assert packet is not None
    assert {
        name: ref.read_bytes()
        for name, ref in cast("dict[str, AssetRef]", packet["resources"]).items()
    } == {
        "materials/surface file.mtl": material_bytes,
        "materials/textures/red  wood.png": b"asymmetric texture bytes",
        "materials/textures/reflection.png": b"different reflection bytes",
    }
    assert source.read_bytes() == primary


@pytest.mark.parametrize("format_id", ["gltf", "glb"])
def test_load_file3d_explicit_gltf_resources_decode_uri_names(
    tmp_path: Path, format_id: str
) -> None:
    vault = AssetVault(tmp_path / "assets")

    def publish(data: bytes, name: str) -> AssetRef:
        with vault.writer(digest_bytes(data)) as writer:
            writer.write(data)
            writer.commit()
        return AssetRef(digest_bytes(data), name, len(data), resolver=vault)

    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": "data/mesh%20data.bin"}],
        "images": [{"uri": "textures/albedo%20map.png"}],
    }
    primary = json.dumps(document).encode()
    if format_id == "glb":
        primary += b" " * (-len(primary) % 4)
        primary = (
            struct.pack("<4sIIII", b"glTF", 2, 20 + len(primary), len(primary), 0x4E4F534A)
            + primary
        )
    source = publish(primary, "scene." + format_id)
    mesh = publish(b"asymmetric mesh bytes", "mesh data.bin")
    texture = publish(b"different texture bytes", "albedo map.png")
    resources = {"data/mesh data.bin": mesh, "textures/albedo map.png": texture}
    packet = load_file3d(source, resources=resources)
    assert packet == {"format": format_id, "source": source, "resources": resources}
    registry = TypeRegistry()
    register_file3d_types(registry, vault)
    codec = registry.spec(FILE_3D_TYPE)
    restored = cast("dict[str, object]", codec.decode(codec.encode(packet)))
    assert cast(AssetRef, restored["source"]).read_bytes() == primary
    assert {
        name: ref.read_bytes()
        for name, ref in cast("dict[str, AssetRef]", restored["resources"]).items()
    } == {
        "data/mesh data.bin": b"asymmetric mesh bytes",
        "textures/albedo map.png": b"different texture bytes",
    }
    for missing in ({}, {"data/mesh data.bin": mesh}):
        with pytest.raises(AssetError, match="requires an explicit"):
            load_file3d(source, resources=missing)
    with pytest.raises(AssetError, match="undeclared"):
        load_file3d(source, resources={**resources, "unused.bin": mesh})


@pytest.mark.parametrize(
    "uri",
    [
        "../secret.bin",
        "/secret.bin",
        "https://host/file.bin",
        "%2e%2e/file.bin",
        "%252e%252e/file.bin",
        "data/%2e%2e/secret.bin",
        "%2fsecret.bin",
        "data%5csecret.bin",
        "data.bin?remote=1",
        "data.bin#fragment",
        "data/%00secret.bin",
        "\tdata.bin",
    ],
)
def test_load_file3d_cannot_follow_resource_paths(tmp_path: Path, uri: str) -> None:
    vault = AssetVault(tmp_path / "assets")
    data = json.dumps({"asset": {"version": "2.0"}, "buffers": [{"uri": uri}]}).encode()
    with vault.writer(digest_bytes(data)) as writer:
        writer.write(data)
        writer.commit()
    source = AssetRef(digest_bytes(data), "scene.gltf", len(data), resolver=vault)
    with pytest.raises(AssetError, match="contained relative"):
        load_file3d(source, resources={})


def test_file3d_sources_and_sidecars_keep_original_bytes_and_receiver_authority(
    tmp_path: Path,
) -> None:
    source = b'{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh/data.bin"}]}'
    resource = b"\x00\x01\xfe\xff"
    vault = AssetVault(tmp_path / "file3d")

    def publish(data: bytes, name: str) -> AssetRef:
        digest = digest_bytes(data)
        with vault.writer(digest) as writer:
            writer.write(data)
            writer.commit()
        return AssetRef(digest, name, len(data), resolver=vault)

    model = publish(source, "source.gltf")
    buffer = publish(resource, "data.bin")
    sender = TypeRegistry()
    receiver = TypeRegistry()
    assert len(register_file3d_types(sender, vault)) == 13
    register_file3d_types(receiver, vault)
    obj = {"format": "gltf", "source": model, "resources": {"mesh/data.bin": buffer}}
    value = sender.wrap(FILE_3D_GLTF_TYPE, obj)
    expected_refs = {model.digest: model, buffer.digest: buffer}
    assert value_asset_references({"model": value}, complete_registry=sender) == expected_refs
    payload = sender.spec(FILE_3D_GLTF_TYPE).encode(obj)
    assert len(payload) < 1000 and source not in payload and resource not in payload
    spec = receiver.spec(FILE_3D_GLTF_TYPE)
    assert spec.validate_encoded is not None
    spec.validate_encoded(payload, value.meta.entries)
    restored = cast("dict[str, object]", spec.decode(payload))
    assert cast(AssetRef, restored["source"]).read_bytes() == source
    assert (
        cast("dict[str, AssetRef]", restored["resources"])["mesh/data.bin"].read_bytes() == resource
    )
    restored_value = receiver.wrap(FILE_3D_GLTF_TYPE, restored)
    assert restored_value.fingerprint == value.fingerprint
    assert (
        value_asset_references({"model": restored_value}, complete_registry=receiver)
        == expected_refs
    )
    manifest = receiver.render(restored_value, "manifest")
    assert manifest.mime == "application/json"
    assert json.loads(manifest.data) == {
        "format": "gltf",
        "source": model.to_wire(),
        "resources": {"mesh/data.bin": buffer.to_wire()},
    }
    altered = {**obj, "resources": {"mesh/other.bin": buffer}}
    assert sender.wrap(FILE_3D_GLTF_TYPE, altered).fingerprint != value.fingerprint
    wrong_format = sender.spec(FILE_3D_GLB_TYPE)
    with pytest.raises(AssetError, match="does not accept"):
        sender.wrap(FILE_3D_GLB_TYPE, obj)
    with pytest.raises(AssetError, match="does not accept"):
        wrong_format.encode(obj)
    assert wrong_format.fingerprint is not None
    with pytest.raises(AssetError, match="does not accept"):
        wrong_format.fingerprint(obj)
    with pytest.raises(AssetError, match="does not accept"):
        wrong_format.decode(payload)
    with pytest.raises(AssetError, match="metadata"):
        spec.validate_encoded(payload, {**value.meta.entries, "asset_refs": []})
    with pytest.raises(AssetError, match="metadata"):
        spec.validate_encoded(
            payload, {key: item for key, item in value.meta.entries.items() if key != "asset_refs"}
        )


@pytest.mark.parametrize(
    "name",
    (
        "../mesh.bin",
        "/mesh.bin",
        "a/../b",
        "a//b",
        ".",
        "C:/b",
        "a\\b",
        "%2e%2e/b",
        "https://host/b",
    ),
)
def test_file3d_resources_cannot_grant_paths(name: str) -> None:
    registry = TypeRegistry()
    register_file3d_types(registry)
    ref = AssetRef(digest_bytes(b"source"), "source.gltf", 6)
    with pytest.raises(AssetError, match="contained relative"):
        registry.wrap(FILE_3D_TYPE, {"format": "gltf", "source": ref, "resources": {name: ref}})


@pytest.mark.parametrize("source", ("/host/model.obj", {"path": "/host/model.obj"}))
def test_file3d_source_cannot_introduce_filesystem_authority(source: object) -> None:
    registry = TypeRegistry()
    register_file3d_types(registry)
    with pytest.raises(AssetError):
        registry.wrap(FILE_3D_TYPE, {"format": "obj", "source": source})


FILE3D_SOURCE = b'{"asset":{"version":"2.0"},"buffers":[{"uri":"mesh/data.bin"}]}'
FILE3D_SIDECAR = b"\x00\x02\xfe\xff"


def register_file3d_fixture_types(registry: TypeRegistry) -> None:
    register_file3d_types(registry, resolver_from_env())


class File3DProducer(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="file3d-source.make",
            body=(
                Input("empty", TypeExpr.concrete("BOOLEAN"), default=False),
                Output("file", TypeExpr.concrete(FILE_3D_GLTF_TYPE)),
            ),
        )

    @classmethod
    def execute(cls, *, empty: bool = False) -> Mapping[str, object]:
        if empty:
            return cls.outputs(file=None)
        vault = produced_output_scratch()
        assert vault is not None
        refs = []
        for data, name in ((FILE3D_SOURCE, "scene.gltf"), (FILE3D_SIDECAR, "data.bin")):
            digest = digest_bytes(data)
            with vault.writer(digest) as writer:
                writer.write(data)
                writer.commit()
            refs.append(AssetRef(digest, name, len(data), resolver=vault))
        return cls.outputs(
            file={"format": "gltf", "source": refs[0], "resources": {"mesh/data.bin": refs[1]}}
        )


class File3DConsumer(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="file3d-consumer.read",
            body=(
                Input("file", TypeExpr.concrete(FILE_3D_GLTF_TYPE)),
                Output("file", TypeExpr.concrete(FILE_3D_GLTF_TYPE)),
            ),
        )

    @classmethod
    def execute(cls, *, file: dict[str, object] | None) -> Mapping[str, object]:
        if file is not None:
            assert cast(AssetRef, file["source"]).read_bytes() == FILE3D_SOURCE
            assert (
                cast(dict[str, AssetRef], file["resources"])["mesh/data.bin"].read_bytes()
                == FILE3D_SIDECAR
            )
        return cls.outputs(file=file)


@pytest.mark.parametrize("empty", (False, True))
def test_file3d_sources_and_sidecars_survive_workers_and_persistent_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty: bool
) -> None:
    vault = AssetVault(tmp_path / "engine-vault")
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(vault.root))
    manifests = []
    for name, node, namespace in (
        ("source", "File3DProducer", "file3d-source"),
        ("consumer", "File3DConsumer", "file3d-consumer"),
    ):
        module = f"file3d_{name}"
        (tmp_path / f"{module}.py").write_text(
            f"from test_model3d_io import {node}, register_file3d_fixture_types\n"
            f"NODES = ({node},)\n",
            encoding="ascii",
        )
        manifest = tmp_path / f"{name}.toml"
        manifest.write_text(
            f'[pack]\nname="file3d-{name}"\npublisher="dinkster"\n'
            f'namespaces=["{namespace}"]\n[pack.entry]\n'
            f'nodes="{module}:NODES"\ntypes="{module}:register_file3d_fixture_types"\n',
            encoding="ascii",
        )
        manifests.append(manifest)

    async def scenario() -> None:
        graph = Graph(
            nodes={
                "source": GraphNode("file3d-source.make", {"empty": empty}),
                "consumer": GraphNode("file3d-consumer.read", {"file": Link("source", "file")}),
            }
        )
        for replay in (False, True):
            registry = TypeRegistry()
            register_core_types(registry)
            register_file3d_types(registry, vault)
            composer = ServingComposer(
                registry=registry,
                cache_mode="layered",
                cache_dir=tmp_path / "cache",
                pack_scratch_root=tmp_path / "scratch",
                worker_env={
                    "CUDA_VISIBLE_DEVICES": "",
                    "DINKSTER_ACCELERATOR": "cpu",
                    "PYTHONPATH": os.pathsep.join((str(tmp_path), str(Path(__file__).parent))),
                },
            )
            try:
                for manifest in manifests:
                    await composer.add_pack(
                        PackSpec(
                            manifest=manifest,
                            worker_group=manifest.stem,
                            group_manifests=(manifest,),
                        )
                    )
                result = await composer.composition.make_engine(lambda _event: None).run(
                    graph, ["consumer"]
                )
                value = result.outputs["consumer"]["file"]
                assert set(result.cached if replay else result.executed) == {"source", "consumer"}
            finally:
                await composer.close()
            shutil.rmtree(tmp_path / "scratch")
            if empty:
                assert value.type_id == FILE_3D_GLTF_TYPE
                assert value.resolve() is None
                assert value.meta.entries == {
                    "asset_refs": [],
                    "producer.pack": "file3d-consumer",
                }
                continue
            restored = cast(dict[str, object], value.resolve())
            source = cast(AssetRef, restored["source"])
            sidecar = cast(dict[str, AssetRef], restored["resources"])["mesh/data.bin"]
            assert source.read_bytes() == FILE3D_SOURCE
            assert sidecar.read_bytes() == FILE3D_SIDECAR
            assert vault.has(source.digest) and vault.has(sidecar.digest)

    run_scenario(scenario())
