"""Template/asset distribution foundations (DESIGN 3.12 + roadmap).

Needs declare what a template or workflow requires - display name always,
digest as the sole authority when present, kind from an open namespaced
vocabulary, source leads (packaged or remote). Acquisition materializes a
need verified or not at all; consent lives above it and is digest-exact.
Job submission preflights every referenced asset identity: missing ones
answer 409 with a machine-readable acquisition plan, and nothing ever
downloads without the caller consenting to that exact digest.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import struct
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import (
    KIND_MODEL_CHECKPOINT,
    AssetNeed,
    AssetRef,
    AssetResolver,
    AssetVault,
    ChainResolver,
    DeclaredAsset,
    FetchingResolver,
    LibraryStore,
    MountDef,
    MountTable,
    PackagedSource,
    PackAssetCatalog,
    ProvenanceRecord,
    ProvenanceStore,
    RemoteSource,
    acquire_need,
    digest_bytes,
    probe_file,
    register_asset_type,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import CompiledGraph, Engine, EventListener, ExecutionRuntime
from dinkster_graph import Graph, GraphNode, RegionNode, graph_to_wire
from dinkster_protocol import (
    GRAPH_COMPILERS_SURFACE,
    GraphCompilerRegistrySnapshot,
    KeyedContribution,
)
from dinkster_schema import (
    AssetWidget,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    build_node_types,
    build_schemas,
)
from dinkster_server import STATE_KEY, ServerLibrary, create_app
from dinkster_server.auth import Authenticator, Principal, StaticBearerAuthenticator
from dinkster_values import CORE_INT, TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker

from dinkster.mounts_api import MountService, add_mount_routes
from tests.async_scenarios import run_scenario
from tests.platform_support import symlink_or_skip

MODEL_BYTES = b"tiny model bytes for acquisition tests" * 32
MODEL_DIGEST = digest_bytes(MODEL_BYTES)
OTHER_BYTES = b"a second, different asset"
OTHER_DIGEST = digest_bytes(OTHER_BYTES)


# --- kinds: open namespaced vocabulary ----------------------------------------


# --- needs: declaration model --------------------------------------------------


# --- acquisition: verified or nothing ------------------------------------------


def test_acquire_already_held_is_free(tmp_path: Path) -> None:
    vault = AssetVault(tmp_path / "vault")
    with vault.writer(MODEL_DIGEST) as writer:
        writer.write(MODEL_BYTES)
        writer.commit()
    result = acquire_need(AssetNeed(name="m", digest=MODEL_DIGEST), vault)
    assert result.status == "held" and result.ok
    assert result.path is not None and result.path.read_bytes() == MODEL_BYTES


def test_acquire_packaged_source_verified(tmp_path: Path) -> None:
    pack_root = tmp_path / "packs" / "starter"
    (pack_root / "assets").mkdir(parents=True)
    (pack_root / "assets" / "model.bin").write_bytes(MODEL_BYTES)
    vault = AssetVault(tmp_path / "vault")
    need = AssetNeed(
        name="starter model",
        digest=MODEL_DIGEST,
        sources=(PackagedSource(pack="starter", path="assets/model.bin"),),
    )
    result = acquire_need(need, vault, pack_roots={"starter": pack_root})
    assert result.status == "acquired" and result.ok
    assert vault.resolve(MODEL_DIGEST) is not None


def test_acquire_uses_packaged_before_http(tmp_path: Path) -> None:
    pack_root = tmp_path / "packs" / "starter"
    pack_root.mkdir(parents=True)
    (pack_root / "model.bin").write_bytes(MODEL_BYTES)

    async def scenario() -> None:
        hits: list[str] = []
        server = TestServer(make_asset_host({"model": OTHER_BYTES}, hits))
        await server.start_server()
        try:
            result = await asyncio.to_thread(
                acquire_need,
                AssetNeed(
                    name="model",
                    digest=MODEL_DIGEST,
                    sources=(
                        PackagedSource("starter", "model.bin"),
                        RemoteSource(str(server.make_url("/files/model"))),
                    ),
                ),
                AssetVault(tmp_path / "vault"),
                pack_roots={"starter": pack_root},
            )
            assert result.status == "acquired"
            assert result.path is not None and result.path.read_bytes() == MODEL_BYTES
            assert hits == []
        finally:
            await server.close()

    run_scenario(scenario())


def test_acquire_packaged_wrong_bytes_lands_nothing(tmp_path: Path) -> None:
    """A pack shipping the wrong file for a declared digest is a failed
    lead, never a poisoned vault - the digest is the only authority."""
    pack_root = tmp_path / "packs" / "starter"
    (pack_root / "assets").mkdir(parents=True)
    (pack_root / "assets" / "model.bin").write_bytes(b"not those bytes")
    vault = AssetVault(tmp_path / "vault")
    need = AssetNeed(
        name="m",
        digest=MODEL_DIGEST,
        sources=(PackagedSource(pack="starter", path="assets/model.bin"),),
    )
    result = acquire_need(need, vault, pack_roots={"starter": pack_root})
    assert result.status == "failed"
    assert "did not verify" in result.detail
    assert vault.resolve(MODEL_DIGEST) is None
    assert not [p for p in vault.root.rglob("*") if p.is_file()]


def test_acquire_packaged_cannot_escape_pack_root(tmp_path: Path) -> None:
    secret = tmp_path / "secret.bin"
    secret.write_bytes(MODEL_BYTES)
    pack_root = tmp_path / "packs" / "starter"
    pack_root.mkdir(parents=True)
    symlink_or_skip(pack_root / "leak", secret)
    vault = AssetVault(tmp_path / "vault")
    need = AssetNeed(
        name="m",
        digest=MODEL_DIGEST,
        sources=(PackagedSource(pack="starter", path="leak"),),
    )
    # The symlink resolves outside the pack root: not a usable source.
    result = acquire_need(need, vault, pack_roots={"starter": pack_root})
    assert result.status == "failed"
    assert vault.resolve(MODEL_DIGEST) is None


def make_asset_host(assets: dict[str, bytes], hits: list[str]) -> web.Application:
    async def serve(request: web.Request) -> web.Response:
        hits.append(request.match_info["name"])
        data = assets.get(request.match_info["name"])
        if data is None:
            return web.Response(status=404)
        return web.Response(body=data)

    app = web.Application()
    app.router.add_get("/files/{name}", serve)
    return app


def test_acquire_remote_verified_and_provenance_recorded(tmp_path: Path) -> None:
    async def scenario() -> None:
        hits: list[str] = []
        server = TestServer(make_asset_host({"good": MODEL_BYTES, "lying": b"tampered"}, hits))
        await server.start_server()
        try:
            vault = AssetVault(tmp_path / "vault")
            provenance = ProvenanceStore(tmp_path / "provenance.json")
            need = AssetNeed(
                name="m",
                digest=MODEL_DIGEST,
                sources=(
                    RemoteSource(url=str(server.make_url("/files/lying"))),
                    RemoteSource(url=str(server.make_url("/files/good"))),
                ),
            )
            result = await asyncio.to_thread(acquire_need, need, vault, provenance=provenance)
            assert result.status == "acquired"
            assert vault.resolve(MODEL_DIGEST) is not None
            assert hits == ["lying", "good"]  # tampered mirror was tried, rejected
            # Success recorded the need's leads for the next machine.
            assert str(server.make_url("/files/good")) in provenance.sources(MODEL_DIGEST)
        finally:
            await server.close()

    run_scenario(scenario())


def test_acquire_uses_local_before_http_and_fetches_when_absent(tmp_path: Path) -> None:
    async def scenario() -> None:
        hits: list[str] = []
        server = TestServer(make_asset_host({"model": MODEL_BYTES}, hits))
        await server.start_server()
        try:
            need = AssetNeed(
                name="model",
                digest=MODEL_DIGEST,
                sources=(RemoteSource(str(server.make_url("/files/model"))),),
            )
            local_vault = AssetVault(tmp_path / "local-vault")
            with local_vault.writer(MODEL_DIGEST) as writer:
                writer.write(MODEL_BYTES)
                local_path = writer.commit()

            resolved = await asyncio.to_thread(
                acquire_need,
                need,
                local_vault,
            )
            assert resolved.status == "held"
            assert resolved.path == local_path
            assert hits == []

            fallback_vault = AssetVault(tmp_path / "fallback-vault")
            fallback = await asyncio.to_thread(
                acquire_need,
                need,
                fallback_vault,
            )
            assert fallback.status == "acquired"
            assert fallback.path is not None and fallback.path.read_bytes() == MODEL_BYTES
            assert hits == ["model"]
        finally:
            await server.close()

    run_scenario(scenario())


@pytest.mark.parametrize("helper_backed", [False, True])
def test_acquire_consults_provenance_leads(tmp_path: Path, helper_backed: bool) -> None:
    from contextlib import nullcontext

    from dinkster_library import LibraryClient

    async def scenario() -> None:
        hits: list[str] = []
        server = TestServer(make_asset_host({"m": MODEL_BYTES}, hits))
        await server.start_server()
        try:
            with (
                LibraryClient(tmp_path / "library") if helper_backed else nullcontext(None)
            ) as helper:
                vault = AssetVault(tmp_path / "vault")
                provenance = ProvenanceStore(
                    helper if helper is not None else tmp_path / "provenance.json"
                )
                provenance.add(
                    ProvenanceRecord(
                        digest=MODEL_DIGEST,
                        sources=(str(server.make_url("/files/m")),),
                    )
                )
                # The need itself declares no sources; the store's lead wins.
                need = AssetNeed(name="m", digest=MODEL_DIGEST)
                result = await asyncio.to_thread(acquire_need, need, vault, provenance=provenance)
                assert result.status == "acquired"
                assert result.path is not None and result.path.read_bytes() == MODEL_BYTES
                if helper_backed:
                    assert not (tmp_path / "provenance.json").exists()
        finally:
            await server.close()

    run_scenario(scenario())


@pytest.mark.parametrize("failure", ["disconnected", "migration"])
def test_acquire_declared_source_survives_unavailable_library_metadata(
    tmp_path: Path, failure: str
) -> None:
    from dinkster_assets import ResolverSubscriptionStore
    from dinkster_library import LibraryClient
    from dinkster_server.library import acquire_library_asset

    async def scenario() -> None:
        hits: list[str] = []
        server = TestServer(make_asset_host({"m": MODEL_BYTES}, hits))
        await server.start_server()
        try:
            with LibraryClient(tmp_path / "library") as helper:
                provenance = ProvenanceStore(helper)
                resolver = ResolverSubscriptionStore(helper, provenance)
                library = ServerLibrary(
                    vault=AssetVault(tmp_path / "vault"),
                    store=LibraryStore(tmp_path / "catalog.sqlite"),
                    provenance=provenance,
                    public_sources_for=resolver.public_sources,
                )
                if failure == "disconnected":
                    helper.close()
                else:
                    (tmp_path / "library" / "provenance.json").write_bytes(b"legacy metadata")
                need = AssetNeed(
                    name="m",
                    digest=MODEL_DIGEST,
                    sources=(RemoteSource(str(server.make_url("/files/m"))),),
                )
                result = await asyncio.to_thread(
                    acquire_library_asset, library, need, scope="local", project="default"
                )
                assert result.status == "acquired"
                assert result.path is not None and result.path.read_bytes() == MODEL_BYTES
                assert hits == ["m"]
        finally:
            await server.close()

    run_scenario(scenario())


def test_acquire_digestless_is_unverifiable_and_touches_nothing(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        hits: list[str] = []
        server = TestServer(make_asset_host({"m": MODEL_BYTES}, hits))
        await server.start_server()
        try:
            vault = AssetVault(tmp_path / "vault")
            need = AssetNeed(
                name="named-but-unhashed.safetensors",
                sources=(RemoteSource(url=str(server.make_url("/files/m"))),),
            )
            result = await asyncio.to_thread(acquire_need, need, vault)
            assert result.status == "unverifiable" and not result.ok
            assert hits == []  # no digest, no fetch - never a name-match guess
            assert vault.digests() == []
        finally:
            await server.close()

    run_scenario(scenario())


def test_acquire_no_sources_is_failed(tmp_path: Path) -> None:
    vault = AssetVault(tmp_path / "vault")
    result = acquire_need(AssetNeed(name="m", digest=MODEL_DIGEST), vault)
    assert result.status == "failed"
    assert "no usable sources" in result.detail


# --- probe: digest-keyed metadata ----------------------------------------------


def make_safetensors(tensors: dict[str, tuple[str, list[int]]], **meta: str) -> bytes:
    """Minimal valid safetensors bytes: dtype/shape per tensor, contiguous
    zero-filled data section."""
    dtype_bytes = {"F16": 2, "BF16": 2, "F32": 4, "I64": 8, "U8": 1}
    header: dict[str, object] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        elements = 1
        for dim in shape:
            elements *= dim
        size = elements * dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    if meta:
        header["__metadata__"] = dict(meta)
    encoded = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded + b"\0" * offset


def test_probe_safetensors_mixed_dtypes(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(
        make_safetensors(
            {
                "weight": ("F16", [4, 8]),
                "bias": ("F16", [8]),
                "norm": ("F32", [8]),
            },
            format="pt",
            architecture="test-arch",
        )
    )
    meta = probe_file(path)
    assert meta["format"] == "safetensors"
    assert meta["tensorCount"] == 3
    assert meta["parameterCount"] == 4 * 8 + 8 + 8
    assert meta["dtypes"] == {"F16": 2, "F32": 1}  # mixed dtypes visible
    assert meta["extra"] == {"format": "pt", "architecture": "test-arch"}


# --- widget kind: presentation, open vocabulary --------------------------------


# --- job preflight: plan, consent, acquire, run --------------------------------

ASSET = TypeExpr.concrete("ASSET")
INT = TypeExpr.concrete(CORE_INT)


class AssetSize(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.asset.size",
            body=(
                Input("asset", ASSET, widget=AssetWidget(kind="media/file")),
                Output("bytes", INT),
            ),
        )

    @classmethod
    def execute(cls, *, asset: AssetRef) -> Mapping[str, object]:
        return cls.outputs(bytes=len(asset.read_bytes()))


class ModelSize(AssetSize):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.model.size",
            body=(
                Input(
                    "asset",
                    ASSET,
                    default=AssetRef(MODEL_DIGEST, "model.bin", len(MODEL_BYTES)).to_wire(),
                    widget=AssetWidget(kind=KIND_MODEL_CHECKPOINT),
                ),
                Output("bytes", INT),
            ),
        )


class AssetCompileSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.asset.compile_source",
            body=(Output("value", INT),),
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(value=1)


class EmbeddedSourceDocument(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.saver.source_document",
            body=(Output("marker", INT),),
            output_node=True,
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        from dinkster_protocol import current_export_snapshot

        snapshot = current_export_snapshot()
        extra = (snapshot.extra_pnginfo or {}) if snapshot is not None else {}
        document = cast("Mapping[str, object]", extra.get("dinkster_workflow", {"marker": -1}))
        return cls.outputs(marker=document["marker"])


NODES = (AssetSize, ModelSize, AssetCompileSource, EmbeddedSourceDocument)
SCHEMAS = build_schemas(NODES)


def asset_literal(digest: str, name: str, size: int) -> dict[str, object]:
    return AssetRef(digest=digest, name=name, size=size).to_wire()


def asset_graph(digest: str = MODEL_DIGEST, name: str = "model.bin") -> Graph:
    return Graph(
        nodes={
            "s": GraphNode(
                "test.asset.size",
                {"asset": asset_literal(digest, name, len(MODEL_BYTES))},
            )
        }
    )


def asset_compile_source_graph() -> Graph:
    return Graph({"source": GraphNode("test.asset.compile_source", {})})


def asset_compiler_runtime(engine: Engine) -> ExecutionRuntime:
    async def unused_transport(*_args: object) -> Mapping[str, object]:
        raise AssertionError("asset tests replace compile_for_execution")

    contribution = KeyedContribution(
        surface_id=GRAPH_COMPILERS_SURFACE,
        id="test.asset.compiler",
        behavior_metadata=(("contractVersion", 1), ("order", 0)),
    )
    return replace(
        engine.pin_execution(),
        graph_compiler_registry=GraphCompilerRegistrySnapshot((contribution,)),
        graph_compile_transport=unused_transport,
    )


async def make_asset_client(
    tmp_path: Path,
    *,
    mounts: MountTable | None = None,
    resolver: AssetResolver | None = None,
    authenticator: Authenticator | None = None,
    forwarded_by: bytes | None = None,
    asset_needs: Mapping[str, AssetNeed] | None = None,
    pack_assets: PackAssetCatalog | None = None,
) -> tuple[TestClient, ServerLibrary]:
    vault = AssetVault(tmp_path / "vault")
    library = ServerLibrary(
        vault=vault,
        store=LibraryStore(tmp_path / "library.sqlite"),
        provenance=ProvenanceStore(tmp_path / "provenance.json"),
        resolver=resolver or mounts,
        local_resolver=mounts,
        asset_needs=asset_needs or {},
        pack_assets=pack_assets,
    )

    def make_engine(on_event: EventListener | None = None) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, ChainResolver(vault, mounts) if mounts else vault)
        return Engine(
            schemas=SCHEMAS,
            registry=registry,
            worker=InProcessWorker(build_node_types(NODES), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    app = create_app(
        make_engine,
        SCHEMAS,
        library=library,
        authenticator=authenticator,
        forwarded_by=forwarded_by,
    )
    if mounts is not None:
        add_mount_routes(app, MountService(mounts))
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, library


async def make_compiled_asset_client(
    tmp_path: Path,
    *,
    pack_assets: PackAssetCatalog | None = None,
) -> tuple[TestClient, web.Application, Engine, ExecutionRuntime]:
    vault = AssetVault(tmp_path / "vault")
    library = ServerLibrary(
        vault=vault,
        store=LibraryStore(tmp_path / "library.sqlite"),
        provenance=ProvenanceStore(tmp_path / "provenance.json"),
        pack_assets=pack_assets,
    )
    engine_box: list[Engine] = []
    runtime_box: list[ExecutionRuntime] = []

    def make_engine(on_event: EventListener | None = None) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, vault)
        engine = Engine(
            schemas=SCHEMAS,
            registry=registry,
            worker=InProcessWorker(build_node_types(NODES), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )
        runtime = asset_compiler_runtime(engine)
        engine._pin_execution = lambda: runtime
        engine_box.append(engine)
        runtime_box.append(runtime)
        return engine

    app = create_app(make_engine, SCHEMAS, library=library)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, app, engine_box[0], runtime_box[0]


def submit_body(graph: Graph, **overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "clientId": "c1",
        "jobId": "j1",
        "graph": graph_to_wire(graph),
        "targets": ["s"],
    }
    body.update(overrides)
    return body


async def wait_terminal(
    client: TestClient, job_id: str = "j1", *, headers: Mapping[str, str] | None = None
) -> dict[str, object]:
    for _ in range(500):
        status = await (await client.get(f"/api/jobs/c1/{job_id}", headers=headers)).json()
        if status["state"] in ("completed", "failed", "cancelled"):
            return status
        await asyncio.sleep(0.01)
    raise AssertionError("job never reached a terminal state")


def test_queue_selected_asset_defaults_require_scope_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_schema import Choice, Option

    class SelectedAssetSize(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.asset.selected_default",
                body=(
                    Choice(
                        "mode",
                        (
                            Option(
                                "file",
                                rows=(
                                    Input(
                                        "asset",
                                        ASSET,
                                        default=asset_literal(
                                            MODEL_DIGEST, "private.bin", len(MODEL_BYTES)
                                        ),
                                    ),
                                ),
                            ),
                            Option("none"),
                        ),
                    ),
                    Output("bytes", INT),
                ),
            )

        @classmethod
        def execute(cls, *, mode: Mapping[str, AssetRef]) -> Mapping[str, object]:
            asset = mode.get("asset")
            return cls.outputs(bytes=len(asset.read_bytes()) if asset is not None else 0)

    monkeypatch.setitem(SCHEMAS, "test.asset.selected_default", SelectedAssetSize.define_schema())
    monkeypatch.setattr(sys.modules[__name__], "NODES", (*NODES, SelectedAssetSize))

    async def scenario() -> None:
        capabilities = frozenset({"jobs:submit", "jobs:read", "assets:read", "assets:write"})
        auth = StaticBearerAuthenticator(
            {scope: Principal(scope, {scope: capabilities}) for scope in ("a", "b")}
        )
        client, library = await make_asset_client(tmp_path, authenticator=auth)
        try:
            a = {"Authorization": "Bearer a"}
            b = {"Authorization": "Bearer b"}
            assert (
                await client.post("/api/assets?scope=a", data=MODEL_BYTES, headers=a)
            ).status == 201
            graph = Graph(
                {"s": GraphNode("test.asset.selected_default", {}, slot_variants={"mode": "file"})}
            )
            refused = await client.post("/api/jobs", json=submit_body(graph, scope="b"), headers=b)
            assert refused.status == 409, await refused.text()
            assert [row["digest"] for row in (await refused.json())["assets"]] == [MODEL_DIGEST]
            assert not library.store.has_asset_grant("b", MODEL_DIGEST)
            assert (await client.get("/api/jobs/c1/j1", headers=b)).status == 404
            unselected = Graph(
                {"s": GraphNode("test.asset.selected_default", {}, slot_variants={"mode": "none"})}
            )
            accepted = await client.post(
                "/api/jobs", json=submit_body(unselected, scope="b", jobId="empty"), headers=b
            )
            assert accepted.status == 202, await accepted.text()
            empty = await wait_terminal(client, "empty", headers=b)
            assert empty["state"] == "completed", empty
            outputs = cast("dict[str, dict[str, dict[str, object]]]", empty["outputs"])
            assert outputs["s"]["bytes"]["value"] == 0
            assert (
                await client.post("/api/assets?scope=b", data=MODEL_BYTES, headers=b)
            ).status == 201
            accepted = await client.post("/api/jobs", json=submit_body(graph, scope="b"), headers=b)
            assert accepted.status == 202, await accepted.text()
            completed = await wait_terminal(client, headers=b)
            assert completed["state"] == "completed", completed
            outputs = cast("dict[str, dict[str, dict[str, object]]]", completed["outputs"])
            assert outputs["s"]["bytes"]["value"] == len(MODEL_BYTES)
        finally:
            await client.close()

    run_scenario(scenario())


def test_queue_inputs_require_scope_grants_before_reads(tmp_path: Path) -> None:
    async def scenario() -> None:
        capabilities = frozenset({"jobs:submit", "jobs:read", "assets:read", "assets:write"})
        auth = StaticBearerAuthenticator(
            {scope: Principal(scope, {scope: capabilities}) for scope in ("a", "b", "c")}
            | {"submit": Principal("submit", {"a": frozenset({"jobs:submit"})})}
        )
        mounts = MountTable(tmp_path / "mounts.json", index_root=tmp_path / "indexes")
        models = tmp_path / "models"
        models.mkdir()
        (models / "native.bin").write_bytes(MODEL_BYTES)
        mounts.add(MountDef(id="models", path=models), kind=KIND_MODEL_CHECKPOINT)
        client, library = await make_asset_client(tmp_path, mounts=mounts, authenticator=auth)
        hits: list[str] = []
        host = TestServer(make_asset_host({"model": MODEL_BYTES}, hits))
        await host.start_server()
        try:
            a = {"Authorization": "Bearer a"}
            b = {"Authorization": "Bearer b"}
            c = {"Authorization": "Bearer c"}
            upload = await client.post("/api/assets?scope=a", data=MODEL_BYTES, headers=a)
            assert upload.status == 201, await upload.text()
            library.store.put_dependencies(
                MODEL_DIGEST, [{"resourceId": "private-raster", "digest": OTHER_DIGEST}]
            )
            assert library.provenance is not None
            library.provenance.add(
                ProvenanceRecord(digest=MODEL_DIGEST, sources=(str(host.make_url("/files/model")),))
            )
            for consent in ([], [MODEL_DIGEST]):
                denied = await client.post(
                    "/api/jobs?scope=a",
                    json=submit_body(asset_graph(), scope="b", acquireAssets=consent),
                    headers=b,
                )
                assert denied.status == 409, await denied.text()
                assert [item["digest"] for item in (await denied.json())["assets"]] == [
                    MODEL_DIGEST
                ]
                assert not library.store.has_asset_grant("b", MODEL_DIGEST)
                assert (await client.get("/api/jobs/c1/j1", headers=b)).status == 404
                assert hits == []
            no_read = await client.post(
                "/api/jobs",
                json=submit_body(asset_graph(), scope="a"),
                headers={"Authorization": "Bearer submit"},
            )
            assert no_read.status == 403, await no_read.text()
            native = Graph({"s": GraphNode("test.model.size", {"asset": "native.bin"})})
            denied = await client.post(
                "/api/jobs",
                json=submit_body(native, scope="b"),
                headers=b,
            )
            assert denied.status == 409, await denied.text()
            ref = mounts.bind_name("native.bin", KIND_MODEL_CHECKPOINT)
            assert ref is not None
            native = Graph({"s": GraphNode("test.asset.size", {"asset": ref.to_wire()})})
            denied = await client.post(
                "/api/jobs",
                json=submit_body(native, scope="b"),
                headers=b,
            )
            assert denied.status == 400, await denied.text()
            upload = await client.post("/api/assets?scope=b", data=MODEL_BYTES, headers=b)
            assert upload.status == 201, await upload.text()
            denied = await client.post(
                "/api/jobs",
                json=submit_body(asset_graph(), scope="b"),
                headers=b,
            )
            assert denied.status == 409, await denied.text()
            assert [item["digest"] for item in (await denied.json())["assets"]] == [OTHER_DIGEST]
            upload = await client.post("/api/assets?scope=b", data=OTHER_BYTES, headers=b)
            assert upload.status == 201
            accepted = await client.post(
                "/api/jobs",
                json=submit_body(asset_graph(), scope="b"),
                headers=b,
            )
            assert accepted.status == 202, await accepted.text()
            completed = await wait_terminal(client, headers=b)
            assert completed["state"] == "completed", completed
            outputs = cast("dict[str, dict[str, dict[str, object]]]", completed["outputs"])
            assert outputs["s"]["bytes"]["value"] == len(MODEL_BYTES)
            url = str(host.make_url("/files/model"))
            acquired = await client.post(
                "/api/jobs",
                json=submit_body(
                    asset_graph(),
                    jobId="c",
                    scope="c",
                    acquireAssets=[MODEL_DIGEST],
                    assetSources={MODEL_DIGEST: [url]},
                ),
                headers=c,
            )
            assert acquired.status == 409, await acquired.text()
            assert hits == ["model"]
            assert library.store.has_asset_grant("c", MODEL_DIGEST)
            assert not library.store.has_asset_grant("c", OTHER_DIGEST)
            assert [item["digest"] for item in (await acquired.json())["assets"]] == [OTHER_DIGEST]
        finally:
            await client.close()
            await host.close()

    run_scenario(scenario())


@pytest.mark.parametrize("present", [True, False], ids=["unhashed-local", "absent"])
def test_submit_bare_model_name_before_mount_hashing(tmp_path: Path, present: bool) -> None:
    async def scenario() -> None:
        root = tmp_path / "models"
        root.mkdir()
        name = "model.safetensors"
        if present:
            (root / name).write_bytes(MODEL_BYTES)
        mounts = MountTable(tmp_path / "mounts.json", index_root=tmp_path / "indexes")
        mounts.add(MountDef(id="models", path=root), kind=KIND_MODEL_CHECKPOINT)
        client, _ = await make_asset_client(tmp_path, mounts=mounts)
        try:
            graph = Graph({"s": GraphNode("test.model.size", {"asset": name})})
            response = await client.post("/api/jobs", json=submit_body(graph))
            if present:
                assert response.status == 202
                status = await wait_terminal(client)
                assert status["state"] == "completed", status
                outputs = cast("dict[str, dict[str, dict[str, object]]]", status["outputs"])
                assert outputs["s"]["bytes"]["value"] == len(MODEL_BYTES)
            else:
                assert response.status == 409
                selection = await response.json()
                assert selection["error"] == "assets-missing"
                assert len(selection["assets"]) == 1
                assert selection["assets"][0]["name"] == name
                assert selection["assets"][0]["status"] == "missing"
            assert not (tmp_path / "indexes" / "models.json").exists()
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("declared", [False, True], ids=["model-input", "declared-model"])
@pytest.mark.parametrize("default", [False, True], ids=["explicit", "default"])
def test_submit_model_consent_does_not_download(
    tmp_path: Path, declared: bool, default: bool
) -> None:
    async def scenario() -> None:
        hits: list[str] = []
        host = TestServer(make_asset_host({"model": MODEL_BYTES}, hits))
        await host.start_server()
        url = str(host.make_url("/files/model"))
        client, library = await make_asset_client(
            tmp_path,
            asset_needs={
                MODEL_DIGEST: AssetNeed(
                    digest=MODEL_DIGEST,
                    name="model.bin",
                    kind=KIND_MODEL_CHECKPOINT,
                    sources=(RemoteSource(url),),
                )
            }
            if declared
            else None,
        )
        try:
            graph = Graph(
                {
                    "s": GraphNode(
                        "test.model.size",
                        {}
                        if default
                        else {"asset": asset_literal(MODEL_DIGEST, "model.bin", len(MODEL_BYTES))},
                    )
                }
            )
            response = await client.post(
                "/api/jobs",
                json=submit_body(
                    graph, acquireAssets=[MODEL_DIGEST], assetSources={MODEL_DIGEST: [url]}
                ),
            )
            assert response.status == 409, await response.text()
            plan = await response.json()
            assert plan["error"] == "assets-missing"
            assert plan["assets"][0]["kind"] == KIND_MODEL_CHECKPOINT
            assert plan["assets"][0]["status"] == "missing"
            assert hits == []
            assert not library.vault.has(MODEL_DIGEST)
            with library.vault.writer(MODEL_DIGEST) as writer:
                writer.write(MODEL_BYTES)
                writer.commit()
            library.store.grant_asset("local", MODEL_DIGEST, MODEL_BYTES)
            response = await client.post("/api/jobs", json=submit_body(graph))
            assert response.status == 202, await response.text()
            assert (await wait_terminal(client))["state"] == "completed"
            assert hits == []
        finally:
            await client.close()
            await host.close()

    run_scenario(scenario())


def test_submit_missing_asset_returns_plan(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, library = await make_asset_client(tmp_path)
        try:
            assert library.provenance is not None
            library.provenance.add(
                ProvenanceRecord(digest=MODEL_DIGEST, sources=("https://hub.example/model.bin",))
            )
            resp = await client.post("/api/jobs", json=submit_body(asset_graph()))
            assert resp.status == 409
            plan = await resp.json()
            assert plan["error"] == "assets-missing"
            assert plan["assets"] == [
                {
                    "digest": MODEL_DIGEST,
                    "name": "model.bin",
                    "status": "missing",
                    "sources": ["https://hub.example/model.bin"],
                    "fetchable": True,
                }
            ]
            # Nothing queued, nothing downloaded.
            assert (await client.get("/api/jobs/c1/j1")).status == 404
        finally:
            await client.close()

    run_scenario(scenario())


def test_unselected_missing_asset_branch_still_refuses_graph_wide_preflight(
    tmp_path: Path,
) -> None:
    """Targets prune execution, never document-wide asset admission."""

    async def scenario() -> None:
        client, _ = await make_asset_client(tmp_path)
        try:
            graph = Graph(
                {
                    "selected": GraphNode("test.asset.compile_source", {}),
                    "unselected": GraphNode(
                        "test.asset.size",
                        {"asset": asset_literal(MODEL_DIGEST, "unselected.bin", len(MODEL_BYTES))},
                    ),
                }
            )
            response = await client.post(
                "/api/jobs",
                json=submit_body(graph, targets=["selected"]),
            )
            assert response.status == 409
            body = await response.json()
            assert body["error"] == "assets-missing"
            assert body["assets"][0]["digest"] == MODEL_DIGEST
            assert body["assets"][0]["name"] == "unselected.bin"
            assert (await client.get("/api/jobs/c1/j1")).status == 404
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("model_default", [False, True], ids=["media-literal", "model-default"])
def test_compiled_literal_asset_is_preflighted_before_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_default: bool,
) -> None:
    async def scenario() -> None:
        client, app, engine, runtime = await make_compiled_asset_client(tmp_path)
        calls = 0

        async def compile_graph(*_args: object, **_kwargs: object) -> CompiledGraph:
            nonlocal calls
            calls += 1
            graph = Graph(
                {
                    "compiled": GraphNode(
                        "test.model.size" if model_default else "test.asset.size",
                        {}
                        if model_default
                        else {
                            "asset": asset_literal(
                                MODEL_DIGEST, "compiled-only.bin", len(MODEL_BYTES)
                            )
                        },
                    )
                }
            )
            return CompiledGraph(graph, ("compiled",), runtime.extension_snapshot_digest, {})

        monkeypatch.setattr(engine, "compile_for_execution", compile_graph)
        try:
            response = await client.post(
                "/api/jobs",
                json=submit_body(asset_compile_source_graph(), targets=["source"]),
            )
            assert response.status == 409
            plan = await response.json()
            assert plan["error"] == "assets-missing"
            assert plan["assets"][0]["digest"] == MODEL_DIGEST
            assert plan["assets"][0]["name"] == (
                "model.bin" if model_default else "compiled-only.bin"
            )
            assert calls == 1
            assert app[STATE_KEY].queue.get("c1", "j1") is None
        finally:
            await client.close()

    run_scenario(scenario())


def test_compiled_node_pack_asset_is_preflighted_before_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        catalog = PackAssetCatalog()
        catalog.replace_all(
            [
                (
                    "asset-pack",
                    None,
                    [
                        DeclaredAsset(
                            id="compiled-model",
                            need=AssetNeed(name="compiled model", digest=MODEL_DIGEST),
                            nodes=("test.asset.size",),
                        )
                    ],
                )
            ]
        )
        client, app, engine, runtime = await make_compiled_asset_client(
            tmp_path,
            pack_assets=catalog,
        )

        async def compile_graph(*_args: object, **_kwargs: object) -> CompiledGraph:
            graph = Graph(
                {
                    "compiled": GraphNode(
                        "test.asset.size",
                        {"asset": asset_literal(OTHER_DIGEST, "held-elsewhere.bin", 1)},
                    )
                }
            )
            return CompiledGraph(graph, ("compiled",), runtime.extension_snapshot_digest, {})

        monkeypatch.setattr(engine, "compile_for_execution", compile_graph)
        try:
            response = await client.post(
                "/api/jobs",
                json=submit_body(asset_compile_source_graph(), targets=["source"]),
            )
            assert response.status == 409
            plan = await response.json()
            by_digest = {entry["digest"]: entry for entry in plan["assets"]}
            assert by_digest[MODEL_DIGEST]["name"] == "compiled model"
            assert by_digest[OTHER_DIGEST]["name"] == "held-elsewhere.bin"
            assert app[STATE_KEY].queue.get("c1", "j1") is None
        finally:
            await client.close()

    run_scenario(scenario())


def test_submit_never_downloads_without_consent(tmp_path: Path) -> None:
    async def scenario() -> None:
        hits: list[str] = []
        host = TestServer(make_asset_host({"m": MODEL_BYTES}, hits))
        await host.start_server()
        client, library = await make_asset_client(tmp_path)
        try:
            url = str(host.make_url("/files/m"))
            body = submit_body(asset_graph(), assetSources={MODEL_DIGEST: [url]})
            resp = await client.post("/api/jobs", json=body)
            assert resp.status == 409
            plan = await resp.json()
            assert plan["assets"][0]["status"] == "missing"
            assert plan["assets"][0]["sources"] == [url]
            assert hits == []  # a known source is a lead, never permission
        finally:
            await client.close()
            await host.close()

    run_scenario(scenario())


def test_preflight_never_calls_fetching_fallback_and_checks_content(tmp_path: Path) -> None:
    async def scenario() -> None:
        hits: list[str] = []
        host = TestServer(make_asset_host({"model": MODEL_BYTES}, hits))
        await host.start_server()
        vault = AssetVault(tmp_path / "vault")
        url = str(host.make_url("/files/model"))
        fetching = FetchingResolver(vault, lambda _digest: [url])
        client, library = await make_asset_client(tmp_path, resolver=fetching)
        try:
            body = submit_body(asset_graph(), assetSources={MODEL_DIGEST: [url]})
            response = await client.post("/api/jobs", json=body)
            assert response.status == 409, await response.text()
            assert hits == []
            assert not vault.has(MODEL_DIGEST)

            # A digest-shaped filename alone is not locally available content.
            with vault.writer(MODEL_DIGEST) as writer:
                writer.write(MODEL_BYTES)
                path = writer.commit()
            path.write_bytes(b"wrong bytes")
            response = await client.post("/api/jobs", json=body)
            assert response.status == 409, await response.text()
            assert hits == []
            body["acquireAssets"] = [MODEL_DIGEST]
            response = await client.post("/api/jobs", json=body)
            assert response.status == 202, await response.text()
            assert hits == ["model"]
            assert library.asset_available(MODEL_DIGEST)
            assert path.read_bytes() == MODEL_BYTES
        finally:
            await client.close()
            await host.close()

    run_scenario(scenario())


def test_submit_with_consent_acquires_and_runs(tmp_path: Path) -> None:
    async def scenario() -> None:
        hits: list[str] = []
        host = TestServer(make_asset_host({"m": MODEL_BYTES}, hits))
        await host.start_server()
        client, library = await make_asset_client(tmp_path)
        try:
            url = str(host.make_url("/files/m"))
            body = submit_body(
                asset_graph(),
                assetSources={MODEL_DIGEST: [url]},
                acquireAssets=[MODEL_DIGEST],
            )
            resp = await client.post("/api/jobs", json=body)
            assert resp.status == 202
            assert hits == ["m"]
            status = await wait_terminal(client)
            assert status["state"] == "completed"
            # The verified bytes are now held; a resubmission is preflight-
            # silent and network-free.
            assert library.vault.resolve(MODEL_DIGEST) is not None
            resp = await client.post("/api/jobs", json=submit_body(asset_graph(), jobId="j2"))
            assert resp.status == 202
            assert hits == ["m"]
            # Success recorded the lead for future machines.
            assert library.provenance is not None
            assert url in library.provenance.sources(MODEL_DIGEST)
        finally:
            await client.close()
            await host.close()

    run_scenario(scenario())


def test_submission_acquisition_diagnostics_respect_machine_details(tmp_path: Path) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    async def scenario() -> None:
        pack_root = tmp_path / "starter"
        pack_root.mkdir()
        source = pack_root / "model.bin"
        source.write_bytes(MODEL_BYTES)
        catalog = PackAssetCatalog()
        catalog.replace_all(
            [
                (
                    "starter",
                    pack_root,
                    [
                        DeclaredAsset(
                            id="model",
                            need=AssetNeed(
                                name="model.bin",
                                digest=MODEL_DIGEST,
                                sources=(PackagedSource(pack="starter", path="model.bin"),),
                            ),
                        )
                    ],
                )
            ]
        )
        signer = Ed25519PrivateKey.generate()
        client, library = await make_asset_client(
            tmp_path, pack_assets=catalog, forwarded_by=signer.public_key().public_bytes_raw()
        )

        def headers(
            method: str, path: str, *, managed: bool = True, details: bool = False
        ) -> dict[str, str]:
            return {
                CALLER_HEADER: sign_caller(
                    signer,
                    Principal(
                        "runner",
                        {"local": frozenset({"assets:read", "jobs:submit", "jobs:read"})},
                        machine_permissions=frozenset({"see-machine-details"})
                        if details
                        else frozenset(),
                    ),
                    method=method,
                    target=path,
                    local_to_machine=False,
                    machine_access_enabled=managed,
                )
            }

        obstruction = library.vault.root / MODEL_DIGEST.split(":")[1][:2]
        obstruction.write_bytes(b"not a directory")
        body = submit_body(asset_graph())
        try:
            response = await client.post(
                "/api/jobs", json=body, headers=headers("POST", "/api/jobs")
            )
            assert response.status == 409, await response.text()
            assert (await response.json())["assets"][0]["status"] == "missing"
            assert not (library.vault.root / ".upload-observations").exists()
            body["acquireAssets"] = [MODEL_DIGEST]
            for managed, details in ((True, False), (True, True), (True, False), (False, False)):
                response = await client.post(
                    "/api/jobs",
                    json=body,
                    headers=headers("POST", "/api/jobs", managed=managed, details=details),
                )
                assert response.status == 409, await response.text()
                (entry,) = (await response.json())["assets"]
                assert entry["status"] == "failed"
                assert entry["digest"] == MODEL_DIGEST
                assert entry["packagedFrom"] == ["starter"]
                assert entry["sources"] == []
                assert (str(obstruction) in entry["detail"]) is (details or not managed)
                if managed and not details:
                    assert str(tmp_path) not in json.dumps(entry)
                    assert entry["detail"] == "Asset acquisition failed."
                assert obstruction.read_bytes() == b"not a directory"
                assert source.read_bytes() == MODEL_BYTES
                assert not library.store.has_asset_grant("local", MODEL_DIGEST)
            obstruction.unlink()
            response = await client.post(
                "/api/jobs", json=body, headers=headers("POST", "/api/jobs")
            )
            assert response.status == 202, await response.text()
            status = await wait_terminal(client, headers=headers("GET", "/api/jobs/c1/j1"))
            assert status["state"] == "completed"
            acquired = library.vault.resolve(MODEL_DIGEST)
            assert acquired is not None and acquired.read_bytes() == MODEL_BYTES
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("failure", ["none", "journal", "catalog", "retry"])
def test_acquisition_catalog_records_verified_source_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    async def scenario() -> None:
        hits: list[str] = []
        host = TestServer(
            make_asset_host({"bad": b"wrong", "good": MODEL_BYTES, "unused": MODEL_BYTES}, hits)
        )
        await host.start_server()
        client, library = await make_asset_client(tmp_path)
        try:
            bad = str(host.make_url("/files/bad"))
            good = str(host.make_url("/files/good"))
            unused = str(host.make_url("/files/unused"))
            journal_folder = library.vault.root / ".upload-observations"
            if failure == "journal":
                journal_folder.write_bytes(b"not a directory")
            body = submit_body(
                asset_graph(name="models/" + "long-display-" * 50 + "original.bin"),
                project="film",
                assetSources={MODEL_DIGEST: [bad, good + "?private=not-persisted", unused]},
                acquireAssets=[MODEL_DIGEST],
            )

            def unavailable(*args: object, **kwargs: object) -> None:
                raise sqlite3.OperationalError("catalog unavailable")

            with monkeypatch.context() as patch:
                if failure in {"catalog", "retry"}:
                    patch.setattr(LibraryStore, "record_asset", unavailable)
                response = await client.post("/api/jobs", json=body)
            assert response.status == (202 if failure == "none" else 409), await response.text()
            assert hits == ["bad", "good"]
            if failure == "journal":
                assert library.vault.resolve(MODEL_DIGEST) is None
                journal_folder.unlink()
            else:
                path = library.vault.resolve(MODEL_DIGEST)
                assert path is not None and path.read_bytes() == MODEL_BYTES
                assert len(list(journal_folder.glob("*.json"))) == (failure in {"catalog", "retry"})
                if failure in {"catalog", "retry"}:
                    journal_text = next(journal_folder.glob("*.json")).read_text()
                    assert "private" not in journal_text
                    assert "not-persisted" not in journal_text
            if failure == "retry":
                response = await client.post("/api/jobs", json=body)
                assert response.status == 202, await response.text()
                assert not list(journal_folder.glob("*.json"))
            await client.close()
            client, library = await make_asset_client(tmp_path)
            result = await (await client.get("/api/assets/catalog?scope=local&project=film")).json()
            if failure == "journal":
                assert result["assets"] == []
            else:
                assert len(result["assets"]) == 1
                asset = result["assets"][0]
                assert asset["asset"]["digest"] == MODEL_DIGEST
                assert len(asset["observations"]) == 1
                observation = asset["observations"][0]
                assert observation["originalName"] == "long-display-" * 50 + "original.bin"
                assert observation["origin"] == {"kind": "download", "url": good}
                assert observation["asset"]["size"] == len(MODEL_BYTES)
                assert not list(journal_folder.glob("*.json"))
            assert (await (await client.get("/api/assets/catalog?scope=local")).json())[
                "assets"
            ] == []
            assert hits == ["bad", "good"]
        finally:
            await client.close()
            await host.close()

    run_scenario(scenario())


def test_consent_is_digest_exact(tmp_path: Path) -> None:
    """Consenting to one digest authorizes exactly that identity: another
    missing asset in the same graph still blocks, and a lying source
    cannot land different bytes under the consented name."""

    async def scenario() -> None:
        hits: list[str] = []
        host = TestServer(make_asset_host({"m": MODEL_BYTES, "lie": b"wrong bytes"}, hits))
        await host.start_server()
        client, library = await make_asset_client(tmp_path)
        try:
            graph = Graph(
                nodes={
                    "s": GraphNode(
                        "test.asset.size",
                        {"asset": asset_literal(MODEL_DIGEST, "model.bin", len(MODEL_BYTES))},
                    ),
                    "t": GraphNode(
                        "test.asset.size",
                        {"asset": asset_literal(OTHER_DIGEST, "other.bin", len(OTHER_BYTES))},
                    ),
                }
            )
            body = submit_body(
                graph,
                targets=["s", "t"],
                assetSources={
                    MODEL_DIGEST: [str(host.make_url("/files/m"))],
                    OTHER_DIGEST: [str(host.make_url("/files/lie"))],
                },
                acquireAssets=[MODEL_DIGEST],
            )
            resp = await client.post("/api/jobs", json=body)
            assert resp.status == 409
            plan = await resp.json()
            by_digest = {entry["digest"]: entry for entry in plan["assets"]}
            # The consented identity acquired; the unconsented one is the
            # remaining plan row - and its source was never contacted.
            assert MODEL_DIGEST not in by_digest
            assert by_digest[OTHER_DIGEST]["status"] == "missing"
            assert hits == ["m"]

            # Consenting to the second digest cannot launder wrong bytes:
            # the lying source fails verification, lands nothing.
            body["acquireAssets"] = [OTHER_DIGEST]
            resp = await client.post("/api/jobs", json=body)
            assert resp.status == 409
            plan = await resp.json()
            (entry,) = plan["assets"]
            assert entry["digest"] == OTHER_DIGEST
            assert entry["status"] == "failed"
            assert library.vault.resolve(OTHER_DIGEST) is None
        finally:
            await client.close()
            await host.close()

    run_scenario(scenario())


def test_preflight_scans_region_bodies(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, _library = await make_asset_client(tmp_path)
        try:
            body_graph = Graph(
                nodes={
                    "inner": GraphNode(
                        "test.asset.size",
                        {"asset": asset_literal(MODEL_DIGEST, "nested.bin", len(MODEL_BYTES))},
                    )
                }
            )
            graph = Graph(
                nodes={
                    "r": RegionNode(
                        kind="map",
                        body=body_graph,
                        ports={"xs": INT},
                        inputs={"xs": [1, 2]},
                        element_ports=("xs",),
                    )
                }
            )
            resp = await client.post("/api/jobs", json=submit_body(graph, targets=["r"]))
            assert resp.status == 409
            plan = await resp.json()
            assert plan["assets"][0]["digest"] == MODEL_DIGEST
            assert plan["assets"][0]["name"] == "nested.bin"
        finally:
            await client.close()

    run_scenario(scenario())


def test_submit_consent_fields_validated(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, _library = await make_asset_client(tmp_path)
        try:
            for bad in (
                {"acquireAssets": "yes-please"},
                {"acquireAssets": [True]},
                {"acquireAssets": ["sha256:" + "0" * 64]},
                {"assetSources": [1, 2]},
                {"assetSources": {"not-a-digest": []}},
                {"assetSources": {MODEL_DIGEST: ["ftp://x"]}},
            ):
                resp = await client.post("/api/jobs", json=submit_body(asset_graph(), **bad))
                assert resp.status == 400, bad
        finally:
            await client.close()

    run_scenario(scenario())


# --- asset metadata + sources endpoints -----------------------------------------


def test_asset_metadata_endpoint(tmp_path: Path) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    async def scenario() -> None:
        client, _library = await make_asset_client(tmp_path)
        try:
            data = make_safetensors({"w": ("F16", [2, 3])}, family="test")
            digest = (await (await client.post("/api/assets", data=data)).json())["digest"]
            resp = await client.get(f"/api/assets/{digest}/metadata")
            assert resp.status == 200
            payload = await resp.json()
            assert payload["digest"] == digest
            assert payload["metadata"]["format"] == "safetensors"
            assert payload["metadata"]["parameterCount"] == 6
            assert payload["metadata"]["extra"] == {"family": "test"}
            # Digest-immutable contract: forever cache + conditional GET.
            assert resp.headers["ETag"] == f'"{digest}"'
            resp304 = await client.get(
                f"/api/assets/{digest}/metadata",
                headers={"If-None-Match": f'"{digest}"'},
            )
            assert resp304.status == 304
            missing = await client.get(f"/api/assets/blake3:{'0' * 64}/metadata")
            assert missing.status == 404
            assert (await client.get("/api/assets/nope/metadata")).status == 400
        finally:
            await client.close()

        signer = Ed25519PrivateKey.generate()
        client, library = await make_asset_client(
            tmp_path / "machine", forwarded_by=signer.public_key().public_bytes_raw()
        )

        def headers(method: str, path: str, *, details: bool = False) -> dict[str, str]:
            principal = Principal(
                "person",
                {"local": frozenset({"assets:read", "assets:write"})},
                machine_permissions=frozenset({"see-machine-details"}) if details else frozenset(),
            )
            return {
                CALLER_HEADER: sign_caller(
                    signer,
                    principal,
                    method=method,
                    target=path,
                    local_to_machine=False,
                    machine_access_enabled=True,
                )
            }

        try:
            uploaded = await client.post(
                "/api/assets", data=data, headers=headers("POST", "/api/assets")
            )
            assert uploaded.status == 201, await uploaded.text()
            digest = (await uploaded.json())["digest"]
            path = f"/api/assets/{digest}/metadata"
            response = await client.get(path, headers=headers("GET", path))
            assert response.status == 200
            assert (await response.json())["metadata"]["parameterCount"] == 6
            assert "immutable" in response.headers["Cache-Control"]
            conditional = await client.get(
                path, headers={**headers("GET", path), "If-None-Match": f'"{digest}"'}
            )
            assert conditional.status == 304

            data = b"GIF89a" + b"broken"
            uploaded = await client.post(
                "/api/assets", data=data, headers=headers("POST", "/api/assets")
            )
            assert uploaded.status == 201, await uploaded.text()
            digest = (await uploaded.json())["digest"]
            source = library.locate(digest)
            assert source is not None
            path = f"/api/assets/{digest}/metadata"
            for details in (False, True, False):
                response = await client.get(path, headers=headers("GET", path, details=details))
                assert response.status == 200, await response.text()
                metadata = (await response.json())["metadata"]
                assert metadata["format"] == "media"
                assert metadata["mediaType"] == "image/gif"
                assert metadata["facts"] == {}
                assert (str(source) in metadata["factsError"]) is details
                if details:
                    assert "cannot identify image file" in metadata["factsError"]
                assert response.headers["Cache-Control"] == "no-store"
                conditional = await client.get(
                    path,
                    headers={
                        **headers("GET", path, details=details),
                        "If-None-Match": f'"{digest}"',
                    },
                )
                assert conditional.status == 200
                assert (await conditional.json())["metadata"] == metadata
                assert conditional.headers["Cache-Control"] == "no-store"
            assert source.read_bytes() == data
        finally:
            await client.close()

    run_scenario(scenario())


def test_asset_sources_endpoints(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, library = await make_asset_client(tmp_path)
        try:
            # Unknown identity: an empty record, not a 404 - "no leads"
            # is a useful planning answer.
            resp = await client.get(f"/api/assets/{MODEL_DIGEST}/sources")
            assert resp.status == 200
            assert (await resp.json())["sources"] == []

            resp = await client.post(
                f"/api/assets/{MODEL_DIGEST}/sources",
                json={
                    "urls": ["https://hub.example/m", "https://mirror.example/m"],
                    "license": "apache-2.0",
                },
            )
            assert resp.status == 200
            # Additive merge: re-posting unions, never replaces.
            resp = await client.post(
                f"/api/assets/{MODEL_DIGEST}/sources",
                json={"urls": ["https://third.example/m"]},
            )
            record = await resp.json()
            assert record["sources"] == [
                "https://hub.example/m",
                "https://mirror.example/m",
                "https://third.example/m",
            ]
            assert record["license"] == "apache-2.0"
            # Persisted: the store on disk agrees.
            assert library.provenance is not None
            assert len(library.provenance.sources(MODEL_DIGEST)) == 3

            bad = await client.post(
                f"/api/assets/{MODEL_DIGEST}/sources",
                json={"urls": ["file:///etc/passwd"]},
            )
            assert bad.status == 400
        finally:
            await client.close()

    run_scenario(scenario())


def test_output_nodes_see_the_source_document_only_when_the_submitter_can_read_it(
    tmp_path: Path,
) -> None:
    document = json.dumps({"marker": 42, "graphs": {}}).encode()

    async def scenario() -> None:
        capabilities = frozenset({"jobs:submit", "jobs:read", "assets:read", "assets:write"})
        auth = StaticBearerAuthenticator(
            {scope: Principal(scope, {scope: capabilities}) for scope in ("a", "b")}
        )
        client, _library = await make_asset_client(tmp_path, authenticator=auth)
        try:
            a = {"Authorization": "Bearer a"}
            b = {"Authorization": "Bearer b"}
            assert (
                await client.post("/api/assets?scope=a", data=document, headers=a)
            ).status == 201
            graph = Graph({"s": GraphNode("test.saver.source_document", {})})
            for headers, scope, job_id, marker in ((a, "a", "own", 42), (b, "b", "other", -1)):
                body = submit_body(
                    graph,
                    scope=scope,
                    jobId=job_id,
                    cacheEnabled=False,
                    sourceDocument=digest_bytes(document),
                    exportSnapshot={"extraPnginfo": {"workflow": {"nodes": []}}},
                )
                accepted = await client.post("/api/jobs", json=body, headers=headers)
                assert accepted.status == 202, await accepted.text()
                status = await wait_terminal(client, job_id, headers=headers)
                assert status["state"] == "completed", status
                outputs = cast("dict[str, dict[str, dict[str, object]]]", status["outputs"])
                assert outputs["s"]["marker"]["value"] == marker
        finally:
            await client.close()

    run_scenario(scenario())
