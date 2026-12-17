"""Regressions for cross-machine boundaries, model routing, leases, and multi-pack service."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from async_scenarios import run_scenario
from dinkster_assets.integrity import digest_file_with_record
from dinkster_caches import MemoryLRUCache
from dinkster_engine import (
    Engine,
    ModelRouter,
    ModelRouteRule,
    classify_node_affinity,
    resolve_placement_plan,
)
from dinkster_graph import (
    PORTS_NODE_ID,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    RegionOutput,
    ResidentRoute,
    ResidentTopology,
    graph_from_wire,
    graph_to_wire,
    resolve_hierarchical_placement,
)
from dinkster_schema import Input, Node, NodeSchema, Output, TypeExpr
from dinkster_server.asset_stream import open_verified_sized
from dinkster_values import (
    CORE_INT,
    CORE_STRING,
    ResourcePins,
    TypeRegistry,
    register_core_types,
)
from dinkster_workers import (
    AssetSinkTarget,
    InProcessWorker,
    LeaseCapabilities,
    LeaseRequirements,
    ReleaseGuard,
    RemoteWorker,
    StaticEndpointProvider,
    StaticWorkerEntry,
    push_asset,
)
from dinkster_workers.service import run_service


def test_region_execution_target_wire_and_hierarchical_placement() -> None:
    inner = RegionNode(
        kind="repeat",
        body=Graph({"sampler": GraphNode("gpu.sample", {"x": Link(PORTS_NODE_ID, "x")})}),
        ports={"x": TypeExpr.concrete(CORE_INT)},
        inputs={"x": Link(PORTS_NODE_ID, "xs")},
        element_ports=("x",),
        outputs={"out": RegionOutput(Link("sampler", "y"))},
        execution_target="@cloud-h100",
    )
    outer = RegionNode(
        kind="repeat",
        body=Graph(
            {
                "inner": inner,
                "auto_child": RegionNode(
                    kind="repeat",
                    body=Graph({"cpu_op": GraphNode("cpu.op", {})}),
                    ports={"v": TypeExpr.concrete(CORE_INT)},
                    inputs={"v": [1]},
                    element_ports=("v",),
                    outputs={},
                    execution_target="auto",
                ),
            }
        ),
        ports={
            "xs": TypeExpr.list_of(TypeExpr.concrete(CORE_INT)),
            "n": TypeExpr.concrete(CORE_INT),
        },
        inputs={"xs": [1, 2], "n": 1},
        count_port="n",
        outputs={},
        execution_target="@lan-3090",
    )
    graph = Graph({"outer": outer})
    round_tripped = graph_from_wire(graph_to_wire(graph))
    rt_outer = round_tripped.nodes["outer"]
    assert isinstance(rt_outer, RegionNode)
    assert rt_outer.execution_target == "@lan-3090"

    assert (
        resolve_hierarchical_placement({}, "outer[0]/inner[1]/sampler", round_tripped)
        == "cloud-h100"
    )
    assert resolve_hierarchical_placement({}, "outer[0]/other", round_tripped) == "lan-3090"
    # Inner 'auto' explicitly clears outer region pinning:
    assert (
        resolve_hierarchical_placement({}, "outer[0]/auto_child[0]/cpu_op", round_tripped) is None
    )
    # Explicit hierarchical hints override region defaults at deeper paths:
    hints = {"outer": "lan-3090", "outer/inner": "@burst-l40s"}
    assert resolve_hierarchical_placement(hints, "outer[2]/inner[0]/sampler") == "burst-l40s"


def test_cross_machine_boundary_blocks_resident_models_and_keeps_unplaced_producer_routes() -> None:
    schemas = {
        "load.ckpt": NodeSchema(
            node_type="load.ckpt",
            body=(
                Output("MODEL", TypeExpr.concrete("MODEL")),
                Output("LATENT", TypeExpr.concrete("LATENT")),
            ),
        ),
        "gpu.sample": NodeSchema(
            node_type="gpu.sample",
            body=(
                Input("model", TypeExpr.concrete("MODEL")),
                Input("latent", TypeExpr.concrete("LATENT")),
                Output("LATENT", TypeExpr.concrete("LATENT")),
            ),
            occupies=("gpu",),
        ),
    }
    topology = ResidentTopology(
        types=frozenset({"MODEL"}),
        routes={
            "load.ckpt": (
                ResidentRoute(process="local:fp", pack="models", worker="local"),
                ResidentRoute(process="remote:gpu1", pack="models", worker="gpu1"),
            ),
            "gpu.sample": (
                ResidentRoute(process="local:fp", pack="sampling", worker="local"),
                ResidentRoute(process="remote:gpu1", pack="sampling", worker="gpu1"),
            ),
        },
    )

    # 1. Unplaced producer + remote-placed consumer co-locate cleanly (no routes[:1] truncation!).
    colocated = Graph(
        {
            "loader": GraphNode("load.ckpt"),
            "sampler": GraphNode(
                "gpu.sample",
                {"model": Link("loader", "MODEL"), "latent": Link("loader", "LATENT")},
            ),
        }
    )
    diags = topology.validate(
        colocated,
        schemas,
        placement=lambda path: "gpu1" if path == "sampler" else None,
    )
    assert diags == []

    # 2. Explicit cross-machine MODEL wire across region wall is rejected statically.
    bad_cross = Graph(
        {
            "loader": GraphNode("load.ckpt"),
            "remote_region": RegionNode(
                kind="repeat",
                body=Graph(
                    {
                        "sampler": GraphNode(
                            "gpu.sample",
                            {
                                "model": Link(PORTS_NODE_ID, "m"),
                                "latent": Link(PORTS_NODE_ID, "l"),
                            },
                        )
                    }
                ),
                ports={
                    "m": TypeExpr.concrete("MODEL"),
                    "l": TypeExpr.concrete("LATENT"),
                    "n": TypeExpr.concrete(CORE_INT),
                },
                inputs={"m": Link("loader", "MODEL"), "l": Link("loader", "LATENT"), "n": 1},
                count_port="n",
                outputs={"out": RegionOutput(Link("sampler", "LATENT"), "last")},
                execution_target="@gpu1",
            ),
        }
    )
    cross_diags = topology.validate(
        bad_cross,
        schemas,
        placement=lambda path: "local" if path == "loader" else None,
    )
    assert len(cross_diags) == 1
    assert cross_diags[0].code == "cross-machine-resident-boundary"
    assert "MODEL" in cross_diags[0].message


def test_compute_affinity_pure_cpu_fastpath_and_anti_ping_pong_model_routing() -> None:
    schemas = {
        "video.load": NodeSchema(
            node_type="video.load",
            body=(
                Input("file", TypeExpr.concrete("ASSET")),
                Output("VIDEO", TypeExpr.concrete("VIDEO")),
            ),
        ),
        "image.crop": NodeSchema(
            node_type="image.crop",
            body=(
                Input("video", TypeExpr.concrete("VIDEO")),
                Output("VIDEO", TypeExpr.concrete("VIDEO")),
            ),
        ),
        "video.save": NodeSchema(
            node_type="video.save",
            body=(Input("video", TypeExpr.concrete("VIDEO")),),
            output_node=True,
        ),
        "ckpt.load": NodeSchema(
            node_type="ckpt.load",
            body=(
                Input("ckpt", TypeExpr.concrete("ASSET")),
                Output("MODEL", TypeExpr.concrete("MODEL")),
                Output("VAE", TypeExpr.concrete("VAE")),
            ),
            occupies=("gpu",),
        ),
        "vae.decode": NodeSchema(
            node_type="vae.decode",
            body=(
                Input("vae", TypeExpr.concrete("VAE")),
                Input("samples", TypeExpr.concrete("LATENT")),
                Output("IMAGE", TypeExpr.concrete("IMAGE")),
            ),
            occupies=("gpu",),
        ),
        "image.blur": NodeSchema(
            node_type="image.blur",
            body=(
                Input("image", TypeExpr.concrete("IMAGE")),
                Output("IMAGE", TypeExpr.concrete("IMAGE")),
            ),
        ),
        "vae.encode": NodeSchema(
            node_type="vae.encode",
            body=(
                Input("vae", TypeExpr.concrete("VAE")),
                Input("pixels", TypeExpr.concrete("IMAGE")),
                Output("LATENT", TypeExpr.concrete("LATENT")),
            ),
            occupies=("gpu",),
        ),
        "image.save": NodeSchema(
            node_type="image.save",
            body=(Input("image", TypeExpr.concrete("IMAGE")),),
            output_node=True,
        ),
    }
    assert classify_node_affinity(schemas["video.load"]) == "cpu_or_io"
    assert classify_node_affinity(schemas["image.crop"]) == "data_local"
    assert classify_node_affinity(schemas["video.save"]) == "cpu_or_io"
    assert classify_node_affinity(schemas["vae.decode"]) == "requires_gpu"
    assert classify_node_affinity(schemas["image.blur"]) == "data_local"

    # 1. Pure-CPU Fast Path: 0 GPU leases!
    cpu_graph = Graph(
        {
            "load": GraphNode("video.load", {"file": {"digest": "blake3:" + "a" * 64}}),
            "crop": GraphNode("image.crop", {"video": Link("load", "VIDEO")}),
            "save": GraphNode("video.save", {"video": Link("crop", "VIDEO")}),
        }
    )
    cpu_plan = resolve_placement_plan(cpu_graph, schemas)
    assert cpu_plan.gpu_units == ()
    assert cpu_plan.required_targets == frozenset()

    # 2. ModelRouter + Anti-Ping-Pong Coalescing: sandwiched image.blur stays on @cloud-a100!
    flux_digest = "blake3:" + "f" * 64
    router = ModelRouter(
        rules=(
            ModelRouteRule(target="@cloud-a100", family="flux"),
            ModelRouteRule(target="@cloud-l4", family="sd15"),
        ),
        default_gpu_target="local",
    )
    hybrid_graph = Graph(
        {
            "ckpt": GraphNode(
                "ckpt.load",
                {"ckpt": {"digest": flux_digest, "name": "flux1-dev.safetensors", "size": 24_000}},
            ),
            "dec1": GraphNode(
                "vae.decode",
                {"vae": Link("ckpt", "VAE"), "samples": {"dummy": 1}},
            ),
            "blur": GraphNode("image.blur", {"image": Link("dec1", "IMAGE")}),
            "enc": GraphNode(
                "vae.encode",
                {"vae": Link("ckpt", "VAE"), "pixels": Link("blur", "IMAGE")},
            ),
            "dec2": GraphNode(
                "vae.decode",
                {"vae": Link("ckpt", "VAE"), "samples": Link("enc", "LATENT")},
            ),
            "save": GraphNode("image.save", {"image": Link("dec2", "IMAGE")}),
        }
    )
    plan = resolve_placement_plan(hybrid_graph, schemas, model_router=router)
    assert plan.required_targets == frozenset({"cloud-a100"})
    for gpu_or_sandwiched in ("ckpt", "dec1", "blur", "enc", "dec2"):
        assert plan.worker_for(gpu_or_sandwiched) == "cloud-a100"
    assert plan.worker_for("save") is None


def test_worker_endpoint_provider_lease_and_direct_asset_sink_push(tmp_path: Path) -> None:
    class EchoNode(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.echo",
                body=(
                    Input("msg", TypeExpr.concrete(CORE_STRING)),
                    Output("out", TypeExpr.concrete(CORE_STRING)),
                ),
            )

        @classmethod
        def execute(cls, *, msg: str) -> Mapping[str, object]:
            return cls.outputs(out=msg.upper())

    received_uploads: list[tuple[str, bytes, str]] = []

    class SinkHandler(BaseHTTPRequestHandler):
        def do_PUT(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            received_uploads.append(
                (self.path, body, self.headers.get("X-Dinkster-Asset-Digest", ""))
            )
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    async def scenario() -> None:
        reg = TypeRegistry()
        register_core_types(reg)
        worker = InProcessWorker({"test.echo": EchoNode}, reg)
        provider = StaticEndpointProvider(
            [
                StaticWorkerEntry(
                    name="a100-pool",
                    worker=worker,
                    capabilities=LeaseCapabilities(
                        gpu_count=2,
                        vram_bytes=80 * 1024**3,
                        supported_packs=("dinkster-models", "dinkster-sampling"),
                        gpu_class="A100-80GB",
                    ),
                )
            ]
        )
        reqs = LeaseRequirements(
            target="@a100-pool",
            min_gpus=2,
            min_vram_bytes=40 * 1024**3,
            required_packs=("dinkster-models",),
        )
        await provider.prepare_lease(reqs, ("blake3:" + "1" * 64,))
        assert len(provider.prepared_hints) == 1
        lease = await provider.acquire_lease(reqs)
        from dinkster_protocol import Invocation

        inv = Invocation(
            invocation_id="inv-1",
            node_id="n1",
            node_type="test.echo",
            inputs={"msg": reg.wrap(CORE_STRING, "cloud")},
            effective_schema=EchoNode.schema(),
        )
        res = await lease.invoke(inv)
        assert res.outputs is not None
        assert res.outputs["out"].resolve() == "CLOUD"
        usage = await lease.release()
        assert lease.released
        assert usage.gpu_count == 2
        assert usage.gpu_class == "A100-80GB"
        assert usage.compute_ms >= 0.0

    run_scenario(scenario())

    artifact = tmp_path / "out.bin"
    artifact.write_bytes(b"rendered-video-bytes" * 64)
    digest, record = digest_file_with_record(artifact)
    server = HTTPServer(("127.0.0.1", 0), SinkHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        sink = AssetSinkTarget(
            url=f"http://127.0.0.1:{server.server_port}/upload/out.bin",
            method="PUT",
            headers={"Authorization": "Bearer presigned"},
        )
        pushed = push_asset(artifact, digest, sink)
        assert pushed == artifact.stat().st_size
        assert len(received_uploads) == 1
        assert received_uploads[0][0] == "/upload/out.bin"
        assert received_uploads[0][1] == artifact.read_bytes()
        assert received_uploads[0][2] == digest
    finally:
        server.shutdown()
        server.server_close()

    # Also verify zero-rehash open_verified_sized when verification record is supplied:
    async def verify_no_rehash() -> None:
        with patch("dinkster_assets.integrity._hash_handle") as mocked_hash:
            handle, size = await open_verified_sized(artifact, digest, record=record)
            with handle:
                assert size == artifact.stat().st_size
                assert handle.read(14) == b"rendered-video"
            mocked_hash.assert_not_called()

    run_scenario(verify_no_rehash())


def test_multipack_remote_service_group_and_remote_soft_handles(tmp_path: Path) -> None:
    pack_a = tmp_path / "pack_a"
    pack_b = tmp_path / "pack_b"
    pack_a.mkdir()
    pack_b.mkdir()
    (pack_a / "dinkster-pack.toml").write_text(
        '[pack]\nname = "t5pack-a"\npublisher = "dinkster"\n'
        'namespaces = ["t5a"]\ntype-namespaces = ["t5a"]\n\n[pack.entry]\n'
        'nodes = "t5a_mod:NODES"\ntypes = "t5a_mod:register_types"\n'
        'reservations = "t5a_mod:plan"\nconsumers = "memorypack_nodes:memory_consumers"\n',
        encoding="utf-8",
    )
    (pack_a / "t5a_mod.py").write_text(
        "from dinkster_schema import Node, NodeSchema, Output, TypeExpr\n"
        "from dinkster_values import TypeRegistry\n\n"
        "def plan(invocation):\n"
        "    assert invocation.node_type == 't5a.produce'\n"
        "    return ()\n\n"
        "def register_types(reg: TypeRegistry) -> None:\n"
        "    reg.register(\n"
        "        't5a.IMAGE',\n"
        "        encode=lambda b: b,\n"
        "        decode=lambda b: b,\n"
        "        meta=lambda b: {'storage_bytes': len(b)},\n"
        "    )\n\n"
        "class ProduceBulk(Node):\n"
        "    @classmethod\n"
        "    def define_schema(cls) -> NodeSchema:\n"
        "        return NodeSchema(\n"
        "            node_type='t5a.produce',\n"
        "            body=(Output('blob', TypeExpr.concrete('t5a.IMAGE')),),\n"
        "        )\n"
        "    @classmethod\n"
        "    def execute(cls):\n"
        "        return cls.outputs(blob=b'X' * 131072)\n\n"
        "NODES = [ProduceBulk]\n",
        encoding="utf-8",
    )
    (pack_b / "dinkster-pack.toml").write_text(
        '[pack]\nname = "t5pack-b"\npublisher = "dinkster"\n'
        'namespaces = ["t5b"]\n\n[pack.entry]\nnodes = "t5b_mod:NODES"\n'
        'reservations = "t5b_mod:plan"\nconsumers = "memorypack_nodes:memory_consumers"\n',
        encoding="utf-8",
    )
    (pack_b / "t5b_mod.py").write_text(
        "from dinkster_schema import Input, Node, NodeSchema, Output, TypeExpr\n"
        "from dinkster_values import CORE_INT\n\n"
        "planned = []\n"
        "def plan(invocation):\n"
        "    planned.append(invocation.node_type)\n"
        "    return ()\n\n"
        "class ConsumeBulk(Node):\n"
        "    @classmethod\n"
        "    def define_schema(cls) -> NodeSchema:\n"
        "        return NodeSchema(\n"
        "            node_type='t5b.consume',\n"
        "            body=(\n"
        "                Input('blob', TypeExpr.concrete('t5a.IMAGE')),\n"
        "                Output('n', TypeExpr.concrete(CORE_INT)),\n"
        "            ),\n"
        "        )\n"
        "    @classmethod\n"
        "    def execute(cls, *, blob: bytes):\n"
        "        assert planned == ['t5b.consume']\n"
        "        return cls.outputs(n=len(blob))\n\n"
        "NODES = [ConsumeBulk]\n",
        encoding="utf-8",
    )

    async def scenario() -> None:
        token = "test-secret-remote-token-0123456789"
        # Find an ephemeral port and run_service in-process on a background task
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        service_task = asyncio.create_task(
            run_service(
                "127.0.0.1",
                port,
                [str(pack_a / "dinkster-pack.toml"), str(pack_b / "dinkster-pack.toml")],
                token.encode("utf-8"),
                group_name="gpu-bundle",
            )
        )
        try:
            # Wait briefly for service socket to bind
            for _ in range(50):
                if service_task.done():
                    service_task.result()
                try:
                    r, w = await asyncio.open_connection("127.0.0.1", port)
                    w.close()
                    await w.wait_closed()
                    break
                except OSError:
                    await asyncio.sleep(0.02)

            reg = TypeRegistry()
            register_core_types(reg)
            transports_seen: list[str] = []
            remote = RemoteWorker(
                "127.0.0.1",
                port,
                token,
                reg,
                name="gpu-bundle",
                soft_handles=True,
                on_diagnostic=lambda d: transports_seen.extend(
                    e.transport for e in (*d.inputs, *d.outputs)
                ),
            )
            await remote.start()
            try:
                assert remote.pack == "gpu-bundle"
                assert remote.lease_capabilities.supported_packs == ("t5pack-a", "t5pack-b")
                assert set(remote.schemas) == {"t5a.produce", "t5b.consume"}
                engine = Engine(
                    schemas=dict(remote.schemas),
                    registry=reg,
                    worker=remote,
                    cache=MemoryLRUCache(),
                )
                g = Graph(
                    {
                        "p": GraphNode("t5a.produce"),
                        "c": GraphNode("t5b.consume", {"blob": Link("p", "blob")}),
                    }
                )
                result = await engine.run(g, ["c"])
                assert result.outputs["c"]["n"].resolve() == 131072
                # Intermediate 128 KiB output stayed on the remote daemon as a soft handle!
                assert "handle" in transports_seen
                assert remote.last_execution_usage.compute_ms > 0.0
                instance = remote.instance_token
                assert instance is not None
                release = await remote.full_release(
                    "group", instance, release_guard=ReleaseGuard(ResourcePins(), ())
                )
                assert [item["consumer"] for item in release.consumers] == [
                    "models",
                    "zero-cost",
                    "t5pack-b:zero-cost",
                ]
            finally:
                await remote.close()
        finally:
            service_task.cancel()
            await asyncio.gather(service_task, return_exceptions=True)

    run_scenario(scenario())
