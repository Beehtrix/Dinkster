"""Regression tests for soft-resident worker handles, cache budgets,
deterministic resident model fingerprints, and loop/region caching."""

from __future__ import annotations

import asyncio
import gc
import weakref
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from async_scenarios import run_scenario
from dinkster_caches import (
    DiskCacheStore,
    DiskCAS,
    LayeredCache,
    MemoryLRUCache,
    use_transient_cache_writes,
)
from dinkster_engine import Engine, EventListener
from dinkster_graph import (
    PORTS_NODE_ID,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    RegionOutput,
    graph_to_wire,
)
from dinkster_inference_wire import (
    CONDITIONING_TYPE_ID,
    register_inference_types,
)
from dinkster_inference_wire.conditioning import (
    ConditioningChannel,
    ConditioningRecord,
    ConditioningSet,
    PayloadDescriptor,
    PayloadReference,
)
from dinkster_inference_wire.conditioning_wire import (
    ConditioningWireError,
    PayloadBinding,
    decode_conditioning_carrier,
    encode_conditioning_carrier,
    make_conditioning_carrier,
)
from dinkster_inference_wire.media_wire import register_media_types
from dinkster_library.produced_scratch import (
    ProducedScratchLease,
    claim_inactive_produced_scratch,
)
from dinkster_memory import PressureSignal
from dinkster_memory.resident import ResidentPool
from dinkster_protocol import Invocation
from dinkster_schema import (
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    build_node_types,
    build_schemas,
)
from dinkster_server import create_app
from dinkster_values import (
    COST_META_KEY,
    IMAGE_COMPACT_MAGIC,
    IMAGE_TYPE,
    LATENT_TYPE,
    MASK_TYPE,
    TRANSPORT_NETWORK_COMPACT,
    EncodedLatentTensor,
    EncodedPayload,
    TypeRegistry,
    annotate_mask,
    decode_image_array,
    decode_latent,
    encode_image_array,
    encode_image_array_compact,
    encode_latent,
    image_array_fingerprint,
    image_array_meta,
    latent_storage_meta,
    prepare_image_array_encoding,
    prepare_latent_encoding,
    register_core_types,
    register_resident_type,
    stable_hash,
    validate_image_encoded,
    validate_latent_encoded_buffer,
)
from dinkster_workers import (
    BoundaryDiagnostic,
    GroupIsolatedWorker,
    InProcessWorker,
    IsolatedWorker,
)
from dinkster_workers.boundary import ValueCodec, WorkerHandleStore

TESTS_DIR = Path(__file__).resolve().parent


def test_latent_v2_binary_codec_and_storage_cost_meta() -> None:
    tensor = EncodedLatentTensor("float32", (2, 4, 32, 32), b"\x01\x02\x03\x04" * (2 * 4 * 32 * 32))
    payload = {"samples": tensor, "batch_index": [0, 1]}
    encoded = encode_latent(payload)
    encoding = prepare_latent_encoding(payload)
    buf = bytearray(encoding.size)
    with memoryview(buf) as view:
        assert encoding.write(view) == encoding.size
        validate_latent_encoded_buffer(view, {})
    assert bytes(buf) == encoded
    decoded = cast("dict[str, object]", decode_latent(encoded))
    assert decoded["samples"] == tensor
    assert decoded["batch_index"] == [0, 1]

    meta = latent_storage_meta(payload)
    expected_bytes = 2 * 4 * 32 * 32 * 4
    assert meta["storage_bytes"] == expected_bytes
    assert meta[COST_META_KEY] == {"ram": expected_bytes}


@pytest.mark.parametrize("persistent", [False, True])
def test_retained_latent_send_checks_the_current_body(tmp_path: Path, persistent: bool) -> None:
    registry = TypeRegistry()
    register_media_types(registry)
    samples = np.ones((1, 4, 8, 8), dtype=np.float32)
    latent = {"samples": samples}
    value = registry.wrap(LATENT_TYPE, latent)
    codec = ValueCodec(registry, use_shm=False, cas_threshold=1, value_store=DiskCAS(tmp_path))
    codec.enable_cas()
    if persistent:
        codec.enable_persistent_cas()
    blobs: list[bytes] = []
    first, _ = codec.encode(value, blobs, [])
    original = codec.take_pending_store_blobs()[0][1] if persistent else blobs[-1]
    blobs.clear()
    repeat, stat = codec.encode(value, blobs, [])
    assert stat.reused and len(blobs) == 1
    digest = cast(dict[str, object], first["payload"])["digest"]
    assert cast(dict[str, object], repeat["payload"])["digest"] == digest
    if persistent:
        assert codec.take_pending_store_blobs()[0][1] is original

    # Same object and fingerprint, different live storage contents.
    samples.flat[-1] = 7
    changed, stat = codec.encode(value, blobs, [])
    assert not stat.reused
    assert cast(dict[str, object], changed["payload"])["digest"] != digest
    current = codec.take_pending_store_blobs()[0][1] if persistent else blobs[-1]
    assert current == encode_latent(latent) and current != original


def test_conditioning_cost_meta_and_compact_image_profile() -> None:
    registry = TypeRegistry()
    register_core_types(registry)
    register_inference_types(registry)

    raw_cond = np.zeros((1, 77, 64), dtype=np.float32)
    cond_set = ConditioningSet(
        (
            ConditioningRecord(
                (
                    (
                        ConditioningChannel.TEXT,
                        PayloadDescriptor(PayloadReference("p0"), (1, 77, 64), "F32", "clip-l"),
                    ),
                )
            ),
        )
    )
    carrier = make_conditioning_carrier(
        cond_set,
        (PayloadBinding("p0", (1, 77, 64), "F32", "clip-l", raw_cond.tobytes()),),
    )
    encoded_cond = encode_conditioning_carrier(carrier)

    class EncodeText(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.encode_text",
                body=(Output("text", TypeExpr.concrete(CONDITIONING_TYPE_ID)),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(text=carrier)

    engine = Engine(
        schemas=build_schemas([EncodeText]),
        registry=registry,
        worker=InProcessWorker(build_node_types([EncodeText]), registry),
        cache=MemoryLRUCache(),
    )
    graph = Graph(nodes={"encode": GraphNode("test.encode_text", {})})
    wrapped_cond = asyncio.run(engine.run(graph, ["encode"])).outputs["encode"]["text"]
    assert wrapped_cond.fingerprint == registry.wrap(CONDITIONING_TYPE_ID, carrier).fingerprint
    assert wrapped_cond.fingerprint == stable_hash([encoded_cond])
    cost = cast("Mapping[str, int]", wrapped_cond.meta.get(COST_META_KEY))
    assert cost["ram"] == len(encoded_cond)
    assert len(encoded_cond) >= raw_cond.nbytes
    decoded = decode_conditioning_carrier(encoded_cond)
    assert decoded == carrier
    binding = weakref.ref(decoded.bindings[0])
    del decoded
    gc.collect()
    assert binding() is None
    with pytest.raises(ConditioningWireError, match="content-id-mismatch"):
        decode_conditioning_carrier(encoded_cond[:-1] + b"\x01")

    img = np.ones((1, 128, 128, 3), dtype=np.float32) * 0.25
    raw_img = encode_image_array(img)
    compact_img = encode_image_array_compact(img)
    assert compact_img.startswith(IMAGE_COMPACT_MAGIC)
    assert len(compact_img) < len(raw_img)
    meta = image_array_meta(img)
    validate_image_encoded(compact_img, meta)
    roundtripped = cast("np.ndarray", decode_image_array(compact_img))
    assert np.allclose(roundtripped, img)

    sender = ValueCodec(
        registry,
        use_shm=False,
        accept_shm=False,
        transport_profile=TRANSPORT_NETWORK_COMPACT,
    )
    receiver = ValueCodec(registry, use_shm=False, accept_shm=False)
    blobs: list[bytes] = []
    wire, stat = sender.encode(registry.wrap(IMAGE_TYPE, img), blobs, [])
    assert stat.size_bytes == len(compact_img)
    decoded_val, _ = receiver.decode(wire, blobs, [])
    assert np.allclose(cast("np.ndarray", decoded_val.resolve()), img)


def test_compact_mask_limit_includes_header_and_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    from dinkster_values import image_codec

    registry = TypeRegistry()
    register_inference_types(registry)
    mask = annotate_mask(np.ones((2, 64, 64), dtype=np.float32), interpretation="categorical")
    value = registry.wrap(MASK_TYPE, mask)
    raw = encode_image_array(mask)
    monkeypatch.setattr(image_codec, "_COMPACT_MAX_BYTES", len(raw))
    compact = encode_image_array_compact(mask)
    assert compact.startswith(IMAGE_COMPACT_MAGIC)
    validate_image_encoded(compact, value.meta.codec_entries)
    with pytest.raises(ValueError, match="length mismatch"):
        validate_image_encoded(compact + b"extra", {})

    monkeypatch.setattr(image_codec, "_COMPACT_MAX_BYTES", len(raw) - 1)
    with pytest.raises(ValueError, match="decompression limit"):
        validate_image_encoded(compact, {})
    sender = ValueCodec(
        registry, use_shm=False, transport_profile=TRANSPORT_NETWORK_COMPACT, cas_threshold=1
    )
    receiver = ValueCodec(registry, use_shm=False)
    sender.enable_cas()
    receiver.enable_cas()
    for expected_blobs in ([raw], []):
        blobs: list[bytes] = []
        wire, _ = sender.encode(value, blobs, [])
        assert blobs[1:] == expected_blobs
        received, _ = receiver.decode(wire, blobs, [])
        assert registry.wrap(MASK_TYPE, received.resolve()).fingerprint == value.fingerprint


def test_disk_cas_stat_fastpath_and_produced_scratch_owner_lock_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cas = DiskCAS(tmp_path / "cas")
    data = b"cas-payload-" * 512
    digest1 = cas.put(data)

    import dinkster_caches.cas as cas_mod
    from dinkster_assets import digest_file as orig_digest_file

    readback_calls = 0

    def counting_digest_file(path: Path) -> str:
        nonlocal readback_calls
        readback_calls += 1
        return orig_digest_file(path)

    monkeypatch.setattr(cas_mod, "digest_file", counting_digest_file)
    assert cas.put(data) == digest1
    assert readback_calls == 0

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    lease = ProducedScratchLease(scratch)
    lease_dir = tmp_path / ".leases" / "scratch"
    assert list(lease_dir.glob("owner-*.lock"))
    lease.close()
    assert list(lease_dir.glob("owner-*.lock")) == []
    with claim_inactive_produced_scratch(scratch) as claimed:
        assert claimed is not None


def test_deterministic_resident_fingerprint_preserves_downstream_disk_cache(
    tmp_path: Path,
) -> None:
    class FakeModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

    load_calls = 0
    sample_calls = 0

    class LoadModel(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.load_model",
                body=(
                    Input("ckpt", TypeExpr.concrete("STRING")),
                    Output("model", TypeExpr.concrete("test.MODEL")),
                ),
            )

        @classmethod
        def execute(cls, ckpt: str) -> Mapping[str, object]:
            nonlocal load_calls
            load_calls += 1
            return cls.outputs(model=FakeModel(ckpt))

    class SampleWithModel(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.sample",
                body=(
                    Input("model", TypeExpr.concrete("test.MODEL")),
                    Input("seed", TypeExpr.concrete("INT")),
                    Output("out", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        def execute(cls, model: FakeModel, seed: int) -> Mapping[str, object]:
            nonlocal sample_calls
            sample_calls += 1
            return cls.outputs(out=f"{model.tag}:{seed}")

    nodes = [LoadModel, SampleWithModel]
    disk_root = tmp_path / "disk_cache"
    graph = Graph(
        nodes={
            "load": GraphNode("test.load_model", {"ckpt": "flux-dev.safetensors"}),
            "sample": GraphNode("test.sample", {"model": Link("load", "model"), "seed": 42}),
        }
    )

    async def run_in_fresh_lifetime() -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        pool = ResidentPool()
        registry = TypeRegistry()
        register_core_types(registry)
        register_resident_type(registry, "test.MODEL", table=pool)
        cache = LayeredCache(
            MemoryLRUCache(max_entries=32),
            DiskCacheStore(disk_root, registry),
        )
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=cache,
        )
        res = await engine.run(graph, ["sample"])
        await cache.flush()
        return (
            cast("str", res.outputs["sample"]["out"].resolve()),
            res.executed,
            res.cached,
        )

    async def scenario() -> None:
        out1, exec1, cached1 = await run_in_fresh_lifetime()
        assert out1 == "flux-dev.safetensors:42"
        assert set(exec1) == {"load", "sample"}
        assert cached1 == ()
        assert load_calls == 1
        assert sample_calls == 1

        # Second lifetime: resident pool is empty so LoadModel re-runs,
        # producing the exact same deterministic resident:det-* fingerprint,
        # which lets SampleWithModel hit DiskCacheStore without re-sampling!
        out2, exec2, cached2 = await run_in_fresh_lifetime()
        assert out2 == "flux-dev.safetensors:42"
        assert exec2 == ("load",)
        assert cached2 == ("sample",)
        assert load_calls == 2
        assert sample_calls == 1

    run_scenario(scenario())


def test_loop_invariant_caching_list_edit_survival_and_transient_disk_suppression(
    tmp_path: Path,
) -> None:
    invariant_calls: list[str] = []
    step_calls: list[tuple[int, int]] = []
    map_calls: list[str] = []

    class InvariantPrep(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.prep",
                body=(
                    Input("prompt", TypeExpr.concrete("STRING")),
                    Output("encoded", TypeExpr.concrete("INT")),
                ),
            )

        @classmethod
        def execute(cls, prompt: str) -> Mapping[str, object]:
            invariant_calls.append(prompt)
            return cls.outputs(encoded=len(prompt))

    class FoldStep(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.step",
                body=(
                    Input("acc", TypeExpr.concrete("INT")),
                    Input("delta", TypeExpr.concrete("INT")),
                    Output("next_acc", TypeExpr.concrete("INT")),
                ),
            )

        @classmethod
        def execute(cls, acc: int, delta: int) -> Mapping[str, object]:
            step_calls.append((acc, delta))
            return cls.outputs(next_acc=acc + delta)

    class MapItem(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.map_item",
                body=(
                    Input("item", TypeExpr.concrete("STRING")),
                    Output("upper", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        def execute(cls, item: str) -> Mapping[str, object]:
            map_calls.append(item)
            return cls.outputs(upper=item.upper())

    nodes = [InvariantPrep, FoldStep, MapItem]

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        disk = DiskCacheStore(tmp_path / "loop_disk", registry)
        mem = MemoryLRUCache(max_entries=128)
        cache = LayeredCache(mem, disk)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=cache,
        )

        # 1. Stateful repeat loop: InvariantPrep executes ONCE across 5 iterations,
        # and FoldStep's 5 transient carried states stay in RAM without writing 5 disk manifests!
        loop_region = RegionNode(
            kind="repeat",
            body=Graph(
                nodes={
                    "prep": GraphNode("test.prep", {"prompt": Link(PORTS_NODE_ID, "prompt")}),
                    "step": GraphNode(
                        "test.step",
                        {
                            "acc": Link(PORTS_NODE_ID, "acc"),
                            "delta": Link("prep", "encoded"),
                        },
                    ),
                }
            ),
            ports={
                "prompt": TypeExpr.concrete("STRING"),
                "acc": TypeExpr.concrete("INT"),
                "count": TypeExpr.concrete("INT"),
            },
            inputs={"prompt": "hello", "acc": 0, "count": 5},
            state_ports=("acc",),
            count_port="count",
            outputs={"acc": RegionOutput(Link("step", "next_acc"), mode="state")},
        )
        res = await engine.run(Graph(nodes={"loop": loop_region}), ["loop"])
        assert res.outputs["loop"]["acc"].resolve() == 25
        assert invariant_calls == ["hello"]
        assert len(step_calls) == 5
        # Only loop-invariant "prep" persisted to disk (1 manifest, not 6)!
        await cache.flush()
        manifests = list((tmp_path / "loop_disk" / "entries").glob("*.json"))
        assert len(manifests) == 1

        # 2. List-insert survival in map region: [a, b, c] -> [x, a, b, c] runs ONLY "x"!
        def make_map(items: list[str]) -> Graph:
            return Graph(
                nodes={
                    "m": RegionNode(
                        kind="repeat",
                        body=Graph(
                            nodes={
                                "work": GraphNode(
                                    "test.map_item", {"item": Link(PORTS_NODE_ID, "item")}
                                )
                            }
                        ),
                        ports={"item": TypeExpr.concrete("STRING")},
                        inputs={"item": items},
                        element_ports=("item",),
                        outputs={"out": RegionOutput(Link("work", "upper"))},
                    )
                }
            )

        r1 = await engine.run(make_map(["a", "b", "c"]), ["m"])
        assert r1.outputs["m"]["out"].resolve() == ["A", "B", "C"]
        assert sorted(map_calls) == ["a", "b", "c"]
        map_calls.clear()

        r2 = await engine.run(make_map(["x", "a", "b", "c"]), ["m"])
        assert r2.outputs["m"]["out"].resolve() == ["X", "A", "B", "C"]
        assert map_calls == ["x"]

        # 3. Direct transient write context suppresses DiskCacheStore writes.
        with use_transient_cache_writes(True):
            await cache.put("transient-key", {"v": registry.wrap("INT", 99)})
        await cache.flush()
        assert await mem.get("transient-key") is not None
        assert await disk.get("transient-key") is None

    run_scenario(scenario())


ISO_PACK_SOURCE = """
from collections.abc import Mapping
import numpy as np
from dinkster_schema import Input, Node, NodeSchema, Output, TypeExpr
from dinkster_values import (
    TypeRegistry,
    decode_image_array,
    encode_image_array,
    image_array_fingerprint,
    image_array_meta,
    prepare_image_array_encoding,
    validate_image_encoded,
)

ISO_IMAGE = "testiso.IMAGE"

def register_types(registry: TypeRegistry) -> None:
    registry.register(
        ISO_IMAGE,
        encode=encode_image_array,
        decode=decode_image_array,
        fingerprint=image_array_fingerprint(ISO_IMAGE),
        meta=image_array_meta,
        prepare_buffer_encoding=prepare_image_array_encoding,
        validate_encoded=validate_image_encoded,
    )

class MakeLargeImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="testiso.make_image",
            body=(
                Input("fill", TypeExpr.concrete("FLOAT")),
                Output("image", TypeExpr.concrete(ISO_IMAGE)),
            ),
        )

    @classmethod
    def execute(cls, fill: float) -> Mapping[str, object]:
        arr = np.full((1, 96, 96, 3), fill, dtype=np.float32)
        return cls.outputs(image=arr)

class InvertLargeImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="testiso.invert_image",
            body=(
                Input("image", TypeExpr.concrete(ISO_IMAGE)),
                Output("image", TypeExpr.concrete(ISO_IMAGE)),
            ),
        )

    @classmethod
    def execute(cls, image: object) -> Mapping[str, object]:
        arr = np.asarray(image, dtype=np.float32)
        return cls.outputs(image=1.0 - arr)

class MeanImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="testiso.mean_image",
            body=(
                Input("image", TypeExpr.concrete(ISO_IMAGE)),
                Output("mean", TypeExpr.concrete("FLOAT")),
            ),
        )

    @classmethod
    def execute(cls, image: object) -> Mapping[str, object]:
        arr = np.asarray(image, dtype=np.float32)
        return cls.outputs(mean=float(arr.mean()))

class ForwardImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="testiso.forward_image",
            body=(
                Input("image", TypeExpr.concrete(ISO_IMAGE)),
                Output("image", TypeExpr.concrete(ISO_IMAGE)),
            ),
        )

    @classmethod
    def execute(cls, image: object) -> Mapping[str, object]:
        return cls.outputs(image=image)

NODES = [MakeLargeImage, InvertLargeImage, MeanImage, ForwardImage]
"""


ISO_CONSUMER_PACK_SOURCE = """
from collections.abc import Mapping
import numpy as np
from dinkster_schema import Input, Node, NodeSchema, Output, TypeExpr

class MeanImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="testuse.mean_image",
            body=(
                Input("image", TypeExpr.concrete("testiso.IMAGE")),
                Output("mean", TypeExpr.concrete("FLOAT")),
            ),
        )

    @classmethod
    def execute(cls, image: object) -> Mapping[str, object]:
        arr = np.asarray(image, dtype=np.float32)
        return cls.outputs(mean=float(arr.mean()))

NODES = [MeanImage]
"""


def write_iso_pack(root: Path, name: str, source: str = ISO_PACK_SOURCE) -> Path:
    # Grouped packs share one interpreter, so each pack needs its own module name.
    module = f"{name}_nodes"
    root.mkdir()
    (root / f"{module}.py").write_text(source, encoding="utf-8")
    types = f'types = "{module}:register_types"\n' if "def register_types" in source else ""
    manifest = root / "dinkster-pack.toml"
    manifest.write_text(
        f'[pack]\nname = "{name}"\n\n[pack.entry]\nnodes = "{module}:NODES"\n{types}',
        encoding="utf-8",
    )
    return manifest


def iso_registry() -> TypeRegistry:
    registry = TypeRegistry()
    register_core_types(registry)
    registry.register(
        "testiso.IMAGE",
        encode=encode_image_array,
        decode=decode_image_array,
        fingerprint=image_array_fingerprint("testiso.IMAGE"),
        meta=image_array_meta,
        prepare_buffer_encoding=prepare_image_array_encoding,
        validate_encoded=validate_image_encoded,
    )
    return registry


def test_latent_edit_leaves_cached_input_and_sibling_resident() -> None:
    torch = cast("Any", pytest.importorskip("torch"))
    latent_type = TypeExpr.concrete(LATENT_TYPE)
    seen: list[tuple[float, int]] = []

    class Consumer(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.consume_latent",
                body=(Input("latent", latent_type), Output("latent", latent_type)),
            )

        @classmethod
        def execute(cls, latent: dict[str, Any]) -> Mapping[str, object]:
            samples = latent["samples"]
            seen.append((samples.item(), samples.const_data_ptr()))
            if len(seen) == 1:
                samples.fill_(7)
            return cls.outputs(latent=latent)

    async def scenario() -> None:
        registry = TypeRegistry()
        register_media_types(registry)
        worker = InProcessWorker(build_node_types([Consumer]), registry)
        cache = MemoryLRUCache()
        samples = torch.ones(1)
        original = registry.wrap(LATENT_TYPE, {"samples": samples})
        await cache.put("source", {"latent": original})
        schema = worker.schemas["test.consume_latent"]
        results = []
        for name in ("edit", "sibling"):
            result = await worker.invoke(
                Invocation(name, name, schema.node_type, {"latent": original}, schema)
            )
            assert result.outputs is not None, result.error
            results.append(result.outputs["latent"])
        edited, forwarded = results
        assert seen == [(1, samples.const_data_ptr())] * 2
        hit = await cache.get("source")
        assert hit is not None
        assert cast(Any, hit["latent"].resolve())["samples"].item() == 1
        assert cast(Any, edited.resolve())["samples"].item() == 7
        assert edited.fingerprint != original.fingerprint
        assert edited.fingerprint == registry.wrap(LATENT_TYPE, edited.resolve()).fingerprint
        assert forwarded.resolve() is original.resolve()
        assert forwarded.fingerprint == original.fingerprint

    run_scenario(scenario())


def test_an_output_returned_unchanged_keeps_its_identity_without_hashing_again() -> None:
    """A node that returns an input as it received it gets that value's
    fingerprint back; a node that returns a new object is hashed."""
    hashed: list[bytes] = []

    def fingerprint(obj: object) -> str:
        assert isinstance(obj, bytes)
        hashed.append(obj)
        return f"blob-{obj.hex()}"

    class Make(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.make_blob",
                body=(Output("blob", TypeExpr.concrete("test.BLOB")),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(blob=b"\x01\x02")

    class Forward(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.forward_blob",
                body=(
                    Input("blob", TypeExpr.concrete("test.BLOB")),
                    Output("blob", TypeExpr.concrete("test.BLOB")),
                ),
            )

        @classmethod
        def execute(cls, blob: bytes) -> Mapping[str, object]:
            return cls.outputs(blob=blob)

    class Reverse(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.reverse_blob",
                body=(
                    Input("blob", TypeExpr.concrete("test.BLOB")),
                    Output("blob", TypeExpr.concrete("test.BLOB")),
                ),
            )

        @classmethod
        def execute(cls, blob: bytes) -> Mapping[str, object]:
            return cls.outputs(blob=blob[::-1])

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        registry.register(
            "test.BLOB",
            encode=lambda obj: cast(bytes, obj),
            decode=lambda data: data,
            fingerprint=fingerprint,
        )
        nodes: list[type[Node]] = [Make, Forward, Reverse]
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            nodes={
                "make": GraphNode("test.make_blob", {}),
                "forward": GraphNode("test.forward_blob", {"blob": Link("make", "blob")}),
                "reverse": GraphNode("test.reverse_blob", {"blob": Link("forward", "blob")}),
            }
        )
        result = await engine.run(graph, ["make", "forward", "reverse"])
        made, forwarded, reversed_ = (
            result.outputs[node]["blob"] for node in ("make", "forward", "reverse")
        )
        assert forwarded.fingerprint == made.fingerprint
        assert reversed_.fingerprint == "blob-0201"
        assert hashed == [b"\x01\x02", b"\x02\x01"]

    run_scenario(scenario())


def test_soft_resident_worker_handles_same_worker_and_cross_worker_materialization(
    tmp_path: Path,
) -> None:
    manifest = write_iso_pack(tmp_path / "testiso_pack", "testiso")

    async def scenario() -> None:
        diagnostics: list[BoundaryDiagnostic] = []
        registry = iso_registry()

        worker = IsolatedWorker(
            manifest,
            registry,
            on_diagnostic=diagnostics.append,
        )
        worker2 = IsolatedWorker(
            manifest,
            registry,
        )
        await worker.start()
        await worker2.start()
        try:
            # The served configuration: RAM in front of a disk cache.
            memory = MemoryLRUCache()
            cache = LayeredCache(memory, DiskCacheStore(tmp_path / "disk", registry))
            engine = Engine(
                schemas=dict(worker.schemas),
                registry=registry,
                worker=worker,
                cache=cache,
            )
            graph = Graph(
                nodes={
                    "make": GraphNode("testiso.make_image", {"fill": 0.25}),
                    "inv": GraphNode("testiso.invert_image", {"image": Link("make", "image")}),
                    "mean": GraphNode("testiso.mean_image", {"image": Link("inv", "image")}),
                }
            )
            result = await engine.run(graph, ["mean"])
            assert result.outputs["mean"]["mean"].resolve() == pytest.approx(0.75)
            # Writing the cache to disk reads each image without taking it
            # out of the worker.
            await cache.flush()
            assert len(list((tmp_path / "disk" / "entries").glob("*.json"))) == 3

            by_node = {d.node_id: d for d in diagnostics}
            # Intermediate 110 KiB float32 images (>= 64 KiB handle threshold) stay soft-resident
            # across make -> inv -> mean with zero /dev/shm serialization!
            assert by_node["make"].outputs[0].transport == "handle"
            assert by_node["inv"].inputs[0].transport == "handle"
            assert by_node["inv"].outputs[0].transport == "handle"
            assert by_node["mean"].inputs[0].transport == "handle"

            # Cached intermediate entry is still an EncodedPayload soft handle;
            # sending it to worker2 lazily materializes it via materializeHandle!
            cached_entries = list(memory._entries.values())
            handle_values = [
                entry["image"]
                for entry in cached_entries
                if "image" in entry
                and isinstance(entry["image"].payload, EncodedPayload)
                and entry["image"].payload.transport == "handle"
            ]
            assert len(handle_values) == 2
            cross_val = handle_values[1]
            assert cross_val.payload.is_deferred_unmaterialized  # type: ignore[union-attr]

            cross_res = await worker2.invoke(
                Invocation(
                    invocation_id="cross-hop",
                    node_id="mean2",
                    node_type="testiso.mean_image",
                    inputs={"image": cross_val},
                    effective_schema=worker2.schemas["testiso.mean_image"],
                )
            )
            assert cross_res.error is None
            assert cross_res.outputs is not None
            assert cross_res.outputs["mean"].resolve() == pytest.approx(0.75)
            assert not cross_val.payload.is_deferred_unmaterialized  # type: ignore[union-attr]

            # Clearing cache and GC sends releaseHandles so handles do not leak.
            cache.clear()
            del handle_values, cached_entries, cross_val
            gc.collect()
        finally:
            await worker.close()
            await worker2.close()

    run_scenario(scenario())


def test_a_worker_keeps_every_value_the_cache_still_holds(tmp_path: Path) -> None:
    """The worker's store has no limit of its own: outputs keep staying in
    the worker for as long as the cache holds them, and each one is charged
    to the cache's memory budget."""
    manifest = write_iso_pack(tmp_path / "testiso_pack", "testiso")

    async def scenario() -> None:
        diagnostics: list[BoundaryDiagnostic] = []
        registry = iso_registry()
        worker = IsolatedWorker(manifest, registry, on_diagnostic=diagnostics.append)
        await worker.start()
        try:
            memory = MemoryLRUCache()
            engine = Engine(
                schemas=dict(worker.schemas), registry=registry, worker=worker, cache=memory
            )
            runs = 300
            for index in range(runs):
                graph = Graph(
                    nodes={
                        "make": GraphNode("testiso.make_image", {"fill": index / runs}),
                        "mean": GraphNode("testiso.mean_image", {"image": Link("make", "image")}),
                    }
                )
                await engine.run(graph, ["mean"])
            made = [d.outputs[0] for d in diagnostics if d.node_id == "make"]
            assert {stat.transport for stat in made} == {"handle"}
            assert memory.footprint("ram") == sum(stat.size_bytes for stat in made)
        finally:
            await worker.close()

    run_scenario(scenario())


def test_a_value_passed_through_unchanged_is_held_and_charged_once(tmp_path: Path) -> None:
    """A node that returns its input hands back the stored value's handle: the
    cache charges the value once, and dropping one holder keeps it for the other."""
    manifest = write_iso_pack(tmp_path / "testiso_pack", "testiso")

    async def scenario() -> None:
        diagnostics: list[BoundaryDiagnostic] = []
        registry = iso_registry()
        worker = IsolatedWorker(manifest, registry, on_diagnostic=diagnostics.append)
        await worker.start()
        try:
            memory = MemoryLRUCache()
            engine = Engine(
                schemas=dict(worker.schemas), registry=registry, worker=worker, cache=memory
            )

            def graph(fill: float) -> Graph:
                return Graph(
                    nodes={
                        "make": GraphNode("testiso.make_image", {"fill": fill}),
                        "forward": GraphNode(
                            "testiso.forward_image", {"image": Link("make", "image")}
                        ),
                        "mean": GraphNode(
                            "testiso.mean_image", {"image": Link("forward", "image")}
                        ),
                    }
                )

            await engine.run(graph(0.25), ["mean"])
            made = next(d for d in diagnostics if d.node_id == "make").outputs[0]
            assert made.transport == "handle"
            assert memory.footprint("ram") == made.size_bytes
            # The producer's entry goes first; the forwarded entry still holds the bytes.
            assert await memory.shed(PressureSignal("ram", 1)) == 0
            forwarded = next(
                entry["image"] for entry in memory._entries.values() if "image" in entry
            )
            gc.collect()
            # A round trip to the worker after the producer's handle was released.
            await engine.run(graph(0.5), ["mean"])
            await cast(EncodedPayload, forwarded.payload).materialize_async()
            assert float(np.asarray(forwarded.resolve()).mean()) == pytest.approx(0.25)
        finally:
            await worker.close()

    run_scenario(scenario())


def test_worker_handles_never_alias_distinct_values_that_share_a_fingerprint() -> None:
    """A type may fingerprint a value's recipe rather than its bytes: two
    different arrays under one fingerprint keep their own handles, and only
    a view of a stored array shares its handle."""
    store = WorkerHandleStore()
    zeros, ones = np.zeros(4), np.ones(4)
    first = store.put("t", "recipe", zeros, 32)
    second = store.put("t", "recipe", ones, 32)
    assert first != second
    assert store.put("t", "recipe", ones[:], 32) == second
    assert store.get(first).obj is zeros and store.get(second).obj is ones
    assert store.retained_bytes == 64


def test_a_finished_job_reads_a_worker_held_final_output_through_the_cache(
    tmp_path: Path,
) -> None:
    """A final output that lives in a worker is not copied into the job: the
    cache owns it, the viewer reads it there, and it is gone when the cache
    drops it. An output the cache does not hold is kept by the job."""
    manifest = write_iso_pack(tmp_path / "testiso_pack", "testiso")

    async def scenario() -> None:
        diagnostics: list[BoundaryDiagnostic] = []
        registry = iso_registry()
        registry.register_rendition(
            "testiso.IMAGE",
            "shape",
            mime="text/plain",
            render=lambda image: str(np.asarray(image).shape).encode(),
            default=True,
        )
        worker = IsolatedWorker(manifest, registry, on_diagnostic=diagnostics.append)
        await worker.start()
        memory = MemoryLRUCache()

        def factory(on_event: EventListener) -> Engine:
            return Engine(
                schemas=dict(worker.schemas),
                registry=registry,
                worker=worker,
                cache=memory,
                on_event=on_event,
            )

        client = TestClient(TestServer(create_app(factory, dict(worker.schemas))))
        await client.start_server()
        graph = Graph(nodes={"make": GraphNode("testiso.make_image", {"fill": 0.25})})

        async def finish(job_id: str, **options: object) -> None:
            body = {
                "clientId": "c1",
                "jobId": job_id,
                "graph": graph_to_wire(graph),
                "targets": ["make"],
                **options,
            }
            assert (await client.post("/api/jobs", json=body)).status == 202
            async with asyncio.timeout(30):
                while True:
                    status = await (await client.get(f"/api/jobs/c1/{job_id}")).json()
                    if status["state"] in ("completed", "failed", "cancelled"):
                        assert status["state"] == "completed", status
                        return
                    await asyncio.sleep(0.01)

        def view(job_id: str) -> str:
            return (
                f"/api/values?clientId=c1&jobId={job_id}&nodeId=make&outputId=image&rendition=shape"
            )

        try:
            await finish("held")
            made = [d for d in diagnostics if d.node_id == "make"]
            assert [d.outputs[0].transport for d in made] == ["handle"]
            (entry,) = memory._entries.values()
            payload = entry["image"].payload
            assert isinstance(payload, EncodedPayload)

            shown = await client.get(view("held"))
            assert (shown.status, await shown.text()) == (200, "(1, 96, 96, 3)")
            # Neither the run nor the viewer took the image out of the worker.
            assert payload.is_deferred_unmaterialized

            memory.clear()
            gone = await client.get(view("held"))
            assert (gone.status, (await gone.json())["reason"]) == (410, "evicted")

            await finish("owned", cacheEnabled=False)
            kept = await client.get(view("owned"))
            assert (kept.status, await kept.text()) == (200, "(1, 96, 96, 3)")
        finally:
            await client.close()
            await worker.close()

    run_scenario(scenario())


def test_grouped_packs_in_one_process_read_each_others_soft_resident_handles(
    tmp_path: Path,
) -> None:
    manifests = [
        write_iso_pack(tmp_path / "testiso", "testiso"),
        write_iso_pack(tmp_path / "testuse", "testuse", ISO_CONSUMER_PACK_SOURCE),
    ]

    async def scenario() -> None:
        registry = iso_registry()
        group = GroupIsolatedWorker("handles", manifests, registry)
        await group.start()
        try:
            first, second = group.members["testiso"], group.members["testuse"]
            made = await first.invoke(
                Invocation(
                    invocation_id="make",
                    node_id="make",
                    node_type="testiso.make_image",
                    inputs={"fill": registry.wrap("FLOAT", 0.25)},
                    effective_schema=first.schemas["testiso.make_image"],
                    allow_deferred_outputs=True,
                )
            )
            assert made.error is None
            assert made.outputs is not None
            image = made.outputs["image"]
            assert isinstance(image.payload, EncodedPayload)
            assert image.payload.is_deferred_unmaterialized

            used = await second.invoke(
                Invocation(
                    invocation_id="use",
                    node_id="use",
                    node_type="testuse.mean_image",
                    inputs={"image": image},
                    effective_schema=second.schemas["testuse.mean_image"],
                )
            )
            assert used.error is None
            assert used.outputs is not None
            assert used.outputs["mean"].resolve() == pytest.approx(0.25)
            # The second pack read the value in place: nothing was copied out of the worker.
            assert image.payload.is_deferred_unmaterialized
        finally:
            await group.close()

    run_scenario(scenario())


def test_cached_soft_resident_handle_is_recomputed_after_its_worker_is_replaced(
    tmp_path: Path,
) -> None:
    manifest = write_iso_pack(tmp_path / "testiso_pack", "testiso")
    chain = {
        "make": GraphNode("testiso.make_image", {"fill": 0.25}),
        "inv": GraphNode("testiso.invert_image", {"image": Link("make", "image")}),
    }

    async def scenario() -> None:
        registry = iso_registry()
        cache = MemoryLRUCache()
        live: set[str | None] = set()

        async def mean_of(worker: IsolatedWorker, graph: Graph) -> float:
            engine = Engine(
                schemas=dict(worker.schemas),
                registry=registry,
                worker=worker,
                cache=cache,
                owner_alive=live.__contains__,
            )
            result = await engine.run(graph, ["mean"])
            return cast(float, result.outputs["mean"]["mean"].resolve())

        first = IsolatedWorker(manifest, registry)
        await first.start()
        live.add(first.instance_token)
        try:
            direct = Graph(
                nodes={
                    **chain,
                    "mean": GraphNode("testiso.mean_image", {"image": Link("inv", "image")}),
                }
            )
            assert await mean_of(first, direct) == pytest.approx(0.75)
            held = [
                entry["image"]
                for entry in cache._entries.values()
                if "image" in entry
                and isinstance(entry["image"].payload, EncodedPayload)
                and entry["image"].payload.is_deferred_unmaterialized
            ]
            assert len(held) == 2
        finally:
            await first.close()
            live.clear()

        second = IsolatedWorker(manifest, registry)
        await second.start()
        live.add(second.instance_token)
        try:
            # "inv" is cached, but its bytes lived only in the worker that is gone.
            extended = Graph(
                nodes={
                    **chain,
                    "again": GraphNode("testiso.invert_image", {"image": Link("inv", "image")}),
                    "mean": GraphNode("testiso.mean_image", {"image": Link("again", "image")}),
                }
            )
            assert await mean_of(second, extended) == pytest.approx(0.25)
        finally:
            await second.close()

    run_scenario(scenario())
