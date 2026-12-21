from __future__ import annotations

import hashlib
import importlib
import os
import struct
from collections.abc import Mapping
from pathlib import Path

import pytest
from dinkster_api.v1 import (
    CORE_STRING,
    LATENT_TYPE,
    LAYERS_TYPE,
    VOXEL_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    materialize_latent,
)
from dinkster_graph import Graph, GraphNode, Link
from dinkster_values import (
    LATENT_CODEC_MAGIC,
    EncodedLatentTensor,
    EncodedMultiStreamLatent,
    decode_latent,
    encode_latent,
    latent_meta,
    latent_storage_meta,
    validate_latent_encoded,
)

from dinkster.compose import PackSpec, ServingComposer
from tests.async_scenarios import run_scenario


class EmptyLatentSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="empty-latent-fixture.source",
            body=(Output("latent", TypeExpr.concrete(LATENT_TYPE)),),
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(latent={})


class EmptyLatentInspect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="empty-latent-fixture.inspect",
            body=(
                Input("latent", TypeExpr.concrete(LATENT_TYPE)),
                Output("summary", TypeExpr.concrete(CORE_STRING)),
            ),
        )

    @classmethod
    def execute(cls, *, latent: object) -> Mapping[str, object]:
        assert type(latent) is dict and latent == {}
        assert materialize_latent(latent) is latent
        return cls.outputs(summary="present empty latent")


@pytest.mark.parametrize("in_process", (True, False))
def test_empty_required_latent_survives_hosts_and_disk_memory_cache(
    tmp_path: Path, in_process: bool
) -> None:
    async def scenario() -> None:
        (tmp_path / "empty_latent_fixture.py").write_text(
            "from tests.test_latent_codec import EmptyLatentInspect, EmptyLatentSource\n"
            "from dinkster_api.v1 import register_media_types\n"
            "NODES = (EmptyLatentSource, EmptyLatentInspect)\n",
            encoding="ascii",
        )
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "empty-latent-fixture"\npublisher = "dinkster"\n'
            'namespaces = ["empty-latent-fixture"]\n'
            '[pack.contracts]\nhost = "dinkster-pack-host/1"\napi = "dinkster-api/v1"\n'
            '[pack.entry]\nnodes = "empty_latent_fixture:NODES"\n'
            'types = "empty_latent_fixture:register_media_types"\n',
            encoding="ascii",
        )
        graph = Graph(
            nodes={
                "source": GraphNode("empty-latent-fixture.source"),
                "inspect": GraphNode(
                    "empty-latent-fixture.inspect", {"latent": Link("source", "latent")}
                ),
            }
        )
        for restart in range(2):
            composer = ServingComposer(
                cache_mode="layered",
                cache_dir=tmp_path / "cache",
                worker_env={
                    "PYTHONPATH": os.pathsep.join(
                        (str(tmp_path), str(Path(__file__).resolve().parents[1]))
                    )
                },
            )
            try:
                await composer.add_pack(
                    PackSpec(manifest, in_process=in_process, trust_reserved=True)
                )
                events = []
                engine = composer.composition.make_engine(events.append)
                if not restart:
                    for _ in range(2):
                        uncached = await engine.run(graph, ["inspect"], cache_enabled=False)
                        assert set(uncached.executed) == {"source", "inspect"}
                        assert (
                            uncached.outputs["inspect"]["summary"].resolve()
                            == "present empty latent"
                        )
                for repeat in range(2):
                    events.clear()
                    result = await engine.run(graph, ["source", "inspect"])
                    assert result.outputs["source"]["latent"].resolve() == {}
                    assert result.outputs["inspect"]["summary"].resolve() == "present empty latent"
                    if restart or repeat:
                        assert set(result.cached) == {"source", "inspect"}
                        layer = "disk" if restart and not repeat else "memory"
                        assert {
                            e.detail["cacheLayer"] for e in events if e.kind == "node_cached"
                        } == {layer}
                    else:
                        assert set(result.executed) == {"source", "inspect"}
            finally:
                await composer.close()

    run_scenario(scenario())


def _tensor(*, fill: int, shape: tuple[int, ...]) -> EncodedLatentTensor:
    size = 1
    for dimension in shape:
        size *= dimension
    return EncodedLatentTensor("float32", shape, bytes((fill, 0, 0, 0)) * size)


@pytest.mark.parametrize("sparse", (False, True))
def test_voxel_preserves_source_fields_and_tensor_identity(sparse: bool) -> None:
    from types import SimpleNamespace

    from dinkster_api.v1 import VOXEL_TYPE, TypeRegistry, register_inference_types

    source = {"data": _tensor(fill=3, shape=(2, 3, 1, 5)), "metadata": {"axis": "y_up"}}
    if sparse:
        source.update(
            data=EncodedLatentTensor("int32", (2, 4), bytes(range(32))),
            voxel_colors=EncodedLatentTensor("float16", (2, 6), bytes(range(24))),
            resolution=1024,
        )
    registry = TypeRegistry()
    register_inference_types(registry)
    spec = registry.spec(VOXEL_TYPE)
    encoded = spec.encode(SimpleNamespace(**source))
    assert spec.decode(encoded) == source
    assert spec.validate_encoded is not None
    spec.validate_encoded(encoded, {})
    assert spec.fingerprint is not None
    identity = spec.fingerprint(source)
    assert identity == spec.fingerprint(SimpleNamespace(**source))
    assert identity == spec.fingerprint(dict(reversed(tuple(source.items()))))
    assert spec.fingerprint({**source, "resolution": 512}) != identity
    assert spec.fingerprint({**source, "voxel_colors": None}) != identity
    tensor = source["data"]
    assert isinstance(tensor, EncodedLatentTensor)
    changed = EncodedLatentTensor(tensor.dtype, tensor.shape, b"\x01" + tensor.data[1:])
    assert spec.fingerprint({**source, "data": changed}) != identity
    latent = registry.spec(LATENT_TYPE)
    assert latent.fingerprint is not None
    assert latent.fingerprint(source) != identity
    if sparse:
        colors = source["voxel_colors"]
        assert isinstance(colors, EncodedLatentTensor)
        changed_colors = EncodedLatentTensor(colors.dtype, colors.shape, b"\x01" + colors.data[1:])
        assert spec.fingerprint({**source, "voxel_colors": changed_colors}) != identity
    explicit_none = {"data": tensor, "voxel_colors": None, "resolution": None}
    assert spec.decode(spec.encode(explicit_none)) == explicit_none
    assert spec.decode(spec.encode({"data": tensor})) == {"data": tensor}
    assert spec.fingerprint(explicit_none) != spec.fingerprint({"data": tensor})


class VoxelSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="voxel-fixture.source",
            body=(
                *tuple(Output(name, TypeExpr.concrete(VOXEL_TYPE)) for name in ("dense", "sparse")),
            ),
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        from types import SimpleNamespace

        torch = importlib.import_module("torch")

        return cls.outputs(
            dense={"data": torch.arange(30, dtype=torch.float64).reshape(2, 3, 1, 5)},
            sparse=SimpleNamespace(
                data=torch.tensor([[1, 7, 2, 9], [0, 3, 8, 4]], dtype=torch.int32),
                voxel_colors=torch.arange(12, dtype=torch.float16).reshape(2, 6),
                resolution=1024,
                metadata={"frame": "y_up", "order": [1, 0]},
            ),
        )


class VoxelInspect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="voxel-fixture.inspect",
            body=(
                *tuple(Input(name, TypeExpr.concrete(VOXEL_TYPE)) for name in ("dense", "sparse")),
                Output("summary", TypeExpr.concrete(CORE_STRING)),
            ),
        )

    @classmethod
    def execute(cls, *, dense: object, sparse: object) -> Mapping[str, object]:
        from dinkster_api.v1 import materialize_voxel

        torch = importlib.import_module("torch")
        dense = materialize_voxel(dense)
        sparse = materialize_voxel(sparse)
        assert dense.data.dtype == torch.float64
        assert dense.data.shape == (2, 3, 1, 5)
        assert torch.equal(dense.data, torch.arange(30, dtype=torch.float64).reshape(2, 3, 1, 5))
        assert dense.voxel_colors is dense.resolution is None
        assert sparse.data.dtype == torch.int32
        assert torch.equal(
            sparse.data, torch.tensor([[1, 7, 2, 9], [0, 3, 8, 4]], dtype=torch.int32)
        )
        assert sparse.voxel_colors.dtype == torch.float16
        assert sparse.voxel_colors.shape == (2, 6)
        assert torch.equal(sparse.voxel_colors, torch.arange(12, dtype=torch.float16).reshape(2, 6))
        assert sparse.resolution == 1024
        assert sparse.metadata == {"frame": "y_up", "order": [1, 0]}
        return cls.outputs(summary="dense and six-channel sparse voxel")


@pytest.mark.parametrize("in_process", (True, False))
def test_voxel_crosses_hosts_and_persistent_cache(tmp_path: Path, in_process: bool) -> None:
    pytest.importorskip("torch")

    async def scenario() -> None:
        (tmp_path / "voxel_fixture.py").write_text(
            "from tests.test_latent_codec import VoxelSource, VoxelInspect\n"
            "from dinkster_api.v1 import register_inference_types\n"
            "NODES = (VoxelSource, VoxelInspect)\n",
            encoding="ascii",
        )
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "voxel-fixture"\npublisher = "dinkster"\n'
            'namespaces = ["voxel-fixture"]\n'
            '[pack.contracts]\nhost = "dinkster-pack-host/1"\napi = "dinkster-api/v1"\n'
            '[pack.entry]\nnodes = "voxel_fixture:NODES"\n'
            'types = "voxel_fixture:register_inference_types"\n',
            encoding="ascii",
        )
        graph = Graph(
            nodes={
                "source": GraphNode("voxel-fixture.source"),
                "inspect": GraphNode(
                    "voxel-fixture.inspect",
                    {
                        "dense": Link("source", "dense"),
                        "sparse": Link("source", "sparse"),
                    },
                ),
            }
        )
        for restart in range(2):
            composer = ServingComposer(
                cache_mode="layered",
                cache_dir=tmp_path / "cache",
                worker_env={
                    "PYTHONPATH": os.pathsep.join(
                        (str(tmp_path), str(Path(__file__).resolve().parents[1]))
                    )
                },
            )
            try:
                await composer.add_pack(
                    PackSpec(manifest, in_process=in_process, trust_reserved=True)
                )
                events = []
                engine = composer.composition.make_engine(events.append)
                if not restart:
                    for _ in range(2):
                        result = await engine.run(graph, ["inspect"], cache_enabled=False)
                        assert set(result.executed) == {"source", "inspect"}
                        assert (
                            result.outputs["inspect"]["summary"].resolve()
                            == "dense and six-channel sparse voxel"
                        )
                for repeat in range(2):
                    events.clear()
                    result = await engine.run(graph, ["source", "inspect"])
                    assert (
                        result.outputs["inspect"]["summary"].resolve()
                        == "dense and six-channel sparse voxel"
                    )
                    if restart or repeat:
                        assert set(result.cached) == {"source", "inspect"}
                        assert {
                            e.detail["cacheLayer"] for e in events if e.kind == "node_cached"
                        } == {"disk" if restart and not repeat else "memory"}
                    else:
                        assert set(result.executed) == {"source", "inspect"}
            finally:
                await composer.close()

    run_scenario(scenario())


def test_structural_latent_codec_is_deterministic_and_round_trips_streams() -> None:
    video = _tensor(fill=1, shape=(1, 2, 3))
    audio = _tensor(fill=2, shape=(1, 4))
    value = {
        "samples": EncodedMultiStreamLatent((("video", video), ("audio", audio))),
        "noise_mask": EncodedMultiStreamLatent(
            (("video", _tensor(fill=3, shape=(1, 1, 3))), ("audio", audio))
        ),
        "batch_index": (0,),
        "metadata": {"name": "value", "enabled": True},
    }
    encoded = encode_latent(value)
    reordered = encode_latent(dict(reversed(tuple(value.items()))))
    assert encoded == reordered
    assert encoded.startswith(LATENT_CODEC_MAGIC)
    validate_latent_encoded(encoded, {})

    decoded = decode_latent(encoded)
    assert isinstance(decoded, dict)
    samples = decoded["samples"]
    assert type(samples) is EncodedMultiStreamLatent
    assert samples.roles == ("video", "audio")
    assert samples.streams[0][1] == video
    assert decoded["batch_index"] == (0,)
    assert decoded["metadata"] == {"enabled": True, "name": "value"}


def test_repeated_latent_reads_keep_the_mapping_and_return_private_samples() -> None:
    from dinkster_api.v1 import TypeRegistry, register_media_types
    from dinkster_values import EncodedPayload

    registry = TypeRegistry()
    register_media_types(registry)
    frame = encode_latent({"samples": EncodedLatentTensor("uint8", (2,), b"\x01\x02")})
    payload = EncodedPayload.from_buffer(
        LATENT_TYPE, memoryview(frame), registry.spec(LATENT_TYPE).decode, "shm", lambda: None
    )
    materialize_latent(payload.load())["samples"].zero_()
    assert materialize_latent(payload.load())["samples"].tolist() == [1, 2]
    with payload.borrow_data() as view:
        assert view.obj is frame


def test_latent_legacy_bytes_and_binary_length_checks() -> None:
    legacy = (
        LATENT_CODEC_MAGIC + b'\x01{"$":"map","items":{"samples":{"$":"tensor",'
        b'"data":"AQI=","dtype":"uint8","shape":[2]}}}'
    )
    value = {"samples": EncodedLatentTensor("uint8", (2,), b"\x01\x02")}
    validate_latent_encoded(legacy, {})
    assert decode_latent(legacy) == value
    frame = encode_latent(value)
    for invalid in (
        frame[:-1],
        frame + b"x",
        frame.replace(b'"blob":0', b'"blob":1'),
        frame.replace(b'"byte_length":2', b'"byte_length":1')[:-1],
    ):
        with pytest.raises(ValueError):
            validate_latent_encoded(memoryview(invalid), {})
        with pytest.raises(ValueError):
            decode_latent(invalid)


def test_sparse_latent_authenticates_coordinates_during_buffer_validation() -> None:
    from dinkster_values.latent_codec import EncodedSparseLatent, EncodedSparseSupport

    rows = (0, 1, 2, 3, 1, 3, 2, 1)
    digest = hashlib.sha256(b"dinkster.sparse-support.v1\0" + struct.pack("<Q8q", 2, *rows))
    support = EncodedSparseSupport(
        EncodedLatentTensor("int32", (2, 4), struct.pack("=8i", *rows)),
        (1, 1),
        4,
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        "sha256:" + digest.hexdigest(),
    )
    value = {"samples": EncodedSparseLatent(support, _tensor(fill=1, shape=(2, 3)))}
    frame = bytearray(encode_latent(value))
    validate_latent_encoded(memoryview(frame), {})
    assert decode_latent(memoryview(frame)) == value
    frame[-4:] = struct.pack("=i", 2)
    with memoryview(frame) as view, pytest.raises(ValueError, match="digest") as error:
        validate_latent_encoded(view, {})
    # A retained exception must not pin a failed SHM borrow.
    assert error.value
    frame.clear()


def test_latent_descriptions_cross_the_value_boundary_without_shape_inference() -> None:
    import numpy as np
    from dinkster_api.v1 import TypeRegistry, register_inference_types
    from dinkster_workers.boundary import ValueCodec

    registry = TypeRegistry()
    register_inference_types(registry)
    codec = ValueCodec(registry)
    samples = np.arange(60, dtype=np.float32).reshape(1, 2, 3, 2, 5)
    for description in (
        {"kind": "video", "temporal": {"axis": 2, "sizes": [1, 4, 0]}},
        {"kind": "picture"},
        None,
    ):
        source = {"samples": samples, **({"description": description} if description else {})}
        value = registry.wrap(LATENT_TYPE, source)
        blobs, segments = [], []
        wire, _ = codec.encode(value, blobs, segments)
        received, _ = codec.decode(wire, blobs, [])
        if description is None:
            assert "description" not in received.meta.entries
        else:
            assert received.meta.get("description") == description
        decoded = materialize_latent(received.resolve())
        np.testing.assert_array_equal(decoded["samples"], samples)
        assert decoded.get("description") == description

    assert latent_meta({"samples": _tensor(fill=0, shape=(2, 64, 216))}) == {"shape": [2, 64, 216]}
    streams = EncodedMultiStreamLatent((("video", _tensor(fill=0, shape=(1, 2, 3))),))
    assert latent_meta({"samples": streams}) == {}
    assert latent_storage_meta({"samples": streams})["stream_shapes"] == {"video": [1, 2, 3]}
    assert latent_meta({}) == {}


@pytest.mark.parametrize(
    ("dtype", "maximum", "boundary", "format"),
    (("uint16", 65535, 32768, "H"), ("uint32", 4294967295, 2147483648, "I")),
)
def test_unsigned_rig_arrays_preserve_values_above_signed_range(
    dtype: str, maximum: int, boundary: int, format: str
) -> None:
    import numpy as np

    array = np.array([[0, maximum], [boundary, 17]], dtype=dtype)[:, ::-1]
    encoded = encode_latent({"samples": array})
    validate_latent_encoded(encoded, {})
    decoded = decode_latent(encoded)
    assert isinstance(decoded, dict)
    assert decoded["samples"] == EncodedLatentTensor(
        dtype, (2, 2), struct.pack("=" + format * 4, maximum, 0, 17, boundary)
    )
    restored = materialize_latent(decoded)["samples"]
    assert str(restored.dtype) == "torch." + dtype
    assert restored.tolist() == [[maximum, 0], [17, boundary]]
    truncated = encode_latent({"samples": EncodedLatentTensor(dtype, (2, 2), array.tobytes()[:-1])})
    with pytest.raises(ValueError, match="byte length"):
        validate_latent_encoded(truncated, {})


@pytest.mark.parametrize("reserved", ("tensor", "multi", "tuple", "map", "user"))
def test_latent_codec_escapes_reserved_mapping_keys(reserved: str) -> None:
    value = {
        "samples": _tensor(fill=1, shape=(1,)),
        "metadata": {"$": reserved, "items": {"$": "tensor"}},
    }
    assert decode_latent(encode_latent(value)) == value


def test_registered_layers_preserve_nested_tensors_state_and_identity() -> None:
    from dinkster_api.v1 import LAYERS_TYPE, TypeRegistry, register_inference_types

    registry = TypeRegistry()
    register_inference_types(registry)
    spec = registry.spec(LAYERS_TYPE)
    image = _tensor(fill=3, shape=(1, 2, 5, 3))
    mask = EncodedLatentTensor("bool", (1, 2, 5), bytes((0, 1, 1, 0, 1)) * 2)
    document = {
        "version": 1,
        "canvas": (19, 7),
        "layers": [
            {
                "type": "raster",
                "image": image,
                "mask": mask,
                "x": -3,
                "y": 7,
                "z_index": 9,
                "name": "front",
                "opacity": 0.375,
                "blend_mode": "multiply",
                "visible": False,
                "flip_h": True,
                "flip_v": False,
                "rotation": 31.5,
                "w": 13,
                "h": 5,
            },
            {"type": "raster", "image": _tensor(fill=7, shape=(2, 3, 1, 4)), "z_index": 2},
        ],
        "metadata": {"labels": ("front", "back"), "enabled": True},
    }
    encoded = spec.encode(document)
    assert spec.decode(encoded) == document
    assert spec.validate_encoded is not None
    spec.validate_encoded(encoded, {})
    assert spec.encode(spec.decode(encoded)) == encoded
    assert spec.fingerprint is not None
    reordered = dict(reversed(tuple(document.items())))
    assert spec.encode(reordered) == encoded
    assert spec.fingerprint(reordered) == spec.fingerprint(document)
    assert spec.fingerprint({**document, "layers": list(reversed(document["layers"]))}) != (
        spec.fingerprint(document)
    )
    assert spec.fingerprint({**document, "canvas": (7, 19)}) != spec.fingerprint(document)
    changed_image = {**document["layers"][0], "image": _tensor(fill=4, shape=image.shape)}
    assert spec.fingerprint(
        {**document, "layers": [changed_image, document["layers"][1]]}
    ) != spec.fingerprint(document)
    latent = registry.spec(LATENT_TYPE)
    assert latent.fingerprint is not None
    assert spec.fingerprint(document) != latent.fingerprint(document)
    minimal = {"version": 1, "layers": []}
    assert spec.decode(spec.encode(minimal)) == minimal


class LayerDocumentSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="layer-fixture.source",
            body=(Output("layers", TypeExpr.concrete(LAYERS_TYPE)),),
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(
            layers={
                "canvas": (19, 7),
                "layers": [
                    {"image": _tensor(fill=3, shape=(1, 2, 5, 3)), "x": -3},
                    {"mask": EncodedLatentTensor("bool", (1, 2, 3), b"\x00\x01\x01\x00\x01\x00")},
                ],
            }
        )


class LayerDocumentInspect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="layer-fixture.inspect",
            body=(
                Input("layers", TypeExpr.concrete(LAYERS_TYPE)),
                Output("summary", TypeExpr.concrete(CORE_STRING)),
            ),
        )

    @classmethod
    def execute(cls, *, layers: dict[str, object]) -> Mapping[str, object]:
        assert layers == {
            "canvas": (19, 7),
            "layers": [
                {
                    "image": EncodedLatentTensor("float32", (1, 2, 5, 3), b"\x03\x00\x00\x00" * 30),
                    "x": -3,
                },
                {"mask": EncodedLatentTensor("bool", (1, 2, 3), b"\x00\x01\x01\x00\x01\x00")},
            ],
        }
        return cls.outputs(summary="two asymmetric layers")


@pytest.mark.parametrize("in_process", (True, False))
def test_registered_layers_cross_hosts_and_persistent_cache(
    tmp_path: Path, in_process: bool
) -> None:
    async def scenario() -> None:
        (tmp_path / "layer_fixture.py").write_text(
            "from tests.test_latent_codec import LayerDocumentSource, LayerDocumentInspect\n"
            "from dinkster_api.v1 import register_inference_types\n"
            "NODES = (LayerDocumentSource, LayerDocumentInspect)\n",
            encoding="ascii",
        )
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "layer-fixture"\npublisher = "dinkster"\n'
            'namespaces = ["layer-fixture"]\n'
            '[pack.contracts]\nhost = "dinkster-pack-host/1"\napi = "dinkster-api/v1"\n'
            '[pack.entry]\nnodes = "layer_fixture:NODES"\n'
            'types = "layer_fixture:register_inference_types"\n',
            encoding="ascii",
        )
        graph = Graph(
            nodes={
                "source": GraphNode("layer-fixture.source"),
                "inspect": GraphNode("layer-fixture.inspect", {"layers": Link("source", "layers")}),
            }
        )
        for restart in range(2):
            composer = ServingComposer(
                cache_mode="layered",
                cache_dir=tmp_path / "cache",
                worker_env={
                    "PYTHONPATH": os.pathsep.join(
                        (str(tmp_path), str(Path(__file__).resolve().parents[1]))
                    )
                },
            )
            try:
                await composer.add_pack(
                    PackSpec(manifest, in_process=in_process, trust_reserved=True)
                )
                events = []
                engine = composer.composition.make_engine(events.append)
                if not restart:
                    for _ in range(2):
                        result = await engine.run(graph, ["inspect"], cache_enabled=False)
                        assert set(result.executed) == {"source", "inspect"}
                        assert (
                            result.outputs["inspect"]["summary"].resolve()
                            == "two asymmetric layers"
                        )
                for repeat in range(2):
                    events.clear()
                    result = await engine.run(graph, ["source", "inspect"])
                    assert result.outputs["inspect"]["summary"].resolve() == "two asymmetric layers"
                    if restart or repeat:
                        assert set(result.cached) == {"source", "inspect"}
                        assert {
                            e.detail["cacheLayer"] for e in events if e.kind == "node_cached"
                        } == {"disk" if restart and not repeat else "memory"}
                    else:
                        assert set(result.executed) == {"source", "inspect"}
            finally:
                await composer.close()

    run_scenario(scenario())
