import io
import json
import struct
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_engine.events import EngineEvent
from dinkster_graph import Graph, GraphNode, Link
from dinkster_memory import GovernorReservationService, MemoryGovernor
from dinkster_protocol import Invocation
from dinkster_schema import (
    Choice,
    Input,
    Node,
    NodeSchema,
    Option,
    Output,
    TypeChoice,
    TypeExpr,
    Variant,
    build_node_types,
    build_schemas,
    elaborate,
)
from dinkster_server.events import engine_event_to_wire
from dinkster_values import (
    CORE_INT,
    CORE_STRING,
    TypeRegistry,
    annotate_image,
    annotate_mask,
    decode_image_array,
    encode_image_array,
    image_array_fingerprint,
    image_array_meta,
    mask_array_meta,
    media_semantics,
    prepare_image_array_encoding,
    validate_image_encoded,
)
from dinkster_values.storage import image_input
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario

IMAGE = TypeExpr.concrete("IMAGE")
MASK = TypeExpr.concrete("MASK")


class AlphaSource(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(node_type="test.alpha-source", body=(Output("image", IMAGE),))

    @classmethod
    def execute(cls):
        return cls.outputs(image=np.ones((1, 2, 2, 4), dtype=np.float32))


class AlphaDrop(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="test.alpha-drop",
            body=(Input("image", IMAGE), Output("image", IMAGE)),
        )

    @classmethod
    def execute(cls, image):
        return cls.outputs(image=image[..., :3])


def test_unexpected_alpha_loss_is_nonblocking_and_replayed_on_cache_hits() -> None:
    async def scenario():
        registry = TypeRegistry()
        registry.register(
            "IMAGE",
            encode=encode_image_array,
            decode=decode_image_array,
            meta=image_array_meta,
        )
        nodes = (AlphaSource, AlphaDrop)
        events: list[EngineEvent] = []
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
            on_event=events.append,
        )
        graph = Graph(
            nodes={
                "source": GraphNode("test.alpha-source"),
                "drop": GraphNode("test.alpha-drop", {"image": Link("source", "image")}),
            }
        )
        for cached in (False, True):
            events.clear()
            result = await engine.run(graph, ["drop"])
            assert np.asarray(result.outputs["drop"]["image"].resolve()).shape[-1] == 3
            assert ("drop" in result.cached) == cached
            (diagnostic,) = [event for event in events if event.kind == "value_diagnostics"]
            wire = engine_event_to_wire(diagnostic, client_id="client", job_id="job")
            assert wire["nodeId"] == "drop"
            assert wire["detail"] == {
                "diagnostics": [
                    {
                        "code": "alpha_dropped",
                        "nodeId": "drop",
                        "outputId": "image",
                        "inputIds": ["image"],
                    }
                ]
            }
            records = cast(list[dict[str, Any]], diagnostic.detail["diagnostics"])
            records[0]["inputIds"].append("observer-edit")
            assert result.outputs["drop"]["image"].meta.get("valueDiagnostics") == [
                {"code": "alpha_dropped", "outputId": "image", "inputIds": ["image"]}
            ]

    run_scenario(scenario())


@pytest.mark.parametrize("nested", [False, True])
def test_heterogeneous_list_alpha_loss_is_reported_and_cached(nested: bool) -> None:
    registry = TypeRegistry()
    registry.register("STRING")
    registry.register(
        "IMAGE", encode=encode_image_array, decode=decode_image_array, meta=image_array_meta
    )
    mixed_type = TypeExpr.list_of(TypeExpr.wildcard())
    input_type = TypeExpr.list_of(mixed_type) if nested else mixed_type
    pixels = np.array([0.1, 0.4, 0.9], dtype=np.float32).reshape(1, 1, 1, 3)

    class MixedSource(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                node_type="test.mixed-alpha-source", body=(Output("image", input_type),)
            )

        @classmethod
        def execute(cls):
            members = [registry.wrap("STRING", "label"), registry.wrap("IMAGE", pixels)]
            return cls.outputs(image=[members] if nested else members)

    class MixedDrop(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                node_type="test.mixed-alpha-drop",
                body=(
                    Input("image", input_type, alpha_policy="create_if_missing"),
                    Output("image", IMAGE),
                ),
            )

        @classmethod
        def execute(cls, image):
            members = image[0] if nested else image
            assert members[0] == "label"
            np.testing.assert_array_equal(members[1][..., :3], pixels)
            np.testing.assert_array_equal(members[1][..., 3], 1)
            return cls.outputs(image=np.asarray(members[1])[..., :3])

    async def scenario():
        nodes = (MixedSource, MixedDrop)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            nodes={
                "source": GraphNode("test.mixed-alpha-source"),
                "drop": GraphNode("test.mixed-alpha-drop", {"image": Link("source", "image")}),
            }
        )
        for cached in (False, True):
            result = await engine.run(graph, ["source", "drop"])
            assert ("drop" in result.cached) == cached
            output = result.outputs["drop"]["image"]
            np.testing.assert_array_equal(output.resolve(), pixels)
            assert output.meta.get("valueDiagnostics") == [
                {"code": "alpha_dropped", "outputId": "image", "inputIds": ["image"]}
            ]
            original = cast(Any, result.outputs["source"]["image"].resolve())
            assert (original[0] if nested else original)[1].shape[-1] == 3

    run_scenario(scenario())


@pytest.mark.parametrize("mask", [False, True])
def test_semantic_codec_and_shared_memory_roundtrip(mask: bool, monkeypatch) -> None:
    from multiprocessing.shared_memory import SharedMemory

    import dinkster_workers.boundary as boundary
    from dinkster_inference_wire.media_wire import register_media_types
    from dinkster_values import EncodedPayload
    from dinkster_workers.boundary import ValueCodec, release_segment

    # Both handles belong to this process, so its creator must stay tracked.
    monkeypatch.setattr(boundary, "_attach_segment", lambda name: SharedMemory(name=name))
    array = np.arange(6 if mask else 24, dtype=np.float32) / 24
    array = array.reshape((1, 2, 3) if mask else (1, 2, 3, 4), order="F" if mask else "C")
    annotated = (
        annotate_mask(array, polarity="transparency", semantic="alpha")
        if mask
        else annotate_image(
            array,
            alpha="premultiplied",
            color={"primaries": 9, "transfer": 16, "matrix": 9, "range": 1, "bit_depth": 10},
        )
    )
    type_id = "MASK" if mask else "IMAGE"
    metadata = mask_array_meta if mask else image_array_meta
    encoded = encode_image_array(annotated)
    restored = decode_image_array(encoded)
    np.testing.assert_array_equal(restored, array)
    assert metadata(restored) == metadata(annotated)
    fingerprint = image_array_fingerprint(type_id)
    assert fingerprint(restored) == fingerprint(annotated) != fingerprint(array)
    prepared = prepare_image_array_encoding(annotated)
    buffer = bytearray(prepared.size)
    assert prepared.write(memoryview(buffer)) == len(encoded)
    assert bytes(buffer) == encoded
    registry = TypeRegistry()
    register_media_types(registry)
    codec = ValueCodec(registry, shm_threshold=1)
    blobs, segments = [], []
    wire, _ = codec.encode(registry.wrap(type_id, annotated), blobs, segments)
    try:
        consumed: list[str] = []
        received, stat = codec.decode(wire, blobs, consumed)
        assert stat.transport == "shm"
        assert consumed == [segment.name for segment in segments]
        received_meta = dict(received.meta.entries)
        expected_meta = dict(metadata(annotated))
        assert received_meta.keys() == expected_meta.keys()
        assert received_meta["cost"] == {"ram": len(encoded)}
        assert json.dumps(
            {key: value for key, value in received_meta.items() if key != "cost"}, sort_keys=True
        ) == json.dumps(
            {key: value for key, value in expected_meta.items() if key != "cost"}, sort_keys=True
        )
    finally:
        for segment in segments:
            release_segment(segment)

    assert isinstance(received.payload, EncodedPayload)
    with received.payload.borrow_data() as view:
        mapping = view.obj
    first = received.resolve()
    assert isinstance(first, np.ndarray)
    assert first.flags.f_contiguous == mask
    assert media_semantics(first) == media_semantics(annotated)
    np.testing.assert_array_equal(first, array)
    first.fill(1)
    second = received.resolve()
    np.testing.assert_array_equal(second, array)
    assert fingerprint(second) == received.fingerprint == fingerprint(annotated)
    with received.payload.borrow_data() as view:
        assert view.obj is mapping
        assert view == encoded


@pytest.mark.parametrize(
    "metadata",
    [
        {"alpha": "premultiplied"},
        {"color": {"primaries": "sRGB"}},
        {"color": {"primaries": True, "transfer": 13, "range": 2}},
        {"color": {"primaries": -1, "transfer": 13, "range": 2}},
        {"color": {"primaries": "sRGB", "transfer": "sRGB", "range": "full"}},
        {"polarity": "opacity"},
        {"preserve_precision": "true"},
        {"unknown": "value"},
    ],
)
def test_invalid_semantics_reject_before_pixel_allocation(monkeypatch, metadata) -> None:
    data = encode_image_array(np.zeros((1, 2, 3, 3), dtype=np.float32))
    payload = json.dumps(metadata).encode()
    data += b"DINKSTER-MEDIA\x01" + struct.pack("<I", len(payload)) + payload
    monkeypatch.setattr(
        np, "load", lambda *_a, **_k: pytest.fail("allocated pixels before validation")
    )
    with pytest.raises(ValueError):
        decode_image_array(data)


@pytest.mark.parametrize("channels", [2, 4])
def test_png_rendition_unpremultiplies_without_mutating_input(channels) -> None:
    from dinkster_values import render_image_png, render_mask_png
    from PIL import Image

    array = np.full((2, 1, 2, channels), 0.25, dtype=np.float32)
    array[..., -1] = 0.5
    array[:, :, 1, -1] = 0
    annotated = annotate_image(array, alpha="premultiplied")
    with Image.open(io.BytesIO(render_image_png(annotated))) as image:
        pixels = np.asarray(image)
    np.testing.assert_array_equal(pixels[0, 0], [128] * channels)
    np.testing.assert_array_equal(pixels[0, 1], [0] * channels)
    assert np.all(array[..., :-1] == 0.25)

    levels = np.array([[-1, 0.49, 0.5, 0.51, 1.5, 2.5, 254.5, 256]], dtype=np.float32)
    for render in (render_image_png, render_mask_png):
        with Image.open(io.BytesIO(render(levels / 255))) as image:
            np.testing.assert_array_equal(np.asarray(image), [[0, 0, 0, 1, 2, 2, 254, 255]])


def test_merge_preserves_semantics_and_normalizes_mixed_alpha_modes() -> None:
    from dinkster_values import merge_image_batches

    color = {"primaries": 9, "transfer": 16, "range": 1}
    image = annotate_image(
        np.full((1, 2, 2, 4), 0.5, dtype=np.float32), alpha="premultiplied", color=color
    )
    single = merge_image_batches([image])
    uniform = merge_image_batches([image, image])
    assert media_semantics(single) == media_semantics(uniform) == media_semantics(image)
    mixed = merge_image_batches(
        [image, annotate_image(np.ones((1, 2, 2, 3), dtype=np.float32), color=color)]
    )
    assert media_semantics(mixed) == {"color": color, "preserve_precision": True}
    np.testing.assert_array_equal(np.asarray(mixed)[0, ..., :3], 1)
    np.testing.assert_array_equal(np.asarray(mixed)[0, ..., 3], 0.5)
    np.testing.assert_array_equal(np.asarray(mixed)[1], 1)


@pytest.mark.parametrize(
    "drop,create", [("none", False), ("decoder", False), ("node", False), ("decoder", True)]
)
def test_asset_coercion_loss_is_reported_and_cached_without_manufacturing_loss(
    tmp_path, drop, create
):
    from dinkster_assets import AssetRef, AssetVault, digest_bytes, register_asset_type
    from dinkster_graph import TypedLiteral
    from dinkster_values import decode_image_file
    from PIL import Image

    class Passthrough(AlphaDrop):
        @classmethod
        def define_schema(cls):
            schema = super().define_schema()
            return replace(
                schema,
                body=(
                    Input(
                        "image", IMAGE, alpha_policy="create_if_missing" if create else "preserve"
                    ),
                    *schema.outputs,
                ),
            )

        @classmethod
        def execute(cls, image):
            return cls.outputs(image=image[..., :3] if drop == "node" else image)

    source = io.BytesIO()
    Image.new("RGBA", (2, 2), (255, 0, 0, 80)).save(source, format="PNG")
    data = source.getvalue()
    digest = digest_bytes(data)
    vault = AssetVault(tmp_path)
    with vault.writer(digest) as writer:
        writer.write(data)
        writer.commit()
    ref = AssetRef(digest, "transparent.png", len(data), resolver=vault)

    def decoder(asset):
        decoded = decode_image_file(asset)
        return np.asarray(decoded)[..., :3] if drop == "decoder" else decoded

    async def scenario():
        registry = TypeRegistry()
        register_asset_type(registry, vault)
        registry.register(
            "IMAGE",
            encode=encode_image_array,
            decode=decode_image_array,
            meta=image_array_meta,
        )
        registry.register_asset_decoder("IMAGE", provider_id="test.alpha@1", decode=decoder)
        nodes = (Passthrough,)
        events = []
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
            on_event=events.append,
        )
        graph = Graph(
            nodes={
                "node": GraphNode(
                    "test.alpha-drop", {"image": TypedLiteral("asset<IMAGE>", ref.to_wire())}
                )
            }
        )
        for cached in (False, True):
            events.clear()
            result = await engine.run(graph, ["node"])
            assert ("node" in result.cached) == cached
            diagnostics = [event for event in events if event.kind == "value_diagnostics"]
            assert len(diagnostics) == int(drop != "none")
            if drop != "none":
                assert diagnostics[0].detail["diagnostics"] == [
                    {
                        "code": "alpha_dropped",
                        "nodeId": "node",
                        **({"inputIds": ["image"]} if drop == "node" else {"inputId": "image"}),
                        "outputId": "image",
                    }
                ]
            assert np.asarray(result.outputs["node"]["image"].resolve()).shape[-1] == (
                3 if drop != "none" and not create else 4
            )

    run_scenario(scenario())


class SemanticSource(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="test.semantic-source",
            body=(
                Output("image", IMAGE),
                Output("mask", MASK),
                Output("ordinary", IMAGE, preserve_precision=False),
                Output("view", IMAGE, preserve_precision=False),
            ),
        )

    @classmethod
    def execute(cls):
        ordinary = np.full((1, 2, 3, 3), 0.5012345, dtype=np.float32)
        ordinary[:, :, 0, 0] = 0.125
        ordinary[:, :, 2, 2] = 0.75
        return cls.outputs(
            ordinary=annotate_image(ordinary, preserve_precision=False),
            view=annotate_image(ordinary[:, :, ::2, :], preserve_precision=False),
            image=annotate_image(
                np.full((1, 8, 8, 4), 0.25, dtype=np.float32),
                alpha="premultiplied",
                color={"primaries": 9, "transfer": 16, "range": 1},
            ),
            mask=annotate_mask(
                np.full((1, 8, 8), 0.75, dtype=np.float32),
                polarity="transparency",
                semantic="alpha",
                preserve_precision=True,
            ),
        )


class SemanticPass(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="test.semantic-pass",
            body=(
                Input("image", IMAGE),
                Input("mask", MASK, mask_polarity="coverage"),
                Output("image", IMAGE),
                Output("mask", MASK),
            ),
        )

    @classmethod
    def execute(cls, image, mask):
        return cls.outputs(image=np.asarray(image).copy(), mask=np.asarray(mask).copy())


class ConditionalPrecisionPass(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="test.conditional-precision",
            body=(
                Input("image", IMAGE, allow_rounding_when={"depth": (8,), "mode": ("sdr",)}),
                Input("depth", TypeExpr.concrete(CORE_INT), default=8),
                Input("mode", TypeExpr.concrete(CORE_STRING), default="sdr"),
                Output("image", IMAGE, preserve_precision=False),
            ),
        )

    @classmethod
    def execute(cls, image, depth=8, mode="sdr"):
        return cls.outputs(image=image)


class PrecisionModeSource(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="test.precision-mode",
            body=(
                Output("mode", TypeExpr.concrete(CORE_STRING)),
                Output("depth", TypeExpr.concrete(CORE_INT)),
            ),
        )

    @classmethod
    def execute(cls):
        return cls.outputs(mode="sdr", depth=8)


class ChoicePrecisionPass(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="test.choice-precision",
            body=(
                TypeChoice(
                    "image",
                    variants=(Variant("one", IMAGE),),
                    default="one",
                    allow_rounding_when={"mode": ("sdr",), "mode.depth": (8,)},
                ),
                Choice(
                    "mode",
                    options=(
                        Option(
                            "sdr",
                            rows=(
                                Input(
                                    "depth", TypeExpr.concrete(CORE_INT), default=8, visible=False
                                ),
                            ),
                        ),
                        Option("hdr"),
                    ),
                    default="sdr",
                ),
                Output("image", IMAGE, preserve_precision=False),
            ),
        )

    @classmethod
    def execute(cls, image, mode):
        return cls.outputs(image=image.value)


SEMANTIC_NODES = (
    SemanticSource,
    SemanticPass,
    AlphaDrop,
    ConditionalPrecisionPass,
    PrecisionModeSource,
    ChoicePrecisionPass,
)


@pytest.mark.parametrize(
    "protected_input",
    ["image", "mask", "neither", "undeclared", "premultiplied", "unknown_color", "alpha", "other"],
)
@pytest.mark.parametrize(
    "return_kind", ["raw", "value", "list", "list_value", "tuple", "expansion"]
)
def test_precision_protection_survives_alpha_creation_and_mixed_media(protected_input, return_kind):
    from dinkster_protocol import ExpandedReturn, LocalExpansion, LocalNode, PresentOutput
    from dinkster_values import iter_value_tree

    registry = TypeRegistry()
    register_semantic_types(registry)
    listed = return_kind in ("list", "list_value")
    image = annotate_image(
        np.full(
            (1, 2, 3, 4 if protected_input == "premultiplied" else 3),
            1e-8 if protected_input == "premultiplied" else 0.5012345,
            dtype=np.float32,
        ),
        alpha="premultiplied" if protected_input == "premultiplied" else None,
        color={"primaries": 2, "transfer": 2, "range": 0}
        if protected_input == "unknown_color"
        else None,
        preserve_precision=protected_input == "image",
    )
    mask = annotate_mask(
        np.full((1, 2, 3), 0.4321098, dtype=np.float32),
        semantic=protected_input if protected_input in ("alpha", "other") else "selection",
        preserve_precision=protected_input == "mask",
    )

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                node_type="test.precision-source",
                body=tuple(
                    Output(name, kind)
                    if protected_input == "undeclared"
                    else Output(name, kind, preserve_precision=False)
                    for name, kind in (("image", IMAGE), ("mask", MASK))
                ),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(image=image, mask=mask)

    class Edit(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                node_type="test.precision-edit",
                body=(
                    Input(
                        "image", IMAGE, alpha_policy="create_if_missing", preserve_precision=False
                    ),
                    Input("mask", MASK, preserve_precision=False),
                    Output(
                        "image",
                        TypeExpr.tuple_of(IMAGE)
                        if return_kind == "tuple"
                        else TypeExpr.list_of(IMAGE)
                        if listed
                        else IMAGE,
                        preserve_precision=False,
                    ),
                    Output(
                        "mask",
                        TypeExpr.tuple_of(MASK)
                        if return_kind == "tuple"
                        else TypeExpr.list_of(MASK)
                        if listed
                        else MASK,
                        preserve_precision=False,
                    ),
                ),
                may_expand_graph=return_kind == "expansion",
            )

        @classmethod
        def execute(cls, image, mask) -> Any:
            arrays = {"image": np.asarray(image).copy(), "mask": np.asarray(mask).copy()}
            if return_kind == "raw":
                return cls.outputs(**arrays)
            if return_kind == "tuple":
                return cls.outputs(**{key: (array,) for key, array in arrays.items()})
            values = {key: registry.wrap(key.upper(), array) for key, array in arrays.items()}
            if return_kind == "expansion":
                return ExpandedReturn(
                    LocalExpansion((LocalNode("source", "test.precision-source", ()),)),
                    tuple((key, PresentOutput(value)) for key, value in values.items()),
                )
            if return_kind == "list":
                return cls.outputs(**{key: [value] for key, value in values.items()})
            if return_kind == "list_value":
                return cls.outputs(
                    **{
                        key: registry.wrap(f"list<{key.upper()}>", [value])
                        for key, value in values.items()
                    }
                )
            return cls.outputs(**values)

    async def scenario():
        nodes = (Source, Edit)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            nodes={
                "source": GraphNode("test.precision-source"),
                "edit": GraphNode(
                    "test.precision-edit",
                    {"image": Link("source", "image"), "mask": Link("source", "mask")},
                ),
            }
        )
        for cached in (False, True):
            result = await engine.run(graph, ["edit"])
            assert ("edit" in result.cached) == cached
            for root in result.outputs["edit"].values():
                for value in iter_value_tree(root):
                    if value.type_id in ("IMAGE", "MASK"):
                        expected = protected_input != "neither" or return_kind == "expansion"
                        assert value.meta.get("preserve_precision") is expected
                        assert media_semantics(value.resolve())["preserve_precision"] is expected
            pixels = np.asarray(result.outputs["edit"]["image"].resolve())
            selection = np.asarray(result.outputs["edit"]["mask"].resolve())
            if listed or return_kind == "tuple":
                pixels, selection = pixels[0], selection[0]
            np.testing.assert_array_equal(pixels[..., :3], image[..., :3])
            np.testing.assert_array_equal(
                pixels[..., 3], image[..., 3] if image.shape[-1] == 4 else 1
            )
            np.testing.assert_array_equal(selection, mask)

    run_scenario(scenario())


def test_compact_storage_keeps_recorded_media_edits_deferred():
    from dinkster_values import edited_image_from_array, edited_mask_from_array, materialize_media
    from dinkster_values.image_edits import EditedMedia

    image = edited_image_from_array(np.full((1, 2, 3, 3), 0.5, dtype=np.float16))
    mask = edited_mask_from_array(np.ones((1, 2, 3), dtype=np.float16))

    class ForwardEdits(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.forward-edits",
                body=(
                    Input("image", IMAGE, accepts_edits=True, preserve_precision=False),
                    Input("mask", MASK, accepts_edits=True, preserve_precision=False),
                    Output("image", IMAGE, preserve_precision=False),
                    Output("mask", MASK, preserve_precision=False),
                ),
            )

        @classmethod
        def execute(cls, image, mask):
            assert isinstance(image, EditedMedia)
            assert isinstance(mask, EditedMedia)
            return cls.outputs(image=image, mask=mask)

    async def scenario():
        registry = TypeRegistry()
        register_semantic_types(registry)
        values = {
            "image": registry.wrap("IMAGE", annotate_image(image, preserve_precision=False)),
            "mask": registry.wrap("MASK", annotate_mask(mask, preserve_precision=False)),
        }
        worker = InProcessWorker(build_node_types((ForwardEdits,)), registry)
        result = await worker.invoke(
            Invocation(
                "edits",
                "edits",
                "test.forward-edits",
                values,
                elaborate(ForwardEdits.define_schema(), dict.fromkeys(values)),
                image_storage_float16=True,
            )
        )
        assert result.error is None, result.error
        assert result.outputs is not None
        for name, original in (("image", image), ("mask", mask)):
            actual = result.outputs[name].resolve()
            assert isinstance(actual, EditedMedia)
            assert actual.source is original.source
            np.testing.assert_array_equal(materialize_media(actual), materialize_media(original))

    run_scenario(scenario())


def register_semantic_types(registry: TypeRegistry) -> None:
    from dinkster_values import register_core_types

    if CORE_INT not in registry:
        register_core_types(registry)
    for type_id, meta in (("IMAGE", image_array_meta), ("MASK", mask_array_meta)):
        registry.register(
            type_id,
            encode=encode_image_array,
            decode=decode_image_array,
            fingerprint=image_array_fingerprint(type_id),
            meta=meta,
            prepare_buffer_encoding=prepare_image_array_encoding,
            validate_encoded=validate_image_encoded,
            validate_encoded_buffer=validate_image_encoded,
            input_convert=image_input,
        )


@pytest.mark.parametrize("isolated", [False, True])
def test_media_contract_through_ordinary_worker_boundaries(tmp_path, isolated):
    from pathlib import Path

    from dinkster_workers import IsolatedWorker

    async def scenario():
        registry = TypeRegistry()
        register_semantic_types(registry)
        governor = MemoryGovernor({"ram": 4096})
        reservations = GovernorReservationService(governor)
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "media-contract"\npublisher = "dinkster"\n'
            "[pack.entry]\n"
            'nodes = "tests.test_media_contract:SEMANTIC_NODES"\n'
            'types = "tests.test_media_contract:register_semantic_types"\n'
        )
        boundary = (
            IsolatedWorker(
                manifest,
                registry,
                shm_threshold=1,
                reservations=reservations,
                extra_env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])},
            )
            if isolated
            else None
        )
        if boundary is not None:
            await boundary.start()
        try:
            events = []
            worker = boundary or InProcessWorker(
                build_node_types(SEMANTIC_NODES), registry, reservations=reservations
            )
            schemas = boundary.schemas if boundary is not None else build_schemas(SEMANTIC_NODES)
            engine = Engine(
                schemas=schemas,
                registry=registry,
                worker=worker,
                cache=MemoryLRUCache(),
                on_event=events.append,
                explain_misses=True,
            )
            graph = Graph(
                nodes={
                    "source": GraphNode("test.semantic-source"),
                    "pass": GraphNode(
                        "test.semantic-pass",
                        {
                            "image": Link("source", "image"),
                            "mask": Link("source", "mask"),
                        },
                    ),
                    "drop": GraphNode("test.alpha-drop", {"image": Link("pass", "image")}),
                }
            )
            for cached in (False, True):
                events.clear()
                result = await engine.run(graph, ["source", "pass", "drop"])
                assert ("pass" in result.cached) == cached
                assert result.outputs["source"]["ordinary"].meta.get("preserve_precision") is True
                for key in ("image", "mask"):
                    expected = SemanticSource.execute()[key]
                    value = result.outputs["pass"][key]
                    assert media_semantics(value.resolve()) == media_semantics(expected)
                    assert value.fingerprint == image_array_fingerprint(value.type_id)(expected)
                    assert encode_image_array(value.resolve()) == encode_image_array(expected)
                diagnostics = [
                    event.detail["diagnostics"]
                    for event in events
                    if event.kind == "value_diagnostics"
                ]
                assert diagnostics == [
                    [
                        {
                            "nodeId": "pass",
                            "code": "mask_polarity_mismatch",
                            "inputId": "mask",
                            "actual": "transparency",
                            "expected": "coverage",
                        }
                    ],
                    [
                        {
                            "nodeId": "drop",
                            "code": "alpha_dropped",
                            "outputId": "image",
                            "inputIds": ["image"],
                        }
                    ],
                ]
                events.clear()
                standalone = await engine.run(graph, ["source"])
                assert ("source" in standalone.cached) == cached
                if not cached:
                    (miss,) = [event for event in events if event.kind == "cache_miss"]
                    assert miss.detail["reason"] == "image-precision-changed"
                assert (
                    standalone.outputs["source"]["ordinary"].meta.get("preserve_precision") is False
                )
                np.testing.assert_array_equal(
                    standalone.outputs["source"]["ordinary"].resolve(),
                    result.outputs["source"]["ordinary"].resolve(),
                )
            for settings, rounded in (
                ({}, True),
                ({"depth": 8, "mode": "sdr"}, True),
                ({"depth": 10, "mode": "sdr"}, False),
                ({"depth": 8, "mode": "hdr"}, False),
                ({"mode": Link("mode-source", "mode")}, False),
            ):
                conditional = Graph(
                    nodes={
                        "source": GraphNode("test.semantic-source"),
                        "mode-source": GraphNode("test.precision-mode"),
                        "consumer": GraphNode(
                            "test.conditional-precision",
                            {
                                "image": Link("source", "ordinary"),
                                **settings,
                            },
                        ),
                    }
                )
                checked = await engine.run(conditional, ["consumer"], image_storage_float16=True)
                pixels = checked.outputs["consumer"]["image"]
                assert pixels.meta.get("storage_dtype") == ("fp16" if rounded else "fp32")
                expected = np.asarray(SemanticSource.execute()["ordinary"])
                if rounded:
                    expected = expected.astype(np.float16)
                np.testing.assert_array_equal(pixels.resolve(), expected)

            for settings, choices, rounded in (
                ({}, {"mode": "sdr"}, True),
                ({"mode.depth": 8}, {"mode": "sdr"}, True),
                ({"mode.depth": 10}, {"mode": "sdr"}, False),
                ({}, {"mode": "hdr"}, False),
                ({"mode.depth": Link("depth-source", "depth")}, {"mode": "sdr"}, False),
            ):
                conditional = Graph(
                    nodes={
                        "source": GraphNode("test.semantic-source"),
                        "depth-source": GraphNode("test.precision-mode"),
                        "consumer": GraphNode(
                            "test.choice-precision",
                            {"image": Link("source", "ordinary"), **settings},
                            slot_variants=choices,
                        ),
                    }
                )
                checked = await engine.run(conditional, ["consumer"], image_storage_float16=True)
                pixels = checked.outputs["consumer"]["image"]
                assert pixels.meta.get("storage_dtype") == ("fp16" if rounded else "fp32")
                expected = np.asarray(SemanticSource.execute()["ordinary"])
                if rounded:
                    expected = expected.astype(np.float16)
                np.testing.assert_array_equal(pixels.resolve(), expected)

            invocation = Invocation(
                "compact",
                "source",
                "test.semantic-source",
                {},
                schemas["test.semantic-source"],
                image_storage_float16=True,
            )
            for budget in (150, 100, 150):
                governor.set_budget("ram", budget)
                compact = await worker.invoke(invocation)
                if budget == 100:
                    assert compact.error is not None
                    continue
                assert compact.error is None, compact.error
                assert compact.outputs is not None
                ordinary = compact.outputs["ordinary"]
                assert ordinary.meta.get("storage_dtype") == "fp16"
                expected = np.full((1, 2, 3, 3), 0.50146484375, dtype=np.float32)
                expected[:, :, 0, 0] = 0.125
                expected[:, :, 2, 2] = 0.75
                np.testing.assert_array_equal(ordinary.resolve(), expected)
                assert compact.outputs["view"].meta.get("storage_dtype") == "fp16"
                np.testing.assert_array_equal(
                    compact.outputs["view"].resolve(), expected[:, :, ::2, :]
                )
                for key in ("image", "mask"):
                    assert compact.outputs[key].meta.get("storage_dtype") == "fp32"
                    np.testing.assert_array_equal(
                        compact.outputs[key].resolve(), SemanticSource.execute()[key]
                    )
                consume = Invocation(
                    "consume",
                    "pass",
                    "test.semantic-pass",
                    {"image": ordinary, "mask": compact.outputs["mask"]},
                    schemas["test.semantic-pass"],
                    image_storage_float16=True,
                )
                for expansion_budget in (100, 4096):
                    governor.set_budget("ram", expansion_budget)
                    expanded = await worker.invoke(consume)
                    if expansion_budget == 100:
                        assert expanded.error is not None
                        continue
                    assert expanded.error is None, expanded.error
                    assert expanded.outputs is not None
                    assert expanded.outputs["image"].meta.get("storage_dtype") == "fp32"
                    np.testing.assert_array_equal(expanded.outputs["image"].resolve(), expected)
        finally:
            if boundary is not None:
                await boundary.close()

    run_scenario(scenario())


@pytest.mark.parametrize("tensor", [False, True])
def test_storage_preserves_exceptional_pixels_and_small_coverage(tensor):
    torch = pytest.importorskip("torch") if tensor else None
    values: dict[str, Any] = {
        "ordinary": np.array([[[[0.125, 0.5012345, 0.75]]]], dtype=np.float32),
        "outside": np.array([[[[-0.0001, 0.5, 1.0001]]]], dtype=np.float32),
        "nonfinite": np.array([[[[float("nan"), float("inf"), 0.5]]]], dtype=np.float32),
        "small_mask": np.array([[[0, 2**-15, 0.5]]], dtype=np.float32),
        "normal_mask": np.array([[[0, 2**-14, 0.5]]], dtype=np.float32),
        "small_alpha": np.array([[[[0.5, 0.25, 0.75, 2**-15]]]], dtype=np.float32),
    }
    if torch is not None:
        values = {name: torch.from_numpy(value) for name, value in values.items()}
        values["gradient"] = torch.tensor([[[[0.125, 0.5012345, 0.75]]]], requires_grad=True)
    colors = {
        "sdr_video": {"primaries": 1, "transfer": 1, "matrix": 1, "range": 2, "bit_depth": 8},
        "srgb_video": {"primaries": 1, "transfer": 13, "matrix": 1, "range": 2, "bit_depth": 8},
        "high_bit_video": {"primaries": 1, "transfer": 13, "range": 2, "bit_depth": 10},
        "hdr_video": {"primaries": 9, "transfer": 16, "matrix": 9, "range": 2, "bit_depth": 8},
        "unknown_video": {"primaries": 1, "transfer": 13, "matrix": 2, "range": 2},
    }
    for name, color in colors.items():
        values[name] = annotate_image(values["ordinary"], color=color)

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                node_type="test.exceptional-pixels",
                body=tuple(
                    Output(name, MASK if "mask" in name else IMAGE, preserve_precision=False)
                    for name in values
                ),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(**values)

    class Forward(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                node_type="test.forward-pixels",
                body=(
                    Input("image", IMAGE, preserve_precision=False),
                    Output("image", IMAGE, preserve_precision=False),
                ),
            )

        @classmethod
        def execute(cls, image):
            return cls.outputs(image=image.detach() if torch is not None else image.view())

    class Select(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                node_type="test.select-pixels",
                body=(
                    Input("image", IMAGE, preserve_precision=False),
                    Input("spare", IMAGE, lazy=True, preserve_precision=False),
                    Output("image", IMAGE, preserve_precision=False),
                ),
            )

        @classmethod
        def check_lazy_status(cls, image, spare=None):
            return ["spare"] if float(image[0, 0, 0, 1]) > 0.5013 and spare is None else []

        @classmethod
        def execute(cls, image, spare=None):
            return cls.outputs(image=image if spare is None else spare)

    async def scenario():
        registry = TypeRegistry()
        register_semantic_types(registry)
        governor = MemoryGovernor({"ram": 4096})
        worker = InProcessWorker(
            build_node_types((Source, Forward, Select)),
            registry,
            reservations=GovernorReservationService(governor),
        )
        result = await worker.invoke(
            Invocation(
                "storage",
                "source",
                "test.exceptional-pixels",
                {},
                elaborate(Source.define_schema(), {}),
                image_storage_float16=True,
            )
        )
        assert result.error is None, result.error
        assert result.outputs is not None
        for name, value in result.outputs.items():
            compact = name in ("ordinary", "normal_mask", "sdr_video", "srgb_video")
            assert value.meta.get("storage_dtype") == ("fp16" if compact else "fp32")
            assert value.meta.get("preserve_precision") is not compact
            actual = cast("Any", value.resolve())
            if name in colors:
                assert media_semantics(actual)["color"] == colors[name]
            expected = values[name]
            if torch is not None:
                actual = actual.detach().numpy()
                expected = expected.detach().numpy()
            if name in ("ordinary", "sdr_video", "srgb_video"):
                expected = [[[[0.125, 0.50146484375, 0.75]]]]
            np.testing.assert_array_equal(actual, expected)
        assert governor.reserved("ram") == 0
        # Six stored bytes, twelve expanded bytes, nine bytes of checking scratch.
        governor.set_budget("ram", 27)
        forwarded = await worker.invoke(
            Invocation(
                "forward",
                "forward",
                "test.forward-pixels",
                {"image": result.outputs["ordinary"]},
                elaborate(Forward.define_schema(), {"image": None}),
                image_storage_float16=True,
            )
        )
        assert forwarded.error is None, forwarded.error
        assert forwarded.outputs is not None
        actual = cast("Any", forwarded.outputs["image"].resolve())
        if torch is not None:
            actual = actual.detach().numpy()
        np.testing.assert_array_equal(actual, [[[[0.125, 0.50146484375, 0.75]]]])
        assert governor.reserved("ram") == 0

        governor.set_budget("ram", 4096)
        events = []
        engine = Engine(
            schemas=build_schemas((Source, Forward, Select)),
            registry=registry,
            worker=worker,
            cache=MemoryLRUCache(),
            on_event=events.append,
            explain_misses=True,
        )
        graph = Graph(
            nodes={
                "source": GraphNode("test.exceptional-pixels"),
                "forward": GraphNode("test.forward-pixels", {"image": Link("source", "ordinary")}),
            }
        )
        for index, compact in enumerate((False, True, False, True)):
            result = await engine.run(graph, ["forward"], image_storage_float16=compact)
            assert set(result.cached) == ({"source", "forward"} if index >= 2 else set())
            value = result.outputs["forward"]["image"]
            assert value.meta.get("storage_dtype") == ("fp16" if compact else "fp32")
            actual = cast("Any", value.resolve())
            if torch is not None:
                actual = actual.detach().numpy()
            expected = np.array(
                [[[[0.125, 0.50146484375 if compact else 0.5012345, 0.75]]]], dtype=np.float32
            )
            np.testing.assert_array_equal(actual, expected)
        assert any(event.detail.get("reason") == "image-storage-changed" for event in events)
        selective = Graph(
            nodes={
                "source": GraphNode("test.exceptional-pixels"),
                "unused": GraphNode("test.exceptional-pixels"),
                "select": GraphNode(
                    "test.select-pixels",
                    {
                        "image": Link("source", "ordinary"),
                        "spare": Link("unused", "ordinary"),
                    },
                ),
            }
        )
        selected = await engine.run(selective, ["select"], image_storage_float16=True)
        assert "unused" not in selected.executed + selected.cached
        value = selected.outputs["select"]["image"]
        assert value.meta.get("storage_dtype") == "fp32"
        actual = cast("Any", value.resolve())
        if torch is not None:
            actual = actual.detach().numpy()
        np.testing.assert_array_equal(
            actual, np.array([[[[0.125, 0.5012345, 0.75]]]], dtype=np.float32)
        )

    run_scenario(scenario())
