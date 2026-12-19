"""Typed assets end to end.

The pinned rules this file proves: the runtime grammar grows exactly one
constructor (``asset<id>``, recursive with ``list<...>``); an asset<T>
value is the base asset envelope with a parametric stamp; the ONLY
coercions are asset-originated (``asset<T> -> T``, ``list<asset<T>> ->
list<T>``, ``asset<list<T>> -> list<T>``, and ``list<asset<T>> -> T``
through a registered batch merge as the terminal step); plain list/scalar
bridging stays a structural error; coerced cache identity is source
digest(s) + provider identities, never decoded bytes; decode runs in the
worker, planning and cache identity in the engine, and both consume ONE
planner so they can never disagree.
"""

from __future__ import annotations

import wave
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
from dinkster_assets import AssetRef, digest_bytes, register_asset_type
from dinkster_assets.audio import register_audio_value_type
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, ExecutionError, GraphValidationError
from dinkster_graph import Graph, GraphNode, Link, TypedLiteral
from dinkster_inference_wire.media_wire import register_media_types
from dinkster_schema import (
    AssetWidget,
    FileReader,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    WidgetRepresentation,
    WidgetRepresentations,
    build_node_types,
    build_schemas,
    schema_from_wire,
    schema_to_wire,
)
from dinkster_values import (
    AUDIO_TYPE,
    CORE_STRING,
    TypeRegistry,
    decode_image_file,
    register_core_types,
)
from dinkster_values.audio_codec import audio_window
from dinkster_workers import InProcessWorker
from PIL import Image

from tests.async_scenarios import run_scenario

# ---------------------------------------------------------------------------
# Grammar


# ---------------------------------------------------------------------------
# TypeExpr model + wire


IMAGE = TypeExpr.concrete("IMAGE")


# ---------------------------------------------------------------------------
# Registry: parametric wrap + provider registration rules


# ---------------------------------------------------------------------------
# Planner: the closed coercion vocabulary


# ---------------------------------------------------------------------------
# Type-variable solving through the asset constructor


# ---------------------------------------------------------------------------
# The test node set: plain string consumers fed by asset stamps


STRING = TypeExpr.concrete(CORE_STRING)


class Upper(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="ta.upper",
            display_name="Upper",
            category="test",
            body=(Input("text", STRING), Output("text", STRING)),
        )

    @classmethod
    def execute(cls, *, text: str) -> Mapping[str, object]:
        assert isinstance(text, str), f"coercion must deliver str, got {type(text)}"
        return cls.outputs(text=text.upper())


class AssetUpper(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="ta.asset_upper",
            display_name="Asset Upper",
            category="test",
            body=(
                Input(
                    "text",
                    STRING,
                    widget=WidgetRepresentations(
                        (
                            WidgetRepresentation("picker", AssetWidget()),
                            WidgetRepresentation("alternate-picker", AssetWidget()),
                        ),
                        default="picker",
                        user_switchable=True,
                    ),
                ),
                Output("text", STRING),
            ),
        )

    @classmethod
    def execute(cls, *, text: str) -> Mapping[str, object]:
        assert isinstance(text, str), f"coercion must deliver str, got {type(text)}"
        return cls.outputs(text=text.upper())


class Join(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="ta.join",
            display_name="Join",
            category="test",
            body=(Input("texts", TypeExpr.list_of(STRING)), Output("text", STRING)),
        )

    @classmethod
    def execute(cls, *, texts: Sequence[str]) -> Mapping[str, object]:
        assert all(isinstance(t, str) for t in texts)
        return cls.outputs(text="|".join(texts))


TA_NODES = (Upper, AssetUpper, Join)
SCHEMAS = build_schemas(TA_NODES)


class DirResolver:
    """Digest -> path over one directory of pre-hashed files."""

    def __init__(self, files: Mapping[str, Path]) -> None:
        self._files = dict(files)

    def resolve(self, digest: str) -> Path | None:
        return self._files.get(digest)


def store_assets(tmp_path: Path, *texts: str) -> tuple[DirResolver, list[dict[str, object]]]:
    """Write each text as a file; return a resolver plus wire descriptors
    (what an asset-typed literal carries: identity, never a path)."""
    files: dict[str, Path] = {}
    wires: list[dict[str, object]] = []
    for index, text in enumerate(texts):
        data = text.encode("utf-8")
        digest = digest_bytes(data)
        path = tmp_path / f"asset{index}.txt"
        path.write_bytes(data)
        files[digest] = path
        wires.append({"digest": digest, "name": path.name, "size": len(data)})
    return DirResolver(files), wires


def make_engine(
    resolver: DirResolver,
    *,
    decoder_id: str = "t.text@1",
    merger_id: str | None = "t.join@1",
    register_providers: bool = True,
    cache: MemoryLRUCache | None = None,
) -> Engine:
    registry = TypeRegistry()
    register_core_types(registry)
    register_asset_type(registry, resolver)
    if register_providers:
        registry.register_asset_decoder(
            "STRING",
            provider_id=decoder_id,
            decode=lambda ref: ref.read_bytes().decode("utf-8"),  # type: ignore[union-attr]
        )
        if merger_id is not None:
            registry.register_batch_merge(
                "STRING",
                provider_id=merger_id,
                merge=lambda items: "+".join(str(i) for i in items),
            )
    return Engine(
        schemas=SCHEMAS,
        registry=registry,
        worker=InProcessWorker(build_node_types(TA_NODES), registry),
        cache=cache if cache is not None else MemoryLRUCache(),
    )


# ---------------------------------------------------------------------------
# Graph validation


def asset_literal(*wires: object) -> TypedLiteral:
    if len(wires) == 1:
        return TypedLiteral("asset<STRING>", wires[0])
    return TypedLiteral("list<asset<STRING>>", list(wires))


# ---------------------------------------------------------------------------
# Execution: decode / lift / merge through the engine + worker


def test_decode_lift_and_merge_execute(tmp_path: Path) -> None:
    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha", "beta")
        engine = make_engine(resolver)

        decode = await engine.run(
            Graph(nodes={"u": GraphNode("ta.upper", {"text": asset_literal(wires[0])})}),
            ["u"],
        )
        assert decode.outputs["u"]["text"].resolve() == "ALPHA"

        lift = await engine.run(
            Graph(nodes={"j": GraphNode("ta.join", {"texts": asset_literal(wires[0], wires[1])})}),
            ["j"],
        )
        assert lift.outputs["j"]["text"].resolve() == "alpha|beta"

        merge = await engine.run(
            Graph(nodes={"u": GraphNode("ta.upper", {"text": asset_literal(wires[0], wires[1])})}),
            ["u"],
        )
        assert merge.outputs["u"]["text"].resolve() == "ALPHA+BETA"

    run_scenario(scenario())


def test_asset_widget_scalar_decodes_stamped_asset(tmp_path: Path) -> None:
    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha")
        result = await make_engine(resolver).run(
            Graph(nodes={"u": GraphNode("ta.asset_upper", {"text": asset_literal(wires[0])})}),
            ["u"],
        )
        assert result.outputs["u"]["text"].resolve() == "ALPHA"

    run_scenario(scenario())


def test_asset_widget_scalar_merges_stamped_asset_list(tmp_path: Path) -> None:
    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha", "beta")
        result = await make_engine(resolver).run(
            Graph(nodes={"u": GraphNode("ta.asset_upper", {"text": asset_literal(*wires)})}),
            ["u"],
        )
        assert result.outputs["u"]["text"].resolve() == "ALPHA+BETA"

    run_scenario(scenario())


def test_asset_widget_scalar_unstamped_literal_fails_structurally(tmp_path: Path) -> None:
    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha")
        graph = Graph(nodes={"u": GraphNode("ta.asset_upper", {"text": wires[0]})})
        with pytest.raises(GraphValidationError) as err:
            await make_engine(resolver).run(graph, ["u"])
        assert [d.code for d in err.value.diagnostics] == ["unstamped-asset-widget-literal"]

        class Place(Node):
            @classmethod
            def define_schema(cls) -> NodeSchema:
                return NodeSchema(
                    "ta.place",
                    body=(
                        Input("text", STRING, widget=AssetWidget(place=True)),
                        Output("text", STRING),
                    ),
                )

            @classmethod
            def execute(cls, *, text: str) -> Mapping[str, object]:
                return cls.outputs(text=text)

        registry = TypeRegistry()
        register_core_types(registry)
        engine = Engine(
            schemas=build_schemas([Place]),
            worker=InProcessWorker(build_node_types([Place]), registry),
            registry=registry,
            cache=MemoryLRUCache(),
        )
        result = await engine.run(
            Graph(nodes={"p": GraphNode("ta.place", {"text": "mounts/output/portraits"})}), ["p"]
        )
        assert result.outputs["p"]["text"].resolve() == "mounts/output/portraits"

    run_scenario(scenario())


def test_media_file_row_keeps_plain_files_and_accepts_made_content(tmp_path: Path) -> None:
    class ReadFile(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.read_file",
                body=(
                    Input(
                        "image",
                        TypeExpr.union("ASSET", "IMAGE"),
                        widget=AssetWidget(kind="media/image"),
                        file_reader=FileReader("test.read_file", "image", "image"),
                    ),
                    Output("image", IMAGE),
                ),
            )

        @classmethod
        def execute(cls, *, image: object) -> Mapping[str, object]:
            return cls.outputs(
                image=decode_image_file(image) if isinstance(image, AssetRef) else image
            )

    class MadeImage(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema("test.made_image", body=(Output("image", IMAGE),))

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(image=np.array([[[[0.125, 0.25, 0.75]]]], dtype=np.float32))

    async def scenario() -> None:
        path = tmp_path / "picked.png"
        Image.new("RGB", (2, 1), (17, 63, 201)).save(path)
        data = path.read_bytes()
        digest = digest_bytes(data)
        resolver = DirResolver({digest: path})
        wire = {"digest": digest, "name": path.name, "size": len(data)}
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, resolver)
        register_media_types(registry)
        nodes = (ReadFile, MadeImage)
        schemas = {
            name: schema_from_wire(schema_to_wire(schema))
            for name, schema in build_schemas(nodes).items()
        }
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        picked = await engine.run(
            Graph(nodes={"read": GraphNode("test.read_file", {"image": wire})}), ["read"]
        )
        np.testing.assert_array_equal(
            picked.outputs["read"]["image"].resolve(), [[[[17, 63, 201], [17, 63, 201]]]]
        )
        made = await engine.run(
            Graph(
                nodes={
                    "made": GraphNode("test.made_image"),
                    "read": GraphNode("test.read_file", {"image": Link("made", "image")}),
                }
            ),
            ["read"],
        )
        np.testing.assert_array_equal(
            made.outputs["read"]["image"].resolve(), [[[[0.125, 0.25, 0.75]]]]
        )

    run_scenario(scenario())


@pytest.mark.parametrize("accepts_storage", (False, True))
def test_audio_asset_decodes_for_an_audio_input(tmp_path: Path, accepts_storage: bool) -> None:
    class Audio(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "ta.audio",
                body=(
                    Input("audio", TypeExpr.concrete(AUDIO_TYPE), accepts_storage=accepts_storage),
                    Output("audio", TypeExpr.concrete(AUDIO_TYPE)),
                ),
            )

        @classmethod
        def execute(cls, *, audio: object) -> Mapping[str, object]:
            return cls.outputs(audio=audio_window(audio, 0, 3))

    async def scenario() -> None:
        samples = np.array([[[-0.5, 0.25, 0.75], [0.125, -0.75, 0.5]]], dtype=np.float32)
        path = tmp_path / "recording.wav"
        with wave.open(str(path), "wb") as output:
            output.setnchannels(2)
            output.setsampwidth(2)
            output.setframerate(12000)
            output.writeframes((samples[0].T * 32768).astype("<i2").tobytes())
            if accepts_storage:
                # Six minutes exceeds the 32 MiB full-waveform budget; the node reads three frames.
                output.writeframes(b"\0" * ((12000 * 360 - 3) * 4))
        data = path.read_bytes()
        digest = digest_bytes(data)
        resolver = DirResolver({digest: path})
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, resolver)
        register_audio_value_type(registry, AUDIO_TYPE, resolver)
        nodes = (Audio,)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        result = await engine.run(
            Graph(
                nodes={
                    "record": GraphNode(
                        "ta.audio",
                        {
                            "audio": TypedLiteral(
                                f"asset<{AUDIO_TYPE}>",
                                {"digest": digest, "name": path.name, "size": len(data)},
                            )
                        },
                    ),
                }
            ),
            ["record"],
        )
        decoded = audio_window(result.outputs["record"]["audio"].resolve(), 0, 3)
        assert decoded["sample_rate"] == 12000
        np.testing.assert_array_equal(decoded["waveform"], samples)

    run_scenario(scenario())


def test_asset_of_list_decodes_to_the_whole_list(tmp_path: Path) -> None:
    """One asset -> list<T> through its own list-target decoder."""

    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha\nbeta")
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, resolver)
        registry.register_asset_decoder(
            "list<STRING>",
            provider_id="t.lines@1",
            decode=lambda ref: ref.read_bytes().decode("utf-8").splitlines(),  # type: ignore[union-attr]
        )
        engine = Engine(
            schemas=SCHEMAS,
            registry=registry,
            worker=InProcessWorker(build_node_types(TA_NODES), registry),
            cache=MemoryLRUCache(),
        )
        result = await engine.run(
            Graph(
                nodes={
                    "j": GraphNode(
                        "ta.join",
                        {"texts": TypedLiteral("asset<list<STRING>>", wires[0])},
                    )
                }
            ),
            ["j"],
        )
        assert result.outputs["j"]["text"].resolve() == "alpha|beta"

    run_scenario(scenario())


def test_provider_identity_keys_the_cache(tmp_path: Path) -> None:
    """Same asset, same decoder identity -> cache hit across engines; a
    bumped decoder identity -> miss. Identity is the digest + provider ids,
    never the decoded bytes."""

    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha")
        graph = Graph(nodes={"u": GraphNode("ta.upper", {"text": asset_literal(wires[0])})})
        cache = MemoryLRUCache()

        first = await make_engine(resolver, cache=cache).run(graph, ["u"])
        assert first.executed == ("u",)
        same = await make_engine(resolver, cache=cache).run(graph, ["u"])
        assert same.cached == ("u",)
        bumped = await make_engine(resolver, decoder_id="t.text@2", cache=cache).run(graph, ["u"])
        assert bumped.executed == ("u",)

    run_scenario(scenario())


def test_merger_identity_keys_the_cache(tmp_path: Path) -> None:
    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha", "beta")
        graph = Graph(
            nodes={"u": GraphNode("ta.upper", {"text": asset_literal(wires[0], wires[1])})}
        )
        cache = MemoryLRUCache()
        first = await make_engine(resolver, cache=cache).run(graph, ["u"])
        assert first.executed == ("u",)
        bumped = await make_engine(resolver, merger_id="t.join@2", cache=cache).run(graph, ["u"])
        assert bumped.executed == ("u",)

    run_scenario(scenario())


def test_different_stamps_on_the_same_asset_never_share_a_cache_entry(
    tmp_path: Path,
) -> None:
    """The stamp is part of cache identity: the same AssetRef under
    asset<STRING> vs asset<INT> shares a content fingerprint but
    must miss the cache and re-solve the output stamp (a generic
    asset<T> -> asset<T> node's output type depends on the stamp alone)."""

    class Identity(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            T = TypeExpr.variable("T")
            return NodeSchema(
                node_type="ta.identity",
                display_name="Identity",
                category="test",
                body=(Input("ref", TypeExpr.asset_of(T)), Output("ref", TypeExpr.asset_of(T))),
            )

        @classmethod
        def execute(cls, *, ref: AssetRef) -> Mapping[str, object]:
            return cls.outputs(ref=ref)

    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha")
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, resolver)
        nodes = (Identity,)
        cache = MemoryLRUCache()
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=cache,
        )

        def graph(stamp: str) -> Graph:
            return Graph(
                nodes={"i": GraphNode("ta.identity", {"ref": TypedLiteral(stamp, wires[0])})}
            )

        first = await engine.run(graph("asset<STRING>"), ["i"])
        assert first.executed == ("i",)
        assert first.outputs["i"]["ref"].type_id == "asset<STRING>"

        restamped = await engine.run(graph("asset<INT>"), ["i"])
        assert restamped.executed == ("i",)  # different stamp, never a hit
        assert restamped.outputs["i"]["ref"].type_id == "asset<INT>"

        again = await engine.run(graph("asset<STRING>"), ["i"])
        assert again.cached == ("i",)  # same stamp still hits

    run_scenario(scenario())


def test_missing_providers_fail_validation_in_the_engine(tmp_path: Path) -> None:
    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha")
        engine = make_engine(resolver, register_providers=False)
        graph = Graph(nodes={"u": GraphNode("ta.upper", {"text": asset_literal(wires[0])})})
        with pytest.raises(GraphValidationError) as err:
            await engine.run(graph, ["u"])
        assert any(d.code == "asset-coercion-unavailable" for d in err.value.diagnostics)

    run_scenario(scenario())


def test_decode_failure_is_a_node_error(tmp_path: Path) -> None:
    """A decoder that blows up fails THAT node with the coercion named -
    an ordinary node error, never a worker crash."""

    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha")
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, resolver)
        registry.register_asset_decoder(
            "STRING",
            provider_id="t.broken@1",
            decode=lambda ref: (_ for _ in ()).throw(ValueError("corrupt")),
        )
        engine = Engine(
            schemas=SCHEMAS,
            registry=registry,
            worker=InProcessWorker(build_node_types(TA_NODES), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(nodes={"u": GraphNode("ta.upper", {"text": asset_literal(wires[0])})})
        with pytest.raises(ExecutionError) as err:
            await engine.run(graph, ["u"])
        assert "coercing asset<STRING>" in str(err.value)
        assert "corrupt" in str(err.value)

    run_scenario(scenario())


def test_declared_asset_inputs_still_receive_refs(tmp_path: Path) -> None:
    """A destination that accepts the asset AS-IS never coerces: an input
    declared asset_of(...) receives the AssetRef itself."""

    class Inspect(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="ta.inspect",
                display_name="Inspect",
                category="test",
                body=(Input("ref", TypeExpr.asset_of(STRING)), Output("name", STRING)),
            )

        @classmethod
        def execute(cls, *, ref: AssetRef) -> Mapping[str, object]:
            assert isinstance(ref, AssetRef), type(ref)
            return cls.outputs(name=ref.name)

    async def scenario() -> None:
        resolver, wires = store_assets(tmp_path, "alpha")
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry, resolver)
        registry.register_asset_decoder(
            "STRING",
            provider_id="t.text@1",
            decode=lambda ref: ref.read_bytes().decode("utf-8"),  # type: ignore[union-attr]
        )
        nodes = (Inspect,)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        result = await engine.run(
            Graph(nodes={"i": GraphNode("ta.inspect", {"ref": asset_literal(wires[0])})}),
            ["i"],
        )
        assert result.outputs["i"]["name"].resolve() == "asset0.txt"

    run_scenario(scenario())


# ---------------------------------------------------------------------------
# Current schema wire


def test_current_wire_round_trips_asset_schemas() -> None:
    class Loader(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="ta.load",
                display_name="Load",
                category="test",
                body=(
                    Input("source", TypeExpr.asset_of(IMAGE)),
                    Output("images", TypeExpr.list_of(TypeExpr.asset_of(IMAGE))),
                ),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:  # pragma: no cover - schema only
            raise NotImplementedError

    wire = schema_to_wire(Loader.schema())
    assert wire["schemaVersion"] == 3
    assert schema_from_wire(wire) == Loader.schema()
