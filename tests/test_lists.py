"""List and tuple values through schemas, engines, worker boundaries and caches."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from dinkster_caches import MemoryLRUCache, encode_entry
from dinkster_engine import Engine, ExecutionError
from dinkster_graph import (
    PORTS_NODE_ID,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    RegionOutput,
    validate,
)
from dinkster_schema import (
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    build_node_types,
    build_schemas,
)
from dinkster_values import (
    CORE_COMBO,
    ResourceHandle,
    TypeRegistry,
    Value,
    list_children,
    list_type_id,
    make_list_value,
    register_core_types,
    register_resource_handle_type,
    value_resource_ids,
)
from dinkster_workers import InProcessWorker
from dinkster_workers.boundary import ValueCodec

from tests.async_scenarios import run_scenario

RESOURCE_HANDLE_TYPE = "test.handle"

# -- grammar and TypeExpr ---------------------------------------------------


# -- value envelopes --------------------------------------------------------


def make_registry() -> TypeRegistry:
    registry = TypeRegistry()
    register_core_types(registry)
    return registry


def test_list_fingerprint_is_order_sensitive_and_stable() -> None:
    registry = make_registry()
    a = registry.wrap("list<INT>", [1, 2, 3])
    b = registry.wrap("list<INT>", [1, 2, 3])
    c = registry.wrap("list<INT>", [3, 2, 1])
    d = registry.wrap("list<INT>", [1, 2])
    assert a.fingerprint == b.fingerprint
    assert a.fingerprint != c.fingerprint
    assert a.fingerprint != d.fingerprint


@pytest.mark.parametrize("nested", [False, True])
def test_wrap_combo_lists_preserves_scalar_types_across_boundary(nested: bool) -> None:
    registry = make_registry()
    selected = ["ok", 1, True, 1.5, "1", False, 0]
    children = [registry.wrap(CORE_COMBO, item) for item in selected]
    element_type = "list<COMBO>" if nested else CORE_COMBO
    raw = [selected] if nested else selected
    wrapped = [make_list_value(CORE_COMBO, children)] if nested else children
    value = registry.wrap(list_type_id(element_type), raw)
    assert value.fingerprint == make_list_value(element_type, wrapped).fingerprint
    codec = ValueCodec(registry, use_shm=False, accept_shm=False)
    blobs: list[bytes] = []
    wire, _ = codec.encode(value, blobs, [])
    decoded, _ = codec.decode(wire, blobs, [])
    result = decoded.resolve()
    assert isinstance(result, list)
    if nested:
        result = result[0]
        assert isinstance(result, list)
    assert result == selected
    assert [type(item) for item in result] == [type(item) for item in selected]
    assert decoded.fingerprint == value.fingerprint


def _handle_value(registry: TypeRegistry, rid: str, device: str = "cuda:0"):
    handle = ResourceHandle(
        resource_id=rid,
        kind="gpu",
        residency={"gpu": device},
        cost={f"vram:{device}": 100},
        obj=object(),
    )
    return registry.wrap(RESOURCE_HANDLE_TYPE, handle)


# -- engine end to end ------------------------------------------------------


class IntPrimitive(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete("INT")
        return NodeSchema(
            "dinkster.int",
            body=(Input("value", integer), Output("value", integer)),
        )

    @classmethod
    def execute(cls, *, value: int) -> Mapping[str, object]:
        return cls.outputs(value=value)


class StringPrimitive(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        string = TypeExpr.concrete("STRING")
        return NodeSchema(
            "dinkster.string",
            body=(Input("value", string), Output("value", string)),
        )

    @classmethod
    def execute(cls, *, value: str) -> Mapping[str, object]:
        return cls.outputs(value=value)


class MakeTuple(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "std.tuple.make",
            body=(
                Input("first", TypeExpr.variable("A")),
                Input("second", TypeExpr.variable("B")),
                Output("tuple", TypeExpr.tuple_of(TypeExpr.variable("A"), TypeExpr.variable("B"))),
            ),
        )

    @classmethod
    def execute(cls, *, first: object, second: object) -> Mapping[str, object]:
        return cls.outputs(tuple=(first, second))


class GetTupleItem(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "std.tuple.get",
            body=(
                Input("tuple", TypeExpr.variable("Tuple")),
                Input("index", TypeExpr.concrete("INT"), default=0),
                Output("item", TypeExpr.tuple_element("tuple", "index")),
            ),
        )

    @classmethod
    def execute(cls, *, tuple: tuple[object, ...], index: int) -> Mapping[str, object]:
        return cls.outputs(item=tuple[index])


class AddInts(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete("INT")
        return NodeSchema(
            "std.math.add_ints",
            body=(Input("a", integer), Input("b", integer), Output("sum", integer)),
        )

    @classmethod
    def execute(cls, *, a: int, b: int) -> Mapping[str, object]:
        return cls.outputs(sum=a + b)


TUPLE_NODES = (MakeTuple, GetTupleItem, IntPrimitive, StringPrimitive, AddInts)


class MakeRange(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.make_range",
            body=(
                Input("count", TypeExpr.concrete("INT")),
                Output("values", TypeExpr.list_of(TypeExpr.concrete("INT"))),
            ),
        )

    @classmethod
    def execute(cls, count: int) -> Mapping[str, object]:
        return cls.outputs(values=list(range(count)))


class SumList(Node):
    saw: list[object] = []

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.sum_list",
            body=(
                Input("values", TypeExpr.list_of(TypeExpr.concrete("INT"))),
                Output("total", TypeExpr.concrete("INT")),
            ),
        )

    @classmethod
    def execute(cls, values: list[int]) -> Mapping[str, object]:
        cls.saw.append(values)
        return cls.outputs(total=sum(values))


class BadListOutput(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.bad_list_output",
            body=(Output("values", TypeExpr.list_of(TypeExpr.concrete("INT"))),),
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(values=7)  # not a sequence: contract error


LIST_NODES: tuple[type[Node], ...] = (MakeRange, SumList, BadListOutput)


class CollectIndependentValues(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.collect-independent",
            body=(
                Input("left", TypeExpr.wildcard()),
                Input("right", TypeExpr.wildcard()),
                Output("values", TypeExpr.list_of(TypeExpr.wildcard())),
            ),
            input_values=True,
        )

    @classmethod
    def execute(
        cls, *, left: object, right: object, input_values: Mapping[str, Value]
    ) -> Mapping[str, object]:
        return cls.outputs(values=[input_values["left"], input_values["right"]])


class PickIndependentValue(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.pick-independent",
            body=(
                Input("values", TypeExpr.list_of(TypeExpr.wildcard())),
                Output("item", TypeExpr.wildcard()),
            ),
            input_values=True,
        )

    @classmethod
    def execute(
        cls, *, values: list[object], input_values: Mapping[str, Value]
    ) -> Mapping[str, object]:
        children = list_children(input_values["values"])
        assert children is not None
        return cls.outputs(item=children[-1])


HETEROGENEOUS_NODES = (
    CollectIndependentValues,
    PickIndependentValue,
    IntPrimitive,
    StringPrimitive,
)


@pytest.mark.parametrize("in_process", [False, True])
def test_heterogeneous_lists_cross_ordinary_hosts_and_persistent_cache(
    tmp_path: Path, in_process: bool
) -> None:
    from dinkster.compose import PackSpec, compose_serving

    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        module = f"mixed_list_fixture_{in_process}"
        (tmp_path / f"{module}.py").write_text("from tests.test_lists import HETEROGENEOUS_NODES\n")
        manifest.write_text(
            '[pack]\nname="mixed-list-test"\npublisher="dinkster"\n'
            'namespaces=["test","dinkster"]\n[pack.entry]\n'
            f'nodes="{module}:HETEROGENEOUS_NODES"\n'
        )
        composition = await compose_serving(
            [PackSpec(manifest, in_process=in_process, trust_reserved=True)],
            include_default_packs=False,
            cache_mode="layered",
            cache_dir=tmp_path / "cache",
        )
        try:
            graph = Graph(
                nodes={
                    "number": GraphNode("dinkster.int", {"value": 29}),
                    "text": GraphNode("dinkster.string", {"value": "seven"}),
                    "mixed": GraphNode(
                        "test.collect-independent",
                        {"left": Link("text", "value"), "right": Link("number", "value")},
                    ),
                    "reverse": GraphNode(
                        "test.collect-independent",
                        {"left": Link("number", "value"), "right": Link("text", "value")},
                    ),
                    "selected": GraphNode(
                        "test.pick-independent", {"values": Link("mixed", "values")}
                    ),
                }
            )
            for run in range(2):
                engine = composition.make_engine(lambda _event: None)
                result = await engine.run(graph, ["mixed", "reverse", "selected"])
                assert result.outputs["mixed"]["values"].type_id == "list<*>"
                assert result.outputs["mixed"]["values"].resolve() == ["seven", 29]
                assert result.outputs["reverse"]["values"].resolve() == [29, "seven"]
                assert result.outputs["selected"]["item"].type_id == "INT"
                assert result.outputs["selected"]["item"].resolve() == 29
                if run:
                    assert result.executed == ()
                    assert set(result.cached) == set(graph.nodes)
                await composition.flush_caches()
        finally:
            await composition.close()

    run_scenario(scenario())


def test_cross_process_input_values_forwards_unregistered_group_and_lazy_values(
    tmp_path: Path,
) -> None:
    from dinkster.compose import PackSpec, compose_serving

    producer_dir = tmp_path / "opaque_producer"
    producer_dir.mkdir()
    (producer_dir / "opaque_producer_nodes.py").write_text(
        """from __future__ import annotations

from collections.abc import Mapping, Sequence

from dinkster_api.v1 import CORE_STRING, Input, Node, NodeSchema, Output, TypeExpr

ITEM_TYPE = "opaque_producer.item"


def register_types(registry) -> None:
    registry.register(
        ITEM_TYPE,
        encode=lambda text: text.encode("utf-8"),
        decode=lambda data: data.decode("utf-8"),
    )


class MakeItem(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="opaque_producer.make",
            body=(
                Input("label", TypeExpr.concrete(CORE_STRING)),
                Output("item", TypeExpr.concrete(ITEM_TYPE)),
            ),
        )

    @classmethod
    def execute(cls, *, label: str) -> Mapping[str, object]:
        return cls.outputs(item=label)


class ReadItems(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="opaque_producer.read_list",
            body=(
                Input("items", TypeExpr.list_of(TypeExpr.concrete(ITEM_TYPE))),
                Output("labels", TypeExpr.list_of(TypeExpr.concrete(CORE_STRING))),
            ),
        )

    @classmethod
    def execute(cls, *, items: Sequence[str]) -> Mapping[str, object]:
        return cls.outputs(labels=list(items))


class ReadOne(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="opaque_producer.read_one",
            body=(
                Input("item", TypeExpr.concrete(ITEM_TYPE)),
                Output("label", TypeExpr.concrete(CORE_STRING)),
            ),
        )

    @classmethod
    def execute(cls, *, item: str) -> Mapping[str, object]:
        return cls.outputs(label=item)


NODES = [MakeItem, ReadItems, ReadOne]
""",
        encoding="utf-8",
    )
    (producer_dir / "dinkster-pack.toml").write_text(
        '[pack]\nname = "opaque-producer"\npublisher = "dinkster"\n'
        'namespaces = ["opaque_producer"]\n'
        '[pack.entry]\nnodes = "opaque_producer_nodes:NODES"\n'
        'types = "opaque_producer_nodes:register_types"\n',
        encoding="utf-8",
    )

    collector_dir = tmp_path / "opaque_collector"
    collector_dir.mkdir()
    (collector_dir / "opaque_collector_nodes.py").write_text(
        """from __future__ import annotations

from collections.abc import Mapping

from dinkster_api.v1 import (
    CORE_STRING,
    AbsentOutput,
    Group,
    Input,
    Item,
    Members,
    Node,
    NodeSchema,
    Numbered,
    Output,
    TypeExpr,
    Value,
    list_children,
    member_id,
)

T = TypeExpr.variable("T")


class CollectGroup(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="opaque_collector.collect",
            body=(
                Group(
                    "inputs",
                    value=Input("input", T, accepts_list=True),
                    min_members=1,
                    optional_after_minimum=True,
                    keys=Numbered("input", start=0),
                ),
                Output("list", TypeExpr.list_of(T)),
            ),
            input_values=True,
        )

    @classmethod
    def execute(
        cls, *, inputs: Members[Item], input_values: Mapping[str, Value]
    ) -> Mapping[str, object]:
        items: list[Value] = []
        for member in inputs:
            value = input_values[member_id("inputs", member.key)]
            if TypeExpr.runtime_cardinality(value.type_id) == "list":
                children = list_children(value)
                assert children is not None
                items.extend(children)
            else:
                items.append(value)
        return cls.outputs(list=items)


class LazyFirst(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="opaque_collector.lazy_first",
            body=(
                Group(
                    "values",
                    value=Input("value", T, required=False, on_absent="accept", lazy=True),
                    min_members=2,
                    keys=Numbered("", start=1),
                ),
                Output("value", T, optional=True),
            ),
            input_values=True,
        )

    @classmethod
    def check_lazy_status(
        cls, *, values: Members[Item], input_values: Mapping[str, Value]
    ) -> tuple[str, ...]:
        for member in values:
            input_id = member_id("values", member.key)
            if input_id not in input_values:
                return (input_id,)
            if input_values[input_id].type_id != "core.absent":
                return ()
        return ()

    @classmethod
    def execute(
        cls, *, values: Members[Item], input_values: Mapping[str, Value]
    ) -> Mapping[str, object]:
        for member in values:
            input_id = member_id("values", member.key)
            value = input_values.get(input_id)
            if value is not None and value.type_id != "core.absent":
                return cls.outputs(value=value)
        return cls.outputs(value=AbsentOutput("none"))


class StrictRead(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="opaque_collector.strict",
            body=(
                Input("value", TypeExpr.wildcard()),
                Output("text", TypeExpr.concrete(CORE_STRING)),
            ),
        )

    @classmethod
    def execute(cls, *, value: object) -> Mapping[str, object]:
        return cls.outputs(text=str(value))


NODES = [CollectGroup, LazyFirst, StrictRead]
""",
        encoding="utf-8",
    )
    (collector_dir / "dinkster-pack.toml").write_text(
        '[pack]\nname = "opaque-collector"\npublisher = "dinkster"\n'
        'namespaces = ["opaque_collector"]\n'
        '[pack.entry]\nnodes = "opaque_collector_nodes:NODES"\n',
        encoding="utf-8",
    )

    async def scenario() -> None:
        composition = await compose_serving(
            [
                PackSpec(producer_dir / "dinkster-pack.toml", in_process=False),
                PackSpec(collector_dir / "dinkster-pack.toml", in_process=False),
            ],
            include_default_packs=False,
        )
        try:
            engine = composition.make_engine(lambda _event: None)

            plain = Graph(
                nodes={
                    "a": GraphNode("opaque_producer.make", {"label": "first"}),
                    "b": GraphNode("opaque_producer.make", {"label": "second"}),
                    "c": GraphNode("opaque_producer.make", {"label": "third"}),
                    "collect": GraphNode(
                        "opaque_collector.collect",
                        {
                            "inputs.input2": Link("c", "item"),
                            "inputs.input0": Link("a", "item"),
                            "inputs.input1": Link("b", "item"),
                        },
                    ),
                    "read": GraphNode(
                        "opaque_producer.read_list", {"items": Link("collect", "list")}
                    ),
                }
            )
            plain_result = await engine.run(plain, ["read"])
            assert plain_result.outputs["read"]["labels"].resolve() == ["third", "first", "second"]

            item_expr = TypeExpr.concrete("opaque_producer.item")
            region_graph = Graph(
                nodes={
                    "a": GraphNode("opaque_producer.make", {"label": "first"}),
                    "b": GraphNode("opaque_producer.make", {"label": "second"}),
                    "c": GraphNode("opaque_producer.make", {"label": "third"}),
                    "sub": RegionNode(
                        kind="repeat",
                        count_port="count",
                        ports={
                            "count": TypeExpr.concrete("INT"),
                            "in0": item_expr,
                            "in1": item_expr,
                            "in2": item_expr,
                        },
                        inputs={
                            "count": 1,
                            "in0": Link("a", "item"),
                            "in1": Link("b", "item"),
                            "in2": Link("c", "item"),
                        },
                        body=Graph(
                            nodes={
                                "collect": GraphNode(
                                    "opaque_collector.collect",
                                    {
                                        "inputs.input2": Link(PORTS_NODE_ID, "in2"),
                                        "inputs.input0": Link(PORTS_NODE_ID, "in0"),
                                        "inputs.input1": Link(PORTS_NODE_ID, "in1"),
                                    },
                                )
                            }
                        ),
                        outputs={"list": RegionOutput(Link("collect", "list"), mode="flatten")},
                    ),
                    "read": GraphNode("opaque_producer.read_list", {"items": Link("sub", "list")}),
                }
            )
            region_result = await engine.run(region_graph, ["read"])
            assert region_result.outputs["read"]["labels"].resolve() == ["third", "first", "second"]

            lazy_graph = Graph(
                nodes={
                    "a": GraphNode("opaque_producer.make", {"label": "chosen"}),
                    "b": GraphNode("opaque_producer.make", {"label": "skipped"}),
                    "pick": GraphNode(
                        "opaque_collector.lazy_first",
                        {
                            "values.1": Link("a", "item"),
                            "values.2": Link("b", "item"),
                        },
                    ),
                    "read": GraphNode("opaque_producer.read_one", {"item": Link("pick", "value")}),
                }
            )
            lazy_result = await engine.run(lazy_graph, ["read"])
            assert lazy_result.outputs["read"]["label"].resolve() == "chosen"
            assert "b" not in lazy_result.executed

            strict_graph = Graph(
                nodes={
                    "a": GraphNode("opaque_producer.make", {"label": "strict"}),
                    "strict": GraphNode("opaque_collector.strict", {"value": Link("a", "item")}),
                }
            )
            with pytest.raises(ExecutionError, match="is not registered in this process"):
                await engine.run(strict_graph, ["strict"])
        finally:
            await composition.close()

    run_scenario(scenario())


def make_engine() -> Engine:
    registry = make_registry()
    return Engine(
        schemas=build_schemas(LIST_NODES),
        registry=registry,
        worker=InProcessWorker(build_node_types(LIST_NODES), registry),
        cache=MemoryLRUCache(),
    )


def test_text_input_accepts_an_integer_list_without_converting_it() -> None:
    from dinkster_engine import GraphValidationError
    from dinkster_schema import StringWidget
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    string = TypeExpr.concrete("STRING")

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.index_sources",
                body=(
                    Output("text", string),
                    Output("integers", TypeExpr.list_of(TypeExpr.concrete("INT"))),
                    Output("floats", TypeExpr.list_of(TypeExpr.concrete("FLOAT"))),
                ),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(text="3, 7", integers=[3, 7], floats=[3.0, 7.5])

    class Read(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.read_indexes",
                body=(
                    Input(
                        "indexes", string, default="0, 2", widget=StringWidget(), accepts_list="INT"
                    ),
                    Output("seen", string),
                ),
            )

        @classmethod
        def execute(cls, *, indexes: str | list[int]) -> Mapping[str, object]:
            return cls.outputs(seen=repr(indexes))

    async def scenario() -> None:
        registry = make_registry()
        schemas = {
            key: schema_from_wire(schema_to_wire(schema))
            for key, schema in build_schemas((Source, Read)).items()
        }
        worker = InProcessWorker(build_node_types((Source, Read)), registry)
        engine = Engine(schemas=schemas, registry=registry, worker=worker, cache=MemoryLRUCache())
        try:
            for port, expected in [
                (None, "'0, 2'"),
                ("text", "'3, 7'"),
                ("integers", "[3, 7]"),
                ("floats", None),
            ]:
                graph = Graph(
                    nodes={
                        "source": GraphNode("test.index_sources", {}),
                        "read": GraphNode(
                            "test.read_indexes",
                            {} if port is None else {"indexes": Link("source", port)},
                        ),
                    }
                )
                errors = [
                    item for item in validate(graph, schemas, ["read"]) if item.severity == "error"
                ]
                if expected is None:
                    assert any(item.code == "type-mismatch" for item in errors)
                    with pytest.raises(GraphValidationError):
                        await engine.run(graph, ["read"])
                else:
                    assert errors == []
                    result = await engine.run(graph, ["read"])
                    assert result.outputs["read"]["seen"].resolve() == expected
        finally:
            await worker.close()

    run_scenario(scenario())


def test_engine_runs_list_edges_and_caches() -> None:
    async def scenario() -> None:
        SumList.saw.clear()
        engine = make_engine()
        graph = Graph(
            nodes={
                "r": GraphNode("test.make_range", {"count": 4}),
                "s": GraphNode("test.sum_list", {"values": Link("r", "values")}),
            }
        )
        first = await engine.run(graph, ["s"])
        assert first.outputs["s"]["total"].resolve() == 6
        # Node code saw a plain Python list, no envelopes (hazard H9).
        assert SumList.saw == [[0, 1, 2, 3]]

        second = await engine.run(graph, ["s"])
        assert second.executed == ()
        assert set(second.cached) == {"r", "s"}

    run_scenario(scenario())


def test_engine_wraps_list_literals() -> None:
    async def scenario() -> None:
        SumList.saw.clear()
        engine = make_engine()
        graph = Graph(nodes={"s": GraphNode("test.sum_list", {"values": [5, 6]})})
        result = await engine.run(graph, ["s"])
        assert result.outputs["s"]["total"].resolve() == 11
        assert SumList.saw == [[5, 6]]

    run_scenario(scenario())


def test_engine_runs_independently_typed_tuple_nodes_and_caches() -> None:
    async def scenario() -> None:
        nodes = TUPLE_NODES
        registry = make_registry()
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            nodes={
                "integer": GraphNode("dinkster.int", {"value": 7}),
                "text": GraphNode("dinkster.string", {"value": "label"}),
                "pair": GraphNode(
                    "std.tuple.make",
                    {
                        "first": Link("integer", "value"),
                        "second": Link("text", "value"),
                    },
                ),
                "first": GraphNode("std.tuple.get", {"tuple": Link("pair", "tuple"), "index": 0}),
                "last": GraphNode("std.tuple.get", {"tuple": Link("pair", "tuple"), "index": -1}),
            }
        )
        first = await engine.run(graph, ["pair", "first", "last"])
        assert first.outputs["pair"]["tuple"].type_id == "tuple<INT,STRING>"
        assert first.outputs["first"]["item"].type_id == "INT"
        assert first.outputs["first"]["item"].resolve() == 7
        assert first.outputs["last"]["item"].type_id == "STRING"
        assert first.outputs["last"]["item"].resolve() == "label"
        second = await engine.run(graph, ["pair", "first", "last"])
        assert second.executed == ()
        assert set(second.cached) == set(graph.nodes)

        folded = RegionNode(
            kind="repeat",
            ports={
                "item": TypeExpr.concrete("INT"),
                "carry": TypeExpr.tuple_of(TypeExpr.concrete("INT"), TypeExpr.concrete("STRING")),
            },
            inputs={"item": [2, 5], "carry": Link("pair", "tuple")},
            element_ports=("item",),
            state_ports=("carry",),
            body=Graph(
                nodes={
                    "count": GraphNode(
                        "std.tuple.get", {"tuple": Link("$region", "carry"), "index": 0}
                    ),
                    "label": GraphNode(
                        "std.tuple.get", {"tuple": Link("$region", "carry"), "index": 1}
                    ),
                    "sum": GraphNode(
                        "std.math.add_ints",
                        {"a": Link("count", "item"), "b": Link("$region", "item")},
                    ),
                    "next": GraphNode(
                        "std.tuple.make",
                        {"first": Link("sum", "sum"), "second": Link("label", "item")},
                    ),
                }
            ),
            outputs={
                "carry": RegionOutput(Link("next", "tuple"), mode="state"),
                "observed": RegionOutput(Link("next", "tuple")),
            },
        )
        carried = await engine.run(Graph(nodes={**graph.nodes, "fold": folded}), ["fold"])
        assert carried.outputs["fold"]["carry"].type_id == "tuple<INT,STRING>"
        assert carried.outputs["fold"]["carry"].resolve() == (14, "label")
        assert carried.outputs["fold"]["observed"].type_id == "list<tuple<INT,STRING>>"
        assert carried.outputs["fold"]["observed"].resolve() == [(9, "label"), (14, "label")]

        connected_selector = replace(
            graph.nodes["first"],
            inputs={"tuple": Link("pair", "tuple"), "index": Link("integer", "value")},
        )
        diagnostics = validate(
            Graph(nodes={**graph.nodes, "first": connected_selector}),
            build_schemas(nodes),
            ["first"],
        )
        assert any(d.severity == "error" and "constant INT" in d.message for d in diagnostics)
        for index in (-3, 2):
            invalid_selector = replace(
                graph.nodes["first"], inputs={"tuple": Link("pair", "tuple"), "index": index}
            )
            diagnostics = validate(
                Graph(nodes={**graph.nodes, "first": invalid_selector}),
                build_schemas(nodes),
                ["first"],
            )
            assert [(d.node_id, d.code) for d in diagnostics if d.severity == "error"] == [
                ("first", "output-type-invalid")
            ]
            assert "out of range" in diagnostics[0].message
        invalid_source = replace(graph.nodes["first"], inputs={"tuple": Link("integer", "value")})
        diagnostics = validate(
            Graph(nodes={**graph.nodes, "first": invalid_source}), build_schemas(nodes), ["first"]
        )
        assert any(
            d.code == "output-type-invalid" and "requires a tuple" in d.message for d in diagnostics
        )
        invalid_body = replace(
            folded,
            body=Graph(
                nodes={
                    **folded.body.nodes,
                    "label": GraphNode(
                        "std.tuple.get", {"tuple": Link("$region", "carry"), "index": 2}
                    ),
                }
            ),
        )
        diagnostics = validate(
            Graph(nodes={**graph.nodes, "fold": invalid_body}), build_schemas(nodes), ["fold"]
        )
        assert any(
            d.code == "output-type-invalid" and d.node_id == "fold/label" for d in diagnostics
        )

    run_scenario(scenario())


@pytest.mark.parametrize(("index", "expected", "type_id"), [(0, 7, "INT"), (1, "label", "STRING")])
def test_worker_projects_tuple_selectors_in_output_groups(
    index: int, expected: object, type_id: str
) -> None:
    from dinkster_protocol import Invocation
    from dinkster_schema import Group, Named, elaborate
    from dinkster_schema.nest import Item, Members

    class Pick(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.family-pick",
                body=(
                    Input(
                        "values",
                        TypeExpr.tuple_of(TypeExpr.concrete("INT"), TypeExpr.concrete("STRING")),
                    ),
                    Input("index", TypeExpr.concrete("INT")),
                    Group(
                        "picked",
                        value=Output("pick", TypeExpr.tuple_element("values", "index")),
                        keys=Named(("left", "right")),
                    ),
                ),
            )

        @classmethod
        def execute(
            cls, *, values: tuple[int, str], index: int, picked: Members[Item]
        ) -> Mapping[str, object]:
            return {"picked": {member.key: values[index] for member in picked}}

    async def scenario() -> None:
        registry = make_registry()
        schema = elaborate(
            Pick.define_schema(),
            {"values": (7, "label"), "index": index},
            {"picked": ("right",)},
        )
        worker = InProcessWorker(build_node_types((Pick,)), registry)
        try:
            result = await worker.invoke(
                Invocation(
                    invocation_id="family-selector",
                    node_id="pick",
                    node_type="test.family-pick",
                    inputs={
                        "values": registry.wrap("tuple<INT,STRING>", (7, "label")),
                        "index": registry.wrap("INT", index),
                    },
                    effective_schema=schema,
                    output_members=(("picked", ("right",)),),
                )
            )
            assert result.error is None
            assert result.outputs is not None
            assert result.outputs["picked.right"].type_id == type_id
            assert result.outputs["picked.right"].resolve() == expected
        finally:
            await worker.close()

    run_scenario(scenario())


def test_bad_list_output_is_contract_error() -> None:
    async def scenario() -> None:
        registry = make_registry()
        worker = InProcessWorker(build_node_types(LIST_NODES), registry)
        engine = Engine(
            schemas=build_schemas(LIST_NODES),
            registry=registry,
            worker=worker,
            cache=MemoryLRUCache(),
        )
        graph = Graph(nodes={"b": GraphNode("test.bad_list_output", {})})
        from dinkster_engine import ExecutionError

        with pytest.raises(ExecutionError, match="values"):
            await engine.run(graph, ["b"])

    run_scenario(scenario())


@pytest.mark.parametrize("in_process", [False, True])
@pytest.mark.parametrize("cache_mode", ["memory", "layered"])
def test_tuple_nodes_preserve_position_types_through_production_hosts(
    tmp_path: Path, in_process: bool, cache_mode: Literal["memory", "layered"]
) -> None:
    from dinkster.compose import PackSpec, compose_serving

    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        module = f"tuple_fixture_{in_process}_{cache_mode}"
        (tmp_path / f"{module}.py").write_text("from tests.test_lists import TUPLE_NODES\n")
        manifest.write_text(
            '[pack]\nname="tuple-test"\npublisher="dinkster"\n'
            'namespaces=["std","dinkster"]\n[pack.entry]\n'
            f'nodes="{module}:TUPLE_NODES"\n'
        )
        composition = await compose_serving(
            [PackSpec(manifest, in_process=in_process, trust_reserved=True)],
            include_default_packs=False,
            cache_mode=cache_mode,
            cache_dir=tmp_path / "cache",
        )
        try:
            engine = composition.make_engine(lambda _event: None)
            graph = Graph(
                nodes={
                    "text": GraphNode("dinkster.string", {"value": "first"}),
                    "integer": GraphNode("dinkster.int", {"value": 29}),
                    "pair": GraphNode(
                        "std.tuple.make",
                        {
                            "first": Link("text", "value"),
                            "second": Link("integer", "value"),
                        },
                    ),
                    "selected": GraphNode(
                        "std.tuple.get", {"tuple": Link("pair", "tuple"), "index": -1}
                    ),
                }
            )
            for run in range(2):
                if run and cache_mode == "layered":
                    await composition.flush_caches()
                    engine = composition.make_engine(lambda _event: None)
                result = await engine.run(graph, ["pair", "selected"])
                pair = result.outputs["pair"]["tuple"]
                assert pair.type_id == "tuple<STRING,INT>"
                assert pair.resolve() == ("first", 29)
                assert result.outputs["selected"]["item"].type_id == "INT"
                assert result.outputs["selected"]["item"].resolve() == 29
                if run:
                    assert result.executed == ()
                    assert set(result.cached) == set(graph.nodes)
        finally:
            await composition.close()

    run_scenario(scenario())


# -- validation diagnostics -------------------------------------------------


class TakesScalar(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.takes_scalar",
            body=(
                Input("value", TypeExpr.concrete("INT")),
                Output("out", TypeExpr.concrete("INT")),
            ),
        )


def _diag_codes(graph: Graph, nodes: tuple[type[Node], ...], targets: list[str]):
    return [d.code for d in validate(graph, build_schemas(nodes), targets)]


def test_list_into_scalar_is_an_error() -> None:
    graph = Graph(
        nodes={
            "r": GraphNode("test.make_range", {"count": 3}),
            "t": GraphNode("test.takes_scalar", {"value": Link("r", "values")}),
        }
    )
    nodes = (MakeRange, TakesScalar)
    diags = validate(graph, build_schemas(nodes), ["t"])
    codes = {d.code for d in diags}
    assert "list-into-scalar" in codes


def test_scalar_into_list_is_an_error() -> None:
    graph = Graph(
        nodes={
            "t": GraphNode("test.takes_scalar", {"value": 1}),
            "s": GraphNode("test.sum_list", {"values": Link("t", "out")}),
        }
    )
    assert "scalar-into-list" in _diag_codes(graph, (TakesScalar, SumList), ["s"])


def test_non_list_literal_on_list_input_is_an_error() -> None:
    graph = Graph(nodes={"s": GraphNode("test.sum_list", {"values": 5})})
    assert "literal-shape" in _diag_codes(graph, (SumList,), ["s"])


# -- boundary codec ---------------------------------------------------------


def test_heterogeneous_transport_keeps_child_conversion_and_resources() -> None:
    import numpy as np
    from dinkster_api.v1 import image_input

    registry = make_registry()
    registry.register("IMAGE", input_convert=image_input)
    register_resource_handle_type(registry, RESOURCE_HANDLE_TYPE)
    image = registry.wrap("IMAGE", np.array([0, 255, 64], dtype=np.uint8).reshape(1, 1, 1, 3))
    stub = _handle_value(registry, "model-mixed", device="cuda:1")
    value = registry.wrap("list<*>", [registry.wrap("STRING", "image"), image, stub])
    sender = ValueCodec(registry, use_shm=False, accept_shm=False)
    receiver = ValueCodec(registry, use_shm=False, accept_shm=False)
    blobs: list[bytes] = []
    wire, _ = sender.encode(value, blobs, [])
    decoded, _ = receiver.decode(wire, blobs, [])
    children = list_children(decoded)
    assert children is not None
    assert [child.type_id for child in children] == ["STRING", "IMAGE", RESOURCE_HANDLE_TYPE]
    assert children[1].fingerprint == image.fingerprint
    assert value_resource_ids(decoded) == ("model-mixed",)
    converted = cast(list[Any], registry.input_object(decoded.type_id, decoded))
    assert converted[0] == "image"
    np.testing.assert_array_equal(
        converted[1], np.array([0, 1, 64 / 255], dtype=np.float32).reshape(1, 1, 1, 3)
    )
    assert cast(Any, image.resolve()).dtype == np.uint8
    assert encode_entry({"mixed": decoded}, registry) is None


# -- persisted cache manifests ----------------------------------------------
