"""Explicit graph regions (DESIGN 3.13): the single repetition primitive.

Map/fold/while as validation profiles over one engine expansion;
zip/cross/broadcast bindings; gather/compact/state/flatten outputs; per-iteration
caching through ordinary input fingerprints; whole-region absence; the wire
shape frontends submit.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal, cast

import pytest
from dinkster_api.v1 import AUDIO_TYPE, VIDEO_TYPE
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EngineEvent, ExecutionError
from dinkster_graph import (
    PORTS_NODE_ID,
    REGION_INDEX_PORT_ID,
    SEEDS_NODE_ID,
    AbsentInput,
    Graph,
    GraphNode,
    GraphWireError,
    Link,
    RegionNode,
    RegionOutput,
    SeedField,
    graph_from_wire,
    graph_to_wire,
    has_errors,
    region_interface,
    snapshot_graph,
    validate,
)
from dinkster_graph.model import BindingMode
from dinkster_schema import (
    ABSENT,
    AbsentOutput,
    Choice,
    ComboWidget,
    Group,
    Input,
    MappingSource,
    Named,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    ReplacementCase,
    ReplacementRule,
    SelectorSpec,
    TypeExpr,
    build_node_types,
    build_schemas,
)
from dinkster_schema.nest import Item, Members
from dinkster_values import (
    ABSENT_ORIGIN_META_KEY,
    ABSENT_REASON_META_KEY,
    ABSENT_STANDS_FOR_META_KEY,
    TypeRegistry,
    Value,
    is_absent,
    list_children,
    register_core_types,
)
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario

INT = TypeExpr.concrete("INT")
BOOL = TypeExpr.concrete("BOOLEAN")
COMBO = TypeExpr.concrete("COMBO")
STRING = TypeExpr.concrete("STRING")
GENERIC = TypeExpr.variable("T")


class ListElement(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="std.list.element",
            body=(
                Input("list", TypeExpr.list_of(GENERIC)),
                Input("index", INT),
                Output("item", GENERIC, optional=True),
            ),
            input_values=True,
        )

    @classmethod
    def execute(cls, *, index: int, input_values: Mapping[str, Value]) -> Mapping[str, object]:
        children = list_children(input_values["list"])
        assert children is not None
        return cls.outputs(item=children[index])


ROUTE_KEYS = Named(("first", "second", "false", "true", "unselected", "selected"))


class RouteSwitch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.route.switch",
            body=(
                Input("index", INT, default=0),
                Group(
                    "values",
                    value=Input("value", GENERIC, lazy=True),
                    keys=ROUTE_KEYS,
                    min_members=1,
                ),
                Output("value", GENERIC),
            ),
        )

    @classmethod
    def check_lazy_status(cls, *, index: int, values: Members[Item]) -> tuple[str, ...]:
        member = values[index]
        return (f"values.{member.key}",) if member.value is None else ()

    @classmethod
    def execute(cls, *, index: int, values: Members[Item]) -> Mapping[str, object]:
        return cls.outputs(value=values[index].value)


class RouteSwitchByName(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        names = ("stable_left", "stable_right")
        return NodeSchema(
            node_type="dinkster.route.switch_by_name",
            body=(
                Input("choice", COMBO, widget=ComboWidget(options=names)),
                Group(
                    "values",
                    value=Input("value", GENERIC, lazy=True),
                    keys=Named(names),
                    min_members=1,
                ),
                Output("value", GENERIC),
            ),
        )

    @classmethod
    def check_lazy_status(cls, *, choice: str, values: Members[Item]) -> tuple[str, ...]:
        return (f"values.{choice}",) if values.as_dict()[choice] is None else ()

    @classmethod
    def execute(cls, *, choice: str, values: Members[Item]) -> Mapping[str, object]:
        return cls.outputs(value=values.as_dict()[choice])


class RouteGate(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.route.gate",
            body=(
                Input("condition", BOOL),
                Input("value", GENERIC, lazy=True),
                Output("value", GENERIC, optional=True),
            ),
        )

    @classmethod
    def check_lazy_status(cls, *, condition: bool, value: object | None) -> tuple[str, ...]:
        return ("value",) if condition and value is None else ()

    @classmethod
    def execute(cls, *, condition: bool, value: object | None) -> Mapping[str, object]:
        return cls.outputs(value=value if condition else ABSENT)


class ValueSelect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.value.select",
            body=(
                Input("condition", TypeExpr.union("INT", "BOOLEAN"), required=False),
                Group(
                    "branch",
                    value=Input("branch", GENERIC, required=False, lazy=True),
                    keys=Named(("on_false", "on_true")),
                    min_members=1,
                ),
                Output("value", GENERIC),
            ),
            selector=SelectorSpec("condition", "branch"),
        )

    @classmethod
    def execute(cls, *, condition: object, branch: Members[Item]) -> Mapping[str, object]:
        raise AssertionError("the engine resolves a selector without invoking it")


class AddOne(Node):
    ran: list[int] = []

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.add_one",
            body=(Input("value", INT), Output("out", INT)),
        )

    @classmethod
    def execute(cls, value: int) -> Mapping[str, object]:
        AddOne.ran.append(value)
        return cls.outputs(out=value + 1)


class AddPair(Node):
    calls: list[tuple[int, int]] = []

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.add_pair",
            body=(Input("a", INT), Input("b", INT), Output("out", INT)),
        )

    @classmethod
    def execute(cls, a: int, b: int) -> Mapping[str, object]:
        cls.calls.append((a, b))
        return cls.outputs(out=a + b)


class Mul(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.mul",
            body=(Input("a", INT), Input("b", INT), Output("out", INT)),
        )

    @classmethod
    def execute(cls, a: int, b: int) -> Mapping[str, object]:
        return cls.outputs(out=a * b)


class IsEven(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.is_even",
            body=(Input("value", INT), Output("result", BOOL)),
        )

    @classmethod
    def execute(cls, value: int) -> Mapping[str, object]:
        return cls.outputs(result=value % 2 == 0)


class BelowLimit(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.below_limit",
            body=(Input("value", INT), Input("limit", INT), Output("result", BOOL)),
        )

    @classmethod
    def execute(cls, value: int, limit: int) -> Mapping[str, object]:
        return cls.outputs(result=value < limit)


class ListIdentity(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.list_identity",
            body=(Input("value", TypeExpr.list_of(INT)), Output("value", TypeExpr.list_of(INT))),
        )

    @classmethod
    def execute(cls, value: list[int]) -> Mapping[str, object]:
        return cls.outputs(value=value)


class CounterStep(Node):
    """While-body: increments count and reports whether to keep going."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.counter_step",
            body=(
                Input("count", INT),
                Input("limit", INT),
                Output("next", INT),
                Output("keep_going", BOOL),
            ),
        )

    @classmethod
    def execute(cls, count: int, limit: int) -> Mapping[str, object]:
        return cls.outputs(next=count + 1, keep_going=count + 1 < limit)


class MaybeDouble(Node):
    """Optional output: absent for odd inputs."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.maybe_double",
            body=(Input("value", INT), Output("out", INT, optional=True)),
        )

    @classmethod
    def execute(cls, value: int) -> Mapping[str, object]:
        if value % 2 != 0:
            return cls.outputs(out=AbsentOutput("odd input"))
        return cls.outputs(out=value * 2)


class MaybeList(Node):
    """Optional list output: the region-input absence source."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.maybe_list",
            body=(Input("produce", BOOL), Output("values", TypeExpr.list_of(INT), optional=True)),
        )

    @classmethod
    def execute(cls, produce: bool) -> Mapping[str, object]:
        if not produce:
            return cls.outputs(values=AbsentOutput("nothing to iterate"))
        return cls.outputs(values=[1, 2, 3])


class FailOnOdd(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.fail_on_odd",
            body=(Input("value", INT), Output("out", INT)),
        )

    @classmethod
    def execute(cls, value: int) -> Mapping[str, object]:
        if value % 2 != 0:
            raise ValueError("odd input failed")
        return cls.outputs(out=value)


class Sleeper(Node):
    """Async body node that records concurrent executions."""

    active = 0
    peak = 0

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.region_sleeper",
            body=(Input("value", INT), Output("out", INT)),
            io_bound=True,  # a wait, not compute: overlaps freely
        )

    @classmethod
    async def execute(cls, value: int) -> Mapping[str, object]:
        Sleeper.active += 1
        Sleeper.peak = max(Sleeper.peak, Sleeper.active)
        await asyncio.sleep(0.02)
        Sleeper.active -= 1
        return cls.outputs(out=value)


class GenericIdentity(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.generic_identity",
            body=(Input("value", GENERIC), Output("value", GENERIC)),
        )

    @classmethod
    def execute(cls, value: object) -> Mapping[str, object]:
        return cls.outputs(value=value)


NODES: tuple[type[Node], ...] = (
    AddOne,
    AddPair,
    Mul,
    IsEven,
    BelowLimit,
    ListIdentity,
    CounterStep,
    MaybeDouble,
    MaybeList,
    FailOnOdd,
    Sleeper,
    GenericIdentity,
)


def make_engine(
    events: list[EngineEvent] | None = None,
    extra_nodes: Sequence[type[Node]] = (),
    extra_types: Sequence[str] = (),
) -> Engine:
    node_types = (*NODES, *extra_nodes)
    registry = TypeRegistry()
    register_core_types(registry)
    for type_id in extra_types:
        registry.register(type_id)
    return Engine(
        schemas=build_schemas(node_types),
        registry=registry,
        worker=InProcessWorker(build_node_types(node_types), registry),
        cache=MemoryLRUCache(),
        on_event=None if events is None else events.append,
    )


def port(port_id: str) -> Link:
    return Link(PORTS_NODE_ID, port_id)


def map_region(**overrides: object) -> RegionNode:
    """A canonical map region: add one to every element."""
    fields: dict[str, object] = {
        "kind": "map",
        "body": Graph(nodes={"add": GraphNode("test.add_one", {"value": port("item")})}),
        "ports": {"item": INT},
        "inputs": {"item": [10, 20, 30]},
        "element_ports": ("item",),
        "outputs": {"results": RegionOutput(Link("add", "out"))},
    }
    fields.update(overrides)
    return RegionNode(**fields)  # type: ignore[arg-type]


def broadcast_region(**overrides: object) -> RegionNode:
    """A canonical broadcast map region: add aligned list elements."""
    fields: dict[str, object] = {
        "kind": "map",
        "binding": "broadcast",
        "body": Graph(
            nodes={"add": GraphNode("test.add_pair", {"a": port("left"), "b": port("right")})}
        ),
        "ports": {"left": INT, "right": INT},
        "inputs": {"left": [1, 2], "right": [10, 20, 30, 40, 50]},
        "element_ports": ("left", "right"),
        "outputs": {"results": RegionOutput(Link("add", "out"))},
    }
    fields.update(overrides)
    return RegionNode(**fields)  # type: ignore[arg-type]


def flatten_region(**overrides: object) -> RegionNode:
    fields: dict[str, object] = {
        "kind": "map",
        "body": Graph(nodes={}),
        "ports": {"items": TypeExpr.list_of(INT)},
        "inputs": {"items": [[1], [2, 3], [4, 5, 6]]},
        "element_ports": ("items",),
        "outputs": {"items": RegionOutput(port("items"), mode="flatten")},
    }
    fields.update(overrides)
    return RegionNode(**fields)  # type: ignore[arg-type]


def fold_region(**overrides: object) -> RegionNode:
    """A canonical fold region: sum elements through a state chain."""
    fields: dict[str, object] = {
        "kind": "fold",
        "body": Graph(
            nodes={"acc": GraphNode("test.add_pair", {"a": port("total"), "b": port("item")})}
        ),
        "ports": {"item": INT, "total": INT},
        "inputs": {"item": [1, 2, 3, 4], "total": 0},
        "element_ports": ("item",),
        "state_ports": ("total",),
        "outputs": {"total": RegionOutput(Link("acc", "out"), mode="state")},
    }
    fields.update(overrides)
    return RegionNode(**fields)  # type: ignore[arg-type]


def while_region(**overrides: object) -> RegionNode:
    """A canonical while region: count up to a limit."""
    fields: dict[str, object] = {
        "kind": "while",
        "body": Graph(
            nodes={
                "step": GraphNode(
                    "test.counter_step",
                    {"count": port("count"), "limit": port("limit")},
                )
            }
        ),
        "ports": {"count": INT, "limit": INT},
        "inputs": {"count": 0, "limit": 5},
        "state_ports": ("count",),
        "outputs": {"count": RegionOutput(Link("step", "next"), mode="state")},
        "continue_source": Link("step", "keep_going"),
        "max_iterations": 100,
    }
    fields.update(overrides)
    return RegionNode(**fields)  # type: ignore[arg-type]


# -- wire roundtrips ---------------------------------------------------------


def test_map_region_wire_roundtrip() -> None:
    graph = Graph(nodes={"m": map_region()})
    wire = graph_to_wire(graph)
    assert graph_from_wire(wire) == graph
    region = wire["nodes"]["m"]["region"]
    assert region["kind"] == "map"
    assert region["elementPorts"] == ["item"]
    assert "binding" not in region  # zip is the default, omitted on the wire
    assert region["ports"]["item"] == {"kind": "concrete", "types": ["INT"]}
    assert region["outputs"]["results"] == {
        "source": {"node": "add", "output": "out"},
        "mode": "gather",
    }
    body_input = region["body"]["nodes"]["add"]["inputs"]["value"]
    assert body_input == {"$link": {"node": "$region", "output": "item"}}


def test_implicit_region_index_wire_roundtrip() -> None:
    region = map_region(
        body=Graph(nodes={}),
        outputs={"indexes": RegionOutput(port(REGION_INDEX_PORT_ID))},
    )
    graph = Graph(nodes={"m": region})
    wire = graph_to_wire(graph)
    region_wire = wire["nodes"]["m"]["region"]

    assert REGION_INDEX_PORT_ID not in region_wire["ports"]
    assert region_wire["outputs"]["indexes"]["source"] == {
        "node": PORTS_NODE_ID,
        "output": REGION_INDEX_PORT_ID,
    }
    assert graph_from_wire(wire) == graph


def test_fold_and_while_region_wire_roundtrip() -> None:
    graph = Graph(nodes={"f": fold_region(), "w": while_region()})
    wire = graph_to_wire(graph)
    assert graph_from_wire(wire) == graph
    w = wire["nodes"]["w"]["region"]
    assert w["statePorts"] == ["count"]
    assert w["maxIterations"] == 100
    assert w["continueSource"] == {"node": "step", "output": "keep_going"}


def test_nested_region_wire_roundtrip() -> None:
    inner = map_region(inputs={"item": port("row")})
    outer = RegionNode(
        kind="map",
        body=Graph(nodes={"inner": inner}),
        ports={"row": TypeExpr.list_of(INT)},
        inputs={"row": [[1, 2], [3, 4]]},
        element_ports=("row",),
        outputs={"rows": RegionOutput(Link("inner", "results"))},
    )
    graph = Graph(nodes={"o": outer})
    assert graph_from_wire(graph_to_wire(graph)) == graph


def test_cross_binding_wire_roundtrip() -> None:
    graph = Graph(nodes={"m": map_region(binding="cross")})
    wire = graph_to_wire(graph)
    assert wire["nodes"]["m"]["region"]["binding"] == "cross"
    assert graph_from_wire(wire) == graph


def test_last_output_and_rerun_cache_policy_wire_roundtrip() -> None:
    region = map_region(
        outputs={"result": RegionOutput(Link("add", "out"), mode="last")},
        cache_policy="rerun",
    )
    graph = Graph(nodes={"m": region})
    wire = graph_to_wire(graph)
    region_wire = wire["nodes"]["m"]["region"]
    assert region_wire["outputs"]["result"]["mode"] == "last"
    assert region_wire["cachePolicy"] == "rerun"
    assert graph_from_wire(wire) == graph


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        ({"kind": "loop"}, "unknown kind"),
        ({"binding": "diagonal"}, "unknown binding"),
        ({"cachePolicy": "sometimes"}, "cache policy"),
        ({"maxIterations": True}, "maxIterations"),
        ({"maxIterations": "5"}, "maxIterations"),
        ({"elementPorts": "item"}, "elementPorts"),
        ({"ports": {"item": {"kind": "nope", "types": []}}}, "malformed port type"),
        ({"outputs": {"r": {"source": {"node": "add"}, "mode": "gather"}}}, "source"),
        ({"outputs": {"r": {"source": {"node": "a", "output": "o"}, "mode": "x"}}}, "mode"),
        ({"body": []}, "graph wire"),
    ],
)
def test_malformed_region_wire_is_rejected(mutate: dict[str, object], match: str) -> None:
    wire = graph_to_wire(Graph(nodes={"m": map_region()}))
    wire["nodes"]["m"]["region"].update(mutate)
    with pytest.raises(GraphWireError, match=match):
        graph_from_wire(wire)


def test_snapshot_graph_deep_copies_regions() -> None:
    inputs: dict[str, object] = {"item": [1, 2]}
    body_inputs: dict[str, object] = {"value": port("item")}
    region = RegionNode(
        kind="map",
        body=Graph(nodes={"add": GraphNode("test.add_one", body_inputs)}),
        ports={"item": INT},
        inputs=inputs,
        element_ports=("item",),
        outputs={"results": RegionOutput(Link("add", "out"))},
    )
    snap = snapshot_graph(Graph(nodes={"m": region}))
    inputs["item"] = "MUTATED"
    body_inputs["value"] = "MUTATED"
    snapped = snap.nodes["m"]
    assert isinstance(snapped, RegionNode)
    assert snapped.inputs["item"] == [1, 2]
    body_node = snapped.body.nodes["add"]
    assert isinstance(body_node, GraphNode)
    assert body_node.inputs["value"] == port("item")
    with pytest.raises(TypeError):
        snapped.inputs["item"] = []  # type: ignore[index]


def test_snapshot_graph_copies_nested_literals_and_typed_literal_values() -> None:
    from dinkster_graph import TypedLiteral

    plain: dict[str, object] = {"items": [1, {"name": "before"}]}
    typed_value: list[object] = [{"nested": [2]}]
    graph = Graph(
        nodes={
            "n": GraphNode(
                "test.add_one",
                {"plain": plain, "typed": TypedLiteral("core.any", typed_value)},
            )
        }
    )
    snap = snapshot_graph(graph)
    plain["items"] = ["changed"]
    cast(dict[str, object], typed_value[0])["nested"] = [99]

    node = cast(GraphNode, snap.nodes["n"])
    assert node.inputs["plain"] == {"items": [1, {"name": "before"}]}
    typed = cast(TypedLiteral, node.inputs["typed"])
    assert typed.value == [{"nested": [2]}]


# -- validation --------------------------------------------------------------


def schemas() -> dict[str, NodeSchema]:
    return build_schemas(NODES)


def codes(graph: Graph, targets: list[str]) -> dict[str, list[str]]:
    by_code: dict[str, list[str]] = {}
    for d in validate(graph, schemas(), targets):
        by_code.setdefault(d.code, []).append(d.node_id or "")
    return by_code


def test_valid_regions_pass_validation() -> None:
    graph = Graph(nodes={"m": map_region(), "f": fold_region(), "w": while_region()})
    diags = validate(graph, schemas(), ["m", "f", "w"])
    assert not has_errors(diags), [d.message for d in diags]


def test_undeclared_port_and_dangling_port() -> None:
    region = map_region(
        inputs={"item": [1], "mystery": 5},
        body=Graph(nodes={"add": GraphNode("test.add_one", {"value": port("nonexistent")})}),
    )
    by_code = codes(Graph(nodes={"m": region}), ["m"])
    assert by_code["undeclared-port"] == ["m"]
    assert by_code["dangling-port"] == ["m/add"]  # body diags carry region/node ids


def test_element_port_requires_declaration_and_input() -> None:
    region = map_region(ports={}, inputs={})
    by_code = codes(Graph(nodes={"m": region}), ["m"])
    assert "undeclared-port" in by_code
    assert "missing-input" in by_code


def test_kind_profiles_are_enforced() -> None:
    bad_map = map_region(
        ports={"item": INT, "s": INT},
        inputs={"item": [1], "s": 0},
        state_ports=("s",),
        outputs={
            "results": RegionOutput(Link("add", "out")),
            "s": RegionOutput(Link("add", "out"), mode="state"),
        },
    )
    assert "region-shape" in codes(Graph(nodes={"m": bad_map}), ["m"])

    bad_while = while_region(continue_source=None, max_iterations=None)
    shape = codes(Graph(nodes={"w": bad_while}), ["w"])["region-shape"]
    assert len(shape) == 2  # missing continue source AND missing cap

    for binding in ("cross", "broadcast"):
        bound_while = while_region(binding=cast("BindingMode", binding))
        assert "region-shape" in codes(Graph(nodes={"w": bound_while}), ["w"])


def test_state_chain_must_close() -> None:
    # State port with no state-mode output naming its next value.
    open_chain = fold_region(outputs={"other": RegionOutput(Link("acc", "out"))})
    assert "state-chain" in codes(Graph(nodes={"f": open_chain}), ["f"])
    # State-mode output that is not a declared state port.
    rogue = fold_region(
        outputs={
            "total": RegionOutput(Link("acc", "out"), mode="state"),
            "rogue": RegionOutput(Link("acc", "out"), mode="state"),
        }
    )
    assert "state-chain" in codes(Graph(nodes={"f": rogue}), ["f"])


def test_region_output_sources_must_exist() -> None:
    region = map_region(outputs={"results": RegionOutput(Link("nope", "out"))})
    assert "dangling-output" in codes(Graph(nodes={"m": region}), ["m"])


def test_implicit_region_index_is_a_concrete_body_output() -> None:
    region = map_region(
        body=Graph(nodes={}),
        outputs={"indexes": RegionOutput(port(REGION_INDEX_PORT_ID))},
    )
    node_schemas = schemas()

    diags = validate(Graph(nodes={"m": region}), node_schemas, ["m"])

    assert not has_errors(diags), [diag.message for diag in diags]
    assert region_interface(region, node_schemas)["indexes"] == TypeExpr.list_of(INT)


def test_gather_resolves_route_switch_output_from_linked_inputs() -> None:
    region = map_region(
        body=Graph(
            nodes={
                "route": GraphNode(
                    "dinkster.route.switch",
                    {
                        "index": 0,
                        "values.first": port("item"),
                        "values.second": port("item"),
                    },
                )
            }
        ),
        outputs={"results": RegionOutput(Link("route", "value"))},
    )
    node_schemas = build_schemas((*NODES, RouteSwitch))

    diags = validate(Graph(nodes={"m": region}), node_schemas, ["m"])

    assert "gather-nonconcrete" not in {diag.code for diag in diags}
    assert region_interface(region, node_schemas)["results"] == TypeExpr.list_of(INT)


def test_gather_resolves_reverse_ordered_generic_chain_to_fixed_point() -> None:
    nested_ints = TypeExpr.list_of(TypeExpr.list_of(INT))
    region = map_region(
        ports={"rows": nested_ints},
        inputs={"rows": [[[1], [2, 3]]]},
        element_ports=("rows",),
        body=Graph(
            nodes={
                "second": GraphNode(
                    "std.list.element",
                    {"list": Link("first", "item"), "index": 0},
                ),
                "first": GraphNode(
                    "std.list.element",
                    {"list": port("rows"), "index": 0},
                ),
            }
        ),
        outputs={"results": RegionOutput(Link("second", "item"))},
    )
    node_schemas = build_schemas((*NODES, ListElement))

    diags = validate(Graph(nodes={"m": region}), node_schemas, ["m"])

    assert "gather-nonconcrete" not in {diag.code for diag in diags}
    assert region_interface(region, node_schemas)["results"] == TypeExpr.list_of(INT)


def test_flatten_refuses_scalar_body_output_with_named_diagnostic() -> None:
    region = map_region(outputs={"results": RegionOutput(Link("add", "out"), mode="flatten")})
    by_code = codes(Graph(nodes={"m": region}), ["m"])
    assert by_code["flatten-non-list"] == ["m"]


def test_region_edges_check_cardinality_both_ways() -> None:
    # A scalar into an element port (which expects list<T>) is an error...
    scalar_in = map_region(inputs={"item": Link("one", "out")})
    graph = Graph(nodes={"one": GraphNode("test.add_one", {"value": 1}), "m": scalar_in})
    assert "scalar-into-list" in codes(graph, ["m"])
    # ...and a region's gather (list<T>) into a scalar consumer input too.
    graph2 = Graph(
        nodes={
            "m": map_region(),
            "c": GraphNode("test.add_one", {"value": Link("m", "results")}),
        }
    )
    by_code = codes(graph2, ["c"])
    assert "list-into-scalar" in by_code
    diag = next(d for d in validate(graph2, schemas(), ["c"]) if d.code == "list-into-scalar")
    assert diag.node_id == "c"
    assert diag.input_id == "value"  # structured anchoring for frontends


def test_sibling_links_resolve_region_outputs() -> None:
    graph = Graph(
        nodes={
            "f": fold_region(),
            "c": GraphNode("test.add_one", {"value": Link("f", "total")}),
            "bad": GraphNode("test.add_one", {"value": Link("f", "nope")}),
        }
    )
    by_code = codes(graph, ["c", "bad"])
    assert by_code["dangling-output"] == ["bad"]


def test_nested_region_bodies_validate_recursively() -> None:
    inner = map_region(inputs={"item": port("row")})
    broken_inner = map_region(
        inputs={"item": port("row")},
        body=Graph(nodes={"add": GraphNode("test.add_one", {"value": port("ghost")})}),
    )
    outer = RegionNode(
        kind="map",
        body=Graph(nodes={"inner": inner, "broken": broken_inner}),
        ports={"row": TypeExpr.list_of(INT)},
        inputs={"row": [[1]]},
        element_ports=("row",),
        outputs={"rows": RegionOutput(Link("inner", "results"))},
    )
    diags = validate(Graph(nodes={"o": outer}), schemas(), ["o"])
    dangling = next(d for d in diags if d.code == "dangling-port")
    assert dangling.node_id == "o/broken/add"  # hierarchical ids all the way down


# -- engine: map -------------------------------------------------------------


@pytest.mark.parametrize("items", [[3, 11, 7], []])
@pytest.mark.parametrize("nested", [False, True])
def test_output_only_map_executes_declared_sink(items: list[int], nested: bool) -> None:
    seen: list[int] = []

    class Sink(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.sink",
                body=(Input("value", INT),),
                output_node=True,
                idempotent=False,
            )

        @classmethod
        def execute(cls, value: int) -> Mapping[str, object]:
            seen.append(value)
            return cls.outputs()

    async def scenario() -> None:
        sink_body = Graph(nodes={"save": GraphNode("test.sink", {"value": port("item")})})
        body = sink_body
        if nested:
            body = Graph(
                nodes={"inner": map_region(body=sink_body, outputs={}, inputs={"item": [5, 19]})}
            )
        region = map_region(body=body, outputs={}, inputs={"item": items})
        result = await make_engine(extra_nodes=(Sink,)).run(Graph(nodes={"m": region}), ["m"])
        assert result.outputs["m"] == {}
        expected = [5, 19] * len(items) if nested else items
        assert sorted(seen) == sorted(expected)

    run_scenario(scenario())


def test_map_region_executes_per_element() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        events: list[EngineEvent] = []
        engine = make_engine(events)
        result = await engine.run(Graph(nodes={"m": map_region()}), ["m"])
        out = result.outputs["m"]["results"]
        children = list_children(out)
        assert children is not None
        assert [c.resolve() for c in children] == [11, 21, 31]
        assert sorted(AddOne.ran) == [10, 20, 30]
        assert sorted(result.executed) == ["m[0]/add", "m[1]/add", "m[2]/add"]
        expanded = next(e for e in events if e.kind == "region_expanded")
        assert expanded.node_id == "m"
        assert expanded.detail["iterations"] == 3
        started = [
            cast(int, e.detail["iteration"]) for e in events if e.kind == "region_iteration_started"
        ]
        completed = [
            cast(int, e.detail["iteration"])
            for e in events
            if e.kind == "region_iteration_finished"
        ]
        assert sorted(started) == [0, 1, 2]
        assert sorted(completed) == [0, 1, 2]
        for iteration in range(3):
            assert next(
                i
                for i, event in enumerate(events)
                if event.kind == "region_iteration_started"
                and event.detail["iteration"] == iteration
            ) < next(
                i
                for i, event in enumerate(events)
                if event.kind == "region_iteration_finished"
                and event.detail["iteration"] == iteration
            )
        finished = next(e for e in events if e.kind == "region_finished")
        assert finished.detail["iterations"] == 3

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("type_id", "payloads"),
    [
        ("IMAGE", [[[[0.0, 0.25, 0.5], [0.75, 1.0, 0.125]]], [[[1.0, 0.5, 0.0]]]]),
        ("LATENT", [{"samples": [[[[1.5, -2.0], [3.25, 4.5]]]]}, {"samples": [[[[9.0]]]]}]),
        ("CONDITIONING", [{"tokens": [1, 4], "weight": 0.75}, {"tokens": [9]}]),
        ("MASK", [[[0.0, 1.0], [0.25, 0.75]], [[1.0]]]),
        (
            AUDIO_TYPE,
            [
                {"waveform": [[0.0, -0.5, 0.5]], "sample_rate": 48000},
                {"waveform": [[1.0]], "sample_rate": 44100},
            ],
        ),
        (VIDEO_TYPE, [{"frames": ["a", "b"], "fps": 24.0}, {"frames": ["c"], "fps": 30.0}]),
        (
            "ASSET",
            [
                {"digest": "blake3:" + "1" * 64, "name": "one.png"},
                {"digest": "blake3:" + "2" * 64, "name": "two.wav"},
            ],
        ),
        ("STRING", ["alpha", "beta"]),
        ("INT", [7, -3]),
        ("FLOAT", [1.25, -8.5]),
    ],
)
def test_map_gather_preserves_generic_payload_type_and_exact_values(
    type_id: str, payloads: list[object]
) -> None:
    async def scenario() -> None:
        value_type = TypeExpr.concrete(type_id)
        region = RegionNode(
            kind="map",
            body=Graph(
                nodes={"identity": GraphNode("test.generic_identity", {"value": port("item")})}
            ),
            ports={"item": value_type},
            inputs={"item": payloads},
            element_ports=("item",),
            outputs={"results": RegionOutput(Link("identity", "value"))},
        )
        core_types = {"STRING", "INT", "FLOAT"}
        engine = make_engine(extra_types=() if type_id in core_types else (type_id,))
        result = await engine.run(Graph(nodes={"m": region}), ["m"])
        gathered = result.outputs["m"]["results"]
        assert gathered.type_id == f"list<{type_id}>"
        children = list_children(gathered)
        assert children is not None
        assert [child.type_id for child in children] == [type_id, type_id]
        assert [child.resolve() for child in children] == payloads

    run_scenario(scenario())


def test_fold_state_preserves_heterogeneous_list_backed_value() -> None:
    async def scenario() -> None:
        heterogeneous_type_id = "test.heterogeneous"
        heterogeneous = TypeExpr.concrete(heterogeneous_type_id)
        region = RegionNode(
            kind="fold",
            body=Graph(
                nodes={"identity": GraphNode("test.generic_identity", {"value": port("carry")})}
            ),
            ports={"item": INT, "carry": heterogeneous},
            inputs={"item": [0, 1], "carry": [7, "7"]},
            element_ports=("item",),
            state_ports=("carry",),
            outputs={
                "carry": RegionOutput(Link("identity", "value"), mode="state"),
                "observed": RegionOutput(Link("identity", "value")),
            },
        )
        result = await make_engine(extra_types=(heterogeneous_type_id,)).run(
            Graph(nodes={"f": region}), ["f"]
        )

        assert result.outputs["f"]["carry"].type_id == heterogeneous_type_id
        assert result.outputs["f"]["carry"].resolve() == [7, "7"]
        observed = list_children(result.outputs["f"]["observed"])
        assert observed is not None
        assert [value.type_id for value in observed] == [
            heterogeneous_type_id,
            heterogeneous_type_id,
        ]
        assert [value.resolve() for value in observed] == [[7, "7"], [7, "7"]]

    run_scenario(scenario())


def test_map_region_selects_lazy_branch_per_iteration() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        region = map_region(
            body=Graph(
                nodes={
                    "false": GraphNode("test.add_one", {"value": port("item")}),
                    "true": GraphNode("test.mul", {"a": port("item"), "b": 2}),
                    "select": GraphNode(
                        "dinkster.value.select",
                        {
                            "condition": port("choose"),
                            "branch.on_false": Link("false", "out"),
                            "branch.on_true": Link("true", "out"),
                        },
                    ),
                }
            ),
            ports={"item": INT, "choose": BOOL},
            inputs={"item": [1, 2, 3], "choose": [False, True, False]},
            element_ports=("item", "choose"),
            outputs={"results": RegionOutput(Link("select", "value"))},
        )

        result = await make_engine(extra_nodes=(ValueSelect,)).run(
            Graph(nodes={"m": region}), ["m"]
        )

        assert result.outputs["m"]["results"].resolve() == [2, 4, 4]
        assert AddOne.ran == [1, 3]
        assert "m[0]/true" not in result.executed
        assert "m[1]/false" not in result.executed
        assert "m[2]/true" not in result.executed

    run_scenario(scenario())


def test_region_selector_can_demand_direct_body_port() -> None:
    async def scenario() -> None:
        region = map_region(
            body=Graph(
                nodes={
                    "select": GraphNode(
                        "dinkster.value.select",
                        {
                            "condition": port("choose"),
                            "branch.on_false": port("left"),
                            "branch.on_true": port("right"),
                        },
                    )
                }
            ),
            ports={"left": INT, "right": INT, "choose": BOOL},
            inputs={
                "left": [1, 2, 3],
                "right": [10, 20, 30],
                "choose": [False, True, False],
            },
            element_ports=("left", "right", "choose"),
            outputs={"results": RegionOutput(Link("select", "value"))},
        )

        result = await make_engine(extra_nodes=(ValueSelect,)).run(
            Graph(nodes={"m": region}), ["m"]
        )

        assert result.outputs["m"]["results"].resolve() == [1, 20, 3]

    run_scenario(scenario())


def test_map_region_lazy_worker_replays_distinct_iteration_demands() -> None:
    async def scenario() -> None:
        events: list[EngineEvent] = []
        engine = make_engine(events, (RouteSwitch,))
        region = map_region(
            body=Graph(
                nodes={
                    "false": GraphNode("test.add_one", {"value": port("item")}),
                    "true": GraphNode("test.mul", {"a": port("item"), "b": 2}),
                    "route": GraphNode(
                        "dinkster.route.switch",
                        {
                            "index": port("choice"),
                            "values.false": Link("false", "out"),
                            "values.true": Link("true", "out"),
                        },
                    ),
                }
            ),
            ports={"item": INT, "choice": INT},
            inputs={"item": [7, 7], "choice": [0, 1]},
            element_ports=("item", "choice"),
            outputs={"results": RegionOutput(Link("route", "value"))},
        )
        graph = Graph(nodes={"m": region})

        first = await engine.run(graph, ["m"])
        assert first.outputs["m"]["results"].resolve() == [8, 14]
        assert sorted(first.executed) == [
            "m[0]/false",
            "m[0]/route",
            "m[1]/route",
            "m[1]/true",
        ]
        demand_paths = {
            event.node_id
            for event in events
            if event.kind == "node_event" and event.detail.get("name") == "lazy_demand"
        }
        assert demand_paths == {"m[0]/route", "m[1]/route"}

        second = await engine.run(graph, ["m"])
        assert second.outputs["m"]["results"].resolve() == [8, 14]
        assert second.executed == ()
        assert sorted(second.cached) == [
            "m[0]/false",
            "m[0]/route",
            "m[1]/route",
            "m[1]/true",
        ]

    run_scenario(scenario())


def test_named_route_selects_stable_member_ids_per_iteration() -> None:
    async def scenario() -> None:
        region = map_region(
            body=Graph(
                nodes={
                    "left": GraphNode("test.add_one", {"value": port("item")}),
                    "right": GraphNode("test.mul", {"a": port("item"), "b": 2}),
                    "route": GraphNode(
                        "dinkster.route.switch_by_name",
                        {
                            "choice": port("choice"),
                            "values.stable_left": Link("left", "out"),
                            "values.stable_right": Link("right", "out"),
                        },
                    ),
                }
            ),
            ports={"item": INT, "choice": COMBO},
            inputs={
                "item": [7, 7, 7],
                "choice": ["stable_left", "stable_right", "stable_left"],
            },
            element_ports=("item", "choice"),
            outputs={"results": RegionOutput(Link("route", "value"))},
        )

        result = await make_engine(extra_nodes=(RouteSwitchByName,)).run(
            Graph(nodes={"m": region}), ["m"]
        )

        assert result.outputs["m"]["results"].resolve() == [8, 14, 8]
        assert sorted((*result.executed, *result.cached)) == [
            "m[0]/left",
            "m[0]/route",
            "m[1]/right",
            "m[1]/route",
            "m[2]/left",
            "m[2]/route",
        ]
        assert "m[1]/right" in result.executed
        assert "m[1]/route" in result.executed
        assert len(result.executed) == 4
        assert len(result.cached) == 2

    run_scenario(scenario())


def test_lazy_gate_preserves_gather_absence_and_explicit_compaction() -> None:
    async def scenario() -> None:
        body = Graph(
            nodes={
                "add": GraphNode("test.add_one", {"value": port("item")}),
                "gate": GraphNode(
                    "dinkster.route.gate",
                    {"condition": port("keep"), "value": Link("add", "out")},
                ),
            }
        )
        fields = {
            "body": body,
            "ports": {"item": INT, "keep": BOOL},
            "inputs": {"item": [1, 2], "keep": [True, False]},
            "element_ports": ("item", "keep"),
        }
        gathered = map_region(
            **fields,
            outputs={"results": RegionOutput(Link("gate", "value"))},
        )
        compact = map_region(
            **fields,
            outputs={"results": RegionOutput(Link("gate", "value"), mode="compact")},
        )
        engine = make_engine(extra_nodes=(RouteGate,))

        gathered_result = await engine.run(Graph(nodes={"m": gathered}), ["m"])
        compact_result = await engine.run(Graph(nodes={"m": compact}), ["m"])

        assert is_absent(gathered_result.outputs["m"]["results"])
        assert compact_result.outputs["m"]["results"].resolve() == [2]
        assert "m[1]/add" not in gathered_result.executed
        assert "m[1]/add" not in compact_result.executed

    run_scenario(scenario())


def test_fold_region_selects_lazy_branch_from_prior_state() -> None:
    async def scenario() -> None:
        region = fold_region(
            body=Graph(
                nodes={
                    "even": GraphNode("test.is_even", {"value": port("total")}),
                    "add": GraphNode("test.add_pair", {"a": port("total"), "b": port("item")}),
                    "multiply": GraphNode("test.mul", {"a": port("total"), "b": port("item")}),
                    "select": GraphNode(
                        "dinkster.value.select",
                        {
                            "condition": Link("even", "result"),
                            "branch.on_false": Link("multiply", "out"),
                            "branch.on_true": Link("add", "out"),
                        },
                    ),
                }
            ),
            outputs={"total": RegionOutput(Link("select", "value"), mode="state")},
        )

        result = await make_engine(extra_nodes=(ValueSelect,)).run(
            Graph(nodes={"f": region}), ["f"]
        )

        assert result.outputs["f"]["total"].resolve() == 20
        assert "f[0]/multiply" not in result.executed
        assert "f[1]/add" not in result.executed
        assert "f[2]/multiply" not in result.executed
        assert "f[3]/add" not in result.executed

    run_scenario(scenario())


def test_while_region_selects_lazy_continuation_branch() -> None:
    async def scenario() -> None:
        region = while_region(
            body=Graph(
                nodes={
                    "next": GraphNode("test.add_one", {"value": port("count")}),
                    "even": GraphNode("test.is_even", {"value": Link("next", "out")}),
                    "short": GraphNode(
                        "test.below_limit", {"value": Link("next", "out"), "limit": 3}
                    ),
                    "long": GraphNode(
                        "test.below_limit", {"value": Link("next", "out"), "limit": 4}
                    ),
                    "select": GraphNode(
                        "dinkster.value.select",
                        {
                            "condition": Link("even", "result"),
                            "branch.on_false": Link("short", "result"),
                            "branch.on_true": Link("long", "result"),
                        },
                    ),
                }
            ),
            outputs={"count": RegionOutput(Link("next", "out"), mode="state")},
            continue_source=Link("select", "value"),
        )

        result = await make_engine(extra_nodes=(ValueSelect,)).run(
            Graph(nodes={"w": region}), ["w"]
        )

        assert result.outputs["w"]["count"].resolve() == 3
        assert "w[0]/long" not in result.executed
        assert "w[1]/short" not in result.executed
        assert "w[2]/long" not in result.executed

    run_scenario(scenario())


def test_lazy_map_failure_cancels_selected_sibling_iteration() -> None:
    class CoordinatedBranch(Node):
        started: asyncio.Event
        cancelled: asyncio.Event

        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.coordinated_branch",
                body=(Input("fail", BOOL), Output("value", INT)),
                io_bound=True,
            )

        @classmethod
        async def execute(cls, fail: bool) -> Mapping[str, object]:
            if fail:
                await cls.started.wait()
                raise ValueError("selected branch failed")
            cls.started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cls.cancelled.set()
                raise
            raise AssertionError("blocking branch unexpectedly resumed")

    async def scenario() -> None:
        CoordinatedBranch.started = asyncio.Event()
        CoordinatedBranch.cancelled = asyncio.Event()
        region = map_region(
            body=Graph(
                nodes={
                    "fail": GraphNode("test.coordinated_branch", {"fail": True}),
                    "block": GraphNode("test.coordinated_branch", {"fail": False}),
                    "select": GraphNode(
                        "dinkster.value.select",
                        {
                            "condition": port("choose"),
                            "branch.on_false": Link("fail", "value"),
                            "branch.on_true": Link("block", "value"),
                        },
                    ),
                }
            ),
            ports={"choose": BOOL},
            inputs={"choose": [False, True]},
            element_ports=("choose",),
            outputs={"results": RegionOutput(Link("select", "value"))},
        )

        with pytest.raises(ExecutionError, match="selected branch failed") as caught:
            await make_engine(extra_nodes=(ValueSelect, CoordinatedBranch)).run(
                Graph(nodes={"m": region}), ["m"]
            )

        assert caught.value.error.node_id == "m[0]/fail"
        assert CoordinatedBranch.started.is_set()
        assert CoordinatedBranch.cancelled.is_set()

    run_scenario(scenario())


def test_lazy_demanded_region_prepares_its_body_types() -> None:
    class LazyIntConsumer(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-region-consumer",
                body=(Input("value", INT, lazy=True), Output("value", INT)),
            )

        @classmethod
        def check_lazy_status(cls, value: int | None) -> tuple[str, ...]:
            return ("value",) if value is None else ()

        @classmethod
        def execute(cls, value: int | None) -> Mapping[str, object]:
            return cls.outputs(value=value)

    class TrackingWorker(InProcessWorker):
        def __init__(
            self,
            node_types: Mapping[str, type[Node]],
            registry: TypeRegistry,
        ) -> None:
            super().__init__(node_types, registry)
            self.prepared: list[tuple[str, ...]] = []

        async def prepare(self, node_types: Sequence[str]) -> None:
            self.prepared.append(tuple(node_types))
            await super().prepare(node_types)

    async def scenario() -> None:
        node_types = (*NODES, LazyIntConsumer)
        registry = TypeRegistry()
        register_core_types(registry)
        worker = TrackingWorker(build_node_types(node_types), registry)
        engine = Engine(
            schemas=build_schemas(node_types),
            registry=registry,
            worker=worker,
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            {
                "region": fold_region(),
                "consumer": GraphNode(
                    "test.lazy-region-consumer",
                    {"value": Link("region", "total")},
                ),
            }
        )

        result = await engine.run(graph, ["consumer"])
        assert result.outputs["consumer"]["value"].resolve() == 10
        assert ("test.add_pair",) in worker.prepared

    run_scenario(scenario())


def test_lazy_route_does_not_execute_an_unselected_region() -> None:
    async def scenario() -> None:
        AddPair.calls.clear()
        node_types = (*NODES, RouteSwitch)
        registry = TypeRegistry()
        register_core_types(registry)
        engine = Engine(
            schemas=build_schemas(node_types),
            registry=registry,
            worker=InProcessWorker(build_node_types(node_types), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            {
                "unselected": fold_region(
                    inputs={"item": [1, 2], "total": 0},
                ),
                "selected": fold_region(
                    inputs={"item": [10, 20], "total": 0},
                ),
                "route": GraphNode(
                    "dinkster.route.switch",
                    {
                        "index": 1,
                        "values.unselected": Link("unselected", "total"),
                        "values.selected": Link("selected", "total"),
                    },
                ),
            }
        )

        result = await engine.run(graph, ["route"])
        assert result.outputs["route"]["value"].resolve() == 30
        assert AddPair.calls == [(0, 10), (10, 20)]
        assert "route" in result.executed
        assert all(not node_id.startswith("unselected") for node_id in result.executed)

    run_scenario(scenario())


def test_map_region_accepts_typed_literal_input() -> None:
    """Region inputs share the typed-literal wrap path: the stamp names the
    runtime type instead of the declared port type (redundant on this
    concrete port - a warning, not an error - but the wrap must follow the
    stamp exactly as on node inputs)."""
    from dinkster_graph import TypedLiteral

    async def scenario() -> None:
        engine = make_engine()
        region = map_region(inputs={"item": TypedLiteral("list<INT>", [10, 20, 30])})
        result = await engine.run(Graph(nodes={"m": region}), ["m"])
        children = list_children(result.outputs["m"]["results"])
        assert children is not None
        assert [c.resolve() for c in children] == [11, 21, 31]

    run_scenario(scenario())


def test_map_region_zero_items_yields_typed_empty_list() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        engine = make_engine()
        result = await engine.run(Graph(nodes={"m": map_region(inputs={"item": []})}), ["m"])
        out = result.outputs["m"]["results"]
        assert out.type_id == "list<INT>"
        assert list_children(out) == ()
        assert AddOne.ran == []  # the body never ran

    run_scenario(scenario())


def test_region_index_counts_map_fold_and_while_iterations() -> None:
    async def scenario() -> None:
        map_loop = map_region(
            body=Graph(nodes={}),
            outputs={"indexes": RegionOutput(port(REGION_INDEX_PORT_ID))},
        )
        fold_loop = fold_region(
            outputs={
                "total": RegionOutput(Link("acc", "out"), mode="state"),
                "indexes": RegionOutput(port(REGION_INDEX_PORT_ID)),
            }
        )
        while_loop = while_region(
            outputs={
                "count": RegionOutput(Link("step", "next"), mode="state"),
                "indexes": RegionOutput(port(REGION_INDEX_PORT_ID)),
            }
        )
        graph = Graph(nodes={"map": map_loop, "fold": fold_loop, "while": while_loop})

        result = await make_engine().run(graph, ["map", "fold", "while"])

        assert result.outputs["map"]["indexes"].resolve() == [0, 1, 2]
        assert result.outputs["fold"]["indexes"].resolve() == [0, 1, 2, 3]
        assert result.outputs["while"]["indexes"].resolve() == [0, 1, 2, 3, 4]

    run_scenario(scenario())


def test_nested_region_index_belongs_to_the_immediate_region() -> None:
    async def scenario() -> None:
        inner = RegionNode(
            kind="map",
            body=Graph(nodes={}),
            ports={"item": INT},
            inputs={"item": port("row")},
            element_ports=("item",),
            outputs={"indexes": RegionOutput(port(REGION_INDEX_PORT_ID))},
        )
        outer = RegionNode(
            kind="map",
            body=Graph(nodes={"inner": inner}),
            ports={"row": TypeExpr.list_of(INT)},
            inputs={"row": [[10, 20], [30, 40, 50]]},
            element_ports=("row",),
            outputs={"indexes": RegionOutput(Link("inner", "indexes"))},
        )

        result = await make_engine().run(Graph(nodes={"outer": outer}), ["outer"])

        assert result.outputs["outer"]["indexes"].resolve() == [[0, 1], [0, 1, 2]]

    run_scenario(scenario())


def test_declared_index_state_shadows_the_implicit_region_index() -> None:
    async def scenario() -> None:
        region = RegionNode(
            kind="while",
            body=Graph(
                nodes={
                    "step": GraphNode(
                        "test.counter_step",
                        {"count": port("index"), "limit": port("limit")},
                    )
                }
            ),
            ports={"index": INT, "limit": INT},
            inputs={"index": 10, "limit": 13},
            state_ports=("index",),
            outputs={"index": RegionOutput(Link("step", "next"), mode="state")},
            continue_source=Link("step", "keep_going"),
            max_iterations=5,
        )

        result = await make_engine().run(Graph(nodes={"while": region}), ["while"])

        assert result.outputs["while"]["index"].resolve() == 13

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        (flatten_region(), [1, 2, 3, 4, 5, 6]),
        (
            flatten_region(
                binding="broadcast",
                ports={"items": TypeExpr.list_of(INT), "ticks": INT},
                inputs={"items": [[1], [2, 3]], "ticks": [10, 20, 30]},
                element_ports=("items", "ticks"),
            ),
            [1, 2, 3, 2, 3],
        ),
    ],
)
def test_flatten_concatenates_in_iteration_order_under_zip_and_broadcast(
    region: RegionNode, expected: list[int]
) -> None:
    async def scenario() -> None:
        result = await make_engine().run(Graph(nodes={"m": region}), ["m"])
        output = result.outputs["m"]["items"]
        assert output.type_id == "list<INT>"
        assert output.resolve() == expected

    run_scenario(scenario())


def test_zip_binding_requires_equal_lengths() -> None:
    async def scenario() -> None:
        engine = make_engine()
        region = RegionNode(
            kind="map",
            body=Graph(
                nodes={"add": GraphNode("test.add_pair", {"a": port("xs"), "b": port("ys")})}
            ),
            ports={"xs": INT, "ys": INT},
            inputs={"xs": [1, 2, 3], "ys": [10, 20]},
            element_ports=("xs", "ys"),
            outputs={"sums": RegionOutput(Link("add", "out"))},
        )
        assert has_errors(validate(Graph(nodes={"m": region}), build_schemas(NODES), ["m"]))
        region = replace(region, inputs={"xs": Link("xs", "value"), "ys": Link("ys", "value")})
        graph = Graph(
            nodes={
                "xs": GraphNode("test.list_identity", {"value": [1, 2, 3]}),
                "ys": GraphNode("test.list_identity", {"value": [10, 20]}),
                "m": region,
            }
        )
        with pytest.raises(ExecutionError, match=r"These lists have different lengths\."):
            await engine.run(graph, ["m"])

    run_scenario(scenario())


def test_broadcast_binding_repeats_final_elements_to_longest_list() -> None:
    async def scenario() -> None:
        engine = make_engine()
        result = await engine.run(Graph(nodes={"m": broadcast_region()}), ["m"])
        children = list_children(result.outputs["m"]["results"])
        assert children is not None
        assert [child.resolve() for child in children] == [11, 22, 32, 42, 52]

    run_scenario(scenario())


def test_broadcast_binding_promotes_singleton_across_all_iterations() -> None:
    async def scenario() -> None:
        engine = make_engine()
        region = broadcast_region(inputs={"left": [1], "right": [10, 20, 30]})
        result = await engine.run(Graph(nodes={"m": region}), ["m"])
        children = list_children(result.outputs["m"]["results"])
        assert children is not None
        assert [child.resolve() for child in children] == [11, 21, 31]

    run_scenario(scenario())


def test_broadcast_mixed_empty_lists_fail_explaining_missing_last_item() -> None:
    async def scenario() -> None:
        AddPair.calls.clear()
        engine = make_engine()
        region = broadcast_region(inputs={"left": [], "right": [10]})
        with pytest.raises(
            ExecutionError, match=r"One list is empty, so there is no last item to repeat\."
        ):
            await engine.run(Graph(nodes={"m": region}), ["m"])
        assert AddPair.calls == []

    run_scenario(scenario())


def test_broadcast_all_empty_lists_produce_zero_iterations() -> None:
    async def scenario() -> None:
        AddPair.calls.clear()
        engine = make_engine()
        region = broadcast_region(inputs={"left": [], "right": []})
        result = await engine.run(Graph(nodes={"m": region}), ["m"])
        children = list_children(result.outputs["m"]["results"])
        assert children == ()
        assert AddPair.calls == []
        assert result.executed == ()

    run_scenario(scenario())


def test_cross_binding_is_deterministic_cartesian_product() -> None:
    async def scenario() -> None:
        engine = make_engine()
        region = RegionNode(
            kind="map",
            body=Graph(nodes={"mul": GraphNode("test.mul", {"a": port("xs"), "b": port("ys")})}),
            ports={"xs": INT, "ys": INT},
            inputs={"xs": [1, 2, 3], "ys": [10, 100, 1000, 10000]},
            element_ports=("xs", "ys"),
            binding="cross",
            outputs={"products": RegionOutput(Link("mul", "out"))},
        )
        result = await engine.run(Graph(nodes={"m": region}), ["m"])
        children = list_children(result.outputs["m"]["products"])
        assert children is not None
        values = [c.resolve() for c in children]
        assert len(values) == 12  # 3 x 4, last port varying fastest
        assert values[:4] == [10, 100, 1000, 10000]
        assert values[4:8] == [20, 200, 2000, 20000]

    run_scenario(scenario())


def test_map_binding_count_respects_max_iterations() -> None:
    async def scenario() -> None:
        engine = make_engine()
        region = map_region(inputs={"item": [1, 2, 3]}, max_iterations=2)
        with pytest.raises(ExecutionError, match="max_iterations"):
            await engine.run(Graph(nodes={"m": region}), ["m"])

    run_scenario(scenario())


# -- engine: fold and while --------------------------------------------------


def test_fold_region_chains_state() -> None:
    async def scenario() -> None:
        engine = make_engine()
        result = await engine.run(Graph(nodes={"f": fold_region()}), ["f"])
        assert result.outputs["f"]["total"].resolve() == 10  # 0+1+2+3+4

    run_scenario(scenario())


def test_fold_with_zero_elements_returns_initial_state() -> None:
    async def scenario() -> None:
        engine = make_engine()
        region = fold_region(inputs={"item": [], "total": 42})
        result = await engine.run(Graph(nodes={"f": region}), ["f"])
        assert result.outputs["f"]["total"].resolve() == 42

    run_scenario(scenario())


def test_while_region_iterates_until_continue_false() -> None:
    async def scenario() -> None:
        events: list[EngineEvent] = []
        engine = make_engine(events)
        result = await engine.run(Graph(nodes={"w": while_region()}), ["w"])
        assert result.outputs["w"]["count"].resolve() == 5
        assert [e.detail["iteration"] for e in events if e.kind == "region_iteration_started"] == [
            0,
            1,
            2,
            3,
            4,
        ]
        assert [e.detail["iteration"] for e in events if e.kind == "region_iteration_finished"] == [
            0,
            1,
            2,
            3,
            4,
        ]
        finished = next(e for e in events if e.kind == "region_finished")
        assert finished.detail["iterations"] == 5

    run_scenario(scenario())


def test_while_region_cap_with_continue_true_is_loud() -> None:
    async def scenario() -> None:
        engine = make_engine()
        region = while_region(max_iterations=3)  # limit 5 is unreachable
        with pytest.raises(ExecutionError, match="max_iterations=3"):
            await engine.run(Graph(nodes={"w": region}), ["w"])

    run_scenario(scenario())


def test_conditional_is_zero_or_one_expansion() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        engine = make_engine()
        # then-branch: one element -> the body runs once
        result = await engine.run(Graph(nodes={"m": map_region(inputs={"item": [7]})}), ["m"])
        children = list_children(result.outputs["m"]["results"])
        assert children is not None and children[0].resolve() == 8
        # else-branch: zero elements -> the body never runs
        AddOne.ran.clear()
        await engine.run(Graph(nodes={"m": map_region(inputs={"item": []})}), ["m"])
        assert AddOne.ran == []

    run_scenario(scenario())


# -- engine: caching and coalescing ------------------------------------------


def test_per_item_caching_reexecutes_only_changed_iterations() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        engine = make_engine()
        await engine.run(Graph(nodes={"m": map_region(inputs={"item": [1, 2, 3]})}), ["m"])
        assert sorted(AddOne.ran) == [1, 2, 3]
        AddOne.ran.clear()
        # Change ONE element: only that iteration's body re-executes.
        result = await engine.run(
            Graph(nodes={"m": map_region(inputs={"item": [1, 99, 3]})}), ["m"]
        )
        assert AddOne.ran == [99]
        assert result.executed == ("m[1]/add",)
        assert sorted(result.cached) == ["m[0]/add", "m[2]/add"]

    run_scenario(scenario())


def test_region_index_participates_in_cache_identity_when_consumed() -> None:
    async def scenario() -> None:
        AddPair.calls.clear()
        engine = make_engine()
        region = map_region(
            body=Graph(
                nodes={
                    "add": GraphNode(
                        "test.add_pair",
                        {"a": port("item"), "b": port(REGION_INDEX_PORT_ID)},
                    )
                }
            ),
            inputs={"item": [7, 7, 7]},
        )
        graph = Graph(nodes={"m": region})

        first = await engine.run(graph, ["m"])
        assert first.outputs["m"]["results"].resolve() == [7, 8, 9]
        assert sorted(AddPair.calls) == [(7, 0), (7, 1), (7, 2)]
        assert len(first.executed) == 3

        AddPair.calls.clear()
        second = await engine.run(graph, ["m"])
        assert AddPair.calls == []
        assert second.executed == ()
        assert sorted(second.cached) == ["m[0]/add", "m[1]/add", "m[2]/add"]

    run_scenario(scenario())


def test_stateless_fold_executes_in_iteration_order() -> None:
    async def scenario() -> None:
        AddPair.calls.clear()
        region = RegionNode(
            kind="fold",
            body=Graph(
                nodes={
                    "add": GraphNode(
                        "test.add_pair",
                        {"a": port("item"), "b": port(REGION_INDEX_PORT_ID)},
                    )
                }
            ),
            ports={"item": INT},
            inputs={"item": [30, 10, 20]},
            element_ports=("item",),
            outputs={"results": RegionOutput(Link("add", "out"))},
        )
        result = await make_engine().run(Graph(nodes={"f": region}), ["f"])
        assert AddPair.calls == [(30, 0), (10, 1), (20, 2)]
        assert result.outputs["f"]["results"].resolve() == [30, 11, 22]

    run_scenario(scenario())


@pytest.mark.parametrize("items", [[4, 8, 15], []])
def test_last_output_returns_final_value_or_typed_absence(items: list[int]) -> None:
    async def scenario() -> None:
        region = map_region(
            inputs={"item": items},
            outputs={"result": RegionOutput(Link("add", "out"), mode="last")},
        )
        result = await make_engine().run(Graph(nodes={"m": region}), ["m"])
        output = result.outputs["m"]["result"]
        if items:
            assert output.resolve() == 16
            assert output.type_id == "INT"
        else:
            assert is_absent(output)
            assert output.meta.get(ABSENT_ORIGIN_META_KEY) == "m/result"
            assert output.meta.get(ABSENT_STANDS_FOR_META_KEY) == "INT"

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("cache_policy", "calls_on_first", "calls_after_second"),
    [("reuse", 1, 1), ("rerun", 3, 6)],
)
def test_region_cache_policy_applies_to_each_occurrence_across_runs(
    cache_policy: Literal["reuse", "rerun"],
    calls_on_first: int,
    calls_after_second: int,
) -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        engine = make_engine()
        region = map_region(inputs={"item": [7, 7, 7]}, cache_policy=cache_policy)
        graph = Graph(nodes={"m": region})

        first = await engine.run(graph, ["m"])
        assert first.outputs["m"]["results"].resolve() == [8, 8, 8]
        assert len(AddOne.ran) == calls_on_first
        if cache_policy == "reuse":
            assert len(first.executed) == 1
            assert len(first.cached) == 2

        second = await engine.run(graph, ["m"])
        assert second.outputs["m"]["results"].resolve() == [8, 8, 8]
        assert len(AddOne.ran) == calls_after_second
        if cache_policy == "reuse":
            assert len(second.cached) == 3
        else:
            assert second.cached == ()
            assert len(second.executed) == 3

    run_scenario(scenario())


def test_execution_no_cache_overrides_nested_region_reuse() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        engine = make_engine()
        graph = Graph(nodes={"m": map_region(inputs={"item": [7, 7, 7]})})

        warmup = await engine.run(graph, ["m"])
        result = await engine.run(graph, ["m"], cache_enabled=False)

        assert warmup.outputs["m"]["results"].resolve() == [8, 8, 8]
        assert result.outputs["m"]["results"].resolve() == [8, 8, 8]
        assert AddOne.ran == [7, 7, 7, 7]
        assert len(result.executed) == 3
        assert result.cached == ()

    run_scenario(scenario())


def test_inner_reuse_overrides_outer_rerun() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        AddPair.calls.clear()
        engine = make_engine()
        inner = map_region(inputs={"item": port("row")}, cache_policy="reuse")
        outer = RegionNode(
            kind="map",
            body=Graph(
                nodes={
                    "inner": inner,
                    "outer_probe": GraphNode(
                        "test.add_pair",
                        {"a": port(REGION_INDEX_PORT_ID), "b": 100},
                    ),
                }
            ),
            ports={"row": TypeExpr.list_of(INT)},
            inputs={"row": [[0, 1], [0, 1]]},
            element_ports=("row",),
            outputs={
                "rows": RegionOutput(Link("inner", "results")),
                "outer_probes": RegionOutput(Link("outer_probe", "out")),
            },
            cache_policy="rerun",
        )
        graph = Graph(nodes={"outer": outer})

        first = await engine.run(graph, ["outer"])
        second = await engine.run(graph, ["outer"])

        assert first.outputs["outer"]["rows"].resolve() == [[1, 2], [1, 2]]
        assert second.outputs["outer"]["rows"].resolve() == [[1, 2], [1, 2]]
        assert first.outputs["outer"]["outer_probes"].resolve() == [100, 101]
        assert second.outputs["outer"]["outer_probes"].resolve() == [100, 101]
        assert sorted(AddOne.ran) == [0, 1]
        assert sorted(AddPair.calls) == [(0, 100), (0, 100), (1, 100), (1, 100)]
        assert len(first.executed) == 4
        assert len(first.cached) == 2
        assert len(second.executed) == 2
        assert len(second.cached) == 4

    run_scenario(scenario())


def test_native_nested_reuse_coalesces_identical_inputs_across_iterations() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        engine = make_engine()
        inner = map_region(inputs={"item": port("row")}, cache_policy="reuse")
        outer = RegionNode(
            kind="map",
            body=Graph(nodes={"inner": inner}),
            ports={"row": TypeExpr.list_of(INT)},
            inputs={"row": [[7, 7], [7, 7]]},
            element_ports=("row",),
            outputs={"rows": RegionOutput(Link("inner", "results"))},
            cache_policy="reuse",
        )
        graph = Graph(nodes={"outer": outer})

        first = await engine.run(graph, ["outer"])
        second = await engine.run(graph, ["outer"])

        assert first.outputs["outer"]["rows"].resolve() == [[8, 8], [8, 8]]
        assert second.outputs["outer"]["rows"].resolve() == [[8, 8], [8, 8]]
        assert AddOne.ran == [7]
        assert len(first.executed) == 1
        assert len(first.cached) == 3
        assert second.executed == ()
        assert len(second.cached) == 4

    run_scenario(scenario())


def test_nested_reuse_coalesces_matching_iteration_inputs() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        engine = make_engine()
        inner = map_region(inputs={"item": port("row")}, cache_policy="reuse")
        outer = RegionNode(
            kind="map",
            body=Graph(nodes={"inner": inner}),
            ports={"row": TypeExpr.list_of(INT)},
            inputs={"row": [[0, 1], [0, 1]]},
            element_ports=("row",),
            outputs={"rows": RegionOutput(Link("inner", "results"))},
            cache_policy="reuse",
        )
        graph = Graph(nodes={"outer": outer})

        first = await engine.run(graph, ["outer"])
        second = await engine.run(graph, ["outer"])

        assert first.outputs["outer"]["rows"].resolve() == [[1, 2], [1, 2]]
        assert second.outputs["outer"]["rows"].resolve() == [[1, 2], [1, 2]]
        assert sorted(AddOne.ran) == [0, 1]
        assert len(first.executed) == 2
        assert len(first.cached) == 2
        assert second.executed == ()
        assert len(second.cached) == 4

    run_scenario(scenario())


# -- engine: absence ---------------------------------------------------------


def test_absent_region_input_skips_the_whole_region() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        events: list[EngineEvent] = []
        engine = make_engine(events)
        graph = Graph(
            nodes={
                "src": GraphNode("test.maybe_list", {"produce": False}),
                "m": map_region(inputs={"item": Link("src", "values")}),
            }
        )
        result = await engine.run(graph, ["m"])
        out = result.outputs["m"]["results"]
        assert is_absent(out)
        assert out.meta.get(ABSENT_ORIGIN_META_KEY) == "src/values"  # root provenance
        assert AddOne.ran == []
        assert "m" in result.skipped
        skip_event = next(e for e in events if e.kind == "node_skipped")
        assert skip_event.node_id == "m"

    run_scenario(scenario())


def test_region_input_whose_wire_gives_nothing_skips_the_whole_region() -> None:
    async def scenario() -> None:
        AddOne.ran.clear()
        engine = make_engine()
        graph = Graph(nodes={"m": map_region(inputs={"item": AbsentInput("the list was removed")})})
        result = await engine.run(graph, ["m"])
        out = result.outputs["m"]["results"]
        assert is_absent(out)
        assert out.meta.get(ABSENT_ORIGIN_META_KEY) == "m/item"
        assert out.meta.get(ABSENT_REASON_META_KEY) == "the list was removed"
        assert AddOne.ran == []
        assert "m" in result.skipped

    run_scenario(scenario())


@pytest.mark.parametrize("kind", ["map", "repeat"])
@pytest.mark.parametrize("generic_gate", [False, True])
def test_gather_absence_preserves_repeat_positions(
    kind: Literal["map", "repeat"], generic_gate: bool
) -> None:
    async def scenario() -> None:
        engine = make_engine(extra_nodes=(ListElement, RouteGate))
        body = (
            GraphNode("dinkster.route.gate", {"value": port("item"), "condition": port("keep")})
            if generic_gate
            else GraphNode("test.maybe_double", {"value": port("item")})
        )
        output = "value" if generic_gate else "out"
        region = RegionNode(
            kind=kind,
            body=Graph(nodes={"maybe": body}),
            ports={"item": INT, "keep": BOOL},
            inputs={"item": [2, 3, 4], "keep": [True, False, True]},
            element_ports=("item", "keep"),
            outputs={"results": RegionOutput(Link("maybe", output))},
        )
        graph = Graph(
            nodes={
                "m": region,
                "first": GraphNode("std.list.element", {"list": Link("m", "results"), "index": 0}),
                "missing": GraphNode(
                    "std.list.element", {"list": Link("m", "results"), "index": 1}
                ),
                "last": GraphNode("std.list.element", {"list": Link("m", "results"), "index": 2}),
            }
        )
        result = await engine.run(graph, ["m", "first", "missing", "last"])
        out = result.outputs["m"]["results"]
        if kind == "map":
            assert is_absent(out)
            assert out.meta.get(ABSENT_ORIGIN_META_KEY) == f"m[1]/maybe/{output}"
        else:
            first, last = (2, 4) if generic_gate else (4, 8)
            assert out.type_id == "list<INT>"
            assert out.resolve() == [first, None, last]
            assert result.outputs["first"]["item"].resolve() == first
            assert result.outputs["last"]["item"].resolve() == last
            missing = result.outputs["missing"]["item"]
            assert is_absent(missing)
            assert missing.meta.get(ABSENT_ORIGIN_META_KEY) == f"m[1]/maybe/{output}"
            assert missing.meta.get(ABSENT_STANDS_FOR_META_KEY) == "INT"

    run_scenario(scenario())


def test_compact_gather_omits_absent_iterations_in_order() -> None:
    async def scenario() -> None:
        region = RegionNode(
            kind="map",
            body=Graph(nodes={"maybe": GraphNode("test.maybe_double", {"value": port("item")})}),
            ports={"item": INT},
            inputs={"item": [6, 3, 2, 5, 4]},
            element_ports=("item",),
            outputs={"results": RegionOutput(Link("maybe", "out"), mode="compact")},
        )
        result = await make_engine().run(Graph(nodes={"m": region}), ["m"])
        out = result.outputs["m"]["results"]
        assert out.type_id == "list<INT>"
        assert out.resolve() == [12, 4, 8]

    run_scenario(scenario())


def test_compact_gather_does_not_turn_failed_iterations_into_absence() -> None:
    async def scenario() -> None:
        events: list[EngineEvent] = []
        region = RegionNode(
            kind="map",
            body=Graph(nodes={"fail": GraphNode("test.fail_on_odd", {"value": port("item")})}),
            ports={"item": INT},
            inputs={"item": [2, 3, 4]},
            element_ports=("item",),
            outputs={"results": RegionOutput(Link("fail", "out"), mode="compact")},
        )
        with pytest.raises(ExecutionError, match="odd input failed"):
            await make_engine(events).run(Graph(nodes={"m": region}), ["m"])
        failed_iteration_started = any(
            event.kind == "region_iteration_started" and event.detail["iteration"] == 1
            for event in events
        )
        failed_iteration_finished = [
            event.detail
            for event in events
            if event.kind == "region_iteration_finished" and event.detail["iteration"] == 1
        ]
        assert failed_iteration_started
        assert failed_iteration_finished == [{"iteration": 1, "status": "failed"}]

    run_scenario(scenario())


@pytest.mark.parametrize("items", [[1, 3, 5], []])
def test_compact_gather_all_absent_or_zero_iterations_is_typed_empty(items: list[int]) -> None:
    async def scenario() -> None:
        region = RegionNode(
            kind="map",
            body=Graph(nodes={"maybe": GraphNode("test.maybe_double", {"value": port("item")})}),
            ports={"item": INT},
            inputs={"item": items},
            element_ports=("item",),
            outputs={"results": RegionOutput(Link("maybe", "out"), mode="compact")},
        )
        result = await make_engine().run(Graph(nodes={"m": region}), ["m"])
        out = result.outputs["m"]["results"]
        assert out.type_id == "list<INT>"
        assert list_children(out) == ()

    run_scenario(scenario())


def test_compact_gather_is_legal_for_fold_and_while() -> None:
    async def scenario() -> None:
        fold = fold_region(
            body=Graph(
                nodes={
                    "acc": GraphNode("test.add_pair", {"a": port("total"), "b": port("item")}),
                    "maybe": GraphNode("test.maybe_double", {"value": port("item")}),
                }
            ),
            inputs={"item": [2, 3, 4], "total": 0},
            outputs={
                "total": RegionOutput(Link("acc", "out"), mode="state"),
                "present": RegionOutput(Link("maybe", "out"), mode="compact"),
            },
        )
        fold_result = await make_engine().run(Graph(nodes={"f": fold}), ["f"])
        assert fold_result.outputs["f"]["present"].resolve() == [4, 8]

        while_loop = while_region(
            body=Graph(
                nodes={
                    "step": GraphNode(
                        "test.counter_step",
                        {"count": port("count"), "limit": port("limit")},
                    ),
                    "maybe": GraphNode("test.maybe_double", {"value": Link("step", "next")}),
                }
            ),
            outputs={
                "count": RegionOutput(Link("step", "next"), mode="state"),
                "present": RegionOutput(Link("maybe", "out"), mode="compact"),
            },
        )
        while_result = await make_engine().run(Graph(nodes={"w": while_loop}), ["w"])
        assert while_result.outputs["w"]["present"].resolve() == [4, 8]

    run_scenario(scenario())


def test_nested_compact_gathers_preserve_region_boundaries() -> None:
    async def scenario() -> None:
        inner = RegionNode(
            kind="map",
            body=Graph(nodes={"maybe": GraphNode("test.maybe_double", {"value": port("item")})}),
            ports={"item": INT},
            inputs={"item": port("row")},
            element_ports=("item",),
            outputs={"present": RegionOutput(Link("maybe", "out"), mode="compact")},
        )
        outer = RegionNode(
            kind="map",
            body=Graph(nodes={"inner": inner}),
            ports={"row": TypeExpr.list_of(INT)},
            inputs={"row": [[3, 2, 6], [1, 5], [8, 7]]},
            element_ports=("row",),
            outputs={"rows": RegionOutput(Link("inner", "present"), mode="compact")},
        )
        result = await make_engine().run(Graph(nodes={"o": outer}), ["o"])
        assert result.outputs["o"]["rows"].resolve() == [[4, 12], [], [16]]

    run_scenario(scenario())


def test_absent_body_output_makes_whole_flatten_absent() -> None:
    async def scenario() -> None:
        inner = RegionNode(
            kind="map",
            body=Graph(nodes={"maybe": GraphNode("test.maybe_double", {"value": port("item")})}),
            ports={"item": INT},
            inputs={"item": port("row")},
            element_ports=("item",),
            outputs={"values": RegionOutput(Link("maybe", "out"))},
        )
        outer = RegionNode(
            kind="map",
            body=Graph(nodes={"inner": inner}),
            ports={"row": TypeExpr.list_of(INT)},
            inputs={"row": [[2], [3], [4]]},
            element_ports=("row",),
            outputs={"values": RegionOutput(Link("inner", "values"), mode="flatten")},
        )
        result = await make_engine().run(Graph(nodes={"o": outer}), ["o"])
        out = result.outputs["o"]["values"]
        assert is_absent(out)
        assert out.meta.get(ABSENT_ORIGIN_META_KEY) == "o[1]/inner[0]/maybe/out"

    run_scenario(scenario())


# -- engine: composition -----------------------------------------------------


def test_region_output_feeds_sibling_nodes() -> None:
    async def scenario() -> None:
        engine = make_engine()
        graph = Graph(
            nodes={
                "f": fold_region(),
                "after": GraphNode("test.add_one", {"value": Link("f", "total")}),
            }
        )
        result = await engine.run(graph, ["after"])
        assert result.outputs["after"]["out"].resolve() == 11

    run_scenario(scenario())


def test_broadcast_ports_pass_unchanged_into_every_iteration() -> None:
    async def scenario() -> None:
        engine = make_engine()
        region = RegionNode(
            kind="map",
            body=Graph(
                nodes={"add": GraphNode("test.add_pair", {"a": port("item"), "b": port("offset")})}
            ),
            ports={"item": INT, "offset": INT},
            inputs={"item": [1, 2, 3], "offset": 100},
            element_ports=("item",),
            outputs={"results": RegionOutput(Link("add", "out"))},
        )
        result = await engine.run(Graph(nodes={"m": region}), ["m"])
        children = list_children(result.outputs["m"]["results"])
        assert children is not None
        assert [c.resolve() for c in children] == [101, 102, 103]

    run_scenario(scenario())


def test_nested_regions_execute() -> None:
    async def scenario() -> None:
        engine = make_engine()
        inner = map_region(inputs={"item": port("row")})
        outer = RegionNode(
            kind="map",
            body=Graph(nodes={"inner": inner}),
            ports={"row": TypeExpr.list_of(INT)},
            inputs={"row": [[1, 2], [3, 4, 5]]},
            element_ports=("row",),
            outputs={"rows": RegionOutput(Link("inner", "results"))},
        )
        result = await engine.run(Graph(nodes={"o": outer}), ["o"])
        rows = list_children(result.outputs["o"]["rows"])
        assert rows is not None
        assert [[c.resolve() for c in (list_children(r) or ())] for r in rows] == [
            [2, 3],
            [4, 5, 6],
        ]

    run_scenario(scenario())


def test_occurrence_ids_compose_and_terminate_exactly_once() -> None:
    """Hazard H17: everything that multiplies execution mints new occurrence
    ids in the one closed grammar (node[i], '/'-nested), and each runtime id
    is monotonic - one start, one terminal event, nothing after terminal."""

    async def scenario() -> None:
        events: list[EngineEvent] = []
        engine = make_engine(events)
        inner = map_region(inputs={"item": port("row")})
        outer = RegionNode(
            kind="map",
            body=Graph(nodes={"inner": inner}),
            ports={"row": TypeExpr.list_of(INT)},
            inputs={"row": [[1, 2], [3, 4, 5]]},
            element_ports=("row",),
            outputs={"rows": RegionOutput(Link("inner", "results"))},
        )
        result = await engine.run(Graph(nodes={"o": outer}), ["o"])

        # Nested occurrences compose mechanically: outer[i]/inner[j]/node.
        assert sorted(result.executed) == [
            "o[0]/inner[0]/add",
            "o[0]/inner[1]/add",
            "o[1]/inner[0]/add",
            "o[1]/inner[1]/add",
            "o[1]/inner[2]/add",
        ]

        terminal = {"node_finished", "node_cached", "node_failed", "node_skipped"}
        started: dict[str, int] = {}
        terminated: dict[str, int] = {}
        for event in events:
            if event.node_id is None:
                continue
            if event.kind == "node_started":
                assert event.node_id not in terminated, (
                    f"{event.node_id} restarted after its terminal event"
                )
                started[event.node_id] = started.get(event.node_id, 0) + 1
            elif event.kind in terminal:
                terminated[event.node_id] = terminated.get(event.node_id, 0) + 1
        assert all(count == 1 for count in started.values()), started
        assert all(count == 1 for count in terminated.values()), terminated
        # Every started occurrence reached a terminal state.
        assert set(started) <= set(terminated), set(started) - set(terminated)
        for node_id in result.executed:
            assert terminated.get(node_id) == 1, f"{node_id} never terminated"

    run_scenario(scenario())


@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize("times", [0, 3])
def test_repeat_count_feeds_back_state(times: int, wired: bool) -> None:
    async def scenario() -> None:
        repeat = RegionNode(
            kind="repeat",
            body=Graph(nodes={"add": GraphNode("test.add_one", {"value": port("value")})}),
            ports={"times": INT, "value": INT},
            inputs={"times": Link("source", "out") if wired else times, "value": 10},
            count_port="times",
            state_ports=("value",),
            outputs={
                "value": RegionOutput(Link("add", "out"), "state"),
                "scan": RegionOutput(Link("add", "out")),
                "last": RegionOutput(Link("add", "out"), "last"),
            },
        )
        graph = Graph(
            nodes={"source": GraphNode("test.add_one", {"value": times - 1}), "r": repeat}
        )
        result = await make_engine().run(graph_from_wire(graph_to_wire(graph)), ["r"])
        assert result.outputs["r"]["value"].resolve() == (13 if times else 10)
        assert result.outputs["r"]["scan"].resolve() == ([11, 12, 13] if times else [])
        if times:
            assert result.outputs["r"]["last"].resolve() == 13
        else:
            assert is_absent(result.outputs["r"]["last"])
        assert ("source" in result.executed) == wired

    run_scenario(scenario())


@pytest.mark.parametrize("items,expected", [([2, 3, 8], [3, 4]), ([0, 2], [1, 3]), ([], [])])
@pytest.mark.parametrize("skipped", [False, True])
def test_repeat_until_stops_after_each_item(
    items: list[int], expected: list[int], skipped: bool
) -> None:
    async def scenario() -> None:
        repeat = replace(
            map_region(),
            kind="repeat",
            inputs={"item": items},
            body=Graph(
                nodes={
                    "add": GraphNode("test.add_one", {"value": port("item")}),
                    "even": GraphNode("test.is_even", {"value": Link("add", "out")}),
                    "gate": GraphNode(
                        "dinkster.route.gate", {"condition": False, "value": Link("even", "result")}
                    ),
                }
            ),
            until_source=Link("gate", "value") if skipped else Link("even", "result"),
        )
        events: list[EngineEvent] = []
        result = await make_engine(events, extra_nodes=(RouteGate,)).run(
            Graph(nodes={"r": repeat}), ["r"]
        )
        actual = [item + 1 for item in items] if skipped else expected
        assert result.outputs["r"]["results"].resolve() == actual
        assert [
            {key: e.detail[key] for key in ("iterations", "stoppedAtLimit")}
            for e in events
            if e.kind == "region_finished"
        ] == [{"iterations": len(actual), "stoppedAtLimit": False}]

    run_scenario(scenario())


def test_repeat_until_limit_returns_results_to_downstream() -> None:
    async def scenario() -> None:
        events: list[EngineEvent] = []
        repeat = RegionNode(
            kind="repeat",
            body=Graph(nodes={"even": GraphNode("test.is_even", {"value": port("value")})}),
            ports={"value": INT, "times": INT},
            inputs={"value": 3, "times": 2},
            count_port="times",
            until_source=Link("even", "result"),
            outputs={
                "rounds": RegionOutput(port("index")),
                "last": RegionOutput(port("index"), "last"),
            },
        )
        graph = Graph(
            nodes={"r": repeat, "after": GraphNode("test.add_one", {"value": Link("r", "last")})}
        )
        result = await make_engine(events).run(graph, ["after", "r"])
        assert result.outputs["r"]["rounds"].resolve() == [0, 1]
        assert result.outputs["after"]["out"].resolve() == 2
        finished = [
            {key: event.detail[key] for key in ("iterations", "stoppedAtLimit")}
            for event in events
            if event.kind == "region_finished"
        ]
        assert finished == [{"iterations": 2, "stoppedAtLimit": True}]

    run_scenario(scenario())


@pytest.mark.parametrize("wired", [False, True])
@pytest.mark.parametrize("count,until", [(-1, False), (-1, True), (0, True)])
def test_repeat_bad_count_refuses_before_round_zero(wired: bool, count: int, until: bool) -> None:
    async def scenario() -> None:
        region = RegionNode(
            kind="repeat",
            body=Graph(nodes={"even": GraphNode("test.is_even", {"value": port("index")})}),
            ports={"times": INT},
            inputs={"times": Link("count", "out") if wired else count},
            count_port="times",
            until_source=Link("even", "result") if until else None,
            outputs={"values": RegionOutput(port("index"))},
        )
        graph = Graph(nodes={"r": region, "count": GraphNode("test.add_one", {"value": count - 1})})
        events: list[EngineEvent] = []
        if wired:
            with pytest.raises(ExecutionError) as error:
                await make_engine(events).run(graph, ["r"])
            assert error.value.error.node_id == "r"
            assert error.value.error.hints[0].code == "bad-count"
            assert not any(e.kind == "region_iteration_started" for e in events)
        else:
            assert "bad-count" in codes(graph, ["r"])

    run_scenario(scenario())


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("sequential", [False, True])
def test_repeat_seeds_follow_whole_round_path(nested: bool, sequential: bool) -> None:
    class SeedValue(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.seed_value",
                replacements=(
                    ReplacementRule(
                        from_type="test.old_seed",
                        cases=(
                            ReplacementCase.build(
                                "test.seed_value",
                                inputs={"value": MappingSource.copy("outside")},
                                outputs={"value": "value"},
                            ),
                        ),
                    ),
                ),
                body=(
                    Input("value", INT, widget=NumberWidget(min=0, max=65535), seed=True),
                    Input(
                        "stepped",
                        INT,
                        default=9,
                        widget=NumberWidget(min=3, max=55, step=4, offset=1),
                        seed=True,
                    ),
                    Input("seed", INT, default=7, after_run="increment"),
                    Output("value", INT),
                    Output("stepped", INT),
                    Output("ordinary", INT),
                ),
            )

        @classmethod
        def execute(cls, *, value: int, stepped: int, seed: int) -> Mapping[str, object]:
            return cls.outputs(value=value, stepped=stepped, ordinary=seed)

    async def scenario() -> None:
        body = Graph(
            nodes={
                "source": GraphNode("test.seed_value", {"value": 7, "stepped": 9, "seed": 7}),
                "receiver": GraphNode("test.seed_value", {"value": Link("source", "value")}),
                "fixed": GraphNode("test.old_seed", {"outside": 7}, fixed_seed_inputs=("outside",)),
            }
        )
        inner = RegionNode(
            kind="repeat",
            body=body,
            ports={"times": INT, **({"state": INT} if sequential else {})},
            inputs={"times": 3 if nested else 4, **({"state": 0} if sequential else {})},
            count_port="times",
            state_ports=("state",) if sequential else (),
            outputs={
                "seeds": RegionOutput(Link("source", "value")),
                "stepped": RegionOutput(Link("source", "stepped")),
                "received": RegionOutput(Link("receiver", "value")),
                "fixed": RegionOutput(Link("fixed", "value")),
                "ordinary": RegionOutput(Link("source", "ordinary")),
                **({"state": RegionOutput(port("state"), "state")} if sequential else {}),
            },
        )
        region = inner
        if nested:
            region = RegionNode(
                kind="repeat",
                body=Graph(nodes={"inner": inner}),
                ports={"times": INT},
                inputs={"times": 2},
                count_port="times",
                outputs={
                    name: RegionOutput(Link("inner", name), "flatten")
                    for name in ("seeds", "stepped", "received", "fixed", "ordinary")
                },
            )
        graph = graph_from_wire(graph_to_wire(Graph(nodes={"r": region})))
        expected = [7, 7569, 17525, 19150, 64960, 15374] if nested else [7, 37824, 26238, 20600]
        events: list[EngineEvent] = []
        engine = make_engine(events, extra_nodes=(SeedValue,))
        for _ in range(2):
            events.clear()
            result = await engine.run(graph, ["r"])
            outputs = result.outputs["r"]
            assert outputs["seeds"].resolve() == expected
            assert outputs["stepped"].resolve() == (
                [9, 41, 41, 53, 9, 53] if nested else [9, 17, 9, 5]
            )
            assert outputs["received"].resolve() == expected
            assert outputs["fixed"].resolve() == [7] * len(expected)
            assert outputs["ordinary"].resolve() == [7] * len(expected)
            records = [
                cast("Mapping[str, object]", event.detail["data"])
                for event in events
                if event.kind == "node_event" and event.detail.get("name") == "round_seed"
            ]
            paths = (
                [(i, j) for i in range(2) for j in range(3)] if nested else [(i,) for i in range(4)]
            )
            assert sorted(
                (tuple(cast("list[int]", record["roundNumbers"])), record["value"])
                for record in records
                if record["inputId"] == "value"
            ) == list(zip(paths, expected, strict=True))

    run_scenario(scenario())


@pytest.mark.parametrize(
    "source_state", ["running", "skipped", "omitted", "wired", "absent", "grouped"]
)
def test_seed_field_taps_share_round_values_without_source_execution(source_state: str) -> None:
    class SeedSource(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            seed = Input("seed", INT, seed=True, widget=NumberWidget(min=0, max=65535))
            if source_state == "grouped":
                return NodeSchema(
                    node_type="test.seed_source",
                    body=(
                        Choice(
                            "mode",
                            (
                                Option(
                                    "small",
                                    (
                                        Input(
                                            "seed",
                                            INT,
                                            seed=True,
                                            widget=NumberWidget(min=0, max=15),
                                        ),
                                    ),
                                ),
                                Option(
                                    "large", (Group("seeds", value=seed, keys=Named(("first",))),)
                                ),
                            ),
                        ),
                        Output("value", INT),
                    ),
                )
            return NodeSchema(
                node_type="test.seed_source",
                body=(
                    seed,
                    Input("required", INT),
                    Output("value", INT),
                ),
            )

        @classmethod
        def execute(cls, *, seed: int, required: int) -> Mapping[str, object]:
            return cls.outputs(value=seed)

    class SeedReceiver(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.seed_receiver",
                body=(
                    Input("seed", INT, seed=True, widget=NumberWidget(min=0, max=15)),
                    Output("value", INT),
                ),
            )

        @classmethod
        def execute(cls, *, seed: int) -> Mapping[str, object]:
            return cls.outputs(value=seed)

    async def scenario() -> None:
        events: list[EngineEvent] = []
        engine = make_engine(events, extra_nodes=(SeedSource, SeedReceiver))
        binding = Link(SEEDS_NODE_ID, "source-seed")
        incoming: object = binding
        if source_state == "wired":
            incoming = port("index")
        elif source_state == "absent":
            incoming = AbsentInput("upstream gave nothing")
        nodes = {
            "receiver": GraphNode("test.seed_receiver", {"seed": incoming}),
            "plain": GraphNode("test.add_pair", {"a": incoming, "b": 0}),
        }
        omitted = source_state in ("omitted", "grouped")
        if not omitted:
            nodes["source"] = GraphNode(
                "test.seed_source",
                {
                    "seed": incoming,
                    "required": AbsentInput("source skipped") if source_state == "skipped" else 1,
                },
            )
        body = Graph(
            nodes,
            seed_fields={
                "source-seed": SeedField(
                    "source",
                    "test.seed_source",
                    "mode.seeds.first" if source_state == "grouped" else "seed",
                    7,
                    GraphNode(
                        "test.seed_source",
                        {"mode.seeds.first": None},
                        slot_variants={"mode": "large"},
                    )
                    if source_state == "grouped"
                    else None,
                ),
            }
            if source_state not in ("wired", "absent")
            else {},
        )
        outputs = {
            "seed": RegionOutput(Link("receiver", "value")),
            "plain": RegionOutput(Link("plain", "out")),
        }
        if not omitted:
            outputs["source"] = RegionOutput(Link("source", "value"))
        else:
            outputs["source"] = RegionOutput(binding)
        graph = graph_from_wire(
            graph_to_wire(
                Graph(
                    {
                        "loop": RegionNode(
                            kind="repeat",
                            body=body,
                            ports={"times": INT},
                            inputs={"times": 3},
                            count_port="times",
                            outputs=outputs,
                        )
                    }
                )
            )
        )
        result = await engine.run(graph, ["loop"], cache_enabled=False)
        expected = [0, 1, 2] if source_state == "wired" else [7, 37824, 26238]
        for name in ("seed", "plain"):
            if source_state == "absent":
                children = list_children(result.outputs["loop"][name])
                assert children is not None and len(children) == 3
                assert all(is_absent(child) for child in children)
                assert all(
                    f"loop[{i}]/{node}" in result.skipped
                    for i in range(3)
                    for node in ("source", "receiver", "plain")
                )
            else:
                assert result.outputs["loop"][name].resolve() == expected
        records = [
            event
            for event in events
            if event.kind == "node_event" and event.detail.get("name") == "round_seed"
        ]
        assert len(records) == (0 if source_state in ("wired", "absent") else 3)
        assert {event.node_id for event in records} == (
            set()
            if source_state in ("wired", "absent")
            else {f"loop[{i}]/source" for i in range(3)}
        )
        if source_state == "skipped":
            assert all(f"loop[{i}]/source" in result.skipped for i in range(3))
        if omitted:
            assert result.outputs["loop"]["source"].resolve() == expected

    run_scenario(scenario())
