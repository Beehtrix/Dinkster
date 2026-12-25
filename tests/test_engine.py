import asyncio
import io
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from dinkster_caches import MemoryLRUCache
from dinkster_engine import (
    Engine,
    EngineEvent,
    ExecutionError,
    ExecutionRuntime,
    ExecutionSelection,
    GraphValidationError,
)
from dinkster_graph import (
    Graph,
    GraphNode,
    Link,
    TypedLiteral,
    graph_from_wire,
    graph_to_wire,
    migrate_node_replacements,
)
from dinkster_protocol import (
    CachedResult,
    SavedArtifact,
)
from dinkster_schema import (
    Group,
    Input,
    MappingSource,
    MultiComboWidget,
    Named,
    Node,
    NodeSchema,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    SelectorSpec,
    TypeExpr,
    ValueTransform,
    build_node_types,
    build_schemas,
    configure_logging,
)
from dinkster_schema.nest import Item, Members
from dinkster_values import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    TypeRegistry,
    Value,
    register_core_types,
)
from dinkster_workers.saved_artifacts import SavedArtifactAuthority
from scaffold_nodes import SCAFFOLD_NODES, register_scaffold_types

from tests.async_scenarios import run_scenario


class ListLength(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.list_length",
            body=(
                Input("list", TypeExpr.list_of(TypeExpr.variable("T"))),
                Output("length", TypeExpr.concrete(CORE_INT)),
            ),
        )

    @classmethod
    def execute(cls, *, list: Sequence[object]) -> Mapping[str, object]:
        return cls.outputs(length=len(list))


class IntegerPair(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        return NodeSchema(
            node_type="test.integer_pair",
            body=(
                Input("left", integer),
                Input("right", integer),
                Output("list", TypeExpr.list_of(integer)),
            ),
        )

    @classmethod
    def execute(cls, *, left: int, right: int) -> Mapping[str, object]:
        return cls.outputs(list=[left, right])


def make_engine(
    events: list[EngineEvent] | None = None,
    *,
    explain_misses: bool = False,
    cache: MemoryLRUCache | None = None,
) -> Engine:
    registry = TypeRegistry()
    register_core_types(registry)
    register_scaffold_types(registry)
    worker = InProcessWorkerFactory(registry)

    async def validate_saved(
        node_id: str, claims: Sequence[Mapping[str, object]], started_at_ns: int
    ) -> tuple[SavedArtifact, ...]:
        return SavedArtifactAuthority(os.environ["DINKSTER_MOUNTS_SNAPSHOT"]).capture_mounted(
            claims, node_id, started_at_ns
        )

    runtime = ExecutionRuntime(worker=worker, validate_saved_artifacts=validate_saved)
    return Engine(
        schemas=build_schemas([*SCAFFOLD_NODES, ListLength, IntegerPair]),
        registry=registry,
        worker=worker,
        pin_execution=lambda: runtime,
        cache=cache if cache is not None else MemoryLRUCache(),
        on_event=events.append if events is not None else None,
        explain_misses=explain_misses,
    )


def InProcessWorkerFactory(registry: TypeRegistry):
    from dinkster_workers import InProcessWorker

    return InProcessWorker(build_node_types([*SCAFFOLD_NODES, ListLength, IntegerPair]), registry)


def test_numeric_taps_convert_in_order_without_a_worker() -> None:
    async def scenario() -> None:
        engine = make_engine()
        for raw, expected in (
            (23.976, 23),
            (-23.976, -23),
            (-0.99, 0),
            (24.0, 24),
            (float(2**53 - 1), 2**53 - 1),
        ):
            graph = Graph(
                {
                    "whole": GraphNode("$toInt", {"value": TypedLiteral(CORE_FLOAT, raw)}),
                    "rate": GraphNode("$toFloat", {"value": Link("whole", "result")}),
                }
            )
            result = await engine.run(graph_from_wire(graph_to_wire(graph)), ["whole", "rate"])
            whole = result.outputs["whole"]["result"]
            rate = result.outputs["rate"]["result"]
            assert (whole.type_id, whole.resolve()) == (CORE_INT, expected)
            assert (rate.type_id, rate.resolve()) == (CORE_FLOAT, expected)
            assert type(rate.resolve()) is float
        for raw, reason in ((24.1, "input limits"), (float(2**53), "safe integer range")):
            bounded = Graph(
                {
                    "whole": GraphNode(
                        "$toInt", {"value": TypedLiteral(CORE_FLOAT, raw), "limits": {"max": 23}}
                    )
                }
            )
            with pytest.raises(ExecutionError, match=reason):
                await engine.run(graph_from_wire(graph_to_wire(bounded)), ["whole"])
        huge = Graph(
            {
                "a": GraphNode("$toInt", {"value": 2**64 - 1}),
                "b": GraphNode("$toFloat", {"value": Link("a", "result")}),
            }
        )
        assert (await engine.run(huge, ["a"])).outputs["a"]["result"].resolve() == 2**64 - 1
        with pytest.raises(ExecutionError, match="safe integer range"):
            await engine.run(huge, ["b"])
        with pytest.raises(GraphValidationError):
            await engine.run(
                Graph({"a": GraphNode("$toInt", {"value": TypedLiteral(CORE_BOOLEAN, True)})}),
                ["a"],
            )

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"q": [7, False], "a": 2}, '{"q": [7, false], "a": 2}'),
        ([9, {"x": False}], '[9, {"x": false}]'),
    ],
)
def test_replacement_container_literals_execute_on_json_union(value: object, expected: str) -> None:
    class Serialize(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.serialize",
                body=(
                    Input("value", TypeExpr.union("STRING", "json")),
                    Input("indent", TypeExpr.concrete("INT"), default=2),
                    Output("text", TypeExpr.concrete("STRING")),
                ),
                replacements=(
                    ReplacementRule(
                        from_type="test.old_container",
                        cases=(
                            ReplacementCase.build(
                                "test.serialize",
                                inputs={
                                    "value": MappingSource.copy("container"),
                                    "indent": MappingSource.copy("indent"),
                                },
                                outputs={"text": "STRING"},
                            ),
                        ),
                    ),
                ),
            )

        @classmethod
        def execute(cls, *, value: object, indent: int) -> Mapping[str, object]:
            return cls.outputs(text=json.dumps(value, indent=indent or None))

    registry = TypeRegistry()
    register_core_types(registry)
    schemas = build_schemas((Serialize,))
    engine = Engine(
        schemas=schemas,
        registry=registry,
        worker=InProcessWorkerFactoryFor((Serialize,), registry),
        cache=MemoryLRUCache(),
    )
    graph = Graph(
        {
            "old": GraphNode("test.old_container", {"container": value, "indent": 0}),
            "sink": GraphNode("test.serialize", {"value": Link("old", "STRING"), "indent": 0}),
        }
    )

    async def scenario() -> None:
        migrated = migrate_node_replacements(graph, schemas)
        reopened = graph_from_wire(json.loads(json.dumps(graph_to_wire(migrated))))
        result = await engine.run(reopened, ["sink"])
        assert result.outputs["sink"]["text"].resolve() == json.dumps(expected)

    run_scenario(scenario())


def test_saved_enum_migration_changes_only_old_literals() -> None:
    from dinkster_schema.replace import rule_from_wire, rule_to_wire

    toggle = ValueTransform.enum_rename({"off": False, "on": True})
    rule = ReplacementRule(
        "test.toggle",
        migration=ReplacementMigration(("flag",)),
        cases=(
            ReplacementCase.build(
                "test.toggle", inputs={"flag": MappingSource.from_value("flag", toggle)}
            ),
        ),
    )
    schema = NodeSchema(
        "test.toggle",
        body=(Input("flag", TypeExpr.concrete(CORE_BOOLEAN), default=False),),
        replacements=(rule_from_wire(json.loads(json.dumps(rule_to_wire(rule)))),),
    )
    schemas = {schema.node_type: schema}
    graph = Graph(
        {
            key: GraphNode(schema.node_type, {"flag": value})
            for key, value in (
                ("a", "on"),
                ("b", "off"),
                ("c", Link("a", "out")),
                ("d", True),
            )
        }
    )
    migrated = migrate_node_replacements(graph, schemas)
    assert migrated.nodes["a"].inputs["flag"] is True
    assert migrated.nodes["b"].inputs["flag"] is False
    assert migrated.nodes["c"] is graph.nodes["c"]
    assert migrated.nodes["d"] is graph.nodes["d"]
    assert migrate_node_replacements(migrated, schemas) is migrated


def test_saved_retired_node_executes_with_mapped_values_outputs_and_added_defaults() -> None:
    class Percent(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            def case(factor: float, when: ReplacementPredicate | None = None) -> ReplacementCase:
                return ReplacementCase.build(
                    "test.percent",
                    when=when,
                    inputs={
                        "percentage": MappingSource.from_value(
                            "fraction", ValueTransform.scale(factor)
                        )
                    },
                    outputs={"value": "result"},
                )

            return NodeSchema(
                node_type="test.percent",
                body=(
                    Input("gain", TypeExpr.concrete(CORE_FLOAT), default=3.0),
                    Input("percentage", TypeExpr.concrete(CORE_FLOAT)),
                    Output("value", TypeExpr.concrete(CORE_FLOAT)),
                ),
                replacements=(
                    ReplacementRule(
                        from_type="test.fraction",
                        from_signature="fraction-v1",
                        cases=(ReplacementCase.build("test.unavailable"),),
                    ),
                    ReplacementRule(
                        from_type="test.fraction",
                        from_signature="fraction-v1",
                        cases=(
                            case(10, ReplacementPredicate.value_equals("mode", False)),
                            case(100),
                        ),
                    ),
                    ReplacementRule(
                        from_type="test.fraction",
                        from_signature="fraction-v1",
                        cases=(case(1000),),
                    ),
                    ReplacementRule(
                        from_type="test.percent",
                        from_signature="fraction-v1",
                        note="This ordinary served type must not be replaced.",
                        cases=(
                            ReplacementCase.build(
                                "test.percent",
                                inputs={"percentage": MappingSource.constant(99.0)},
                                outputs={"value": "value"},
                            ),
                        ),
                    ),
                ),
            )

        @classmethod
        def execute(cls, *, gain: float, percentage: float) -> Mapping[str, object]:
            return cls.outputs(value=percentage * gain)

    registry = TypeRegistry()
    register_core_types(registry)
    schemas = build_schemas((Percent,))
    engine = Engine(
        schemas=schemas,
        registry=registry,
        worker=InProcessWorkerFactoryFor((Percent,), registry),
        cache=MemoryLRUCache(),
    )
    saved = {
        "nodes": {
            "old": {
                "nodeType": "test.fraction",
                "schemaSignature": "fraction-v1",
                "inputs": {"fraction": 0.37, "mode": 0},
            },
            "sink": {
                "nodeType": "test.percent",
                "inputs": {
                    "percentage": {"$link": {"node": "old", "output": "result"}},
                    "gain": 1.0,
                },
            },
        }
    }
    original = graph_from_wire(json.loads(json.dumps(saved)))

    async def scenario() -> None:
        result = await engine.run(original, ["sink"])
        assert result.outputs["sink"]["value"].resolve() == 111.0
        migrated = migrate_node_replacements(original, schemas)
        reopened = graph_from_wire(json.loads(json.dumps(graph_to_wire(migrated))))
        assert isinstance(reopened.nodes["old"], GraphNode)
        assert reopened.nodes["old"].node_type == "test.percent"
        assert reopened.nodes["old"].inputs == {"percentage": 37.0, "gain": 3.0}
        assert reopened.nodes["sink"].inputs["percentage"] == Link("old", "value")
        assert migrate_node_replacements(reopened, schemas) == reopened
        again = await engine.run(reopened, ["sink"])
        assert again.outputs["sink"]["value"].resolve() == 111.0
        assert graph_to_wire(original) == saved
        served = Graph(
            {
                "current": GraphNode(
                    "test.percent",
                    {"percentage": 7.0, "gain": 2.0},
                    schema_signature="fraction-v1",
                )
            }
        )
        current = await engine.run(served, ["current"])
        assert current.outputs["current"]["value"].resolve() == 14.0
        for signature in ("", "different-interface"):
            mismatched = Graph(
                {"old": GraphNode("test.fraction", {"fraction": 0.37}, schema_signature=signature)}
            )
            with pytest.raises(GraphValidationError):
                await engine.run(mismatched, ["old"])

    asyncio.run(scenario())


def image_graph(ratio: float = 0.5) -> Graph:
    return Graph(
        nodes={
            "g": GraphNode("dev.image.gradient", {"width": 16, "height": 8}),
            "i": GraphNode("dev.image.invert", {"image": Link("g", "image")}),
            "b": GraphNode(
                "dev.image.blend",
                {"a": Link("g", "image"), "b": Link("i", "image"), "ratio": ratio},
            ),
            "s": GraphNode("dev.image.stats", {"image": Link("b", "image")}),
        }
    )


def test_end_to_end_and_cache_behavior() -> None:
    async def scenario() -> None:
        engine = make_engine()

        first = await engine.run(image_graph(), ["s"])
        assert set(first.executed) == {"g", "i", "b", "s"}
        assert first.outputs["s"]["mean"].resolve() == pytest.approx(0.5)
        assert first.outputs["s"]["mean"].type_id == "FLOAT"

        second = await engine.run(image_graph(), ["s"])
        assert second.executed == ()
        assert set(second.cached) == {"g", "i", "b", "s"}

        # Changing one literal re-executes only the dirty suffix.
        third = await engine.run(image_graph(ratio=0.9), ["s"])
        assert set(third.executed) == {"b", "s"}
        assert set(third.cached) == {"g", "i"}

    run_scenario(scenario())


@pytest.mark.parametrize("reuse", ["fresh", "cached", "coalesced"])
def test_output_publication_is_awaited_before_descriptors(reuse: str) -> None:
    async def scenario() -> None:
        events: list[EngineEvent] = []
        engine = make_engine(events)
        graph = image_graph(ratio=0.25)
        if reuse == "cached":
            await engine.run(graph, ["s"])
            events.clear()
        entered = {name: asyncio.Event() for name in ("owner", "waiter")}
        release = {name: asyncio.Event() for name in entered}

        async def publish(run_id: str, node_id: str, outputs: Mapping[str, Value]) -> None:
            if node_id == "g":
                assert outputs["image"].type_id == "dev.image"
                entered[run_id].set()
                await release[run_id].wait()

        execution = replace(engine.pin_execution(), publish_outputs=publish)
        tasks = [asyncio.create_task(engine.run(graph, ["s"], run_id="owner", execution=execution))]
        if reuse == "coalesced":
            tasks.append(
                asyncio.create_task(engine.run(graph, ["s"], run_id="waiter", execution=execution))
            )
        try:
            async with asyncio.timeout(10):
                await entered["owner"].wait()
                assert not any(
                    e.node_id == "g" and e.kind in {"node_finished", "node_cached"} for e in events
                )
                release["owner"].set()
                if reuse == "coalesced":
                    await entered["waiter"].wait()
                    assert not any(
                        e.run_id == "waiter"
                        and e.node_id == "g"
                        and e.kind in {"node_finished", "node_cached"}
                        for e in events
                    )
                    release["waiter"].set()
                results = await asyncio.gather(*tasks)
            assert all(
                result.outputs["s"]["mean"].resolve() == pytest.approx(0.5) for result in results
            )
            if reuse == "cached":
                assert results[0].executed == ()
            if reuse == "coalesced":
                assert results[1].cached
                assert any(
                    e.run_id == "waiter" and e.node_id == "g" and e.detail.get("coalesced") is True
                    for e in events
                )
        finally:
            for barrier in release.values():
                barrier.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("reuse", ["fresh", "cached"])
@pytest.mark.parametrize("outcome", ["refused", "cancelled", "child_cancelled"])
def test_unpublished_outputs_never_escape_failed_or_cancelled_runs(
    reuse: str, outcome: str
) -> None:
    async def scenario() -> None:
        events: list[EngineEvent] = []
        engine = make_engine(events)
        graph = image_graph(ratio=0.25)
        if reuse == "cached":
            await engine.run(graph, ["s"])
            events.clear()
        entered, release = asyncio.Event(), asyncio.Event()

        async def publish(run_id: str, node_id: str, outputs: Mapping[str, Value]) -> None:
            if node_id == "g":
                entered.set()
                await release.wait()
                if outcome == "child_cancelled":
                    raise asyncio.CancelledError
                raise RuntimeError("publication refused")

        execution = replace(engine.pin_execution(), publish_outputs=publish)
        task = asyncio.create_task(engine.run(graph, ["s"], execution=execution))
        try:
            async with asyncio.timeout(10):
                await entered.wait()
                assert not any(e.kind in {"node_finished", "node_cached"} for e in events)
                if outcome != "refused":
                    if outcome == "cancelled":
                        task.cancel()
                    else:
                        release.set()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                else:
                    release.set()
                    with pytest.RaisesGroup(
                        pytest.RaisesExc(RuntimeError, match="publication refused")
                    ):
                        await task
            assert not any(e.kind in {"node_finished", "node_cached"} for e in events)
            recovered = await engine.run(graph, ["s"])
            assert recovered.outputs["s"]["mean"].resolve() == pytest.approx(0.5)
            assert set(recovered.executed) | set(recovered.cached) == {"g", "i", "b", "s"}
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_no_cache_reexecutes_without_replacing_warm_cache_entries() -> None:
    async def scenario() -> None:
        engine = make_engine()
        graph = image_graph(ratio=0.25)

        warmup = await engine.run(graph, ["s"])
        first = await engine.run(graph, ["s"], cache_enabled=False)
        second = await engine.run(graph, ["s"], cache_enabled=False)
        warm = await engine.run(graph, ["s"])

        expected_nodes = {"g", "i", "b", "s"}
        assert set(warmup.executed) == expected_nodes
        assert set(first.executed) == expected_nodes
        assert set(second.executed) == expected_nodes
        assert first.cached == second.cached == ()
        assert warm.executed == ()
        assert set(warm.cached) == expected_nodes
        assert [
            result.outputs["s"]["mean"].resolve() for result in (warmup, first, second, warm)
        ] == pytest.approx([0.5] * 4)

    run_scenario(scenario())


def test_no_cache_disables_in_run_single_flight_coalescing() -> None:
    async def scenario() -> None:
        engine = make_engine()
        graph = Graph(
            nodes={
                "left": GraphNode("dev.image.gradient", {"width": 8, "height": 4}),
                "right": GraphNode("dev.image.gradient", {"width": 8, "height": 4}),
            }
        )

        result = await engine.run(graph, ["left", "right"], cache_enabled=False)

        assert set(result.executed) == {"left", "right"}
        assert result.cached == ()

    run_scenario(scenario())


def test_computed_lazy_selector_runs_only_the_selected_branch_cold_and_warm() -> None:
    executed_sources: list[str] = []

    class StringSource(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-string-source",
                body=(
                    Input("value", TypeExpr.concrete(CORE_STRING)),
                    Output("value", TypeExpr.concrete(CORE_STRING)),
                ),
            )

        @classmethod
        def execute(cls, value: str) -> Mapping[str, object]:
            executed_sources.append(value)
            return cls.outputs(value=value)

    class BoolSource(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-bool-source",
                body=(
                    Input("value", TypeExpr.concrete(CORE_BOOLEAN)),
                    Output("value", TypeExpr.concrete(CORE_BOOLEAN)),
                ),
            )

        @classmethod
        def execute(cls, value: bool) -> Mapping[str, object]:
            return cls.outputs(value=value)

    class LazySwitch(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-switch",
                body=(
                    Input("switch", TypeExpr.union(CORE_INT, CORE_BOOLEAN), required=False),
                    Group(
                        "branch",
                        value=Input(
                            "branch", TypeExpr.concrete(CORE_STRING), required=False, lazy=True
                        ),
                        keys=Named(("off", "on")),
                        min_members=1,
                    ),
                    Output("value", TypeExpr.concrete(CORE_STRING)),
                ),
                selector=SelectorSpec("switch", "branch"),
            )

        @classmethod
        def execute(cls, *, switch: object, branch: Members[Item]) -> Mapping[str, object]:
            raise AssertionError("the engine resolves a selector without invoking it")

    node_types = (StringSource, BoolSource, LazySwitch)
    registry = TypeRegistry()
    register_core_types(registry)
    events: list[EngineEvent] = []
    from dinkster_workers import DispatchWorker, InProcessWorker

    owner = InProcessWorker(build_node_types(node_types), registry)
    owner_domain = object()
    worker = DispatchWorker(
        {"owner": owner},
        resolve_owner=lambda _token: None,
        arm_domains={"owner": owner_domain},
        default_arms={"owner": "owner"},
    )

    async def plan_owner(
        _node_id: str,
        _node_type: str,
        _schema: NodeSchema,
        _inputs: Mapping[str, object],
        _run_id: str,
        _attention_config: object,
    ) -> ExecutionSelection:
        return ExecutionSelection(target="owner", cache_tag="owner@1")

    engine = Engine(
        schemas=build_schemas(node_types),
        registry=registry,
        worker=worker,
        cache=MemoryLRUCache(),
        on_event=events.append,
        plan_execution=plan_owner,
    )
    graph = Graph(
        {
            "selector": GraphNode("test.lazy-bool-source", {"value": True}),
            "off": GraphNode("test.lazy-string-source", {"value": "OFF"}),
            "on": GraphNode("test.lazy-string-source", {"value": "ON"}),
            "switch": GraphNode(
                "test.lazy-switch",
                {
                    "switch": Link("selector", "value"),
                    "branch.off": Link("off", "value"),
                    "branch.on": Link("on", "value"),
                },
            ),
        }
    )

    async def scenario() -> None:
        cold = await engine.run(graph, ["switch"])
        warm = await engine.run(graph, ["switch"])
        assert cold.outputs["switch"]["value"].resolve() == "ON"
        assert warm.outputs["switch"]["value"].resolve() == "ON"
        assert executed_sources == ["ON"]
        assert "off" not in cold.executed and "off" not in warm.executed
        assert "on" in cold.executed and "on" in warm.cached
        assert "switch" in cold.executed and "switch" in warm.cached
        demands = [
            event.detail
            for event in events
            if event.kind == "node_event" and event.detail.get("name") == "lazy_demand"
        ]
        assert len(demands) == 4
        first = cast("Mapping[str, object]", demands[0]["data"])
        warm_first = cast("Mapping[str, object]", demands[2]["data"])
        assert first["producerNodes"] == ["on"]
        assert warm_first["producerNodes"] == ["on"]

    run_scenario(scenario())


def test_demanded_producer_can_run_its_own_lazy_fixpoint() -> None:
    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.nested-lazy-source",
                body=(Output("value", TypeExpr.concrete(CORE_STRING)),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(value="nested")

    class LazyPass(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.nested-lazy-pass",
                body=(
                    Input("value", TypeExpr.concrete(CORE_STRING), lazy=True),
                    Output("value", TypeExpr.concrete(CORE_STRING)),
                ),
            )

        @classmethod
        def check_lazy_status(cls, value: str | None) -> tuple[str, ...]:
            return ("value",) if value is None else ()

        @classmethod
        def execute(cls, value: str | None) -> Mapping[str, object]:
            return cls.outputs(value=value)

    nodes = (Source, LazyPass)
    registry = TypeRegistry()
    register_core_types(registry)
    events: list[EngineEvent] = []
    from dinkster_workers import InProcessWorker

    engine = Engine(
        schemas=build_schemas(nodes),
        registry=registry,
        worker=InProcessWorker(build_node_types(nodes), registry),
        cache=MemoryLRUCache(),
        on_event=events.append,
    )
    graph = Graph(
        {
            "source": GraphNode("test.nested-lazy-source"),
            "inner": GraphNode("test.nested-lazy-pass", {"value": Link("source", "value")}),
            "outer": GraphNode("test.nested-lazy-pass", {"value": Link("inner", "value")}),
        }
    )

    result = run_scenario(engine.run(graph, ["outer"]))
    assert result.outputs["outer"]["value"].resolve() == "nested"
    assert set(result.executed) == {"source", "inner"}
    assert result.cached == ("outer",)
    demand_nodes = [
        event.node_id
        for event in events
        if event.kind == "node_event" and event.detail.get("name") == "lazy_demand"
    ]
    assert demand_nodes == ["outer", "inner", "inner", "outer"]


def test_lazy_cache_identity_tracks_final_demand_and_ignores_undemanded_values() -> None:
    source_runs: list[str] = []

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-identity-source",
                body=(
                    Input("value", TypeExpr.concrete(CORE_STRING)),
                    Output("value", TypeExpr.concrete(CORE_STRING)),
                ),
            )

        @classmethod
        def execute(cls, value: str) -> Mapping[str, object]:
            source_runs.append(value)
            return cls.outputs(value=value)

    class Pick(Node):
        hooks = 0
        bodies = 0

        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-demand-aware-identity",
                body=(
                    Input("selector", TypeExpr.concrete(CORE_BOOLEAN)),
                    Input("first", TypeExpr.concrete(CORE_STRING), lazy=True),
                    Input("second", TypeExpr.concrete(CORE_STRING), lazy=True),
                    Output("value", TypeExpr.concrete(CORE_STRING)),
                ),
            )

        @classmethod
        def check_lazy_status(
            cls, selector: bool, first: str | None, second: str | None
        ) -> tuple[str, ...]:
            cls.hooks += 1
            return (
                ("first",)
                if selector and first is None
                else (("second",) if not selector and second is None else ())
            )

        @classmethod
        def execute(
            cls, selector: bool, first: str | None, second: str | None
        ) -> Mapping[str, object]:
            cls.bodies += 1
            return cls.outputs(value=first if selector else second)

    registry = TypeRegistry()
    register_core_types(registry)
    nodes = (Source, Pick)
    events: list[EngineEvent] = []
    from dinkster_workers import InProcessWorker

    engine = Engine(
        schemas=build_schemas(nodes),
        registry=registry,
        worker=InProcessWorker(build_node_types(nodes), registry),
        cache=MemoryLRUCache(),
        on_event=events.append,
        explain_misses=True,
    )

    def graph(selector: bool, first: str, second: str) -> Graph:
        return Graph(
            {
                "first": GraphNode(Source.schema().node_type, {"value": first}),
                "second": GraphNode(Source.schema().node_type, {"value": second}),
                "pick": GraphNode(
                    Pick.schema().node_type,
                    {
                        "selector": selector,
                        "first": Link("first", "value"),
                        "second": Link("second", "value"),
                    },
                ),
            }
        )

    async def scenario() -> None:
        cold = await engine.run(graph(True, "A", "B"), ["pick"])
        assert cold.outputs["pick"]["value"].resolve() == "A"

        undemanded_changed = await engine.run(graph(True, "A", "B2"), ["pick"])
        assert undemanded_changed.cached == ("first", "pick")
        assert "B2" not in source_runs

        demanded_changed = await engine.run(graph(True, "A2", "B2"), ["pick"])
        assert demanded_changed.outputs["pick"]["value"].resolve() == "A2"
        assert "pick" in demanded_changed.executed

        events.clear()
        demand_set_changed = await engine.run(graph(False, "A2", "B2"), ["pick"])
        assert demand_set_changed.outputs["pick"]["value"].resolve() == "B2"
        assert "pick" in demand_set_changed.executed
        miss = _misses(events)["pick"]
        assert miss["reason"] == "lazy-state-changed"
        assert miss["lazy_state"] == {"connected_undemanded_inputs": ["first"]}
        assert miss["previous_lazy_state"] == {"connected_undemanded_inputs": ["second"]}

        undemanded_changed_again = await engine.run(graph(False, "never-run", "B2"), ["pick"])
        assert "pick" in undemanded_changed_again.cached
        assert "never-run" not in source_runs
        assert Pick.hooks == 10  # demand round plus final ready round per run
        assert Pick.bodies == 3

    run_scenario(scenario())


def test_connected_undemanded_identity_differs_from_omission_and_default() -> None:
    class Source(Node):
        runs = 0

        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-shape-source",
                body=(Output("value", TypeExpr.concrete(CORE_STRING)),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            cls.runs += 1
            return cls.outputs(value=f"source-{cls.runs}")

    class Shape(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-shape-identity",
                body=(
                    Input(
                        "omittable",
                        TypeExpr.concrete(CORE_STRING),
                        required=False,
                        lazy=True,
                    ),
                    Input(
                        "defaulted",
                        TypeExpr.concrete(CORE_STRING),
                        required=False,
                        default="schema-default",
                        lazy=True,
                    ),
                    Output("value", TypeExpr.concrete(CORE_STRING)),
                ),
            )

        @classmethod
        def check_lazy_status(cls, **_inputs: object) -> tuple[()]:
            return ()

        @classmethod
        def execute(
            cls,
            omittable: str | None = "omitted",
            defaulted: str | None = "python-default",
        ) -> Mapping[str, object]:
            return cls.outputs(value=f"{omittable}|{defaulted}")

    class MarkerOnly(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-marker-only-identity",
                body=(
                    Input(
                        "value",
                        TypeExpr.concrete(CORE_STRING),
                        required=False,
                        lazy=True,
                    ),
                    Output("value", TypeExpr.concrete(CORE_STRING)),
                ),
            )

        @classmethod
        def check_lazy_status(cls, **_inputs: object) -> tuple[()]:
            return ()

        @classmethod
        def execute(cls, value: str | None = "omitted") -> Mapping[str, object]:
            return cls.outputs(value=str(value))

    registry = TypeRegistry()
    register_core_types(registry)
    nodes = (Source, Shape, MarkerOnly)
    events: list[EngineEvent] = []
    from dinkster_workers import InProcessWorker

    engine = Engine(
        schemas=build_schemas(nodes),
        registry=registry,
        worker=InProcessWorker(build_node_types(nodes), registry),
        cache=MemoryLRUCache(),
        on_event=events.append,
        explain_misses=True,
    )
    connected = Graph(
        {
            "source": GraphNode(Source.schema().node_type),
            "shape": GraphNode(
                Shape.schema().node_type,
                {
                    "omittable": Link("source", "value"),
                    "defaulted": Link("source", "value"),
                },
            ),
        }
    )
    unconnected = Graph({"shape": GraphNode(Shape.schema().node_type)})
    marker_connected = Graph(
        {
            "source": GraphNode(Source.schema().node_type),
            "marker": GraphNode(
                MarkerOnly.schema().node_type,
                {"value": Link("source", "value")},
            ),
        }
    )
    marker_unconnected = Graph({"marker": GraphNode(MarkerOnly.schema().node_type)})

    async def scenario() -> None:
        marker_first = await engine.run(marker_connected, ["marker"])
        assert marker_first.outputs["marker"]["value"].resolve() == "None"
        assert Source.runs == 0

        events.clear()
        marker_second = await engine.run(marker_unconnected, ["marker"])
        assert marker_second.outputs["marker"]["value"].resolve() == "omitted"
        marker_miss = _misses(events)["marker"]
        assert marker_miss["reason"] == "lazy-state-changed"
        assert marker_miss["lazy_state"] == {"connected_undemanded_inputs": []}
        assert marker_miss["previous_lazy_state"] == {"connected_undemanded_inputs": ["value"]}
        marker_replay = await engine.run(marker_unconnected, ["marker"])
        assert marker_replay.cached == ("marker",)

        first = await engine.run(connected, ["shape"])
        assert first.outputs["shape"]["value"].resolve() == "None|None"
        assert Source.runs == 0

        events.clear()
        second = await engine.run(unconnected, ["shape"])
        assert second.outputs["shape"]["value"].resolve() == "omitted|schema-default"
        assert second.executed == ("shape",)
        miss = _misses(events)["shape"]
        assert miss["reason"] == "lazy-state-changed"
        assert miss["lazy_state"] == {"connected_undemanded_inputs": []}
        # A body's rows flatten in id order.
        assert miss["previous_lazy_state"] == {
            "connected_undemanded_inputs": ["defaulted", "omittable"]
        }

        replay = await engine.run(unconnected, ["shape"])
        assert replay.cached == ("shape",)
        connected_replay = await engine.run(connected, ["shape"])
        assert connected_replay.cached == ("shape",)
        assert connected_replay.outputs["shape"]["value"].resolve() == "None|None"
        assert Source.runs == 0

    run_scenario(scenario())


def test_non_idempotent_lazy_consumer_remains_uncached_and_uncoalesced() -> None:
    class Effect(Node):
        hooks = 0
        bodies = 0

        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-effect",
                body=(
                    Input(
                        "trigger",
                        TypeExpr.concrete(CORE_INT),
                        required=False,
                        lazy=True,
                    ),
                    Output("value", TypeExpr.concrete(CORE_INT)),
                ),
                idempotent=False,
            )

        @classmethod
        def check_lazy_status(cls, **_inputs: object) -> tuple[()]:
            cls.hooks += 1
            return ()

        @classmethod
        def execute(cls, **_inputs: object) -> Mapping[str, object]:
            cls.bodies += 1
            return cls.outputs(value=cls.bodies)

    class CountingCache(MemoryLRUCache):
        def __init__(self) -> None:
            super().__init__()
            self.get_calls = 0
            self.put_calls = 0

        async def get(self, key: str) -> CachedResult | None:
            self.get_calls += 1
            return await super().get(key)

        async def put(self, key: str, outputs: Mapping[str, Value]) -> None:
            self.put_calls += 1
            await super().put(key, outputs)

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        from dinkster_workers import InProcessWorker

        cache = CountingCache()
        engine = Engine(
            schemas=build_schemas((Effect,)),
            registry=registry,
            worker=InProcessWorker(build_node_types((Effect,)), registry),
            cache=cache,
        )
        graph = Graph({"effect": GraphNode(Effect.schema().node_type)})
        first, second = await asyncio.gather(
            engine.run(graph, ["effect"]), engine.run(graph, ["effect"])
        )
        values = {
            first.outputs["effect"]["value"].resolve(),
            second.outputs["effect"]["value"].resolve(),
        }
        assert values == {1, 2}
        assert Effect.hooks == 2
        assert Effect.bodies == 2
        assert cache.get_calls == 0
        assert cache.put_calls == 0
        assert not engine._inflight

    run_scenario(scenario())


def test_lazy_dynamic_members_select_only_one_source_and_cache() -> None:
    source_runs: list[str] = []

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-dynamic-source",
                body=(
                    Input("value", TypeExpr.concrete(CORE_STRING)),
                    Output("value", TypeExpr.concrete(CORE_STRING)),
                ),
            )

        @classmethod
        def execute(cls, *, value: str) -> Mapping[str, object]:
            source_runs.append(value)
            return cls.outputs(value=value)

    class LazyDynamic(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.lazy-dynamic-select",
                body=(
                    Input("index", TypeExpr.concrete(CORE_INT)),
                    Group(
                        "parts",
                        value=Input("value", TypeExpr.concrete(CORE_STRING), lazy=True),
                        keys=Named(("a", "b", "c")),
                        min_members=1,
                    ),
                    Output("value", TypeExpr.concrete(CORE_STRING)),
                ),
            )

        @classmethod
        def check_lazy_status(cls, *, index: int, parts: Members[Item]) -> tuple[str, ...]:
            member = parts[index]
            return (f"parts.{member.key}",) if member.value is None else ()

        @classmethod
        def execute(cls, *, index: int, parts: Members[Item]) -> Mapping[str, object]:
            value = parts[index].value
            assert value is not None
            return cls.outputs(value=value)

    async def scenario() -> None:
        from dinkster_workers import InProcessWorker

        nodes = (Source, LazyDynamic)
        registry = TypeRegistry()
        register_core_types(registry)
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )

        def graph(last: str) -> Graph:
            return Graph(
                {
                    "a": GraphNode("test.lazy-dynamic-source", {"value": "A"}),
                    "b": GraphNode("test.lazy-dynamic-source", {"value": "B"}),
                    "c": GraphNode("test.lazy-dynamic-source", {"value": last}),
                    "lazy": GraphNode(
                        "test.lazy-dynamic-select",
                        {
                            "index": 1,
                            "parts.a": Link("a", "value"),
                            "parts.b": Link("b", "value"),
                            "parts.c": Link("c", "value"),
                        },
                    ),
                }
            )

        cold = await engine.run(graph("C"), ["lazy"])
        warm = await engine.run(graph("C"), ["lazy"])
        undemanded_changed = await engine.run(graph("C2"), ["lazy"])
        assert cold.outputs["lazy"]["value"].resolve() == "B"
        assert warm.outputs["lazy"]["value"].resolve() == "B"
        assert undemanded_changed.outputs["lazy"]["value"].resolve() == "B"
        assert set(cold.executed) == {"b", "lazy"}
        assert set(warm.cached) == {"b", "lazy"}
        assert set(undemanded_changed.cached) == {"b", "lazy"}
        assert source_runs == ["B"]

    run_scenario(scenario())


def grant_save_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point DINKSTER_MOUNTS_SNAPSHOT at a one-mount snapshot so save_pgm may
    write - into this folder, nowhere else. Returns the writable root."""
    root = tmp_path / "out"
    root.mkdir()
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps({"mounts": [{"id": "out", "root": str(root), "mode": "readwrite"}]}),
        "utf-8",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    return root


def save_graph() -> Graph:
    return Graph(
        nodes={
            "g": GraphNode("dev.image.gradient", {"width": 4, "height": 4}),
            "save": GraphNode(
                "dev.image.save_pgm",
                {
                    "image": Link("g", "image"),
                    "target": {"mount": "out", "prefix": "result"},
                },
            ),
        }
    )


def test_non_idempotent_never_cached(tmp_path, monkeypatch) -> None:
    root = grant_save_mount(tmp_path, monkeypatch)

    async def scenario() -> None:
        engine = make_engine()
        graph = save_graph()
        first = await engine.run(graph, ["save"])
        second = await engine.run(graph, ["save"])
        assert "save" in first.executed
        assert "save" in second.executed  # re-ran despite identical inputs
        assert "g" in second.cached
        # Both runs landed distinct counter-named files in the mount.
        assert (root / "result_00001.pgm").exists()
        assert (root / "result_00002.pgm").exists()
        assert first.outputs["save"]["path"].resolve() == "mounts/out/result_00001.pgm"

    run_scenario(scenario())


def test_save_targets_without_a_usable_mount_save_to_the_default_output_mount(
    tmp_path, monkeypatch
) -> None:
    named, default = tmp_path / "named", tmp_path / "default"
    named.mkdir()
    default.mkdir()
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "mounts": [
                    {"id": "named", "root": str(named), "mode": "readwrite"},
                    {"id": "default", "root": str(default), "mode": "readwrite"},
                ],
                "outputMount": "default",
            }
        ),
        "utf-8",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    # Host policy: the server and worker services route the dinkster logger
    # tree into each node's execution log.
    dinkster_logger = logging.getLogger("dinkster")
    monkeypatch.setattr(dinkster_logger, "handlers", list(dinkster_logger.handlers))
    monkeypatch.setattr(dinkster_logger, "propagate", dinkster_logger.propagate)
    configure_logging("info", stream=io.StringIO())
    targets = {
        "kept": {"mount": "named", "prefix": "kept/frame"},
        "unnamed": {"prefix": "unnamed/frame"},
        "elsewhere": {"mount": "usb1", "prefix": "elsewhere/frame"},
    }

    async def scenario() -> None:
        events: list[EngineEvent] = []
        engine = make_engine(events)
        graph = Graph(
            nodes={
                "g": GraphNode("dev.image.gradient", {"width": 4, "height": 4}),
                **{
                    node_id: GraphNode(
                        "dev.image.save_pgm", {"image": Link("g", "image"), "target": target}
                    )
                    for node_id, target in targets.items()
                },
            }
        )
        result = await engine.run(graph, list(targets))
        assert {node_id: result.outputs[node_id]["path"].resolve() for node_id in targets} == {
            "kept": "mounts/named/kept/frame_00001.pgm",
            "unnamed": "mounts/default/unnamed/frame_00001.pgm",
            "elsewhere": "mounts/default/elsewhere/frame_00001.pgm",
        }
        assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.pgm")) == [
            "default/elsewhere/frame_00001.pgm",
            "default/unnamed/frame_00001.pgm",
            "named/kept/frame_00001.pgm",
        ]
        warnings = [
            (event.node_id, cast("Mapping[str, object]", event.detail["data"])["message"])
            for event in events
            if event.kind == "node_event"
            and event.detail["name"] == "log"
            and cast("Mapping[str, object]", event.detail["data"])["level"] == "warning"
        ]
        assert warnings == [
            (
                "elsewhere",
                "mount 'usb1' is not on this machine; "
                "saving to the default output mount 'default' instead",
            )
        ]

    run_scenario(scenario())


def test_default_inputs_applied() -> None:
    async def scenario() -> None:
        engine = make_engine()
        graph = Graph(nodes={"m": GraphNode("dev.execution.add", {"value": 3})})
        result = await engine.run(graph, ["m"])
        assert result.outputs["m"]["value"].resolve() == 4

    run_scenario(scenario())


def test_output_summary_inlines_complete_bounded_lists() -> None:
    from dinkster_engine.engine import output_summary

    registry = TypeRegistry()
    register_core_types(registry)
    for type_id, items in (
        ("list<INT>", [4, 19, 8]),
        ("list<FLOAT>", [4.5, 19.25, 8.0]),
        ("list<STRING>", ["four", "nineteen", "eight"]),
        ("list<INT>", []),
        ("list<list<INT>>", [[4, 19, 8], [8, 4]]),
        ("list<list<STRING>>", [[], ["second"]]),
        ("list<INT>", list(range(255))),
    ):
        value = registry.wrap(type_id, items)
        assert output_summary({"value": value}, registry) == {
            "value": {"typeId": type_id, "length": len(items), "value": items}
        }
        assert output_summary({"value": value}) == {
            "value": {"typeId": type_id, "length": len(items)}
        }
    for type_id, items in (
        ("list<INT>", list(range(256))),
        ("list<STRING>", ["x" * 1024] * 17),
        ("list<STRING>", ["x" * 10000]),
        ("list<DICT>", [{"hidden": 4}]),
    ):
        assert output_summary({"value": registry.wrap(type_id, items)}, registry) == {
            "value": {"typeId": type_id, "length": len(items)}
        }


@pytest.mark.parametrize(
    ("node_id", "input_id", "value"), [("b", "ratio", "normal"), ("g", "width", True)]
)
def test_invalid_scalar_literal_is_rejected_before_execution(
    node_id: str, input_id: str, value: object
) -> None:
    async def scenario() -> None:
        graph = image_graph()
        node = graph.nodes[node_id]
        assert isinstance(node, GraphNode)
        graph = Graph(
            nodes={**graph.nodes, node_id: replace(node, inputs={**node.inputs, input_id: value})}
        )
        with pytest.raises(GraphValidationError) as error:
            await make_engine().run(graph, ["s"])
        assert any(
            diagnostic.severity == "error"
            and diagnostic.code == "literal-type"
            and diagnostic.node_id == node_id
            and diagnostic.input_id == input_id
            for diagnostic in error.value.diagnostics
        )

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (
            None,
            "save target inputs must be a SaveTarget or a mapping with 'mount' and 'prefix'"
            " - got NoneType",
        ),
        (
            {"mount": "Bad Id", "prefix": "x"},
            "save target wire form requires 'mount' and 'prefix' strings",
        ),
    ],
)
def test_unusable_typed_literal_names_node_and_input(value: object, message: str) -> None:
    class SaveTarget:
        def __init__(self, mount: str, prefix: str) -> None:
            self.mount = mount
            self.prefix = prefix

    def coerce(obj: object) -> SaveTarget:
        if isinstance(obj, SaveTarget):
            return obj
        if isinstance(obj, Mapping):
            if obj.get("mount") == "Bad Id":
                raise ValueError("save target wire form requires 'mount' and 'prefix' strings")
            return SaveTarget(str(obj.get("mount")), str(obj.get("prefix")))
        raise ValueError(
            "save target inputs must be a SaveTarget or a mapping with 'mount' and 'prefix' - got "
            + type(obj).__name__
        )

    class SaveNode(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.save_target",
                inputs=(InputSpec("target", TypeExpr.concrete("SAVE_TARGET"), required=False),),
                outputs=(OutputSpec("value", TypeExpr.concrete(CORE_STRING)),),
            )

        @classmethod
        def execute(cls, **_: object) -> Mapping[str, object]:
            return cls.outputs(value="ok")

    async def scenario() -> None:
        from dinkster_workers import InProcessWorker

        registry = TypeRegistry()
        register_core_types(registry)
        registry.register("SAVE_TARGET", coerce=coerce, encode=lambda _: b"", decode=lambda _: None)
        worker = InProcessWorker(build_node_types([SaveNode]), registry)
        engine = Engine(
            schemas=build_schemas([SaveNode]),
            registry=registry,
            worker=worker,
            cache=MemoryLRUCache(),
        )
        graph = Graph(nodes={"save": GraphNode("test.save_target", {"target": value})})
        with pytest.raises(ExecutionError) as error:
            await engine.run(graph, ["save"])
        assert error.value.error.node_id == "save"
        assert error.value.error.message == f"input 'target': {message}"

    run_scenario(scenario())


def test_typed_literal_executes_into_nonconcrete_inputs() -> None:
    """The joint-contract case end to end: typed literals wrap with their
    stamp, so variable-, wildcard- and list<T>-typed inputs execute from
    inline values (and the stamp feeds variable solving downstream)."""
    from dinkster_graph import TypedLiteral

    async def scenario() -> None:
        engine = make_engine()
        graph = Graph(
            nodes={
                # variable T: the stamp binds T=INT at the worker.
                "m": GraphNode("dev.gallery.match", {"var_in": TypedLiteral("INT", 7)}),
                # list<T>: a recursively concrete list stamp wraps children.
                "l": GraphNode(
                    "test.list_length",
                    {"list": TypedLiteral("list<FLOAT>", [1.0, 2.0, 3.0])},
                ),
                # wildcard: the PreviewAny-shaped case that drove the form.
                "g": GraphNode("dev.image.gradient", {"width": 4, "height": 4}),
                "s": GraphNode(
                    "dev.gallery.sockets",
                    {
                        "req_image": Link("g", "image"),
                        "union2": Link("g", "image"),
                        "union3": Link("g", "image"),
                        "union4": Link("g", "image"),
                        "any_in": TypedLiteral("INT", 7),
                    },
                ),
            }
        )
        result = await engine.run(graph, ["m", "l", "s"])
        assert result.outputs["m"]["var_out"].resolve() == 7
        assert result.outputs["m"]["var_out"].type_id == "INT"
        assert result.outputs["l"]["length"].resolve() == 3
        assert result.outputs["s"]["image"].type_id == "dev.image"

    run_scenario(scenario())


def test_runtime_combo_admission_catches_variable_passthrough() -> None:
    """A generic output has no static runtime id, so validation cannot see
    the hidden string stamp. Engine admission rejects it before COMBO
    node code runs; a plain literal on the concrete combo input stays legal."""

    class StringSource(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.runtime_string",
                body=(Output("value", TypeExpr.concrete(CORE_STRING)),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(value="string-payload")

    class GenericPassthrough(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            generic = TypeExpr.variable("T")
            return NodeSchema(
                node_type="test.runtime_generic",
                body=(Input("value", generic), Output("value", generic)),
            )

        @classmethod
        def execute(cls, *, value: object) -> Mapping[str, object]:
            return cls.outputs(value=value)

    class ComboTap(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            combo = TypeExpr.concrete(CORE_COMBO)
            return NodeSchema(
                node_type="test.runtime_combo",
                body=(Input("value", combo), Output("value", combo)),
            )

        @classmethod
        def execute(cls, *, value: str) -> Mapping[str, object]:
            return cls.outputs(value=value)

    nodes = (StringSource, GenericPassthrough, ComboTap)
    registry = TypeRegistry()
    register_core_types(registry)
    engine = Engine(
        schemas=build_schemas(nodes),
        registry=registry,
        worker=InProcessWorkerFactoryFor(nodes, registry),
        cache=MemoryLRUCache(),
    )

    async def scenario() -> None:
        literal = await engine.run(
            Graph(nodes={"combo": GraphNode("test.runtime_combo", {"value": "a"})}),
            ["combo"],
        )
        assert literal.outputs["combo"]["value"].type_id == CORE_COMBO
        assert literal.outputs["combo"]["value"].resolve() == "a"

        hidden = Graph(
            nodes={
                "source": GraphNode("test.runtime_string", {}),
                "generic": GraphNode(
                    "test.runtime_generic",
                    {"value": Link("source", "value")},
                ),
                "combo": GraphNode(
                    "test.runtime_combo",
                    {"value": Link("generic", "value")},
                ),
            }
        )
        with pytest.raises(ExecutionError, match="explicit converter"):
            await engine.run(hidden, ["combo"])

    run_scenario(scenario())


def test_combo_list_input_forms_converge_on_one_envelope_and_cache_identity() -> None:
    from dinkster_graph import TypedLiteral

    values = ["b", "outside-current-options", "b"]
    combo_list = TypeExpr.list_of(TypeExpr.concrete(CORE_COMBO))

    class ComboListSource(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.combo_list_source",
                body=(Output("values", combo_list),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(values=list(values))

    class ComboListEcho(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.combo_list_echo",
                body=(
                    Input(
                        "values",
                        combo_list,
                        required=False,
                        default=list(values),
                        widget=MultiComboWidget(options=("b", "a", "b")),
                    ),
                    Output("values", combo_list),
                ),
            )

        @classmethod
        def execute(cls, *, values: list[str]) -> Mapping[str, object]:
            return cls.outputs(values=values)

    nodes = (ComboListSource, ComboListEcho)
    registry = TypeRegistry()
    register_core_types(registry)
    engine = Engine(
        schemas=build_schemas(nodes),
        registry=registry,
        worker=InProcessWorkerFactoryFor(nodes, registry),
        cache=MemoryLRUCache(),
    )

    graphs = (
        Graph(nodes={"echo": GraphNode("test.combo_list_echo", {})}),
        Graph(nodes={"echo": GraphNode("test.combo_list_echo", {"values": values})}),
        Graph(
            nodes={
                "echo": GraphNode(
                    "test.combo_list_echo",
                    {"values": TypedLiteral("list<COMBO>", values)},
                )
            }
        ),
        Graph(
            nodes={
                "source": GraphNode("test.combo_list_source", {}),
                "echo": GraphNode("test.combo_list_echo", {"values": Link("source", "values")}),
            }
        ),
    )

    async def scenario() -> None:
        envelopes = [
            (await engine.run(graph, ["echo"])).outputs["echo"]["values"] for graph in graphs
        ]
        assert [value.resolve() for value in envelopes] == [values] * len(graphs)
        assert {value.type_id for value in envelopes} == {"list<COMBO>"}
        assert len({value.fingerprint for value in envelopes}) == 1

        replay = await engine.run(graphs[1], ["echo"])
        assert replay.cached == ("echo",)
        assert replay.outputs["echo"]["values"].fingerprint == envelopes[0].fingerprint

    run_scenario(scenario())


def test_a_color_field_receives_the_form_it_declares_and_spellings_share_one_cache_entry() -> None:
    from dinkster_schema import ColorWidget

    string = TypeExpr.concrete(CORE_STRING)

    class ColorSource(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema("test.color_source", body=(Output("color", string),))

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            return cls.outputs(color="#3366CC80")

    class ColorEcho(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.color_echo",
                body=(
                    Input("opaque", string, default="#F00", widget=ColorWidget()),
                    Input("clear", string, default="red", widget=ColorWidget(alpha=True)),
                    Output("both", string),
                ),
            )

        @classmethod
        def execute(cls, *, opaque: str, clear: str) -> Mapping[str, object]:
            return cls.outputs(both=f"{opaque} {clear}")

    nodes = (ColorSource, ColorEcho)
    registry = TypeRegistry()
    register_core_types(registry)
    engine = Engine(
        schemas=build_schemas(nodes),
        registry=registry,
        worker=InProcessWorkerFactoryFor(nodes, registry),
        cache=MemoryLRUCache(),
    )

    def echo(inputs: Mapping[str, object]) -> Graph:
        return Graph(
            nodes={
                "source": GraphNode("test.color_source", {}),
                "echo": GraphNode("test.color_echo", dict(inputs)),
            }
        )

    async def received(inputs: Mapping[str, object]) -> object:
        return (await engine.run(echo(inputs), ["echo"])).outputs["echo"]["both"].resolve()

    async def scenario() -> None:
        # Defaults, stored text, comma channels (0.5 * 255 rounds half up) and a wire.
        assert await received({}) == "#ff0000 #ff0000ff"
        assert await received({"opaque": "#3366CC80", "clear": "0.5,0,1"}) == ("#3366cc #8000ffff")
        assert await received({"opaque": Link("source", "color"), "clear": "transparent"}) == (
            "#3366cc #00000000"
        )
        # Text that is not a color reaches the node as written.
        assert await received({"opaque": "teal", "clear": "teal"}) == "teal teal"
        # Two spellings of one color are one computation.
        replay = await engine.run(echo({"opaque": "#36C", "clear": "128, 0, 255"}), ["echo"])
        assert replay.cached == ("echo",)
        assert replay.outputs["echo"]["both"].resolve() == "#3366cc #8000ffff"

    run_scenario(scenario())


def InProcessWorkerFactoryFor(nodes: tuple[type[Node], ...], registry: TypeRegistry):
    from dinkster_workers import InProcessWorker

    return InProcessWorker(build_node_types(nodes), registry)


@pytest.mark.parametrize(
    ("first", "second", "conflict"),
    [
        ("int", "string", ("INT", "STRING")),
        ("typed_int", "string", ("INT", "STRING")),
        ("int", "int", None),
        ("int_list", "int", None),
    ],
)
def test_type_variable_fed_two_types_is_refused_before_anything_runs(
    first: str, second: str, conflict: tuple[str, str] | None
) -> None:
    from dinkster_graph import TypedLiteral

    ran: list[str] = []

    def source(node_type: str, type_expr: TypeExpr, value: object) -> type[Node]:
        class Source(Node):
            @classmethod
            def define_schema(cls) -> NodeSchema:
                return NodeSchema(node_type=node_type, body=(Output("value", type_expr),))

            @classmethod
            def execute(cls) -> Mapping[str, object]:
                ran.append(node_type)
                return cls.outputs(value=value)

        return Source

    class SecondOfPair(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            generic = TypeExpr.variable("T")
            return NodeSchema(
                node_type="test.second_of_pair",
                body=(
                    Input("first", generic, accepts_list=True),
                    Input("second", generic),
                    Output("second", generic),
                ),
            )

        @classmethod
        def execute(cls, *, first: object, second: object) -> Mapping[str, object]:
            ran.append("test.second_of_pair")
            return cls.outputs(second=second)

    nodes = (
        source("test.int_source", TypeExpr.concrete(CORE_INT), 1),
        source("test.string_source", TypeExpr.concrete(CORE_STRING), "a"),
        source("test.int_list_source", TypeExpr.list_of(TypeExpr.concrete(CORE_INT)), [1, 2]),
        SecondOfPair,
    )
    feeds = {
        "int": Link("int", "value"),
        "string": Link("string", "value"),
        "int_list": Link("int_list", "value"),
        "typed_int": TypedLiteral(CORE_INT, 1),
    }
    graph = Graph(
        nodes={
            "int": GraphNode("test.int_source", {}),
            "string": GraphNode("test.string_source", {}),
            "int_list": GraphNode("test.int_list_source", {}),
            "pair": GraphNode(
                "test.second_of_pair", {"first": feeds[first], "second": feeds[second]}
            ),
        }
    )
    registry = TypeRegistry()
    register_core_types(registry)
    engine = Engine(
        schemas=build_schemas(nodes),
        registry=registry,
        worker=InProcessWorkerFactoryFor(nodes, registry),
        cache=MemoryLRUCache(),
    )

    async def scenario() -> None:
        if conflict is None:
            await engine.run(graph, ["pair"])
            assert "test.second_of_pair" in ran
            return
        with pytest.raises(GraphValidationError) as error:
            await engine.run(graph, ["pair"])
        refusals = [
            diagnostic
            for diagnostic in error.value.diagnostics
            if diagnostic.code == "type-variable-conflict"
        ]
        assert [(d.severity, d.node_id, d.input_id) for d in refusals] == [
            ("error", "pair", "second")
        ]
        assert refusals[0].message == (
            f"These inputs must be the same type: first is {conflict[0]}, second is {conflict[1]}."
        )
        assert ran == []

    run_scenario(scenario())


def test_node_exception_becomes_execution_error() -> None:
    async def scenario() -> None:
        engine = make_engine()
        # width=-5 makes numpy raise inside execute()
        graph = Graph(nodes={"g": GraphNode("dev.image.gradient", {"width": -5, "height": 4})})
        with pytest.raises(ExecutionError) as excinfo:
            await engine.run(graph, ["g"])
        assert excinfo.value.error.node_id == "g"

    run_scenario(scenario())


def _misses(events: list[EngineEvent]) -> dict[str, dict[str, object]]:
    found: dict[str, dict[str, object]] = {}
    for event in events:
        if event.kind == "cache_miss":
            assert event.node_id is not None
            found[event.node_id] = dict(event.detail)
    return found


def test_raising_listener_is_nonfatal_for_owner_and_coalesced_waiter() -> None:
    async def scenario() -> None:
        def raising_listener(_event: EngineEvent) -> None:
            raise RuntimeError("listener broke")

        engine = make_engine()
        engine._on_event = raising_listener
        owner, waiter = await asyncio.gather(
            engine.run(image_graph(), ["s"]),
            engine.run(image_graph(), ["s"]),
        )
        assert owner.outputs["s"]["mean"].resolve() == pytest.approx(0.5)
        assert waiter.outputs["s"]["mean"].resolve() == pytest.approx(0.5)
        assert owner.executed or waiter.executed
        assert owner.cached or waiter.cached

    run_scenario(scenario())
