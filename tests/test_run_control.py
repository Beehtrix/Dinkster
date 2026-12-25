"""Run control frees admission while waiting and cannot escape its invocation."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, cast

import pytest
from dinkster_assets.privacy import protect_secret_outputs
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link, RegionNode, RegionOutput
from dinkster_memory import GovernorReservationService, MemoryGovernor, ReservationRequest
from dinkster_schema import (
    Input,
    Node,
    NodeSchema,
    Output,
    RunExecutionContext,
    TypeExpr,
    build_node_types,
    build_schemas,
)
from dinkster_values import TypeRegistry, Value, is_absent, register_core_types
from dinkster_workers import GovernedWorker, InProcessWorker

from tests.async_scenarios import run_scenario

INT = TypeExpr.concrete("INT")


class Waiter(Node):
    saved: RunExecutionContext | None = None
    started: asyncio.Event | None = None

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema("control.wait", body=(Output("value", INT),), execution_context=True)

    @classmethod
    async def execute(cls, execution_context: RunExecutionContext) -> Mapping[str, Value]:
        cls.saved = execution_context
        if cls.started is not None:
            cls.started.set()
        return await execution_context.await_run_value(execution_context.node_id)


class Publisher(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "control.publish",
            body=(Input("value", INT),),
            execution_context=True,
        )

    @classmethod
    async def execute(cls, value: int, execution_context: RunExecutionContext) -> dict[str, object]:
        with pytest.raises(ValueError, match="only expanding"):
            await execution_context.inhibit(["waiter"])
        with pytest.raises(ValueError, match="only expanding"):
            await execution_context.override_node("waiter", {})
        with pytest.raises(ValueError, match="does not match"):
            await execution_context.publish_run_value("waiter", {})
        await execution_context.publish_run_value("waiter", execution_context.inputs)
        with pytest.raises(ValueError, match="already published"):
            await execution_context.publish_run_value("waiter", execution_context.inputs)
        return {}


class Passthrough(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema("control.pass", body=(Input("value", INT), Output("value", INT)))

    @classmethod
    def execute(cls, value: int) -> dict[str, object]:
        return {"value": value}


class Controller(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "control.edit",
            body=(Output("value", INT),),
            execution_context=True,
            may_expand_graph=True,
        )

    @classmethod
    async def execute(cls, execution_context: RunExecutionContext) -> dict[str, object]:
        before = cast(Any, await execution_context.get_graph())
        with pytest.raises(TypeError):
            before["nodes"]["victim"]["inputs"]["value"] = 90
        with pytest.raises(ValueError, match="started node"):
            await execution_context.override_node("controller", {})
        with pytest.raises(ValueError, match="invalid run override"):
            await execution_context.override_node(
                "victim", {"value": {"$link": {"node": "victim", "output": "value"}}}
            )
        await execution_context.inhibit(["muted"])
        await execution_context.override_node(
            "victim", {"value": {"$link": {"node": "source", "output": "value"}}}
        )
        after = cast(Any, await execution_context.get_graph())
        assert after["nodes"]["victim"]["inputs"]["value"] == {
            "$link": {"node": "source", "output": "value"}
        }
        assert (
            before["nodes"]["victim"]["inputs"]["value"]
            != after["nodes"]["victim"]["inputs"]["value"]
        )
        return {"value": 7}


NODES = [Waiter, Publisher, Passthrough, Controller]


def make_engine(governed: bool = False) -> Engine:
    registry = TypeRegistry()
    register_core_types(registry)
    worker = InProcessWorker(build_node_types(NODES), registry)
    if governed:
        worker = GovernedWorker(
            worker,
            planner=lambda _: (ReservationRequest("ram", 1),),
            reservations=GovernorReservationService(MemoryGovernor({"ram": 1}), timeout=1),
        )
    return Engine(
        schemas=build_schemas(NODES),
        worker=worker,
        cache=MemoryLRUCache(),
        registry=registry,
        max_concurrency=1,
    )


@pytest.mark.parametrize("governed", [False, True])
def test_run_value_wait_releases_execution_and_memory_admission(governed: bool) -> None:
    async def scenario() -> None:
        engine = make_engine(governed)
        for seed in (19, -43):
            graph = Graph(
                {
                    "waiter": GraphNode("control.wait"),
                    "publisher": GraphNode("control.publish", {"value": seed}),
                }
            )
            result = await asyncio.wait_for(engine.run(graph, ["waiter", "publisher"]), 3)
            assert result.outputs["waiter"]["value"].resolve() == seed
            assert not result.cached
            assert Waiter.saved is not None
            with pytest.raises(RuntimeError, match="no longer active"):
                await Waiter.saved.publish_run_value("waiter", {})

    run_scenario(scenario())


@pytest.mark.parametrize("operation", ["publish", "override", "inhibit"])
def test_secret_run_control_cannot_publish_or_edit_credential_text(operation: str) -> None:
    secret = "credential-control-019"

    class PrivateController(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "control.private",
                body=(Output("value", INT),),
                execution_context=True,
                may_expand_graph=True,
            )

        @classmethod
        async def execute(cls, execution_context: RunExecutionContext) -> dict[str, object]:
            before = await execution_context.get_graph()
            try:
                if operation == "publish":
                    await execution_context.publish_run_value(
                        secret, {"value": registry.wrap("INT", 17)}
                    )
                elif operation == "override":
                    await execution_context.override_node("victim", {"value": secret})
                else:
                    await execution_context.inhibit([secret])
            except Exception as error:
                assert str(error) == "Secret-bearing content cannot be saved"
            else:
                pytest.fail("Credential-bearing control request was accepted")
            assert await execution_context.get_graph() == before
            await execution_context.override_node("victim", {"value": 23})
            return {"value": 7}

    registry = TypeRegistry()
    register_core_types(registry)
    nodes = [PrivateController, Passthrough]
    engine = Engine(
        schemas=build_schemas(nodes),
        worker=InProcessWorker(build_node_types(nodes), registry),
        cache=MemoryLRUCache(),
        registry=registry,
    )

    async def scenario() -> None:
        with protect_secret_outputs([secret]):
            result = await engine.run(
                Graph(
                    {
                        "controller": GraphNode("control.private"),
                        "victim": GraphNode("control.pass", {"value": Link("controller", "value")}),
                        secret: GraphNode("control.pass", {"value": Link("controller", "value")}),
                    }
                ),
                ["victim", secret],
            )
        assert not result.diagnostics
        assert result.outputs["victim"]["value"].resolve() == 23
        assert result.outputs[secret]["value"].resolve() == 7

    run_scenario(scenario())


def test_inhibit_pending_region_produces_typed_absence() -> None:
    class RegionController(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "control.region",
                body=(Output("value", INT),),
                execution_context=True,
                may_expand_graph=True,
            )

        @classmethod
        async def execute(cls, execution_context: RunExecutionContext) -> dict[str, object]:
            await execution_context.inhibit(["region"])
            return {"value": 7}

    nodes = [*NODES, RegionController]
    registry = TypeRegistry()
    register_core_types(registry)
    engine = Engine(
        schemas=build_schemas(nodes),
        worker=InProcessWorker(build_node_types(nodes), registry),
        cache=MemoryLRUCache(),
        registry=registry,
    )
    graph = Graph(
        {
            "controller": GraphNode("control.region"),
            "region": RegionNode(
                kind="repeat",
                ports={"item": INT, "control": INT},
                inputs={"item": [1, 2], "control": Link("controller", "value")},
                element_ports=("item",),
                body=Graph({"body": GraphNode("control.pass", {"value": Link("$region", "item")})}),
                outputs={"values": RegionOutput(Link("body", "value"))},
            ),
        }
    )
    result = run_scenario(asyncio.wait_for(engine.run(graph, ["region"]), 3))
    assert is_absent(result.outputs["region"]["values"])
    assert result.outputs["region"]["values"].meta.get("absent.standsFor") == "list<INT>"
    assert result.skipped == ("region",)
    assert not any("body" in node for node in result.executed)


def test_control_graph_edits_are_validated_immutable_and_run_local() -> None:
    async def scenario() -> None:
        graph = Graph(
            {
                "controller": GraphNode("control.edit"),
                "source": GraphNode("control.pass", {"value": 45}),
                "victim": GraphNode("control.pass", {"value": Link("controller", "value")}),
                "muted": GraphNode("control.pass", {"value": Link("controller", "value")}),
            }
        )
        engine = make_engine()
        for _ in range(2):
            result = await engine.run(graph, ["victim", "muted"])
            assert result.outputs["victim"]["value"].resolve() == 45
            assert is_absent(result.outputs["muted"]["value"])
            assert "muted" in result.skipped
            assert graph.nodes["victim"].inputs["value"] == Link("controller", "value")

    run_scenario(scenario())


def test_cancelling_waiter_releases_admission_for_the_next_run() -> None:
    async def scenario() -> None:
        engine = make_engine(True)
        Waiter.started = asyncio.Event()
        try:
            graph = Graph({"waiter": GraphNode("control.wait")})
            task = asyncio.create_task(engine.run(graph, ["waiter"]))
            await asyncio.wait_for(Waiter.started.wait(), 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            result = await asyncio.wait_for(
                engine.run(Graph({"pass": GraphNode("control.pass", {"value": 31})}), ["pass"]), 3
            )
            assert result.outputs["pass"]["value"].resolve() == 31
        finally:
            Waiter.started = None

    run_scenario(scenario())


def test_loop_pair_metadata_survives_end_rewrite_without_changing_the_document() -> None:
    class Start(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "dinkster.utilities.start_loop",
                body=(Output("value", INT),),
                execution_context=True,
                may_expand_graph=True,
            )

        @classmethod
        async def execute(cls, execution_context: RunExecutionContext) -> dict[str, object]:
            before = cast(Any, await execution_context.get_graph())
            assert before["loops"]["start"] == {"end": "end", "body": ("body",)}
            with pytest.raises(TypeError):
                before["loops"]["start"]["end"] = "other"
            await execution_context.inhibit(["body"])
            await execution_context.override_node("end", {})
            after = cast(Any, await execution_context.get_graph())
            assert before["loops"] == after["loops"]
            assert before["nodes"]["end"]["inputs"] != after["nodes"]["end"]["inputs"]
            return {"value": 17}

    class End(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "dinkster.utilities.end_loop",
                body=(Input("value", INT, required=False), Output("value", INT)),
            )

        @classmethod
        def execute(cls, value: int = 91) -> dict[str, object]:
            return {"value": value}

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        nodes = [Start, End, Passthrough]
        engine = Engine(
            schemas=build_schemas(nodes),
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
            registry=registry,
        )
        graph = Graph(
            {
                "start": GraphNode("dinkster.utilities.start_loop"),
                "body": GraphNode("control.pass", {"value": Link("start", "value")}),
                "end": GraphNode("dinkster.utilities.end_loop", {"value": Link("body", "value")}),
            }
        )
        for _ in range(2):
            result = await asyncio.wait_for(engine.run(graph, ["end"]), 3)
            assert result.outputs["end"]["value"].resolve() == 91
            assert graph.nodes["end"].inputs["value"] == Link("body", "value")

    run_scenario(scenario())
