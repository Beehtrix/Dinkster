"""Produced envelopes outlive consumers, not the entire execution plan."""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import Mapping
from dataclasses import replace
from typing import cast

import pytest
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EngineEvent, ExecutionError
from dinkster_graph import PORTS_NODE_ID, Graph, GraphNode, Link, RegionNode, RegionOutput
from dinkster_protocol import (
    CachedResult,
    ExpandedReturn,
    ExternalOutputRef,
    Invocation,
    InvocationResult,
    LazyStatusResult,
    LocalExpansion,
    LocalNode,
    LocalOutputRef,
    NodeError,
)
from dinkster_schema import Input, NodeSchema, Output, TypeExpr
from dinkster_values import (
    RESOURCE_ID_META_KEY,
    ResourcePins,
    TypeRegistry,
    Value,
    ValueMeta,
    register_core_types,
)

from tests.async_scenarios import run_scenario

INT = TypeExpr.concrete("INT")
SCHEMAS = {
    "step": NodeSchema(
        node_type="step",
        body=(Input("a", INT, default=0), Input("b", INT, default=0), Output("out", INT)),
        io_bound=True,
    ),
    "lazy": NodeSchema(
        node_type="lazy",
        body=(
            Input("a", INT),
            Input("b", INT, lazy=True),
            Input("demand", TypeExpr.concrete("BOOLEAN")),
            Output("out", INT),
        ),
        io_bound=True,
    ),
    "condition": NodeSchema(
        node_type="condition",
        body=(Input("a", INT), Output("out", TypeExpr.concrete("BOOLEAN"))),
    ),
}


class NoCache:
    async def get(self, key: str) -> CachedResult | None:
        return None

    async def put(self, key: str, outputs: Mapping[str, Value]) -> None:
        pass


class LifetimeWorker:
    """Use real envelopes without retaining invocations or payloads in a spy."""

    def __init__(self, registry, inspect) -> None:
        self.registry = registry
        self.inspect = inspect
        self.refs: dict[str, weakref.ReferenceType[Value]] = {}
        self.calls: list[str] = []

    async def prepare(self, node_types) -> None:
        pass

    async def check_lazy_status(self, invocation) -> LazyStatusResult:
        inputs = invocation.available_inputs
        return LazyStatusResult(
            requested_inputs=("b",) if inputs["demand"].resolve() and "b" not in inputs else ()
        )

    async def invoke(self, invocation: Invocation, on_event=None) -> InvocationResult:
        self.calls.append(invocation.node_id)
        result = await self.inspect(invocation)
        if result is None:
            result = self.registry.wrap(
                "INT",
                sum(
                    cast(int, invocation.inputs[name].resolve())
                    for name in ("a", "b")
                    if name in invocation.inputs
                )
                + 1,
            )
        self.refs[invocation.node_id] = weakref.ref(result)
        return InvocationResult(outputs={"out": result})


def make_engine(inspect, cache=None, pins=None):
    registry = TypeRegistry()
    register_core_types(registry)
    worker = LifetimeWorker(registry, inspect)
    events: list[EngineEvent] = []
    engine = Engine(
        schemas=SCHEMAS,
        registry=registry,
        worker=worker,
        cache=NoCache() if cache is None else cache,
        on_event=events.append,
        pins=pins,
        explain_misses=True,
    )
    return engine, worker, events


@pytest.mark.parametrize("retain_source", [False, True])
@pytest.mark.parametrize("cache_hit", [False, True])
def test_branch_consumers_and_targets_release_after_completion(retain_source, cache_hit) -> None:
    async def scenario() -> None:
        observed_fast = asyncio.Event()
        slow_started = asyncio.Event()

        async def inspect(invocation) -> None:
            if invocation.node_id == "slow":
                slow_started.set()
                await observed_fast.wait()
                assert worker.refs["source"]() is invocation.inputs["a"]
            elif invocation.node_id == "witness":
                await slow_started.wait()
                assert worker.refs["source"]() is not None
                observed_fast.set()
            elif invocation.node_id == "join":
                assert (worker.refs["source"]() is not None) == retain_source
                assert worker.refs["fast"]() is None

        cache = MemoryLRUCache(max_entries=1) if cache_hit else None
        engine, worker, events = make_engine(inspect, cache)
        graph = Graph(
            nodes={
                "source": GraphNode("step", {"a": 10}),
                "fast": GraphNode("step", {"a": Link("source", "out"), "b": 20}),
                "slow": GraphNode("step", {"a": Link("source", "out"), "b": 30}),
                "witness": GraphNode("step", {"a": Link("fast", "out")}),
                "join": GraphNode("step", {"a": Link("witness", "out"), "b": Link("slow", "out")}),
                "unreachable": GraphNode("step", {"a": Link("source", "out")}),
            }
        )
        if cache_hit:
            await engine.run(graph, ["source"])
        result = await engine.run(graph, ["join", "source"] if retain_source else ["join"])
        assert result.outputs["join"]["out"].resolve() == 76
        assert "unreachable" not in worker.calls
        assert ("source" in result.cached) == cache_hit
        assert worker.calls.count("source") == 1
        assert (worker.refs["source"]() is not None) == retain_source
        assert events  # Retained events and miss explanations must not retain envelopes.

    run_scenario(scenario())


@pytest.mark.parametrize("demand", [False, True])
@pytest.mark.parametrize("cache_hit", [False, True])
def test_lazy_possible_consumers_keep_shared_ancestor_until_decision(demand, cache_hit) -> None:
    async def scenario() -> None:
        async def inspect(invocation) -> None:
            if invocation.node_id == "gate":
                # The dormant lazy branch may still need this completed producer.
                assert worker.refs["source"]() is not None
            elif invocation.node_id == "candidate":
                assert invocation.inputs["a"] is worker.refs["source"]()
            elif invocation.node_id == "tail":
                assert worker.refs["source"]() is None
                assert worker.refs["ordinary"]() is None
                if demand:
                    assert worker.refs["candidate"]() is None

        cache = MemoryLRUCache(max_entries=1) if cache_hit else None
        engine, worker, _ = make_engine(inspect, cache)
        graph = Graph(
            nodes={
                "source": GraphNode("step", {"a": 10}),
                "ordinary": GraphNode("step", {"a": Link("source", "out")}),
                "gate": GraphNode("step", {"a": Link("ordinary", "out")}),
                "candidate": GraphNode("step", {"a": Link("source", "out"), "b": 20}),
                "choose": GraphNode(
                    "lazy",
                    {
                        "a": Link("gate", "out"),
                        "b": Link("candidate", "out"),
                        "demand": demand,
                    },
                ),
                "tail": GraphNode("step", {"a": Link("choose", "out")}),
            }
        )
        if cache_hit:
            await engine.run(graph, ["source"])
        result = await engine.run(graph, ["tail"])
        assert result.outputs["tail"]["out"].resolve() == (47 if demand else 15)
        assert ("candidate" in worker.calls) == demand
        assert ("source" in result.cached) == cache_hit
        assert worker.calls.count("source") == 1

    run_scenario(scenario())


@pytest.mark.parametrize("demand", [False, True])
def test_partial_producer_keeps_inputs_only_until_consumers_finish(demand) -> None:
    async def scenario() -> None:
        async def inspect(invocation) -> None:
            if invocation.node_id == "tail":
                assert worker.refs["source"]() is None
                assert worker.refs["partial"]() is None

        class PartialWorker(LifetimeWorker):
            async def invoke(self, invocation, on_event=None) -> InvocationResult:
                if invocation.node_id != "partial":
                    return await super().invoke(invocation, on_event)
                self.calls.append(invocation.node_id)
                assert invocation.inputs["a"] is self.refs["source"]()
                value = cast(int, invocation.inputs["a"].resolve())
                outputs = {
                    name: self.registry.wrap("INT", value + offset)
                    for name, offset in (("out", 1), ("extra", 20))
                    if invocation.needed_outputs is None or name in invocation.needed_outputs
                }
                self.refs["partial"] = weakref.ref(outputs["out"])
                return InvocationResult(outputs=outputs)

        registry = TypeRegistry()
        register_core_types(registry)
        worker = PartialWorker(registry, inspect)
        engine = Engine(
            schemas={
                **SCHEMAS,
                "partial": NodeSchema(
                    node_type="partial",
                    body=(Input("a", INT), Output("out", INT), Output("extra", INT)),
                ),
            },
            registry=registry,
            worker=worker,
            cache=NoCache(),
        )
        result = await engine.run(
            Graph(
                nodes={
                    "source": GraphNode("step", {"a": 10}),
                    "partial": GraphNode("partial", {"a": Link("source", "out")}),
                    "choose": GraphNode(
                        "lazy",
                        {
                            "a": Link("partial", "out"),
                            "b": Link("partial", "extra"),
                            "demand": demand,
                        },
                    ),
                    "tail": GraphNode("step", {"a": Link("choose", "out")}),
                }
            ),
            ["tail"],
        )
        assert result.outputs["tail"]["out"].resolve() == (45 if demand else 14)
        assert worker.calls.count("source") == 1
        assert worker.calls.count("partial") == (2 if demand else 1)

    run_scenario(scenario())


@pytest.mark.parametrize("state", [False, True])
def test_regions_release_intermediates_but_keep_exports_and_state(state: bool) -> None:
    async def scenario() -> None:
        async def inspect(invocation) -> None:
            if invocation.node_id.endswith("/export"):
                prefix = invocation.node_id.removesuffix("export")
                assert worker.refs[prefix + "source"]() is None
            if invocation.node_id == "region[2]/source" and state:
                # The previous iteration's ports must not retain superseded state.
                assert worker.refs["region[0]/export"]() is None

        engine, worker, _ = make_engine(inspect)
        region = RegionNode(
            kind="repeat",
            ports={"item": INT, **({"total": INT} if state else {})},
            inputs={"item": [1, 2, 3], **({"total": 0} if state else {})},
            element_ports=("item",),
            state_ports=("total",) if state else (),
            body=Graph(
                nodes={
                    "source": GraphNode(
                        "step",
                        {
                            "a": Link(PORTS_NODE_ID, "item"),
                            **({"b": Link(PORTS_NODE_ID, "total")} if state else {}),
                        },
                    ),
                    "middle": GraphNode("step", {"a": Link("source", "out")}),
                    "export": GraphNode("step", {"a": Link("middle", "out")}),
                }
            ),
            outputs={
                "total" if state else "items": RegionOutput(
                    Link("export", "out"), "state" if state else "gather"
                ),
                # An exported node may itself feed another body node.
                **({} if state else {"middles": RegionOutput(Link("middle", "out"), "gather")}),
            },
        )
        result = await engine.run(Graph(nodes={"region": region}), ["region"])
        if state:
            assert result.outputs["region"]["total"].resolve() == 15
            assert worker.refs["region[1]/export"]() is None
        else:
            assert result.outputs["region"]["items"].resolve() == [4, 5, 6]
            assert result.outputs["region"]["middles"].resolve() == [3, 4, 5]

    run_scenario(scenario())


@pytest.mark.parametrize("outcome", ["complete", "error", "cancel"])
def test_expansion_retains_external_resource_until_run_cleanup(outcome: str) -> None:
    async def scenario() -> None:
        pins = ResourcePins()
        started = asyncio.Event()

        async def inspect(invocation):
            if invocation.node_id == "source":
                return replace(
                    worker.registry.wrap("INT", 10),
                    meta=ValueMeta({RESOURCE_ID_META_KEY: "resident"}),
                )
            if invocation.node_id.endswith(".child"):
                assert invocation.inputs["a"] is worker.refs["source"]()
                assert pins.pinned("resident")
                assert not pins.condemn("resident")
                started.set()
                if outcome == "error":
                    raise ExecutionError(NodeError(invocation.node_id, "step", "child failed"))
                if outcome == "cancel":
                    await asyncio.Event().wait()

        class ExpandingWorker(LifetimeWorker):
            async def invoke(self, invocation: Invocation, on_event=None):
                if invocation.node_type == "expand":
                    # The source's static consumer has already finished. The
                    # fragment discovers another use only when it is returned.
                    assert worker.refs["source"]() is not None
                    return InvocationResult(
                        expansion=ExpandedReturn(
                            LocalExpansion(
                                (
                                    LocalNode(
                                        "child",
                                        "step",
                                        (("a", ExternalOutputRef("source", "out")),),
                                    ),
                                )
                            ),
                            (("out", LocalOutputRef("child", "out")),),
                        )
                    )
                return await super().invoke(invocation, on_event=on_event)

        registry = TypeRegistry()
        register_core_types(registry)
        worker = ExpandingWorker(registry, inspect)
        engine = Engine(
            schemas={
                "step": SCHEMAS["step"],
                "expand": replace(SCHEMAS["step"], node_type="expand", may_expand_graph=True),
            },
            registry=registry,
            worker=worker,
            cache=NoCache(),
            pins=pins,
        )
        graph = Graph(
            {
                "source": GraphNode("step"),
                "bridge": GraphNode("step", {"a": Link("source", "out")}),
                "parent": GraphNode("expand", {"a": Link("bridge", "out")}),
            }
        )
        pending = asyncio.create_task(engine.run(graph, ["parent"], cache_enabled=False))
        if outcome == "cancel":
            await asyncio.wait_for(started.wait(), 5)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        elif outcome == "error":
            with pytest.raises(ExecutionError, match="child failed"):
                await pending
        else:
            result = await pending
            assert result.outputs["parent"]["out"].resolve() == 11
            assert worker.refs["source"]() is None
        assert not pins.pinned("resident")
        assert pins.condemn("resident")

    run_scenario(scenario())
