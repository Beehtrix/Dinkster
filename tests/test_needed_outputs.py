"""Run-selected outputs are recoverable across worker boundaries and cache hits."""

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest
from dinkster_api.v1 import (
    CORE_INT,
    Expansion,
    ExpansionBuilder,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    needed_outputs,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EngineEvent, ExecutionError
from dinkster_graph import Graph, GraphNode, Link, RegionNode, RegionOutput
from dinkster_schema import build_node_types, build_schemas
from dinkster_values import TypeRegistry, list_children, register_core_types
from dinkster_workers import InProcessWorker, IsolatedWorker, RemoteWorker

from tests.async_scenarios import run_scenario


class NestedValue(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="demand.nested", body=(Output("whole", TypeExpr.concrete(CORE_INT)),)
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(whole=17)


class Components(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        return NodeSchema(
            node_type="demand.components",
            body=(Output("cheap", integer), Output("expensive", integer)),
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        needed = needed_outputs()
        return cls.outputs(
            **{
                name: value
                for name, value in {
                    "cheap": NestedValue.execute()["whole"],
                    "expensive": 83,
                }.items()
                if needed is None or name in needed
            }
        )


class Consume(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        return NodeSchema(
            node_type="demand.consume", body=(Input("value", integer), Output("result", integer))
        )

    @classmethod
    def execute(cls, value: int) -> Mapping[str, object]:
        return cls.outputs(result=value * 3)


class InvalidComponents(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return replace(
            Components.define_schema(),
            node_type="demand.invalid",
            body=(Input("extra", TypeExpr.concrete(CORE_INT)), *Components.define_schema().body),
        )

    @classmethod
    def execute(cls, extra: int) -> Mapping[str, object]:
        return {"cheap": 17, "expensive": 83, "typo": 19} if extra else {}


class CountingComponents(Components):
    calls = 0

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return replace(super().define_schema(), node_type="demand.counting", idempotent=False)

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        cls.calls += 1
        needed = needed_outputs()
        return cls.outputs(
            **{
                name: value
                for name, value in {"cheap": cls.calls, "expensive": cls.calls * 83}.items()
                if needed is None or name in needed
            }
        )


class LazyBoth(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        return NodeSchema(
            node_type="demand.lazy",
            body=(
                Input("first", integer, lazy=True),
                Input("second", integer, lazy=True),
                Output("result", integer),
            ),
        )

    @classmethod
    def check_lazy_status(cls, **inputs: object) -> list[str]:
        return [name for name in ("first", "second") if inputs.get(name) is None][:1]

    @classmethod
    def execute(cls, first: int, second: int) -> Mapping[str, object]:
        return cls.outputs(result=first + second)


class IgnoreLazy(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        return NodeSchema(
            node_type="demand.ignore_lazy",
            body=(
                Input("first", integer),
                Input("second", integer, lazy=True),
                Output("result", integer),
            ),
        )

    @classmethod
    def check_lazy_status(cls, **inputs: object) -> list[str]:
        return []

    @classmethod
    def execute(cls, first: int, second: int | None = None) -> Mapping[str, object]:
        return cls.outputs(result=first * 3)


class ExpandSecond(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        return NodeSchema(
            node_type="demand.expand",
            body=(Input("first", integer), Output("result", integer)),
            may_expand_graph=True,
        )

    @classmethod
    def execute(cls, first: int) -> Expansion:
        graph = ExpansionBuilder()
        child = graph.node("demand.consume", "child", value=graph.external("source", "expensive"))
        return graph.finalize(result=child.out("result"))


NODES = [
    Components,
    Consume,
    InvalidComponents,
    CountingComponents,
    LazyBoth,
    IgnoreLazy,
    ExpandSecond,
]


@pytest.mark.parametrize("worker_kind", ["in-process", "isolated", "remote"])
def test_later_run_makes_previously_unneeded_output(tmp_path: Path, worker_kind: str) -> None:
    from test_remote import TOKEN, start_service, stop_service

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        service = None
        worker: InProcessWorker | IsolatedWorker | RemoteWorker
        if worker_kind == "in-process":
            worker = InProcessWorker(build_node_types(NODES), registry)
        else:
            manifest = tmp_path / "dinkster-pack.toml"
            manifest.write_text(
                '[pack]\nname = "demand"\nnamespaces = ["demand"]\n'
                '[pack.entry]\nnodes = "tests.test_needed_outputs:NODES"\n',
                encoding="ascii",
            )
            root = Path(__file__).resolve().parent.parent
            if worker_kind == "isolated":
                worker = IsolatedWorker(manifest, registry, extra_env={"PYTHONPATH": str(root)})
            else:
                service, host, port = await start_service(manifest, tmp_path, pythonpath=(root,))
                worker = RemoteWorker(host, port, TOKEN, registry, name="demand")
        try:
            await worker.start()
            events: list[EngineEvent] = []
            engine = Engine(
                schemas=build_schemas(NODES),
                worker=worker,
                registry=registry,
                cache=MemoryLRUCache(),
                on_event=events.append,
            )
            graph = Graph(
                {
                    "source": GraphNode("demand.components"),
                    "cheap": GraphNode("demand.consume", {"value": Link("source", "cheap")}),
                    "expensive": GraphNode(
                        "demand.consume", {"value": Link("source", "expensive")}
                    ),
                }
            )
            first = await engine.run(graph, ["cheap"])
            assert first.outputs["cheap"]["result"].resolve() == 51
            assert set(first.executed) == {"source", "cheap"}
            source = next(
                event
                for event in events
                if event.node_id == "source" and event.kind == "node_finished"
            )
            assert source.detail["unmadeOutputs"] == ["expensive"]
            replay = await engine.run(graph, ["cheap"])
            assert replay.outputs["cheap"]["result"].resolve() == 51
            assert set(replay.cached) == {"source", "cheap"}
            later = await engine.run(graph, ["expensive"])
            assert later.outputs["expensive"]["result"].resolve() == 249
            assert set(later.executed) == {"source", "expensive"}
            recovered = await engine.run(graph, ["cheap", "expensive"])
            assert {
                name: value["result"].resolve() for name, value in recovered.outputs.items()
            } == {
                "cheap": 51,
                "expensive": 249,
            }
            assert "source" in recovered.cached
            direct = await engine.run(graph, ["source"])
            assert {name: value.resolve() for name, value in direct.outputs["source"].items()} == {
                "cheap": 17,
                "expensive": 83,
            }
            smaller = await engine.run(graph, ["cheap"])
            assert smaller.outputs["cheap"]["result"].resolve() == 51
            assert set(smaller.cached) == {"source", "cheap"}
            for same_producer in (False, True):
                events.clear()
                ignored = await engine.run(
                    Graph(
                        {
                            "source": GraphNode("demand.components"),
                            "other": GraphNode("demand.components"),
                            "sink": GraphNode(
                                "demand.ignore_lazy",
                                {
                                    "first": Link("source", "cheap"),
                                    "second": Link(
                                        "source" if same_producer else "other", "expensive"
                                    ),
                                },
                            ),
                        }
                    ),
                    ["sink"],
                    cache_enabled=False,
                )
                assert ignored.outputs["sink"]["result"].resolve() == 51
                assert "other" not in ignored.executed
                source_event = next(
                    event
                    for event in events
                    if event.node_id == "source" and event.kind == "node_finished"
                )
                assert source_event.detail["unmadeOutputs"] == ["expensive"]
            for extra, message in ((0, "missing outputs: cheap"), (1, "unknown outputs:.*typo")):
                with pytest.raises(ExecutionError, match=message):
                    await engine.run(
                        Graph({"invalid": GraphNode("demand.invalid", {"extra": extra})}),
                        ["invalid"],
                        requested_outputs={"invalid": ["cheap"]},
                    )
            assert needed_outputs() is None
            assert Components.execute() == {"cheap": 17, "expensive": 83}
        finally:
            await worker.close()
            if service is not None:
                await stop_service(service)

    run_scenario(scenario())


@pytest.mark.parametrize("idempotent", [False, True])
@pytest.mark.parametrize("worker_kind", ["in-process", "isolated", "remote"])
@pytest.mark.parametrize("dynamic_kind", ["lazy", "expansion"])
def test_dynamic_demand_grows_without_repeating_side_effects(
    tmp_path: Path, worker_kind: str, idempotent: bool, dynamic_kind: str
) -> None:
    from test_remote import TOKEN, start_service, stop_service

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        service = None
        worker: InProcessWorker | IsolatedWorker | RemoteWorker
        if worker_kind == "in-process":
            CountingComponents.calls = 0
            worker = InProcessWorker(build_node_types(NODES), registry)
        else:
            manifest = tmp_path / "dinkster-pack.toml"
            manifest.write_text(
                '[pack]\nname = "demand"\nnamespaces = ["demand"]\n'
                '[pack.entry]\nnodes = "tests.test_needed_outputs:NODES"\n',
                encoding="ascii",
            )
            root = Path(__file__).resolve().parent.parent
            if worker_kind == "isolated":
                worker = IsolatedWorker(manifest, registry, extra_env={"PYTHONPATH": str(root)})
            else:
                service, host, port = await start_service(manifest, tmp_path, pythonpath=(root,))
                worker = RemoteWorker(host, port, TOKEN, registry, name="demand")
        try:
            await worker.start()
            events: list[EngineEvent] = []
            engine = Engine(
                schemas=build_schemas(NODES),
                worker=worker,
                registry=registry,
                cache=MemoryLRUCache(),
                on_event=events.append,
            )
            source = "demand.components" if idempotent else "demand.counting"
            graph = Graph(
                {
                    "source": GraphNode(source),
                    "lazy": GraphNode(
                        "demand.lazy",
                        {"first": Link("source", "cheap"), "second": Link("source", "expensive")},
                    ),
                    "expansion": GraphNode("demand.expand", {"first": Link("source", "cheap")}),
                    "static": GraphNode("demand.consume", {"value": Link("source", "cheap")}),
                }
            )
            result = await engine.run(graph, [dynamic_kind])
            assert result.outputs[dynamic_kind]["result"].resolve() == (
                (100 if idempotent else 84) if dynamic_kind == "lazy" else 249
            )
            assert result.executed.count("source") == (2 if idempotent else 1)
            unmade = [
                event.detail["unmadeOutputs"]
                for event in events
                if event.kind == "node_finished" and event.node_id == "source"
            ]
            assert unmade == ([["expensive"], []] if idempotent else [[]])
            static = await engine.run(
                Graph({key: node for key, node in graph.nodes.items() if key != "expansion"}),
                ["static"],
            )
            assert static.outputs["static"]["result"].resolve() == (51 if idempotent else 6)
            if idempotent:
                assert "source" in static.cached
            else:
                source_event = next(
                    event
                    for event in reversed(events)
                    if event.kind == "node_finished" and event.node_id == "source"
                )
                assert source_event.detail["unmadeOutputs"] == ["expensive"]
        finally:
            await worker.close()
            if service is not None:
                await stop_service(service)

    run_scenario(scenario())


@pytest.mark.parametrize("dynamic", [False, True])
def test_caller_and_region_bindings_select_only_needed_outputs(dynamic: bool) -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        worker = InProcessWorker(build_node_types(NODES), registry)
        events: list[EngineEvent] = []
        engine = Engine(
            schemas=build_schemas(NODES),
            worker=worker,
            registry=registry,
            cache=MemoryLRUCache(),
            on_event=events.append,
        )
        direct = await engine.run(
            Graph({"source": GraphNode("demand.components")}),
            ["source"],
            requested_outputs={"source": ["cheap"]},
        )
        assert {name: value.resolve() for name, value in direct.outputs["source"].items()} == {
            "cheap": 17
        }
        region = RegionNode(
            kind="repeat",
            body=Graph({"source": GraphNode("demand.components")}),
            ports={"item": TypeExpr.concrete(CORE_INT)},
            inputs={"item": [3, 5]},
            element_ports=("item",),
            outputs={
                "rates": RegionOutput(Link("source", "cheap")),
                "frames": RegionOutput(Link("source", "expensive")),
            },
        )
        nodes: dict[str, GraphNode | RegionNode] = {"region": region}
        if dynamic:
            nodes["expansion"] = GraphNode("demand.expand", {"first": 1})
        result = await engine.run(
            Graph(nodes),
            ["region"],
            requested_outputs={"region": ["rates"]},
            cache_enabled=False,
        )
        assert set(result.outputs["region"]) == {"rates"}
        children = list_children(result.outputs["region"]["rates"])
        assert children is not None
        assert [child.resolve() for child in children] == [17, 17]
        observations = [
            event.detail["unmadeOutputs"]
            for event in events
            if event.kind == "node_finished"
            and event.node_id is not None
            and event.node_id.startswith("region[")
        ]
        assert observations == [["expensive"], ["expensive"]]
        finished = next(event for event in events if event.kind == "region_finished")
        assert finished.detail["unmadeOutputs"] == ["frames"]
        if dynamic:
            for idempotent in (True, False):
                CountingComponents.calls = 0
                repeated = replace(
                    region,
                    body=Graph(
                        {
                            "source": GraphNode(
                                "demand.components" if idempotent else "demand.counting"
                            )
                        }
                    ),
                    outputs={
                        "rates": RegionOutput(Link("source", "cheap"), "last"),
                        "frames": RegionOutput(Link("source", "expensive"), "last"),
                    },
                )
                grown = await engine.run(
                    Graph(
                        {
                            "region": repeated,
                            "lazy": GraphNode(
                                "demand.lazy",
                                {
                                    "first": Link("region", "rates"),
                                    "second": Link("region", "frames"),
                                },
                            ),
                        }
                    ),
                    ["lazy"],
                    cache_enabled=False,
                )
                assert grown.outputs["lazy"]["result"].resolve() == (100 if idempotent else 168)
                assert grown.executed.count("region[0]/source") == (2 if idempotent else 1)
                assert grown.executed.count("region[1]/source") == (2 if idempotent else 1)
        await worker.close()

    run_scenario(scenario())


def test_concurrent_requests_coalesce_after_output_demand_grows() -> None:
    async def scenario() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        waiting = {name: asyncio.Event() for name in ("second", "third")}
        calls = 0

        class PausedComponents(Node):
            @classmethod
            def define_schema(cls) -> NodeSchema:
                return Components.define_schema()

            @classmethod
            async def execute(cls) -> Mapping[str, object]:
                nonlocal calls
                calls += 1
                if calls == 1:
                    entered.set()
                    await release.wait()
                return Components.execute()

        def observe(event: EngineEvent) -> None:
            if event.kind == "run_started" and event.run_id in waiting:
                waiting[event.run_id].set()

        registry = TypeRegistry()
        register_core_types(registry)
        worker = InProcessWorker(build_node_types([PausedComponents]), registry)
        engine = Engine(
            schemas=build_schemas([PausedComponents]),
            worker=worker,
            registry=registry,
            cache=MemoryLRUCache(),
            on_event=observe,
        )
        graph = Graph({"source": GraphNode("demand.components")})
        tasks = [
            asyncio.create_task(
                engine.run(graph, ["source"], requested_outputs={"source": ["cheap"]})
            )
        ]
        try:
            await entered.wait()
            for name in waiting:
                tasks.append(
                    asyncio.create_task(
                        engine.run(
                            graph,
                            ["source"],
                            run_id=name,
                            requested_outputs={"source": ["expensive"]},
                        )
                    )
                )
            await asyncio.gather(*(event.wait() for event in waiting.values()))
            release.set()
            results = await asyncio.gather(*tasks)
            assert results[0].outputs["source"]["cheap"].resolve() == 17
            assert [result.outputs["source"]["expensive"].resolve() for result in results[1:]] == [
                83,
                83,
            ]
            assert calls == 2
            replay = await engine.run(graph, ["source"])
            assert {name: value.resolve() for name, value in replay.outputs["source"].items()} == {
                "cheap": 17,
                "expensive": 83,
            }
            assert replay.executed == ()
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await worker.close()

    run_scenario(scenario())
