"""A pack can declare and execute caller-visible behavior through the public API."""

from __future__ import annotations

from collections.abc import Mapping

import dinkster_api.v1 as api
import pytest
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EngineEvent
from dinkster_graph import Graph, GraphNode, Link
from dinkster_schema import build_node_types, build_schemas
from dinkster_values import register_core_types
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario


def test_color_parser_through_v1() -> None:
    import numpy as np

    np.testing.assert_array_equal(
        api.parse_color("#12345678"), np.array([18, 52, 86, 120], dtype=np.float32) / 255
    )
    np.testing.assert_array_equal(api.parse_color("blue"), [0, 0, 1, 1])
    with pytest.raises(ValueError, match="color"):
        api.parse_color("#12345")


def test_remote_client_reads_host_cancellation_through_v1() -> None:
    from dinkster_workers.execution import ExecutionContext, use_execution_context

    assert api.current_execution_context() is None
    cancelled = False
    context = ExecutionContext(None, None, cancelled=lambda: cancelled)
    with use_execution_context(context):
        active = api.current_execution_context()
        assert active is not None
        assert active is context
        assert not active.cancelled()
        cancelled = True
        assert active.cancelled()
    assert api.current_execution_context() is None


class Celsius:
    """A pack-defined value type: nothing but a wrapped float."""

    def __init__(self, degrees: float) -> None:
        self.degrees = degrees


class ReadThermometer(api.Node):
    @classmethod
    def define_schema(cls) -> api.NodeSchema:
        return api.NodeSchema(
            node_type="weather.read",
            display_name="Read Thermometer",
            category="weather",
            body=(
                api.Input("degrees", api.TypeExpr.concrete(api.CORE_FLOAT)),
                api.Output("reading", api.TypeExpr.concrete("weather.celsius")),
                api.Output(
                    "warning",
                    api.TypeExpr.concrete(api.CORE_STRING),
                    optional=True,
                ),
            ),
        )

    @classmethod
    def execute(cls, *, degrees: float) -> Mapping[str, object]:
        api.report_progress(1, 2, text="reading")
        api.report_event("weather.station", {"sensor": "main"})
        api.report_progress(2, 2)
        warning: object = "heat" if degrees > 35.0 else api.AbsentOutput("all calm")
        return cls.outputs(reading=Celsius(degrees), warning=warning)


class DescribeReading(api.Node):
    @classmethod
    def define_schema(cls) -> api.NodeSchema:
        return api.NodeSchema(
            node_type="weather.describe",
            display_name="Describe Reading",
            category="weather",
            body=(
                api.Input("reading", api.TypeExpr.concrete("weather.celsius")),
                api.Group(
                    "marks",
                    value=api.Input("mark", api.TypeExpr.concrete(api.CORE_STRING)),
                    keys=api.Numbered(""),
                    grows="button",
                ),
                api.Output("text", api.TypeExpr.concrete(api.CORE_STRING)),
            ),
        )

    @classmethod
    def execute(cls, *, reading: Celsius, marks: api.Members[api.Item]) -> Mapping[str, object]:
        return {"text": f"{reading.degrees:.1f} C" + "".join(str(m.value) for m in marks)}


def register_weather_types(registry: api.TypeRegistry) -> None:
    def encode(obj: object) -> bytes:
        assert isinstance(obj, Celsius)
        return repr(obj.degrees).encode("ascii")

    registry.register(
        "weather.celsius",
        encode=encode,
        decode=lambda data: Celsius(float(data.decode("ascii"))),
    )


def test_pack_authored_through_the_door_runs() -> None:
    """Everything a basic pack needs - schema, custom codec'd type,
    reporting, deliberate absence - is reachable through v1 alone."""
    pack_nodes = [ReadThermometer, DescribeReading]

    registry = api.TypeRegistry()
    register_core_types(registry)
    register_weather_types(registry)

    events: list[EngineEvent] = []
    engine = Engine(
        schemas=build_schemas(pack_nodes),
        registry=registry,
        worker=InProcessWorker(build_node_types(pack_nodes), registry),
        cache=MemoryLRUCache(),
        on_event=events.append,
    )
    graph = Graph(
        nodes={
            "read": GraphNode("weather.read", {"degrees": 21.5}),
            "say": GraphNode(
                "weather.describe",
                {"reading": Link("read", "reading"), "marks.2": "!", "marks.1": "?"},
            ),
        }
    )
    result = run_scenario(engine.run(graph, ["read", "say"]))

    assert result.outputs["say"]["text"].resolve() == "21.5 C!?"
    reading = result.outputs["read"]["reading"]
    assert reading.type_id == "weather.celsius"
    warning = result.outputs["read"]["warning"]
    assert warning.type_id == "core.absent"

    reports = [e for e in events if e.kind == "node_event"]
    names = [e.detail["name"] for e in reports]
    assert api.PROGRESS_EVENT in names
    assert "weather.station" in names
