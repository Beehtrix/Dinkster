"""Automatic values: a field that declares ``automatic`` is worked out again
when a run is queued, the value used is recorded with the run, and a value
that cannot be worked out gives the field's default without blocking the run."""

from __future__ import annotations

import asyncio
import time
import wave
from collections.abc import Mapping, Sequence
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, cast

import av
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import AssetVault, LibraryStore
from dinkster_assets.model import AssetRef
from dinkster_assets.value import ASSET_TYPE, register_asset_type
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_engine.automatic import resolve_automatic, resolve_run_values
from dinkster_graph import Graph, GraphNode, Link, graph_to_wire
from dinkster_library import LibraryClient
from dinkster_schema import (
    Input,
    Node,
    NodeSchema,
    Output,
    TypeChoice,
    TypeExpr,
    build_node_types,
    build_schemas,
)
from dinkster_schema.body import Formula, Lookup, State, Upstream, lookup
from dinkster_schema.model import AssetWidget, NumberWidget
from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire
from dinkster_server import STATE_KEY, Principal, ServerLibrary, create_app
from dinkster_server.auth import StaticBearerAuthenticator
from dinkster_server.history import HistoryStore, record_from_job
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker
from PIL import Image

import dinkster.compose
from dinkster.compose import PackSpec, ServingComposer
from tests.async_scenarios import run_scenario

DEV_PACK = Path(__file__).resolve().parents[1] / "packages/dinkster-nodes-dev/dinkster-pack.toml"

INT = TypeExpr.concrete("INT")
FLOAT = TypeExpr.concrete("FLOAT")
STRING = TypeExpr.concrete("STRING")


@lookup
def source_rate(rate: float) -> float:
    return rate / 4


@lookup
def rate_name(rate: float) -> str:
    return str(rate)


class FrameRate(Node):
    received: list[float] = []

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.frame_rate",
            output_node=True,
            body=(
                Input("rate", FLOAT, default=48.0),
                Input("divisor", INT, default=2),
                Input("fps", FLOAT, default=24.0, automatic=Formula("rate / divisor")),
                Output("fps_out", FLOAT),
            ),
        )

    @classmethod
    def execute(cls, *, rate: float, divisor: int, fps: float) -> Mapping[str, object]:
        cls.received.append(fps)
        return cls.outputs(fps_out=fps)


class Number(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.number",
            body=(Input("value", FLOAT, default=1.0), Output("out", FLOAT)),
        )

    @classmethod
    def execute(cls, *, value: float) -> Mapping[str, object]:
        return cls.outputs(out=value)


class LookedUp(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.looked_up",
            output_node=True,
            body=(
                Input("rate", FLOAT, default=48.0),
                Input("fps", FLOAT, default=24.0, automatic=Lookup(source_rate, args=("rate",))),
                Output("fps_out", FLOAT),
            ),
        )

    @classmethod
    def execute(cls, *, rate: float, fps: float) -> Mapping[str, object]:
        return cls.outputs(fps_out=fps)


@lookup
def file_rate(video: AssetRef) -> float:
    return 30.0


class FromFile(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.from_file",
            output_node=True,
            body=(
                Input(
                    "video",
                    TypeExpr.concrete(ASSET_TYPE),
                    required=False,
                    widget=AssetWidget(accept=("video/mp4",)),
                ),
                Input("fps", FLOAT, default=24.0, automatic=Lookup(file_rate, args=("video",))),
                Output("fps_out", FLOAT),
            ),
        )

    @classmethod
    def execute(cls, *, fps: float, video: object = None) -> Mapping[str, object]:
        return cls.outputs(fps_out=fps)


class Unreadable(Node):
    """A lookup read back from the wire names an image socket, which the
    load check cannot type and a formula cannot read."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.unreadable",
            output_node=True,
            body=(
                Input("image", TypeExpr.concrete("IMAGE"), required=False),
                Input("fps", FLOAT, default=24.0, automatic=Lookup("pack.rate", args=("image",))),
                Output("fps_out", FLOAT),
            ),
        )

    @classmethod
    def execute(cls, *, fps: float, image: object = None) -> Mapping[str, object]:
        return cls.outputs(fps_out=fps)


class FileFacts(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.file_facts",
            output_node=True,
            body=(
                Input("file", TypeExpr.concrete(ASSET_TYPE), widget=AssetWidget()),
                Input("width", INT, default=-1, automatic=Formula("width(file)")),
                Input("frames", INT, default=-1, automatic=Formula("frames(file)")),
                Input("fps", FLOAT, default=-1.0, automatic=Formula("fps(file)")),
                Input("duration", FLOAT, default=-1.0, automatic=Formula("duration(file)")),
                Output("width_out", INT),
            ),
        )

    @classmethod
    def execute(
        cls, *, file: AssetRef, width: int, frames: int, fps: float, duration: float
    ) -> Mapping[str, object]:
        return cls.outputs(width_out=width)


class SettingsText(Node):
    received: list[object] = []

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.settings_text",
            output_node=True,
            body=(
                Input("value", FLOAT, default=1.0),
                Input("prompt", STRING, required=False, automatic=Upstream("value", "prompt")),
                Output("out", FLOAT),
            ),
        )

    @classmethod
    def execute(cls, *, value: float, prompt: str | None = None) -> Mapping[str, object]:
        cls.received.append(prompt)
        return cls.outputs(out=value)


NODES = [FrameRate, Number, LookedUp, FromFile, Unreadable, FileFacts, SettingsText]
SCHEMAS = build_schemas(NODES)


def make_engine(on_event: object = None) -> Engine:
    registry = TypeRegistry()
    register_core_types(registry)
    register_asset_type(registry)
    return Engine(
        schemas=SCHEMAS,
        registry=registry,
        worker=InProcessWorker(build_node_types(NODES), registry),
        cache=MemoryLRUCache(),
        on_event=on_event,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            lambda: (Input("fps", FLOAT, automatic=Formula("1.0")),),
            "automatic needs a default",
        ),
        (
            lambda: (
                Input("image", TypeExpr.concrete("IMAGE"), default=1, automatic=Formula("1")),
            ),
            "automatic needs a whole number, decimal number, text, choice or yes or no field",
        ),
        (
            lambda: (
                State("view", FLOAT, default=1.0, part_of_run=False),
                Input("fps", FLOAT, default=1.0, automatic=Formula("view * 2")),
            ),
            "a State with part_of_run=False",
        ),
        (
            lambda: (
                Input("note", FLOAT, default=1.0, pin=False, sent=False),
                Input("fps", FLOAT, default=1.0, automatic=Formula("note * 2")),
            ),
            "a field with sent=False",
        ),
        (
            lambda: (
                Input("note", FLOAT, default=1.0, pin=False, sent=False),
                Input("fps", FLOAT, default=1.0, automatic=Lookup(source_rate, args=("note",))),
            ),
            r"reads 'note', which is not part of a run \(a State with part_of_run=False or a "
            r"field with sent=False\)",
        ),
        (
            lambda: (
                Input("rate", FLOAT, default=1.0),
                Input("fps", FLOAT, default=1.0, automatic=Lookup(rate_name, args=("rate",))),
            ),
            "answers str where float or int is used",
        ),
        (
            lambda: (
                Input("a", FLOAT, default=1.0, automatic=Formula("b + 1")),
                Input("b", FLOAT, default=1.0, automatic=Formula("a * 2")),
            ),
            r"automatic fields read each other \(a -> b -> a\)",
        ),
        (
            lambda: (Input("a", FLOAT, default=1.0, automatic=Formula("a + 1")),),
            r"automatic fields read each other \(a -> a\)",
        ),
        (
            lambda: (Input("min", FLOAT, default=1.0, automatic=Formula("min(min, 1)")),),
            r"automatic fields read each other \(min -> min\)",
        ),
        (
            lambda: (
                Input("image", TypeExpr.concrete("IMAGE")),
                Input("seed", INT, default=0, required=False, automatic=Upstream("image", "seed")),
            ),
            "an Upstream automatic needs an optional field with no default",
        ),
        (
            lambda: (
                Input("image", TypeExpr.concrete("IMAGE")),
                Input("seed", INT, automatic=Upstream("image", "seed")),
            ),
            "an Upstream automatic needs an optional field with no default",
        ),
        (
            lambda: (
                Input("image", TypeExpr.concrete("IMAGE")),
                Input("cfg", INT, required=False, automatic=Upstream("image", "cfg")),
            ),
            "the cfg setting needs a decimal number field, not INT",
        ),
        (
            lambda: (Input("seed", INT, required=False, automatic=Upstream("image", "seed")),),
            "Upstream input 'image' names no input",
        ),
        (
            lambda: (
                Input("image", TypeExpr.concrete("IMAGE")),
                Input("width", INT, required=False, automatic=Upstream("image", "width")),  # type: ignore[arg-type]
            ),
            "Upstream setting is one of prompt, negative_prompt, seed",
        ),
    ],
)
def test_a_pack_with_an_automatic_field_it_cannot_hold_is_refused(
    rows: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        NodeSchema("test.refused", body=rows())  # type: ignore[operator]


def test_an_upstream_automatic_round_trips_the_wire_and_joins_no_signature() -> None:
    def schema(automatic: Upstream | None) -> NodeSchema:
        return NodeSchema(
            "test.settings",
            body=(
                # A type-choice pin, as on a saver taking one image or many.
                TypeChoice("image", type=TypeExpr.concrete("IMAGE")),
                Input("model", TypeExpr.concrete(ASSET_TYPE), required=False, automatic=automatic),
            ),
        )

    upstream = schema(Upstream("image", "model"))
    wire = schema_to_wire(upstream)
    rows = cast("list[dict[str, Any]]", wire["body"])
    assert rows[1]["automatic"] == {"upstream": "model", "input": "image"}
    assert schema_from_wire(wire) == upstream
    assert schema_signature(upstream) == schema_signature(schema(None))


def _submit(graph: Graph, job_id: str, targets: Sequence[str] = ("n",)) -> dict[str, object]:
    return {
        "clientId": "c",
        "jobId": job_id,
        "graph": graph_to_wire(graph),
        "targets": list(targets),
    }


async def _finished(client: TestClient, job_id: str) -> dict[str, object]:
    async with asyncio.timeout(10):
        while True:
            job = await (await client.get(f"/api/jobs/c/{job_id}")).json()
            if job["state"] in ("completed", "failed", "cancelled"):
                return job
            await asyncio.sleep(0.01)


def test_a_queued_run_uses_records_and_caches_the_worked_out_value(tmp_path: Path) -> None:
    async def scenario() -> None:
        FrameRate.received.clear()
        async with TestClient(TestServer(create_app(make_engine, SCHEMAS))) as client:
            first = GraphNode("test.frame_rate", {"rate": 60.0})
            response = await client.post("/api/jobs", json=_submit(Graph({"n": first}), "1"))
            assert response.status == 202, await response.text()
            job = await _finished(client, "1")
            assert job["state"] == "completed", job
            assert job["automaticValues"] == [
                {"nodeId": "n", "inputId": "fps", "value": 30.0, "source": "worked-out"}
            ]
            assert FrameRate.received == [30.0]

            # The same worked-out value is served from the cache.
            await client.post("/api/jobs", json=_submit(Graph({"n": first}), "2"))
            assert (await _finished(client, "2"))["state"] == "completed"
            assert FrameRate.received == [30.0]

            # A changed worked-out value runs the node again.
            changed = GraphNode("test.frame_rate", {"rate": 80.0})
            await client.post("/api/jobs", json=_submit(Graph({"n": changed}), "3"))
            assert (await _finished(client, "3"))["automaticValues"] == [
                {"nodeId": "n", "inputId": "fps", "value": 40.0, "source": "worked-out"}
            ]
            assert FrameRate.received == [30.0, 40.0]

            # A sent value is the value; nothing is worked out.
            fixed = GraphNode("test.frame_rate", {"rate": 80.0, "fps": 12.0})
            await client.post("/api/jobs", json=_submit(Graph({"n": fixed}), "4"))
            assert "automaticValues" not in await _finished(client, "4")
            assert FrameRate.received == [30.0, 40.0, 12.0]

            job = client.app[STATE_KEY].queue.get("c", "3")
            assert job is not None
            with LibraryClient(tmp_path / "library") as helper:
                store = HistoryStore(helper, accepted_path=tmp_path / "engine" / "accepted.sqlite")
                store.put(record_from_job(job))
                kept = store.get(job.scope, job.run_id)
                assert kept is not None
                assert kept.to_wire()["automaticValues"] == [
                    {"nodeId": "n", "inputId": "fps", "value": 40.0, "source": "worked-out"}
                ]

    run_scenario(scenario())


def test_a_value_that_cannot_be_worked_out_runs_with_the_default() -> None:
    async def scenario() -> None:
        FrameRate.received.clear()
        async with TestClient(TestServer(create_app(make_engine, SCHEMAS))) as client:
            failing = Graph({"n": GraphNode("test.frame_rate", {"divisor": 0})})
            await client.post("/api/jobs", json=_submit(failing, "1"))
            job = await _finished(client, "1")
            assert job["state"] == "completed", job
            assert job["automaticValues"] == [
                {
                    "nodeId": "n",
                    "inputId": "fps",
                    "value": 24.0,
                    "source": "default",
                    "reason": "failed",
                }
            ]
            wired = Graph(
                {
                    "v": GraphNode("test.number", {"value": 90.0}),
                    "n": GraphNode("test.frame_rate", {"rate": Link("v", "out")}),
                }
            )
            await client.post("/api/jobs", json=_submit(wired, "2"))
            job = await _finished(client, "2")
            assert job["automaticValues"][0]["reason"] == "unknown"  # type: ignore[index]
            assert FrameRate.received == [24.0, 24.0]

    run_scenario(scenario())


def test_an_upstream_field_is_absent_unless_a_value_is_sent() -> None:
    async def scenario() -> None:
        SettingsText.received.clear()
        async with TestClient(TestServer(create_app(make_engine, SCHEMAS))) as client:
            empty = Graph({"n": GraphNode("test.settings_text", {})})
            await client.post("/api/jobs", json=_submit(empty, "1"))
            job = await _finished(client, "1")
            assert job["state"] == "completed", job
            assert "automaticValues" not in job
            sent = Graph({"n": GraphNode("test.settings_text", {"prompt": "a cat"})})
            await client.post("/api/jobs", json=_submit(sent, "2"))
            job = await _finished(client, "2")
            assert job["state"] == "completed", job
            assert "automaticValues" not in job
            assert SettingsText.received == [None, "a cat"]

    run_scenario(scenario())


def test_declared_list_counts_drive_rules_and_automatic_values_without_source_execution() -> None:
    from dinkster_graph import (
        RegionNode,
        RegionOutput,
        graph_from_wire,
        migrate_node_replacements,
        snapshot_graph,
        validate,
    )
    from dinkster_graph.counts import ListCounts
    from dinkster_schema import (
        Choice,
        Count,
        Group,
        MappingSource,
        Numbered,
        Option,
        OutputListCount,
        ReplacementCase,
        ReplacementRule,
        Rule,
    )

    items = TypeExpr.list_of(INT)
    schemas = {
        "counted": NodeSchema(
            "counted",
            body=(Input("size", INT, default=3), Output("out", items, list_count=Formula("size"))),
        ),
        "limited_count": NodeSchema(
            "limited_count",
            body=(
                Input("size", INT, default=3, widget=NumberWidget(min=2, max=3)),
                Output("out", items, list_count=Formula("size")),
            ),
        ),
        "unknown": NodeSchema("unknown", body=(Output("out", items),)),
        "scalar": NodeSchema("scalar", body=(Output("out", INT),)),
        "grown": NodeSchema(
            "grown",
            body=(
                Input("items", items),
                Group(
                    "parts",
                    value=Input("part", INT, default=1),
                    keys=Numbered("part"),
                    grows=Count(Formula("list_count(items)")),
                ),
                Output("out", items, list_count=OutputListCount("part", group="parts")),
            ),
        ),
        "join": NodeSchema(
            "join",
            body=(
                Group(
                    "parts",
                    value=Input("part", TypeExpr.variable("T"), accepts_list=True),
                    keys=Numbered("part"),
                    min_members=1,
                    optional_after_minimum=True,
                ),
                Output("out", items, list_count=OutputListCount("part", group="parts")),
            ),
        ),
        "forward": NodeSchema(
            "forward",
            body=(Input("items", items), Output("out", items, list_count=OutputListCount("items"))),
        ),
        "formula_forward": NodeSchema(
            "formula_forward",
            body=(
                Input("items", items),
                Output("out", items, list_count=Formula("list_count(items)")),
            ),
        ),
        "file_estimate": NodeSchema(
            "file_estimate",
            body=(
                Input("video", TypeExpr.asset_of(TypeExpr.concrete("IMAGE")), required=False),
                Output(
                    "out", items, list_count=Formula("frames(video) if known(frames(video)) else 0")
                ),
            ),
        ),
        "member_count": NodeSchema(
            "member_count",
            body=(
                Group(
                    "entries",
                    keys=Numbered("entry"),
                    member=(
                        Input("size", INT, default=2),
                        Output("out", items, list_count=Formula("size")),
                    ),
                ),
            ),
        ),
        "read": NodeSchema(
            "read",
            output_node=True,
            body=(
                Input("items", items),
                Input("count", INT, default=91, automatic=Formula("list_count(items)")),
                Input(
                    "index",
                    INT,
                    default=0,
                    widget=NumberWidget(max=Formula("list_count(items) - 1")),
                ),
            ),
            validate=(Rule(Formula("list_count(items) > 0"), "Empty list", severity="warning"),),
        ),
    }

    async def scenario() -> None:
        for size, expected in ((0, 0), (3, 3), (None, 91)):
            graph = Graph(
                {
                    "source": GraphNode("unknown")
                    if size is None
                    else GraphNode("counted", {"size": size}),
                    "forward": GraphNode("forward", {"items": Link("source", "out")}),
                    "formula": GraphNode("formula_forward", {"items": Link("forward", "out")}),
                    "read": GraphNode("read", {"items": Link("formula", "out")}),
                }
            )
            assert [
                (d.node_id, d.message)
                for d in validate(graph, schemas, ["read"])
                if d.code == "rule-failed"
            ] == ([("read", "read: Empty list")] if size == 0 else [])
            resolved, automatic, _ = await resolve_run_values(graph, ["read"], schemas)
            assert resolved.nodes["read"].inputs["count"] == expected
            assert [(record.value, record.worked_out) for record in automatic] == [
                (expected, size is not None)
            ]

        for size, expected in ((0, 0), (3, 3), (None, 91)):
            graph = Graph(
                {
                    "source": GraphNode("unknown")
                    if size is None
                    else GraphNode("counted", {"size": size}),
                    "grown": GraphNode("grown", {"items": Link("source", "out")}),
                    "read": GraphNode("read", {"items": Link("grown", "out"), "index": 9}),
                }
            )
            resolved, _, _ = await resolve_run_values(graph, ["read"], schemas)
            assert resolved.nodes["read"].inputs["count"] == expected
            assert resolved.nodes["read"].inputs["index"] == (9 if size is None else size - 1)

        for source, expected in (
            (GraphNode("counted", {"size": 3}), 4),
            (GraphNode("unknown"), 91),
        ):
            graph = Graph(
                {
                    "source": source,
                    "scalar": GraphNode("scalar"),
                    "join": GraphNode(
                        "join",
                        {
                            "parts.part1": Link("source", "out"),
                            "parts.part2": Link("scalar", "out"),
                        },
                        output_members={"parts": ("part1", "part2", "part3")},
                    ),
                    "read": GraphNode("read", {"items": Link("join", "out")}),
                }
            )
            resolved, _, _ = await resolve_run_values(graph, ["read"], schemas)
            assert resolved.nodes["read"].inputs["count"] == expected

        for value, expected in (([], 0), ([7, 2], 2)):
            graph = Graph({"read": GraphNode("read", {"items": value})})
            resolved, _, _ = await resolve_run_values(graph, ["read"], schemas)
            assert resolved.nodes["read"].inputs["count"] == expected

        for source, port, expected in (
            (GraphNode("file_estimate"), "out", 91),
            (GraphNode("member_count", {"entries.entry1.size": 5}), "entries.entry1.out", 5),
        ):
            graph = Graph(
                {
                    "source": source,
                    "read": GraphNode("read", {"items": Link("source", port), "index": 8}),
                }
            )
            resolved, _, corrected = await resolve_run_values(graph, ["read"], schemas)
            assert resolved.nodes["read"].inputs["count"] == expected
            assert resolved.nodes["read"].inputs["index"] == (4 if expected == 5 else 8)
            assert [record.value for record in corrected] == ([4] if expected == 5 else [])

        for size, expected in ((10, 3), (1, 2)):
            for forwarding in (None, "forward", "formula_forward", "grown"):
                nodes = {
                    "read": GraphNode("read", {"items": Link("source", "out"), "index": 9}),
                    "source": GraphNode("limited_count", {"size": size}),
                }
                if forwarding is not None:
                    nodes["forward"] = GraphNode(forwarding, {"items": Link("source", "out")})
                    nodes["read"] = GraphNode("read", {"items": Link("forward", "out"), "index": 9})
                resolved, _, corrected = await resolve_run_values(Graph(nodes), ["read"], schemas)
                assert resolved.nodes["source"].inputs["size"] == expected
                assert resolved.nodes["read"].inputs["index"] == expected - 1
                assert resolved.nodes["read"].inputs["count"] == expected
                assert {
                    (record.node_id, record.input_id, record.value) for record in corrected
                } == {
                    ("source", "size", expected),
                    ("read", "index", expected - 1),
                }

        for initial, settled in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (2, 2)):
            part = 2 if 2 in (initial, settled) else 1
            for count, offset in (
                (3, 0),
                (Formula("3"), 0),
                (Formula("width"), 0),
                (Formula("width + index()"), part - 1),
            ):
                for nested, value_group in (
                    (False, False),
                    (False, True),
                    (True, False),
                    (True, True),
                ):
                    body = (
                        Input("size", INT, widget=NumberWidget(min=settled, max=settled)),
                        Input("limit", INT, widget=NumberWidget(max=3)),
                        Input("width", INT, widget=NumberWidget(max=Formula("limit"))),
                        Group(
                            "parts",
                            keys=Numbered("part"),
                            grows=Count(Formula("size")),
                            value=Output("out", items, list_count=count) if value_group else None,
                            member=None
                            if value_group
                            else (Output("out", items, list_count=count),),
                        ),
                    )
                    prefix = "outer.part2." if nested else ""
                    schema = NodeSchema(
                        "membership",
                        body=(Group("outer", keys=Numbered("part"), member=body),)
                        if nested
                        else body,
                    )
                    resolved, _, corrected = await resolve_run_values(
                        Graph(
                            {
                                "source": GraphNode(
                                    "membership",
                                    {
                                        prefix + "size": initial,
                                        prefix + "limit": 10,
                                        prefix + "width": 10,
                                    },
                                ),
                                "read": GraphNode(
                                    "read",
                                    {
                                        "items": Link(
                                            "source",
                                            prefix
                                            + f"parts.part{part}"
                                            + ("" if value_group else ".out"),
                                        ),
                                        "index": 9,
                                    },
                                ),
                            }
                        ),
                        ["read"],
                        schemas | {"membership": schema},
                    )
                    assert resolved.nodes["source"].inputs[prefix + "size"] == settled
                    assert resolved.nodes["read"].inputs["count"] == (3 + offset if settled else 91)
                    assert resolved.nodes["read"].inputs["index"] == (2 + offset if settled else 9)
                    assert [record.value for record in corrected if record.node_id == "read"] == (
                        [2 + offset] if settled else []
                    )

        conditional = NodeSchema(
            "conditional",
            body=(
                Input("selector", INT, widget=NumberWidget(max=0)),
                Input("a", INT),
                Input("b", INT, widget=NumberWidget(max=Formula("limit"))),
                Input("limit", INT, widget=NumberWidget(max=2)),
                Output("out", items, list_count=Formula("a if selector > 0 else b")),
            ),
        )
        for initial in (1, 3):
            graph = Graph(
                {
                    "source": GraphNode(
                        "conditional", {"selector": 1, "a": initial, "b": 10, "limit": 10}
                    ),
                    "read": GraphNode("read", {"items": Link("source", "out"), "index": 9}),
                }
            )
            resolved, _, corrected = await resolve_run_values(
                graph, ["read"], schemas | {"conditional": conditional}
            )
            assert resolved.nodes["source"].inputs["b"] == 2
            assert resolved.nodes["read"].inputs["index"] == 1
            assert resolved.nodes["read"].inputs["count"] == 2
            assert [record.value for record in corrected if record.node_id == "read"] == [1]

        for unrelated in (False, True):
            schema = NodeSchema(
                "local",
                output_node=True,
                body=(
                    Input("items", items),
                    Input("size", INT, widget=NumberWidget(max=Formula("list_count(items)"))),
                    *(
                        (
                            Group(
                                "parts",
                                value=Input("part", INT, default=1),
                                keys=Numbered("part"),
                                grows=Count(Formula("size")),
                            ),
                        )
                        if unrelated
                        else ()
                    ),
                ),
            )
            resolved, _, corrected = await resolve_run_values(
                Graph({"n": GraphNode("local", {"items": [1, 2], "size": 10})}),
                ["n"],
                {"local": schema},
            )
            assert resolved.nodes["n"].inputs["size"] == 2
            assert [record.value for record in corrected] == [2]

        for automatic, expected, fallback_value, lookup_value in (
            (Formula("0"), 0, 0, 0),
            (Formula("3"), 3, 3, 3),
            (Formula("seed + 1"), 3, 3, 3),
            (Formula("missing if known(missing) else 3"), None, 7, 0),
            (Formula("frames(video)"), None, 5, 5),
            (Lookup("pack.count_items"), None, 7, 0),
        ):
            schema = NodeSchema(
                "automatic_count",
                body=(
                    Input("seed", INT, default=2, widget=NumberWidget(max=2)),
                    Input("missing", INT, default=7, automatic=Lookup("pack.count_items")),
                    Input("video", TypeExpr.asset_of(TypeExpr.concrete("IMAGE")), required=False),
                    Input("size", INT, default=7, automatic=automatic),
                    Output("out", items, list_count=Formula("size")),
                ),
            )

            async def lookup(_node_type: str, _function: str, _args: Sequence[object]) -> object:
                return 0

            for call in (None, lookup):
                resolved, _, corrected = await resolve_run_values(
                    Graph(
                        {
                            "source": GraphNode(
                                "automatic_count",
                                {"seed": 10, "video": {"digest": "counted-file", "name": "a.mp4"}},
                            ),
                            "read": GraphNode("read", {"items": Link("source", "out"), "index": 9}),
                        }
                    ),
                    ["read"],
                    schemas | {"automatic_count": schema},
                    call_lookup=call,
                    file_facts={"counted-file": {"frames": 5}},
                )
                assert resolved.nodes["source"].inputs["size"] == (
                    fallback_value if call is None else lookup_value
                )
                assert resolved.nodes["read"].inputs["index"] == (
                    9 if expected is None else expected - 1
                )
                assert resolved.nodes["read"].inputs["count"] == (
                    91 if expected is None else expected
                )
                assert [record.value for record in corrected if record.node_id == "read"] == (
                    [] if expected is None else [expected - 1]
                )
                for final in (snapshot_graph(resolved), graph_from_wire(graph_to_wire(resolved))):
                    final_schemas = schemas | {"automatic_count": schema}
                    assert ListCounts(final, final_schemas).input("read", "items") == expected
                    assert [
                        d.message
                        for d in validate(final, final_schemas, ["read"])
                        if d.code == "rule-failed"
                    ] == (["read: Empty list"] if expected == 0 else [])
                for keep_automatic in (True, False):
                    successor = NodeSchema(
                        "successor",
                        body=schema.body
                        if keep_automatic
                        else (
                            Input("amount", INT, default=2),
                            Input("derived", INT, default=4, automatic=Formula("amount + 1")),
                            Output("out", items, list_count=Formula("derived")),
                        ),
                        replacements=(
                            ReplacementRule(
                                from_type="automatic_count",
                                cases=(
                                    ReplacementCase.build(
                                        "successor",
                                        inputs={
                                            key: MappingSource.copy(key)
                                            for key in ("seed", "missing", "video", "size")
                                        }
                                        if keep_automatic
                                        else {"amount": MappingSource.copy("size")},
                                        outputs={"out": "out"},
                                    ),
                                ),
                            ),
                        ),
                    )
                    final_schemas = schemas | {"successor": successor}
                    migrated = migrate_node_replacements(resolved, final_schemas)
                    assert ListCounts(migrated, final_schemas).input("read", "items") == (
                        expected if keep_automatic else None
                    )

        for automatic, explicit, expected in (
            (True, False, None),
            (False, False, 7),
            (True, True, 4),
        ):
            successor = NodeSchema(
                "selected",
                body=(
                    Choice(
                        "mode",
                        options=(
                            Option(
                                "a",
                                rows=(
                                    Input(
                                        "size",
                                        INT,
                                        default=7,
                                        automatic=Lookup("pack.size") if automatic else None,
                                    ),
                                    Output("out", items, list_count=Formula("size")),
                                ),
                            ),
                        ),
                    ),
                ),
                replacements=(
                    ReplacementRule(
                        from_type="retired",
                        cases=(
                            ReplacementCase.build(
                                "selected",
                                inputs={"mode.size": MappingSource.constant(4)} if explicit else {},
                                slot_variants={"mode": "a"},
                                outputs={"mode.out": "out"},
                            ),
                        ),
                    ),
                ),
            )
            final_schemas = schemas | {"selected": successor}
            migrated = migrate_node_replacements(
                Graph(
                    {
                        "source": GraphNode("retired"),
                        "read": GraphNode("read", {"items": Link("source", "out")}),
                    }
                ),
                final_schemas,
            )
            assert ListCounts(migrated, final_schemas).input("read", "items") == expected

        for binding, left, right, iterations in (
            ("zip", [], [], 0),
            ("zip", [2, 7, 9], [4, 5, 6], 3),
            ("cross", [2, 7], [4, 5, 6], 6),
            ("broadcast", [2], [4, 5, 6], 3),
        ):
            for mode, source, expected in (
                ("gather", GraphNode("scalar"), iterations),
                ("flatten", GraphNode("counted", {"size": 2}), iterations * 2),
                ("flatten", GraphNode("limited_count", {"size": 10}), iterations * 3),
                ("last", GraphNode("counted", {"size": 2}), 2 if iterations else 91),
                ("flatten", GraphNode("unknown"), 91 if iterations else 0),
            ):
                region = RegionNode(
                    "repeat",
                    Graph({"source": source}),
                    ports={"left": INT, "right": INT},
                    inputs={"left": left, "right": right},
                    element_ports=("left", "right"),
                    binding=cast("Literal['zip', 'cross', 'broadcast']", binding),
                    outputs={
                        "out": RegionOutput(
                            Link("source", "out"),
                            mode=cast("Literal['gather', 'flatten', 'last']", mode),
                        )
                    },
                )
                graph = Graph(
                    {
                        "region": region,
                        "read": GraphNode("read", {"items": Link("region", "out"), "index": 99}),
                    }
                )
                resolved, _, _ = await resolve_run_values(graph, ["read"], schemas)
                assert resolved.nodes["read"].inputs["count"] == expected, (binding, mode)
                assert resolved.nodes["read"].inputs["index"] == (
                    99 if expected == 91 else expected - 1
                ), (binding, mode)

        for source_type, expected in (("counted", 3), ("counted", 0), ("unknown", 91)):
            inner = RegionNode(
                "repeat",
                Graph({"read": GraphNode("read", {"items": Link("$region", "items")})}),
                ports={"value": INT, "items": items},
                inputs={"value": [2], "items": Link("$region", "items")},
                element_ports=("value",),
            )
            graph = Graph(
                {
                    "source": GraphNode(
                        source_type, {"size": expected} if source_type == "counted" else {}
                    ),
                    "region": RegionNode(
                        "repeat",
                        Graph({"inner": inner}),
                        ports={"value": INT, "items": items},
                        inputs={"value": [2, 7], "items": Link("source", "out")},
                        element_ports=("value",),
                    ),
                }
            )
            assert [(d.severity, d.message) for d in validate(graph, schemas, ["region"])] == (
                [("warning", "read: Empty list")] if expected == 0 else []
            )
            resolved, _, _ = await resolve_run_values(graph, ["region"], schemas)
            region = cast("RegionNode", resolved.nodes["region"])
            inner = cast("RegionNode", region.body.nodes["inner"])
            assert inner.body.nodes["read"].inputs["count"] == expected

        until_schemas = schemas | {
            "stop": NodeSchema(
                "stop",
                body=(*schemas["read"].body, Output("stop", TypeExpr.concrete("BOOLEAN"))),
            )
        }
        graph = Graph(
            {
                "source": GraphNode("counted", {"size": 3}),
                "region": RegionNode(
                    "repeat",
                    Graph(
                        {
                            "stop": GraphNode(
                                "stop", {"items": Link("$region", "items"), "index": 9}
                            ),
                            "unused": GraphNode("stop", {"items": [1], "index": 9}),
                        }
                    ),
                    ports={"times": INT, "items": items},
                    inputs={"times": 2, "items": Link("source", "out")},
                    count_port="times",
                    until_source=Link("stop", "stop"),
                    outputs={"rounds": RegionOutput(Link("$region", "index"))},
                ),
            }
        )
        resolved, _, _ = await resolve_run_values(graph, ["region"], until_schemas)
        body = cast("RegionNode", resolved.nodes["region"]).body
        assert body.nodes["stop"].inputs["count"] == 3
        assert body.nodes["stop"].inputs["index"] == 2
        assert body.nodes["unused"].inputs == {"items": [1], "index": 9}

        optional_schemas = schemas | {
            "optional": NodeSchema("optional", body=(Output("out", items, optional=True),)),
            "optional_scalar": NodeSchema(
                "optional_scalar", body=(Output("out", INT, optional=True),)
            ),
        }
        for mode in ("gather", "compact", "flatten", "last"):
            for values in ([], [2, 7]):
                region = RegionNode(
                    "repeat",
                    Graph(
                        {
                            "source": GraphNode(
                                "optional_scalar" if mode in ("gather", "compact") else "optional"
                            )
                        }
                    ),
                    ports={"value": INT},
                    inputs={"value": values},
                    element_ports=("value",),
                    outputs={
                        "out": RegionOutput(
                            Link("source", "out"),
                            mode=cast("Literal['gather', 'compact', 'flatten', 'last']", mode),
                        )
                    },
                )
                graph = Graph(
                    {
                        "region": region,
                        "read": GraphNode("read", {"items": Link("region", "out")}),
                    }
                )
                resolved, _, _ = await resolve_run_values(graph, ["read"], optional_schemas)
                expected = 0 if not values and mode != "last" else 91
                assert resolved.nodes["read"].inputs["count"] == expected

        chain = {"source": GraphNode("counted", {"size": 3})}
        previous = "source"
        for index in range(150):
            name = f"forward{index}"
            chain[name] = GraphNode("formula_forward", {"items": Link(previous, "out")})
            previous = name
        chain["read"] = GraphNode("read", {"items": Link(previous, "out"), "index": 9})
        resolved, _, _ = await resolve_run_values(Graph(chain), ["read"], schemas)
        assert resolved.nodes["read"].inputs["count"] == 3
        assert resolved.nodes["read"].inputs["index"] == 2

        graph = Graph(
            {
                "a": GraphNode("forward", {"items": Link("b", "out")}),
                "b": GraphNode("forward", {"items": Link("a", "out")}),
                "read": GraphNode("read", {"items": Link("a", "out")}),
            }
        )
        assert not [d for d in validate(graph, schemas, ["read"]) if d.code == "rule-failed"]
        resolved, _, _ = await resolve_run_values(graph, ["read"], schemas)
        assert resolved.nodes["read"].inputs["count"] == 91

    run_scenario(scenario())


def test_run_selected_output_membership_does_not_supply_workflow_counts() -> None:
    from dinkster_graph import graph_from_wire, snapshot_graph, validate
    from dinkster_graph.counts import ListCounts
    from dinkster_schema import Choice, Count, Group, Numbered, Option, Rule

    items = TypeExpr.list_of(INT)

    async def scenario() -> None:
        for automatic, authored, expected in (
            (Lookup("pack.size"), False, 91),
            (Lookup("pack.size"), True, 3),
            (Formula("1"), False, 3),
        ):
            schemas = {
                "source": NodeSchema(
                    "source",
                    body=(
                        Input("size", INT, default=1, automatic=automatic),
                        Group(
                            "parts",
                            keys=Numbered("part"),
                            grows=Count(Formula("size")),
                            member=(Output("out", items, list_count=3),),
                        ),
                        Group(
                            "values",
                            keys=Numbered("part"),
                            grows=Count(Formula("size")),
                            value=Output("out", items, list_count=3),
                        ),
                        Choice(
                            "mode",
                            options=(
                                Option(
                                    "on",
                                    rows=(
                                        Input("width", INT, default=3),
                                        Input("payload", items, default=[2, 5, 9]),
                                        Group(
                                            "slots",
                                            keys=Numbered("slot"),
                                            member=(Input("value", INT),),
                                        ),
                                        Group(
                                            "vacant",
                                            keys=Numbered("slot"),
                                            member=(Input("value", INT),),
                                        ),
                                        Choice(
                                            "inner",
                                            options=(Option("yes"),),
                                            leader=Formula("'yes'"),
                                        ),
                                        Output("out", items, list_count=3),
                                    ),
                                ),
                            ),
                            leader=Formula("'on' if size else 'off'"),
                        ),
                        Output("selected", items, list_count=Formula("3 if mode == 'on' else 2")),
                        Output("selected_field", items, list_count=Formula("mode.width")),
                        Output("selected_group", items, list_count=Formula("len(mode.slots)")),
                        Output("selected_keys", items, list_count=Formula("len(keys(mode.slots))")),
                        Output(
                            "selected_empty", items, list_count=Formula("len(mode.vacant.value)")
                        ),
                        Output(
                            "selected_fact", items, list_count=Formula("list_count(mode.payload)")
                        ),
                        Output(
                            "selected_inner",
                            items,
                            list_count=Formula("3 if mode.inner == 'yes' else 2"),
                        ),
                        Output("empty", items, list_count=Formula("0 if mode == 'on' else 3")),
                    ),
                ),
                "reader": NodeSchema(
                    "reader",
                    body=(
                        Input("items", items),
                        Input("count", INT, default=91, automatic=Formula("list_count(items)")),
                        Input(
                            "index", INT, widget=NumberWidget(max=Formula("list_count(items) - 1"))
                        ),
                    ),
                    validate=(Rule(Formula("list_count(items) > 0"), "Empty list"),),
                ),
            }

            async def lookup(*_args: object) -> object:
                return 1

            for port in (
                "parts.part1.out",
                "values.part1",
                "mode.out",
                "selected",
                "selected_field",
                "selected_group",
                "selected_keys",
                "selected_empty",
                "selected_fact",
                "selected_inner",
                "empty",
            ):
                count = 0 if port in ("empty", "selected_empty") and expected != 91 else expected
                graph = Graph(
                    {
                        "source": GraphNode(
                            "source",
                            {"size": 1} if authored else {},
                            output_members={"mode.slots": ("slot1", "slot2", "slot3")},
                        ),
                        "read": GraphNode("reader", {"items": Link("source", port), "index": 9}),
                    }
                )
                for final in (graph, snapshot_graph(graph), graph_from_wire(graph_to_wire(graph))):
                    assert ListCounts(final, schemas).input("read", "items") == (
                        None if count == 91 else count
                    )
                    assert bool(
                        [d for d in validate(final, schemas, ["read"]) if d.code == "rule-failed"]
                    ) == (count == 0)
                    resolved, _, _ = await resolve_run_values(
                        final, ["read"], schemas, call_lookup=lookup
                    )
                    assert resolved.nodes["read"].inputs["count"] == count
                    assert resolved.nodes["read"].inputs["index"] == (2 if count == 3 else 9)
                    for replay in (
                        snapshot_graph(resolved),
                        graph_from_wire(graph_to_wire(resolved)),
                    ):
                        prepared, _, _ = await resolve_run_values(replay, ["read"], schemas)
                        assert prepared.nodes["read"].inputs["count"] == count
                    assert final == graph

    run_scenario(scenario())


@pytest.mark.parametrize("payload", ([], [2, 5, 9]))
@pytest.mark.parametrize("authored_size", (None, 0, 1))
@pytest.mark.parametrize("lookup_size", (False, True))
@pytest.mark.parametrize("pin_kind", ("input", "open", "variant"))
def test_choice_input_counts_require_workflow_known_membership(
    payload: list[int], authored_size: int | None, lookup_size: bool, pin_kind: str
) -> None:
    from dinkster_engine import GraphValidationError
    from dinkster_graph import graph_from_wire, snapshot_graph, validate
    from dinkster_graph.counts import ListCounts
    from dinkster_schema import Choice, Option, Rule, TypeChoice, Variant

    items = TypeExpr.list_of(INT)
    pin = (
        Input("payload", items, default=payload)
        if pin_kind == "input"
        else TypeChoice("payload", type=items)
        if pin_kind == "open"
        else TypeChoice("payload", variants=(Variant("list", items),))
    )
    schema = NodeSchema(
        "source",
        body=(
            Input(
                "size",
                INT,
                default=0,
                automatic=Lookup("pack.size") if lookup_size else Formula("0"),
            ),
            Choice(
                "mode",
                options=(
                    Option("empty", rows=(pin,)),
                    Option("full"),
                ),
                leader=Formula("'full' if size else 'empty'"),
            ),
            Input("count", INT, default=73, automatic=Formula("list_count(mode.payload)")),
            Output("out", INT),
        ),
        validate=(Rule(Formula("list_count(mode.payload) > 0"), "Empty", severity="error"),),
    )

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return schema

        @classmethod
        def execute(cls, *, count: int, **_kwargs: object) -> Mapping[str, object]:
            return {"out": count}

    schemas = {"source": schema}
    registry = TypeRegistry()
    register_core_types(registry)
    engine = Engine(
        schemas=schemas,
        registry=registry,
        worker=InProcessWorker(build_node_types([Source]), registry),
        cache=MemoryLRUCache(),
    )
    expected = None if authored_size == 1 or authored_size is None and lookup_size else len(payload)

    async def lookup(*_args: object) -> object:
        return 0

    async def scenario() -> None:
        stored: dict[str, object] = {} if authored_size is None else {"size": authored_size}
        choices = {}
        if pin_kind != "input" and authored_size != 1:
            stored["mode.payload"] = payload
            if pin_kind == "variant":
                choices["mode.payload"] = "list"
        graph = Graph({"source": GraphNode("source", stored, slot_variants=choices)})
        before = graph_to_wire(graph)
        prepared, _, _ = await resolve_run_values(graph, ["source"], schemas, call_lookup=lookup)
        replays = (
            prepared,
            snapshot_graph(prepared),
            graph_from_wire(graph_to_wire(prepared)),
        )
        for replay in (graph, *replays):
            assert ListCounts(replay, schemas).input("source", "mode.payload") == expected
            assert [
                d.message for d in validate(replay, schemas, ["source"]) if d.code == "rule-failed"
            ] == (["source: Empty"] if expected == 0 else [])
        for replay in replays:
            if expected == 0:
                with pytest.raises(GraphValidationError):
                    await engine.run(replay, ["source"])
            else:
                result = await engine.run(replay, ["source"])
                assert result.outputs["source"]["out"].resolve() == (
                    73 if expected is None else expected
                )
        assert graph_to_wire(graph) == before

    run_scenario(scenario())


def test_choice_led_counts_correct_the_source_before_the_reader_runs() -> None:
    from dinkster_graph import graph_from_wire, snapshot_graph
    from dinkster_graph.counts import ListCounts
    from dinkster_schema import Choice, Option

    items = TypeExpr.list_of(INT)

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "source",
                body=(
                    Input("size", INT, widget=NumberWidget(max=0)),
                    Choice(
                        "mode",
                        options=(Option("on"), Option("off")),
                        leader=Formula("'on' if size else 'off'"),
                    ),
                    Choice(
                        "selected",
                        options=(Option("on"), Option("off")),
                        leader=Formula("'on' if mode == 'on' else 'off'"),
                    ),
                    Output("out", items, list_count=Formula("3 if selected == 'on' else 2")),
                ),
            )

        @classmethod
        def execute(cls, *, size: int, **_kwargs: object) -> Mapping[str, object]:
            return {"out": [2, 5, 9] if size else [2, 5]}

    class Reader(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "reader",
                body=(
                    Input("items", items),
                    Input("index", INT, widget=NumberWidget(max=Formula("list_count(items) - 1"))),
                    Output("out", INT),
                ),
            )

        @classmethod
        def execute(cls, *, items: Sequence[int], index: int) -> Mapping[str, object]:
            return {"out": items[index]}

    schemas = build_schemas([Source, Reader])
    registry = TypeRegistry()
    register_core_types(registry)
    engine = Engine(
        schemas=schemas,
        registry=registry,
        worker=InProcessWorker(build_node_types([Source, Reader]), registry),
        cache=MemoryLRUCache(),
    )

    async def scenario() -> None:
        graph = Graph(
            {
                "source": GraphNode("source", {"size": 1}),
                "read": GraphNode("reader", {"items": Link("source", "out"), "index": 9}),
            }
        )
        before = graph_to_wire(graph)
        prepared, _, _ = await resolve_run_values(graph, ["read"], schemas)
        assert prepared.nodes["source"].inputs["size"] == 0
        assert prepared.nodes["read"].inputs["index"] == 1
        for replay in (
            prepared,
            snapshot_graph(prepared),
            graph_from_wire(graph_to_wire(prepared)),
        ):
            assert ListCounts(replay, schemas).input("read", "items") == 2
            result = await engine.run(replay, ["read"])
            assert result.outputs["read"]["out"].resolve() == 5
        assert graph_to_wire(graph) == before

    run_scenario(scenario())


@pytest.mark.parametrize("default", (0, 1, 5))
@pytest.mark.parametrize("lookup_size", (False, True))
@pytest.mark.parametrize("authored", (False, True))
def test_automatic_group_counts_prepare_readers_without_using_fallback_members(
    default: int, lookup_size: bool, authored: bool
) -> None:
    from dinkster_graph import graph_from_wire, snapshot_graph, validate
    from dinkster_graph.counts import ListCounts
    from dinkster_schema import Count, Group, Numbered, OutputListCount, Rule

    items = TypeExpr.list_of(INT)

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "source",
                body=(
                    Input(
                        "size",
                        INT,
                        default=default,
                        automatic=Lookup("pack.size") if lookup_size else Formula("3"),
                    ),
                    Group(
                        "parts",
                        keys=Numbered("part"),
                        grows=Count(Formula("size")),
                        value=Input("value", INT, default=7),
                    ),
                    Output("out", items, list_count=OutputListCount("value", group="parts")),
                ),
            )

        @classmethod
        def execute(cls, *, size: int, parts: Sequence[object]) -> Mapping[str, object]:
            assert size == len(parts)
            return {"out": list(range(size))}

    class Reader(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "reader",
                body=(
                    Input("items", items),
                    Input("count", INT, default=73, automatic=Formula("list_count(items)")),
                    Input("index", INT, widget=NumberWidget(max=Formula("list_count(items) - 1"))),
                    Output("out", INT),
                    Output("count", INT),
                ),
                validate=(Rule(Formula("list_count(items) > 0"), "Empty"),),
            )

        @classmethod
        def execute(cls, *, items: Sequence[int], count: int, index: int) -> Mapping[str, object]:
            return {"out": items[index], "count": count}

    schemas = build_schemas([Source, Reader])
    registry = TypeRegistry()
    register_core_types(registry)
    engine = Engine(
        schemas=schemas,
        registry=registry,
        worker=InProcessWorker(build_node_types([Source, Reader]), registry),
        cache=MemoryLRUCache(),
    )
    known = authored or not lookup_size

    async def lookup(_node_type: str, _function: str, _args: Sequence[object]) -> object:
        return 3

    async def scenario() -> None:
        graph = Graph(
            {
                "source": GraphNode("source", {"size": 3} if authored else {}),
                "read": GraphNode(
                    "reader", {"items": Link("source", "out"), "index": 9 if known else 1}
                ),
            }
        )
        before = graph_to_wire(graph)
        assert ListCounts(graph, schemas).input("read", "items") == (3 if known else None)
        assert not [d for d in validate(graph, schemas, ["read"]) if d.code == "rule-failed"]
        prepared, _, _ = await resolve_run_values(graph, ["read"], schemas, call_lookup=lookup)
        assert prepared.nodes["read"].inputs["index"] == (2 if known else 1)
        for replay in (
            prepared,
            snapshot_graph(prepared),
            graph_from_wire(graph_to_wire(prepared)),
        ):
            assert ListCounts(replay, schemas).input("read", "items") == (3 if known else None)
            result = await engine.run(replay, ["read"])
            assert result.outputs["read"]["out"].resolve() == (2 if known else 1)
            assert result.outputs["read"]["count"].resolve() == (3 if known else 73)
        assert graph_to_wire(graph) == before

    run_scenario(scenario())


def test_described_list_counts_prepare_and_run_without_changing_the_source() -> None:
    import json

    from dinkster_schema import Described, Rule

    items = TypeExpr.list_of(INT)

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "source",
                body=(Described("entries", (Output("ints", items, list_count=3),), 8),),
            )

        @classmethod
        def execute(cls, *, entries: Mapping[str, object]) -> Mapping[str, object]:
            return {"entries": {key: [2, 5, 9] for key in entries}}

    class Reader(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "reader",
                body=(
                    Input("items", items),
                    Input("count", INT, default=91, automatic=Formula("list_count(items)")),
                    Input("index", INT, widget=NumberWidget(max=Formula("list_count(items) - 1"))),
                    Output("out", INT),
                ),
                validate=(
                    Rule(Formula("list_count(items) > 0"), "Empty list", severity="warning"),
                ),
            )

        @classmethod
        def execute(cls, *, items: Sequence[int], count: int, index: int) -> Mapping[str, object]:
            assert count == 3
            return cls.outputs(out=items[index])

    async def scenario() -> None:
        schemas = build_schemas([Source, Reader])
        registry = TypeRegistry()
        register_core_types(registry)
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types([Source, Reader]), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            {
                "source": GraphNode(
                    "source",
                    {
                        "entries": json.dumps(
                            {
                                "entries": [
                                    {"id": "stable", "label": "Items", "kind": "ints"},
                                ]
                            }
                        )
                    },
                ),
                "read": GraphNode(
                    "reader", {"items": Link("source", "entries.stable"), "index": 9}
                ),
            }
        )
        before = graph_to_wire(graph)
        prepared, _, _ = await resolve_run_values(graph, ["read"], schemas)
        assert prepared.nodes["read"].inputs["count"] == 3
        assert prepared.nodes["read"].inputs["index"] == 2
        result = await engine.run(prepared, ["read"])
        assert result.outputs["read"]["out"].resolve() == 9
        assert graph_to_wire(graph) == before

    run_scenario(scenario())


def test_projected_automatic_values_do_not_supply_known_list_counts() -> None:
    from dinkster_graph import graph_from_wire, snapshot_graph, validate
    from dinkster_graph.counts import ListCounts
    from dinkster_schema import Group, Numbered, Rule

    items = TypeExpr.list_of(INT)
    schemas = {
        "source": NodeSchema(
            "source",
            body=(
                Group(
                    "parts",
                    keys=Numbered("part"),
                    member=(Input("size", INT, default=1, automatic=Lookup("pack.size")),),
                ),
                Output("out", items, list_count=Formula("3 if known(parts.size) else 0")),
            ),
        ),
        "reader": NodeSchema(
            "reader",
            body=(
                Input("items", items),
                Input("count", INT, default=91, automatic=Formula("list_count(items)")),
                Input("index", INT, widget=NumberWidget(max=Formula("list_count(items) - 1"))),
            ),
            validate=(Rule(Formula("list_count(items) > 0"), "Empty list"),),
        ),
    }

    async def lookup(*_args: object) -> object:
        return 1

    async def scenario() -> None:
        for authored in (False, True):
            graph = Graph(
                {
                    "source": GraphNode(
                        "source",
                        {"parts.part1.size": 1} if authored else {},
                        output_members={"parts": ("part1",)},
                    ),
                    "read": GraphNode("reader", {"items": Link("source", "out"), "index": 9}),
                }
            )
            before = graph_to_wire(graph)
            assert ListCounts(graph, schemas).input("read", "items") == (3 if authored else None)
            prepared, _, _ = await resolve_run_values(graph, ["read"], schemas, call_lookup=lookup)
            assert prepared.nodes["read"].inputs["count"] == (3 if authored else 91)
            assert prepared.nodes["read"].inputs["index"] == (2 if authored else 9)
            for replay in (
                prepared,
                snapshot_graph(prepared),
                graph_from_wire(graph_to_wire(prepared)),
            ):
                assert ListCounts(replay, schemas).input("read", "items") == (
                    3 if authored else None
                )
                assert not [
                    d for d in validate(replay, schemas, ["read"]) if d.code == "rule-failed"
                ]
            assert graph_to_wire(graph) == before

    run_scenario(scenario())


def test_numeric_run_fact_corrections_do_not_supply_workflow_list_counts() -> None:
    from dinkster_graph import graph_from_wire, snapshot_graph
    from dinkster_graph.counts import ListCounts

    items = TypeExpr.list_of(INT)

    async def lookup(*_args: object) -> object:
        return 2

    async def scenario() -> None:
        for maximum, automatic, width, known in (
            (2, None, Formula("size"), True),
            (Lookup("pack.limit"), None, Formula("size"), False),
            (Formula("frames(file)"), None, Formula("size"), False),
            (Lookup("pack.limit"), Formula("0"), Formula("2 if known(size) else 0"), False),
            (Lookup("pack.limit"), Formula("2"), Formula("2 if known(size) else 0"), True),
        ):
            schemas = {
                "source": NodeSchema(
                    "source",
                    body=(
                        Input(
                            "file", TypeExpr.asset_of(TypeExpr.concrete("IMAGE")), required=False
                        ),
                        Input(
                            "size",
                            INT,
                            default=0,
                            automatic=automatic,
                            widget=NumberWidget(max=maximum),
                        ),
                        Input("width", INT, widget=NumberWidget(max=width)),
                        Output("out", items, list_count=Formula("width")),
                    ),
                ),
                "reader": NodeSchema(
                    "reader",
                    body=(
                        Input("items", items),
                        Input("count", INT, default=91, automatic=Formula("list_count(items)")),
                        Input(
                            "index", INT, widget=NumberWidget(max=Formula("list_count(items) - 1"))
                        ),
                    ),
                ),
            }
            graph = Graph(
                {
                    "source": GraphNode(
                        "source",
                        {
                            "size": 9,
                            "width": 8,
                            "file": {
                                "digest": "video",
                                "name": "clip.mp4",
                                "mediaType": "video/mp4",
                            },
                        },
                    ),
                    "read": GraphNode("reader", {"items": Link("source", "out"), "index": 9}),
                }
            )
            before = graph_to_wire(graph)
            prepared, _, _ = await resolve_run_values(
                graph,
                ["read"],
                schemas,
                call_lookup=lookup,
                file_facts={"video": {"frames": 2}},
            )
            assert prepared.nodes["source"].inputs["size"] == 2
            assert prepared.nodes["source"].inputs["width"] == 2
            assert prepared.nodes["read"].inputs["count"] == (2 if known else 91)
            assert prepared.nodes["read"].inputs["index"] == (1 if known else 9)
            for replay in (
                prepared,
                snapshot_graph(prepared),
                graph_from_wire(graph_to_wire(prepared)),
            ):
                assert ListCounts(replay, schemas).input("read", "items") == (2 if known else None)
            assert graph_to_wire(graph) == before

    run_scenario(scenario())


def test_early_stop_count_does_not_correct_a_reader_using_the_iteration_limit() -> None:
    from dataclasses import replace

    from tests.test_regions import NODES, make_engine, map_region, port

    items = TypeExpr.list_of(INT)
    schemas = build_schemas(NODES) | {
        "reader": NodeSchema(
            "reader",
            body=(
                Input("items", items),
                Input("count", INT, default=91, automatic=Formula("list_count(items)")),
                Input("index", INT, widget=NumberWidget(max=Formula("list_count(items) - 1"))),
            ),
        )
    }

    async def scenario() -> None:
        for values, until, actual, count in (
            ([2, 3, 8], True, [3, 4], 91),
            ([2, 3, 8], False, [3, 4, 9], 3),
            ([3], True, [4], 1),
            ([], True, [], 0),
        ):
            repeat = replace(
                map_region(),
                kind="repeat",
                inputs={"item": values},
                body=Graph(
                    {
                        "add": GraphNode("test.add_one", {"value": port("item")}),
                        "even": GraphNode("test.is_even", {"value": Link("add", "out")}),
                    }
                ),
                until_source=Link("even", "result") if until else None,
            )
            graph = Graph(
                {
                    "r": repeat,
                    "read": GraphNode("reader", {"items": Link("r", "results"), "index": 9}),
                }
            )
            prepared, _, _ = await resolve_run_values(graph, ["read"], schemas)
            assert prepared.nodes["read"].inputs["count"] == count
            assert prepared.nodes["read"].inputs["index"] == (9 if count == 91 else count - 1)
            result = await make_engine().run(Graph({"r": repeat}), ["r"])
            assert result.outputs["r"]["results"].resolve() == actual
            assert graph.nodes["read"].inputs["index"] == 9

    run_scenario(scenario())


def test_unanswered_numeric_fix_uses_and_keeps_only_the_runs_corrected_value(
    tmp_path: Path,
) -> None:
    received: list[tuple[int, int, int, int]] = []

    class Limited(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.limited",
                output_node=True,
                body=(
                    Input("cap", INT, default=2, automatic=Formula("4")),
                    Input("amount", INT, default=1, widget=NumberWidget(min=1, max=Formula("cap"))),
                    Input(
                        "grid",
                        INT,
                        default=1,
                        widget=NumberWidget(min=-5, max=12, step=4, offset=-3),
                    ),
                    Input("double", INT, default=0, automatic=Formula("amount * 2")),
                    Output("out", INT),
                ),
            )

        @classmethod
        def execute(cls, *, amount: int, grid: int, cap: int, double: int) -> Mapping[str, object]:
            received.append((amount, grid, cap, double))
            return cls.outputs(out=amount)

    schemas = build_schemas([Limited])

    def engine(on_event: object = None) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types([Limited]), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,  # type: ignore[arg-type]
        )

    async def scenario() -> None:
        with LibraryClient(tmp_path / "library") as helper:
            store = HistoryStore(helper, accepted_path=tmp_path / "engine" / "accepted.sqlite")
            original = Graph({"n": GraphNode("test.limited", {"amount": 7, "grid": 3})})
            submitted = _submit(original, "corrected")
            expected = [
                {"nodeId": "n", "inputId": "amount", "value": 4, "source": "number-outside-limits"},
                {"nodeId": "n", "inputId": "grid", "value": 1, "source": "number-outside-limits"},
            ]
            async with TestClient(TestServer(create_app(engine, schemas, history=store))) as client:
                response = await client.post("/api/jobs", json=submitted)
                assert response.status == 202, await response.text()
                accepted = await response.json()
                assert accepted["correctedValues"] == expected
                job = await _finished(client, "corrected")
                assert job["state"] == "completed", job
                assert received == [(4, 1, 4, 8)]
                assert job["correctedValues"] == expected
                assert job["automaticValues"] == [
                    {"nodeId": "n", "inputId": "cap", "value": 4, "source": "worked-out"},
                    {"nodeId": "n", "inputId": "double", "value": 8, "source": "worked-out"},
                ]
                by_ref = await (await client.get(f"/api/jobs/by-ref/{job['jobRef']}")).json()
                assert by_ref["correctedValues"] == expected
                assert original.nodes["n"].inputs == {"amount": 7, "grid": 3}  # type: ignore[union-attr]
                assert submitted == _submit(original, "corrected")

                # Equivalent valid input reuses the effective value's cache entry,
                # without claiming a correction that did not occur in this run.
                await client.post(
                    "/api/jobs",
                    json=_submit(Graph({"n": GraphNode("test.limited", {"amount": 4})}), "valid"),
                )
                valid = await _finished(client, "valid")
                assert valid["state"] == "completed", valid
                assert "correctedValues" not in valid
                assert received == [(4, 1, 4, 8)]

                await client.post(
                    "/api/jobs",
                    json=_submit(Graph({"n": GraphNode("test.limited", {"amount": -2})}), "lower"),
                )
                lower = await _finished(client, "lower")
                assert lower["state"] == "completed", lower
                assert received == [(4, 1, 4, 8), (1, 1, 4, 2)]
                assert lower["correctedValues"] == [{**expected[0], "value": 1}]
                run_id = job["jobRef"]
                assert isinstance(run_id, str)

        with LibraryClient(tmp_path / "library") as helper:
            reopened = HistoryStore(helper, accepted_path=tmp_path / "engine" / "accepted.sqlite")
            try:
                record = reopened.get("local", run_id)
                assert record is not None
                assert record.to_wire()["correctedValues"] == expected
            finally:
                reopened.close()

    run_scenario(scenario())


def test_circular_numeric_limit_is_unknown_and_other_limits_settle_first() -> None:
    received: list[tuple[int, int, int, int]] = []

    class DependentLimits(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.dependent_limits",
                output_node=True,
                body=(
                    Input("amount", INT, default=1, widget=NumberWidget(max=Formula("cap"))),
                    Input("cap", INT, default=2, automatic=Formula("amount - 1")),
                    Input("dependent", INT, default=1, widget=NumberWidget(max=Formula("other"))),
                    Input("other", INT, default=1, widget=NumberWidget(max=4)),
                    Output("out", INT),
                ),
            )

        @classmethod
        def execute(
            cls, *, amount: int, cap: int, dependent: int, other: int
        ) -> Mapping[str, object]:
            received.append((amount, cap, dependent, other))
            return cls.outputs(out=amount)

    schemas = build_schemas([DependentLimits])

    def engine(on_event: object = None) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types([DependentLimits]), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,  # type: ignore[arg-type]
        )

    async def scenario() -> None:
        original = Graph(
            {"n": GraphNode("test.dependent_limits", {"amount": 7, "dependent": 6, "other": 7})}
        )
        async with TestClient(TestServer(create_app(engine, schemas))) as client:
            response = await client.post("/api/jobs", json=_submit(original, "circular"))
            assert response.status == 202, await response.text()
            job = await _finished(client, "circular")
            assert job["state"] == "completed", job
            assert received == [(7, 6, 4, 4)]
            assert job["automaticValues"] == [
                {"nodeId": "n", "inputId": "cap", "value": 6, "source": "worked-out"}
            ]
            assert job["correctedValues"] == [
                {"nodeId": "n", "inputId": name, "value": 4, "source": "number-outside-limits"}
                for name in ("dependent", "other")
            ]
            assert original.nodes["n"].inputs == {  # type: ignore[union-attr]
                "amount": 7,
                "dependent": 6,
                "other": 7,
            }

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("source_type", "wired", "expected", "worked_out"),
    [
        (FLOAT, False, 5, True),
        (FLOAT, True, 5, True),
        (TypeExpr.list_of(TypeExpr.variable("T")), True, 13, True),
        (TypeExpr.asset_of(TypeExpr.list_of(FLOAT)), True, 5, True),
        (TypeExpr.wildcard(), True, 99, False),
    ],
)
def test_automatic_values_read_wire_cardinality_without_a_payload(
    source_type: TypeExpr, wired: bool, expected: int, worked_out: bool
) -> None:
    from dinkster_graph.counts import ListCounts
    from dinkster_schema import Choice, Group, Numbered, Option

    rows = (
        Input("values", TypeExpr.wildcard(), required=False),
        Input("answer", INT, default=99, automatic=Formula("13 if linked_list(values) else 5")),
        Output(
            "out", TypeExpr.list_of(INT), list_count=Formula("13 if linked_list(values) else 5")
        ),
    )
    for body, prefix, members, choices in (
        (rows, "", {}, {}),
        (
            (Group("parts", keys=Numbered("part"), member=rows),),
            "parts.part1.",
            {"parts": ("part1",)},
            {},
        ),
        ((Choice("mode", options=(Option("on", rows=rows),)),), "mode.", {}, {"mode": "on"}),
    ):
        schemas = {
            "source": NodeSchema("source", body=(Output("out", source_type),)),
            "reader": NodeSchema("reader", body=body),
            "sink": NodeSchema("sink", body=(Input("items", TypeExpr.list_of(INT)),)),
        }
        graph = Graph(
            {
                "source": GraphNode("source", {}),
                "reader": GraphNode(
                    "reader",
                    {prefix + "values": Link("source", "out")} if wired else {},
                    output_members=members,
                    slot_variants=choices,
                ),
                "sink": GraphNode("sink", {"items": Link("reader", prefix + "out")}),
            }
        )
        resolved, records = asyncio.run(resolve_automatic(graph, ["reader"], schemas))
        assert resolved.nodes["reader"].inputs[prefix + "answer"] == expected
        assert [(record.value, record.worked_out) for record in records] == [(expected, worked_out)]
        assert ListCounts(graph, schemas).input("sink", "items") == (
            expected if worked_out else None
        )


def test_only_nodes_of_the_requested_run_are_worked_out() -> None:
    graph = Graph(
        {
            "n": GraphNode("test.frame_rate", {}),
            "other": GraphNode("test.frame_rate", {}),
        }
    )
    resolved, records = asyncio.run(resolve_automatic(graph, ["n"], SCHEMAS))
    assert [(record.node_id, record.value) for record in records] == [("n", 24.0)]
    assert dict(resolved.nodes["n"].inputs) == {"fps": 24.0}  # type: ignore[union-attr]
    assert dict(resolved.nodes["other"].inputs) == {}  # type: ignore[union-attr]


def _looked_up(*rates: float) -> Graph:
    return Graph(
        {
            f"n{index}": GraphNode("test.looked_up", {"rate": rate})
            for index, rate in enumerate(rates)
        }
    )


def test_a_lookup_answer_is_used_and_a_failing_lookup_gives_the_default() -> None:
    calls: list[tuple[str, str, tuple[object, ...]]] = []

    async def answer(node_type: str, function: str, args: Sequence[object]) -> object:
        calls.append((node_type, function, tuple(args)))
        return source_rate(*args)  # type: ignore[arg-type]

    async def broken(node_type: str, function: str, args: Sequence[object]) -> object:
        raise RuntimeError("the pack's lookup raised")

    graph = _looked_up(40.0)
    _, records = asyncio.run(resolve_automatic(graph, ["n0"], SCHEMAS, call_lookup=answer))
    assert calls == [("test.looked_up", f"{source_rate.__module__}.source_rate", (40.0,))]
    assert [(record.value, record.worked_out) for record in records] == [(10.0, True)]
    _, records = asyncio.run(resolve_automatic(graph, ["n0"], SCHEMAS, call_lookup=broken))
    assert [(record.value, record.reason) for record in records] == [(24.0, "lookup-failed")]

    class HostTimeout(Exception):
        code = "lookup-timeout"

    async def timed_out(node_type: str, function: str, args: Sequence[object]) -> object:
        raise HostTimeout()

    _, records = asyncio.run(resolve_automatic(graph, ["n0"], SCHEMAS, call_lookup=timed_out))
    assert [(record.value, record.reason) for record in records] == [(24.0, "lookup-timeout")]


def test_a_lookup_argument_of_none_gives_the_default_without_a_call() -> None:
    calls: list[tuple[object, ...]] = []

    async def answer(node_type: str, function: str, args: Sequence[object]) -> object:
        calls.append(tuple(args))
        return 30.0

    # A lookup cannot take None, so the engine does not send it.
    graph = Graph({"n0": GraphNode("test.looked_up", {"rate": None})})
    _, records = asyncio.run(resolve_automatic(graph, ["n0"], SCHEMAS, call_lookup=answer))
    assert calls == []
    assert [(record.value, record.worked_out, record.reason) for record in records] == [
        (24.0, False, "argument-unknown")
    ]


def test_the_lookups_of_a_run_are_called_side_by_side_within_the_limit() -> None:
    async def slow(node_type: str, function: str, args: Sequence[object]) -> object:
        await asyncio.sleep(0.3 if args[0] == 40.0 else 30.0)
        return 1.5

    graph = _looked_up(40.0, 41.0, 40.0)
    started = time.monotonic()
    _, records = asyncio.run(
        resolve_automatic(graph, ["n0", "n1", "n2"], SCHEMAS, call_lookup=slow, time_limit=0.8)
    )
    elapsed = time.monotonic() - started
    assert 0.7 < elapsed < 1.5
    assert [(record.node_id, record.value, record.reason) for record in records] == [
        ("n0", 1.5, None),
        ("n1", 24.0, "lookup-timeout"),
        ("n2", 1.5, None),
    ]


def test_a_queued_run_asks_the_packs_lookup_and_records_its_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(dinkster.compose, "LOOKUP_TIME_LIMIT", 1.0)

    async def scenario() -> None:
        composer = ServingComposer()
        try:
            await composer.add_pack(PackSpec(DEV_PACK))
            composition = composer.composition
            app = create_app(
                composition.make_engine,
                composition.schemas,
                packs=composition.packs,
                node_packs=composition.node_packs,
                choices=composition.choices,
                lazy_choices=composition.lazy_choices,
                schema_owners=composition.schema_owners,
                choice_owners=composition.choice_owners,
                lookup_dispatch=composer.call_lookup,
                lookup_marks=composer.lookup_marks,
                library=ServerLibrary(
                    AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library.sqlite")
                ),
            )
            async with TestClient(TestServer(app)) as client:
                rate = "dev.automatic.lookup_rate"
                video_rate = "dev.automatic.video_rate"
                uploaded = await client.post("/api/assets", data=b"video lookup input")
                assert uploaded.status == 201, await uploaded.text()
                clip = {
                    **VIDEO,
                    "digest": (await uploaded.json())["digest"],
                    "name": "clip_25fps.mp4",
                    "size": len(b"video lookup input"),
                }
                graph = Graph(
                    {
                        "answered": GraphNode(rate, {"rate": 100.0, "delay": 0.0}),
                        "raised": GraphNode(rate, {"rate": -4.0, "delay": 0.0}),
                        "slow": GraphNode(rate, {"rate": 100.0, "delay": 3.0}),
                        "video": GraphNode(video_rate, {"video": clip}),
                        "no_video": GraphNode(video_rate, {}),
                    }
                )
                response = await client.post(
                    "/api/jobs", json=_submit(graph, "1", list(graph.nodes))
                )
                assert response.status == 202, await response.text()
                job = await _finished(client, "1")
                assert job["state"] == "completed", job
                assert job["automaticValues"] == [
                    {
                        "nodeId": "answered",
                        "inputId": "frame_rate",
                        "value": 25.0,
                        "source": "worked-out",
                    },
                    {
                        "nodeId": "no_video",
                        "inputId": "frame_rate",
                        "value": 24.0,
                        "source": "default",
                        "reason": "argument-unknown",
                    },
                    {
                        "nodeId": "raised",
                        "inputId": "frame_rate",
                        "value": 24.0,
                        "source": "default",
                        "reason": "lookup-failed",
                    },
                    {
                        "nodeId": "slow",
                        "inputId": "frame_rate",
                        "value": 24.0,
                        "source": "default",
                        "reason": "lookup-timeout",
                    },
                    {
                        "nodeId": "video",
                        "inputId": "frame_rate",
                        "value": 25.0,
                        "source": "worked-out",
                    },
                ]
                # The lookup route binds the same file the same way.
                asked = await client.post(
                    "/api/lookups",
                    json={
                        "nodeType": video_rate,
                        "function": "dinkster_nodes_dev.automatic.dev_video_rate",
                        "args": [clip],
                    },
                )
                assert await asked.json() == {
                    "answer": 25.0,
                    "typedAnswer": {"$float": 25},
                }
        finally:
            await composer.close()

    run_scenario(scenario())


VIDEO = {
    "digest": "blake3:" + "a" * 64,
    "name": "clip.mp4",
    "size": 12,
    "mediaType": "video/mp4",
    "virtualPath": "",
}


def test_a_lookup_that_takes_a_file_is_handed_the_picked_file() -> None:
    calls: list[tuple[object, ...]] = []

    async def answer(node_type: str, function: str, args: Sequence[object]) -> object:
        calls.append(tuple(args))
        return 30.0

    graph = Graph(
        {
            "a": GraphNode("test.from_file", {"video": VIDEO}),
            "b": GraphNode("test.from_file", {"video": dict(VIDEO)}),
            "none": GraphNode("test.from_file", {}),
            "wired": GraphNode("test.from_file", {"video": Link("a", "fps_out")}),
        }
    )
    resolved, records = asyncio.run(
        resolve_automatic(graph, list(graph.nodes), SCHEMAS, call_lookup=answer)
    )
    # Two nodes with the same file share one call, handed the file's wire form.
    assert calls == [(VIDEO,)]
    assert [(record.node_id, record.value, record.reason) for record in records] == [
        ("a", 30.0, None),
        ("b", 30.0, None),
        ("none", 24.0, "argument-unknown"),
        ("wired", 24.0, "argument-unknown"),
    ]
    assert dict(resolved.nodes["none"].inputs) == {"fps": 24.0}  # type: ignore[union-attr]


def test_a_formula_refused_while_working_out_gives_the_default_and_the_run_goes_on() -> None:
    graph = Graph({"n": GraphNode("test.unreadable", {})})
    _, records = asyncio.run(resolve_automatic(graph, ["n"], SCHEMAS))
    assert [(record.value, record.reason) for record in records] == [(24.0, "failed")]

    async def scenario() -> None:
        async with TestClient(TestServer(create_app(make_engine, SCHEMAS))) as client:
            response = await client.post("/api/jobs", json=_submit(graph, "1"))
            assert response.status == 202, await response.text()
            job = await _finished(client, "1")
            assert job["state"] == "completed", job
            assert job["automaticValues"] == [
                {
                    "nodeId": "n",
                    "inputId": "fps",
                    "value": 24.0,
                    "source": "default",
                    "reason": "failed",
                }
            ]

    run_scenario(scenario())


@pytest.mark.parametrize(
    "source_type", [TypeExpr.concrete(ASSET_TYPE), TypeExpr.union(ASSET_TYPE, "VIDEO")]
)
def test_automatic_formulas_and_lookups_use_the_picked_files_facts(source_type: TypeExpr) -> None:
    from dinkster_api.v1 import assemble_video, edit_video

    schema = NodeSchema(
        node_type="test.file_facts",
        output_node=True,
        body=(
            Input("file", source_type, required=False),
            Input("width", INT, default=-1, automatic=Formula("width(file)")),
            Input("fps", FLOAT, default=-1.0, automatic=Formula("fps(file)")),
            Input(
                "quarter",
                FLOAT,
                default=-1.0,
                automatic=Lookup(source_rate, args=(Formula("frames(file)"),)),
            ),
            Input("filename", STRING, default="unknown", automatic=Formula("filename(file)")),
            Input("kind", STRING, default="unknown", automatic=Formula("kind(file)")),
            Output("out", FLOAT),
        ),
    )
    image = {**VIDEO, "digest": "blake3:" + "b" * 64, "name": "two.png", "mediaType": "image/png"}
    unavailable = {**VIDEO, "digest": "blake3:" + "c" * 64}
    graph = Graph(
        {
            "video": GraphNode(schema.node_type, {"file": {**VIDEO, "name": "folder/one.mp4"}}),
            "renamed": GraphNode(
                schema.node_type, {"file": {**VIDEO, "name": "C:\\files\\other.mp4"}}
            ),
            "image": GraphNode(schema.node_type, {"file": image}),
            "unavailable": GraphNode(schema.node_type, {"file": unavailable}),
            "wired": GraphNode(schema.node_type, {"file": Link("video", "out")}),
        }
    )
    if source_type.kind == "union":
        generated = assemble_video(np.zeros((12, 10, 20, 3), dtype=np.float32), fps=6)
        graph = Graph(
            {
                **graph.nodes,
                "generated": GraphNode(
                    schema.node_type,
                    {
                        "file": edit_video(
                            generated,
                            {
                                "frames": {
                                    "start_frame": 2,
                                    "frame_count": 6,
                                    "pick": {"kind": "every-nth", "nth": 2},
                                }
                            },
                        )
                    },
                ),
            }
        )

    async def answer(_node_type: str, _function: str, args: Sequence[object]) -> object:
        value = args[0]
        assert isinstance(value, (int, float))
        return source_rate(value)

    resolved, records, _ = asyncio.run(
        resolve_run_values(
            graph,
            list(graph.nodes),
            {schema.node_type: schema},
            call_lookup=answer,
            file_facts={
                str(VIDEO["digest"]): {"width": 16, "frames": 7, "fps": 25.0, "filename": "wrong"},
                str(image["digest"]): {"width": 13, "frames": 1},
            },
        )
    )
    expected = {
        "video": (16, 25.0, 1.75, "one.mp4", "video"),
        "renamed": (16, 25.0, 1.75, "other.mp4", "video"),
        "image": (13, -1.0, 0.25, "two.png", "image"),
        "unavailable": (-1, -1.0, -1.0, "clip.mp4", "video"),
        "wired": (-1, -1.0, -1.0, "unknown", "unknown"),
    }
    if source_type.kind == "union":
        expected["generated"] = (20, 3.0, 0.75, "unknown", "video")
    fields = ("width", "fps", "quarter", "filename", "kind")
    used = {(record.node_id, record.input_id): record.value for record in records}
    for node_id, values in expected.items():
        assert tuple(used[node_id, field] for field in fields) == values
        node = resolved.nodes[node_id]
        assert isinstance(node, GraphNode)
        assert tuple(node.inputs[field] for field in fields) == values


@pytest.mark.parametrize("kind", ["image", "video", "audio", "text"])
def test_queue_uses_the_same_source_facts_as_asset_metadata(tmp_path: Path, kind: str) -> None:
    async def scenario() -> None:
        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"), store=LibraryStore(tmp_path / "library.sqlite")
        )
        authenticator = StaticBearerAuthenticator(
            {
                "test-token": Principal(
                    "reader",
                    {
                        "a": frozenset({"assets:read", "assets:write", "jobs:submit", "jobs:read"}),
                        "b": frozenset({"assets:read", "jobs:submit"}),
                    },
                )
            }
        )
        async with TestClient(
            TestServer(
                create_app(make_engine, SCHEMAS, library=library, authenticator=authenticator)
            ),
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            source = BytesIO()
            if kind == "image":
                Image.new("RGB", (13, 7), "red").save(source, format="PNG")
                expected = {"width": 13, "height": 7, "frames": 1}
            elif kind == "video":
                with av.open(source, "w", format="mp4") as opened:
                    output = cast(Any, opened)
                    stream = output.add_stream("libx264", rate=Fraction(25))
                    stream.width, stream.height = 32, 16
                    stream.pix_fmt = "yuv420p"
                    for index in range(7):
                        frame = av.VideoFrame.from_ndarray(
                            np.full((16, 32, 3), index * 20, dtype=np.uint8), format="rgb24"
                        )
                        for packet in stream.encode(frame):
                            output.mux(packet)
                    for packet in stream.encode():
                        output.mux(packet)
                expected = {
                    "width": 32,
                    "height": 16,
                    "frames": 7,
                    "fps": 25.0,
                    "duration": 0.28,
                    "tickRate": 12800.0,
                    "startTime": 0.0,
                    "unevenFrames": 0,
                    "nativeClock": 1,
                }
            elif kind == "audio":
                with wave.open(source, "wb") as audio:
                    audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                    audio.writeframes(b"\0\0" * 2400)
                expected = {"duration": 0.3}
            else:
                source.write(b"not media")
                expected = {}
            data = source.getvalue()
            uploaded = await client.post("/api/assets?scope=a", data=data)
            assert uploaded.status == 201
            digest = (await uploaded.json())["digest"]
            reference = {
                "digest": digest,
                "name": "wrong.txt",
                "size": len(data),
                "mediaType": "application/octet-stream",
            }
            graph = Graph({"n": GraphNode("test.file_facts", {"file": reference})})
            if kind == "video":
                preview = await client.get(
                    f"/api/assets/{digest}/metadata?scope=a", headers={"Prefer": "video-preview"}
                )
                assert preview.headers["Cache-Control"] == "no-store"
                assert (await preview.json())["metadata"]["facts"] == {
                    "width": 32,
                    "height": 16,
                    "fps": 25.0,
                    "duration": 0.28,
                }
            for warm in (False, True):
                if warm:
                    metadata = await client.get(f"/api/assets/{digest}/metadata?scope=a")
                    assert metadata.status == 200
                    assert (await metadata.json())["metadata"].get("facts", {}) == expected
                denied = await client.post(
                    "/api/jobs?scope=a",
                    json={**_submit(graph, "denied"), "scope": "b"},
                )
                assert denied.status == 409, await denied.text()
                assert (await denied.json())["error"] == "assets-missing"
            metadata = await client.get(f"/api/assets/{digest}/metadata?scope=a")
            assert metadata.status == 200
            assert (await metadata.json())["metadata"].get("facts", {}) == expected
            submitted = await client.post(
                "/api/jobs", json={**_submit(graph, "facts"), "scope": "a"}
            )
            assert submitted.status == 202, await submitted.text()
            job = await _finished(client, "facts")
            assert job["state"] == "completed", job
            records = {
                row["inputId"]: row for row in cast(list[dict[str, object]], job["automaticValues"])
            }
            for fact in ("width", "frames", "fps", "duration"):
                if fact in expected:
                    assert records[fact] == {
                        "nodeId": "n",
                        "inputId": fact,
                        "value": expected[fact],
                        "source": "worked-out",
                    }
                else:
                    assert records[fact]["value"] == -1
                    assert records[fact]["reason"] == "unknown"

    run_scenario(scenario())
