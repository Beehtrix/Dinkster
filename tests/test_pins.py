"""ResourcePins and the engine's run-lifetime pinning (DESIGN 3.10).

The property under test: a resource reference held only in a run's Python
variables is visible to a ram-lane release (pinned), a condemned resource
can never acquire a new pin (late arrivals are detected and recomputed,
never dangled), and pins always unwind when the run ends - success,
failure, or cancellation.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace

from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EngineEvent, EventListener
from dinkster_graph import Graph, GraphNode, Link
from dinkster_memory import PressureSignal
from dinkster_memory.resident import ResidentPool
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
    CORE_INT,
    CORE_STRING,
    COST_META_KEY,
    RESOURCE_ID_META_KEY,
    ResidentCodec,
    ResourcePins,
    TypeRegistry,
    register_core_types,
    register_resident_type,
    resident_resource_id,
)
from dinkster_values.resident import comfy_resident_meta
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario

# --- ResourcePins semantics ----------------------------------------------


def test_shared_weights_keep_distinct_stubs_and_one_pinned_release_identity() -> None:
    class VideoModel:
        loaded = 60

    class Patcher:
        load_device = "cuda:0"

        def __init__(self, model: VideoModel) -> None:
            self.model = model

        def model_size(self) -> int:
            return 100

        def loaded_size(self) -> int:
            return self.model.loaded

    pool = ResidentPool(cost_of=comfy_resident_meta)
    pins = ResourcePins()
    pool.register_pins(pins)
    codec = ResidentCodec(pool, comfy_resident_meta)
    base = Patcher(VideoModel())
    variant = Patcher(base.model)
    other = Patcher(VideoModel())
    first, second, independent = map(codec.encode, (base, variant, other))
    assert first != second and codec.decode(second) is variant
    resource = codec.metadata(variant)[RESOURCE_ID_META_KEY]
    assert isinstance(resource, str) and resource == codec.metadata(base)[RESOURCE_ID_META_KEY]
    assert resource != codec.metadata(other)[RESOURCE_ID_META_KEY]
    assert pool.footprint("vram:cuda:0") == 120
    base.model.loaded = 15
    assert pool.footprint("ram") == 125
    assert pool.footprint("vram:cuda:0") == 75
    rows = pool.details()
    assert len(rows) == 2 and all("VideoModel" in row.display_name for row in rows)
    assert sum(row.bytes_by_residency["ram"] for row in rows) == 125
    pins.pin(resource)
    assert not pool.release_resident(base)
    assert codec.decode(first) is base and codec.decode(second) is variant
    pins.unpin(resource)
    assert pool.release_resident(variant)
    assert len(pool) == 1 and codec.decode(independent) is other
    assert pool.footprint("ram") == 40


def test_targeted_patcher_offload_rechecks_pins_and_counts_remaining_weights() -> None:
    class Patcher:
        load_device = "cuda:1"
        offload_device = "cpu"

        def __init__(self) -> None:
            self.model = object()
            self.loaded = 80

        def model_size(self) -> int:
            return 100

        def loaded_size(self) -> int:
            return self.loaded

        def partially_unload(self, device: str, size: int) -> int:
            assert device == "cpu"
            self.loaded = max(0, self.loaded - 50)
            return size

    async def scenario() -> None:
        pool = ResidentPool(cost_of=comfy_resident_meta)
        pins = ResourcePins()
        pool.register_pins(pins)
        model, other = Patcher(), Patcher()
        rid = pool.rid_for(model)
        pool.rid_for(other)
        device = "vram:cuda:1"
        signal = PressureSignal(device, 80, items=(rid,))
        assert not pool.propose_release(PressureSignal("vram:cuda:0", 80, items=(rid,)))
        proposed = pool.propose_release(signal)
        assert len(proposed) == 1
        pins.pin(resident_resource_id(rid))
        assert await pool.release(device, proposed) == {}
        pins.unpin(resident_resource_id(rid))
        assert pool.get(rid) is model
        assert await pool.release(device, proposed) == {}
        assert await pool.release(device, pool.propose_release(signal)) == {rid: 50}
        assert pool.footprint(device) == 110
        assert pool.footprint("ram") == 90
        assert await pool.shed(signal) == 30
        assert pool.footprint(device) == other.loaded == 80
        assert not pool.propose_release(signal)
        assert pool.get(rid) is model

    run_scenario(scenario())


def test_condemn_refuses_while_pinned() -> None:
    pins = ResourcePins()
    pins.pin("r1")
    assert not pins.condemn("r1")  # a live run holds it
    pins.unpin("r1")
    assert pins.condemn("r1")


def test_condemned_resource_refuses_new_pins() -> None:
    pins = ResourcePins()
    assert pins.condemn("r1")
    assert not pins.pin("r1")  # late arrival detected, not counted
    assert not pins.pinned("r1")


# --- engine run-lifetime pinning ------------------------------------------

MODEL = TypeExpr.concrete("pins.model")
INT = TypeExpr.concrete(CORE_INT)
STRING = TypeExpr.concrete(CORE_STRING)


class FakeModel:
    def __init__(self, name: str) -> None:
        self.name = name
        self.device_state = bytearray(600)


class PinLoad(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="pins.load",
            display_name="Load",
            category="test",
            body=(Input("name", STRING, default="m"), Output("model", MODEL)),
        )

    @classmethod
    def execute(cls, *, name: str) -> Mapping[str, object]:
        return cls.outputs(model=FakeModel(name))


class PinUse(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="pins.use",
            display_name="Use",
            category="test",
            body=(Input("model", MODEL), Output("name", STRING)),
        )

    @classmethod
    def execute(cls, *, model: FakeModel) -> Mapping[str, object]:
        return cls.outputs(name=model.name)


class PinView(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="pins.view",
            display_name="View",
            category="test",
            body=(Input("primary", MODEL), Input("additional", MODEL), Output("model", MODEL)),
        )

    @classmethod
    def execute(cls, *, primary: FakeModel, additional: FakeModel) -> Mapping[str, object]:
        class View:
            name = primary.name
            _dinkster_resident_owner = primary
            _dinkster_resident_refs = (additional,)

        return cls.outputs(model=View())


NODES = [PinLoad, PinUse, PinView]


def build(
    pins: ResourcePins | None,
    cache: MemoryLRUCache,
    on_event: EventListener | None = None,
) -> tuple[Engine, ResidentPool]:
    def unload(obj: object) -> None:
        assert isinstance(obj, FakeModel)
        obj.device_state.clear()

    pool = ResidentPool(
        cost_of=lambda obj: {COST_META_KEY: {"ram": 100, "vram:cuda:0": 400, "vram:cuda:1": 200}},
        unload=unload,
    )
    if pins is not None:
        pool.register_pins(pins)
    registry = TypeRegistry()
    register_core_types(registry)
    register_resident_type(registry, "pins.model", table=pool)
    engine = Engine(
        schemas=build_schemas(NODES),
        registry=registry,
        worker=InProcessWorker(build_node_types(NODES), registry),
        cache=cache,
        pins=pins,
        on_event=on_event,
    )
    return engine, pool


def graph(name: str = "m") -> Graph:
    return Graph(
        nodes={
            "load": GraphNode("pins.load", {"name": name}),
            "use": GraphNode("pins.use", {"model": Link("load", "model")}),
        }
    )


def resource_id_of(pool: ResidentPool) -> str:
    (item,) = pool.details()
    return resident_resource_id(item.item_id)


def test_run_pins_references_and_unpins_at_run_end() -> None:
    async def scenario() -> None:
        pins = ResourcePins()
        observed: list[bool] = []
        pool_box: list[ResidentPool] = []

        def on_event(event: EngineEvent) -> None:
            # At the downstream node's completion the loader's output is
            # held only in the run's `produced` dict - exactly the state
            # the pin must make visible.
            if event.kind == "node_finished" and event.node_id == "use":
                observed.append(pins.pinned(resource_id_of(pool_box[0])))

        engine, pool = build(pins, MemoryLRUCache(), on_event)
        pool_box.append(pool)
        await engine.run(graph("during"), ["use"])
        assert observed == [True]
        assert not pins.pinned(resource_id_of(pool))  # unwound at run end

    run_scenario(scenario())


def test_manual_unload_preserves_models_held_by_a_live_run() -> None:
    async def scenario() -> None:
        pins = ResourcePins()
        engine, pool = build(pins, MemoryLRUCache())
        shared = Graph(
            nodes={
                "primary": GraphNode("pins.load", {"name": "held"}),
                "additional": GraphNode("pins.load", {"name": "additional"}),
                "view": GraphNode(
                    "pins.view",
                    {
                        "primary": Link("primary", "model"),
                        "additional": Link("additional", "model"),
                    },
                ),
                "use": GraphNode("pins.use", {"model": Link("view", "model")}),
            }
        )
        await engine.run(shared, ["view"])
        before = pool.details()
        assert len(before) == 2
        assert all(item.in_use is False for item in before)
        await engine.run(graph("unused"), ["use"])
        entered, finish = asyncio.Event(), asyncio.Event()

        async def publish(run_id: str, node_id: str, outputs: Mapping[str, object]) -> None:
            if node_id == "view":
                entered.set()
                await finish.wait()

        execution = replace(engine.pin_execution(), publish_outputs=publish)
        running = asyncio.create_task(engine.run(shared, ["use"], execution=execution))
        try:
            async with asyncio.timeout(10):
                await entered.wait()
                for device in ("ram", "vram:cuda:0", "vram:cuda:1"):
                    assert (
                        await pool.shed(
                            PressureSignal(
                                device, 1000, items=tuple(item.item_id for item in before)
                            )
                        )
                        == 0
                    )
                assert await pool.shed(PressureSignal("vram:cuda:0", 1000)) == 400
                assert await pool.shed(PressureSignal("vram:cuda:1", 1000)) == 0
                assert await pool.shed(PressureSignal("ram", 1000)) == 100
                during = pool.details()
                assert len(during) == 2
                assert all(item.in_use is True for item in during)
                assert [item.bytes_by_residency for item in during] == [
                    item.bytes_by_residency for item in before
                ]
                finish.set()
                result = await running
                assert result.outputs["use"]["name"].resolve() == "held"
            assert all(item.in_use is False for item in pool.details())
            assert await pool.shed(PressureSignal("vram:cuda:0", 800)) == 800
            assert pool.footprint("vram:cuda:1") == 0
            assert pool.footprint("ram") == 200
            assert await pool.shed(PressureSignal("ram", 200)) == 200
            assert pool.details() == []
        finally:
            finish.set()
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    run_scenario(scenario())


def test_condemned_cache_hit_is_a_miss_and_recomputes() -> None:
    async def scenario() -> None:
        pins = ResourcePins()
        cache = MemoryLRUCache()
        engine, pool = build(pins, cache)

        first = await engine.run(graph("stale"), ["use"])
        assert "load" in first.executed
        resource_id = resource_id_of(pool)

        # A release happened: caches invalidated, resource condemned. (The
        # invalidation half is what drop_referencing does; condemning while
        # the entry survives simulates the stale-read window of a cache
        # whose get() truly suspends.)
        assert pins.condemn(resource_id)

        second = await engine.run(graph("stale"), ["use"])
        # The hit still referencing the condemned resource must not be
        # served; the loader reruns and produces a fresh resident.
        assert "load" in second.executed

    run_scenario(scenario())
