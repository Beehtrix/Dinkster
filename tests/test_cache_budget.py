"""Byte-bounded RAM admission and lazy content-addressed disk replay."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from dinkster_caches import DiskCacheStore, LayeredCache, MemoryLRUCache
from dinkster_engine import Engine, ExecutionError
from dinkster_graph import Graph, GraphNode, Link
from dinkster_memory import (
    MemoryGovernor,
    PressureSignal,
    RamHeadroom,
    SystemMemorySnapshot,
)
from dinkster_protocol import CachedResult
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
    COST_META_KEY,
    EncodedPayload,
    TypeRegistry,
    Value,
    ValueMeta,
    default_encode,
    register_core_types,
)
from dinkster_values.image_codec import image_array_fingerprint, image_array_meta
from dinkster_values.storage import image_input
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario


def entry(nbytes: int, *, device: str = "ram", text: str = "payload") -> dict[str, Value]:
    return {
        "out": Value(
            "STRING",
            text,
            ValueMeta({COST_META_KEY: {device: nbytes}}),
            EncodedPayload("STRING", default_encode(text), None),
        )
    }


def disk_store(root: Path) -> DiskCacheStore:
    registry = TypeRegistry()
    register_core_types(registry)
    return DiskCacheStore(root, registry)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_cropped_images_charge_the_backing_until_the_last_view_leaves(backend: str) -> None:
    frames = np.zeros((2, 8, 12, 3), dtype=np.float32)
    source = frames if backend == "numpy" else pytest.importorskip("torch").from_numpy(frames)
    crop = source[:, 1:5, 3:9, :]
    registry = TypeRegistry()
    registry.register(
        "test.image", fingerprint=image_array_fingerprint("test.image"), meta=image_array_meta
    )

    async def scenario() -> None:
        cache = MemoryLRUCache(max_bytes=frames.nbytes)
        for key, image in (("source", source), ("crop", crop)):
            await cache.put(key, {"image": registry.wrap("test.image", image)})
        assert await cache.get("source") is not None
        assert await cache.get("crop") is not None
        assert cache.footprint("ram") == frames.nbytes
        assert await cache.shed(PressureSignal("ram", 1)) == 0
        assert await cache.get("source") is None
        assert cache.footprint("ram") == frames.nbytes
        assert await cache.shed(PressureSignal("ram", 1)) == frames.nbytes
        assert cache.footprint("ram") == 0
        await cache.set_max_bytes(None)
        for key in ("left", "right"):
            await cache.put(key, {"image": registry.wrap("test.image", frames.copy())})
        assert cache.footprint("ram") == 2 * frames.nbytes

    run_scenario(scenario())


def test_ram_budget_evicts_lru_without_dropping_other_devices() -> None:
    async def scenario() -> None:
        cache = MemoryLRUCache(max_bytes=100)
        await cache.put("gpu", entry(500, device="vram:cuda:0"))
        await cache.put("a", entry(40))
        await cache.put("b", entry(40))
        await cache.get("a")
        await cache.put("c", entry(50))
        assert await cache.get("b") is None
        assert await cache.get("a") is not None
        assert await cache.get("gpu") is not None
        assert cache.footprint("ram") == 90
        assert cache.footprint("vram:cuda:0") == 500
        assert await cache.shed(PressureSignal("vram:cuda:1", 50)) == 0
        assert await cache.shed(PressureSignal("vram:cuda:0", 50)) == 500
        assert cache.footprint("ram") == 90
        assert cache.footprint("vram:cuda:0") == 0

    run_scenario(scenario())


def test_ram_headroom_sheds_idle_results_then_running_ones_large_first() -> None:
    """ComfyUI's RAM rule: an uncapped cache grows while RAM is free; under
    the inactive threshold only results no run uses go, and under the
    active threshold a run's large results go before its small ones, which
    go before idle models."""
    gib, mib = 1024**3, 1024**2

    class Models:
        held = gib

        def footprint(self, device: str) -> int:
            return self.held if device == "ram" else 0

        async def shed(self, pressure: PressureSignal) -> int:
            freed, self.held = self.held, 0
            return freed

    async def scenario() -> None:
        available = 8 * gib

        def reading() -> SystemMemorySnapshot:
            return SystemMemorySnapshot(8 * gib, available, 8 * gib, available, ("test",))

        governor = MemoryGovernor(system_memory=reading, ram_headroom=RamHeadroom(2 * gib, 4 * gib))
        cache, models = MemoryLRUCache(), Models()
        governor.register_shedder(cache, results=True)
        governor.register_shedder(models, priority=10)
        await cache.put("idle", entry(gib, text="idle"))
        with cache.run_scope() as note:
            for key, nbytes in (("large", 600 * mib), ("small", 100 * mib)):
                note(key, key)
                await cache.put(key, entry(nbytes, text=key))
            # Far past an eighth of RAM, but RAM is free.
            assert await governor.relieve_ram() == 0
            assert cache.footprint("ram") == gib + 700 * mib

            # Optional workspace can use spare RAM up to the active headroom without eviction.
            async with governor.reserve_batch({"ram": 7 * gib}, minimums={"ram": gib}) as leases:
                assert leases[0].nbytes == 6 * gib
                assert cache.footprint("ram") == gib + 700 * mib

            # 1.5 GiB short of the inactive threshold: only the idle result goes.
            available = int(2.5 * gib)
            assert await governor.relieve_ram() == gib
            assert (cache.footprint("ram"), models.held) == (700 * mib, gib)

            # 0.5 GiB short of the active threshold: the large result covers it.
            available = int(1.5 * gib)
            assert await governor.relieve_ram() == 600 * mib
            assert (cache.footprint("ram"), models.held) == (100 * mib, gib)

            # Still short: the small result goes, then the idle models.
            assert await governor.relieve_ram() == 100 * mib + gib
            assert (cache.footprint("ram"), models.held) == (0, 0)

    run_scenario(scenario())


IMAGE = TypeExpr.concrete("test.image")
SHAPE = (4, 8, 8, 3)
BATCH_BYTES = int(np.prod(SHAPE))


class Source(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(node_type="test.source", body=(Output("image", IMAGE),))

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(image=np.arange(BATCH_BYTES, dtype=np.uint8).reshape(SHAPE))


class Xor(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.xor",
            body=(
                Input("image", IMAGE, accepts_storage=True),
                Input("mask", TypeExpr.concrete("INT")),
                Output("image", IMAGE),
            ),
        )

    @classmethod
    def execute(cls, image: object, mask: int) -> Mapping[str, object]:
        return cls.outputs(image=np.bitwise_xor(np.asarray(image), np.uint8(mask)))


def image_engine(nodes: list[type[Node]], cache: MemoryLRUCache) -> Engine:
    registry = TypeRegistry()
    register_core_types(registry)
    registry.register(
        "test.image",
        fingerprint=image_array_fingerprint("test.image"),
        meta=image_array_meta,
        input_convert=image_input,
    )
    return Engine(
        schemas=build_schemas(nodes),
        registry=registry,
        worker=InProcessWorker(build_node_types(nodes), registry),
        cache=cache,
    )


def test_a_job_with_more_nodes_than_entries_keeps_every_record_it_notes() -> None:
    """A node that notes again after more other nodes than the cache holds
    entries keeps both keys, and the next job of that node claims them."""

    async def scenario() -> None:
        cache = MemoryLRUCache(max_entries=4)
        with cache.run_scope() as note:
            note("loop", "a")
            await cache.put("a", entry(10, text="a"))
            for index in range(5):
                note(f"other{index}", f"k{index}")
            note("loop", "b")
            await cache.put("b", entry(10, text="b"))
        with cache.run_scope():
            pass
        with cache.run_scope(["loop"]):
            assert await cache.shed(PressureSignal("ram", 1 << 40, running="none")) == 0
        assert await cache.get("a") is not None and await cache.get("b") is not None

    run_scenario(scenario())


def test_budgeted_batch_workflow_matches_unbounded_output_and_peak_stays_bounded() -> None:
    class TrackingCache(MemoryLRUCache):
        def __init__(self, max_bytes: int) -> None:
            super().__init__(max_bytes=max_bytes)
            self.peak_ram = 0

        async def put(self, key: str, outputs: Mapping[str, Value]) -> None:
            await super().put(key, outputs)
            self.peak_ram = max(self.peak_ram, self.footprint("ram"))

    graph = Graph(
        nodes={
            "source": GraphNode("test.source", {}),
            "first": GraphNode("test.xor", {"image": Link("source", "image"), "mask": 0xA5}),
            "second": GraphNode("test.xor", {"image": Link("first", "image"), "mask": 0x3C}),
        }
    )

    async def run(max_bytes: int) -> tuple[bytes, TrackingCache]:
        cache = TrackingCache(max_bytes)
        result = await image_engine([Source, Xor], cache).run(graph, ["second"])
        output = np.asarray(result.outputs["second"]["image"].resolve())
        return output.tobytes(), cache

    async def scenario() -> None:
        expected, _ = await run(BATCH_BYTES * 4)
        actual, constrained = await run(BATCH_BYTES)
        assert actual == expected
        assert constrained.peak_ram == BATCH_BYTES

    run_scenario(scenario())


@pytest.mark.parametrize("interruption", ["cancelled", "failed", "partial"])
def test_interrupted_run_keeps_its_workflows_results_in_use(interruption: str) -> None:
    """A run claims the results of every node in its graph when it starts,
    so one that stops early still keeps what the next full run reuses."""

    class Gate(Node):
        mode = "pass"
        entered = asyncio.Event()

        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.gate",
                body=(Input("image", IMAGE, accepts_storage=True), Output("image", IMAGE)),
                idempotent=False,
            )

        @classmethod
        async def execute(cls, image: object) -> Mapping[str, object]:
            if cls.mode == "fail":
                raise RuntimeError("gate failed")
            if cls.mode == "block":
                cls.entered.set()
                await asyncio.Event().wait()
            return cls.outputs(image=np.asarray(image))

    graph = Graph(
        nodes={
            "source": GraphNode("test.source", {}),
            "first": GraphNode("test.xor", {"image": Link("source", "image"), "mask": 0xA5}),
            "gate": GraphNode("test.gate", {"image": Link("first", "image")}),
            "second": GraphNode("test.xor", {"image": Link("gate", "image"), "mask": 0x3C}),
        }
    )

    async def scenario() -> None:
        cache = MemoryLRUCache()
        engine = image_engine([Source, Xor, Gate], cache)
        await engine.run(graph, ["second"])
        await cache.put("other workflow", entry(7))
        if interruption == "partial":
            await engine.run(graph, ["first"])
        elif interruption == "failed":
            Gate.mode = "fail"
            with pytest.raises(ExecutionError, match="gate failed"):
                await engine.run(graph, ["second"])
        else:
            Gate.mode, Gate.entered = "block", asyncio.Event()
            task = asyncio.create_task(engine.run(graph, ["second"]))
            await Gate.entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        Gate.mode = "pass"
        # Only the other workflow's result is idle.
        assert await cache.shed(PressureSignal("ram", 1 << 40, running="none")) == 7
        rerun = await engine.run(graph, ["second"])
        assert set(rerun.executed) == {"gate"}

    run_scenario(scenario())


def test_admission_does_not_wait_for_disk_and_keeps_worker_values_resident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        memory = MemoryLRUCache(max_bytes=100)
        disk = disk_store(tmp_path)
        cache = LayeredCache(memory, disk, disk_spill_min_bytes=50)
        data = default_encode("resident")
        reads = 0
        released: list[str] = []
        writing = asyncio.Event()
        resume = asyncio.Event()

        async def read(_profile: object) -> bytes:
            nonlocal reads
            reads += 1
            writing.set()
            await resume.wait()
            return data

        payload = EncodedPayload.from_deferred(
            "STRING", "wh-1", "worker-1", len(data), None, read, lambda: released.append("wh-1")
        )
        value = Value("STRING", "resident", ValueMeta({COST_META_KEY: {"ram": 10}}), payload)

        # Admission returns while the disk write is still reading the value.
        await cache.put("key", {"out": value})
        await writing.wait()
        assert await memory.get("key") is not None
        assert await disk.get("key") is None
        resume.set()
        await cache.flush()

        replay = await disk_store(tmp_path).get("key")
        assert replay is not None
        stored = replay["out"].payload
        assert isinstance(stored, EncodedPayload) and stored.data == data
        # The write read the value once and left it in its worker.
        assert reads == 1 and released == []
        assert payload.handle_ref == ("worker-1", "wh-1")
        assert payload.is_deferred_unmaterialized
        # Persisted entries leave RAM without another write, and the layered
        # cache reports and sheds its memory layer as one governed consumer.
        monkeypatch.setattr(disk, "put", None)
        assert cache.footprint("ram") == memory.footprint("ram") == 10
        assert await cache.shed(PressureSignal("ram", 10)) == 10
        assert cache.footprint("ram") == 0

    run_scenario(scenario())


def test_pressure_cannot_overwrite_a_replacement_being_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        memory = MemoryLRUCache(max_bytes=100)
        disk = disk_store(tmp_path)
        cache = LayeredCache(memory, disk, disk_spill_min_bytes=50)
        await cache.put("key", entry(10, text="old"))
        await cache.flush()
        published = asyncio.Event()
        resume = asyncio.Event()
        original = disk.put

        async def pause_after_publish(key: str, outputs: Mapping[str, Value]) -> None:
            await original(key, outputs)
            if outputs["out"].fingerprint == "new":
                published.set()
                await resume.wait()

        monkeypatch.setattr(disk, "put", pause_after_publish)
        await cache.put("key", entry(20, text="new"))
        await published.wait()
        shedding = asyncio.create_task(memory.shed(PressureSignal("ram", 10)))
        try:
            await asyncio.sleep(0)
        finally:
            resume.set()
        assert await shedding == 20
        assert len(memory) == 0
        replay = await disk_store(tmp_path).get("key")
        assert replay is not None and replay["out"].fingerprint == "new"

    run_scenario(scenario())


def test_failed_background_write_is_retried_and_reported_at_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        memory = MemoryLRUCache(max_bytes=100)
        disk = disk_store(tmp_path)
        cache = LayeredCache(memory, disk, disk_spill_min_bytes=50)
        original = disk._write_entry

        def fail(*_args: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(disk, "_write_entry", fail)
        # A full disk does not fail the node that produced the value.
        await cache.put("key", entry(10))
        await cache.flush()
        assert await memory.get("key") == entry(10)
        with pytest.raises(OSError, match="disk full"):
            await memory.shed(PressureSignal("ram", 10))
        assert memory.footprint("ram") == 10
        monkeypatch.setattr(disk, "_write_entry", original)
        assert await memory.shed(PressureSignal("ram", 10)) == 10
        assert await disk_store(tmp_path).get("key") is not None

    run_scenario(scenario())


def test_eviction_does_not_wait_for_the_victims_disk_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        memory = MemoryLRUCache(max_bytes=100)
        disk = disk_store(tmp_path)
        cache = LayeredCache(memory, disk, disk_spill_min_bytes=1)
        writing = asyncio.Event()
        resume = asyncio.Event()
        original = disk.put

        async def slow_put(key: str, outputs: Mapping[str, Value]) -> None:
            writing.set()
            await resume.wait()
            await original(key, outputs)

        monkeypatch.setattr(disk, "put", slow_put)
        await cache.put("a", entry(60, text="a"))
        # Admitting "b" evicts "a" and returns while "a" is being written.
        await cache.put("b", entry(60, text="b"))
        await writing.wait()
        assert await memory.get("a") == entry(60, text="a")
        # A full budget already waits for the disk, so the next result is not
        # cached: the cache never holds more than twice its budget.
        await cache.put("c", entry(60, text="c"))
        assert await memory.get("c") is None
        assert memory.footprint("ram") == 120
        resume.set()
        await cache.flush()
        assert memory.footprint("ram") == 60
        assert await disk_store(tmp_path).get("a") is not None

    run_scenario(scenario())


@pytest.mark.parametrize("operation", ["shed", "admit"])
def test_failed_spill_keeps_the_victim_readable_until_a_write_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    async def scenario() -> None:
        memory = MemoryLRUCache(max_bytes=50)
        disk = disk_store(tmp_path)
        cache = LayeredCache(memory, disk, disk_spill_min_bytes=1)
        await cache.put("dirty", entry(50))
        original = disk._write_entry

        def fail(*_args: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(disk, "_write_entry", fail)
        if operation == "shed":
            with pytest.raises(OSError, match="disk full"):
                await memory.shed(PressureSignal("ram", 50))
        else:
            await cache.put("new", entry(50, text="new"))
            await cache.flush()
            assert await memory.get("new") == entry(50, text="new")
        assert await memory.get("dirty") == entry(50)
        monkeypatch.setattr(disk, "_write_entry", original)
        held = memory.footprint("ram")
        assert await memory.shed(PressureSignal("ram", held)) == held
        assert await memory.get("dirty") is None
        assert await disk_store(tmp_path).get("dirty") is not None

    run_scenario(scenario())


def test_replacing_persisted_value_cannot_resurrect_old_result(tmp_path: Path) -> None:
    async def scenario() -> None:
        memory = MemoryLRUCache(max_bytes=100)
        disk = disk_store(tmp_path)
        cache = LayeredCache(memory, disk, disk_spill_min_bytes=50)
        await cache.put("key", entry(50, text="old"))
        await memory.shed(PressureSignal("ram", 50))
        assert await disk.get("key") is not None
        await cache.put("key", entry(1, text="new"))
        await cache.flush()
        persisted = await disk.get("key")
        assert persisted is not None and persisted["out"].fingerprint == "new"
        await memory.shed(PressureSignal("ram", 1))
        replay = await cache.get("key")
        assert replay is not None and replay["out"].fingerprint == "new"

    run_scenario(scenario())


def test_clear_discards_dirty_values_without_persisting(tmp_path: Path) -> None:
    async def scenario() -> None:
        memory = MemoryLRUCache(max_bytes=100)
        disk = disk_store(tmp_path)
        cache = LayeredCache(memory, disk, disk_spill_min_bytes=1)
        await cache.put("dirty", entry(50))
        assert cache.clear() == 1
        assert await memory.shed(PressureSignal("ram", 100)) == 0
        assert await disk_store(tmp_path).get("dirty") is None

    run_scenario(scenario())


def test_clear_during_slow_hit_does_not_promote_stale_result(tmp_path: Path) -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        resume = asyncio.Event()

        class SlowStore:
            async def get(self, key: str) -> CachedResult | None:
                started.set()
                await resume.wait()
                return CachedResult(entry(50))

            async def put(self, key: str, outputs: Mapping[str, Value]) -> None:
                pass

        memory = MemoryLRUCache(max_bytes=100)
        disk = disk_store(tmp_path)
        cache = LayeredCache(memory, disk, SlowStore(), disk_spill_min_bytes=1)
        getting = asyncio.create_task(cache.get("key"))
        await started.wait()
        cache.clear()
        resume.set()
        assert await getting is None
        assert len(memory) == 0
        assert await disk.get("key") is None

    run_scenario(scenario())
