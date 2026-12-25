"""The isolated-worker memory relay. A governor in the engine process
governs a ResidentPool living in a worker child: footprints and details
arrive as pushed snapshots. Device unloading and RAM release cross the
two-phase gate with live pins, in-flight holds and use tokens; terminal
release also invalidates caches. No ReleaseGuard means no remote unload."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, Invocation
from dinkster_graph import Graph, GraphNode, Link
from dinkster_memory import (
    GovernorReservationService,
    MemoryGovernor,
    PressureSignal,
    Shedder,
)
from dinkster_memory.resident import ResidentPool
from dinkster_schema import Node, NodeSchema, Output, TypeExpr
from dinkster_values import (
    COST_META_KEY,
    ResourcePins,
    TypeRegistry,
    register_core_types,
    register_resident_type,
    resident_resource_id,
)
from dinkster_workers import DeviceMap, GroupIsolatedWorker, IsolatedWorker, ReleaseGuard
from dinkster_workers.boundary import ValueCodec, read_frame
from dinkster_workers.host import serve_connection
from dinkster_workers.in_process import InProcessWorker
from dinkster_workers.session import BoundarySession

from tests.async_scenarios import run_scenario

TESTS_DIR = Path(__file__).parent

VRAM0 = "vram:cuda:0"
VRAM1 = "vram:cuda:1"
CONSUMER = "memorypack:models"


def core_registry() -> TypeRegistry:
    registry = TypeRegistry()
    register_core_types(registry)
    return registry


@asynccontextmanager
async def hosted_pool(
    pool: Shedder,
    guard: ReleaseGuard,
    *,
    governor: MemoryGovernor | None = None,
    node_types: Mapping[str, type[Node]] | None = None,
    process_resource_tasks: set[asyncio.Task[None]] | None = None,
    process_acknowledged_invocations: set[asyncio.Task[None]] | None = None,
) -> AsyncIterator[BoundarySession]:
    registry = core_registry()
    worker = InProcessWorker(node_types or {}, registry)
    accepted: asyncio.Future[asyncio.Task[None]] = asyncio.get_running_loop().create_future()

    async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        accepted.set_result(task)
        await serve_connection(
            reader,
            writer,
            pack_name="pool",
            worker=worker,
            schemas=worker.schemas,
            planner=None,
            consumers={"pool": pool},
            codec=ValueCodec(registry),
            process_resource_tasks=process_resource_tasks,
            process_acknowledged_invocations=process_acknowledged_invocations,
        )

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    address = server.sockets[0].getsockname()
    reader, writer = await asyncio.open_connection(address[0], address[1])
    host_task = await accepted
    parent_registry = core_registry()
    session = BoundarySession(
        parent_registry,
        role="test",
        pack="pool",
        codec=ValueCodec(parent_registry),
        release_guard=guard,
        governor=governor,
    )
    try:
        await session.begin(reader, writer, timeout=2)
        yield session
    finally:
        with suppress(Exception):
            await session.send({"type": "shutdown"}, [])
        try:
            await session.close()
            await asyncio.wait_for(host_task, 2)
        finally:
            server.close()
            await server.wait_closed()


def test_worker_scratch_pool_returns_only_measured_bytes_before_admission() -> None:
    class Scratch:
        held = 800

        def footprint_devices(self) -> tuple[str, ...]:
            return (VRAM0,)

        def footprint(self, device: str) -> int:
            return self.held if device == VRAM0 else 0

        async def shed(self, pressure: PressureSignal) -> int:
            # Some discarded pages stay in the allocator's spare pool.
            self.held -= min(pressure.bytes_needed, 150)
            return pressure.bytes_needed

    async def scenario() -> None:
        governor = MemoryGovernor()
        async with hosted_pool(Scratch(), ReleaseGuard(ResourcePins(), ()), governor=governor):
            assert await eventually(lambda: governor.footprint(VRAM0) == 800)
            assert governor.status()[VRAM0]["budgetBytes"] is None
            governor.set_budget(VRAM0, 1000)
            assert await governor.shed(VRAM0, 200) == 150
            assert governor.footprint(VRAM0) == 650
            async with governor.reserve(VRAM0, 450, timeout=2):
                assert governor.available(VRAM0) == 0

    run_scenario(scenario())


def write_manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "dinkster-pack.toml"
    manifest.write_text(
        '[pack]\nname = "memorypack"\npublisher = "dinkster"\n'
        'type-namespaces = ["mem"]\n\n[pack.entry]\n'
        'nodes = "memorypack_nodes:NODES"\ntypes = "memorypack_nodes:register_types"\n'
        'consumers = "memorypack_nodes:memory_consumers"\n'
    )
    return manifest


def write_reserved_manifest(tmp_path: Path) -> Path:
    manifest = write_manifest(tmp_path)
    with manifest.open("a") as stream:
        stream.write('reservations = "dinkster_workers.reservations:plan_reservations"\n')
    return manifest


def relay_worker(
    tmp_path: Path, registry: TypeRegistry, governor: MemoryGovernor, **kwargs: object
) -> IsolatedWorker:
    return IsolatedWorker(
        write_manifest(tmp_path),
        registry,
        extra_env={"PYTHONPATH": str(TESTS_DIR)},
        governor=governor,
        **kwargs,  # type: ignore[arg-type]
    )


def observe_memory_reports(
    worker: IsolatedWorker, monkeypatch: pytest.MonkeyPatch
) -> asyncio.Queue[None]:
    reports: asyncio.Queue[None] = asyncio.Queue()
    original = worker._session._apply_measured
    initial_report = True

    def apply_measured(header: Mapping[str, Any]) -> None:
        nonlocal initial_report
        original(header)
        if header.get("type") == "memoryReport":
            # The report after memoryDevices, not the one after hello, completes startup.
            if initial_report:
                initial_report = False
            else:
                reports.put_nowait(None)

    monkeypatch.setattr(worker._session, "_apply_measured", apply_measured)
    return reports


def make_engine(
    registry: TypeRegistry,
    worker: IsolatedWorker,
    *,
    cache: MemoryLRUCache | None = None,
    pins: ResourcePins | None = None,
) -> Engine:
    return Engine(
        schemas=dict(worker.schemas),
        registry=registry,
        worker=worker,
        cache=cache if cache is not None else MemoryLRUCache(),
        pins=pins,
    )


def load_graph(name: str = "sd15.safetensors", vram: int = 400, ram: int = 300) -> Graph:
    return Graph(
        nodes={
            "load": GraphNode("mem.load", {"name": name, "vram": vram, "ram": ram}),
        }
    )


async def eventually(predicate: Callable[[], bool], timeout: float = 8.0) -> bool:
    """Snapshot pushes race the invocation result; poll for the frame."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            return False
        await asyncio.sleep(0.02)
    return True


def consumer_footprint(governor: MemoryGovernor, device: str) -> int:
    consumers = governor.status().get(device, {}).get("consumers", {})
    return int(consumers.get(CONSUMER, 0))  # type: ignore[union-attr, arg-type]


def test_relay_announces_reports_and_details(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000, "ram": 1000})
        registry = core_registry()
        manifest = write_manifest(tmp_path)
        with manifest.open("a") as stream:
            stream.write('reservations = "memorypack_nodes:reserve_load"\n')
        worker = IsolatedWorker(
            manifest,
            registry,
            extra_env={"PYTHONPATH": str(TESTS_DIR)},
            governor=governor,
            reservations=GovernorReservationService(governor),
        )
        available: list[int | None] = []
        governor.subscribe_reserved(
            lambda device, total: available.append(governor.available(device))
        )
        await worker.start()
        try:
            # Registered from the hello handshake, before any invocation:
            # the consumer's name is discoverable through status.
            assert CONSUMER in governor.status()[VRAM0]["consumers"]  # type: ignore[operator]

            engine = make_engine(registry, worker)
            await engine.run(load_graph(vram=400, ram=300), ["load"])

            # The 500-byte load becomes a 300-byte resident, never 1000 free.
            assert available == [500, 700]
            assert consumer_footprint(governor, VRAM0) == 400
            assert consumer_footprint(governor, "ram") == 300

            # The detail contract crossed too: stable ID, human name.
            items = governor.details()[CONSUMER]
            assert len(items) == 1
            assert items[0].display_name == "sd15.safetensors"
            assert items[0].bytes_by_residency[VRAM0] == 400
            assert items[0].bytes_by_residency["ram"] == 300
            assert items[0].in_use is None
            assert await governor.shed(VRAM0, 400) == 0
            assert consumer_footprint(governor, VRAM0) == 400
        finally:
            await worker.close()
        # Close unregisters the proxies: the dead worker's bytes are gone
        # from the governor's view, not frozen at their last report.
        assert CONSUMER not in governor.status()[VRAM0]["consumers"]  # type: ignore[operator]

    run_scenario(scenario())


def test_allocator_reclaims_on_mapped_gpu_within_existing_grant(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM1: 1000})
        calls = []

        class Peer:
            def footprint(self, device: str) -> int:
                return 300 if device == VRAM1 else 0

            async def shed(self, pressure: PressureSignal) -> int:
                calls.append((pressure.device, pressure.bytes_needed, governor.reserved(VRAM1)))
                return 125

        governor.register_shedder(Peer())
        registry = core_registry()
        manifest = write_manifest(tmp_path)
        with manifest.open("a") as stream:
            stream.write('reservations = "memorypack_nodes:reserve_stream"\n')
        worker = IsolatedWorker(
            manifest,
            registry,
            extra_env={"PYTHONPATH": str(TESTS_DIR)},
            governor=governor,
            reservations=GovernorReservationService(governor),
            device_map=DeviceMap({"cuda:0": "cuda:1"}),
        )
        await worker.start()
        try:
            graph = Graph(nodes={"hold": GraphNode("mem.hold", {"milliseconds": 0})})
            result = await make_engine(registry, worker).run(graph, ["hold"])
            assert calls == [(VRAM1, 200, 700)]
            assert result.outputs["hold"]["done"].resolve() == "125"
            assert result.outputs["hold"]["grant"].resolve() == 700
            assert governor.reserved(VRAM1) == 0
        finally:
            await worker.close()

    run_scenario(scenario())


def test_vram_shed_crosses_and_rescores_immediately(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000, "ram": 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(tmp_path, registry, governor, release_guard=guard)
        await worker.start()
        try:
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            result = await engine.run(load_graph(vram=400, ram=300), ["load"])
            assert await eventually(lambda: consumer_footprint(governor, VRAM0) == 400)

            freed = await governor.shed(VRAM0, 400)
            assert freed == 400
            # The shed reply carried a fresh snapshot, applied before the
            # proxy returned: admission rescoring sees the freed bytes now,
            # not at the next push.
            assert consumer_footprint(governor, VRAM0) == 0
            # Advisory unloading only: the host/offload copy stays.
            assert consumer_footprint(governor, "ram") == 300

            # Identity survived - the stub still resolves in the child.
            model = result.outputs["load"]["model"]
            use = Graph(
                nodes={
                    "load": GraphNode("mem.load", {"name": "sd15.safetensors"}),
                    "use": GraphNode("mem.use", {"model": Link("load", "model")}),
                }
            )
            assert model.fingerprint.startswith("resident:")
            rerun = await engine.run(use, ["use"])
            assert rerun.outputs["use"]["name"].resolve() == "sd15.safetensors"
        finally:
            await worker.close()

    run_scenario(scenario())


@pytest.mark.parametrize("probe_failure", [False, True])
def test_compat_vram_reservation_gates_isolated_admission(
    tmp_path: Path, probe_failure: bool
) -> None:
    """A failed parent admission must reply even if a device probe raises."""

    def unavailable(_: str) -> int:
        raise OSError("device query failed")

    async def scenario() -> None:
        governor = MemoryGovernor(
            {VRAM0: 500 if probe_failure else 300, "ram": 1000},
            free_vram=unavailable if probe_failure else None,
        )
        registry = core_registry()
        worker = IsolatedWorker(
            write_reserved_manifest(tmp_path),
            registry,
            extra_env={"PYTHONPATH": str(TESTS_DIR)},
            governor=governor,
            reservations=GovernorReservationService(governor),
        )
        await worker.start()
        try:
            engine = make_engine(registry, worker)
            loaded = await engine.run(load_graph(vram=400, ram=300), ["load"])
            model = loaded.outputs["load"]["model"]
            result = await worker.invoke(
                Invocation(
                    invocation_id="use-denied",
                    node_id="use",
                    node_type="mem.use",
                    inputs={"model": model},
                    effective_schema=worker.schemas["mem.use"],
                )
            )
            assert result.error is not None
            assert "memory admission failed" in result.error.message
            if probe_failure:
                assert "OSError" in result.error.message
            assert governor.reserved(VRAM0) == 0
        finally:
            await worker.close()

    run_scenario(scenario())


def wire_gate(cache: MemoryLRUCache) -> tuple[ResourcePins, ReleaseGuard]:
    """The full gate composition (DESIGN 3.10): one ResourcePins shared by the
    engine and the guard, and every parent cache as an invalidator."""
    pins = ResourcePins()
    return pins, ReleaseGuard(pins=pins, invalidators=(cache.drop_referencing,))


def test_ram_release_crosses_the_gate_and_recomputes(tmp_path: Path) -> None:
    """With the guard wired and no run holding pins, --cache-ram works
    across the boundary: the child's strong reference drops, and the next
    run recomputes through an honest cache miss - never a dangling stub."""

    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000, "ram": 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(tmp_path, registry, governor, release_guard=guard)
        await worker.start()
        try:
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            await engine.run(load_graph(vram=400, ram=300), ["load"])
            assert await eventually(lambda: consumer_footprint(governor, "ram") == 300)

            freed = await governor.shed("ram", 300)
            assert freed == 300
            # The result frame's snapshot arrived with the reply: releasing
            # drops the resident outright, every lane included.
            assert consumer_footprint(governor, "ram") == 0
            assert consumer_footprint(governor, VRAM0) == 0

            # The gate invalidated the parent cache before the child
            # dropped: rerunning recomputes the loader and works.
            use = Graph(
                nodes={
                    "load": GraphNode("mem.load", {"name": "sd15.safetensors"}),
                    "use": GraphNode("mem.use", {"model": Link("load", "model")}),
                }
            )
            rerun = await engine.run(use, ["use"])
            assert "load" in rerun.executed  # recompute, not a stale stub
            assert rerun.outputs["use"]["name"].resolve() == "sd15.safetensors"
        finally:
            await worker.close()

    run_scenario(scenario())


def test_full_release_visits_all_consumers_and_preserves_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000, "ram": 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(tmp_path, registry, governor, release_guard=guard)
        reports = observe_memory_reports(worker, monkeypatch)
        await worker.start()
        try:
            await asyncio.wait_for(reports.get(), 8)
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            await engine.run(load_graph(vram=0, ram=0), ["load"])
            token = worker.instance_token
            assert token is not None
            assert len(cache) == 1
            await asyncio.wait_for(reports.get(), 8)

            results = await worker.full_release("maintenance-1", token)
            assert results.status == "complete"
            assert results.consumers == (
                {"consumer": "models", "status": "complete"},
                {"consumer": "zero-cost", "status": "complete"},
            )
            assert len(cache) == 0
            assert worker.instance_token == token

            use = Graph(
                nodes={
                    "load": GraphNode("mem.load", {"name": "sd15.safetensors"}),
                    "use": GraphNode("mem.use", {"model": Link("load", "model")}),
                }
            )
            rerun = await engine.run(use, ["use"])
            assert "load" in rerun.executed
            assert rerun.outputs["use"]["name"].resolve() == "sd15.safetensors"
            assert worker.instance_token == token

            for _ in rerun.executed:
                await asyncio.wait_for(reports.get(), 8)
            repeated = await worker.full_release("maintenance-2", token)
            assert repeated.status == "complete"
            assert all(result["status"] == "complete" for result in repeated.consumers)
        finally:
            await worker.close()

    run_scenario(scenario())


def test_consumer_factory_is_enumerated_once_and_shared_with_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        registry = core_registry()
        worker = relay_worker(
            tmp_path,
            registry,
            MemoryGovernor({"ram": 1000}),
            release_guard=ReleaseGuard(ResourcePins(), ()),
        )
        reports = observe_memory_reports(worker, monkeypatch)
        await worker.start()
        try:
            await asyncio.wait_for(reports.get(), 8)
            cache = MemoryLRUCache()
            engine = make_engine(registry, worker, cache=cache)
            graph = Graph(nodes={"state": GraphNode("mem.consumer_state", {})})
            before = await engine.run(graph, ["state"])
            assert before.outputs["state"]["created"].resolve() == 1
            assert before.outputs["state"]["live"].resolve() == 1
            token = worker.instance_token
            assert token is not None
            await asyncio.wait_for(reports.get(), 8)
            result = await worker.full_release("factory", token)
            assert result.status == "complete"
            cache.clear()
            after = await engine.run(graph, ["state"])
            assert after.outputs["state"]["created"].resolve() == 1
            assert after.outputs["state"]["live"].resolve() == 0
        finally:
            await worker.close()

    run_scenario(scenario())


@pytest.mark.parametrize("other_connection", [False, True])
def test_full_release_settles_completed_invocation_cleanup(
    monkeypatch: pytest.MonkeyPatch, other_connection: bool
) -> None:
    import inspect
    import weakref

    import numpy as np
    from dinkster_workers import host

    async def scenario() -> None:
        entered, finish = asyncio.Event(), asyncio.Event()
        query_dispatched = asyncio.Event()
        execute_entered, execute_finish = asyncio.Event(), asyncio.Event()
        to_thread = asyncio.to_thread
        query_seen = False
        pool = ResidentPool()
        storage: list[weakref.ReferenceType[Any]] = []

        async def hold_cleanup(function, *args, **kwargs):
            if function.__name__ == "close_staging":
                closed = inspect.getclosurevars(function).nonlocals["staging_closed"]
                if closed.is_set():
                    entered.set()
                    await finish.wait()
            return await to_thread(function, *args, **kwargs)

        async def observe_query(reader):
            nonlocal query_seen
            # Re-entering the reader means the preceding query was dispatched;
            # its task is queued before this event wakes the test driver.
            if query_seen:
                query_dispatched.set()
            frame = await read_frame(reader)
            if frame is not None and frame[0].get("type") == "memoryFreeQuery":
                query_seen = True
            return frame

        monkeypatch.setattr(asyncio, "to_thread", hold_cleanup)
        monkeypatch.setattr(host, "read_frame", observe_query)

        class Calculate(Node):
            @classmethod
            def define_schema(cls) -> NodeSchema:
                return NodeSchema(
                    node_type="test.calculate",
                    idempotent=False,
                    body=(Output("value", TypeExpr.concrete("INT")),),
                )

            @classmethod
            async def execute(cls) -> Mapping[str, object]:
                value = np.array([3, -8])
                pool.rid_for(value)
                storage.append(weakref.ref(value))
                execute_entered.set()
                await execute_finish.wait()
                return cls.outputs(value=int(value.sum()))

        resources: set[asyncio.Task[None]] = set()
        acknowledged: set[asyncio.Task[None]] = set()
        async with AsyncExitStack() as stack:
            session = await stack.enter_async_context(
                hosted_pool(
                    pool,
                    ReleaseGuard(ResourcePins(), ()),
                    node_types={"test.calculate": Calculate},
                    process_resource_tasks=resources,
                    process_acknowledged_invocations=acknowledged,
                )
            )
            maintenance = session
            if other_connection:
                maintenance = await stack.enter_async_context(
                    hosted_pool(
                        pool,
                        ReleaseGuard(ResourcePins(), ()),
                        process_resource_tasks=resources,
                        process_acknowledged_invocations=acknowledged,
                    )
                )
            token = maintenance.instance_token
            assert token is not None
            engine = Engine(
                schemas=session.schemas,
                registry=core_registry(),
                worker=session,
                cache=MemoryLRUCache(),
            )
            graph = Graph(nodes={"calculate": GraphNode("test.calculate")})
            running = asyncio.create_task(engine.run(graph, ["calculate"]))
            try:
                await execute_entered.wait()
                refused = await maintenance.full_release("active", token)
                assert refused.status == "busy"
                assert refused.consumers == ({"consumer": "pool", "status": "busy"},)
                assert storage[0]() is not None
                query_seen = False
                query_dispatched.clear()
                execute_finish.set()
                result = await running
                assert result.outputs["calculate"]["value"].resolve() == -5
                await entered.wait()
                freeing = asyncio.create_task(maintenance.full_release("completed", token))
                await query_dispatched.wait()
                finish.set()
                released = await freeing
                assert released.status == "complete"
                assert released.consumers == ({"consumer": "pool", "status": "complete"},)
                assert storage[0]() is None
                rerun = await engine.run(graph, ["calculate"])
                assert rerun.outputs["calculate"]["value"].resolve() == -5
            finally:
                finish.set()
                execute_finish.set()
                await asyncio.gather(running, return_exceptions=True)

    run_scenario(scenario())


def test_full_release_refuses_active_worker_invocation(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 1000})
        registry = core_registry()
        worker = relay_worker(
            tmp_path,
            registry,
            governor,
            release_guard=ReleaseGuard(ResourcePins(), ()),
        )
        await worker.start()
        entered = tmp_path / "entered"
        finish = tmp_path / "finish"
        try:
            engine = make_engine(registry, worker)
            running = asyncio.create_task(
                engine.run(
                    Graph(
                        nodes={
                            "hold": GraphNode(
                                "mem.thread_hold", {"entered": str(entered), "finish": str(finish)}
                            )
                        }
                    ),
                    ["hold"],
                )
            )
            assert await eventually(entered.exists)
            token = worker.instance_token
            assert token is not None
            results = await worker.full_release("maintenance-active", token)
            assert results.status == "busy"
            assert results.consumers == (
                {"consumer": "models", "status": "busy"},
                {"consumer": "zero-cost", "status": "busy"},
            )
            finish.touch()
            assert (await running).outputs["hold"]["done"].resolve() == "done"
        finally:
            finish.touch()
            await worker.close()

    run_scenario(scenario())


def test_full_release_refuses_pinned_resident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000, "ram": 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(tmp_path, registry, governor, release_guard=guard)
        reports = observe_memory_reports(worker, monkeypatch)
        await worker.start()
        try:
            await asyncio.wait_for(reports.get(), 8)
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            await engine.run(load_graph(), ["load"])
            assert await eventually(lambda: len(governor.details().get(CONSUMER, ())) == 1)
            resource_id = resident_resource_id(governor.details()[CONSUMER][0].item_id)
            assert pins.pin(resource_id)
            token = worker.instance_token
            assert token is not None
            await asyncio.wait_for(reports.get(), 8)

            results = await worker.full_release("maintenance-busy", token)
            assert results.status == "complete"
            assert results.consumers[0] == {"consumer": "models", "status": "busy"}
            assert results.consumers[1]["status"] == "complete"
            assert not pins.condemned(resource_id)
            assert consumer_footprint(governor, "ram") == 300

            pins.unpin(resource_id)
            results = await worker.full_release("maintenance-complete", token)
            assert results.status == "complete"
            assert all(result["status"] == "complete" for result in results.consumers)
        finally:
            await worker.close()

    run_scenario(scenario())


@pytest.fixture
def manifests(tmp_path: Path) -> list[Path]:
    paths: list[Path] = []
    for pack in ("alpha", "beta"):
        root = tmp_path / pack
        root.mkdir()
        manifest = root / "dinkster-pack.toml"
        manifest.write_text(
            f'[pack]\nname = "{pack}"\npublisher = "dinkster"\n'
            'type-namespaces = ["mem"]\n\n[pack.entry]\n'
            'nodes = "memorypack_nodes:NODES"\n'
            'types = "memorypack_nodes:register_types"\n'
            'consumers = "memorypack_nodes:memory_consumers"\n'
        )
        paths.append(manifest)
    return paths


@pytest.mark.parametrize("full_release", [False, True])
def test_group_charges_one_pool_across_member_lifetimes(
    manifests: list[Path], full_release: bool
) -> None:
    async def scenario() -> None:
        registry = core_registry()
        governor = MemoryGovernor({"ram": 1000, VRAM0: 1000})
        group = GroupIsolatedWorker(
            "shared",
            manifests,
            registry,
            extra_env={"PYTHONPATH": str(TESTS_DIR)},
            governor=governor,
            release_guard=ReleaseGuard(ResourcePins(), ()),
        )
        await group.start()
        try:
            for name, available in (("alpha", 700), ("beta", 400)):
                engine = make_engine(registry, cast("Any", group.members[name]))
                await engine.run(
                    load_graph(name, vram=200 if full_release else 0, ram=300), ["load"]
                )
                assert await eventually(
                    lambda target=available: governor.available("ram") == target
                )
            await cast("Any", group.members["alpha"])._session.close()
            assert governor.available("ram") == 400
            if full_release:
                assert governor.available(VRAM0) == 600
                beta = group.members["beta"]
                token = beta.instance_token
                assert token is not None
                assert (await beta.full_release("free-group", token)).status == "complete"
                assert governor.available(VRAM0) == 1000
            else:
                assert await governor.shed("ram", 600) == 600
            assert governor.available("ram") == 1000
        finally:
            await group.close()

    run_scenario(scenario())


def test_group_full_release_stays_busy_until_cancelled_thread_settles(
    tmp_path: Path, manifests: list[Path]
) -> None:
    async def scenario() -> None:
        registry = core_registry()
        group = GroupIsolatedWorker(
            "shared",
            manifests,
            registry,
            extra_env={"PYTHONPATH": str(TESTS_DIR)},
            release_guard=ReleaseGuard(ResourcePins(), ()),
        )
        await group.start()
        entered = tmp_path / "entered"
        finish = tmp_path / "finish"
        alpha = group.members["alpha"]
        beta = group.members["beta"]
        running = asyncio.create_task(
            make_engine(registry, cast("Any", alpha)).run(
                Graph(
                    nodes={
                        "hold": GraphNode(
                            "mem.thread_hold",
                            {"entered": str(entered), "finish": str(finish)},
                        )
                    }
                ),
                ["hold"],
            )
        )
        try:
            assert await eventually(entered.exists)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(running, 8)
            await asyncio.wait_for(cast("Any", alpha)._session.close(), 8)
            token = beta.instance_token
            assert token is not None
            refused = await beta.full_release("while-thread-active", token)
            assert refused.status == "busy"
            assert all(item["status"] == "busy" for item in refused.consumers)
            finish.touch()
            async with asyncio.timeout(8):
                while True:
                    completed = await beta.full_release("after-thread", token)
                    if completed.status != "busy":
                        break
            assert completed.status == "complete"
        finally:
            finish.touch()
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)
            await group.close()

    run_scenario(scenario())


@pytest.mark.parametrize("device", ["ram", VRAM0])
def test_live_run_refuses_worker_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """A run starting after idle telemetry protects its model across the boundary."""

    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000, "ram": 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(tmp_path, registry, governor, release_guard=guard)
        await worker.start()
        try:
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            await engine.run(load_graph(vram=400, ram=300), ["load"])
            assert await eventually(lambda: len(governor.details().get(CONSUMER, ())) == 1)
            item_id = governor.details()[CONSUMER][0].item_id
            resource_id = resident_resource_id(item_id)
            assert governor.details()[CONSUMER][0].in_use is False
            await engine.run(load_graph("unused"), ["load"])

            entered, finish = asyncio.Event(), asyncio.Event()

            async def publish(run_id: str, node_id: str, outputs: Mapping[str, object]) -> None:
                entered.set()
                await finish.wait()

            execution = replace(engine.pin_execution(), publish_outputs=publish)
            running = asyncio.create_task(engine.run(load_graph(), ["load"], execution=execution))
            nbytes = 300 if device == "ram" else 400
            try:
                async with asyncio.timeout(10):
                    await entered.wait()
                    assert (
                        await governor.shed(device, nbytes, consumers=[CONSUMER], items=[item_id])
                        == 0
                    )
                    assert await governor.shed(device, nbytes, consumers=[CONSUMER]) == nbytes
                    assert await governor.shed(device, nbytes, consumers=[CONSUMER]) == 0
                    assert consumer_footprint(governor, device) == nbytes
                    active = next(
                        item for item in governor.details()[CONSUMER] if item.item_id == item_id
                    )
                    assert active.in_use is True
                    finish.set()
                    await running
            finally:
                finish.set()
                if not running.done():
                    running.cancel()
                await asyncio.gather(running, return_exceptions=True)

            active = next(item for item in governor.details()[CONSUMER] if item.item_id == item_id)
            assert active.in_use is False
            freed = await governor.shed(device, nbytes, consumers=[CONSUMER], items=[item_id])
            assert freed == nbytes
            assert consumer_footprint(governor, device) == 0
            assert pins.condemned(resource_id) is (device == "ram")
            if device == VRAM0:
                # Advisory unload preserves identity and cached references.
                rerun = await engine.run(load_graph(), ["load"])
                assert rerun.cached == ("load",)

            adopting, resume = asyncio.Event(), asyncio.Event()
            to_thread = asyncio.to_thread

            async def hold_adoption(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
                if function.__name__ == "adopt":
                    adopting.set()
                    await resume.wait()
                return await to_thread(function, *args, **kwargs)

            monkeypatch.setattr(asyncio, "to_thread", hold_adoption)
            handoff = asyncio.create_task(engine.run(load_graph("handoff"), ["load"]))
            try:
                async with asyncio.timeout(10):
                    await adopting.wait()
                    assert await eventually(
                        lambda: any(
                            i.display_name == "handoff" for i in governor.details()[CONSUMER]
                        )
                    )
                    item = next(
                        i for i in governor.details()[CONSUMER] if i.display_name == "handoff"
                    )
                    assert item.in_use is True
                    assert (
                        await governor.shed(
                            device, nbytes, consumers=[CONSUMER], items=[item.item_id]
                        )
                        == 0
                    )
                    resume.set()
                    result = await handoff
                    assert result.executed == ("load",)
                item = next(i for i in governor.details()[CONSUMER] if i.display_name == "handoff")
                assert item.in_use is False
                assert (
                    await governor.shed(device, nbytes, consumers=[CONSUMER], items=[item.item_id])
                    == nbytes
                )
            finally:
                resume.set()
                if not handoff.done():
                    handoff.cancel()
                await asyncio.gather(handoff, return_exceptions=True)
        finally:
            await worker.close()

    run_scenario(scenario())


@pytest.mark.parametrize("device,nbytes", [("ram", 300), (VRAM0, 400)])
def test_worker_unload_refuses_use_started_after_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str, nbytes: int
) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000, "ram": 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(tmp_path, registry, governor, release_guard=guard)
        await worker.start()
        committing, finish = asyncio.Event(), asyncio.Event()
        shedding: asyncio.Task[int] | None = None
        try:
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            loaded = await engine.run(load_graph(), ["load"])
            assert await eventually(lambda: consumer_footprint(governor, VRAM0) == 400)
            send = worker._session.send

            async def hold_commit(header, blobs):
                if header.get("type") == "memoryReleaseCommit":
                    committing.set()
                    await finish.wait()
                await send(header, blobs)

            monkeypatch.setattr(worker._session, "send", hold_commit)
            shedding = asyncio.create_task(governor.shed(device, nbytes, consumers=[CONSUMER]))
            async with asyncio.timeout(10):
                await committing.wait()
                # The invocation completes before commit: only the child's
                # use-clock, not a currently live parent pin, can reject it.
                used = await worker.invoke(
                    Invocation(
                        invocation_id="use-after-proposal",
                        node_id="use",
                        node_type="mem.use",
                        inputs={"model": loaded.outputs["load"]["model"]},
                        effective_schema=worker.schemas["mem.use"],
                    )
                )
                assert used.error is None
                assert used.outputs is not None
                assert used.outputs["name"].resolve() == "sd15.safetensors"
                finish.set()
                assert await shedding == 0
            assert consumer_footprint(governor, device) == nbytes
            assert await governor.shed(device, nbytes, consumers=[CONSUMER]) == nbytes
        finally:
            finish.set()
            if shedding is not None:
                await asyncio.gather(shedding, return_exceptions=True)
            await worker.close()

    run_scenario(scenario())


@pytest.mark.parametrize("device,nbytes", [("ram", 600), (VRAM0, 800)])
def test_fresh_shared_resident_result_survives_competing_release(
    monkeypatch: pytest.MonkeyPatch, device: str, nbytes: int
) -> None:
    async def scenario() -> None:
        unloaded: list[object] = []
        pool = ResidentPool(
            cost_of=lambda obj: {COST_META_KEY: {"ram": 300, VRAM0: 400}}, unload=unloaded.append
        )

        class View:
            _dinkster_resident_owner = object()
            _dinkster_resident_refs = (object(),)

        model = View()

        def registry() -> TypeRegistry:
            result = TypeRegistry()
            register_core_types(result)
            register_resident_type(result, "test.model", table=pool)
            return result

        monkeypatch.setattr(__name__ + ".core_registry", registry)

        class Load(Node):
            @classmethod
            def define_schema(cls) -> NodeSchema:
                return NodeSchema(
                    node_type="test.load",
                    idempotent=False,
                    body=(Output("model", TypeExpr.concrete("test.model")),),
                )

            @classmethod
            def execute(cls) -> Mapping[str, object]:
                return cls.outputs(model=model)

        pins = ResourcePins()
        async with hosted_pool(
            pool, ReleaseGuard(pins, ()), node_types={"test.load": Load}
        ) as session:
            engine = Engine(
                schemas=session.schemas,
                registry=registry(),
                worker=session,
                cache=MemoryLRUCache(),
                pins=pins,
            )
            graph = Graph(nodes={"load": GraphNode("test.load")})
            first = await engine.run(graph, ["load"])
            committing, finish, waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()
            send = session.send
            wait = pins.wait_for_releases

            async def hold_commit(header, blobs):
                if header.get("type") == "memoryReleaseCommit":
                    committing.set()
                    await finish.wait()
                await send(header, blobs)

            async def observe_wait(resources):
                waiting.set()
                await wait(resources)

            monkeypatch.setattr(session, "send", hold_commit)
            monkeypatch.setattr(pins, "wait_for_releases", observe_wait)
            assert session._relay is not None
            proxy = session._relay.proxy("pool", detailed=True)
            shedding = asyncio.create_task(proxy.shed(PressureSignal(device, nbytes)))
            running = None
            try:
                async with asyncio.timeout(10):
                    await committing.wait()
                    running = asyncio.create_task(engine.run(graph, ["load"]))
                    await waiting.wait()
                    finish.set()
                    second = await running
                    assert (
                        second.outputs["load"]["model"].fingerprint
                        == first.outputs["load"]["model"].fingerprint
                    )
                    assert await shedding == 0
                assert pool.footprint(device) == nbytes
                assert not unloaded
                assert await proxy.shed(PressureSignal(device, nbytes)) == nbytes
                assert len(unloaded) == 2
            finally:
                finish.set()
                if running is not None:
                    if not running.done():
                        running.cancel()
                    await asyncio.gather(running, return_exceptions=True)
                await shedding

    run_scenario(scenario())


def test_item_targeted_shed_resolves_only_real_items(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(tmp_path, registry, governor, release_guard=guard)
        await worker.start()
        try:
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            await engine.run(load_graph(vram=400, ram=300), ["load"])
            assert await eventually(lambda: len(governor.details().get(CONSUMER, ())) == 1)
            item_id = governor.details()[CONSUMER][0].item_id

            # An item ID the child cannot resolve frees nothing.
            freed = await governor.shed(VRAM0, 400, consumers=[CONSUMER], items=["no-such-item"])
            assert freed == 0
            assert consumer_footprint(governor, VRAM0) == 400

            # The real ID is "unload this model", across the boundary.
            freed = await governor.shed(VRAM0, 400, consumers=[CONSUMER], items=[item_id])
            assert freed == 400
            assert consumer_footprint(governor, VRAM0) == 0
        finally:
            await worker.close()

    run_scenario(scenario())


def test_admission_sheds_the_child_pool(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(tmp_path, registry, governor, release_guard=guard)
        await worker.start()
        try:
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            await engine.run(load_graph(vram=800, ram=100), ["load"])
            assert await eventually(lambda: consumer_footprint(governor, VRAM0) == 800)

            # 800 held by the child pool + 500 requested > 1000: admission
            # must shed across the boundary, see the freed bytes in the
            # rescore, and grant - not time out on a stale snapshot.
            async with governor.reserve(VRAM0, 500, timeout=8.0):
                assert governor.reserved(VRAM0) == 500
                assert consumer_footprint(governor, VRAM0) == 0
        finally:
            await worker.close()

    run_scenario(scenario())


def test_device_map_translates_snapshot_and_gates_wrong_silicon(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        # A worker pinned to physical GPU 1: its honest "cuda:0" is the
        # parent's "cuda:1".
        governor = MemoryGovernor({VRAM1: 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(
            tmp_path,
            registry,
            governor,
            device_map=DeviceMap({"cuda:0": "cuda:1"}),
            release_guard=guard,
        )
        await worker.start()
        try:
            assert worker.device_map_wire == {
                "mapping": {"cuda:0": "cuda:1"},
                "qualifier": None,
            }
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            await engine.run(load_graph(vram=400, ram=300), ["load"])

            # Snapshot keys crossed into the parent's namespace.
            assert await eventually(lambda: consumer_footprint(governor, VRAM1) == 400)
            assert consumer_footprint(governor, VRAM0) == 0
            status = governor.status()
            assert "unmeasuredProcessConsumers" not in status.get(VRAM0, {})
            missing = status[VRAM1]["unmeasuredProcessConsumers"]
            assert isinstance(missing, list) and len(missing) == 1
            assert missing[0].endswith(":zero-cost")
            assert governor.available(VRAM1) == 600

            # Pressure on the parent's cuda:0 has no counterpart inside this
            # child; forwarding the string through would unload the wrong
            # GPU, so the proxy sheds nothing.
            governor.set_budget(VRAM0, 1000)
            assert await governor.shed(VRAM0, 400) == 0
            assert consumer_footprint(governor, VRAM1) == 400

            # Pressure on the parent's cuda:1 inverts to the child's cuda:0.
            assert await governor.shed(VRAM1, 400) == 400
            assert consumer_footprint(governor, VRAM1) == 0
        finally:
            await worker.close()

    run_scenario(scenario())


def test_dead_worker_holds_nothing_and_frees_nothing(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 1000})
        registry = core_registry()
        cache = MemoryLRUCache()
        pins, guard = wire_gate(cache)
        worker = relay_worker(tmp_path, registry, governor, release_guard=guard)
        await worker.start()
        try:
            engine = make_engine(registry, worker, cache=cache, pins=pins)
            await engine.run(load_graph(vram=400, ram=300), ["load"])
            assert await eventually(lambda: consumer_footprint(governor, VRAM0) == 400)
            proc = worker._proc  # noqa: SLF001 - killing the child on purpose
            assert proc is not None
            proc.kill()
            # The read loop notices and closes the relay: the snapshot dies
            # with the process instead of freezing at its last report.
            assert await eventually(lambda: consumer_footprint(governor, VRAM0) == 0)
            assert await governor.shed(VRAM0, 400) == 0
        finally:
            await worker.close()

    run_scenario(scenario())


def test_bad_consumers_entry_fails_start(tmp_path: Path) -> None:
    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "memorypack"\npublisher = "dinkster"\n'
            'type-namespaces = ["mem"]\n\n[pack.entry]\n'
            'nodes = "memorypack_nodes:NODES"\ntypes = "memorypack_nodes:register_types"\n'
            'consumers = "memorypack_nodes:NODES"\n'  # a list, not a factory
        )
        worker = IsolatedWorker(manifest, core_registry(), extra_env={"PYTHONPATH": str(TESTS_DIR)})
        with pytest.raises(RuntimeError, match="failed to start"):
            await worker.start()
        await worker.close()

    run_scenario(scenario())
