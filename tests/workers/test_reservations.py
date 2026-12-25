"""Reservation-before-allocation at the worker boundary (DESIGN 3.10).

The engine's lanes bound *execution*; these tests prove the second gate -
*allocation* - holds everywhere it must: the request contracts, the
governor-backed service, the GovernedWorker wrapper, the isolated lease
protocol over the wire, and the native checkpoint policy. The
invariant throughout: a reservation is held across execution and released
on every exit path - success, node error, denial, cancellation, and worker
death.
"""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest
from dinkster_api.v1 import granted_bytes, hold_for_invocation
from dinkster_engine import Invocation, InvocationResult, OnInvocationEvent
from dinkster_memory import (
    BudgetExceeded,
    GovernorReservationService,
    InvocationView,
    MemoryGovernor,
    PressureSignal,
    ReservationRequest,
)
from dinkster_memory.resident import ResidentPool, default_pool
from dinkster_schema import Input, NodeSchema, Output, TypeExpr, elaborate
from dinkster_values import (
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    COST_META_KEY,
    RESOURCE_ID_META_KEY,
    TypeRegistry,
    Value,
    register_core_types,
)
from dinkster_workers import (
    GovernedWorker,
    IsolatedWorker,
)
from dinkster_workers.in_process import await_task_settlement
from dinkster_workers.reservations import (
    invocation_reservations,
    plan_reservations,
)

from tests.async_scenarios import run_scenario

TESTS_DIR = Path(__file__).parents[1]

DIGEST = "blake3:" + "ab" * 32


# -- ReservationRequest contracts ----------------------------------------


def test_direct_fallback_never_overrides_a_managed_zero_grant() -> None:
    async def scenario() -> None:
        device = "vram:cuda:0"
        service = GovernorReservationService(MemoryGovernor({device: 0}))
        async with invocation_reservations(service, None):
            assert granted_bytes(device, default=None) is None
        for plan in ((), (ReservationRequest(device, 100, minimum_bytes=0),)):
            async with invocation_reservations(service, plan):
                assert granted_bytes(device, default=None) == 0
                assert granted_bytes(device, default=100) == 0
                assert granted_bytes("ram", default=None) == 0
        assert granted_bytes(device, default=None) is None
        assert granted_bytes(device) == 0

    run_scenario(scenario())


# -- GovernorReservationService ------------------------------------------


def test_grants_merge_floors_and_use_only_available_incremental_bytes() -> None:
    async def scenario() -> None:
        a, b = "vram:cuda:0", "vram:cuda:1"
        governor = MemoryGovernor({a: 100, b: 60})
        service = GovernorReservationService(governor)
        batch = [
            ReservationRequest(a, 20),
            ReservationRequest(a, 100, 50),
            ReservationRequest(b, 47, 30),
        ]
        async with governor.reserve(a, 29):
            async with service.reserve(batch) as grants:
                assert grants == {a: 71, b: 47}
                assert governor.reserved(a) == 100
                async with service.reserve([ReservationRequest(a, 90, 0)]) as extra:
                    assert extra == {a: 0}
        governor.set_budget(a, 69)
        with pytest.raises(BudgetExceeded):
            async with service.reserve(batch):
                pytest.fail("the required bytes of both requests must fit")
        assert governor.reserved(a) == governor.reserved(b) == 0

    run_scenario(scenario())


def test_service_unwinds_partial_acquisition_on_denial() -> None:
    async def scenario() -> None:
        # disk fits, ram never can: the already-acquired disk reservation
        # must unwind when the ram leg raises.
        governor = MemoryGovernor({"ram": 100, "disk": 20})
        service = GovernorReservationService(governor)
        requests = (
            ReservationRequest("disk", 10),
            ReservationRequest("ram", 200),
        )
        with pytest.raises(BudgetExceeded):
            async with service.reserve(requests):
                raise AssertionError("must not be granted")
        assert governor.reserved("ram") == 0
        assert governor.reserved("disk") == 0

    run_scenario(scenario())


# -- GovernedWorker -------------------------------------------------------


INT = TypeExpr.concrete(CORE_INT)
HOG_SCHEMA = NodeSchema(
    node_type="test.hog",
    display_name="Hog",
    category="test",
    body=(Input("nbytes", INT), Output("nbytes", INT)),
)


def make_invocation(nbytes: int, invocation_id: str = "i1") -> Invocation:
    registry = TypeRegistry()
    register_core_types(registry)
    return Invocation(
        invocation_id=invocation_id,
        node_id="n1",
        node_type="test.hog",
        inputs={"nbytes": registry.wrap(CORE_INT, nbytes)},
        effective_schema=HOG_SCHEMA,
    )


def plan_from_input(invocation: InvocationView) -> Sequence[ReservationRequest]:
    nbytes = invocation.inputs["nbytes"].resolve()
    assert isinstance(nbytes, int)
    return (ReservationRequest("ram", nbytes),) if nbytes else ()


class FakeWorker:
    """Inner worker that records the governor's state at execute time."""

    def __init__(self, governor: MemoryGovernor) -> None:
        self.governor = governor
        self.reserved_during: list[int] = []
        self.prepared: list[str] = []
        self.entered = asyncio.Event()
        self.gate: asyncio.Event | None = None
        self.fail_with: Exception | None = None

    async def prepare(self, node_types: Sequence[str]) -> None:
        self.prepared.extend(node_types)

    async def invoke(
        self,
        invocation: Invocation,
        on_event: OnInvocationEvent | None = None,
    ) -> InvocationResult:
        self.reserved_during.append(self.governor.reserved("ram"))
        self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.fail_with is not None:
            raise self.fail_with
        return InvocationResult(outputs={})


def governed(
    governor: MemoryGovernor, inner: FakeWorker | None = None
) -> tuple[GovernedWorker, FakeWorker]:
    fake = inner or FakeWorker(governor)
    worker = GovernedWorker(
        fake,
        planner=plan_from_input,
        reservations=GovernorReservationService(governor),
    )
    return worker, fake


def observe_reservation_wait(
    governor: MemoryGovernor, monkeypatch: pytest.MonkeyPatch
) -> tuple[asyncio.Event, asyncio.Event]:
    waiting = asyncio.Event()
    withdrawn = asyncio.Event()
    original_wait = governor._cond.wait

    async def wait() -> bool:
        waiting.set()
        try:
            return await original_wait()
        except asyncio.CancelledError:
            withdrawn.set()
            raise

    monkeypatch.setattr(governor._cond, "wait", wait)
    return waiting, withdrawn


def test_governed_worker_holds_reservation_across_execute() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        worker, fake = governed(governor)
        result = await worker.invoke(make_invocation(60))
        assert result.error is None
        assert fake.reserved_during == [60]  # held while executing
        assert governor.reserved("ram") == 0  # released after

    run_scenario(scenario())


def test_planner_protects_credited_storage_during_pressure_and_execution() -> None:
    async def scenario() -> None:
        protected = False

        @contextmanager
        def protect() -> Iterator[int]:
            nonlocal protected
            protected = True
            try:
                yield 80
            finally:
                protected = False

        class Governor(MemoryGovernor):
            async def relieve_ram(self, incoming: int = 0) -> int:
                assert protected
                return 0

        def plan(invocation: InvocationView) -> Sequence[ReservationRequest]:
            size = plan_from_input(invocation)[0].nbytes
            return (ReservationRequest("ram", size - hold_for_invocation(protect())),)

        with pytest.raises(RuntimeError, match="planning"):
            hold_for_invocation(protect())
        governor = Governor({"ram": 10})
        fake = FakeWorker(governor)
        fake.gate = asyncio.Event()
        worker = GovernedWorker(
            fake, planner=plan, reservations=GovernorReservationService(governor)
        )
        assert (await worker.invoke(make_invocation(91))).error is not None
        assert not protected
        task = asyncio.create_task(worker.invoke(make_invocation(90)))
        await fake.entered.wait()
        assert protected and fake.reserved_during == [10]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not protected

    run_scenario(scenario())


def test_reused_resident_holds_its_decoder_until_invocation_exits() -> None:
    async def scenario() -> None:
        pool = ResidentPool()
        decoder = pool.obtain("decoder", object, ram_bytes=lambda _: 0)

        class Encoder:
            _dinkster_resident_refs = (decoder,)

        encoder = pool.obtain("encoder", Encoder, ram_bytes=lambda _: 80)
        governor = MemoryGovernor({"ram": 80})
        governor.register_shedder(pool, name="models")
        fake = FakeWorker(governor)
        fake.gate = asyncio.Event()

        def plan(invocation: InvocationView) -> Sequence[ReservationRequest]:
            return () if pool.pin_for_invocation("encoder") else plan_from_input(invocation)

        worker = GovernedWorker(
            fake, planner=plan, reservations=GovernorReservationService(governor)
        )
        pool.set_loaded(decoder, False)
        assert (await worker.invoke(make_invocation(81))).error is not None
        pool.set_loaded(decoder, True)
        task = asyncio.create_task(worker.invoke(make_invocation(81)))
        await fake.entered.wait()
        assert fake.reserved_during == [0]
        assert not pool.release_resident(decoder)
        assert not pool.release_resident(encoder)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert pool.release_resident(decoder)
        assert len(pool) == 0

    run_scenario(scenario())


def test_governed_worker_denial_is_a_node_error_and_skips_execute() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        worker, fake = governed(governor)
        result = await worker.invoke(make_invocation(200))
        assert result.error is not None
        assert "memory admission failed" in result.error.message
        assert result.error.node_id == "n1"
        assert fake.reserved_during == []  # execute never ran
        assert governor.reserved("ram") == 0

    run_scenario(scenario())


def test_governed_worker_planner_failure_is_a_node_error() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        fake = FakeWorker(governor)

        def bad_planner(invocation: InvocationView) -> Sequence[ReservationRequest]:
            raise RuntimeError("no size declared")

        worker = GovernedWorker(
            fake,
            planner=bad_planner,
            reservations=GovernorReservationService(governor),
        )
        result = await worker.invoke(make_invocation(60))
        assert result.error is not None
        assert "reservation planning failed" in result.error.message
        assert "no size declared" in result.error.message
        assert fake.reserved_during == []

    run_scenario(scenario())


def test_governed_worker_releases_when_inner_raises() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        fake = FakeWorker(governor)
        fake.fail_with = RuntimeError("execute blew up")
        worker, _ = governed(governor, fake)
        with pytest.raises(RuntimeError, match="execute blew up"):
            await worker.invoke(make_invocation(60))
        assert governor.reserved("ram") == 0

    run_scenario(scenario())


def test_governed_worker_releases_on_cancellation() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        fake = FakeWorker(governor)
        fake.gate = asyncio.Event()  # never set: invoke blocks until cancelled
        worker, _ = governed(governor, fake)
        task = asyncio.create_task(worker.invoke(make_invocation(60)))
        while governor.reserved("ram") == 0:
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert governor.reserved("ram") == 0

    run_scenario(scenario())


def test_cancelled_worker_releases_storage_from_discarded_sync_failure() -> None:
    class Weights:
        pass

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        finish = threading.Event()
        live: weakref.WeakSet[Weights] = weakref.WeakSet()

        def sample() -> None:
            weights = Weights()
            live.add(weights)
            loop.call_soon_threadsafe(entered.set)
            if not finish.wait(5):
                raise TimeoutError
            raise RuntimeError("sampling stopped")

        child = asyncio.create_task(asyncio.to_thread(sample))
        worker = asyncio.create_task(await_task_settlement(child))
        try:
            await entered.wait()
            assert live
            worker.cancel()
        finally:
            finish.set()
        with pytest.raises(asyncio.CancelledError):
            await worker
        assert isinstance(child.exception(), RuntimeError)
        assert not live

    run_scenario(scenario())


def test_governed_worker_serializes_over_a_constrained_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        waiting, _ = observe_reservation_wait(governor, monkeypatch)
        fake = FakeWorker(governor)
        fake.gate = asyncio.Event()
        worker, _ = governed(governor, fake)
        first = asyncio.create_task(worker.invoke(make_invocation(60, "i1")))
        async with asyncio.timeout(5):
            while governor.reserved("ram") != 60:
                await asyncio.sleep(0)
        # Second does not fit until the first releases: both cannot believe
        # the same bytes are free.
        second = asyncio.create_task(worker.invoke(make_invocation(60, "i2")))
        await asyncio.wait_for(waiting.wait(), 5)
        assert governor.reserved("ram") == 60
        assert fake.reserved_during == [60]  # second not executing
        fake.gate.set()
        results = await asyncio.gather(first, second)
        assert all(r.error is None for r in results)
        assert governor.reserved("ram") == 0

    run_scenario(scenario())


# -- manifest entry -------------------------------------------------------


# -- isolated lease protocol ----------------------------------------------


def write_manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "dinkster-pack.toml"
    manifest.write_text(
        '[pack]\nname = "isopack"\npublisher = "dinkster"\n'
        'type-namespaces = ["iso"]\n\n[pack.entry]\n'
        'nodes = "isopack_nodes:NODES"\ntypes = "isopack_nodes:register_types"\n'
        'reservations = "isopack_nodes:plan_reservations"\n'
    )
    return manifest


def iso_worker(
    tmp_path: Path, registry: TypeRegistry, governor: MemoryGovernor | None
) -> IsolatedWorker:
    return IsolatedWorker(
        write_manifest(tmp_path),
        registry,
        extra_env={"PYTHONPATH": str(TESTS_DIR)},
        reservations=(GovernorReservationService(governor) if governor is not None else None),
    )


def hog_invocation(
    worker: IsolatedWorker,
    registry: TypeRegistry,
    nbytes: int,
    seconds: float = 0.0,
    invocation_id: str = "i1",
    residency: str = "ram",
) -> Invocation:
    return Invocation(
        invocation_id=invocation_id,
        node_id="hog",
        node_type="iso.hog",
        inputs={
            "nbytes": registry.wrap(CORE_INT, nbytes),
            "seconds": registry.wrap(CORE_FLOAT, seconds),
            "residency": registry.wrap(CORE_STRING, residency),
        },
        effective_schema=elaborate(worker.schemas["iso.hog"], ()),
    )


def core_registry() -> TypeRegistry:
    registry = TypeRegistry()
    register_core_types(registry)
    return registry


def test_isolated_lease_grant_hold_release(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        registry = core_registry()
        worker = iso_worker(tmp_path, registry, governor)
        await worker.start()
        try:
            task = asyncio.create_task(
                worker.invoke(hog_invocation(worker, registry, 60, seconds=0.2))
            )
            # The reservation is visible in the parent's governor while the
            # child executes...
            async with asyncio.timeout(5):
                while governor.reserved("ram") != 60:
                    await asyncio.sleep(0.005)
            result = await task
            assert result.error is None
            # ...and gone once the child releases.
            async with asyncio.timeout(5):
                while governor.reserved("ram") != 0:
                    await asyncio.sleep(0.005)
        finally:
            await worker.close()

    run_scenario(scenario())


def test_isolated_lease_denial_is_a_node_error(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        registry = core_registry()
        worker = iso_worker(tmp_path, registry, governor)
        await worker.start()
        try:
            result = await worker.invoke(hog_invocation(worker, registry, 200))
            assert result.error is not None
            assert "memory admission failed" in result.error.message
            assert governor.reserved("ram") == 0
            # The worker survives a denial: the next fitting hog runs.
            ok = await worker.invoke(hog_invocation(worker, registry, 50, invocation_id="i2"))
            assert ok.error is None
        finally:
            await worker.close()

    run_scenario(scenario())


def test_isolated_lease_released_when_node_errors(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        registry = core_registry()
        worker = iso_worker(tmp_path, registry, governor)
        await worker.start()
        try:
            invocation = Invocation(
                invocation_id="i1",
                node_id="b",
                node_type="iso.boom",
                inputs={"tag": registry.wrap(CORE_STRING, "t")},
                effective_schema=worker.schemas["iso.boom"],
            )
            result = await worker.invoke(invocation)
            assert result.error is not None
            assert "boom" in result.error.message
            async with asyncio.timeout(5):
                while governor.reserved("ram") != 0:
                    await asyncio.sleep(0.005)
        finally:
            await worker.close()

    run_scenario(scenario())


def test_isolated_leases_serialize_over_a_constrained_budget(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        registry = core_registry()
        worker = iso_worker(tmp_path, registry, governor)
        await worker.start()
        try:
            tasks = [
                asyncio.create_task(
                    worker.invoke(
                        hog_invocation(worker, registry, 60, seconds=0.15, invocation_id=f"i{n}")
                    )
                )
                for n in (1, 2)
            ]
            # Two 60-byte hogs on a 100-byte budget can never both hold.
            async with asyncio.timeout(5):
                while not all(t.done() for t in tasks):
                    assert governor.reserved("ram") <= 100
                    await asyncio.sleep(0.005)
            results = [t.result() for t in tasks]
            assert all(r.error is None for r in results)
            assert governor.reserved("ram") == 0
        finally:
            await worker.close()

    run_scenario(scenario())


def test_isolated_cancellation_withdraws_blocked_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        waiting, withdrawn = observe_reservation_wait(governor, monkeypatch)
        registry = core_registry()
        worker = iso_worker(tmp_path, registry, governor)
        await worker.start()
        try:
            async with governor.reserve("ram", 100):  # occupy the whole budget
                blocked = asyncio.create_task(worker.invoke(hog_invocation(worker, registry, 60)))
                await asyncio.wait_for(waiting.wait(), 5)
                assert not blocked.done()
                blocked.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await blocked
                await asyncio.wait_for(withdrawn.wait(), 5)
                assert governor.reserved("ram") == 100
            # Budget free again and nothing leaked: a new hog runs to completion.
            async with asyncio.timeout(5):
                while governor.reserved("ram") != 0:
                    await asyncio.sleep(0.005)
            ok = await worker.invoke(hog_invocation(worker, registry, 50, invocation_id="i2"))
            assert ok.error is None
            async with asyncio.timeout(5):
                while governor.reserved("ram") != 0:
                    await asyncio.sleep(0.005)
        finally:
            await worker.close()

    run_scenario(scenario())


def test_isolated_close_unwinds_held_leases(tmp_path: Path) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        registry = core_registry()
        worker = iso_worker(tmp_path, registry, governor)
        await worker.start()
        task = asyncio.create_task(
            worker.invoke(hog_invocation(worker, registry, 60, seconds=30.0))
        )
        async with asyncio.timeout(5):
            while governor.reserved("ram") != 60:
                await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await worker.close()  # must not hang; leases die with the worker
        assert governor.reserved("ram") == 0

    run_scenario(scenario())


# -- checkpoint policy -----------------------------------------------------


def resident_input(
    resource_id: str | None,
    costs: dict[str, object],
    *,
    type_id: str = "test.resident",
) -> Value:
    registry = TypeRegistry()
    registry.register(
        type_id,
        meta=lambda obj: {
            COST_META_KEY: costs,
            **({RESOURCE_ID_META_KEY: resource_id} if resource_id is not None else {}),
        },
    )
    return registry.wrap(type_id, object())


def invocation_with_inputs(**inputs: Value) -> Invocation:
    return Invocation(
        invocation_id="i-vram",
        node_id="use",
        node_type="comfy.use_model",
        inputs=inputs,
        effective_schema=NodeSchema(
            node_type="comfy.use_model",
            display_name="Use Model",
            category="test",
            body=(),
        ),
    )


def test_checkpoint_planner_reserves_only_missing_device_state() -> None:
    class Model:
        _dinkster_resident_cost: dict[str, object] = {"vram:cuda:0": 100, "ram": 50}

    pool = default_pool()
    model = Model()
    rid = pool.rid_for(model)
    try:
        invocation = invocation_with_inputs(
            known=resident_input(f"resident:{rid}", model._dinkster_resident_cost),
            unknown=resident_input("resident:old-worker", {"vram:cuda:1": 200}),
        )
        assert plan_reservations(invocation) == (ReservationRequest("vram:cuda:1", 200),)
        pressure = PressureSignal("vram:cuda:0", 100, items=(rid,))
        assert run_scenario(pool.shed(pressure)) == 0
        assert pool.is_loaded(f"resident:{rid}")
        pool.set_loaded(model, False)
        assert plan_reservations(invocation) == (
            ReservationRequest("vram:cuda:0", 100),
            ReservationRequest("vram:cuda:1", 200),
        )
    finally:
        pool.remove(rid)
