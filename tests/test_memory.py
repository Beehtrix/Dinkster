"""Memory governance (DESIGN 3.6, hazard H13): budgets are declared,
costs ride the envelope, reservation precedes allocation, and eviction has
exactly one arbiter. ResourceHandles carry identity + residency + cost;
crossing a wire drops the object, never the facts."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack

import pytest
from dinkster_caches import MemoryLRUCache
from dinkster_memory import (
    BudgetExceeded,
    ConsumerItem,
    GovernorReservationService,
    MeasuredMemory,
    MemoryGovernor,
    PressureSignal,
    RamHeadroom,
    ReportedTelemetry,
    ReservationRequest,
    ReservationTimeout,
    SystemMemorySnapshot,
    parse_size,
)
from dinkster_values import (
    COST_META_KEY,
    TypeRegistry,
    Value,
)

from tests.async_scenarios import run_scenario

VRAM0 = "vram:cuda:0"


def test_hardware_only_report_preserves_live_allocator_counters() -> None:
    reports = ReportedTelemetry()
    worker = object()
    reports.update(
        worker,
        {
            VRAM0: MeasuredMemory(
                600, 1000, process_id=17, process_count=1, torch_allocated_bytes=230
            )
        },
    )
    hardware = MeasuredMemory(410, 1000)
    reports.update(object(), {VRAM0: hardware})
    assert reports.probe(VRAM0) == MeasuredMemory(
        410, 1000, process_id=17, process_count=1, torch_allocated_bytes=230
    )
    reports.clear(worker)
    assert reports.probe(VRAM0) == hardware


# -- persisted budgets ---------------------------------------------------


def test_parse_budget_size_uses_binary_suffixes() -> None:
    assert parse_size("1") == 1
    assert parse_size(" 8K ") == 8 * 1024
    assert parse_size("2m") == 2 * 1024**2
    assert parse_size("3G") == 3 * 1024**3
    assert parse_size("4t") == 4 * 1024**4
    # Zero is the "deny every reservation on this device" knob: the
    # governor accepts budgets >= 0 and the pre-config CLI accepted it.
    assert parse_size("0") == 0
    assert parse_size("0k") == 0
    for bad in ("", "-1", "1.5G", "5X", "G"):
        with pytest.raises(ValueError):
            parse_size(bad)


# -- ResourceHandle values ----------------------------------------------


# -- MemoryGovernor: budgets and reservations ---------------------------


def test_reserve_over_budget_raises_immediately() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        with pytest.raises(BudgetExceeded):
            async with governor.reserve(VRAM0, 101):
                pass

    run_scenario(scenario())


def test_parallel_workflows_cannot_both_believe_memory_is_free() -> None:
    """The core parallel-safety property: the second reservation waits for
    the first to release instead of double-booking the device."""

    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        order: list[str] = []
        first_entered = asyncio.Event()
        second_requested = asyncio.Event()

        async def first() -> None:
            async with governor.reserve(VRAM0, 80):
                order.append("first-in")
                first_entered.set()
                await second_requested.wait()
                assert order == ["first-in"]
                assert governor.reserved(VRAM0) == 80
            order.append("first-out")

        async def second() -> None:
            await first_entered.wait()
            second_requested.set()
            async with governor.reserve(VRAM0, 80):
                order.append("second-in")

        await asyncio.wait_for(asyncio.gather(first(), second()), 2)
        assert order == ["first-in", "first-out", "second-in"]

    run_scenario(scenario())


def test_worker_batch_never_holds_ram_while_waiting_for_another_gpu() -> None:
    async def scenario() -> None:
        other = "vram:cuda:1"
        governor = MemoryGovernor({"ram": 100, VRAM0: 60, other: 40})
        service = GovernorReservationService(governor)
        observed: list[tuple[int, int, int]] = []

        def observe(device: str, total: int) -> None:
            observed.append(
                (governor.reserved("ram"), governor.reserved(VRAM0), governor.reserved(other))
            )

        governor.subscribe_reserved(observe)
        batch = [
            ReservationRequest("ram", 70),
            ReservationRequest(VRAM0, 30),
            ReservationRequest(other, 20),
        ]
        async with governor.reserve(other, 40):
            with pytest.raises(ReservationTimeout):
                async with service.reserve(batch, wait=False):
                    pytest.fail("second GPU is busy")
            assert observed == [(0, 0, 40)]
        observed.clear()
        async with service.reserve(batch):
            assert observed == [(70, 30, 20)] * 3
        assert observed[3:] == [(0, 0, 0)] * 3

    run_scenario(scenario())


def test_reserve_timeout_when_holder_never_releases() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        async with governor.reserve(VRAM0, 80):
            with pytest.raises(ReservationTimeout):
                async with governor.reserve(VRAM0, 80, timeout=0.05):
                    pass
        service = GovernorReservationService(governor, timeout=0.05)
        cold = ReservationRequest(VRAM0, 200, 0, reusable_bytes=0)
        async with governor.reserve(VRAM0, 100):
            with pytest.raises(ReservationTimeout):
                async with service.reserve([cold]):
                    pytest.fail("a cold pool needs the live lease to release first")
            async with service.reserve([cold], wait=False) as grant:
                assert grant[VRAM0] == 0

    run_scenario(scenario())


# -- MemoryGovernor: shedding -------------------------------------------


class FakePool:
    """A governed consumer holding a fixed footprint it can give back."""

    def __init__(self, device: str, holding: int) -> None:
        self.device = device
        self.holding = holding
        self.pressures: list[PressureSignal] = []

    def footprint(self, device: str) -> int:
        return self.holding if device == self.device else 0

    async def shed(self, pressure: PressureSignal) -> int:
        self.pressures.append(pressure)
        freed = min(self.holding, pressure.bytes_needed)
        self.holding -= freed
        return freed


def test_reservation_sheds_consumers_to_make_room() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        pool = FakePool(VRAM0, 70)
        governor.register_shedder(pool)
        assert governor.available(VRAM0) == 30
        async with governor.reserve(VRAM0, 60):
            # The pool was asked for exactly the shortfall, once.
            assert pool.pressures == [PressureSignal(VRAM0, 30)]
            assert pool.holding == 40

    run_scenario(scenario())


class StubbornPool:
    """Holds bytes it refuses to give back (a pinned model, in real life)."""

    def __init__(self, device: str, holding: int) -> None:
        self.device = device
        self.holding = holding

    def footprint(self, device: str) -> int:
        return self.holding if device == self.device else 0

    async def shed(self, pressure: PressureSignal) -> int:
        return 0


def test_streaming_grant_reclaims_idle_pages_and_accepts_partial_capacity() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        service = GovernorReservationService(governor)
        pool = FakePool(VRAM0, 60)
        governor.register_shedder(pool)
        governor.register_shedder(StubbornPool(VRAM0, 30))
        async with governor.reserve(VRAM0, 10):
            async with service.reserve([ReservationRequest(VRAM0, 200, 0)]) as grant:
                assert grant[VRAM0] == 0 and not pool.pressures
            request = ReservationRequest(VRAM0, 200, 0, reusable_bytes=20)
            async with service.reserve([request]) as grant:
                assert pool.pressures == [PressureSignal(VRAM0, 70)]
                assert grant[VRAM0] == 60
                assert governor.available(VRAM0) == 0
        assert governor.reserved(VRAM0) == 0

    run_scenario(scenario())


def test_streaming_pool_uses_spare_capacity_without_displacing_idle_weights() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor()
        service = GovernorReservationService(governor)
        peer = FakePool(VRAM0, 60)
        governor.register_shedder(peer)
        for working_set, expected in ((30, 40), (55, 55)):
            request = ReservationRequest(
                VRAM0, 100, 0, reusable_bytes=0, device_capacity=100, working_set=working_set
            )
            async with service.reserve([request]) as grant:
                assert grant[VRAM0] == expected
                assert peer.holding == 100 - expected
        assert peer.pressures == [PressureSignal(VRAM0, 15)]

    run_scenario(scenario())


def test_fixed_reservation_reclaims_warm_weights_without_a_configured_budget() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor()
        service = GovernorReservationService(governor)
        pool = FakePool(VRAM0, 0)
        governor.register_shedder(pool)
        request = ReservationRequest(VRAM0, 100, 0, reusable_bytes=0, device_capacity=100)
        async with service.reserve([request]) as grant:
            pool.holding = grant[VRAM0] - 7
        async with governor.reserve(VRAM0, 32):
            assert pool.pressures == [PressureSignal(VRAM0, 25)]
            assert governor.available(VRAM0) == 0
        assert governor.available(VRAM0) == 32
        assert governor.status()[VRAM0]["budgetBytes"] is None
        assert governor.available("vram:cuda:1") is None

    run_scenario(scenario())


@pytest.mark.parametrize("budget", [None, 100, 80])
def test_fixed_grant_checks_live_free_after_reclaim(budget: int | None) -> None:
    async def scenario() -> None:
        pool = FakePool(VRAM0, 70)
        readings: list[int] = []

        def free(device: str) -> int:
            assert device == VRAM0
            readings.append(90 - pool.holding)
            return readings[-1]

        governor = MemoryGovernor({VRAM0: budget} if budget else {}, free_vram=free)
        governor.register_shedder(pool)
        async with governor.reserve(VRAM0, 40):
            assert readings == [20, 50 if budget == 80 else 40]
            assert pool.pressures == [PressureSignal(VRAM0, 30 if budget == 80 else 20)]

        # A competing process took the released pages before admission.
        governor = MemoryGovernor({VRAM0: 100}, free_vram=lambda _: 10)
        governor.register_shedder(pool)
        with pytest.raises(ReservationTimeout):
            async with governor.reserve(VRAM0, 40):
                pytest.fail("driver still reports too little free memory")
        assert governor.reserved(VRAM0) == 0

    run_scenario(scenario())


@pytest.mark.parametrize("budgets", [{}, {VRAM0: 100}])
def test_overlapping_grants_share_physical_space_once(budgets: dict[str, int]) -> None:
    async def scenario() -> None:
        free = 60
        governor = MemoryGovernor(budgets, free_vram=lambda _: free)
        async with governor.reserve(VRAM0, 40) as first:
            with pytest.raises(ReservationTimeout):
                async with governor.reserve_batch({VRAM0: 21}, wait=False):
                    pytest.fail("promised the same unallocated bytes twice")
            free = 45  # An unrelated process used 15 before the first allocation.
            with pytest.raises(ReservationTimeout):
                async with governor.reserve_batch({VRAM0: 6}, wait=False):
                    pytest.fail("mistook another process's allocation for our own")
            free = 20  # The first caller allocated its grant.
            await governor.confirm_allocation(first)
            async with governor.reserve_batch({VRAM0: 20}, wait=False):
                assert governor.reserved(VRAM0) == 60
            free = 50  # A competing process released more pages.
            async with governor.reserve_batch({VRAM0: 30}, wait=False):
                assert governor.reserved(VRAM0) == 70
        free = 90
        async with governor.reserve(VRAM0, 90):
            assert governor.reserved(VRAM0) == 90

    run_scenario(scenario())


def test_out_of_order_release_keeps_the_other_pending_grant() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor(free_vram=lambda _: 60)
        async with AsyncExitStack() as older, AsyncExitStack() as newer:
            first = await older.enter_async_context(governor.reserve(VRAM0, 40))
            await newer.enter_async_context(governor.reserve(VRAM0, 20))
            await older.aclose()
            with pytest.raises(ValueError, match="pending GPU reservation"):
                await governor.confirm_allocation(first)
            with pytest.raises(ReservationTimeout):
                async with governor.reserve_batch({VRAM0: 41}, wait=False):
                    pytest.fail("lost the younger grant")
            async with governor.reserve_batch({VRAM0: 40}, wait=False):
                assert governor.reserved(VRAM0) == 60

    run_scenario(scenario())


def test_warm_stream_reclaims_from_its_peer_even_when_registered_first() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        warm = FakePool(VRAM0, 60)
        peer = FakePool(VRAM0, 30)
        governor.register_shedder(warm)
        governor.register_shedder(peer)
        request = ReservationRequest(VRAM0, 100, 0, reusable_bytes=60, reusable_pools=(warm,))
        async with GovernorReservationService(governor).reserve([request]) as grant:
            assert grant[VRAM0] == 40
            assert not warm.pressures
            assert peer.pressures == [PressureSignal(VRAM0, 30)]
        async with governor.reserve(VRAM0, 50):
            assert warm.holding == 50

    run_scenario(scenario())


def test_warm_stream_trims_reusable_pages_when_budget_shrinks() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        warm = FakePool(VRAM0, 80)
        peer = FakePool(VRAM0, 20)
        governor.register_shedder(warm)
        governor.register_shedder(peer)
        request = ReservationRequest(
            VRAM0,
            100,
            0,
            reusable_bytes=80,
            reusable_pools=(warm,),
            current_footprint=warm.footprint,
        )
        governor.set_budget(VRAM0, 50)
        async with GovernorReservationService(governor).reserve([request]) as grant:
            assert grant[VRAM0] == 0
            assert warm.holding == 50 and peer.holding == 0

    run_scenario(scenario())


def test_stream_rechecks_physical_room_without_expanding_its_grant() -> None:
    async def scenario() -> None:
        warm = FakePool(VRAM0, 20)
        peer = FakePool(VRAM0, 30)
        governor = MemoryGovernor(free_vram=lambda _: 15)
        governor.register_shedder(warm)
        governor.register_shedder(peer)
        request = ReservationRequest(
            VRAM0,
            100,
            0,
            reusable_bytes=20,
            device_capacity=100,
            working_set=40,
            reusable_pools=(warm,),
        )
        async with GovernorReservationService(governor).reserve([request]) as grant:
            assert grant[VRAM0] == governor.reserved(VRAM0) == 50
            assert not warm.pressures
            assert peer.pressures == [PressureSignal(VRAM0, 25)]

    run_scenario(scenario())


def test_cancelling_physical_reclaim_releases_the_whole_batch() -> None:
    async def scenario() -> None:
        trimming = asyncio.Event()

        class SlowPeer(FakePool):
            async def shed(self, pressure: PressureSignal) -> int:
                trimming.set()
                await asyncio.Future[None]()
                return 0

        governor = MemoryGovernor(free_vram=lambda _: 15)
        governor.register_shedder(SlowPeer(VRAM0, 30))
        request = ReservationRequest(
            VRAM0, 100, 0, reusable_bytes=0, device_capacity=100, working_set=40
        )

        async def run() -> None:
            async with GovernorReservationService(governor).reserve(
                [request, ReservationRequest("ram", 1)]
            ):
                pytest.fail("admitted before the peer replied")

        task = asyncio.create_task(run())
        await trimming.wait()
        assert governor.reserved(VRAM0) == 70
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert governor.reserved(VRAM0) == governor.reserved("ram") == 0
        async with governor.reserve_batch({VRAM0: 15}, wait=False):
            assert governor.reserved(VRAM0) == 15

    run_scenario(scenario())


def test_streaming_does_not_trim_its_own_pages_to_reclaim_external_usage() -> None:
    async def scenario() -> None:
        pool = FakePool(VRAM0, 30)
        free = 50
        governor = MemoryGovernor(free_vram=lambda _: free)
        governor.register_shedder(pool)
        service = GovernorReservationService(governor)
        async with governor.reserve(VRAM0, 40) as fixed:
            free = 10
            await governor.confirm_allocation(fixed)
            request = ReservationRequest(VRAM0, 70, 0, reusable_bytes=30, device_capacity=100)
            async with service.reserve([request]) as grant:
                assert grant[VRAM0] == 10
                assert not pool.pressures

    run_scenario(scenario())


@pytest.mark.parametrize("held", [0, 100])
def test_fixed_waiter_cannot_trim_a_running_stream(held: int) -> None:
    async def scenario() -> None:
        pool = FakePool(VRAM0, held)
        governor = MemoryGovernor(free_vram=lambda _: 100 - pool.holding)
        governor.register_shedder(pool)
        request = ReservationRequest(VRAM0, 100 - held, 0, reusable_bytes=held, device_capacity=100)
        queued = asyncio.Event()

        async def compete() -> None:
            queued.set()
            async with governor.reserve(VRAM0, 40):
                assert pool.holding == 60

        async with GovernorReservationService(governor).reserve([request]):
            pool.holding = 100
            with pytest.raises(ReservationTimeout):
                async with governor.reserve_batch({VRAM0: 40}, wait=False):
                    pytest.fail("trimmed active pages")
            first = asyncio.create_task(compete())
            await queued.wait()
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            queued.clear()
            second = asyncio.create_task(compete())
            await queued.wait()
            assert not pool.pressures
        await asyncio.wait_for(second, 2)
        assert pool.pressures == [PressureSignal(VRAM0, 40)]

    run_scenario(scenario())


def test_streaming_workers_cannot_reclaim_each_others_active_pages() -> None:
    async def scenario() -> None:
        other = "vram:cuda:1"
        governor = MemoryGovernor({VRAM0: 100, other: 100})
        service = GovernorReservationService(governor)
        pool = FakePool(VRAM0, 100)
        governor.register_shedder(pool)
        warm = ReservationRequest(VRAM0, 200, 0, reusable_bytes=100)
        cold = ReservationRequest(VRAM0, 200, 0, reusable_bytes=0)
        peer = ReservationRequest(other, 200, 0, reusable_bytes=0)
        async with service.reserve([warm]) as grant:
            assert grant[VRAM0] == 0
            with pytest.raises(ReservationTimeout):
                async with service.reserve([peer, cold], wait=False):
                    pytest.fail("another worker could reclaim the active model")
            assert not pool.pressures
            async with service.reserve([peer], wait=False) as separate:
                assert separate[other] == 100
        with pytest.raises(BudgetExceeded):
            async with service.reserve([cold, ReservationRequest(other, 101)]):
                pytest.fail("oversized peer admitted")
        # The requester lost its old pages while waiting. All 100 now belong to the peer.
        stale = ReservationRequest(VRAM0, 100, 0, reusable_bytes=100, current_footprint=lambda _: 0)
        async with service.reserve([stale], wait=False) as grant:
            assert grant[VRAM0] == 100 and pool.holding == 0

    run_scenario(scenario())


@pytest.mark.parametrize("budgets", [{}, {VRAM0: 100}, {VRAM0: 150}])
def test_cancelled_streaming_waiter_preserves_device_claim(budgets: dict[str, int]) -> None:
    async def scenario() -> None:
        governor = MemoryGovernor(budgets)
        service = GovernorReservationService(governor)
        request = ReservationRequest(VRAM0, 100, 0, reusable_bytes=0, device_capacity=100)
        queued = asyncio.Event()

        async def compete() -> None:
            queued.set()
            async with service.reserve([request]):
                pytest.fail("the running worker still owns the device")

        async with governor.reserve(VRAM0, 20):
            async with service.reserve([request]) as grant:
                assert grant[VRAM0] == 80
                waiter = asyncio.create_task(compete())
                await queued.wait()
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
                with pytest.raises(ReservationTimeout):
                    async with service.reserve([request], wait=False):
                        pytest.fail("cancellation released another worker's claim")
            async with service.reserve([request], wait=False) as retry:
                assert retry[VRAM0] == 80
            assert governor.reserved(VRAM0) == 20
        assert governor.reserved(VRAM0) == 0

    run_scenario(scenario())


def test_streaming_ram_reclaims_idle_weights_beyond_the_minimum() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 100})
        pool = FakePool("ram", 60)
        governor.register_shedder(pool)
        governor.register_shedder(StubbornPool("ram", 30))
        service = GovernorReservationService(governor)
        request = ReservationRequest("ram", 120, 20, reusable_bytes=30)
        async with service.reserve([request]) as grant:
            assert pool.pressures == [PressureSignal("ram", 60)]
            assert grant["ram"] == 70

    run_scenario(scenario())


def test_streaming_ram_rechecks_physical_headroom_after_partial_reclaim() -> None:
    async def scenario() -> None:
        pool = FakePool("ram", 30)

        def reading() -> SystemMemorySnapshot:
            available = 60 - pool.holding
            return SystemMemorySnapshot(200, 150, 100, available, ("test",))

        governor = MemoryGovernor(system_memory=reading, ram_headroom=RamHeadroom(10, 10))
        governor.register_shedder(pool)
        service = GovernorReservationService(governor)
        async with service.reserve([ReservationRequest("ram", 70, 5)]) as grant:
            assert grant["ram"] == 20 and not pool.pressures
        async with service.reserve([ReservationRequest("ram", 70, 5, reusable_bytes=0)]) as grant:
            assert grant["ram"] == 50
            assert len(pool.pressures) == 1 and pool.holding == 0

    run_scenario(scenario())


def test_reservation_fails_honestly_when_shedding_is_not_enough() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        governor.register_shedder(FakePool(VRAM0, 10))
        governor.register_shedder(StubbornPool(VRAM0, 60))
        # 100 budget - 60 stubborn = 40 usable; 50 cannot fit and there is
        # no reservation to wait for, so this must raise, not hang.
        with pytest.raises(ReservationTimeout):
            async with governor.reserve(VRAM0, 50):
                pass

    run_scenario(scenario())


# -- MemoryLRUCache as a governed consumer ------------------------------


def costed_registry() -> TypeRegistry:
    """A type whose values *own* their bytes (a big tensor, not a handle):
    cost rides the envelope without RESOURCE_ID_META_KEY, so the cache is
    the owner and accounts it."""
    registry = TypeRegistry()
    registry.register("test.blob", meta=lambda obj: {COST_META_KEY: {VRAM0: obj}})
    return registry


def costed_entry(registry: TypeRegistry, nbytes: int) -> dict[str, Value]:
    return {"out": registry.wrap("test.blob", nbytes)}


def test_governor_drives_cache_eviction_end_to_end() -> None:
    """The full H13 loop: a reservation that does not fit causes the
    governor (and only the governor) to evict cache entries."""

    async def scenario() -> None:
        registry = costed_registry()
        governor = MemoryGovernor({VRAM0: 100})
        cache = MemoryLRUCache()
        governor.register_shedder(cache)
        await cache.put("a", costed_entry(registry, 40))  # type: ignore[arg-type]
        await cache.put("b", costed_entry(registry, 40))  # type: ignore[arg-type]
        assert governor.available(VRAM0) == 20
        async with governor.reserve(VRAM0, 50):
            assert cache.footprint(VRAM0) <= 50
            assert await cache.get("a") is None  # LRU went first
            assert await cache.get("b") is not None

    run_scenario(scenario())


# -- consumer detail contract (DESIGN 3.10: memory observability) --------


class ModelPool:
    """A detail-contract consumer: items with stable IDs, sheddable by ID."""

    def __init__(self, device: str, models: dict[str, int]) -> None:
        self.device = device
        self.models = dict(models)  # item id -> bytes on device
        self.pressures: list[PressureSignal] = []

    def footprint(self, device: str) -> int:
        return sum(self.models.values()) if device == self.device else 0

    async def shed(self, pressure: PressureSignal) -> int:
        self.pressures.append(pressure)
        if pressure.device != self.device:
            return 0
        candidates = (
            [i for i in pressure.items if i in self.models]
            if pressure.items is not None
            else list(self.models)
        )
        freed = 0
        for item_id in candidates:
            if pressure.items is None and freed >= pressure.bytes_needed:
                break
            freed += self.models.pop(item_id)
        return freed

    def details(self) -> list[ConsumerItem]:
        return [
            ConsumerItem(
                item_id=item_id,
                display_name=f"model {item_id}",
                bytes_by_residency={self.device: nbytes},
            )
            for item_id, nbytes in sorted(self.models.items())
        ]


def test_item_targeted_shed_unloads_named_items_only() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        pool = ModelPool(VRAM0, {"ckpt-a": 40, "ckpt-b": 30})
        governor.register_shedder(pool, name="models")
        # "Unload ckpt-a": more pressure than the item holds must still
        # free only the named item, never its neighbors.
        freed = await governor.shed(VRAM0, 100, consumers=["models"], items=["ckpt-a"])
        assert freed == 40
        assert set(pool.models) == {"ckpt-b"}
        assert pool.pressures[-1].items == ("ckpt-a",)

    run_scenario(scenario())


# -- measured telemetry ---------------------------------------------------
