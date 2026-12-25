"""LeaseBroker (DESIGN 3.10): reservations with handles and TTLs, so
cross-instance holders can crash without pinning memory. Admission
semantics stay the governor's; the broker adds identity and mortality."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from types import SimpleNamespace
from typing import TypeVar

import dinkster_memory.leases as leases_module
import pytest
from dinkster_memory import (
    BudgetExceeded,
    LeaseBroker,
    MemoryGovernor,
    ReservationTimeout,
)

from tests.async_scenarios import run_scenario

VRAM0 = "vram:cuda:0"
_T = TypeVar("_T")


@pytest.fixture
def lease_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[float], asyncio.Queue[float]]:
    now = [100.0]
    checked: asyncio.Queue[float] = asyncio.Queue()

    def running_loop() -> SimpleNamespace:
        loop = asyncio.get_running_loop()
        return SimpleNamespace(time=lambda: now[0], create_future=loop.create_future)

    async def poll_release(awaitable: Awaitable[_T], timeout: float) -> _T:
        checked.put_nowait(now[0])
        return await asyncio.wait_for(awaitable, min(timeout, 0.001))

    clocked_asyncio = SimpleNamespace(**vars(asyncio))
    clocked_asyncio.get_running_loop = running_loop
    clocked_asyncio.wait_for = poll_release
    monkeypatch.setattr(leases_module, "asyncio", clocked_asyncio)
    return now, checked


def reserved(governor: MemoryGovernor) -> int:
    return governor.reserved(VRAM0)


def test_acquire_reserves_and_release_frees() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        broker = LeaseBroker(governor)
        lease = await broker.acquire(VRAM0, 60, ttl=30.0)
        assert reserved(governor) == 60
        assert lease.ttl_remaining() > 29.0
        assert [held.lease_id for held in broker.leases()] == [lease.lease_id]

        assert await broker.release(lease.lease_id) is True
        assert reserved(governor) == 0
        assert broker.leases() == []
        # Releasing again is a miss, not an error: the lease is gone.
        assert await broker.release(lease.lease_id) is False

    run_scenario(scenario())


def test_cancelled_acquire_returns_an_undelivered_grant() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        broker = LeaseBroker(governor)
        loop = asyncio.get_running_loop()
        request = asyncio.create_task(broker.acquire(VRAM0, 60, ttl=30.0))

        def cancel_at_grant(device: str, total: int) -> None:
            if total:
                loop.call_soon(request.cancel)

        governor.subscribe_reserved(cancel_at_grant)
        with pytest.raises(asyncio.CancelledError):
            await request
        assert reserved(governor) == 0
        assert broker.leases() == []

    run_scenario(scenario())


def test_ttl_expiry_frees_the_reservation() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        broker = LeaseBroker(governor)
        lease = await broker.acquire(VRAM0, 60, ttl=0.05)
        assert reserved(governor) == 60
        # The holder never calls back - a crashed peer. TTL is the cleanup.
        async with asyncio.timeout(2):
            while reserved(governor) > 0:
                await asyncio.sleep(0.01)
        assert broker.leases() == []
        assert await broker.release(lease.lease_id) is False

    run_scenario(scenario())


def test_renew_extends_and_expired_lease_cannot_renew(
    lease_clock: tuple[list[float], asyncio.Queue[float]],
) -> None:
    now, checked = lease_clock

    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        broker = LeaseBroker(governor)
        lease = await broker.acquire(VRAM0, 10, ttl=0.1)
        original_expiry = lease.expires_at
        renewed = broker.renew(lease.lease_id, ttl=2.0)
        assert renewed is not None
        assert renewed.expires_at > original_expiry
        # The renewal keeps the lease alive beyond its original lifetime.
        now[0] += 0.25
        async with asyncio.timeout(2):
            while await checked.get() < now[0]:
                pass
        assert reserved(governor) == 10
        now[0] += 2.0
        assert broker.renew(lease.lease_id, ttl=1.0) is None
        async with asyncio.timeout(2):
            while reserved(governor) > 0:
                await asyncio.sleep(0.01)

    run_scenario(scenario())


def test_governor_verdicts_are_relayed_not_rewritten() -> None:
    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        broker = LeaseBroker(governor)
        with pytest.raises(BudgetExceeded):
            await broker.acquire(VRAM0, 200, ttl=1.0)
        assert reserved(governor) == 0

        lease = await broker.acquire(VRAM0, 100, ttl=30.0)
        with pytest.raises(ReservationTimeout):
            await broker.acquire(VRAM0, 50, ttl=1.0, timeout=0.05)
        assert reserved(governor) == 100  # the failed acquire left no residue
        await broker.release(lease.lease_id)

    run_scenario(scenario())


def test_waiting_acquire_gets_full_ttl_at_grant(
    lease_clock: tuple[list[float], asyncio.Queue[float]],
) -> None:
    now, _ = lease_clock

    async def scenario() -> None:
        governor = MemoryGovernor({VRAM0: 100})
        broker = LeaseBroker(governor)
        first = await broker.acquire(VRAM0, 100, ttl=30.0)
        attempted = asyncio.Event()

        async def blocked() -> float:
            attempted.set()
            lease = await broker.acquire(VRAM0, 50, ttl=0.5, timeout=5.0)
            return lease.ttl_remaining()

        task = asyncio.create_task(blocked())
        await asyncio.wait_for(attempted.wait(), 2)
        assert not task.done()
        assert reserved(governor) == 100
        now[0] += 10
        await broker.release(first.lease_id)
        remaining = await asyncio.wait_for(task, 2)
        # Admission took ten clock seconds; the full TTL still starts at grant.
        assert remaining > 0.4
        await broker.close()

    run_scenario(scenario())
