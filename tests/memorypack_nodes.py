"""Test pack for the worker memory relay. Imported by the worker HOST
process (via a manifest entry), never by the test process's engine side.

``mem.load`` admits a fake model into a real ResidentPool (the relay's
concrete target), declaring vram and ram costs. The pack exposes the pool
through the ``consumers`` manifest entry, so the parent's governor sees it
as a relayed consumer - footprints and details from pushed snapshots,
vram shedding over the live round trip, ram pressure gated parent-side.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Mapping
from pathlib import Path

from dinkster_api.v1 import InvocationView, device_reclaimer, granted_bytes
from dinkster_memory import FullReleaseResult, MeasuredMemory, PressureSignal, ReservationRequest
from dinkster_memory.resident import ResidentPool
from dinkster_schema import Input, Node, NodeSchema, Output, TypeExpr
from dinkster_values import (
    CORE_INT,
    CORE_STRING,
    COST_META_KEY,
    TypeRegistry,
    register_resident_type,
)

MODEL = TypeExpr.concrete("mem.model")
INT = TypeExpr.concrete(CORE_INT)
STRING = TypeExpr.concrete(CORE_STRING)


class FakeModel:
    """Stands in for a loaded checkpoint: costs are declared, not measured."""

    def __init__(self, name: str, vram: int, ram: int, device: str) -> None:
        self.name = name
        self.cost = {f"vram:{device}": vram, "ram": ram}
        self.device_state = object()


def _cost_of(obj: object) -> Mapping[str, object]:
    assert isinstance(obj, FakeModel)
    return {COST_META_KEY: dict(obj.cost)}


def _unload(obj: object) -> None:
    assert isinstance(obj, FakeModel)
    obj.device_state = None


POOL = ResidentPool(cost_of=_cost_of, unload=_unload)


class ZeroCostConsumer:
    def __init__(self) -> None:
        self.released = False

    def unmeasured_process_devices(self) -> tuple[str, ...]:
        device = "vram:cuda:0"
        return (device,) if not self.released and POOL.footprint(device) else ()

    def footprint(self, device: str) -> int:
        del device
        return 0

    async def shed(self, pressure: PressureSignal) -> int:
        del pressure
        return 0

    async def full_release(self) -> FullReleaseResult:
        self.released = True
        return FullReleaseResult("complete")


ZERO_COST_CONSUMERS: list[ZeroCostConsumer] = []


def reserve_stream(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    return (
        ReservationRequest(
            "vram:cuda:0", 1000, 0, reusable_bytes=0, device_capacity=1000, working_set=200
        ),
    )


def reserve_load(invocation: InvocationView) -> tuple[ReservationRequest, ...]:
    if invocation.node_type == "mem.hold":
        return (ReservationRequest("ram", 700, minimum_bytes=400),)
    return (ReservationRequest("ram", 500),)


def register_types(registry: TypeRegistry) -> None:
    register_resident_type(registry, "mem.model", table=POOL, meta=_cost_of)


def memory_consumers() -> dict[str, object]:
    consumer = ZeroCostConsumer()
    ZERO_COST_CONSUMERS.append(consumer)
    return {"models": POOL, "zero-cost": consumer}


class SerialFullReleaseConsumer:
    def __init__(self) -> None:
        self.active = False

    def footprint(self, device: str) -> int:
        del device
        return 0

    async def shed(self, pressure: PressureSignal) -> int:
        del pressure
        return 0

    async def full_release(self) -> FullReleaseResult:
        if self.active:
            return FullReleaseResult("busy")
        self.active = True
        try:
            await asyncio.sleep(0.05)
            return FullReleaseResult("complete")
        finally:
            self.active = False


SERIAL_FULL_RELEASE = SerialFullReleaseConsumer()


def serial_memory_consumers() -> dict[str, object]:
    return {"serial": SERIAL_FULL_RELEASE}


# Fake device telemetry, worker-side: mem.load "consumes" measured free on
# the device it loads to, so a telemetry refresh is observable from the
# parent (initial values via hello, decremented values via the
# post-invocation memoryReport).
TELEMETRY: dict[str, MeasuredMemory] = {
    "vram:cuda:0": MeasuredMemory(free_bytes=8_000, total_bytes=10_000),
}


def memory_telemetry() -> dict[str, MeasuredMemory]:
    return dict(TELEMETRY)


def structured_memory_telemetry() -> dict[str, MeasuredMemory]:
    return {
        "vram:cuda:0": MeasuredMemory(
            free_bytes=8_000,
            total_bytes=10_000,
            driver_free_bytes=6_000,
            allocator_reclaimable_bytes=1_000,
            dynamic_evictable_bytes=1_000,
            dynamic_pinned_bytes=2_000,
        )
    }


def malformed_telemetry() -> dict[object, object]:
    """One valid entry among garbage: the worker host must keep the valid
    sibling, drop everything else, and stay alive."""
    return {
        "vram:cuda:0": MeasuredMemory(free_bytes=8_000, total_bytes=10_000),
        "": MeasuredMemory(free_bytes=1, total_bytes=2),  # empty key
        123: MeasuredMemory(free_bytes=1, total_bytes=2),  # non-str key
        "vram:cuda:7": "not-measured",  # wrong value type
        "vram:cuda:8": MeasuredMemory(free_bytes=-1, total_bytes=2),  # negative free
        "vram:cuda:9": MeasuredMemory(free_bytes=1, total_bytes=0),  # zero total
        "vram:cuda:10": MeasuredMemory(free_bytes=5, total_bytes=2),  # free > total
    }


def raising_telemetry() -> dict[str, MeasuredMemory]:
    raise RuntimeError("probe exploded")


class MemLoad(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="mem.load",
            display_name="Fake Model Load",
            category="test",
            body=(
                Input("name", STRING, default="fake.safetensors"),
                Input("vram", INT, default=400),
                Input("ram", INT, default=300),
                Input("device", STRING, default="cuda:0"),
                Output("model", MODEL),
            ),
        )

    @classmethod
    def execute(cls, *, name: str, vram: int, ram: int, device: str) -> Mapping[str, object]:
        model = FakeModel(name, vram, ram, device)
        POOL.label(model, name)
        residency = f"vram:{device}"
        measured = TELEMETRY.get(residency)
        if measured is not None:
            # The load "consumed" device memory: the next telemetry
            # snapshot must show less free, like a real allocator would.
            TELEMETRY[residency] = MeasuredMemory(
                free_bytes=max(measured.free_bytes - vram, 0),
                total_bytes=measured.total_bytes,
            )
        return cls.outputs(model=model)


class MemExit(Node):
    """Kills the worker process mid-conversation (crash-path fixture)."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="mem.exit",
            display_name="Worker Exit",
            category="test",
            body=(Input("code", INT, default=3), Output("never", STRING)),
        )

    @classmethod
    def execute(cls, *, code: int) -> Mapping[str, object]:
        os._exit(code)


class MemUse(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="mem.use",
            display_name="Fake Model Use",
            category="test",
            body=(Input("model", MODEL), Output("name", STRING)),
        )

    @classmethod
    def execute(cls, *, model: FakeModel) -> Mapping[str, object]:
        return cls.outputs(name=model.name)


class MemHold(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="mem.hold",
            display_name="Hold Worker",
            category="test",
            body=(
                Input("milliseconds", INT, default=100),
                Output("done", STRING),
                Output("grant", INT),
            ),
        )

    @classmethod
    async def execute(cls, *, milliseconds: int) -> Mapping[str, object]:
        await asyncio.sleep(milliseconds / 1000)
        device = "vram:cuda:0"
        if granted_bytes(device):
            reclaim = device_reclaimer()
            assert reclaim is not None
            assert reclaim(device, 500) == 0
            freed = await asyncio.to_thread(reclaim, device, 500)
            return cls.outputs(done=str(freed), grant=granted_bytes(device))
        return cls.outputs(done="done", grant=granted_bytes("ram"))


class MemConsumerState(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="mem.consumer_state",
            body=(Output("created", INT), Output("live", INT)),
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(
            created=len(ZERO_COST_CONSUMERS),
            live=sum(not consumer.released for consumer in ZERO_COST_CONSUMERS),
        )


class MemThreadHold(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="mem.thread_hold",
            body=(Input("entered", STRING), Input("finish", STRING), Output("done", STRING)),
        )

    @classmethod
    def execute(cls, *, entered: str, finish: str) -> Mapping[str, object]:
        Path(entered).touch()
        while not Path(finish).exists():
            time.sleep(0.005)
        return cls.outputs(done="done")


NODES = [MemLoad, MemExit, MemUse, MemHold, MemConsumerState, MemThreadHold]
