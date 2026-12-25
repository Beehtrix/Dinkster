"""Local worker admission. The control connection belongs to the service process,
not to any of its remote engine conversations.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dinkster_memory import (
    BudgetExceeded,
    DetailedConsumer,
    GovernorReservationService,
    MemoryGovernor,
    ReleasableConsumer,
    ReservationRequest,
    ReservationTimeout,
    Shedder,
)

from .boundary import read_frame, write_frame
from .device_memory import cuda_device_uuids
from .devices import DeviceMap
from .relay import MemoryRelay, RelayPools, consumer_snapshot, trim_private_pool
from .reservations import ReservationPlanError, admit_requests, grant_for_worker, limit_requests
from .transport import connect_endpoint


class HostAdmission:
    def __init__(self, governor: MemoryGovernor) -> None:
        self.governor = governor
        self._reservations = GovernorReservationService(governor)
        self._cuda = {uuid: f"cuda:{i}" for i, uuid in enumerate(cuda_device_uuids())}
        for key in governor.status():
            if key.startswith("vram:cuda:") and key[5:] not in self._cuda.values():
                raise ValueError(f"no visible CUDA device for host budget {key}")

    async def serve(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        process: asyncio.subprocess.Process,
    ) -> None:
        relay: MemoryRelay | None = None
        holds: dict[int, asyncio.Task[None]] = {}

        async def hold(key: int, requests: list[ReservationRequest], wait: bool) -> None:
            try:
                async with admit_requests(self._reservations, requests, wait=wait) as granted:
                    try:
                        await write_frame(
                            writer, {"id": key, "granted": grant_for_worker(granted, devices)}, []
                        )
                    except ConnectionError:
                        # The grant may already have reached the worker.
                        writer.close()
                    await asyncio.Future[None]()
            except (BudgetExceeded, ReservationTimeout, ReservationPlanError) as exc:
                await write_frame(writer, {"id": key, "error": str(exc)}, [])

        try:
            first = await read_frame(reader)
            if first is None:
                return
            identities: list[str] = first[0]["cudaUuids"]
            if len(set(identities)) != len(identities) or not set(identities) <= self._cuda.keys():
                raise ValueError("duplicate or unknown worker CUDA identity")
            devices = DeviceMap(
                {f"cuda:{i}": self._cuda[uuid] for i, uuid in enumerate(identities)}
            )
            relay = MemoryRelay(
                lambda frame: write_frame(writer, frame, []),
                devices,
                pools=RelayPools(self.governor, 10),
            )

            def check_device(key: str) -> None:
                if (
                    key.startswith("vram:cuda:")
                    and key.removeprefix("vram:") not in devices.mapping
                ):
                    raise ValueError(f"worker did not identify {key}")

            while (frame := await read_frame(reader)) is not None:
                header, _ = frame
                if "pools" in header:
                    for name, pool, private in header["pools"]:
                        relay.register(
                            f"worker:{process.pid}",
                            name,
                            detailed=False,
                            pool=pool,
                            private=private,
                        )
                if "consumers" in header:
                    for body in header["consumers"].values():
                        for device in body.get("unmeasuredProcessDevices", ()):
                            check_device(device)
                        for device, size in body["footprints"].items():
                            check_device(device)
                            if type(size) is not int or size < 0:
                                raise ValueError("invalid worker footprint")
                    relay.on_release_reply(header)
                if "reserve" in header:
                    key = header["id"]
                    if key in holds:
                        raise ValueError("duplicate host reservation")
                    requests: list[ReservationRequest] = []
                    reusable = header.get("reusableBytes", {})
                    for device, size, minimum in header["reserve"]:
                        check_device(device)
                        requests.append(
                            ReservationRequest(
                                devices.residency(device),
                                size,
                                minimum,
                                reusable.get(device),
                                relay.worker_footprint,
                                header.get("deviceCapacities", {}).get(device),
                                header.get("workingSets", {}).get(device),
                                relay.worker_pools(),
                            )
                        )
                    holds[key] = asyncio.create_task(hold(key, requests, header["wait"]))
                elif "release" in header:
                    # Publish the new footprint before waking blocked admissions.
                    task = holds.pop(header["release"])
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        finally:
            writer.close()
            # EOF alone is not proof that a synchronous call or a warm pool is gone.
            await reap_service(process)
            if relay is not None:
                relay.process_died()
            for task in holds.values():
                task.cancel()
            await asyncio.gather(*holds.values(), return_exceptions=True)


async def reap_service(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        try:
            process.terminate()
            await asyncio.wait_for(process.wait(), 5)
        except TimeoutError:
            process.kill()
        except ProcessLookupError:
            pass
    await process.wait()


class HostMemoryClient:
    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        on_loss: Callable[[], None],
    ) -> None:
        self._writer = writer
        self._ids = itertools.count()
        self._pending: dict[int, asyncio.Future[dict[str, int] | str]] = {}
        self._consumers: Mapping[str, Shedder] = {}
        self.devices = {"ram"}
        self._on_loss: Callable[[], None] | None = on_loss
        self._reader = asyncio.create_task(self._receive(reader))

    @classmethod
    async def connect(cls, endpoint: str, on_loss: Callable[[], None]) -> HostMemoryClient:
        return cls(*await connect_endpoint(endpoint), on_loss)

    async def bind(self, consumers: Mapping[str, Shedder]) -> None:
        self._consumers = consumers
        identities = cuda_device_uuids()
        self.devices.update(f"vram:cuda:{i}" for i in range(len(identities)))
        await write_frame(self._writer, {"cudaUuids": identities}, [])
        pools: dict[int, int] = {}
        declarations = [
            (
                name,
                pools.setdefault(id(pool), len(pools)),
                not isinstance(pool, (ReleasableConsumer, DetailedConsumer)),
            )
            for name, pool in consumers.items()
        ]
        await write_frame(self._writer, {"pools": declarations, "consumers": self._snapshot()}, [])

    def _snapshot(self) -> dict[str, object]:
        return {
            name: consumer_snapshot(pool, self.devices, details=False)
            for name, pool in self._consumers.items()
        }

    async def _trim(self, queries: asyncio.Queue[Mapping[str, Any]]) -> None:
        while True:
            header = await queries.get()
            pool = self._consumers[header["consumer"]]
            freed = await trim_private_pool(pool, header["device"], header["bytesNeeded"])
            await write_frame(
                self._writer,
                {
                    "type": "memoryReleaseResult",
                    "requestId": header["requestId"],
                    "freedBytes": freed,
                    "consumers": self._snapshot(),
                },
                [],
            )

    async def _receive(self, reader: asyncio.StreamReader) -> None:
        # Serialize trims without blocking grant replies or disconnect detection.
        queries: asyncio.Queue[Mapping[str, Any]] = asyncio.Queue()
        try:
            async with asyncio.TaskGroup() as group:
                trimmer = group.create_task(self._trim(queries))
                while (frame := await read_frame(reader)) is not None:
                    header, _ = frame
                    if header.get("type") == "memoryReleaseQuery":
                        queries.put_nowait(header)
                        continue
                    pending = self._pending.get(header["id"])
                    if pending is not None and not pending.done():
                        pending.set_result(
                            header["error"] if "error" in header else header["granted"]
                        )
                trimmer.cancel()
        finally:
            self._writer.close()
            for pending in self._pending.values():
                if not pending.done():
                    pending.set_result("execution host disconnected")
            if self._on_loss is not None:
                self._on_loss()

    async def reserve(
        self, requests: Sequence[ReservationRequest], *, wait: bool
    ) -> tuple[int, dict[str, int]]:
        if self._writer.is_closing():
            raise ConnectionError("execution host disconnected")
        costs = [(r.residency, r.nbytes, r.required) for r in requests]
        reusable = {r.residency: r.reusable_bytes for r in requests if r.reusable_bytes is not None}
        capacities = {r.residency: r.device_capacity for r in requests if r.device_capacity}
        self.devices.update(r.residency for r in requests)
        key = next(self._ids)
        pending: asyncio.Future[dict[str, int] | str] = asyncio.get_running_loop().create_future()
        self._pending[key] = pending
        try:
            await write_frame(
                self._writer,
                {
                    "id": key,
                    "reserve": costs,
                    "wait": wait,
                    "reusableBytes": reusable,
                    "deviceCapacities": capacities,
                    "workingSets": {
                        r.residency: r.working_set for r in requests if r.working_set is not None
                    },
                },
                [],
            )
            result = await pending
            if isinstance(result, str):
                raise RuntimeError(f"host memory admission failed: {result}")
            limit_requests(requests, result)
            return key, result
        except BaseException:
            if not self._writer.is_closing():
                await self.release(key)
            raise
        finally:
            del self._pending[key]

    async def release(self, key: int) -> None:
        await write_frame(self._writer, {"release": key}, [])

    async def report(self, consumers: Mapping[str, Any], *, release: int | None = None) -> None:
        footprints = {
            name: {
                key: body[key] for key in ("footprints", "unmeasuredProcessDevices") if key in body
            }
            for name, body in consumers.items()
        }
        header: dict[str, object] = {"consumers": footprints}
        if release is not None:
            header["release"] = release
        await write_frame(self._writer, header, [])

    async def close(self) -> None:
        self._on_loss = None
        self._writer.close()
        await self._reader
