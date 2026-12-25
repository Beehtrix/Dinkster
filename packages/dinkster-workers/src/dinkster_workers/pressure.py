"""Return idle peer pages to an allocator inside an existing GPU lease."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from uuid import uuid4

from dinkster_memory import MemoryGovernor, ReservationRequest
from dinkster_memory.reservations import merge_requests

from .boundary import BoundaryError
from .devices import DeviceMap
from .relay import MemoryRelay, SendHeader
from .reservations import grant_for_worker


class AllocatorPressure:
    """Only allocator threads wait for replies. The worker loop services the wire."""

    def __init__(self, send: SendHeader) -> None:
        self._send = send
        self._loop = asyncio.get_running_loop()
        self._thread = threading.get_ident()
        self._devices: dict[str, set[str]] = {}
        self._pending: dict[str, asyncio.Future[int]] = {}

    def grant(self, header: Mapping[str, Any]) -> None:
        self._devices[str(header["requestId"])] = set(header.get("pressureDevices", ()))

    def release(self, request_id: str) -> None:
        self._devices.pop(request_id, None)

    def reply(self, header: Mapping[str, Any]) -> None:
        reply = self._pending.get(str(header.get("token")))
        if reply is not None and not reply.done():
            freed = header.get("freed")
            reply.set_result(freed if type(freed) is int and freed > 0 else 0)

    def close(self) -> None:
        self._devices.clear()
        for reply in self._pending.values():
            if not reply.done():
                reply.set_result(0)

    def hook(self, request_id: str) -> Callable[[str, int], int]:
        def reclaim(device: str, size: int) -> int:
            if threading.get_ident() == self._thread or size <= 0:
                return 0
            future = asyncio.run_coroutine_threadsafe(
                self._ask(request_id, device, size), self._loop
            )
            try:
                return future.result(timeout=60)
            except TimeoutError:
                future.cancel()
                return 0

        return reclaim

    async def _ask(self, request_id: str, device: str, size: int) -> int:
        devices = self._devices.get(request_id)
        if not devices or device not in devices:
            return 0
        # A lease serializes streaming on this GPU. Once idle peers yield
        # nothing, repeated page faults should stay inside the allocator.
        devices.remove(device)
        token = uuid4().hex
        reply = self._pending[token] = self._loop.create_future()
        try:
            await self._send(
                {
                    "type": "memoryPressure",
                    "requestId": request_id,
                    "token": token,
                    "device": device,
                    "bytes": size,
                }
            )
            freed = await reply
            if freed:
                devices.add(device)
            return freed
        finally:
            self._pending.pop(token, None)


class PeerPressure:
    """Parent authority for one streaming lease. Device names on the wire are local."""

    def __init__(
        self,
        governor: MemoryGovernor,
        relay: MemoryRelay,
        devices: DeviceMap | None,
        requests: Sequence[ReservationRequest],
        granted: Mapping[str, int],
        send: SendHeader,
    ) -> None:
        self._governor = governor
        self._relay = relay
        self._send = send
        self._devices = devices
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self.limits = grant_for_worker(
            {
                key: min(granted[key], r.working_set)
                for key, r in merge_requests(requests).items()
                if r.working_set
                and granted.get(key)
                and governor.footprint(key) > relay.worker_footprint(key)
            },
            devices,
        )

    def start(self, header: Mapping[str, Any]) -> None:
        local = str(header.get("device"))
        size = header.get("bytes")
        if local not in self.limits or type(size) is not int or size <= 0 or local in self._tasks:
            raise BoundaryError("invalid memory pressure request")
        device = self._devices.residency(local) if self._devices else local
        target = min(size, self.limits[local])

        async def trim() -> None:
            freed = 0
            try:
                freed = await self._governor.shed(
                    device, target, exclude=self._relay.worker_pools()
                )
            except Exception:
                logging.getLogger(__name__).exception("Peer memory reclaim failed")
            finally:
                self._tasks.pop(local, None)
            await self._send(
                {"type": "memoryPressureResult", "token": header.get("token"), "freed": freed}
            )

        task = self._tasks[local] = asyncio.create_task(trim())
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())

    def close(self) -> None:
        for task in self._tasks.values():
            task.cancel()
