"""Provider-agnostic WorkerEndpointProvider, WorkerLease, and ExecutionUsage contracts."""

from __future__ import annotations

import secrets
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from dinkster_protocol import Invocation, InvocationResult, OnInvocationEvent, Worker


@dataclass(frozen=True)
class LeaseRequirements:
    """Compute, VRAM, and pack requirements for acquiring a worker lease."""

    target: str | None = None
    min_gpus: int = 1
    min_vram_bytes: int = 0
    required_packs: tuple[str, ...] = ()
    model_digests: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.min_gpus < 0:
            raise ValueError("LeaseRequirements.min_gpus must be >= 0")
        if self.min_vram_bytes < 0:
            raise ValueError("LeaseRequirements.min_vram_bytes must be >= 0")
        object.__setattr__(self, "required_packs", tuple(self.required_packs))
        object.__setattr__(self, "model_digests", tuple(self.model_digests))


@dataclass(frozen=True)
class LeaseCapabilities:
    """Hardware and pack surface advertised by a leased worker endpoint."""

    gpu_count: int = 1
    vram_bytes: int = 0
    supported_packs: tuple[str, ...] = ()
    gpu_class: str = ""

    def __post_init__(self) -> None:
        if self.gpu_count < 0:
            raise ValueError("LeaseCapabilities.gpu_count must be >= 0")
        if self.vram_bytes < 0:
            raise ValueError("LeaseCapabilities.vram_bytes must be >= 0")
        object.__setattr__(self, "supported_packs", tuple(self.supported_packs))

    def satisfies(self, requirements: LeaseRequirements) -> bool:
        if self.gpu_count < requirements.min_gpus:
            return False
        if requirements.min_vram_bytes > 0 and 0 < self.vram_bytes < requirements.min_vram_bytes:
            return False
        if requirements.required_packs and self.supported_packs:
            if not set(requirements.required_packs).issubset(self.supported_packs):
                return False
        return True


@dataclass(frozen=True)
class ExecutionUsage:
    """Structured per-invocation / per-lease execution timing and metering receipt."""

    lease_wait_ms: float = 0.0
    model_load_ms: float = 0.0
    compute_ms: float = 0.0
    gpu_class: str = ""
    gpu_count: int = 0
    bytes_in: int = 0
    bytes_out: int = 0

    def combine(self, other: ExecutionUsage) -> ExecutionUsage:
        return ExecutionUsage(
            lease_wait_ms=self.lease_wait_ms + other.lease_wait_ms,
            model_load_ms=self.model_load_ms + other.model_load_ms,
            compute_ms=self.compute_ms + other.compute_ms,
            gpu_class=other.gpu_class or self.gpu_class,
            gpu_count=max(self.gpu_count, other.gpu_count),
            bytes_in=self.bytes_in + other.bytes_in,
            bytes_out=self.bytes_out + other.bytes_out,
        )

    def to_wire(self) -> dict[str, object]:
        return {
            "leaseWaitMs": round(self.lease_wait_ms, 3),
            "modelLoadMs": round(self.model_load_ms, 3),
            "computeMs": round(self.compute_ms, 3),
            "gpuClass": self.gpu_class,
            "gpuCount": self.gpu_count,
            "bytesIn": self.bytes_in,
            "bytesOut": self.bytes_out,
        }


class WorkerLease:
    """An acquired compute lease wrapping a Worker with capabilities and usage metering."""

    def __init__(
        self,
        *,
        lease_id: str,
        target: str,
        worker: Worker,
        capabilities: LeaseCapabilities,
        lease_wait_ms: float = 0.0,
        on_release: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.lease_id = lease_id
        self.target = target
        self.worker = worker
        self.capabilities = capabilities
        self._on_release = on_release
        self._released = False
        self._usage = ExecutionUsage(
            lease_wait_ms=lease_wait_ms,
            gpu_class=capabilities.gpu_class,
            gpu_count=capabilities.gpu_count,
        )

    @property
    def released(self) -> bool:
        return self._released

    @property
    def usage(self) -> ExecutionUsage:
        return self._usage

    def record_usage(self, delta: ExecutionUsage) -> None:
        self._usage = self._usage.combine(delta)

    async def invoke(
        self,
        invocation: Invocation,
        on_event: OnInvocationEvent | None = None,
    ) -> InvocationResult:
        if self._released:
            raise RuntimeError(f"WorkerLease {self.lease_id!r} has already been released")
        started = time.perf_counter()
        result = await self.worker.invoke(invocation, on_event=on_event)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        worker_usage = getattr(self.worker, "last_execution_usage", None)
        if isinstance(worker_usage, ExecutionUsage):
            self.record_usage(worker_usage)
        else:
            self.record_usage(
                ExecutionUsage(
                    compute_ms=elapsed_ms,
                    gpu_class=self.capabilities.gpu_class,
                    gpu_count=self.capabilities.gpu_count,
                )
            )
        return result

    async def release(self) -> ExecutionUsage:
        if not self._released:
            self._released = True
            if self._on_release is not None:
                await self._on_release()
        return self._usage


@runtime_checkable
class WorkerEndpointProvider(Protocol):
    """Provider-agnostic compute lease factory (static LAN, warm fleet, serverless, or pod)."""

    async def prepare_lease(
        self,
        requirements: LeaseRequirements,
        model_digests: Sequence[str] = (),
    ) -> None:
        """Fire a non-blocking pre-warm / weight-staging hint at job admission."""
        ...

    async def acquire_lease(self, requirements: LeaseRequirements) -> WorkerLease:
        """Acquire a live WorkerLease satisfying ``requirements``."""
        ...


@dataclass(frozen=True)
class StaticWorkerEntry:
    """One pre-configured static worker endpoint in a StaticEndpointProvider."""

    name: str
    worker: Worker
    capabilities: LeaseCapabilities = field(default_factory=LeaseCapabilities)


class StaticEndpointProvider:
    """WorkerEndpointProvider backed by static LAN/configured worker sessions (remotes.toml)."""

    def __init__(self, entries: Sequence[StaticWorkerEntry]) -> None:
        self._entries: dict[str, StaticWorkerEntry] = {entry.name: entry for entry in entries}
        self._prepared: list[tuple[LeaseRequirements, tuple[str, ...]]] = []

    @property
    def entries(self) -> Mapping[str, StaticWorkerEntry]:
        return self._entries

    @property
    def prepared_hints(self) -> tuple[tuple[LeaseRequirements, tuple[str, ...]], ...]:
        return tuple(self._prepared)

    def _match(self, requirements: LeaseRequirements) -> StaticWorkerEntry:
        target = requirements.target
        if target is not None:
            normalized = target[1:] if target.startswith("@") else target
            entry = self._entries.get(normalized)
            if entry is None:
                raise LookupError(f"unknown worker target {normalized!r}")
            if not entry.capabilities.satisfies(requirements):
                raise LookupError(
                    f"worker {normalized!r} capabilities {entry.capabilities} "
                    f"do not satisfy {requirements}"
                )
            return entry
        for entry in self._entries.values():
            if entry.capabilities.satisfies(requirements):
                return entry
        raise LookupError(f"no static worker satisfies requirements {requirements}")

    async def prepare_lease(
        self,
        requirements: LeaseRequirements,
        model_digests: Sequence[str] = (),
    ) -> None:
        self._prepared.append((requirements, tuple(model_digests)))
        try:
            entry = self._match(requirements)
        except LookupError:
            return
        prewarm = getattr(entry.worker, "prewarm_digests", None)
        if callable(prewarm) and model_digests:
            res = prewarm(tuple(model_digests))
            if isinstance(res, Awaitable):
                await res

    async def acquire_lease(self, requirements: LeaseRequirements) -> WorkerLease:
        started = time.perf_counter()
        entry = self._match(requirements)
        wait_ms = (time.perf_counter() - started) * 1000.0
        return WorkerLease(
            lease_id=f"static-{entry.name}-{secrets.token_hex(6)}",
            target=entry.name,
            worker=entry.worker,
            capabilities=entry.capabilities,
            lease_wait_ms=wait_ms,
        )
