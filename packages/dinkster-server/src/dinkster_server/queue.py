"""The job queue: policy above the already-concurrent engine (DESIGN 3.10).

The engine decides HOW things run (parallel scheduling, admission,
coalescing); the queue decides WHAT runs and WHEN: admission control,
priorities, cancellation, and job identity. Jobs are identified as
(clientId, jobId) - the frontend already treats that pair as the execution
identity, so multi-client/multi-backend is first-class from day one.

max_running_jobs bounds how many jobs execute concurrently (default 1: one
workflow at a time, the familiar posture; raise it deliberately - the
engine's admission lanes keep hardware safe either way).

Run control: pause() stops dispatching (running jobs finish; the queue only
holds new ones back), resume() releases it, clear() cancels what is queued -
all or one client's. Terminal jobs stay queryable for a bounded while
(history_limit) so a client that missed the job_state event can still poll
the result; the oldest terminal jobs are forgotten first.

Durability: the queue itself is in-memory, but an optional QueuePersistence
store records every accepted job before the submission is acknowledged and
retires the record when the job reaches a terminal state. A process that
dies mid-queue leaves those records behind for the store's owner to surface
as interrupted history - nothing is ever re-executed automatically.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import secrets
import time
import traceback
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

from dinkster_engine import (
    CompiledGraph,
    Engine,
    ExecutionError,
    ExecutionRuntime,
    GraphCompileError,
    GraphValidationError,
    RunResult,
)
from dinkster_engine.automatic import AutomaticRecord, CorrectedRecord
from dinkster_graph import Graph, graph_to_wire, lower_selectors
from dinkster_library.reading import executing_workflow
from dinkster_protocol import (
    AttentionPolicyConfig,
    ExportSnapshot,
    PreviewPolicy,
    SavedArtifact,
    SingleJobMultiGpuConfig,
    attention_policy_config_to_wire,
    single_job_multi_gpu_config_to_wire,
)
from dinkster_schema.reporting import ImageDocumentArtifact
from dinkster_values import Value

from .preflight import ModelLicenseRequired
from .projects import ProjectEnvironmentError
from .redaction import PathRedactor

JobState = Literal["queued", "running", "completed", "failed", "cancelled"]

TERMINAL_STATES: frozenset[JobState] = frozenset({"completed", "failed", "cancelled"})
log = logging.getLogger("dinkster.server.queue")


def new_job_ref() -> str:
    """Mint a server-assigned, globally unique job reference (the platform
    plan's jobRef): 12 hex chars of millisecond timestamp + 80 random bits.
    Opaque to clients; lexical order approximates submission order. One
    identity, two wire names: this is the value historically exposed as
    runId, and jobRef is its canonical public name going forward."""
    return f"{int(time.time() * 1000):012x}{secrets.token_hex(10)}"


@dataclass(frozen=True)
class JobKey:
    client_id: str
    job_id: str

    def __str__(self) -> str:
        return f"{self.client_id}/{self.job_id}"


@dataclass
class Job:
    key: JobKey
    graph: Graph
    targets: tuple[str, ...]
    priority: int  # higher runs first; FIFO within a priority
    run_id: str
    fingerprint: str
    """Canonical submission-content digest. The (clientId, jobId) pair is
    an active-window idempotency key: matching content resolves to this job,
    while different content conflicts."""
    compiled_graph: CompiledGraph | None = field(default=None, kw_only=True)
    """Immutable admission-compiled artifact, separate from submitted graph."""
    scope: str = "local"
    project: str = field(default="default", kw_only=True)
    project_uid: str | None = field(default=None, kw_only=True)
    principal_id: str = "local"
    principal_kind: str = "human"
    source_document: str = ""
    """Optional canonical asset digest ("blake3:<hex>") of the workflow
    document this job was compiled from - an execution-OPAQUE provenance
    record (contract agreed with the frontend 2026-07). Never part of
    graph execution or cache identity; it rides the job wire and history
    so any run can answer "what exact document produced this". Empty
    means unset (omitted on the wire, never null)."""
    workflow_name: str = field(default="", kw_only=True)
    """The workflow's name as it read when the job was submitted. Like
    ``source_document`` it is execution-opaque, and history keeps it, so a
    later rename leaves past runs as they were. Empty means none was sent
    (omitted on the wire, never null)."""
    export_snapshot: ExportSnapshot | None = None
    """Opaque compat export payload carried only to output-node invocations."""
    execution: ExecutionRuntime | None = None
    """Immutable extension/worker/schema generation pinned at admission."""
    preview_policy: PreviewPolicy | None = None
    """Effective sampling-preview policy for this job's run, resolved at
    submission from the global default and any workflow/node overrides.
    None means previews stay off."""
    attention_config: AttentionPolicyConfig | None = None
    """Effective job-scoped attention routing policy. None preserves the
    legacy automatic route for non-HTTP callers."""
    single_job_multi_gpu: SingleJobMultiGpuConfig | None = None
    """Effective run-scoped single-job multi-GPU mode and CUDA lanes."""
    cache_enabled: bool = True
    """Whether native result reuse and single-flight coalescing apply."""
    automatic: tuple[AutomaticRecord, ...] = ()
    """Each automatic field the run uses: the value written into ``graph`` and
    whether it was worked out or was the field's default."""
    corrected: tuple[CorrectedRecord, ...] = ()
    """Stored numeric fields corrected in the run, not in its source document."""
    image_storage_float16: bool = False
    """Workflow storage policy captured when the job was accepted."""
    attempt: int = 1
    """Engine-side execution attempt for this jobRef. Retry plumbing is not
    implemented yet, so every current job has exactly one attempt."""
    latest_seq: int = 0
    """Server event-publication watermark for this jobRef."""
    state: JobState = "queued"
    submitted_at: float = field(default_factory=time.time)
    started_at: float | None = None
    execution_started_at: float | None = None
    finished_at: float | None = None
    result: RunResult | None = None
    error: dict[str, Any] | None = None  # heterogeneous JSON error payload
    unmade_outputs: dict[str, list[str]] = field(default_factory=lambda: {})
    node_receipts: dict[str, dict[str, str]] = field(default_factory=lambda: {})
    result_offers: dict[str, dict[str, dict[str, object]]] = field(default_factory=lambda: {})
    artifact_offers: list[dict[str, object]] = field(default_factory=lambda: [])
    artifacts: tuple[SavedArtifact, ...] = ()
    artifacts_publication_started: bool = False
    artifacts_published: bool = False
    task: asyncio.Task[None] | None = None
    prepare_task: asyncio.Future[None] | None = None
    finish_task: asyncio.Future[None] | None = None


JobListener = Callable[[Job], None]
"""Called on every job state transition (queued/running/terminal)."""


class QueuePersistence(Protocol):
    """Durable record of accepted work (HistoryStore implements this).

    All three methods are synchronous and called inline on the event loop,
    deliberately: job_accepted must land before the submission is
    acknowledged (a raise refuses the job), and job_terminal must durably
    record terminal history before retiring accepted work - orderings a
    fire-and-forget thread write cannot provide. The writes are tiny
    WAL-backed rows at human submission rates."""

    def job_accepted(self, job: Job) -> None: ...

    def job_started(self, job: Job) -> None: ...

    def job_terminal(self, job: Job) -> None: ...


class JobGraphAdmissionError(ValueError):
    """The submitted graph is not already in an execution-safe lowered form."""


class JobQueue:
    def __init__(
        self,
        engine: Engine,
        *,
        max_running_jobs: int = 1,
        on_job_event: JobListener | None = None,
        history_limit: int = 256,
        debug_errors: bool = False,
        redactor: PathRedactor | None = None,
        store: QueuePersistence | None = None,
        admit_job: Callable[[Job, Sequence[Job]], Awaitable[bool]] | None = None,
        prepare_job: Callable[[Job], Awaitable[None]] | None = None,
        complete_result: Callable[[Job, RunResult], Awaitable[RunResult]] | None = None,
        settle_job: Callable[[Job, JobState], Awaitable[None]] | None = None,
        finish_run: Callable[[str], Awaitable[None]] | None = None,
        job_context: Callable[[Job], AbstractContextManager[object]] | None = None,
        publish_outputs: Callable[[str, str, Mapping[str, Value]], Awaitable[None]] | None = None,
        publish_image_documents: (
            Callable[[str, Sequence[ImageDocumentArtifact]], Awaitable[tuple[SavedArtifact, ...]]]
            | None
        ) = None,
        cache_hit_valid: Callable[[str, Mapping[str, Value]], bool] | None = None,
    ) -> None:
        if max_running_jobs < 1:
            raise ValueError("max_running_jobs must be >= 1")
        if history_limit < 1:
            raise ValueError("history_limit must be >= 1")
        self._engine = engine
        self._max_running = max_running_jobs
        self._on_job_event = on_job_event
        self._history_limit = history_limit
        # debug_errors=True is the local-debugging escape hatch: error
        # payloads (message, hints, traceback) go out raw. The default sends
        # them path-redacted; the server terminal always logs the raw form.
        self._debug_errors = debug_errors
        self._redactor = redactor if redactor is not None else PathRedactor()
        self._store = store
        self._admit_job = admit_job
        self._prepare_job = prepare_job
        self._complete_result = complete_result
        self._settle_job = settle_job
        self._finish_run_callback = finish_run
        self._job_context = job_context
        self._publish_outputs = publish_outputs
        self._publish_image_documents = publish_image_documents
        self._cache_hit_valid = cache_hit_valid
        self._jobs: dict[JobKey, Job] = {}
        self._pending: list[Job] = []  # sorted by (-priority, seq) at dispatch
        self._seq = itertools.count()
        self._order: dict[JobKey, int] = {}
        self._by_run: dict[str, JobKey] = {}
        self._history: deque[Job] = deque()  # terminal jobs, oldest first
        self._unfinished_runs: dict[str, Job] = {}
        self._running: set[JobKey] = set()
        self._paused = False
        self._maintenance_active = False
        self._wakeup = asyncio.Event()
        self._dispatcher: asyncio.Task[None] | None = None
        self._closed = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if self._dispatcher is None:
            self._dispatcher = asyncio.get_running_loop().create_task(self._dispatch_loop())

    async def close(self) -> None:
        """Stop dispatching, cancel everything in flight, and drain."""
        self._closed = True
        self._wakeup.set()
        running = [self._jobs[key] for key in list(self._running)]
        jobs = {job.run_id: job for job in self.jobs()}
        jobs.update(self._unfinished_runs)
        termination_error: Exception | None = None
        try:
            await self._cancel_jobs(list(jobs.values()), error={"message": "server shutting down"})
        except Exception as exc:  # noqa: BLE001 - shutdown must still drain local work
            log.exception("run authority termination failed during queue shutdown")
            termination_error = exc
        for job in running:
            if job.task is not None:
                try:
                    await job.task
                except asyncio.CancelledError:
                    pass
        if self._dispatcher is not None:
            self._dispatcher.cancel()
            try:
                await self._dispatcher
            except asyncio.CancelledError:
                pass
            self._dispatcher = None
        if termination_error is not None:
            raise termination_error

    # -- public API ---------------------------------------------------------

    def submit(
        self,
        client_id: str,
        job_id: str,
        graph: Graph,
        targets: Sequence[str],
        *,
        priority: int = 0,
        scope: str = "local",
        project: str = "default",
        project_uid: str | None = None,
        principal_id: str = "local",
        principal_kind: str = "human",
        source_document: str = "",
        workflow_name: str = "",
        fingerprint: str = "",
        execution: ExecutionRuntime | None = None,
        compiled_graph: CompiledGraph | None = None,
        export_snapshot: ExportSnapshot | None = None,
        previews: PreviewPolicy | None = None,
        attention_config: AttentionPolicyConfig | None = None,
        single_job_multi_gpu: SingleJobMultiGpuConfig | None = None,
        cache_enabled: bool = True,
        automatic: tuple[AutomaticRecord, ...] = (),
        corrected: tuple[CorrectedRecord, ...] = (),
        image_storage_float16: bool = False,
    ) -> Job:
        """Queue a lowered graph under an optional pre-pinned execution."""
        if self._closed:
            raise RuntimeError("queue is closed")
        execution = execution or self._engine.pin_execution()
        if (validate_cached := self._cache_hit_valid) is not None:

            def cache_hit_valid(outputs: Mapping[str, Value]) -> bool:
                return validate_cached(scope, outputs)

            execution = replace(execution, cache_hit_valid=cache_hit_valid)
        if self._publish_outputs is not None:
            execution = replace(execution, publish_outputs=self._publish_outputs)
        execution = replace(
            execution,
            publish_image_documents=self._publish_image_documents,
            require_image_document_publication=True,
            secret_account_id=principal_id,
        )
        assert execution.schemas is not None
        schemas = execution.schemas
        lowered = lower_selectors(graph, targets, schemas)
        if lowered.problems:
            problem = lowered.problems[0]
            raise JobGraphAdmissionError(
                f"selector admission failed: {problem.code} at node "
                f"{problem.node_id}: {problem.message}"
            )
        if lowered.graph != graph or lowered.targets != tuple(targets):
            raise JobGraphAdmissionError(
                "selector admission failed: stored selector residue would rewrite "
                "the submitted graph or targets"
            )
        if attention_config is not None and type(attention_config) is not AttentionPolicyConfig:
            raise TypeError("attention_config must be an AttentionPolicyConfig")
        if (
            single_job_multi_gpu is not None
            and type(single_job_multi_gpu) is not SingleJobMultiGpuConfig
        ):
            raise TypeError("single_job_multi_gpu must be a SingleJobMultiGpuConfig")
        if type(cache_enabled) is not bool:
            raise TypeError("cache_enabled must be a boolean")
        if type(image_storage_float16) is not bool:
            raise TypeError("image_storage_float16 must be a boolean")
        export_snapshot = deepcopy(export_snapshot)
        if not fingerprint:
            fingerprint_payload: dict[str, object] = {
                "graph": graph_to_wire(graph),
                "targets": list(targets),
                "priority": priority,
                "sourceDocument": source_document,
            }
            if project != "default":
                fingerprint_payload["project"] = project
            if export_snapshot is not None:
                fingerprint_payload["exportSnapshot"] = {
                    "prompt": export_snapshot.prompt,
                    "extraPnginfo": export_snapshot.extra_pnginfo,
                }
            if previews is not None:
                fingerprint_payload["previews"] = {
                    "mode": previews.mode,
                    "nodes": dict(previews.node_modes),
                }
            if attention_config is not None and attention_config != AttentionPolicyConfig():
                fingerprint_payload["attention"] = attention_policy_config_to_wire(attention_config)
            if single_job_multi_gpu is not None:
                fingerprint_payload["singleJobMultiGpu"] = single_job_multi_gpu_config_to_wire(
                    single_job_multi_gpu
                )
            if not cache_enabled:
                fingerprint_payload["cacheEnabled"] = False
            if image_storage_float16:
                fingerprint_payload["imageStorageFloat16"] = True
            fingerprint = hashlib.sha256(
                json.dumps(
                    fingerprint_payload,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
        key = JobKey(client_id, job_id)
        existing = self._jobs.get(key)
        if existing is not None and existing.state not in TERMINAL_STATES:
            if existing.principal_id == principal_id and existing.fingerprint == fingerprint:
                return existing
            raise ValueError(
                f"job key {key} is in use by {existing.state} job with different content"
            )
        job = Job(
            key=key,
            graph=graph,
            targets=tuple(targets),
            priority=priority,
            run_id=new_job_ref(),
            fingerprint=fingerprint,
            compiled_graph=compiled_graph,
            scope=scope,
            project=project,
            project_uid=project_uid,
            principal_id=principal_id,
            principal_kind=principal_kind,
            source_document=source_document,
            workflow_name=workflow_name,
            export_snapshot=export_snapshot,
            execution=execution,
            preview_policy=previews,
            attention_config=attention_config,
            single_job_multi_gpu=single_job_multi_gpu,
            cache_enabled=cache_enabled,
            automatic=automatic,
            corrected=corrected,
            image_storage_float16=image_storage_float16,
        )
        if self._store is not None:
            # Durability before acknowledgment: if the accepted-job record
            # cannot be written, the raise propagates, the submission is
            # refused, and the queue is untouched - no in-memory state for
            # a job the disk never heard of.
            self._store.job_accepted(job)
        if existing is not None:
            # Resubmitting a key retires its terminal predecessor completely:
            # its run must not resolve to the new job, and its history slot
            # must not evict the new job later.
            self._by_run.pop(existing.run_id, None)
            try:
                self._history.remove(existing)
            except ValueError:
                pass
        self._jobs[key] = job
        self._order[key] = next(self._seq)
        self._by_run[job.run_id] = key
        self._pending.append(job)
        self._emit(job)
        self._wakeup.set()
        return job

    def get(self, client_id: str, job_id: str) -> Job | None:
        return self._jobs.get(JobKey(client_id, job_id))

    def job_for_run(self, run_id: str) -> Job | None:
        """Correlate an engine event's run_id back to its job."""
        key = self._by_run.get(run_id)
        return self._jobs.get(key) if key is not None else None

    def jobs(self, client_id: str | None = None) -> list[Job]:
        """All known jobs (bounded by history_limit for terminal ones) in
        submission order; client_id narrows to one client's."""
        jobs = sorted(self._jobs.values(), key=lambda j: self._order[j.key])
        if client_id is None:
            return jobs
        return [job for job in jobs if job.key.client_id == client_id]

    def pending(self) -> list[Job]:
        """Queued jobs in dispatch order (priority, then submission)."""
        return sorted(self._pending, key=lambda j: (-j.priority, self._order[j.key]))

    def running(self) -> list[Job]:
        """Running jobs in submission order."""
        return sorted(
            (self._jobs[key] for key in self._running),
            key=lambda j: self._order[j.key],
        )

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        """Stop dispatching. Running jobs finish; queued jobs wait."""
        self._paused = True

    def resume(self) -> None:
        if self._maintenance_active:
            raise RuntimeError("queue maintenance is active")
        self._paused = False
        self._wakeup.set()

    def begin_maintenance(self) -> str | None:
        """Freeze dispatch while a paused and idle queue is maintained."""
        if self._maintenance_active:
            return "queue maintenance is already active"
        if not self._paused:
            return "queue must be paused before memory maintenance"
        if self._running:
            return "queue must be idle before memory maintenance"
        self._maintenance_active = True
        return None

    def end_maintenance(self) -> None:
        self._maintenance_active = False

    def set_max_running(self, max_running_jobs: int) -> None:
        """Replace the concurrent-job limit and promptly fill new slots."""
        if max_running_jobs < 1:
            raise ValueError("max_running_jobs must be >= 1")
        raised = max_running_jobs > self._max_running
        self._max_running = max_running_jobs
        if raised:
            self._wakeup.set()

    async def clear(self, client_id: str | None = None) -> list[Job]:
        """Cancel every queued job (or one client's). Running jobs are not
        touched - cancel them individually; clearing a queue should not
        yank work already on the hardware."""
        victims = [
            job for job in self.pending() if client_id is None or job.key.client_id == client_id
        ]
        await self._cancel_jobs(victims)
        return victims

    async def cancel(self, client_id: str, job_id: str) -> Job | None:
        """Cancel a queued or running job; terminal jobs are left alone."""
        job = self._jobs.get(JobKey(client_id, job_id))
        if job is None:
            return job
        self._cancel_job(job)
        await self._finish_run(job)
        return job

    def _cancel_job(self, job: Job, *, error: dict[str, Any] | None = None) -> None:
        if job.state == "queued":
            self._pending.remove(job)
            self._finish(job, "cancelled", error=error)
        elif job.state not in TERMINAL_STATES and job.task is not None:
            job.task.cancel()  # _run_job's handler marks it cancelled

    async def _cancel_jobs(
        self, jobs: Sequence[Job], *, error: dict[str, Any] | None = None
    ) -> None:
        for job in jobs:
            self._cancel_job(job, error=error)
        results = await asyncio.gather(
            *(self._finish_run(job) for job in jobs),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _finish_run(self, job: Job) -> None:
        callback = self._finish_run_callback
        if callback is None:
            return
        # History eviction and replacement must not discard credential cleanup.
        self._unfinished_runs[job.run_id] = job

        async def finish() -> None:
            preparing = job.prepare_task
            if preparing is None or preparing.done():
                await callback(job.run_id)
                return
            try:
                await callback(job.run_id)
            finally:
                # Stop existing authority now, then remove anything published
                # by borrowed preparation work that cancellation must drain.
                await asyncio.gather(asyncio.shield(preparing), return_exceptions=True)
                await callback(job.run_id)

        if (
            job.finish_task is None
            or job.finish_task.cancelled()
            or (job.finish_task.done() and job.finish_task.exception() is not None)
        ):
            job.finish_task = asyncio.create_task(finish())
        cancelled = False
        while not job.finish_task.done():
            try:
                await asyncio.shield(job.finish_task)
            except asyncio.CancelledError:
                cancelled = True
        job.finish_task.result()
        self._unfinished_runs.pop(job.run_id, None)
        if cancelled:
            raise asyncio.CancelledError

    async def remove_project(self, project: str, *, submitted_before: float | None = None) -> None:
        """Stop a project's work, settle its publications, then forget its jobs."""
        jobs = [
            job
            for job in self.jobs()
            if job.project == project
            and (submitted_before is None or job.submitted_at < submitted_before)
        ]
        await self._cancel_jobs(jobs)
        await asyncio.gather(
            *(job.task for job in jobs if job.task is not None), return_exceptions=True
        )
        removed = {job.run_id for job in jobs}
        self._history = deque(job for job in self._history if job.run_id not in removed)
        for job in jobs:
            self._by_run.pop(job.run_id, None)
            if self._jobs.get(job.key) is job:
                del self._jobs[job.key]
                del self._order[job.key]

    def status(self) -> dict[str, object]:
        return {
            "queued": len(self._pending),
            "running": sorted(str(key) for key in self._running),
            "maxRunningJobs": self._max_running,
            "paused": self._paused,
        }

    # -- internals -----------------------------------------------------------

    def _emit(self, job: Job) -> None:
        if self._on_job_event is not None:
            self._on_job_event(job)

    def _clean(self, text: str) -> str:
        """Error-payload text bound for the wire: raw only under the
        debug_errors escape hatch, path-redacted otherwise."""
        return text if self._debug_errors else self._redactor.redact_text(text)

    def _finish(self, job: Job, state: JobState, *, error: dict[str, Any] | None = None) -> None:
        job.state = state
        job.error = error
        job.finished_at = time.time()
        if self._store is not None:
            try:
                self._store.job_terminal(job)
            except Exception:  # noqa: BLE001 - a failed write must not kill the server
                # The accepted record lingers, so the next restart
                # conservatively surfaces this job as interrupted.
                log.exception("durable terminal write failed for job %s", job.key)
        self._history.append(job)
        while len(self._history) > self._history_limit:
            evicted = self._history.popleft()
            # Guard on identity: a resubmitted key replaces its terminal
            # predecessor in _jobs, and the stale history entry must not
            # take the live job with it.
            if self._jobs.get(evicted.key) is evicted:
                del self._jobs[evicted.key]
                del self._order[evicted.key]
            self._by_run.pop(evicted.run_id, None)
        self._emit(job)

    async def _dispatch_loop(self) -> None:
        while True:
            await self._wakeup.wait()
            self._wakeup.clear()
            if self._closed:
                return
            while (
                not self._paused
                and not self._maintenance_active
                and self._pending
                and len(self._running) < self._max_running
            ):
                self._pending.sort(key=lambda j: (-j.priority, self._order[j.key]))
                admitted: Job | None = None
                for candidate in tuple(self._pending):
                    if candidate not in self._pending:
                        continue
                    if self._admit_job is not None:
                        try:
                            ready = await self._admit_job(
                                candidate, tuple(self._jobs[key] for key in self._running)
                            )
                        except Exception as exc:  # noqa: BLE001 - keep other jobs dispatchable
                            log.exception("job admission failed for %s", candidate.key)
                            if candidate in self._pending:
                                self._pending.remove(candidate)
                                self._finish(
                                    candidate, "failed", error={"message": self._clean(str(exc))}
                                )
                            continue
                        if not ready:
                            continue
                    # Admission may await worker exit. Cancellation, pause and
                    # concurrency changes during that wait still take effect.
                    if (
                        self._closed
                        or self._paused
                        or self._maintenance_active
                        or len(self._running) >= self._max_running
                    ):
                        break
                    if candidate in self._pending:
                        admitted = candidate
                        break
                if admitted is None:
                    break
                job = admitted
                self._pending.remove(job)
                job.state = "running"
                job.started_at = time.time()
                if self._store is not None:
                    try:
                        self._store.job_started(job)
                    except Exception:  # noqa: BLE001 - must not kill the dispatcher
                        log.exception("durable job-started write failed for job %s", job.key)
                self._running.add(job.key)
                job.task = asyncio.get_running_loop().create_task(self._run_job(job))
                self._emit(job)

    async def _run_job(self, job: Job) -> None:
        ownership = ExitStack()
        terminal_state: JobState = "completed"
        error: dict[str, Any] | None = None
        try:
            if self._prepare_job is not None:
                job.prepare_task = asyncio.ensure_future(self._prepare_job(job))
                await job.prepare_task
            if self._job_context is not None:
                ownership.enter_context(self._job_context(job))
            if job.execution is not None:

                def receive_artifacts(artifacts: tuple[SavedArtifact, ...]) -> None:
                    job.artifacts = artifacts

                job.execution = replace(job.execution, on_artifacts=receive_artifacts)
            job.execution_started_at = time.time()
            with executing_workflow():
                if job.compiled_graph is not None:
                    result = await self._engine.run_compiled(
                        job.compiled_graph,
                        run_id=job.run_id,
                        attempt_id=job.attempt,
                        execution=job.execution,
                        export_snapshot=job.export_snapshot,
                        preview_policy=job.preview_policy,
                        attention_config=job.attention_config,
                        single_job_multi_gpu=job.single_job_multi_gpu,
                        cache_enabled=job.cache_enabled,
                        image_storage_float16=job.image_storage_float16,
                    )
                else:
                    result = await self._engine.run(
                        job.graph,
                        job.targets,
                        run_id=job.run_id,
                        attempt_id=job.attempt,
                        execution=job.execution,
                        export_snapshot=job.export_snapshot,
                        preview_policy=job.preview_policy,
                        attention_config=job.attention_config,
                        single_job_multi_gpu=job.single_job_multi_gpu,
                        cache_enabled=job.cache_enabled,
                        image_storage_float16=job.image_storage_float16,
                    )
            if self._complete_result is not None:
                completion = asyncio.ensure_future(self._complete_result(job, result))
                cancelled = False
                while not completion.done():
                    try:
                        await asyncio.shield(completion)
                    except asyncio.CancelledError:
                        cancelled = True
                result = completion.result()
                if cancelled:
                    raise asyncio.CancelledError
            job.result = result
        except asyncio.CancelledError:
            terminal_state = "cancelled"
            raise
        except ModelLicenseRequired as exc:
            terminal_state = "failed"
            error = {
                "kind": "model-license",
                "message": str(exc),
                "models": exc.decisions,
            }
        except GraphCompileError as exc:
            terminal_state = "failed"
            error = {"kind": "compile", "code": exc.code, "message": self._clean(str(exc))}
        except GraphValidationError as exc:
            terminal_state = "failed"
            error = {
                "kind": "validation",
                "diagnostics": [
                    {
                        "severity": d.severity,
                        "code": d.code,
                        "nodeId": d.node_id,
                        "inputId": d.input_id,
                        "message": self._clean(d.message),
                    }
                    for d in exc.diagnostics
                ],
            }
        except ExecutionError as exc:
            terminal_state = "failed"
            log.exception("job %s failed with ExecutionError", job.key)
            if exc.error.traceback:
                # The node's own traceback (remote frames when the node ran
                # in an isolated worker) is not part of the local raise that
                # log.exception prints; keep the raw form in the terminal.
                log.error("job %s node traceback:\n%s", job.key, exc.error.traceback)
            error = {
                "kind": "execution",
                "type": type(exc).__name__,
                "nodeId": exc.error.node_id,
                "nodeType": exc.error.node_type,
                "message": self._clean(exc.error.message),
                # The traceback always rides along so failures stay
                # debuggable; redaction (not omission) is the privacy
                # boundary, and the terminal log above keeps the raw form.
                "traceback": self._clean(exc.error.traceback),
            }
            if isinstance(exc.validation_error, ModelLicenseRequired):
                error.update(kind="model-license", models=exc.validation_error.decisions)
            if exc.error.hints:
                error["hints"] = [
                    {
                        "code": hint.code,
                        "message": self._clean(hint.message),
                        **({"inputId": hint.input_id} if hint.input_id is not None else {}),
                        **(
                            {"suggestion": self._clean(hint.suggestion)}
                            if hint.suggestion is not None
                            else {}
                        ),
                    }
                    for hint in exc.error.hints
                ]
        except ProjectEnvironmentError as exc:
            terminal_state = "failed"
            error = {"kind": "project-environment", "message": self._clean(str(exc))}
        except Exception as exc:  # noqa: BLE001 - a job must never kill the server
            terminal_state = "failed"
            log.exception("job %s failed with %s", job.key, type(exc).__name__)
            error = {
                "kind": "internal",
                "type": type(exc).__name__,
                "message": self._clean(str(exc)),
                "traceback": self._clean(traceback.format_exc()),
            }
        finally:
            try:
                try:
                    await self._finish_run(job)
                except Exception:  # noqa: BLE001 - settlement must still drain local work
                    log.exception("run authority termination failed for job %s", job.key)
                    terminal_state = "failed"
                    error = {
                        "kind": "run-authority",
                        "message": "Run authority termination could not be confirmed",
                    }
            finally:
                try:
                    if self._settle_job is not None:
                        try:
                            settlement = asyncio.ensure_future(
                                self._settle_job(job, terminal_state)
                            )
                            cancelled = False
                            while not settlement.done():
                                try:
                                    await asyncio.shield(settlement)
                                except asyncio.CancelledError:
                                    cancelled = True
                            settlement.result()
                            if cancelled:
                                raise asyncio.CancelledError
                        except Exception:  # noqa: BLE001 - recovery cannot change a terminal result
                            log.exception("job settlement failed for job %s", job.key)
                finally:
                    try:
                        self._finish(job, terminal_state, error=error)
                    finally:
                        try:
                            ownership.close()
                        finally:
                            self._running.discard(job.key)
                            self._wakeup.set()
