"""The engine loop: plan, resolve, cache-check, invoke, store.

Location-agnostic by construction: the only way node code runs is
Worker.invoke (hazard H3), and cache keys derive from schema signature, input
fingerprints, and any structural region occurrence scope (hazard H4), so
entries are shareable across processes and machines.

Parallel by construction (hazard H12): the plan is a DAG and the scheduler
is ready-set - every node whose dependencies are satisfied dispatches
concurrently, bounded only by max_concurrency (a resource declaration, not
node code). run() is reentrant, so whole workflows execute in parallel as
plain concurrent run() calls; an engine-wide single-flight table coalesces
identical computations across nodes and runs. Any interleaving produces
identical results - concurrency changes wall-clock time and nothing else.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import math
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Container, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import Literal, cast

from dinkster_graph import (
    PORTS_NODE_ID,
    REGION_INDEX_PORT_ID,
    REGION_INDEX_PORT_TYPE,
    SEEDS_NODE_ID,
    AbsentInput,
    Diagnostic,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    TypedLiteral,
    elaborate_graph,
    graph_from_wire,
    graph_output_types,
    has_errors,
    migrate_node_replacements,
    node_identities,
    region_interface,
    snapshot_graph,
    top_level_node_id,
    validate,
    validate_loops,
)
from dinkster_graph.plan import dependency_map, output_node_targets, reachable_from
from dinkster_graph.residency import ResidentTopology
from dinkster_protocol import (
    GRAPH_COMPILE_ERROR_GENERATION_MISMATCH,
    AdmissionInvocation,
    AdmissionWorker,
    AssetFolderContext,
    AttentionPolicy,
    AttentionPolicyConfig,
    AttentionRouteToken,
    BlockedOutput,
    CachedResult,
    CacheKey,
    CacheStore,
    CurrentOutputRef,
    ErrorHint,
    ExportSnapshot,
    ExtensionSnapshot,
    ExternalOutputRef,
    GraphCompilerRegistrySnapshot,
    Invocation,
    InvocationEvent,
    InvocationResult,
    LazyStatusInvocation,
    LazyStatusResult,
    LazyStatusWorker,
    LocalOutputRef,
    MediaSourceAuthority,
    NodeError,
    PreviewPolicy,
    SamplerRegistrySnapshot,
    SavedArtifact,
    SingleJobMultiGpuConfig,
    Worker,
    canonical_attention_route_token_bytes,
    extension_behavior_hash,
    resolve_attention_runtime_status,
    use_transient_cache_writes,
)
from dinkster_protocol.run_control import InvocationLease
from dinkster_schema import (
    ColorWidget,
    CurveWidget,
    Input,
    NodeSchema,
    NumberWidget,
    RunExecutionContext,
    TypeExpr,
    WidgetRepresentations,
    combo_type_mismatch_is_error,
    plan_asset_coercion,
    plan_type_equivalence,
    schema_signature,
)
from dinkster_schema.body import input_group_view
from dinkster_schema.media import media_diagnostics
from dinkster_schema.records import (
    contains_records,
    project_record_value,
    record_field_bindings,
    record_value_problem,
    refresh_record_names,
    wrap_declared_value,
)
from dinkster_schema.reporting import LOG_EVENT, EncodedPreviewArtifact, ImageDocumentArtifact
from dinkster_values import (
    ABSENT_ORIGIN_META_KEY,
    ABSENT_REASON_META_KEY,
    ABSENT_STANDS_FOR_META_KEY,
    ASSET_BASE_TYPE,
    CORE_INT,
    HISTOGRAM_TYPE,
    LENGTH_META_KEY,
    RESOURCES_META_KEY,
    EncodedPayload,
    ResourcePins,
    TypeRegistry,
    UnresolvablePayload,
    Value,
    ValueMeta,
    default_encode,
    is_absent,
    iter_value_tree,
    list_children,
    make_absent_value,
    make_list_value,
    parse_list_type_id,
    runtime_type_atoms,
    stable_hash,
    value_resource_ids,
    value_resource_refs,
)
from dinkster_values.colors import fit_color

from .compile import (
    CompiledGraph,
    GraphCompileError,
    GraphCompileTransport,
    compile_graph,
)
from .control import EngineRunContext, RunControlState
from .events import EngineEvent, EventListener
from .expansion import admit_expansion, referenced_output
from .seeds import round_seed

logger = logging.getLogger(__name__)

ExecutionArm = Literal["native", "comfyui"]


class GraphValidationError(Exception):
    def __init__(self, diagnostics: Sequence[Diagnostic]) -> None:
        self.diagnostics = list(diagnostics)
        lines = [f"{d.severity}[{d.code}] {d.node_id or '-'}: {d.message}" for d in diagnostics]
        super().__init__("graph validation failed:\n" + "\n".join(lines))


class ProviderResolutionError(ValueError):
    """A graph node has no compatible implementation at admission."""

    def __init__(
        self,
        *,
        node_id: str,
        node_type: str,
        title: str,
        capability: str,
        remedy: str,
    ) -> None:
        self.node_id = node_id
        self.node_type = node_type
        self.title = title
        self.capability = capability
        self.remedy = remedy
        super().__init__(
            f"{title} cannot run because {capability} is unavailable on this server. {remedy}"
        )


class ExecutionError(Exception):
    def __init__(self, error: NodeError, *, validation_error: Exception | None = None) -> None:
        self.error = error
        self.validation_error = validation_error
        super().__init__(f"node {error.node_id} ({error.node_type}) failed: {error.message}")


class ActiveRunIdError(Exception):
    """Raised when a caller reuses an id belonging to an active run."""


@dataclass(frozen=True)
class ExecutionSelection:
    """One node attempt's execution decision (stage 6 dispatch).

    ``target`` is the arm name the dispatching worker facade must invoke;
    ``cache_tag`` is the arm's execution identity - a stable string naming
    the executing implementation's identity (e.g. the native runtime
    identity including its runtime facts). These fields and the selected
    attention route are cache-key components (the binding is structural, not
    a naming convention), so different implementations or float-visible
    attention routes never share an entry, and rotating either identity rotates
    its keys.
    Ephemeral facts (process tokens, PIDs) must NOT ride either field - a
    worker restart is not a different computation. ``attention_diagnostic``
    is receipt evidence, not execution identity, and does not affect caching."""

    target: str
    cache_tag: str
    worker: str | None = None
    provider: str | None = None
    pack: str | None = None
    execution_arm: ExecutionArm = "native"
    fp8_matmul: bool = False
    diffusion_dtype: str | None = None
    text_dtype: str | None = None
    vae_dtype: str | None = None
    attention_policy: AttentionPolicy = "auto"
    attention_route_token: AttentionRouteToken | None = None
    attention_diagnostic: str | None = None
    single_job_multi_gpu: SingleJobMultiGpuConfig | None = None

    def __post_init__(self) -> None:
        # Planning runs BEFORE cache lookup: a blank selection would key a
        # cache entry and only fail later (or never) at the dispatcher.
        # Malformed selections are wiring errors, refused at the source.
        if not self.target:
            raise ValueError("ExecutionSelection.target must be non-empty")
        if not self.cache_tag:
            raise ValueError("ExecutionSelection.cache_tag must be non-empty")
        if self.worker == "":
            raise ValueError("ExecutionSelection.worker must be non-empty when present")
        if self.provider == "":
            raise ValueError("ExecutionSelection.provider must be non-empty when present")
        if self.pack == "":
            raise ValueError("ExecutionSelection.pack must be non-empty when present")
        if self.execution_arm not in ("native", "comfyui"):
            raise ValueError("ExecutionSelection.execution_arm must be 'native' or 'comfyui'")
        if self.attention_diagnostic == "":
            raise ValueError("ExecutionSelection.attention_diagnostic must be a non-empty string")
        resolve_attention_runtime_status(self.attention_policy, self.attention_route_token)


PlanExecution = Callable[
    [
        str,
        str,
        NodeSchema,
        Mapping[str, Value],
        str,
        AttentionPolicyConfig | None,
        SingleJobMultiGpuConfig | None,
    ],
    "Awaitable[ExecutionSelection | None]",
]
"""Engine hook: decide where one node attempt executes, BEFORE cache
lookup. Called with (node_id, node_type, effective schema, resolved inputs,
run_id, attention policy config, single-job multi-GPU config) after input
resolution and absent policies;
returns None for node types not enrolled in dispatch (the invocation proceeds
exactly as without the hook). Raises ExecutionError to fail the node loudly
(conflicting or dead resident owners). Called exactly once per attempt; the
returned selection feeds both the cache key and the invocation, so they cannot
diverge."""

ResolveProviders = Callable[[Graph], Graph]
"""Admission hook that binds implementation providers on a transient graph."""

PreflightProviderAssets = Callable[
    [Graph, frozenset[str], Mapping[str, Sequence[str]]],
    "Awaitable[tuple[frozenset[str], list[dict[str, object]]]]",
]
"""Admission hook returning selected remote digests and their unresolved plan."""


@dataclass(frozen=True)
class ExecutionRuntime:
    """Immutable worker topology and extension generation for one run.

    Hosts may atomically replace the current runtime while admitted runs keep
    this value. Only the digest crosses the worker boundary; worker/planner
    objects remain process-local implementation details.
    """

    worker: Worker
    plan_execution: PlanExecution | None = None
    resolve_providers: ResolveProviders | None = None
    preflight_provider_assets: PreflightProviderAssets | None = None
    remote_model_needs: Callable[[Graph], Sequence[Mapping[str, object]]] | None = None
    """Source declarations for host policy review, without acquisition or digest rebinding."""
    run_finished: Callable[[str], None] | None = None
    run_context: Callable[[str], AbstractContextManager[None]] | None = None
    owner_alive: Callable[[str], bool] | None = None
    cache_hit_valid: Callable[[Mapping[str, Value]], bool] | None = None
    """Host-side validator for external references in a cached result."""
    validate_inputs: Callable[[str, NodeSchema, Mapping[str, Value]], Awaitable[None]] | None = None
    """Host authority check on resolved inputs, before dispatch or cache reuse."""
    secret_account_id: str | None = None
    """Host-authenticated account partition for secret-node results, never a credential."""
    secret_deployment_allowed: bool = False
    """Deployment authority at admission, so limited callers cannot reuse its results."""
    resolve_secret: Callable[[str], str | None] | None = field(
        default=None, compare=False, repr=False
    )
    """Account-scoped authority pinned at admission, separate from graph and cache data."""
    extension_snapshot: ExtensionSnapshot = ExtensionSnapshot()
    sampler_registry_snapshot: SamplerRegistrySnapshot = SamplerRegistrySnapshot()
    graph_compiler_registry: GraphCompilerRegistrySnapshot = GraphCompilerRegistrySnapshot()
    graph_compile_transport: GraphCompileTransport | None = None
    schemas: Mapping[str, NodeSchema] | None = None
    resident_topology: ResidentTopology | None = None
    node_unavailability: Mapping[str, str] = field(default_factory=dict[str, str])
    node_exclusions: Mapping[str, str] = field(default_factory=dict[str, str])
    prepare_host_types: Callable[[set[str]], Awaitable[None]] | None = None
    known_types: Container[str] | None = None
    placement_worker: Callable[[str], str | None] | None = None
    """Run-local worker attribution for placed nodes without a dispatch selection."""
    publish_outputs: Callable[[str, str, Mapping[str, Value]], Awaitable[None]] | None = None
    """Persist host ownership before exposing this runtime node's output descriptors."""
    resident_results: bool = False
    """Return run-target outputs where they live. The caller reads a value
    that is still in a worker on demand and decides who keeps it; without
    this the run copies every such value into this process before returning."""
    on_artifacts: Callable[[tuple[SavedArtifact, ...]], None] | None = None
    """Receive validated files when the run exits, including failure or cancellation."""
    publish_preview_artifacts: (
        Callable[[str, Sequence[EncodedPreviewArtifact]], Awaitable[tuple[SavedArtifact, ...]]]
        | None
    ) = None
    publish_image_documents: (
        Callable[[str, Sequence[ImageDocumentArtifact]], Awaitable[tuple[SavedArtifact, ...]]]
        | None
    ) = None
    require_image_document_publication: bool = False
    """Reject document-bearing results unless the host persists their originals."""
    asset_folders: AssetFolderContext | None = None
    validate_saved_artifacts: (
        Callable[[str, Sequence[Mapping[str, object]], int], Awaitable[tuple[SavedArtifact, ...]]]
        | None
    ) = None
    saved_file_previews_enabled: bool = False
    publish_saved_file_previews: (
        Callable[
            [Sequence[SavedArtifact], Sequence[Mapping[str, object]]],
            Awaitable[tuple[SavedArtifact, ...]],
        ]
        | None
    ) = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_exclusions", MappingProxyType(dict(self.node_exclusions)))
        object.__setattr__(
            self,
            "node_unavailability",
            MappingProxyType(dict(self.node_unavailability) | dict(self.node_exclusions)),
        )
        if bool(self.graph_compiler_registry.contributions) != (
            self.graph_compile_transport is not None
        ):
            raise ValueError("graph compiler declarations and transport must be present together")

    @cached_property
    def extension_behavior_hash(self) -> str | None:
        """None is the compatibility-preserving no-extension sentinel."""
        if not self.extension_snapshot.extensions:
            return None
        return extension_behavior_hash(self.extension_snapshot)

    @cached_property
    def extension_snapshot_digest(self) -> str:
        behavior_hash = self.extension_behavior_hash
        if behavior_hash is None:
            behavior_hash = extension_behavior_hash(self.extension_snapshot)
        return "sha256:" + behavior_hash


PinExecution = Callable[[], ExecutionRuntime]
_execution_runtime: ContextVar[ExecutionRuntime | None] = ContextVar(
    "dinkster_engine_execution_runtime", default=None
)


@dataclass(frozen=True)
class RunResult:
    """What a run produced.

    The determinism invariant (hazard H12) is over `outputs`: same document,
    same values, under any schedule. `executed` and `cached` are completion-
    ordered observability data and legitimately vary with interleaving - e.g.
    which of two concurrent runs owns a coalesced computation (executed) and
    which consumes it (cached) is a race by design.
    """

    run_id: str
    outputs: Mapping[str, Mapping[str, Value]]  # target node_id -> output_id -> Value
    executed: tuple[str, ...]
    cached: tuple[str, ...]
    diagnostics: tuple[Diagnostic, ...]
    skipped: tuple[str, ...] = ()
    """Nodes that did not execute because a skip-policy input arrived absent
    (DESIGN 3.15). An engine decision recorded here and in node_skipped
    events - never a value smuggled through node code. Completion-ordered
    like executed/cached."""
    artifacts: tuple[SavedArtifact, ...] = ()
    """Fresh output-node files imported during this run. Cache hits never
    replay artifacts because they do not repeat the filesystem side effect."""


def output_summary(
    outputs: Mapping[str, Value], registry: TypeRegistry | None = None
) -> dict[str, dict[str, object]]:
    """Per-output ``{typeId, length?, value?}`` carried on node_finished/
    node_cached event details, so frontends can render runtime type/element-
    count badges on intermediate edges mid-run instead of waiting for job
    completion.

    Reads envelope metadata and, given a registry, registered inline scalars
    or bounded lists of them. Rich payloads are never loaded for a preview.
    ``value`` omitted means "not inline", never absence - absence rides
    node_skipped and typed core.absent envelopes."""

    def inline_list(value: Value) -> object | None:
        remaining = 256

        def read(item: Value, depth: int) -> object | None:
            nonlocal remaining
            remaining -= 1
            if remaining < 0 or depth > 16:
                return None
            children = list_children(item)
            if children is None:
                scalar = registry.inline_of(item) if registry is not None else None
                return None if isinstance(scalar, float) and not math.isfinite(scalar) else scalar
            if len(children) > remaining:
                return None
            result: list[object] = []
            for child in children:
                inline = read(child, depth + 1)
                if inline is None:
                    return None
                result.append(inline)
            return result

        result = read(value, 0)
        if result is not None and len(json.dumps(result, ensure_ascii=True)) <= 16384:
            return result
        return None

    summary: dict[str, dict[str, object]] = {}
    for output_id, value in outputs.items():
        entry: dict[str, object] = {"typeId": value.type_id}
        media_meta = {
            key: value.meta.get(key)
            for key in (
                "shape",
                "dtype",
                "channels",
                "color",
                "polarity",
                "semantic",
                "region_count",
                "region_frames",
                "region_fields",
            )
            if value.meta.get(key) is not None
        }
        if media_meta:
            entry["meta"] = media_meta
        length = value.meta.get(LENGTH_META_KEY)
        if isinstance(length, int):
            entry["length"] = length
        if registry is not None:
            scalar = (
                inline_list(value)
                if list_children(value) is not None
                else registry.inline_of(value)
            )
            if scalar is not None:
                entry["value"] = scalar
        summary[output_id] = entry
    return summary


# Cache-miss explanation memory: one record per runtime node id (iteration
# ids included). Bounds the dev-mode bookkeeping, not any cache.
_KEY_MEMORY_CAP = 4096


class _ProducedReferences:
    """Keep outputs only while a possible consumer or DAG export needs them.

    Lazy edges count until their consumer finishes. Removing an unused branch
    also retires its ancestors, without executing them or dropping a shared
    ancestor still reachable by another consumer. When dynamic graph expansion
    or run-control overrides exist, intermediate outputs remain retained only
    while any expanding/control node is still pending; once all expanders have
    settled, completed non-target intermediates retire immediately.
    """

    def __init__(
        self,
        deps: Mapping[str, set[str]],
        targets: Sequence[str],
        produced: dict[str, Mapping[str, Value]],
        *,
        pending_expanders: Iterable[str] = (),
    ) -> None:
        self._deps: dict[str, set[str]] = {k: set(v) for k, v in deps.items()}
        self._targets = set(targets)
        self._produced = produced
        self._uses: dict[str, int] = dict.fromkeys(self._deps, 0)
        for dependencies in self._deps.values():
            for dependency in dependencies:
                self._uses[dependency] = self._uses.get(dependency, 0) + 1
        self._pending_expanders = set(pending_expanders)
        self._completed_inputs: set[str] = set()

    def register_dynamic_edges(
        self,
        new_deps: Mapping[str, set[str]],
        *,
        extra_targets: Iterable[str] = (),
        new_expanders: Iterable[str] = (),
        completed_expander: str | None = None,
    ) -> None:
        self._targets.update(extra_targets)
        self._pending_expanders.update(new_expanders)
        for node_id, dependencies in new_deps.items():
            prev = self._deps.get(node_id)
            if prev is not None:
                for dep in prev:
                    self._uses[dep] = max(0, self._uses.get(dep, 0) - 1)
            copied = set(dependencies)
            self._deps[node_id] = copied
            self._uses.setdefault(node_id, 0)
            for dep in copied:
                self._uses[dep] = self._uses.get(dep, 0) + 1
        if completed_expander is not None:
            self._pending_expanders.discard(completed_expander)
        self._drain_retired()

    def expander_finished(self, node_id: str) -> None:
        if node_id in self._pending_expanders:
            self._pending_expanders.discard(node_id)
            self._drain_retired()

    def _drain_retired(self) -> None:
        if self._pending_expanders:
            return
        for node_id in list(self._completed_inputs):
            self._retire_from(node_id)
        for node_id, count in list(self._uses.items()):
            if count == 0 and node_id not in self._targets:
                self._retire_from(node_id)

    def _retire_from(self, start: str) -> None:
        retired = [start]
        while retired:
            current = retired.pop()
            dead = self._uses.get(current, 0) == 0 and current not in self._targets
            if dead:
                self._produced.pop(current, None)
            if dead or current in self._completed_inputs:
                for dependency in self._deps.pop(current, ()):
                    self._uses[dependency] = max(0, self._uses.get(dependency, 0) - 1)
                    if self._uses[dependency] == 0 and dependency not in self._targets:
                        retired.append(dependency)

    def finished(self, node_id: str, *, retain_inputs: bool = False) -> None:
        was_expander = node_id in self._pending_expanders
        if was_expander:
            self._pending_expanders.discard(node_id)
        if retain_inputs and self._uses.get(node_id, 0) > 0:
            if was_expander and not self._pending_expanders:
                self._drain_retired()
            return
        self._completed_inputs.add(node_id)
        if self._pending_expanders:
            return
        if was_expander:
            self._drain_retired()
        else:
            self._retire_from(node_id)


def _selected_branch(schema: NodeSchema, inputs: Mapping[str, Value], node: GraphNode) -> str:
    """The member input a selector node's pick names; ``ValueError`` explains a bad pick."""
    selector = schema.selector
    assert selector is not None
    pick = inputs.get(selector.input)
    names = inputs.get(selector.names) if selector.names is not None else None
    return selector.pick(
        selector.members(schema.inputs),
        None if pick is None else pick.resolve(),
        linked=isinstance(node.inputs.get(selector.input), Link),
        names=None if names is None else cast("list[str]", names.resolve()),
    )


class Engine:
    def __init__(
        self,
        *,
        schemas: Mapping[str, NodeSchema],
        registry: TypeRegistry,
        worker: Worker,
        cache: CacheStore,
        on_event: EventListener | None = None,
        max_concurrency: int | None = None,
        resource_capacities: Mapping[str, int] | None = None,
        pins: ResourcePins | None = None,
        explain_misses: bool = False,
        plan_execution: PlanExecution | None = None,
        run_finished: Callable[[str], None] | None = None,
        owner_alive: Callable[[str], bool] | None = None,
        extension_snapshot: ExtensionSnapshot | None = None,
        pin_execution: PinExecution | None = None,
    ) -> None:
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        for kind, capacity in (resource_capacities or {}).items():
            if not kind:
                raise ValueError("resource kinds must be non-empty strings")
            if capacity < 1:
                raise ValueError(f"resource capacity for {kind!r} must be >= 1")
        self._schemas = dict(schemas)
        self._registry = registry
        self._worker = worker
        self._cache = cache
        self._on_event = on_event
        # Bounds concurrent worker invocations engine-wide (across runs).
        # One global knob for now; per-worker/per-device slots arrive with placement.
        self._invoke_slots = (
            asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None
        )
        # Resource admission (hazard H12): schemas declare what a node
        # occupies (e.g. "gpu"); the engine owns how many may occupy each
        # lane at once. Undeclared lanes default to capacity 1 - the sane
        # default for a GPU (one occupying invocation at a time) and for the
        # implicit "compute" lane plain local nodes share (parallel node
        # execution limited by default). Configure {"gpu": 2} or
        # {"compute": 4} to widen deliberately. Engine-wide, so admission
        # holds across concurrent runs. Distinct from memory reservation: a
        # slot bounds simultaneous execution, VRAM budgets bound whether
        # allocations fit (DESIGN.md 3.10). With placement, abstract kinds
        # resolve to concrete devices ("cuda:0") and admission moves to the
        # machine that owns the hardware.
        self._resource_capacities = dict(resource_capacities or {})
        self._resource_slots: dict[str, asyncio.Semaphore] = {}
        self._lane_in_use: dict[str, int] = {}  # observability for resource_status()
        # Single-flight: cache key -> future of that computation's outputs.
        # Shared across runs, so two workflows needing the same computation
        # execute it once. Non-idempotent nodes have unique keys, so they are
        # never coalesced - by construction, not special-casing.
        self._inflight: dict[str, asyncio.Future[CachedResult]] = {}
        # Resource pins (DESIGN 3.10): every resource-referencing envelope a run
        # routes is pinned for the run's lifetime, so a ram-lane release in
        # another process can see references that live only in this run's
        # variables. Share the same registry with the worker's ReleaseGuard;
        # None (the default) is correct when no release path exists. Node
        # authors never see any of this (hazard H2).
        self._pins = pins
        # Dev-mode cache-miss explanations (DESIGN 3.9): remember the key
        # COMPONENTS of each node's last computed key - schema signature +
        # per-input fingerprints - so a miss can name what changed ("missed
        # because input 'strength' fingerprint changed") instead of showing
        # two opaque hashes. Advisory observability, bounded LRU, never
        # part of cache identity (hazard H4).
        self._explain_misses = explain_misses
        self._key_memory: OrderedDict[
            str,
            tuple[
                str,
                ExecutionSelection | None,
                dict[str, str],
                tuple[str, ...] | None,
                bool,
                bool,
            ],
        ] = OrderedDict()
        # Execution dispatch (stage 6): plan_execution decides where an
        # enrolled node type executes BEFORE cache lookup, so the selection
        # (arm + cache tag) is part of the key and the invocation carries
        # the target.
        # owner_alive answers whether a resident envelope's owner token
        # (RESOURCE_OWNER_META_KEY) names a live worker lifetime - output
        # admission rejects cached entries whose owner died (the stub could
        # never resolve) and fails fresh results loudly (contract violation).
        # Both default to None: without them the engine behaves exactly as
        # before.
        self._plan_execution = plan_execution
        self._owner_alive = owner_alive
        self._base_runtime = ExecutionRuntime(
            worker=worker,
            plan_execution=plan_execution,
            run_finished=run_finished,
            owner_alive=owner_alive,
            extension_snapshot=extension_snapshot or ExtensionSnapshot(),
        )
        self._pin_execution = pin_execution
        # Run-scoped schema captures (hazard H10): each run pins the schema
        # mapping it entered with, so replace_schemas (hot reload) can swap
        # self._schemas without a running job ever observing the change -
        # "jobs execute compiled snapshots" stays true by construction, not
        # by hoping no lookup happens mid-swap.
        self._run_schemas: dict[str, Mapping[str, NodeSchema]] = {}
        self._run_media_sources: dict[str, tuple[MediaSourceAuthority, ...]] = {}
        self._run_attempts: dict[str, int] = {}
        self._run_preview_policy: dict[str, PreviewPolicy] = {}
        self._run_full_precision: dict[str, frozenset[str] | None] = {}
        self._run_image_storage_float16: dict[str, bool] = {}
        self._run_attention_config: dict[str, AttentionPolicyConfig] = {}
        self._run_single_job_multi_gpu: dict[str, SingleJobMultiGpuConfig] = {}
        self._run_artifacts: dict[str, list[SavedArtifact]] = {}
        self._run_prepared_types: dict[str, set[str]] = {}
        self._run_prepare_locks: dict[str, asyncio.Lock] = {}
        self._run_blocked_origins: dict[str, set[str]] = {}
        self._run_network_problems: dict[
            str, dict[tuple[str, str | None], dict[str, ErrorHint]]
        ] = {}
        self._run_expansion_origins: dict[str, dict[str, tuple[str, str]]] = {}
        self._run_top_targets: dict[str, frozenset[str]] = {}
        self._run_cache_use: dict[str, Callable[[str, CacheKey], None]] = {}
        self._compiling_run_ids: set[str] = set()

    def announce_schemas(self, schemas: Mapping[str, NodeSchema]) -> None:
        """Additively grow the node surface (progressive announcement;
        hot-reload re-announces through the same seam).

        Strictly additive: redefining an existing node type is refused -
        composition already guarantees type uniqueness, so a collision here
        is host miswiring, never something to resolve silently. The merged
        mapping replaces ``self._schemas`` in one reference swap, so runs
        in flight (which only ever look up types that existed when they
        were submitted - announcement never removes) see either the old or
        the new mapping, both consistent, never a half-mutated dict.
        """
        for node_type in schemas:
            if node_type in self._schemas:
                raise ValueError(
                    f"announce_schemas would redefine node type {node_type!r}; "
                    "the surface grows additively, never in place"
                )
        self._schemas = {**self._schemas, **schemas}

    def replace_schemas(self, remove: Sequence[str], add: Mapping[str, NodeSchema]) -> None:
        """Atomically swap one pack's slice of the node surface (hot
        reload, DESIGN 3.9). The removed types and the re-announced types
        land in ONE reference swap; runs in flight are untouched because
        every run pinned the mapping it entered with (see _run_schemas) -
        a reload can never make a running job's lookups drift mid-run.

        Validation mirrors announce_schemas: every removed type must
        exist, and an added type may redefine only a type being removed in
        the same swap (the reloaded pack's own). Removal without re-add is
        legal - a reloaded pack may drop node types; new runs naming a
        dropped type fail graph validation, exactly like any unknown type.
        """
        removed = set(remove)
        for node_type in removed:
            if node_type not in self._schemas:
                raise ValueError(f"replace_schemas would remove unknown node type {node_type!r}")
        for node_type in add:
            if node_type in self._schemas and node_type not in removed:
                raise ValueError(
                    f"replace_schemas would redefine node type {node_type!r}, which "
                    "is not being removed in this swap"
                )
        merged = {t: s for t, s in self._schemas.items() if t not in removed}
        merged.update(add)
        self._schemas = merged

    def _schemas_for(self, run_id: str) -> Mapping[str, NodeSchema]:
        """The schema mapping a run pinned at entry (hazard H10); the live
        mapping only for lookups outside any run."""
        return self._run_schemas.get(run_id, self._schemas)

    def pin_execution(self) -> ExecutionRuntime:
        """Capture the current immutable execution generation at admission."""
        runtime = self._pin_execution() if self._pin_execution is not None else self._base_runtime
        return (
            runtime
            if runtime.schemas is not None
            else replace(runtime, schemas=dict(self._schemas))
        )

    def _normalize_execution(self, runtime: ExecutionRuntime) -> ExecutionRuntime:
        return runtime if runtime.schemas else replace(runtime, schemas=dict(self._schemas))

    def _runtime(self) -> ExecutionRuntime:
        return _execution_runtime.get() or self.pin_execution()

    async def _prepare_node_types(self, run_id: str, node_types: Sequence[str]) -> None:
        async with self._run_prepare_locks[run_id]:
            prepared = self._run_prepared_types[run_id]
            missing = sorted(set(node_types) - prepared)
            if missing:
                await self._runtime().worker.prepare(missing)
                prepared.update(missing)

    async def _validate_admission(
        self,
        graph: Graph,
        effective: Mapping[str, NodeSchema],
        *,
        region_ports: Mapping[str, TypeExpr] | None = None,
        prefix: str = "",
    ) -> None:
        worker = self._runtime().worker
        validate_admission = getattr(worker, "validate_admission", None)
        for node_id, node in graph.nodes.items():
            label = prefix + node_id
            if isinstance(node, RegionNode):
                body_effective, _ = elaborate_graph(node.body, self._runtime().schemas or {})
                await self._validate_admission(
                    node.body,
                    body_effective,
                    region_ports=node.ports,
                    prefix=label + "/",
                )
                continue
            if reason := self._runtime().node_exclusions.get(node.node_type):
                raise ExecutionError(NodeError(label, node.node_type, reason))
            schema = effective[node_id]
            if not schema.admission_validation:
                continue
            if not callable(validate_admission):
                raise ExecutionError(
                    NodeError(
                        label,
                        node.node_type,
                        "admission-protocol-skew: worker does not support admission validation",
                    )
                )
            linked_types: dict[str, str] = {}
            literal_inputs: dict[str, object] = {}
            for spec in schema.inputs:
                name = spec.id
                if name not in node.inputs and spec.default is None:
                    continue
                value = node.inputs.get(name, spec.default)
                if isinstance(value, Link):
                    if value.node_id == PORTS_NODE_ID:
                        source_type = (region_ports or {}).get(value.output_id)
                        if source_type is None and value.output_id == REGION_INDEX_PORT_ID:
                            source_type = REGION_INDEX_PORT_TYPE
                    elif isinstance(source := graph.nodes[value.node_id], RegionNode):
                        source_type = region_interface(source, self._runtime().schemas or {}).get(
                            value.output_id
                        )
                    else:
                        output = effective[value.node_id].output(value.output_id)
                        source_type = output.type if output is not None else None
                    linked_types[name] = (
                        source_type.runtime_type_id() if source_type is not None else None
                    ) or "unknown"
                elif isinstance(value, AbsentInput):
                    # The run applies its absent policy; admission sees it as
                    # not connected.
                    continue
                else:
                    literal_inputs[name] = value.value if isinstance(value, TypedLiteral) else value
            result = await cast("AdmissionWorker", worker).validate_admission(
                AdmissionInvocation(
                    request_id=uuid.uuid4().hex,
                    node_id=label,
                    node_type=node.node_type,
                    literal_inputs=literal_inputs,
                    linked_input_types=linked_types,
                    effective_schema=schema,
                )
            )
            if result.explanation is not None:
                raise GraphValidationError(
                    [Diagnostic("error", "admission-validation", result.explanation, label)]
                )

    def _emit(self, event: EngineEvent) -> None:
        origins = self._run_expansion_origins.get(event.run_id, {})
        if event.node_id in origins:
            parent_id, display_id = origins[event.node_id]
            event = replace(
                event,
                detail={**event.detail, "parentId": parent_id, "displayNodeId": display_id},
            )
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                logger.exception("engine event listener failed for %s", event.kind)

    def _emit_media_diagnostics(
        self,
        run_id: str,
        node_id: str,
        schema: NodeSchema,
        inputs: Mapping[str, Value],
        outputs: Mapping[str, Value],
    ) -> None:
        recorded = next(
            (
                value.meta.get("valueDiagnostics")
                for value in outputs.values()
                if value.meta.get("valueDiagnostics") is not None
            ),
            None,
        )
        diagnostics = (
            [
                deepcopy(dict(cast("Mapping[str, object]", item)))
                for item in cast("list[object]", recorded)
                if isinstance(item, Mapping)
            ]
            if isinstance(recorded, list)
            else media_diagnostics(schema, inputs, outputs)
        )
        if diagnostics:
            self._emit(
                EngineEvent(
                    "value_diagnostics",
                    run_id,
                    node_id,
                    {
                        "diagnostics": [
                            {**deepcopy(item), "nodeId": node_id} for item in diagnostics
                        ]
                    },
                )
            )

    def _emit_curve_histograms(
        self,
        run_id: str,
        node_id: str,
        schema: NodeSchema,
        inputs: Mapping[str, Value],
        selection: ExecutionSelection | None,
    ) -> None:
        """Send each curve the histogram arriving at the input its widget names.

        The histogram stands beside its curve, so its flattened id is the
        curve's own prefix with the declared name. Sent for a node that ran
        and for one taken from the cache, so the editor shows the bars of the
        run it reads either way."""
        for spec in schema.inputs:
            shown = spec.widget
            widgets = (
                tuple(item.widget for item in shown.representations)
                if isinstance(shown, WidgetRepresentations)
                else (shown,)
            )
            names = {w.histogram for w in widgets if isinstance(w, CurveWidget) and w.histogram}
            if not names:
                continue
            (name,) = names
            prefix, _dot, _name = spec.id.rpartition(".")
            value = inputs.get(f"{prefix}.{name}" if prefix else name)
            if value is None or value.type_id != HISTOGRAM_TYPE:
                continue
            try:
                bins = value.resolve()
            except UnresolvablePayload:
                continue
            self._emit_node_event(
                run_id,
                node_id,
                InvocationEvent(
                    "dinkster.curve.histogram",
                    {"curve": spec.id, "histogram": list(cast("list[int]", bins))},
                ),
                selection,
            )

    def _emit_cached_warnings(
        self,
        run_id: str,
        node_id: str,
        entry: CachedResult,
        selection: ExecutionSelection | None,
    ) -> None:
        """Send again, as if the node had run, the warnings it gave when it made ``entry``."""
        for warning in entry.warnings:
            self._emit_node_event(
                run_id,
                node_id,
                InvocationEvent(LOG_EVENT, {**warning, "ts": time.time()}),
                selection,
            )

    def _emit_node_event(
        self,
        run_id: str,
        node_id: str,
        event: InvocationEvent,
        selection: ExecutionSelection | None = None,
    ) -> None:
        """A running node reported (progress, preview, pack event): surface
        it as a node_event with run/node provenance the worker cannot know.
        The blob rides in detail as bytes - listeners that serialize to JSON
        must lift it out (the server's binary frame path does)."""
        if event.name == "sandbox-network-denied":
            pack = event.data.get("pack")
            origin = event.data.get("origin")
            raw_candidates = event.data.get("nodeIds")
            candidates = (
                tuple(
                    node
                    for node in cast("Sequence[object]", raw_candidates)
                    if isinstance(node, str)
                )
                if isinstance(raw_candidates, (list, tuple))
                else (node_id,)
            )
            problems = self._run_network_problems.get(run_id)
            if (
                not isinstance(pack, str)
                or (origin is not None and not isinstance(origin, str))
                or problems is None
            ):
                return
            reported = problems.setdefault((pack, origin), {})
            if node_id in reported:
                return
            attribution = "This node"
            if len(candidates) > 1:
                attribution = f"One of these nodes ({', '.join(candidates)})"
            raw_packs = event.data.get("candidatePacks")
            packs = (
                tuple(name for name in cast("Sequence[object]", raw_packs) if isinstance(name, str))
                if isinstance(raw_packs, (list, tuple))
                else (pack,)
            )
            pack_detail = f"sandboxed pack {pack!r}"
            if len(packs) > 1:
                pack_detail = f"sandboxed packs {', '.join(repr(name) for name in packs)}"
            hint = ErrorHint(
                "sandbox-network-denied",
                f"{attribution} in {pack_detail} was refused access to {origin}."
                if origin is not None
                else (
                    f"{attribution} in {pack_detail} was refused internet access; "
                    "destination unknown."
                ),
            )
            reported[node_id] = hint
            self._emit(
                EngineEvent(
                    "value_diagnostics",
                    run_id,
                    node_id,
                    {
                        "diagnostics": [
                            {
                                "severity": "warning",
                                "code": hint.code,
                                "message": hint.message,
                                "nodeId": node_id,
                                "pack": pack,
                                "origin": origin,
                                "candidateNodeIds": candidates,
                                "candidatePacks": packs,
                            }
                        ]
                    },
                )
            )
            return
        detail: dict[str, object] = {"name": event.name, "data": dict(event.data)}
        if event.blob is not None:
            detail["blob"] = event.blob
        detail = self._execution_detail(node_id, selection, **detail)
        if "worker" not in detail:
            del detail["executionArm"]
        runtime = self._runtime()
        declared = next(
            (
                (extension, item)
                for extension in runtime.extension_snapshot.extensions
                for item in extension.events
                if item.name == event.name
            ),
            None,
        )
        if declared is not None:
            extension, contract = declared
            if detail.get("pack") != extension.id or event.blob is not None:
                return
            try:
                contract.payload.validate(event.data)
            except ValueError:
                return
            detail["schemaVersion"] = 1
            detail["extensionSnapshotDigest"] = runtime.extension_snapshot_digest
        self._emit(
            EngineEvent(
                "node_event",
                run_id,
                node_id,
                detail,
            )
        )

    def _execution_detail(
        self,
        node_id: str,
        selection: ExecutionSelection | None,
        **detail: object,
    ) -> dict[str, object]:
        detail["executionArm"] = selection.execution_arm if selection is not None else "native"
        worker = selection.worker if selection is not None else None
        placement_worker = self._runtime().placement_worker
        if worker is None and placement_worker is not None:
            worker = placement_worker(node_id)
        if worker is not None:
            detail["worker"] = worker
        if selection is not None and selection.provider is not None:
            detail["provider"] = selection.provider
        if selection is not None and selection.pack is not None:
            detail["pack"] = selection.pack
        if selection is not None and selection.attention_diagnostic is not None:
            detail["attentionDiagnostic"] = selection.attention_diagnostic
        return detail

    def _decrement_lane(self, lane: str) -> None:
        self._lane_in_use[lane] -= 1

    def _resource_slot(self, lane: str) -> asyncio.Semaphore:
        slot = self._resource_slots.get(lane)
        if slot is None:
            capacity = self._resource_capacities.get(lane)
            if capacity is None:
                # A bound lane ("gpu:cuda:1") inherits its kind's capacity.
                capacity = self._resource_capacities.get(lane.split(":", 1)[0], 1)
            slot = asyncio.Semaphore(capacity)
            self._resource_slots[lane] = slot
        return slot

    @staticmethod
    def _occupancy(
        schema: NodeSchema,
        inputs: Mapping[str, Value],
        selection: ExecutionSelection | None,
    ) -> tuple[str, ...]:
        """The admission lanes this invocation occupies.

        Three default admission classes, all declaration-driven (hazard H12):

        - **Hardware-occupying** (occupies declared): which concrete instance
          a node occupies is a fact of its *inputs*, never of the node type -
          a loaded model knows which device(s) it lives on and declares them
          in its envelope's resources meta ({"gpu": "cuda:1"}, or a list for
          a model spanning devices). Each occupied kind binds to every
          instance declared by any input - a spanning model or two models on
          different devices occupy every lane involved - falling back to the
          abstract kind when no input declares one.
        - **io_bound**: waits, doesn't compute (partner/API nodes); occupies
          nothing and overlaps freely under max_concurrency.
        - **Plain local nodes**: share the implicit "compute" lane when local.
          Dispatched nodes bind it to the selected execution arm so distinct
          workers overlap while each worker retains its own capacity.
        """
        if schema.io_bound:
            return ()
        if not schema.occupies:
            return (f"compute:{selection.target}",) if selection is not None else ("compute",)
        lanes: set[str] = set()
        for kind in schema.occupies:
            bound = False
            # Tree traversal: a resource-owning value inside a list binds
            # lanes exactly like a top-level one (DESIGN 3.13).
            for top in inputs.values():
                for value in iter_value_tree(top):
                    resources = value.meta.get(RESOURCES_META_KEY)
                    if not isinstance(resources, Mapping):
                        continue
                    # Residency meta is runtime data from type registrations:
                    # a device string or a sequence of them (multigpu).
                    instance = cast("Mapping[str, object]", resources).get(kind)
                    if instance is None:
                        continue
                    instances = (
                        [instance]
                        if isinstance(instance, str)
                        else list(cast("Iterable[str]", instance))
                    )
                    for one in instances:
                        lanes.add(f"{kind}:{one}")
                        bound = True
            if not bound:
                lanes.add(kind)
        return tuple(sorted(lanes))

    @contextlib.asynccontextmanager
    async def _admission(
        self,
        schema: NodeSchema,
        inputs: Mapping[str, Value],
        selection: ExecutionSelection | None,
    ):
        """Hold one permit per occupied admission lane plus the global
        invocation slot for the full invocation. Everyone acquires in the
        same total order - lanes sorted, global slot last - so multi-lane
        nodes can never deadlock, and a node blocked on a scarce permit is
        not sitting on a global slot that a runnable node needs. The exit
        stack releases in reverse and unwinds partial acquisition on
        cancellation. Only reached by the single-flight owner on a cache
        miss - waiters and cache hits never consume permits."""
        async with contextlib.AsyncExitStack() as stack:
            for lane in self._occupancy(schema, inputs, selection):
                await stack.enter_async_context(self._resource_slot(lane))
                self._lane_in_use[lane] = self._lane_in_use.get(lane, 0) + 1
                stack.callback(self._decrement_lane, lane)
            if self._invoke_slots is not None:
                await stack.enter_async_context(self._invoke_slots)
            yield

    def _remember_key_components(
        self,
        label: str,
        schema: NodeSchema,
        signature: str,
        inputs: Mapping[str, Value],
        selection: ExecutionSelection | None,
        connected_undemanded_inputs: tuple[str, ...] | None,
        preserve_image_precision: bool,
        image_storage_float16: bool,
    ) -> (
        tuple[
            str,
            ExecutionSelection | None,
            dict[str, str],
            tuple[str, ...] | None,
            bool,
            bool,
        ]
        | None
    ):
        """Dev-mode bookkeeping for cache-miss explanations: return this
        label's PREVIOUS key components and record the current ones (the
        next run compares against the latest computation, hit or miss).
        Non-idempotent schemas are not recorded - their keys are unique by
        construction, so components can never explain anything."""
        previous = self._key_memory.get(label)
        if previous is not None:
            self._key_memory.move_to_end(label)
        if schema.idempotent:
            fingerprints = {i: value.fingerprint for i, value in inputs.items()}
            self._key_memory[label] = (
                signature,
                selection,
                fingerprints,
                connected_undemanded_inputs,
                preserve_image_precision,
                image_storage_float16,
            )
            while len(self._key_memory) > _KEY_MEMORY_CAP:
                self._key_memory.popitem(last=False)
        return previous

    @staticmethod
    def _miss_detail(
        key: str,
        schema: NodeSchema,
        signature: str,
        inputs: Mapping[str, Value],
        selection: ExecutionSelection | None,
        connected_undemanded_inputs: tuple[str, ...] | None,
        previous: tuple[
            str,
            ExecutionSelection | None,
            dict[str, str],
            tuple[str, ...] | None,
            bool,
            bool,
        ]
        | None,
        preserve_image_precision: bool,
        image_storage_float16: bool,
    ) -> dict[str, object]:
        """Why did the store have nothing for this key? Named from the key's
        own composite parts (DESIGN 3.9): 'missed because input X
        fingerprint changed', not two opaque hashes."""
        detail: dict[str, object] = {"cache_key": key}
        if connected_undemanded_inputs is not None:
            detail["lazy_state"] = {
                "connected_undemanded_inputs": list(connected_undemanded_inputs)
            }
        if not schema.idempotent:
            detail["reason"] = "never-cacheable"
            return detail
        if previous is None:
            detail["reason"] = "first-seen"
            return detail
        (
            prev_signature,
            prev_selection,
            prev_fingerprints,
            prev_lazy_state,
            prev_precision,
            prev_storage,
        ) = previous
        changed = sorted(
            input_id
            for input_id, value in inputs.items()
            if input_id in prev_fingerprints and prev_fingerprints[input_id] != value.fingerprint
        )
        added = sorted(set(inputs) - set(prev_fingerprints))
        removed = sorted(set(prev_fingerprints) - set(inputs))
        if changed:
            detail["changed_inputs"] = changed
        if added:
            detail["added_inputs"] = added
        if removed:
            detail["removed_inputs"] = removed
        if prev_signature != signature:
            detail["reason"] = "schema-changed"
        elif prev_precision != preserve_image_precision:
            detail["reason"] = "image-precision-changed"
        elif prev_storage != image_storage_float16:
            detail["reason"] = "image-storage-changed"
        elif prev_selection != selection:
            # A deliberate execution-identity rotation (dispatch selected a
            # different arm, or an implementation's identity changed) - name
            # it instead of misreporting "evicted".
            detail["reason"] = "executor-changed"
        elif prev_lazy_state != connected_undemanded_inputs:
            detail["reason"] = "lazy-state-changed"
            detail["previous_lazy_state"] = (
                None
                if prev_lazy_state is None
                else {"connected_undemanded_inputs": list(prev_lazy_state)}
            )
        elif changed or added or removed:
            detail["reason"] = "inputs-changed"
        else:
            # Identical components produce an identical key, and that key
            # was computed (and its result stored) before: the entry is
            # gone from the store, not the computation changed.
            detail["reason"] = "evicted"
        return detail

    def _cache_key(
        self,
        schema: NodeSchema,
        signature: str,
        inputs: Mapping[str, Value],
        selection: ExecutionSelection | None = None,
        connected_undemanded_inputs: tuple[str, ...] | None = None,
        cache_scope: str | None = None,
        input_types: Mapping[str, TypeExpr] | None = None,
        preserve_image_precision: bool = False,
        image_storage_float16: bool = False,
    ) -> str:
        runtime = self._runtime()
        # Unpublished direct results must not satisfy a server's publication contract.
        parts: list[bytes] = [signature.encode("utf-8")]
        if any(spec.secret for spec in schema.inputs):
            # Coalescing uses the same key as caching, so neither can cross
            # accounts. Without a host binding, never reuse a secret result.
            parts.extend(
                (
                    b"secret-account",
                    runtime.secret_account_id.encode("utf-8")
                    if runtime.secret_account_id is not None
                    else uuid.uuid4().bytes,
                    b"deployment-allowed" if runtime.secret_deployment_allowed else b"account-only",
                )
            )
        if schema.input_types:
            declarations = input_types or {}
            parts.append(
                schema_signature(
                    replace(
                        schema,
                        inputs=tuple(
                            replace(spec, type=declarations.get(spec.id, spec.type))
                            for spec in schema.inputs
                        ),
                    )
                ).encode("utf-8")
            )
            parts.append(
                default_encode(
                    {
                        spec.id: record_field_bindings(spec.type, declarations[spec.id])
                        for spec in schema.inputs
                        if spec.id in declarations
                    }
                )
            )
        if preserve_image_precision:
            parts.append(b"preserve-image-precision-v1")
        if image_storage_float16:
            parts.append(b"image-storage-float16-v1")
        if runtime.require_image_document_publication:
            parts.append(b"required-image-documents")
        if runtime.publish_image_documents is not None:
            parts.append(b"published-image-documents")
        if cache_scope is not None:
            parts.extend((b"region-occurrence", cache_scope.encode("utf-8")))
        behavior_hash = self._runtime().extension_behavior_hash
        if behavior_hash is not None:
            parts.append(b"extensions")
            parts.append(behavior_hash.encode("ascii"))
        folders = self._runtime().asset_folders
        if folders is not None:
            parts.extend((b"asset-folders", json.dumps(folders.to_wire(), sort_keys=True).encode()))
        if selection is not None:
            # The selected implementation is part of the computation's
            # identity (stage 6 dispatch): the same inputs through compat
            # and native are different computations, and an implementation
            # rotating its execution identity rotates its keys. BOTH the arm
            # name and its cache tag are separately framed components - two
            # arms sharing a tag must still never share an entry, and the
            # binding is structural, not a docstring convention. Framed with
            # a marker so an unenrolled node's key never collides with an
            # enrolled one's.
            parts.append(b"executor")
            parts.append(selection.target.encode("utf-8"))
            parts.append(selection.cache_tag.encode("utf-8"))
            if selection.attention_route_token is not None:
                parts.append(b"attention-route-token")
                parts.append(canonical_attention_route_token_bytes(selection.attention_route_token))
        if connected_undemanded_inputs is not None:
            # A lazy consumer's identity is finalized only after its bounded
            # hook reaches a fixed demand set. Values that are visible then
            # are framed below like ordinary inputs. Connected lazy sockets
            # that remain undemanded have no Value, so frame their ordered
            # schema ids explicitly: this distinguishes their worker-visible
            # None from omission/default/unconnected shapes without hashing a
            # producer value the hook deliberately never demanded.
            parts.append(b"connected-undemanded-lazy-inputs")
            parts.append(len(connected_undemanded_inputs).to_bytes(8, "big"))
            parts.extend(input_id.encode("utf-8") for input_id in connected_undemanded_inputs)
        for input_id in sorted(inputs):
            value = inputs[input_id]
            parts.append(input_id.encode("utf-8"))
            # The stamp is part of the input's identity, not just the bytes:
            # the same AssetRef under asset<A> vs asset<B> shares a content
            # fingerprint but solves type variables (and therefore output
            # stamps) differently, so it must never share a cache entry.
            parts.append(value.type_id.encode("utf-8"))
            parts.append(value.fingerprint.encode("utf-8"))
            spec = schema.input(input_id)
            if spec is not None and contains_records(spec.type) and not is_absent(value):
                parts.extend(
                    (
                        b"record-field-binding",
                        project_record_value(spec.type, value).fingerprint.encode("utf-8"),
                    )
                )
            if schema.input_values:
                # Envelope observers can distinguish metadata even when payload
                # fingerprints match, including facts on nested list children.
                parts.append(b"input-envelope-metadata")
                parts.extend(
                    default_encode(dict(child.meta.entries)) for child in iter_value_tree(value)
                )
        if not schema.idempotent:
            # Never cacheable: a unique component makes every key distinct.
            parts.append(uuid.uuid4().bytes)
        return stable_hash(parts)

    def _admit_input_value(self, node_id: str, node_type: str, spec: Input, value: Value) -> Value:
        """Apply an input's registered type bridge or asset coercion identity.

        Equivalent atoms are restamped before both cache identity and worker
        transport, so the destination receives only the spelling declared by
        its interface. Asset coercions restamp the fingerprint with their
        provider identity: coerced cache identity = source digest(s) + decoder
        identity + merger identity; decoded tensors are never fingerprinted.

        Asset payloads stay encoded: the WORKER's shim applies the same plan
        with its own providers at kwargs time. A plan whose providers this
        registry lacks fails before invocation, mirroring the worker's own
        refusal."""
        if (problem := record_value_problem(spec.type, value)) is not None:
            raise ExecutionError(NodeError(node_id, node_type, f"input '{spec.id}': {problem}"))
        if is_absent(value) or spec.type.accepts_concrete(value.type_id):
            return value
        if (
            isinstance(spec.accepts_list, str)
            and TypeExpr.runtime_cardinality(value.type_id) == "list"
        ):
            expected = TypeExpr.list_of(TypeExpr.concrete(spec.accepts_list))
            if not expected.accepts_concrete(value.type_id):
                raise ExecutionError(
                    NodeError(node_id, node_type, f"input '{spec.id}' rejects {value.type_id}")
                )
            return value
        equivalent = plan_type_equivalence(value.type_id, spec.type, self._registry)
        if equivalent is not None:
            return self._registry.bridge_equivalent(value, equivalent)
        plan = plan_asset_coercion(value.type_id, spec.type)
        if plan is None:
            if combo_type_mismatch_is_error(value.type_id, spec.type):
                raise ExecutionError(
                    NodeError(
                        node_id,
                        node_type,
                        f"input '{spec.id}' rejects runtime type "
                        f"{value.type_id}: COMBO mismatches require an "
                        "explicit converter",
                    )
                )
            return value
        decoder = self._registry.asset_decoder_for(plan.target_type_id)
        merger = (
            self._registry.batch_merge_for(plan.merge_type_id)
            if plan.merge_type_id is not None
            else None
        )
        if decoder is None or (plan.merge_type_id is not None and merger is None):
            raise ExecutionError(
                NodeError(
                    node_id,
                    node_type,
                    f"input '{spec.id}' carries {value.type_id} and needs "
                    + " and ".join(plan.missing_providers(self._registry))
                    + ", which is not registered",
                )
            )
        parts = [
            b"asset-coerce",
            plan.kind.encode("utf-8"),
            decoder.provider_id.encode("utf-8"),
        ]
        if merger is not None:
            parts.append(merger.provider_id.encode("utf-8"))
        parts.append(value.fingerprint.encode("utf-8"))
        return replace(value, fingerprint=stable_hash(parts))

    def _resolve_inputs(
        self,
        graph: Graph,
        node_id: str,
        schema: NodeSchema,
        produced: Mapping[str, Mapping[str, Value]],
    ) -> dict[str, Value]:
        node = graph.nodes[node_id]
        assert isinstance(node, GraphNode), f"region {node_id!r} in _resolve_inputs"
        resolved: dict[str, Value] = {}
        for spec in schema.inputs:
            if spec.id in node.inputs:
                raw = node.inputs[spec.id]
            elif spec.default is not None or not spec.required:
                if spec.default is None:
                    continue
                raw = spec.default
            else:  # pragma: no cover - validation rejects this earlier
                raise KeyError(f"{node_id}: missing input {spec.id}")
            if isinstance(raw, Link):
                resolved[spec.id] = self._admit_input_value(
                    node_id,
                    node.node_type,
                    spec,
                    produced[raw.node_id][raw.output_id],
                )
            elif isinstance(raw, TypedLiteral):
                # A typed literal carries its own runtime type id (validated:
                # syntax, registration, shape), so it wraps with the stamp
                # instead of the destination type - the wildcard/union input
                # case where the destination has no runtime type to offer.
                resolved[spec.id] = self._admit_input_value(
                    node_id,
                    node.node_type,
                    spec,
                    self._registry.wrap(raw.type_id, raw.value),
                )
            elif isinstance(raw, AbsentInput):
                # The input's own absent policy applies to it before the node
                # runs, as to an absent value arriving on a wire.
                resolved[spec.id] = make_absent_value(
                    origin=f"{node_id}/{spec.id}",
                    reason=raw.reason,
                    stands_for=spec.type.runtime_type_id(),
                )
                continue
            else:
                # Literals are wrapped by the engine using the declared
                # runtime-resolvable input type - concrete or list-of-concrete
                # (validated); node authors and frontends send plain values.
                literal_type = spec.file_literal_type()
                runtime = literal_type.runtime_type_id()
                if runtime is None:  # pragma: no cover - validation rejects this
                    raise ValueError(
                        f"{node_id}: literal on non-runtime-resolvable input {spec.id}"
                    )
                resolved[spec.id] = wrap_declared_value(literal_type, raw, self._registry)
            resolved[spec.id] = self._fit_color(spec, resolved[spec.id])
        return resolved

    def _fit_color(self, spec: Input, value: Value) -> Value:
        """Give a color field the form it declares, before the value joins the cache key.

        A field with opacity receives ``#rrggbbaa`` and one without ``#rrggbb``,
        whether the value was stored, a default or wired in; text that is not
        a color passes unchanged. The workflow's stored text is never touched."""
        if not isinstance(spec.widget, ColorWidget) or is_absent(value):
            return value
        text = value.resolve()
        if not isinstance(text, str):
            return value
        fitted = fit_color(text, alpha=spec.widget.alpha)
        return value if fitted == text else self._registry.wrap(value.type_id, fitted)

    def _apply_absent_policies(
        self,
        node_id: str,
        node_type: str,
        schema: NodeSchema,
        inputs: dict[str, Value],
    ) -> tuple[str, str, str] | None:
        """Apply each input's absent policy (DESIGN 3.15) before invocation.

        Mutates ``inputs``: omit-policy absents become exactly the unconnected
        shape - the wrapped schema default when one exists, otherwise no
        kwarg - so the cache key matches a document where the input was never
        linked. Accept-policy absents stay (the worker resolves them to plain
        None). Returns (input_id, origin, reason) when a skip-policy absent
        means the node must not execute. Raises ExecutionError for fail-policy
        absents - fail always beats skip, loud beats silent. Node code never
        sees an absent envelope it did not opt into."""
        skip: tuple[str, str, str] | None = None
        for spec in schema.inputs:
            value = inputs.get(spec.id)
            if value is None or not is_absent(value):
                continue
            origin = str(value.meta.get(ABSENT_ORIGIN_META_KEY, ""))
            reason = str(value.meta.get(ABSENT_REASON_META_KEY, ""))
            policy = spec.absent_policy()
            if policy == "fail":
                detail = f" ({reason})" if reason else ""
                raise ExecutionError(
                    NodeError(
                        node_id,
                        node_type,
                        f"input '{spec.id}' is absent - no value was produced "
                        f"by {origin or 'its producer'}{detail} - and this "
                        "input declares on_absent='fail'",
                    )
                )
            if policy == "omit":
                if spec.default is not None:
                    runtime = spec.type.runtime_type_id()
                    if runtime is None:  # pragma: no cover - validation rejects
                        raise ValueError(
                            f"{node_id}: default on non-runtime-resolvable input {spec.id}"
                        )
                    inputs[spec.id] = self._fit_color(
                        spec, wrap_declared_value(spec.type, spec.default, self._registry)
                    )
                else:
                    del inputs[spec.id]
            elif policy == "skip" and skip is None:
                skip = (spec.id, origin, reason)
        return skip

    async def _prepare_host_types(
        self, expressions: Iterable[TypeExpr], values: Iterable[object]
    ) -> None:
        prepare = self._runtime().prepare_host_types
        if prepare is None:
            return
        atoms: set[str] = set()
        pending = list(expressions)
        while pending:
            expression = pending.pop()
            atoms.update(expression.types)
            if expression.kind == "asset":
                atoms.add(ASSET_BASE_TYPE)
            if expression.element is not None:
                pending.append(expression.element)
            pending.extend(expression.elements)
            pending.extend(field.type for field in expression.fields)
        for value in values:
            candidates = iter_value_tree(value) if isinstance(value, Value) else (value,)
            for candidate in candidates:
                if isinstance(candidate, (TypedLiteral, Value)):
                    atoms.update(runtime_type_atoms(candidate.type_id) or ())
                    if "asset<" in candidate.type_id:
                        atoms.add(ASSET_BASE_TYPE)
        await prepare(atoms)

    async def _resolve_inputs_lazy(
        self,
        graph: Graph,
        node_id: str,
        schema: NodeSchema,
        produced: Mapping[str, Mapping[str, Value]],
        demanded: set[str],
    ) -> dict[str, Value]:
        node = cast("GraphNode", graph.nodes[node_id])
        hidden = {
            spec.id
            for spec in schema.inputs
            if spec.lazy and isinstance(node.inputs.get(spec.id), Link) and spec.id not in demanded
        }
        visible = replace(
            schema,
            inputs=tuple(spec for spec in schema.inputs if spec.id not in hidden),
            selector=None,
        )
        values = (node.inputs.get(spec.id, spec.default) for spec in visible.inputs)
        await self._prepare_host_types(
            (spec.type for spec in (*visible.inputs, *visible.outputs)),
            (
                produced[value.node_id][value.output_id] if isinstance(value, Link) else value
                for value in values
            ),
        )
        return self._resolve_inputs(graph, node_id, visible, produced)

    @staticmethod
    def _validate_lazy_requests(
        label: str, node: GraphNode, schema: NodeSchema, raw: Sequence[object]
    ) -> list[str]:
        by_id = {spec.id: spec for spec in schema.inputs}
        for item in raw:
            if not isinstance(item, str):
                code, cause = "lazy-request-invalid", f"non-string value {item!r}"
            elif item not in by_id:
                code, cause = "lazy-request-unknown-input", f"unknown input {item!r}"
            elif not by_id[item].lazy:
                code, cause = "lazy-request-non-lazy", f"non-lazy input {item!r}"
            elif item not in node.inputs:
                code, cause = "lazy-request-unconnected", f"unconnected input {item!r}"
            elif not isinstance(node.inputs[item], Link):
                code, cause = "lazy-request-literal", f"literal input {item!r}"
            else:
                continue
            raise ExecutionError(
                NodeError(
                    label,
                    node.node_type,
                    f"{code}: lazy input hook requested {cause}",
                )
            )
        names = set(cast("Sequence[str]", raw))
        return [spec.id for spec in schema.inputs if spec.id in names]

    @staticmethod
    def _cache_entry_valid(
        schema: NodeSchema,
        hit: Mapping[str, Value],
        output_types: Mapping[str, TypeExpr] | None = None,
        needed_outputs: tuple[str, ...] | None = None,
    ) -> bool:
        """A hit must cover this invocation's demand with declared, correctly typed outputs."""
        expansion = hit.expansion if isinstance(hit, CachedResult) else None
        names = {name for name, _ in expansion.bindings} if expansion is not None else set(hit)
        if expansion is not None and not schema.may_expand_graph:
            return False
        declared = {out.id for out in schema.outputs}
        needed = declared if needed_outputs is None else set(needed_outputs)
        if not needed <= names or not names <= declared:
            return False
        for out in schema.outputs:
            if out.id not in hit:
                continue
            declaration = (output_types or {}).get(out.id, out.type)
            if record_value_problem(declaration, hit[out.id]) is not None:
                return False
            if contains_records(declaration):
                continue
            expected = declaration.runtime_type_id()
            if expected is not None and hit[out.id].type_id != expected:
                # Blocking can make even a required output absent. The worker
                # validates the node-side marker before caching the envelope.
                if is_absent(hit[out.id]):
                    continue
                return False
        return True

    def _cache_hit_valid(
        self,
        schema: NodeSchema,
        hit: Mapping[str, Value],
        output_types: Mapping[str, TypeExpr] | None = None,
        needed_outputs: tuple[str, ...] | None = None,
    ) -> bool:
        if not self._cache_entry_valid(schema, hit, output_types, needed_outputs):
            return False
        validator = self._runtime().cache_hit_valid
        return validator is None or validator(hit)

    def _cached_output_origins(
        self,
        label: str,
        schema: NodeSchema,
        outputs: Mapping[str, Value],
        pack: str | None,
        output_types: Mapping[str, TypeExpr] | None = None,
    ) -> CachedResult:
        # Content-identical producers share cache entries, not diagnostic
        # identities. Selectors forward an input's provenance unchanged.
        if schema.selector is not None:
            return CachedResult(outputs)
        rebound = dict(outputs)
        for output in schema.outputs:
            declaration = (output_types or {}).get(output.id, output.type)
            if output.id in rebound and contains_records(declaration):
                rebound[output.id] = refresh_record_names(declaration, rebound[output.id])
        for output_id in outputs:
            value = rebound[output_id]
            if is_absent(value) and not value.meta.get("absent.forwarded", False):
                current = make_absent_value(
                    origin=f"{label}/{output_id}",
                    reason=str(value.meta.get(ABSENT_REASON_META_KEY, "")),
                    stands_for=str(value.meta.get(ABSENT_STANDS_FOR_META_KEY, "")),
                )
                rebound[output_id] = replace(
                    current, meta=ValueMeta({**value.meta.entries, **current.meta.entries})
                )
            elif pack is not None and not is_absent(value):
                rebound[output_id] = replace(
                    value, meta=ValueMeta({**value.meta.entries, "producer.pack": pack})
                )
        return CachedResult(
            rebound,
            outputs.expansion if isinstance(outputs, CachedResult) else None,
            tuple(
                replace(
                    item,
                    node_id=label,
                    preview=(
                        replace(item.preview, node_id=label)
                        if item.preview is not None and self._runtime().saved_file_previews_enabled
                        else None
                    ),
                )
                for item in outputs.artifacts
            )
            if isinstance(outputs, CachedResult)
            else (),
            outputs.warnings if isinstance(outputs, CachedResult) else (),
        )

    def _pin_outputs(self, outputs: Mapping[str, Value], pinned: list[str]) -> bool:
        """Pin every resource reference in one node's outputs for the run's
        lifetime (recorded in ``pinned``; run() unpins at the end). False
        means a referenced resource is condemned - released, or mid-release
        - so the outputs must not be used: the caller treats them as a miss
        and recomputes through the ordinary path. Pins taken before the
        refusal was noticed stay in ``pinned`` and unwind at run end like
        any other."""
        if self._pins is None:
            return True
        live = True
        for value in outputs.values():
            # Tree traversal: a resource stub inside a list output is pinned
            # exactly like a top-level one (DESIGN 3.13).
            for rid in value_resource_ids(value):
                if self._pins.pin(rid):
                    pinned.append(rid)
                else:
                    live = False
        return live

    async def _plan(
        self,
        run_id: str,
        label: str,
        node_type: str,
        schema: NodeSchema,
        inputs: Mapping[str, Value],
    ) -> ExecutionSelection | None:
        """Run the plan_execution hook (stage 6 dispatch) for one attempt.
        None (no hook, or unenrolled type) leaves the attempt exactly as
        without dispatch. Hook failures fail the node loudly - a node whose
        execution cannot be decided must not fall through to a guess."""
        planner = self._runtime().plan_execution
        if planner is None:
            return None
        try:
            return await planner(
                label,
                node_type,
                schema,
                inputs,
                run_id,
                self._run_attention_config.get(run_id),
                self._run_single_job_multi_gpu.get(run_id),
            )
        except ExecutionError:
            raise
        except Exception as exc:
            raise ExecutionError(
                NodeError(label, node_type, f"execution planning failed: {exc}")
            ) from exc

    def _dead_owner(self, outputs: Mapping[str, Value]) -> tuple[str, str] | None:
        """The first (resource id, owner token) in ``outputs`` whose owner
        lifetime ended, or None when every stamped owner is live (or no
        owner_alive predicate is configured). Unstamped references are not
        judged here - their liveness is the pin/release layers' concern.
        Companion to _pin_outputs at the same admission seam: a reference
        to a dead worker lifetime can never resolve, so cached entries
        carrying one are misses and fresh results carrying one are
        contract violations.

        A soft-resident handle counts while its bytes still live only in
        the worker that made it; once materialized it no longer depends on
        that worker."""
        owner_alive = self._runtime().owner_alive
        if owner_alive is None:
            return None
        for value in outputs.values():
            for rid, owner in value_resource_refs(value):
                if owner is not None and not owner_alive(owner):
                    return (rid, owner)
            for node in iter_value_tree(value):
                payload = node.payload
                if not isinstance(payload, EncodedPayload):
                    continue
                if not payload.is_deferred_unmaterialized:
                    continue
                handle = payload.handle_ref
                if handle is not None and not owner_alive(handle[0]):
                    return (handle[1], handle[0])
        return None

    async def _run_node(
        self,
        run_id: str,
        graph: Graph,
        node_id: str,
        effective: Mapping[str, NodeSchema],
        signatures: Mapping[str, str],
        produced: dict[str, Mapping[str, Value]],
        executed: list[str],
        cached: list[str],
        skipped: list[str],
        pinned: list[str],
        export_snapshot: ExportSnapshot | None,
        prefix: str = "",
        ensure_node: Callable[[str, Sequence[str]], Awaitable[None]] | None = None,
        cache_enabled: bool = True,
        cache_scope: str | None = None,
        resolve_expansion: Callable[[str, CachedResult], Awaitable[Mapping[str, Value]]]
        | None = None,
        control_context: Callable[[str, Mapping[str, Value]], RunExecutionContext] | None = None,
        output_declarations: Mapping[str, Mapping[str, TypeExpr]] | None = None,
        region_ports: Mapping[str, TypeExpr] | None = None,
        round_numbers: tuple[int, ...] = (),
        needed_outputs: tuple[str, ...] | None = None,
        transient_cache: bool = False,
    ) -> None:
        """Produce one node's outputs: coalesce, hit cache, or invoke.

        Single-flight discipline: whoever registers the inflight future for a
        key is the owner and computes; everyone else awaits that future. The
        future resolves with the outputs, fails with the owner's error (so
        coalesced runs fail identically), or is cancelled when the owner's
        run is torn down - in which case a waiter takes over ownership and
        recomputes. Ownership is registered before the first await, so two
        tasks can never both own a key.

        ``prefix`` namespaces the node id in events, bookkeeping lists, and
        errors when this node runs inside a region iteration
        (``region[3]/node``). Every body node carries its stable iteration
        occurrence as cache scope, matching loop ancestry while still reusing
        that same occurrence across runs.
        """
        node = graph.nodes[node_id]
        assert isinstance(node, GraphNode), f"region {node_id!r} dispatched to _run_node"
        label = prefix + node_id
        schema = effective[node_id]
        output_types = {
            name: declaration
            for name, declaration in (output_declarations or {}).get(node_id, {}).items()
            if contains_records(declaration)
        }
        input_types: dict[str, TypeExpr] = {}
        for name, linked in node.inputs.items():
            if not isinstance(linked, Link):
                continue
            declaration = (
                (region_ports or {}).get(linked.output_id)
                if linked.node_id == PORTS_NODE_ID
                else (output_declarations or {}).get(linked.node_id, {}).get(linked.output_id)
            )
            if declaration is not None and contains_records(declaration):
                input_types[name] = declaration
        lazy_inputs = tuple(spec for spec in schema.inputs if spec.lazy)
        lazy_links: dict[str, Link] = {
            spec.id: cast("Link", node.inputs[spec.id])
            for spec in lazy_inputs
            if isinstance(node.inputs.get(spec.id), Link)
        }

        def refuse_lazy(message: str) -> None:
            error = NodeError(label, node.node_type, message)
            self._emit(EngineEvent("node_failed", run_id, label, {"message": error.message}))
            raise ExecutionError(error)

        demanded: set[str] = set()
        inputs: dict[str, Value]
        skip: tuple[str, str, str] | None
        if lazy_inputs:
            base_schema = self._schemas_for(run_id)[node.node_type]
            static_inputs = {spec.id for spec in base_schema.inputs}
            for spec in lazy_inputs:
                if spec.id in static_inputs:
                    continue
                # A group of values is the body's form of a one-input family.
                group = input_group_view(base_schema.body, spec.id.split(".", 1)[0])
                if group is None or group.records or group.rows is None:
                    refuse_lazy("lazy-dynamic-unsupported")
            round_number = 0
            while True:
                round_number += 1
                inputs = await self._resolve_inputs_lazy(graph, node_id, schema, produced, demanded)
                skip = self._apply_absent_policies(label, node.node_type, schema, inputs)
                if skip is not None:
                    break
                if schema.selector is not None:
                    try:
                        branch = _selected_branch(schema, inputs, node)
                    except ValueError as error:
                        result = LazyStatusResult(
                            error=NodeError(label, node.node_type, str(error))
                        )
                    else:
                        result = LazyStatusResult(
                            requested_inputs=(branch,)
                            if branch in lazy_links and branch not in inputs
                            else ()
                        )
                else:
                    runtime_worker = self._runtime().worker
                    lazy_status = getattr(runtime_worker, "check_lazy_status", None)
                    if not callable(lazy_status):
                        result = LazyStatusResult(
                            error=NodeError(
                                label,
                                node.node_type,
                                "lazy-protocol-skew: worker does not support lazy status",
                            )
                        )
                    else:
                        result = await cast("LazyStatusWorker", runtime_worker).check_lazy_status(
                            LazyStatusInvocation(
                                request_id=uuid.uuid4().hex,
                                node_id=label,
                                node_type=node.node_type,
                                available_inputs=inputs,
                                connected_undemanded_inputs=tuple(
                                    name for name in lazy_links if name not in demanded
                                ),
                                effective_schema=schema,
                                resolve_secret=self._runtime().resolve_secret,
                                asset_folders=self._runtime().asset_folders,
                                extension_snapshot_digest=(
                                    self._runtime().extension_snapshot_digest
                                    if self._runtime().extension_behavior_hash is not None
                                    else None
                                ),
                            )
                        )
                if result.error is not None:
                    error = NodeError(
                        label,
                        node.node_type,
                        result.error.message,
                        traceback=result.error.traceback,
                        hints=result.error.hints,
                    )
                    self._emit(
                        EngineEvent(
                            "node_failed",
                            run_id,
                            label,
                            {"message": error.message},
                        )
                    )
                    raise ExecutionError(error)
                assert result.requested_inputs is not None
                try:
                    requested = self._validate_lazy_requests(
                        label, node, schema, result.requested_inputs
                    )
                except ExecutionError as exc:
                    self._emit(
                        EngineEvent(
                            "node_failed",
                            run_id,
                            label,
                            {"message": exc.error.message},
                        )
                    )
                    raise
                new = [name for name in requested if name not in demanded]
                demanded.update(new)
                producers = sorted({lazy_links[name].node_id for name in new})
                self._emit_node_event(
                    run_id,
                    label,
                    InvocationEvent(
                        "lazy_demand",
                        {
                            "round": round_number,
                            "status": "waiting" if new else "ready",
                            "requestedInputs": requested,
                            "newInputs": new,
                            "demandedInputs": [
                                spec.id for spec in schema.inputs if spec.id in demanded
                            ],
                            "producerNodes": producers,
                        },
                    ),
                )
                if not new:
                    break
                assert ensure_node is not None
                await asyncio.gather(
                    *(
                        ensure_node(
                            producer,
                            tuple(
                                lazy_links[name].output_id
                                for name in new
                                if lazy_links[name].node_id == producer
                            ),
                        )
                        for producer in producers
                    )
                )
        else:
            inputs = await self._resolve_inputs_lazy(graph, node_id, schema, produced, demanded)
            skip = self._apply_absent_policies(label, node.node_type, schema, inputs)
        if skip is not None:
            # Skips are pure graph logic: no invocation, no cache entry (they
            # cost nothing to rederive), no pins (absents carry no resources).
            # Outputs become absent with the ROOT origin propagated unchanged,
            # so diagnostics always name the producer that decided no value
            # exists - never this node, which is a bystander (DESIGN 3.15).
            input_id, origin, reason = skip
            reported = self._run_blocked_origins[run_id]
            if reason and origin not in reported:
                reported.add(origin)
                self._emit(
                    EngineEvent(
                        "node_blocked", run_id, label, {"origin": origin, "message": reason}
                    )
                )
            produced[node_id] = {
                out.id: make_absent_value(
                    origin=origin,
                    reason=reason,
                    stands_for=out.type.runtime_type_id(),
                )
                for out in schema.outputs
            }
            skipped.append(label)
            self._emit(
                EngineEvent(
                    "node_skipped",
                    run_id,
                    label,
                    {"input": input_id, "origin": origin, "reason": reason},
                )
            )
            return
        if round_numbers:
            for spec in schema.inputs:
                if (
                    not spec.seed
                    or spec.id in node.fixed_seed_inputs
                    or spec.id not in node.inputs
                    or isinstance(node.inputs[spec.id], Link | AbsentInput)
                    or spec.id not in inputs
                ):
                    continue
                widget = spec.widget
                assert isinstance(widget, NumberWidget)
                value = round_seed(
                    cast(int, inputs[spec.id].resolve()),
                    round_numbers,
                    cast(int, widget.min),
                    cast(int, widget.max),
                    cast(int, widget.step) if widget.step is not None else 1,
                    cast("int | None", widget.offset),
                )
                inputs[spec.id] = self._registry.wrap(CORE_INT, value)
                self._emit_node_event(
                    run_id,
                    label,
                    InvocationEvent(
                        "round_seed",
                        {
                            "inputId": spec.id,
                            "value": {"$int": str(value)} if abs(value) > 2**53 - 1 else value,
                            "roundNumbers": list(round_numbers),
                        },
                    ),
                )
        if validate_inputs := self._runtime().validate_inputs:
            try:
                await validate_inputs(label, schema, inputs)
            except Exception as exc:
                self._emit(EngineEvent("node_failed", run_id, label, {"message": str(exc)}))
                raise ExecutionError(
                    NodeError(label, node.node_type, str(exc)), validation_error=exc
                ) from exc
        # Selectors are engine-owned graph control and never enter a worker
        # residency domain. Other nodes select an implementation before the
        # cache lookup so that identity participates in the key.
        selection = (
            None
            if schema.selector is not None
            else await self._plan(run_id, label, node.node_type, schema, inputs)
        )
        lazy_consumer = bool(lazy_inputs)
        connected_undemanded_inputs = (
            tuple(
                spec.id
                for spec in schema.inputs
                if spec.id in lazy_links and spec.id not in demanded
            )
            if lazy_consumer
            else None
        )
        full_precision = self._run_full_precision.get(run_id, frozenset())
        image_storage_float16 = self._run_image_storage_float16.get(run_id, False)
        preserve_image_precision = (
            full_precision is None or top_level_node_id(label) in full_precision
        ) and any(
            (type_id := output.type.runtime_type_id()) is None
            or contains_records(output.type)
            or "*" in type_id
            or (atoms := runtime_type_atoms(type_id)) is None
            or any(atom in ("IMAGE", "MASK") for atom in atoms)
            for output in schema.outputs
        )
        key = self._cache_key(
            schema,
            signatures[node_id],
            inputs,
            selection,
            connected_undemanded_inputs,
            cache_scope,
            input_types,
            preserve_image_precision,
            image_storage_float16,
        )
        previous_components = (
            self._remember_key_components(
                label,
                schema,
                signatures[node_id],
                inputs,
                selection,
                connected_undemanded_inputs,
                preserve_image_precision,
                image_storage_float16,
            )
            if self._explain_misses
            else None
        )
        use_cache = (
            cache_enabled
            and not schema.execution_context
            and (not lazy_consumer or schema.idempotent)
        )
        if use_cache and (note_use := self._run_cache_use.get(run_id)) is not None:
            note_use(label, key)

        while use_cache and (inflight := self._inflight.get(key)) is not None:
            try:
                # shield: cancelling THIS run must not cancel the owner's
                # computation, which other runs may be waiting on.
                outputs = await asyncio.shield(inflight)
            except asyncio.CancelledError:
                # Both "owner died" and "this run is being cancelled" surface
                # here as CancelledError, and both can be true at once. Our
                # own cancellation wins: taking ownership while being torn
                # down would swallow the cancellation and could leave the
                # TaskGroup waiting on a replacement computation.
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise  # this run was cancelled
                if inflight.cancelled():
                    continue  # owner's run died; try to take ownership
                raise
            outputs = self._cached_output_origins(
                label,
                schema,
                outputs,
                selection.pack if selection is not None else None,
                output_types,
            )
            if not self._cache_hit_valid(schema, outputs, output_types, needed_outputs):
                if needed_outputs is not None and self._cache_hit_valid(
                    schema, outputs, output_types, ()
                ):
                    needed_outputs = tuple(sorted(set(needed_outputs) | set(outputs)))
                if self._inflight.get(key) not in (None, inflight):
                    continue
                break
            # Dead-owner check FIRST: a known-unresolvable result must not
            # take pins it would only hold until run cleanup.
            if self._dead_owner(outputs) is not None or not self._pin_outputs(outputs, pinned):
                # The owning worker lifetime ended, or a referenced resource
                # was released between the owner's run ending and this waiter
                # resuming (the orphaned-future window): the stub would
                # dangle, so recompute instead.
                await asyncio.sleep(0)
                continue
            self._run_artifacts[run_id].extend(outputs.artifacts)
            produced[node_id] = (
                await resolve_expansion(node_id, outputs)
                if outputs.expansion is not None and resolve_expansion is not None
                else outputs
            )
            cached.append(label)
            if publisher := self._runtime().publish_outputs:
                await publisher(run_id, label, produced[node_id])
            self._emit_media_diagnostics(run_id, label, schema, inputs, produced[node_id])
            self._emit_curve_histograms(run_id, label, schema, inputs, selection)
            self._emit_cached_warnings(run_id, label, outputs, selection)
            self._emit(
                EngineEvent(
                    "node_cached",
                    run_id,
                    label,
                    self._execution_detail(
                        label,
                        selection,
                        cache_key=key,
                        coalesced=True,
                        outputs=output_summary(produced[node_id], self._registry),
                        unmadeOutputs=[
                            out.id for out in schema.outputs if out.id not in produced[node_id]
                        ],
                    ),
                )
            )
            return

        future: asyncio.Future[CachedResult] = asyncio.get_running_loop().create_future()
        if use_cache:
            self._inflight[key] = future
        try:
            hit = await self._cache.get(key) if use_cache else None
            cache_layer: str | None = None
            if hit is not None:
                take_hit_layer = getattr(self._cache, "take_hit_layer", None)
                if callable(take_hit_layer):
                    reported_layer = take_hit_layer()
                    if isinstance(reported_layer, str):
                        cache_layer = reported_layer
            entry_problem: str | None = None
            if (
                hit is not None
                and needed_outputs is not None
                and self._cache_hit_valid(schema, hit, output_types, ())
                and self._dead_owner(hit) is None
            ):
                # Recompute the union so a later narrow request cannot replace
                # an already-made output with an unmade one in the cache.
                needed_outputs = tuple(sorted(set(needed_outputs) | set(hit)))
            if hit is not None and not self._cache_hit_valid(
                schema, hit, output_types, needed_outputs
            ):
                entry_problem = "invalid-entry"
                hit = None
            # A hit referencing a dead worker lifetime can never resolve
            # (the resident died with its process): miss, recompute, and
            # the fresh result overwrites the entry under the same key.
            # Checked BEFORE pinning so a known-dead entry never takes
            # pins it would only hold until run cleanup.
            elif hit is not None and self._dead_owner(hit) is not None:
                entry_problem = "dead-owner"
                hit = None
            # A hit referencing a condemned resource is a stale read
            # (e.g. from a cache whose get() truly suspends across the
            # release's invalidation): treat as a miss and recompute.
            elif hit is not None and not self._pin_outputs(hit, pinned):
                entry_problem = "stale-resource"
                hit = None
            if hit is not None:
                hit = self._cached_output_origins(
                    label,
                    schema,
                    hit,
                    selection.pack if selection is not None else None,
                    output_types,
                )
                self._run_artifacts[run_id].extend(hit.artifacts)
                produced[node_id] = (
                    await resolve_expansion(node_id, hit)
                    if hit.expansion is not None and resolve_expansion is not None
                    else hit
                )
                cached.append(label)
                if publisher := self._runtime().publish_outputs:
                    await publisher(run_id, label, produced[node_id])
                future.set_result(hit)
                self._emit_media_diagnostics(run_id, label, schema, inputs, produced[node_id])
                self._emit_curve_histograms(run_id, label, schema, inputs, selection)
                self._emit_cached_warnings(run_id, label, hit, selection)
                cache_detail: dict[str, object] = {}
                if cache_layer is not None:
                    cache_detail["cacheLayer"] = cache_layer
                self._emit(
                    EngineEvent(
                        "node_cached",
                        run_id,
                        label,
                        self._execution_detail(
                            label,
                            selection,
                            **cache_detail,
                            cache_key=key,
                            outputs=output_summary(produced[node_id], self._registry),
                            unmadeOutputs=[
                                out.id for out in schema.outputs if out.id not in produced[node_id]
                            ],
                        ),
                    )
                )
                return

            if self._explain_misses:
                detail = self._miss_detail(
                    key,
                    schema,
                    signatures[node_id],
                    inputs,
                    selection,
                    connected_undemanded_inputs,
                    previous_components,
                    preserve_image_precision,
                    image_storage_float16,
                )
                if entry_problem is not None:
                    detail["reason"] = entry_problem
                self._emit(EngineEvent("cache_miss", run_id, label, detail))
            self._emit(
                EngineEvent(
                    "node_started",
                    run_id,
                    label,
                    self._execution_detail(label, selection),
                )
            )
            started = time.perf_counter()
            warnings: list[dict[str, object]] = []
            started_at_ns = time.time_ns()
            preview_policy = self._run_preview_policy.get(run_id)
            invocation = Invocation(
                invocation_id=uuid.uuid4().hex,
                node_id=label,
                node_type=node.node_type,
                inputs=inputs,
                effective_schema=schema,
                needed_outputs=needed_outputs,
                resolve_secret=self._runtime().resolve_secret,
                input_types={
                    name: declaration
                    for name, declaration in input_types.items()
                    if name in inputs and declaration.runtime_type_id() == inputs[name].type_id
                },
                job_ref=run_id,
                attempt_id=self._run_attempts[run_id],
                connected_undemanded_inputs=connected_undemanded_inputs or (),
                # A body's groups are found by path; the run passes every stored one.
                output_members=tuple(
                    (path, tuple(keys)) for path, keys in node.output_members.items()
                ),
                executor=selection.target if selection is not None else None,
                expected_execution_identity=(
                    selection.cache_tag if selection is not None else None
                ),
                extension_snapshot_digest=(
                    self._runtime().extension_snapshot_digest
                    if self._runtime().extension_behavior_hash is not None
                    else None
                ),
                export_snapshot=(deepcopy(export_snapshot) if schema.output_node else None),
                asset_folders=self._runtime().asset_folders,
                fp8_matmul=(selection.fp8_matmul if selection is not None else False),
                diffusion_dtype=(selection.diffusion_dtype if selection is not None else None),
                text_dtype=(selection.text_dtype if selection is not None else None),
                vae_dtype=(selection.vae_dtype if selection is not None else None),
                attention_policy=(selection.attention_policy if selection is not None else "auto"),
                attention_route_token=(
                    selection.attention_route_token if selection is not None else None
                ),
                single_job_multi_gpu=(
                    selection.single_job_multi_gpu if selection is not None else None
                ),
                media_sources=self._run_media_sources.get(run_id, ()),
                preserve_image_precision=preserve_image_precision,
                image_storage_float16=image_storage_float16,
                saved_file_previews_enabled=self._runtime().saved_file_previews_enabled,
                allow_deferred_outputs=(
                    self._runtime().resident_results
                    or top_level_node_id(label)
                    not in self._run_top_targets.get(run_id, frozenset())
                ),
                preview_mode=(
                    # Schema capability gates the policy: unflagged node types
                    # never pay for preview emitters, provider matching, or
                    # decodes, even under an explicit per-node override.
                    preview_policy.resolve(label)
                    if preview_policy is not None and schema.emits_previews
                    else "off"
                ),
                preview_animation=(
                    preview_policy.animation if preview_policy is not None else "ring"
                ),
            )
            if schema.selector is not None:
                try:
                    branch = _selected_branch(schema, inputs, node)
                except ValueError as error:
                    result = InvocationResult(error=NodeError(label, node.node_type, str(error)))
                else:
                    output = schema.outputs[0]
                    value = inputs.get(branch)
                    if value is None:
                        value = make_absent_value(
                            origin=f"{label}/{output.id}",
                            reason="",
                            stands_for=output.type.runtime_type_id(),
                        )
                    result = InvocationResult(outputs={output.id: value})
            else:

                def on_event(event: InvocationEvent) -> None:
                    if event.name == LOG_EVENT and event.data.get("level") == "warning":
                        warnings.append({k: v for k, v in event.data.items() if k != "ts"})
                    self._emit_node_event(run_id, label, event, selection)

                async with InvocationLease(
                    lambda: self._admission(schema, inputs, selection)
                ) as lease:
                    if schema.execution_context and control_context is not None:
                        invocation = replace(
                            invocation, run_control=lease.bind(control_context(node_id, inputs))
                        )
                    result = await self._runtime().worker.invoke(invocation, on_event=on_event)
            duration_ms = (time.perf_counter() - started) * 1000.0

            if result.error is not None:
                network_hints = tuple(
                    nodes[label]
                    for nodes in self._run_network_problems[run_id].values()
                    if label in nodes
                )
                error = replace(result.error, hints=(*result.error.hints, *network_hints))
                self._emit(
                    EngineEvent(
                        "node_failed",
                        run_id,
                        label,
                        self._execution_detail(
                            label,
                            selection,
                            message=error.message,
                        ),
                    )
                )
                raise ExecutionError(error)
            if result.artifact_candidates:
                message = (
                    "untrusted saved artifact candidates reached the engine without host validation"
                )
                self._emit(
                    EngineEvent(
                        "node_failed",
                        run_id,
                        label,
                        self._execution_detail(label, selection, message=message),
                    )
                )
                raise ExecutionError(NodeError(label, node.node_type, message))
            assert result.outputs is not None
            # A fresh result must never reference a resident whose owning
            # worker lifetime already ended - the producing side stamps its
            # own live token, so a dead one here means some layer
            # misattributed provenance. Checked BEFORE pinning so the
            # doomed result never takes run-lifetime pins.
            if (dead := self._dead_owner(result.outputs)) is not None:
                rid, owner = dead
                message = (
                    f"fresh result of {label!r} references resource {rid!r} "
                    f"owned by dead worker lifetime {owner!r} (ownership "
                    "contract violation)"
                )
                self._emit(
                    EngineEvent(
                        "node_failed",
                        run_id,
                        label,
                        self._execution_detail(label, selection, message=message),
                    )
                )
                raise ExecutionError(NodeError(label, node.node_type, message))
            # Fresh worker results should never reference a condemned
            # resource: the child holds a result's residents until this side
            # pins and acks them, and a consumer's use token advances when a
            # result names an item (the in-flight half of the gate). If a
            # pin is refused anyway, some layer broke that contract - fail
            # the node loudly rather than put an unpinned stub in `produced`
            # where a later release would leave it dangling.
            if not self._pin_outputs(result.outputs, pinned):
                message = (
                    f"resource referenced by fresh result of {label!r} was "
                    "released during handoff (release-gate contract violation)"
                )
                self._emit(
                    EngineEvent(
                        "node_failed",
                        run_id,
                        label,
                        self._execution_detail(label, selection, message=message),
                    )
                )
                raise ExecutionError(NodeError(label, node.node_type, message))
            if result.preview_artifacts:
                publisher = self._runtime().publish_preview_artifacts
                try:
                    if publisher is None:
                        raise RuntimeError("preview artifact publication has no host publisher")
                    artifacts = await publisher(label, result.preview_artifacts)
                except Exception as exc:
                    self._emit(
                        EngineEvent(
                            "node_failed",
                            run_id,
                            label,
                            self._execution_detail(label, selection, message=str(exc)),
                        )
                    )
                    raise ExecutionError(NodeError(label, node.node_type, str(exc))) from exc
                self._run_artifacts[run_id].extend(artifacts)
            document_artifacts: tuple[SavedArtifact, ...] = ()
            document_publisher = self._runtime().publish_image_documents
            if result.image_documents and (
                document_publisher is not None or self._runtime().require_image_document_publication
            ):
                try:
                    if document_publisher is None:
                        raise RuntimeError("original document publication has no host publisher")
                    document_artifacts = await document_publisher(label, result.image_documents)
                except Exception as exc:
                    self._emit(
                        EngineEvent(
                            "node_failed",
                            run_id,
                            label,
                            self._execution_detail(label, selection, message=str(exc)),
                        )
                    )
                    raise ExecutionError(NodeError(label, node.node_type, str(exc))) from exc
                self._run_artifacts[run_id].extend(document_artifacts)
            saved_artifacts: tuple[SavedArtifact, ...] = ()
            if result.saved_artifact_claims:
                validate = self._runtime().validate_saved_artifacts
                try:
                    if validate is None:
                        raise RuntimeError("saved artifact attachment has no host authority")
                    artifacts = await validate(label, result.saved_artifact_claims, started_at_ns)
                except Exception as exc:
                    self._emit(
                        EngineEvent(
                            "node_failed",
                            run_id,
                            label,
                            self._execution_detail(label, selection, message=str(exc)),
                        )
                    )
                    raise ExecutionError(NodeError(label, node.node_type, str(exc))) from exc
                saved_artifacts = artifacts
                optional_publisher = self._runtime().publish_saved_file_previews
                if (
                    self._runtime().saved_file_previews_enabled
                    and optional_publisher is not None
                    and result.saved_file_previews
                ):
                    try:
                        saved_artifacts = await optional_publisher(
                            artifacts, result.saved_file_previews
                        )
                    except Exception as exc:
                        self._emit(
                            EngineEvent(
                                "node_event",
                                run_id,
                                label,
                                {
                                    "name": "log",
                                    "data": {
                                        "level": "warning",
                                        "message": f"saved-file preview unavailable: {exc}",
                                    },
                                },
                            )
                        )
                self._run_artifacts[run_id].extend(saved_artifacts)
            self._run_artifacts[run_id].extend(result.artifacts)
            entry = CachedResult(
                {
                    name: replace(
                        value,
                        meta=ValueMeta({**value.meta.entries, "producer.pack": selection.pack}),
                    )
                    if selection is not None and selection.pack is not None and not is_absent(value)
                    else value
                    for name, value in result.outputs.items()
                },
                result.expansion,
                (*document_artifacts, *saved_artifacts),
                tuple(warnings),
            )
            if entry.expansion is not None:
                if not self._cache_entry_valid(schema, entry, output_types):
                    raise ExecutionError(
                        NodeError(
                            label, node.node_type, "expansion violates the declared output contract"
                        )
                    )
                if resolve_expansion is None:
                    raise ExecutionError(
                        NodeError(label, node.node_type, "expansion requires the demand scheduler")
                    )
                produced[node_id] = await resolve_expansion(node_id, entry)
            else:
                produced[node_id] = entry
            executed.append(label)
            if publisher := self._runtime().publish_outputs:
                await publisher(run_id, label, produced[node_id])
            if use_cache:
                with use_transient_cache_writes(transient_cache):
                    await self._cache.put(key, entry)
            future.set_result(entry)
            self._emit_media_diagnostics(run_id, label, schema, inputs, produced[node_id])
            self._emit_curve_histograms(run_id, label, schema, inputs, selection)
            self._emit(
                EngineEvent(
                    "node_finished",
                    run_id,
                    label,
                    self._execution_detail(
                        label,
                        selection,
                        duration_ms=round(duration_ms, 3),
                        cache_key=key,
                        outputs=output_summary(produced[node_id], self._registry),
                        unmadeOutputs=[
                            out.id for out in schema.outputs if out.id not in produced[node_id]
                        ],
                    ),
                )
            )
        except BaseException as exc:
            # Retained error tracebacks must not own the invocation's inputs.
            inputs.clear()
            if not future.done():
                if isinstance(exc, asyncio.CancelledError):
                    future.cancel()  # waiters retry and take ownership
                else:
                    future.set_exception(exc)  # computation failures propagate to waiters
                    future.exception()  # mark retrieved; our own raise suffices
            raise
        finally:
            if use_cache and self._inflight.get(key) is future:
                del self._inflight[key]

    async def _execute_dag(
        self,
        run_id: str,
        graph: Graph,
        effective: Mapping[str, NodeSchema],
        signatures: Mapping[str, str],
        order: Sequence[str],
        deps: Mapping[str, set[str]],
        produced: dict[str, Mapping[str, Value]],
        executed: list[str],
        cached: list[str],
        skipped: list[str],
        pinned: list[str],
        export_snapshot: ExportSnapshot | None,
        prefix: str = "",
        targets: Sequence[str] | None = None,
        cache_enabled: bool = True,
        cache_scope: str | None = None,
        run_cache_enabled: bool | None = None,
        region_ports: Mapping[str, TypeExpr] | None = None,
        round_numbers: tuple[int, ...] = (),
        requested_outputs: Mapping[str, Sequence[str]] | None = None,
        transient_cache_nodes: frozenset[str] = frozenset(),
    ) -> None:
        """Ready-set scheduler over one DAG level (hazard H12): dispatch
        every node whose dependencies are satisfied; completions release
        dependents. Used for the top-level document and, recursively, for
        each region iteration - the SAME scheduler, cache, single-flight
        table, admission lanes, and pin list govern both."""
        if run_cache_enabled is None:
            run_cache_enabled = cache_enabled
        if graph.seed_fields:
            fields: dict[str, Value] = {}
            for key, source in graph.seed_fields.items():
                schema = self._schemas_for(run_id)[source.node_type]
                spec = source.input(schema)
                assert spec is not None and spec.seed
                widget = spec.widget
                assert isinstance(widget, NumberWidget)
                value = round_seed(
                    source.value,
                    round_numbers,
                    cast(int, widget.min),
                    cast(int, widget.max),
                    cast(int, widget.step) if widget.step is not None else 1,
                    cast("int | None", widget.offset),
                )
                fields[key] = self._registry.wrap(CORE_INT, value)
                if round_numbers:
                    self._emit_node_event(
                        run_id,
                        prefix + source.node_id,
                        InvocationEvent(
                            "round_seed",
                            {
                                "inputId": source.input_id,
                                "value": {"$int": str(value)} if abs(value) > 2**53 - 1 else value,
                                "roundNumbers": list(round_numbers),
                            },
                        ),
                    )
            produced[SEEDS_NODE_ID] = fields
        initial_targets = (
            list(targets)
            if targets is not None
            else [node_id for node_id in order if not any(node_id in ds for ds in deps.values())]
        )
        planned = set(order)
        planned_types = sorted(
            {
                node.node_type
                for node_id in order
                if isinstance((node := graph.nodes[node_id]), GraphNode)
            }
        )
        if planned_types:
            await self._prepare_node_types(run_id, planned_types)
        if not prefix:
            self._emit(EngineEvent("run_started", run_id, detail={"planned": list(order)}))
        has_connected_lazy = any(
            isinstance((node := graph.nodes[node_id]), GraphNode)
            and any(
                spec.lazy and isinstance(node.inputs.get(spec.id), Link)
                for spec in effective[node_id].inputs
            )
            for node_id in order
        )
        has_expansion = any(
            schema.may_expand_graph or schema.execution_context for schema in effective.values()
        )
        declaration_graph = graph
        output_declarations = (
            graph_output_types(graph, self._schemas_for(run_id), region_ports)
            if any(
                contains_records(output.type)
                for schema in effective.values()
                for output in schema.outputs
            )
            or any(contains_records(port) for port in (region_ports or {}).values())
            or any(isinstance(item, RegionNode) for item in graph.nodes.values())
            else {}
        )
        if not has_connected_lazy and not has_expansion:
            try:
                await self._execute_static_dag(
                    run_id,
                    graph,
                    effective,
                    signatures,
                    order,
                    deps,
                    produced,
                    executed,
                    cached,
                    skipped,
                    pinned,
                    export_snapshot,
                    prefix,
                    _ProducedReferences(deps, initial_targets, produced),
                    initial_targets,
                    cache_enabled,
                    cache_scope,
                    run_cache_enabled,
                    output_declarations,
                    region_ports,
                    round_numbers,
                    requested_outputs,
                    transient_cache_nodes,
                )
            except BaseException:
                produced.clear()
                raise
            return

        tasks: dict[str, asyncio.Task[None]] = {}
        demands: dict[str, set[str]] = {}
        satisfied_outputs: dict[str, frozenset[str]] = {}
        active: set[str] = set()
        all_deps = dependency_map(graph, initial_targets)
        initial_expanders = (
            {
                nid
                for nid in all_deps
                if nid in effective
                and (effective[nid].may_expand_graph or effective[nid].execution_context)
            }
            if has_expansion
            else ()
        )
        references = _ProducedReferences(
            all_deps,
            initial_targets,
            produced,
            pending_expanders=initial_expanders,
        )
        expansion_calls: dict[str, int] = {}
        expansion_scopes: dict[str, str] = {}
        rerun_nodes: set[str] = set()
        current_dependencies: dict[str, set[str]] = {}
        expansion_demands: dict[str, set[str]] = {}
        controls = RunControlState()
        controls.loop_pairs.update(validate_loops(graph, initial_targets)[0])
        inhibited: set[str] = set()
        invoking: set[str] = set()

        def control_context(node_id: str, inputs: Mapping[str, Value]) -> RunExecutionContext:
            def publish(target: str, value: Mapping[str, Value]) -> None:
                if not self._cache_entry_valid(effective[target], value):
                    raise ValueError(f"published value does not match {target!r} outputs")
                if self._dead_owner(value) is not None or not self._pin_outputs(value, pinned):
                    raise ValueError("published value has an unavailable resource owner")

            def inhibit(nodes: Sequence[str]) -> None:
                if not effective[node_id].may_expand_graph:
                    raise ValueError("only expanding nodes may inhibit nodes")
                for target in nodes:
                    task = tasks.get(target)
                    if (
                        target in invoking
                        or target in produced
                        or (task is not None and task.done())
                    ):
                        raise ValueError(f"cannot inhibit started node {target!r}")
                inhibited.update(nodes)

            def override(target: str, inputs: Mapping[str, object]) -> None:
                nonlocal graph, effective, signatures
                if not effective[node_id].may_expand_graph:
                    raise ValueError("only expanding nodes may override nodes")
                if target in invoking or target in produced:
                    raise ValueError(f"cannot override started node {target!r}")
                original = graph.nodes[target]
                if not isinstance(original, GraphNode):
                    raise ValueError("run control cannot override a region")
                replacement = graph_from_wire(
                    {"nodes": {target: {"nodeType": original.node_type, "inputs": dict(inputs)}}}
                ).nodes[target]
                assert isinstance(replacement, GraphNode)
                overlay = snapshot_graph(
                    Graph(
                        {**graph.nodes, target: replace(original, inputs=replacement.inputs)},
                        graph.seed_fields,
                    )
                )
                admitted, diagnostics = elaborate_graph(overlay, self._schemas_for(run_id))
                diagnostics += validate(
                    overlay,
                    self._schemas_for(run_id),
                    initial_targets,
                    admitted,
                    known_types=self._runtime().known_types or self._registry,
                    loop_pairs=controls.loop_pairs,
                    ports=region_ports,
                )
                if has_errors(diagnostics):
                    raise ValueError(f"invalid run override for {target!r}: {diagnostics}")
                demand = {
                    key: {
                        value.node_id
                        for value in node.inputs.values()
                        if isinstance(value, Link)
                        and value.node_id not in current_dependencies.get(key, set())
                    }
                    for key, node in overlay.nodes.items()
                }
                for parent in expansion_calls:
                    demand[parent].update(expansion_demands[parent])
                pending: list[tuple[str, tuple[str, ...]]] = [
                    (child, (target,)) for child in demand[target]
                ]
                visited: set[str] = set()
                while pending:
                    child, path = pending.pop()
                    if child == target:
                        raise ValueError("dynamic cycle: " + " -> ".join((*path, child)))
                    if child not in visited:
                        visited.add(child)
                        pending.extend((dep, (*path, child)) for dep in demand.get(child, ()))
                graph, effective = overlay, admitted
                signatures = {key: schema_signature(schema) for key, schema in admitted.items()}
                references.register_dynamic_edges(
                    {
                        target: {
                            val.node_id
                            for val in overlay.nodes[target].inputs.values()
                            if isinstance(val, Link) and val.node_id in overlay.nodes
                        }
                    }
                )

            return EngineRunContext(
                node_id,
                inputs,
                controls,
                lambda: graph,
                publish,
                inhibit,
                override,
                self._schemas_for(run_id),
            )

        async def resolve_expansion(parent_id: str, entry: CachedResult) -> Mapping[str, Value]:
            nonlocal graph, effective, signatures
            expansion = entry.expansion
            assert expansion is not None
            label = prefix + parent_id
            parent = graph.nodes[parent_id]
            assert isinstance(parent, GraphNode)
            call = expansion_calls.get(parent_id, 0)
            known_types = self._runtime().known_types
            try:
                overlay, admitted, ids, origins = admit_expansion(
                    graph,
                    parent_id,
                    call,
                    entry,
                    self._schemas_for(run_id),
                    known_types if known_types is not None else self._registry,
                    region_ports,
                    expansion_demands,
                    controls.loop_pairs,
                    initial_targets,
                )
            except (KeyError, TypeError, ValueError) as exc:
                message = f"invalid expansion: {exc}"
                self._emit(EngineEvent("node_failed", run_id, label, {"message": message}))
                raise ExecutionError(NodeError(label, parent.node_type, message)) from exc
            graph = overlay
            effective = admitted
            await self._validate_admission(
                graph, effective, region_ports=region_ports, prefix=prefix
            )
            controls.loop_pairs.update(
                validate_loops(graph, initial_targets, controls.loop_pairs)[0]
            )
            signatures = {node_id: schema_signature(s) for node_id, s in effective.items()}
            expansion_calls[parent_id] = call + 1
            produced[parent_id] = entry.outputs
            children = set(ids.values())
            policy = expansion.expansion.cache_policy
            if policy == "rerun" or (policy == "inherit" and parent_id in rerun_nodes):
                rerun_nodes.update(children)
            for node in expansion.expansion.nodes:
                current_dependencies[ids[node.local_id]] = (
                    {parent_id}
                    if any(isinstance(value, CurrentOutputRef) for _, value in node.inputs)
                    else set()
                )
            for node_id, (declared_parent, display) in origins.items():
                expansion_scopes[node_id] = f"{cache_scope or ''}/{label}.{call}"
                while display in origins:
                    display = origins[display][1]
                parent_display = self._run_expansion_origins[run_id].get(
                    prefix + display, (label, prefix + display)
                )[1]
                self._run_expansion_origins[run_id][prefix + node_id] = (
                    prefix + declared_parent,
                    parent_display,
                )
            self._emit(
                EngineEvent(
                    "node_expanded",
                    run_id,
                    label,
                    {
                        "children": [prefix + node_id for node_id in sorted(children)],
                        "childCount": len(children),
                    },
                )
            )
            targets = {
                ids[binding.local_node_id]
                if isinstance(binding, LocalOutputRef)
                else binding.node_id
                for _, binding in expansion.bindings
                if isinstance(binding, (LocalOutputRef, ExternalOutputRef))
            }
            targets.update(node_id for node_id in children if effective[node_id].output_node)
            expansion_demands[parent_id] = targets
            expansion_demands.update(
                (node_id, ordinary_dependencies(node_id)) for node_id in children
            )
            references.register_dynamic_edges(
                {
                    parent_id: set(targets),
                    **{
                        child: {
                            val.node_id
                            for val in graph.nodes[child].inputs.values()
                            if isinstance(val, Link) and val.node_id in graph.nodes
                        }
                        for child in children
                    },
                },
                new_expanders=(
                    child
                    for child in children
                    if child in effective
                    and (effective[child].may_expand_graph or effective[child].execution_context)
                ),
                completed_expander=parent_id,
            )
            for _, binding in expansion.bindings:
                if isinstance(binding, (LocalOutputRef, ExternalOutputRef)):
                    child = (
                        ids[binding.local_node_id]
                        if isinstance(binding, LocalOutputRef)
                        else binding.node_id
                    )
                    output_id, _ = referenced_output(
                        binding, child, graph, effective, self._schemas_for(run_id)
                    )
                    activate(child, (output_id,))
            for child in children:
                if effective[child].output_node:
                    activate(child, tuple(out.id for out in effective[child].outputs))
            await asyncio.gather(*(ensure_node(node_id) for node_id in sorted(targets)))
            outputs = dict(entry.outputs)
            for name, binding in expansion.bindings:
                if isinstance(binding, (LocalOutputRef, ExternalOutputRef)):
                    child = (
                        ids[binding.local_node_id]
                        if isinstance(binding, LocalOutputRef)
                        else binding.node_id
                    )
                    output_id, _ = referenced_output(
                        binding, child, graph, effective, self._schemas_for(run_id)
                    )
                    outputs[name] = produced[child][output_id]
                elif isinstance(binding, CurrentOutputRef):
                    outputs[name] = entry[binding.output_id]
                elif isinstance(binding, BlockedOutput):
                    output = effective[parent_id].output(name)
                    assert output is not None
                    outputs[name] = make_absent_value(
                        origin=f"{label}/{name}",
                        reason=binding.message or "",
                        stands_for=output.type.runtime_type_id(),
                    )
            if not self._cache_entry_valid(effective[parent_id], outputs):
                raise ExecutionError(
                    NodeError(label, parent.node_type, "expanded output contract mismatch")
                )
            return outputs

        def ordinary_links(node_id: str) -> tuple[Link, ...]:
            node = graph.nodes[node_id]
            lazy: set[str] = (
                {spec.id for spec in effective[node_id].inputs if spec.lazy}
                if isinstance(node, GraphNode)
                else set()
            )
            return tuple(
                value
                for name, value in node.inputs.items()
                if (
                    isinstance(value, Link)
                    and name not in lazy
                    and value.node_id in graph.nodes
                    and (
                        isinstance(node, RegionNode)
                        or value.node_id not in current_dependencies.get(node_id, set())
                    )
                )
            )

        def ordinary_dependencies(node_id: str) -> set[str]:
            return {link.node_id for link in ordinary_links(node_id)}

        def repeatable_region(region: RegionNode) -> bool:
            schemas, _ = elaborate_graph(region.body, self._schemas_for(run_id))
            return all(
                repeatable_region(child)
                if isinstance(child, RegionNode)
                else schemas[child_id].idempotent
                and not schemas[child_id].execution_context
                and not schemas[child_id].may_expand_graph
                for child_id, child in region.body.nodes.items()
            )

        async def run_one(node_id: str) -> None:
            nonlocal declaration_graph, output_declarations
            node = graph.nodes[node_id]

            async def ensure_input(dependency: str, outputs: Sequence[str]) -> None:
                if dependency in graph.nodes and dependency not in current_dependencies.get(
                    node_id, set()
                ):
                    await ensure_node(dependency, outputs)

            if isinstance(node, GraphNode) and node_id not in planned:
                await self._prepare_node_types(run_id, (node.node_type,))
            while True:
                snapshot = graph
                links = ordinary_links(node_id)
                dependencies = {link.node_id for link in links}
                for link in links:
                    activate(link.node_id, (link.output_id,))
                await asyncio.gather(*(ensure_node(dep) for dep in sorted(dependencies)))
                if graph is snapshot:
                    break
            node = graph.nodes[node_id]
            if node_id in inhibited:
                output_types = (
                    region_interface(node, self._schemas_for(run_id))
                    if isinstance(node, RegionNode)
                    else {output.id: output.type for output in effective[node_id].outputs}
                )
                produced[node_id] = {
                    output_id: make_absent_value(
                        origin=prefix + node_id,
                        reason="",
                        stands_for=None if output_type is None else output_type.runtime_type_id(),
                    )
                    for output_id, output_type in output_types.items()
                }
                skipped.append(prefix + node_id)
                self._emit(
                    EngineEvent("node_skipped", run_id, prefix + node_id, {"inhibited": True})
                )
                satisfied_outputs[node_id] = frozenset(produced[node_id].keys())
                references.expander_finished(node_id)
                return
            if isinstance(node, RegionNode):
                with use_transient_cache_writes(node_id in transient_cache_nodes):
                    await self._run_region(
                        run_id,
                        node_id,
                        node,
                        produced,
                        executed,
                        cached,
                        skipped,
                        pinned,
                        export_snapshot,
                        prefix,
                        run_cache_enabled and node_id not in rerun_nodes,
                        round_numbers,
                        needed_outputs=(
                            tuple(sorted(demands[node_id])) if repeatable_region(node) else None
                        ),
                        cache_scope=expansion_scopes.get(node_id, cache_scope),
                    )
            else:
                if declaration_graph is not graph:
                    output_declarations = graph_output_types(
                        graph, self._schemas_for(run_id), region_ports
                    )
                    declaration_graph = graph
                invoking.add(node_id)
                await self._run_node(
                    run_id,
                    graph,
                    node_id,
                    effective,
                    signatures,
                    produced,
                    executed,
                    cached,
                    skipped,
                    pinned,
                    export_snapshot,
                    prefix,
                    ensure_input,
                    cache_enabled and node_id not in rerun_nodes,
                    expansion_scopes.get(node_id, cache_scope),
                    resolve_expansion,
                    control_context,
                    output_declarations,
                    region_ports,
                    round_numbers,
                    needed_outputs=(
                        tuple(sorted(demands[node_id]))
                        if effective[node_id].idempotent
                        and not effective[node_id].execution_context
                        and not effective[node_id].may_expand_graph
                        else None
                    ),
                    transient_cache=node_id in transient_cache_nodes,
                )

            declared = (
                region_interface(node, self._schemas_for(run_id))
                if isinstance(node, RegionNode)
                else {output.id for output in effective[node_id].outputs}
            )
            # Partial producers may run again while a lazy consumer is
            # deciding. Retire their inputs when no consumer can ask more.
            satisfied_outputs[node_id] = frozenset(produced[node_id].keys())
            references.finished(
                node_id, retain_inputs=any(key not in produced[node_id] for key in declared)
            )

        def activate(node_id: str, outputs: Sequence[str] = ()) -> None:
            demands.setdefault(node_id, set()).update(outputs)
            if node_id in active:
                return
            active.add(node_id)
            if node_id in effective:
                demands[node_id].update(out.id for out in effective[node_id].outputs if out.preview)
            for link in ordinary_links(node_id):
                activate(link.node_id, (link.output_id,))

        async def ensure_node(node_id: str, outputs: Sequence[str] = ()) -> None:
            activate(node_id, outputs)
            while True:
                task = tasks.get(node_id)
                if task is None:
                    task = asyncio.create_task(run_one(node_id))
                    tasks[node_id] = task
                await asyncio.shield(task)
                current_keys = (
                    produced[node_id].keys()
                    if node_id in produced
                    else satisfied_outputs.get(node_id, frozenset())
                )
                if demands[node_id] <= current_keys:
                    return
                # Another lazy round or fragment can grow demand while the
                # first invocation is in flight. Retained inputs let an
                # idempotent producer make the union.
                if tasks.get(node_id) is task:
                    del tasks[node_id]

        try:
            for node_id in initial_targets:
                node = graph.nodes[node_id]
                selected = (requested_outputs or {}).get(node_id)
                activate(
                    node_id,
                    tuple(
                        region_interface(node, self._schemas_for(run_id))
                        if isinstance(node, RegionNode)
                        else (out.id for out in effective[node_id].outputs)
                    )
                    if selected is None
                    else selected,
                )
            await asyncio.gather(*(ensure_node(node_id) for node_id in initial_targets))
        except BaseException:
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            produced.clear()
            raise
        finally:
            controls.close()

    async def _execute_static_dag(
        self,
        run_id: str,
        graph: Graph,
        effective: Mapping[str, NodeSchema],
        signatures: Mapping[str, str],
        order: Sequence[str],
        deps: Mapping[str, set[str]],
        produced: dict[str, Mapping[str, Value]],
        executed: list[str],
        cached: list[str],
        skipped: list[str],
        pinned: list[str],
        export_snapshot: ExportSnapshot | None,
        prefix: str,
        references: _ProducedReferences,
        targets: Sequence[str],
        cache_enabled: bool,
        cache_scope: str | None,
        run_cache_enabled: bool,
        output_declarations: Mapping[str, Mapping[str, TypeExpr]],
        region_ports: Mapping[str, TypeExpr] | None,
        round_numbers: tuple[int, ...],
        requested_outputs: Mapping[str, Sequence[str]] | None,
        transient_cache_nodes: frozenset[str] = frozenset(),
    ) -> None:
        """Original ready-set scheduler for graphs without deferred edges."""
        demands: dict[str, set[str]] = {
            node_id: {out.id for out in effective[node_id].outputs if out.preview}
            if node_id in effective
            else set()
            for node_id in order
        }
        for node_id in order:
            for value in graph.nodes[node_id].inputs.values():
                if isinstance(value, Link) and value.node_id in demands:
                    demands[value.node_id].add(value.output_id)
        for node_id in targets:
            if node_id in demands:
                selected = (requested_outputs or {}).get(node_id)
                node = graph.nodes[node_id]
                demands[node_id].update(
                    (
                        region_interface(node, self._schemas_for(run_id))
                        if isinstance(node, RegionNode)
                        else (out.id for out in effective[node_id].outputs)
                    )
                    if selected is None
                    else selected
                )
        dependents: dict[str, list[str]] = {node_id: [] for node_id in deps}
        for node_id, node_deps in deps.items():
            for dependency in node_deps:
                dependents[dependency].append(node_id)
        remaining = {node_id: len(node_deps) for node_id, node_deps in deps.items()}

        async def step(node_id: str, task_group: asyncio.TaskGroup) -> None:
            node = graph.nodes[node_id]
            if isinstance(node, RegionNode):
                with use_transient_cache_writes(node_id in transient_cache_nodes):
                    await self._run_region(
                        run_id,
                        node_id,
                        node,
                        produced,
                        executed,
                        cached,
                        skipped,
                        pinned,
                        export_snapshot,
                        prefix,
                        run_cache_enabled,
                        round_numbers,
                        needed_outputs=tuple(sorted(demands[node_id])),
                        cache_scope=cache_scope,
                    )
            else:
                await self._run_node(
                    run_id,
                    graph,
                    node_id,
                    effective,
                    signatures,
                    produced,
                    executed,
                    cached,
                    skipped,
                    pinned,
                    export_snapshot,
                    prefix,
                    cache_enabled=cache_enabled,
                    cache_scope=cache_scope,
                    output_declarations=output_declarations,
                    region_ports=region_ports,
                    round_numbers=round_numbers,
                    needed_outputs=tuple(sorted(demands[node_id])),
                    transient_cache=node_id in transient_cache_nodes,
                )
            references.finished(node_id)
            for dependent in dependents[node_id]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    task_group.create_task(step(dependent, task_group))

        try:
            async with asyncio.TaskGroup() as task_group:
                for node_id in order:
                    if remaining[node_id] == 0:
                        task_group.create_task(step(node_id, task_group))
        except* ExecutionError as group:
            raise group.exceptions[0] from None

    async def _run_region(
        self,
        run_id: str,
        node_id: str,
        region: RegionNode,
        produced: dict[str, Mapping[str, Value]],
        executed: list[str],
        cached: list[str],
        skipped: list[str],
        pinned: list[str],
        export_snapshot: ExportSnapshot | None,
        prefix: str = "",
        cache_enabled: bool = True,
        round_numbers: tuple[int, ...] = (),
        needed_outputs: tuple[str, ...] | None = None,
        cache_scope: str | None = None,
    ) -> None:
        """Expand one region (DESIGN 3.13): the single repetition primitive
        under the map/fold/while profiles.

        Every iteration's body nodes run through _run_node on the shared
        engine state, so caching, single-flight, admission, pins, and
        diagnostics behave exactly as at top level; iteration node ids are
        namespaced ``region[3]/node``. Each iteration scopes its body cache to
        that stable occurrence; bindings still flow through ordinary input
        fingerprints, so changing one list element re-executes only that
        iteration's dependents.
        """
        label = prefix + node_id
        region_type = f"region:{region.kind}"

        def region_error(message: str, code: str | None = None) -> ExecutionError:
            detail: dict[str, object] = {"message": message}
            if code is not None:
                detail["code"] = code
            self._emit(EngineEvent("node_failed", run_id, label, detail))
            hints = (ErrorHint(code, message),) if code is not None else ()
            return ExecutionError(NodeError(label, region_type, message, hints=hints))

        # Outer inputs resolve with node-input semantics: links read sibling
        # outputs, literals wrap with the declared port type (an element port
        # declared T takes a list<T> literal).
        await self._prepare_host_types(region.ports.values(), region.inputs.values())
        inputs: dict[str, Value] = {}
        for input_id, raw in region.inputs.items():
            port_type = region.ports[input_id]
            expected = (
                TypeExpr.list_of(port_type) if input_id in region.element_ports else port_type
            )
            if isinstance(raw, Link):
                inputs[input_id] = produced[raw.node_id][raw.output_id]
            elif isinstance(raw, TypedLiteral):
                # Same stamp-wins rule as node inputs: the literal names its
                # own runtime type, covering ports whose declared type does
                # not resolve to one.
                inputs[input_id] = self._registry.wrap(raw.type_id, raw.value)
            elif isinstance(raw, AbsentInput):
                inputs[input_id] = make_absent_value(
                    origin=f"{node_id}/{input_id}",
                    reason=raw.reason,
                    stands_for=region.ports[input_id].runtime_type_id(),
                )
            else:
                runtime = expected.runtime_type_id()
                if runtime is None:  # pragma: no cover - validation rejects this
                    raise ValueError(f"{label}: literal on non-runtime-resolvable port {input_id}")
                inputs[input_id] = wrap_declared_value(expected, raw, self._registry)
            try:
                inputs[input_id] = project_record_value(expected, inputs[input_id])
            except TypeError as exc:
                raise region_error(f"input '{input_id}': {exc}") from exc

        interface = region_interface(region, self._schemas_for(run_id))

        # Whole-region absence (DESIGN 3.15): any absent input skips the
        # region - zero iterations, no body work - and every output becomes
        # absent with the ROOT origin propagated unchanged.
        absent_input = next((iid for iid in sorted(inputs) if is_absent(inputs[iid])), None)
        if absent_input is not None:
            value = inputs[absent_input]
            origin = str(value.meta.get(ABSENT_ORIGIN_META_KEY, ""))
            reason = str(value.meta.get(ABSENT_REASON_META_KEY, ""))
            produced[node_id] = {
                out_id: make_absent_value(
                    origin=origin,
                    reason=reason,
                    stands_for=(None if (t := interface[out_id]) is None else t.runtime_type_id()),
                )
                for out_id in region.outputs
            }
            skipped.append(label)
            self._emit(
                EngineEvent(
                    "node_skipped",
                    run_id,
                    label,
                    {"input": absent_input, "origin": origin, "reason": reason},
                )
            )
            return

        # Body preparation happens once per region, not per iteration: every
        # iteration sees the SAME elaborated interfaces (hazard H10).
        body_effective, body_diags = elaborate_graph(region.body, self._schemas_for(run_id))
        if has_errors(body_diags):  # pragma: no cover - validated before run
            raise region_error("region body failed elaboration")
        body_signatures = {nid: schema_signature(s) for nid, s in body_effective.items()}
        selected_outputs = {
            name: output
            for name, output in region.outputs.items()
            if needed_outputs is None or name in needed_outputs or output.mode == "state"
        }
        sources = [out.source for out in selected_outputs.values()]
        if region.continue_source is not None:
            sources.append(region.continue_source)
        if region.until_source is not None:
            sources.append(region.until_source)
        body_targets = sorted(
            {src.node_id for src in sources if src.node_id not in (PORTS_NODE_ID, SEEDS_NODE_ID)}
            | set(output_node_targets(region.body, self._schemas_for(run_id)))
        )
        body_requested: dict[str, list[str]] = {node_id: [] for node_id in body_targets}
        for source in sources:
            if source.node_id in body_requested:
                body_requested[source.node_id].append(source.output_id)
        body_order, body_deps = self._strong_plan(region.body, body_targets, body_effective)

        broadcast = {
            input_id: value
            for input_id, value in inputs.items()
            if input_id not in region.element_ports and input_id not in region.state_ports
        }
        state: dict[str, Value] = {p: inputs[p] for p in region.state_ports}

        # Binding sets. zip: one iteration per index, all element lists must
        # have equal length (loud error otherwise). broadcast: iterate to the
        # longest list, repeating each shorter list's final element. cross:
        # the cartesian product, deterministic in declared element-port order
        # with the last port varying fastest.
        bindings: list[dict[str, Value]] = []
        round_count = 0
        if region.element_ports:
            elements: dict[str, tuple[Value, ...]] = {}
            for port in region.element_ports:
                children = list_children(inputs[port])
                if children is None:
                    raise region_error(
                        f"element port '{port}' received a non-list value ({inputs[port].type_id})"
                    )
                elements[port] = children
            if region.binding == "zip":
                lengths = {port: len(ch) for port, ch in elements.items()}
                if len(set(lengths.values())) > 1:
                    raise region_error("These lists have different lengths.")
                count = next(iter(lengths.values()))
                bindings = [
                    {port: elements[port][i] for port in region.element_ports} for i in range(count)
                ]
            elif region.binding == "cross":
                bindings = [
                    dict(zip(region.element_ports, combo, strict=True))
                    for combo in itertools.product(*(elements[p] for p in region.element_ports))
                ]
            elif region.binding == "broadcast":
                lengths = {port: len(ch) for port, ch in elements.items()}
                count = max(lengths.values())
                empty_ports = [port for port, length in lengths.items() if length == 0]
                if empty_ports and count:
                    raise region_error(
                        "One list is empty, so there is no last item to repeat.",
                    )
                bindings = [
                    {
                        port: elements[port][min(i, lengths[port] - 1)]
                        for port in region.element_ports
                    }
                    for i in range(count)
                ]
            else:  # pragma: no cover - validation rejects this
                raise region_error(f"unknown binding mode {region.binding!r}")
            if (
                region.until_source is None
                and region.max_iterations is not None
                and len(bindings) > region.max_iterations
            ):
                raise region_error(
                    f"{len(bindings)} bindings exceed max_iterations={region.max_iterations}"
                )
            round_count = len(bindings)
        elif region.count_port is not None:
            count_value = inputs[region.count_port]
            count = count_value.resolve()
            if (
                count_value.type_id != CORE_INT
                or isinstance(count, bool)
                or not isinstance(count, int)
            ):
                raise region_error(
                    "The number of times must be a nonnegative whole number.", "bad-count"
                )
            if count < 0:
                raise region_error(
                    "The number of times must be a nonnegative whole number.", "bad-count"
                )
            if count == 0 and region.until_source is not None:
                raise region_error("Until needs a number of times of at least 1.", "bad-count")
            round_count = count

        self._emit(
            EngineEvent(
                "region_expanded",
                run_id,
                label,
                {
                    "kind": region.kind,
                    "binding": region.binding,
                    "iterations": (
                        None
                        if region.kind == "while" or region.until_source is not None
                        else round_count
                    ),
                },
            )
        )

        gathered: dict[str, list[Value]] = {
            out_id: []
            for out_id, out in selected_outputs.items()
            if out.mode in ("gather", "compact", "flatten")
        }
        last_values: dict[str, Value] = {}

        transient_cache_nodes: frozenset[str] = frozenset()
        if region.state_ports or region.kind == "while":
            varying_ports = set(region.state_ports) | {REGION_INDEX_PORT_ID}
            varying: set[str] = set()
            changed = True
            while changed:
                changed = False
                for body_nid, body_node in region.body.nodes.items():
                    if body_nid in varying:
                        continue
                    for raw_in in body_node.inputs.values():
                        if isinstance(raw_in, Link) and (
                            (raw_in.node_id == PORTS_NODE_ID and raw_in.output_id in varying_ports)
                            or raw_in.node_id == SEEDS_NODE_ID
                            or raw_in.node_id in varying
                        ):
                            varying.add(body_nid)
                            changed = True
                            break
            transient_cache_nodes = frozenset(varying)

        async def run_iteration(
            index: int,
            binding: Mapping[str, Value],
            iteration_state: Mapping[str, Value],
        ) -> dict[str, Mapping[str, Value]]:
            self._emit(EngineEvent("region_iteration_started", run_id, label, {"iteration": index}))
            body_ports = {**broadcast, **binding, **iteration_state}
            if REGION_INDEX_PORT_ID not in region.ports:
                index_type_id = REGION_INDEX_PORT_TYPE.runtime_type_id()
                assert index_type_id is not None
                body_ports[REGION_INDEX_PORT_ID] = self._registry.wrap(index_type_id, index)
            body_produced: dict[str, Mapping[str, Value]] = {PORTS_NODE_ID: body_ports}
            try:
                await self._execute_dag(
                    run_id,
                    region.body,
                    body_effective,
                    body_signatures,
                    body_order,
                    body_deps,
                    body_produced,
                    executed,
                    cached,
                    skipped,
                    pinned,
                    export_snapshot,
                    prefix=f"{label}[{index}]/",
                    targets=body_targets,
                    cache_enabled=cache_enabled and region.cache_policy == "reuse",
                    cache_scope=cache_scope,
                    run_cache_enabled=cache_enabled,
                    region_ports=region.ports,
                    round_numbers=(*round_numbers, index),
                    requested_outputs=body_requested,
                    transient_cache_nodes=transient_cache_nodes,
                )
            except BaseException as exc:
                self._emit(
                    EngineEvent(
                        "region_iteration_finished",
                        run_id,
                        label,
                        {
                            "iteration": index,
                            "status": "cancelled"
                            if isinstance(exc, asyncio.CancelledError)
                            else "failed",
                        },
                    )
                )
                body_produced.clear()
                body_ports.clear()
                raise
            self._emit(
                EngineEvent(
                    "region_iteration_finished",
                    run_id,
                    label,
                    {"iteration": index, "status": "completed"},
                )
            )
            return body_produced

        def source_value(body_produced: Mapping[str, Mapping[str, Value]], source: Link) -> Value:
            return body_produced[source.node_id][source.output_id]

        def collect(body_produced: Mapping[str, Mapping[str, Value]]) -> None:
            for out_id, out in selected_outputs.items():
                if out.mode in ("gather", "compact", "flatten"):
                    gathered[out_id].append(source_value(body_produced, out.source))
                elif out.mode == "last":
                    last_values[out_id] = source_value(body_produced, out.source)

        def advance_state(body_produced: Mapping[str, Mapping[str, Value]]) -> None:
            for out_id, out in region.outputs.items():
                if out.mode == "state":
                    try:
                        state[out_id] = project_record_value(
                            region.ports[out_id], source_value(body_produced, out.source)
                        )
                    except TypeError as exc:
                        raise region_error(f"state port '{out_id}': {exc}") from exc

        iterations_done = 0
        stopped_at_limit = False
        if region.kind == "map" or (
            region.kind == "repeat" and not region.state_ports and region.until_source is None
        ):
            # Independent iterations dispatch concurrently; admission lanes
            # still bound real resource use, and identical bindings coalesce
            # through single-flight. Gather order is index order regardless
            # of completion order.
            results: list[dict[str, Mapping[str, Value]] | None] = [None] * round_count
            map_slots = asyncio.Semaphore(32)

            async def map_step(index: int, binding: Mapping[str, Value]) -> None:
                async with map_slots:
                    results[index] = await run_iteration(index, binding, {})

            try:
                async with asyncio.TaskGroup() as tg:
                    for index in range(round_count):
                        binding = bindings[index] if region.element_ports else {}
                        tg.create_task(map_step(index, binding))
            except* ExecutionError as group:
                raise group.exceptions[0] from None
            for body_produced in results:
                assert body_produced is not None
                collect(body_produced)
                body_produced.clear()
            iterations_done = round_count
        elif region.kind == "fold":
            for index, binding in enumerate(bindings):
                body_produced = await run_iteration(index, binding, state)
                collect(body_produced)
                advance_state(body_produced)
                body_produced.clear()
            iterations_done = len(bindings)
        elif region.kind == "repeat":
            for index in range(round_count):
                body_produced = await run_iteration(
                    index, bindings[index] if region.element_ports else {}, state
                )
                try:
                    collect(body_produced)
                    advance_state(body_produced)
                    iterations_done += 1
                    if region.until_source is not None:
                        until_value = source_value(body_produced, region.until_source)
                        if is_absent(until_value):
                            continue
                        until = until_value.resolve()
                        if not isinstance(until, bool):
                            raise region_error("until source must produce a boolean")
                        if until:
                            break
                finally:
                    body_produced.clear()
            else:
                stopped_at_limit = region.until_source is not None and region.count_port is not None
        elif region.kind == "while":
            assert region.continue_source is not None
            assert region.max_iterations is not None
            while True:
                body_produced = {}
                cont_value = None
                cont = None
                try:
                    body_produced = await run_iteration(iterations_done, {}, state)
                    cont_value = source_value(body_produced, region.continue_source)
                    if is_absent(cont_value):
                        raise region_error("continue source produced no value (absent)")
                    cont = cont_value.resolve()
                    if not isinstance(cont, bool):
                        raise region_error(
                            f"continue source produced {type(cont).__name__}, expected a boolean"
                        )
                    collect(body_produced)
                    advance_state(body_produced)
                    iterations_done += 1
                    if not cont:
                        break
                    if iterations_done >= region.max_iterations:
                        raise region_error(
                            f"reached max_iterations={region.max_iterations} with continue "
                            "still true (infinite-loop guard)"
                        )
                except BaseException:
                    gathered.clear()
                    state.clear()
                    raise
                finally:
                    body_produced.clear()
                    cont_value = None
                    cont = None
        else:  # pragma: no cover - validation rejects this
            raise region_error(f"unknown region kind {region.kind!r}")

        # Repeat gather keeps absent round positions; compact omits them.
        # Other profiles and flatten keep whole-collection absence.
        outputs: dict[str, Value] = {}
        for out_id, out in selected_outputs.items():
            if out.mode == "state":
                outputs[out_id] = state[out_id]
                continue
            if out.mode == "last":
                if out_id in last_values:
                    outputs[out_id] = last_values[out_id]
                else:
                    output_type = interface[out_id]
                    outputs[out_id] = make_absent_value(
                        origin=f"{label}/{out_id}",
                        reason="region completed zero iterations",
                        stands_for=(None if output_type is None else output_type.runtime_type_id()),
                    )
                continue
            if out.mode not in ("gather", "compact", "flatten"):  # pragma: no cover
                raise region_error(f"output '{out_id}' has unknown mode {out.mode!r}")
            list_type = interface[out_id]
            list_runtime = None if list_type is None else list_type.runtime_type_id()
            if list_runtime is None:  # pragma: no cover - validation rejects this
                raise region_error(f"region output '{out_id}' has no runtime-resolvable type")
            element_type = parse_list_type_id(list_runtime)
            assert element_type is not None
            iteration_values = gathered[out_id]
            absent_child = next((c for c in iteration_values if is_absent(c)), None)
            keep_positions = region.kind == "repeat" and out.mode == "gather"
            if absent_child is not None and out.mode != "compact" and not keep_positions:
                outputs[out_id] = make_absent_value(
                    origin=str(absent_child.meta.get(ABSENT_ORIGIN_META_KEY, "")),
                    reason=str(absent_child.meta.get(ABSENT_REASON_META_KEY, "")),
                    stands_for=list_runtime,
                )
            else:
                collected_children: list[Value] = [
                    child for child in iteration_values if keep_positions or not is_absent(child)
                ]
                if keep_positions:
                    collected_children = [
                        make_absent_value(
                            origin=str(child.meta.get(ABSENT_ORIGIN_META_KEY, "")),
                            reason=str(child.meta.get(ABSENT_REASON_META_KEY, "")),
                            stands_for=element_type,
                        )
                        if is_absent(child) and not child.meta.get(ABSENT_STANDS_FOR_META_KEY)
                        else child
                        for child in collected_children
                    ]
                if out.mode == "flatten":
                    collected_children = []
                    for iteration_value in iteration_values:
                        iteration_children = list_children(iteration_value)
                        if iteration_children is None:  # pragma: no cover
                            raise region_error(
                                f"flatten output '{out_id}' received a non-list body value"
                            )
                        collected_children.extend(iteration_children)
                outputs[out_id] = make_list_value(element_type, collected_children)
        produced[node_id] = outputs
        self._emit(
            EngineEvent(
                "region_finished",
                run_id,
                label,
                {
                    "iterations": iterations_done,
                    "stoppedAtLimit": stopped_at_limit,
                    "outputs": output_summary(outputs, self._registry),
                    "unmadeOutputs": [name for name in region.outputs if name not in outputs],
                },
            )
        )

    @staticmethod
    def _strong_plan(
        graph: Graph, targets: Sequence[str], effective: Mapping[str, NodeSchema]
    ) -> tuple[list[str], dict[str, set[str]]]:
        """Initial closure and topo order with lazy links deferred."""

        def dependencies(node_id: str) -> set[str]:
            node = graph.nodes[node_id]
            if not isinstance(node, GraphNode):
                return {
                    value.node_id
                    for value in node.inputs.values()
                    if isinstance(value, Link) and value.node_id in graph.nodes
                }
            lazy = {spec.id for spec in effective[node_id].inputs if spec.lazy}
            return {
                value.node_id
                for name, value in node.inputs.items()
                if isinstance(value, Link) and name not in lazy and value.node_id in graph.nodes
            }

        needed: set[str] = set()
        stack = list(targets)
        while stack:
            node_id = stack.pop()
            if node_id in needed:
                continue
            needed.add(node_id)
            stack.extend(dependencies(node_id))
        deps = {node_id: dependencies(node_id) & needed for node_id in needed}
        remaining = {node_id: set(items) for node_id, items in deps.items()}
        order: list[str] = []
        while ready := sorted(
            node_id for node_id, items in remaining.items() if not items and node_id not in order
        ):
            node_id = ready[0]
            order.append(node_id)
            for items in remaining.values():
                items.discard(node_id)
        return order, deps

    @property
    def registry(self) -> TypeRegistry:
        """The engine's type registry - read-side consumers (the server's
        descriptor/rendition endpoints) share the same registrations that
        wrapped the values."""
        return self._registry

    @property
    def cache(self) -> CacheStore:
        """The engine's cache store, read-only by convention: the server's
        frozen-view value retrieval (DESIGN 3.5) looks up retained
        intermediate outputs by the cache keys engine events reported.
        Writing stays the engine's job."""
        return self._cache

    def resource_status(self) -> dict[str, dict[str, int]]:
        """Admission lanes and their occupancy - the engine's contribution to
        GET /memory/status (DESIGN 3.10). Lanes appear once first used."""
        status: dict[str, dict[str, int]] = {}
        for lane in self._resource_slots:
            capacity = self._resource_capacities.get(lane)
            if capacity is None:
                capacity = self._resource_capacities.get(lane.split(":", 1)[0], 1)
            status[lane] = {
                "executionCapacity": capacity,
                "executionInUse": self._lane_in_use.get(lane, 0),
            }
        return status

    async def compile_for_execution(
        self,
        graph: Graph,
        targets: Sequence[str],
        *,
        execution: ExecutionRuntime | None = None,
    ) -> CompiledGraph:
        """Compile and parent-validate a graph against one pinned runtime."""
        runtime = self._normalize_execution(
            self.pin_execution() if execution is None else execution
        )
        assert runtime.schemas is not None
        return await compile_graph(
            graph,
            targets,
            generation_key=runtime.extension_snapshot_digest,
            registry=runtime.graph_compiler_registry,
            transport=runtime.graph_compile_transport,
            schemas=runtime.schemas,
        )

    async def run(
        self,
        graph: Graph,
        targets: Sequence[str],
        *,
        requested_outputs: Mapping[str, Sequence[str]] | None = None,
        run_id: str | None = None,
        attempt_id: int = 1,
        execution: ExecutionRuntime | None = None,
        export_snapshot: ExportSnapshot | None = None,
        media_sources: Sequence[MediaSourceAuthority] = (),
        preview_policy: PreviewPolicy | None = None,
        attention_config: AttentionPolicyConfig | None = None,
        single_job_multi_gpu: SingleJobMultiGpuConfig | None = None,
        cache_enabled: bool = True,
        image_storage_float16: bool = False,
    ) -> RunResult:
        """Execute a raw graph, compiling once when this runtime declares compilers."""
        # Preserve legacy raw-run admission order: run-id errors precede a
        # host pin callback, even when the runtime ultimately has compilers.
        if run_id is not None and not run_id:
            raise ValueError("run_id must be a non-empty string")
        if type(attempt_id) is not int or attempt_id < 1:
            raise ValueError("attempt_id must be a positive integer")
        if type(cache_enabled) is not bool:
            raise ValueError("cache_enabled must be a boolean")
        if type(image_storage_float16) is not bool:
            raise ValueError("image_storage_float16 must be a boolean")
        run_id = run_id if run_id is not None else uuid.uuid4().hex[:12]
        if run_id in self._run_schemas or run_id in self._compiling_run_ids:
            raise ActiveRunIdError(f"run_id {run_id!r} is already active")
        runtime = (
            self.pin_execution() if execution is None else self._normalize_execution(execution)
        )
        graph = migrate_node_replacements(graph, runtime.schemas or self._schemas)
        graph = snapshot_graph(graph)
        targets = tuple(targets)
        requested_outputs = (
            None
            if requested_outputs is None
            else {node_id: tuple(ids) for node_id, ids in requested_outputs.items()}
        )
        if runtime.resolve_providers is not None:
            graph = runtime.resolve_providers(graph)
        if not runtime.graph_compiler_registry.contributions:
            return await self._run_graph(
                graph,
                targets,
                requested_outputs=requested_outputs,
                run_id=run_id,
                attempt_id=attempt_id,
                execution=runtime,
                export_snapshot=export_snapshot,
                media_sources=media_sources,
                preview_policy=preview_policy,
                attention_config=attention_config,
                single_job_multi_gpu=single_job_multi_gpu,
                cache_enabled=cache_enabled,
                image_storage_float16=image_storage_float16,
            )
        self._compiling_run_ids.add(run_id)
        try:
            compiled = await self.compile_for_execution(graph, targets, execution=runtime)
        finally:
            self._compiling_run_ids.remove(run_id)
        return await self.run_compiled(
            compiled,
            requested_outputs=requested_outputs,
            run_id=run_id,
            attempt_id=attempt_id,
            execution=runtime,
            export_snapshot=export_snapshot,
            media_sources=media_sources,
            preview_policy=preview_policy,
            attention_config=attention_config,
            single_job_multi_gpu=single_job_multi_gpu,
            cache_enabled=cache_enabled,
            image_storage_float16=image_storage_float16,
        )

    async def run_compiled(
        self,
        compiled: CompiledGraph,
        *,
        requested_outputs: Mapping[str, Sequence[str]] | None = None,
        run_id: str | None = None,
        attempt_id: int = 1,
        execution: ExecutionRuntime | None = None,
        export_snapshot: ExportSnapshot | None = None,
        media_sources: Sequence[MediaSourceAuthority] = (),
        preview_policy: PreviewPolicy | None = None,
        attention_config: AttentionPolicyConfig | None = None,
        single_job_multi_gpu: SingleJobMultiGpuConfig | None = None,
        cache_enabled: bool = True,
        image_storage_float16: bool = False,
    ) -> RunResult:
        """Execute a validated artifact without invoking graph compilation."""
        if type(attempt_id) is not int or attempt_id < 1:
            raise ValueError("attempt_id must be a positive integer")
        if type(cache_enabled) is not bool:
            raise ValueError("cache_enabled must be a boolean")
        if type(image_storage_float16) is not bool:
            raise ValueError("image_storage_float16 must be a boolean")
        runtime = (
            self.pin_execution() if execution is None else self._normalize_execution(execution)
        )
        if compiled.extension_snapshot_digest != runtime.extension_snapshot_digest:
            raise GraphCompileError(
                GRAPH_COMPILE_ERROR_GENERATION_MISMATCH,
                "compiled graph generation does not match the execution runtime",
            )
        return await self._run_graph(
            compiled.graph,
            compiled.targets,
            requested_outputs=requested_outputs,
            run_id=run_id,
            attempt_id=attempt_id,
            execution=runtime,
            export_snapshot=export_snapshot,
            media_sources=media_sources,
            preview_policy=preview_policy,
            attention_config=attention_config,
            single_job_multi_gpu=single_job_multi_gpu,
            cache_enabled=cache_enabled,
            image_storage_float16=image_storage_float16,
        )

    async def _run_graph(
        self,
        graph: Graph,
        targets: Sequence[str],
        *,
        requested_outputs: Mapping[str, Sequence[str]] | None = None,
        run_id: str | None = None,
        attempt_id: int = 1,
        execution: ExecutionRuntime | None = None,
        export_snapshot: ExportSnapshot | None = None,
        media_sources: Sequence[MediaSourceAuthority] = (),
        preview_policy: PreviewPolicy | None = None,
        attention_config: AttentionPolicyConfig | None = None,
        single_job_multi_gpu: SingleJobMultiGpuConfig | None = None,
        cache_enabled: bool = True,
        image_storage_float16: bool = False,
    ) -> RunResult:
        """Execute targets. run_id defaults to a fresh unique id; a caller
        that owns job identity (the server's queue) supplies its own so
        engine events correlate with the job without a side channel."""
        if run_id is not None and not run_id:
            raise ValueError("run_id must be a non-empty string")
        if type(attempt_id) is not int or attempt_id < 1:
            raise ValueError("attempt_id must be a positive integer")
        run_id = run_id if run_id is not None else uuid.uuid4().hex[:12]
        if run_id in self._run_schemas or run_id in self._compiling_run_ids:
            raise ActiveRunIdError(f"run_id {run_id!r} is already active")
        runtime = execution or self.pin_execution()
        # Every admission hook reads an immutable graph captured at run entry.
        graph = snapshot_graph(graph)
        if runtime.resolve_providers is not None:
            graph = runtime.resolve_providers(graph)
        # Run-scoped snapshot (hazard H10): a deep immutable copy of the
        # admission result. The caller may keep mutating its graph (dicts of
        # inputs/output members) while this coroutine is suspended at any
        # await; every consumer below - the elaboration pass, validation,
        # planning, input resolution, and invocations - reads ONLY this
        # snapshot, so a run's topology is fixed at entry and can never drift
        # mid-run.
        graph = snapshot_graph(graph)
        targets = tuple(targets)
        requested_outputs = (
            None
            if requested_outputs is None
            else {node_id: tuple(ids) for node_id, ids in requested_outputs.items()}
        )
        # Pin the schema mapping alongside the graph snapshot: every mid-run
        # lookup goes through _schemas_for(run_id), so a hot reload swapping
        # self._schemas mid-run changes nothing this run can see.
        schemas = runtime.schemas or self._schemas
        sources = tuple(media_sources)
        if any(type(source) is not MediaSourceAuthority for source in sources):
            raise ValueError("media_sources must contain MediaSourceAuthority values")
        if len({source.digest for source in sources}) != len(sources):
            raise ValueError("media_sources must have unique digests")
        if preview_policy is not None and type(preview_policy) is not PreviewPolicy:
            raise ValueError("preview_policy must be a PreviewPolicy")
        if attention_config is not None and type(attention_config) is not AttentionPolicyConfig:
            raise ValueError("attention_config must be an AttentionPolicyConfig")
        if (
            single_job_multi_gpu is not None
            and type(single_job_multi_gpu) is not SingleJobMultiGpuConfig
        ):
            raise ValueError("single_job_multi_gpu must be a SingleJobMultiGpuConfig")
        runtime_token = _execution_runtime.set(runtime)
        self._run_schemas[run_id] = schemas
        self._run_media_sources[run_id] = sources
        self._run_attempts[run_id] = attempt_id
        self._run_image_storage_float16[run_id] = image_storage_float16
        self._run_prepared_types[run_id] = set()
        self._run_prepare_locks[run_id] = asyncio.Lock()
        self._run_blocked_origins[run_id] = set()
        self._run_network_problems[run_id] = {}
        self._run_expansion_origins[run_id] = {}
        self._run_top_targets[run_id] = frozenset(targets)
        if preview_policy is not None:
            self._run_preview_policy[run_id] = preview_policy
        if attention_config is not None:
            self._run_attention_config[run_id] = attention_config
        if single_job_multi_gpu is not None:
            self._run_single_job_multi_gpu[run_id] = single_job_multi_gpu
        self._run_artifacts[run_id] = []
        run_context = contextlib.ExitStack()
        try:
            if runtime.run_context is not None:
                run_context.enter_context(runtime.run_context(run_id))
            # This run's nodes' results are shed after idle ones from now on.
            run_scope = getattr(self._cache, "run_scope", None)
            if callable(run_scope):
                identities = node_identities(graph)
                note = run_context.enter_context(
                    cast(
                        "AbstractContextManager[Callable[[str, CacheKey], None]]",
                        run_scope(identities.values()),
                    )
                )
                origins = self._run_expansion_origins[run_id]

                def note_use(label: str, key: CacheKey) -> None:
                    # Region iterations and expansion children count as the
                    # document node they come from.
                    node_id = top_level_node_id(origins.get(label, ("", label))[1])
                    note(identities.get(node_id, node_id), key)

                self._run_cache_use[run_id] = note_use
            # One elaboration pass per run (hazard H10): the SAME effective map
            # feeds validation, cache keys, and invocations, so what validation
            # approved is exactly what executes - no re-elaboration anywhere.
            effective, diagnostics = elaborate_graph(graph, schemas)
            # The registry supplies type names, equivalences, and coercion providers.
            diagnostics = diagnostics + validate(
                graph,
                schemas,
                targets,
                effective,
                known_types=runtime.known_types
                if runtime.known_types is not None
                else self._registry,
            )
            if has_errors(diagnostics):
                raise GraphValidationError(diagnostics)
            for node_id, output_ids in (requested_outputs or {}).items():
                if node_id not in targets:
                    raise ValueError("requested_outputs keys must be run targets")
                node = graph.nodes[node_id]
                declared = (
                    set(region_interface(node, schemas))
                    if isinstance(node, RegionNode)
                    else {output.id for output in effective[node_id].outputs}
                )
                if len(set(output_ids)) != len(output_ids) or not set(output_ids) <= declared:
                    raise ValueError(f"requested_outputs for {node_id!r} must be unique output ids")
            for diagnostic in diagnostics:
                if diagnostic.code == "rule-failed":
                    self._emit(
                        EngineEvent(
                            "node_event",
                            run_id,
                            diagnostic.node_id,
                            {
                                "name": "log",
                                "data": {"level": "warning", "message": diagnostic.message},
                            },
                        )
                    )
            await self._validate_admission(graph, effective)
            needed = reachable_from(graph, targets)

            def needs_full_precision_in_graph(
                target_graph: Graph,
                target_effective: Mapping[str, NodeSchema],
                node_id: str,
                spec: Input,
            ) -> bool:
                if not spec.preserve_precision:
                    return False
                if not spec.allow_rounding_when:
                    return True
                for setting, allowed in spec.allow_rounding_when.items():
                    declared = target_effective[node_id].input(setting)
                    if declared is None:
                        choices = dict(target_effective[node_id].slot_choices)
                        if setting not in choices or setting in target_graph.nodes[node_id].inputs:
                            return True
                        value = choices[setting]
                    else:
                        if declared.lazy or declared.secret:
                            return True
                        value = target_graph.nodes[node_id].inputs.get(setting, declared.default)
                    if not any(
                        type(value) is type(option) and value == option for option in allowed
                    ):
                        return True
                return False

            def region_precision_requirements(region_node: RegionNode) -> tuple[bool, bool]:
                """Return (has_dynamic_expansion, requires_full_precision) recursively."""
                body_eff, _ = elaborate_graph(region_node.body, schemas)
                requires_precision = False
                for body_nid, body_item in region_node.body.nodes.items():
                    if isinstance(body_item, RegionNode):
                        child_dynamic, child_precision = region_precision_requirements(body_item)
                        if child_dynamic:
                            return (True, True)
                        requires_precision = requires_precision or child_precision
                        continue
                    body_schema = body_eff[body_nid]
                    if body_schema.may_expand_graph:
                        return (True, True)
                    if any(item.lazy for item in body_schema.inputs) or any(
                        needs_full_precision_in_graph(region_node.body, body_eff, body_nid, spec)
                        for spec in body_schema.inputs
                    ):
                        requires_precision = True
                return (False, requires_precision)

            has_dynamic_expansion = False
            precision_roots: list[str] = []
            for node_id in needed:
                item = graph.nodes[node_id]
                if isinstance(item, RegionNode):
                    reg_dynamic, reg_precision = region_precision_requirements(item)
                    if reg_dynamic:
                        has_dynamic_expansion = True
                        break
                    if reg_precision:
                        precision_roots.append(node_id)
                elif effective[node_id].may_expand_graph:
                    has_dynamic_expansion = True
                    break
                else:
                    for spec in effective[node_id].inputs:
                        if (
                            needs_full_precision_in_graph(graph, effective, node_id, spec)
                            or any(inp.lazy for inp in effective[node_id].inputs)
                        ) and isinstance(link := item.inputs.get(spec.id), Link):
                            precision_roots.append(link.node_id)

            if has_dynamic_expansion:
                self._run_full_precision[run_id] = None
            else:
                self._run_full_precision[run_id] = frozenset(reachable_from(graph, precision_roots))
            signatures = {node_id: schema_signature(s) for node_id, s in effective.items()}

            # Validation above used every edge. Scheduling deliberately starts
            # with only the ordinary closure; demanded producers are added by
            # the worker-bound hook fixpoint.
            order, deps = self._strong_plan(graph, targets, effective)

            produced: dict[str, Mapping[str, Value]] = {}
            executed: list[str] = []  # completion order, not semantic
            cached: list[str] = []
            skipped: list[str] = []
            # Resource references this run holds (DESIGN 3.10): pinned as envelopes
            # enter `produced`, unpinned when the run ends. Between invocations a
            # reference lives only in these Python structures - the pin is what
            # makes it visible to a ram-lane release. RunResult outputs returned
            # to the caller are envelopes for display/serialization; a caller
            # that resolves a resource reference *after* the run must tolerate
            # recompute semantics (the resident may have been released).

            pinned: list[str] = []

            # The ready-set scheduler lives in _execute_dag (hazard H12): the
            # topological order is only the deterministic linearization for
            # events; execution follows the DAG, and regions recurse into the
            # same scheduler per iteration.
            try:
                await self._execute_dag(
                    run_id,
                    graph,
                    effective,
                    signatures,
                    order,
                    deps,
                    produced,
                    executed,
                    cached,
                    skipped,
                    pinned,
                    export_snapshot,
                    targets=targets,
                    cache_enabled=cache_enabled,
                    run_cache_enabled=cache_enabled,
                    requested_outputs=requested_outputs,
                )
                outputs = {t: produced[t] for t in targets}
                if not self._runtime().resident_results:
                    for target_outputs in outputs.values():
                        for target_val in target_outputs.values():
                            for leaf in iter_value_tree(target_val):
                                if (
                                    isinstance(leaf.payload, EncodedPayload)
                                    and leaf.payload.is_deferred_unmaterialized
                                ):
                                    await leaf.payload.materialize_async()
            finally:
                # Recursive scheduler closures can survive until cyclic GC.
                # Only RunResult, not a completed scheduler, owns the exports.
                produced.clear()
                if self._pins is not None:
                    for resource_id in pinned:
                        self._pins.unpin(resource_id)

            self._emit(
                EngineEvent(
                    "run_finished",
                    run_id,
                    detail={
                        "executed": len(executed),
                        "cached": len(cached),
                        "skipped": len(skipped),
                    },
                )
            )
            return RunResult(
                run_id=run_id,
                outputs=outputs,
                executed=tuple(executed),
                cached=tuple(cached),
                diagnostics=tuple(diagnostics)
                + tuple(
                    Diagnostic("warning", hint.code, hint.message, node_id)
                    for nodes in self._run_network_problems[run_id].values()
                    for node_id, hint in nodes.items()
                ),
                skipped=tuple(skipped),
                artifacts=tuple(self._run_artifacts[run_id]),
            )
        finally:
            self._run_schemas.pop(run_id, None)
            self._run_media_sources.pop(run_id, None)
            self._run_attempts.pop(run_id, None)
            self._run_preview_policy.pop(run_id, None)
            self._run_full_precision.pop(run_id, None)
            self._run_image_storage_float16.pop(run_id, None)
            self._run_attention_config.pop(run_id, None)
            self._run_single_job_multi_gpu.pop(run_id, None)
            artifacts = tuple(self._run_artifacts.pop(run_id, ()))
            self._run_prepared_types.pop(run_id, None)
            self._run_prepare_locks.pop(run_id, None)
            self._run_blocked_origins.pop(run_id, None)
            self._run_network_problems.pop(run_id, None)
            self._run_expansion_origins.pop(run_id, None)
            self._run_top_targets.pop(run_id, None)
            self._run_cache_use.pop(run_id, None)
            _execution_runtime.reset(runtime_token)
            try:
                try:
                    if runtime.on_artifacts is not None:
                        runtime.on_artifacts(artifacts)
                finally:
                    if runtime.run_finished is not None:
                        runtime.run_finished(run_id)
            finally:
                run_context.close()

    @property
    def extension_snapshot(self) -> ExtensionSnapshot:
        return self.pin_execution().extension_snapshot

    @property
    def extension_snapshot_digest(self) -> str:
        return self.pin_execution().extension_snapshot_digest
