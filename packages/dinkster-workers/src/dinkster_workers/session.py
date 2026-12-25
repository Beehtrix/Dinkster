"""BoundarySession: the engine side of one boundary conversation.

IsolatedWorker (a child process this engine launched) and RemoteWorker (a
service on another machine) speak the *same* protocol: hello, invoke/result,
cancel, shm/result acks, memory leases, the consumer relay, and the
two-phase ram-release gate. This class is that protocol, once - the workers
own only what genuinely differs: how the connection comes to exist and what
dying means (a subprocess to reap vs a socket to close).

The session begins on an already-authenticated (reader, writer) pair, reads
the peer's hello, and serves invocations until the stream ends. Everything
conservative about failure lives here: a resumable remote retains admitted
invocations only for its negotiated grace, every other dead peer fails pending
invocations with a NodeError, relay footprints collapse to zero, and a pending
release never claims bytes were freed.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import mmap
import os
import tempfile
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any, TypeVar, cast

from dinkster_assets import AssetError, AssetResolver, AssetVault, DeclaredAsset, resolver_from_env
from dinkster_assets.declared import use_produced_output_job
from dinkster_memory import (
    BudgetExceeded,
    MeasuredMemory,
    MemoryGovernor,
    ReportedTelemetry,
    ReservationRequest,
    ReservationService,
    ReservationTimeout,
)
from dinkster_protocol import (
    AdmissionInvocation,
    AdmissionResult,
    AttentionCapabilityEvidence,
    AttentionPolicyConfig,
    AttentionRouteToken,
    CompatGateDiagnostic,
    CompositionMode,
    ContributionSurfaceDescriptor,
    ExtensionScope,
    Invocation,
    InvocationEvent,
    InvocationResult,
    LazyStatusInvocation,
    LazyStatusResult,
    NodeError,
    OnInvocationEvent,
    SavedArtifact,
    SavedArtifactCandidate,
    attention_capability_evidence_from_wire,
    attention_route_token_from_wire,
    canonical_attention_route_token_bytes,
    derive_attention_route_token,
)
from dinkster_protocol.lookups import LOOKUP_ERRORS, LookupCallError, lookup_marks_from_wire
from dinkster_protocol.pack_functions import (
    PackFunctionAnswer,
    PackFunctionRefused,
    PackFunctionRequest,
    secret_arguments,
)
from dinkster_protocol.pack_surfaces import PackRoute, pack_surfaces_from_wire
from dinkster_schema import (
    NodeSchema,
    TypeExpr,
    combo_choices_json_bytes,
    schema_from_wire,
    schema_to_wire,
    validate_claim,
    validate_name,
)
from dinkster_schema.body import LookupMark
from dinkster_values import (
    IMAGE_DOCUMENT_TYPE,
    TRANSPORT_LOCAL_SHM,
    TRANSPORT_NETWORK_COMPACT,
    EncodedPayload,
    InvalidRenditionRequest,
    Rendition,
    RenditionUnavailable,
    TransportProfile,
    TypeRegistry,
    UnresolvablePayload,
    Value,
    default_encode,
    iter_value_tree,
    value_resource_ids,
)
from dinkster_values.model import DeferredBody

from .blobs import BlobTransfer, attribute_moved, await_file_operation
from .boundary import (
    PROTOCOL_VERSION,
    BoundaryError,
    TransferStat,
    ValueCodec,
    ValueStore,
    decode_result,
    decode_result_artifact_candidates,
    encode_invocation,
    error_from_wire,
    open_segment,
    read_frame,
    release_segment,
    write_frame,
)
from .devices import DeviceMap
from .diagnostics import BoundaryDiagnostic, DiagnosticListener, EdgeCost
from .lease import LeaseCapabilities
from .manifest import (
    GenerationProvider,
    VisionProvider,
    generation_providers_from_wire,
    vision_providers_from_wire,
)
from .pressure import PeerPressure
from .produced_assets import (
    DOCUMENT_RENDITION_MIME,
    ProducedAssetAuthority,
    image_document_sources,
    result_asset_digests,
    source_asset_files,
)
from .relay import MemoryRelay, RelayPools, ReleaseGuard, WorkerFullReleaseResult
from .reservations import ReservationPlanError, admit_requests, grant_for_worker, worker_requests
from .resume import InvocationKey
from .run_control import dispatch_run_control
from .staging import StageAsset, declared_assets_from_wire

ArtifactAuthority = Callable[
    [Sequence[SavedArtifactCandidate], str, int], tuple[SavedArtifact, ...]
]
SchemaReloadListener = Callable[[str, str], None]
_T = TypeVar("_T")


@dataclass(frozen=True)
class RenditionDeclaration:
    type_id: str
    kind: str
    mime: str
    default: bool
    version: str | None
    parameters: tuple[str, ...]
    defaults: Mapping[str, str] | None
    limits: Mapping[str, object] | None


def _renditions_from_hello(
    header: Mapping[str, Any], *, role: str, pack: str
) -> tuple[RenditionDeclaration, ...]:
    raw = header.get("renditions", [])
    if type(raw) is not list:
        raise RuntimeError(f"{role} '{pack}' hello carried malformed renditions")
    declarations: list[RenditionDeclaration] = []
    seen: set[tuple[str, str]] = set()
    for item in cast("list[object]", raw):
        if not isinstance(item, Mapping):
            raise RuntimeError(f"{role} '{pack}' hello carried malformed renditions")
        wire = cast("Mapping[str, object]", item)
        type_id = wire.get("typeId")
        kind = wire.get("kind")
        mime = wire.get("mime", "application/octet-stream")
        version = wire.get("version")
        parameters = wire.get("parameters", [])
        defaults = wire.get("defaults")
        limits = wire.get("limits")
        if (
            type(type_id) is not str
            or not type_id
            or type(kind) is not str
            or not kind
            or type(mime) is not str
            or not mime
            or type(wire.get("default")) is not bool
            or (version is not None and (type(version) is not str or not version))
            or type(parameters) is not list
            or any(type(name) is not str or not name for name in cast("list[object]", parameters))
            or len(set(cast("list[str]", parameters))) != len(cast("list[str]", parameters))
            or (defaults is not None and not isinstance(defaults, Mapping))
            or (limits is not None and not isinstance(limits, Mapping))
        ):
            raise RuntimeError(f"{role} '{pack}' hello carried malformed renditions")
        parsed_defaults = (
            None
            if defaults is None
            else {
                str(name): value
                for name, value in cast("Mapping[object, object]", defaults).items()
                if type(name) is str and type(value) is str
            }
        )
        if defaults is not None and len(parsed_defaults or {}) != len(
            cast("Mapping[object, object]", defaults)
        ):
            raise RuntimeError(f"{role} '{pack}' hello carried malformed rendition defaults")
        key = (type_id, kind)
        if key in seen:
            raise RuntimeError(f"{role} '{pack}' hello repeated rendition {type_id}:{kind}")
        seen.add(key)
        declarations.append(
            RenditionDeclaration(
                type_id=type_id,
                kind=kind,
                mime=mime,
                default=cast("bool", wire["default"]),
                version=version,
                parameters=tuple(cast("list[str]", parameters)),
                defaults=parsed_defaults,
                limits=(None if limits is None else dict(cast("Mapping[str, object]", limits))),
            )
        )
    return tuple(declarations)


def _retrieve_future_exception(task: asyncio.Future[_T]) -> None:
    if not task.cancelled():
        task.exception()


def _combo_choices_from_hello(
    header: Mapping[str, Any], *, role: str, pack: str
) -> dict[str, tuple[str, ...]]:
    """Parse the hello's optional ``comboChoices`` field strictly: the
    producing side is our own worker host (which already validated), so a
    malformed table means a miswired or incompatible peer - fail the
    handshake loudly, never serve a half-parsed choice list."""
    raw = header.get("comboChoices")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise RuntimeError(f"{role} '{pack}' hello carried a malformed comboChoices table")
    choices: dict[str, tuple[str, ...]] = {}
    for choice_id, values in cast("Mapping[Any, Any]", raw).items():
        if (
            not isinstance(choice_id, str)
            or not choice_id
            or validate_name(choice_id) is not None
            or not isinstance(values, Sequence)
            or isinstance(values, (str, bytes))
            or not all(isinstance(v, str) and v for v in cast("Sequence[Any]", values))
        ):
            raise RuntimeError(
                f"{role} '{pack}' hello carried a malformed comboChoices entry for {choice_id!r}"
            )
        parsed = tuple(cast("Sequence[str]", values))
        try:
            combo_choices_json_bytes(
                parsed,
                subject=f"{role} '{pack}' hello choice {choice_id!r}",
            )
        except ValueError as exc:
            raise RuntimeError(
                f"{role} '{pack}' hello carried a malformed comboChoices "
                f"entry for {choice_id!r}: {exc}"
            ) from exc
        choices[choice_id] = parsed
    return choices


def _lazy_choice_ids_from_hello(
    header: Mapping[str, Any], *, role: str, pack: str, static_ids: Collection[str]
) -> tuple[str, ...]:
    """Parse the hello's optional ``lazyChoiceIds`` field strictly, same
    posture as ``_combo_choices_from_hello``: ids only (values are fetched
    per request), grammar-valid, no duplicates, and disjoint from the same
    hello's static comboChoices - one id has exactly one evaluation mode."""
    raw = header.get("lazyChoiceIds")
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise RuntimeError(f"{role} '{pack}' hello carried a malformed lazyChoiceIds list")
    ids: list[str] = []
    seen: set[str] = set()
    for choice_id in cast("Sequence[Any]", raw):
        if not isinstance(choice_id, str) or not choice_id or validate_name(choice_id) is not None:
            raise RuntimeError(
                f"{role} '{pack}' hello carried a malformed lazyChoiceIds entry {choice_id!r}"
            )
        if choice_id in seen:
            raise RuntimeError(
                f"{role} '{pack}' hello carried duplicate lazyChoiceIds entry {choice_id!r}"
            )
        if choice_id in static_ids:
            raise RuntimeError(
                f"{role} '{pack}' hello announced {choice_id!r} as both a "
                "static comboChoices list and a lazy choice id"
            )
        seen.add(choice_id)
        ids.append(choice_id)
    return tuple(ids)


def _compat_skips_from_hello(
    header: Mapping[str, Any], *, role: str, pack: str
) -> dict[str, CompatGateDiagnostic]:
    """Parse the hello's optional classified compat skip mapping."""
    raw = header.get("compatSkips")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise RuntimeError(f"{role} '{pack}' hello carried a malformed compatSkips table")
    skips: dict[str, CompatGateDiagnostic] = {}
    for node_name, diagnostic_wire in cast("Mapping[Any, Any]", raw).items():
        if not isinstance(node_name, str) or not node_name:
            raise RuntimeError(
                f"{role} '{pack}' hello carried a malformed compatSkips entry for {node_name!r}"
            )
        try:
            diagnostic = CompatGateDiagnostic.from_wire(diagnostic_wire)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"{role} '{pack}' hello carried a malformed compatSkips "
                f"entry for {node_name!r}: {exc}"
            ) from exc
        if diagnostic.source_node != node_name:
            raise RuntimeError(
                f"{role} '{pack}' hello carried a malformed compatSkips "
                f"entry for {node_name!r}: sourceNode differs"
            )
        skips[node_name] = diagnostic
    return skips


def _body_arms_from_hello(
    header: Mapping[str, Any], *, role: str, pack: str
) -> dict[str, tuple[str, ...]] | None:
    raw = header.get("bodyArms")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise RuntimeError(f"{role} '{pack}' hello carried malformed bodyArms")
    arms: dict[str, tuple[str, ...]] = {}
    for arm, node_types in cast("Mapping[Any, Any]", raw).items():
        if (
            not isinstance(arm, str)
            or not isinstance(node_types, Sequence)
            or isinstance(node_types, (str, bytes))
            or not all(
                isinstance(node_type, str) and node_type
                for node_type in cast("Sequence[Any]", node_types)
            )
        ):
            raise RuntimeError(f"{role} '{pack}' hello carried malformed bodyArms entry {arm!r}")
        arms[arm] = tuple(cast("Sequence[str]", node_types))
    return arms


def _extension_contributions_from_hello(
    header: Mapping[str, Any], *, role: str, pack: str
) -> tuple[tuple[ExtensionScope, ContributionSurfaceDescriptor], ...]:
    raw = header.get("extensionContributions")
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise RuntimeError(f"{role} '{pack}' hello carried malformed extensionContributions")
    contributions: list[tuple[ExtensionScope, ContributionSurfaceDescriptor]] = []
    for item in cast("Sequence[object]", raw):
        if not isinstance(item, Mapping):
            raise RuntimeError(f"{role} '{pack}' hello carried malformed extension contribution")
        fields = cast("Mapping[object, object]", item)
        if not {"scope", "surfaceId", "mode"} <= set(fields) or set(fields) - {
            "scope",
            "surfaceId",
            "mode",
            "routes",
            "events",
        }:
            raise RuntimeError(
                f"{role} '{pack}' hello carried malformed extension contribution fields"
            )
        try:
            scope = ExtensionScope(fields["scope"])
            routes, events = pack_surfaces_from_wire(cast(Mapping[str, object], fields))
            descriptor = ContributionSurfaceDescriptor(
                surface_id=cast("str", fields["surfaceId"]),
                mode=CompositionMode(fields["mode"]),
                routes=routes,
                events=events,
            )
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"{role} '{pack}' hello carried malformed extension contribution: {exc}"
            ) from exc
        contributions.append((scope, descriptor))
    return tuple(contributions)


class WorkerDied(Exception):
    """The peer is gone; the caller decides what that means."""


class WorkerProtocolMismatch(RuntimeError):
    def __init__(self, message: str, protocol: object) -> None:
        super().__init__(message)
        self.protocol = protocol


class PackDeclarations:
    """Decode the portable subset shared by catalogs and worker announcements."""

    def __init__(
        self, declarations: Mapping[str, Any], *, role: str = "catalog", pack: str = "pack"
    ) -> None:
        self.declarations = dict(declarations)
        schemas_wire = declarations.get("schemas")
        if not isinstance(schemas_wire, dict):
            raise RuntimeError(f"{role} '{pack}' hello carried no schemas")
        self.schemas = {
            str(name): schema_from_wire(dict(cast("Mapping[str, Any]", schema)))
            for name, schema in cast("dict[str, Any]", schemas_wire).items()
        }
        if any(name != schema.node_type for name, schema in self.schemas.items()):
            raise ValueError("schema key does not match node type")
        self.combo_choices = _combo_choices_from_hello(declarations, role=role, pack=pack)
        self.lazy_choice_ids = _lazy_choice_ids_from_hello(
            declarations, static_ids=self.combo_choices, role=role, pack=pack
        )
        self.compat_skips = _compat_skips_from_hello(declarations, role=role, pack=pack)
        self.body_arms = _body_arms_from_hello(declarations, role=role, pack=pack)
        self.extension_contributions = _extension_contributions_from_hello(
            declarations, role=role, pack=pack
        )
        self.renditions = _renditions_from_hello(declarations, role=role, pack=pack)
        try:
            self.lookup_marks = lookup_marks_from_wire(declarations.get("lookups"))
        except ValueError as exc:
            raise RuntimeError(f"{role} '{pack}' carried malformed lookup marks: {exc}") from exc
        registered_types = declarations.get("registeredTypes", [])
        if not isinstance(registered_types, list) or any(
            not isinstance(tid, str) or TypeExpr.runtime_type_atom(tid) != tid
            for tid in cast("list[object]", registered_types)
        ):
            raise ValueError(f"{role} '{pack}' carried malformed registeredTypes")
        self.registered_types = tuple(cast("list[str]", registered_types))
        resident_types = declarations.get("residentTypes", [])
        if not isinstance(resident_types, list) or any(
            not isinstance(tid, str) or TypeExpr.runtime_type_atom(tid) != tid
            for tid in cast("list[object]", resident_types)
        ):
            raise ValueError(f"{role} '{pack}' carried malformed residentTypes")
        self.resident_types = tuple(cast("list[str]", resident_types))


class SessionWorker:
    """Transport-independent worker surfaces backed by a boundary session."""

    _session: BoundarySession

    @property
    def pack(self) -> str:
        return self._session.pack

    @property
    def alive(self) -> bool:
        return self._session.alive

    @property
    def secret_execution_available(self) -> bool | None:
        return self._session.secret_execution_available

    async def resolve_rendition(
        self,
        type_id: str,
        kind: str,
        metadata: Mapping[str, object],
        parameters: Mapping[str, str],
    ) -> tuple[str, Mapping[str, str]]:
        return await self._session.resolve_rendition(type_id, kind, metadata, parameters)

    async def resolve_rendition_mime(
        self, type_id: str, kind: str, metadata: Mapping[str, object]
    ) -> str:
        return await self._session.resolve_rendition_mime(type_id, kind, metadata)

    async def render_rendition(
        self, value: Value, kind: str, parameters: Mapping[str, str]
    ) -> Rendition:
        return await self._session.render_rendition(value, kind, parameters)

    @property
    def lazy_choice_ids(self) -> tuple[str, ...]:
        return self._session.lazy_choice_ids

    async def fetch_choices(self, choice_id: str) -> tuple[str, ...]:
        return await self._session.fetch_choices(choice_id)

    async def call_pack_route(
        self, route: PackRoute, data: Mapping[str, object]
    ) -> dict[str, object]:
        return await self._session.call_pack_route(route, data)

    async def call_lookup(self, function: str, args: Sequence[object]) -> object:
        return await self._session.call_lookup(function, args)

    @property
    def lookup_marks(self) -> Mapping[str, LookupMark]:
        return self._session.lookup_marks

    @property
    def compat_skips(self) -> Mapping[str, CompatGateDiagnostic]:
        return self._session.compat_skips

    @property
    def body_arms(self) -> Mapping[str, tuple[str, ...]] | None:
        return self._session.body_arms


class BoundarySession:
    """One protocol conversation with a worker peer, engine side."""

    def __init__(
        self,
        registry: TypeRegistry,
        *,
        role: str,
        pack: str,
        codec: ValueCodec,
        on_diagnostic: DiagnosticListener | None = None,
        reservations: ReservationService | None = None,
        device_map: DeviceMap | None = None,
        governor: MemoryGovernor | None = None,
        consumer_priority: int = 10,
        group_pools: RelayPools | None = None,
        release_guard: ReleaseGuard | None = None,
        telemetry: ReportedTelemetry | None = None,
        death_detail: Callable[[], str] | None = None,
        artifact_authority: ArtifactAuthority | None = None,
        produced_asset_source: AssetResolver | None = None,
        saved_preview_vault: AssetVault | None = None,
        on_schema_reload: SchemaReloadListener | None = None,
        resumable: bool = False,
        trusted_secret_channel: bool = False,
        allow_soft_handles: bool = True,
    ) -> None:
        self._registry = registry
        self._trusted_secret_channel = trusted_secret_channel
        self._allow_soft_handles = allow_soft_handles
        self._lease_capabilities = LeaseCapabilities()
        self._role = role
        # The handshake replaces _pack with the advertised pack, not the configured endpoint.
        self._worker_label = f"{role} '{pack}'"
        self._pack = pack
        self._codec = codec
        self._on_diagnostic = on_diagnostic
        self._death_detail = death_detail
        self._artifact_authority = artifact_authority
        vault_root = os.environ.get("DINKSTER_TEMPORARY_VAULT") or os.environ.get(
            "DINKSTER_ASSET_VAULT"
        )
        self._produced_assets = ProducedAssetAuthority(
            saved_preview_vault or (AssetVault(vault_root) if vault_root else None),
            produced_asset_source,
            resolver_from_env(),
            preview_vault=saved_preview_vault,
        )
        self._received_asset_pins: dict[str, object] = {}
        self._asset_adoptions: set[asyncio.Task[None]] = set()
        self._on_schema_reload = on_schema_reload
        self._resumable = resumable
        self._closing = False
        self._owner_epoch = 0
        self._resume_grace = 0.0
        self._resume_timeout_task: asyncio.Task[None] | None = None
        self._rebind_future: asyncio.Future[dict[str, Any]] | None = None
        self._rebinding = False
        self._invocation_keys: dict[str, InvocationKey] = {}
        self._last_event_sequences: dict[str, int] = {}
        self._cancelled_invocations: set[str] = set()
        self._accepted_invocations: dict[str, asyncio.Event] = {}
        self._received_results: set[str] = set()
        self._result_ack_ready: set[str] = set()
        self._result_acknowledgements: dict[str, asyncio.Future[None]] = {}
        self._result_ack_tasks: dict[str, asyncio.Task[None]] = {}
        self._resume_outbox: list[tuple[dict[str, object], list[bytes]]] = []
        self._lease_decisions: dict[tuple[str, str], dict[str, object]] = {}
        self._pending: dict[str, asyncio.Future[tuple[dict[str, Any], list[bytes]]]] = {}
        self._lazy_pending: dict[str, asyncio.Future[tuple[dict[str, Any], list[bytes]]]] = {}
        self._admission_pending: dict[str, asyncio.Future[tuple[dict[str, Any], list[bytes]]]] = {}
        self._conversion_pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._conversion_request_index = 0
        self._route_pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._route_request_index = 0
        self._function_pending: dict[str, asyncio.Future[tuple[dict[str, Any], list[bytes]]]] = {}
        self._function_secret_requests: dict[str, PackFunctionRequest] = {}
        self._function_progress: dict[str, Callable[[float, str], None]] = {}
        self._function_request_index = 0
        self._rendition_pending: dict[str, asyncio.Future[tuple[dict[str, Any], list[bytes]]]] = {}
        self._rendition_asset_pins: dict[str, object] = {}
        self._rendition_request_index = 0
        # Asset staging (declared assets on a remote daemon): request
        # futures for assetQuery/stageAssets replies, plus per-request
        # sinks for the daemon's stageEvent progress frames.
        self._staging_pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._staging_request_index = 0
        # Lazy choice fetches: request futures for choicesResult replies.
        # A future is popped by its awaiter's finally, so a reply landing
        # after a timeout finds nothing and is discarded.
        self._choices_pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._choices_request_index = 0
        self._machine_proof = False
        self._proof_pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._proof_request_index = 0
        self._soft_handles = False
        self._handle_pending: dict[str, asyncio.Future[DeferredBody]] = {}
        self._handle_request_index = 0
        # One entry per released descriptor: descriptors can share a handle.
        self._pending_handle_releases: list[str] = []
        self._handle_release_scheduled = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stage_event_sinks: dict[str, Callable[[dict[str, Any]], None]] = {}
        self._asset_staging = False
        self._declared_assets: tuple[DeclaredAsset, ...] = ()
        # Per-invocation event sinks: invocationEvent frames from the peer
        # are routed here by invocationId while the invocation is pending.
        # Events for an id with no sink (caller passed none, or the result
        # already landed) are dropped - they are chatter by contract.
        self._event_sinks: dict[str, OnInvocationEvent] = {}
        self._network_invocations: dict[str, Invocation] = {}
        # Invocations admitted before the current stream; a resumed stream
        # carries no secret authority of its own, so these get no values.
        self._secrets_closed: frozenset[str] = frozenset()
        self._machine_id: str | None = None
        self._lazy_secret_invocations: dict[str, LazyStatusInvocation] = {}
        self._run_controls: dict[str, Invocation] = {}
        self._run_control_requests: set[tuple[str, str]] = set()
        self._run_control_tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._run_control_replies: dict[tuple[str, str], tuple[dict[str, object], list[bytes]]] = {}
        # Memory leases (DESIGN 3.10): the peer names what it is about to
        # materialize; this side holds the governor-backed reservation until
        # the peer releases it. None means grant-without-accounting - the
        # unbudgeted posture, never a block.
        self._reservations = reservations
        self._leases: dict[
            tuple[str, str], tuple[asyncio.Task[None], asyncio.Future[Mapping[str, Any]]]
        ] = {}
        self._pressure: dict[str, PeerPressure] = {}
        # Device namespacing (see devices.py): the peer's "cuda:0" is
        # translated into the parent's namespace as facts cross the boundary
        # - output meta (lanes, budgets) and lease residency classes.
        self._device_map = device_map
        # Memory relay (relay.py): consumers the peer announces in hello
        # become governed proxies here, registered/unregistered with the
        # governor across this session's lifetime - the composing host cannot
        # forget to wire a pool it never sees. Worker consumers default to a
        # later shed priority than caches (register_shedder's convention:
        # caches shed before resource pools).
        self._governor = governor
        self._group_pools = group_pools
        self._pools = group_pools or (RelayPools(governor, consumer_priority) if governor else None)
        # The cross-process ram-release gate (relay.py): without it, ram
        # pressure on this worker's consumers is refused at the proxy. The
        # guard's pins must be the same registry the Engine pins run-held
        # envelopes into; invoke() also takes short handoff pins in it so a
        # result being decoded is never invisible to a concurrent release.
        self._release_guard = release_guard
        # Worker-reported measurements (reported.py): "measured" mappings
        # from hello/memoryReport/memoryReleaseResult frames land here,
        # DeviceMap-translated, keyed by this session. Informational only
        # - the governor reads them for status, never admission - and the
        # snapshot dies with the session (close AND read-loop death).
        self._telemetry = telemetry
        self._relay: MemoryRelay | None = None
        self._closed_relays: list[MemoryRelay] = []
        self._memory_consumers: dict[str, bool] | None = None
        self._sent_segments: dict[str, SharedMemory] = {}
        self._send_lock = asyncio.Lock()
        self._blob_store: ValueStore | None = None
        self._blob_transfer: BlobTransfer | None = None
        self._schemas: dict[str, NodeSchema] | None = None
        self._combo_choices: dict[str, tuple[str, ...]] = {}
        self._renditions: tuple[RenditionDeclaration, ...] = ()
        self._registered_types: tuple[str, ...] = ()
        self._resident_types: tuple[str, ...] = ()
        self._lazy_choice_ids: tuple[str, ...] = ()
        self._compat_skips: dict[str, CompatGateDiagnostic] = {}
        self._lookup_marks: dict[str, LookupMark] = {}
        self._body_arms: dict[str, tuple[str, ...]] | None = None
        self._record_namespaces: tuple[str, ...] | None = None
        self._vision_providers: tuple[VisionProvider, ...] | None = None
        self._generation_providers: tuple[GenerationProvider, ...] | None = None
        self._lazy_status = False
        self._image_storage_float16 = False
        self._convert_legacy_checkpoint = False
        self._schema_reload = False
        self._extension_contributions: tuple[
            tuple[ExtensionScope, ContributionSurfaceDescriptor], ...
        ] = ()
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._last_received = 0.0
        self._alive = False
        self._worker_protocol: int | None = None
        self._instance_token: str | None = None
        self._attention_capabilities: AttentionCapabilityEvidence | None = None
        self._attention_route_token: AttentionRouteToken | None = None

    @property
    def pack(self) -> str:
        return self._pack

    @property
    def alive(self) -> bool:
        return self._alive

    @property
    def secret_execution_available(self) -> bool | None:
        if self._worker_protocol is None:
            return None
        if self._worker_protocol < 15 or not self._trusted_secret_channel:
            return False
        if not self._alive or self._rebinding:
            return None
        return True

    def _secret_channel_unavailable(
        self,
        schema: NodeSchema,
        inputs: Mapping[str, Value],
        resolve_secret: Callable[[str], str | None] | None,
    ) -> bool:
        if self.secret_execution_available is True:
            return False
        for spec in schema.inputs:
            if not spec.secret:
                continue
            if spec.required:
                return True
            named = inputs.get(spec.id)
            if named is None:
                continue
            try:
                name = named.resolve()
                if name is None:
                    continue
                if (
                    type(name) is not str
                    or resolve_secret is None
                    or resolve_secret(name) is not None
                ):
                    return True
            except Exception:  # noqa: BLE001 - unavailable storage must fail closed
                return True
        return False

    @property
    def instance_token(self) -> str | None:
        """The peer's process-lifetime token from the hello handshake
        (``workerInstance``); None when the peer announced none. Matches
        the RESOURCE_OWNER_META_KEY the peer's resident codecs stamp, so
        owner tokens resolve to sessions. A token never survives the
        session: a restarted peer minted a new one."""
        return self._instance_token

    @property
    def device_map_wire(self) -> dict[str, object]:
        mapping = {} if self._device_map is None else dict(self._device_map.mapping)
        qualifier = None if self._device_map is None else self._device_map.qualifier
        return {"mapping": mapping, "qualifier": qualifier}

    async def full_release(
        self,
        request_id: str,
        worker_instance: str,
        *,
        release_guard: ReleaseGuard | None = None,
    ) -> WorkerFullReleaseResult:
        """Release every consumer declared by this exact worker lifetime."""
        if not self._alive or self._instance_token != worker_instance:
            raise WorkerDied()
        if self._memory_consumers is None or self._relay is None:
            raise RuntimeError("worker memory consumer declarations are unavailable")
        result = await self._relay.full_release(
            request_id, worker_instance, release_guard=release_guard
        )
        if result is None:
            raise WorkerDied()
        names = [str(item.get("consumer", "")) for item in result.consumers]
        if len(names) != len(set(names)) or set(names) != set(self._memory_consumers):
            raise WorkerDied()
        return result

    @property
    def attention_route_token(self) -> AttentionRouteToken | None:
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._attention_route_token

    @property
    def attention_capabilities(self) -> AttentionCapabilityEvidence | None:
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._attention_capabilities

    @property
    def schemas(self) -> Mapping[str, NodeSchema]:
        """The pack's node schemas, as announced by the hello handshake.
        Feed these to the Engine - this side never imports the pack."""
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._schemas

    @property
    def combo_choices(self) -> Mapping[str, tuple[str, ...]]:
        """The pack's combo choice lists (choice-list id -> values), as
        announced by the hello handshake; empty when the pack declares
        none. UI vocabulary for remote ComboWidget routes, never
        identity."""
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._combo_choices

    @property
    def renditions(self) -> tuple[RenditionDeclaration, ...]:
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._renditions

    @property
    def registered_types(self) -> tuple[str, ...]:
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._registered_types

    @property
    def resident_types(self) -> tuple[str, ...]:
        return self._resident_types

    @property
    def lease_capabilities(self) -> LeaseCapabilities:
        return self._lease_capabilities

    @property
    def lazy_choice_ids(self) -> tuple[str, ...]:
        """Choice-list ids whose values the pack computes per fetch (see
        ``fetch_choices``), announced by the hello handshake; disjoint from
        ``combo_choices`` by construction."""
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._lazy_choice_ids

    @property
    def lookup_marks(self) -> Mapping[str, LookupMark]:
        """The marks of the lookups this pack's schemas declare, by wire name."""
        return self._lookup_marks

    @property
    def compat_skips(self) -> Mapping[str, CompatGateDiagnostic]:
        """Classified compat translation skips announced at startup."""
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._compat_skips

    @property
    def body_arms(self) -> Mapping[str, tuple[str, ...]] | None:
        """Same-session body capabilities, or None for an older peer that
        omitted the capability entirely."""
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._body_arms

    @property
    def record_namespaces(self) -> tuple[str, ...] | None:
        """Record ownership claims, or None when the peer omitted them."""
        return self._record_namespaces

    @property
    def vision_providers(self) -> tuple[VisionProvider, ...] | None:
        """Provider declarations, or None when an older peer omitted them."""
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._vision_providers

    @property
    def generation_providers(self) -> tuple[GenerationProvider, ...] | None:
        """Provider declarations, or None when an older peer omitted them."""
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._generation_providers

    @property
    def asset_staging(self) -> bool:
        """Whether the peer's hello negotiated the asset staging frames
        (assetQuery/stageAssets/cancelStage). A peer that predates staging
        announces nothing and gets no staging frames."""
        return self._asset_staging

    @property
    def declared_assets(self) -> tuple[DeclaredAsset, ...]:
        """The peer pack's ``[[pack.assets]]`` declarations from the hello:
        the engine-side source of which digests a dispatched node type
        requires (each declaration's ``nodes``), since the declaring
        manifest lives on the peer."""
        return self._declared_assets

    @property
    def can_convert_legacy_checkpoint(self) -> bool:
        """Whether this peer advertised the optional conversion RPC."""
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._convert_legacy_checkpoint

    @property
    def extension_contributions(
        self,
    ) -> tuple[tuple[ExtensionScope, ContributionSurfaceDescriptor], ...]:
        """RPC-clean extension descriptors resolved inside the peer."""
        if self._schemas is None:
            raise RuntimeError("BoundarySession.begin() has not completed")
        return self._extension_contributions

    def enable_blob_transfer(self, store: ValueStore) -> None:
        """Attach the persistentCas blob transport - called only after both
        hellos advertised it, alongside the codec's enable_persistent_cas."""
        if self._blob_store is store and self._blob_transfer is not None:
            return
        if self._blob_transfer is not None:
            self._blob_transfer.close()
        self._blob_store = store
        self._reset_blob_transfer()

    def _reset_blob_transfer(self) -> None:
        if self._blob_store is None:
            self._blob_transfer = None
            return
        self._blob_transfer = BlobTransfer(
            self._blob_store,
            lambda header, blobs: self.send(header, blobs),
            closed_exc=WorkerDied,
            pin_owner=self,
        )

    async def begin(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        timeout: float,
        resuming: bool = False,
        owner_epoch: int = 0,
        resume_grace: float = 0.0,
        machine_id: str | None = None,
    ) -> dict[str, Any]:
        """Adopt an authenticated stream pair: read the peer's hello, wire
        the relay, start the read loop. Returns the raw hello header so a
        caller can validate negotiated fields (protocol, transports); on
        any failure the caller still owns close(). ``machine_id`` is this
        stream's authenticated peer identity, if any."""
        previous_instance = self._instance_token
        if self._resume_timeout_task is not None:
            timeout_task = self._resume_timeout_task
            self._resume_timeout_task = None
            timeout_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await timeout_task
        if resuming and (not self._resumable or self._alive or not self._invocation_keys):
            raise RuntimeError(f"{self._role} '{self._pack}' has no invocation state to resume")
        self._owner_epoch = owner_epoch
        self._resume_grace = resume_grace
        self._machine_id = machine_id
        if resuming:
            self._secrets_closed = frozenset(
                (
                    *self._network_invocations,
                    *self._lazy_secret_invocations,
                    *self._function_secret_requests,
                )
            )
        self._closing = False
        self._rebinding = resuming
        self._worker_protocol = None
        self._reader = reader
        self._writer = writer
        frame = await asyncio.wait_for(read_frame(reader), timeout)
        if frame is not None and frame[0].get("type") == "error":
            # The peer refused us and said why (busy, protocol mismatch):
            # surface its words, not a generic handshake failure.
            raise RuntimeError(
                f"{self._role} '{self._pack}' refused: {frame[0].get('message', 'no reason given')}"
            )
        if frame is None:
            # A hangup before hello, not a malformed one: connection-level,
            # so the caller can say what a silent close means on its
            # transport (the remote service hangs up on a bad token).
            raise ConnectionError(
                f"{self._role} '{self._pack}' closed the stream before the hello handshake"
            )
        if frame[0].get("type") != "hello":
            raise RuntimeError(f"{self._role} '{self._pack}' failed to start: no hello handshake")
        header, _ = frame
        protocol = header.get("protocol")
        self._worker_protocol = protocol if type(protocol) is int and protocol > 0 else None
        if type(protocol) is not int or protocol != PROTOCOL_VERSION:
            reason = (
                "; this worker cannot receive linked record declarations; update the worker"
                if protocol == 14
                else ""
            )
            raise WorkerProtocolMismatch(
                f"{self._role} '{self._pack}' protocol mismatch: "
                f"engine speaks {PROTOCOL_VERSION}, worker spoke {protocol!r}{reason}",
                protocol,
            )
        self._pack = str(header.get("pack", self._pack))
        self._image_storage_float16 = header.get("imageStorageFloat16") is True
        self._soft_handles = self._allow_soft_handles and (header.get("softHandles") is True)
        raw_packs = header.get("supportedPacks")
        supported_packs = (
            tuple(str(p) for p in cast("list[object]", raw_packs) if isinstance(p, str) and p)
            if isinstance(raw_packs, list)
            else (self._pack,)
        )
        raw_gpus = header.get("gpuCount", 1)
        gpu_count = int(raw_gpus) if type(raw_gpus) is int and raw_gpus >= 0 else 1
        raw_vram = header.get("vramBytes", 0)
        vram_bytes = int(raw_vram) if type(raw_vram) is int and raw_vram >= 0 else 0
        raw_gpu_class = header.get("gpuClass", "")
        gpu_class = raw_gpu_class if isinstance(raw_gpu_class, str) else ""
        self._lease_capabilities = LeaseCapabilities(
            gpu_count=gpu_count,
            vram_bytes=vram_bytes,
            supported_packs=supported_packs,
            gpu_class=gpu_class,
        )
        declarations = PackDeclarations(header, role=self._role, pack=self._pack)
        self._schemas = declarations.schemas
        self._combo_choices = declarations.combo_choices
        self._renditions = declarations.renditions
        self._registered_types = declarations.registered_types
        self._resident_types = declarations.resident_types
        self._lazy_choice_ids = declarations.lazy_choice_ids
        self._compat_skips = declarations.compat_skips
        self._lookup_marks = declarations.lookup_marks
        self._body_arms = declarations.body_arms
        claims = header.get("recordNamespaces", [])
        if not isinstance(claims, list) or any(
            not isinstance(claim, str) or validate_claim(claim) is not None
            for claim in cast("list[object]", claims)
        ):
            raise RuntimeError(f"{self._role} '{self._pack}' carried malformed recordNamespaces")
        self._record_namespaces = (
            tuple(cast("list[str]", claims)) if "recordNamespaces" in header else None
        )
        self._vision_providers = None
        if "visionProviders" in header:
            try:
                self._vision_providers = vision_providers_from_wire(header["visionProviders"])
            except ValueError as exc:
                raise RuntimeError(
                    f"{self._role} '{self._pack}' hello carried malformed visionProviders: {exc}"
                ) from exc
        self._generation_providers = None
        if "generationProviders" in header:
            try:
                self._generation_providers = generation_providers_from_wire(
                    header["generationProviders"]
                )
            except ValueError as exc:
                raise RuntimeError(
                    f"{self._role} '{self._pack}' hello carried malformed generationProviders: "
                    f"{exc}"
                ) from exc
        self._lazy_status = header.get("lazyStatus") is True
        self._convert_legacy_checkpoint = header.get("convertLegacyCheckpoint") is True
        self._schema_reload = header.get("schemaReload") is True
        self._asset_staging = header.get("assetStaging") is True
        self._machine_proof = header.get("machineProof") is True
        declared_raw = header.get("declaredAssets")
        if declared_raw is not None:
            try:
                self._declared_assets = declared_assets_from_wire(declared_raw)
            except AssetError as exc:
                raise RuntimeError(
                    f"{self._role} '{self._pack}' hello carried malformed declaredAssets: {exc}"
                ) from exc
        self._extension_contributions = declarations.extension_contributions
        if "attentionRouteToken" in header:
            try:
                self._attention_route_token = attention_route_token_from_wire(
                    header["attentionRouteToken"]
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"{self._role} '{self._pack}' hello carried malformed "
                    f"attentionRouteToken: {exc}"
                ) from exc
        if "attentionCapabilities" in header:
            try:
                self._attention_capabilities = attention_capability_evidence_from_wire(
                    header["attentionCapabilities"]
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"{self._role} '{self._pack}' hello carried malformed "
                    f"attentionCapabilities: {exc}"
                ) from exc
            if self._attention_route_token is None:
                raise RuntimeError(
                    f"{self._role} '{self._pack}' hello carried attentionCapabilities "
                    "without attentionRouteToken"
                )
            try:
                expected_token = derive_attention_route_token(
                    self._attention_capabilities,
                    AttentionPolicyConfig(
                        self._attention_route_token.requested_policy,
                        self._attention_route_token.requested_role_policies,
                    ),
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"{self._role} '{self._pack}' hello carried inconsistent "
                    f"attentionCapabilities: {exc}"
                ) from exc
            if canonical_attention_route_token_bytes(
                expected_token
            ) != canonical_attention_route_token_bytes(self._attention_route_token):
                raise RuntimeError(
                    f"{self._role} '{self._pack}' hello carried attentionCapabilities "
                    "inconsistent with attentionRouteToken"
                )
        # The peer's process-lifetime token (optional: a remote peer may
        # predate it). Malformed is treated as absent, never coerced -
        # dispatch enrollment requires a real token and refuses without one.
        instance = header.get("workerInstance")
        self._instance_token = instance if isinstance(instance, str) and instance else None
        self._loop = asyncio.get_running_loop()
        self._codec.set_transport_profile(
            TRANSPORT_LOCAL_SHM if self._codec.uses_shm else TRANSPORT_NETWORK_COMPACT
        )
        self._codec.configure_peer_handles(
            self._instance_token,
            supported=self._soft_handles,
            materializer=self._materialize_owned_handle,
            releaser=self._queue_handle_release,
        )
        if resuming and self._instance_token != previous_instance:
            raise RuntimeError(f"{self._role} '{self._pack}' daemon identity changed during resume")
        self._wire_relay(header)
        self._apply_measured(header)
        self._alive = True
        self._reader_task = asyncio.create_task(self._read_loop())
        if self._relay is not None and self._governor is not None:
            # Tell the peer which residency classes the governor accounts
            # (translated into the peer's namespace; classes the peer
            # cannot see are dropped, not guessed), so even a consumer
            # without the detail contract reports honest footprints.
            devices = [
                child_device
                for device in sorted(self._governor.status())
                if (child_device := self._relay.to_child_residency(device)) is not None
            ]
            with contextlib.suppress(WorkerDied):
                await self.send({"type": "memoryDevices", "devices": devices}, [])
        return header

    async def rebind(self) -> None:
        """Rebind admitted invocations to this session's new physical stream."""
        if not self._resumable or not self._alive:
            raise RuntimeError(f"{self._role} '{self._pack}' cannot rebind")
        rebind_future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._rebind_future = rebind_future
        entries = [
            {
                **key.to_wire(),
                "lastEventSeq": self._last_event_sequences.get(invocation_id, 0),
                "cancelled": invocation_id in self._cancelled_invocations,
            }
            for invocation_id, key in self._invocation_keys.items()
        ]
        try:
            await self.send(
                {
                    "type": "rebind",
                    "ownerEpoch": self._owner_epoch,
                    "invocations": entries,
                },
                [],
            )
            response = await rebind_future
        finally:
            self._rebind_future = None
        response_epoch = response.get("ownerEpoch")
        if type(response_epoch) is not int or response_epoch != self._owner_epoch:
            raise BoundaryError("rebind result owner epoch is stale")
        raw_statuses = response.get("invocations")
        if not isinstance(raw_statuses, list):
            raise BoundaryError("rebind result invocations must be a list")
        expected_keys = set(self._invocation_keys.values())
        seen: set[InvocationKey] = set()
        for raw in cast("list[object]", raw_statuses):
            if not isinstance(raw, Mapping):
                raise BoundaryError("rebind result invocation must be an object")
            status_entry = cast("Mapping[str, object]", raw)
            if set(status_entry) != {"jobRef", "attemptId", "invocationId", "status"}:
                raise BoundaryError("rebind result invocation has invalid fields")
            key = InvocationKey.from_header(status_entry)
            status = status_entry.get("status")
            if status not in ("running", "completed", "missing", "cancelled") or key in seen:
                raise BoundaryError("rebind result invocation state is malformed")
            seen.add(key)
            expected = self._invocation_keys.get(key.invocation_id)
            if expected != key:
                raise BoundaryError("rebind result names an unknown invocation")
            if status in ("missing", "cancelled"):
                pending_future = self._pending.pop(key.invocation_id, None)
                acknowledgement = self._result_acknowledgements.get(key.invocation_id)
                if status == "missing" and key.invocation_id in self._received_results:
                    if acknowledgement is not None and not acknowledgement.done():
                        acknowledgement.set_result(None)
                elif pending_future is not None and not pending_future.done():
                    if status == "cancelled":
                        pending_future.cancel()
                    else:
                        pending_future.set_exception(WorkerDied())
                self._release_invocation_leases(key.invocation_id)
                self._forget_invocation(key.invocation_id)
        if seen != expected_keys:
            raise BoundaryError("rebind result omitted invocation state")
        outbox, self._resume_outbox = self._resume_outbox, []
        self._rebinding = False
        for header, blobs in outbox:
            await self.send(header, blobs)

    def _forget_invocation(self, invocation_id: str) -> None:
        self._release_asset_pin(invocation_id)
        self._invocation_keys.pop(invocation_id, None)
        self._last_event_sequences.pop(invocation_id, None)
        self._cancelled_invocations.discard(invocation_id)
        self._accepted_invocations.pop(invocation_id, None)
        self._received_results.discard(invocation_id)
        self._result_ack_ready.discard(invocation_id)
        self._result_acknowledgements.pop(invocation_id, None)
        task = self._result_ack_tasks.pop(invocation_id, None)
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        self._event_sinks.pop(invocation_id, None)

    def _release_asset_pin(self, invocation_id: str) -> None:
        owner = self._received_asset_pins.pop(invocation_id, None)
        if owner is not None and self._blob_store is not None:
            self._blob_store.unpin(owner)

    async def _confirm_result_acknowledgement(self, key: InvocationKey) -> None:
        acknowledgement = self._result_acknowledgements.get(key.invocation_id)
        if acknowledgement is None:
            raise BoundaryError("result acknowledgement has no invocation state")
        self._result_ack_ready.add(key.invocation_id)
        with contextlib.suppress(WorkerDied):
            await self.send({"type": "resultAck", **key.to_wire()}, [])
        await asyncio.shield(acknowledgement)

    async def _cancel_invocation(self, key: InvocationKey) -> None:
        self._release_asset_pin(key.invocation_id)
        if self._resumable:
            self._cancelled_invocations.add(key.invocation_id)
        else:
            self._pending.pop(key.invocation_id, None)
        with contextlib.suppress(Exception):
            await self.send({"type": "cancel", **key.to_wire()}, [])

    def _resend_result_acknowledgement(self, key: InvocationKey) -> None:
        current = self._result_ack_tasks.get(key.invocation_id)
        if current is not None and not current.done():
            return

        async def resend() -> None:
            try:
                await self.send({"type": "resultAck", **key.to_wire()}, [])
            except WorkerDied:
                pass

        task = asyncio.create_task(resend())
        self._result_ack_tasks[key.invocation_id] = task
        task.add_done_callback(_retrieve_future_exception)

    def _apply_report(self, header: Mapping[str, Any]) -> None:
        consumers = header.get("consumers")
        if self._relay is not None and isinstance(consumers, dict):
            self._relay.apply_report(cast("dict[str, Any]", consumers))
        self._apply_measured(header)

    def _apply_measured(self, header: Mapping[str, Any]) -> None:
        """Land a frame's optional ``measured`` mapping in the telemetry
        store, translated into the parent's device namespace. Tolerant by
        contract: a remote peer's malformed entry is dropped, never a dead
        session - measurements are observability, not protocol."""
        if self._telemetry is None:
            return
        raw = header.get("measured")
        if not isinstance(raw, Mapping):
            return
        parsed: dict[str, MeasuredMemory] = {}
        for device, body in cast("Mapping[Any, Any]", raw).items():
            if not isinstance(device, str) or not device:
                continue
            measured = MeasuredMemory.from_wire(body)
            if measured is None:
                continue
            key = self._device_map.residency(device) if self._device_map is not None else device
            parsed[key] = measured
        self._telemetry.update(self, parsed)

    def _wire_relay(self, hello: Mapping[str, Any]) -> None:
        consumers_wire = hello.get("memoryConsumers")
        if not isinstance(consumers_wire, Mapping):
            return
        declared: dict[str, bool] = {}
        for name, info in cast("Mapping[object, object]", consumers_wire).items():
            if not isinstance(name, str) or not name or not isinstance(info, Mapping):
                return
            declared[name] = cast("Mapping[str, Any]", info).get("fullRelease") is True
        self._memory_consumers = declared
        self._relay = MemoryRelay(
            lambda header: self.send(header, []),
            self._device_map,
            release_guard=self._release_guard,
            pools=self._pools,
        )
        for name, info in cast("Mapping[str, Mapping[str, Any]]", consumers_wire).items():
            detailed = bool(info.get("details"))
            pool = info.get("pool") if self._group_pools is not None else None
            self._relay.register(self._pack, name, detailed=detailed, pool=pool)

    async def prepare(self, node_types: Sequence[str]) -> None:
        schemas = self.schemas
        missing = [t for t in node_types if t not in schemas]
        if missing:
            raise KeyError(f"worker has no implementation for: {', '.join(missing)}")

    async def convert_legacy_checkpoint(
        self, path: Path, logical_name: str
    ) -> tuple[str, str | None] | None:
        """Ask a capable peer to publish the deterministic converted sidecar."""
        if not self._convert_legacy_checkpoint:
            return None
        if not self._alive:
            raise WorkerDied()
        request_id = f"legacy-{self._conversion_request_index}"
        self._conversion_request_index += 1
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._conversion_pending[request_id] = future
        try:
            await self.send(
                {
                    "type": "convertLegacyCheckpoint",
                    "requestId": request_id,
                    "sourcePath": str(path),
                    "logicalName": logical_name,
                },
                [],
            )
            reply = await future
        finally:
            self._conversion_pending.pop(request_id, None)
        status = reply.get("status")
        error = reply.get("error")
        if status == "success":
            return "success", None
        if status == "refused" and isinstance(error, str) and error:
            return "refused", error
        if status == "error" and isinstance(error, str) and error:
            raise RuntimeError(error)
        raise RuntimeError("legacy checkpoint conversion result is malformed")

    async def call_pack_route(
        self, route: PackRoute, data: Mapping[str, object]
    ) -> dict[str, object]:
        if not self._alive:
            raise WorkerDied()
        request_id = f"route-{self._route_request_index}"
        self._route_request_index += 1
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._route_pending[request_id] = future
        try:
            await self.send(
                {
                    "type": "packRoute",
                    "requestId": request_id,
                    "route": route.to_wire(),
                    "data": route.request.validate(data),
                },
                [],
            )
            reply = await future
            if reply.get("error"):
                raise RuntimeError("pack-route-failed")
            return route.response.validate(reply.get("data"))
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await self.send({"type": "cancelPackRoute", "requestId": request_id}, [])
            raise
        finally:
            self._route_pending.pop(request_id, None)

    async def call_pack_function(
        self, request: PackFunctionRequest, on_progress: Callable[[float, str], None]
    ) -> PackFunctionAnswer:
        """Run a node's declared pack function in this worker; cancelling tells the function."""
        if (
            secret_arguments(self.schemas.get(request.node_type), request)
            and self.secret_execution_available is not True
        ):
            raise PackFunctionRefused(
                "secret-channel-unavailable", "This worker does not support secret execution"
            )
        if not self._alive:
            raise WorkerDied()
        request_id = f"function-{self._function_request_index}"
        self._function_request_index += 1
        future: asyncio.Future[tuple[dict[str, Any], list[bytes]]] = (
            asyncio.get_running_loop().create_future()
        )
        self._function_pending[request_id] = future
        self._function_secret_requests[request_id] = request
        self._function_progress[request_id] = on_progress
        try:
            await self.send(
                {"type": "packFunction", "requestId": request_id, "call": request.to_wire()}, []
            )
            reply, blobs = await future
            return PackFunctionAnswer.from_reply(reply, blobs, request)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await self.send({"type": "cancelPackFunction", "requestId": request_id}, [])
            raise
        finally:
            self._function_pending.pop(request_id, None)
            self._function_secret_requests.pop(request_id, None)
            self._function_progress.pop(request_id, None)

    async def call_lookup(self, function: str, args: Sequence[object]) -> object:
        """Ask this worker for one declared lookup's answer.

        Raises ``LookupCallError`` with the worker's code when the call ends
        without an answer; cancelling the caller cancels the call."""
        if not self._alive:
            raise WorkerDied()
        request_id = f"lookup-{self._route_request_index}"
        self._route_request_index += 1
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._route_pending[request_id] = future
        try:
            await self.send(
                {
                    "type": "lookup",
                    "requestId": request_id,
                    "function": function,
                    "args": list(args),
                },
                [],
            )
            reply = await future
            error = reply.get("error")
            if error is not None:
                code = (
                    error if isinstance(error, str) and error in LOOKUP_ERRORS else "lookup-failed"
                )
                raise LookupCallError(code)
            if "answer" not in reply:
                raise LookupCallError("lookup-wrong-shape", "the worker sent no answer")
            return reply["answer"]
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await self.send({"type": "cancelLookup", "requestId": request_id}, [])
            raise
        finally:
            self._route_pending.pop(request_id, None)

    async def resolve_rendition(
        self,
        type_id: str,
        kind: str,
        metadata: Mapping[str, object],
        parameters: Mapping[str, str],
    ) -> tuple[str, Mapping[str, str]]:
        reply, _ = await self._call_rendition(
            "resolveRendition",
            kind,
            {
                "typeId": type_id,
                "metaBlob": 0,
                "parameters": dict(parameters),
                "normalize": True,
            },
            [default_encode(dict(metadata))],
        )
        self._raise_rendition_error(reply)
        mime = reply.get("mime")
        normalized = reply.get("parameters")
        if type(mime) is not str or not mime or not isinstance(normalized, Mapping):
            raise BoundaryError("worker returned malformed rendition resolution")
        parsed = {
            str(name): value
            for name, value in cast("Mapping[object, object]", normalized).items()
            if type(name) is str and type(value) is str
        }
        if len(parsed) != len(cast("Mapping[object, object]", normalized)):
            raise BoundaryError("worker returned malformed rendition parameters")
        return mime, parsed

    async def resolve_rendition_mime(
        self, type_id: str, kind: str, metadata: Mapping[str, object]
    ) -> str:
        reply, _ = await self._call_rendition(
            "resolveRendition",
            kind,
            {"typeId": type_id, "metaBlob": 0, "parameters": {}, "normalize": False},
            [default_encode(dict(metadata))],
        )
        self._raise_rendition_error(reply)
        mime = reply.get("mime")
        if type(mime) is not str or not mime:
            raise BoundaryError("worker returned malformed rendition MIME")
        return mime

    def _queue_handle_release(self, owner: str, handle_id: str) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def schedule() -> None:
            if not self._alive or self._instance_token != owner:
                return
            self._pending_handle_releases.append(handle_id)
            if not self._handle_release_scheduled:
                self._handle_release_scheduled = True
                task = asyncio.create_task(self._flush_handle_releases())
                task.add_done_callback(_retrieve_future_exception)

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            schedule()
        else:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(schedule)

    async def _flush_handle_releases(self) -> None:
        await asyncio.sleep(0)
        self._handle_release_scheduled = False
        if not self._pending_handle_releases or not self._alive:
            self._pending_handle_releases.clear()
            return
        batch = list(self._pending_handle_releases)
        self._pending_handle_releases.clear()
        with contextlib.suppress(Exception):
            await self.send({"type": "releaseHandles", "handleIds": batch}, [])

    async def _materialize_owned_handle(
        self,
        owner: str,
        handle_id: str,
        profile: TransportProfile,
    ) -> DeferredBody:
        if not self._alive or self._instance_token != owner:
            raise UnresolvablePayload(
                f"worker owning soft-resident handle {handle_id!r} is no longer running"
            )
        request_id = f"handle-{self._handle_request_index}"
        self._handle_request_index += 1
        future: asyncio.Future[DeferredBody] = asyncio.get_running_loop().create_future()
        self._handle_pending[request_id] = future
        effective_profile: TransportProfile = (
            TRANSPORT_NETWORK_COMPACT
            if not self._codec.uses_shm or profile == TRANSPORT_NETWORK_COMPACT
            else TRANSPORT_LOCAL_SHM
        )
        try:
            await self.send(
                {
                    "type": "materializeHandle",
                    "requestId": request_id,
                    "handleId": handle_id,
                    "profile": effective_profile,
                },
                [],
            )
            return await future
        except WorkerDied as exc:
            raise UnresolvablePayload(
                f"worker died while materializing handle {handle_id!r}"
            ) from exc
        finally:
            self._handle_pending.pop(request_id, None)

    async def _deliver_handle(self, header: Mapping[str, Any], blobs: list[bytes]) -> None:
        # Keep the completed future out of the long-lived reader frame: its
        # result pins the snapshot until the future itself goes away.
        pending = self._handle_pending.get(str(header.get("requestId")))
        if pending is not None and not pending.done():
            try:
                if header.get("transport") == "shm":
                    body = await asyncio.to_thread(self._handle_body, header, blobs)
                else:
                    body = self._handle_body(header, blobs)
            except Exception as exc:
                if not pending.done():
                    pending.set_exception(exc)
            else:
                if not pending.done():
                    pending.set_result(body)

    def _handle_body(self, reply: Mapping[str, Any], blobs: list[bytes]) -> DeferredBody:
        if (err := reply.get("error")) is not None:
            raise UnresolvablePayload(f"failed to materialize handle: {err}")
        transport = reply.get("transport")
        if transport == "shm":
            if not self._codec.uses_shm:
                raise BoundaryError("shared memory is not available on this connection")
            seg_name = str(reply.get("segment", ""))
            raw_size = reply.get("size")
            if not seg_name or type(raw_size) is not int or raw_size <= 0:
                raise BoundaryError("malformed shm handleMaterialized reply")
            segment, view = open_segment(seg_name, raw_size)
            try:
                # The producer can still write its mapping after ACK. Freeze
                # a private snapshot and close its only writer before validation.
                with tempfile.TemporaryFile() as snapshot:
                    snapshot.write(view[:raw_size])
                    snapshot.flush()
                    return mmap.mmap(snapshot.fileno(), raw_size, access=mmap.ACCESS_READ)
            finally:
                view.release()
                segment.close()
        if transport == "inline":
            blob_idx = reply.get("blob")
            if type(blob_idx) is not int or not 0 <= blob_idx < len(blobs):
                raise BoundaryError("malformed inline handleMaterialized reply")
            return blobs[blob_idx]
        raise BoundaryError(f"unknown handleMaterialized transport: {transport!r}")

    async def _ensure_foreign_handles_materialized(self, values: Mapping[str, Value]) -> None:
        profile: TransportProfile = (
            TRANSPORT_LOCAL_SHM if self._codec.uses_shm else TRANSPORT_NETWORK_COMPACT
        )
        for top in values.values():
            for child in iter_value_tree(top):
                if (
                    isinstance(child.payload, EncodedPayload)
                    and child.payload.is_deferred_unmaterialized
                ):
                    href = child.payload.handle_ref
                    if href is None or not self._soft_handles or href[0] != self._instance_token:
                        await child.payload.prepare_relay(profile)

    async def render_rendition(
        self, value: Value, kind: str, parameters: Mapping[str, str]
    ) -> Rendition:
        await self._ensure_foreign_handles_materialized({"source": value})
        blobs: list[bytes] = []
        segments: list[SharedMemory] = []
        with self._codec.suspend_persistent_cas():
            value_wire, _ = self._codec.encode(value, blobs, segments)
        reply, result_blobs = await self._call_rendition(
            "renderRendition",
            kind,
            {"typeId": value.type_id, "value": value_wire, "parameters": dict(parameters)},
            blobs,
            segments,
            inputs={"source": value},
        )
        self._raise_rendition_error(reply)
        mime = reply.get("mime")
        blob = reply.get("dataBlob")
        if (
            type(mime) is not str
            or not mime
            or type(blob) is not int
            or not 0 <= blob < len(result_blobs)
        ):
            raise BoundaryError("worker returned malformed rendition bytes")
        frame_index, frame_time = reply.get("frameIndex"), reply.get("frameTime")
        if frame_index is not None or frame_time is not None:
            if (
                (frame_index is not None and (type(frame_index) is not int or frame_index < 0))
                or isinstance(frame_time, bool)
                or not isinstance(frame_time, int | float)
                or not math.isfinite(frame_time)
                or frame_time < 0
            ):
                raise BoundaryError("worker returned malformed frame position")
        return Rendition(
            kind=kind,
            mime=mime,
            data=result_blobs[blob],
            frame_index=frame_index,
            frame_time=frame_time,
        )

    async def _call_rendition(
        self,
        frame_type: str,
        kind: str,
        fields: Mapping[str, object],
        blobs: Sequence[bytes],
        segments: Sequence[SharedMemory] = (),
        *,
        inputs: Mapping[str, Value] | None = None,
    ) -> tuple[dict[str, Any], list[bytes]]:
        if not self._alive:
            raise WorkerDied()
        request_id = f"rendition-{self._rendition_request_index}"
        self._rendition_request_index += 1
        future: asyncio.Future[tuple[dict[str, Any], list[bytes]]] = (
            asyncio.get_running_loop().create_future()
        )
        self._rendition_pending[request_id] = future
        acknowledged = False
        consumed: list[str] = []
        try:
            await self.send(
                {"type": frame_type, "requestId": request_id, "kind": kind, **fields},
                blobs,
                segments,
            )
            reply, result_blobs = await future
            self._raise_rendition_error(reply)
            if frame_type == "renderRendition" and reply.get("mime") == DOCUMENT_RENDITION_MIME:
                decoded, _ = decode_result(self._codec, reply, result_blobs, consumed)
                outputs = decoded.outputs or {}
                document = outputs.get("document")
                blob = reply.get("dataBlob")
                if (
                    set(outputs) != {"document"}
                    or document is None
                    or document.type_id != IMAGE_DOCUMENT_TYPE
                    or not isinstance(document.payload, EncodedPayload)
                    or type(blob) is not int
                    or not 0 <= blob < len(result_blobs)
                    or document.payload.data != result_blobs[blob]
                ):
                    raise BoundaryError("document rendition has no matching declared envelope")

                def adopt_document() -> None:
                    with use_produced_output_job(f"{self._instance_token}-{request_id}", 1):
                        self._produced_assets.capture(outputs, self._blob_store, inputs)
                        # Caller-owned roots are not adopted, but must be readable here.
                        source_asset_files(outputs, resolver_from_env())

                adoption = asyncio.create_task(asyncio.to_thread(adopt_document))
                self._asset_adoptions.add(adoption)
                adoption.add_done_callback(self._asset_adoptions.discard)
                await await_file_operation(adoption)
                await self.send({"type": "renditionAck", "requestId": request_id}, [])
                acknowledged = True
            return reply, result_blobs
        finally:
            self._rendition_pending.pop(request_id, None)
            try:
                if consumed:
                    with contextlib.suppress(WorkerDied):
                        await self.send({"type": "shmAck", "segments": consumed}, [])
                if not acknowledged:
                    with contextlib.suppress(WorkerDied):
                        await self.send({"type": "cancelRendition", "requestId": request_id}, [])
            finally:
                owner = self._rendition_asset_pins.pop(request_id, None)
                if owner is not None and self._blob_store is not None:
                    self._blob_store.unpin(owner)

    @staticmethod
    def _raise_rendition_error(reply: Mapping[str, object]) -> None:
        error = reply.get("error")
        message = str(reply.get("message", "rendition failed"))
        if error == "invalid-request":
            raise InvalidRenditionRequest(message)
        if error == "unavailable":
            raise RenditionUnavailable(message)
        if error:
            raise RuntimeError(message)

    async def query_assets(self, digests: Sequence[str]) -> dict[str, Any]:
        """Ask the peer which digests its asset store already resolves.
        Returns the raw assetQueryResult header (held/missing/error)."""
        if not self._alive:
            raise WorkerDied()
        request_id = f"assets-{self._staging_request_index}"
        self._staging_request_index += 1
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._staging_pending[request_id] = future
        try:
            await self.send(
                {"type": "assetQuery", "requestId": request_id, "digests": list(digests)},
                [],
            )
            return await future
        finally:
            self._staging_pending.pop(request_id, None)

    @property
    def machine_id(self) -> str | None:
        """The live stream's authenticated peer identity; None without TLS or while detached."""
        return self._machine_id if self._alive else None

    @property
    def machine_proof(self) -> bool:
        """Whether the peer answers ``machineProof`` requests (an older peer never does)."""
        return self._machine_proof

    async def request_machine_proof(self, nonce: str) -> dict[str, Any]:
        """Ask the peer to sign ``nonce`` with its account machine key.

        Returns the raw ``machineProofResult`` header, which carries
        ``assertion`` and ``signature`` only when the peer can prove an account.
        """
        if not self._alive or not self._machine_proof:
            raise WorkerDied()
        request_id = f"proof-{self._proof_request_index}"
        self._proof_request_index += 1
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._proof_pending[request_id] = future
        try:
            await self.send({"type": "machineProof", "requestId": request_id, "nonce": nonce}, [])
            return await future
        finally:
            self._proof_pending.pop(request_id, None)

    async def fetch_choices(self, choice_id: str) -> tuple[str, ...]:
        """Ask the peer to run the lazy choice provider for ``choice_id``
        and return its values. Exactly one provider invocation per call -
        no caching on either side. Raises WorkerDied when the peer is gone,
        ValueError when the provider failed or returned an invalid result,
        and RuntimeError on a malformed reply frame. Cancellation (e.g. the
        server's fetch timeout) leaves the peer's invocation running; its
        late reply finds no pending future and is discarded."""
        if choice_id not in self._lazy_choice_ids:
            raise ValueError(f"unknown lazy choice list {choice_id!r}")
        if not self._alive:
            raise WorkerDied()
        request_id = f"choices-{self._choices_request_index}"
        self._choices_request_index += 1
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._choices_pending[request_id] = future
        try:
            await self.send(
                {"type": "fetchChoices", "requestId": request_id, "choiceId": choice_id},
                [],
            )
            header = await future
        finally:
            self._choices_pending.pop(request_id, None)
        error = header.get("error")
        if error is not None:
            raise ValueError(
                f"{self._role} '{self._pack}' lazy choice {choice_id!r} failed: {error}"
            )
        values = header.get("values")
        if (
            not isinstance(values, Sequence)
            or isinstance(values, (str, bytes))
            or not all(isinstance(v, str) and v for v in cast("Sequence[Any]", values))
        ):
            raise RuntimeError(
                f"{self._role} '{self._pack}' sent a malformed choicesResult for {choice_id!r}"
            )
        return tuple(cast("Sequence[str]", values))

    async def stage_assets(
        self,
        assets: Sequence[StageAsset],
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Ask the peer to fetch the named assets into its vault from the
        offered HTTP(S) sources. Returns the raw stageAssetsResult header
        (staged/failed/error); ``on_event`` observes the peer's per-digest
        stageEvent progress frames while the request is pending.
        Cancellation sends cancelStage so the peer aborts its download and
        rolls the partial file back to nothing."""
        if not self._alive:
            raise WorkerDied()
        request_id = f"stage-{self._staging_request_index}"
        self._staging_request_index += 1
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._staging_pending[request_id] = future
        if on_event is not None:
            self._stage_event_sinks[request_id] = on_event
        try:
            await self.send(
                {
                    "type": "stageAssets",
                    "requestId": request_id,
                    "assets": [asset.to_wire() for asset in assets],
                },
                [],
            )
            return await future
        except asyncio.CancelledError:
            if request_id in self._staging_pending:
                with contextlib.suppress(Exception):
                    await self.send({"type": "cancelStage", "requestId": request_id}, [])
            raise
        finally:
            self._staging_pending.pop(request_id, None)
            self._stage_event_sinks.pop(request_id, None)

    async def _publish_control_value(
        self, invocation: Invocation, node_id: str, values: Mapping[str, Value]
    ) -> None:
        if self._device_map is not None:
            values = {name: self._device_map.value(value) for name, value in values.items()}
        handoff: list[str] = []
        pins = self._release_guard.current_pins if self._release_guard is not None else None
        if pins is not None:
            refs = [rid for value in values.values() for rid in value_resource_ids(value)]
            await pins.wait_for_releases(refs)
            handoff = [rid for rid in refs if pins.pin(rid)]
        try:
            with use_produced_output_job(
                invocation.job_ref or invocation.invocation_id, invocation.attempt_id
            ):
                adoption = asyncio.create_task(
                    asyncio.to_thread(
                        self._produced_assets.capture,
                        values,
                        self._blob_store,
                        invocation.inputs,
                    )
                )
            self._asset_adoptions.add(adoption)
            adoption.add_done_callback(self._asset_adoptions.discard)
            await await_file_operation(adoption)
            assert invocation.run_control is not None
            await invocation.run_control.publish_run_value(node_id, values)
        finally:
            if pins is not None:
                for rid in handoff:
                    pins.unpin(rid)

    async def _prepare_control_values(self, values: Mapping[str, Value]) -> None:
        if self._blob_transfer is not None:
            files = source_asset_files(values, resolver_from_env())
            if files:
                await self._blob_transfer.ensure_peer_holds(files)

    @property
    def active_network_nodes(self) -> tuple[str, ...]:
        return tuple(invocation.node_id for invocation in self._network_invocations.values())

    def report_network_denied(
        self,
        origin: str,
        *,
        candidates: tuple[str, ...] | None = None,
        packs: tuple[str, ...] | None = None,
    ) -> None:
        nodes = candidates if candidates is not None else self.active_network_nodes
        for invocation_id in tuple(self._network_invocations):
            sink = self._event_sinks.get(invocation_id)
            if sink is not None:
                sink(
                    InvocationEvent(
                        "sandbox-network-denied",
                        {
                            "pack": self.pack,
                            "origin": origin,
                            "nodeIds": nodes,
                            "candidatePacks": packs or (self.pack,),
                        },
                    )
                )

    async def invoke(
        self,
        invocation: Invocation,
        on_event: OnInvocationEvent | None = None,
    ) -> InvocationResult:
        if self._secret_channel_unavailable(
            invocation.effective_schema, invocation.inputs, invocation.resolve_secret
        ):
            return InvocationResult(
                error=NodeError(
                    invocation.node_id,
                    invocation.node_type,
                    "This worker does not support secret execution",
                )
            )
        if not self._alive:
            return self._dead_result(invocation)
        if (
            invocation.invocation_id in self._network_invocations
            or invocation.invocation_id in self._lazy_pending
        ):
            return InvocationResult(
                error=NodeError(
                    invocation.node_id, invocation.node_type, "duplicate active invocation identity"
                )
            )
        if invocation.image_storage_float16 and not self._image_storage_float16:
            return InvocationResult(
                error=NodeError(
                    invocation.node_id,
                    invocation.node_type,
                    "worker does not support 16-bit image storage; update it or use full precision",
                )
            )
        key = InvocationKey(
            invocation.job_ref or invocation.invocation_id,
            invocation.attempt_id,
            invocation.invocation_id,
        )
        if self._resumable:
            if invocation.invocation_id in self._invocation_keys:
                return InvocationResult(
                    error=NodeError(
                        invocation.node_id,
                        invocation.node_type,
                        "duplicate resumable invocation identity",
                    )
                )
            self._invocation_keys[invocation.invocation_id] = key
            self._last_event_sequences[invocation.invocation_id] = 0
            self._accepted_invocations[invocation.invocation_id] = asyncio.Event()
            acknowledgement: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            acknowledgement.add_done_callback(_retrieve_future_exception)
            self._result_acknowledgements[invocation.invocation_id] = acknowledgement
        future: asyncio.Future[tuple[dict[str, Any], list[bytes]]] = (
            asyncio.get_running_loop().create_future()
        )
        if self._resumable:
            future.add_done_callback(_retrieve_future_exception)
        self._pending[invocation.invocation_id] = future
        if invocation.run_control is not None:
            self._run_controls[invocation.invocation_id] = invocation
        if on_event is not None:
            self._event_sinks[invocation.invocation_id] = on_event
        self._network_invocations[invocation.invocation_id] = invocation
        started_at_ns = time.time_ns()
        started = time.perf_counter()
        try:
            await self._ensure_foreign_handles_materialized(invocation.inputs)
            try:
                input_stats = await self._send_invocation(invocation)
            except WorkerDied:
                if not self._resumable:
                    raise
                input_stats = {}
            reply_header, reply_blobs = await asyncio.shield(future)
            for lease_key, lease in list(self._leases.items()):
                if lease_key[0] != invocation.invocation_id:
                    continue
                # The result frame precedes memoryRelease on the wire. Invocation
                # completion includes unwinding its parent-held reservation.
                lease_task = lease[0]
                try:
                    await asyncio.shield(lease_task)
                except asyncio.CancelledError:
                    current = asyncio.current_task()
                    if (
                        current is None
                        or current.cancelling()
                        or self._alive
                        or not lease_task.cancelled()
                    ):
                        raise
        except (BoundaryError, UnresolvablePayload) as exc:
            self._pending.pop(invocation.invocation_id, None)
            self._forget_invocation(invocation.invocation_id)
            return InvocationResult(
                error=NodeError(invocation.node_id, invocation.node_type, str(exc))
            )
        except WorkerDied:
            self._pending.pop(invocation.invocation_id, None)
            self._forget_invocation(invocation.invocation_id)
            return self._dead_result(invocation)
        except asyncio.CancelledError:
            await self._cancel_invocation(key)
            raise
        finally:
            self._network_invocations.pop(invocation.invocation_id, None)
            self._event_sinks.pop(invocation.invocation_id, None)
            self._run_controls.pop(invocation.invocation_id, None)
            control_tasks = [
                task
                for key, task in self._run_control_tasks.items()
                if key[0] == invocation.invocation_id
            ]
            for task in control_tasks:
                task.cancel()
            if control_tasks:
                await asyncio.gather(*control_tasks, return_exceptions=True)
            self._run_control_requests = {
                item for item in self._run_control_requests if item[0] != invocation.invocation_id
            }
            self._run_control_replies = {
                item: reply
                for item, reply in self._run_control_replies.items()
                if item[0] != invocation.invocation_id
            }
        round_trip_ms = (time.perf_counter() - started) * 1000.0
        execute_ms = float(reply_header.get("executeMs", 0.0))
        error_wire = reply_header.get("error")
        if error_wire is not None:
            try:
                if self._resumable:
                    with contextlib.suppress(BoundaryError, WorkerDied):
                        await self._confirm_result_acknowledgement(key)
                else:
                    with contextlib.suppress(WorkerDied):
                        await self.send({"type": "resultAck", **key.to_wire()}, [])
            except asyncio.CancelledError:
                await self._cancel_invocation(key)
                raise
            self._forget_invocation(invocation.invocation_id)
            self._emit(invocation, input_stats, {}, execute_ms, round_trip_ms)
            error = error_from_wire(error_wire)
            if any(hint.code == "sandbox-network-destination-unknown" for hint in error.hints):
                if on_event is not None:
                    on_event(
                        InvocationEvent(
                            "sandbox-network-denied",
                            {"pack": self.pack, "origin": None, "nodeIds": (invocation.node_id,)},
                        )
                    )
                    error = replace(
                        error,
                        hints=tuple(
                            hint
                            for hint in error.hints
                            if hint.code != "sandbox-network-destination-unknown"
                        ),
                    )
                else:
                    error = replace(
                        error,
                        hints=tuple(
                            replace(hint, message=f"Pack {self.pack!r}: {hint.message}")
                            if hint.code == "sandbox-network-destination-unknown"
                            else hint
                            for hint in error.hints
                        ),
                    )
            return InvocationResult(error=error)

        consumed: list[str] = []
        try:
            decoded, output_stats = decode_result(
                self._codec,
                reply_header,
                reply_blobs,
                consumed,
            )
            assert decoded.outputs is not None
            outputs = decoded.outputs
            if self._device_map is not None:
                outputs = {name: self._device_map.value(value) for name, value in outputs.items()}
            # Handoff pins (DESIGN 3.10): from the moment this side can see the
            # result's resource references until the engine pins them at
            # produced-assignment, a concurrent ram release must not treat
            # them as unreferenced. The awaits below are the only true
            # suspension points on that path (the return itself resumes the
            # caller synchronously), so pin around them and ack the peer -
            # the resultAck is what lets it lift its own in-flight hold.
            refs: list[str] = []
            for value in outputs.values():
                # Tree traversal: resource stubs inside list outputs get the
                # same handoff pin as top-level ones (DESIGN 3.13).
                refs.extend(value_resource_ids(value))
            handoff: list[str] = []
            pins = self._release_guard.current_pins if self._release_guard is not None else None
            if pins is not None:
                await pins.wait_for_releases(refs)
                handoff = [rid for rid in refs if pins.pin(rid)]
            saved_file_previews = decoded.saved_file_previews

            def adopt() -> None:
                nonlocal saved_file_previews
                with use_produced_output_job(
                    invocation.job_ref or invocation.invocation_id, invocation.attempt_id
                ):
                    documents = image_document_sources(reply_header, decoded.image_documents)
                    self._produced_assets.capture(outputs, self._blob_store, invocation.inputs)
                    if documents:
                        self._produced_assets.capture(
                            documents, self._blob_store, invocation.inputs
                        )
                    if any(
                        claim.get("mediaType") == DOCUMENT_RENDITION_MIME
                        for claim in decoded.saved_artifact_claims
                    ):
                        source_asset_files(outputs, resolver_from_env())
                    saved_file_previews = self._produced_assets.capture_previews(
                        saved_file_previews, self._blob_store
                    )

            try:
                adoption = asyncio.create_task(asyncio.to_thread(adopt))
                self._asset_adoptions.add(adoption)
                adoption.add_done_callback(self._asset_adoptions.discard)
                await await_file_operation(adoption)
                if consumed:
                    with contextlib.suppress(WorkerDied):
                        await self.send({"type": "shmAck", "segments": consumed}, [])
                if self._resumable:
                    await self._confirm_result_acknowledgement(key)
                else:
                    # Peer cleanup cannot invalidate an already decoded and adopted result.
                    with contextlib.suppress(WorkerDied):
                        await self.send({"type": "resultAck", **key.to_wire()}, [])
            finally:
                if pins is not None:
                    for rid in handoff:
                        pins.unpin(rid)
        except asyncio.CancelledError:
            if consumed:
                with contextlib.suppress(WorkerDied):
                    await self.send({"type": "shmAck", "segments": consumed}, [])
            await self._cancel_invocation(key)
            raise
        except (AssetError, BoundaryError, OSError, WorkerDied) as exc:
            with contextlib.suppress(BoundaryError, WorkerDied):
                if consumed:
                    await self.send({"type": "shmAck", "segments": consumed}, [])
                await self._cancel_invocation(key)
            self._forget_invocation(invocation.invocation_id)
            return InvocationResult(
                error=NodeError(invocation.node_id, invocation.node_type, str(exc))
            )
        finally:
            self._release_asset_pin(invocation.invocation_id)
        self._forget_invocation(invocation.invocation_id)
        self._emit(invocation, input_stats, output_stats, execute_ms, round_trip_ms)
        try:
            candidates = decode_result_artifact_candidates(reply_header)
            if candidates and self._artifact_authority is None:
                raise BoundaryError("saved artifact candidates have no local host authority")
            artifacts = (
                await asyncio.to_thread(
                    self._artifact_authority,
                    candidates,
                    invocation.node_id,
                    started_at_ns,
                )
                if candidates and self._artifact_authority is not None
                else ()
            )
        except (AssetError, BoundaryError, OSError) as exc:
            return InvocationResult(
                error=NodeError(invocation.node_id, invocation.node_type, str(exc))
            )
        return InvocationResult(
            outputs=outputs,
            artifacts=artifacts,
            expansion=decoded.expansion,
            preview_artifacts=decoded.preview_artifacts,
            image_documents=decoded.image_documents,
            saved_artifact_claims=decoded.saved_artifact_claims,
            saved_file_previews=saved_file_previews,
        )

    async def validate_admission(
        self,
        invocation: AdmissionInvocation,
        on_event: OnInvocationEvent | None = None,
    ) -> AdmissionResult:
        del on_event
        if not self._alive:
            return AdmissionResult(explanation=f"{self._worker_label} is not running")
        if invocation.request_id in self._admission_pending:
            return AdmissionResult(explanation="admission-protocol-skew: duplicate request id")
        future: asyncio.Future[tuple[dict[str, Any], list[bytes]]] = (
            asyncio.get_running_loop().create_future()
        )
        self._admission_pending[invocation.request_id] = future
        try:
            await self.send(
                {
                    "type": "validateAdmission",
                    "requestId": invocation.request_id,
                    "nodeId": invocation.node_id,
                    "nodeType": invocation.node_type,
                    "literalInputs": dict(invocation.literal_inputs),
                    "linkedInputTypes": dict(invocation.linked_input_types),
                    "effectiveSchema": schema_to_wire(invocation.effective_schema),
                },
                [],
            )
            reply, blobs = await future
            explanation = reply.get("explanation")
            if (
                blobs
                or "explanation" not in reply
                or (explanation is not None and not isinstance(explanation, str))
            ):
                raise BoundaryError(
                    "admission result requires a string or null explanation and no blobs"
                )
            return AdmissionResult(explanation=explanation)
        except WorkerDied:
            return AdmissionResult(explanation=f"{self._worker_label} is not running")
        except BoundaryError as exc:
            return AdmissionResult(explanation=f"admission-protocol-malformed: {exc}")
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await self.send({"type": "cancelAdmission", "requestId": invocation.request_id}, [])
            raise
        finally:
            self._admission_pending.pop(invocation.request_id, None)

    async def check_lazy_status(
        self,
        invocation: LazyStatusInvocation,
        on_event: OnInvocationEvent | None = None,
    ) -> LazyStatusResult:
        del on_event
        if self._secret_channel_unavailable(
            invocation.effective_schema, invocation.available_inputs, invocation.resolve_secret
        ):
            return LazyStatusResult(
                error=NodeError(
                    invocation.node_id,
                    invocation.node_type,
                    "This worker does not support secret execution",
                )
            )
        if not self._lazy_status:
            return LazyStatusResult(
                error=NodeError(
                    invocation.node_id,
                    invocation.node_type,
                    "lazy-protocol-skew: worker does not advertise lazy status",
                )
            )
        if not self._alive:
            return LazyStatusResult(
                error=NodeError(
                    invocation.node_id,
                    invocation.node_type,
                    f"{self._worker_label} is not running",
                )
            )
        ordinary = Invocation(
            invocation_id=invocation.request_id,
            node_id=invocation.node_id,
            node_type=invocation.node_type,
            inputs=invocation.available_inputs,
            effective_schema=invocation.effective_schema,
            executor=invocation.executor,
            arm=invocation.arm,
            expected_execution_identity=invocation.expected_execution_identity,
            fp8_matmul=invocation.fp8_matmul,
            diffusion_dtype=invocation.diffusion_dtype,
            text_dtype=invocation.text_dtype,
            vae_dtype=invocation.vae_dtype,
            attention_policy=invocation.attention_policy,
            attention_route_token=invocation.attention_route_token,
            extension_snapshot_digest=invocation.extension_snapshot_digest,
            asset_folders=invocation.asset_folders,
        )
        future: asyncio.Future[tuple[dict[str, Any], list[bytes]]] = (
            asyncio.get_running_loop().create_future()
        )
        if (
            invocation.request_id in self._lazy_pending
            or invocation.request_id in self._network_invocations
        ):
            return LazyStatusResult(
                error=NodeError(
                    invocation.node_id,
                    invocation.node_type,
                    "lazy-protocol-skew: duplicate request id",
                )
            )
        self._lazy_pending[invocation.request_id] = future
        self._lazy_secret_invocations[invocation.request_id] = invocation
        try:
            await self._ensure_foreign_handles_materialized(ordinary.inputs)
            await self._send_invocation(
                ordinary,
                {
                    "type": "checkLazyStatus",
                    "requestId": invocation.request_id,
                    "connectedUndemandedInputs": list(invocation.connected_undemanded_inputs),
                },
            )
            reply, reply_blobs = await future
            if reply_blobs:
                raise BoundaryError("lazy status result must not contain blobs")
            error_wire = reply.get("error")
            if error_wire is not None:
                if not isinstance(error_wire, Mapping):
                    raise BoundaryError("lazy status error must be an object")
                return LazyStatusResult(
                    error=error_from_wire(cast("Mapping[str, Any]", error_wire))
                )
            raw = reply.get("requestedInputs")
            if not isinstance(raw, list):
                raise BoundaryError("lazy status result requestedInputs must be a list")
            return LazyStatusResult(requested_inputs=tuple(cast("list[object]", raw)))
        except WorkerDied:
            return LazyStatusResult(
                error=NodeError(
                    invocation.node_id,
                    invocation.node_type,
                    f"{self._worker_label} is not running",
                )
            )
        except (BoundaryError, UnresolvablePayload) as exc:
            return LazyStatusResult(
                error=NodeError(
                    invocation.node_id,
                    invocation.node_type,
                    f"lazy-protocol-malformed: {exc}",
                )
            )
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await self.send(
                    {"type": "cancelLazyStatus", "requestId": invocation.request_id}, []
                )
            raise
        finally:
            self._lazy_pending.pop(invocation.request_id, None)
            self._lazy_secret_invocations.pop(invocation.request_id, None)

    async def close(self) -> None:
        """End the conversation and unwind everything session-owned: the
        read loop, relay proxies, leases (their reservations unwind through
        their context managers), pending invocations, unacknowledged shm
        segments, and the stream itself."""
        self._closing = True
        self._alive = False
        # The lifetime token dies with the session (its contract): a
        # resolver that forgot to pair it with `alive` must still never
        # match a dead lifetime.
        self._instance_token = None
        if self._telemetry is not None:
            # The peer's measurements die with it: a closed worker must
            # never leave a stale "free" number in the parent's status.
            self._telemetry.clear(self)
        if (
            self._relay is not None
            and self._reader_task is not None
            and self._reader_task is not asyncio.current_task()
        ):
            await self._relay.drain_releases()
        if self._relay is not None:
            self._relay.close()
            self._closed_relays.append(self._relay)
        self._relay = None
        self._memory_consumers = None
        if self._resume_timeout_task is not None:
            self._resume_timeout_task.cancel()
            if self._resume_timeout_task is not asyncio.current_task():
                with contextlib.suppress(asyncio.CancelledError):
                    await self._resume_timeout_task
            self._resume_timeout_task = None
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._keepalive_task
            self._keepalive_task = None
        if self._reader_task is not None:
            reader_task, self._reader_task = self._reader_task, None
            if reader_task is not asyncio.current_task():
                reader_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader_task
        await self._unwind_leases()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._pending.clear()
        if self._asset_adoptions:
            await await_file_operation(
                asyncio.gather(*self._asset_adoptions, return_exceptions=True)
            )
        # Received source pins belong to invoke(), even before adoption starts after EOF.
        for future in self._lazy_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._lazy_pending.clear()
        for future in self._admission_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._admission_pending.clear()
        for future in self._conversion_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._conversion_pending.clear()
        for future in self._route_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._route_pending.clear()
        for future in self._function_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._function_pending.clear()
        for future in self._rendition_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._rendition_pending.clear()
        for future in self._staging_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._staging_pending.clear()
        for future in self._choices_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._choices_pending.clear()
        for future in self._proof_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._proof_pending.clear()
        for future in self._handle_pending.values():
            if not future.done():
                future.set_exception(WorkerDied())
        self._handle_pending.clear()
        self._pending_handle_releases.clear()
        self._codec.configure_peer_handles(None, supported=False)
        self._codec.clear_cas()
        self._stage_event_sinks.clear()
        self._event_sinks.clear()
        self._run_controls.clear()
        control_tasks = list(self._run_control_tasks.values())
        for task in control_tasks:
            task.cancel()
        if control_tasks:
            await asyncio.gather(*control_tasks, return_exceptions=True)
        self._run_control_tasks.clear()
        self._run_control_requests.clear()
        self._run_control_replies.clear()
        self._invocation_keys.clear()
        self._last_event_sequences.clear()
        self._cancelled_invocations.clear()
        self._accepted_invocations.clear()
        self._received_results.clear()
        self._result_ack_ready.clear()
        for acknowledgement in self._result_acknowledgements.values():
            if not acknowledgement.done():
                acknowledgement.set_exception(WorkerDied())
        self._result_acknowledgements.clear()
        result_ack_tasks = list(self._result_ack_tasks.values())
        for task in result_ack_tasks:
            task.cancel()
        self._result_ack_tasks.clear()
        if result_ack_tasks:
            await asyncio.gather(*result_ack_tasks, return_exceptions=True)
        self._resume_outbox.clear()
        self._lease_decisions.clear()
        if self._blob_transfer is not None:
            self._blob_transfer.close()
            self._blob_transfer = None
        # Segments the peer never acknowledged die with us (hazard H14).
        for segment in self._sent_segments.values():
            release_segment(segment)
        self._sent_segments.clear()
        if self._writer is not None:
            self._writer.close()
            with contextlib.suppress(Exception):
                await self._writer.wait_closed()
            self._writer = None
        self._reader = None

    def process_died(self) -> None:
        if self._relay is not None:
            self._relay.process_died()
        for relay in self._closed_relays:
            relay.process_died()
        self._closed_relays.clear()

    async def detach_transport(self) -> None:
        """Drop the physical stream while preserving resumable invocation state."""
        if not self._resumable or not self._invocation_keys:
            await self.close()
            return
        reader_task = self._reader_task
        if self._writer is not None:
            self._writer.transport.abort()
        if reader_task is not None and reader_task is not asyncio.current_task():
            await reader_task

    def _dead_result(self, invocation: Invocation) -> InvocationResult:
        detail = self._death_detail() if self._death_detail is not None else ""
        return InvocationResult(
            error=NodeError(
                node_id=invocation.node_id,
                node_type=invocation.node_type,
                message=f"{self._worker_label} is not running{detail}",
            )
        )

    async def send(
        self,
        header: Mapping[str, object],
        blobs: Sequence[bytes],
        segments: Sequence[SharedMemory] = (),
    ) -> None:
        body = dict(header)
        kind = body.get("type")
        resumable_control = kind in ("memoryGrant", "memoryDeny", "runControlResult")
        if resumable_control:
            invocation_id = (
                body.get("invocationId") if kind == "runControlResult" else body.get("requestId")
            )
            key = self._invocation_keys.get(str(invocation_id))
            if key is not None:
                body.update(key.to_wire())
        if resumable_control and (self._writer is None or self._rebinding):
            if self._resumable and not segments:
                self._resume_outbox.append((body, list(blobs)))
                return
            for segment in segments:
                release_segment(segment)
            raise WorkerDied()
        async with self._send_lock:
            if self._writer is None or (segments and not self._alive):
                for segment in segments:
                    release_segment(segment)
                raise WorkerDied()
            try:
                await self._send_unlocked(body, blobs, segments)
            except WorkerDied:
                if self._resumable and resumable_control and not segments:
                    self._resume_outbox.append((body, list(blobs)))
                    return
                raise
            except BoundaryError:
                for segment in segments:
                    retained = self._sent_segments.pop(segment.name, None)
                    if retained is not None:
                        release_segment(retained)
                raise

    async def _send_unlocked(
        self,
        header: Mapping[str, object],
        blobs: Sequence[bytes],
        segments: Sequence[SharedMemory],
    ) -> None:
        if self._writer is None:
            raise WorkerDied()
        try:
            for segment in segments:
                # Hold the handle open until the receiver acknowledges: on
                # Windows a segment is freed when its last handle closes, so
                # closing at send time would destroy it before the receiver
                # attaches (POSIX only needs the name for unlink, but the
                # lifetime rule must be the portable one).
                self._sent_segments[segment.name] = segment
            await write_frame(self._writer, header, blobs)
        except ConnectionError as exc:
            raise WorkerDied() from exc

    async def _send_invocation(
        self,
        invocation: Invocation,
        header_updates: Mapping[str, object] | None = None,
    ) -> dict[str, TransferStat]:
        """Serialize CAS mutation, invocation encoding, and the first frame write."""
        pending: list[tuple[str, bytes]] = []
        async with self._send_lock:
            if not self._alive or self._writer is None:
                raise WorkerDied()
            checkpoint = self._codec.conversation_checkpoint()
            segments: list[SharedMemory] = []
            try:
                header, blobs, segments, stats = encode_invocation(self._codec, invocation)
                pending = self._codec.take_pending_store_blobs()
                if header_updates is not None:
                    header.update(header_updates)
                if not pending:
                    await self._send_unlocked(header, blobs, segments)
            except BoundaryError:
                # Boundary refusal occurs before bytes or an await make CAS state peer-visible.
                self._codec.restore_conversation(checkpoint)
                for segment in segments:
                    held = self._sent_segments.pop(segment.name, segment)
                    release_segment(held)
                raise
        if not pending:
            return stats
        # persistentCas references must resolve before the frame that names
        # them: land the missing blobs first, then send the invoke. The send
        # lock is NOT held across the transfer, so result frames and the
        # peer's own blob queries keep flowing. Persistent encoding never
        # touches the conversation cas index, so releasing the lock between
        # encode and send leaks no transactional state.
        assert self._blob_transfer is not None  # pending implies negotiation
        try:
            moved = await self._blob_transfer.ensure_peer_holds(pending)
        except BaseException:
            # The invoke frame was never sent, so its segments were never
            # registered for shmAck release: free them here.
            for segment in segments:
                release_segment(segment)
            raise
        await self.send(header, blobs, segments)
        return attribute_moved(stats, cast("Mapping[str, Any]", header["inputs"]), moved)

    def start_keepalive(self, interval: float, ttl: float) -> None:
        """Send a ``heartbeat`` frame every ``interval`` seconds and treat
        the peer as dead when nothing at all is received for ``ttl``
        seconds: the transport is aborted, which unwinds the read loop
        through its normal conservative teardown (pending invocations fail
        as WorkerDied, footprints collapse, ``alive`` goes False). Renewal
        counts every received frame, not just acks, so a peer busy
        streaming results never needs its acks to arrive on time."""
        if self._keepalive_task is not None or not self._alive:
            return
        self._last_received = time.monotonic()
        self._keepalive_task = asyncio.create_task(self._keepalive_loop(interval, ttl))

    async def _keepalive_loop(self, interval: float, ttl: float) -> None:
        while self._alive:
            await asyncio.sleep(interval)
            if not self._alive:
                return
            if time.monotonic() - self._last_received > ttl:
                # A silent peer past the lease: abort rather than close, so
                # a half-open connection unblocks the read loop NOW instead
                # of when the OS notices.
                if self._writer is not None:
                    self._writer.transport.abort()
                return
            with contextlib.suppress(Exception):
                # A failed send means the stream is dying; the read loop
                # notices and unwinds - nothing for this task to add.
                await self.send({"type": "heartbeat"}, [])

    def _receive_pack_function(self, kind: str, header: dict[str, Any], blobs: list[bytes]) -> None:
        request_id = str(header.get("requestId"))
        if kind == "packFunctionResult":
            future = self._function_pending.pop(request_id, None)
            if future is not None and not future.done():
                future.set_result((header, blobs))
            return
        on_progress = self._function_progress.get(request_id)
        fraction, text = header.get("fraction"), header.get("text")
        if on_progress is not None and type(fraction) is float and 0 <= fraction <= 1:
            if type(text) is str:
                # A misbehaving listener must not kill the read loop.
                with contextlib.suppress(Exception):
                    on_progress(fraction, text)

    def _receive_rendition(self, header: Mapping[str, object], blobs: list[bytes]) -> None:
        request_id = str(header.get("requestId"))
        future = self._rendition_pending.get(request_id)
        if future is None or future.done():
            return
        if self._blob_store is not None and "outputs" in header:
            try:
                digests = result_asset_digests(header, blobs)
            except AssetError as exc:
                raise BoundaryError(str(exc)) from exc
            owner = object()
            self._rendition_asset_pins[request_id] = owner
            self._blob_store.pin(owner, digests)
        future.set_result((dict(header), blobs))

    async def _resolve_secret_request(self, header: Mapping[str, object]) -> None:
        invocation_id = header.get("invocationId")
        request_id = header.get("requestId")
        input_id = header.get("inputId")
        if not all(type(item) is str and item for item in (invocation_id, request_id, input_id)):
            raise BoundaryError("secret request identity is malformed")
        reply: dict[str, object] = {
            "type": "secretResult",
            "invocationId": invocation_id,
            "requestId": request_id,
            "available": False,
        }
        value: str | None = None
        invocation: Invocation | LazyStatusInvocation | None = None
        if invocation_id in self._secrets_closed:
            await self.send(reply, [])
            return
        pending = self._pending.get(str(invocation_id))
        if pending is not None and not pending.done():
            invocation = self._network_invocations.get(str(invocation_id))
        lazy_pending = self._lazy_pending.get(str(invocation_id))
        if invocation is None and lazy_pending is not None and not lazy_pending.done():
            invocation = self._lazy_secret_invocations.get(str(invocation_id))
        if (
            self.secret_execution_available
            and invocation_id not in self._cancelled_invocations
            and invocation is not None
            and invocation.resolve_secret is not None
            and any(
                spec.id == input_id and spec.secret for spec in invocation.effective_schema.inputs
            )
        ):
            # The peer names an input, never an arbitrary store entry. Only the
            # admitted invocation's account-bound authority can resolve its name.
            inputs = (
                invocation.inputs
                if isinstance(invocation, Invocation)
                else invocation.available_inputs
            )
            named = inputs.get(str(input_id))
            try:
                name = None if named is None else named.resolve()
                if type(name) is str:
                    value = invocation.resolve_secret(name)
            except Exception:  # noqa: BLE001 - store errors must not disclose credentials
                value = None
        function_pending = self._function_pending.get(str(invocation_id))
        call = self._function_secret_requests.get(str(invocation_id))
        if (
            self.secret_execution_available
            and function_pending is not None
            and not function_pending.done()
            and call is not None
            and call.resolve_secret is not None
        ):
            try:
                position = int(str(input_id))
                positions = secret_arguments(self.schemas.get(call.node_type), call)
                if (
                    str(position) == input_id
                    and position in positions
                    and position < len(call.args)
                ):
                    name = call.args[position]
                    if type(name) is str:
                        value = call.resolve_secret(name)
            except Exception:  # noqa: BLE001 - private resolution never supplies error detail
                value = None
        payloads: list[bytes] = []
        if type(value) is str:
            try:
                payloads = [value.encode("utf-8")]
            except UnicodeError:
                pass
            else:
                reply["available"] = True
        # No ValueCodec, CAS, invocation header or resumable control outbox:
        # these bytes belong only to this live authenticated conversation.
        await self.send(reply, payloads)

    async def _read_loop(self) -> None:
        assert self._reader is not None
        transport_loss = True
        try:
            while True:
                frame = await read_frame(self._reader)
                if frame is None:
                    break
                self._last_received = time.monotonic()
                header, blobs = frame
                kind = header.get("type")
                if kind == "resolveSecret":
                    if blobs:
                        raise BoundaryError("secret request must not contain blobs")
                    await self._resolve_secret_request(header)
                elif kind == "result":
                    if "resultAlgebra" in header and "error" in header:
                        raise BoundaryError("unexpected result algebra frame")
                    invocation_id = str(header.get("invocationId"))
                    key: InvocationKey | None = None
                    if self._resumable:
                        key = InvocationKey.from_header(header)
                        if self._invocation_keys.get(invocation_id) != key:
                            raise BoundaryError("result names no resumable invocation")
                    future = self._pending.get(invocation_id)
                    if future is not None and not future.done():
                        if self._blob_store is not None:
                            try:
                                digests = result_asset_digests(header, blobs)
                            except AssetError as exc:
                                raise BoundaryError(str(exc)) from exc
                            if digests:
                                owner = object()
                                self._received_asset_pins[invocation_id] = owner
                                self._blob_store.pin(owner, digests)
                        if self._resumable:
                            self._received_results.add(invocation_id)
                        self._pending.pop(invocation_id, None)
                        future.set_result((header, blobs))
                    elif self._resumable:
                        assert key is not None
                        if invocation_id not in self._received_results:
                            raise BoundaryError("replayed result was not previously received")
                        # Receipt alone cannot release the producer's hold while adoption runs.
                        if invocation_id in self._result_ack_ready:
                            self._resend_result_acknowledgement(key)
                elif kind in ("lazyStatusResult", "admissionResult"):
                    pending = {
                        "lazyStatusResult": self._lazy_pending,
                        "admissionResult": self._admission_pending,
                    }[kind]
                    future = pending.pop(str(header.get("requestId")), None)
                    if future is not None and not future.done():
                        future.set_result((header, blobs))
                elif kind == "invocationEvent":
                    # Only the host's egress endpoint can attest a policy refusal.
                    if header.get("name") == "sandbox-network-denied":
                        continue
                    invocation_id = str(header.get("invocationId"))
                    if self._resumable:
                        key = InvocationKey.from_header(header)
                        sequence = header.get("eventSeq")
                        if (
                            self._invocation_keys.get(invocation_id) != key
                            or type(sequence) is not int
                            or sequence < 1
                        ):
                            raise BoundaryError("invocation event identity is malformed")
                        if sequence <= self._last_event_sequences.get(invocation_id, 0):
                            continue
                        self._last_event_sequences[invocation_id] = sequence
                    sink = self._event_sinks.get(invocation_id)
                    if sink is not None:
                        data = header.get("data")
                        event = InvocationEvent(
                            name=str(header.get("name", "")),
                            data=(
                                dict(cast("Mapping[str, object]", data))
                                if isinstance(data, Mapping)
                                else {}
                            ),
                            blob=blobs[0] if blobs else None,
                        )
                        # A misbehaving listener must not kill the read loop
                        # (which would take the whole session down with it).
                        with contextlib.suppress(Exception):
                            sink(event)
                elif kind == "runControl":
                    invocation_id = header.get("invocationId")
                    request_id = header.get("requestId")
                    if type(invocation_id) is not str or type(request_id) is not str:
                        raise BoundaryError("run control request identity is malformed")
                    context = self._run_controls.get(invocation_id)
                    if self._resumable:
                        key = InvocationKey.from_header(header)
                        if self._invocation_keys.get(invocation_id) != key:
                            raise BoundaryError("run control request names no invocation")
                    if invocation_id in self._cancelled_invocations:
                        consumed: list[str] = []
                        decode_result(
                            self._codec, {"outputs": header.get("values", {})}, blobs, consumed
                        )
                        if consumed:
                            await self.send({"type": "shmAck", "segments": consumed}, [])
                        continue
                    control_key = (invocation_id, request_id)
                    if context is None:
                        raise BoundaryError("run control request names no active invocation")
                    if control_key in self._run_control_requests:
                        cached_reply = self._run_control_replies.get(control_key)
                        if cached_reply is not None:
                            await self.send(cached_reply[0], cached_reply[1])
                        continue
                    self._run_control_requests.add(control_key)
                    asset_owner = object()
                    if self._blob_store is not None:
                        digests = result_asset_digests({"outputs": header.get("values", {})}, blobs)
                        self._blob_store.pin(asset_owner, digests)

                    async def run_control_request(
                        request_invocation: Invocation = context,
                        request_header: dict[str, Any] = header,
                        request_blobs: list[bytes] = blobs,
                        request_key: tuple[str, str] = control_key,
                        request_asset_owner: object = asset_owner,
                    ) -> None:
                        async def publish(node_id: str, values: Mapping[str, Value]) -> None:
                            await self._publish_control_value(request_invocation, node_id, values)

                        async def send_control_reply(
                            response: dict[str, object],
                            reply_blobs: Sequence[bytes],
                            reply_segments: Sequence[SharedMemory],
                        ) -> None:
                            if self._resumable and response.get("type") == "runControlResult":
                                if reply_segments:
                                    raise BoundaryError(
                                        "resumable run control replies cannot use shared memory"
                                    )
                                self._run_control_replies[request_key] = (
                                    response,
                                    list(reply_blobs),
                                )
                            await self.send(response, reply_blobs, reply_segments)

                        try:
                            assert request_invocation.run_control is not None
                            await dispatch_run_control(
                                request_invocation.run_control,
                                self._codec,
                                request_header,
                                request_blobs,
                                send_control_reply,
                                publish,
                                self._prepare_control_values,
                            )
                        finally:
                            self._run_control_tasks.pop(request_key, None)
                            if self._blob_store is not None:
                                self._blob_store.unpin(request_asset_owner)

                    task = asyncio.create_task(run_control_request())
                    self._run_control_tasks[control_key] = task
                    task.add_done_callback(_retrieve_future_exception)
                elif kind == "schemaReloadRequest":
                    if not self._schema_reload or blobs:
                        raise BoundaryError("unnegotiated schema reload request")
                    if self._on_schema_reload is not None and self._instance_token is not None:
                        with contextlib.suppress(Exception):
                            self._on_schema_reload(self._pack, self._instance_token)
                elif kind == "legacyCheckpointConversionResult":
                    future = self._conversion_pending.pop(str(header.get("requestId")), None)
                    if future is not None and not future.done():
                        future.set_result(header)
                elif kind in ("packFunctionResult", "packFunctionProgress"):
                    self._receive_pack_function(kind, header, blobs)
                elif kind in ("packRouteResult", "lookupResult"):
                    future = self._route_pending.pop(str(header.get("requestId")), None)
                    if future is not None and not future.done():
                        future.set_result(header)
                elif kind == "renditionResult":
                    self._receive_rendition(header, blobs)
                elif kind in ("assetQueryResult", "stageAssetsResult"):
                    future = self._staging_pending.pop(str(header.get("requestId")), None)
                    if future is not None and not future.done():
                        future.set_result(header)
                elif kind == "choicesResult":
                    future = self._choices_pending.pop(str(header.get("requestId")), None)
                    if future is not None and not future.done():
                        future.set_result(header)
                elif kind == "machineProofResult":
                    future = self._proof_pending.pop(str(header.get("requestId")), None)
                    if future is not None and not future.done():
                        future.set_result(header)
                elif kind == "handleMaterialized":
                    await self._deliver_handle(header, blobs)
                    # Cancellation can win either side of future delivery. The
                    # read loop owns the ACK even when no reader remains.
                    if self._codec.uses_shm and header.get("transport") == "shm":
                        name = header.get("segment")
                        if isinstance(name, str) and name:
                            await self.send({"type": "shmAck", "segments": [name]}, [])
                elif kind == "stageEvent":
                    stage_sink = self._stage_event_sinks.get(str(header.get("requestId")))
                    if stage_sink is not None:
                        # A misbehaving listener must not kill the read loop.
                        with contextlib.suppress(Exception):
                            stage_sink(header)
                elif kind == "memoryPressure":
                    pressure = self._pressure.get(str(header.get("requestId")))
                    if pressure is None:
                        raise BoundaryError("memory pressure requires a streaming lease")
                    pressure.start(header)
                elif kind == "memoryReserve":
                    if self._resumable:
                        key = InvocationKey.from_header(header)
                        if (
                            str(header.get("requestId")) != key.invocation_id
                            or self._invocation_keys.get(key.invocation_id) != key
                        ):
                            raise BoundaryError("memory reservation names no invocation")
                    self._start_lease(header)
                elif kind == "memoryRelease":
                    if self._resumable:
                        key = InvocationKey.from_header(header)
                        if (
                            str(header.get("requestId")) != key.invocation_id
                            or self._invocation_keys.get(key.invocation_id) != key
                        ):
                            raise BoundaryError("memory release names no invocation")
                    lease_key = self._lease_key(header)
                    granted = self._release_lease(lease_key, header)
                    if granted is not None:
                        await granted
                elif kind == "memoryReport":
                    self._apply_report(header)
                elif kind in (
                    "memoryReleaseCandidates",
                    "memoryReleaseResult",
                    "memoryFreeCandidates",
                    "memoryFreeResult",
                    "memoryFreeAborted",
                ):
                    if self._relay is not None:
                        self._relay.on_release_reply(header)
                    self._apply_measured(header)
                elif kind == "blobQuery":
                    if self._blob_transfer is not None:
                        await self._blob_transfer.answer_query(header)
                elif kind == "blobQueryResult":
                    if self._blob_transfer is not None:
                        self._blob_transfer.resolve_query(header)
                elif kind == "blobData":
                    if self._blob_transfer is not None:
                        await self._blob_transfer.accept_chunk(header, blobs)
                elif kind == "shmAck":
                    for name in header.get("segments", ()):
                        segment = self._sent_segments.pop(str(name), None)
                        if segment is not None:
                            release_segment(segment)
                elif kind == "heartbeatAck":
                    pass  # receipt itself already renewed the keepalive clock
                elif kind == "rebindResult":
                    future = self._rebind_future
                    if future is None or future.done():
                        raise BoundaryError("unexpected rebind result")
                    future.set_result(header)
                elif kind == "cancelAck":
                    if not self._resumable:
                        continue
                    key = InvocationKey.from_header(header)
                    registered = self._invocation_keys.get(key.invocation_id)
                    if registered != key:
                        raise BoundaryError("cancel acknowledgement names no invocation")
                    pending = self._pending.pop(key.invocation_id, None)
                    if pending is not None and not pending.done():
                        pending.cancel()
                    self._release_invocation_leases(key.invocation_id)
                    self._forget_invocation(key.invocation_id)
                elif kind == "resultAcked":
                    if not self._resumable:
                        continue
                    key = InvocationKey.from_header(header)
                    acknowledgement = self._result_acknowledgements.get(key.invocation_id)
                    if (
                        self._invocation_keys.get(key.invocation_id) != key
                        or key.invocation_id not in self._result_ack_ready
                        or acknowledgement is None
                        or acknowledgement.done()
                    ):
                        raise BoundaryError("result acknowledgement names no received result")
                    acknowledgement.set_result(None)
                    self._forget_invocation(key.invocation_id)
                elif kind == "invokeAccepted":
                    if not self._resumable:
                        continue
                    key = InvocationKey.from_header(header)
                    accepted = self._accepted_invocations.get(key.invocation_id)
                    if self._invocation_keys.get(key.invocation_id) != key or accepted is None:
                        raise BoundaryError("invocation acceptance names no invocation")
                    accepted.set()
        except WorkerDied:
            pass
        except BoundaryError:
            transport_loss = False
        finally:
            self._alive = False
            if self._resumable and transport_loss and not self._closing and self._invocation_keys:
                await self._detach_for_resume()
            else:
                await self.close()

    async def _detach_for_resume(self) -> None:
        if self._rebind_future is not None and not self._rebind_future.done():
            self._rebind_future.set_exception(WorkerDied())
        if self._telemetry is not None:
            self._telemetry.clear(self)
        if self._relay is not None:
            self._relay.close()
            self._closed_relays.append(self._relay)
        self._relay = None
        self._memory_consumers = None
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            self._keepalive_task = None
        for pending in (
            self._lazy_pending,
            self._admission_pending,
            self._conversion_pending,
            self._route_pending,
            self._function_pending,
            self._rendition_pending,
            self._staging_pending,
            self._choices_pending,
            self._proof_pending,
            self._handle_pending,
        ):
            for future in pending.values():
                if not future.done():
                    future.set_exception(WorkerDied())
            pending.clear()
        self._stage_event_sinks.clear()
        if self._blob_transfer is not None:
            self._blob_transfer.close(preserve_pins=True)
            self._reset_blob_transfer()
        if self._writer is not None:
            self._writer.close()
        self._writer = None
        self._reader = None
        if self._resume_timeout_task is None:
            self._resume_timeout_task = asyncio.create_task(self._expire_resume())

    async def _expire_resume(self) -> None:
        try:
            await asyncio.sleep(self._resume_grace)
            await self.close()
        except asyncio.CancelledError:
            pass

    async def _unwind_leases(self) -> None:
        """Release every reservation owned by this session."""
        lease_tasks = [task for task, _ in self._leases.values()]
        for task in lease_tasks:
            task.cancel()
        if lease_tasks:
            await asyncio.gather(*lease_tasks, return_exceptions=True)
        self._leases.clear()

    @staticmethod
    def _lease_key(header: Mapping[str, object]) -> tuple[str, str]:
        reservation_id = header.get("reservationId", "")
        if type(reservation_id) is not str:
            raise BoundaryError("memory reservation identity must be a string")
        return str(header.get("requestId")), reservation_id

    def _release_lease(
        self, key: tuple[str, str], report: Mapping[str, Any]
    ) -> asyncio.Task[None] | None:
        decision = self._lease_decisions.pop(key, None)
        lease = self._leases.get(key)
        if lease is None or lease[1].done():
            return None
        task, released = lease
        released.set_result(report)
        if decision is None:
            # Admission is still waiting on the governor, not the release future.
            task.cancel()
        elif decision["type"] == "memoryGrant":
            return task
        return None

    def _release_invocation_leases(self, invocation_id: str) -> None:
        for key in self._leases.keys() | self._lease_decisions.keys():
            if key[0] == invocation_id:
                self._release_lease(key, {})

    def _start_lease(self, header: dict[str, Any]) -> None:
        """Service one memoryReserve frame. The lease runs as its own task so
        the read loop keeps processing results and releases while a grant
        waits on the governor - a blocked reserve must never stall the frames
        that would unblock it."""
        lease_key = self._lease_key(header)
        request_id, reservation_id = lease_key
        identity = {
            "requestId": request_id,
            **({"reservationId": reservation_id} if reservation_id else {}),
        }
        decision = self._lease_decisions.get(lease_key)
        if decision is not None:
            task = asyncio.create_task(self.send(decision, []))
            task.add_done_callback(_retrieve_future_exception)
            return
        if lease_key in self._leases:
            return
        released: asyncio.Future[Mapping[str, Any]] = asyncio.get_running_loop().create_future()
        try:
            requests = worker_requests(header.get("requests", []), self._device_map, self._relay)
        except (KeyError, TypeError, ValueError) as exc:
            malformed_decision: dict[str, object] = {
                "type": "memoryDeny",
                **identity,
                "message": f"malformed reservation request: {exc}",
            }
            self._lease_decisions[lease_key] = malformed_decision
            task = asyncio.create_task(self.send(malformed_decision, []))
        else:
            task = asyncio.create_task(self._hold_lease(lease_key, identity, requests, released))
        self._leases[lease_key] = (task, released)
        # Cancellation before the first coroutine step also needs to retire the key.
        task.add_done_callback(lambda _: self._leases.pop(lease_key, None))

    async def _hold_lease(
        self,
        lease_key: tuple[str, str],
        identity: dict[str, str],
        requests: tuple[ReservationRequest, ...],
        released: asyncio.Future[Mapping[str, Any]],
    ) -> None:
        try:
            if self._reservations is None and lease_key[1]:
                decision: dict[str, object] = {
                    "type": "memoryDeny",
                    **identity,
                    "message": "image storage conversion requires memory admission",
                }
                self._lease_decisions[lease_key] = decision
                await self.send(decision, [])
                return
            try:
                async with admit_requests(
                    self._reservations, requests, wait=not lease_key[1]
                ) as granted:
                    decision = {
                        "type": "memoryGrant",
                        **identity,
                        "granted": grant_for_worker(granted, self._device_map),
                    }
                    pressure = None
                    if not lease_key[1] and not self._resumable and self._governor and self._relay:
                        pressure = PeerPressure(
                            self._governor,
                            self._relay,
                            self._device_map,
                            requests,
                            granted,
                            lambda h: self.send(h, []),
                        )
                        if pressure.limits:
                            self._pressure[lease_key[0]] = pressure
                            decision["pressureDevices"] = list(pressure.limits)
                    self._lease_decisions[lease_key] = decision
                    try:
                        await self.send(decision, [])
                        # Replace the grant with the resident footprint before waking waiters.
                        self._apply_report(await released)
                    finally:
                        if pressure and pressure.limits:
                            self._pressure.pop(lease_key[0]).close()
            except (BudgetExceeded, ReservationTimeout, ReservationPlanError) as exc:
                decision = {
                    "type": "memoryDeny",
                    **identity,
                    "message": str(exc),
                }
                self._lease_decisions[lease_key] = decision
                await self.send(decision, [])
        except WorkerDied:
            pass  # reservation already unwound; nobody left to notify

    def _emit(
        self,
        invocation: Invocation,
        input_stats: Mapping[str, TransferStat],
        output_stats: Mapping[str, TransferStat],
        execute_ms: float,
        round_trip_ms: float,
    ) -> None:
        if self._on_diagnostic is None:
            return

        def costs(
            stats: Mapping[str, TransferStat], types: Mapping[str, str]
        ) -> tuple[EdgeCost, ...]:
            return tuple(
                EdgeCost(
                    edge_id=edge_id,
                    type_id=types.get(edge_id, ""),
                    transport=stat.transport,
                    size_bytes=stat.size_bytes,
                    codec_ms=stat.codec_ms,
                    declared_codec=stat.declared_codec,
                    reused=stat.reused,
                    network_bytes=stat.network_bytes,
                    transfer_ms=stat.transfer_ms,
                )
                for edge_id, stat in stats.items()
            )

        input_types = {input_id: value.type_id for input_id, value in invocation.inputs.items()}
        output_types = {
            out.id: (out.type.runtime_type_id() or "")
            for out in invocation.effective_schema.outputs
        }
        self._on_diagnostic(
            BoundaryDiagnostic(
                invocation_id=invocation.invocation_id,
                node_id=invocation.node_id,
                node_type=invocation.node_type,
                pack=self._pack,
                inputs=costs(input_stats, input_types),
                outputs=costs(output_stats, output_types),
                execute_ms=execute_ms,
                round_trip_ms=round_trip_ms,
            )
        )
