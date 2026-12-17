"""Remote worker service: a pack served over the network.

    python -m dinkster_workers.service --listen HOST:PORT --manifest PATH \
        [--token-file FILE] [--asset-vault DIR] [--asset-root DIR]

Loads the pack once, listens on TCP, and serves one engine connection at a
time through the same conversation a launched child runs (host.py's
``serve_connection``). RemoteWorker (remote.py) is the engine side.

What differs from the launched-child host, and why:

- **Lifetime.** The service outlives its clients. A client disconnecting
  retains admitted invocations for the reconnect grace; ``shutdown`` or
  grace expiry ends the conversation, never the process. Stopping the
  service is the operator's action (signal), not a peer's frame. Pack state - loaded
  consumers, resident models - survives across conversations, so a
  reconnecting engine finds warm caches, and the relay re-announces them
  through the new hello.
- **Authentication.** A launched child inherits a one-time secret through
  its environment; a network peer cannot. The service requires a
  pre-shared token (file or ``DINKSTER_REMOTE_TOKEN``), presented by the
  client as its first bytes and compared constant-time. The token
  authenticates; it does not encrypt. Pass ``--tls-cert``/``--tls-key``
  to wrap the stream in server-authenticating TLS (the engine pins the
  certificate via ``tls_ca_file`` in remotes.toml), or deploy behind an
  authenticated tunnel (WireGuard, SSH, mTLS proxy). The
  token-first-bytes shape is deliberate: transport security wraps the
  socket without touching the protocol - over TLS the token is simply
  the first decrypted bytes.
- **Negotiation.** A launched pair ships as one build and needs none. A
  remote peer may not: the client opens with ``clientHello`` naming its
  protocol version, and the service answers hello with its own version and
  ``payloadTransports``. Mismatches are refused before any value crosses.
- **No shared memory.** Payloads are inline in the frame, both directions
  (``use_shm=False`` to send, ``accept_shm=False`` to refuse): a segment
  *name* from another machine would attach to unrelated local memory.
- **Liveness.** TCP alone cannot tell an idle peer from a vanished one:
  a half-open connection from a crashed or partitioned engine would hold
  the conversation slot forever. The service hello advertises
  ``leaseTtl``; the engine heartbeats well inside it while idle, and each
  side treats a peer silent for a full TTL as gone - the engine aborts
  and lets its reconnect supervisor redial, the service evicts and frees
  the slot.

One conversation at a time, held by a TTL lease: concurrent clients would
share one pack's consumers with two governors, each translating devices
into its own namespace, so a second engine is refused with a frame naming
the current holder. Any received traffic renews the lease; a holder silent
past ``--lease-ttl`` is evicted (its transport aborted, pack state kept
warm for the next engine). Concurrent multi-engine execution stays out of
scope (DESIGN 3.10 governance).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import logging
import math
import os
import signal
import ssl
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Protocol, cast

from dinkster_assets import (
    AssetVault,
    DeclaredAsset,
    resolver_from_env,
    use_declared_asset_pack,
)
from dinkster_assets.declared import ROOT_ENV, VAULT_ENV
from dinkster_caches import DEFAULT_VALUE_STORE_BYTES, BudgetedDiskCAS
from dinkster_memory import (
    InvocationView,
    ReservationPlanner,
    ReservationRequest,
    Shedder,
    parse_size,
)
from dinkster_protocol import (
    AdmissionInvocation,
    AdmissionResult,
    Invocation,
    InvocationResult,
    LazyStatusInvocation,
    LazyStatusResult,
    OnInvocationEvent,
)
from dinkster_schema import (
    Node,
    NodeSchema,
    build_node_types,
    build_schemas,
    configure_logging_from_env,
    install_stream_capture,
)
from dinkster_store.primitives import read_text
from dinkster_values import TypeRegistry, process_instance_token

from .boundary import PROTOCOL_VERSION, BoundaryError, ValueCodec, read_frame, write_frame
from .host import (
    load_choices,
    load_extension_contributions,
    load_pack,
    load_planner,
    load_source_staging,
    parse_comfy_args,
    serve_connection,
)
from .host_memory import HostMemoryClient
from .in_process import InProcessWorker
from .manifest import (
    GenerationProvider,
    PackManifest,
    VisionProvider,
    add_pack_root_to_import_path,
    load_manifest,
)
from .resume import DEFAULT_RESUME_GRACE_S, ResumableConversation
from .staging import AssetStagingService

log = logging.getLogger("dinkster.workers.service")

REMOTE_TOKEN_ENV = "DINKSTER_REMOTE_TOKEN"
_MIN_TOKEN_CHARS = 16
_AUTH_TIMEOUT_S = 10.0
_HELLO_TIMEOUT_S = 30.0
DEFAULT_LEASE_TTL_S = 45.0
_MIN_LEASE_TTL_S = 3.0

READY_LINE_PREFIX = "DINKSTER-SERVICE-LISTENING "
"""Printed to stdout once the socket is bound: ``DINKSTER-SERVICE-LISTENING
tcp:HOST:PORT``. Launchers and tests read the actual port from it when
binding port 0."""


class ServiceError(Exception):
    """The service could not be configured or started."""


class MachineProver(Protocol):
    """This machine's account proof for engines that ask (see remote.py)."""

    async def maintain(self) -> None:
        """Keep a current issuer assertion until cancelled."""
        ...

    async def prove(self, engine_instance_id: str, nonce: bytes) -> Mapping[str, str] | None:
        """``assertion`` and a ``signature`` over remote.machine_hello_message, or
        None while this install is not signed in with machine permission."""
        ...


def _resolve_token(token_file: str | None) -> bytes:
    if token_file is not None:
        token = read_text(Path(token_file), encoding="utf-8").strip()
    else:
        token = os.environ.get(REMOTE_TOKEN_ENV, "")
    if len(token) < _MIN_TOKEN_CHARS:
        raise ServiceError(
            f"remote service requires a token of at least {_MIN_TOKEN_CHARS} "
            f"characters (from --token-file or ${REMOTE_TOKEN_ENV}); refusing "
            "to serve unauthenticated"
        )
    return token.encode("utf-8")


def _build_server_tls(cert_file: str, key_file: str) -> ssl.SSLContext:
    """A server-authenticating TLS context from a PEM cert/key pair. The
    client authenticates with the pre-shared token inside the encrypted
    stream, so no client certificate is requested."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        context.load_cert_chain(certfile=cert_file, keyfile=key_file)
    except (OSError, ssl.SSLError) as exc:
        raise ServiceError(
            f"cannot load TLS certificate (--tls-cert {cert_file}, --tls-key {key_file}): {exc}"
        ) from exc
    return context


class _GroupedInProcessWorker(InProcessWorker):
    """InProcessWorker hosting a group of packs in one shared remote service process."""

    def __init__(
        self,
        node_types: Mapping[str, type[Node]],
        registry: TypeRegistry,
        *,
        node_owners: Mapping[str, str],
        sub_workers: Sequence[InProcessWorker],
        combo_choices: Mapping[str, tuple[str, ...]],
        lazy_choices: Mapping[str, Callable[[], Sequence[str]]],
        memory_consumers: Mapping[str, Shedder],
        registered_types: tuple[str, ...],
        schemas: Mapping[str, NodeSchema],
    ) -> None:
        first_attn_cap = next(
            (w.attention_capabilities for w in sub_workers if w.attention_capabilities is not None),
            None,
        )
        first_attn_tok = next(
            (w.attention_route_token for w in sub_workers if w.attention_route_token is not None),
            None,
        )
        first_attn_rt = next(
            (w.attention_runtime for w in sub_workers if w.attention_runtime is not None),
            None,
        )
        super().__init__(
            node_types,
            registry,
            attention_capabilities=first_attn_cap,
            attention_route_token=first_attn_tok,
            attention_runtime=first_attn_rt,
            combo_choices=combo_choices,
            lazy_choices=lazy_choices,
            memory_consumers=memory_consumers,
            registered_types=registered_types,
            schemas=schemas,
        )
        self._node_owners = dict(node_owners)

    async def invoke(
        self,
        invocation: Invocation,
        on_event: OnInvocationEvent | None = None,
    ) -> InvocationResult:
        owner = self._node_owners.get(invocation.node_type)
        if owner is not None:
            with use_declared_asset_pack(owner):
                return await super().invoke(invocation, on_event=on_event)
        return await super().invoke(invocation, on_event=on_event)

    async def check_lazy_status(
        self,
        invocation: LazyStatusInvocation,
        on_event: OnInvocationEvent | None = None,
    ) -> LazyStatusResult:
        owner = self._node_owners.get(invocation.node_type)
        if owner is not None:
            with use_declared_asset_pack(owner):
                return await super().check_lazy_status(invocation, on_event=on_event)
        return await super().check_lazy_status(invocation, on_event=on_event)

    async def validate_admission(
        self,
        invocation: AdmissionInvocation,
        on_event: OnInvocationEvent | None = None,
    ) -> AdmissionResult:
        owner = self._node_owners.get(invocation.node_type)
        if owner is not None:
            with use_declared_asset_pack(owner):
                return await super().validate_admission(invocation, on_event=on_event)
        return await super().validate_admission(invocation, on_event=on_event)


def _detect_gpu_capabilities() -> tuple[int, int, str]:
    """Detect local GPU count, total VRAM bytes, and GPU class without hard-requiring torch."""
    if (
        os.environ.get("DINKSTER_ACCELERATOR") == "cpu"
        or os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    ):
        return 0, 0, ""
    try:
        import torch

        cuda_api = cast("Any", torch.cuda)
        if bool(cuda_api.is_available()):
            count = int(cuda_api.device_count())
            if count > 0:
                props: Any = cuda_api.get_device_properties(0)
                total_vram = sum(
                    int(cuda_api.get_device_properties(idx).total_memory) for idx in range(count)
                )
                return count, total_vram, str(getattr(props, "name", ""))
    except Exception:  # noqa: BLE001
        pass
    return 1, 0, ""


async def run_service(
    host: str,
    port: int,
    manifest_path: str | Sequence[str],
    token: bytes,
    *,
    group_name: str | None = None,
    tls: ssl.SSLContext | None = None,
    value_store_root: Path | None = None,
    value_store_bytes: int = DEFAULT_VALUE_STORE_BYTES,
    lease_ttl: float = DEFAULT_LEASE_TTL_S,
    resume_grace: float = DEFAULT_RESUME_GRACE_S,
    machine_prover: MachineProver | None = None,
    host_memory: HostMemoryClient | None = None,
) -> None:
    if lease_ttl != 0 and not (math.isfinite(lease_ttl) and lease_ttl >= _MIN_LEASE_TTL_S):
        # The engine heartbeats at clamp(ttl/3, 1s, 15s): a positive TTL
        # below the floor's margin would evict every healthy idle session.
        raise ServiceError(
            f"--lease-ttl must be 0 (disabled) or at least "
            f"{_MIN_LEASE_TTL_S:g} seconds, got {lease_ttl:g}"
        )
    if not (math.isfinite(resume_grace) and resume_grace >= 0):
        raise ServiceError(f"--resume-grace must be non-negative, got {resume_grace:g}")
    manifest_paths = (manifest_path,) if isinstance(manifest_path, str) else tuple(manifest_path)
    if not manifest_paths:
        raise ServiceError("run_service requires at least one --manifest path")
    manifests: list[PackManifest] = [load_manifest(Path(p)) for p in manifest_paths]
    # One store for the process lifetime, shared across conversations, so a
    # reconnecting engine finds the blobs earlier conversations landed.
    value_store = (
        BudgetedDiskCAS(value_store_root, max_bytes=value_store_bytes)
        if value_store_root is not None
        else None
    )
    vault_root = os.environ.get(VAULT_ENV, "")
    asset_staging = AssetStagingService(
        vault=AssetVault(vault_root) if vault_root else None,
        resolver=resolver_from_env(),
    )
    if len(manifests) == 1 and group_name is None:
        manifest = manifests[0]
        add_pack_root_to_import_path(manifest, sys.path)
        worker, registry, node_classes, arm_workers = load_pack(manifest)
        with use_declared_asset_pack(manifest.name):
            planner = load_planner(manifest)
            consumers = worker.memory_consumers
            source_staging = load_source_staging(manifest)
            choices = load_choices(manifest)
            static_choices = dict(choices.static)
            lazy_choices = dict(choices.lazy)
            extension_contributions = load_extension_contributions(manifest)
            schemas = build_schemas(node_classes)
        service_pack_name = manifest.name
        supported_packs = [manifest.name]
        body_arms = dict(manifest.arms)
        vision_providers: tuple[VisionProvider, ...] = manifest.vision_providers
        generation_providers: tuple[GenerationProvider, ...] = manifest.generation_providers
        record_namespaces = list(dict.fromkeys((*manifest.namespaces, *manifest.type_namespaces)))
        declared_assets: tuple[DeclaredAsset, ...] = manifest.assets
    else:
        sub_workers: list[InProcessWorker] = []
        registries: list[TypeRegistry] = []
        merged_node_types: dict[str, type[Node]] = {}
        node_owners: dict[str, str] = {}
        merged_schemas: dict[str, NodeSchema] = {}
        merged_consumers: dict[str, Shedder] = {}
        static_choices: dict[str, tuple[str, ...]] = {}
        lazy_choices: dict[str, Callable[[], Sequence[str]]] = {}
        merged_arm_workers: dict[str, InProcessWorker] = {}
        body_arms: dict[str, tuple[str, ...]] = {}
        vision_list: list[VisionProvider] = []
        generation_list: list[GenerationProvider] = []
        ns_list: list[str] = []
        assets_list: list[DeclaredAsset] = []
        ext_list: list[Any] = []
        reg_types: list[str] = []
        planners: dict[str, ReservationPlanner] = {}
        source_staging = None
        for m in manifests:
            add_pack_root_to_import_path(m, sys.path)
            w, reg, nclasses, aworkers = load_pack(m)
            sub_workers.append(w)
            registries.append(reg)
            reg_types.extend(w.registered_types)
            with use_declared_asset_pack(m.name):
                pack_planner = load_planner(m)
                if pack_planner is not None:
                    planners[m.name] = pack_planner
                if source_staging is None:
                    source_staging = load_source_staging(m)
                for k, v in w.memory_consumers.items():
                    if any(v is existing for existing in merged_consumers.values()):
                        continue
                    name = f"{m.name}:{k}" if k in merged_consumers else k
                    if name in merged_consumers:
                        raise ServiceError(f"duplicate grouped memory consumer {name!r}")
                    merged_consumers[name] = v
                ch = load_choices(m)
                static_choices.update(ch.static)
                lazy_choices.update(ch.lazy)
                ext_list.extend(load_extension_contributions(m))
                nt_map = build_node_types(nclasses)
                sc_map = build_schemas(nclasses)
                for nt, cls in nt_map.items():
                    if nt in merged_node_types:
                        raise ServiceError(f"duplicate node type {nt!r} across grouped manifests")
                    merged_node_types[nt] = cls
                    node_owners[nt] = m.name
                merged_schemas.update(sc_map)
            merged_arm_workers.update(aworkers)
            for arm_k, arm_v in dict(m.arms).items():
                body_arms[arm_k] = tuple(dict.fromkeys((*body_arms.get(arm_k, ()), *arm_v)))
            vision_list.extend(m.vision_providers)
            generation_list.extend(m.generation_providers)
            ns_list.extend((*m.namespaces, *m.type_namespaces))
            assets_list.extend(m.assets)

        def plan_group(invocation: InvocationView) -> Sequence[ReservationRequest]:
            owner = node_owners[invocation.node_type]
            plan = planners.get(owner)
            if plan is None:
                return ()
            with use_declared_asset_pack(owner):
                return plan(invocation)

        planner = plan_group
        for reg in registries:
            for peer in registries:
                if peer is not reg:
                    reg.inherit_types(peer)
        registry = registries[0]
        worker = _GroupedInProcessWorker(
            merged_node_types,
            registry,
            node_owners=node_owners,
            sub_workers=sub_workers,
            combo_choices=static_choices,
            lazy_choices=lazy_choices,
            memory_consumers=merged_consumers,
            registered_types=tuple(dict.fromkeys(reg_types)),
            schemas=merged_schemas,
        )
        consumers = worker.memory_consumers
        extension_contributions = tuple(ext_list)
        schemas = merged_schemas
        arm_workers = merged_arm_workers
        service_pack_name = group_name or manifests[0].name
        supported_packs = [m.name for m in manifests]
        vision_providers = tuple(vision_list)
        generation_providers = tuple(generation_list)
        record_namespaces = list(dict.fromkeys(ns_list))
        declared_assets = tuple(assets_list)

    gpu_count, vram_bytes, gpu_class = _detect_gpu_capabilities()
    if host_memory is not None:
        await host_memory.bind(consumers)
    # One engine owns the loaded pack. Its logical conversation can outlive
    # a physical socket only while admitted invocations remain resumable.
    admission_lock = asyncio.Lock()
    active: ResumableConversation | None = None
    active_transports: tuple[str, ...] | None = None
    conversation_tasks: set[asyncio.Task[None]] = set()
    process_resource_tasks: set[asyncio.Task[None]] = set()
    process_acknowledged_invocations: set[asyncio.Task[None]] = set()
    process_maintenance_operations: set[tuple[object, str]] = set()

    async def serve_resumable(
        conversation: ResumableConversation,
        codec: ValueCodec,
        transports: list[str],
        persistent: bool,
        initial_reader: asyncio.StreamReader,
        initial_writer: asyncio.StreamWriter,
    ) -> None:
        nonlocal active, active_transports
        try:
            with use_declared_asset_pack(manifests[0].name):
                await serve_connection(
                    initial_reader,
                    initial_writer,
                    pack_name=service_pack_name,
                    worker=worker,
                    schemas=schemas,
                    planner=planner,
                    consumers=consumers,
                    host_memory=host_memory,
                    source_staging=source_staging,
                    choices=static_choices,
                    lazy_choices=lazy_choices,
                    extension_contributions=extension_contributions,
                    codec=codec,
                    arm_workers=arm_workers,
                    body_arms=body_arms,
                    vision_providers=vision_providers,
                    generation_providers=generation_providers,
                    hello_extra={
                        "protocol": PROTOCOL_VERSION,
                        "payloadTransports": transports,
                        "leaseTtl": lease_ttl,
                        "resumeGrace": resume_grace,
                        "recordNamespaces": record_namespaces,
                        "supportedPacks": supported_packs,
                        "gpuCount": gpu_count,
                        "vramBytes": vram_bytes,
                        **({"gpuClass": gpu_class} if gpu_class else {}),
                    },
                    asset_staging=asset_staging,
                    declared_assets=declared_assets,
                    value_store=value_store if persistent else None,
                    resume=conversation,
                    process_resource_tasks=process_resource_tasks,
                    process_acknowledged_invocations=process_acknowledged_invocations,
                    process_maintenance_operations=process_maintenance_operations,
                    machine_proof=(
                        partial(machine_prover.prove, conversation.engine_instance_id)
                        if machine_prover is not None
                        else None
                    ),
                    enable_soft_handles=True,
                )
        finally:
            await conversation.close()
            async with admission_lock:
                if active is conversation:
                    active = None
                    active_transports = None

    async def on_connect(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal active, active_transports
        try:
            presented = await asyncio.wait_for(
                reader.readexactly(len(token)), timeout=_AUTH_TIMEOUT_S
            )
        except (TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            writer.close()
            return
        if not hmac.compare_digest(presented, token):
            writer.close()
            return
        ssl_object = writer.get_extra_info("ssl_object")
        if ssl_object is not None:
            # Only after auth, so an unauthenticated prober leaves no line.
            log.info(
                "authenticated connection from %s over %s",
                writer.get_extra_info("peername"),
                ssl_object.version(),
            )
        try:
            frame = await asyncio.wait_for(read_frame(reader), timeout=_HELLO_TIMEOUT_S)
            if frame is None or frame[0].get("type") != "clientHello":
                writer.close()
                return
            client_protocol = frame[0].get("protocol")
            if type(client_protocol) is not int or client_protocol != PROTOCOL_VERSION:
                await write_frame(
                    writer,
                    {
                        "type": "error",
                        "message": (
                            f"protocol mismatch: service speaks {PROTOCOL_VERSION}, "
                            f"client spoke {client_protocol}"
                        ),
                    },
                    [],
                )
                writer.close()
                return
            engine = frame[0].get("engine")
            if not isinstance(engine, Mapping):
                raise BoundaryError("clientHello engine identity is malformed")
            engine_fields = cast("Mapping[str, object]", engine)
            engine_instance_id = engine_fields.get("instanceId")
            raw_label = engine_fields.get("label")
            resumable = engine_fields.get("resumable", False)
            resume_worker_instance = engine_fields.get("resumeWorkerInstance")
            if type(engine_instance_id) is not str or not engine_instance_id:
                raise BoundaryError("clientHello engine instanceId must be a non-empty string")
            if type(raw_label) is not str or not raw_label:
                raise BoundaryError("clientHello engine label must be a non-empty string")
            if type(resumable) is not bool:
                raise BoundaryError("clientHello engine resumable must be a boolean")
            if resume_worker_instance is not None and (
                type(resume_worker_instance) is not str or not resume_worker_instance
            ):
                raise BoundaryError(
                    "clientHello engine resumeWorkerInstance must be a non-empty string"
                )
            client_transports_raw = frame[0].get("payloadTransports")
            if not isinstance(client_transports_raw, list):
                raise BoundaryError("clientHello payloadTransports must be a list of strings")
            transport_entries = cast("list[object]", client_transports_raw)
            if not all(type(item) is str for item in transport_entries):
                raise BoundaryError("clientHello payloadTransports must be a list of strings")
            client_transports = tuple(cast("list[str]", transport_entries))
            if len(client_transports) != len(set(client_transports)):
                raise BoundaryError("clientHello payloadTransports must be unique")
            refusal: str | None = None
            conversation: ResumableConversation | None = None
            is_new = False
            async with admission_lock:
                if active is not None and not active.connected and not active.has_records:
                    await active.close()
                    active = None
                    active_transports = None
                if (
                    active is not None
                    and active.connected
                    and lease_ttl > 0
                    and time.monotonic() - active.last_activity > lease_ttl
                ):
                    log.info(
                        "detaching engine %s (idle %.0fs > lease ttl %.0fs)",
                        active.label,
                        time.monotonic() - active.last_activity,
                        lease_ttl,
                    )
                    await active.detach(active.owner_epoch)
                if active is not None and active.engine_instance_id == engine_instance_id:
                    if resume_worker_instance != active.worker_instance:
                        refusal = "resume refused: daemon process identity does not match"
                    elif active_transports != client_transports:
                        refusal = "resume refused: payload transport offer changed"
                    else:
                        conversation = active
                elif active is not None:
                    idle = time.monotonic() - active.last_activity
                    refusal = f"service is busy: leased to engine {active.label} (idle {idle:.0f}s"
                    refusal += f", lease ttl {lease_ttl:.0f}s)" if lease_ttl > 0 else ")"
                else:
                    conversation = ResumableConversation(
                        engine_instance_id,
                        raw_label,
                        process_instance_token(),
                        grace=resume_grace if resumable else 0,
                    )
                    active = conversation
                    active_transports = client_transports
                    is_new = True
                if conversation is not None:
                    try:
                        await conversation.attach(reader, writer)
                        if is_new:
                            persistent = value_store is not None and (
                                "persistentCas" in client_transports
                            )
                            codec = ValueCodec(
                                registry,
                                use_shm=False,
                                accept_shm=False,
                                value_store=value_store if persistent else None,
                            )
                            if "cas" in client_transports:
                                codec.enable_cas()
                            if persistent:
                                codec.enable_persistent_cas()
                            transports = ["inline", "cas"]
                            if persistent:
                                transports.append("persistentCas")
                            conversation.start_host()
                            task = asyncio.create_task(
                                serve_resumable(
                                    conversation,
                                    codec,
                                    transports,
                                    persistent,
                                    reader,
                                    writer,
                                )
                            )
                            conversation_tasks.add(task)
                            task.add_done_callback(conversation_tasks.discard)
                    except BaseException:
                        if is_new:
                            await conversation.close()
                            if active is conversation:
                                active = None
                                active_transports = None
                        else:
                            await conversation.detach(conversation.owner_epoch)
                        raise
            if refusal is not None:
                await write_frame(writer, {"type": "error", "message": refusal}, [])
                writer.close()
        except (BoundaryError, ConnectionError, TimeoutError) as exc:
            with contextlib.suppress(Exception):
                await write_frame(writer, {"type": "error", "message": str(exc)}, [])
            writer.close()

    if tls is not None:
        # A failed handshake must never wedge the accept loop; the timeout
        # frees the slot the way the auth timeout does for plaintext.
        server = await asyncio.start_server(
            on_connect, host=host, port=port, ssl=tls, ssl_handshake_timeout=_AUTH_TIMEOUT_S
        )
    else:
        server = await asyncio.start_server(on_connect, host=host, port=port)
    bound = server.sockets[0].getsockname()
    if tls is not None:
        log.info("TLS enabled (minimum %s)", tls.minimum_version.name)
    print(f"{READY_LINE_PREFIX}tcp:{bound[0]}:{bound[1]}", flush=True)

    async def watchdog() -> None:
        # A holder on a half-open transport never triggers a read error, so
        # nothing else would notice it; poll well inside the TTL and evict
        # proactively, rather than only when the next engine happens to dial.
        poll = min(lease_ttl / 4.0, 5.0)
        while True:
            await asyncio.sleep(poll)
            async with admission_lock:
                stale = active
                if (
                    stale is not None
                    and stale.connected
                    and time.monotonic() - stale.last_activity > lease_ttl
                ):
                    log.info(
                        "detaching engine %s (idle %.0fs > lease ttl %.0fs)",
                        stale.label,
                        time.monotonic() - stale.last_activity,
                        lease_ttl,
                    )
                    await stale.detach(stale.owner_epoch)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    if sys.platform != "win32":
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop.set)
    watchdog_task = asyncio.create_task(watchdog()) if lease_ttl > 0 else None
    proof_task = (
        asyncio.create_task(machine_prover.maintain()) if machine_prover is not None else None
    )
    try:
        async with server:
            await stop.wait()
    finally:
        for task in (watchdog_task, proof_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        if active is not None:
            await active.close()
        if conversation_tasks:
            await asyncio.gather(*conversation_tasks, return_exceptions=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dinkster remote worker service")
    parser.add_argument(
        "--listen",
        required=True,
        help="HOST:PORT to listen on (port 0 binds an ephemeral port, announced on stdout)",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        action="append",
        help="path to a pack's dinkster-pack.toml (repeatable when serving a multi-pack --group)",
    )
    parser.add_argument(
        "--group",
        help="logical group name announced when hosting multiple --manifest packs in one daemon",
    )
    parser.add_argument(
        "--comfy-args-json",
        type=parse_comfy_args,
        default=(),
        metavar="JSON",
        help="validated ComfyUI argv as one JSON array, for packs that read "
        "ComfyUI's import-time CLI (e.g. the compat pack)",
    )
    parser.add_argument(
        "--token-file",
        help=f"file containing the pre-shared token (default: ${REMOTE_TOKEN_ENV})",
    )
    parser.add_argument(
        "--tls-cert",
        help="PEM certificate (chain) presented to connecting engines; "
        "requires --tls-key. Engines pin it via tls_ca_file in "
        "remotes.toml. Generate a self-signed one with: openssl req -x509 "
        "-newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 3650 "
        '-subj "/CN=NAME" -addext "subjectAltName=IP:ADDR,DNS:HOST"',
    )
    parser.add_argument(
        "--tls-key",
        help="PEM private key for --tls-cert",
    )
    parser.add_argument(
        "--account-root",
        help="managed install root of a Dinkster install signed in on this machine "
        "with machine permission (dinkster account login with a machine client). "
        "While it stays signed in, engines verify with the identity service that "
        "this service runs on a machine of that account and may send that "
        "account's secrets without marking it. Requires --tls-cert; services "
        "come from $DINKSTER_SERVICES and $DINKSTER_ACCOUNT_IDENTITY_BASE",
    )
    parser.add_argument(
        "--asset-vault",
        help="directory for this service's verified asset vault (sets "
        f"${VAULT_ENV}; created if missing). Declared assets the engine "
        "stages land here, and pack code reads them through the same "
        "store chain a local worker uses. Without it the service cannot "
        "stage - engines refuse to dispatch nodes whose declared assets "
        "are not already readable",
    )
    parser.add_argument(
        "--asset-root",
        help="indexed asset library root for read-only resolution (sets "
        f"${ROOT_ENV}). An operator-managed store the service reads but "
        "never writes",
    )
    parser.add_argument(
        "--value-store",
        help="directory for this service's persistent value store (created "
        "if missing). Large boundary values land here once and later runs "
        "reference them by digest instead of re-sending the bytes. Without "
        "it every conversation starts cold and repeat values re-cross the "
        "network",
    )
    parser.add_argument(
        "--value-store-budget",
        type=parse_size,
        default=DEFAULT_VALUE_STORE_BYTES,
        metavar="SIZE",
        help="byte budget for --value-store with an optional K/M/G/T suffix "
        "(default 10G); least recently used blobs are evicted beyond it",
    )
    parser.add_argument(
        "--lease-ttl",
        type=float,
        default=DEFAULT_LEASE_TTL_S,
        metavar="SECONDS",
        help="engine lease: a connected engine silent for this many seconds "
        "is evicted and the slot freed for the next engine (engines "
        "heartbeat automatically while idle, so only a crashed or "
        f"partitioned engine goes silent); minimum {_MIN_LEASE_TTL_S:g}, or "
        "0 to disable eviction so a busy refusal lasts until the holder "
        f"disconnects (default {DEFAULT_LEASE_TTL_S:g})",
    )
    parser.add_argument(
        "--resume-grace",
        type=float,
        default=DEFAULT_RESUME_GRACE_S,
        metavar="SECONDS",
        help="time to retain admitted invocations for the same engine to "
        f"reconnect after a network loss (default {DEFAULT_RESUME_GRACE_S:g})",
    )
    args = parser.parse_args()
    # Logging rides the environment across the process boundary: the host
    # exports DINKSTER_LOG_LEVEL/DINKSTER_LOG and subprocess launches inherit it,
    # so pack log lines land on the shared stderr with their origin intact.
    configure_logging_from_env(os.environ)
    # Node stdout/stderr still reaches this service's terminal, and while a
    # node executes it is also forwarded as attributed execution log events.
    install_stream_capture()
    host, _, port_text = args.listen.rpartition(":")
    if not host or not port_text.isdigit():
        parser.error(f"malformed --listen (want HOST:PORT): {args.listen!r}")
    if bool(args.tls_cert) != bool(args.tls_key):
        parser.error("--tls-cert and --tls-key must be given together")
    tls = _build_server_tls(args.tls_cert, args.tls_key) if args.tls_cert else None
    machine_prover = None
    if args.account_root:
        if tls is None:
            parser.error("--account-root requires --tls-cert and --tls-key")
        # The account install belongs to the full Dinkster application, which
        # a bare pack service does not need unless it proves an account.
        from dinkster.machine_identity import AccountMachineProver

        try:
            machine_prover = AccountMachineProver.from_environment(
                Path(args.account_root), Path(args.tls_cert)
            )
        except (OSError, ValueError) as exc:
            raise ServiceError(f"cannot use --account-root {args.account_root}: {exc}") from exc
    # The flags land in the SAME environment variables a launched isolated
    # worker inherits (declared.py's store chain), so a daemon-hosted pack
    # resolves declared assets identically to local execution. An operator
    # may also export the variables directly (including DINKSTER_MOUNTS_SNAPSHOT,
    # which has no flag - snapshots are files an engine host maintains).
    if args.asset_vault:
        os.environ[VAULT_ENV] = args.asset_vault
    if args.asset_root:
        os.environ[ROOT_ENV] = args.asset_root
    token = _resolve_token(args.token_file)
    # Pin the pack bootstrap's argv to the explicit operator-supplied ComfyUI
    # arguments, exactly like the launched worker host does. This applies even
    # to the empty tuple, so no service argument can leak into ComfyUI's
    # import-time parser.
    sys.argv[:] = [sys.argv[0], *args.comfy_args_json]

    async def serve() -> None:
        endpoint = os.environ.pop("DINKSTER_HOST_MEMORY_ENDPOINT", None)
        # Losing the supervisor invalidates grants even for in-flight native calls.
        memory = (
            await HostMemoryClient.connect(endpoint, partial(os._exit, 1)) if endpoint else None
        )
        try:
            await run_service(
                host,
                int(port_text),
                args.manifest[0] if len(args.manifest) == 1 and not args.group else args.manifest,
                token,
                group_name=args.group,
                tls=tls,
                value_store_root=Path(args.value_store) if args.value_store else None,
                value_store_bytes=args.value_store_budget,
                lease_ttl=args.lease_ttl,
                resume_grace=args.resume_grace,
                machine_prover=machine_prover,
                host_memory=memory,
            )
        finally:
            if memory is not None:
                await memory.close()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
