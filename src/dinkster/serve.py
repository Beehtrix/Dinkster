"""dinkster-serve: run a Dinkster server from a composed node-pack set.

The umbrella package owns this wiring (server + workers + caches + pack
composition); dinkster-server itself stays policy/protocol-only and never picks
concrete workers or caches for you. Each ``--pack`` runs out-of-process as an
IsolatedWorker by default. Trusted installed first-party packs may run in-process
in the shared Dinkster environment.

Startup is PROGRESSIVE: the port binds on a zero-node diagnostic surface,
then installed catalogs are announced without starting their workers, and
each announcement grows /api/nodes, bumps the surface epoch, and emits
{"type": "schema_changed", "epoch": N} - clients interact immediately
instead of waiting for every pack import (the ComfyUI startup-delta
failure). /api/health narrates in-flight composition ("composition":
{"done", "total", "phase"}) for the supervisor to mirror.

Pack failures are RECORDED, not fatal (unless --strict-packs): a pack
that fails to compose - bad manifest, worker death, schema refusal,
namespace collision - lands as {"state": "failed", "error"} on
/api/composition plus a non-droppable pack_failed event, and every pack
that did load serves. Never silently degraded: the error is cached for
the process lifetime so clients can correlate missing node types with
"failed to load: <why>" instead of "unknown node" (the ComfyUI failure
this fixes: extensions that broke at import just... weren't there). The
installed default packs follow the same failure-isolated path as every other pack.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import importlib
import json
import logging
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from uuid import UUID

from aiohttp import web
from dinkster_assets import (
    AssetVault,
    AssetWriter,
    LibraryStore,
    MountConfiguration,
    MountDef,
    MountsError,
    MountTable,
    ProvenanceStore,
    PublicAcquisitionReceiptStore,
    ResolverIndexError,
    ResolverSubscriptionStore,
    is_digest,
    load_mounts,
    load_output_mount,
    require_region,
)
from dinkster_assets.produced import ProducedAssetInventory
from dinkster_assets.resolution import ResolutionStore
from dinkster_caches import DEFAULT_DISK_CACHE_BYTES, BudgetedDiskCAS
from dinkster_engine import Engine
from dinkster_graph import GraphNode
from dinkster_inference_wire import (
    OpenAICompatibility,
    OpenAIGenerationProvider,
)
from dinkster_inference_wire.devices import nvidia_compute_dtypes
from dinkster_library import EngineLifetime, LibraryClient, LibraryError
from dinkster_memory import (
    BudgetsError,
    GovernorReservationService,
    MemoryGovernor,
    ReportedTelemetry,
    load_budgets,
    parse_size,
)
from dinkster_protocol import AttentionPolicy, validate_attention_policy
from dinkster_registry import ArtifactError, InstallError
from dinkster_schema import (
    LOG_LEVEL_ENV,
    LOG_OVERRIDES_ENV,
    canonical_name,
    configure_logging,
    core_logger,
    validate_name,
)
from dinkster_security.auth import machine_access_enabled
from dinkster_security.configuration import (
    add_entry_arguments,
    configured_authenticator,
    parse_positive_float,
)
from dinkster_security.host import SecurityHost
from dinkster_security.machine_access import MachineAccessPolicy
from dinkster_server import (
    SETTINGS_CATEGORIES,
    STATE_KEY,
    ExecutionJournal,
    HistoryStore,
    JournalStore,
    PathRedactor,
    PrincipalPermissionStore,
    RuntimeSettings,
    ServerLibrary,
    SettingsError,
    SettingsSource,
    TrainingSessionStore,
    comfy_dtype_args,
    create_app,
    load_settings,
    principal_for,
    resolve_scope,
    validate_comfy_args,
    write_node_table_record,
)
from dinkster_server.cleanup import CleanupPolicy, EngineReferences
from dinkster_server.image_document import InvalidDocument, validate_document
from dinkster_server.library import ASSET_GRANTS_KEY, run_owned_thread
from dinkster_server.queue import Job
from dinkster_server.workflow_facts import is_node_number, number_write_refusal
from dinkster_values import MEBIBYTE
from dinkster_workers import (
    ManifestError,
    PackManifest,
    SandboxPolicy,
    SingleJobMultiGpuConfig,
    ensure_pack_venv,
    load_manifest,
    normalize_egress_origin,
    resolve_accelerator,
)
from dinkster_workers.catalog import read_catalog
from dinkster_workers.doctor import prepare_catalog
from dinkster_workers.provision import workspace_packages_for

from .account import AccountSession
from .account_api import add_account_routes
from .activation import add_activation_routes
from .benchmark import (
    BenchmarkAssembler,
    HardwareSampler,
    instrument_engine_factory,
    write_record,
)
from .compose import (
    CompositionError,
    PackDelta,
    PackSpec,
    RemoveResult,
    ServingComposer,
    cuda_vram_budgets,
    default_pack_ids,
    default_pack_spec,
    order_pack_entries_by_requirements,
    resolve_manifest_path,
)
from .frontend import discover_frontend_bundle, install_frontend
from .generation_api import GenerationModel, GenerationService, add_generation_routes
from .generation_packs import load_generation_packs
from .guess_api import add_guess_routes
from .installer import Installer
from .machine_identity import IdentityMachineIssuer
from .model_downloads import QUICKSTART_CHECKPOINT, ModelDownloads, shared_model_mounts
from .model_downloads_api import add_model_download_routes
from .model_licenses_api import add_model_license_routes
from .mounts_api import MountService, add_mount_routes
from .pack_install_api import add_pack_install_routes
from .reload_api import add_reload_routes, apply_reload
from .remote_reconnect import RemoteReconnectSupervisor
from .remotes import RemotesError, RemoteSpec, load_remotes
from .resolver_api import add_resolver_index_routes
from .services import Services, resolve_services
from .setup import ensure_default_mounts
from .storelock import hold_lock
from .template_model_sources import TemplateModelSources
from .watch import PackWatcher
from .workflow_requirements_api import add_workflow_requirement_routes

_PERMISSIVE_COMPUTE_DTYPES = frozenset({"float16", "bfloat16", "float32"})
_SERVING_PYTHON_ENV = "DINKSTER_SERVING_PYTHON"
_PACK_VENV_LOCK_TIMEOUT = 600.0


def _validate_collaboration_snapshot(
    document_kind: str, document_id: str, snapshot: object
) -> str | None:
    if document_kind in ("workflow", "board"):
        return None
    try:
        validate_document(snapshot)
    except InvalidDocument as error:
        return f"snapshot is not a valid ImageDocument: {error}"
    if not isinstance(snapshot, dict) or snapshot.get("lineage") != document_id:
        return "ImageDocument lineage must match documentId"
    return None


def _add_collaboration_routes(app: web.Application, database: Path | None) -> bool:
    """Ask the optional collaboration package to register its server extension."""
    from dinkster_server.projects import PROJECT_SESSIONS_KEY, PROJECTS_KEY, project_is_deleting

    try:
        collab = importlib.import_module("dinkster_collab")
    except ModuleNotFoundError as error:
        if error.name != "dinkster_collab":
            raise
        return False

    class NumberLimits:
        def remembers(self, document_kind: str, path: tuple[str | int, ...], value: object) -> bool:
            return document_kind == "workflow" and is_node_number(path, value)

        def refusal(
            self,
            document_kind: str,
            before: object,
            after: object,
            held: Callable[[tuple[str | int, ...], object], bool],
        ) -> dict[str, object] | None:
            if document_kind != "workflow":
                return None
            return number_write_refusal(before, after, app[STATE_KEY].schemas, held)

    def admit_document(request: web.Request, scope: str, kind: str, document: object) -> None:
        if scope.startswith("shared:board:"):
            identifier = scope.removeprefix("shared:board:")
            if project_is_deleting(app, identifier):
                raise web.HTTPConflict(text="project deletion is in progress")
            helper = app.get(PROJECTS_KEY)
            if helper is not None:
                project = helper.sync.call("projects.get", id=identifier)["project"]
                if project is None or cast("dict[str, object]", project)["deleted"]:
                    raise web.HTTPNotFound(text="project is unavailable")
        if not isinstance(document, dict):
            return
        document = cast("dict[str, object]", document)
        # Direct media descriptors; nested fields such as a Board asset's origin are metadata.
        pending: list[object] = []
        # Input values, searched at any depth for asset literals.
        values: list[object] = []
        if kind == "board":
            items = cast("dict[str, dict[str, object]]", document["items"])
            pending.extend(item["asset"] for item in items.values() if "asset" in item)
            for item in items.values():
                card_values = item.get("values")
                if isinstance(card_values, dict):
                    values.extend(cast("dict[str, object]", card_values).values())
        elif kind == "image":
            resources = cast("dict[str, dict[str, object]]", document["resources"])
            pending.extend(resource for resource in resources.values() if "inline" not in resource)
        elif kind == "workflow":
            graphs = document.get("graphs")
            if isinstance(graphs, dict):
                # The same semantic values derive_workflow_requirements collects:
                # node values and shared value sources, never view or extension data.
                for graph in cast("dict[str, object]", graphs).values():
                    if not isinstance(graph, dict):
                        continue
                    graph = cast("dict[str, object]", graph)
                    nodes = graph.get("nodes")
                    if isinstance(nodes, dict):
                        for node in cast("dict[str, object]", nodes).values():
                            if isinstance(node, dict):
                                node_values = cast("dict[str, object]", node).get("values")
                                if isinstance(node_values, dict):
                                    values.extend(cast("dict[str, object]", node_values).values())
                    sources = graph.get("valueSources")
                    if isinstance(sources, dict):
                        for source in cast("dict[str, object]", sources).values():
                            if isinstance(source, dict) and "value" in source:
                                values.append(cast("dict[str, object]", source)["value"])
        digests: set[str] = set()
        for value in pending:
            if isinstance(value, dict):
                digest = cast("dict[str, object]", value).get("digest")
                if isinstance(digest, str) and is_digest(digest):
                    digests.add(digest)
        while values:
            value = values.pop()
            if isinstance(value, dict):
                fields = cast("dict[str, object]", value)
                digest = fields.get("digest")
                if isinstance(digest, str) and is_digest(digest):
                    digests.add(digest)
                values.extend(fields.values())
            elif isinstance(value, list):
                values.extend(cast("list[object]", value))
        if not digests:
            return
        resolve_scope(principal_for(request), "assets:read", scope)
        store = app.get(ASSET_GRANTS_KEY)
        # Admission and session mutation are synchronous, with no await between them.
        if store is None or any(not store.has_asset_grant(scope, digest) for digest in digests):
            raise web.HTTPNotFound(
                text='{"error": "asset not held here"}',
                content_type="application/json",
                headers={"Cache-Control": "no-store"},
            )

    collab.install_session_extension(
        app,
        database=database,
        snapshot_validator=_validate_collaboration_snapshot,
        principal_for=principal_for,
        resolve_scope=resolve_scope,
        write_check=NumberLimits(),
        document_admission=admit_document,
    )

    class BoardSessions:
        def count(self, identifier: str) -> int:
            return len(app[collab.SESSIONS_KEY].sessions(f"shared:board:{identifier}"))

        async def close(self, identifier: str) -> None:
            await collab.close_scope(app, f"shared:board:{identifier}")

        async def prune(self) -> None:
            helper = app.get(PROJECTS_KEY)
            if helper is None:
                return
            scopes = {
                session.scope
                for session in app[collab.SESSIONS_KEY].sessions()
                if session.scope.startswith("shared:board:")
            }
            for scope in scopes:
                project = helper.sync.call("projects.get", id=scope.removeprefix("shared:board:"))[
                    "project"
                ]
                if project is None:
                    await collab.close_scope(app, scope)
                else:
                    created = cast("dict[str, object]", project)["created"]
                    await collab.close_scope(
                        app,
                        scope,
                        created_before=datetime.fromisoformat(cast(str, created)).timestamp(),
                    )

    app[PROJECT_SESSIONS_KEY] = BoardSessions()

    @web.middleware
    async def check_board_projects(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        if request.path.startswith("/api/sessions"):
            await app[PROJECT_SESSIONS_KEY].prune()
        return await handler(request)

    app.middlewares.append(check_board_projects)
    return True


def _default_pack_venv_root(library_root: str) -> Path:
    if library_root:
        return Path(library_root) / "venvs"
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif platform.system() == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return base / "dinkster" / "venvs"


def _pack_runtime_sources(manifest: PackManifest) -> tuple[tuple[Path, ...], str]:
    manifest_root = manifest.root
    source_root = manifest_root
    if (
        not (source_root / "pyproject.toml").is_file()
        and (source_root.parent / "pyproject.toml").is_file()
    ):
        source_root = source_root.parent
    packages = source_root.parent
    if (
        not (source_root / "pyproject.toml").is_file()
        or not (packages.parent / "pyproject.toml").is_file()
    ):
        module = manifest.nodes_entry.partition(":")[0].partition(".")[0]
        if not (manifest_root / module).is_dir():
            raise CompositionError(
                f"installed pack {manifest.name!r} does not bundle its runtime module"
            )
        return (), str(manifest_root)
    workspace = workspace_packages_for(source_root)
    pythonpath = os.pathsep.join(str(path / "src") for path in (*workspace, source_root))
    return workspace, pythonpath


def _prepare_default_pack(
    spec: PackSpec,
    *,
    venv_root: Path,
    accelerator: str,
    development: bool = False,
) -> PackSpec:
    """Resolve a checkout pack only in an explicitly labelled development session."""
    if spec.in_process or spec.python is not None:
        return spec
    manifest = load_manifest(resolve_manifest_path(spec.manifest))
    workspace, pythonpath = _pack_runtime_sources(manifest)
    environment = dict(spec.env)
    if pythonpath:
        inherited = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = pythonpath + (os.pathsep + inherited if inherited else "")
    if configured := os.environ.get(_SERVING_PYTHON_ENV):
        return replace(spec, python=configured, env=environment)
    if not development:
        raise CompositionError(
            "published packs require a prepared snapshot interpreter; use dinkster develop "
            "for unlocked dependency resolution"
        )
    if spec.packs is None or len(spec.packs) != 1:
        raise CompositionError("an installed default pack must carry exactly one provenance entry")
    info = next(iter(spec.packs.values()))
    algorithm, separator, digest = info.artifact_digest.partition(":")
    if separator != ":" or algorithm != "blake3" or len(digest) != 64:
        raise CompositionError(
            f"installed default pack {manifest.name!r} has invalid artifact digest"
        )
    pack_venv_root = venv_root / accelerator / digest
    with hold_lock(venv_root / ".lock", _PACK_VENV_LOCK_TIMEOUT):
        python = ensure_pack_venv(
            manifest,
            venv_root=pack_venv_root,
            workspace_packages=workspace,
            accelerator=accelerator,
        )
    return replace(spec, python=str(python), env=environment)


def _is_standard_vision_pack(spec: PackSpec) -> bool:
    return (
        spec.packs is not None
        and len(spec.packs) == 1
        and next(iter(spec.packs)).startswith("dinkster-vision-")
    )


def _order_default_pack_specs(
    composer: ServingComposer, specs: Sequence[PackSpec | Path | str], default_count: int
) -> tuple[PackSpec, ...]:
    """Return the default packs in provider-before-consumer order.

    Full contract resolution is authoritative when it succeeds. When it
    raises (one broken pack must not take the ordering down with it), the
    defaults still compose in manifest-requirement order: composing them in
    load order validates a pack before a declared dependency that sorts
    later, so dinkster-image would fail its media-io requirement
    against a dinkster-nodes-media-io that has not announced yet.
    """
    try:
        return composer.order_pack_entries(specs[:default_count])
    except CompositionError as error:
        core_logger("serve").warning(
            "default pack contract ordering failed (%s); composing defaults in "
            "manifest requirement order",
            error,
        )
        return order_pack_entries_by_requirements(specs[:default_count])


def _prepare_stale_catalogs(
    specs: Sequence[PackSpec | Path | str],
    *,
    venv_root: Path,
    accelerator: str,
    development: bool = False,
    runtime_offline: bool = False,
) -> None:
    stale_by_spec: list[tuple[PackSpec, tuple[Path, ...]]] = []
    for entry in specs:
        if not isinstance(entry, PackSpec) or not entry.require_catalog:
            continue
        stale_paths: list[Path] = []
        for path in (resolve_manifest_path(entry.manifest), *entry.group_manifests):
            manifest = load_manifest(path)
            if read_catalog(manifest) is not None:
                continue
            if runtime_offline and manifest.node_source == "remote-gateway-catalog":
                raise CompositionError(
                    f"{manifest.name}: partner catalog unavailable in offline runtime; "
                    "stop the engine and select network online to refresh declarations"
                )
            stale_paths.append(path)
        if stale_paths:
            stale_by_spec.append((entry, tuple(stale_paths)))

    total = sum(len(paths) for _entry, paths in stale_by_spec)
    if total == 0:
        return

    started = time.perf_counter()
    print(f"Preparing pack catalogs (first launch): 0/{total}", flush=True)
    completed = 0
    for entry, manifest_paths in stale_by_spec:
        prepared = (
            _prepare_default_pack(
                entry, venv_root=venv_root, accelerator=accelerator, development=development
            )
            if not entry.in_process and _is_standard_vision_pack(entry)
            else entry
        )
        for manifest_path in manifest_paths:
            pack_started = time.perf_counter()
            report = prepare_catalog(
                manifest_path,
                interpreter=prepared.python,
                environment=prepared.env,
            )
            if not report.ok:
                raise CompositionError(f"runtime catalog preparation failed for {report.pack_name}")
            completed += 1
            duration = time.perf_counter() - pack_started
            print(
                f"Prepared pack catalog: {report.pack_name} ({completed}/{total}, {duration:.1f}s)",
                flush=True,
            )
    elapsed = time.perf_counter() - started
    print(f"Prepared {total} pack catalogs in {elapsed:.1f}s", flush=True)


def detect_native_compute_dtypes(executing_cuda_indices: Sequence[int] = ()) -> frozenset[str]:
    """Compute dtypes supported by every NVIDIA device that executes native jobs.

    Each device's capability comes from driver-reported facts through the
    pinned-reference gates (should_use_fp16 / should_use_bf16 @ b78cec87);
    the answer is the intersection across the executing devices, because
    replica lanes are interchangeable - a selected dtype must run on
    whichever lane takes the job. ``executing_cuda_indices`` index into the
    CUDA_VISIBLE_DEVICES pool exactly as replica lane launch does; empty
    means the default single worker on the pool's first device. Without an
    explicit CUDA_VISIBLE_DEVICES list the CUDA runtime's device order is
    unknowable here (CUDA_DEVICE_ORDER defaults to fastest-first while
    nvidia-smi reports PCI bus order), so a multi-GPU host answers with the
    intersection across all devices. Probe failure or an unclassifiable
    device selector keeps the permissive answer: absence of nvidia-smi does
    not identify the accelerator, and refusing dtypes on a guess would
    wrongly slow non-NVIDIA hosts.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,compute_cap,name",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        windows = any(platform.win32_ver())
        indexed: list[tuple[str, str, frozenset[str]]] = []
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            index, uuid, capability, name = (part.strip() for part in line.split(",", 3))
            major = int(capability.split(".", 1)[0])
            indexed.append((index, uuid, nvidia_compute_dtypes(major, name, windows=windows)))
        if not indexed:
            return _PERMISSIVE_COMPUTE_DTYPES
    except (FileNotFoundError, IndexError, OSError, subprocess.SubprocessError, ValueError):
        return _PERMISSIVE_COMPUTE_DTYPES
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        if len(indexed) > 1:
            return frozenset.intersection(*(capabilities for _, _, capabilities in indexed))
        pool = [index for index, _, _ in indexed]
    else:
        pool = [part.strip() for part in visible.split(",")]
    by_selector: dict[str, frozenset[str]] = {}
    for index, uuid, capabilities in indexed:
        by_selector[index] = capabilities
        by_selector[uuid] = capabilities
    executing: list[frozenset[str]] = []
    for position in executing_cuda_indices or (0,):
        if position < 0 or position >= len(pool):
            return _PERMISSIVE_COMPUTE_DTYPES
        capabilities = by_selector.get(pool[position])
        if capabilities is None:
            return _PERMISSIVE_COMPUTE_DTYPES
        executing.append(capabilities)
    return frozenset.intersection(*executing)


def detect_native_runtime_versions(interpreter: str) -> Mapping[str, str]:
    """Read behavior-bearing package versions from the native worker interpreter."""

    script = """
import json
from importlib.metadata import PackageNotFoundError, version
result = {}
for name in ("torch", "comfy-kitchen"):
    try:
        result[name] = version(name)
    except PackageNotFoundError:
        pass
print(json.dumps(result, sort_keys=True))
"""
    try:
        completed = subprocess.run(
            [interpreter, "-I", "-c", script],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        raw = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        raise RuntimeError("could not inspect native runtime package versions") from error
    if not isinstance(raw, dict) or any(
        not isinstance(name, str) or not isinstance(value, str) or not value
        for name, value in raw.items()
    ):
        raise RuntimeError("native runtime package versions are malformed")
    return raw


_OPENAI_API_KEY_ENV = "DINKSTER_OPENAI_API_KEY"
_OPENAI_BASE_URL_ENV = "DINKSTER_OPENAI_BASE_URL"
_OPENAI_MODEL_ENV = "DINKSTER_OPENAI_MODEL"
_OPENAI_COMPATIBILITY_ENV = "DINKSTER_OPENAI_COMPATIBILITY"
_OPENAI_STREAM_ENV = "DINKSTER_OPENAI_STREAM"
_OPENAI_TIMEOUT_ENV = "DINKSTER_OPENAI_TIMEOUT"
_REMOTE_CATALOG_BASE_ENV = "DINKSTER_REMOTE_CATALOG_BASE"
_REMOTE_GATEWAY_BASE_ENV = "DINKSTER_REMOTE_GATEWAY_BASE"
_REMOTE_AUTH_TOKEN_FILE_ENV = "DINKSTER_REMOTE_AUTH_TOKEN_FILE"
_REMOTE_RUN_TOKEN_DIRECTORY_ENV = "DINKSTER_REMOTE_RUN_TOKEN_DIRECTORY"
_REMOTE_CATALOG_POLL_INTERVAL_ENV = "DINKSTER_REMOTE_CATALOG_POLL_INTERVAL"
_REMOTE_PARTNER_MODE_ENV = "DINKSTER_REMOTE_PARTNER_MODE"
_REMOTE_FAKE_OUTCOME_ENV = "DINKSTER_REMOTE_FAKE_OUTCOME"
_IDENTITY_JWKS_URL_ENV = "DINKSTER_IDENTITY_JWKS_URL"
_IDENTITY_ISSUER_ENV = "DINKSTER_IDENTITY_ISSUER"
_IDENTITY_AUDIENCE_ENV = "DINKSTER_IDENTITY_AUDIENCE"
_IDENTITY_OWNER_SCOPE_ENV = "DINKSTER_IDENTITY_OWNER_SCOPE"
_FEDERATED_ASSET_PATHS = {
    "catalog": "/api/catalog",
    "candidates": "/api/catalog/candidates",
}
_PROVIDER_ID = re.compile(r"[a-z0-9][a-z0-9._/-]*")


def _with_remote_config(
    spec: PackSpec,
    *,
    services: Services,
    poll_interval: float | None = None,
    token_file: str | None = None,
    token_directory: Path | None = None,
    run_token_directory: Path | None = None,
    partner_mode: str | None = None,
    fake_outcome: str | None = None,
) -> PackSpec:
    catalog_base, gateway_base = services.catalog_base, services.gateway_base
    if poll_interval is None:
        poll_interval = float(os.environ.get(_REMOTE_CATALOG_POLL_INTERVAL_ENV, "3600"))
    if token_file is None:
        token_file = os.environ.get(_REMOTE_AUTH_TOKEN_FILE_ENV, "")
    if partner_mode is None:
        partner_mode = os.environ.get(_REMOTE_PARTNER_MODE_ENV, "")
    if fake_outcome is None:
        fake_outcome = os.environ.get(_REMOTE_FAKE_OUTCOME_ENV, "")
    environment = {
        "DINKSTER_SERVICES": services.name,
        "DINKSTER_REMOTE_ENVIRONMENT": services.environment,
        "DINKSTER_ACCOUNT_IDENTITY_BASE": services.identity_base,
        _REMOTE_CATALOG_BASE_ENV: catalog_base,
        _REMOTE_GATEWAY_BASE_ENV: gateway_base,
        _REMOTE_CATALOG_POLL_INTERVAL_ENV: format(poll_interval, ".17g"),
    }
    if partner_mode:
        environment[_REMOTE_PARTNER_MODE_ENV] = partner_mode
    if fake_outcome:
        environment[_REMOTE_FAKE_OUTCOME_ENV] = fake_outcome
    if run_token_directory is not None:
        environment[_REMOTE_RUN_TOKEN_DIRECTORY_ENV] = str(run_token_directory)
    elif token_file:
        environment[_REMOTE_AUTH_TOKEN_FILE_ENV] = token_file
    pack_environment = dict(spec.env)
    for name in (_REMOTE_AUTH_TOKEN_FILE_ENV, _REMOTE_RUN_TOKEN_DIRECTORY_ENV):
        pack_environment.pop(name, None)
    return replace(
        spec,
        env={**pack_environment, **environment},
        remote_token_directory=(
            run_token_directory if run_token_directory is not None else token_directory
        ),
        execution_config={
            "services": services.name,
            "environment": services.environment,
            "identity_base": services.identity_base,
            "catalog_base": catalog_base,
            "gateway_base": gateway_base,
            "credentials": "project-run" if run_token_directory is not None else "token-file",
            "partner_mode": partner_mode,
            "fake_outcome": fake_outcome,
        },
    )


def _load_federated_asset_config(
    store_path: str | None,
    policy_path: str | None,
    cursor_key_path: str | None,
    *,
    auth_enabled: bool,
) -> tuple[Path, dict[str, frozenset[str]], bytes] | None:
    configured = (store_path, policy_path, cursor_key_path)
    if all(value is None for value in configured):
        return None
    if any(value is None for value in configured):
        raise ValueError(
            "--federated-assets-store, --federated-assets-policy, and "
            "--federated-assets-cursor-key must be provided together"
        )
    assert store_path is not None and policy_path is not None and cursor_key_path is not None
    with Path(policy_path).open("rb") as handle:
        document = tomllib.load(handle)
    if set(document) != {"version", "scopes"}:
        raise ValueError("federated asset policy must contain exactly version and scopes")
    version = document["version"]
    if type(version) is not int or version != 1:
        raise ValueError("federated asset policy version must be the integer 1")
    scopes = document["scopes"]
    if not isinstance(scopes, dict) or not scopes:
        raise ValueError("federated asset policy scopes must be a non-empty table")
    policy: dict[str, frozenset[str]] = {}
    for scope, providers in scopes.items():
        if not isinstance(scope, str) or not scope or any(char.isspace() for char in scope):
            raise ValueError(
                "federated asset policy scope names must be nonempty and whitespace-free"
            )
        if not isinstance(providers, list):
            raise ValueError(f"federated asset policy scope {scope!r} must contain an array")
        if any(not isinstance(provider, str) for provider in providers):
            raise ValueError(f"federated asset policy scope {scope!r} providers must be strings")
        if any(_PROVIDER_ID.fullmatch(provider) is None for provider in providers):
            raise ValueError(
                f"federated asset policy scope {scope!r} has a noncanonical provider id"
            )
        if len(set(providers)) != len(providers):
            raise ValueError(f"federated asset policy scope {scope!r} has duplicate provider ids")
        policy[scope] = frozenset(providers)
    if not auth_enabled and "local" not in policy:
        raise ValueError("federated asset policy requires a local scope when auth is absent")
    cursor_key = Path(cursor_key_path).read_bytes()
    if len(cursor_key) < 32:
        raise ValueError("federated asset cursor key must contain at least 32 bytes")
    return Path(store_path), policy, cursor_key


def _native_asset_locator(vault: AssetVault, mounts: MountTable) -> Callable[[str], Path | None]:
    """Resolve native probe inputs from verified storage before mount hints."""

    def locate(digest: str) -> Path | None:
        return vault.resolve(digest) or mounts.resolve(digest)

    return locate


async def _schedule_legacy_checkpoint_conversion(
    composer: ServingComposer, path: Path, logical_name: str
) -> tuple[str, str | None]:
    """Send conversion only to a live worker that advertised the optional RPC."""
    async with composer._mutate:
        for owner in tuple(composer.composition._isolated):
            members = getattr(owner, "members", None)
            candidates = (
                tuple(cast("Mapping[str, Any]", members).values())
                if isinstance(members, Mapping)
                else (owner,)
            )
            for worker in candidates:
                try:
                    if not getattr(worker, "can_convert_legacy_checkpoint", False):
                        continue
                    outcome = await worker.convert_legacy_checkpoint(path, logical_name)
                except Exception:  # noqa: BLE001 - worker/session loss is retryable transport
                    continue
                if outcome is not None:
                    return cast("tuple[str, str | None]", outcome)
        return "transport-failure", None


def parse_memory_budget(entry: str) -> tuple[str, int]:
    """Parse one ``--memory-budget DEVICE=SIZE`` entry.

    DEVICE is a residency-class key (``ram``, ``vram:cuda:0``); SIZE is a
    byte count with an optional binary suffix K/M/G/T (case-insensitive),
    e.g. ``ram=8G``. Raises ValueError with a human message on anything
    malformed - the caller turns it into a parser error.
    """
    device, sep, size = entry.partition("=")
    device = device.strip()
    size = size.strip().lower()
    if not sep or not device or not size:
        raise ValueError(f"expected DEVICE=SIZE, got {entry!r}")
    try:
        nbytes = parse_size(size)
    except ValueError:
        raise ValueError(
            f"budget for {device!r} must be a byte count with an optional "
            f"K/M/G/T suffix, got {size!r}"
        ) from None
    return device, nbytes


def merge_remote_budgets(budgets: dict[str, int], remotes: Sequence[RemoteSpec]) -> None:
    """Fold each remote's own-namespace budgets into the effective budgets
    under the remote's ``@<name>`` qualifier - the namespace its qualified
    device facts land on. Callers apply persisted and CLI entries
    afterwards, so those win on collision (CLI beats config)."""
    for spec in remotes:
        for device, nbytes in spec.memory_budgets.items():
            budgets[f"{device}@{spec.name}"] = nbytes


def parse_cuda_devices(value: str) -> tuple[int, ...]:
    """Parse an explicit ordered CUDA device set for native jobs."""
    parts = value.split(",")
    try:
        indices = tuple(int(part) for part in parts)
    except ValueError:
        indices = ()
    if (
        len(indices) < 2
        or any(str(index) != part or index < 0 for index, part in zip(indices, parts, strict=True))
        or len(set(indices)) != len(indices)
    ):
        raise argparse.ArgumentTypeError(
            "CUDA devices must be at least two unique comma-separated non-negative indices"
        )
    return indices


def parse_positive_int(value: str) -> int:
    """Parse one positive integer for an argparse option."""
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_positive_size(value: str) -> int:
    """Parse one positive byte size for an argparse option."""
    try:
        parsed = parse_size(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "must be a byte count with an optional K/M/G/T suffix"
        ) from None
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_resolver_region(value: str) -> str:
    """Parse an optional resolver mirror region."""
    if not value:
        return ""
    try:
        return require_region(value)
    except ResolverIndexError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def openai_response_mode_from_env(value: str) -> str:
    """Normalize the response-mode environment value without silent fallbacks."""
    normalized = value.strip().lower()
    if normalized in ("stream", "1", "true", "yes", "on"):
        return "stream"
    if normalized in ("json", "0", "false", "no", "off"):
        return "json"
    raise ValueError(f"{_OPENAI_STREAM_ENV} must be stream/json or true/false")


def normalize_settings_categories(values: list[str] | None) -> frozenset[str]:
    """Normalize repeatable optional gate values into the granted set."""
    if not values:
        return frozenset()
    if "all" in values:
        return frozenset(SETTINGS_CATEGORIES)
    unknown = set(values) - set(SETTINGS_CATEGORIES)
    if unknown:
        bad = sorted(unknown)[0]
        raise ValueError(
            f"unknown settings category {bad!r}; valid categories: {', '.join(SETTINGS_CATEGORIES)}"
        )
    return frozenset(values)


def _spec_label(entry: PackSpec | str) -> str:
    """Best-effort report key for a spec: its manifest's declared pack
    name, else the manifest path - a manifest that cannot even parse
    still needs a row to hang its failure record on."""
    spec = entry if isinstance(entry, PackSpec) else PackSpec(manifest=entry)
    try:
        return load_manifest(resolve_manifest_path(spec.manifest)).name
    except Exception:
        return str(spec.manifest)


def _install_event_loop_stall_diagnostics(
    app: web.Application, *, threshold: float, logger: logging.Logger
) -> None:
    """Report safe request timing and Python stacks when the loop stops advancing."""

    @web.middleware
    async def time_request(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        route = request.match_info.route
        route_resource = route.resource if route is not None else None
        resource = route_resource.canonical if route_resource is not None else "<unmatched>"
        started = time.monotonic()
        logger.info("request started: %s %s", request.method, resource)
        try:
            response = await handler(request)
        except BaseException:
            logger.info(
                "request failed: %s %s in %.3f seconds",
                request.method,
                resource,
                time.monotonic() - started,
            )
            raise
        else:
            logger.info(
                "request finished: %s %s in %.3f seconds",
                request.method,
                resource,
                time.monotonic() - started,
            )
            return response

    monitor: asyncio.Task[None] | None = None
    watcher: threading.Thread | None = None
    stop_watcher = threading.Event()
    loop_thread_id: int | None = None
    last_heartbeat = time.monotonic()

    async def heartbeat() -> None:
        nonlocal last_heartbeat
        while True:
            last_heartbeat = time.monotonic()
            await asyncio.sleep(min(threshold / 4, 0.25))

    def watch() -> None:
        reported = False
        while not stop_watcher.wait(min(threshold / 4, 0.25)):
            lag = time.monotonic() - last_heartbeat
            if lag < threshold:
                reported = False
                continue
            if reported:
                continue
            thread_id = loop_thread_id
            frame = None if thread_id is None else sys._current_frames().get(thread_id)
            stack = "" if frame is None else "".join(traceback.format_stack(frame))
            logger.warning("event loop unresponsive for %.3f seconds\n%s", lag, stack)
            reported = True

    async def start(_: web.Application) -> None:
        nonlocal loop_thread_id, monitor, watcher
        loop_thread_id = threading.get_ident()
        monitor = asyncio.create_task(heartbeat())
        watcher = threading.Thread(target=watch, name="dinkster-event-loop-watch", daemon=True)
        watcher.start()
        logger.info("event-loop stall diagnostics armed at %.3f seconds", threshold)

    async def stop(_: web.Application) -> None:
        stop_watcher.set()
        if monitor is not None:
            monitor.cancel()
            try:
                await monitor
            except asyncio.CancelledError:
                pass
        if watcher is not None:
            watcher.join()

    app.middlewares.append(time_request)
    app.on_startup.append(start)
    app.on_cleanup.append(stop)


def _resolve_pack_argument(value: str) -> Path:
    """Freeze a --pack path before any worker or asynchronous startup work."""
    return Path(value).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run a Dinkster server from its installed defaults plus configured packs",
        allow_abbrev=False,
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3639)
    parser.add_argument(
        "--require-entry-authentication", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--require-entry-authentication-match", action="store_true", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--bound-endpoint",
        type=Path,
        help="write the bound-endpoint/1 announcement after acquiring the listener",
    )
    parser.add_argument(
        "--frontend-root", default="", metavar="PATH", help="serve a built frontend bundle folder"
    )
    parser.add_argument(
        "--frontend-dev",
        default="",
        metavar="URL",
        help="proxy a frontend development server, including live-reload websockets",
    )
    parser.add_argument("--prepare-stale-catalogs", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST",
        help="accept this HTTP Host in addition to the bind address and loopback IPs (repeatable)",
    )
    parser.add_argument(
        "--no-default-packs",
        action="store_true",
        help="serve only the managed install root and explicitly configured packs",
    )
    parser.add_argument(
        "--pack",
        action="append",
        default=[],
        type=_resolve_pack_argument,
        metavar="PATH",
        help="pack to serve: a dinkster-pack.toml or its directory, repeatable; "
        "relative paths resolve from the launch directory; each pack runs "
        "isolated in its own process",
    )
    parser.add_argument(
        "--install-root",
        default=os.environ.get("DINKSTER_INSTALL_ROOT", ""),
        metavar="PATH",
        help="managed install root (dinkster-pack): serve the packs of its "
        "current snapshot from the immutable store "
        "(default: $DINKSTER_INSTALL_ROOT)",
    )
    parser.add_argument(
        "--allow-pack-install",
        action="store_true",
        default=os.environ.get("DINKSTER_ALLOW_PACK_INSTALL") == "1",
        help="allow local human pack previews and terminal commands for --generation "
        "(also enabled by $DINKSTER_ALLOW_PACK_INSTALL=1)",
    )
    parser.add_argument(
        "--generation",
        type=Path,
        metavar="ABS",
        help="serve only this explicit engine snapshot's dinkster.lock and pack sources",
    )
    parser.add_argument(
        "--node-table-record",
        type=Path,
        metavar="ABS",
        help="write the composed node table here once composition finishes, so the "
        "always-on process can serve it while no engine is up",
    )
    parser.add_argument(
        "--selected-packs",
        action="store_true",
        help="use the managed environment's saved pack selection for this launch",
    )
    parser.add_argument(
        "--execution-python",
        default=os.environ.get("DINKSTER_EXECUTION_PYTHON", ""),
        metavar="PATH",
        help="interpreter for first-party pack execution "
        "(default: $DINKSTER_EXECUTION_PYTHON or current Python)",
    )
    parser.add_argument(
        "--openai-base-url",
        default=os.environ.get(_OPENAI_BASE_URL_ENV, ""),
        metavar="URL",
        help="OpenAI-compatible /v1 base URL (default: $DINKSTER_OPENAI_BASE_URL)",
    )
    parser.add_argument(
        "--services",
        default=os.environ.get("DINKSTER_SERVICES", "production"),
        help="hosted account and remote-node services (default: production)",
    )
    parser.add_argument(
        "--account-root",
        type=Path,
        default=os.environ.get("DINKSTER_ACCOUNT_ROOT"),
        help="account install root (default: managed snapshot root or default install)",
    )
    parser.add_argument(
        "--account-identity-base",
        default=os.environ.get("DINKSTER_ACCOUNT_IDENTITY_BASE"),
        help="custom account identity service URL",
    )
    parser.add_argument(
        "--account-machine-client-id",
        default=os.environ.get("DINKSTER_ACCOUNT_MACHINE_CLIENT_ID"),
        help="admin-registered native client that may trust this machine with account secrets",
    )
    parser.add_argument(
        "--remote-catalog-base",
        default=os.environ.get(_REMOTE_CATALOG_BASE_ENV),
        metavar="URL",
        help="override the selected service catalog; an empty value disables discovery "
        "(default: $DINKSTER_REMOTE_CATALOG_BASE or selected services)",
    )
    parser.add_argument(
        "--remote-gateway-base",
        default=os.environ.get(_REMOTE_GATEWAY_BASE_ENV),
        metavar="URL",
        help="remote job gateway base URL (default: catalog base URL)",
    )
    parser.add_argument(
        "--remote-auth-token-file",
        default=os.environ.get(_REMOTE_AUTH_TOKEN_FILE_ENV, ""),
        metavar="PATH",
        help="rotatable remote session bearer token file",
    )
    parser.add_argument(
        "--remote-catalog-poll-interval",
        type=parse_positive_float,
        default=os.environ.get(_REMOTE_CATALOG_POLL_INTERVAL_ENV, "3600"),
        metavar="SECONDS",
        help="remote catalog epoch polling interval (default: 3600)",
    )
    parser.add_argument(
        "--openai-model",
        default=os.environ.get(_OPENAI_MODEL_ENV, ""),
        metavar="MODEL",
        help="remote generation model id (default: $DINKSTER_OPENAI_MODEL)",
    )
    parser.add_argument(
        "--openai-api-key",
        default=os.environ.get(_OPENAI_API_KEY_ENV, ""),
        metavar="KEY",
        help="optional bearer credential (default: $DINKSTER_OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--openai-compatibility",
        choices=("openai", "llama.cpp"),
        default=os.environ.get(_OPENAI_COMPATIBILITY_ENV, "openai"),
        help="external endpoint sampling dialect (default: openai)",
    )
    try:
        openai_response_mode = openai_response_mode_from_env(
            os.environ.get(_OPENAI_STREAM_ENV, "true")
        )
    except ValueError as exc:
        parser.error(str(exc))
    parser.add_argument(
        "--openai-response-mode",
        choices=("stream", "json"),
        default=openai_response_mode,
        help="request SSE streaming or one JSON response (default: stream)",
    )
    parser.add_argument(
        "--openai-timeout",
        type=parse_positive_float,
        default=os.environ.get(_OPENAI_TIMEOUT_ENV, "300"),
        metavar="SECONDS",
        help="external generation request timeout (default: 300)",
    )
    parser.add_argument(
        "--comfy-arg",
        action="append",
        nargs="?",
        const=None,
        default=None,
        metavar="ARG",
        help="inference startup argument for pack workers, repeatable; use "
        "--comfy-arg=--flag when ARG begins with '--'; a bare flag clears "
        "persisted arguments",
    )
    gpu_group = parser.add_mutually_exclusive_group()
    gpu_group.add_argument(
        "--multi-gpu-devices",
        type=parse_cuda_devices,
        default=(),
        metavar="INDEX,INDEX",
        help="run native model jobs across an ordered set of at least two CUDA devices",
    )
    gpu_group.add_argument(
        "--single-job-multi-gpu-devices",
        type=parse_cuda_devices,
        default=(),
        metavar="INDEX,INDEX",
        help="fixed ordered logical CUDA ranks for single-job execution",
    )
    parser.add_argument(
        "--single-job-multi-gpu-mode",
        choices=("auto", "guidance", "sequence"),
        default="auto",
        help="single-job rank recipe selection (default: auto)",
    )
    parser.add_argument(
        "--aimdo",
        choices=("auto", "on", "off"),
        default=None,
        help="weight residency mechanism for native execution: auto enables "
        "comfy-aimdo where upstream ComfyUI would (NVIDIA CUDA, non-WSL), "
        "on enables comfy-aimdo wherever the capability chain passes, "
        "off disables dynamic residency (default: auto)",
    )
    parser.add_argument(
        "--fp8-matmul",
        action="store_true",
        default=None,
        help="opt into fp8 matrix multiplication for native checkpoints "
        "(default: persisted fp8-matmul setting, else off)",
    )
    parser.add_argument(
        "--diffusion-dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default=None,
        help="diffusion model compute dtype (default: auto)",
    )
    parser.add_argument(
        "--text-encoder-dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default=None,
        help="text encoder compute dtype (default: auto)",
    )
    parser.add_argument(
        "--vae-dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default=None,
        help="VAE compute dtype (default: auto)",
    )
    parser.add_argument(
        "--reserve-vram",
        type=parse_size,
        default=None,
        metavar="BYTES",
        help="physical accelerator headroom in bytes with an optional "
        "binary K/M/G/T suffix (default: 256M)",
    )
    parser.add_argument(
        "--strict-packs",
        action="store_true",
        help="a pack that fails to compose aborts the whole process "
        "(default: record the failure on /api/composition, emit "
        "pack_failed, and serve every pack that loaded)",
    )
    parser.add_argument(
        "--sandbox-packs",
        action="store_true",
        help="run isolated pack workers in a fail-closed Linux bubblewrap or macOS Seatbelt jail",
    )
    parser.add_argument(
        "--sandbox-grant-gpu",
        action="append",
        default=[],
        metavar="PACK",
        help="allow a pack whose manifest requests GPU access to receive it; repeatable",
    )
    parser.add_argument(
        "--sandbox-grant-network",
        action="append",
        default=[],
        metavar="PACK=HTTPS_ORIGIN",
        help="allow a pack whose manifest requests network access to reach one exact HTTPS "
        "origin through the host proxy; repeatable",
    )
    parser.add_argument(
        "--sandbox-network-policy",
        metavar="JSON",
        help="authoritative per-pack HTTPS origin lists from the managed installation",
    )
    parser.add_argument(
        "--max-running-jobs",
        type=int,
        default=None,
        help="concurrent jobs (engine admission keeps hardware safe either way)",
    )
    parser.add_argument(
        "--watch-packs",
        action="store_true",
        help="hot-reload node packs on source changes: poll every composed "
        "pack's source directory and, when its files change and settle, "
        "restart that pack's worker and swap its nodes on the live surface "
        "- enables development diagnostics and the same swap and failure "
        "semantics as POST /api/packs/{packId}/reload",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="write one benchmark record per job (DESIGN 3.9): per-occurrence "
        "timings, cache hit/miss attribution, boundary costs, and a "
        "hardware sample timeline (system memory and NVML when installed); implies "
        "cache-miss explanations, adds nothing to the hot path otherwise",
    )
    parser.add_argument(
        "--benchmark-dir",
        default="benchmarks",
        metavar="PATH",
        help="directory for benchmark records (default: ./benchmarks)",
    )
    parser.add_argument(
        "--benchmark-interval",
        type=float,
        default=0.5,
        metavar="SECONDS",
        help="hardware sampling interval for --benchmark (default: 0.5)",
    )
    parser.add_argument(
        "--engine-variant",
        help="declared engine snapshot variant for workflow-open planning; "
        "never inferred from hardware",
    )
    parser.add_argument(
        "--library-root",
        default=os.environ.get("DINKSTER_LIBRARY_ROOT", "dinkster-library"),
        metavar="PATH",
        help="persistence root: uploaded bytes land in PATH/vault "
        "(content-addressed), shared records and finished history use the "
        "library helper; engine working state stays outside the library; "
        "pass '' to disable persistence "
        "(default: $DINKSTER_LIBRARY_ROOT, else ./dinkster-library)",
    )
    parser.add_argument(
        "--engine-state-root",
        type=Path,
        metavar="PATH",
        help="absolute directory outside the library for this engine's accepted jobs, "
        "journals, sessions, worker snapshots and remote values; uploads stay in "
        "a private directory on the vault disk; "
        "the directory is exclusively owned while the engine runs",
    )
    parser.add_argument(
        "--keep-temporary-files",
        action="store_true",
        help="keep this engine's temporary previews across starts and clean stops; "
        "the running size limit still applies (default: clear at start and stop)",
    )
    parser.add_argument(
        "--execution-cache-mode",
        choices=("memory", "layered"),
        default=None,
        help="execution result cache: memory only, or memory in front of persistent disk "
        "(default: layered when a cache directory is available, else memory)",
    )
    parser.add_argument(
        "--execution-cache-memory-entries",
        type=parse_positive_int,
        default=1024,
        metavar="N",
        help="maximum entries in the execution cache memory layer (default: 1024)",
    )
    parser.add_argument(
        "--execution-cache-dir",
        default=None,
        metavar="PATH",
        help="persistent execution cache directory (default: <library-root>/execution-cache)",
    )
    parser.add_argument(
        "--execution-cache-disk-budget",
        type=parse_positive_size,
        default=DEFAULT_DISK_CACHE_BYTES,
        metavar="BYTES",
        help="maximum persistent execution cache bytes, with an optional binary suffix "
        "(default: 10G)",
    )
    parser.add_argument(
        "--resolver-region",
        type=parse_resolver_region,
        default=os.environ.get("DINKSTER_RESOLVER_REGION", ""),
        metavar="REGION",
        help="prefer resolver-index mirrors for this region (default: $DINKSTER_RESOLVER_REGION)",
    )
    parser.add_argument(
        "--official-resolver-url",
        default=os.environ.get("DINKSTER_OFFICIAL_RESOLVER_URL"),
        metavar="URL",
        help=(
            "official provider export URL (or $DINKSTER_OFFICIAL_RESOLVER_URL; no built-in default)"
        ),
    )
    parser.add_argument(
        "--official-resolver-provider-id",
        default=os.environ.get("DINKSTER_OFFICIAL_RESOLVER_PROVIDER_ID"),
        metavar="ID",
        help="official export identity "
        "(or $DINKSTER_OFFICIAL_RESOLVER_PROVIDER_ID; no built-in default)",
    )
    parser.add_argument(
        "--execution-log-runs",
        type=int,
        default=200,
        metavar="N",
        help="keep the execution logs (journal replay behind "
        "/api/runs/{runId}/journal) of the last N finished runs "
        "(default: 200)",
    )
    parser.add_argument(
        "--execution-log-days",
        type=float,
        default=30.0,
        metavar="DAYS",
        help="drop execution logs of runs that finished more than DAYS ago (default: 30)",
    )
    parser.add_argument(
        "--no-upload-size-limit",
        action="store_true",
        help="disable upload size limits on a standalone engine (off by default); "
        "managed environments use dinkster-env uploads",
    )
    parser.add_argument(
        "--allow-mount-changes",
        action="store_true",
        help="enable POST/DELETE /api/mounts: grant and revoke filesystem "
        "mounts while running (the desktop-shell folder-picker flow); "
        "granted mounts persist to <library-root>/mounts.toml. Off by "
        "default: on a remotely reachable server, runtime mount mutation "
        "is a filesystem capability grant and stays operator-only",
    )
    parser.add_argument(
        "--allow-settings-changes",
        action="append",
        nargs="?",
        const="all",
        default=None,
        metavar="CATEGORY",
        help="allow runtime settings mutation for CATEGORY; repeatable, and a bare "
        "flag or 'all' grants every settings category",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="enable CORS for this browser origin (repeatable; '*' allows "
        "any); default: no CORS headers, so pages from other origins "
        "cannot script this server",
    )
    add_entry_arguments(parser)
    parser.add_argument(
        "--trusted-upload-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="exact trusted frontend origin eligible for same-computer upload proof; "
        "independent of API CORS grants (repeatable)",
    )
    parser.add_argument(
        "--federated-assets-store",
        metavar="PATH",
        help="SQLite resolution store for the read-only federated asset catalog",
    )
    parser.add_argument(
        "--federated-assets-policy",
        metavar="PATH",
        help="strict version-1 scope-to-provider policy for federated asset reads",
    )
    parser.add_argument(
        "--federated-assets-cursor-key",
        metavar="PATH",
        help="secret raw cursor-signing key file containing at least 32 bytes",
    )
    parser.add_argument(
        "--remote-workers",
        metavar="PATH",
        help="remotes.toml naming remote worker daemons to compose at startup "
        "(default: <library-root>/remotes.toml when --library-root is set)",
    )
    parser.add_argument(
        "--advertise-assets",
        metavar="URL",
        help="asset base URL remote worker daemons can pull declared assets "
        "from when the engine stages them (bytes at URL/assets/{digest}; "
        "advertise this server's API base, e.g. http://HOST:PORT/api). "
        "Without it daemons can stage only from URLs the pack declares",
    )
    parser.add_argument(
        "--advertise-assets-token-file",
        metavar="PATH",
        help="file containing the bearer token daemons present at the "
        "advertised asset endpoint (a static auth.toml token granting "
        "assets:read); required when --auth is set and --advertise-assets "
        "points at this server",
    )
    parser.add_argument(
        "--memory-budget",
        action="append",
        default=None,
        metavar="DEVICE=SIZE",
        help="declared memory budget for one residency class, repeatable "
        "(e.g. --memory-budget ram=24G --memory-budget vram:cuda:0=20G). "
        "SIZE is bytes with an optional binary K/M/G/T suffix. Budgeted "
        "devices gate worker reservations through the memory governor "
        "and appear in /memory/status; unbudgeted devices admit freely",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="verbosity for the whole dinkster tree (debug/info/warning/error/critical)",
    )
    parser.add_argument(
        "--log",
        action="append",
        default=None,
        metavar="NAME=LEVEL",
        help="per-origin override, repeatable (e.g. --log dinkster.pack.mypack=debug)",
    )
    parser.add_argument(
        "--event-loop-stall-threshold",
        type=parse_positive_float,
        default=None,
        metavar="SECONDS",
        help="diagnose event-loop stalls longer than SECONDS with safe request timing "
        "and Python thread stacks",
    )
    args = parser.parse_args(argv)
    try:
        inherited_upload_origins = json.loads(
            os.environ.get("DINKSTER_FRONTEND_LISTENER_ORIGINS", "[]")
        )
        if not isinstance(inherited_upload_origins, list) or not all(
            isinstance(origin, str) for origin in inherited_upload_origins
        ):
            raise ValueError("expected an origin list")
    except ValueError as error:
        parser.error(f"invalid trusted upload origin configuration: {error}")
    args.frontend_listener_origins = inherited_upload_origins
    from contextlib import ExitStack

    from dinkster_store.library_compatibility import LibraryCompatibilityError, check_library
    from dinkster_store.library_lock import LibraryInUse, prepare_records
    from filelock import FileLock, Timeout

    state_root = args.engine_state_root
    library = Path(args.library_root).resolve()
    if args.library_root:
        args.library_root = str(library)
    if args.library_root and state_root is None:
        account_root = Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
        identity = hashlib.sha256(
            (str(Path(sys.prefix).resolve()) + "\n" + str(library)).encode("utf-8")
        ).hexdigest()
        state_root = account_root.absolute() / "engine-state" / identity
        args.engine_state_root = state_root
    if state_root is not None:
        if not args.library_root:
            parser.error("--engine-state-root requires --library-root")
        if not state_root.is_absolute() or ".." in state_root.parts:
            parser.error("--engine-state-root requires an absolute directory")
        if any(
            path.is_symlink() or path.is_junction() for path in (state_root, *state_root.parents)
        ):
            parser.error("--engine-state-root must not contain linked directories")
        if state_root.is_relative_to(library) or library.is_relative_to(state_root):
            parser.error("--engine-state-root must not overlap the library")
    try:
        with ExitStack() as stack:
            environment = engine_identity = None
            library_helper = engine_lifetime = None
            if state_root is not None:
                environment, engine_identity = prepare_records(library, state_root)
            if args.library_root:
                check_library(
                    Path(args.library_root),
                    capabilities=("library-helper/1",) if state_root is not None else (),
                )
            if state_root is not None:
                state_root.mkdir(parents=True, exist_ok=True)
                try:
                    stack.enter_context(FileLock(state_root / ".state.lock", timeout=0))
                except Timeout as exc:
                    raise SystemExit(
                        "Engine state is already in use; stop its engine first."
                    ) from exc
                owner = state_root / "owner.json"
                try:
                    if owner.is_symlink() or owner.is_junction():
                        raise ValueError("engine state identity must not be linked")
                    if owner.exists():
                        binding = json.loads(owner.read_text("utf-8"))
                        if (
                            not isinstance(binding, dict)
                            or binding.get("format") != "dinkster.engine-state/1"
                            or not isinstance(binding.get("library"), str)
                            or not Path(binding["library"]).is_absolute()
                        ):
                            raise ValueError("invalid engine state identity")
                        if not Path(binding["library"]).samefile(library):
                            raise SystemExit("Engine state belongs to another library.")
                    else:
                        staged = state_root / ".owner.pending"
                        if any(
                            path.name not in {".state.lock", staged.name}
                            for path in state_root.iterdir()
                        ):
                            raise ValueError("existing engine state has no library binding")
                        if (
                            staged.is_symlink()
                            or staged.is_junction()
                            or (
                                staged.exists()
                                and (not staged.is_file() or staged.stat().st_nlink != 1)
                            )
                        ):
                            raise ValueError("invalid pending engine state identity")
                        # No state stores open before publication, so an interrupted
                        # binding can replace this one reserved staging file safely.
                        with staged.open("w", encoding="utf-8") as stream:
                            json.dump(
                                {"format": "dinkster.engine-state/1", "library": str(library)},
                                stream,
                                ensure_ascii=True,
                            )
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(staged, owner)
                        if os.name != "nt":
                            descriptor = os.open(state_root, os.O_RDONLY | os.O_DIRECTORY)
                            try:
                                os.fsync(descriptor)
                            finally:
                                os.close(descriptor)
                except (OSError, ValueError) as exc:
                    raise SystemExit(f"Cannot verify engine state ownership: {exc}") from exc
                if engine_identity is not None:
                    engine_lifetime = stack.enter_context(EngineLifetime(library, engine_identity))
                    library_helper = stack.enter_context(LibraryClient(library))
            _serve(
                args,
                parser,
                library_helper=library_helper,
                environment=environment,
                engine_identity=engine_identity,
                engine_lifetime=engine_lifetime,
            )
    except (LibraryInUse, LibraryCompatibilityError) as exc:
        raise SystemExit(str(exc)) from exc


def _serve(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    *,
    library_helper: LibraryClient | None = None,
    environment: str | None = None,
    engine_identity: str | None = None,
    engine_lifetime: EngineLifetime | None = None,
) -> None:
    if library_helper is not None and (
        args.engine_state_root is None
        or not environment
        or engine_identity is None
        or engine_lifetime is None
    ):
        parser.error(
            "helper startup requires private engine state, environment and engine lifetime"
        )
    engine_root: Path | None = args.engine_state_root or (
        Path(args.library_root) if args.library_root else None
    )
    upload_staging_root: Path | None = None
    try:
        services = resolve_services(
            args.services,
            identity_base=args.account_identity_base,
            catalog_base=args.remote_catalog_base,
            gateway_base=args.remote_gateway_base,
            machine_client_id=args.account_machine_client_id,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.generation is not None:
        if not args.generation.is_absolute():
            parser.error("--generation requires an absolute path")
        if args.install_root or args.pack or args.watch_packs:
            parser.error("--generation cannot be combined with other pack sources or --watch-packs")
        args.no_default_packs = True
    if args.selected_packs and args.generation is None:
        parser.error("--selected-packs requires --generation")
    if args.no_upload_size_limit and args.generation is not None:
        parser.error("managed upload limits are configured with dinkster-env uploads")
    pack_selection: Mapping[str, object] | None = None
    upload_limits: dict[str, int] | None = None if args.no_upload_size_limit else {}
    response_compression = False
    runtime_offline = False
    excluded_nodes: list[str] = []
    scratch_root: Path | None = None
    preview_root: Path | None = None
    previous_preview_roots: tuple[Path, ...] = ()
    secret_base_available = True
    if args.generation is not None:
        secret_base_available = False
        try:
            record = json.loads((args.generation / "build.json").read_bytes())
            if not isinstance(record, dict) or record.get("format") != "dinkster.generation/1":
                raise ValueError("unsupported snapshot format")
            base_path = args.generation / "base-manifest.json"
            if base_path.exists() or base_path.is_symlink():
                base_data = base_path.read_bytes()
                files = record.get("files", {})
                if (
                    base_path.is_symlink()
                    or not isinstance(files, dict)
                    or "sha256:" + hashlib.sha256(base_data).hexdigest()
                    != files.get("base-manifest.json")
                ):
                    raise ValueError("snapshot base manifest differs from its inventory")
                base = json.loads(base_data)
                if not isinstance(base, dict) or (
                    base.get("format") != "dinkster.base/1"
                    or base.get("variant") != record.get("variant")
                    or base.get("id") != record.get("base")
                    or type(base.get("workerProtocol")) is not int
                    or base["workerProtocol"] < 1
                ):
                    raise ValueError("snapshot base identity or worker protocol is invalid")
                secret_base_available = base["workerProtocol"] >= 15
        except (OSError, ValueError) as exc:
            parser.error(f"invalid snapshot secret policy: {exc}")
    if args.generation is not None:
        from dinkster_supervisor.environment_listener import (
            read_response_compression,
            read_runtime_offline,
        )
        from dinkster_supervisor.environment_nodes import read_node_exclusions
        from dinkster_supervisor.environment_packs import read_pack_selection
        from dinkster_supervisor.environment_previews import project_preview_storage
        from dinkster_supervisor.environment_scratch import (
            prepare_scratch_storage,
            read_scratch_storage,
        )
        from dinkster_supervisor.environment_state import read_document
        from dinkster_supervisor.environment_uploads import read_upload_limits

        project = args.generation.parent.parent / "environment.json"
        if project.is_file():
            try:
                settings = read_document(project)
                preview_root, previous_preview_roots = project_preview_storage(
                    project.parent, Path(args.library_root) if args.library_root else None
                )
                response_compression = read_response_compression(
                    settings.get("responseCompression", False)
                )
                runtime_offline = read_runtime_offline(settings.get("runtimeOffline", False))
                upload_limits = read_upload_limits(
                    settings.get("uploadLimits"),
                    no_upload_size_limit=settings.get("noUploadSizeLimit", False),
                )
                excluded_nodes = read_node_exclusions(settings.get("excludedNodeTypes", []))
                scratch_directory = read_scratch_storage(settings.get("scratchStorage", {}))
                if scratch_directory is not None:
                    if not args.library_root:
                        parser.error("managed scratch storage requires --library-root")
                    scratch_root = prepare_scratch_storage(
                        scratch_directory, project.parent, Path(args.library_root)
                    )
                if args.selected_packs:
                    if "packSelection" not in settings:
                        parser.error("no saved pack selection; configure it with packs first")
                    pack_selection = read_pack_selection(settings["packSelection"])
            except (OSError, ValueError) as exc:
                parser.error(f"invalid managed environment policy: {exc}")
    if upload_staging_root is None and scratch_root is not None:
        upload_staging_root = scratch_root / "staging"
    if args.selected_packs and pack_selection is None:
        parser.error("no saved pack selection; configure it with packs first")
    development = (
        args.watch_packs
        or bool(args.pack)
        or (
            args.generation is not None and (args.generation / "development-sources.json").is_file()
        )
    )
    if args.allow_pack_install and args.generation is None:
        parser.error("--allow-pack-install requires --generation")
    if (args.official_resolver_url or args.official_resolver_provider_id) and not args.library_root:
        parser.error("official resolver bootstrap requires --library-root")
    openai_values = (args.openai_base_url, args.openai_model, args.openai_api_key)
    if any(openai_values) and not (args.openai_base_url and args.openai_model):
        parser.error("OpenAI generation requires both --openai-base-url and --openai-model")
    try:
        attention_policy: AttentionPolicy = validate_attention_policy(
            os.environ.pop("DINKSTER_ATTENTION_POLICY", "auto")
        )
    except ValueError as exc:
        parser.error(f"DINKSTER_ATTENTION_POLICY: {exc}")
    remote_partner_mode = os.environ.pop(_REMOTE_PARTNER_MODE_ENV, "")
    remote_fake_outcome = os.environ.pop(_REMOTE_FAKE_OUTCOME_ENV, "")
    # The plain launcher inherits the host environment. Capture service
    # settings, then give them only to their owning PackSpec.
    for name in (
        _OPENAI_API_KEY_ENV,
        _OPENAI_BASE_URL_ENV,
        _OPENAI_MODEL_ENV,
        _OPENAI_COMPATIBILITY_ENV,
        _OPENAI_STREAM_ENV,
        _OPENAI_TIMEOUT_ENV,
        "DINKSTER_SERVICES",
        "DINKSTER_ACCOUNT_ROOT",
        "DINKSTER_ACCOUNT_IDENTITY_BASE",
        "DINKSTER_ACCOUNT_MACHINE_CLIENT_ID",
        _REMOTE_CATALOG_BASE_ENV,
        _REMOTE_GATEWAY_BASE_ENV,
        _REMOTE_AUTH_TOKEN_FILE_ENV,
        _REMOTE_RUN_TOKEN_DIRECTORY_ENV,
        _REMOTE_CATALOG_POLL_INTERVAL_ENV,
        _IDENTITY_JWKS_URL_ENV,
        _IDENTITY_ISSUER_ENV,
        _IDENTITY_AUDIENCE_ENV,
        _IDENTITY_OWNER_SCOPE_ENV,
    ):
        os.environ.pop(name, None)
    authenticator = configured_authenticator(args, parser)
    from dinkster_security.auth import authentication_fingerprint
    from dinkster_security.browser_account import BROWSER_BINDING_PATH_ENV
    from dinkster_security.forwarding import ENTRY_AUTHENTICATION_ENV, ENTRY_PUBLIC_KEY_ENV

    entry_public_key = None
    encoded_entry_key = os.environ.pop(ENTRY_PUBLIC_KEY_ENV, None)
    entry_authentication = os.environ.pop(ENTRY_AUTHENTICATION_ENV, None)
    browser_binding_path = os.environ.pop(BROWSER_BINDING_PATH_ENV, None)
    if (
        args.require_entry_authentication or args.require_entry_authentication_match
    ) and encoded_entry_key is None:
        parser.error("private entry authentication requires a public key")
    if args.require_entry_authentication_match and entry_authentication is None:
        parser.error("private entry authentication requires a configuration fingerprint")
    if browser_binding_path is not None and encoded_entry_key is None:
        parser.error("a shared browser binding requires a private entry public key")
    if encoded_entry_key is not None:
        try:
            entry_public_key = base64.b64decode(encoded_entry_key, validate=True)
            if len(entry_public_key) != 32:
                raise ValueError("invalid public key length")
        except ValueError:
            parser.error("invalid private entry public key")
        if authenticator is not None and entry_authentication != authentication_fingerprint(
            authenticator
        ):
            parser.error(
                "private entry authentication does not match loaded project authentication"
            )
    machine_access = (
        MachineAccessPolicy.from_settings(
            Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")).expanduser()
            / "machine-access.sqlite3",
            level=args.machine_access,
        )
        if entry_public_key is None
        else None
    )
    try:
        federated_asset_config = _load_federated_asset_config(
            args.federated_assets_store,
            args.federated_assets_policy,
            args.federated_assets_cursor_key,
            auth_enabled=authenticator is not None,
        )
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        parser.error(f"federated asset configuration: {exc}")
    try:
        granted_settings = normalize_settings_categories(args.allow_settings_changes)
    except ValueError as exc:
        parser.error(str(exc))

    overrides: dict[str, str] = {}
    for entry in args.log or ():
        name, sep, level = entry.partition("=")
        if not sep or not name or not level:
            parser.error(f"--log expects NAME=LEVEL, got {entry!r}")
        overrides[name.strip()] = level.strip()
    settings_path = Path(args.library_root) / "settings.json" if args.library_root else None
    cache_dir = (
        Path(args.execution_cache_dir)
        if args.execution_cache_dir is not None
        else Path(args.library_root) / "execution-cache"
        if args.library_root
        else None
    )
    cache_mode = args.execution_cache_mode or ("layered" if cache_dir is not None else "memory")
    if cache_mode == "layered" and cache_dir is None:
        parser.error(
            "--execution-cache-mode layered requires --execution-cache-dir "
            "when --library-root is disabled"
        )
    try:
        persisted_settings = (
            load_settings(library_helper, environment=environment)
            if library_helper is not None
            else load_settings(settings_path)
            if settings_path is not None
            else {}
        )
    except SettingsError as exc:
        raise SystemExit(str(exc)) from exc
    from dinkster_server.settings import normalize_features

    features = normalize_features(persisted_settings.get("features", {}))

    if args.library_root:
        try:
            memory_budgets = load_budgets(Path(args.library_root) / "memory.toml")
        except BudgetsError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        memory_budgets = {}
    # Remote worker daemons to compose at startup: an explicit path, or the
    # library root's remotes.toml when present - the memory.toml convention.
    remote_workers_path: Path | None = None
    if args.remote_workers:
        remote_workers_path = Path(args.remote_workers)
        if not remote_workers_path.exists():
            parser.error(f"--remote-workers: {remote_workers_path} not found")
    elif args.library_root:
        remote_workers_path = Path(args.library_root) / "remotes.toml"
    try:
        remote_specs = load_remotes(remote_workers_path) if remote_workers_path else ()
    except RemotesError as exc:
        parser.error(str(exc))
    if args.advertise_assets and not args.advertise_assets.startswith(("http://", "https://")):
        parser.error(f"--advertise-assets must be an http(s) URL, got {args.advertise_assets!r}")
    if args.advertise_assets_token_file and not args.advertise_assets:
        parser.error("--advertise-assets-token-file requires --advertise-assets")
    remote_asset_token: str | None = None
    if args.advertise_assets_token_file:
        try:
            remote_asset_token = Path(args.advertise_assets_token_file).read_text("utf-8").strip()
        except OSError as exc:
            parser.error(f"--advertise-assets-token-file: {exc}")
        if not remote_asset_token:
            parser.error(
                f"--advertise-assets-token-file: {args.advertise_assets_token_file} is empty"
            )
    # Each remote's budgets land on its qualified devices before persisted
    # and CLI entries apply, so those still win on collision.
    merge_remote_budgets(memory_budgets, remote_specs)
    default_memory_budgets = dict(memory_budgets)
    memory_source: SettingsSource = "config" if memory_budgets else "default"
    persisted_budgets = persisted_settings.get("memory-budgets")
    if persisted_budgets is not None:
        memory_budgets.update(dict(persisted_budgets))  # type: ignore[arg-type]
        memory_source = "persisted"
    for entry in args.memory_budget or ():
        try:
            device, nbytes = parse_memory_budget(entry)
        except ValueError as exc:
            parser.error(f"--memory-budget: {exc}")
        memory_budgets[device] = nbytes
    if args.memory_budget is not None:
        memory_source = "cli"

    aimdo = cast("str", persisted_settings.get("aimdo-policy", "auto"))
    aimdo_source: SettingsSource = (
        "persisted" if "aimdo-policy" in persisted_settings else "default"
    )
    if args.aimdo is not None:
        aimdo = args.aimdo
        aimdo_source = "cli"

    fp8_matmul = cast("bool", persisted_settings.get("fp8-matmul", False))
    fp8_matmul_source: SettingsSource = (
        "persisted" if "fp8-matmul" in persisted_settings else "default"
    )
    if args.fp8_matmul is not None:
        fp8_matmul = args.fp8_matmul
        fp8_matmul_source = "cli"

    dtype_policy = cast(
        "dict[str, str]",
        persisted_settings.get(
            "dtype-policy",
            {"diffusion": "auto", "textEncoder": "auto", "vae": "auto"},
        ),
    )
    dtype_policy = dict(dtype_policy)
    dtype_policy_source: SettingsSource = (
        "persisted" if "dtype-policy" in persisted_settings else "default"
    )
    dtype_overrides = {
        "diffusion": args.diffusion_dtype,
        "textEncoder": args.text_encoder_dtype,
        "vae": args.vae_dtype,
    }
    if any(value is not None for value in dtype_overrides.values()):
        dtype_policy.update(
            {component: value for component, value in dtype_overrides.items() if value is not None}
        )
        dtype_policy_source = "cli"

    reserve_vram = cast("int", persisted_settings.get("memory-headroom", 256 * MEBIBYTE))
    reserve_source: SettingsSource = (
        "persisted" if "memory-headroom" in persisted_settings else "default"
    )
    if args.reserve_vram is not None:
        reserve_vram = args.reserve_vram
        reserve_source = "cli"

    comfy_args = cast("tuple[str, ...]", persisted_settings.get("worker-comfy-args", ()))
    comfy_args_source: SettingsSource = (
        "persisted" if "worker-comfy-args" in persisted_settings else "default"
    )
    if args.comfy_arg is not None:
        if None in args.comfy_arg:
            if args.comfy_arg != [None]:
                parser.error("a bare --comfy-arg cannot be combined with argument values")
            args.comfy_arg = []
        try:
            comfy_args = validate_comfy_args(tuple(args.comfy_arg), require_tuple=True)
        except SettingsError as exc:
            parser.error(f"--comfy-arg: {exc}")
        comfy_args_source = "cli"
    effective_comfy_args = comfy_args + comfy_dtype_args(dtype_policy)
    single_job_multi_gpu = (
        SingleJobMultiGpuConfig(args.single_job_multi_gpu_devices, args.single_job_multi_gpu_mode)
        if args.single_job_multi_gpu_devices
        else None
    )

    persisted_jobs = persisted_settings.get("jobs", {"maxRunningJobs": 1})
    max_running_jobs = int(dict(persisted_jobs)["maxRunningJobs"])  # type: ignore[arg-type]
    jobs_source: SettingsSource = "persisted" if "jobs" in persisted_settings else "default"
    if args.max_running_jobs is not None:
        if args.max_running_jobs < 1:
            parser.error("--max-running-jobs must be >= 1")
        max_running_jobs = args.max_running_jobs
        jobs_source = "cli"
    elif args.multi_gpu_devices:
        max_running_jobs = max(max_running_jobs, len(args.multi_gpu_devices))
        jobs_source = "cli"

    persisted_logging = persisted_settings.get("logging", {"level": "info", "overrides": {}})
    logging_value = dict(cast("dict[str, object]", persisted_logging))
    logging_source: SettingsSource = "persisted" if "logging" in persisted_settings else "default"
    if args.log_level is not None or args.log is not None:
        if args.log_level is not None:
            logging_value["level"] = args.log_level
        if args.log is not None:
            logging_value["overrides"] = overrides
        logging_source = "cli"
    log_level = str(logging_value["level"])
    effective_overrides = dict(cast("dict[str, str]", logging_value["overrides"]))

    try:
        configure_logging(log_level, overrides=effective_overrides)
    except ValueError as exc:
        parser.error(str(exc))
    # Worker subprocesses inherit the environment; exporting the resolved
    # config here is how --log-level/--log reach pack processes.
    os.environ[LOG_LEVEL_ENV] = log_level
    if effective_overrides:
        os.environ[LOG_OVERRIDES_ENV] = ",".join(
            f"{name}={level}" for name, level in effective_overrides.items()
        )
    else:
        os.environ.pop(LOG_OVERRIDES_ENV, None)

    runtime_settings = RuntimeSettings(
        {
            "memory-budgets": memory_budgets,
            "memory-headroom": reserve_vram,
            "aimdo-policy": aimdo,
            "dtype-policy": dtype_policy,
            "fp8-matmul": fp8_matmul,
            "worker-comfy-args": comfy_args,
            "jobs": {"maxRunningJobs": max_running_jobs},
            "logging": {"level": log_level, "overrides": effective_overrides},
        },
        {
            "memory-budgets": memory_source,
            "memory-headroom": reserve_source,
            "aimdo-policy": aimdo_source,
            "dtype-policy": dtype_policy_source,
            "fp8-matmul": fp8_matmul_source,
            "worker-comfy-args": comfy_args_source,
            "jobs": jobs_source,
            "logging": logging_source,
        },
        granted=granted_settings,
        path=library_helper if library_helper is not None else settings_path,
        persisted_values=None if library_helper is not None else persisted_settings,
        features=features,
        environment=environment if library_helper is not None else None,
        defaults={"memory-budgets": default_memory_budgets},
    )

    if args.allow_mount_changes and not args.library_root:
        parser.error(
            "--allow-mount-changes requires a library root "
            "(granted mounts persist to <library-root>/mounts.toml)"
        )
    if (
        args.sandbox_grant_gpu
        or args.sandbox_grant_network
        or args.sandbox_network_policy is not None
    ) and not args.sandbox_packs:
        parser.error("sandbox pack grants require --sandbox-packs")
    for name in args.sandbox_grant_gpu:
        if problem := validate_name(name):
            parser.error(f"invalid sandbox pack grant {name!r}: {problem}")
    sandbox_gpu_grants = frozenset(canonical_name(name) for name in args.sandbox_grant_gpu)
    mutable_network_grants: dict[str, list[str]] = {}
    for value in args.sandbox_grant_network:
        name, separator, origin = value.partition("=")
        if not separator or not name or not origin:
            parser.error("--sandbox-grant-network requires PACK=HTTPS_ORIGIN")
        if problem := validate_name(name):
            parser.error(f"invalid sandbox pack grant {name!r}: {problem}")
        try:
            normalized_origin = normalize_egress_origin(origin)
        except ValueError as exc:
            parser.error(f"invalid sandbox network origin {origin!r}: {exc}")
        mutable_network_grants.setdefault(canonical_name(name), []).append(normalized_origin)
    sandbox_network_grants = {
        name: tuple(dict.fromkeys(origins)) for name, origins in mutable_network_grants.items()
    }
    sandbox_network_policy = None
    if args.sandbox_network_policy is not None:
        try:
            policy = json.loads(args.sandbox_network_policy)
            if not isinstance(policy, dict):
                raise ValueError("policy must map pack names to origin lists")
            sandbox_network_policy = {}
            for name, origins in policy.items():
                if validate_name(name) or not isinstance(origins, list):
                    raise ValueError("policy must map pack names to origin lists")
                if any(not isinstance(origin, str) for origin in origins):
                    raise ValueError("policy origins must be strings")
                sandbox_network_policy[canonical_name(name)] = tuple(
                    normalize_egress_origin(origin) for origin in origins
                )
        except ValueError as exc:
            parser.error(f"invalid sandbox network policy: {exc}")

    # Roots whose absolute paths must never reach wire payloads: each
    # becomes a stable token in redacted error/log text (see PathRedactor).
    redaction_roots: list[tuple[str, Path]] = []
    if args.install_root:
        redaction_roots.append(("<install>", Path(args.install_root)))
    if args.library_root:
        redaction_roots.append(("<library>", Path(args.library_root)))
    if args.engine_state_root:
        redaction_roots.append(("<engine-state>", args.engine_state_root))

    # Filesystem mounts: a LIVE table backed by the selected durable grants.
    # Config parse errors are fatal (a typo'd grant
    # must not silently vanish); a mount whose directory is missing is a
    # failed ROW, not a failed process - the unplugged-drive case.
    mount_service: MountService | None = None
    mounts_snapshot: Path | None = None
    sandbox_mounts: list[MountDef] = []
    if args.library_root:
        library_root = Path(args.library_root)
        if args.allow_mount_changes or args.generation is not None:
            ensure_default_mounts(library_root, library_helper)
        mounts_config = library_root / "mounts.toml"
        grants = MountConfiguration.load(library_helper) if library_helper is not None else None
        assert engine_root is not None
        mounts_snapshot = engine_root / "worker-state" / "mounts-snapshot.json"
        mount_table = MountTable(
            mounts_snapshot,
            index_root=mounts_snapshot.parent / "asset-indexes",
            output_mount=grants.output_mount
            if grants is not None
            else load_output_mount(mounts_config),
        )
        try:
            for mount in grants.mounts if grants is not None else load_mounts(mounts_config):
                mount_table.add(mount, source="config")
                sandbox_mounts.append(mount)
                redaction_roots.append((f"<mount:{mount.id}>", mount.path))
        except MountsError as exc:
            raise SystemExit(str(exc)) from exc
        if args.allow_mount_changes or args.generation is not None:
            for mount in shared_model_mounts(library_helper):
                if mount_table.get(mount.id) is None:
                    mount_table.add(mount, source="shared-models")
                    sandbox_mounts.append(mount)
                    redaction_roots.append((f"<mount:{mount.id}>", mount.path))
        if mount_table.output_mount is None:
            output_mount = mount_table.get("output")
            if output_mount is not None and output_mount.mode == "readwrite":
                mount_table.select_output_mount("output")
        mount_service = MountService(
            mount_table,
            mounts_config,
            allow_changes=args.allow_mount_changes,
            restart_for_changes=args.sandbox_packs,
            shared_models=args.allow_mount_changes or args.generation is not None,
            library=library_helper,
        )
        mount_service.projects.initialize(
            mount_service.mount_ids(),
            shared_defaults=tuple(
                mount_id
                for mount_id in mount_service.mount_ids()
                if mount_table.source(mount_id) == "shared-models"
            ),
        )
        # Publish the (initially empty - nothing has scanned yet) snapshot
        # and point THIS process at it: media I/O save nodes run in-process, and
        # isolated pack workers inherit the environment, so one export
        # arms the write gate everywhere. Before the file exists, a save
        # would misreport "no snapshot configured" instead of the true
        # "mount not ready yet".
        mount_table.write_snapshot()
        os.environ["DINKSTER_MOUNTS_SNAPSHOT"] = str(mounts_snapshot)
        # Workers inherit the store where consented acquisition lands bytes.
        os.environ["DINKSTER_ASSET_VAULT"] = str(library_root / "vault")
    security_root = (
        args.generation.parent.parent
        if args.generation is not None
        else Path(args.install_root)
        if args.install_root
        else Path(args.library_root)
        if args.library_root
        else None
    )
    security = (
        SecurityHost(security_root)
        if security_root is not None
        and (
            (security_root / "security.sqlite3").is_file()
            or (security_root / "security.toml").is_file()
        )
        else None
    )
    if security is not None:
        security.refresh()
    account: AccountSession | None = None
    if services.catalog_base and services.gateway_base and not args.remote_auth_token_file:
        account_root = args.account_root or (
            args.generation.parent.parent if args.generation is not None else args.install_root
        )
        account = AccountSession(
            services, install_root=Path(account_root) if account_root else None
        )
        account.run_token_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name != "nt":
            account.run_token_directory.chmod(0o700)
        if library_helper is not None and environment is not None:
            try:
                account.migrate_project_link(
                    library_helper, library_root=Path(args.library_root), environment=environment
                )
            except (ValueError, OSError, LibraryError):
                core_logger("serve").warning(
                    "Legacy account link unavailable; link the project in account settings"
                )
    run_token_directory = account.run_token_directory if account is not None else None
    token_directory = None
    external_token_source: Path | None = None
    external_token_directory: tempfile.TemporaryDirectory[str] | None = None
    if args.remote_auth_token_file and account is None and args.sandbox_packs:
        external_token_source = Path(args.remote_auth_token_file).expanduser().absolute()
        external_token_directory = tempfile.TemporaryDirectory(prefix="dinkster-gateway-bearer-")
        token_directory = Path(external_token_directory.name)
        args.remote_auth_token_file = str(token_directory / "access-token")

    def sync_external_token() -> None:
        assert external_token_source is not None
        target = Path(args.remote_auth_token_file)
        pending = target.with_suffix(".tmp")
        try:
            bearer = external_token_source.read_bytes()
            if target.is_file() and target.read_bytes() == bearer:
                return
            pending.write_bytes(bearer)
            pending.chmod(0o600)
            pending.replace(target)
        except OSError:
            # Never keep a retired bearer when the selected source becomes unavailable.
            target.unlink(missing_ok=True)
        finally:
            pending.unlink(missing_ok=True)

    async def prepare_remote_run(job_ref: str, link: Mapping[str, object] | None) -> None:
        session = account
        assert session is not None
        try:
            await run_owned_thread(lambda: session.prepare_run(job_ref, link))
        except (ValueError, OSError):
            log.warning("Remote credentials unavailable for this run; local nodes remain available")

    async def finish_remote_run(job_ref: str) -> None:
        session = account
        assert session is not None
        await run_owned_thread(lambda: session.finish_run(job_ref))

    default_pack_failures: dict[str, Exception] = {}
    specs: list[PackSpec | str] = []
    live_pack_names: set[str] = set()
    for pack_id in () if args.no_default_packs else default_pack_ids():
        try:
            spec = replace(default_pack_spec(pack_id), require_catalog=True)
            if pack_id == "dinkster-nodes-remote":
                spec = _with_remote_config(
                    spec,
                    services=services,
                    poll_interval=args.remote_catalog_poll_interval,
                    token_file=args.remote_auth_token_file,
                    token_directory=token_directory,
                    run_token_directory=run_token_directory,
                    partner_mode=remote_partner_mode,
                    fake_outcome=remote_fake_outcome,
                )
            else:
                spec = replace(
                    spec,
                    python=args.execution_python or sys.executable,
                    aimdo=aimdo,
                    vram_budgets=cuda_vram_budgets(memory_budgets),
                    reserve_vram=reserve_vram,
                    comfy_args=effective_comfy_args,
                    runtime_settings=True,
                    replica_cuda_indices=args.multi_gpu_devices,
                    single_job_cuda_indices=(
                        () if single_job_multi_gpu is None else single_job_multi_gpu.cuda_indices
                    ),
                    single_job_mode=(
                        "auto" if single_job_multi_gpu is None else single_job_multi_gpu.mode
                    ),
                )
            specs.append(spec)
        except Exception as exc:
            # Distribution corruption is a pack failure, not a host-kernel
            # failure. Resolve defaults independently so one broken pack
            # cannot hide another pack's nodes.
            default_pack_failures[pack_id] = exc
    if args.generation is not None:
        try:
            selected_variant, generation_specs = load_generation_packs(
                args.generation,
                selection=pack_selection,
                staging_root=scratch_root / "staging" if scratch_root else None,
            )
            if args.engine_variant is not None and args.engine_variant != selected_variant:
                raise CompositionError("--engine-variant differs from selected snapshot variant")
            args.engine_variant = selected_variant
            live_pack_names = {
                name
                for spec in generation_specs
                if not spec.require_catalog
                for name in (spec.packs or {})
            }
            args.watch_packs = bool(live_pack_names)
            for spec in generation_specs:
                if spec.packs and "dinkster-nodes-remote" in spec.packs:
                    spec = _with_remote_config(
                        spec,
                        services=services,
                        poll_interval=args.remote_catalog_poll_interval,
                        token_file=args.remote_auth_token_file,
                        token_directory=token_directory,
                        run_token_directory=run_token_directory,
                        partner_mode=remote_partner_mode,
                        fake_outcome=remote_fake_outcome,
                    )
                specs.append(spec)
        except (
            OSError,
            ValueError,
            CompositionError,
            ArtifactError,
            InstallError,
            ManifestError,
        ) as exc:
            raise SystemExit(f"invalid snapshot pack inventory: {exc}") from exc
    resolved_default_pack_count = len(specs)
    installer: Installer | None = None
    if args.install_root:
        # Installed defaults compose first, then managed packs, then explicit
        # dev additions. Any name collision fails composition loudly.
        installer = Installer(Path(args.install_root))
        specs.extend(installer.packs_for_serving())
        installed = installer.current_lockfile()
        development = development or bool(
            installed
            and any(entry.source.startswith(("local:", "git:")) for entry in installed.packs)
        )
    specs.extend(args.pack)
    development_description = (
        "development: not reviewed by the registry; not reproducible from dependency ranges"
        if development
        else None
    )
    if development_description is not None:
        print(development_description, flush=True)
    default_pack_venv_root = _default_pack_venv_root(args.library_root)
    default_pack_accelerator = resolve_accelerator()

    assembler = None
    sampler = None
    if args.benchmark:
        benchmark_log = core_logger("benchmark")
        benchmark_dir = args.benchmark_dir

        def emit_record(record: dict[str, object]) -> None:
            path = write_record(record, benchmark_dir)
            benchmark_log.info("benchmark record: %s", path)

        sampler = HardwareSampler(interval_s=args.benchmark_interval)
        assembler = BenchmarkAssembler(emit_record, sampler=sampler)

    log = core_logger("serve")
    services_line = (
        f"Services: {services.name}; identity: {services.identity_base}; "
        f"gateway: {services.gateway_base}"
    )
    print(services_line, flush=True)
    log.info("%s", services_line)
    # Composition failures recorded by the drive task: the process must
    # exit nonzero (configuration errors fail loudly), and the abort path
    # is "cancel run_app's main task", which alone would exit silently.
    failure: list[BaseException] = []

    async def build_app() -> web.Application:
        nonlocal preview_root, previous_preview_roots
        frontend_bundle = (
            Path(args.frontend_root)
            if args.frontend_root
            else None
            if args.frontend_dev
            else discover_frontend_bundle()
        )
        frontend_listener_origins = (
            (*listener_origins((args.host,), args.port), *args.frontend_listener_origins)
            if frontend_bundle is not None or args.frontend_dev
            else ()
        )
        # Publish installed declarations without activating pack runtimes.
        # Explicit development packs use live discovery.
        # One governor per serving instance (DESIGN 3.10): declared budgets
        # from persisted defaults plus per-device CLI overrides gate worker
        # reservations; everything else is observability (footprints,
        # /memory/status, manual shed, leases).
        # Always constructed, so the memory surface exists even with no
        # budgets - an unbudgeted device admits every reservation.
        # Worker-reported measurements land in one ReportedTelemetry store,
        # feeding the governor's probe/enumeration seats: /memory/status
        # shows measured beside declared (and discovers measured-only
        # devices). Informational only - admission stays declared math.
        reported = ReportedTelemetry()
        governor = MemoryGovernor(
            memory_budgets,
            telemetry=reported.probe,
            telemetry_devices=reported.devices,
        )
        selected_upload_staging = upload_staging_root
        vault: AssetVault | None = None
        preview_vault: AssetVault | None = None
        preview_vaults: tuple[AssetVault, ...] = ()
        if args.library_root:
            root = Path(args.library_root)
            ProducedAssetInventory.initialize_vault(root / "vault")
            vault = AssetVault(root / "vault")
            if args.engine_state_root is not None:
                assert engine_root is not None
                state_identity = hashlib.sha256(
                    str(engine_root.resolve()).encode("utf-8")
                ).hexdigest()
                upload_parent = vault.root.parent / ".engine-uploads"
                selected_upload_staging = upload_parent / state_identity
                for directory in (upload_parent, selected_upload_staging):
                    if directory.is_symlink() or directory.is_junction():
                        parser.error("engine upload staging must not contain linked directories")
                    directory.mkdir(mode=0o700, exist_ok=True)
                    if directory.stat().st_dev != vault.root.stat().st_dev:
                        parser.error("engine upload staging must remain on the vault disk")
            assert engine_root is not None
            if preview_root is None:
                temporary_root = (
                    engine_root
                    if args.engine_state_root is not None
                    else engine_root.resolve() / "engine"
                ) / "temporary"
            else:
                previous_preview_roots = (preview_root, *previous_preview_roots)
                state_identity = hashlib.sha256(
                    str(engine_root.resolve()).encode("utf-8")
                ).hexdigest()
                temporary_root = preview_root / "engines" / state_identity / "temporary"
            preview_root = temporary_root / "vault"
            for directory in (temporary_root, preview_root):
                if any(
                    path.is_symlink() or path.is_junction()
                    for path in (directory, *directory.parents)
                ):
                    parser.error("engine temporary storage must not contain linked directories")
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.environ["DINKSTER_TEMPORARY_VAULT"] = str(preview_root)
            locations = (preview_root, *previous_preview_roots)
            for location in locations:
                ProducedAssetInventory.initialize_vault(location, existing_empty=True)
            preview_vaults = tuple(AssetVault(location) for location in locations)
            preview_vault = preview_vaults[0] if preview_root is not None else None
            assert mount_service is not None
        sandbox_policy: SandboxPolicy | None = None
        sandbox_writable_mounts: list[str] = []
        sandbox_static_ro_binds: tuple[str, ...] = ()
        sandbox_static_ro_exceptions: tuple[str, ...] = ()
        if args.sandbox_packs:
            sandbox_ro_binds: list[str] = []
            protected_roots: list[str] = []
            protected_ro_exceptions: list[str] = []
            if args.library_root:
                protected_roots.append(str(Path(args.library_root)))
            if args.engine_state_root:
                protected_roots.append(str(args.engine_state_root))
            if args.install_root:
                protected_roots.append(str(Path(args.install_root)))
            if args.generation is not None:
                protected_roots.append(str(args.generation))
            if account is not None:
                protected_roots.append(str(account.state_path.parent.parent))
            secret_paths = (
                args.auth,
                browser_binding_path,
                args.federated_assets_cursor_key,
                args.advertise_assets_token_file,
                args.remote_auth_token_file if token_directory is None else None,
                external_token_source,
                *(remote.token_file for remote in remote_specs),
            )
            protected_roots.extend(str(Path(path)) for path in secret_paths if path)
            for readable_vault in (vault, preview_vault):
                if readable_vault is not None:
                    sandbox_ro_binds.append(str(readable_vault.root))
                    protected_ro_exceptions.append(str(readable_vault.root))
            if mounts_snapshot is not None:
                # Bind the dedicated directory so atomic snapshot replacement
                # remains visible without exposing the library root beside it.
                sandbox_ro_binds.append(str(mounts_snapshot.parent))
                protected_ro_exceptions.append(str(mounts_snapshot.parent))
            sandbox_static_ro_binds = tuple(sandbox_ro_binds)
            sandbox_static_ro_exceptions = tuple(protected_ro_exceptions)
            for mount in sandbox_mounts:
                sandbox_ro_binds.append(str(mount.path))
                protected_ro_exceptions.append(str(mount.path))
                if mount.mode == "readwrite":
                    sandbox_writable_mounts.append(str(mount.path))
            sandbox_policy = SandboxPolicy(
                ro_binds=tuple(dict.fromkeys(sandbox_ro_binds)),
                protected_roots=tuple(dict.fromkeys(protected_roots)),
                protected_ro_exceptions=tuple(dict.fromkeys(protected_ro_exceptions)),
                protected_rw_exceptions=tuple(dict.fromkeys(sandbox_writable_mounts)),
            )

        schema_reload_requests: asyncio.Queue[str] = asyncio.Queue()
        schema_reload_pending: set[str] = set()

        def request_schema_reload(name: str) -> None:
            if name not in schema_reload_pending:
                schema_reload_pending.add(name)
                schema_reload_requests.put_nowait(name)

        composer = ServingComposer(
            saved_preview_vault=preview_vault,
            security=security,
            excluded_node_types=excluded_nodes,
            runtime_offline=runtime_offline,
            sandbox_policy=sandbox_policy,
            sandbox_gpu_grants=sandbox_gpu_grants,
            sandbox_network_grants=sandbox_network_grants,
            sandbox_network_policy=sandbox_network_policy,
            sandbox_writable_mounts=sandbox_writable_mounts,
            pack_scratch_root=(
                scratch_root / "packs"
                if scratch_root
                else engine_root / "scratch"
                if engine_root is not None
                else None
            ),
            worker_temporary_root=scratch_root / "workers" if scratch_root else None,
            dev=args.watch_packs,
            on_diagnostic=(assembler.on_boundary_diagnostic if assembler is not None else None),
            explain_misses=args.benchmark,
            governor=governor,
            reservations=GovernorReservationService(governor),
            telemetry=reported,
            runtime_worker_settings=lambda: (
                runtime_settings.aimdo_policy,
                runtime_settings.memory_headroom,
                runtime_settings.memory_budgets,
                runtime_settings.worker_comfy_args,
            ),
            headroom_base=runtime_settings.memory_headroom,
            remote_asset_endpoint=args.advertise_assets,
            remote_asset_token=remote_asset_token,
            # Bulk boundary values land once and later runs cross as digest references.
            remote_value_store=(
                BudgetedDiskCAS(engine_root / "value-store") if engine_root is not None else None
            ),
            machine_issuer=(
                IdentityMachineIssuer(services.identity_base) if services.identity_base else None
            ),
            on_schema_reload=request_schema_reload,
            cache_mode=cache_mode,
            cache_memory_entries=args.execution_cache_memory_entries,
            cache_dir=cache_dir,
            cache_disk_budget=args.execution_cache_disk_budget,
            composition_mode="development" if development else "production",
        )
        specs[:resolved_default_pack_count] = list(
            composer.order_pack_entries(specs[:resolved_default_pack_count])
            if pack_selection is not None
            else _order_default_pack_specs(composer, specs, resolved_default_pack_count)
        )
        composer.validate_specs(specs)
        composer.plan_pack_entries(specs)
        if args.prepare_stale_catalogs or (
            args.generation is None
            and Path(__file__).with_name("official_packs").joinpath("official-packs.lock").is_file()
        ):
            _prepare_stale_catalogs(
                specs if args.prepare_stale_catalogs else specs[:resolved_default_pack_count],
                venv_root=default_pack_venv_root,
                accelerator=default_pack_accelerator,
                development=development,
                runtime_offline=runtime_offline,
            )
        composer.validate_catalogs(specs)
        composition = composer.composition
        make_engine = composition.make_engine
        if assembler is not None and sampler is not None:
            # Records carry the comparability envelope: which packs served.
            assembler.environment["packs"] = sorted(composition.packs)
            make_engine = instrument_engine_factory(make_engine, assembler)
            sampler.start()
        library = None
        model_downloads = None
        history = None
        training_sessions = None
        execution_journal = None
        resolver_indexes = None
        principal_permissions = PrincipalPermissionStore(
            library_helper
            if library_helper is not None
            else Path(args.library_root) / "principals.sqlite"
            if args.library_root
            else None
        )
        if args.library_root:
            root = Path(args.library_root)
            assert vault is not None
            assert engine_root is not None
            provenance = ProvenanceStore(
                library_helper if library_helper is not None else root / "provenance.json"
            )
            receipts = PublicAcquisitionReceiptStore(
                library_helper
                if library_helper is not None
                else root / "public-acquisition-receipts.json"
            )
            resolver_indexes = ResolverSubscriptionStore(
                library_helper if library_helper is not None else root / "resolver-indexes.json",
                provenance,
                region=args.resolver_region,
            )
            import_mount = "imports"
            if mount_service is not None:
                configured = mount_service.table.config_defs()
                if not any(mount.id == "imports" for mount in configured):
                    import_mount = next(
                        (mount.id for mount in configured if mount.path == root / "imports"),
                        "imports",
                    )
            model_downloads = ModelDownloads(mount_service, provenance) if mount_service else None
            library = ServerLibrary(
                vault=vault,
                preview_vaults=preview_vaults,
                temporary_vaults=(preview_vault,) if preview_vault is not None else (),
                keep_temporary_files=args.keep_temporary_files,
                store=LibraryStore(
                    library_helper if library_helper is not None else root / "library.sqlite"
                ),
                upload_limits=upload_limits,
                scratch_root=scratch_root / "packs" if scratch_root else engine_root / "scratch",
                upload_staging_root=selected_upload_staging,
                # Digest GETs fall through to ready mounts so a browsed
                # file previews without ever being copied into the vault.
                resolver=(mount_service.table if mount_service is not None else None),
                local_resolver=(mount_service.table if mount_service is not None else None),
                project_folders_for=(mount_service.project_context if mount_service else None),
                submission_assets_for=(
                    mount_service.submission_assets
                    if mount_service is not None and args.sandbox_packs
                    else None
                ),
                upload_writer=AssetWriter(mount_service.table) if mount_service else None,
                import_mount=(
                    lambda project: (
                        (mount_service.projects.input(project, import_mount) or import_mount)
                        if mount_service
                        else import_mount
                    )
                ),
                model_sources_for_name=TemplateModelSources().for_name,
                disabled_model_name_locations=(
                    model_downloads.disabled_name_locations if model_downloads else None
                ),
                disabled_model_locations=(
                    model_downloads.disabled_locations if model_downloads else None
                ),
                hidden_model_name=model_downloads.hidden_name if model_downloads else None,
                hidden_model=model_downloads.hidden_digest if model_downloads else None,
                model_license_review=(
                    model_downloads.licenses.review_selection if model_downloads else None
                ),
                # Acquisition leads (templates/asset distribution): where
                # bytes for a digest can be obtained. Leads, never
                # authorities - fetched bytes verify or land nowhere.
                provenance=provenance,
                receipts=receipts,
                public_sources_for=resolver_indexes.public_sources,
                asset_needs={QUICKSTART_CHECKPOINT.digest: QUICKSTART_CHECKPOINT},
                # Pack-declared assets ([[pack.assets]]): the composer
                # maintains this catalog across add/reload/remove; the
                # library reads it for job preflight and the sources
                # surface. Same object for the process lifetime - the
                # catalog swaps its CONTENTS, never its identity.
                pack_assets=composition.asset_catalog,
            )
            # Terminal history shares the library's records while accepted work
            # stays private to the engine, including sourceDocument asset links.
            history = HistoryStore(
                library_helper if library_helper is not None else root / "history.sqlite",
                accepted_path=(engine_root / "accepted.sqlite" if args.engine_state_root else None),
            )
            # Training sessions ride it too: the session ledger and its
            # journal share training.sqlite (one fsync domain), owned by
            # the store and closed by create_app's cleanup.
            training_sessions = TrainingSessionStore(JournalStore(root / "training.sqlite"))
            # Execution-run logs (journal replay for the frontend's
            # execution log): their own SQLite file, so whole-stream
            # retention can never touch the training ledger's file.
            execution_journal = ExecutionJournal(
                JournalStore(engine_root / "execution.sqlite"),
                keep_runs=args.execution_log_runs,
                keep_days=args.execution_log_days,
            )

        def bind_library(engine: Engine) -> ServerLibrary:
            assert library is not None and library.scratch_root is not None
            assert library_helper is not None and history is not None
            assert engine_identity is not None and engine_lifetime is not None
            return replace(
                library,
                upload_limits=upload_limits,
                cleanup_policy=CleanupPolicy(library_helper),
                engine_references=EngineReferences(
                    library_helper,
                    engine_identity,
                    engine.cache,
                    history,
                    engine.registry,
                    library.scratch_root,
                    vaults=(library.vault, *library.preview_vaults),
                    lifetime=engine_lifetime,
                ),
            )

        resolution_store: ResolutionStore | None = None
        provider_policy: Mapping[str, frozenset[str]] | None = None
        cursor_key: bytes | None = None
        store_closed = False
        if federated_asset_config is not None:
            store_path, provider_policy, cursor_key = federated_asset_config
            resolution_store = ResolutionStore(store_path)

        def close_resolution_store() -> None:
            nonlocal store_closed
            if resolution_store is not None and not store_closed:
                store_closed = True
                resolution_store.close()

        build_task = asyncio.current_task()
        if resolution_store is not None and build_task is not None:
            # run_app owns this task. If any later app-composition step fails,
            # aiohttp has no completed Application whose cleanup it can run.
            def close_on_build_failure(task: asyncio.Task[Any]) -> None:
                if task.cancelled() or task.exception() is not None:
                    close_resolution_store()

            build_task.add_done_callback(close_on_build_failure)

        try:
            generation_service = None
            if args.openai_base_url:
                compatibility = OpenAICompatibility(args.openai_compatibility)

                def make_generation_provider() -> OpenAIGenerationProvider:
                    return OpenAIGenerationProvider(
                        args.openai_base_url,
                        args.openai_model,
                        api_key=args.openai_api_key or None,
                        compatibility=compatibility,
                        stream=args.openai_response_mode == "stream",
                        timeout_s=float(args.openai_timeout),
                    )

                generation_service = GenerationService(
                    (
                        GenerationModel(
                            args.openai_model,
                            "dinkster.openai",
                            make_generation_provider,
                        ),
                    )
                )
            if resolution_store is not None and provider_policy is not None:
                scopes = tuple(sorted(provider_policy))
                if mount_service is None:
                    resolution_store.replace_mount_snapshot(scopes, ())
                else:
                    mount_service.attach_resolution_store(resolution_store, scopes)

            async def prepare_project_run(project: str) -> None:
                if mount_service is not None:
                    output = mount_service.project_context(project).output_mount
                    if output is not None and any(
                        row["id"] == output and row["state"] in {"pending", "scanning"}
                        for row in mount_service.table.descriptors()
                    ):
                        await mount_service.scan(app, output, pending_only=True)

            sandbox_replacement_pending = False

            async def admit_sandbox_job(job: Job, running: Sequence[Job]) -> bool:
                nonlocal sandbox_replacement_pending
                assert mount_service is not None and sandbox_policy is not None
                mount_service.refresh_models()

                def uses_grants(candidate: Job) -> bool:
                    return candidate.execution is None or composer.uses_host_grants(
                        candidate.execution,
                        candidate.compiled_graph.graph
                        if candidate.compiled_graph is not None
                        else candidate.graph,
                    )

                if not uses_grants(job):
                    return True
                if (
                    sandbox_replacement_pending
                    or mount_service.pending_changes()["restartRequired"]
                ):
                    if any(uses_grants(active) for active in running):
                        return False
                    async with composer.publication_transaction():
                        sandbox_replacement_pending = True
                        changed = mount_service.apply_pending_grants()
                        for mount_id in changed:
                            mount_service.scan_soon(app, mount_id)
                        mounts = tuple(
                            mount
                            for mount_id in mount_service.mount_ids()
                            if (mount := mount_service.table.get(mount_id)) is not None
                        )
                        paths = tuple(str(mount.path) for mount in mounts)
                        writable = tuple(
                            str(mount.path) for mount in mounts if mount.mode == "readwrite"
                        )
                        policy = replace(
                            sandbox_policy,
                            ro_binds=tuple(dict.fromkeys((*sandbox_static_ro_binds, *paths))),
                            protected_ro_exceptions=tuple(
                                dict.fromkeys((*sandbox_static_ro_exceptions, *paths))
                            ),
                            protected_rw_exceptions=writable,
                        )
                        await composer.replace_sandbox_grants(policy, writable)
                        sandbox_replacement_pending = False
                mount_service.table.import_local_bindings(mount_service.settings_table)
                if job.execution is not None:
                    job.execution = composer.rebind_execution(job.execution, job.graph)
                return True

            redactor = PathRedactor(redaction_roots)
            app = create_app(
                make_engine,
                composition.schemas,
                pack_route_dispatch=composer.call_pack_route,
                pack_function_dispatch=composer.call_pack_function,
                lookup_dispatch=composer.call_lookup,
                lookup_marks=composer.lookup_marks,
                frontend_module_read=composer.read_frontend_module,
                max_running_jobs=max_running_jobs,
                governor=governor,
                development_description=development_description,
                services={
                    "name": services.name,
                    "identityBase": services.identity_base,
                    "gatewayBase": services.gateway_base,
                },
                packs=composition.packs,
                node_packs=composition.node_packs,
                execution_arms=composition.execution_arms,
                allow_hosts=[args.host, *args.allow_host],
                allow_origins=args.allow_origin,
                trusted_upload_origins=lambda: (
                    *args.trusted_upload_origin,
                    *frontend_listener_origins,
                    *(
                        home_upload_origins(args.generation.parent.parent)
                        if args.generation is not None
                        else ()
                    ),
                ),
                response_compression=response_compression,
                runtime_offline=runtime_offline,
                authenticator=authenticator,
                forwarded_by=entry_public_key,
                machine_access=machine_access,
                principal_permissions=principal_permissions,
                user_session_freshness_seconds=args.user_session_freshness_seconds,
                library=library if library_helper is None else None,
                make_library=bind_library if library_helper is not None else None,
                history=history,
                training_sessions=training_sessions,
                choices=composition.choices,
                lazy_choices=composition.lazy_choices,
                schema_owners=composition.schema_owners,
                choice_owners=composition.choice_owners,
                compat_skips=composition.compat_skips,
                settings=runtime_settings,
                secret_execution_available=secret_base_available,
                secret_workers=composer.secret_workers,
                machine_trust_path=Path(
                    os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")
                ).expanduser()
                / "machine-trust.sqlite3",
                secrets_root=Path(
                    os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster")
                ).expanduser()
                / "node-secrets",
                pack_settings_root=(
                    library_helper
                    if library_helper is not None
                    else Path(args.library_root) / "pack-settings"
                    if args.library_root
                    else None
                ),
                redactor=redactor,
                attention_policy=attention_policy,
                execution_journal=execution_journal,
                memory_headroom_changed=composer.set_memory_headroom,
                residency_memory_budgets=composer.residency_memory_budgets,
                applied_aimdo_policies=composer.applied_aimdo_policies,
                workers=lambda: composer.workers(remote_specs),
                place_execution=composer.place_execution,
                full_free=composer.full_free,
                prepare_project_run=prepare_project_run,
                admit_job=(
                    admit_sandbox_job
                    if mount_service is not None and sandbox_policy is not None
                    else None
                ),
                prepare_remote_run=prepare_remote_run if account is not None else None,
                finish_remote_run=finish_remote_run if account is not None else None,
                federated_asset_paths=(
                    _FEDERATED_ASSET_PATHS if resolution_store is not None else None
                ),
                federated_asset_store=resolution_store,
                federated_asset_sources=(),
                federated_asset_provider_policy=provider_policy,
                _federated_asset_cursor_key=cursor_key,
            )
            if args.event_loop_stall_threshold is not None:
                _install_event_loop_stall_diagnostics(
                    app,
                    threshold=args.event_loop_stall_threshold,
                    logger=log,
                )
        except BaseException:
            close_resolution_store()
            principal_permissions.close()
            raise

        if args.library_root:
            from dinkster_server.projects import add_project_routes

            from dinkster import __version__

            add_project_routes(
                app,
                library_helper if library_helper is not None else Path(args.library_root),
                engine_version=__version__,
            )

        async def close_federated_assets(_: web.Application) -> None:
            close_resolution_store()

        if resolution_store is not None:
            app.on_cleanup.append(close_federated_assets)

        async def security_status(request: web.Request) -> web.Response:
            result = composer.security_status()
            principal = principal_for(request)
            work = list(cast("list[dict[str, object]]", result.get("work", [])))
            for job in request.app[STATE_KEY].queue.jobs():
                if not principal.allows_in(job.scope, "jobs:read"):
                    continue
                node_types: set[str] = set()
                graphs = [job.graph]
                while graphs:
                    for node in graphs.pop().nodes.values():
                        if isinstance(node, GraphNode):
                            node_types.add(node.node_type)
                        else:
                            graphs.append(node.body)
                work.append(
                    {
                        "kind": "job",
                        "clientId": job.key.client_id,
                        "jobId": job.key.job_id,
                        "runId": job.run_id,
                        "state": job.state,
                        "workflow": job.source_document or None,
                        "nodeTypes": sorted(node_types),
                        "extensionSnapshotDigest": (
                            job.execution.extension_snapshot_digest
                            if job.execution is not None
                            else None
                        ),
                    }
                )
            result["work"] = work
            result["workInventory"] = {
                "workers": "registered",
                "jobs": "visible-queue-and-retained-history",
                "attribution": "Submitted job graphs, not proof of execution or incident impact.",
            }
            return web.json_response(result)

        async def security_answer(request: web.Request) -> web.Response:
            if not machine_access_enabled(request) and not principal_for(request).is_operator:
                raise web.HTTPForbidden(text="Security answers require human settings authority.")
            if security is None:
                raise web.HTTPConflict(text="Security trust is not provisioned for this install.")
            try:
                data = await request.json()
                if (
                    not isinstance(data, dict)
                    or set(data) != {"registry", "notice", "revision", "approved"}
                    or not isinstance(data["registry"], str)
                    or not isinstance(data["notice"], str)
                    or type(data["revision"]) is not int
                    or data["revision"] < 1
                    or type(data["approved"]) is not bool
                ):
                    raise ValueError(
                        "Answer requires registry, notice, revision and explicit approved boolean."
                    )
                notice = UUID(data["notice"])
                security.store.answer(
                    data["registry"], notice, data["revision"], approved=data["approved"]
                )
            except (ValueError, TypeError) as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            return web.json_response(
                {
                    "registry": data["registry"],
                    "notice": str(notice),
                    "revision": data["revision"],
                    "decision": security.store.decision(data["registry"], notice, data["revision"]),
                    "automaticResume": False,
                }
            )

        async def folder_places(_request: web.Request) -> web.Response:
            # Only Home browses the host filesystem; standalone forms accept typed paths.
            return web.json_response({"places": []})

        app.router.add_get("/supervisor/folders/places", folder_places)
        add_account_routes(
            app,
            account,
            browser_binding_path=Path(browser_binding_path) if browser_binding_path else None,
        )
        app.router.add_get("/api/security", security_status)
        app.router.add_post("/api/security/answers", security_answer)
        _add_collaboration_routes(
            app,
            engine_root / "sessions.sqlite" if engine_root is not None else None,
        )
        if resolver_indexes is not None:
            add_resolver_index_routes(
                app,
                resolver_indexes,
                official_url=args.official_resolver_url,
                official_provider_id=args.official_resolver_provider_id,
            )
        # Name-guess lookups for imported ComfyUI workflows: candidates
        # come from mount catalogs, pack declarations, and resolver indexes;
        # accepting one is the client's explicit gesture. Always registered -
        # an empty composition answers with empty candidates, not a 404.
        add_guess_routes(app)
        if mount_service is not None:
            # GET routes serve everyone; the mutation half answers 403
            # mount-changes-disabled unless --allow-mount-changes opted in.
            add_mount_routes(app, mount_service)
        if model_downloads is not None:
            add_model_download_routes(app, model_downloads)
            add_model_license_routes(app, model_downloads)
        add_workflow_requirement_routes(
            app,
            manifests=lambda: {
                name: load_manifest(resolve_manifest_path(spec.manifest))
                for name, spec in composer.pack_specs().items()
            },
            engine_variant=args.engine_variant,
            generation=args.generation,
        )
        if installer is not None:
            # Live install activation: reconcile the served surface with
            # the install root's current generation without a restart.
            # Not dev-gated - the mutation was authorized at dinkster-pack
            # apply time; this endpoint only delivers it.
            install_busy = asyncio.Lock()
            add_activation_routes(app, composer, installer, busy=install_busy)
        if args.allow_pack_install and args.generation is not None:
            add_pack_install_routes(
                app,
                args.generation.parent.parent,
                redactor=redactor,
                staging_root=scratch_root / "staging" if scratch_root else None,
            )
        watcher: PackWatcher | None = None
        if args.watch_packs:
            # Pack hot reload is a dev affordance: production installs
            # change packs through the manager's plan/apply flow, never a
            # live mutation endpoint. Not registered = 404, no half-open
            # surface to secure.
            add_reload_routes(app, composer, redactor=redactor)
            if args.watch_packs:
                # The watcher is sugar over the same coordinator the
                # endpoint uses: one reload implementation, two triggers.

                async def reload_changed(name: str) -> None:
                    await apply_reload(app[STATE_KEY], composer, name)

                def watch_targets() -> dict[str, Path]:
                    return {
                        name: path
                        for name, path in composer.watch_targets().items()
                        if args.generation is None or name in live_pack_names
                    }

                watcher = PackWatcher(watch_targets, reload_changed)
        if frontend_bundle is not None or args.frontend_dev:
            install_frontend(
                app,
                bundle=frontend_bundle,
                development_url=args.frontend_dev or None,
            )

        state = app[STATE_KEY]
        default_failure_count = len(default_pack_failures)
        total = default_failure_count + len(specs) + len(remote_specs)
        # Every intended pack and remote gets a report row up front
        # ("pending"), so /api/composition tells the whole startup story
        # from the first request - including what has not landed yet.
        keys = (
            state.seed_composition(
                [*default_pack_failures]
                + [_spec_label(entry) for entry in specs]
                + [spec.name for spec in remote_specs]
            )
            if total
            else []
        )
        default_failure_keys = keys[:default_failure_count]
        pack_start = default_failure_count
        remote_start = pack_start + len(specs)
        pack_keys = keys[pack_start:remote_start]
        remote_keys = keys[remote_start:]
        if total:
            # Set before the port binds, so the very first health probe
            # already narrates composition instead of racing it.
            state.narrate_composition(0, total)
        drive_tasks: list[asyncio.Task[None]] = []
        pack_report_keys: dict[str, str] = {}
        # Set once startup composition reaches a terminal state, so the
        # reconnect supervisor never races the initial add_remote pass.
        startup_composed = asyncio.Event()

        async def start_composition(app: web.Application) -> None:
            # on_startup runs inside run_app's main task; capturing it is
            # what lets a composition failure abort the whole process.
            main_task = asyncio.current_task()

            if args.bound_endpoint is not None:

                async def monitor_shutdown() -> None:
                    assert args.bound_endpoint is not None
                    while not args.bound_endpoint.with_suffix(".stop").exists():
                        await asyncio.sleep(0.1)
                    if main_task is not None:
                        main_task.cancel()

                drive_tasks.append(asyncio.create_task(monitor_shutdown()))

            async def monitor_security() -> None:
                assert security is not None
                try:
                    while True:
                        await asyncio.to_thread(security.refresh)
                        if await composer.enforce_security():
                            raise RuntimeError("security block requires whole-engine stop")
                        await asyncio.sleep(security.settings.refresh_interval_seconds)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    failure.append(exc)
                    log.error("security monitor stopped the host: %s", exc)
                    if main_task is not None:
                        main_task.cancel()

            if security is not None:
                drive_tasks.append(asyncio.create_task(monitor_security()))

            async def refresh_account() -> None:
                assert account is not None
                try:
                    await run_owned_thread(account.refresh_runs)
                except (ValueError, OSError):
                    log.warning(
                        "Remote account credentials unavailable; sign in or check the project link"
                    )

            async def monitor_account() -> None:
                while True:
                    await asyncio.sleep(30)
                    await refresh_account()

            async def monitor_external_token() -> None:
                while True:
                    await asyncio.sleep(1)
                    sync_external_token()

            async def drive() -> None:
                if account is not None:
                    await refresh_account()
                    drive_tasks.append(asyncio.create_task(monitor_account()))
                elif external_token_source is not None:
                    sync_external_token()
                    drive_tasks.append(asyncio.create_task(monitor_external_token()))

                async def publish_delta(delta: PackDelta) -> int:
                    validation = await state.prepare_replace(
                        (), (), delta.schemas, delta.packs, delta.node_packs
                    )
                    return state.replace(
                        (),
                        (),
                        delta.schemas,
                        delta.packs,
                        delta.node_packs,
                        execution_arms=delta.execution_arms,
                        remove_choices=tuple(delta.derived_choices),
                        choices={**delta.choices, **delta.derived_choices},
                        lazy_choices=delta.lazy_choices,
                        schema_owners=delta.schema_owners,
                        choice_owners=delta.choice_owners,
                        compat_skips=delta.compat_skips,
                        _validation=validation,
                    )

                async def publish_removal(result: RemoveResult) -> int:
                    validation = await state.prepare_replace(
                        result.removed_types,
                        result.removed_packs,
                        {},
                        {},
                        {},
                    )
                    return state.replace(
                        result.removed_types,
                        result.removed_packs,
                        {},
                        {},
                        {},
                        execution_arms=result.execution_arms,
                        remove_choices=(
                            *result.removed_choices,
                            *result.derived_choices,
                        ),
                        choices=result.derived_choices,
                        choice_owners=result.choice_owners,
                        remove_compat_skips=result.removed_compat_skips,
                        _validation=validation,
                    )

                try:
                    completed_before_packs = 0
                    for (pack_id, pack_failure), failure_key in zip(
                        default_pack_failures.items(), default_failure_keys, strict=True
                    ):
                        state.mark_pack_failed(failure_key, str(pack_failure))
                        log.error(
                            "pack %s failed to resolve: %s",
                            pack_id,
                            pack_failure,
                        )
                        if args.strict_packs:
                            failure.append(pack_failure)
                            if main_task is not None:
                                main_task.cancel()
                            return
                        completed_before_packs += 1
                        state.narrate_composition(completed_before_packs, total)
                    for spec_index, (entry, key) in enumerate(
                        zip(specs, pack_keys, strict=True),
                    ):
                        done = completed_before_packs + spec_index + 1
                        try:
                            if (
                                spec_index < resolved_default_pack_count
                                and isinstance(entry, PackSpec)
                                and not entry.in_process
                                and _is_standard_vision_pack(entry)
                            ):
                                entry = await asyncio.to_thread(
                                    _prepare_default_pack,
                                    entry,
                                    venv_root=default_pack_venv_root,
                                    accelerator=default_pack_accelerator,
                                    development=development,
                                )
                            async with composer.publication_transaction():
                                delta = await composer.add_pack(entry)
                                epoch = await composer.finish_publication(publish_delta(delta))
                        except asyncio.CancelledError:
                            raise
                        except BaseException as exc:
                            # One pack failing does not cost the others:
                            # add_pack is atomic (a failed pack merges
                            # nothing), so record the error - process-
                            # lifetime cache on /api/composition plus the
                            # pack_failed event - and keep composing.
                            # --strict-packs restores config-is-fatal.
                            state.mark_pack_failed(key, str(exc))
                            log.error("pack %s failed to compose: %s", key, exc)
                            if args.strict_packs:
                                failure.append(exc)
                                if main_task is not None:
                                    main_task.cancel()
                                return
                            state.narrate_composition(done, total)
                            continue
                        state.mark_pack_announced(key, epoch)
                        pack_report_keys[delta.pack] = key
                        if assembler is not None:
                            assembler.environment["packs"] = sorted(composition.packs)
                        state.narrate_composition(done, total)
                        log.info(
                            "pack %s announced (%d/%d, epoch %d)",
                            delta.pack,
                            done,
                            total,
                            epoch,
                        )
                    # Remote workers compose after the packs, one at a
                    # time, with the same per-entry failure handling:
                    # add_remote is atomic, so a dead or misconfigured
                    # daemon is recorded and the rest keep composing.
                    for done, (remote_spec, key) in enumerate(
                        zip(remote_specs, remote_keys, strict=True),
                        start=completed_before_packs + len(specs) + 1,
                    ):
                        try:
                            async with composer.publication_transaction():
                                delta = await composer.add_remote(remote_spec)
                                epoch = await composer.finish_publication(publish_delta(delta))
                        except asyncio.CancelledError:
                            raise
                        except BaseException as exc:
                            state.mark_pack_failed(key, str(exc))
                            log.error("remote worker %s failed to compose: %s", key, exc)
                            if args.strict_packs:
                                failure.append(exc)
                                if main_task is not None:
                                    main_task.cancel()
                                return
                            state.narrate_composition(done, total)
                            continue
                        state.mark_pack_announced(key, epoch)
                        if assembler is not None:
                            assembler.environment["packs"] = sorted(composition.packs)
                        state.narrate_composition(done, total)
                        log.info(
                            "remote worker %s announced (%d/%d, epoch %d)",
                            delta.pack,
                            done,
                            total,
                            epoch,
                        )
                    while incomplete := composer.incomplete_generation_removals():
                        missing_types = sorted(
                            node_type
                            for node_types in incomplete.values()
                            for node_type in node_types
                        )
                        reason = "schema-only nodes have no execution provider: " + ", ".join(
                            missing_types
                        )
                        if args.strict_packs:
                            raise CompositionError(reason)
                        for pack, node_types in incomplete.items():
                            async with composer.publication_transaction():
                                result = await composer.remove_pack(pack)
                                epoch = await composer.finish_publication(publish_removal(result))
                            detail = (
                                "schema-only nodes have no execution provider: "
                                + ", ".join(sorted(node_types))
                                if node_types
                                else f"required pack was retracted because {reason}"
                            )
                            key = pack_report_keys.get(pack, pack)
                            state.mark_pack_failed(key, detail)
                            log.error("pack %s retracted: %s", pack, detail)
                            if assembler is not None:
                                assembler.environment["packs"] = sorted(composition.packs)
                    composer.validate_complete_generation()
                    # The positive "loading actually finished" moment:
                    # clears the health/nodes narration and (when packs
                    # composed) emits composition_complete with the final
                    # epoch - after the last schema_changed, always.
                    # "Complete" means every pack reached a terminal state,
                    # not that every pack loaded: failures ride the event's
                    # "failed" list and stay on /api/composition.
                    state.complete_composition()
                    if args.node_table_record is not None:
                        try:
                            write_node_table_record(
                                state,
                                args.node_table_record,
                                None if args.generation is None else args.generation.name,
                            )
                        except OSError as error:
                            log.warning("node table record not written: %s", error)
                    node_count = len(state.schemas)
                    failed = [
                        key for key in keys if state.composition_packs[key].get("state") == "failed"
                    ]
                    pack_note = f", {len(composition.packs)} pack(s)" if composition.packs else ""
                    fail_note = f", {len(failed)} FAILED (see /api/composition)" if failed else ""
                    print(
                        f"dinkster server: {node_count} node types{pack_note} composed{fail_note}"
                    )
                    startup_composed.set()
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    # Host wiring failure (not one pack's): the process
                    # goes down loudly (exit nonzero via main()), exactly
                    # like the pre-progressive startup - just after the
                    # port opened instead of before.
                    failure.append(exc)
                    log.error("composition failed: %s", exc)
                    if main_task is not None:
                        main_task.cancel()

            drive_tasks.append(asyncio.create_task(drive()))

            async def reload_schema_sources() -> None:
                while True:
                    name = await schema_reload_requests.get()
                    try:
                        await apply_reload(app[STATE_KEY], composer, name)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        log.warning("pack %s automatic schema reload failed: %s", name, exc)
                    finally:
                        schema_reload_pending.discard(name)

            drive_tasks.append(asyncio.create_task(reload_schema_sources()))
            if remote_specs:
                supervisor = RemoteReconnectSupervisor(state, composer, remote_specs, remote_keys)

                async def supervise() -> None:
                    # Waits forever when startup composition failed as a
                    # host wiring problem - the process is going down.
                    await startup_composed.wait()
                    await supervisor.run()

                drive_tasks.append(asyncio.create_task(supervise()))
            if mount_service is not None:
                # Mount scans ride their own task, parallel to pack
                # composition: hashing a model library must not delay
                # pack announcements (or vice versa), and each finished
                # scan announces itself with mounts_changed.
                drive_tasks.append(asyncio.create_task(mount_service.scan_all(app)))
            if watcher is not None:
                # Started alongside composition (first sighting of each
                # pack takes a baseline without firing, so watching during
                # startup is safe) and cancelled with the drive tasks.
                drive_tasks.append(asyncio.create_task(watcher.run()))

        async def stop_composition(_: web.Application) -> None:
            errors: list[Exception] = []
            for task in drive_tasks:
                task.cancel()
            await asyncio.gather(*drive_tasks, return_exceptions=True)
            if generation_service is not None:
                try:
                    await asyncio.to_thread(generation_service.close)
                except Exception as error:
                    errors.append(error)
            if mount_service is not None:
                try:
                    await mount_service.close()
                except Exception as error:
                    errors.append(error)
            if sampler is not None:
                try:
                    sampler.stop()
                except Exception as error:
                    errors.append(error)
            try:
                await composition.close()
            except Exception as error:
                errors.append(error)
            if errors:
                raise ExceptionGroup("server cleanup failed", errors)

        app.on_startup.append(start_composition)
        app.on_cleanup.append(stop_composition)
        if generation_service is not None:
            add_generation_routes(app, generation_service, register_cleanup=False)
        pack_note = f", composing {total} pack(s)" if total else ""
        print(f"dinkster server on http://{args.host}:{args.port} (diagnostic core{pack_note})")
        return app

    from dinkster_security.origins import listener_origins

    if args.generation is not None:
        from dinkster_supervisor.environment_listener import home_upload_origins

    listener = socket.create_server(
        (args.host, args.port),
        family=socket.AF_INET6 if ":" in args.host else socket.AF_INET,
    )
    try:
        args.port = listener.getsockname()[1]
        if args.bound_endpoint is not None:
            pending = args.bound_endpoint.with_suffix(".tmp")
            pending.write_text(
                json.dumps(
                    {
                        "format": "dinkster.bound-endpoint/1",
                        "port": args.port,
                        "shutdown": "file/1",
                    }
                )
            )
            pending.replace(args.bound_endpoint)
        # Upgrade tickets travel in the query string; default aiohttp access
        # logging includes it verbatim in the request target.
        web.run_app(
            build_app(),
            sock=listener,
            print=None,
            access_log=None,
        )
    except asyncio.CancelledError:
        if failure:
            raise SystemExit(f"composition failed: {failure[0]}") from failure[0]
        if args.bound_endpoint is None or not args.bound_endpoint.with_suffix(".stop").exists():
            raise
    finally:
        listener.close()
        if external_token_directory is not None:
            external_token_directory.cleanup()


if __name__ == "__main__":
    main()
