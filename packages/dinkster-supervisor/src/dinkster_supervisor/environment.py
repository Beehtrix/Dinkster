"""Shared command-line boundary for environment management and Desktop."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from platform import machine
from time import monotonic
from typing import Any, cast
from uuid import UUID

from dinkster_store import object_path, pack_archive_path
from dinkster_store.primitives import open_read, read_bytes, read_text

from .environment_adoption import dependency_comparison, standalone_inputs
from .environment_artifacts import (
    acquire,
    acquire_pack_locks,
    discover,
    runtime_inputs,
    validate_manifest,
)
from .environment_collection import (
    automatic_generation_collection,
    cleanup_collection,
    collect_generations,
    collection_plan,
    collection_policy,
    collection_preview,
    generation_maintenance_directory,
    recover_collection,
    recover_store_collection,
    retry_generation_collection,
    store_collection_plan,
)
from .environment_custom import (
    base_details,
    build_custom_base,
    custom_selection,
    native_template,
    prepare_custom_pack_locks,
    variant_file,
)
from .environment_development import development_description, live_source_status
from .environment_generations import (
    build_generation,
    pack_operation,
    prepare_engine_interpreter,
    prepare_registry_inputs,
    project_operation,
    stage_pack_sources,
    verify_base_inputs,
)
from .environment_hardware import detect_graphics_cards, hardware_selection
from .environment_history import activation_entries, attempts, history, import_generation
from .environment_library import library_api_impact, library_list, library_plan, project_environment
from .environment_listener import PublicListener, read_response_compression, read_runtime_offline
from .environment_move import (
    MoveRefused,
    execute_move,
    moved_library_to,
    moved_to,
    plan_move,
    recover_moves,
)
from .environment_nodes import read_node_exclusions
from .environment_pack_install import apply_pack_install, inspect_pack_install, plan_pack_install
from .environment_packs import read_pack_selection
from .environment_previews import prepare_preview_storage, read_preview_storage
from .environment_progress import PreparationCancelled, observe_preparation, preparation_progress
from .environment_restore import restore_entry
from .environment_runtime import (
    engine_assignments,
    engine_status,
    require_idle,
    sandbox_readiness,
    start_engine,
    stop_engine,
    validate_assignment,
)
from .environment_scratch import prepare_scratch_storage, read_scratch_storage
from .environment_space import space_report
from .environment_state import (
    EnvironmentError,
    Generation,
    Journal,
    atomic_write,
    content_digest,
    generation_number,
    interpreter,
    journal_paths,
    library_engine,
    library_root,
    read_current,
    read_document,
    shared_library,
    update_selection_identity,
    write_document,
    writer_lock,
    writer_operation,
)
from .environment_stores import (
    prune_installation_references,
    register_installation,
    register_project,
    registry_path,
    select_store,
    setup_registration,
    store_projects,
)
from .environment_tools import acquire_tools
from .environment_transactions import (
    activate,
    activation_status,
    begin_activation,
    begin_setup,
    next_generation,
    recover_activation,
)
from .environment_uploads import read_upload_limits


def _settings(root: Path) -> dict[str, object] | None:
    path = root / "environment.json"
    if not path.exists():
        return None
    document = read_document(path)
    if document.get("format") != "dinkster.project/1":
        raise EnvironmentError("unsupported environment format")
    if document.get("channel") not in ("stable", "nightly"):
        raise EnvironmentError("environment channel must be stable or nightly")
    variant, mirrors, port = document.get("variant"), document.get("mirrors"), document.get("port")
    if not isinstance(variant, str) or not variant:
        raise EnvironmentError("environment variant must be a nonempty string")
    if not isinstance(mirrors, list):
        raise EnvironmentError("environment mirrors must be an array")
    if any(not isinstance(mirror, str) or not mirror for mirror in cast("list[object]", mirrors)):
        raise EnvironmentError("environment mirrors must contain nonempty strings")
    if document.get("packageIndex") is not None and (
        not isinstance(document["packageIndex"], str) or not document["packageIndex"]
    ):
        raise EnvironmentError("environment packageIndex must be a nonempty URL or null")
    if type(port) is not int or not 1 <= port <= 65535:
        raise EnvironmentError("environment port must be in 1..65535")
    PublicListener.read(document.get("publicListener", {}))
    read_response_compression(document.get("responseCompression", False))
    read_runtime_offline(document.get("runtimeOffline", False))
    read_upload_limits(
        document.get("uploadLimits"),
        no_upload_size_limit=document.get("noUploadSizeLimit", False),
    )
    read_pack_selection(document.get("packSelection", {}))
    read_node_exclusions(document.get("excludedNodeTypes", []))
    read_scratch_storage(document.get("scratchStorage", {}))
    read_preview_storage(document.get("previewStorage", {}))
    return document


def _query(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    current = read_current(root)
    result["current"] = current
    if args.operation == "doctor" and args.sandbox:
        if current is None:
            raise EnvironmentError(
                "environment has no active snapshot; "
                "install an engine to check pack sandbox readiness"
            )
        result["sandbox"] = sandbox_readiness(root, current)
        return 0
    if args.operation == "space":
        result["space"] = space_report(root)
        return 0
    if args.operation == "library-api-impact":
        result["plan"] = library_api_impact(root, args.api_min, args.api_max)
        return 0
    if args.operation == "library-list":
        result["library"] = library_list(
            root, args.kind, project=args.project, limit=args.limit, cursor=args.cursor
        )
        return 0
    if args.operation in {"project-get", "project-check", "project-select"}:
        if args.operation == "project-get":
            result.update(project_environment(root, args.project))
        else:
            already_noticed = False
            configured_library = library_root(root)
            if configured_library and (Path(configured_library) / "records-format.lock").is_file():
                import os

                from dinkster_library import LibraryError
                from dinkster_library._helper_locks import Coordination

                try:
                    coord = Coordination(
                        Path(configured_library),
                        environment={**os.environ, "DINKSTER_LIBRARY_WAIT_NOTICE": "1"},
                    )
                    with coord.admission():
                        pass
                    already_noticed = coord.wait_noticed
                except LibraryError as error:
                    raise EnvironmentError(str(error)) from error
            with writer_lock(root):
                result.update(
                    project_environment(
                        root,
                        args.project,
                        preflight=args.operation == "project-check",
                        revision=args.revision if args.operation == "project-select" else None,
                        apply=args.operation == "project-select" and args.yes,
                        wait_notice=not already_noticed,
                    )
                )
            if args.operation == "project-select":
                result["status"] = "applied" if args.yes else "planned"
        return 0
    if args.operation == "history":
        result["plan"] = library_plan(root)
        entries = history(root)
        for entry in entries:
            snapshot = cast("dict[str, object]", entry["snapshot"])
            if snapshot.get("source") == "source":
                manifest = json.loads(
                    cast("dict[str, str]", snapshot["metadata"])["engine-manifest.json"]
                )
                sources = manifest.get("sources", {})
                provenance = json.loads(
                    cast("dict[str, str]", snapshot["metadata"]).get("artifact-sources.json", "{}")
                )
                if provenance.get("packs"):
                    sources = {**sources, "packs": provenance["packs"]}
                entry.update(
                    sources=sources,
                    published=False,
                    reproducible=False,
                    sourceDescription="source: unpublished and non-reproducible",
                )
            if "development-sources.json" in cast("dict[str, str]", snapshot["metadata"]):
                entry["sourceDescription"] = development_description(
                    json.loads(
                        cast("dict[str, str]", snapshot["metadata"])["development-sources.json"]
                    )
                )
        if args.history_action == "show":
            selected = next((entry for entry in entries if entry["id"] == args.entry), None)
            if selected is None:
                raise EnvironmentError(f"installation history has no entry {args.entry}")
            result["entry"] = selected
        else:
            result["history"] = entries
            result["attempts"] = attempts(root)
        return 0
    settings = _settings(root)
    if current is not None and args.operation in {"status", "doctor"}:
        generation_root = root / "builds" / str(current)
        generation = Generation.read(generation_root / "build.json")
        if "development-sources.json" in dict(generation.files):
            development = read_document(generation_root / "development-sources.json")
            result["sourceDescription"] = development_description(development)
            result["liveSources"] = live_source_status(development)
        manifest = generation_root / "base-manifest.json"
        if generation.source != "local" and manifest.is_file():
            base = read_document(manifest)
            if (
                base.get("id") != generation.base
                or base.get("variant") != generation.variant
                or dict(generation.files).get("base-manifest.json") != content_digest(manifest)
            ):
                raise EnvironmentError("retained base manifest does not match active snapshot")
            result["base"] = base_details(base)
        elif generation.source != "local" and (root / "store").is_file():
            store = Path(read_text(root / "store", encoding="utf-8").strip())
            if not store.is_absolute():
                raise EnvironmentError("environment store must be absolute")
            manifest = object_path(store / "bases", generation.base) / "manifest.json"
            if manifest.is_file():
                base = validate_manifest(read_bytes(manifest), generation.base, generation.variant)
                result["base"] = base_details(base)
        manifest = generation_root / "engine-manifest.json"
        if manifest.is_file() and read_document(manifest).get("source") == "git":
            from .environment_development import source_identity

            engine = read_document(manifest)
            if source_identity(engine) != generation.engine_release or dict(generation.files).get(
                "engine-manifest.json"
            ) != content_digest(manifest):
                raise EnvironmentError("retained source manifest does not match active snapshot")
            result.update(
                source="source",
                kind="source",
                published=False,
                reproducible=False,
                sources=engine["sources"],
                sourceDescription=(
                    "source: unpublished and non-reproducible; selected Git checkout code"
                ),
                engine={
                    "release": generation.engine_release,
                    "version": generation.engine_version,
                    "label": engine.get("label"),
                },
            )
        elif generation.source != "local" and manifest.is_file():
            engine = validate_manifest(read_bytes(manifest), generation.engine_release, None)
            if engine["version"] != generation.engine_version:
                raise EnvironmentError("retained engine version does not match active snapshot")
            if engine.get("label") is not None and not isinstance(engine["label"], str):
                raise EnvironmentError("engine manifest label must be a string or null")
            result["engine"] = {
                "release": generation.engine_release,
                "version": generation.engine_version,
                "label": engine.get("label"),
            }
        provenance = generation_root / "artifact-sources.json"
        if provenance.is_file() and read_document(provenance).get("packs"):
            if content_digest(provenance) != dict(generation.files).get(provenance.name):
                raise EnvironmentError("retained source identities do not match active snapshot")
            sources = cast("dict[str, object]", result.setdefault("sources", {}))
            sources["packs"] = read_document(provenance)["packs"]
            result.update(
                source="source",
                kind="source",
                published=False,
                reproducible=False,
                sourceDescription=(
                    "source: unpublished and non-reproducible; selected Git pack code"
                ),
            )
    if args.operation == "catalog":
        mirrors = tuple(args.mirror or (cast("list[str]", settings["mirrors"]) if settings else ()))
        channel = args.channel or (cast("str", settings["channel"]) if settings else "stable")
        catalog = discover(mirrors, channel)
        result.update(
            channel=channel, channelManifest=catalog.document, variants=catalog.variants()
        )
        if args.hardware:
            result["hardware"] = hardware_selection(
                catalog.bases, detect_graphics_cards(), assigned=tuple(args.gpu)
            )
    elif args.operation == "status":
        result.update(
            channel=settings["channel"] if settings else None,
            variant=settings["variant"] if settings else None,
            engines=list(engine_status(root)),
            plan=library_plan(root),
        )
        if current is not None:
            try:
                result["cleanup"] = collection_preview(root)
            except (OSError, ValueError) as exc:
                result["cleanup"] = {"warnings": [str(exc)], "generations": [], "quarantine": []}
    elif args.operation == "doctor":
        if current is None:
            raise EnvironmentError("environment has no active snapshot")
        generation_root = root / "builds" / str(current)
        generation = Generation.read(generation_root / "build.json")
        if generation.number != current:
            raise EnvironmentError("snapshot directory and recorded number disagree")
        if generation.source == "local":
            result["source"] = "local"
            result["plan"] = [
                "locally resolved, no base manifest; checking recorded local inventory"
            ]
        changes = list(generation.drift(generation_root))
        if "development-sources.json" in dict(generation.files):
            from .environment_restore_plan import missing_inputs

            snapshots = [
                cast("dict[str, object]", entry["snapshot"])
                for entry in history(root)
                if entry["generation"] == current
            ]
            if not snapshots:
                raise EnvironmentError("development snapshot has no captured history")
            store = Path(read_text(root / "store", encoding="utf-8").strip())
            if not store.is_absolute():
                raise EnvironmentError("environment store must be absolute")
            missing = missing_inputs(snapshots[-1], store, offline=True)
            live = bool(result["liveSources"])
            result["exactRecovery"] = {"available": not live and not missing, "missing": missing}
            result["plan"] = [
                cast("str", result["sourceDescription"]),
                "live sources cannot be restored exactly; run develop without live marks to capture"
                if live
                else "exact recovery artifacts retained"
                if not missing
                else "exact recovery artifacts missing; restore will refuse",
            ]
        if (generation_root / "packs").exists() and not changes:
            store_file = root / "store"
            try:
                store = Path(read_text(store_file, encoding="utf-8").strip())
            except OSError as exc:
                raise EnvironmentError("cannot read environment store pointer") from exc
            if not store.is_absolute():
                raise EnvironmentError("environment store must be absolute")
            try:
                pack_operation(
                    "doctor",
                    generation=generation_root,
                    store=store,
                    variant=generation.variant,
                    worker_protocol=generation.worker_protocol,
                    own_environment_size=0,
                    in_process_packs=generation.in_process_packs,
                )
            except EnvironmentError as exc:
                changes.append(str(exc))
        result.update(changes=changes, status="drift" if changes else "clean")
        return 1 if changes else 0
    return 0


def _confirmed(args: argparse.Namespace, plan: list[str]) -> bool:
    if args.yes:
        return True
    if args.plan or args.json:
        return False
    if not sys.stdin.isatty():
        raise EnvironmentError(
            "confirmation requires a terminal; use --yes to apply or --plan to inspect"
        )
    print("\n".join(plan), file=sys.stderr)
    return input("Apply this plan? [y/N] ").strip().lower() in {"y", "yes"}


def _recover_pending(root: Path, *, locked_store: Path | None = None) -> None:
    if locked_store is None:
        recover_moves(root)
    if locked_store is not None:
        recover_store_collection(locked_store, locked_root=root)
    elif (root / "store").exists():
        store = Path(read_text(root / "store", encoding="utf-8").strip())
        if not store.is_absolute():
            raise EnvironmentError("environment store must be absolute")
        if (store / "collection").exists() or (store / "collection").is_symlink():
            with writer_lock(store):
                recover_store_collection(store)
    for path in sorted(journal_paths(root)):
        journal = Journal.read(path)
        if journal.operation == "move":
            if journal.incomplete:
                raise EnvironmentError("move requires recovery before acquiring environment locks")
            continue
        if journal.stage == "complete" and journal.history_entry is not None:
            with ExitStack() as locks:
                if locked_store is None:
                    locks.enter_context(writer_lock(root))
                recover_activation(root, path)
            continue
        if not journal.incomplete and not (
            journal.operation == "gc" and journal.stage == "complete"
        ):
            continue
        with ExitStack() as locks:
            if journal.collection_store is not None:
                store = Path(journal.collection_store)
                if locked_store is None:
                    locks.enter_context(writer_lock(store))
                elif store != locked_store:
                    raise EnvironmentError("pending collection uses another store")
            if journal.setup_registration is not None:
                registry = Path(cast("str", journal.setup_registration["registry"])).parent
                store = Path(cast("str", journal.setup_registration["store"]))
                if locked_store is None:
                    locks.enter_context(writer_lock(registry))
                    locks.enter_context(writer_lock(store))
                elif store != locked_store or registry != registry_path().parent:
                    raise EnvironmentError("pending setup uses another store; retry recovery")
            if locked_store is None:
                locks.enter_context(writer_lock(root))
            if journal.operation == "gc":
                if journal.incomplete:
                    recover_collection(root, path)
                else:
                    cleanup_collection(root, path)
            else:
                recover_activation(root, path)


def _install(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root).resolve()
    offline = getattr(args, "offline", False)
    if offline and (args.from_scratch or args.catalog_lock is None or not args.pack_lock):
        raise EnvironmentError("offline setup requires published source and dependency locks")
    developing = args.operation == "develop"
    source_engine = getattr(args, "engine_checkout", None)
    if getattr(args, "source_approval", None) and source_engine is None:
        raise EnvironmentError("--source-approval requires --engine-source")
    frontend_version = getattr(args, "frontend_version", None)
    if getattr(args, "frontend_approval", None) and not frontend_version:
        raise EnvironmentError("--frontend-approval requires --frontend-version")
    if frontend_version and (offline or getattr(args, "from_scratch", False)):
        raise EnvironmentError("--frontend-version requires online managed release selection")
    if source_engine is not None and (
        getattr(args, "from_scratch", False) or getattr(args, "offline", False)
    ):
        raise EnvironmentError("explicit Git source mode cannot use --from-scratch or --offline")
    adopting = getattr(args, "adopt_from", None)
    if adopting is not None and (root.exists() or args.root.is_symlink()):
        raise EnvironmentError("adoption requires a new, nonexistent --root")
    if adopting is not None and (
        args.from_scratch or args.catalog_lock is not None or args.artifacts is not None
    ):
        raise EnvironmentError(
            "adoption uses recorded standalone sources and a published engine/base"
        )
    if adopting is not None and (not args.engine_release or not args.base_id or not args.variant):
        raise EnvironmentError(
            "adoption requires explicit --engine-release, --base-id and --variant"
        )
    if (args.engine_release is None) != (args.base_id is None):
        raise EnvironmentError(
            "exact release selection requires both --engine-release and --base-id"
        )
    if args.engine_release is not None and getattr(args, "from_scratch", False):
        raise EnvironmentError("exact published release selection cannot use --from-scratch")
    if args.yes and root.is_dir():
        _recover_pending(root)
    settings = _settings(root)
    current = read_current(root)
    selection_approval = getattr(args, "selection_approval", None)
    if selection_approval is not None and update_selection_identity(root) != selection_approval:
        raise EnvironmentError("update selection changed; review a new plan")
    if args.operation == "setup" and current is not None:
        raise EnvironmentError("environment already has an active snapshot")
    if args.operation == "setup" and settings is None and not args.plan:
        library = shared_library()
        if (engine := library_engine(library)) is not None:
            # Never stop it here: it may be running a job.
            result["errorCode"] = "library-held"
            raise EnvironmentError(
                f"Setup starts the new installation's engine to check it, and only one "
                f"engine uses the shared library {library} at a time. It is in use by "
                f"{engine}. Stop that engine (dinkster stop) and run setup again. "
                "Nothing was downloaded or changed."
            )
    if args.operation == "update" and (settings is None or current is None):
        raise EnvironmentError("environment has no active snapshot; run setup first")
    if args.operation == "update" and current is not None:
        active = Generation.read(root / "builds" / str(current) / "build.json")
        if active.source == "local":
            raise EnvironmentError(
                "cannot channel-update a locally resolved snapshot; "
                "install a fresh published snapshot with setup in a new --root "
                "without --from-scratch"
            )
    if args.operation == "update" and (args.port is not None or args.gpu or args.engine != "main"):
        raise EnvironmentError("update preserves engine assignments; stop/start to change them")
    has_requirements = bool(settings and (settings.get("workflows") or settings.get("additions")))
    snapshot = read_bytes(root / "environment.json") if settings else None
    channel = args.channel or (cast("str", settings["channel"]) if settings else "stable")
    variant = args.variant or (cast("str", settings["variant"]) if settings else None)
    if variant is None and sys.platform == "darwin" and machine().lower() == "arm64":
        variant = "mac-arm64"
    mirrors = tuple(args.mirror or (cast("list[str]", settings["mirrors"]) if settings else ()))
    package_index = args.package_index or (settings.get("packageIndex") if settings else None)
    port = (
        args.port
        if args.port is not None
        else (cast("int", settings["port"]) if settings else 3639)
    )
    if not variant:
        raise EnvironmentError("setup requires an explicit --variant")
    project_settings = None
    if settings and (
        channel != settings["channel"]
        or variant != settings["variant"]
        or package_index != settings.get("packageIndex")
    ):
        if args.operation != "update":
            raise EnvironmentError("change channel or variant with update")
        project_settings = {
            "previous": cast("bytes", snapshot).decode("utf-8"),
            "target": json.dumps(
                {
                    **settings,
                    "channel": channel,
                    "variant": variant,
                    "mirrors": list(mirrors),
                    "packageIndex": package_index,
                },
                indent=2,
                sort_keys=True,
                ensure_ascii=True,
            )
            + "\n",
        }
    if settings and args.operation == "setup" and port != settings["port"]:
        raise EnvironmentError("retry setup with the configured initial port")
    if (args.catalog_lock is None) != (args.artifacts is None):
        raise EnvironmentError("source staging requires both --catalog-lock and --artifacts")
    for path in (args.catalog_lock, args.artifacts, *args.pack_lock):
        if path is not None and not path.is_absolute():
            raise EnvironmentError("source and dependency input paths must be absolute")
    supplied_inputs: dict[Path, str] = {}
    if not getattr(args, "from_scratch", False):
        for path in (args.catalog_lock, *args.pack_lock):
            if path is not None:
                if path.is_symlink():
                    raise EnvironmentError("source and dependency inputs must not be linked")
                supplied_inputs[path] = content_digest(path)
    previous_root = root / "builds" / str(current) if current is not None else None
    in_process = tuple(args.in_process_pack or ())
    if args.in_process_pack is None and previous_root is not None:
        in_process = Generation.read(previous_root / "build.json").in_process_packs
    isolated_inference = set(
        Generation.read(previous_root / "build.json").isolated_inference_packs
        if previous_root is not None
        else ()
    )
    for choice in getattr(args, "inference_pack", ()):
        match = re.fullmatch(r"([a-z0-9][a-z0-9_-]*)=(auto|isolated)", choice)
        if match is None:
            raise EnvironmentError("--inference-pack requires PACK=auto or PACK=isolated")
        pack, placement = match.groups()
        if placement == "isolated":
            isolated_inference.add(pack)
        else:
            isolated_inference.discard(pack)
    validate_assignment(current or 1, args.engine, port, tuple(args.gpu))
    require_idle(root)
    pointer = root / "store"
    requested = args.data
    store_snapshot = read_bytes(pointer) if pointer.exists() else None
    if store_snapshot is not None:
        configured = Path(store_snapshot.decode("utf-8").strip())
        if not configured.is_absolute() or (requested is not None and requested != configured):
            raise EnvironmentError("environment store differs from requested --data")
        requested = configured
    store = select_store(root, requested)
    adoption = standalone_inputs(adopting, root, store) if adopting is not None else None
    if adoption is not None:
        if adoption["venvGroups"]:
            raise EnvironmentError("adoption does not support standalone shared-venv groups")
        recorded_placement = tuple(cast("list[str]", adoption["inProcessPacks"]))
        if args.in_process_pack is not None and set(in_process) != set(recorded_placement):
            raise EnvironmentError("adoption must preserve recorded in-process placement")
        in_process = recorded_placement
        pack_names = {row["pack"] for row in cast("list[dict[str, object]]", adoption["packs"])}
        supplied_names: set[str] = set()
        for path in args.pack_lock:
            document = read_document(path)
            name = document.get("pack")
            if (
                path.is_symlink()
                or document.get("format") != "dinkster.pack-lock/1"
                or document.get("variant") != variant
                or not isinstance(name, str)
            ):
                raise EnvironmentError("adoption requires intact target-variant dependency locks")
            supplied_names.add(name)
        if supplied_names != pack_names or len(args.pack_lock) != len(pack_names):
            raise EnvironmentError(
                "adoption requires one explicit --pack-lock for each recorded pack"
            )
    inference = None
    if getattr(args, "inference", None):
        from .environment_inference import resolve_inference

        if offline:
            raise EnvironmentError("explicit inference selection requires online release metadata")
        inference = resolve_inference(args.inference, cast("str | None", package_index))
        approval = (
            "sha256:" + hashlib.sha256(json.dumps(inference, sort_keys=True).encode()).hexdigest()
        )
        if getattr(args, "inference_approval", None) not in (None, approval):
            raise EnvironmentError("inference selection changed after planning; request a new plan")
        result.update(inference=inference, inferenceApproval=approval)
    elif getattr(args, "inference_approval", None):
        raise EnvironmentError("--inference-approval requires --inference")
    retained_libraries: dict[str, Any] = {}
    if previous_root is not None and not developing and not getattr(args, "from_scratch", False):
        from .environment_sources import retained_source_libraries

        retained_libraries = retained_source_libraries(
            previous_root,
            store,
            replace_inference=inference is not None,
            replace_frontend=frontend_version is not None,
        )
    local = None
    development = None
    catalog = None
    custom = None
    selection = None
    template = None
    dependency_variant = variant
    if developing or (args.operation == "setup" and args.from_scratch):
        if args.pack_lock or args.catalog_lock is not None or args.artifacts is not None:
            raise EnvironmentError(
                "--from-scratch prepares its own pack inputs; "
                "--pack-lock, --catalog-lock and --artifacts cannot be combined with it"
            )
        from .environment_local import DEFAULT_VARIANTS, local_selection

        local = local_selection(
            args.source.resolve(), variant, args.variants or DEFAULT_VARIANTS, args.python
        )
        if inference is not None:
            local["inference"] = inference
            local["packageIndex"] = package_index
        if developing:
            from .environment_development import (
                development_selection,
                frontend_development_url,
                source_files,
                source_identity,
            )

            development = development_selection(
                args.source,
                tuple(args.pack_source),
                tuple(args.library_source),
                git_origins=getattr(args, "git_origins", None),
                live_engine=args.live_engine,
                live_packs=tuple(args.live_pack),
                live_libraries=tuple(args.live_library),
                contributor=args.contributor,
                frontend=args.frontend_source,
            )
            if args.frontend_root is not None:
                frontend = args.frontend_root.resolve()
                if not (frontend / "index.html").is_file():
                    raise EnvironmentError("development frontend bundle requires index.html")
                development["frontendRoot"] = str(frontend)
                development["frontendDigest"] = source_identity(source_files(frontend))
            if args.frontend_dev is not None:
                development["frontendDev"] = frontend_development_url(
                    args.frontend_dev, allow_remote=args.allow_frontend_dev_remote
                )
                development["allowFrontendDevRemote"] = args.allow_frontend_dev_remote
            elif args.allow_frontend_dev_remote:
                raise EnvironmentError("--allow-frontend-dev-remote requires --frontend-dev")
            for row in development["sources"]:
                source = Path(row["path"])
                if store.is_relative_to(source) or root.is_relative_to(source):
                    raise EnvironmentError(
                        "development environment and store must be outside selected source folders"
                    )
            local["development"] = development
            result["development"] = development
            approval_inputs = {
                **local,
                "development": {
                    **development,
                    "sources": [
                        {**row, "path": row["git"]} if "git" in row else row
                        for row in development["sources"]
                    ],
                },
            }
            approval = (
                "sha256:"
                + hashlib.sha256(json.dumps(approval_inputs, sort_keys=True).encode()).hexdigest()
            )
            result["sourceApproval"] = approval
            if args.approve is not None and args.approve != approval:
                raise EnvironmentError(
                    "development inputs changed from the approved plan; request a new plan"
                )
        size = 0
        plan = [
            f"resolve {args.source.resolve() / 'uv.lock'} locally for {variant}",
            f"interpreter {local['python']}; torch index {local['index']}",
            "from-scratch is opt-in: download size is unknown until dependency resolution",
            "build a local snapshot, check health, then activate; "
            "no published engine/base bundle is used",
        ]
        if development is not None:
            for row in development["sources"]:
                if row["kind"] == "frontend":
                    artifact = row["frontendArtifact"]
                    plan.append(
                        f"use verified frontend CI artifact {artifact['id']} ({artifact['digest']})"
                        if artifact is not None
                        else "build selected Git frontend locally; requires Node and pnpm"
                    )
            if "frontendDev" in development:
                plan.append(f"proxy frontend dev server {development['frontendDev']}")
                if development.get("allowFrontendDevRemote"):
                    plan.append("explicitly allow a non-loopback frontend dev server")
            plan.extend(
                [
                    development_description(development),
                    *[
                        f"{'live' if row.get('live') else 'capture'} {row['kind']} "
                        f"{row['path']} ({row['contentDigest']})"
                        for row in development["sources"]
                    ],
                    "author folders stay untouched; only captured snapshots restore exactly",
                ]
            )
        else:
            plan.append("resolve registry default packs against the local engine and base")
    else:
        if source_engine is not None:
            from .environment_sources import installed_release_catalog

            if previous_root is None:
                raise EnvironmentError("Git engine selection requires an installed release base")
            if settings is None or variant != settings["variant"] or args.variants is not None:
                raise EnvironmentError(
                    "Git source selection preserves the installed release variant"
                )
            catalog = installed_release_catalog(previous_root, channel)
            result["sources"] = {"engine": args.engine_origin}
        else:
            catalog = discover(mirrors, channel, store=store, offline=offline)
        if frontend_version:
            from .environment_frontend import resolve_frontend, select_frontend

            selected_frontend = resolve_frontend(frontend_version)
            approval = (
                "sha256:"
                + hashlib.sha256(json.dumps(selected_frontend, sort_keys=True).encode()).hexdigest()
            )
            if getattr(args, "frontend_approval", None) not in (None, approval):
                raise EnvironmentError(
                    "frontend selection changed after planning; request a new plan"
                )
            document = {**catalog.document, "frontend": selected_frontend}
            select_frontend(catalog.engine, document)
            catalog = replace(catalog, document=document)
            result["frontend"] = document["frontend"]
            result["frontendApproval"] = approval
        if args.engine_release is not None and (
            catalog.channel.engine_release != args.engine_release
            or catalog.channel.base_for(variant) != args.base_id
        ):
            raise EnvironmentError(
                "selected channel does not match the approved engine release/base"
            )
        retained = previous_root / "base-manifest.json" if previous_root is not None else None
        if (
            retained is not None
            and retained.is_file()
            and settings is not None
            and variant == settings["variant"]
            and args.variants is None
        ):
            manifest = read_document(retained)
            if manifest.get("source") == "user-defined":
                active = Generation.read(retained.parent / "build.json")
                if (
                    manifest.get("id") != active.base
                    or manifest.get("variant") != active.variant
                    or dict(active.files).get("base-manifest.json") != content_digest(retained)
                ):
                    raise EnvironmentError("retained custom base differs from active snapshot")
                custom = manifest
        if custom is None:
            definitions = variant_file(root, store, args.variants)
            if definitions is not None:
                template = native_template(catalog.bases)
                selection = custom_selection(definitions, variant, template)
        if args.engine_release is not None and (custom is not None or selection is not None):
            raise EnvironmentError(
                "exact release selection requires a published base, not a custom definition"
            )
        if custom is not None or selection is not None:
            template = template or native_template(catalog.bases)
            dependency_variant = cast("str", template["variant"])
            base = custom or template
            base_id = cast("str", custom["id"]) if custom is not None else "pending local build"
        else:
            base_id = catalog.channel.base_for(variant)
            base = catalog.bases[variant]
        parts = cast("list[dict[str, object]]", cast("dict[str, object]", base["archive"])["parts"])
        artifacts = cast("list[dict[str, object]]", catalog.engine["artifacts"])
        size = sum(cast("int", row["size"]) for row in (*parts, *artifacts))
        plan = [
            f"{args.operation} engine {catalog.engine['version']} with {variant} base {base_id}",
            f"artifact payload size {size} bytes; reuse verified local artifacts in {store}",
            "build an offline snapshot, check health, then activate; retain the previous tree",
        ]
        if custom is None and selection is None:
            inputs = runtime_inputs(catalog, variant, store, inference=inference)
            missing_bytes = sum(cast("int", row["size"]) for row in inputs if not row["cached"])
            result["runtimeInputs"] = inputs
            result["runtimeDownloadBytes"] = missing_bytes
            if args.operation == "setup" and (args.estimate_packs or args.pack_estimate_identity):
                from .environment_pack_metadata import default_pack_bound

                bound = None
                try:
                    if args.offline:
                        raise ValueError("Default pack estimates require online metadata")
                    bound = default_pack_bound(catalog, variant, store, inference=inference)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    result["packEstimateError"] = str(exc)
                expected = args.pack_estimate_identity
                if expected and (bound is None or bound["identity"] != expected):
                    result["errorCode"] = "plan-changed"
                    raise EnvironmentError("Default pack metadata changed; review a new setup plan")
                if bound is not None:
                    result["packEstimateIdentity"] = bound["identity"]
                    result["downloadEstimate"] = {
                        "kind": "upper-bound",
                        "bytes": missing_bytes + cast("int", bound["bytes"]),
                        "reason": "Runtime and default-pack download upper bound. Includes all "
                        "locked wheel alternatives before interpreter selection, including "
                        "packages the runtime may already supply. Not expanded installation size.",
                    }
            plan.append(f"runtime cache: {missing_bytes} bytes missing; pack payloads are separate")
            plan.extend(
                f"runtime input {row['path']}: sha256:{row['sha256']} "
                f"({row['size']} bytes; {'cached' if row['cached'] else 'not cached'})"
                for row in inputs
            )
        if retained_libraries:
            result["retainedLibraries"] = retained_libraries
            plan.append("retain selected unpublished Git library builds; do not follow their refs")
            plan.extend(
                f"library {name}: commit {origin['commit']}; "
                f"wheel sha256:{origin['wheel']['sha256']}"
                for name, origin in retained_libraries.items()
            )
        if catalog.cached_channel:
            plan.append("use the last acquired channel selection; release metadata is unavailable")
        if selection is not None:
            plan.append(
                f"build user-defined base with torch {selection['torch']} from "
                f"{selection['torch-index']}; extras from {selection['extras-index']}"
            )
            plan.append("custom base download size is unknown until dependency resolution")
        elif custom is not None:
            plan.append(f"retain user-defined base {base_id}; do not resolve its definition again")
    source_files_digest = None
    if source_engine is not None:
        from .environment_development import source_files, source_identity
        from .environment_sources import source_approval

        source_files_digest = source_identity(source_files(source_engine))
        source_selection = {
            "engine": args.engine_origin,
            "contentDigest": source_files_digest,
            "gitMirror": args.git_mirror,
            "packageIndex": package_index or "https://pypi.org/simple",
            "frontend": result.get("frontend"),
            "inference": deepcopy(inference),
            "inputs": {str(path): identity for path, identity in supplied_inputs.items()},
        }
        result["sourceApproval"] = source_approval(root, source_selection, args.source_approval)
        plan.extend(
            [
                "source: unpublished and non-reproducible; explicitly selected Git engine",
                f"repository {args.engine_origin['url']}; "
                f"ref {args.engine_origin['requestedRef']}; "
                f"commit {args.engine_origin['commit']}",
                "keep the installed release base and pinned frontend; reuse verified locked wheels",
            ]
        )
    if inference is not None:
        plan.append(inference["notice"])
    if frontend_version:
        frontend = cast("dict[str, object]", result["frontend"])
        plan.append(
            f"explicit published frontend {frontend['version']}; sha256:{frontend['sha256']}; "
            f"engine API {frontend['engineApi']}"
        )
    if project_settings is not None and settings is not None:
        plan.append(
            f"change environment selection from {settings['channel']}/{settings['variant']} "
            f"to {channel}/{variant} only after candidate health and workflow revalidation"
        )
    if args.operation == "setup":
        plan.insert(
            1,
            f"engine binding {args.engine}; listen on 127.0.0.1:{port}; "
            f"CUDA_VISIBLE_DEVICES={','.join(args.gpu)}",
        )
    if isolated_inference:
        plan.append("keep inference packs isolated: " + ", ".join(sorted(isolated_inference)))
    plan.extend(
        library_plan(
            root,
            str(local["version"])
            if local is not None
            else str(catalog.engine["version"])
            if catalog is not None
            else None,
            source=args.source.resolve() if local is not None else source_engine,
        )
    )
    result.update(
        current=current,
        plan=plan,
        status="planned",
        downloadBytes=size,
        store=str(store),
        isolatedInferencePacks=sorted(isolated_inference),
    )
    if adoption is not None:
        result["adoption"] = adoption
        result["dependencyLocks"] = {str(path): read_document(path) for path in args.pack_lock}
        result["dependencyComparison"] = dependency_comparison(adoption, tuple(args.pack_lock))
        plan.extend(
            [
                f"adopt standalone snapshot {adoption['generation']} from {adopting} into {root}",
                f"preserve source lock: {adoption['sourceLock']}",
                f"preserve in-process placement: {', '.join(in_process) or 'none'}",
                "old engine/base are not recorded; use the explicitly selected identities",
                "source dependency inspection reads local distribution metadata only; "
                "ambient, inherited and .pth-provided packages are not captured",
                "shared-store scopes are displayed independently; no source accelerator is guessed",
                "comparison is against pack locks, not the total target engine/base closure; "
                "a null targetLock means not declared in that pack lock, not necessarily removed",
                "source dependencies: "
                f"{json.dumps(adoption['installedDependencies'], sort_keys=True)}",
                "dependency comparison: "
                f"{json.dumps(result['dependencyComparison'], sort_keys=True)}",
                f"target dependency locks: {json.dumps(result['dependencyLocks'], sort_keys=True)}",
                "leave the old installation, shared store and all user data untouched",
            ]
        )
    workflow = None
    workflow_catalog = None
    workflow_catalog_digest = None
    workflow_artifacts = None
    workflow_target = None
    workflow_device = None
    workflow_applied = False
    if has_requirements:
        if catalog is None:
            raise EnvironmentError(
                "local setup requires a fresh environment without workflow settings"
            )
        if previous_root is None:
            raise EnvironmentError("workflow planning requires an existing snapshot interpreter")
        workflow = project_operation(
            root,
            generation=previous_root,
            variant=variant,
            requirements_only=True,
        )
        plan.append(
            f"workflow requirements: {json.dumps(workflow['requirements'], sort_keys=True)}"
        )
        plan.append("workflow source feasibility: pending target preparation after confirmation")
        if read_bytes(root / "environment.json") != snapshot:
            raise EnvironmentError("environment changed during planning; request a new plan")
    plan.extend(f"input {path}: {identity}" for path, identity in supplied_inputs.items())
    if not _confirmed(args, plan):
        return 0

    def preflight_workflow(engine: Path, catalog_lock: Path, artifacts: Path) -> None:
        nonlocal workflow, workflow_catalog, workflow_artifacts
        nonlocal workflow_catalog_digest, workflow_target, workflow_device
        assert workflow is not None and previous_root is not None
        digest = content_digest(catalog_lock)
        if custom is not None:
            from .environment_local import run_local_command
            from .environment_state import interpreter

            workflow_device = run_local_command(
                [
                    str(interpreter(engine)),
                    "-I",
                    "-B",
                    "-c",
                    "import json,sys\nfrom pathlib import Path\n"
                    "from dinkster.workflow_requirements import acquired_base_device\n"
                    "base=json.load(sys.stdin)\n"
                    "row=next(row for row in base['wheels'] if row['name']=='torch')\n"
                    "print(acquired_base_device(base,Path(sys.argv[1])/row['filename']))\n",
                    str(object_path(store / "bases", cast("str", custom["id"])) / "wheels"),
                ],
                cwd=engine,
                input=json.dumps(custom),
            )
        observed = project_operation(
            root,
            generation=previous_root,
            target_generation=engine,
            variant=variant,
            catalog_lock=catalog_lock,
            artifacts=artifacts,
            target_device=workflow_device,
        )
        if any(observed[key] != workflow[key] for key in ("requirements", "inputs")):
            raise EnvironmentError("workflow inputs changed after planning; request a new plan")
        actions = cast("dict[str, object]", observed["plan"])
        if actions["errors"]:
            raise EnvironmentError(
                f"workflow planning refused: {'; '.join(cast('list[str]', actions['errors']))}"
            )
        for kind in ("packs", "assets"):
            for action in cast("list[object]", actions[kind]):
                plan.append(f"workflow {kind}: {json.dumps(action, sort_keys=True)}")
        workflow = observed
        workflow_catalog, workflow_artifacts = catalog_lock, artifacts
        workflow_catalog_digest, workflow_target = digest, engine

    def revalidate() -> None:
        if args.operation in {"setup", "update", "develop"}:
            preparation_progress(f"checking-{args.operation}")
        if selection_approval is not None and update_selection_identity(root) != selection_approval:
            raise EnvironmentError("update selection changed; review a new plan")
        changed_inputs = [
            path
            for path, identity in supplied_inputs.items()
            if path.is_symlink() or content_digest(path) != identity
        ]
        if development is not None:
            from .environment_development import verify_development_sources

            verify_development_sources(development)
        if source_engine is not None:
            from .environment_development import source_files, source_identity

            if source_identity(source_files(source_engine)) != source_files_digest:
                raise EnvironmentError("Git source changed after planning; request a new plan")
            from .environment_sources import source_approval

            source_approval(root, source_selection, cast("str", result["sourceApproval"]))
        if adoption is not None and (
            changed_inputs or standalone_inputs(cast("Path", adopting), root, store) != adoption
        ):
            raise EnvironmentError("standalone inputs changed after planning; request a new plan")
        if changed_inputs:
            subject = (
                "target catalog" if args.catalog_lock in changed_inputs else "dependency inputs"
            )
            raise EnvironmentError(f"{subject} changed after planning; request a new plan")
        actual = (
            read_bytes(root / "environment.json") if (root / "environment.json").exists() else None
        )
        actual_store = read_bytes(pointer) if pointer.exists() else None
        if read_current(root) != current or actual != snapshot or actual_store != store_snapshot:
            raise EnvironmentError("environment changed after planning; request a new plan")
        if workflow is not None and previous_root is not None:
            if (
                workflow_catalog is not None
                and content_digest(workflow_catalog) != workflow_catalog_digest
            ):
                raise EnvironmentError("target catalog changed after planning; request a new plan")
            observed = project_operation(
                root,
                generation=root / "builds" / str(target) if workflow_applied else previous_root,
                variant=variant,
                catalog_lock=workflow_catalog,
                artifacts=workflow_artifacts,
                target_generation=workflow_target if not workflow_applied else None,
                requirements_only=workflow_target is None and not workflow_applied,
                target_device=workflow_device,
            )
            if any(observed[key] != workflow[key] for key in ("requirements", "inputs")):
                raise EnvironmentError("workflow inputs changed after planning; request a new plan")
            observed_actions = cast("dict[str, object]", observed["plan"])
            if observed_actions["errors"] or (workflow_applied and any(observed_actions.values())):
                raise EnvironmentError(
                    "workflow requirements failed revalidation; request a new plan"
                )

    revalidate()
    registry = registry_path().parent
    registry.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=adoption is None)
    with writer_lock(registry):
        if select_store(root, requested) != store:
            raise EnvironmentError("store changed after planning; request a new plan")
        store.mkdir(parents=True, exist_ok=True)
        with writer_lock(store), writer_lock(root), ExitStack() as preparation:
            _recover_pending(root, locked_store=store)
            revalidate()
            published_constraints = None
            source_inputs = None
            catalog_lock, source_artifacts = args.catalog_lock, args.artifacts
            pack_locks = tuple(args.pack_lock)
            if adoption is not None:
                scratch = Path(preparation.enter_context(tempfile.TemporaryDirectory(dir=store)))
                catalog_lock, source_artifacts = scratch / "dinkster.lock", scratch / "artifacts"
                atomic_write(catalog_lock, cast("str", adoption["sourceLock"]))
                source_artifacts.mkdir()
                archives = Path(cast("str", adoption["artifacts"]))
                archive_digests = cast("dict[str, str]", adoption["archiveDigests"])
                for row in cast("list[dict[str, object]]", adoption["packs"]):
                    identity = cast("str", row["artifactDigest"])
                    archive = pack_archive_path(archives, identity)
                    expected = archive_digests[archive.relative_to(archives).as_posix()]
                    copied = source_artifacts / f"{identity[7:]}.zip"
                    shutil.copyfile(archive, copied)
                    if content_digest(copied) != expected:
                        raise EnvironmentError("standalone archive changed during adoption")

            def custom_locks(
                engine: Path, selected: Path, archives: Path, output: Path
            ) -> tuple[Path, ...]:
                return prepare_custom_pack_locks(
                    engine,
                    store=store,
                    base=custom
                    or read_document(object_path(store / "bases", base_id) / "manifest.json"),
                    catalog_lock=selected,
                    artifacts=archives,
                    output=output,
                )

            if local is None:
                assert catalog is not None
                if selection is not None:
                    assert template is not None
                    custom = build_custom_base(
                        selection, template, catalog.base_sources[dependency_variant], store
                    )
                base = custom or catalog.bases[variant]
                base_id = cast("str", base["id"])
                published_constraints = acquire(
                    catalog,
                    dependency_variant,
                    store,
                    package_index=cast("str | None", package_index),
                    base=custom,
                    base_sources=(str(object_path(store / "downloads", base_id)),)
                    if custom is not None
                    else None,
                    offline=offline,
                    inference=inference,
                )
                if source_engine is not None:
                    from .environment_sources import prepare_source_engine

                    source_inputs = prepare_source_engine(
                        source_engine,
                        store=store,
                        base_id=base_id,
                        published_release=catalog.channel.engine_release,
                        published_constraints=published_constraints,
                        variant=variant,
                        sources={
                            "engine": {"kind": "engine", **args.engine_origin},
                            "channel": catalog.document,
                            "gitMirror": args.git_mirror,
                        },
                        package_index=cast("str", package_index or "https://pypi.org/simple"),
                        library_wheels=tuple(
                            object_path(store / "wheels", "sha256:" + origin["wheel"]["sha256"])
                            / origin["wheel"]["filename"]
                            for origin in retained_libraries.values()
                        ),
                    )
                    published_constraints = source_inputs["constraints"]
                if retained_libraries:
                    from .environment_sources import prepare_retained_libraries

                    source_inputs = prepare_retained_libraries(
                        retained_libraries,
                        constraints=published_constraints,
                        catalog=catalog,
                        base_id=base_id,
                        variant=variant,
                        store=store,
                        package_index=cast("str", package_index or "https://pypi.org/simple"),
                        engine=source_inputs,
                    )
                    published_constraints = source_inputs["constraints"]

                if catalog_lock is None:
                    catalog_lock, source_artifacts, pack_locks, unavailable = (
                        preparation.enter_context(
                            prepare_registry_inputs(
                                store=store,
                                base=base_id,
                                constraints=published_constraints,
                                variant=variant,
                                engine_version=source_inputs["engine_version"]
                                if source_inputs is not None
                                else cast("str", catalog.engine["version"]),
                                installed_lock=previous_root / "dinkster.lock"
                                if previous_root is not None
                                else None,
                                project=root,
                                pack_locks=pack_locks,
                                prepare_locks=custom_locks if custom is not None else None,
                                preflight=preflight_workflow if workflow is not None else None,
                            )
                        )
                    )
                    result["unavailablePacks"] = unavailable
                    for pack, reason in unavailable.items():
                        print(f"default pack {pack} unavailable: {reason}", file=sys.stderr)
                else:
                    assert source_artifacts is not None
                    scratch = (
                        Path(
                            preparation.enter_context(
                                tempfile.TemporaryDirectory(dir=store, prefix=".workflow-")
                            )
                        )
                        / "engine"
                    )
                    prepare_engine_interpreter(
                        scratch,
                        store=store,
                        base=base_id,
                        constraints=published_constraints,
                    )
                    if workflow is not None:
                        preflight_workflow(scratch, catalog_lock, source_artifacts)
                    if not pack_locks and adoption is None:
                        pack_locks = (
                            custom_locks(
                                scratch, catalog_lock, source_artifacts, scratch.parent / "locks"
                            )
                            if custom is not None
                            else acquire_pack_locks(catalog, variant, store)
                        )
                    stage_pack_sources(
                        scratch, catalog_lock=catalog_lock, artifacts=source_artifacts
                    )
            revalidate()
            target = next_generation(root)
            journal = (
                begin_setup(
                    root,
                    target,
                    port,
                    tuple(args.gpu),
                    name=args.engine,
                    registration=setup_registration(root, store),
                )
                if current is None
                else begin_activation(root, target, "update", project_settings=project_settings)
            )
            try:
                register_project(root, store, installation=getattr(args, "installation", None))
                if settings is None:
                    write_document(
                        root / "environment.json",
                        {
                            "format": "dinkster.project/1",
                            "channel": channel,
                            "variant": variant,
                            "mirrors": list(mirrors),
                            "packageIndex": package_index,
                            "port": port,
                            # A development environment keeps its own library, so
                            # contributor runs never touch the shared one.
                            **({} if developing else {"libraryRoot": str(shared_library())}),
                        },
                    )
                    snapshot = read_bytes(root / "environment.json")
                atomic_write(pointer, str(store) + "\n")
                store_snapshot = read_bytes(pointer)
                replace(Journal.read(journal), stage="building").write(journal)
                prepare_packs = None
                if local is not None:
                    from .environment_local import prepare_local

                    print("\n".join(plan), file=sys.stderr, flush=True)
                    local_source = args.source.resolve()
                    local_packs: tuple[Path, ...] = ()
                    local_libraries: tuple[Path, ...] = ()
                    if development is not None:
                        from .environment_development import captured_development_sources

                        local_source, local_packs, local_libraries = preparation.enter_context(
                            captured_development_sources(development, store)
                        )
                    inputs = prepare_local(
                        local_source, local, store, library_wheels=local_libraries
                    )
                    base_id = inputs["base"]
                    constraints = inputs["constraints"]
                    engine_version = inputs["engine_version"]
                    engine_release = inputs["engine_release"]
                    worker_protocol = inputs["worker_protocol"]
                    pack_locks = tuple(args.pack_lock)
                    if development is not None:
                        from .environment_development import prepare_development_packs

                        prepare_packs = partial(
                            prepare_development_packs,
                            packs=local_packs,
                            libraries=local_libraries,
                            store=store,
                            release=engine_release,
                            selection=local,
                            in_process=in_process,
                        )
                    else:
                        catalog_lock, source_artifacts, pack_locks, unavailable = (
                            preparation.enter_context(
                                prepare_registry_inputs(
                                    store=store,
                                    base=base_id,
                                    constraints=constraints,
                                    variant=variant,
                                    engine_version=engine_version,
                                    project=root,
                                    installed_lock=previous_root / "dinkster.lock"
                                    if previous_root is not None
                                    else None,
                                    prepare_locks=custom_locks,
                                )
                            )
                        )
                        result["unavailablePacks"] = unavailable
                        for pack, reason in unavailable.items():
                            print(f"default pack {pack} unavailable: {reason}", file=sys.stderr)
                else:
                    assert catalog is not None
                    assert published_constraints is not None
                    base = custom or catalog.bases[variant]
                    base_id = cast("str", base["id"])
                    constraints = published_constraints
                    engine_version = cast("str", catalog.engine["version"])
                    engine_release = catalog.channel.engine_release
                    worker_protocol = cast("int", catalog.engine["workerProtocol"])
                    if source_inputs is not None:
                        engine_version = source_inputs["engine_version"]
                        engine_release = source_inputs["engine_release"]
                        worker_protocol = source_inputs["worker_protocol"]
                retained_sources = {}
                if local is None and previous_root is not None and catalog_lock is not None:
                    provenance = previous_root / "artifact-sources.json"
                    if provenance.is_file():
                        previous = Generation.read(previous_root / "build.json")
                        if content_digest(provenance) != dict(previous.files).get(provenance.name):
                            raise EnvironmentError(
                                "retained source identities differ from snapshot"
                            )
                        selected_packs = {
                            cast("str", row["pack"]): row
                            for row in cast(
                                "list[dict[str, object]]", read_document(catalog_lock)["packs"]
                            )
                        }
                        retained_sources = {
                            name: origin
                            for name, origin in cast(
                                "dict[str, dict[str, object]]",
                                read_document(provenance).get("packs", {}),
                            ).items()
                            if name in selected_packs
                            and origin["source"] == selected_packs[name]["source"]
                            and origin["artifactDigest"] == selected_packs[name]["artifactDigest"]
                        }
                measured = sum(
                    path.stat().st_size
                    for path in (object_path(store / "bases", base_id) / "python").rglob("*")
                    if path.is_file()
                )
                if args.operation in {"setup", "update", "develop"}:
                    preparation_progress("building-installation")
                build_generation(
                    root=root,
                    number=target,
                    store=store,
                    base=base_id,
                    engine_version=engine_version,
                    engine_release=engine_release,
                    constraints=constraints,
                    variant=variant,
                    worker_protocol=worker_protocol,
                    source_generation=(
                        previous_root
                        if development is None
                        and previous_root is not None
                        and ((previous_root / "packs").exists() or pack_locks or in_process)
                        else None
                    ),
                    pack_locks=pack_locks,
                    in_process_packs=in_process,
                    isolated_inference_packs=tuple(sorted(isolated_inference)),
                    own_environment_size=measured,
                    catalog_lock=catalog_lock,
                    artifacts=source_artifacts,
                    source_kind="local"
                    if local is not None
                    else "source"
                    if source_inputs is not None or retained_sources
                    else "published",
                    prepare_packs=prepare_packs,
                    acquire_pack_wheels=development is None and not offline,
                    artifact_sources={
                        "channel": catalog.document,
                        "engine": list(catalog.engine_sources),
                        "base": [str(object_path(store / "downloads", base_id))]
                        if custom is not None
                        else list(catalog.base_sources[dependency_variant]),
                        "dependencyVariant": dependency_variant,
                        "dependencyBase": catalog.bases[dependency_variant],
                        "packageIndex": package_index,
                        "mirrors": list(mirrors),
                        **({"inference": inference} if inference is not None else {}),
                        **({"packs": retained_sources} if retained_sources else {}),
                    }
                    if catalog is not None
                    else None,
                )
                if workflow is not None and previous_root is not None:
                    workflow_target = root / "builds" / str(target)
                    workflow_device = None
                    revalidate()
                    applied = project_operation(
                        root,
                        generation=previous_root,
                        variant=variant,
                        catalog_lock=workflow_catalog,
                        artifacts=workflow_artifacts,
                        approved=workflow,
                        target_generation=root / "builds" / str(target),
                    )
                    if any(cast("dict[str, object]", applied["plan"]).values()):
                        raise EnvironmentError("workflow execution left unsatisfied requirements")
                    workflow_applied = True
                if args.operation in {"setup", "update", "develop"}:
                    preparation_progress("starting-engine")
                activate(root, journal, revalidate=revalidate)
            except Exception as exc:
                replace(Journal.read(journal), error=str(exc)).write(journal)
                recover_activation(root, journal)
                raise
            engines = list(engine_status(root))
            result.update(current=target, status="applied", engines=engines)
            ready = next((row for row in engines if row["state"] == "ready"), None)
            if ready is not None:
                result["url"] = ready["url"]
    return 0


def _repair(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root).resolve()
    if args.yes:
        _recover_pending(root)
    current = read_current(root)
    if current is None:
        raise EnvironmentError("environment has no active snapshot")
    previous = root / "builds" / str(current)
    record = previous / "build.json"
    snapshot = read_bytes(record)
    generation = Generation.read(record)
    if generation.number != current:
        raise EnvironmentError("snapshot directory and recorded number disagree")
    pointer = root / "store"
    store_snapshot = read_bytes(pointer)
    store = Path(store_snapshot.decode("utf-8").strip())
    if not store.is_absolute():
        raise EnvironmentError("environment store must be absolute")
    select_store(root, store)
    settings = read_bytes(root / "environment.json")
    expected = dict(generation.files)
    base = object_path(store / "bases", generation.base) / "python"
    release = object_path(store / "engines", generation.engine_release)
    constraints = previous / "constraints.txt"
    if (
        not constraints.is_file()
        or constraints.is_symlink()
        or content_digest(constraints) != generation.constraints
    ):
        constraints = release / f"constraints-{generation.constraints[7:]}.txt"
        if not constraints.exists():
            constraints = release / f"constraints-{generation.variant}.txt"
    catalog = previous / "dinkster.lock" if "dinkster.lock" in expected else None

    def revalidate() -> None:
        if (
            read_current(root) != current
            or read_bytes(record) != snapshot
            or read_bytes(pointer) != store_snapshot
            or read_bytes(root / "environment.json") != settings
        ):
            raise EnvironmentError("environment changed after planning; request a new plan")
        if (
            not constraints.is_file()
            or constraints.is_symlink()
            or content_digest(constraints) != generation.constraints
        ):
            raise EnvironmentError("repair requires intact cached effective constraints")
        verify_base_inputs(base, expected, operation="repair")
        if catalog is not None and (
            catalog.is_symlink() or content_digest(catalog) != expected["dinkster.lock"]
        ):
            raise EnvironmentError("repair requires intact retained source inventory")

    revalidate()
    require_idle(root)
    plan = [
        f"repair snapshot {current} offline from retained base {generation.base}",
        "clear the disposable uv cache and rebuild from local hash-verified wheels",
        "check target health before activation; retain the drifted tree for diagnosis",
    ]
    plan.extend(library_plan(root, generation.engine_version, python=interpreter(previous)))
    result.update(current=current, plan=plan, status="planned", store=str(store))
    if not _confirmed(args, plan):
        return 0
    with writer_lock(store), writer_lock(root):
        _recover_pending(root, locked_store=store)
        revalidate()
        target = next_generation(root)
        journal = begin_activation(root, target, "repair")
        try:
            replace(Journal.read(journal), stage="building").write(journal)
            repaired = build_generation(
                root=root,
                number=target,
                store=store,
                base=generation.base,
                engine_version=generation.engine_version,
                engine_release=generation.engine_release,
                constraints=constraints,
                variant=generation.variant,
                worker_protocol=generation.worker_protocol,
                in_process_packs=generation.in_process_packs,
                isolated_inference_packs=generation.isolated_inference_packs,
                source_generation=previous if (previous / "packs").exists() else None,
                own_environment_size=sum(
                    path.stat().st_size for path in base.rglob("*") if path.is_file()
                ),
                catalog_lock=catalog,
                artifacts=release / "artifacts" if catalog is not None else None,
                refresh_cache=True,
                source_kind=generation.source,
                artifact_sources=read_document(previous / "artifact-sources.json")
                if "artifact-sources.json" in expected
                else None,
            )
            added_pack_metadata = {
                name
                for name, _ in repaired.files
                if len(Path(name).parts) == 3
                and Path(name).parts[0] == "packs"
                and Path(name).parts[2] in {"pack-lock.json", "installed-wheels.json"}
                and name not in expected
            }
            if set(dict(repaired.files)) - added_pack_metadata != set(expected):
                raise EnvironmentError("repaired file inventory differs from the retained snapshot")
            activate(root, journal, revalidate=revalidate)
        except Exception as exc:
            replace(Journal.read(journal), error=str(exc)).write(journal)
            recover_activation(root, journal)
            raise
        engines = list(engine_status(root))
        result.update(current=target, status="applied", engines=engines)
        ready = next((row for row in engines if row["state"] == "ready"), None)
        if ready is not None:
            result["url"] = ready["url"]
    return 0


def _import(args: argparse.Namespace, result: dict[str, object]) -> int:
    number = generation_number(args.generation)
    root = Path(args.root)
    plan = [
        f"preserve snapshot {number} as an explicit legacy software import",
        "recover completed history publication; require intact software and completed ancestry",
        "keep current software and activation chronology; retain unrecorded pack payloads",
    ]
    result.update(current=read_current(root), plan=plan, status="planned")
    if not _confirmed(args, plan):
        return 0
    _recover_pending(root)
    with writer_lock(root):
        entry = import_generation(root, number)
        result.update(current=read_current(root), entry=entry, status="applied")
    return 0


def _rollback(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    with writer_lock(root):
        for path in sorted(journal_paths(root)):
            journal = Journal.read(path)
            if journal.stage == "complete" and journal.history_entry is not None:
                recover_activation(root, path)
        current = read_current(root)
        if current is None:
            raise EnvironmentError("environment has no active snapshot")
        entries = activation_entries(root)
        if len(entries) < 2:
            raise EnvironmentError("environment has no previous successful history entry")
        if entries[-1]["generation"] != current:
            raise EnvironmentError("current snapshot does not match installation history")
    return _restore(args, result, cast("int", entries[-2]["id"]), reason="rollback")


def _restore(
    args: argparse.Namespace,
    result: dict[str, object],
    entry_id: int,
    *,
    reason: str = "restore",
) -> int:
    destination = args.destination if args.operation == "fork" else None
    result.update(
        restore_entry(
            args.root,
            entry_id,
            apply=False,
            approval=args.approve,
            destination=destination,
            project=args.project,
            revision=args.revision,
            scope=args.scope,
        )
    )
    can_apply = result["status"] != "approval-required" or args.approve is not None
    if can_apply and (
        (args.approve is not None and not args.plan)
        or _confirmed(args, cast("list[str]", result["plan"]))
    ):
        if destination is None:
            _recover_pending(args.root)
        result.update(
            restore_entry(
                args.root,
                entry_id,
                apply=True,
                approval=args.approve,
                expected_plan=cast("dict[str, object]", result["restorePlan"]),
                reason=reason,
                destination=destination,
                project=args.project,
                revision=args.revision,
                scope=args.scope,
            )
        )
        engines = list(engine_status(destination or args.root))
        result["engines"] = engines
        ready = next((row for row in engines if row["state"] == "ready"), None)
        if ready is not None:
            result["url"] = ready["url"]
    return 0


def _cleanup(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    if args.keep_previous is not None and not 1 <= args.keep_previous <= 100:
        raise EnvironmentError("previous snapshot count must be an integer from 1 to 100")
    changing_policy = args.automatic is not None or args.keep_previous is not None
    if changing_policy and args.progress is not None:
        raise EnvironmentError("cleanup progress cannot change retention policy")
    if not changing_policy and args.yes:
        attempt = retry_generation_collection(root)
        result.update(cleanupAttempt=attempt, status=attempt["status"], current=read_current(root))
        result["cleanup"] = collection_preview(root)
        preparation_progress("cleaned-old-versions", 1, 1)
        return 0
    preview = collection_preview(root)
    plan = [
        f"snapshot {row['generation']}: {row['status']}: "
        + "; ".join(cast("list[str]", row["reasons"]))
        for row in cast("list[dict[str, object]]", preview["generations"])
    ] + cast("list[str]", preview["warnings"])
    result.update(cleanup=preview, current=preview["current"], status="planned", plan=plan)
    if not changing_policy:
        return 0
    requested = dict(cast("dict[str, object]", preview["policy"]))
    if args.automatic is not None:
        requested["automatic"] = args.automatic == "on"
        plan.append(f"set automatic snapshot cleanup {args.automatic}; do not collect now")
        result["requestedAutomaticCleanup"] = requested["automatic"]
    if args.keep_previous is not None:
        requested["previousSuccessfulActivations"] = args.keep_previous
        plan.append(f"keep {args.keep_previous} previous successful snapshots; do not collect now")
        result["requestedPreviousSuccessfulActivations"] = args.keep_previous
    if not _confirmed(args, plan):
        return 0
    with writer_lock(root):
        policy = collection_policy(root)
        if policy != preview["policy"]:
            raise EnvironmentError("cleanup policy changed after planning; request a new plan")
        write_document(
            root / "cleanup.json",
            {
                "format": "dinkster.cleanup/1",
                "automatic": requested["automatic"],
                "previousSuccessfulActivations": requested["previousSuccessfulActivations"],
            },
        )
        result["cleanup"] = collection_preview(root)
    result["status"] = "applied"
    return 0


def _gc(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    if args.yes:
        _recover_pending(root)
    approved = collection_plan(root)
    current, retained, collected = approved
    pointer = root / "store"
    store = Path(read_text(pointer, encoding="utf-8").strip()) if pointer.exists() else None
    if store is not None and (
        not store.is_absolute() or store.is_symlink() or pointer.is_symlink()
    ):
        raise EnvironmentError("collection requires an absolute unlinked store")
    projects = store_projects(store) if store is not None else []
    store_paths = store_collection_plan(root, store, collected) if store is not None else ()
    plan = [
        f"retain snapshots {', '.join(map(str, retained))}",
        f"collect obsolete snapshots {', '.join(map(str, collected)) or 'none'}",
        "quarantine before committing deletion; preserve referenced cache and libraries",
        *[f"collect unreferenced cache {name}" for name in store_paths],
    ]
    result.update(current=current, plan=plan, status="planned")
    if not _confirmed(args, plan):
        return 0
    _recover_pending(root)
    with ExitStack() as locks:
        if store is not None:
            registry_path().parent.mkdir(parents=True, exist_ok=True)
            locks.enter_context(writer_lock(registry_path().parent))
            locks.enter_context(writer_lock(store))
            if store_projects(store) != projects or read_text(
                pointer, encoding="utf-8"
            ).strip() != str(store):
                raise EnvironmentError(
                    "store references changed after planning; request a new plan"
                )
        for project in sorted(set(projects) | {str(root)}):
            locks.enter_context(writer_lock(Path(project)))
        collect_generations(root, approved, store=store, store_paths=store_paths)
    result.update(
        status="applied",
        collectedGenerations=list(collected),
        collectedStorePaths=list(store_paths),
    )
    return 0


def _configure_listener(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    settings = _settings(root)
    if settings is None:
        raise EnvironmentError("environment has no configuration; run setup first")
    selected = PublicListener.read(
        {
            "addresses": args.address or ["127.0.0.1"],
            "allowedHosts": args.allow_host,
            "allowedOrigins": args.allow_origin,
            "certificate": str(args.tls_certificate.expanduser().resolve())
            if args.tls_certificate
            else None,
            "key": str(args.tls_key.expanduser().resolve()) if args.tls_key else None,
        }
    )
    selected.server_context()
    plan = [f"save public listener {selected.document()}; all engines must be stopped"]
    result.update(plan=plan, publicListener=selected.document(), status="planned")
    if not _confirmed(args, plan):
        return 0
    with writer_lock(root):
        if _settings(root) != settings:
            raise EnvironmentError("environment changed after planning; request a new plan")
        if any(row["state"] != "stopped" for row in engine_status(root)):
            raise EnvironmentError(
                "stop all environment engines before changing the public listener"
            )
        write_document(
            root / "environment.json", settings | {"publicListener": selected.document()}
        )
    result["status"] = "applied"
    return 0


def _configure_network(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    settings = _settings(root)
    if settings is None:
        raise EnvironmentError("environment has no configuration; run setup first")
    selected = args.mode == "offline"
    plan = [f"save runtime network policy {args.mode}; all engines must be stopped"]
    result.update(plan=plan, runtimeOffline=selected, status="planned")
    if not _confirmed(args, plan):
        return 0
    with writer_lock(root):
        if _settings(root) != settings:
            raise EnvironmentError("environment changed after planning; request a new plan")
        if any(row["state"] != "stopped" for row in engine_status(root)):
            raise EnvironmentError(
                "stop all environment engines before changing runtime network policy"
            )
        write_document(root / "environment.json", settings | {"runtimeOffline": selected})
    result["status"] = "applied"
    return 0


def _configure_compression(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    settings = _settings(root)
    if settings is None:
        raise EnvironmentError("environment has no configuration; run setup first")
    selected = args.mode == "on"
    plan = [f"save HTTP response compression {args.mode}; all engines must be stopped"]
    result.update(plan=plan, responseCompression=selected, status="planned")
    if not _confirmed(args, plan):
        return 0
    with writer_lock(root):
        if _settings(root) != settings:
            raise EnvironmentError("environment changed after planning; request a new plan")
        if any(row["state"] != "stopped" for row in engine_status(root)):
            raise EnvironmentError(
                "stop all environment engines before changing response compression"
            )
        write_document(root / "environment.json", settings | {"responseCompression": selected})
    result["status"] = "applied"
    return 0


def _configure_uploads(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    settings = _settings(root)
    if settings is None:
        raise EnvironmentError("environment has no configuration; run setup first")
    overrides = (
        settings.get("uploadLimits")
        if args.no_upload_size_limit
        else {
            kind: limit
            for kind, limit in (
                ("generic", args.generic),
                ("media/image", args.image),
                ("media/audio", args.audio),
                ("media/video", args.video),
                ("media/model3d", args.model3d),
            )
            if limit is not None
        }
    )
    selected = read_upload_limits(overrides, no_upload_size_limit=args.no_upload_size_limit)
    if args.no_upload_size_limit and any(
        limit is not None
        for limit in (args.generic, args.image, args.audio, args.video, args.model3d)
    ):
        raise EnvironmentError(
            "uploadLimits: --no-upload-size-limit cannot be combined with per-kind limits"
        )
    plan = [f"save upload byte limits {selected}; all engines must be stopped"]
    result.update(plan=plan, uploadLimits=selected, status="planned")
    if not _confirmed(args, plan):
        return 0
    with writer_lock(root):
        if _settings(root) != settings:
            raise EnvironmentError("environment changed after planning; request a new plan")
        if any(row["state"] != "stopped" for row in engine_status(root)):
            raise EnvironmentError("stop all environment engines before changing upload limits")
        write_document(
            root / "environment.json",
            settings | {"uploadLimits": overrides, "noUploadSizeLimit": args.no_upload_size_limit},
        )
    result["status"] = "applied"
    return 0


def _configure_packs(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    settings = _settings(root)
    if settings is None:
        raise EnvironmentError("environment has no configuration; run setup first")
    selected = read_pack_selection(
        {"allow": [] if args.none else args.only, "excludePartners": args.exclude_partners}
    )
    plan = [
        f"save optional launch pack selection {selected}; "
        "start with --selected-packs to use it; all engines must be stopped"
    ]
    result.update(plan=plan, packSelection=selected, status="planned")
    if not _confirmed(args, plan):
        return 0
    with writer_lock(root):
        if _settings(root) != settings:
            raise EnvironmentError("environment changed after planning; request a new plan")
        if any(row["state"] != "stopped" for row in engine_status(root)):
            raise EnvironmentError("stop all environment engines before changing pack selection")
        write_document(root / "environment.json", settings | {"packSelection": selected})
    result["status"] = "applied"
    return 0


def _configure_scratch(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    settings = _settings(root)
    if settings is None:
        raise EnvironmentError("environment has no configuration; run setup first")
    selected = {"directory": str(args.directory.expanduser().absolute())} if args.directory else {}
    directory = read_scratch_storage(selected)
    plan = [
        f"save scratch storage {selected}; all engines must be stopped; preserve existing scratch"
    ]
    result.update(plan=plan, scratchStorage=selected, status="planned")
    if not _confirmed(args, plan):
        return 0
    with writer_lock(root):
        if _settings(root) != settings:
            raise EnvironmentError("environment changed after planning; request a new plan")
        if any(row["state"] != "stopped" for row in engine_status(root)):
            raise EnvironmentError("stop all environment engines before changing scratch storage")
        if directory is not None:
            library = Path(library_root(root))
            result["scratchRoot"] = str(prepare_scratch_storage(directory, root, library))
        write_document(root / "environment.json", settings | {"scratchStorage": selected})
    result["status"] = "applied"
    return 0


def _configure_previews(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    settings = _settings(root)
    if settings is None:
        raise EnvironmentError("environment has no configuration; run setup first")
    from uuid import uuid4

    previous, retained, identity = read_preview_storage(settings.get("previewStorage", {}))
    identity = identity or uuid4().hex
    directory = args.directory.expanduser().absolute() if args.directory else None
    locations = tuple(dict.fromkeys((*retained, *((previous,) if previous else ()))))
    selected: dict[str, object] = {"identity": identity}
    if directory is not None:
        selected["directory"] = str(directory)
    old_locations = [str(path) for path in locations if path != directory]
    if old_locations:
        selected["previousDirectories"] = old_locations
    read_preview_storage(selected)
    plan = [
        f"save preview storage {selected}; all engines must be stopped; "
        "preserve originals and existing preview bytes"
    ]
    result.update(plan=plan, previewStorage=selected, status="planned")
    if not _confirmed(args, plan):
        return 0
    with writer_lock(root):
        if _settings(root) != settings:
            raise EnvironmentError("environment changed after planning; request a new plan")
        if any(row["state"] != "stopped" for row in engine_status(root)):
            raise EnvironmentError("stop all environment engines before changing preview storage")
        library = Path(library_root(root))
        for path in (*locations, *((directory,) if directory else ())):
            prepared = prepare_preview_storage(
                path, root, library, identity, create=path not in locations
            )
            if path == directory:
                result["previewRoot"] = str(prepared)
        write_document(root / "environment.json", settings | {"previewStorage": selected})
    result["status"] = "applied"
    return 0


def _configure_nodes(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    settings = _settings(root)
    if settings is None:
        raise EnvironmentError("environment has no configuration; run setup first")
    excluded = read_node_exclusions(args.exclude)
    plan = [f"save node type exclusions {excluded}; applied to every managed start until cleared"]
    result.update(plan=plan, excludedNodeTypes=excluded, status="planned")
    if not _confirmed(args, plan):
        return 0
    with writer_lock(root):
        if _settings(root) != settings:
            raise EnvironmentError("environment changed after planning; request a new plan")
        if any(row["state"] != "stopped" for row in engine_status(root)):
            raise EnvironmentError("stop all environment engines before changing node exclusions")
        write_document(root / "environment.json", settings | {"excludedNodeTypes": excluded})
    result["status"] = "applied"
    return 0


def _runtime(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root)
    if args.operation == "stop" and args.yes and read_current(root) is None:
        pending = [Journal.read(path) for path in journal_paths(root)]
        if any(journal.operation == "setup" and journal.incomplete for journal in pending):
            _recover_pending(root)
            if read_current(root) is None:
                result.update(
                    status="applied",
                    plan=["recover interrupted environment setup; preserve shared cached software"],
                    engines=list(engine_status(root)),
                )
                return 0
    if (
        args.operation == "stop"
        and (root / "project.json").is_file()
        and not (root / "environment.json").exists()
    ):
        current = read_current(root)
        if current is None:
            raise EnvironmentError("environment has no active snapshot; run setup first")
        plan = [f"stop engine {args.engine} in snapshot {current}"]
        result.update(current=current, plan=plan, engines=list(engine_status(root)))
        if not _confirmed(args, plan):
            result["status"] = "planned"
            return 0
        with writer_lock(root):
            stop_engine(root, args.engine, generation=current)
        from .environment_migration import migrate_environment

        migrate_environment(root)
        result.update(status="applied", engines=list(engine_status(root)))
        return 0
    settings = _settings(root)
    current = read_current(root)
    result["current"] = current
    if settings is None or current is None:
        raise EnvironmentError("environment has no active snapshot; run setup first")
    snapshot = read_bytes(root / "environment.json")
    generation = Generation.read(root / "builds" / str(current) / "build.json")
    if generation.number != current:
        raise EnvironmentError("snapshot directory and recorded number disagree")
    port = args.port if args.operation == "start" else None
    if port is None:
        port = cast("int", settings["port"])
        if args.operation == "start":
            binding = next(
                (row for row in engine_assignments(root, current) if row["name"] == args.engine),
                None,
            )
            if binding is not None:
                port = cast("int", binding["port"])
            elif args.engine != "main":
                raise EnvironmentError("an additional engine binding requires --port")
    gpus = tuple(args.gpu) if args.operation == "start" else ()
    validate_assignment(current, args.engine, port, gpus)
    plan = [f"{args.operation} engine {args.engine} in snapshot {current}"]
    if args.operation == "start":
        if args.selected_packs:
            if "packSelection" not in settings:
                raise EnvironmentError("no saved pack selection; configure it with packs first")
            result["packSelection"] = read_pack_selection(settings["packSelection"])
            plan.append(f"use saved pack selection {result['packSelection']}")
        listener = PublicListener.project(root)
        plan.append(
            f"listen on {listener.addresses} port {port}; CUDA_VISIBLE_DEVICES={','.join(gpus)}"
        )
    result.update(plan=plan, engines=list(engine_status(root)))
    if not _confirmed(args, plan):
        result["status"] = "planned"
        return 0
    with ExitStack() as locks:
        # Maintenance holds the project lock too; finish it before recovery or lifecycle writes.
        try:
            locks.enter_context(writer_lock(generation_maintenance_directory(root), wait=True))
        except (OSError, ValueError):
            # Unusable maintenance remains a cleanup warning; the project lock still guards writes.
            pass
        _recover_pending(root)
        locks.enter_context(writer_lock(root))
        if any(Journal.read(path).incomplete for path in journal_paths(root)):
            raise EnvironmentError("environment changed after recovery; retry the operation")
        if (
            read_current(root) != current
            or read_bytes(root / "environment.json") != snapshot
            or _settings(root) != settings
        ):
            raise EnvironmentError("environment changed after planning; request a new plan")
        if args.operation == "start":
            row = start_engine(
                root,
                current,
                args.engine,
                port,
                gpus,
                frontend_root=str(args.frontend_root.expanduser().resolve())
                if args.frontend_root is not None
                else None,
                frontend_dev=args.frontend_dev,
                sandbox_packs=args.sandbox_packs,
                selected_packs=args.selected_packs,
            )
            result["url"] = row["url"]
        else:
            stop_engine(root, args.engine)
        result.update(status="applied", engines=list(engine_status(root)))
    return 0


def _move(args: argparse.Namespace, result: dict[str, object]) -> int:
    root = Path(args.root).resolve()
    if args.yes:
        _recover_pending(root)
    selected = plan_move(root, args.destination, args.data)
    plan = [
        f"move {root} to {selected.target}; store {selected.target_store}",
        "stop idle engines temporarily; restore their named ports and GPU assignments",
        "rebuild retained snapshots offline on the destination volume"
        if selected.cross_volume
        else "keep package sharing and rewrite pack venv homes",
        "validate destination doctor and health before committing; retain source recovery journals",
    ]
    result.update(
        current=selected.current, plan=plan, status="planned", destination=str(selected.target)
    )
    if not _confirmed(args, plan):
        return 0
    _recover_pending(root)
    try:
        execute_move(selected)
        result["engines"] = list(engine_status(selected.target))
    except (OSError, ValueError) as error:
        if moved_to(root) != selected.target:
            raise
        result["warning"] = {"code": "move-cleanup-failed", "detail": str(error)}
    result["status"] = "applied"
    return 0


def _security(args: argparse.Namespace, result: dict[str, object]) -> int:
    from .limits import SECURITY_FEED_LIMIT_BYTES
    from .security.host import HostSettings, SecurityHost

    if not (args.root / "security.sqlite3").is_file():
        raise EnvironmentError("security operation requires an independently provisioned install")
    host = SecurityHost(args.root)
    if args.security_action in {"fix-one", "fix-all"}:
        if args.input is not None:
            if args.approval is None or args.pack is not None or args.output is not None:
                raise EnvironmentError("apply a repair with only --input and its exact --approval")
            result.update(apply_pack_install(args.root, args.input, args.approval))
        else:
            all_packs = args.security_action == "fix-all"
            if (args.pack is None) != all_packs or args.approval is not None:
                raise EnvironmentError("fix-one requires --pack; fix-all does not accept --pack")
            if args.output is None:
                result.update(status="planned")
                result.update(
                    inspect_pack_install(
                        args.root, (), security_pack=args.pack, security_all=all_packs
                    )
                )
            else:
                result.update(
                    plan_pack_install(
                        args.root, (), args.output, security_pack=args.pack, security_all=all_packs
                    )
                )
        result["workInventory"] = {
            "status": "unavailable",
            "reason": (
                "Workflow impacts are unavailable offline; inspect submitted work through "
                "runtime /api/security. A compatible install is not proof of workflow behavior."
            ),
        }
        return 0
    if args.security_action in {"list", "details"}:
        number = args.generation if args.generation is not None else read_current(args.root)
        if number is None:
            raise EnvironmentError("security inspection requires a selected snapshot")
        generation = args.root / "builds" / str(generation_number(number))
        software = content_digest(generation / "build.json")
        record = Generation.read(generation / "build.json")
        if (
            record.number != number
            or record.drift(generation)
            or any(
                path.is_symlink() or path.is_junction()
                for path in (generation / "build.json", generation, *generation.parents)
            )
        ):
            raise EnvironmentError("security inspection requires intact sealed software")
        command = [
            str(interpreter(generation)),
            "-I",
            "-B",
            "-m",
            "dinkster.manager",
            "--root",
            str(args.root),
            "security-status",
            "--generation",
            str(generation),
        ]
        if args.security_action == "details":
            command.extend(["--pack", args.pack])
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode:
            raise EnvironmentError(
                "security inspection refused: " + (completed.stderr.strip() or "engine failed")
            )
        raw: object = json.loads(completed.stdout)
        if not isinstance(raw, dict):
            raise EnvironmentError("security inspection requires an engine report object")
        report = cast("dict[str, object]", raw)
        if (
            report.get("software") != software
            or report.get("generation") != number
            or content_digest(generation / "build.json") != software
            or record.drift(generation)
            or (args.generation is None and read_current(args.root) != number)
        ):
            raise EnvironmentError("selected software changed during security inspection")
        report["recovery"] = activation_status(args.root)
        result.update(current=read_current(args.root), security=report)
        return 0
    if args.security_action == "policy":
        changed = (
            args.refuse_vulnerable is not None
            or args.maximum_feed_age_seconds is not None
            or args.no_maximum_feed_age
        )
        if changed:
            with writer_lock(args.root):
                host.load_settings()
                values = host.settings.model_dump()
                if args.refuse_vulnerable is not None:
                    values["refuse_vulnerable"] = args.refuse_vulnerable
                if args.maximum_feed_age_seconds is not None or args.no_maximum_feed_age:
                    values["maximum_feed_age_seconds"] = args.maximum_feed_age_seconds
                settings = HostSettings.model_validate(values)
                text = (
                    f"refresh_interval_seconds = {settings.refresh_interval_seconds}\n"
                    f"request_timeout_seconds = {settings.request_timeout_seconds}\n"
                    f"refuse_vulnerable = {json.dumps(settings.refuse_vulnerable)}\n"
                )
                if settings.maximum_feed_age_seconds is not None:
                    text += f"maximum_feed_age_seconds = {settings.maximum_feed_age_seconds}\n"
                text += "\n[feed_urls]\n" + "".join(
                    f"{json.dumps(issuer)} = {json.dumps(str(url))}\n"
                    for issuer, url in settings.feed_urls.items()
                )
                atomic_write(args.root / "security.toml", text)
                host.settings = settings
        result.update(
            policy={
                "refuseVulnerable": host.settings.refuse_vulnerable,
                "maximumFeedAgeSeconds": host.settings.maximum_feed_age_seconds,
            },
            status="applied" if changed else "clean",
            automaticResume=False,
        )
        return 0
    if args.security_action == "import":
        with open_read(args.file, "rb") as stream:
            data = stream.read(SECURITY_FEED_LIMIT_BYTES + 1)
        if len(data) > SECURITY_FEED_LIMIT_BYTES:
            raise EnvironmentError("security feed exceeds maximum document size")
        document = host.store.import_feed(args.registry, data)
        result.update(registry=args.registry, revision=document.revision)
    else:
        host.store.answer(
            args.registry,
            args.notice,
            args.revision,
            approved=args.security_action == "approve",
        )
        result.update(
            registry=args.registry,
            notice=str(args.notice),
            revision=args.revision,
            decision=host.store.decision(args.registry, args.notice, args.revision),
        )
    result.update(status="applied", automaticResume=False)
    return 0


def _source_operation(args: argparse.Namespace, result: dict[str, object]) -> int:
    from urllib.parse import urlencode

    from .environment_sources import acquired_source_engine
    from .git_sources import git_refs, parse_git_source

    if args.source_action == "refs":
        refs = git_refs(args.url, mirror=args.git_mirror)
        result.update(refs=refs, plan=[f"{name} {commit}" for name, commit in sorted(refs.items())])
        return 0
    current = read_current(args.root)
    if current is None:
        raise EnvironmentError("source operations require an installed release environment")
    if args.source_action == "release":
        entries = [
            entry
            for entry in activation_entries(args.root)
            if cast("dict[str, object]", entry["snapshot"])["source"] == "published"
        ]
        if not entries:
            raise EnvironmentError("environment has no recorded release snapshot")
        return _restore(args, result, cast("int", entries[-1]["id"]))
    if args.library is not None or args.frontend:
        from .environment_sources import select_source_library

        result.update(
            select_source_library(
                args.root,
                value=args.url if args.source_action == "add" else None,
                library=args.library or "",
                ref=args.ref,
                mirror=args.git_mirror,
                package_index=args.package_index,
                apply=args.yes,
                frontend=args.frontend,
                approval=args.source_approval,
            )
        )
        return 0
    if args.pack is not None:
        from .environment_sources import select_source_pack

        result.update(
            select_source_pack(
                args.root,
                value=args.url if args.source_action == "add" else None,
                pack=args.pack,
                ref=args.ref,
                mirror=args.git_mirror,
                package_index=args.package_index,
                apply=args.yes,
                approval=args.source_approval,
            )
        )
        return 0
    git_mirror = args.git_mirror
    if args.source_action == "add":
        value = args.url
    else:
        generation = args.root / "builds" / str(current)
        record = Generation.read(generation / "build.json")
        manifest = read_document(generation / "engine-manifest.json")
        if record.source != "source" or content_digest(generation / "engine-manifest.json") != dict(
            record.files
        ).get("engine-manifest.json"):
            raise EnvironmentError("source update requires an intact selected Git engine")
        source_selection = cast("dict[str, Any]", manifest["sources"])
        if "engine" not in source_selection:
            raise EnvironmentError(
                "source update requires a selected Git engine; select --library or --pack"
            )
        origin = source_selection["engine"]
        git_mirror = git_mirror or source_selection.get("gitMirror")
        value = (
            origin["url"]
            + "#"
            + urlencode(
                {
                    **(
                        {"ref": origin["requestedRef"]}
                        if origin["requestedRef"] is not None
                        else {}
                    ),
                    "subdirectory": origin["subdirectory"],
                }
            )
        )
    url, ref, subdirectory = parse_git_source(value)
    value = (
        url
        + "#"
        + urlencode(
            {
                **({"ref": args.ref or ref} if args.ref or ref else {}),
                "subdirectory": subdirectory,
            }
        )
    )
    selected = argument_parser().parse_args(
        [
            "--root",
            str(args.root),
            "update",
            "--engine-source",
            value,
            *(["--git-mirror", git_mirror] if git_mirror is not None else []),
            *(["--package-index", args.package_index] if args.package_index is not None else []),
            *(["--source-approval", args.source_approval] if args.source_approval else []),
            *(["--yes"] if args.yes else ["--plan"]),
            "--json",
        ]
    )
    with acquired_source_engine(selected) as acquired:
        return _install(acquired, result)


def argument_parser(operation: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="absolute prospective environment root"
    )
    commands = parser.add_subparsers(dest="operation", required=True)
    installation = commands.add_parser(
        "installation", help="associate retained environments with a stable current pointer"
    )
    installation.add_argument("--current", type=Path, required=True)
    installation.add_argument("--retain", type=Path, action="append", default=[])
    installation.add_argument(
        "--prune-missing-under",
        type=Path,
        help="forget missing environment paths beneath this parent, preserving saved identities",
    )
    installation.add_argument("--name", help="Home installation display name; empty clears it")
    security = commands.add_parser(
        "security", help="inspect notices, change answers/policy or import signed evidence"
    )
    security.add_argument("--json", action="store_true", help="emit exactly one result object")
    security_actions = security.add_subparsers(dest="security_action", required=True)
    security_list = security_actions.add_parser("list", help="inspect selected snapshot notices")
    security_details = security_actions.add_parser("details", help="inspect one installed pack")
    security_details.add_argument("--pack", required=True)
    for inspection in (security_list, security_details):
        inspection.add_argument(
            "--snapshot",
            "--generation",
            dest="generation",
            type=int,
            metavar="SNAPSHOT",
            help="inspect a retained snapshot",
        )
    for action in ("fix-one", "fix-all"):
        fix = security_actions.add_parser(
            action, help="preview or explicitly apply a reviewed repair"
        )
        fix.add_argument("--pack")
        retained = fix.add_mutually_exclusive_group()
        retained.add_argument("--output", type=Path, help="retain exact repair inputs for review")
        retained.add_argument("--input", type=Path, help="apply retained repair inputs")
        fix.add_argument("--approval", help="digest of the exact retained plan being approved")
        fix.add_argument(
            "--progress", type=Path, help="observe progress; sibling .cancel requests cancellation"
        )
    policy = security_actions.add_parser("policy", help="read or explicitly change local policy")
    policy.add_argument("--refuse-vulnerable", action=argparse.BooleanOptionalAction, default=None)
    age = policy.add_mutually_exclusive_group()
    age.add_argument("--maximum-feed-age-seconds", type=int)
    age.add_argument("--no-maximum-feed-age", action="store_true")
    for action in ("approve", "disapprove"):
        answer = security_actions.add_parser(action, help="change an exact vulnerability answer")
        answer.add_argument("--registry", required=True)
        answer.add_argument("--notice", type=UUID, required=True)
        answer.add_argument("--revision", type=int, required=True)
    feed_import = security_actions.add_parser("import", help="verify a signed file before import")
    feed_import.add_argument("--registry", required=True)
    feed_import.add_argument("--file", type=Path, required=True)
    source = commands.add_parser("source", help="inspect explicit public git sources")
    source_actions = source.add_subparsers(dest="source_action", required=True)
    source_refs = source_actions.add_parser("refs", help="list advertised git refs and tags")
    source_refs.add_argument("url", help="public HTTPS git repository URL")
    source_refs.add_argument("--git-mirror", help="explicit GitHub mirror base URL")
    source_refs.add_argument("--json", action="store_true", help="emit exactly one result object")
    for action in ("add", "update", "release"):
        command = source_actions.add_parser(
            action, help=f"{action} the environment's selected sources"
        )
        if action == "add":
            command.add_argument("url", help="explicit public HTTPS source repository URL")
        command.set_defaults(approve=None)
        if action == "release":
            command.set_defaults(project=None, revision=None, scope=None)
        if action != "release":
            target = command.add_mutually_exclusive_group()
            target.add_argument(
                "--pack", nargs="?", const="", help="select a Git pack; update requires its name"
            )
            target.add_argument(
                "--library",
                nargs="?",
                const="",
                help="select a Git inference/helper library; update requires its distribution name",
            )
            target.add_argument(
                "--frontend", action="store_true", help="select Git frontend assets"
            )
            command.add_argument("--ref", help="branch, tag, PR ref or exact commit")
            command.add_argument("--git-mirror", help="explicit GitHub mirror base URL")
            command.add_argument("--package-index", help="index for missing locked wheels")
            command.add_argument("--source-approval", help="require the managed source plan digest")
        confirmation = command.add_mutually_exclusive_group()
        confirmation.add_argument("--yes", action="store_true")
        confirmation.add_argument("--plan", action="store_true")
        command.add_argument("--json", action="store_true", help="emit exactly one result object")
    catalog = commands.add_parser("catalog", help="inspect a channel and intact variant manifests")
    catalog.add_argument("--mirror", action="append", default=[])
    catalog.add_argument("--channel", choices=("stable", "nightly"))
    catalog.add_argument(
        "--hardware", action="store_true", help="check cards and select a native build"
    )
    catalog.add_argument("--gpu", action="append", default=[])
    tools = commands.add_parser("tools", help="acquire the channel's verified native tools ZIP")
    tools.add_argument("--mirror", action="append", required=True)
    tools.add_argument("--channel", choices=("stable", "nightly"), default="nightly")
    status = commands.add_parser(
        "status", help="read configured environment and observed engine status"
    )
    space = commands.add_parser("space", help="observe managed software disk allocation")
    library_impact = commands.add_parser(
        "library-api-impact", help="list snapshots and projects affected by a helper API removal"
    )
    library_impact.add_argument("--api-min", type=int, required=True)
    library_impact.add_argument("--api-max", type=int, required=True)
    library_browse = commands.add_parser(
        "library-list", help="read one project, workflow or file page without starting an engine"
    )
    library_browse.add_argument("kind", choices=("projects", "workflows", "assets"))
    library_browse.add_argument("--project", default="default")
    library_browse.add_argument("--limit", type=int, default=50)
    library_browse.add_argument("--cursor")
    project_get = commands.add_parser("project-get", help="read one authoritative library project")
    project_get.add_argument("project")
    project_check = commands.add_parser(
        "project-check", help="check a project's candidate environment before stopping an engine"
    )
    project_check.add_argument("project")
    project_select = commands.add_parser(
        "project-select", help="select this environment for one revision-reviewed project"
    )
    project_select.add_argument("project")
    project_select.add_argument("--revision", type=int, required=True)
    selection = project_select.add_mutually_exclusive_group()
    selection.add_argument("--yes", action="store_true")
    selection.add_argument("--plan", action="store_true")
    history_command = commands.add_parser("history", help="list durable software history")
    history_actions = history_command.add_subparsers(dest="history_action")
    history_show = history_actions.add_parser("show", help="show a snapshot and its diff")
    history_show.add_argument("entry", type=int)
    history_command.add_argument("--json", action="store_true", help="emit one result object")
    history_show.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    packs_plan = commands.add_parser("packs-plan", help="retain exact additive software inputs")
    packs_plan.add_argument("packs", nargs="+", metavar="PACK@VERSION")
    packs_plan.add_argument("--output", type=Path, required=True)
    packs_plan.add_argument("--project", help="authoritative library project ID")
    packs_plan.add_argument("--revision", type=int, help="observed library project revision")
    packs_plan.add_argument(
        "--destination", type=Path, help="new separate environment for Only this project"
    )
    packs_plan.add_argument(
        "--progress", type=Path, help="atomically publish preparation observations"
    )
    packs_apply = commands.add_parser("packs-apply", help="apply a retained software review once")
    packs_apply.add_argument("--input", type=Path, required=True)
    packs_apply.add_argument("--approval", required=True)
    packs_apply.add_argument(
        "--scope",
        choices=("every-project", "only-project"),
        help="approve the reviewed project scope",
    )
    doctor = commands.add_parser("doctor", help="report active snapshot and pack drift")
    doctor_mode = doctor.add_mutually_exclusive_group()
    doctor_mode.add_argument(
        "--repair", action="store_true", help="rebuild offline from the local store"
    )
    doctor_mode.add_argument(
        "--sandbox", action="store_true", help="query the selected engine's pack sandbox readiness"
    )
    doctor_mode.add_argument("--progress", type=Path, help="atomically publish check observations")
    setup = commands.add_parser("setup", help="build and activate a first offline snapshot")
    setup.add_argument("--offline", action="store_true", help="use cached published inputs only")
    setup.add_argument(
        "--estimate-packs", action="store_true", help="read default pack payload metadata"
    )
    setup.add_argument(
        "--pack-estimate-identity", help="require the reviewed pack metadata identity"
    )

    setup.add_argument(
        "--from-scratch", action="store_true", help="resolve locally; development only"
    )
    setup.add_argument(
        "--source", type=Path, default=Path.cwd(), help="Dinkster checkout with uv.lock"
    )
    setup.add_argument("--python", type=Path, help="explicit host interpreter override")
    setup.add_argument(
        "--adopt-from", type=Path, help="standalone pack-only root to leave untouched"
    )
    develop = commands.add_parser(
        "develop", help="capture and build explicit local or public git sources"
    )
    for command in (setup, develop):
        command.add_argument("--name", help="Home installation display name; empty clears it")
    develop.add_argument("--source", required=True, help="engine folder or HTTPS git URL")
    develop.add_argument(
        "--installation", type=Path, help="stable current-environment pointer for this release"
    )
    develop.add_argument("--pack-source", action="append", default=[])
    develop.add_argument("--git-mirror", help="explicit GitHub mirror base URL")
    develop.add_argument(
        "--contributor", action="store_true", help="run the live engine with development tools"
    )
    develop.add_argument("--library-source", action="append", default=[])
    develop.add_argument(
        "--inference", help="exact inference version/full commit, or public git URL with ref"
    )
    develop.add_argument("--live-engine", action="store_true", help="run engine from its folder")
    develop.add_argument(
        "--live-pack",
        type=Path,
        action="append",
        default=[],
        help="watch this selected pack folder for edits",
    )
    develop.add_argument(
        "--live-library",
        type=Path,
        action="append",
        default=[],
        help="import this selected library folder; restart after edits",
    )
    frontend = develop.add_mutually_exclusive_group()
    frontend.add_argument(
        "--frontend-source", help="capture a public HTTPS Git frontend URL and ref"
    )
    frontend.add_argument("--frontend-root", type=Path, help="development editor bundle folder")
    frontend.add_argument("--frontend-dev", help="development HTTP(S) frontend dev server origin")
    develop.add_argument(
        "--allow-frontend-dev-remote",
        action="store_true",
        help="explicitly allow a non-loopback frontend dev server",
    )
    develop.add_argument("--approve", help="require the source digest from a previous plan")
    develop.add_argument(
        "--progress", type=Path, help="observe progress; sibling .cancel requests cancellation"
    )
    develop.add_argument("--python", type=Path, help="explicit host interpreter override")
    develop.set_defaults(from_scratch=True, engine_release=None, base_id=None)
    update = commands.add_parser("update", help="build and activate a channel's next snapshot")
    update.add_argument(
        "--selection-approval", help="require the reviewed current selection digest"
    )
    for command in (setup, update):
        command.add_argument(
            "--progress", type=Path, help="observe progress; sibling .cancel requests cancellation"
        )
        command.add_argument("--engine-source", help="explicit public Git engine URL and ref")
        command.add_argument("--source-approval", help="require the managed source plan digest")
        command.add_argument("--git-mirror", help="explicit GitHub mirror base URL")
        command.add_argument("--inference", help="exact inference version or full source commit")
        command.add_argument("--frontend-version", help="exact published dinkster-frontend version")
        command.add_argument("--frontend-approval", help="require the planned frontend identity")
        command.add_argument("--engine-release", help="require this exact published engine digest")
        command.add_argument("--base-id", help="require this exact published base digest")
    for command in (setup, update, develop):
        command.add_argument(
            "--inference-approval",
            help="require the inference selection digest from a previous plan",
        )
        command.add_argument("--mirror", action="append", default=[])
        command.add_argument(
            "--package-index", help="simple package index for exact locked third-party wheels"
        )
        command.add_argument("--channel", choices=("stable", "nightly"))
        command.add_argument("--variant")
        command.add_argument("--variants", type=Path, help="explicit custom variant definitions")
        command.add_argument("--data", type=Path)
        command.add_argument("--port", type=int)
        command.add_argument("--engine", default="main")
        command.add_argument("--gpu", action="append", default=[])
        command.add_argument("--pack-lock", type=Path, action="append", default=[])
        command.add_argument("--in-process-pack", action="append")
        command.add_argument(
            "--inference-pack",
            action="append",
            default=[],
            metavar="PACK=auto|isolated",
            help="persist a pack's automatic inference admission or keep it isolated",
        )
        command.add_argument("--catalog-lock", type=Path)
        command.add_argument("--artifacts", type=Path)
    listener = commands.add_parser(
        "listener", help="replace the saved public listener configuration"
    )
    listener.add_argument(
        "--address", action="append", help="specific IPv4/IPv6 bind address; repeatable"
    )
    listener.add_argument("--allow-host", action="append", default=[])
    listener.add_argument("--allow-origin", action="append", default=[])
    listener.add_argument("--tls-certificate", type=Path)
    listener.add_argument("--tls-key", type=Path)
    network = commands.add_parser(
        "network", help="save runtime browser and partner execution network policy"
    )
    network.add_argument("mode", choices=("offline", "online"))
    compression = commands.add_parser("compression", help="save HTTP response compression policy")
    compression.add_argument("mode", choices=("on", "off"))
    uploads = commands.add_parser("uploads", help="replace the saved upload byte limits")
    uploads.add_argument(
        "--no-upload-size-limit",
        "--off",
        dest="no_upload_size_limit",
        action="store_true",
        help="No upload size limit (off by default); retains saved lower limits",
    )
    for kind in ("generic", "image", "audio", "video", "model3d"):
        uploads.add_argument(f"--{kind}", type=int, metavar="BYTES")
    packs = commands.add_parser("packs", help="replace the optional saved launch pack selection")
    pack_allow = packs.add_mutually_exclusive_group()
    pack_allow.add_argument(
        "--only",
        action="append",
        metavar="PACK",
        help="allow only these installed pack ids; repeatable",
    )
    pack_allow.add_argument("--none", action="store_true", help="exclude all optional packs")
    packs.add_argument(
        "--exclude-partners",
        action="store_true",
        help="exclude remote-gateway catalog packs, independently of network grants",
    )
    scratch = commands.add_parser(
        "scratch", help="replace saved scratch storage; no directory restores defaults"
    )
    scratch.add_argument("--directory", type=Path)
    previews = commands.add_parser(
        "previews", help="select saved-preview storage; no directory restores default writes"
    )
    previews.add_argument("--directory", type=Path)
    nodes = commands.add_parser(
        "nodes", help="replace saved node type exclusions; no options clears them"
    )
    nodes.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="NODE_TYPE",
        help="exclude this node type from every managed launch; repeatable; "
        "unknown ids refuse at startup",
    )
    start = commands.add_parser("start", help="start the current snapshot's assigned engine")
    start.add_argument(
        "--selected-packs",
        action="store_true",
        help="use environment.json packSelection for this launch; "
        "ordinary starts use all retained packs",
    )
    start.add_argument("--port", type=int)
    start.add_argument("--gpu", action="append", default=[])
    start.add_argument(
        "--sandbox-packs", action="store_true", help="require OS sandboxing for local pack workers"
    )
    frontend = start.add_mutually_exclusive_group()
    frontend.add_argument("--frontend-root", type=Path, help="serve a built frontend bundle folder")
    frontend.add_argument(
        "--frontend-dev", help="proxy a frontend development server with live-reload websockets"
    )
    start.add_argument("--open-browser", action="store_true", help="open the healthy engine URL")
    execute = commands.add_parser("run", help="run a command in the active snapshot")
    execute.add_argument("command", nargs=argparse.REMAINDER)
    execute.set_defaults(json=False)
    stop = commands.add_parser("stop", help="stop one identity-checked supervisor and engine")
    rollback = commands.add_parser(
        "restore-previous", aliases=["rollback"], help="rebuild the previous successful snapshot"
    )
    restore = commands.add_parser("restore", help="rebuild a recorded software snapshot")
    restore.add_argument("entry", type=int)
    for command in (rollback, restore):
        command.add_argument(
            "--progress", type=Path, help="observe progress; sibling .cancel requests cancellation"
        )
    fork = commands.add_parser("fork", help="rebuild a snapshot in a new stopped environment")
    fork.add_argument("entry", type=int)
    fork.add_argument("destination", type=Path)
    legacy_import = commands.add_parser("import", help="preserve identified legacy software")
    legacy_import.add_argument("generation", type=int, metavar="snapshot")
    for command in (rollback, restore, fork):
        command.add_argument("--approve", help="approve one complete restore proposal digest")
        command.add_argument("--project", help="review restore for this saved project")
        command.add_argument("--revision", type=int, help="observed saved project revision")
        command.add_argument(
            "--scope", choices=("every-project", "only-project"), help="explicit restore scope"
        )
    gc = commands.add_parser("gc", help="collect obsolete snapshot trees after confirmation")
    cleanup = commands.add_parser("cleanup", help="preview snapshot retention or set its policy")
    cleanup.add_argument(
        "--automatic", choices=("on", "off"), help="persist automatic cleanup preference"
    )
    cleanup.add_argument(
        "--keep-previous",
        type=int,
        help="keep 1-100 previous snapshots besides current (default 1)",
    )
    cleanup.add_argument(
        "--progress",
        type=Path,
        help="observe progress; sibling .cancel cancels before deletion commits",
    )
    move = commands.add_parser(
        "move", help="relocate an environment and validate retained snapshots"
    )
    move.add_argument("destination", type=Path)
    move.add_argument("--data", type=Path)
    move.add_argument(
        "--progress", type=Path, help="observe progress; sibling .cancel requests cancellation"
    )
    for command in (start, stop):
        command.add_argument("--engine", default="main")
    for command in (
        tools,
        doctor,
        installation,
        setup,
        update,
        develop,
        start,
        stop,
        rollback,
        restore,
        fork,
        legacy_import,
        gc,
        cleanup,
        move,
        listener,
        network,
        compression,
        uploads,
        packs,
        nodes,
        scratch,
        previews,
    ):
        confirmation = command.add_mutually_exclusive_group()
        confirmation.add_argument("--yes", action="store_true", help="apply the printed plan")
        confirmation.add_argument("--plan", action="store_true", help="inspect without mutation")
    for command in (
        tools,
        catalog,
        installation,
        status,
        space,
        library_impact,
        library_browse,
        project_get,
        project_check,
        project_select,
        packs_plan,
        packs_apply,
        doctor,
        setup,
        update,
        develop,
        start,
        stop,
        rollback,
        restore,
        fork,
        legacy_import,
        gc,
        cleanup,
        move,
        listener,
        network,
        compression,
        uploads,
        packs,
        nodes,
        scratch,
        previews,
    ):
        command.add_argument("--json", action="store_true", help="emit exactly one result object")
    return parser if operation is None else commands.choices[operation]


def run(args: argparse.Namespace) -> int:
    """Execute a parsed generation operation using the shared result contract."""
    token = writer_operation.set(args.operation)
    try:
        return _run(args)
    finally:
        writer_operation.reset(token)


def _run(args: argparse.Namespace) -> int:
    result: dict[str, object] = {
        "format": "dinkster.environment-result/1",
        "operation": args.operation,
        "root": str(args.root),
        "current": None,
        "plan": [],
        "status": "clean",
    }
    try:
        if getattr(args, "name", None) is not None:
            from .environment_stores import display_name

            args.name = display_name(args.name)
        current = read_current(args.root)
        if (
            args.operation not in {"library-list", "project-get", "project-check", "project-select"}
            and current is not None
            and (args.root / "generations" / f"{current}.json").is_file()
        ):
            raise EnvironmentError(
                "standalone pack-only root has no recorded engine release/base; "
                "choose a new --root and run setup --adopt-from with explicit "
                "--engine-release, --base-id, --variant and target --pack-lock inputs; "
                "the old root and user data will stay untouched"
            )
        destination = moved_to(args.root)
        if destination is not None:
            if getattr(args, "yes", False) and args.operation != "project-select":
                recover_moves(args.root)
            if args.operation in {
                "library-list",
                "project-get",
                "project-check",
                "project-select",
                "library-api-impact",
            }:
                from dinkster_library import LibraryError

                try:
                    moved_library = moved_library_to(args.root)
                except LibraryError as error:
                    raise EnvironmentError(str(error)) from error
                if moved_library is not None:
                    raise EnvironmentError(
                        f"This library moved to {moved_library}. Use that path instead."
                    )
            raise EnvironmentError(f"environment moved to {destination}")
        if args.operation not in {
            "stop",
            "library-list",
            "project-get",
            "project-check",
            "project-select",
        }:
            from .environment_migration import migrate_environment

            migrate_environment(args.root)
        if args.operation == "run":
            from .environment_runtime import run_generation

            return run_generation(args.root, args.command)
        if (
            args.operation
            in {
                "packs-plan",
                "setup",
                "update",
                "develop",
                "move",
                "restore",
                "restore-previous",
                "rollback",
            }
            or (args.operation in {"doctor", "cleanup"} and args.progress is not None)
            or (args.operation == "security" and args.security_action in {"fix-one", "fix-all"})
        ):
            sequence = 0
            last_write = 0.0
            last_stage = ""

            def progress(stage: str, completed: int, total: int) -> None:
                nonlocal sequence, last_write, last_stage
                sequence += 1
                if args.progress is not None:
                    # Committed cleanup cannot restore disposable trees once deletion starts.
                    cancellable = args.operation != "cleanup" or stage not in {
                        "deleting-old-versions",
                        "cleaned-old-versions",
                    }
                    if (
                        cancellable
                        and args.progress.with_name(args.progress.name + ".cancel").exists()
                    ):
                        if args.operation in {"packs-plan", "security"}:
                            raise EnvironmentError("pack preparation cancelled")
                        raise PreparationCancelled(f"{args.operation} cancelled")
                    now = monotonic()
                    if stage == last_stage and now - last_write < 0.25 and completed != total:
                        return
                    write_document(
                        args.progress,
                        {
                            "sequence": sequence,
                            "stage": stage,
                            "completed": completed,
                            "total": total,
                        },
                    )
                    last_write, last_stage = now, stage

            with observe_preparation(progress):
                if args.operation in {"setup", "update"}:
                    from .environment_sources import acquired_source_engine

                    preparation_progress(f"planning-{args.operation}")
                    with acquired_source_engine(args) as selected:
                        code = _install(selected, result)
                elif args.operation in {"restore", "restore-previous", "rollback"}:
                    preparation_progress(f"planning-{args.operation}")
                    code = (
                        _restore(args, result, args.entry)
                        if args.operation == "restore"
                        else _rollback(args, result)
                    )
                elif args.operation == "security":
                    code = _security(args, result)
                elif args.operation == "doctor":
                    preparation_progress("planning-doctor")
                    code = _query(args, result)
                    preparation_progress("checked-software", 1, 1)
                elif args.operation == "cleanup":
                    preparation_progress("planning-cleanup")
                    code = _cleanup(args, result)
                elif args.operation == "move":
                    preparation_progress("planning-move")
                    code = _move(args, result)
                elif args.operation == "develop":
                    from .environment_development import acquired_development_sources

                    preparation_progress("planning-develop")
                    with acquired_development_sources(args) as selected:
                        code = _install(selected, result)
                else:
                    result.update(
                        plan_pack_install(
                            args.root,
                            tuple(args.packs),
                            args.output,
                            project=args.project,
                            revision=args.revision,
                            destination=args.destination,
                        )
                    )
                    code = 0
        elif args.operation == "installation":
            root = args.root.resolve()
            store = Path(read_text(root / "store", encoding="utf-8").strip())
            if not store.is_absolute():
                raise EnvironmentError("environment store must be absolute")
            result.update(
                plan=[f"associate retained environments with {args.current}"], status="planned"
            )
            if args.prune_missing_under is not None:
                if not args.prune_missing_under.is_absolute():
                    raise EnvironmentError("pruned environment parent must be absolute")
                cast("list[str]", result["plan"]).append(
                    f"forget missing environment paths beneath {args.prune_missing_under}; "
                    "preserve saved installation identities"
                )
            if args.yes:
                with writer_lock(store):
                    register_installation(store, args.current, [root, *args.retain])
                    if args.prune_missing_under is not None:
                        prune_installation_references(store, args.current, args.prune_missing_under)
                result["status"] = "applied"
            code = 0
        elif args.operation == "security":
            code = _security(args, result)
        elif args.operation == "packs-apply":
            result.update(
                apply_pack_install(args.root, args.input, args.approval, scope=args.scope)
            )
            code = 0
        elif args.operation == "source":
            code = _source_operation(args, result)
        elif args.operation == "tools":
            selected = acquire_tools(tuple(args.mirror), args.channel, args.root, download=args.yes)
            result.update(
                tools=selected,
                status="applied" if args.yes else "planned",
                plan=[f"verified tools {selected['label']}: {selected['archive']}"],
            )
            code = 0
        elif args.operation == "doctor" and args.repair:
            code = _repair(args, result)
        elif args.operation == "fork":
            code = _restore(args, result, args.entry)
        elif args.operation == "import":
            code = _import(args, result)
        elif args.operation == "gc":
            code = _gc(args, result)
        elif args.operation == "listener":
            code = _configure_listener(args, result)
        elif args.operation == "network":
            code = _configure_network(args, result)
        elif args.operation == "compression":
            code = _configure_compression(args, result)
        elif args.operation == "uploads":
            code = _configure_uploads(args, result)
        elif args.operation == "packs":
            code = _configure_packs(args, result)
        elif args.operation == "scratch":
            code = _configure_scratch(args, result)
        elif args.operation == "previews":
            code = _configure_previews(args, result)
        elif args.operation == "nodes":
            code = _configure_nodes(args, result)
        elif args.operation == "cleanup":
            code = _cleanup(args, result)
        elif args.operation == "move":
            code = _move(args, result)
        elif args.operation in {"start", "stop"}:
            code = _runtime(args, result)
        else:
            code = _query(args, result)
        if code == 0 and result["status"] == "applied" and getattr(args, "name", None) is not None:
            from .environment_stores import installation_name

            result["name"] = installation_name(args.root, name=args.name)
        if code == 0 and result["status"] == "applied" and result["current"] is not None:
            applied_root = (
                Path(cast("str", result["destination"]))
                if args.operation in {"fork", "packs-apply"} and "destination" in result
                else args.root
            )
            admission = applied_root / "builds" / str(result["current"]) / "inference-process.json"
            if admission.is_file():
                result["inferenceAdmission"] = read_document(admission)
    except (OSError, ValueError, RuntimeError, PreparationCancelled) as exc:
        from dinkster_library import LibraryError

        if isinstance(exc, RuntimeError) and not isinstance(exc, LibraryError):
            raise
        code = 1
        result.update(
            status="cancelled" if isinstance(exc, PreparationCancelled) else "error",
            error=str(exc),
        )
        if isinstance(exc, MoveRefused):
            result["errorCode"] = exc.code
        if isinstance(exc, EnvironmentError) and exc.reason is not None:
            result["reason"] = exc.reason
    if args.operation == "security" and args.security_action in {"fix-one", "fix-all"}:
        try:
            result["current"] = read_current(args.root)
            result["recovery"] = recovery = activation_status(args.root)
            if (
                code != 0
                and recovery["state"] != "interrupted"
                and recovery.get("error") != result.get("error")
            ):
                result["recovery"] = {
                    "state": "cancelled"
                    if result["error"] == "pack preparation cancelled"
                    else "refused",
                    "current": result["current"],
                    "error": result["error"],
                    "action": "Selection is unchanged; inspect the error and review a new plan.",
                }
        except (OSError, ValueError) as exc:
            code = 1
            result.update(status="error", error=str(exc))
    if (
        code == 0
        and result["status"] == "applied"
        and args.operation
        in {
            "setup",
            "update",
            "develop",
            "doctor",
            "rollback",
            "restore-previous",
            "restore",
            "start",
            "stop",
        }
    ):
        result["cleanupAttempt"] = automatic_generation_collection(args.root)
    library_error = (
        code != 0
        and "error" in result
        and (
            args.operation
            in {
                "library-list",
                "project-get",
                "project-check",
                "project-select",
                "library-api-impact",
            }
            or result.get("errorCode") == "library-busy"
            or str(result["error"]).startswith(
                (
                    "Library update ",
                    "Library move ",
                    "This library cannot be opened",
                    "This library moved to ",
                    "Lost the library connection.",
                    "The library is still in use",
                )
            )
        )
    )
    if args.json:
        if library_error:
            print(result["error"], file=sys.stderr)
        print(json.dumps(result, sort_keys=True, ensure_ascii=True))
    elif library_error:
        print(result["error"], file=sys.stderr)
    else:
        operation = "restore-previous" if args.operation == "rollback" else args.operation
        print(f"{operation}: {result['status']}")
        if "project" in result:
            print(json.dumps(result["project"], indent=2, ensure_ascii=True))
            print("Candidate environment: " + json.dumps(result["environment"], ensure_ascii=True))
        if "inferenceAdmission" in result:
            admission = cast("dict[str, object]", result["inferenceAdmission"])
            members = cast("list[str]", admission["members"])
            print("Shared inference members: " + (", ".join(members) or "none"))
            unsandboxed = cast("list[str]", admission.get("unsandboxedMembers", []))
            if unsandboxed:
                print("Shared inference members without pack sandboxing: " + ", ".join(unsandboxed))
            refusals = cast("dict[str, dict[str, object]]", admission.get("refusals", {}))
            for refusal in refusals.values():
                print(refusal["reason"])
        if "sourceDescription" in result:
            print(result["sourceDescription"])
        if "sourceApproval" in result:
            print(f"Source approval: {result['sourceApproval']}")
        if "base" in result:
            base = cast("dict[str, object]", result["base"])
            print(f"Variant: {base['variant']} ({base['origin']})")
            print(f"Torch: {base['torchVersion']}")
            print(f"Torch index: {base['torchIndex']}")
            if base["label"] is not None:
                print(f"Base label: {base['label']}")
        if "engine" in result:
            engine = cast("dict[str, object]", result["engine"])
            print(f"Engine: {engine['version']} ({engine['release']})")
            if engine["label"] is not None:
                print(f"Engine label: {engine['label']}")
        cleanup = cast("dict[str, object]", result.get("cleanup", {}))
        if "policy" in cleanup:
            policy = cast("dict[str, object]", cleanup["policy"])
            print(
                f"Automatic cleanup: {'on' if policy['automatic'] else 'off'}; "
                f"keep current and {policy['previousSuccessfulActivations']} previous snapshots"
            )
        for step in cast("list[str]", result["plan"]):
            print(step)
        for change in cast("list[str]", result.get("changes", [])):
            print(change)
        if "recovery" in result:
            recovery = cast("dict[str, object]", result["recovery"])
            print(f"Recovery: {recovery['state']}. {recovery['action']}")
        if "error" in result:
            print(result["error"], file=sys.stderr)
        if "url" in result:
            print(f"Dinkster is available at {result['url']}", flush=True)
        if args.operation == "history" and code == 0:
            print(
                json.dumps(result.get("entry", result.get("history")), indent=2, ensure_ascii=True)
            )
        if args.operation == "space" and code == 0:
            report = cast("dict[str, object]", result["space"])

            def size(value: object) -> str:
                if type(value) is not int:
                    return "unavailable"
                amount = float(value)
                for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
                    if amount < 1024:
                        return f"{amount:.2f} {unit} ({value} bytes)"
                    amount /= 1024
                return f"{amount:.2f} PiB ({value} bytes)"

            print("Managed software disk space (read-only)")
            print(f"Environment: {report['project']}")
            print(f"Shared store: {report['store'] or 'not configured'}")
            observed = datetime.fromtimestamp(
                cast("int", report["observedAt"]) / 1_000_000_000, UTC
            )
            print(
                f"Observed: {observed.isoformat()}; "
                f"{'complete' if report['complete'] else 'incomplete'}"
            )
            print(f"Total allocated: {size(report['allocatedBytes'])}")
            print(f"Shared allocation counted once: {size(report['sharedAllocatedBytes'])}")
            print(report["scope"])
            print(report["sharing"])
            groups = cast("dict[str, dict[str, object]]", report["groups"])
            for row in cast("list[dict[str, object]]", report["generations"]):
                group = groups[cast("str", row["allocationGroup"])]
                print(
                    f"Snapshot {row['generation']} ({row['status']}): "
                    f"exclusive {size(group['exclusiveAllocatedBytes'])}; "
                    f"shared {size(group['sharedAllocatedBytes'])}"
                )
                for reason in cast("list[str]", row["reasons"]):
                    print(f"  {reason}")
            for row in cast("list[dict[str, object]]", report["stores"]):
                group = groups[cast("str", row["allocationGroup"])]
                print(
                    f"{row['label']}: exclusive {size(group['exclusiveAllocatedBytes'])}; "
                    f"shared {size(group['sharedAllocatedBytes'])}"
                )
                for reason in cast("list[str]", row["reasons"]):
                    print(f"  {reason}")
            for name, group in groups.items():
                if name.startswith("project/") or name == "generation-quarantine":
                    label = (
                        "Software history and settings"
                        if name.startswith("project/")
                        else "Snapshot quarantine"
                    )
                    print(
                        f"{label} (protected): exclusive {size(group['exclusiveAllocatedBytes'])}; "
                        f"shared {size(group['sharedAllocatedBytes'])}"
                    )
            print(f"Automatic cleanup can release now: {size(report['automaticReclaimableBytes'])}")
            print(
                f"Eligible snapshot backlog: {size(report['eligibleGenerationReclaimableBytes'])}"
            )
            print(
                "Explicit cleanup can release additionally: "
                f"{size(report['additionalExplicitReclaimableBytes'])}"
            )
            policy = cast("dict[str, object]", report["policy"])
            print(
                f"Automatic cleanup: {'on' if policy['automatic'] else 'off'}; "
                f"keep current and {policy['previousSuccessfulActivations']} previous snapshots"
            )
            print(f"Change settings: {report['settingsCommand']}")
            print(report["settingsHelp"])
            for key in (
                "warnings",
                "cleanupWarnings",
                "eligibilityWarnings",
                "reclaimabilityWarnings",
            ):
                for warning in cast("list[str]", report[key]):
                    print(f"Warning: {warning}")
        if args.operation == "security" and code == 0:
            security_report = cast("dict[str, object]", result.get("security", {}))
            if security_report:
                print(f"Snapshot: {security_report['generation']} ({security_report['software']})")
                for finding in cast("list[dict[str, object]]", security_report["findings"]):
                    details = cast("dict[str, object]", finding["details"])
                    print(
                        f"{finding['pack']}=={finding['version']}: {finding['state']}, "
                        f"decision {finding['decision']}, "
                        f"execution {'allowed' if finding['allowed'] else 'refused'}"
                    )
                    print(f"  Digest: {finding['artifactDigest']}; registry: {finding['registry']}")
                    print(
                        f"  Notice: {finding['notice']} revision {finding['revision']} "
                        f"from {finding['noticeRegistry']}; incident: {details['incident']}"
                    )
                    print(f"  Last verified: {finding['lastVerifiedAt'] or 'not received'}")
                    print(
                        "  Notice details: "
                        + json.dumps(details, sort_keys=True, ensure_ascii=True)
                    )
                    advice = cast("dict[str, object]", finding["recovery"])
                    print(f"  Recovery: {advice['status']}. {advice['action']}")
                    print(
                        f"  Compatible fix: {advice['repair']}; "
                        f"preview with security fix-one --pack {finding['pack']} or fix-all."
                    )
                if not security_report["findings"]:
                    print("No active notices match the inspected software in received evidence.")
                for feed in cast("list[dict[str, object]]", security_report["feeds"]):
                    print(
                        f"Feed {feed['registry']}: {feed['status']}; "
                        f"last verified {feed['lastVerifiedAt'] or 'not received'}; "
                        f"explicit age refusal {'on' if feed['ageRefused'] else 'off'}"
                    )
                    if feed["refreshError"]:
                        print(
                            f"  Refresh unavailable: {feed['refreshError']}; cached blocks remain."
                        )
                inventory = cast("dict[str, object]", security_report["workInventory"])
                print(f"Work: {inventory['reason']}")
                recovery = cast("dict[str, object]", security_report["recovery"])
                print(f"Activation recovery: {recovery['state']}. {recovery['action']}")
            if "policy" in result or security_report:
                policy = cast(
                    "dict[str, object]", result.get("policy", security_report.get("policy", {}))
                )
                print(f"Vulnerability refusal: {'on' if policy['refuseVulnerable'] else 'off'}")
                age = policy["maximumFeedAgeSeconds"]
                print(
                    f"Maximum feed age: {str(age) + ' seconds' if age is not None else 'not set'}"
                )
            if "decision" in result:
                print(
                    f"Notice {result['notice']} revision {result['revision']} "
                    f"from {result['registry']}: {result['decision']}"
                )
                print("The recorded answer can be changed; stopped work is not resumed.")
            if args.security_action == "import":
                print(f"Verified feed from {result['registry']}, revision {result['revision']}.")
            if args.security_action in {"fix-one", "fix-all"}:
                metadata = cast(
                    "dict[str, object]", result.get("metadata", result.get("packPlan", {}))
                )
                if metadata:
                    print("Reviewed release selection:")
                    print(json.dumps(metadata["sources"], indent=2, ensure_ascii=True))
                    print("Exact dependency locks:")
                    print(json.dumps(metadata["dependencyLocks"], indent=2, ensure_ascii=True))
                    print(
                        "Engine and base are retained; "
                        "unselected locks and placement are unchanged."
                    )
                inventory = cast("dict[str, object]", result["workInventory"])
                print(inventory["reason"])
                if "approval" in result:
                    print(f"Retained inputs: {args.output}")
                    print(f"Approval digest: {result['approval']}")
                    print("Apply only the reviewed inputs with --input DIR --approval DIGEST.")
                if "securityRepair" in result:
                    repair = cast("dict[str, object]", result["securityRepair"])
                    if repair["status"] == "no-compatible-fix":
                        print(
                            "No compatible fix exists among the reviewed candidates; "
                            "nothing changed."
                        )
                    elif repair["status"] == "search-incomplete":
                        print(
                            "Compatible-fix search is incomplete; no absence of a fix is claimed."
                        )
                    else:
                        print("No repair is required for the selected packs in received evidence.")
                    for reason in cast("list[str]", repair.get("reasons", [])):
                        print(f"  {reason}")
        if args.operation == "catalog" and code == 0:
            print(json.dumps(result["variants"], indent=2, ensure_ascii=True))
        if args.operation == "library-list" and code == 0:
            print(json.dumps(result["library"], indent=2, ensure_ascii=True))
    if code == 0 and "url" in result and args.operation == "start" and args.open_browser:
        import webbrowser

        webbrowser.open(cast("str", result["url"]))
    return code


def main(argv: list[str] | None = None) -> None:
    parser = argument_parser()
    args = parser.parse_args(argv)
    if not args.root.is_absolute():
        parser.error("--root must be absolute")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
