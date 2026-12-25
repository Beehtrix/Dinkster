"""dinkster-pack: manage an install root from the shell.

The thin CLI over :class:`dinkster.installer.Installer` - what a manager UI
will eventually call, usable today. Every mutation is a new snapshot;
``dinkster-serve --install-root`` picks up whatever snapshot is current at
startup.

PLAN/APPLY discipline (hard requirement, user-directed 2026-07): every
mutating command first prints the exact plan - per pack the action,
versions, digest pin, provenance, and whether a NEW venv would be staged,
plus the isolation cost the user pays (one worker process per pack;
~300-450 MiB VRAM per idle GPU-touched process, measured) - and mutates
only on explicit confirmation: an interactive yes, ``--yes``, or applying
a previously written plan file (``--plan FILE`` writes it read-only;
``dinkster-pack apply FILE`` executes exactly that plan). Noninteractive use
without one of those refuses loudly - planning never silently collapses
into mutation. A plan file is applied only if the installation still
digests to the base it was computed against; a stale plan is rejected and
must be replanned, never partially applied.

Resolving a source (git clone, local archive) happens at PLAN time and
writes only content-addressed artifacts - inert until a snapshot
references them, reclaimable by gc if the plan is abandoned - so an
applied plan installs the exact bytes the user reviewed, not a re-resolve
that may have drifted.

Install sources: local pack directories, git URLs
(``git+<url>[@<ref>]``, pip's convention) - both archived through the
same deterministic ``build_artifact`` path registry downloads are
verified against, both locking the exact content digest - and
``pack@version``, resolved against exactly ONE registry's index (the
``--registry`` choice or the configured default; never a search across
registries - see ``dinkster.registries``) into a digest-pinned entry whose
bytes download and verify at apply. ``update``
re-resolves each installed pack from its recorded provenance (git clones
the default branch head, local re-archives the directory) and applies the
result as one new snapshot. Registry-sourced entries are ACQUIRABLE
(``--registry`` names a configured registry or an endpoint URL;
``registries.toml`` maps names to endpoints + per-registry credential
env vars; downloads are content-addressed by the pinned digest and
verified before admission), so restore/reproduce/apply can re-fetch
them from the registry each entry's provenance records.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from dinkster_registry import (
    ArtifactError,
    InstallError,
    InstallPlan,
    LockedPack,
    Lockfile,
    PlanRecord,
    SnapshotRecord,
    plan,
    validate_artifact_digest,
    validate_version,
)
from dinkster_registry.artifact import build_artifact
from dinkster_schema import canonical_claim, canonical_name
from dinkster_store import pack_archive_path, pack_label
from dinkster_store.library_paths import default_library_root
from dinkster_store.primitives import read_bytes, read_text
from dinkster_workers import (
    KNOWN_ACCELERATORS,
    AcceleratorError,
    ManifestError,
    bare_pin,
    load_manifest,
    partition_portable,
    resolve_accelerator,
)
from dinkster_workers.doctor import diagnose, prepare_catalog, render_text
from dinkster_workers.pack_wheel import wheel_filename

from . import __version__ as dinkster_version
from .composition_error import CompositionError
from .installer import (
    LOCAL_PUBLISHER,
    LOCAL_VERSION,
    Installer,
    VenvSpec,
    lock_git_pack,
    lock_local_pack,
    require_development_sources,
)
from .pack_archive import PackArchiveError, build_pack_archive
from .registries import (
    DEFAULT_REGISTRIES_FILENAME,
    RegistryConfig,
    RegistryPublishError,
    StaticPackIndex,
    browse_packs,
    browse_templates,
    default_pack_minimums,
    load_registries,
    parse_registry_spec,
    plan_registry_changes,
    plan_registry_sources,
    prepare_registry_pack_locks,
    prepare_registry_sources,
    prepare_registry_update_sources,
    publish_release,
    registry_source_lock,
    resolve_release,
    routing_registry_fetcher,
    select_registry,
    static_pack_release,
    static_release_wheel,
)

if TYPE_CHECKING:
    from .compose import PackSpec

GIT_PREFIX = "git+"

ISOLATION_NOTE = (
    "one isolated worker process per pack; an idle GPU-touched process "
    "holds ~300-450 MiB VRAM for its lifetime"
)


def _parse_git_spec(spec: str) -> tuple[str, str | None]:
    """``git+<url>[@<ref>]`` -> (url, ref). The ref separator is a final
    ``@`` whose suffix has no ``/`` - so ``ssh://git@host/repo`` and other
    in-URL ``@``s never parse as refs."""
    raw = spec[len(GIT_PREFIX) :]
    url, sep, ref = raw.rpartition("@")
    if sep and ref and "/" not in ref and ":" not in ref:
        return url, ref
    return raw, None


def _registry_config(args: argparse.Namespace) -> RegistryConfig:
    """The named-registries table: an explicit --registries path must
    exist and parse; the default location (<root>/registries.toml) is
    read only when present."""
    if args.registries:
        return load_registries(Path(args.registries))
    if args.root:
        default_path = Path(args.root) / DEFAULT_REGISTRIES_FILENAME
        if default_path.is_file():
            return load_registries(default_path)
    return RegistryConfig()


def _installer(args: argparse.Namespace, *, accelerator: str | None = None) -> Installer:
    if not args.root:
        raise InstallError("no install root: pass --root or set $DINKSTER_INSTALL_ROOT")
    workspace = [Path(entry) for entry in args.workspace_package]
    selected = accelerator if accelerator else resolve_accelerator(args.accelerator)
    config = _registry_config(args)
    chosen = select_registry(config, args.registry) if args.registry else None
    registry_fetch = (
        routing_registry_fetcher(config, chosen)
        if chosen is not None or config.registries
        else None
    )
    return Installer(
        Path(args.root),
        workspace_packages=workspace,
        accelerator=selected,
        registry_fetch=registry_fetch,
        shared_store=Path(args.shared_store) if args.shared_store else None,
    )


def _print_plan(installer: Installer, steps: InstallPlan, *, venvs: bool) -> None:
    """The reviewable value: per pack the action, versions, digest pin,
    provenance, venv work, and platform/accelerator compatibility; then
    the isolation cost - the real prices the user pays, visible BEFORE
    anything runs, never decided silently."""
    current_number = installer.current_number()
    base = f"snapshot {current_number}" if current_number is not None else "empty root"
    print(f"plan ({base} -> new snapshot, accelerator: {installer.accelerator}):")
    if any(
        step.to is not None and step.to.source.startswith(("local:", "git:"))
        for step in steps.steps
    ):
        print(
            "development: local/git sources are not reviewed by the registry; "
            "dependency ranges resolve unless captured pins are supplied; "
            "not reproducible from ranges"
        )
    isolated = 0
    warnings: list[str] = []
    for step in steps.steps:
        if step.to is None:
            print(f"{step.action}: {step.pack} (was {step.from_version})")
            continue
        entry = step.to
        isolated += 1
        detail = entry.version
        if step.from_version is not None and step.from_version != entry.version:
            detail = f"{step.from_version} -> {entry.version}"
        parts = [detail, entry.artifact_digest[:19], f"[{entry.source}]"]
        if venvs:
            parts.append("venv: reuse" if installer.venv_staged(entry) else "venv: new")
        manifest = installer.manifest_of(entry)
        if manifest is not None:
            extra = manifest.requires_for(installer.accelerator)[len(manifest.requires) :]
            if extra:
                parts.append(f"+{len(extra)} {installer.accelerator} requirement(s)")
            if manifest.platforms and sys.platform not in manifest.platforms:
                warnings.append(
                    f"WARNING: {entry.pack} declares platforms "
                    f"{', '.join(manifest.platforms)} - this host is {sys.platform}. "
                    f"The author does not claim it works here; installing anyway "
                    f"is your call."
                )
        print(f"{step.action}: {step.pack} " + "  ".join(parts))
    for warning in warnings:
        print(warning)
    if isolated:
        print(f"isolation: {ISOLATION_NOTE}")


def _confirmed(args: argparse.Namespace) -> bool:
    """Explicit confirmation, or a loud refusal - never a silent default.
    Interactive: ask. Noninteractive: only --yes (or a plan file applied
    later) may mutate; anything else refuses with the ways forward."""
    if args.yes:
        return True
    if sys.stdin.isatty():
        return input("apply this plan? [y/N] ").strip().lower() in ("y", "yes")
    hint = "re-run with --yes"
    if getattr(args, "plan_file", None) is not None:
        hint += ", or write the plan with --plan FILE and run 'dinkster-pack apply FILE'"
    raise InstallError(f"refusing to mutate without confirmation: {hint}")


def _matching_restore_groups(
    installer: Installer,
    target: Lockfile,
    recorded: Sequence[tuple[str, tuple[str, ...]]],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Snapshot groups still declared identically by current policy."""
    current = dict(installer.hosting_groups(target))
    matching: list[tuple[str, tuple[str, ...]]] = []
    for name, members in recorded:
        if current.get(name) == members:
            matching.append((name, members))
        else:
            print(
                f"venv group {name}: current hosting.toml does not declare the "
                f"identical member set; falling back to per-pack provisioning"
            )
    if not recorded and current:
        print(
            "snapshot records no venv groups; falling back to per-pack "
            "provisioning instead of inventing current-policy groups"
        )
    return tuple(matching)


def _validated_plan_groups(
    installer: Installer,
    target: Lockfile,
    recorded: Sequence[tuple[str, tuple[str, ...]]],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Refuse a reviewed grouped plan when current policy no longer permits it."""
    current = dict(installer.hosting_groups(target))
    for name, members in recorded:
        if current.get(name) != members:
            raise InstallError(
                f"plan is stale: hosting.toml no longer declares venv group "
                f"{name!r} with the reviewed member set; re-plan"
            )
    return tuple(recorded)


def _validated_plan_topology(
    installer: Installer,
    target: Lockfile,
    groups: Sequence[tuple[str, tuple[str, ...]]],
    in_process: Sequence[str],
    runtime_pins: Mapping[str, str],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Refuse when live policy/runtime no longer match the reviewed topology."""
    validated = _validated_plan_groups(installer, target, groups)
    policy = installer.hosting_topology(target)
    if policy.groups != tuple(groups):
        raise InstallError("plan is stale: hosting.toml venv-group topology changed; re-plan")
    if policy.in_process != tuple(in_process):
        raise InstallError("plan is stale: hosting.toml in-process placement changed; re-plan")
    if in_process and installer.serving_runtime_pins() != dict(runtime_pins):
        raise InstallError("plan is stale: serving runtime changed since review; re-plan")
    return validated


def _finish(
    args: argparse.Namespace,
    installer: Installer,
    target: Lockfile,
    *,
    hosting_groups: Sequence[tuple[str, tuple[str, ...]]] | None = None,
    hosting_in_process: Sequence[str] | None = None,
    hosting_runtime_pins: Mapping[str, str] | None = None,
    generation_topology: bool = False,
) -> None:
    """Review and apply development sources; published sources require a managed snapshot."""
    require_development_sources(target)
    current = installer.current_lockfile()
    steps = plan(current if current is not None else Lockfile(), target)
    venvs = not args.no_venv
    if hosting_groups is None and hosting_in_process is None:
        policy = installer.hosting_topology(target)
        groups = policy.groups if venvs else ()
        in_process = policy.in_process
        runtime_pins = installer.serving_runtime_pins() if in_process else {}
    else:
        groups = tuple(hosting_groups or ()) if venvs else ()
        in_process = tuple(hosting_in_process or ())
        runtime_pins = dict(hosting_runtime_pins or {})
    topology_change = (
        groups != installer.current_groups()
        or in_process != installer.current_in_process()
        or runtime_pins != installer.current_runtime_pins()
    )
    if steps.empty and not topology_change:
        installer.check_engine_compatibility(target)
        print("nothing to do; the installation already matches")
        return
    missing = [entry for entry in target.packs if not installer.artifact_available(entry)]
    stuck = sorted(entry.pack for entry in missing if not installer.acquirable(entry))
    if stuck:
        raise InstallError(
            f"artifacts are not available locally for: {', '.join(stuck)}, "
            f"and their recorded development provenance cannot be fetched"
        )
    if steps.empty:
        print("plan: restage the current lockfile with the declared venv topology")
    else:
        _print_plan(installer, steps, venvs=venvs)
    recorded_groups = groups if groups or installer.current_groups() else None
    if args.plan_file:
        record = PlanRecord(
            target=target,
            base=current.record_digest() if current is not None else None,
            venvs=venvs,
            accelerator=installer.accelerator,
            acquire=bool(missing),
            allow_doctor_findings=args.allow_doctor_findings,
            venv_groups=recorded_groups,
            in_process=in_process,
            runtime_pins=tuple(sorted(runtime_pins.items())),
            generation_topology=generation_topology,
        )
        path = Path(args.plan_file)
        path.write_text(record.record_json() + "\n")
        print(f"plan written to {path}; apply with: dinkster-pack apply {path}")
        return
    if not _confirmed(args):
        print("plan not applied; nothing changed")
        return
    for entry in missing:
        print(
            f"acquire {entry.pack} from {entry.source} "
            f"(must hash to {entry.artifact_digest[:19]}...)"
        )
        installer.acquire(entry)
        print(f"acquired {entry.pack}: digest verified")
    number, _ = installer.apply(
        target,
        venvs=venvs,
        allow_doctor_findings=args.allow_doctor_findings,
        hosting_groups=groups,
        hosting_in_process=in_process,
        hosting_runtime_pins=runtime_pins,
    )
    print(f"activated snapshot {number}")


def _apply_managed_pack_plan(args: argparse.Namespace, document: dict[str, object]) -> None:
    if set(document) != {
        "format",
        "root",
        "expires",
        "selections",
        "updates",
        "registryArguments",
        "review",
    }:
        raise InstallError("invalid pack plan fields; request a new plan")
    for key in ("selections", "updates", "registryArguments"):
        value = document[key]
        if key == "updates" and value is None:
            continue
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise InstallError("invalid pack plan arguments; request a new plan")
    arguments = cast("list[str]", document["registryArguments"])
    flags = arguments[::2]
    if (
        len(arguments) % 2
        or len(set(flags)) != len(flags)
        or any(flag not in ("--registry", "--registries") for flag in flags)
        or not isinstance(document["review"], dict)
        or type(document["expires"]) not in (int, float)
    ):
        raise InstallError("invalid pack plan review; request a new plan")
    operations = importlib.import_module("dinkster_supervisor.environment_pack_install")
    root = Path(args.root).resolve()
    if document.get("root") != str(root):
        raise InstallError("pack plan belongs to another environment")
    if not time.time() < cast("float", document["expires"]) <= time.time() + 900:
        raise InstallError("pack plan expired; request a new plan")
    selections = tuple(cast("list[str]", document["selections"]))
    updates = document["updates"]
    registry_arguments = tuple(cast("list[str]", document["registryArguments"]))
    approved = cast("dict[str, object]", document["review"])
    try:
        observed = operations.inspect_pack_install(
            root,
            selections,
            updates=tuple(cast("list[str]", updates)) if updates is not None else None,
            registry_arguments=registry_arguments,
            diagnostic_python=Path(sys.executable),
        )
        if observed != approved:
            raise InstallError("pack plan is stale; request a new plan")
        metadata = cast("dict[str, object]", approved["metadata"])
        selected = cast("dict[str, object]", metadata["dependencyLocks"])
        sources = Lockfile.from_record_json(json.dumps(metadata["sources"]))
        if not selected and not metadata.get("errors"):
            print("nothing to do; no registry packs selected")
            return
        with tempfile.TemporaryDirectory(prefix="dinkster-pack-review-") as directory:
            retained = Path(directory) / "inputs"
            result = operations.plan_pack_install(
                root,
                selections,
                retained,
                updates=tuple(cast("list[str]", updates)) if updates is not None else None,
                registry_arguments=registry_arguments,
                diagnostic_python=Path(sys.executable),
            )
            prepared = result["packPlan"]
            acquired = Lockfile.from_record_json(json.dumps(prepared["sources"]))
            if tuple(replace(entry, claims=()) for entry in acquired.packs) != tuple(
                replace(entry, claims=()) for entry in sources.packs
            ) or any(
                prepared["dependencyLocks"].get(name) != lock for name, lock in selected.items()
            ):
                raise InstallError("pack inputs changed after approval; request a new plan")
            if (
                operations.inspect_pack_install(
                    root,
                    selections,
                    updates=tuple(cast("list[str]", updates)) if updates is not None else None,
                    registry_arguments=registry_arguments,
                    diagnostic_python=Path(sys.executable),
                )
                != approved
            ):
                raise InstallError("pack plan is stale; request a new plan")
            applied = operations.apply_pack_install(root, retained, result["approval"])
            print(f"activated snapshot {applied['current']}")
            if admission := applied.get("inferenceAdmission"):
                _print_inference_admission(admission)
    except (OSError, ValueError) as exc:
        raise InstallError(str(exc)) from exc


def _managed_pack_changes(args: argparse.Namespace, *, update: bool = False) -> None:
    if not args.root or not (Path(args.root) / "store").is_file():
        raise InstallError(
            "registry.managed-generation-required: registry installs are bound to a "
            "base and variant; "
            "create an active environment with dinkster-env setup before installing published packs"
        )
    if args.no_venv or args.allow_doctor_findings or args.workspace_package or args.shared_store:
        raise InstallError(
            "managed published packs require their reviewed locks and snapshot store"
        )
    root = Path(args.root).resolve()
    registry_arguments: list[str] = []
    for flag, value in (("--registry", args.registry), ("--registries", args.registries)):
        if value:
            registry_arguments.extend(
                [flag, str(Path(value).resolve()) if flag == "--registries" else value]
            )
    operations = importlib.import_module("dinkster_supervisor.environment_pack_install")
    selections = () if update else tuple(args.packs)
    updates = tuple(args.packs) if update else None
    try:
        review = operations.inspect_pack_install(
            root,
            selections,
            updates=updates,
            registry_arguments=tuple(registry_arguments),
            diagnostic_python=Path(sys.executable),
        )
    except (OSError, ValueError) as exc:
        raise InstallError(str(exc)) from exc
    metadata = cast("dict[str, object]", review["metadata"])
    print(
        f"Environment: {root}\nStore: {review['store']}\n"
        f"Current snapshot: {review['current']} -> proposed snapshot: {review['next']}"
    )
    for error in cast("list[str]", metadata.get("errors", [])):
        print(f"Unavailable input: {error}")
    print(
        f"Retain engine {metadata['engineVersion']} ({metadata['engineRelease']}); "
        f"base {metadata['baseId']}; variant {metadata['variant']}"
    )
    for line in cast("list[str]", metadata["plan"]):
        print(line)
    previous = Lockfile.from_record_json(json.dumps(metadata["previousSources"]))
    proposed = Lockfile.from_record_json(json.dumps(metadata["sources"]))
    for entry in proposed.packs:
        old = previous.get(entry.pack)
        print(
            f"{entry.pack}: {old.version if old else 'absent'} -> {entry.version}; "
            f"{old.artifact_digest if old else 'absent'} -> {entry.artifact_digest}; "
            f"registry/source {old.source if old else 'absent'} -> {entry.source}"
        )
    for row in cast("list[dict[str, object]]", metadata["sourceCosts"]):
        print(
            f"Source {row['pack']}: {'verified cached' if row['cached'] else 'download required'}; "
            f"{row['bytes'] if row['bytes'] is not None else 'unknown upper bound'} bytes"
        )
    for row in cast("list[dict[str, object]]", metadata["dependencyCosts"]):
        print(
            f"Dependency wheel upper bound: {row['filename']}; sha256:{row['sha256']}; "
            f"{row['size']} bytes; {'verified cached' if row['cached'] else 'download if selected'}"
        )
    for name, lock in cast("dict[str, object]", metadata["dependencyLocks"]).items():
        identity = hashlib.sha256(json.dumps(lock, sort_keys=True).encode("ascii")).hexdigest()
        print(f"Dependency lock: {name}; sha256:{identity}")
    print(f"Pack payload upper bound: {metadata['maximumPackPayloadBytes']} bytes")
    print(f"Own-environment fallback: {review['ownEnvironmentBytes']} bytes; no automatic fallback")
    print(f"Isolation: {ISOLATION_NOTE}")
    print(
        "No payload acquired; apply builds and activates a fresh snapshot; project data is retained"
    )
    document = {
        "format": "dinkster.pack-command-plan/1",
        "root": str(root),
        "selections": list(selections),
        "updates": list(updates) if updates is not None else None,
        "registryArguments": registry_arguments,
        "expires": time.time() + 900,
        "review": review,
    }
    if args.plan_file:
        path = Path(args.plan_file)
        if path.resolve().is_relative_to(root) or path.resolve().is_relative_to(
            Path(review["store"])
        ):
            raise InstallError("pack plan must be outside the environment and shared store")
        with path.open("x", encoding="ascii") as stream:
            json.dump(document, stream, sort_keys=True, indent=2)
        print(f"plan written to {path}; apply with: dinkster pack --root {root} apply {path}")
        return
    if not _confirmed(args):
        print("plan not applied; nothing changed")
        return
    _apply_managed_pack_plan(args, document)


def _cmd_install(args: argparse.Namespace) -> None:
    registry = [
        not raw.startswith(GIT_PREFIX) and parse_registry_spec(raw) is not None
        for raw in args.packs
    ]
    if any(registry):
        if not all(registry):
            raise InstallError(
                "published selections cannot be mixed with local/git development sources"
            )
        _managed_pack_changes(args)
        return
    if args.root and (Path(args.root) / "store").is_file():
        raise InstallError("local/git sources require explicit development; use dinkster develop")
    from .compose import resolve_manifest_path

    installer = _installer(args)
    current = installer.current_lockfile()
    entries = {entry.pack: entry for entry in (current.packs if current is not None else ())}
    for raw in args.packs:
        if raw.startswith(GIT_PREFIX):
            url, ref = _parse_git_spec(raw)
            entry, _ = lock_git_pack(url, installer.artifacts_dir, ref=ref)
        else:
            pack_dir = resolve_manifest_path(raw).parent
            entry, _ = lock_local_pack(pack_dir, installer.artifacts_dir)
        entries[entry.pack] = entry
    _finish(args, installer, Lockfile.of(list(entries.values())))


def _cmd_remove(args: argparse.Namespace) -> None:
    installer = _installer(args)
    current = installer.current_lockfile()
    if current is None:
        raise InstallError("nothing is installed")
    remaining = list(current.packs)
    for name in args.packs:
        entry = current.get(name)
        if entry is None:
            raise InstallError(f"pack {name!r} is not installed")
        remaining.remove(entry)
    _finish(args, installer, Lockfile.of(remaining))


def _cmd_update(args: argparse.Namespace) -> None:
    if args.root and (Path(args.root) / "store").is_file():
        _managed_pack_changes(args, update=True)
        return
    installer = _installer(args)
    current = installer.current_lockfile()
    if current is None:
        raise InstallError("nothing is installed")
    only = {canonical_name(name) for name in args.packs}
    for name in only:
        if current.get(name) is None:
            raise InstallError(f"pack {name!r} is not installed")
    entries = []
    for entry in current.packs:
        if only and entry.pack not in only:
            entries.append(entry)
        elif entry.source.startswith("git:"):
            url = entry.source[len("git:") :].rpartition("@")[0]
            refreshed, _ = lock_git_pack(url, installer.artifacts_dir)
            entries.append(refreshed)
        elif entry.source.startswith("local:"):
            pack_dir = Path(entry.source[len("local:") :])
            refreshed, _ = lock_local_pack(pack_dir, installer.artifacts_dir)
            entries.append(refreshed)
        else:
            entries.append(entry)
    _finish(args, installer, Lockfile.of(entries))


def _cmd_publish(args: argparse.Namespace) -> None:
    """Preflight, archive, upload, and submit one pack for admission."""
    from .compose import resolve_manifest_path

    problem = validate_version(args.version)
    if problem is not None:
        raise RegistryPublishError(f"version {args.version!r} {problem}")
    manifest_path = resolve_manifest_path(args.pack)
    manifest = load_manifest(manifest_path)
    registry = select_registry(_registry_config(args), args.registry)
    if manifest.compatibility is None or args.version != manifest.compatibility.version:
        raise RegistryPublishError("publication version must equal the pack manifest version")
    if not args.no_preflight:
        report = diagnose(
            manifest_path,
            published_packs=[
                cast("str", row["name"]) for row in StaticPackIndex().catalog(registry)
            ],
        )
        if not report.ok:
            print(render_text(report))
            raise SystemExit(1)
    with tempfile.TemporaryDirectory(prefix="dinkster-publish-") as scratch:
        archive = Path(scratch) / wheel_filename(manifest)
        try:
            digest = build_pack_archive(manifest_path.parent, archive)
        except PackArchiveError as exc:
            raise RegistryPublishError(str(exc)) from exc
        verdict = publish_release(registry, archive, manifest.name, args.version, locks=args.locks)
    for finding in verdict.findings:
        print(f"{finding.code}: {finding.message}")
    print(f"submitted {manifest.name} {args.version} {digest} as candidate {verdict.candidate_id}")


def _claims_from_manifests(installer: Installer, target: Lockfile) -> Lockfile:
    """Replace each entry's claims with the ones its pinned bytes'
    manifest declares, and revalidate the whole lockfile - claims come
    from the exact bytes, never from the planning input (a workflow's
    environment stamp or a plan file). Refuses mislabeled entries (a
    name pinned to some other pack's bytes). Every artifact must be
    available; callers acquire first."""
    entries: list[LockedPack] = []
    for entry in target.packs:
        manifest = installer.manifest_of(entry)
        if manifest is None:
            raise InstallError(f"artifact for {entry.pack} vanished before apply; re-run")
        if canonical_name(manifest.name) != entry.pack:
            raise InstallError(
                f"the stamp names {entry.pack!r} but the pinned bytes are pack "
                f"{canonical_name(manifest.name)!r}; refusing a mislabeled stamp"
            )
        entries.append(
            replace(entry, claims=tuple(canonical_claim(claim) for claim in manifest.namespaces))
        )
    return Lockfile.of(entries)


def _cmd_apply(args: argparse.Namespace) -> None:
    """Execute a previously written plan - the noninteractive opt-in. The
    plan file IS the confirmation; what apply enforces is that it still
    describes reality: the base must match the current installation (a
    stale plan is rejected and replanned, never partially applied) and
    every pinned artifact must still be present - unless the record says
    ``acquire``, in which case missing artifacts are re-fetched from
    their recorded provenance, digest-verified, as part of the reviewed
    plan. The plan's recorded accelerator wins over the apply-time
    selection - what runs is what was reviewed."""
    path = Path(args.plan_file)
    if not path.is_file():
        raise InstallError(f"no plan file at {path}")
    document = json.loads(read_text(path, encoding="utf-8"))
    if isinstance(document, dict) and document.get("format") == "dinkster.pack-command-plan/1":
        _apply_managed_pack_plan(args, document)
        return
    record = PlanRecord.from_record_json(read_text(path))
    require_development_sources(record.target)
    installer = _installer(args, accelerator=record.accelerator or None)
    current = installer.current_lockfile()
    if not record.matches_base(current):
        found = current.record_digest()[:19] if current is not None else "empty root"
        expected = record.base[:19] if record.base is not None else "empty root"
        raise InstallError(
            f"plan is stale: it was computed against {expected} but the "
            f"installation is now {found}; re-plan and review again"
        )
    missing = [entry for entry in record.target.packs if not installer.artifact_available(entry)]
    if missing and not record.acquire:
        names = ", ".join(sorted(entry.pack for entry in missing))
        raise InstallError(
            f"plan artifacts are no longer available for: {names} "
            f"(gc may have reclaimed them); re-plan to re-resolve the sources"
        )
    stuck = sorted(entry.pack for entry in missing if not installer.acquirable(entry))
    if stuck:
        raise InstallError(
            f"plan artifacts are not available locally for: {', '.join(stuck)}, "
            f"and their recorded provenance cannot be re-fetched (registry "
            f"sources need --registry or $DINKSTER_REGISTRY); re-plan to "
            f"re-resolve the sources"
        )
    steps = plan(current if current is not None else Lockfile(), record.target)
    recorded_groups = record.venv_groups if record.venv_groups is not None else ()
    groups = (
        tuple(recorded_groups)
        if record.generation_topology
        else _validated_plan_topology(
            installer,
            record.target,
            recorded_groups,
            record.in_process,
            dict(record.runtime_pins),
        )
    )
    topology_change = (
        (record.venvs and installer.current_groups() != groups)
        or installer.current_in_process() != record.in_process
        or installer.current_runtime_pins() != dict(record.runtime_pins)
    )
    if steps.empty and not topology_change:
        print("nothing to do; the installation already matches")
        return
    if steps.empty:
        print("plan: restage the current lockfile with the reviewed venv topology")
    else:
        _print_plan(installer, steps, venvs=record.venvs)
    for entry in missing:
        print(
            f"acquire {entry.pack} from {entry.source} "
            f"(must hash to {entry.artifact_digest[:19]}...)"
        )
        installer.acquire(entry)
        print(f"acquired {entry.pack}: digest verified")
    target = record.target
    if record.derive_claims:
        target = _claims_from_manifests(installer, target)
    number, _ = installer.apply(
        target,
        expected_base=record.base,
        venvs=record.venvs,
        venv_specs=dict(record.venv_specs),
        allow_doctor_findings=record.allow_doctor_findings,
        hosting_groups=groups,
        hosting_in_process=record.in_process,
        hosting_runtime_pins=dict(record.runtime_pins),
    )
    print(f"activated snapshot {number}")


def _cmd_snapshot(args: argparse.Namespace) -> None:
    """Capture the environment as a complete record - the lockfile plus
    per-venv freezes plus host scope. Read-only: the Comfy-Desktop lesson
    made native."""
    installer = _installer(args)
    record = installer.snapshot(hashes=bool(getattr(args, "hashes", False)))
    pinned = {pack for pack, _ in record.venvs}
    unpinned = [entry.pack for entry in record.lockfile.packs if entry.pack not in pinned]
    print(
        f"snapshot: {len(record.lockfile.packs)} pack(s), "
        f"{len(pinned)} venv(s) pinned, python {record.python}, "
        f"{record.platform}, accelerator {record.accelerator}"
    )
    if getattr(args, "hashes", False):
        annotated = sum(1 for _, pins in record.venvs for pin in pins if " " in pin)
        bare = sum(1 for _, pins in record.venvs for pin in pins if " " not in pin)
        print(
            f"hashes: {annotated} pin(s) hash-annotated"
            + (
                f"; {bare} environment-specific pin(s) stay bare "
                f"(vendor-index builds the index cannot vouch for)"
                if bare
                else ""
            )
        )
    if record.runtime:
        facts = ", ".join(f"{key} {value}" for key, value in record.runtime)
        print(f"runtime (advisory): {facts}")
    if unpinned:
        print(f"unpinned (no venv staged): {', '.join(sorted(unpinned))}")
    path = Path(args.out)
    path.write_text(record.record_json() + "\n")
    print(f"snapshot written to {path}; restore with: dinkster-pack restore {path}")


def _cmd_restore(args: argparse.Namespace) -> None:
    """Re-create a snapshotted environment through the same plan/apply
    discipline as every mutation. Missing pack bytes are re-acquired
    from their recorded provenance after confirmation, digest-verified;
    --plan writes a PlanRecord carrying acquire + the computed venv
    specs, so a deferred 'dinkster-pack apply' provisions exactly what was
    reviewed. Venvs MISSING on this machine are provisioned from the
    snapshot's exact pins, venvs already staged are shared
    content-addressed state and are verified + reported, never silently
    rebuilt.

    SCOPE RULE (cross-platform/accelerator honesty): exact pins are
    reused only when the snapshot's recorded platform and accelerator
    match this host. On mismatch pins are PARTITIONED by the one signal
    that is data in the pin itself, never a name heuristic: a PEP 440
    local version label (torch==2.5.1+cu124) marks a vendor-specific
    build that cannot travel and is dropped; label-free pins are
    portable VERSIONS and ride along as pip constraints - manifest
    ranges plus this host's accelerator requirements still decide WHAT
    installs, constraints bind versions of whatever resolution pulls,
    and a constraint nothing pulls (a source-scope vendor runtime
    wheel) is inert. The restore still says loudly that it is a
    starting point, not an exact reproduction, and --fresh-pins drops
    everything when a kept constraint cannot resolve on this host."""
    installer = _installer(args)
    path = Path(args.snapshot_file)
    if not path.is_file():
        raise InstallError(f"no snapshot file at {path}")
    record = SnapshotRecord.from_record_json(read_text(path))
    require_development_sources(record.lockfile)
    replay_groups = _matching_restore_groups(installer, record.lockfile, record.venv_groups)
    host = f"{sys.platform}-{platform.machine()}"
    mismatches: list[str] = []
    if record.platform and record.platform != host:
        mismatches.append(f"platform: snapshot {record.platform}, host {host}")
    if record.accelerator and record.accelerator != installer.accelerator:
        mismatches.append(
            f"accelerator: snapshot {record.accelerator}, host {installer.accelerator}"
        )
    use_pins = not mismatches
    fresh_pins = bool(getattr(args, "fresh_pins", False))
    if mismatches:
        print("SCOPE MISMATCH - exact pins will NOT be reused:")
        for mismatch in mismatches:
            print(f"  {mismatch}")
        if fresh_pins:
            print(
                f"--fresh-pins: ALL snapshot pins dropped; missing venvs "
                f"re-resolve manifest ranges plus {installer.accelerator} "
                f"requirements. This restore is a starting point, not an "
                f"exact reproduction."
            )
        else:
            print(
                f"environment-specific pins (PEP 440 local version labels, "
                f"e.g. +cu124) are dropped; portable pins ride along as "
                f"version constraints while manifest ranges plus "
                f"{installer.accelerator} requirements decide what installs. "
                f"This restore is a starting point, not an exact "
                f"reproduction. If a kept constraint cannot resolve on this "
                f"host, re-run with --fresh-pins."
            )
    elif fresh_pins:
        use_pins = False
        print(
            "--fresh-pins: snapshot pins ignored; missing venvs re-resolve "
            f"manifest ranges plus {installer.accelerator} requirements"
        )
    elif not record.accelerator:
        print(
            "note: snapshot does not record its accelerator (older format); "
            f"pins will be reused as-is on this {installer.accelerator} host"
        )
    # Runtime facts are ADVISORY narration only: a driver/toolkit bump is
    # not a scope, so a difference is said out loud but never changes
    # use_pins or the portable/environment-specific partition.
    if record.runtime:
        host_runtime = dict(installer.runtime_facts())
        drifted = [
            f"{key}: snapshot {value}, host {host_runtime.get(key, 'unknown')}"
            for key, value in record.runtime
            if host_runtime.get(key) != value
        ]
        if drifted:
            print("runtime differs (advisory only; does not change pin reuse):")
            for line in drifted:
                print(f"  {line}")
    missing = [entry for entry in record.lockfile.packs if not installer.artifact_available(entry)]
    stuck = sorted(entry.pack for entry in missing if not installer.acquirable(entry))
    if stuck:
        raise InstallError(
            f"snapshot pack bytes are not available locally for: "
            f"{', '.join(stuck)}, and their recorded provenance cannot be "
            f"re-acquired (registry sources need --registry or "
            f"$DINKSTER_REGISTRY) - stage "
            f"those artifacts first"
        )
    # Re-acquisition is part of the reviewed plan: fetch happens only
    # after confirmation, and apply admits only bytes that hash to the
    # recorded digest - never a silent substitution.
    for entry in missing:
        print(
            f"re-acquire {entry.pack} from {entry.source} "
            f"(must hash to {entry.artifact_digest[:19]}...)"
        )
    current = installer.current_lockfile()
    steps = plan(current if current is not None else Lockfile(), record.lockfile)
    venvs = not args.no_venv
    if steps.empty:
        print("lockfile already matches the snapshot")
    else:
        _print_plan(installer, steps, venvs=venvs)
    specs: dict[str, VenvSpec] = {}
    if venvs:
        for entry in record.lockfile.packs:
            pins = record.pins_for(entry.pack)
            if pins is None:
                print(f"venv {entry.pack}: unpinned in snapshot; ranges will resolve fresh")
                continue
            if use_pins:
                specs[entry.pack] = VenvSpec(exact=pins)
                drift = installer.venv_drift(entry, pins)
                if drift is None:
                    hashed = sum(1 for pin in pins if " " in pin)
                    print(
                        f"venv {entry.pack}: will provision from {len(pins)} "
                        f"snapshot pin(s)" + (f" ({hashed} hash-verified)" if hashed else "")
                    )
                elif drift:
                    print(
                        f"venv {entry.pack}: already staged but drifts from the "
                        f"snapshot in {len(drift)} dist(s) (e.g. {drift[0]}); "
                        f"shared venvs are not rebuilt - gc unreferenced content "
                        f"and restore again for an exact match"
                    )
                continue
            if fresh_pins:
                print(
                    f"venv {entry.pack}: {len(pins)} snapshot pin(s) dropped "
                    f"(--fresh-pins); ranges + {installer.accelerator} "
                    f"requirements will resolve fresh"
                )
                continue
            portable, environment_specific = partition_portable(pins)
            # Constraints bind VERSIONS of whatever resolution pulls;
            # hash annotations are artifact identity and drop with the
            # exactness they belong to.
            specs[entry.pack] = VenvSpec(constraints=tuple(bare_pin(pin) for pin in portable))
            dropped = ", ".join(bare_pin(pin).partition("==")[0] for pin in environment_specific)
            print(
                f"venv {entry.pack}: {len(portable)} portable pin(s) kept as "
                f"version constraints; {len(environment_specific)} "
                f"environment-specific pin(s) dropped"
                + (f" ({dropped})" if dropped else "")
                + f"; ranges + {installer.accelerator} requirements decide "
                f"what installs"
            )
    topology_change = (
        (venvs and installer.current_groups() != replay_groups)
        or installer.current_in_process() != record.in_process
        or installer.current_runtime_pins() != dict(record.runtime_pins)
    )
    if steps.empty and not topology_change:
        return
    if steps.empty:
        print("venv topology differs; the current lockfile will be restaged")
    if args.plan_file:
        plan_record = PlanRecord(
            target=record.lockfile,
            base=current.record_digest() if current is not None else None,
            venvs=venvs,
            accelerator=installer.accelerator,
            acquire=True,
            venv_specs=tuple(specs.items()),
            allow_doctor_findings=args.allow_doctor_findings,
            venv_groups=replay_groups,
            in_process=record.in_process,
            runtime_pins=record.runtime_pins,
            generation_topology=True,
        )
        plan_path = Path(args.plan_file)
        plan_path.write_text(plan_record.record_json() + "\n")
        print(f"plan written to {plan_path}; apply with: dinkster-pack apply {plan_path}")
        return
    if not _confirmed(args):
        print("plan not applied; nothing changed")
        return
    for entry in missing:
        installer.acquire(entry)
        print(f"re-acquired {entry.pack}: digest verified")
    number, _ = installer.apply(
        record.lockfile,
        venvs=venvs,
        venv_specs=specs,
        allow_doctor_findings=args.allow_doctor_findings,
        hosting_groups=replay_groups,
        hosting_in_process=record.in_process,
        hosting_runtime_pins=dict(record.runtime_pins),
    )
    print(f"activated snapshot {number}")


def _environment_stamp(text: str) -> tuple[str, dict[str, dict[str, str]]]:
    """Parse a workflow document's environment stamp into (stamped dinkster
    version, packId -> provenance fields). The stamp is written by a
    saving client from the live packs table; provenance fields are
    omitted-when-unknown strings (omission MEANS unpinned). Refuses
    loudly when the document carries no stamp - an unstamped workflow
    records nothing to reproduce from."""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InstallError(f"workflow file is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise InstallError("workflow file must be a JSON object")
    environment = cast("dict[str, object]", document).get("environment")
    if environment is None:
        raise InstallError(
            "workflow has no environment stamp; nothing records what to "
            "reproduce (stamps are written on save by a stamping client)"
        )
    if not isinstance(environment, dict):
        raise InstallError("workflow 'environment' must be an object")
    stamp = cast("dict[str, object]", environment)
    packs_raw = stamp.get("packs")
    if not isinstance(packs_raw, dict) or not packs_raw:
        raise InstallError("environment stamp records no packs")
    packs: dict[str, dict[str, str]] = {}
    for pack_id, fields_raw in cast("dict[str, object]", packs_raw).items():
        if not isinstance(fields_raw, dict):
            raise InstallError(f"environment stamp for pack {pack_id!r} must be an object")
        fields = cast("dict[str, object]", fields_raw)
        entry: dict[str, str] = {}
        for key in ("version", "artifactDigest", "source", "publisher"):
            value = fields.get(key)
            if value is not None and not isinstance(value, str):
                raise InstallError(
                    f"environment stamp for pack {pack_id!r}: {key!r} must be a string"
                )
            if value:
                entry[key] = value
        packs[pack_id] = entry
    stamped_dinkster = ""
    dinkster_raw = stamp.get("dinkster")
    if isinstance(dinkster_raw, dict):
        version = cast("dict[str, object]", dinkster_raw).get("version")
        if isinstance(version, str):
            stamped_dinkster = version
    return stamped_dinkster, packs


def _cmd_reproduce(args: argparse.Namespace) -> None:
    """Rebuild an installation from a workflow's environment stamp.
    The stamp is an advisory RECORD everywhere
    else; here - and only here - it becomes an explicit user-requested
    install target containing exactly the stamped packs. Strictly
    plan/apply with a READ-ONLY plan phase: nothing is fetched, archived,
    or written before confirmation - re-acquisition from stamped
    provenance is narrated in the plan and happens on apply, admitting
    only bytes that hash to the recorded digest (restore's convention).
    --plan writes a PlanRecord with acquire + deriveClaims set, so a
    deferred 'dinkster-pack apply' performs the same fetch-and-derive.
    The workflow never carries authority: namespace claims come from the
    acquired manifests, never from workflow JSON, and a stamp whose
    pinned bytes are some other pack's refuses as mislabeled. Stamp
    entries WITHOUT a digest pin were unpinned at save time and refuse
    loudly (--skip-unpinned proceeds without them); recorded bytes that
    are unavailable and un-refetchable refuse loudly too - newer bytes
    are NEVER silently substituted."""
    installer = _installer(args)
    path = Path(args.workflow_file)
    if not path.is_file():
        raise InstallError(f"no workflow file at {path}")
    stamped_dinkster, stamped_packs = _environment_stamp(read_text(path))
    if stamped_dinkster and stamped_dinkster != dinkster_version:
        print(
            f"note: workflow was stamped by dinkster {stamped_dinkster}; this is "
            f"dinkster {dinkster_version} (advisory)"
        )
    unpinned = sorted(pid for pid, f in stamped_packs.items() if "artifactDigest" not in f)
    if unpinned:
        if not args.skip_unpinned:
            raise InstallError(
                f"the stamp records no digest pin for: {', '.join(unpinned)}; "
                f"these were unpinned when the workflow was saved and cannot "
                f"be reproduced exactly - re-run with --skip-unpinned to "
                f"reproduce the pinned packs without them"
            )
        for pack_id in unpinned:
            print(f"skipping {pack_id}: stamped without a digest pin (--skip-unpinned)")
    provisional: list[LockedPack] = []
    for pack_id, fields in sorted(stamped_packs.items()):
        digest = fields.get("artifactDigest")
        if digest is None:
            continue
        problem = validate_artifact_digest(digest)
        if problem is not None:
            raise InstallError(f"stamped digest for pack {pack_id!r} {problem}")
        name = canonical_name(pack_id)
        provisional.append(
            LockedPack(
                pack=name,
                version=fields.get("version", LOCAL_VERSION),
                artifact_digest=digest,
                publisher=fields.get("publisher", LOCAL_PUBLISHER),
                # The pack name itself is always a claim; the FULL claim
                # set is derived from the acquired manifest at apply -
                # workflow JSON never gets to claim namespaces.
                claims=(name,),
                source=fields.get("source", ""),
            )
        )
    if not provisional:
        raise InstallError("the environment stamp pins no packs; nothing to reproduce")
    require_development_sources(Lockfile.of(provisional))
    missing = [entry for entry in provisional if not installer.artifact_available(entry)]
    stuck = sorted(entry.pack for entry in missing if not installer.acquirable(entry))
    if stuck:
        raise InstallError(
            f"recorded bytes are not available locally for: {', '.join(stuck)}, "
            f"and their stamped development provenance cannot be re-fetched - "
            f"stage those artifacts first; "
            f"newer bytes are never silently substituted"
        )
    target = Lockfile.of(provisional)
    # Acquisition is part of the reviewed plan: fetch happens only after
    # confirmation, and apply admits only bytes that hash to the recorded
    # digest - never a silent substitution.
    for entry in missing:
        print(
            f"acquire {entry.pack} from {entry.source} "
            f"(must hash to {entry.artifact_digest[:19]}...)"
        )
    current = installer.current_lockfile()
    steps = plan(current if current is not None else Lockfile(), target)
    venvs = not args.no_venv
    hosting = installer.hosting_topology(target)
    hosting_groups = hosting.groups if venvs else ()
    hosting_in_process = hosting.in_process
    hosting_runtime_pins = installer.serving_runtime_pins() if hosting_in_process else {}
    topology_change = (
        hosting_groups != installer.current_groups()
        or hosting_in_process != installer.current_in_process()
        or hosting_runtime_pins != installer.current_runtime_pins()
    )
    if steps.empty and not topology_change:
        print("nothing to do; the installation already matches")
        return
    _print_plan(installer, steps, venvs=venvs)
    print(
        "environment stamps pin pack bytes, not python dists; venvs resolve "
        "manifest ranges fresh (snapshot restore is the exact-pin path); "
        "claims are derived from each pack's manifest and validated before "
        "activation"
    )
    if args.plan_file:
        record = PlanRecord(
            target=target,
            base=current.record_digest() if current is not None else None,
            venvs=venvs,
            accelerator=installer.accelerator,
            acquire=True,
            derive_claims=True,
            allow_doctor_findings=args.allow_doctor_findings,
            venv_groups=hosting_groups or None,
            in_process=hosting_in_process,
            runtime_pins=tuple(sorted(hosting_runtime_pins.items())),
        )
        plan_path = Path(args.plan_file)
        plan_path.write_text(record.record_json() + "\n")
        print(f"plan written to {plan_path}; apply with: dinkster-pack apply {plan_path}")
        return
    if not _confirmed(args):
        print("plan not applied; nothing changed")
        return
    for entry in missing:
        installer.acquire(entry)
        print(f"acquired {entry.pack}: digest verified")
    number, _ = installer.apply(
        _claims_from_manifests(installer, target),
        venvs=venvs,
        allow_doctor_findings=args.allow_doctor_findings,
        hosting_groups=hosting_groups,
        hosting_in_process=hosting_in_process,
        hosting_runtime_pins=hosting_runtime_pins,
    )
    print(f"activated snapshot {number}")


def _cmd_search(args: argparse.Namespace) -> None:
    """Browse ONE registry's pack index. Discovery only: installing what
    a row names still goes through resolve + digest verification."""
    registry = select_registry(_registry_config(args), args.registry)
    page = browse_packs(registry, query=args.query, limit=args.limit, cursor=args.cursor)
    if not page.packs:
        what = f"match {args.query!r}" if args.query else "are published"
        print(f"no packs {what} on {registry.label}")
        return
    for entry in page.packs:
        print(f"{entry.pack}@{entry.latest_version}  publisher {entry.publisher}")
    if page.cursor:
        print(f"more results: rerun with --cursor {page.cursor}")


def _cmd_templates(args: argparse.Namespace) -> None:
    """Browse ONE registry's template catalog: starter workflows from
    each pack's latest release, before anything is installed."""
    registry = select_registry(_registry_config(args), args.registry)
    page = browse_templates(
        registry,
        query=args.query,
        tag=args.tag,
        pack=args.pack,
        limit=args.limit,
        cursor=args.cursor,
    )
    if not page.templates:
        print(f"no templates match on {registry.label}")
        return
    for entry in page.templates:
        tags = f"  [{', '.join(entry.tags)}]" if entry.tags else ""
        description = f"  - {entry.description}" if entry.description else ""
        print(
            f"{entry.pack}/{entry.id}  {entry.name} "
            f"({entry.pack}@{entry.version}){tags}{description}"
        )
    if page.cursor:
        print(f"more results: rerun with --cursor {page.cursor}")


def _cmd_status(args: argparse.Namespace) -> None:
    installer = _installer(args)
    number = installer.current_number()
    if number is None:
        print("nothing installed")
        return
    print(f"current snapshot: {number} (history: {list(installer.generation_numbers())})")
    for entry in installer.lockfile_of(number).packs:
        print(f"  {entry.pack} {entry.version} {entry.artifact_digest[:19]} [{entry.source}]")


def _cmd_rollback(args: argparse.Namespace) -> None:
    installer = _installer(args)
    current = installer.current_number()
    if current is None:
        raise InstallError("nothing is installed; nothing to restore")
    previous = [n for n in installer.generation_numbers() if n < current]
    if not previous:
        raise InstallError("no earlier snapshot exists to restore")
    previous_number = previous[-1]
    _finish(
        args,
        installer,
        installer.lockfile_of(previous_number),
        hosting_groups=installer.generation_groups(previous_number),
        hosting_in_process=installer.generation_in_process(previous_number),
        hosting_runtime_pins=installer.generation_runtime_pins(previous_number),
        generation_topology=True,
    )


def _cmd_gc(args: argparse.Namespace) -> None:
    installer = _installer(args)
    candidates = installer.gc_candidates()
    if installer.shared_store is not None:
        print(
            f"shared store: {installer.shared_store} "
            f"(references counted across every registered install root)"
        )
    if not candidates:
        print("0 unreferenced item(s) removed")
        return
    for item in candidates:
        print(f"would remove: {item}")
    if not _confirmed(args):
        print("nothing removed")
        return
    removed = installer.gc()
    print(f"{len(removed)} unreferenced item(s) removed")


def _cmd_archive(args: argparse.Namespace) -> None:
    print(build_pack_archive(args.pack_root, args.output))


def _cmd_security_status(args: argparse.Namespace) -> None:
    from .security_repair import generation_security_status

    print(json.dumps(generation_security_status(args.generation, args.pack), sort_keys=True))


def _cmd_plan_security_repair(args: argparse.Namespace) -> None:
    from dinkster_security.host import SecurityHost

    from .security_repair import plan_security_repair

    security = SecurityHost(args.generation.parent.parent)
    security.refresh()
    print(
        json.dumps(
            plan_security_repair(
                args.generation,
                args.pack,
                _registry_config(args),
                index=StaticPackIndex(read_only=True),
                security=security,
                accelerator=args.accelerator,
            ),
            sort_keys=True,
        )
    )


def _cmd_plan_registry_sources(args: argparse.Namespace) -> None:
    validate_manifest = importlib.import_module(
        "dinkster_supervisor.environment_artifacts"
    ).validate_manifest

    errors: list[str] = []
    try:
        engine = validate_manifest(
            read_bytes(args.engine_manifest),
            args.engine_release,
            None,
            allow_source=args.installed_lock is not None,
        )
    except (OSError, ValueError) as exc:
        if not args.collect_errors or args.engine_version is None:
            raise InstallError(f"target engine metadata refused: {exc}") from exc
        errors.append(f"target engine metadata refused: {exc}")
        engine = {"version": args.engine_version}
    artifacts = importlib.import_module("dinkster_supervisor.environment_artifacts")
    from packaging.markers import default_environment
    from packaging.utils import parse_wheel_filename

    engine_packages = (
        artifacts.engine_package_versions(engine, args.variant)
        if "artifacts" in engine or engine.get("source") == "git"
        else {}
    )
    if args.installed_lock is not None:
        installed_wheels = args.installed_lock.parent / "installed-wheels.json"
        if installed_wheels.is_file():
            try:
                rows = json.loads(read_bytes(installed_wheels))["wheels"]
                engine_packages = {
                    str(parse_wheel_filename(row["filename"])[0]): str(
                        parse_wheel_filename(row["filename"])[1]
                    )
                    for row in rows
                }
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise InstallError(f"target engine wheel identities cannot be read: {exc}") from exc
    markers = cast("dict[str, str]", dict(default_environment()))
    if args.installed_lock is not None:
        base_path = args.installed_lock.parent / "base-manifest.json"
        if base_path.is_file():
            try:
                base = validate_manifest(read_bytes(base_path), args.base_id, args.variant)
                python = cast("str", base["python"])
                markers.update(
                    python_full_version=python,
                    python_version=".".join(python.split(".")[:2]),
                    implementation_version=python,
                )
            except (OSError, ValueError) as exc:
                raise InstallError(f"target interpreter metadata refused: {exc}") from exc
    skipped: list[str] = []
    defaults = engine.get("defaultPacks")
    if args.installed_lock is None and (not isinstance(defaults, dict) or not defaults):
        raise InstallError("target engine has no default pack declaration")
    config = _registry_config(args)
    selector = args.registry or ("" if config.registries else "https://registry.dinkster.org")
    index = StaticPackIndex(args.index_snapshot, offline=args.offline, read_only=True)
    installed = Lockfile()
    if args.installed_lock is not None:
        try:
            installed = Lockfile.from_record_json(read_text(args.installed_lock, encoding="utf-8"))
        except (InstallError, OSError, ValueError) as exc:
            if not args.collect_errors:
                raise InstallError(f"installed sources cannot be read: {exc}") from exc
            errors.append(f"installed sources cannot be read: {exc}")
        try:
            sources, locks = plan_registry_changes(
                config,
                installed,
                selections=tuple(args.add),
                updates=tuple(args.update) if args.update is not None else None,
                engine_version=cast("str", engine["version"]),
                engine_packages=engine_packages,
                markers=markers,
                skipped=skipped,
                variant=args.variant,
                base_id=args.base_id,
                selected=select_registry(config, args.registry) if args.registry else None,
                index=index,
                errors=errors if args.collect_errors else None,
            )
        except InstallError as exc:
            if not args.collect_errors:
                raise
            errors.append(str(exc))
            sources, locks = installed, ()
    else:
        if args.add or args.update is not None:
            raise InstallError("pack changes require --installed-lock")
        sources, locks = plan_registry_sources(
            config,
            select_registry(config, selector),
            cast("dict[str, str]", defaults),
            engine_version=cast("str", engine["version"]),
            engine_packages=engine_packages,
            markers=markers,
            skipped=skipped,
            variant=args.variant,
            base_id=args.base_id,
            index=index,
        )
    payloads = {
        (wheel.sha256, wheel.filename): wheel.size
        for lock in locks
        for package in lock.packages
        for wheel in package.wheels
    }
    source_wheels: dict[str, object] = {}
    selected_registry = select_registry(config, args.registry) if args.registry else None
    for entry in sources.packs:
        if entry in installed.packs and entry.pack not in {lock.pack for lock in locks}:
            continue
        registry = config.registry_for(entry, selected_registry)
        wheel, identity = static_release_wheel(
            registry, static_pack_release(registry, entry.pack, entry.version, index=index)
        )
        if identity != entry.artifact_digest:
            raise InstallError(f"{entry.pack}: published source identity changed")
        source_wheels[entry.pack] = {
            "filename": wheel.filename,
            "size": wheel.size,
            "sha256": wheel.sha256,
            "url": wheel.url,
        }
    print(
        json.dumps(
            {
                "engineVersion": engine["version"],
                "engineRelease": args.engine_release,
                "variant": args.variant,
                "baseId": args.base_id,
                "sources": json.loads(sources.record_json()),
                "previousSources": json.loads(installed.record_json())
                if args.installed_lock is not None
                else {"packs": []},
                "sourceWheels": source_wheels,
                "securityRegistries": {
                    entry.source: config.registry_for(entry, selected_registry).endpoint
                    if entry.source == "registry" or entry.source.startswith("registry:")
                    else entry.source
                    for entry in sources.packs
                },
                "dependencyLocks": {
                    lock.execution_id: json.loads(lock.to_json()) for lock in locks
                },
                "skippedPackVersions": skipped,
                "errors": errors,
                "maximumPackPayloadBytes": sum(payloads.values()),
                "plan": skipped
                + [
                    (
                        f"select {entry.pack}@{entry.version} from {entry.source} "
                        f"({entry.artifact_digest}) using its published {args.variant} lock"
                        if entry.pack in {lock.pack for lock in locks}
                        else f"retain {entry.pack}@{entry.version} from {entry.source} "
                        f"({entry.artifact_digest}) with its existing dependency lock"
                    )
                    for entry in sources.packs
                ],
            },
            sort_keys=True,
        )
    )


def _cmd_prepare_registry_sources(args: argparse.Namespace) -> None:
    from dinkster_workers.pack_lock import GenerationPackages

    generation = GenerationPackages.inspect(Path(sys.executable))
    skipped: list[str] = []
    config = _registry_config(args)
    if args.installed_lock and args.allow_missing:
        raise InstallError("--allow-missing is only valid for fresh pack selection")
    if args.retain_sources and not args.installed_lock:
        raise InstallError("--retain-sources requires an installed snapshot source lock")
    if args.add and not (args.installed_lock and args.retain_sources):
        raise InstallError("--add requires --installed-lock and --retain-sources")
    if args.installed_lock and args.installed_lock.resolve() == args.catalog_lock.resolve():
        raise InstallError("candidate source lock must differ from --installed-lock")
    minimums: dict[str, str] = {}
    for spec in args.minimum:
        parsed = parse_registry_spec(spec)
        if parsed is None:
            raise InstallError(f"invalid minimum {spec!r}; expected PACK@VERSION")
        pack, minimum = parsed
        if pack in minimums:
            raise InstallError(f"duplicate minimum for {pack}")
        minimums[pack] = minimum
    try:
        index = StaticPackIndex(args.index_snapshot)
        if args.installed_lock:
            installed = Lockfile.from_record_json(read_text(args.installed_lock, encoding="utf-8"))
            if args.add:
                selections: dict[str, str] = {}
                installed_by_name = {entry.pack: entry for entry in installed.packs}
                for raw in args.add:
                    parsed = parse_registry_spec(raw)
                    if parsed is None or raw != f"{parsed[0]}@{parsed[1]}":
                        raise InstallError("--add requires canonical PACK@VERSION selections")
                    pack, version = parsed
                    if pack in selections:
                        raise InstallError(f"{pack}: --add requires a distinct pack")
                    selections[pack] = version
                entries = [entry for entry in installed.packs if entry.pack not in selections]
                args.artifacts.mkdir(parents=True, exist_ok=True)
                for pack, version in selections.items():
                    previous = installed_by_name.get(pack)
                    registry = (
                        config.registry_for(previous)
                        if previous is not None
                        and previous.source.startswith("registry:")
                        and not args.registry
                        else select_registry(config, args.registry)
                    )
                    fetch = routing_registry_fetcher(config, registry, index=index)
                    selected = resolve_release(
                        registry,
                        pack,
                        version,
                        engine_version=dinkster_version,
                        engine_packages=generation.versions,
                        markers=generation.markers,
                        index=index,
                    )
                    cached = pack_archive_path(
                        args.artifacts,
                        selected.artifact_digest,
                        label=pack_label(selected.pack, selected.version),
                    )
                    if not cached.exists():
                        cached.parent.mkdir(parents=True, exist_ok=True)
                        cached.write_bytes(fetch(selected))
                    entry = registry_source_lock(
                        selected,
                        cached,
                        engine_version=generation.versions.get("dinkster-api", dinkster_version),
                    )
                    entries.append(entry)
                lock = Lockfile.of(entries)
            else:
                lock = prepare_registry_update_sources(
                    config,
                    installed,
                    args.artifacts.resolve(),
                    engine_version=dinkster_version,
                    engine_packages=generation.versions,
                    markers=generation.markers,
                    skipped=skipped,
                    variant=args.variant,
                    base_id=args.base_id,
                    selected=select_registry(config, args.registry) if args.registry else None,
                    index=index,
                )
            if args.retain_sources:
                args.artifacts.mkdir(parents=True, exist_ok=True)
                fetch = routing_registry_fetcher(
                    config,
                    select_registry(config, args.registry) if args.registry else None,
                    index=index,
                )
                for entry in lock.packs:
                    cached = pack_archive_path(
                        args.artifacts,
                        entry.artifact_digest,
                        label=pack_label(entry.pack, entry.version),
                    )
                    if not cached.exists():
                        cached.parent.mkdir(parents=True, exist_ok=True)
                        retained = args.installed_lock.parent / "pack-sources" / entry.pack
                        retained_wheel = retained.parent / f"{entry.pack}.whl"
                        if retained_wheel.is_file():
                            cached.write_bytes(read_bytes(retained_wheel))
                        elif entry.source == "registry" or entry.source.startswith("registry:"):
                            cached.write_bytes(fetch(entry))
                        else:
                            actual = build_artifact(retained, cached)
                            if actual != entry.artifact_digest:
                                raise InstallError(f"{entry.pack}: retained source digest differs")
                from .generation_packs import stage_generation_packs

                with tempfile.TemporaryDirectory(
                    prefix="dinkster-retained-admission-"
                ) as directory:
                    stage_generation_packs(
                        Path(directory),
                        lock,
                        {
                            entry.pack: pack_archive_path(args.artifacts, entry.artifact_digest)
                            for entry in lock.packs
                        },
                    )
            unavailable: dict[str, str] = {}
        else:
            selector = args.registry or (
                "" if config.registries else "https://registry.dinkster.org"
            )
            registry = select_registry(config, selector)
            lock, unavailable = prepare_registry_sources(
                registry,
                minimums if args.minimum else default_pack_minimums(),
                args.artifacts.resolve(),
                engine_version=dinkster_version,
                engine_packages=generation.versions,
                markers=generation.markers,
                skipped=skipped,
                variant=args.variant,
                base_id=args.base_id,
                allow_missing=args.allow_missing,
                index=index,
            )
        args.catalog_lock.parent.mkdir(parents=True, exist_ok=True)
        args.catalog_lock.write_text(lock.record_json() + "\n", encoding="utf-8", newline="\n")
    except OSError as exc:
        raise InstallError(f"registry source preparation failed: {exc}") from exc
    print(
        json.dumps(
            {
                "engineVersion": dinkster_version,
                "catalogLock": str(args.catalog_lock.resolve()),
                "artifacts": str(args.artifacts.resolve()),
                "packs": [entry.pack for entry in lock.packs],
                "unavailable": unavailable,
                "skippedPackVersions": skipped,
            }
        )
    )


def _cmd_prepare_registry_locks(args: argparse.Namespace) -> None:
    config = _registry_config(args)
    try:
        sources = Lockfile.from_record_json(read_text(args.catalog_lock, encoding="utf-8"))
        if args.pack:
            requested = set(args.pack)
            if len(requested) != len(args.pack):
                raise InstallError("dependency lock selection must not repeat a pack")
            available = {entry.pack for entry in sources.packs}
            if missing := requested - available:
                raise InstallError(
                    f"dependency lock selection is absent: {', '.join(sorted(missing))}"
                )
            sources = Lockfile.of([entry for entry in sources.packs if entry.pack in requested])
        if args.registry_only:
            if args.pack and any(
                entry.source != "registry" and not entry.source.startswith("registry:")
                for entry in sources.packs
            ):
                raise InstallError("selected dependency locks require registry provenance")
            sources = Lockfile.of(
                [
                    entry
                    for entry in sources.packs
                    if entry.source == "registry" or entry.source.startswith("registry:")
                ]
            )
        paths = prepare_registry_pack_locks(
            config,
            sources,
            args.output.resolve(),
            variant=args.variant,
            base_id=args.base_id,
            selected=select_registry(config, args.registry) if args.registry else None,
            index=StaticPackIndex(args.index_snapshot, offline=args.offline),
        )
    except OSError as exc:
        raise InstallError(f"published dependency lock preparation failed: {exc}") from exc
    print(json.dumps({"locks": [str(path) for path in paths]}))


def _prepared_pack_specs(args: argparse.Namespace) -> Iterator[PackSpec]:
    from .compose import default_pack_specs
    from .serve import _default_pack_venv_root, _prepare_default_pack, _with_remote_config
    from .services import resolve_services

    specs = default_pack_specs() if args.defaults else _installer(args).packs_for_serving()
    if args.defaults and specs:
        print("development: checkout defaults are not reproducible from dependency ranges")
    default_count = len(specs)
    services_name = os.environ.get("DINKSTER_SERVICES")
    for index, spec in enumerate(specs):
        if args.defaults and "dinkster-nodes-remote" in (spec.packs or {}):
            spec = _with_remote_config(
                spec,
                services=resolve_services(
                    "production" if services_name is None else services_name,
                    catalog_base=(
                        args.remote_catalog_base
                        if args.remote_catalog_base is not None
                        else os.environ.get(
                            "DINKSTER_REMOTE_CATALOG_BASE", "" if services_name is None else None
                        )
                    ),
                    gateway_base=(
                        args.remote_gateway_base
                        if args.remote_gateway_base is not None
                        else os.environ.get("DINKSTER_REMOTE_GATEWAY_BASE")
                    ),
                ),
            )
        if args.defaults and index < default_count and not spec.in_process:
            spec = _prepare_default_pack(
                spec,
                venv_root=_default_pack_venv_root(args.library_root),
                accelerator=resolve_accelerator(args.accelerator),
                development=True,
            )
        yield spec


def _cmd_doctor(args: argparse.Namespace) -> None:
    failed = False
    for spec in _prepared_pack_specs(args):
        report = diagnose(spec.manifest, interpreter=spec.python, environment=spec.env)
        print(render_text(report))
        failed |= not report.ok
    if failed:
        raise InstallError("doctor reported unhealthy packs; repair findings and retry")


def _cmd_prepare_inference(args: argparse.Namespace) -> None:
    from .generation_packs import prepare_inference_process

    prepare_inference_process(
        args.generation,
        in_process_packs=tuple(args.in_process_pack),
        isolated_inference_packs=tuple(args.isolated_inference_pack),
        local_build=args.local_build,
        source_generation=args.source_generation,
        wheel_store=args.wheel_store,
        uv_cache=args.uv_cache,
        uv=args.uv,
        offline=not args.online,
    )
    _print_inference_admission(json.loads(read_text(args.generation / "inference-process.json")))


def _print_inference_admission(admission: Mapping[str, object]) -> None:
    members = cast("list[str]", admission["members"])
    print("Shared inference members: " + (", ".join(members) or "none"))
    unsandboxed = cast("list[str]", admission.get("unsandboxedMembers", []))
    if unsandboxed:
        print("Shared inference members without pack sandboxing: " + ", ".join(unsandboxed))
    for refusal in cast("dict[str, dict[str, str]]", admission.get("refusals", {})).values():
        print(refusal["reason"])


def _cmd_prepare_catalogs(args: argparse.Namespace) -> None:
    if args.generation is not None:
        from .generation_packs import generation_pack_specs

        if args.defaults or args.root:
            raise InstallError("--generation cannot be combined with --defaults or --root")
        if any((args.generation / name).exists() for name in ("build.json", "generation.json")):
            raise InstallError("catalog preparation requires an unsealed snapshot")
        generation_python = args.generation / (
            "python/python.exe" if os.name == "nt" else "python/bin/python3"
        )
        specs = tuple(
            replace(spec, python=str(generation_python)) if spec.in_process else spec
            for spec in generation_pack_specs(args.generation, tuple(args.in_process_pack))
        )
    else:
        if args.in_process_pack:
            raise InstallError("--in-process-pack requires --generation")
        specs = _prepared_pack_specs(args)
    failed = False
    for spec in specs:
        if args.generation is not None and not spec.require_catalog:
            continue
        report = prepare_catalog(
            spec.manifest, part=spec.part, interpreter=spec.python, environment=spec.env
        )
        if report.ok:
            print(f"Prepared runtime catalog: {report.pack_name} ({len(report.node_types)} nodes)")
        else:
            print(render_text(report), file=sys.stderr)
            failed = True
    if failed:
        raise InstallError("runtime catalog preparation failed; repair findings and retry")


def _cmd_pack_metadata(args: argparse.Namespace) -> None:
    from .generation_packs import generation_pack_metadata

    try:
        packs = generation_pack_metadata(args.generation)
    except (OSError, ValueError) as exc:
        raise InstallError(f"installed pack metadata unavailable: {exc}") from exc
    json.dump({"packs": packs}, sys.stdout)


def _cmd_catalog_nodes(args: argparse.Namespace) -> None:
    """Print the node entries a sealed snapshot's catalogs can supply, without composing."""
    from dinkster_registry import Lockfile
    from dinkster_schema import NodeSchema, schema_signature, schema_to_wire
    from dinkster_workers.catalog import read_catalog

    from .generation_packs import generation_pack_specs

    lock = Lockfile.from_record_json(read_text(args.generation / "dinkster.lock", encoding="utf-8"))
    schemas: dict[str, NodeSchema] = {}
    owners: dict[str, tuple[str, tuple[str, ...]]] = {}
    for spec in generation_pack_specs(args.generation):
        if not spec.require_catalog:
            continue
        manifest = load_manifest(spec.manifest, part=spec.part)
        catalog = read_catalog(manifest)
        if catalog is None:
            continue
        for node_type, schema in catalog.schemas.items():
            schemas[node_type] = schema
            pack = spec.attribute(node_type) if spec.attribute is not None else manifest.name
            owners[node_type] = (pack, tuple((catalog.body_arms or {}).get(node_type, ())))
    nodes = {
        node_type: {
            **{
                key: value
                for key, value in schema_to_wire(schema, replacement_schemas=schemas).items()
                if key != "replacements"
            },
            "pack": owners[node_type][0],
            "executionArms": list(owners[node_type][1]),
            "signature": schema_signature(schema),
        }
        for node_type, schema in schemas.items()
    }
    json.dump({"packs": sorted(entry.pack for entry in lock.packs), "nodes": nodes}, sys.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="dinkster-pack",
        description="Manage a Dinkster environment (snapshots of installed packs)",
    )
    parser.add_argument(
        "--root",
        default=os.environ.get("DINKSTER_INSTALL_ROOT", ""),
        metavar="PATH",
        help="install root directory (default: $DINKSTER_INSTALL_ROOT)",
    )
    parser.add_argument(
        "--shared-store",
        default=os.environ.get("DINKSTER_SHARED_STORE", ""),
        metavar="PATH",
        help="shared content store several install roots reference for "
        "artifacts/store/venvs (default: $DINKSTER_SHARED_STORE). Recorded in "
        "the root on first use, so later invocations - and dinkster-serve - "
        "need no flag; pointing an existing root at a DIFFERENT store is "
        "refused (that is a migration, not a flag)",
    )
    parser.add_argument(
        "--workspace-package",
        action="append",
        default=[],
        metavar="DIR",
        help="local dinkster package directory to install into pack venvs instead "
        "of resolving from the index (dev workspaces; repeatable)",
    )
    parser.add_argument(
        "--accelerator",
        choices=("auto", *KNOWN_ACCELERATORS),
        default="auto",
        help="accelerator to provision pack venvs for (selects each pack's "
        "[pack.extra-requires] list); auto consults $DINKSTER_ACCELERATOR then "
        "host detection (default: auto)",
    )
    parser.add_argument(
        "--registry",
        default=os.environ.get("DINKSTER_REGISTRY", ""),
        metavar="NAME_OR_URL",
        help="the registry for pack@version resolution and artifact "
        "downloads: a name from the registries config, or an http(s) "
        "endpoint URL (default: $DINKSTER_REGISTRY; URL auth token, if any, "
        "from $DINKSTER_REGISTRY_TOKEN)",
    )
    parser.add_argument(
        "--registries",
        default=os.environ.get("DINKSTER_REGISTRIES", ""),
        metavar="FILE",
        help="named-registries config (TOML: [registries.<name>] with "
        "endpoint, optional token-env and default; default: "
        "$DINKSTER_REGISTRIES, else <root>/registries.toml when present)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    archive = commands.add_parser(
        "archive",
        help="build a deterministic registry-compatible pack wheel",
    )
    archive.add_argument("pack_root", metavar="PACK_ROOT", help="pack directory to archive")
    archive.add_argument("--output", required=True, metavar="WHEEL_OR_DIR", help="wheel output")
    archive.set_defaults(handler=_cmd_archive)

    security_status = commands.add_parser(
        "security-status", help="inspect cached security evidence for a sealed snapshot"
    )
    security_status.add_argument("--generation", type=Path, required=True, metavar="SNAPSHOT")
    security_status.add_argument("--pack", help="show details for one installed pack")
    security_status.set_defaults(handler=_cmd_security_status)

    repair = commands.add_parser(
        "plan-security-repair",
        help="compute an approval-required repair without acquiring payloads",
    )
    repair.add_argument("--generation", type=Path, required=True, metavar="SNAPSHOT")
    repair_target = repair.add_mutually_exclusive_group(required=True)
    repair_target.add_argument("--pack")
    repair_target.add_argument(
        "--all", action="store_true", help="plan one joint repair for all flagged packs"
    )
    repair.set_defaults(handler=_cmd_plan_security_repair)

    source_plan = commands.add_parser(
        "plan-registry-sources",
        help="inspect target-release default packs and locks without acquiring archives",
    )
    source_plan.add_argument("--engine-manifest", type=Path, required=True)
    source_plan.add_argument("--engine-release", required=True)
    source_plan.add_argument("--engine-version", help="recorded version for diagnostic collection")
    source_plan.add_argument("--variant", required=True)
    source_plan.add_argument("--base-id", required=True)
    source_plan.add_argument("--index-snapshot", type=Path)
    source_plan.add_argument("--offline", action="store_true")
    source_plan.add_argument("--installed-lock", type=Path)
    source_plan.add_argument("--collect-errors", action="store_true")
    source_plan.add_argument("--add", action="append", default=[], metavar="PACK@VERSION")
    source_plan.add_argument(
        "--update", nargs="*", metavar="PACK", help="update selected registry packs; default: all"
    )
    source_plan.set_defaults(handler=_cmd_plan_registry_sources)

    sources = commands.add_parser(
        "prepare-registry-sources",
        help="resolve compatible pack archives without creating a snapshot",
    )
    sources.add_argument("--catalog-lock", type=Path, required=True)
    sources.add_argument("--artifacts", type=Path, required=True)
    sources.add_argument("--variant")
    sources.add_argument("--base-id")
    sources.add_argument(
        "--index-snapshot",
        type=Path,
        help="operation-owned scratch directory shared with dependency lock preparation",
    )
    selection = sources.add_mutually_exclusive_group()
    selection.add_argument(
        "--minimum",
        action="append",
        default=[],
        metavar="PACK@VERSION",
        help="default: official set",
    )
    selection.add_argument(
        "--installed-lock", type=Path, help="re-resolve installed official packs, retaining others"
    )
    sources.add_argument(
        "--allow-missing", action="store_true", help="report unavailable fresh defaults"
    )
    sources.add_argument(
        "--retain-sources",
        action="store_true",
        help="cache unchanged sources from the installed snapshot's pack-sources tree",
    )
    sources.add_argument(
        "--add",
        action="append",
        default=[],
        metavar="PACK@VERSION",
        help="add or replace an exact registry pack without re-resolving other installed sources",
    )
    sources.set_defaults(handler=_cmd_prepare_registry_sources)

    locks = commands.add_parser(
        "prepare-registry-locks",
        help="acquire published dependency locks for exact selected sources and base",
    )
    locks.add_argument("--catalog-lock", type=Path, required=True)
    locks.add_argument("--output", type=Path, required=True)
    locks.add_argument("--variant", required=True)
    locks.add_argument("--base-id", required=True)
    locks.add_argument(
        "--offline", action="store_true", help="use only cached index and published lock metadata"
    )
    locks.add_argument(
        "--index-snapshot",
        type=Path,
        help="reuse this operation's source-selection static index snapshot",
    )
    locks.add_argument(
        "--pack",
        action="append",
        default=[],
        metavar="PACK",
        help="acquire only this selected source's dependency lock; repeat for multiple packs",
    )
    locks.add_argument(
        "--registry-only",
        action="store_true",
        help="leave non-registry dependency locks to the retained snapshot",
    )
    locks.set_defaults(handler=_cmd_prepare_registry_locks)

    inference = commands.add_parser(
        "prepare-inference", help="record inference membership in an unsealed snapshot"
    )
    inference.add_argument("--generation", type=Path, required=True, metavar="SNAPSHOT")
    inference.add_argument("--in-process-pack", action="append", default=[])
    inference.add_argument("--isolated-inference-pack", action="append", default=[])
    inference.add_argument("--local-build", action="store_true")
    inference.add_argument("--source-generation", type=Path, metavar="SOURCE_SNAPSHOT")
    inference.add_argument("--wheel-store", type=Path)
    inference.add_argument("--uv-cache", type=Path)
    inference.add_argument("--uv", default="uv")
    inference.add_argument("--online", action="store_true")
    inference.set_defaults(handler=_cmd_prepare_inference)

    for name, help_text, handler in (
        ("doctor", "lint installed packs and refresh schema catalogs", _cmd_doctor),
        (
            "prepare-catalogs",
            "prepare runtime catalogs for trusted installed packs",
            _cmd_prepare_catalogs,
        ),
    ):
        check = commands.add_parser(name, help=help_text)
        check.add_argument(
            "--defaults", action="store_true", help="use the installed default suite"
        )
        check.add_argument(
            "--library-root",
            default=default_library_root(Path(".")),
            metavar="PATH",
            help="serving library root used for default-pack interpreters",
        )
        check.add_argument(
            "--remote-catalog-base", help="remote catalog URL, as used by dinkster-serve"
        )
        check.add_argument(
            "--remote-gateway-base", help="remote gateway URL, as used by dinkster-serve"
        )
        if name == "prepare-catalogs":
            check.add_argument(
                "--generation",
                type=Path,
                metavar="SNAPSHOT",
                help="prepare only this unsealed engine snapshot",
            )
            check.add_argument("--in-process-pack", action="append", default=[])
        check.set_defaults(handler=handler)

    catalog_nodes = commands.add_parser(
        "catalog-nodes", help="print the node entries a sealed snapshot's catalogs supply"
    )
    catalog_nodes.add_argument("--generation", type=Path, required=True, metavar="SNAPSHOT")
    catalog_nodes.set_defaults(handler=_cmd_catalog_nodes)

    pack_metadata = commands.add_parser(
        "pack-metadata", help="print installed pack identity and declared network origins"
    )
    pack_metadata.add_argument("--generation", type=Path, required=True, metavar="SNAPSHOT")
    pack_metadata.set_defaults(handler=_cmd_pack_metadata)

    def add_plan_apply_arguments(command: argparse.ArgumentParser) -> None:
        """Every mutating command carries the plan/apply controls."""
        command.add_argument("--no-venv", action="store_true", help="skip venv provisioning")
        command.add_argument(
            "--allow-doctor-findings",
            action="store_true",
            help="warn instead of refusing when staged local/git packs fail doctor",
        )
        command.add_argument(
            "--yes",
            "-y",
            action="store_true",
            help="apply the printed plan without asking (the noninteractive opt-in)",
        )
        command.add_argument(
            "--plan",
            dest="plan_file",
            metavar="FILE",
            default="",
            help="write the plan to FILE and exit without applying; "
            "execute it later with 'dinkster-pack apply FILE'",
        )

    install = commands.add_parser("install", help="install packs as a new snapshot")
    install.add_argument(
        "packs",
        nargs="+",
        metavar="SOURCE",
        help="pack directory, manifest path, git+<url>[@<ref>], or "
        "pack@version resolved from the --registry/default registry "
        "(a local directory named like a spec: prefix with ./)",
    )
    add_plan_apply_arguments(install)
    install.set_defaults(handler=_cmd_install)

    update = commands.add_parser(
        "update",
        help="re-resolve installed packs from their recorded provenance "
        "(git: default branch head; local: the source directory)",
    )
    update.add_argument("packs", nargs="*", metavar="NAME", help="only these packs (default: all)")
    add_plan_apply_arguments(update)
    update.set_defaults(handler=_cmd_update)

    publish = commands.add_parser(
        "publish",
        help="doctor, upload, and submit a pack to one registry",
    )
    publish.add_argument("pack", metavar="PACK_DIR_OR_MANIFEST")
    publish.add_argument("--version", required=True, metavar="X.Y.Z")
    publish.add_argument(
        "--locks", type=Path, help="Publish-time per-base lock map; registry admission validates it"
    )
    publish.add_argument(
        "--no-preflight",
        action="store_true",
        help="skip the local doctor run (registry admission remains authoritative)",
    )
    publish.set_defaults(handler=_cmd_publish)

    remove = commands.add_parser("remove", help="remove installed packs as a new snapshot")
    remove.add_argument("packs", nargs="+", metavar="NAME", help="installed pack name")
    add_plan_apply_arguments(remove)
    remove.set_defaults(handler=_cmd_remove)

    apply_cmd = commands.add_parser(
        "apply",
        help="execute a plan file written by --plan; rejected if the "
        "installation changed since the plan was computed",
    )
    apply_cmd.add_argument("plan_file", metavar="FILE", help="plan file from --plan")
    apply_cmd.set_defaults(handler=_cmd_apply)

    snapshot = commands.add_parser(
        "snapshot",
        help="capture the environment (lockfile + per-venv dependency "
        "freezes + host scope) to a file; read-only",
    )
    snapshot.add_argument("out", metavar="FILE", help="where to write the snapshot")
    snapshot.add_argument(
        "--hashes",
        action="store_true",
        help="annotate portable pins with their artifact hashes (queries "
        "the package index; exact restores then verify downloaded "
        "artifacts against the record)",
    )
    snapshot.set_defaults(handler=_cmd_snapshot)

    restore = commands.add_parser(
        "restore",
        help="re-create a snapshotted environment (plan/apply; missing "
        "venvs provision from the snapshot's exact pins)",
    )
    restore.add_argument("snapshot_file", metavar="FILE", help="snapshot file from 'snapshot'")
    restore.add_argument(
        "--fresh-pins",
        action="store_true",
        help="ignore ALL snapshot pins and resolve manifest ranges fresh "
        "(the escape hatch when a cross-scope restore's kept version "
        "constraint cannot resolve on this host)",
    )
    add_plan_apply_arguments(restore)
    restore.set_defaults(handler=_cmd_restore)

    reproduce = commands.add_parser(
        "reproduce",
        help="rebuild an installation from a workflow's environment stamp "
        "(plan/apply; the new snapshot contains exactly the stamped packs)",
    )
    reproduce.add_argument(
        "workflow_file",
        metavar="WORKFLOW",
        help="workflow document carrying an environment stamp",
    )
    reproduce.add_argument(
        "--skip-unpinned",
        action="store_true",
        help="reproduce only digest-pinned packs, skipping stamp entries "
        "recorded without a pin (packs that were unpinned at save time)",
    )
    add_plan_apply_arguments(reproduce)
    reproduce.set_defaults(handler=_cmd_reproduce)

    def add_browse_arguments(command: argparse.ArgumentParser) -> None:
        """Every browse command speaks the keyset listing contract."""
        command.add_argument("--limit", type=int, default=50, help="rows per page (default: 50)")
        command.add_argument(
            "--cursor",
            default="",
            metavar="CURSOR",
            help="resume a previous listing from its printed cursor (bound to the same query)",
        )

    search = commands.add_parser(
        "search", help="browse a registry's pack index (--registry or the default)"
    )
    search.add_argument(
        "query",
        nargs="?",
        default="",
        help="substring over pack names and probed node types (optional)",
    )
    add_browse_arguments(search)
    search.set_defaults(handler=_cmd_search)

    templates = commands.add_parser(
        "templates",
        help="browse a registry's template catalog (latest release per pack)",
    )
    templates.add_argument(
        "query",
        nargs="?",
        default="",
        help="substring over template id/name/description/tags (optional)",
    )
    templates.add_argument("--tag", default="", help="exact tag filter")
    templates.add_argument(
        "--pack", default="", metavar="NAME", help="only templates from this pack"
    )
    add_browse_arguments(templates)
    templates.set_defaults(handler=_cmd_templates)

    status = commands.add_parser("status", help="show the current snapshot")
    status.set_defaults(handler=_cmd_status)

    rollback = commands.add_parser(
        "restore-previous", aliases=["rollback"], help="restore the previous snapshot"
    )
    add_plan_apply_arguments(rollback)
    rollback.set_defaults(handler=_cmd_rollback)

    gc = commands.add_parser("gc", help="delete content no snapshot references")
    gc.add_argument(
        "--yes", "-y", action="store_true", help="delete without asking (noninteractive opt-in)"
    )
    gc.set_defaults(handler=_cmd_gc)

    args = parser.parse_args()
    try:
        args.handler(args)
    except RegistryPublishError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except (
        InstallError,
        ArtifactError,
        PackArchiveError,
        CompositionError,
        ManifestError,
        AcceleratorError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
