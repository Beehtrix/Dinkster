"""Run registry admission against published or commit-bound source defaults."""

from __future__ import annotations

import argparse
import email.parser
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import zipfile
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from graphlib import TopologicalSorter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath

from dinkster_registry import LockedPack, Lockfile, artifact_digest, unpack_artifact
from dinkster_registry.archive_admission import (
    ARCHIVE_LIMIT,
    ProbeSettings,
    StageResult,
    admission_timing,
    extracted_archive,
    run_doctor_static,
    run_executable_probe,
    run_fast_security,
    run_ingest_integrity,
    run_locked_probe,
    run_manifest_admission,
)
from dinkster_store import pack_archive_path
from dinkster_workers import load_manifest
from dinkster_workers.pack_lock import GenerationPackages, LockedDistribution, LockedWheel, PackLock
from dinkster_workers.pack_wheel import pack_manifest_path
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from dinkster.installer import http_registry_fetcher
from dinkster.registries import (
    NamedRegistry,
    RegistryConfig,
    StaticPackIndex,
    default_pack_minimums,
    prepare_registry_sources,
    read_registry_pack_locks,
    resolve_release,
)
from scripts.prepare_admission_engine import read_runtime


def library_metadata(archive: Path) -> tuple[str, str, tuple[str, ...]]:
    """Read library identity without importing code or treating it as a node pack."""
    with zipfile.ZipFile(archive) as wheel:
        names = wheel.namelist()
        if any(PurePosixPath(name).name == "dinkster-pack.toml" for name in names):
            raise ValueError("official library wheel must not contain a node manifest")
        metadata = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            raise ValueError("official library wheel requires one distribution")
        fields = email.parser.BytesParser().parsebytes(wheel.read(metadata[0]))
        return fields["Name"], fields["Version"], tuple(fields.get_all("Requires-Dist", []))


def selected_library_wheels(catalog: Lockfile, artifacts: Path) -> dict[str, Path]:
    """Identify manifestless entries and verify their locked library identity."""
    libraries = {}
    for pack in catalog.packs:
        archive = pack_archive_path(artifacts, pack.artifact_digest)
        with zipfile.ZipFile(archive) as wheel:
            if any(Path(name).name == "dinkster-pack.toml" for name in wheel.namelist()):
                continue
        data = archive.read_bytes()
        if not 1 <= len(data) <= ARCHIVE_LIMIT or artifact_digest(data) != pack.artifact_digest:
            raise ValueError(f"selected library {pack.pack} size or digest mismatch")
        name, version, _ = library_metadata(archive)
        if (name, version) != (pack.pack, pack.version) or pack.claims:
            raise ValueError(f"selected library {pack.pack} identity mismatch")
        libraries[pack.pack] = archive
    return libraries


@contextmanager
def library_probe_index(libraries: dict[str, Path]):
    """Serve the selected wheels to the unchanged probe dependency installer."""
    if not libraries:
        yield None
        return
    wheels = {}
    for name, archive in libraries.items():
        _, version, _ = library_metadata(archive)
        filename = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
        wheels[f"/{filename}"] = archive

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.strip("/")
            if archive := wheels.get(self.path):
                payload = archive.read_bytes()
                content_type = "application/octet-stream"
            elif name in libraries:
                _, version, _ = library_metadata(libraries[name])
                filename = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
                payload = f'<a href="/{filename}">{filename}</a>'.encode()
                content_type = "text/html"
            else:
                self.send_response(302)
                self.send_header("Location", f"https://pypi.org/simple/{name}/")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        do_HEAD = do_GET

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield ProbeSettings(probe_package_index_url=f"http://127.0.0.1:{server.server_port}")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _require_accepted(result: StageResult, identity: str) -> None:
    if result.blocked or result.review:
        if result.operator_details:
            print(
                json.dumps({"pack": identity, "operatorDetails": result.operator_details}),
                flush=True,
            )
        findings = "; ".join(f"{finding.code}: {finding.message}" for finding in result.findings)
        raise ValueError(f"default {identity} admission refused: {findings}")


def prepare_library_sources(
    registry: NamedRegistry, catalog: Lockfile, artifacts: Path
) -> Lockfile:
    """Close registry library requirements over verified selected archive bytes."""
    entries = {pack.pack: pack for pack in catalog.packs}
    libraries = selected_library_wheels(catalog, artifacts)
    index = StaticPackIndex()
    library_names: set[str] | None = None
    root_requirements: list[str] = []
    metadata: dict[str, tuple[str, ...]] = {}
    with tempfile.TemporaryDirectory(prefix="admission-library-sources-") as directory:
        for pack in catalog.packs:
            archive = pack_archive_path(artifacts, pack.artifact_digest)
            if pack.pack in libraries:
                metadata[pack.artifact_digest] = library_metadata(archive)[2]
            else:
                source = unpack_artifact(archive, Path(directory) / pack.pack, pack.artifact_digest)
                manifest = load_manifest(pack_manifest_path(source))
                for execution in (manifest, *manifest.parts):
                    root_requirements.extend(execution.requires_for("cpu"))

    failure = ""

    def resolve(selected: dict[str, LockedPack]) -> dict[str, LockedPack] | None:
        nonlocal library_names, failure
        requirements: dict[str, set[str]] = {}
        extras = {name: set() for name in libraries}
        pending = list(libraries)
        examined: dict[str, frozenset[str]] = {}

        def require(values: tuple[str, ...] | list[str], active_extras: set[str]) -> None:
            nonlocal library_names
            for value in values:
                requirement = Requirement(value)
                if requirement.marker and not any(
                    requirement.marker.evaluate({"extra": extra}) for extra in {"", *active_extras}
                ):
                    continue
                name = canonicalize_name(requirement.name)
                if name in entries and name not in libraries:
                    continue
                if name not in libraries:
                    if library_names is None:
                        library_names = {
                            str(row["name"])
                            for row in index.catalog(registry, include_libraries=True)
                            if row.get("library") is True
                        }
                    if name not in library_names:
                        continue
                if requirement.url is not None:
                    raise ValueError(f"registry library {name} must use a version range")
                requirements.setdefault(name, set()).add(str(requirement.specifier))
                extras.setdefault(name, set()).update(requirement.extras)
                if name in selected and examined.get(name) != frozenset(extras[name]):
                    pending.append(name)

        require(root_requirements, set())
        for name in pending:
            if examined.get(name) == frozenset(extras[name]):
                continue
            examined[name] = frozenset(extras[name])
            require(metadata[selected[name].artifact_digest], extras[name])

        for name, specifiers in sorted(requirements.items()):
            ranges = ",".join(sorted(specifiers))
            if name in selected and not SpecifierSet(ranges).contains(
                selected[name].version, prereleases=True
            ):
                failure = f"registry library {name} has no compatible release for {ranges}"
                return None
        unresolved = sorted(requirements.keys() - selected.keys())
        if not unresolved:
            return selected
        name = unresolved[0]
        ranges = ",".join(sorted(requirements[name]))
        versions = sorted(
            (
                str(row["version"])
                for row in index.releases(registry, name, include_libraries=True)
                if row.get("library") is True
                and SpecifierSet(ranges).contains(str(row["version"]), prereleases=True)
            ),
            key=Version,
            reverse=True,
        )
        if not versions:
            failure = f"registry library {name} has no compatible release for {ranges}"
        for version in versions:
            entry = resolve_release(registry, name, version, index=index)
            if entry.artifact_digest not in metadata:
                archive = pack_archive_path(artifacts, entry.artifact_digest)
                archive.parent.mkdir(parents=True, exist_ok=True)
                archive.write_bytes(
                    http_registry_fetcher(registry.endpoint, token=registry.token(), index=index)(
                        entry
                    )
                )
                verified = selected_library_wheels(Lockfile.of([entry]), artifacts)
                if name not in verified:
                    raise ValueError(f"registry library {name} contains a node manifest")
                metadata[entry.artifact_digest] = library_metadata(archive)[2]
            if resolved := resolve({**selected, name: entry}):
                return resolved
        return None

    resolved = resolve(entries)
    if resolved is None:
        raise ValueError(failure)
    return Lockfile.of(tuple(resolved.values()))


def check_defaults(
    registry: NamedRegistry,
    *,
    engine_version: str,
    prepare_output: Path | None = None,
    prepared_sources: Path | None = None,
    source_wheels: Path | None = None,
    nodes_commit: str | None = None,
    test_packs: tuple[str, ...] = (),
    generation_python: Path | None = None,
    base_id: str | None = None,
    constraints: Path | None = None,
    variant: str = "linux-cpu",
    runtime: Path | None = None,
) -> dict[str, object]:
    """Run the public archive stages without service state or publication credentials."""
    root = Path(__file__).resolve().parents[1]
    if runtime is not None:
        if any(value is not None for value in (generation_python, base_id, constraints)):
            raise ValueError("select a verified runtime, not individual interpreter inputs")
        generation_python, base_id, constraints, variant = read_runtime(
            runtime.resolve(), root, engine_version
        )
    if prepare_output is not None and prepared_sources is not None:
        raise ValueError("cannot prepare sources from a prepared selection")
    if source_wheels is not None:
        if prepared_sources is not None or prepare_output is None:
            raise ValueError("source wheels require a new prepared selection")
        if nodes_commit is None or re.fullmatch(r"[0-9a-f]{40}", nodes_commit) is None:
            raise ValueError("source wheels require an exact nodes commit")
    elif nodes_commit is not None:
        raise ValueError("nodes commit requires source wheels")
    if any(value is not None for value in (generation_python, base_id, constraints)):
        if generation_python is None or base_id is None or constraints is None:
            raise ValueError("locked admission requires generation_python, base_id and constraints")
        if re.fullmatch(r"sha256:[0-9a-f]{64}", base_id) is None:
            raise ValueError("locked admission requires an exact sha256 base identity")
        if not generation_python.is_file() or not constraints.is_file():
            raise ValueError("locked admission interpreter or constraints are missing")
    generation = GenerationPackages.inspect(generation_python or Path(sys.executable))
    minimums = default_pack_minimums()
    with tempfile.TemporaryDirectory(prefix="default-pack-admission-") as directory:
        work = Path(directory)
        artifacts = work / "artifacts"
        artifacts.mkdir()
        selected = Lockfile.of(())
        locks: dict[str, PackLock] = {}
        engine_context: dict[str, str] = {"engineVersion": engine_version}
        if base_id is not None:
            engine_context.update(baseId=base_id, variant=variant)
        if source_wheels is not None:
            selected = Lockfile.from_record_json(
                (source_wheels / "official-packs.lock").read_text()
            )
            for pack in selected.packs:
                if pack.source != f"git:Kosinkadink/dinkster-nodes@{nodes_commit}":
                    raise ValueError("source wheel catalog differs from the selected nodes commit")
                archive = source_wheels / (
                    f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl"
                )
                data = archive.read_bytes()
                if (
                    not 1 <= len(data) <= ARCHIVE_LIMIT
                    or artifact_digest(data) != pack.artifact_digest
                ):
                    raise ValueError(f"source wheel {pack.pack} size or digest mismatch")
                target = pack_archive_path(artifacts, pack.artifact_digest)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if generation_python is not None:
                for path in sorted(source_wheels.glob(f"*-{variant}.pack-lock.json")):
                    lock = PackLock.read(path)
                    if lock.execution_id in locks:
                        raise ValueError("source dependency lock repeats an execution")
                    locks[lock.execution_id] = lock
        elif prepared_sources is not None:
            metadata = json.loads((prepared_sources / "engine.json").read_text())
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            if metadata != {"commit": head, **engine_context}:
                raise ValueError("prepared sources do not match the engine checkout and version")
            selected = Lockfile.from_record_json((prepared_sources / "catalog.lock").read_text())
            shutil.copytree(prepared_sources / "artifacts", artifacts, dirs_exist_ok=True)
            if generation_python is not None:
                for path in sorted((prepared_sources / "pack-locks").glob("*.json")):
                    lock = PackLock.read(path)
                    if path.stem != lock.execution_id or lock.execution_id in locks:
                        raise ValueError("prepared dependency lock identity differs")
                    locks[lock.execution_id] = lock
        if prepared_sources is not None or source_wheels is not None:
            if missing := set(minimums) - {pack.pack for pack in selected.packs}:
                raise ValueError(f"prepared sources omit defaults: {sorted(missing)}")
            for name, minimum in minimums.items():
                pack = selected.get(name)
                assert pack is not None
                if Version(pack.version) < Version(minimum):
                    raise ValueError(f"prepared default {name} is below its minimum version")
            catalog = selected
        else:
            with admission_timing("defaults", "registry-resolution-download"):
                skipped: list[str] = []
                catalog, _ = prepare_registry_sources(
                    registry,
                    {
                        name: version
                        for name, version in minimums.items()
                        if selected.get(name) is None
                    },
                    artifacts,
                    engine_version=engine_version,
                    engine_packages=generation.versions,
                    markers=generation.markers,
                    skipped=skipped,
                    variant=variant if base_id is not None else None,
                    base_id=base_id,
                )
                for reason in skipped:
                    print(reason, flush=True)
            catalog = Lockfile.of((*catalog.packs, *selected.packs))
            catalog = prepare_library_sources(registry, catalog, artifacts)
        if not catalog.packs:
            raise ValueError("engine admission requires a nonempty default set")
        if generation_python is not None:
            assert base_id is not None
            if prepared_sources is None and source_wheels is None:
                with admission_timing("defaults", "published-dependency-locks"):
                    published_locks = read_registry_pack_locks(
                        RegistryConfig((registry,)),
                        Lockfile.of([pack for pack in catalog.packs if pack.pack not in locks]),
                        variant=variant,
                        base_id=base_id,
                        selected=registry,
                    )
                locks.update((lock.execution_id, lock) for lock in published_locks)
            libraries = selected_library_wheels(catalog, artifacts)
            expected_locks: set[str] = set()
            for pack in catalog.packs:
                archive = pack_archive_path(artifacts, pack.artifact_digest)
                if pack.pack in libraries:
                    executions = (pack.pack,)
                else:
                    with extracted_archive(archive.read_bytes()) as source:
                        manifest = load_manifest(source / "dinkster-pack.toml")
                    executions = tuple(item.execution_id for item in (manifest, *manifest.parts))
                expected_locks.update(executions)
                if missing := set(executions) - locks.keys():
                    raise ValueError(
                        f"{pack.pack}: missing execution dependency locks: {sorted(missing)}"
                    )
                payload = archive.read_bytes()
                wheel = LockedWheel(
                    f"{pack.pack.replace('-', '_')}-{pack.version}-py3-none-any.whl",
                    len(payload),
                    hashlib.sha256(payload).hexdigest(),
                    archive.resolve().as_uri(),
                )
                for execution_id in executions:
                    lock = locks[execution_id]
                    if lock.pack != pack.pack or lock.variant != variant:
                        raise ValueError(f"{execution_id}: dependency lock identity differs")
                    outer = next((item for item in lock.packages if item.name == pack.pack), None)
                    if outer is None and prepared_sources is not None:
                        raise ValueError(
                            f"{execution_id}: prepared dependency lock omits the outer wheel"
                        )
                    if outer is not None and (
                        outer.version != pack.version
                        or not any(
                            (item.filename, item.size, item.sha256)
                            == (wheel.filename, wheel.size, wheel.sha256)
                            for item in outer.wheels
                        )
                    ):
                        raise ValueError(
                            f"{execution_id}: locked outer wheel differs from the archive"
                        )
                    locks[execution_id] = replace(
                        lock,
                        packages=(
                            *(item for item in lock.packages if item.name != pack.pack),
                            LockedDistribution(pack.pack, pack.version, (wheel,)),
                        ),
                    )
            if extra := locks.keys() - expected_locks:
                raise ValueError(f"undeclared execution dependency locks: {sorted(extra)}")
        if prepare_output is not None:
            prepare_output.mkdir()
            shutil.copytree(artifacts, prepare_output / "artifacts")
            (prepare_output / "catalog.lock").write_text(catalog.record_json())
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            (prepare_output / "engine.json").write_text(
                json.dumps({"commit": head, **engine_context})
            )
            if generation_python is not None:
                lock_output = prepare_output / "pack-locks"
                lock_output.mkdir()
                for lock in locks.values():
                    lock.write(lock_output / f"{lock.execution_id}.json")
            libraries = selected_library_wheels(catalog, artifacts)
            names = [pack.pack for pack in catalog.packs if pack.pack not in libraries]
            heavy = ("dinkster-3d", "dinkster-image", "dinkster-video", "dinkster-audio")
            groups = [[name] for name in heavy if name in names]
            remaining = [name for name in names if name not in heavy]
            groups.extend(remaining[index::9] for index in range(9) if remaining[index::9])
            return {"engineVersion": engine_version, "groups": groups}
        if missing := set(test_packs) - {pack.pack for pack in catalog.packs}:
            raise ValueError(f"requested admission packs are not in the catalog: {sorted(missing)}")
        entries = {pack.pack: pack for pack in catalog.packs}
        libraries = selected_library_wheels(catalog, artifacts)
        if generation_python is not None and libraries:
            wheel_store = work / "wheels"
            wheel_store.mkdir()
            # Selected libraries may not be public yet. The provisioner still
            # verifies these bytes against each consumer's immutable lock.
            for name, archive in libraries.items():
                _, version, _ = library_metadata(archive)
                filename = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
                shutil.copyfile(archive, wheel_store / filename)
        graph: dict[str, set[str]] = {}
        sources = {}
        import_roots: dict[str, Path] = {}
        for pack in catalog.packs:
            archive = pack_archive_path(artifacts, pack.artifact_digest)
            data = archive.read_bytes()
            identity = f"{pack.pack}@{pack.version}"
            print(f"selected {identity} {pack.artifact_digest} from {pack.source}", flush=True)
            if pack.pack in libraries:
                _, _, requires = library_metadata(archive)
                graph[pack.pack] = {
                    canonicalize_name(Requirement(value).name)
                    for value in requires
                    if canonicalize_name(Requirement(value).name) in libraries
                }
                continue
            with admission_timing(identity, "ingest-integrity"):
                _require_accepted(
                    run_ingest_integrity(data, len(data), pack.artifact_digest), identity
                )
            with admission_timing(identity, "unpack"):
                source = unpack_artifact(
                    archive, work / "sources" / pack.pack, pack.artifact_digest
                )
                import_roots[pack.pack] = source
                source = pack_manifest_path(source).parent
            with admission_timing(identity, "manifest-admission"):
                _require_accepted(
                    run_manifest_admission(
                        source,
                        pack.pack,
                        pack.version,
                        publisher="dinkster",
                        engine_version=generation.versions.get("dinkster-api", engine_version),
                    ),
                    identity,
                )
            with admission_timing(identity, "dependency-graph"):
                manifest = load_manifest(source / "dinkster-pack.toml")
                dependencies = {dependency.pack for dependency in manifest.dependencies}
                if missing := dependencies - entries.keys():
                    raise ValueError(
                        f"default {pack.pack} has unresolved pack dependencies: {sorted(missing)}"
                    )
                for dependency in manifest.dependencies:
                    dependency_pack = entries[dependency.pack]
                    if not SpecifierSet(dependency.version).contains(
                        dependency_pack.version, prereleases=True
                    ):
                        raise ValueError(
                            f"default {identity} dependency "
                            f"{dependency.pack}@{dependency_pack.version} "
                            f"does not satisfy {dependency.version!r}"
                        )
                for value in (
                    value
                    for execution in (manifest, *manifest.parts)
                    for value in execution.requires_for("cpu")
                ):
                    requirement = Requirement(value)
                    name = canonicalize_name(requirement.name)
                    if name in libraries and (
                        not requirement.marker or requirement.marker.evaluate()
                    ):
                        if not requirement.specifier.contains(
                            entries[name].version, prereleases=True
                        ):
                            raise ValueError(
                                f"default {identity} library does not satisfy {value!r}"
                            )
                        dependencies.add(name)
                graph[pack.pack] = dependencies
            sources[pack.pack] = (source, data)
        order = tuple(TopologicalSorter(graph).static_order())
        results = []
        with (
            library_probe_index(libraries) if generation_python is None else nullcontext()
        ) as settings:
            for name in order:
                if test_packs and name not in test_packs:
                    continue
                pack = entries[name]
                identity = f"{name}@{pack.version}"
                if name not in libraries:
                    source, data = sources[name]
                    manifest = load_manifest(source / "dinkster-pack.toml")
                    for execution in (manifest, *manifest.parts):
                        subject = f"{execution.execution_id}@{pack.version}"
                        with admission_timing(subject, "doctor-static"):
                            _require_accepted(
                                run_doctor_static(source, part=execution.part), subject
                            )
                        with admission_timing(subject, "executable-probe"):
                            if generation_python is None:
                                probe = run_executable_probe(
                                    source, settings=settings, part=execution.part
                                )
                            else:
                                reachable = [name]
                                for dependency_name in reachable:
                                    if dependency_name in sources:
                                        for dependency in load_manifest(
                                            sources[dependency_name][0] / "dinkster-pack.toml"
                                        ).dependencies:
                                            if dependency.pack not in reachable:
                                                reachable.append(dependency.pack)
                                probe = run_locked_probe(
                                    source,
                                    locks[execution.execution_id],
                                    generation_python=generation_python,
                                    packs=work / "packs",
                                    wheel_store=work / "wheels",
                                    uv_cache=work / "uv-cache",
                                    variant=variant,
                                    source_roots=tuple(import_roots[item] for item in reachable),
                                )
                            _require_accepted(probe, subject)
                    with admission_timing(identity, "fast-security"):
                        _require_accepted(run_fast_security(data), identity)
                result = {
                    "pack": name,
                    "version": pack.version,
                    "artifactDigest": pack.artifact_digest,
                }
                if pack.source.startswith("git:Kosinkadink/dinkster-nodes@"):
                    result["nodesCommit"] = pack.source.partition("@")[2]
                results.append(result)
        return {"engineVersion": engine_version, "packs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="https://registry.dinkster.org")
    parser.add_argument("--engine-version", required=True)
    parser.add_argument("--prepared-sources", type=Path)
    parser.add_argument("--prepare-output", type=Path)
    parser.add_argument("--source-wheels", type=Path)
    parser.add_argument("--nodes-commit")
    parser.add_argument("--pack", action="append", default=[])
    parser.add_argument("--generation-python", type=Path, metavar="SNAPSHOT_PYTHON")
    parser.add_argument("--base-id")
    parser.add_argument("--constraints", type=Path)
    parser.add_argument("--variant", default="linux-cpu")
    parser.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            check_defaults(
                NamedRegistry("", args.registry),
                engine_version=args.engine_version,
                prepare_output=args.prepare_output,
                prepared_sources=args.prepared_sources,
                source_wheels=args.source_wheels,
                nodes_commit=args.nodes_commit,
                test_packs=tuple(args.pack),
                generation_python=args.generation_python,
                base_id=args.base_id,
                constraints=args.constraints,
                variant=args.variant,
                runtime=args.runtime,
            )
        )
    )
