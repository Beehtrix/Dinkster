"""dinkster-home: the always-on Dinkster process.

One per user. It owns the public address and serves the frontend itself, so
the browser and Desktop show a page before any engine runs, and it passes
every other path, ``/api`` and the events socket included, to the engine of
the installation that is open. Engines keep running under their own managed
supervisors (``environment_runtime.start_engine``); this process starts them
through ``dinkster-env start`` and proxies to the supervisor's address.

It listens on two addresses. The main one serves the shared frontend: the
projects page and every editor that can use it. The installation frontend
address serves the open installation's own frontend (see ``home_frontend``),
for an installation on another schema wire version or with a frontend of its
own. Both answer the same routes otherwise.

Routing, in order:
- ``/supervisor/*`` answers here (status, installations, open, restart, stop,
  shutdown);
- ``GET /api/nodes/provisional`` answers here, whatever the engine's state:
  the node table the engine recorded at its last run, marked
  ``"provisional": true`` and carrying no epoch, so an editor can draw a
  project before its engine is up (404 when there is no record);
- ``/`` and any path naming a file of the frontend are the frontend; with a
  development server, every path but the engine's (``/api``, ``/memory``,
  ``/cache``) goes to it, its live-reload socket included;
- at the main address, while no engine is starting or running, the project
  list and its create, rename and permanent delete (``/api/projects``), a project's
  workflows (``GET /api/library``), latest outputs
  (``GET /api/projects/{id}/outputs``), output count and size (``/usage``),
  packs (``/needs``) and recording an opening (``POST /opened``) answer here
  through the library helper on the shared library, in the engine's shapes,
  and so do the bytes of a listed project's saved workflow
  (``GET /api/assets/{digest}``) and the shared thumbnail of its output
  (``GET /api/assets/{digest}/thumbnail``, or its fixed-size ``/preview`` image);
- everything else passes to the open engine when it is ready, else 503
  ``engine-not-ready``. The events socket is refused the same way, and every
  proxied socket closes with 1012 when the open engine changes or stops, so
  an editor's next events connection is always a new engine run.

Status wire: the supervisor's protocol 1 (see ``supervisor.py``) plus
``"role": "home"``, ``"installations"`` (how many the store registry lists),
``"projectsFolder"`` (the default parent for new projects' Files folders),
``"frontend"`` and ``"frontendKind"`` (the shared frontend's folder or
development server, and which of ``installed``, ``folder`` or ``dev`` it is,
so a client can tell whether it is the one it would have served),
``"installationFrontend"`` (the installation frontend address, while it
listens), ``"installationFrontendWarning"`` (why that address is not one below
the process's own port, or why there is none) and ``"open": {"root",
"engine", "locator", "installationId"?, "name"?}`` while an installation is open.
Optional ``installationId`` identifies a registered installation across retained release roots;
``root`` remains the actual engine root. The opaque ``locator`` identifies the
installation without disclosing a native path and survives Home restarts.
Installation requests accept ``locator`` instead of ``root``, never both.
Top-level ``state`` is the open
engine's, ``stopped`` when none is open or the open engine was stopped on
purpose. Restart with nothing open opens the default installation, or refuses
with a ``message`` saying why.

``homeId`` changes with each Home incarnation. An explicit ``?project=<id>``
adds ``execution`` with the verified project revision, host namespace,
installation and engine identity, and ``filesystem.binding``. This opaque
binding invalidates when the selected execution context changes; it is not
authentication or permission to use native files. Unknown runtime provenance
reports an unknown host and null identities/filesystem. No open, ready context
or valid explicit project means null execution. WSL paths belong to the named
Linux distribution, not the caller's native filesystem.

``POST /api/mounts/resolve-path`` requires a single ``X-Dinkster-Execution``
header containing the validated status ``execution`` object as JSON. Home
revalidates it before forwarding any path bytes; missing/invalid snapshots
return 400 and changed/unverified bindings return 409
``execution-binding-mismatch``. This check does not grant file access.

``PUT /supervisor/installations/name`` sets a registered root's nonempty name.
``GET /supervisor/installations`` lists each installation's current root,
optional stable ``installationId`` and name with its
frontend facts (``home_frontend.InstallationFrontend``): ``wire``,
``selected`` and ``available``. ``GET /supervisor/installations/packs`` takes
an absolute registered ``root`` and optional ``engine`` (default ``main``).
It reads installed pack identity and requested ``networkOrigins`` from the
current snapshot without starting an engine. ``available: false`` with
``packs: null`` means snapshot metadata is unavailable. Within an available
list, an unreadable manifest retains its locked identity with
``networkOrigins: null``; an empty list means known empty requests, not
unknown requests. Origins include execution parts, not operator grants.
``GET /supervisor/installations/history`` takes an absolute registered ``root``
and returns ``root``, ``current`` and the recorded ``history``, including entries
whose build trees were collected. Unreadable history answers 503, not an empty list.
History entries with ``buildKind: development`` identify builds from selected sources.
``GET /supervisor/installations/facts`` returns the registered root's selected
``current`` generation, recorded ``build`` identity with its friendly ``label``,
observed ``engines`` and ``host`` (``kind: local`` or configured ``kind: wsl``
with ``distribution``). Guest facts are read inside the configured host.
No selected generation means ``build: null``. Unreadable or changing selected
metadata answers 503; this read never migrates or starts the installation.
``GET /supervisor/installations/space`` separately returns ``{root, space}``
with the existing read-only managed-software physical allocation report.
Its scope includes shared stores, excludes user data and preserves unknown
allocation as null; a report that cannot be read answers 503.
``GET /supervisor/installations/usage`` returns ``{root, projects}`` for the
installation's effective project bindings in its library, excluding deleted projects.
No recorded identity means ``projects: null``; unreadable usage answers 503.
``GET /supervisor/projects/{id}/installation`` returns ``{root, project}`` using
the saved environment, or the open/first installation in that library when unbound.
``PUT`` accepts ``{root, revision}`` and saves the project's environment selection.
``internetAddresses`` lists effective exact HTTPS origins with ``source`` of
``pack`` or ``user``; ``graphicsCard`` reports nullable ``requested`` and
``granted`` booleans. These describe next-start sandbox policy, not live devices.
``GET/PUT /supervisor/installations/sandbox`` reads/sets ``{root, sandboxPacks}``;
new installations default off. ``GET`` on its ``/readiness`` subpath reports
the selected engine's sandbox prerequisites as ``format``, ``available`` and
``detail``, plus ``platform`` (``windows``, ``linux``, ``macos``, ``linux-wsl``
or ``unknown``), ``mechanism`` (``windows-process-container``, ``bubblewrap``,
``seatbelt`` or ``unknown``) and ``status`` (``ok``, ``unknown`` or ``failed``).
``ok`` means the check completed, not that the sandbox is available or enabled.
The worker interpreter supplies the platform, including the Linux guest in WSL;
neither the browser nor the Home host determines it. An older engine without
these fields or no installed engine reports unknown; an unreadable, malformed
or failed check reports failed with unknown platform/mechanism and unavailable.
Existing availability/detail fields retain their meaning on older engines.
``GET/POST/DELETE`` on
``/supervisor/installations/packs/internet`` reads/adds/removes a pack's
effective addresses, including manifest requests. Reads take registered ``root``,
``pack`` and optional ``engine``; writes take those fields plus ``address``.
Mutations persist without restarting; Home restart rebuilds engine authority.

``GET /supervisor/installations/update`` reviews a registered root's channel
update without changing the installation. ``POST`` accepts only its retained
``planId`` and refuses a changed selection or target. ``GET`` on
``/supervisor/installations/check`` retains a registered target; its ``POST``
accepts only that ``planId`` and checks the current selection without opening
or restarting its engine. Clean and drift reports are completed job ``result``
values; diagnostic drift is not a failed job. ``GET/POST`` on
``/supervisor/installations/cleanup`` reviews/runs narrow old-version cleanup by
the same retained-target contract. Completed ``result`` preserves complete,
deferred and disabled outcomes. Cancellation rolls back quarantine before commit;
after commit it finishes deletion rather than claiming rollback. It does not edit
retention policy, collect shared caches or stop engines. These operations share
one process-owned job slot. ``GET/DELETE /supervisor/installations/jobs/{id}``
observes or cooperatively cancels that job, including its cleanup. Update
preserves engine assignments and never opens a stopped installation.

``POST /supervisor/engine/stop`` stops the open engine and keeps its
installation open. ``GET /supervisor/engine/log`` reads the last 64 KiB of
that engine's output, including after stop or failure; ``available`` is false
when no log exists yet and ``truncated`` says earlier output was omitted.
``POST /supervisor/shutdown`` stops every engine this process opened, answers
with what it stopped, and then the process exits. While it runs, the process
records its address and pid in ``$DINKSTER_HOME/home.json`` so ``dinkster
stop`` finds it without probing a port.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import ipaddress
import json
import logging
import os
import platform
import re
import shutil
import signal
import sys
import threading
from collections.abc import Awaitable, Callable, Coroutine, Generator, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Protocol, cast
from uuid import uuid4

import aiohttp
from aiohttp import web
from dinkster_library import AsyncLibraryClient, LibraryClient, LibraryError
from dinkster_library._helper_locks import inspect_pause
from dinkster_library.asset_identity import digest_bytes
from dinkster_library.client import API_VERSION, MAX_MESSAGE, helper_command
from dinkster_library.http_routes import (
    ERROR_STATUS,
    LIST_ERROR_STATUS,
    library_error_body,
    library_list_call,
    outputs_call,
    project_call,
    project_response,
)
from dinkster_library.previews import (
    PREVIEW_EDGE,
    PREVIEW_MEDIA_TYPE,
    THUMBNAIL_SIZES,
    ContentMismatch,
    ThumbnailUnavailable,
    file_thumbnail,
    thumbnail_etag,
)
from filelock import FileLock
from yarl import URL

from .compression import install_response_compression
from .environment_state import dinkster_home, shared_library, write_document
from .home_context import (
    WslContext,
    configured_wsl,
    installation_context,
    resolve_installation_root,
)
from .home_folders import handle_create_folder, handle_folders, handle_places
from .home_frontend import (
    FrontendSource,
    dev_session,
    frontend_file,
    installation_frontend,
    is_engine_path,
    proxy_dev,
)
from .home_setup import (
    SETUP_KEY,
    SetupJobs,
    SetupRefused,
    handle_active,
    handle_job,
    handle_plan,
    handle_sources_plan,
    handle_start,
    installation_diagnostics,
    installation_error_message,
)
from .home_sources import destination_space, handle_git_refs
from .security.origins import listener_origins
from .supervisor import (
    CORS_KEY,
    HTTP_TASKS_KEY,
    INSTANCE_KEY,
    LINK_KEY,
    PROTOCOL_VERSION,
    SESSION_KEY,
    STATUS_PATH,
    WEBSOCKETS_KEY,
    EngineLink,
    install_cors,
    install_host_validation,
    progress_from_health,
    proxy_to_engine,
)

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.auth import Authenticator, NativeCaller, PrincipalPermissionStore
    from dinkster_security.machine_access import MachineAccessPolicy

__all__ = [
    "DEFAULT_PORT",
    "Frontends",
    "Home",
    "OpenTarget",
    "create_home_app",
    "discover_frontend",
    "installation_fields",
    "main",
]

log = logging.getLogger("dinkster.home")

DEFAULT_PORT = 3638
ENGINE_CHANGED = 1012
_WATCH_INTERVAL = 1.0
_STOP_GRACE = 30.0
"""How long a stopped engine's record may lag its listener: the supervisor's stop timeout."""


def discover_frontend() -> Path | None:
    """The frontend installed in this interpreter, found without importing it."""
    for package, parts in (
        ("dinkster_frontend", ("static",)),
        ("dinkster", ("frontend_bundle", "static")),
    ):
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            continue
        for location in (spec.submodule_search_locations or []) if spec else []:
            candidate = Path(location).joinpath(*parts)
            if (candidate / "index.html").is_file():
                return candidate
    return None


def known_installations() -> frozenset[Path]:
    """Every managed installation Dinkster's store registry lists."""
    from .environment_stores import installation_roots, registered_stores

    roots: set[Path] = set()
    for store in set(registered_stores().values()):
        if Path(store).is_dir():
            roots.update(installation_roots(Path(store)))
    roots = {root for root in roots if (root / "environment.json").is_file()}
    if (context := configured_wsl()) is not None:
        anchor = context.windows_path("/")
        roots.update(
            context.windows_path(path)
            for path in cast("list[str]", context.call(anchor, "installations"))
        )
    return frozenset(roots)


def engine_ports() -> dict[int, Path]:
    """The ports registered installations assign to their engines, each with its installation."""
    from .environment_state import read_current

    ports: dict[int, Path] = {}
    for root in sorted(known_installations()):
        if (context := installation_context(root)) is not None:
            for row in cast("list[dict[str, object]]", context.call(root, "status")):
                url = row.get("url")
                if isinstance(url, str) and URL(url).port is not None:
                    ports.setdefault(cast("int", URL(url).port), root)
            continue
        records = [root / "environment.json"]
        with contextlib.suppress(OSError, ValueError):
            current = read_current(root)
            if current is not None:
                records += sorted((root / "runtime" / str(current)).glob("*.json"))
        for record in records:
            try:
                port = json.loads(record.read_text(encoding="utf-8")).get("port")
            except (OSError, ValueError, AttributeError):
                continue
            if type(port) is int:
                ports.setdefault(port, root)
    return ports


@dataclass(frozen=True)
class OpenTarget:
    root: Path
    engine: str

    def wire(self) -> dict[str, str]:
        return {"root": str(self.root), "engine": self.engine}


StartEngine = Callable[[OpenTarget, Callable[[str], None]], Coroutine[object, object, str]]
StopEngine = Callable[[OpenTarget], None]
EngineStopped = Callable[[OpenTarget], bool]


class ControlEngine(Protocol):
    def __call__(
        self,
        root: Path,
        name: str,
        operation: str,
        expected_instance: str | None = None,
        *,
        entry_public_key: str | None = None,
        arguments: dict[str, object] | None = None,
        generation: int | None = None,
        authority_host: str | None = None,
        shutdown_completion: str | None = None,
    ) -> dict[str, object]: ...


def recorded_node_table(target: OpenTarget) -> dict[str, object] | None:
    """The engine's last recorded node table, marked provisional; None without a record.

    A record from another snapshot than the installation's current one keeps
    only what that snapshot's sealed catalogs cannot replace (see
    ``supersede_from_catalogs``).
    """
    from .environment_runtime import node_table_record
    from .environment_state import EnvironmentError, read_current

    if (context := installation_context(target.root)) is not None:
        return cast(
            "dict[str, object] | None", context.call(target.root, "node-table", target.engine)
        )
    try:
        record: object = json.loads(
            node_table_record(target.root, target.engine).read_text(encoding="utf-8")
        )
        current = read_current(target.root)
    except (OSError, ValueError, EnvironmentError):
        return None
    if not isinstance(record, dict):
        return None
    table = cast("dict[str, object]", record)
    if current is not None and table.get("snapshot") != str(current):
        table = supersede_from_catalogs(table, target.root / "builds" / str(current))
    return {**table, "provisional": True}


def snapshot_catalog_nodes(generation: Path) -> dict[str, object] | None:
    """The node entries a sealed snapshot's catalogs supply, read once per snapshot.

    Reading them needs the snapshot's own packages, so it runs as a short
    command in the snapshot's interpreter; nothing is composed.
    """
    import subprocess

    from .environment_state import EnvironmentError, interpreter

    kept = generation.parent.parent / "node-tables" / f"catalogs-{generation.name}.json"
    with contextlib.suppress(OSError, ValueError):
        return cast("dict[str, object]", json.loads(kept.read_text(encoding="utf-8")))
    try:
        result = subprocess.run(
            [
                str(interpreter(generation)),
                "-I",
                "-B",
                "-m",
                "dinkster.manager",
                "--root",
                "",
                "catalog-nodes",
                "--generation",
                str(generation),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except (OSError, subprocess.SubprocessError, EnvironmentError) as error:
        log.warning("reading the catalogs of %s failed: %s", generation, error)
        return None
    if result.returncode:
        log.warning("reading the catalogs of %s failed: %s", generation, result.stderr.strip())
        return None
    try:
        catalogs = cast("dict[str, object]", json.loads(result.stdout))
    except ValueError:
        return None
    with contextlib.suppress(OSError):
        kept.parent.mkdir(parents=True, exist_ok=True)
        staged = kept.with_name(f".{kept.name}.pending")
        staged.write_text(result.stdout, encoding="utf-8")
        os.replace(staged, kept)
    return catalogs


def supersede_from_catalogs(table: dict[str, object], generation: Path) -> dict[str, object]:
    """Bring a record from an older snapshot up to ``generation`` where its catalogs can.

    Nodes of every pack with a sealed catalog come from that catalog; nodes of
    an artifact pack the snapshot no longer installs are dropped; nodes the
    catalogs cannot cover (core, development packs, remote workers) stay.
    """
    catalogs = snapshot_catalog_nodes(generation)
    if catalogs is None:
        return table
    installed = set(cast("list[str]", catalogs["packs"]))
    replacements = cast("dict[str, dict[str, object]]", catalogs["nodes"])
    replaced = {str(entry["pack"]) for entry in replacements.values()}
    packs = cast("dict[str, dict[str, object]]", table.get("packs", {}))
    gone = {
        pack for pack, info in packs.items() if "artifactDigest" in info and pack not in installed
    }
    nodes = {
        node_type: entry
        for node_type, entry in cast("dict[str, dict[str, object]]", table["nodes"]).items()
        if entry.get("pack") not in replaced | gone
    }
    return {
        **table,
        "packs": {pack: info for pack, info in packs.items() if pack not in gone}
        | {pack: packs.get(pack, {"displayName": pack}) for pack in replaced},
        "nodes": nodes | replacements,
    }


def _reader_command(context: WslContext | None) -> list[str]:
    from .environment_state import EnvironmentError
    from .environment_tools import describe_library_helper

    command = (
        context.command("dinkster_supervisor.home_context", "--library-owner", context.distribution)
        if context is not None
        else helper_command()
    )
    try:
        low, high, capabilities = describe_library_helper(command)
        if not low <= API_VERSION <= high or "records.coordination" not in capabilities:
            raise EnvironmentError("Update the selected library helper before opening")
    except EnvironmentError as error:
        raise LibraryError("api", str(error)) from error
    return command


class LibraryReaders:
    """Supervisor-owned helpers; a borrow covers an entire read or checked write."""

    def __init__(
        self,
        usable: Callable[[], bool],
        installations: Callable[[], frozenset[Path]] = known_installations,
    ) -> None:
        self._usable = usable
        self._installations = installations
        self._clients: dict[tuple[Path, WslContext | None], LibraryClient] = {}
        self._lock = threading.RLock()
        self._closed = False

    @contextlib.contextmanager
    def borrow(self, library: Path, installation: Path) -> Generator[LibraryClient]:
        context = installation_context(library)
        key = (library, context)
        with self._lock:
            if self._closed or not self._usable():
                raise LibraryError(
                    "attached", "The library is unavailable during installation maintenance."
                )
            # Build the whole replacement first: a registry error must not evict
            # live bindings as though the registry were empty.
            bindings = {
                root: (bound, installation_context(bound))
                for root in self._installations()
                for bound in (installation_library(root),)
            }
            if bindings.get(installation) != key:
                raise LibraryError("binding", "The installation's library binding changed")
            for obsolete in self._clients.keys() - set(bindings.values()) - {key}:
                self._clients.pop(obsolete).close()
            kept = self._clients.get(key)
            if kept is None:
                command = _reader_command(context)
                helper = LibraryClient(library, command=command)
                try:
                    if helper.database_identity is None:
                        raise LibraryError(
                            "api", "Update the selected library helper before opening"
                        )
                    self._clients[key] = helper
                except BaseException:
                    helper.close()
                    raise
            else:
                helper = kept
            try:
                yield helper
            except LibraryError as error:
                if error.code in {"disconnected", "timeout", "binding", "message"}:
                    self._clients.pop(key).close()
                raise

    def retire(self) -> None:
        with self._lock:
            clients, self._clients = self._clients, {}
            with contextlib.ExitStack() as closing:
                for helper in clients.values():
                    closing.callback(helper.close)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self.retire()


def project_installation(
    project: str, known: frozenset[Path], readers: LibraryReaders | None = None
) -> Path | None:
    """The installation whose environment the library names for ``project``."""
    from .environment_state import EnvironmentError

    libraries: dict[str, tuple[dict[str, Path], Path]] = {}
    guest_roots = [root for root in known if installation_context(root) is not None]
    if guest_roots and readers is None:
        context = installation_context(guest_roots[0])
        assert context is not None
        found = context.call(
            guest_roots[0],
            "project-installation",
            project,
            [context.guest_path(str(root)) for root in guest_roots],
        )
        if isinstance(found, str):
            return context.windows_path(found)
    for root in sorted(known):
        if installation_context(root) is not None and readers is None:
            continue
        with contextlib.suppress(OSError, EnvironmentError):
            library = str(installation_library(root))
            if library not in libraries:
                libraries[library] = (project_installation_roots(root, known, None)[0], root)
    for library in sorted(libraries):
        with contextlib.suppress(LibraryError, OSError, ValueError, KeyError, TypeError):
            identities, source = libraries[library]
            with (
                readers.borrow(Path(library), source)
                if readers is not None
                else LibraryClient(Path(library), command=_reader_command(None))
            ) as helper:
                selected = cast(
                    "dict[str, object] | None", helper.call("projects.get", id=project)["project"]
                )
            environment = selected.get("environment") if selected is not None else None
            if isinstance(environment, dict):
                found = identities.get(str(cast("dict[str, object]", environment).get("id")))
                if found is not None:
                    return found
    return None


def stop_managed_engine(target: OpenTarget) -> None:
    from .environment_runtime import stop_engine

    stop_engine(target.root, target.engine)


def managed_engine_stopped(target: OpenTarget) -> bool:
    """True when the installation's record says its engine is stopped, as after a stop."""
    from .environment_runtime import engine_status

    try:
        rows = engine_status(target.root)
    except (OSError, ValueError):
        return False
    return any(row["name"] == target.engine and row["state"] == "stopped" for row in rows)


async def start_managed_engine(target: OpenTarget, found: Callable[[str], None]) -> str:
    """Start (or adopt) the installation's engine; return its supervisor address.

    ``found`` receives the supervisor address as soon as the engine's record
    names it, so startup progress can be read while the start is running.
    """
    from .environment_runtime import engine_status
    from .environment_state import EnvironmentError

    def address() -> str | None:
        for row in engine_status(target.root):
            if row["name"] == target.engine and row["state"] in {"starting", "ready"}:
                return cast(str, row["url"])
        return None

    adopted_starting = False
    while True:
        assignments = await asyncio.to_thread(engine_status, target.root)
        current = next((row for row in assignments if row["name"] == target.engine), None)
        if current is not None and current["state"] == "ready":
            url = cast("str", current["url"])
            found(url)
            return url
        if current is None or current["state"] != "starting":
            if adopted_starting and current is not None and current["state"] == "failed":
                raise EnvironmentError("engine failed while starting")
            break
        adopted_starting = True
        url = current.get("url")
        if isinstance(url, str) and url:
            found(url)
        await asyncio.sleep(0.25)
    gpus = next(
        (
            tuple(cast("list[str]", row["gpus"]))
            for row in assignments
            if row["name"] == target.engine
        ),
        (),
    )
    arguments = [
        "--root",
        str(target.root),
        "start",
        "--engine",
        target.engine,
        *(argument for gpu in gpus for argument in ("--gpu", gpu)),
        "--yes",
        "--json",
    ]
    context = installation_context(target.root)
    command = (
        [sys.executable, "-I", "-m", "dinkster_supervisor.environment", *arguments]
        if context is None
        else context.environment_command(*arguments)
    )
    launching = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
        )
    )
    output = None
    try:
        # Even cancellation during spawn must recover ownership of the start CLI.
        process = await asyncio.shield(launching)
        output = asyncio.create_task(process.communicate())
        while not output.done():
            with contextlib.suppress(OSError, ValueError):
                url = await asyncio.to_thread(address)
                if url is not None:
                    found(url)
            await asyncio.wait((output,), timeout=0.25)
        stdout, _ = output.result()
    except asyncio.CancelledError:
        process = await launching
        if process.returncode is None and context is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
        # Reap the writer before stop can trust an absent or previous runtime record.
        if output is None:
            await process.communicate()
        else:
            await output
        if context is not None:
            await asyncio.to_thread(stop_managed_engine, target)
        raise
    try:
        result = cast("dict[str, object]", json.loads(stdout))
    except ValueError:
        result = {}
    if process.returncode != 0 or not isinstance(result.get("url"), str):
        reason = result.get("reason")
        raise EnvironmentError(
            str(result.get("error") or f"engine start exited {process.returncode}"),
            reason=cast(dict[str, str], reason) if isinstance(reason, dict) else None,
        )
    return cast(str, result["url"])


class Home:
    """Which installation is open, and the link the proxy follows to its engine."""

    def __init__(
        self,
        *,
        installations: Callable[[], frozenset[Path]] = known_installations,
        start: StartEngine = start_managed_engine,
        stop: StopEngine = stop_managed_engine,
        stopped: EngineStopped = managed_engine_stopped,
        control: ControlEngine | None = None,
        watch_interval: float = _WATCH_INTERVAL,
        default_root: Path | None = None,
    ) -> None:
        self.link = EngineLink(state="stopped")
        self.home_id = uuid4().hex
        self.selection_epoch = 0
        self.target: OpenTarget | None = None
        self.opened: list[OpenTarget] = []
        """Every engine this process opened, in order; shutdown stops them all."""
        self._installations = installations
        self._discovering: asyncio.Task[frozenset[Path]] | None = None
        self.default_root = (default_root or dinkster_home() / "project").resolve()
        self._start = start
        self._stop = stop
        self._stopped = stopped
        self._control = control
        self._supervisor_instance: str | None = None
        self._watch_interval = watch_interval
        self._task: asyncio.Task[None] | None = None
        self._on_change: list[Callable[[], Awaitable[None]]] = []
        self.readers = LibraryReaders(
            lambda: not self.setup.busy and self.link.state != "starting", self._installations
        )
        self.on_change(self._retire_readers)
        self._changing = asyncio.Lock()
        self.setup = SetupJobs(
            lambda root: self.open(root, "main"),
            prepare=self._prepare_setup,
            installations=self._installations,
            updated=self._updated,
            moving=self._moving,
            moved=self._moved,
            removed=self._removed,
        )

    async def _removed(self, root: Path) -> None:
        async with self._changing:
            self.opened = [target for target in self.opened if target.root != root]
            if self.target is not None and self.target.root == root:
                await self._cancel()
                self.target = None
                self._set(state="stopped", base_url="")

    async def _moving(self, root: Path) -> None:
        async with self._changing:
            if self.target is not None and self.target.root == root:
                await self._cancel()
                self._set(state="stopped", base_url="")

    async def _moved(self, source: Path, destination: Path) -> None:
        from .environment_runtime import engine_status

        async with self._changing:
            if self.default_root == source:
                self.default_root = destination
            self.opened = [
                OpenTarget(destination, target.engine) if target.root == source else target
                for target in self.opened
            ]
            if self.target is not None and self.target.root == source:
                self.target = OpenTarget(destination, self.target.engine)
                engines = await asyncio.to_thread(engine_status, destination)
                if any(
                    row["name"] == self.target.engine and row["state"] == "ready" for row in engines
                ):
                    await self._replace_locked(self.target)
                else:
                    await self._cancel()
                    self._set(state="stopped", base_url="")

    async def _updated(self, root: Path) -> None:
        from .environment_runtime import engine_status

        async with self._changing:
            if self.target is None or self.target.root != root:
                return
            engines = await asyncio.to_thread(engine_status, root)
            if any(
                row["name"] == self.target.engine and row["state"] == "ready" for row in engines
            ):
                await self._replace_locked(self.target)
            else:
                await self._cancel()
                self._set(state="stopped", base_url="")

    def on_change(self, callback: Callable[[], Awaitable[None]]) -> None:
        self._on_change.append(callback)

    async def _retire_readers(self) -> None:
        await asyncio.to_thread(self.readers.retire)

    async def _prepare_setup(self) -> None:
        # The setup transaction starts and health-checks its engine before Home opens it.
        for callback in self._on_change:
            await callback()

    @property
    def engine_absent(self) -> bool:
        """No engine is starting or running for the open installation, if any."""
        return self.link.state != "starting" and (self._task is None or self._task.done())

    async def native_caller(
        self, request: web.Request, signer: Ed25519PrivateKey | None
    ) -> NativeCaller | None:
        import base64

        from dinkster_security.auth import NativeCaller, caller_is_local, entry_request_id
        from dinkster_security.browser_account import ACCOUNT_COOKIE

        target = self.target
        control = self._control
        if control is None or signer is None or target is None:
            return None
        supervisor = self._supervisor_instance
        if self.link.state == "stopped":
            stopped = await asyncio.to_thread(self._stopped, target)
            _require_admitted_selection(request)
            if stopped:
                return None
            try:
                status = await asyncio.to_thread(control, target.root, target.engine, "status")
            except Exception as exc:
                raise web.HTTPServiceUnavailable(text="native authority unavailable") from exc
            supervisor = cast("str | None", status.get("instance"))
        if not isinstance(supervisor, str) or not supervisor:
            raise web.HTTPServiceUnavailable(text="native authority unavailable")
        key = base64.b64encode(signer.public_key().public_bytes_raw()).decode("ascii")
        _require_admitted_selection(request)
        try:
            binding = await asyncio.to_thread(
                control,
                target.root,
                target.engine,
                "bind-entry",
                supervisor,
                entry_public_key=key,
            )
        except Exception as exc:
            # A confirmed stopped record admits a new request through Home.
            # An unresponsive or replaced supervisor is not a stopped one.
            stopped = await asyncio.to_thread(self._stopped, target)
            _require_admitted_selection(request)
            if stopped:
                return None
            raise web.HTTPServiceUnavailable(text="native authority unavailable") from exc
        if binding.get("instance") != supervisor or binding.get("trustedEntry") != key:
            raise web.HTTPServiceUnavailable(text="native authority mismatch")
        generation = binding.get("generation")
        if type(generation) is not int or generation < 1:
            raise web.HTTPServiceUnavailable(text="invalid native authority generation")
        authority_host = binding.get("authorityHost")
        if not isinstance(authority_host, str) or authority_host not in {"supervisor", "sibling"}:
            raise web.HTTPServiceUnavailable(text="invalid native authority host")
        _require_admitted_selection(request)

        async def call(operation: str, arguments: dict[str, object]) -> dict[str, object]:
            result = await asyncio.to_thread(
                control,
                target.root,
                target.engine,
                operation,
                supervisor,
                entry_public_key=key,
                arguments=arguments,
                generation=generation,
                authority_host=authority_host,
            )
            if operation == "current-caller" and request.method in {"GET", "HEAD"}:
                _require_admitted_selection(request)
            return result

        caller = await NativeCaller.resolve(
            call,
            {
                "method": request.method,
                "path": request.path,
                "requestId": entry_request_id(request),
                "authorization": request.headers.get("Authorization"),
                "cookie": request.cookies.get(ACCOUNT_COOKIE),
                "ticket": request.query.get("ticket"),
                "localToMachine": caller_is_local(request),
                "originAllowed": True,
                "agent": request.headers.get("X-Dinkster-Actor-Kind") == "agent",
                "websocket": request.headers.get("Upgrade", "").lower() == "websocket",
            },
        )
        try:
            _require_admitted_selection(request)
        except BaseException:
            with contextlib.suppress(Exception):
                await caller.close()
            raise
        request[_NATIVE_TARGET_KEY] = target
        request[_NATIVE_INSTANCE_KEY] = supervisor
        return caller

    async def open(
        self,
        root: Path,
        engine: str,
        *,
        authorize: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        resolved = await asyncio.to_thread(resolve_installation_root, root)
        if not root.is_absolute() or resolved not in await asyncio.to_thread(self._installations):
            raise LookupError("not an installation Dinkster knows")
        async with self._changing:
            if authorize is not None:
                await authorize()
            await self._replace_locked(OpenTarget(resolved, engine))

    async def installations(self) -> frozenset[Path]:
        """Every installation Dinkster knows; ValueError when the registry cannot be read."""
        if self._discovering is None or self._discovering.done():
            self._discovering = asyncio.create_task(asyncio.to_thread(self._installations))
        # A disconnected reader must not cancel discovery for the other Home requests.
        return await asyncio.shield(self._discovering)

    async def installation_count(self) -> int | None:
        with contextlib.suppress(ValueError):
            return len(await self.installations())
        return None

    async def restart(
        self,
        *,
        authorize: Callable[[], Awaitable[None]] | None = None,
        expected_instance: str | None = None,
    ) -> None:
        """Restart the open engine under its own supervisor, or open it again without one.

        With nothing open, open the default installation: the one ``dinkster``
        opens when the registry lists it, else the only one listed.
        """
        async with self._changing:
            if self.target is None:
                known = await asyncio.to_thread(self._installations)
                target = OpenTarget(self._default_installation(known), "main")
                if authorize is not None:
                    await authorize()
                await self._replace_locked(target)
                return
            target = self.target
            replace_process = installation_context(
                target.root
            ) is not None or await asyncio.to_thread((target.root / "pack-sandbox.json").exists)
            if authorize is not None:
                await authorize()
            self.selection_epoch += 1
            if replace_process:
                await self._stop_locked(expected_instance=expected_instance)
                await self._replace_locked(target)
                return
            if self._task is not None and not self._task.done() and self.link.state != "starting":
                if self._control is not None:
                    task = self._task
                    await asyncio.to_thread(
                        self._control,
                        target.root,
                        target.engine,
                        "restart",
                        expected_instance or self._supervisor_instance,
                    )
                    if self._task is task:
                        self._set(state="starting")
                    return
                timeout = aiohttp.ClientTimeout(total=10)
                with contextlib.suppress(aiohttp.ClientError, TimeoutError):
                    async with (
                        aiohttp.ClientSession(timeout=timeout) as session,
                        session.post(self.link.base_url + "/supervisor/engine/restart") as response,
                    ):
                        if response.status == 200:
                            self._set(state="starting")
                            return
            await self._replace_locked(target, expected_instance=expected_instance)

    def _default_installation(self, known: frozenset[Path]) -> Path:
        if self.default_root in known:
            return self.default_root
        if len(known) == 1:
            (root,) = known
            return root
        if not known:
            raise LookupError("No installation is set up on this machine.")
        raise LookupError(
            "More than one installation exists and none is the default. "
            "Open one with dinkster --root."
        )

    async def provisional_nodes(
        self, project: str | None, library: Path | None = None
    ) -> dict[str, object] | None:
        """The node table recorded by the engine an editor of ``project`` would reach.

        That is the open engine; with none open, the main engine of the
        project's installation, else of the installation restart would open.
        """
        target = self.target
        if target is None:
            try:
                known = await asyncio.to_thread(self._installations)
                if library is not None:
                    known = frozenset(
                        [
                            root
                            for root in known
                            if await asyncio.to_thread(installation_library, root)
                            == library.resolve()
                        ]
                    )
                root = (
                    await asyncio.to_thread(project_installation, project, known, self.readers)
                    if project is not None
                    else None
                ) or self._default_installation(known)
            except (LookupError, ValueError):
                return None
            target = OpenTarget(root, "main")
        return await asyncio.to_thread(recorded_node_table, target)

    async def stop_open(
        self,
        *,
        authorize: Callable[[], Awaitable[None]] | None = None,
        authorize_effect: Callable[[], Awaitable[None]] | None = None,
        expected_instance: str | None = None,
        prepare_completion: Callable[[], Awaitable[str | None]] | None = None,
    ) -> None:
        """Stop the open engine and leave its installation open, so restart starts it again."""
        async with self._changing:
            if authorize is not None:
                await authorize()
            completion = await prepare_completion() if prepare_completion is not None else None
            await self._stop_locked(
                expected_instance=expected_instance,
                shutdown_completion=completion,
                authorize_effect=authorize_effect,
            )

    async def _stop_locked(
        self,
        *,
        expected_instance: str | None = None,
        shutdown_completion: str | None = None,
        authorize_effect: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        target = self.target
        if target is None:
            raise LookupError("No installation is open.")
        instance = expected_instance or self._supervisor_instance
        self.selection_epoch += 1
        await self._cancel()
        self._set(state="stopped", base_url="")
        for callback in self._on_change:
            await callback()
        if authorize_effect is not None:
            await authorize_effect()
        if self._control is not None and instance is not None:
            await asyncio.to_thread(
                self._control,
                target.root,
                target.engine,
                "stop",
                instance,
                shutdown_completion=shutdown_completion,
            )
        else:
            await asyncio.to_thread(self._stop, target)

    async def shutdown(
        self,
        *,
        authorize: Callable[[], Awaitable[None]] | None = None,
        authorize_effect: Callable[[], Awaitable[None]] | None = None,
        expected_instance: str | None = None,
        prepare_completion: Callable[[], Awaitable[str | None]] | None = None,
    ) -> tuple[list[OpenTarget], dict[OpenTarget, str]]:
        """Stop every engine this process opened; return those stopped and those that failed."""
        if authorize is not None:
            await authorize()
        await self.setup.close()
        async with self._changing:
            if authorize is not None:
                await authorize()
            stopped: list[OpenTarget] = []
            failed: dict[OpenTarget, str] = {}
            instances: dict[OpenTarget, str] = {}
            if self._control is not None:
                for target in self.opened:
                    try:
                        if await asyncio.to_thread(self._stopped, target):
                            stopped.append(target)
                            continue
                        status = await asyncio.to_thread(
                            self._control,
                            target.root,
                            target.engine,
                            "status",
                            expected_instance if target == self.target else None,
                        )
                        instance = status.get("instance")
                        if not isinstance(instance, str) or not instance:
                            raise ValueError("engine supervisor identity is unavailable")
                        instances[target] = instance
                    except Exception as error:  # noqa: BLE001 - each failure is reported
                        failed[target] = str(error) or type(error).__name__
                if authorize is not None:
                    await authorize()
            completion = await prepare_completion() if prepare_completion is not None else None
            authority_target = self.target
            self.selection_epoch += 1
            await self._cancel()
            self._set(state="stopped", base_url="")
            for callback in self._on_change:
                await callback()
            for target in self.opened:
                if target in stopped or target in failed:
                    continue
                if authorize_effect is not None:
                    await authorize_effect()
                try:
                    if self._control is not None:
                        await asyncio.to_thread(
                            self._control,
                            target.root,
                            target.engine,
                            "stop",
                            instances[target],
                            shutdown_completion=completion if target == authority_target else None,
                        )
                    else:
                        await asyncio.to_thread(self._stop, target)
                except Exception as error:  # noqa: BLE001 - each failure is reported to the caller
                    failed[target] = str(error) or type(error).__name__
                else:
                    stopped.append(target)
            return stopped, failed

    async def close(self) -> None:
        await self.setup.close()
        await self._cancel()
        await asyncio.to_thread(self.readers.close)

    async def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._supervisor_instance = None

    async def _replace_locked(
        self, target: OpenTarget, *, expected_instance: str | None = None
    ) -> None:
        job = self.setup.active_job
        if (
            job is not None
            and job.get("operation") == "remove"
            and job.get("root") == str(target.root)
            and (self.setup.busy or job.get("state") == "completed")
        ):
            raise ValueError("The installation is being removed.")
        self.selection_epoch += 1
        await self._cancel()
        self._supervisor_instance = expected_instance
        self.target = target
        if target not in self.opened:
            self.opened.append(target)
        self._set(state="starting", base_url="")
        for callback in self._on_change:
            await callback()
        self._task = asyncio.create_task(self._run(target, expected_instance))

    def _set(
        self,
        *,
        state: str,
        base_url: str | None = None,
        detail: str = "",
        reason: dict[str, str] | None = None,
    ) -> None:
        self.link.state = state
        self.link.detail = detail
        self.link.reason = reason
        if base_url is not None:
            self.link.base_url = base_url
        if state != "ready":
            self.link.progress = None

    async def _run(self, target: OpenTarget, expected_instance: str | None = None) -> None:
        timeout = aiohttp.ClientTimeout(total=5)
        async with aiohttp.ClientSession(timeout=timeout) as session:

            async def engine_status(*, check_endpoint: bool = False) -> dict[str, object] | None:
                """The engine supervisor's status, or None once it does not answer."""
                nonlocal expected_instance
                try:
                    if self._control is not None and not check_endpoint:
                        status = await asyncio.to_thread(
                            self._control, target.root, target.engine, "status", expected_instance
                        )
                        if expected_instance is None:
                            expected_instance = cast("str", status["instance"])
                        self._supervisor_instance = expected_instance
                        if (
                            installation_context(target.root) is not None
                            and await engine_status(check_endpoint=True) is None
                        ):
                            return None
                    else:
                        async with session.get(self.link.base_url + STATUS_PATH) as response:
                            response.raise_for_status()
                            status = await response.json()
                except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
                    return None
                if not isinstance(status, dict):
                    return None
                body = cast("dict[str, object]", status)
                if expected_instance is not None and body.get("instance") != expected_instance:
                    return None
                return body if body.get("state") in {"starting", "ready", "failed"} else None

            starting = asyncio.create_task(self._start(target, self._found))
            try:
                while not starting.done():
                    if self.link.base_url and (status := await engine_status()) is not None:
                        # A usable listener can precede launcher readiness. Keep starting
                        # until it completes so a caller can stop a ready engine safely.
                        if installation_context(target.root) is None and status["state"] != "ready":
                            self.link.state = cast(str, status["state"])
                        self.link.progress = progress_from_health(
                            {"composition": status.get("progress")}
                        )
                    await asyncio.wait((starting,), timeout=self._watch_interval)
                url = starting.result()
                if (context := installation_context(target.root)) is not None:
                    connection = cast(
                        "dict[str, str]",
                        await asyncio.to_thread(
                            context.call, target.root, "connection", target.engine
                        ),
                    )
                    expected_instance = connection["instance"]
                    self.link.base_url = url.rstrip("/")
                    if (
                        connection["url"].rstrip("/") != self.link.base_url
                        or await engine_status(check_endpoint=True) is None
                    ):
                        raise RuntimeError(
                            "The WSL engine is not reachable at its Windows address. "
                            "Another Windows process may be using its port."
                        )
                if self._control is not None and await engine_status() is None:
                    raise RuntimeError("engine supervisor identity is not verified")
            except Exception as error:  # noqa: BLE001 - every start failure is reported in status
                from .environment_state import EnvironmentError

                log.warning("opening %s failed: %s", target.root, error)
                self._set(
                    state="failed",
                    detail=str(error),
                    reason=(error.reason if isinstance(error, EnvironmentError) else None)
                    or {"code": "startup-failed"},
                )
                return
            finally:
                if not starting.done():
                    starting.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await starting
            self.link.base_url = url.rstrip("/")
            self._set(state="ready")
            log.info("engine %s of %s is open at %s", target.engine, target.root, url)
            while (status := await engine_status()) is not None:
                self.link.state = cast(str, status["state"])
                self.link.detail = str(status.get("detail", ""))
                self.link.reason = (
                    cast(dict[str, str], status["reason"])
                    if isinstance(status.get("reason"), dict)
                    else None
                )
                self.link.progress = progress_from_health({"composition": status.get("progress")})
                await asyncio.sleep(self._watch_interval)
            self._set(
                state="failed",
                detail="the engine stopped answering",
                reason={"code": "engine-unresponsive"},
            )
            for callback in self._on_change:
                await callback()
            # A deliberate stop closes the engine's listener before its record
            # says stopped; reread the record for as long as such a stop may take.
            deadline = asyncio.get_running_loop().time() + _STOP_GRACE
            while asyncio.get_running_loop().time() < deadline:
                if await asyncio.to_thread(self._stopped, target):
                    self._set(state="stopped", base_url="")
                    return
                await asyncio.sleep(self._watch_interval)

    def _found(self, url: str) -> None:
        if not self.link.base_url:
            self.link.base_url = url.rstrip("/")


@dataclass
class Frontends:
    """The shared frontend, and the installation frontend address once it listens."""

    shared: FrontendSource | None
    installation_url: str = ""
    installation_warning: str = ""


class _EngineOpening(Exception):
    """An engine started after the request reached the library routes."""


class HomeLibrary:
    """The shared library, through a helper started on first use.

    The process closes it before handing library routes to an engine or
    installation maintenance. A failed operation is never replayed.
    """

    def __init__(
        self,
        root: Path,
        usable: Callable[[], bool],
        target: Callable[[], OpenTarget | None] = lambda: None,
    ) -> None:
        self.root = root
        self._native_root = root
        self._target = target
        self._usable = usable
        self._client: AsyncLibraryClient | None = None
        self._binding: tuple[Path, WslContext | None] | None = None
        self._lock = asyncio.Lock()

    async def call(self, operation: str, **arguments: object) -> dict[str, object]:
        """Raises _EngineOpening when an engine is starting or running."""
        async with self._lock:
            if not self._usable():
                raise _EngineOpening
            target = self._target()
            context = None if target is None else installation_context(target.root)
            root = self._native_root
            if context is not None and target is not None:
                guest = await asyncio.to_thread(context.call, target.root, "library-root")
                root = context.windows_path(cast("str", guest))
            elif target is not None:
                root = await asyncio.to_thread(installation_library, target.root)
            binding = (root, context)
            if self._client is not None and self._binding != binding:
                old, self._client = self._client, None
                await old.close()
            if self._client is None:
                self.root = root
                command = await asyncio.to_thread(_reader_command, context)
                if context is None:
                    await asyncio.to_thread(self.root.mkdir, parents=True, exist_ok=True)
                self._client = await AsyncLibraryClient.start(self.root, command=command)
                self._binding = binding
            try:
                return await self._client.call(operation, **arguments)
            except LibraryError as error:
                if error.code in {"disconnected", "timeout", "binding", "message"}:
                    failed, self._client = self._client, None
                    await failed.close()
                raise

    async def close(self) -> None:
        async with self._lock:
            if self._client is not None:
                old, self._client = self._client, None
                await old.close()


async def _served_bytes(
    library: HomeLibrary, request: web.Request, digest: str, role: str
) -> web.Response:
    """The bytes of a listed project's saved workflow, or the preview of its output."""
    served = await library.call("assets.served", digest=digest)
    if served["role"] != role:
        raise LibraryError("missing", f"asset is not a listed project's {role}")
    preview = request.path.endswith("/preview")
    size = PREVIEW_EDGE
    if role == "output":
        if set(request.query) - {"size"} or len(request.query.getall("size", [])) > 1:
            raise ValueError("thumbnail accepts only one optional size")
        size = PREVIEW_EDGE if preview else int(request.query.get("size", "256"))
        if size not in THUMBNAIL_SIZES:
            raise ValueError("thumbnail size must be 128, 256 or 512")
    etag = f'"{digest}"' if role == "workflow" else thumbnail_etag(digest, size, preview=preview)
    headers = {"ETag": etag, "Cache-Control": "private, max-age=31536000, immutable"}
    held = library.root / "vault" / digest[7:9] / digest[7:]
    try:
        if role == "workflow":
            data = await asyncio.to_thread(held.read_bytes)
            if digest_bytes(data) != digest:
                raise ContentMismatch(digest)
            media_type = cast(str, served["mediaType"])
        else:
            result = await asyncio.to_thread(file_thumbnail, held, digest, size)
            data = result.image if preview else result.body
            media_type = PREVIEW_MEDIA_TYPE if preview else result.media_type
            if result.duration is not None:
                headers["Duration"] = str(result.duration)
            if result.source_size is not None:
                headers["X-Dinkster-Source-Size"] = "{}x{}".format(*result.source_size)
    except ThumbnailUnavailable as error:
        raise LibraryError("missing", str(error)) from None
    except OSError:
        raise LibraryError("missing", "asset not held here") from None
    except ContentMismatch:
        return web.json_response(
            {"error": f"asset content on disk no longer matches {digest}"},
            status=409,
            headers={"Cache-Control": "no-store"},
        )
    if any(tag.value in (etag.strip('"'), "*") for tag in (request.if_none_match or ())):
        return web.Response(status=304, headers=headers)
    return web.Response(body=data, content_type=media_type, headers=headers)


async def _answer_from_library(request: web.Request) -> web.Response | None:
    """Answer a library route with no engine ready; None when the path is not one."""
    from dinkster_security.auth import machine_access_enabled, principal_for

    def include_details() -> bool:
        return (
            not machine_access_enabled(request)
            or "see-machine-details" in principal_for(request).machine_permissions
        )

    def public_body(body: dict[str, object]) -> dict[str, object]:
        return project_response(body, include_paths=include_details())

    library = request.app[LIBRARY_KEY]
    parts = request.path.split("/")[1:]
    if library is None or parts[:2] not in (
        ["api", "projects"],
        ["api", "library"],
        ["api", "assets"],
    ):
        return None
    method = request.method
    statuses = ERROR_STATUS
    try:
        if parts[1] == "assets":
            if (
                method != "GET"
                or len(parts) not in (3, 4)
                or parts[3:] not in ([], ["preview"], ["thumbnail"])
            ):
                return None
            role = "output" if len(parts) == 4 else "workflow"
            return await _served_bytes(library, request, parts[2], role)
        if parts == ["api", "library"] and method == "GET":
            statuses = LIST_ERROR_STATUS
            result = await library.call("records.list", **library_list_call(request.query))
            if result["cursor"] is None:
                del result["cursor"]
            return web.json_response(result)
        if parts[1] != "projects" or len(parts) > 4 or "" in parts[2:]:
            return None
        identifier = parts[2] if len(parts) > 2 else None
        if len(parts) == 4:
            assert identifier is not None
            if (parts[3], method) not in (
                ("outputs", "GET"),
                ("usage", "GET"),
                ("removal", "GET"),
                ("needs", "GET"),
                ("opened", "POST"),
            ):
                return None
            if parts[3] == "opened":
                return web.json_response(
                    public_body(await library.call("projects.opened", id=identifier))
                )
            if parts[3] == "usage":
                return web.json_response(await library.call("projects.usage", id=identifier))
            if parts[3] == "removal":
                result = await library.call("projects.removal", id=identifier)
                return web.json_response(
                    public_body({**result, "runs": 0, "sessions": 0}),
                    headers={"Cache-Control": "no-store"},
                )
            if parts[3] == "needs":
                return web.json_response(
                    await library.call("projects.needs", id=identifier),
                    headers={"Cache-Control": "no-store"},
                )
            result = await library.call("assets.list", **outputs_call(identifier, request.query))
            return web.json_response(result)
        if method not in ({"GET", "POST"} if identifier is None else {"GET", "PATCH", "DELETE"}):
            return None
        body: object = {}
        if method != "GET":
            try:
                if method == "POST" and identifier is None:
                    request = request.clone(client_max_size=MAX_MESSAGE)
                body = await request.json()
            except ValueError as error:
                return web.json_response({"error": f"invalid JSON: {error}"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "request body must be an object"}, status=400)
        operation, arguments = project_call(
            method, identifier, request.query, cast("dict[str, object]", body)
        )
        return web.json_response(public_body(await library.call(operation, **arguments)))
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    except LibraryError as error:
        mutating = method in {"POST", "PATCH", "DELETE"} and parts[3:] != ["opened"]
        return web.json_response(
            library_error_body(error, mutating=mutating, include_details=include_details()),
            status=statuses.get(error.code, 503),
        )
    except _EngineOpening:
        return None


HOME_KEY: web.AppKey[Home] = web.AppKey("home")
_SELECTION_EPOCH_KEY: web.RequestKey[int] = web.RequestKey("home_selection_epoch")
_NATIVE_TARGET_KEY: web.RequestKey[OpenTarget] = web.RequestKey("home_native_target")
_NATIVE_INSTANCE_KEY: web.RequestKey[str] = web.RequestKey("home_native_instance")
FRONTENDS_KEY: web.AppKey[Frontends] = web.AppKey("home_frontends")
INSTALLATION_KEY: web.AppKey[bool] = web.AppKey("home_installation_frontend")
DEV_SESSION_KEY: web.AppKey[aiohttp.ClientSession] = web.AppKey("home_dev_session")
LIBRARY_KEY: web.AppKey[HomeLibrary | None] = web.AppKey("home_library")
EXIT_KEY: web.AppKey[Callable[[], None]] = web.AppKey("home_exit")
OPEN_FOLDER_KEY: web.AppKey[Callable[[Path], Awaitable[None]] | None] = web.AppKey(
    "home_open_folder"
)


async def _served(request: web.Request) -> FrontendSource | None:
    """The frontend this address serves: the shared one, or the open installation's own."""
    if not request.app[INSTALLATION_KEY]:
        return request.app[FRONTENDS_KEY].shared
    target = request.app[HOME_KEY].target
    if target is None:
        return None
    found = await asyncio.to_thread(installation_frontend, target.root, target.engine)
    return found.source


def _require_admitted_selection(request: web.Request) -> None:
    if request[_SELECTION_EPOCH_KEY] != request.app[HOME_KEY].selection_epoch:
        raise web.HTTPConflict(
            text='{"error":"engine-selection-changed"}', content_type="application/json"
        )


async def _route(request: web.Request) -> web.StreamResponse:
    source = await _served(request)
    _require_admitted_selection(request)
    if source is not None and source.kind == "dev":
        if not is_engine_path(request.path):
            return await proxy_dev(request, request.app[DEV_SESSION_KEY], source.location)
    elif (
        source is not None
        and request.method in {"GET", "HEAD"}
        and request.headers.get("Upgrade", "").lower() != "websocket"
    ):
        asset = frontend_file(Path(source.location), request.path)
        if asset is not None:
            return asset
    if source is None and request.path == "/":
        return web.json_response({"error": "no-frontend", "status": STATUS_PATH}, status=503)
    home = request.app[HOME_KEY]
    if home.engine_absent and (answer := await _answer_from_library(request)):
        return answer
    if request.method == "POST" and request.path == "/api/mounts/resolve-path":
        refused = await _check_execution_binding(request)
        if refused is not None:
            return refused
        headers = request.headers.copy()
        del headers["X-Dinkster-Execution"]
        request = request.clone(headers=headers)
    _require_admitted_selection(request)
    # No suspension after binding validation: the proxy captures this selection's
    # URL and registers for selection-change cancellation before its first await.
    origin = request.headers.get("Origin")
    if origin is not None and home.link.base_url:
        # The origin check already passed; the engine sees the request as its own page's.
        headers = request.headers.copy()
        headers["Origin"] = str(URL(home.link.base_url).origin())
        request = request.clone(headers=headers)
    return await proxy_to_engine(request)


def _execution_host() -> dict[str, str | None]:
    """Host namespace facts, not authority to grant a caller native file access."""
    if sys.platform == "linux":
        kernel = platform.release().lower()
        if "microsoft" in kernel or "wsl" in kernel:
            marker = Path("/etc/dinkster-desktop-owner")
            try:
                distribution = marker.read_text("ascii").strip()
                if (
                    "wsl2" in kernel
                    and not marker.is_symlink()
                    and re.fullmatch(r"Dinkster-Desktop-[a-f0-9]{12}", distribution)
                ):
                    return {"kind": "wsl2", "distribution": distribution}
            except (OSError, ValueError):
                pass
            return {"kind": "unknown", "distribution": None}
    return {"kind": "native", "distribution": None}


async def _execution_status(request: web.Request) -> dict[str, object] | None:
    from .environment_runtime import engine_provenance

    home = request.app[HOME_KEY]
    project = request.query.get("project", "")
    target, epoch, url = home.target, home.selection_epoch, home.link.base_url
    if (
        target is None
        or home.link.state != "ready"
        or len(request.query.getall("project", [])) != 1
        or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", project) is None
    ):
        return None
    unknown: dict[str, object] = {
        "project": None,
        "host": {"kind": "unknown", "distribution": None},
        "installation": None,
        "engine": None,
        "filesystem": None,
    }
    try:
        before = await asyncio.to_thread(engine_provenance, target.root, target.engine)
        if before is None:
            return unknown
        engine = cast("dict[str, object]", before["engine"])
        if engine["url"] != url:
            return unknown
        host = _execution_host()
        async with request.app[SESSION_KEY].get(
            f"{url}/api/projects/{project}",
            timeout=aiohttp.ClientTimeout(total=5),
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                return None
            body: object = await response.json()
        raw = cast("dict[str, object]", body).get("project") if isinstance(body, dict) else None
        if not isinstance(raw, dict):
            return None
        record = cast("dict[str, object]", raw)
        if (
            record.get("id") != project
            or record.get("deleted") is not False
            or type(record.get("revision")) is not int
        ):
            return None
        installation = cast("dict[str, object]", before["installation"])
        environment = record.get("environment")
        if environment is not None and (
            not isinstance(environment, dict)
            or cast("dict[str, object]", environment).get("id") != installation["id"]
        ):
            return None
        after = await asyncio.to_thread(engine_provenance, target.root, target.engine)
        if (
            before != after
            or home.target != target
            or home.selection_epoch != epoch
            or home.link.state != "ready"
            or home.link.base_url != url
            or _execution_host() != host
        ):
            return None
        binding = digest_bytes(
            json.dumps(
                [home.home_id, epoch, host, before, project, record["revision"], environment],
                sort_keys=True,
            ).encode()
        )
        return {
            "project": {"id": project, "revision": record["revision"]},
            "host": host,
            "installation": installation,
            "engine": engine,
            "filesystem": ({"binding": binding} if host["kind"] in {"native", "wsl2"} else None),
        }
    except (OSError, ValueError, aiohttp.ClientError, TimeoutError):
        return None


async def _check_execution_binding(request: web.Request) -> web.Response | None:
    headers = request.headers.getall("X-Dinkster-Execution", [])
    try:
        expected: object = json.loads(headers[0]) if len(headers) == 1 else None
    except ValueError:
        expected = None
    project = (
        cast("dict[str, object]", expected).get("project") if isinstance(expected, dict) else None
    )
    identifier = cast("dict[str, object]", project).get("id") if isinstance(project, dict) else None
    if (
        not isinstance(identifier, str)
        or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", identifier) is None
    ):
        return web.json_response(
            {"error": "execution-binding-invalid", "message": "A validated execution is required."},
            status=400,
            headers={"Cache-Control": "no-store"},
        )
    current = await _execution_status(
        request.clone(rel_url=request.rel_url.with_query({"project": identifier}))
    )
    if (
        current is None
        or current["filesystem"] is None
        or json.dumps(current, sort_keys=True) != json.dumps(expected, sort_keys=True)
    ):
        return web.json_response(
            {
                "error": "execution-binding-mismatch",
                "message": "The selected execution no longer matches the validated binding.",
            },
            status=409,
            headers={"Cache-Control": "no-store"},
        )
    return None


async def _handle_status(request: web.Request) -> web.Response:
    from dinkster_security.auth import machine_access_enabled, principal_for

    from .environment_stores import installation_id, installation_locator, installation_name

    home = request.app[HOME_KEY]
    if (
        machine_access_enabled(request)
        and "see-machine-details" not in principal_for(request).machine_permissions
    ):
        return web.json_response(
            {"protocol": PROTOCOL_VERSION, "state": home.link.state, "role": "home"}
        )
    count = await home.installation_count()
    execution = await _execution_status(request)
    status = home.link.status_wire()
    status["role"] = "home"
    status["supervisor"] = {"pid": os.getpid()}
    status["homeId"] = home.home_id
    status["execution"] = execution
    if home.target is not None:
        opened = home.target.wire()
        with contextlib.suppress(OSError, ValueError):
            opened["locator"] = await asyncio.to_thread(installation_locator, home.target.root)
            identity = await asyncio.to_thread(installation_id, home.target.root)
            if identity != str(home.target.root):
                opened["installationId"] = identity
            if name := await asyncio.to_thread(installation_name, home.target.root):
                opened["name"] = name
        status["open"] = opened
    frontends = request.app[FRONTENDS_KEY]
    if frontends.shared is not None:
        status["frontend"] = frontends.shared.location
        status["frontendKind"] = frontends.shared.kind
    if frontends.installation_url:
        status["installationFrontend"] = frontends.installation_url
    if frontends.installation_warning:
        status["installationFrontendWarning"] = frontends.installation_warning
    if count is not None:
        status["installations"] = count
    instance = request.app[INSTANCE_KEY]
    if instance is not None:
        status["instance"] = instance
    status["openFolder"] = _can_open_folder(request)
    status["projectsFolder"] = str((dinkster_home() / "projects").resolve())
    library_pause: str | None = None
    if (
        home.setup.busy
        and home.setup.active_job is not None
        and home.setup.active_job.get("operation") == "move"
    ):
        library_pause = "moving"
    else:
        library_service = request.app[LIBRARY_KEY]
        inspected: Path | None = None
        if home.target is not None:
            with contextlib.suppress(OSError, ValueError):
                if installation_context(home.target.root) is None:
                    inspected = await asyncio.to_thread(installation_library, home.target.root)
        elif library_service is not None:
            inspected = library_service.root
        if inspected is not None:
            library_pause = await asyncio.to_thread(inspect_pause, inspected)
    if library_pause is not None:
        status["libraryPause"] = library_pause
        if (
            library_pause == "updating"
            and status.get("state") == "starting"
            and not status.get("detail")
        ):
            status["detail"] = "Updating library..."
    return web.json_response(status)


OpenFolder = Callable[[Path], Awaitable[None]]


def system_open_folder() -> OpenFolder | None:
    """Show a folder in this machine's file manager; None when it has none."""
    if sys.platform == "win32":
        command = ["explorer"]
    elif sys.platform == "darwin":
        command = ["open"]
    elif (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) and shutil.which(
        "xdg-open"
    ):
        command = ["xdg-open"]
    else:
        return None

    async def open_folder(folder: Path) -> None:
        process = await asyncio.create_subprocess_exec(
            *command,
            str(folder),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        # The file manager may outlive the opener; only reap the opener.
        reaping = asyncio.get_running_loop().create_task(process.wait())
        openers.add(reaping)
        reaping.add_done_callback(openers.discard)

    openers: set[asyncio.Task[int]] = set()
    return open_folder


def _can_open_folder(request: web.Request) -> bool:
    from dinkster_security.auth import machine_access_enabled, principal_for

    if request.app[OPEN_FOLDER_KEY] is None:
        return False
    if machine_access_enabled(request):
        return "manage-storage" in principal_for(request).machine_permissions
    if request.remote is None:
        return False
    try:
        return ipaddress.ip_address(request.remote).is_loopback
    except ValueError:
        return False


async def _handle_open_folder(request: web.Request) -> web.Response:
    """Show a project's Files folder, read from its record, never from the request."""
    from dinkster_security.auth import machine_access_enabled, principal_for

    opener = request.app[OPEN_FOLDER_KEY]
    if opener is None or not _can_open_folder(request):
        return web.json_response(
            {"error": "no-file-manager", "message": "no file manager on this machine"}, status=404
        )
    identifier = request.match_info["project"]
    home, library = request.app[HOME_KEY], request.app[LIBRARY_KEY]
    project: object = None
    try:
        if home.engine_absent and library is not None:
            project = (await library.call("projects.get", id=identifier))["project"]
        elif home.link.state == "ready" and home.link.base_url:
            url = f"{home.link.base_url}/api/projects/{identifier}"
            async with request.app[SESSION_KEY].get(url) as response:
                if response.status == 200:
                    project = (await response.json())["project"]
                elif response.status != 404:
                    upstream: object = await response.json(content_type=None)
                    if isinstance(upstream, dict):
                        upstream_map = cast("dict[str, object]", upstream)
                        upstream_code = upstream_map.get("code")
                        if isinstance(upstream_code, str) and upstream_code != "missing":
                            detail = str(
                                upstream_map.get("message") or upstream_map.get("error") or ""
                            )
                            return web.json_response(
                                {
                                    "error": "folder-unavailable",
                                    "code": upstream_code,
                                    "message": detail,
                                },
                                status=response.status,
                            )
        else:
            return web.json_response({"error": "engine-not-ready"}, status=503)
    except LibraryError as error:
        if error.code != "missing":
            return web.json_response(
                {"error": "folder-unavailable", "code": error.code, "message": str(error)},
                status=ERROR_STATUS.get(error.code, 503),
            )
        project = None
    except _EngineOpening:
        return web.json_response({"error": "engine-not-ready"}, status=503)
    except aiohttp.ClientError as error:
        return web.json_response({"error": "folder-unavailable", "message": str(error)}, status=503)
    except (ValueError, KeyError):
        project = None
    record = cast("dict[str, object]", project) if isinstance(project, dict) else {}
    folder = record.get("filesFolder", record.get("folder"))
    if record.get("deleted") is not False or not isinstance(folder, str):
        return web.json_response(
            {"error": "no-folder", "message": "the project has no Files folder"}, status=404
        )
    if not await asyncio.to_thread(Path(folder).is_dir):
        return web.json_response(
            {"error": "no-folder", "message": "the project's Files folder does not exist"},
            status=404,
        )
    if not _can_open_folder(request):
        return web.json_response({"error": "cannot-open"}, status=403)
    await opener(Path(folder))
    include_details = (
        not machine_access_enabled(request)
        or "see-machine-details" in principal_for(request).machine_permissions
    )
    return web.json_response({"folder": folder} if include_details else {})


async def _handle_installations(request: web.Request) -> web.Response:
    from .environment_stores import installation_id, installation_locator, installation_name

    try:
        roots = await request.app[HOME_KEY].installations()
        rows: list[dict[str, object]] = []
        for root in sorted(roots):
            found = await asyncio.to_thread(installation_frontend, root)
            name = await asyncio.to_thread(installation_name, root)
            identity = await asyncio.to_thread(installation_id, root)
            rows.append(
                {
                    "root": str(root),
                    "locator": await asyncio.to_thread(installation_locator, root),
                    **({"installationId": identity} if identity != str(root) else {}),
                    "frontend": found.facts(),
                    **({"name": name} if name else {}),
                }
            )
    except (OSError, ValueError) as error:
        return web.json_response(
            {"error": "installations-unavailable", "message": str(error)}, status=503
        )
    return web.json_response({"installations": rows})


async def _handle_installation_name(request: web.Request) -> web.Response:
    from dinkster_security.auth import require_current_machine_permission

    from .environment_stores import display_name, installation_locator, installation_name

    root, fields = await installation_fields(request, {"root", "name"})
    try:
        name = fields.get("name")
        if not isinstance(name, str) or not display_name(name):
            raise ValueError("Enter a name.")
    except ValueError as error:
        return web.json_response({"error": "invalid-name", "message": str(error)}, status=400)
    try:
        locator = await asyncio.to_thread(installation_locator, root)
        await require_current_machine_permission(request)
        saved = await asyncio.to_thread(installation_name, root, name=name)
    except (OSError, ValueError) as error:
        return web.json_response(
            {"error": "name-unavailable", "message": installation_error_message(request, error)},
            status=503,
        )
    return web.json_response(
        await installation_diagnostics(
            request, {"root": str(root), "locator": locator, "folderName": root.name, "name": saved}
        )
    )


async def _handle_update_plan(request: web.Request) -> web.Response:
    root, _ = await installation_fields(request, {"root"})
    try:
        jobs = request.app[SETUP_KEY]
        plan = await jobs.plan_update(root)
        return web.json_response(
            await installation_diagnostics(request, {"plan": plan, "activeJob": jobs.active_job})
        )
    except (OSError, ValueError) as error:
        return web.json_response(
            {
                "error": getattr(error, "code", "update-unavailable"),
                "message": installation_error_message(request, error),
            },
            status=409 if isinstance(error, SetupRefused) else 503,
        )


async def _handle_maintenance_plan(request: web.Request) -> web.Response:
    root, _ = await installation_fields(request, {"root"})
    operation = "cleanup" if request.path.endswith("/cleanup") else "check"
    try:
        jobs = request.app[SETUP_KEY]
        plan = await jobs.plan_maintenance(root, operation=operation)
        return web.json_response(
            await installation_diagnostics(request, {"plan": plan, "activeJob": jobs.active_job})
        )
    except (OSError, ValueError) as error:
        return web.json_response(
            {
                "error": getattr(error, "code", f"{operation}-unavailable"),
                "message": installation_error_message(request, error),
            },
            status=409 if isinstance(error, SetupRefused) else 503,
        )


async def _handle_restore_plan(request: web.Request) -> web.Response:
    root, fields = await installation_fields(request, {"root", "entry"})
    try:
        entry = int(cast("str", fields.get("entry", "")))
        if entry < 1:
            raise ValueError("Choose a positive history entry.")
    except ValueError as error:
        return web.json_response({"error": "invalid-entry", "message": str(error)}, status=400)
    try:
        jobs = request.app[SETUP_KEY]
        plan = await jobs.plan_restore(root, entry)
        return web.json_response(
            await installation_diagnostics(request, {"plan": plan, "activeJob": jobs.active_job})
        )
    except (OSError, ValueError) as error:
        return web.json_response(
            {
                "error": getattr(error, "code", "restore-unavailable"),
                "message": installation_error_message(request, error),
            },
            status=409 if isinstance(error, SetupRefused) else 503,
        )


def installation_facts(root: Path) -> dict[str, object]:
    from .environment_hardware import build_label
    from .environment_runtime import engine_status
    from .environment_state import EnvironmentError, Generation, read_current

    context = installation_context(root)
    if context is not None:
        result = cast("dict[str, object]", context.call(root, "installation-facts"))
        return {
            **result,
            "root": str(root),
            "host": {"kind": "wsl", "distribution": context.distribution},
        }
    if not root.is_dir():
        raise FileNotFoundError("the installation folder is missing")
    current = read_current(root)
    build = None
    if current is not None:
        recorded = Generation.read(root / "builds" / str(current) / "build.json")
        if recorded.number != current:
            raise EnvironmentError("snapshot directory and recorded number disagree")
        build = {
            "version": recorded.engine_version,
            "release": recorded.engine_release,
            "variant": recorded.variant,
            "label": build_label(recorded.variant),
            "baseId": recorded.base,
            "source": recorded.source,
        }
    engines = list(engine_status(root))
    if read_current(root) != current:
        raise EnvironmentError("the selected snapshot changed while reading installation facts")
    return {
        "root": str(root),
        "host": {"kind": "local"},
        "current": current,
        "build": build,
        "engines": engines,
    }


async def _handle_installation_facts(request: web.Request) -> web.Response:
    root, _ = await installation_fields(request, {"root"})

    try:
        return web.json_response(await asyncio.to_thread(installation_facts, root))
    except (OSError, ValueError) as error:
        return web.json_response({"error": "facts-unavailable", "message": str(error)}, status=503)


async def _handle_installation_space(request: web.Request) -> web.Response:
    from .environment_space import space_report

    if "destination" in request.query:
        if set(request.query) != {"destination"}:
            return web.json_response({"error": "invalid-fields"}, status=400)
        return web.json_response(
            await asyncio.to_thread(destination_space, request.query["destination"])
        )
    root, _ = await installation_fields(request, {"root"})

    def observe() -> object:
        context = installation_context(root)
        return context.call(root, "space") if context is not None else space_report(root)

    try:
        return web.json_response({"root": str(root), "space": await asyncio.to_thread(observe)})
    except (OSError, ValueError) as error:
        return web.json_response({"error": "space-unavailable", "message": str(error)}, status=503)


def project_installation_roots(
    root: Path, known: frozenset[Path], preferred: Path | None
) -> tuple[dict[str, Path], Path | None]:
    """Resolve saved identities and the unbound-project default in one library."""
    from .environment_state import library_root
    from .environment_stores import installation_environment_ids

    if (context := installation_context(root)) is not None:
        found = cast(
            "dict[str, object]",
            context.call(
                root,
                "project-roots",
                [
                    context.guest_path(str(path))
                    for path in known
                    if installation_context(path) == context
                ],
                context.guest_path(str(preferred))
                if preferred is not None and installation_context(preferred) == context
                else None,
            ),
        )
        return (
            {
                identity: context.windows_path(path)
                for identity, path in cast("dict[str, str]", found["identities"]).items()
            },
            context.windows_path(cast("str", found["fallback"]))
            if found["fallback"] is not None
            else None,
        )
    library = Path(library_root(root)).resolve()
    identities: dict[str, Path] = {}
    for candidate in sorted(known):
        if installation_context(candidate) is not None:
            continue
        if Path(library_root(candidate)).resolve() == library:
            for identity in installation_environment_ids(candidate):
                identities[identity] = candidate
    roots = list(identities.values())
    fallback = preferred if preferred in roots else next(iter(roots), None)
    return identities, fallback


def effective_project_installation(
    project: dict[str, object], identities: dict[str, Path], fallback: Path | None
) -> Path | None:
    environment = project.get("environment")
    if environment is None:
        return fallback
    return identities.get(str(cast("dict[str, object]", environment)["id"]))


def installation_project_usage(
    root: Path,
    known: frozenset[Path] | None = None,
    preferred: Path | None = None,
    readers: LibraryReaders | None = None,
) -> dict[str, object]:
    from .environment_state import EnvironmentError, read_environment_identity

    context = installation_context(root)
    if context is not None and readers is None:
        result = cast(
            "dict[str, object]",
            context.call(
                root,
                "project-usage",
                [
                    context.guest_path(str(path))
                    for path in known or {root}
                    if installation_context(path) == context
                ],
                context.guest_path(str(preferred))
                if preferred is not None and installation_context(preferred) == context
                else None,
            ),
        )
        if "errorCode" in result:
            raise LibraryError(str(result["errorCode"]), str(result["message"]))
        return {**result, "root": str(root)}
    if not root.is_dir():
        raise FileNotFoundError("the installation folder is missing")
    identity = read_environment_identity(root)
    if identity is None:
        return {"root": str(root), "projects": None}
    library = installation_library(root)
    if not (library / "records.sqlite").is_file():
        if (library / "records-format.lock").is_file():
            from dinkster_library._helper_locks import Coordination

            with Coordination(library).admission():
                pass
        if not (library / "records.sqlite").is_file():
            raise FileNotFoundError("the installation's project library is missing")
    identities, fallback = project_installation_roots(root, known or frozenset({root}), preferred)
    count = 0
    cursor = ""
    with (
        readers.borrow(library, root)
        if readers is not None
        else LibraryClient(library, command=_reader_command(None))
    ) as helper:
        while True:
            page = helper.call("projects.list", cursor=cursor, limit=1000)
            count += sum(
                effective_project_installation(project, identities, fallback) == root
                for project in cast("list[dict[str, object]]", page["items"])
            )
            if page["cursor"] is None:
                break
            cursor = cast("str", page["cursor"])
    if read_environment_identity(root) != identity or installation_library(root) != library:
        raise EnvironmentError("the installation's project library binding changed while reading")
    return {"root": str(root), "projects": count}


async def _handle_installation_usage(request: web.Request) -> web.Response:
    root, _ = await installation_fields(request, {"root"})
    try:
        home = request.app[HOME_KEY]
        known = await home.installations()
        preferred = home.target.root if home.target is not None else home.default_root
        return web.json_response(
            await asyncio.to_thread(
                installation_project_usage, root, known, preferred, home.readers
            )
        )
    except LibraryError as error:
        return web.json_response(
            {"error": "usage-unavailable", "code": error.code, "message": str(error)}, status=503
        )
    except (OSError, ValueError) as error:
        return web.json_response({"error": "usage-unavailable", "message": str(error)}, status=503)


def project_installation_choice(
    root: Path,
    project: str,
    known: frozenset[Path],
    preferred: Path | None,
    revision: int | None = None,
    readers: LibraryReaders | None = None,
) -> dict[str, object]:
    """Read a project's effective installation, or save an observed-revision selection."""
    from .environment_state import read_environment_identity

    context = installation_context(root)
    if context is not None and readers is None:
        result = cast(
            "dict[str, object]",
            context.call(
                root,
                "project-choice",
                project,
                [
                    context.guest_path(str(path))
                    for path in known
                    if installation_context(path) == context
                ],
                context.guest_path(str(preferred))
                if preferred is not None and installation_context(preferred) == context
                else None,
                revision,
            ),
        )
        if "errorCode" in result:
            raise LibraryError(str(result["errorCode"]), str(result["message"]))
        if isinstance(result.get("root"), str):
            result["root"] = str(context.windows_path(cast("str", result["root"])))
        return result
    library = installation_library(root)
    if not (library / "records.sqlite").is_file():
        if (library / "records-format.lock").is_file():
            from dinkster_library._helper_locks import Coordination

            with Coordination(library).admission():
                pass
        if not (library / "records.sqlite").is_file():
            raise FileNotFoundError("the installation's project library is missing")
    identities, fallback = project_installation_roots(root, known, preferred)
    with (
        readers.borrow(library, root)
        if readers is not None
        else LibraryClient(library, command=_reader_command(None))
    ) as helper:
        selected = cast(
            "dict[str, object] | None", helper.call("projects.get", id=project)["project"]
        )
        if selected is None or selected["deleted"]:
            raise LibraryError("missing", "project is unavailable")
        if revision is not None:
            identity = read_environment_identity(root)
            if identity is None:
                raise ValueError("the installation has no recorded identity")
            selected = cast(
                "dict[str, object]",
                helper.call(
                    "projects.patch",
                    id=project,
                    revision=revision,
                    patch={"environment": {"id": identity}},
                )["project"],
            )
    resolved = effective_project_installation(selected, identities, fallback)
    return {"project": selected, "root": str(resolved) if resolved is not None else None}


def installation_library(root: Path) -> Path:
    """The installation's library in this process's filesystem namespace."""
    from .environment_state import library_root

    if (context := installation_context(root)) is not None:
        return context.windows_path(cast("str", context.call(root, "library-root")))
    return Path(library_root(root)).resolve()


async def _handle_project_installation(request: web.Request) -> web.Response:
    from dinkster_security.auth import (
        machine_access_enabled,
        principal_for,
        require_current_forwarding_authority,
    )

    def include_details() -> bool:
        return (
            not machine_access_enabled(request)
            or "see-machine-details" in principal_for(request).machine_permissions
        )

    home = request.app[HOME_KEY]
    try:
        known = await home.installations()
        preferred = home.target.root if home.target is not None else home.default_root
        shared = request.app[LIBRARY_KEY]
        source = home.target.root if home.target is not None else None
        if source is None:
            for candidate in sorted(known):
                if shared is None or (
                    await asyncio.to_thread(installation_library, candidate)
                    == shared.root.resolve()
                ):
                    source = candidate
                    break
        revision = None
        if request.method == "PUT":
            root, body = await installation_fields(request, {"root", "revision"})
            revision_value = body.get("revision")
            if type(revision_value) is not int or revision_value < 1:
                raise ValueError("supply an installation and positive project revision")
            if source is None or await asyncio.to_thread(
                installation_library, root
            ) != await asyncio.to_thread(installation_library, source):
                raise ValueError("choose an installation that uses this project's library")
            revision = revision_value
        else:
            root = source
            if root is None:
                return web.json_response({"root": None})
        result = await asyncio.to_thread(
            project_installation_choice,
            root,
            request.match_info["project"],
            known,
            preferred,
            revision,
            home.readers,
        )
        if isinstance(result.get("root"), str):
            from .environment_stores import installation_locator

            selected_root = Path(cast("str", result["root"]))
            result["locator"] = await asyncio.to_thread(installation_locator, selected_root)
            result["folderName"] = selected_root.name
        await require_current_forwarding_authority(request, response=True)
        details = include_details()
        result = project_response(result, include_paths=details)
        if not details and "locator" in result:
            result.pop("root", None)
        return web.json_response(result, headers={"Cache-Control": "no-store"})
    except LibraryError as error:
        return web.json_response(
            library_error_body(
                error, mutating=request.method == "PUT", include_details=include_details()
            ),
            status=ERROR_STATUS.get(error.code, 503),
        )
    except (OSError, ValueError) as error:
        return web.json_response(
            {"error": installation_error_message(request, error)},
            status=400 if isinstance(error, ValueError) else 503,
        )


async def _handle_installation_folder(request: web.Request) -> web.Response:
    from dinkster_security.auth import machine_access_enabled, principal_for

    opener = request.app[OPEN_FOLDER_KEY]
    if opener is None or not _can_open_folder(request):
        return web.json_response(
            {"error": "no-file-manager", "message": "no file manager on this machine"}, status=404
        )
    root, _ = await installation_fields(request, {"root"})
    if not await asyncio.to_thread(root.is_dir):
        return web.json_response(
            {"error": "no-folder", "message": "the installation folder does not exist"}, status=404
        )
    if not _can_open_folder(request):
        return web.json_response({"error": "cannot-open"}, status=403)
    try:
        await opener(root)
    except OSError as error:
        return web.json_response(
            {"error": "folder-unavailable", "message": installation_error_message(request, error)},
            status=503,
        )
    include_details = (
        not machine_access_enabled(request)
        or "see-machine-details" in principal_for(request).machine_permissions
    )
    return web.json_response({"folder": str(root)} if include_details else {})


async def _handle_installation_history(request: web.Request) -> web.Response:
    from .environment_history import history
    from .environment_state import read_current

    root, _ = await installation_fields(request, {"root"})
    try:
        if not await asyncio.to_thread(root.is_dir):
            raise FileNotFoundError("the installation folder is missing")
        entries = await asyncio.to_thread(history, root)
        entries = [
            {
                **entry,
                **(
                    {"buildKind": "development"}
                    if "development-sources.json"
                    in cast(
                        "dict[str, object]",
                        cast("dict[str, object]", entry["snapshot"])["metadata"],
                    )
                    else {}
                ),
            }
            for entry in entries
        ]
        current = await asyncio.to_thread(read_current, root)
    except (OSError, ValueError) as error:
        return web.json_response(
            {"error": "history-unavailable", "message": str(error)}, status=503
        )
    return web.json_response({"root": str(root), "current": current, "history": entries})


async def _handle_installation_packs(request: web.Request) -> web.Response:
    from .environment_runtime import installation_pack_metadata

    root, fields = await installation_fields(request, {"root", "engine"})
    engine = fields.get("engine", "main")
    if not isinstance(engine, str):
        return web.json_response({"error": "invalid-request"}, status=400)
    try:
        metadata = await asyncio.to_thread(installation_pack_metadata, root, engine)
    except ValueError as error:
        return web.json_response({"error": "invalid-request", "message": str(error)}, status=400)
    return web.json_response(metadata)


async def installation_fields(
    request: web.Request, allowed: set[str]
) -> tuple[Path, dict[str, object]]:
    """Resolve one registered installation without treating its locator as authority."""
    from .environment_stores import installation_locator

    if request.method == "GET":
        fields: dict[str, object] = dict(request.query)
        valid = len(request.query) == len(fields)
    else:
        try:
            body: object = await request.json()
        except ValueError:
            body = None
        fields = cast("dict[str, object]", body) if isinstance(body, dict) else {}
        valid = isinstance(body, dict) and not request.query
    root_value = fields.get("root")
    locator = fields.get("locator")
    if (
        not valid
        or set(fields) - (allowed | {"locator"})
        or ("root" in fields) == ("locator" in fields)
        or (
            "root" in fields
            and (not isinstance(root_value, str) or not Path(root_value).is_absolute())
        )
        or (
            "locator" in fields
            and (not isinstance(locator, str) or re.fullmatch(r"[0-9a-f]{32}", locator) is None)
        )
    ):
        raise web.HTTPBadRequest(
            text=json.dumps({"error": "invalid-request", "message": "invalid installation fields"}),
            content_type="application/json",
        )
    try:
        roots = await request.app[HOME_KEY].installations()
        if isinstance(root_value, str):
            root = await asyncio.to_thread(resolve_installation_root, Path(root_value))
        else:
            root = None
            for candidate in roots:
                if await asyncio.to_thread(installation_locator, candidate) == locator:
                    root = candidate
                    break
    except (OSError, ValueError) as error:
        raise web.HTTPServiceUnavailable(
            text=json.dumps(
                {
                    "error": "installations-unavailable",
                    "message": installation_error_message(request, error),
                }
            ),
            content_type="application/json",
        ) from error
    if root is None or root not in roots:
        raise web.HTTPNotFound(
            text=json.dumps({"error": "unknown-installation"}), content_type="application/json"
        )
    return root, fields


async def _handle_installation_sandbox(request: web.Request) -> web.Response:
    from dinkster_security.auth import require_current_machine_permission

    from .environment_runtime import sandbox_readiness
    from .environment_sandbox import read_sandbox_settings, set_sandbox_switch
    from .environment_state import read_current

    allowed = {"root", "sandboxPacks"} if request.method == "PUT" else {"root"}
    root, fields = await installation_fields(request, allowed)
    try:
        if request.method == "PUT":
            enabled = fields.get("sandboxPacks")
            if type(enabled) is not bool:
                raise ValueError("sandboxPacks must be a boolean")
            await require_current_machine_permission(request)
            result = await asyncio.to_thread(set_sandbox_switch, root, enabled)
            return web.json_response(
                await installation_diagnostics(request, {**result, "folderName": root.name})
            )
        settings = await asyncio.to_thread(read_sandbox_settings, root)
        answer: dict[str, object] = {"root": str(root), "sandboxPacks": settings["sandboxPacks"]}
        if request.path.endswith("/readiness"):
            context = installation_context(root)
            current = (
                await asyncio.to_thread(read_current, root)
                if context is None
                else cast("int | None", await asyncio.to_thread(context.call, root, "current"))
            )
            report = (
                await asyncio.to_thread(sandbox_readiness, root, current)
                if current is not None
                else {
                    "format": "dinkster.sandbox-readiness/1",
                    "available": False,
                    "detail": "Install an engine before enabling pack sandboxing.",
                    "platform": "unknown",
                    "mechanism": "unknown",
                    "status": "unknown",
                }
            )
            answer.update(report)
        return web.json_response(answer)
    except (OSError, ValueError) as error:
        return web.json_response(
            {"error": "invalid-request", "message": installation_error_message(request, error)},
            status=400,
        )


async def _handle_pack_internet(request: web.Request) -> web.Response:
    from dinkster_security.auth import require_current_machine_permission

    from .environment_runtime import installation_pack_metadata
    from .environment_sandbox import change_internet_address

    allowed = {"root", "engine", "pack"}
    if request.method != "GET":
        allowed.add("address")
    root, fields = await installation_fields(request, allowed)
    engine, pack = fields.get("engine", "main"), fields.get("pack")
    if not isinstance(engine, str) or not isinstance(pack, str) or not pack:
        return web.json_response({"error": "invalid-request"}, status=400)
    try:
        metadata = await asyncio.to_thread(installation_pack_metadata, root, engine)
        if not metadata["available"]:
            return web.json_response(
                await installation_diagnostics(request, {**metadata, "folderName": root.name}),
                status=503,
            )
        rows = cast("list[dict[str, object]]", metadata["packs"])
        row = next((row for row in rows if row["pack"] == pack), None)
        if row is None:
            return web.json_response({"error": "unknown-pack"}, status=404)
        if row["internetAddresses"] is None:
            return web.json_response({"error": "pack-metadata-unavailable"}, status=503)
        if request.method != "GET":
            address = fields.get("address")
            if not isinstance(address, str):
                raise ValueError("address must be an exact HTTPS origin")
            await require_current_machine_permission(request)
            row["internetAddresses"] = await asyncio.to_thread(
                change_internet_address,
                root,
                pack,
                address,
                cast("list[str]", row["networkOrigins"]),
                str(metadata["snapshot"]),
                allow=request.method == "POST",
            )
        return web.json_response(
            await installation_diagnostics(
                request,
                {
                    "root": str(root),
                    "folderName": root.name,
                    "engine": engine,
                    "pack": pack,
                    "internetAddresses": row["internetAddresses"],
                },
            )
        )
    except (OSError, ValueError) as error:
        return web.json_response(
            {"error": "invalid-request", "message": installation_error_message(request, error)},
            status=400,
        )


async def _handle_open(request: web.Request) -> web.Response:
    from dinkster_security.auth import require_current_machine_permission

    async def authorize() -> None:
        await require_current_machine_permission(request)
        _require_admitted_selection(request)

    try:
        body = await request.json()
    except ValueError:
        body = None
    fields = cast("dict[str, object]", body) if isinstance(body, dict) else {}
    root, engine = fields.get("root"), fields.get("engine", "main")
    if "locator" in fields:
        selected, _ = await installation_fields(request, {"root", "engine"})
        root = str(selected)
    if not isinstance(root, str) or not root or not isinstance(engine, str) or not engine:
        return web.json_response(
            {"error": "invalid-request", "message": "root and engine must be strings"}, status=400
        )
    try:
        await request.app[HOME_KEY].open(Path(root), engine, authorize=authorize)
    except LookupError as error:
        return web.json_response(
            {"error": "unknown-installation", "message": str(error)}, status=404
        )
    except ValueError as error:
        # The store registry could not be read, so no installation can be checked.
        return web.json_response(
            {
                "error": "installations-unavailable",
                "message": installation_error_message(request, error),
            },
            status=503,
        )
    return await _handle_status(request)


async def _handle_restart(request: web.Request) -> web.Response:
    from dinkster_security.auth import require_current_machine_permission

    async def authorize() -> None:
        await require_current_machine_permission(request)
        _require_admitted_selection(request)

    try:
        await request.app[HOME_KEY].restart(
            authorize=authorize, expected_instance=request.get(_NATIVE_INSTANCE_KEY)
        )
    except LookupError as error:
        return web.json_response(
            {"error": "restart-unavailable", "message": str(error)}, status=409
        )
    except ValueError as error:
        return web.json_response(
            {
                "error": "installations-unavailable",
                "message": installation_error_message(request, error),
            },
            status=503,
        )
    return await _handle_status(request)


async def _handle_stop_engine(request: web.Request) -> web.Response:
    from dinkster_security.auth import (
        prepare_shutdown_completion,
        require_current_machine_permission,
    )

    async def authorize() -> None:
        await require_current_machine_permission(request)
        _require_admitted_selection(request)

    try:
        await request.app[HOME_KEY].stop_open(
            authorize=authorize,
            authorize_effect=lambda: require_current_machine_permission(request),
            expected_instance=request.get(_NATIVE_INSTANCE_KEY),
            prepare_completion=lambda: prepare_shutdown_completion(request),
        )
    except LookupError as error:
        return web.json_response({"error": "nothing-open", "message": str(error)}, status=409)
    except web.HTTPException:
        raise
    except Exception as error:  # noqa: BLE001 - the refusal is reported to the caller
        return web.json_response(
            {
                "error": "stop-failed",
                "message": installation_error_message(request, error) or type(error).__name__,
            },
            status=500,
        )
    return await _handle_status(request)


async def _handle_engine_log(request: web.Request) -> web.Response:
    from .environment_runtime import engine_log_tail

    target = request.app[HOME_KEY].target
    if target is None:
        return web.json_response({"error": "nothing-open"}, status=409)
    try:
        tail = await asyncio.to_thread(engine_log_tail, target.root, target.engine)
    except (OSError, ValueError):
        return web.json_response({"error": "engine-log-unavailable"}, status=503)
    return web.json_response(tail)


async def _handle_shutdown(request: web.Request) -> web.Response:
    from dinkster_security.auth import (
        machine_access_enabled,
        prepare_shutdown_completion,
        principal_for,
        require_current_machine_permission,
    )

    async def authorize() -> None:
        await require_current_machine_permission(request)
        _require_admitted_selection(request)

    stopped, failed = await request.app[HOME_KEY].shutdown(
        authorize=authorize,
        authorize_effect=lambda: require_current_machine_permission(request),
        expected_instance=request.get(_NATIVE_INSTANCE_KEY),
        prepare_completion=lambda: prepare_shutdown_completion(request),
    )
    details = (
        not machine_access_enabled(request)
        or "see-machine-details" in principal_for(request).machine_permissions
    )
    # Exit after this answer is sent; the runner's cleanup waits for it.
    asyncio.get_running_loop().call_soon(request.app[EXIT_KEY])
    return web.json_response(
        {
            "status": "stopped" if not failed else "partial",
            "stopped": [
                target.wire() if details else {"engine": target.engine} for target in stopped
            ],
            "failed": [
                target.wire() | {"message": message}
                if details
                else {"engine": target.engine, "message": "Installation operation failed."}
                for target, message in failed.items()
            ],
        }
    )


async def _handle_provisional_nodes(request: web.Request) -> web.Response:
    from dinkster_security.auth import machine_access_enabled, principal_for

    shared = request.app[LIBRARY_KEY]
    table = await request.app[HOME_KEY].provisional_nodes(
        request.query.get("project"), shared.root if shared is not None else None
    )
    if table is None:
        return web.json_response({"error": "no-node-table"}, status=404)
    if (
        machine_access_enabled(request)
        and "see-machine-details" not in principal_for(request).machine_permissions
    ):
        for pack in cast("dict[str, dict[str, object]]", table.get("packs", {})).values():
            source = pack.get("source")
            if isinstance(source, str):
                kind, _, location = source.partition(":")
                if kind in {"local", "local-build"} and (
                    Path(location).is_absolute() or PureWindowsPath(location).is_absolute()
                ):
                    pack.pop("source")
    return web.json_response(table)


async def _handle_unknown(request: web.Request) -> web.Response:
    return web.json_response(
        {"error": "unknown-supervisor-path", "status": STATUS_PATH}, status=404
    )


def create_home_app(
    home: Home,
    *,
    frontend: Frontends | Path | None,
    installation: bool = False,
    host: str = "127.0.0.1",
    allow_hosts: Sequence[str] = (),
    allow_origins: Sequence[str] = (),
    instance: str | None = None,
    library: Path | None = None,
    exit: Callable[[], None] = lambda: None,
    open_folder: OpenFolder | None = None,
    authenticator: Authenticator | None = None,
    principal_permissions: PrincipalPermissionStore | None = None,
    forward_to: Ed25519PrivateKey | None = None,
    machine_access: MachineAccessPolicy | None = None,
    browser_binding_path: Path | None = None,
) -> web.Application:
    """The process's web app for one of its addresses.

    ``frontend`` is the shared frontend (a folder, or every address's
    ``Frontends``); with ``installation`` the app serves the open
    installation's own frontend instead. ``library`` is the shared library
    answered while no engine is starting or running; with None those routes
    pass to the engine like any other. ``exit`` is called once a shutdown
    request has been answered. ``open_folder`` shows a project's Files folder in
    this machine's file manager; with None the process offers no way to open it.
    """
    app = web.Application()
    app[HOME_KEY] = home
    app[SETUP_KEY] = home.setup
    app[EXIT_KEY] = exit
    app[OPEN_FOLDER_KEY] = open_folder
    app[FRONTENDS_KEY] = (
        frontend
        if isinstance(frontend, Frontends)
        else Frontends(
            None if frontend is None else FrontendSource("folder", str(frontend.resolve()))
        )
    )
    app[INSTALLATION_KEY] = installation
    app[LIBRARY_KEY] = None
    if library is not None:
        app[LIBRARY_KEY] = shared = HomeLibrary(
            library, lambda: home.engine_absent and not home.setup.busy, lambda: home.target
        )
        home.on_change(shared.close)
    app[LINK_KEY] = home.link
    app[WEBSOCKETS_KEY] = set()
    app[HTTP_TASKS_KEY] = set()
    app[CORS_KEY] = frozenset(allow_origins)
    app[INSTANCE_KEY] = instance
    install_host_validation(app, (host, *allow_hosts))
    install_response_compression(app)

    @web.middleware
    async def browser_boundary(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        # Authentication can suspend while another request changes the installation.
        request[_SELECTION_EPOCH_KEY] = home.selection_epoch
        origins = request.headers.getall("Origin", [])
        if origins and (
            len(origins) != 1
            or origins[0] not in {*app[CORS_KEY], f"{request.scheme}://{request.host}"}
        ):
            return web.json_response({"error": "origin-not-allowed"}, status=403)
        return await handler(request)

    app.middlewares.append(browser_boundary)
    install_cors(app, app[CORS_KEY])
    security_enabled = (
        authenticator is not None
        or principal_permissions is not None
        or forward_to is not None
        or machine_access is not None
        or browser_binding_path is not None
    )
    if security_enabled:
        from dinkster_security.auth import BROWSER_AUTH_KEY, install_auth
        from dinkster_security.browser_account import BrowserAccount

        async def resolve_native(request: web.Request) -> NativeCaller | None:
            return await home.native_caller(request, forward_to)

        if browser_binding_path is not None:
            app[BROWSER_AUTH_KEY] = BrowserAccount(path=browser_binding_path)
        install_auth(
            app,
            authenticator,
            permission_store=principal_permissions,
            forward_to=forward_to,
            machine_access=machine_access,
            native_resolver=resolve_native,
        )

    @web.middleware
    async def selection_boundary(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        _require_admitted_selection(request)
        if _NATIVE_TARGET_KEY in request and (
            request.path == "/api/account" or request.path.startswith("/api/account/")
        ):
            return await _route(request)
        response = await handler(request)
        if security_enabled and request.method in {"GET", "HEAD"} and not response.prepared:
            _require_admitted_selection(request)
        return response

    app.middlewares.append(selection_boundary)

    async def disconnect_engine_clients() -> None:
        # Clients of the previous engine reconnect to whichever engine is open now.
        await asyncio.gather(
            *(
                ws.close(code=ENGINE_CHANGED, message=b"engine changed")
                for ws in tuple(app[WEBSOCKETS_KEY])
            )
        )
        for task in tuple(app[HTTP_TASKS_KEY]):
            task.cancel()

    home.on_change(disconnect_engine_clients)

    async def manage_session(app: web.Application) -> None:
        app[SESSION_KEY] = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, connect=10),
            auto_decompress=False,
            skip_auto_headers={"Accept-Encoding"},
        )
        # The proxy owns the one fresh-connection retry, including replaying request bodies.
        app[SESSION_KEY]._retry_connection = False  # pyright: ignore[reportPrivateUsage]
        app[DEV_SESSION_KEY] = dev_session()

    async def close(app: web.Application) -> None:
        await home.close()
        await asyncio.gather(
            *(ws.close(code=aiohttp.WSCloseCode.GOING_AWAY) for ws in tuple(app[WEBSOCKETS_KEY]))
        )
        tasks = tuple(app[HTTP_TASKS_KEY])
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def close_session(app: web.Application) -> None:
        await app[SESSION_KEY].close()
        await app[DEV_SESSION_KEY].close()
        library = app[LIBRARY_KEY]
        if library is not None:
            await library.close()

    app.on_startup.append(manage_session)
    app.on_shutdown.append(close)
    app.on_cleanup.append(close_session)
    app.router.add_get(STATUS_PATH, _handle_status)
    app.router.add_get("/supervisor/folders/places", handle_places)
    app.router.add_get("/supervisor/folders", handle_folders)
    app.router.add_post("/supervisor/folders/create", handle_create_folder)
    app.router.add_get("/supervisor/installations", _handle_installations)
    app.router.add_put("/supervisor/installations/name", _handle_installation_name)
    app.router.add_get("/supervisor/installations/facts", _handle_installation_facts)
    app.router.add_get("/supervisor/installations/space", _handle_installation_space)
    app.router.add_get("/supervisor/installations/git-refs", handle_git_refs)
    app.router.add_post("/supervisor/installations/move/plan", handle_sources_plan)
    app.router.add_post("/supervisor/installations/move", handle_start)
    app.router.add_post("/supervisor/installations/remove/plan", handle_sources_plan)
    app.router.add_post("/supervisor/installations/remove", handle_start)
    app.router.add_post("/supervisor/installations/development/plan", handle_sources_plan)
    app.router.add_post("/supervisor/installations/development", handle_start)
    app.router.add_get("/supervisor/installations/usage", _handle_installation_usage)
    app.router.add_post("/supervisor/installations/folder", _handle_installation_folder)
    app.router.add_get("/supervisor/installations/history", _handle_installation_history)
    app.router.add_get("/supervisor/installations/packs", _handle_installation_packs)
    app.router.add_get("/supervisor/installations/sandbox", _handle_installation_sandbox)
    app.router.add_put("/supervisor/installations/sandbox", _handle_installation_sandbox)
    app.router.add_get("/supervisor/installations/sandbox/readiness", _handle_installation_sandbox)
    app.router.add_get("/supervisor/installations/packs/internet", _handle_pack_internet)
    app.router.add_post("/supervisor/installations/packs/internet", _handle_pack_internet)
    app.router.add_delete("/supervisor/installations/packs/internet", _handle_pack_internet)
    app.router.add_post("/supervisor/engine", _handle_open)
    app.router.add_post("/supervisor/engine/restart", _handle_restart)
    app.router.add_post("/supervisor/engine/stop", _handle_stop_engine)
    app.router.add_get("/supervisor/engine/log", _handle_engine_log)
    app.router.add_get("/supervisor/setup", handle_plan)
    app.router.add_get("/supervisor/installations/update", _handle_update_plan)
    app.router.add_post("/supervisor/installations/update", handle_start)
    app.router.add_get("/supervisor/installations/check", _handle_maintenance_plan)
    app.router.add_post("/supervisor/installations/check", handle_start)
    app.router.add_get("/supervisor/installations/cleanup", _handle_maintenance_plan)
    app.router.add_post("/supervisor/installations/cleanup", handle_start)
    app.router.add_get("/supervisor/installations/restore", _handle_restore_plan)
    app.router.add_post("/supervisor/installations/restore", handle_start)
    app.router.add_post("/supervisor/setup", handle_start)
    app.router.add_get("/supervisor/setup/active", handle_active)
    app.router.add_get("/supervisor/setup/{id}", handle_job)
    app.router.add_delete("/supervisor/setup/{id}", handle_job)
    app.router.add_get("/supervisor/installations/jobs/{id}", handle_job)
    app.router.add_delete("/supervisor/installations/jobs/{id}", handle_job)
    app.router.add_post("/supervisor/shutdown", _handle_shutdown)
    app.router.add_post("/supervisor/projects/{project}/folder", _handle_open_folder)
    app.router.add_get("/supervisor/projects/{project}/installation", _handle_project_installation)
    app.router.add_put("/supervisor/projects/{project}/installation", _handle_project_installation)
    app.router.add_route("*", "/supervisor/{tail:.*}", _handle_unknown)
    app.router.add_get("/api/nodes/provisional", _handle_provisional_nodes)
    app.router.add_route("*", "/{tail:.*}", _route)
    return app


def _request(
    url: str, body: dict[str, object] | None = None, *, timeout: float = 5
) -> dict[str, object] | None:
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    data = json.dumps(body).encode() if body is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - loopback address we built
            value: object = json.loads(response.read())
    except HTTPError as error:
        value = json.loads(error.read() or b"null")
    except (URLError, OSError, ValueError):
        return None
    return cast("dict[str, object]", value) if isinstance(value, dict) else None


def ensure_running(
    port: int = DEFAULT_PORT,
    *,
    frontend_root: Path | None = None,
    frontend_dev: str | None = None,
    allow_frontend_dev_remote: bool = False,
) -> str:
    """Start the process detached unless it already answers on ``port``; return its address.

    A frontend asked for must be the one a running process already serves.
    """
    import subprocess
    import time

    url = f"http://127.0.0.1:{port}"
    status = _request(url + STATUS_PATH)
    asked = (
        str(frontend_root.resolve())
        if frontend_root is not None
        else _development_url(frontend_dev, allow_frontend_dev_remote)
        if frontend_dev is not None
        else None
    )
    if status is not None and asked is not None and status.get("frontend") != asked:
        raise RuntimeError(
            f"Dinkster is already running and serves {status.get('frontend') or 'no frontend'}; "
            f"stop it with dinkster stop to serve {asked}"
        )
    if status is None:
        home = dinkster_home()
        home.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "dinkster_supervisor.home", "--port", str(port)]
        if frontend_root is not None:
            command += ["--frontend-root", str(frontend_root)]
        if frontend_dev is not None:
            command += ["--frontend-dev", frontend_dev]
        if allow_frontend_dev_remote:
            command.append("--allow-frontend-dev-remote")
        with (home / "home.log").open("ab") as output:
            # Detached from the terminal that ran ``dinkster``, so closing it leaves Dinkster up.
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=output,
                start_new_session=os.name != "nt",
                creationflags=getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        deadline = time.monotonic() + 15
        while (status := _request(url + STATUS_PATH)) is None and time.monotonic() < deadline:
            time.sleep(0.05)
    if status is None or status.get("role") != "home":
        raise RuntimeError(f"port {port} does not answer as the Dinkster home process")
    return url


def running_status() -> tuple[str, dict[str, object]] | None:
    """The address and status of the process this Dinkster home folder's ``home.json``
    names, when that process still answers there."""
    try:
        recorded = json.loads((dinkster_home() / "home.json").read_text(encoding="utf-8"))
        url, pid = str(recorded["url"]), int(recorded["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    status = _request(url + STATUS_PATH)
    supervisor = status.get("supervisor") if status is not None else None
    if (
        status is None
        or status.get("role") != "home"
        or not isinstance(supervisor, dict)
        or cast("dict[str, object]", supervisor).get("pid") != pid
    ):
        return None
    return url, status


def stop_running() -> dict[str, object] | None:
    """Shut down the process ``running_status`` finds; None when none is running.

    Returns its answer: what it stopped.
    """
    running = running_status()
    if running is None:
        return None
    # Each engine may take its supervisor's whole stop timeout to stop.
    return _request(running[0] + "/supervisor/shutdown", {}, timeout=300) or {
        "status": "error",
        "message": "the Dinkster home process did not answer",
    }


def stop_open_engine(root: Path, engine: str) -> dict[str, object] | None:
    """Ask the running process to stop its open engine when that is ``engine`` of ``root``.

    Returns its status afterwards, or None when no process has that engine open.
    """
    running = running_status()
    if running is None:
        return None
    opened = running[1].get("open")
    if not isinstance(opened, dict):
        return None
    fields = cast("dict[str, object]", opened)
    if fields.get("root") != str(root) or fields.get("engine") != engine:
        return None
    return _request(running[0] + "/supervisor/engine/stop", {}, timeout=300) or {
        "error": "no-answer",
        "message": "the Dinkster home process did not answer",
    }


def open_installation(url: str, root: Path, engine: str = "main") -> str | None:
    """Ask the running process to open an installation; return the refusal, if any."""
    answer = _request(url + "/supervisor/engine", {"root": str(root), "engine": engine})
    if answer is None:
        return "the Dinkster home process did not answer"
    return cast("str | None", answer.get("message")) if "error" in answer else None


def _development_url(value: str, allow_remote: bool) -> str:
    from .environment_development import frontend_development_url
    from .environment_state import EnvironmentError

    try:
        return frontend_development_url(value, allow_remote=allow_remote)
    except EnvironmentError as error:
        raise RuntimeError(str(error)) from None


def shared_frontend(
    root: Path | None, dev: str | None, *, allow_remote: bool = False
) -> FrontendSource | None:
    """The shared frontend a process started with these options serves."""
    if root is not None and dev is not None:
        raise RuntimeError("a frontend folder and a frontend dev server are exclusive")
    if dev is not None:
        return FrontendSource("dev", _development_url(dev, allow_remote))
    if root is not None:
        if not (root / "index.html").is_file():
            raise RuntimeError(f"frontend folder has no index.html: {root}")
        return FrontendSource("folder", str(root.resolve()))
    installed = discover_frontend()
    return None if installed is None else FrontendSource("installed", str(installed))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the always-on Dinkster process: serve the frontend and "
        "pass the API to the open installation's engine"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--frontend-root",
        type=Path,
        help="folder holding the frontend's index.html (default: the installed frontend)",
    )
    parser.add_argument(
        "--frontend-dev",
        metavar="URL",
        help="serve the frontend from this development server, live reload included",
    )
    parser.add_argument(
        "--allow-frontend-dev-remote",
        action="store_true",
        help="allow a frontend development server that is not on this machine",
    )
    parser.add_argument(
        "--installation-frontend-port",
        type=int,
        help="port of the installation frontend address (default: one below --port, or the "
        "next port down that no installation's engine is assigned; 0 picks one)",
    )
    parser.add_argument("--allow-host", action="append", default=[], metavar="HOST")
    parser.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN")
    parser.add_argument("--instance", help="opaque launcher identifier echoed by status")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    try:
        shared = shared_frontend(
            args.frontend_root, args.frontend_dev, allow_remote=args.allow_frontend_dev_remote
        )
    except RuntimeError as error:
        parser.error(str(error))
    if shared is None:
        log.warning("no frontend is installed; only the API passes through")
    assigned = engine_ports()
    if args.installation_frontend_port is None:
        # The same port on every run keeps an older editor's browser storage on one origin.
        candidates = [
            port for port in range(args.port - 1, args.port - 11, -1) if 0 < port != args.port
        ]
    else:
        if args.installation_frontend_port in assigned:
            parser.error(
                f"--installation-frontend-port {args.installation_frontend_port} is the engine "
                f"port of {assigned[args.installation_frontend_port]}"
            )
        candidates = [args.installation_frontend_port]

    async def serve() -> None:
        from .environment_runtime import control_engine

        stopped = asyncio.Event()
        if os.name == "posix":
            loop = asyncio.get_running_loop()
            for signum in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(signum, stopped.set)
        home = Home(control=control_engine)
        frontends = Frontends(shared)
        runners: list[web.AppRunner] = []
        for installation in (False, True):
            runner = web.AppRunner(
                create_home_app(
                    home,
                    frontend=frontends,
                    installation=installation,
                    host=args.host,
                    allow_hosts=args.allow_host,
                    allow_origins=args.allow_origin,
                    instance=args.instance,
                    library=None if installation else shared_library(),
                    open_folder=None if installation else system_open_folder(),
                    exit=stopped.set,
                )
            )
            await runner.setup()
            runners.append(runner)
        main_runner, installation_runner = runners
        record = dinkster_home() / "home.json"
        upload_guard = FileLock(dinkster_home() / ".upload-proof.lock", timeout=0)
        connect = "127.0.0.1" if args.host in {"", "0.0.0.0", "::"} else args.host

        async def record_listeners() -> None:
            target = home.target
            installation_source = (
                await asyncio.to_thread(installation_frontend, target.root, target.engine)
                if target is not None
                else None
            )
            origins = tuple(
                origin
                for runner, available in (
                    (main_runner, frontends.shared is not None),
                    (
                        installation_runner,
                        installation_source is not None and installation_source.source is not None,
                    ),
                )
                if available
                for address in runner.addresses
                for origin in listener_origins((args.host,), address[1])
            )
            write_document(
                record,
                {
                    "url": f"http://{connect}:{main_runner.addresses[0][1]}",
                    "pid": os.getpid(),
                    "uploadOrigins": list(origins),
                    "uploadInstallation": str(target.root.resolve()) if target else None,
                },
            )

        try:
            await web.TCPSite(main_runner, args.host, args.port).start()
            log.info("serving on http://%s:%d", args.host, args.port)
            skipped: list[str] = []
            for port in candidates:
                if port in assigned:
                    skipped.append(f"{port} is the engine port of {assigned[port]}")
                    continue
                try:
                    await web.TCPSite(installation_runner, args.host, port).start()
                except OSError as error:
                    skipped.append(f"{port} did not bind: {error.strerror or error}")
                    continue
                bound = cast("tuple[str, int]", installation_runner.addresses[0])[1]
                frontends.installation_url = f"http://{connect}:{bound}"
                log.info("installation frontends on %s", frontends.installation_url)
                break
            if skipped:
                reasons = "; ".join(skipped)
                frontends.installation_warning = (
                    f"The installation frontend address is {frontends.installation_url} "
                    f"instead of port {candidates[0]}: {reasons}"
                    if frontends.installation_url
                    else "There is no installation frontend address, so installations that "
                    f"need their own frontend cannot open: {reasons}"
                )
                log.warning("%s", frontends.installation_warning)
            home.on_change(record_listeners)
            upload_guard.acquire()
            await record_listeners()
            await stopped.wait()
        finally:
            # Unfindable first, so nothing finds a process that is going away.
            with contextlib.suppress(OSError, ValueError):
                if json.loads(record.read_text(encoding="utf-8")).get("pid") == os.getpid():
                    record.unlink()
            upload_guard.release()
            for runner in runners:
                await runner.cleanup()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
