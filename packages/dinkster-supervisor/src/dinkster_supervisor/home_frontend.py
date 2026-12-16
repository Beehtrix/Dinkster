"""The frontends the always-on process serves.

The shared frontend (an installed ``dinkster_frontend``, a folder, or a
development server) is served at the process's address, for the projects
page and every editor that can use it. An installation's own frontend is
what its engine would serve: its development folder or server, else the
frontend installed in its snapshot. The process serves it at the
installation frontend address while that installation is open, a second
origin so an older frontend's browser storage stays apart from the shared
one's.

The page decides which one opens a project from each installation's facts:
the schema wire version its engine speaks, and whether it selected a
frontend of its own.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Set
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import aiohttp
from aiohttp import WSMsgType, web
from aiohttp.abc import AbstractStreamWriter
from dinkster_store.primitives import read_bytes, read_text, replace_file

FrontendKind = Literal["installed", "folder", "dev"]
Selection = Literal["folder", "dev", "git", "version"]

ENGINE_PATHS = ("/api", "/memory", "/cache")
"""Paths a development server leaves to the engine; the frontend's own dev proxy names the same."""

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

_PROBE = """
import json
found = {"wire": None, "bundle": None}
try:
    from dinkster_schema.wire import SCHEMA_WIRE_VERSION
    found["wire"] = SCHEMA_WIRE_VERSION if type(SCHEMA_WIRE_VERSION) is int else None
except Exception:
    pass
try:
    from dinkster.frontend import discover_frontend_bundle
    bundle = discover_frontend_bundle()
    found["bundle"] = None if bundle is None else str(bundle)
except Exception:
    pass
print(json.dumps(found))
"""


@dataclass(frozen=True)
class FrontendSource:
    kind: FrontendKind
    location: str
    """A folder holding ``index.html``, or a development server's origin."""

    def wire(self) -> dict[str, str]:
        return {"kind": self.kind, "location": self.location}


@dataclass(frozen=True)
class InstallationFrontend:
    wire: int | None
    """The schema wire version the installation's engine speaks; None when unknown."""
    selected: Selection | None
    """How the installation chose a frontend of its own, or None for its release's."""
    source: FrontendSource | None
    """What the installation frontend address serves for it; None when it has no frontend."""

    def facts(self) -> dict[str, object]:
        return {"wire": self.wire, "selected": self.selected, "available": self.source is not None}


_probed: dict[Path, dict[str, object]] = {}


def _probe(generation: Path) -> dict[str, object]:
    """What the snapshot's own interpreter reports; a sealed snapshot never changes."""
    if generation in _probed:
        return _probed[generation]
    from .environment_state import interpreter

    found: dict[str, object] = {"wire": None, "bundle": None}
    try:
        result = subprocess.run(
            [str(interpreter(generation)), "-I", "-B", "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        found = cast("dict[str, object]", json.loads(result.stdout))
    except (OSError, subprocess.SubprocessError, ValueError):
        return found
    _probed[generation] = found
    return found


def installation_frontend(root: Path, engine: str = "main") -> InstallationFrontend:
    """Read an installation's frontend facts from disk; no engine needs to run."""
    from .environment_runtime import development_frontend
    from .environment_state import read_current, read_document
    from .home_context import installation_context

    if (context := installation_context(root)) is not None:
        value = cast("dict[str, object]", context.call(root, "frontend", engine))
        source = cast("dict[str, str] | None", value["source"])
        found = None
        if source is not None:
            location = source["location"]
            if source["kind"] != "dev":
                location = str(context.windows_path(location))
            found = FrontendSource(cast("FrontendKind", source["kind"]), location)
        return InstallationFrontend(
            cast("int | None", value["wire"]), cast("Selection | None", value["selected"]), found
        )

    current = read_current(root)
    if current is None:
        return InstallationFrontend(None, None, None)
    generation = root / "builds" / str(current)
    probe = _probe(generation)
    wire = probe["wire"] if type(probe["wire"]) is int else None
    folder, dev = development_frontend(root, current, engine)
    if folder is not None:
        return InstallationFrontend(wire, "folder", FrontendSource("folder", folder))
    if dev is not None:
        return InstallationFrontend(wire, "dev", FrontendSource("dev", dev))
    selected: Selection | None = None
    manifest = generation / "engine-manifest.json"
    provenance = generation / "artifact-sources.json"
    if manifest.is_file() and "frontend" in cast(
        "dict[str, object]", read_document(manifest).get("sources", {})
    ):
        selected = "git"
    elif provenance.is_file() and "frontend" in cast(
        "dict[str, object]", read_document(provenance).get("channel", {})
    ):
        selected = "version"
    bundle = probe["bundle"]
    source = FrontendSource("installed", bundle) if isinstance(bundle, str) else None
    return InstallationFrontend(wire, selected, source)


class _FileResponse(web.FileResponse):
    async def prepare(self, request: web.BaseRequest) -> AbstractStreamWriter | None:
        # Serve the file as built; FileResponse would otherwise pick compressed siblings.
        headers = request.headers.copy()
        headers.popall("Accept-Encoding", None)
        return await super().prepare(request.clone(headers=headers))


FRONTEND_ARCHIVE_MAX_AGE_SECONDS = 24 * 60 * 60
_BUILD_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
_build_identities: dict[Path, tuple[int, str]] = {}


def _valid_build_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and value not in {".", ".."}
        and _BUILD_ID_RE.fullmatch(value) is not None
    )


def frontend_build_identity(source: FrontendSource | None) -> str | None:
    """The build identity of a served frontend folder; None for a development server."""
    if source is None or source.kind == "dev":
        return None
    try:
        folder = Path(source.location).resolve()
        index = folder / "index.html"
        mtime_ns = index.stat().st_mtime_ns
    except OSError:
        return None
    cached = _build_identities.get(folder)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]
    identity: str | None = None
    build_manifest = folder / "build.json"
    if build_manifest.is_file():
        with contextlib.suppress(OSError, ValueError):
            parsed: object = json.loads(read_text(build_manifest, encoding="utf-8"))
            if isinstance(parsed, dict):
                raw_build = cast("dict[str, object]", parsed).get("build")
                if _valid_build_id(raw_build):
                    identity = cast("str", raw_build)
    if identity is None:
        try:
            identity = hashlib.sha256(read_bytes(index)).hexdigest()[:16]
        except OSError:
            return None
    _build_identities[folder] = (mtime_ns, identity)
    return identity


def archive_frontend_assets(source: FrontendSource, archive_root: Path) -> str | None:
    """Link or copy a frontend folder's assets/ into the shared archive and record its list."""
    if source.kind not in {"folder", "installed"}:
        return None
    identity = frontend_build_identity(source)
    if identity is None:
        return None
    folder = Path(source.location).resolve()
    assets_dir = folder / "assets"
    builds_dir = archive_root / "builds"
    builds_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    if assets_dir.is_dir():
        for root_dir, _dirs, files in os.walk(assets_dir):
            for filename in files:
                src = Path(root_dir) / filename
                rel = src.relative_to(assets_dir).as_posix()
                names.append(rel)
                dst = archive_root / rel
                if dst.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(src, dst)
                except OSError:
                    if dst.exists():
                        continue
                    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=".asset-")
                    os.close(fd)
                    try:
                        shutil.copyfile(src, tmp)
                        replace_file(Path(tmp), dst, durable=False)
                    except OSError:
                        Path(tmp).unlink(missing_ok=True)
                        raise
    names.sort()
    record = builds_dir / f"{identity}.json"
    fd, tmp_record = tempfile.mkstemp(dir=builds_dir, prefix=".build-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(names, handle)
        replace_file(Path(tmp_record), record, durable=False)
    except BaseException:
        Path(tmp_record).unlink(missing_ok=True)
        raise
    return identity


def touch_frontend_build(archive_root: Path, identity: str) -> None:
    """Update the modification time of a recorded build list when a page still uses it."""
    if not _valid_build_id(identity):
        return
    record = archive_root / "builds" / f"{identity}.json"
    with contextlib.suppress(OSError):
        os.utime(record, None)


def prune_frontend_archive(
    archive_root: Path,
    protected_identities: Set[str],
    *,
    now: float | None = None,
) -> None:
    """Delete build lists older than 24 hours (except served builds) and unreferenced assets."""
    if not archive_root.is_dir():
        return
    cutoff = (time.time() if now is None else now) - FRONTEND_ARCHIVE_MAX_AGE_SECONDS
    builds_dir = archive_root / "builds"
    kept_files: set[str] = set()
    if builds_dir.is_dir():
        for record in list(builds_dir.glob("*.json")):
            stem = record.stem
            try:
                mtime = record.stat().st_mtime
            except OSError:
                continue
            if stem not in protected_identities and mtime < cutoff:
                with contextlib.suppress(OSError):
                    record.unlink()
                continue
            with contextlib.suppress(OSError, ValueError):
                entries: object = json.loads(read_text(record, encoding="utf-8"))
                if isinstance(entries, list):
                    kept_files.update(
                        item for item in cast("list[object]", entries) if isinstance(item, str)
                    )
    for root_dir, dirs, files in os.walk(archive_root):
        if Path(root_dir) == archive_root:
            dirs[:] = [name for name in dirs if name != "builds"]
        for filename in files:
            candidate = Path(root_dir) / filename
            rel = candidate.relative_to(archive_root).as_posix()
            if rel not in kept_files:
                with contextlib.suppress(OSError):
                    candidate.unlink()


def frontend_file(root: Path, path: str, *, archive: Path | None = None) -> web.FileResponse | None:
    """The frontend folder's file for ``path``, falling back to ``archive`` under ``/assets/``."""
    root = root.resolve()
    if path in {"", "/"}:
        asset = root / "index.html"
        if not asset.is_file():
            return None
    else:
        asset = (root / path.lstrip("/")).resolve()
        if not asset.is_relative_to(root) or not asset.is_file():
            if archive is None or not path.startswith("/assets/"):
                return None
            relative = path.removeprefix("/assets/")
            if not relative:
                return None
            archive_resolved = archive.resolve()
            archived = (archive_resolved / relative).resolve()
            if not archived.is_relative_to(archive_resolved) or not archived.is_file():
                return None
            asset = archived
    content_type = (
        "text/javascript"
        if asset.suffix.lower() in {".js", ".mjs"}
        else mimetypes.guess_type(asset.name)[0]
    )
    headers = {"Content-Type": content_type or "application/octet-stream"}
    if asset.name == "index.html":
        headers["Cache-Control"] = "no-cache"
    return _FileResponse(asset, headers=headers)


def is_engine_path(path: str) -> bool:
    return any(path == prefix or path.startswith(prefix + "/") for prefix in ENGINE_PATHS)


def _forward_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        name: value
        for name, value in headers.items()
        if name.lower() not in _HOP_BY_HOP and name.lower() not in {"host", "content-length"}
    }


def dev_session() -> aiohttp.ClientSession:
    """A session for development servers; their redirects go back to the browser unfollowed."""
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, connect=10),
        auto_decompress=False,
        skip_auto_headers={"Accept-Encoding"},
    )


async def proxy_dev(
    request: web.Request, session: aiohttp.ClientSession, origin: str
) -> web.StreamResponse:
    """Pass a request, or its live-reload socket, to a frontend development server."""
    target = origin.rstrip("/") + "/" + request.path_qs.lstrip("/")
    try:
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return await _proxy_dev_socket(request, session, target)
        async with session.request(
            request.method,
            target,
            headers=_forward_headers(request.headers),
            data=await request.read(),
            allow_redirects=False,
        ) as response:
            return web.Response(
                status=response.status,
                headers=_forward_headers(response.headers),
                body=await response.read(),
            )
    except (aiohttp.ClientError, OSError) as error:
        return web.json_response(
            {
                "error": "frontend-unavailable",
                "message": f"the frontend development server at {origin} does not answer: {error}",
            },
            status=502,
        )


async def _proxy_dev_socket(
    request: web.Request, session: aiohttp.ClientSession, target: str
) -> web.WebSocketResponse:
    protocols = tuple(
        value.strip()
        for value in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
        if value.strip()
    )
    async with session.ws_connect(
        target, protocols=protocols, headers=_forward_headers(request.headers)
    ) as server:
        browser = web.WebSocketResponse(protocols=(server.protocol,) if server.protocol else ())
        await browser.prepare(request)

        async def pump(
            source: aiohttp.ClientWebSocketResponse | web.WebSocketResponse,
            sink: aiohttp.ClientWebSocketResponse | web.WebSocketResponse,
        ) -> None:
            async for message in source:
                if message.type == WSMsgType.TEXT:
                    await sink.send_str(cast(str, message.data))
                elif message.type == WSMsgType.BINARY:
                    await sink.send_bytes(cast(bytes, message.data))
            await sink.close()

        pumps = (
            asyncio.create_task(pump(browser, server)),
            asyncio.create_task(pump(server, browser)),
        )
        try:
            await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in pumps:
                task.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
    await browser.close()
    return browser
