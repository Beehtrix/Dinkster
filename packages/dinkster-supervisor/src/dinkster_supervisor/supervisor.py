"""dinkster-supervisor: the layer-0 process above an engine host.

ComfyUI's startup delta - the port only opens after every package, custom
node, and file is ready, so nothing can even show progress - is a direct
consequence of the port being owned by the thing that loads everything.
The supervisor inverts that: it owns the public port and almost nothing
else, binds it in milliseconds, and spawns the engine host (dinkster-serve)
behind it. Clients connect immediately and get an honest status surface
while the engine composes; once the engine is ready every other route is
a transparent proxy (HTTP + the /api/events WebSocket).

The supervisor NEVER imports engine code - it spawns processes and speaks
HTTP, which is exactly what keeps it engine-version-agnostic: the layer
that will later manage multiple installations (different code versions,
different venvs - the Comfy Desktop role) cannot share a Python
environment with any one of them. For the same reason this module uses
stdlib logging directly instead of dinkster_schema's core_logger: the one
deliberate exception to the shared-logger rule, because the supervisor
must not depend on any dinkster package.

Engine protocol v1 (versioned; grows additively):
- engines declaring bound-endpoint/1 receive ``--host <internal-host>
  --port 0 --bound-endpoint PATH``; they announce their held listener's port
  atomically before the supervisor probes it. An announcement with
  ``"shutdown": "file/1"`` accepts a sibling ``.stop`` file as a graceful
  shutdown request; the private endpoint directory is supervisor-owned.
  Engines without this optional field retain signal-based termination;
- legacy engines receive ``--host <internal-host> --port <internal-port>``
  and can lose the allocated port before binding;
- readiness is ``GET /api/health`` on that address answering 200;
- process exit before readiness is startup failure (state "failed");
- the health body MAY carry in-flight composition narration:
  ``{"ok": true, "composition": {"done": int, "total": int,
  "phase"?: str}}``. While present, the supervisor keeps polling health
  and mirrors it onto /supervisor/status as "progress"; once absent
  (or never present - an engine composed before binding) polling stops.
  Advisory narration only: the engine is READY the moment health answers
  200 - with progressive announcement the surface keeps growing behind
  the proxy via /api/nodes epochs and schema_changed events, which are
  the client's contract, not the supervisor's.

Public surface:
- GET  /supervisor/status          {"protocol": 1, "state": ...} (below)
- POST /supervisor/engine/restart  restart the engine process
- /supervisor/<anything else>      local 404 {"error":
                                   "unknown-supervisor-path"} - the whole
                                   /supervisor/ prefix is RESERVED and
                                   never proxied, so future management
                                   routes can be added without ever
                                   colliding with (or leaking to) engine
                                   routes, and clients probing a newer
                                   supervisor API get a crisp local answer
- everything else                  proxied when ready, else 503 with
                                   {"error": "engine-not-ready",
                                    "state": ..., "status":
                                    "/supervisor/status"}

CORS is owned by whoever owns the public port (here: the supervisor), so
UIs - a browser tab, a desktop shell - can talk to /supervisor/* and the
proxied engine surface through one origin policy. Opt-in via repeatable
--allow-origin (exact origin or '*'); default is NO CORS headers, so a
random website cannot script a local supervisor. When enabled the
supervisor answers preflights itself and stamps both local and proxied
responses; upstream Access-Control-* headers are stripped from proxied
responses so a CORS-configured child can never double-stamp. The child
engine needs no CORS configuration behind a supervisor.

Status wire: {"protocol": 1, "state": "starting"|"ready"|"failed"|
"stopped", "detail"?: str, "engine"?: {"pid"?: int, "instance"?: str, "exitCode"?: int},
"progress"?: {"done": int, "total": int, "phase"?: str}, "instance"?: str}.
Optional fields are omitted when unknown, never null. "progress" is the
settled frontend contract: emitted exactly while the engine's health body
reports in-flight composition, absent otherwise; protocol stays 1 because
the growth is additive. Launchers may supply an opaque instance identifier
and require the same value in status responses to bind readiness to the
process they started. engine.instance is a random incarnation value for each
engine-child launch, including restarts under an unchanged supervisor.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import errno
import ipaddress
import json
import logging
import os
import signal
import socket
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast
from uuid import uuid4

import aiohttp
from aiohttp import WSMsgType, web
from aiohttp.web_log import AccessLogger
from dinkster_store.http_endpoints import (
    ENDPOINTS_KEY,
    EndpointError,
    endpoint_for,
    install_fallback,
    install_routes,
)
from dinkster_store.http_policy import authority_hostname as _authority_hostname
from dinkster_store.http_policy import install_cors as install_http_cors
from dinkster_store.http_policy import (
    install_runtime_network_policy as install_runtime_network_policy,
)
from dinkster_store.http_policy import while_connected
from dinkster_store.primitives import read_bytes
from dinkster_values import ENGINE_EVENT_FRAME_LIMIT_BYTES

from .environment_process import complete_process, process_lifetime
from .process_family import ProcessFamily
from .routes.supervisor import (
    RESTART_ENGINE_KEY,
    SHUTDOWN_KEY,
    STATUS_KEY,
    engine_routes,
    shutdown_routes,
    status_routes,
)

__all__ = [
    "PROTOCOL_VERSION",
    "STATUS_PATH",
    "EngineLink",
    "EngineProcess",
    "create_supervisor_app",
    "main",
]

log = logging.getLogger("dinkster.supervisor")

PROTOCOL_VERSION = 1
STATUS_PATH = "/supervisor/status"
HEALTH_PATH = "/api/health"


class SupervisorAccessLogger(AccessLogger):
    def log(self, request: web.BaseRequest, response: web.StreamResponse, time: float) -> None:
        # Polling must not evict startup and failure diagnostics from the bounded engine log.
        if request.method == "GET" and request.path == STATUS_PATH and 200 <= response.status < 300:
            return
        super().log(request, response, time)


# Standard hop-by-hop headers (RFC 9110 7.6.1) plus Host: everything else
# crosses the proxy verbatim in both directions.
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
    }
)
# Content-Length is recomputed by the proxy's own streaming writer.
_RESPONSE_DROP = _HOP_BY_HOP | {"content-length"}


def install_host_validation(app: web.Application, hosts: Sequence[str]) -> None:
    allowed: set[str] = set()
    for host in hosts:
        hostname = _authority_hostname(host)
        if hostname is None:
            try:
                hostname = str(ipaddress.ip_address(host))
            except ValueError:
                raise ValueError("allowed hosts must be hostnames or IP address literals") from None
        allowed.add(hostname)

    @web.middleware
    async def validate_host(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        authorities = request.headers.getall("Host", [])
        hostname = _authority_hostname(authorities[0]) if len(authorities) == 1 else None
        try:
            loopback = hostname is not None and ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            loopback = False
        if hostname is None or (not loopback and hostname not in allowed):
            return web.json_response(
                {
                    "error": "host-not-allowed",
                    "message": "the request Host is not allowed by this server",
                },
                status=421,
            )
        return await handler(request)

    app.middlewares.append(validate_host)


def _shutdown_token(request: web.Request) -> web.Response | None:
    """The launcher that started this supervisor proves it with the instance and token."""
    instance = request.app[INSTANCE_KEY]
    token = request.app[SHUTDOWN_TOKEN_KEY]
    if (
        instance is None
        or token is None
        or request.headers.get("X-Dinkster-Instance") != instance
        or request.headers.get("X-Dinkster-Shutdown-Token") != token
    ):
        return EndpointError(
            403,
            "shutdown-unauthorized",
            "Only the process that launched this supervisor may shut it down.",
        ).response()
    return None


def is_loopback(request: web.Request) -> bool:
    """Whether the connection's peer address is on this machine.

    This reads the socket peer only, never a forwarded-for header, so a
    proxy on this machine makes every caller it forwards look local.
    """
    if request.remote is None:
        return False
    try:
        return ipaddress.ip_address(request.remote).is_loopback
    except ValueError:
        return False


def _loopback(request: web.Request) -> web.Response | None:
    if is_loopback(request):
        return None
    return EndpointError(403, "forbidden", "Only a caller on this machine may do this.").response()


_GATES: dict[str, Callable[[web.Request], web.Response | None]] = {
    "loopback": _loopback,
    "shutdown-token": _shutdown_token,
}


def install_gates(
    app: web.Application,
    *,
    capability_gates: Mapping[str, Callable[[web.Request], web.Response | None]] | None = None,
) -> None:
    """Enforce each declared route's ``capability`` before its handler runs.

    Install after the app's declared routes; a capability with no gate here
    refuses to install, so a declaration never names a check nobody makes.
    """
    gates = {**_GATES, **(capability_gates or {})}
    unknown = sorted(
        {
            endpoint.capability
            for endpoint in app[ENDPOINTS_KEY].values()
            if endpoint.capability is not None and endpoint.capability not in gates
        }
    )
    if unknown:
        raise ValueError(f"no supervisor gate enforces capabilities {unknown}")
    if any(endpoint.operator for endpoint in app[ENDPOINTS_KEY].values()):
        raise ValueError("no supervisor gate enforces operator authority")
    if any(endpoint.person_only for endpoint in app[ENDPOINTS_KEY].values()):
        raise ValueError("no supervisor gate enforces person-only routes")

    @web.middleware
    async def gate(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        endpoint = endpoint_for(request)
        if endpoint is not None and endpoint.capability is not None:
            refusal = gates[endpoint.capability](request)
            if refusal is not None:
                return refusal
        return await handler(request)

    app.middlewares.append(gate)


def install_cors(app: web.Application, allowed: frozenset[str]) -> None:
    """Opt-in CORS for the public port. Preflights are answered before
    routing (they never reach the engine proxy); actual responses - local
    and proxied alike - are stamped in on_response_prepare, which fires
    for streamed proxy responses too."""
    install_http_cors(app, allowed, expose_headers="ETag, Accept-Ranges, Content-Range")


@dataclass
class EngineLink:
    """The supervisor's view of its engine: a tiny mutable state machine
    plus the proxy target. Deliberately separate from EngineProcess so the
    HTTP surface is testable without spawning processes - and so a future
    multi-install supervisor can hold several links."""

    state: str = "starting"
    detail: str = ""
    base_url: str = ""
    pid: int | None = None
    instance: str | None = None
    exit_code: int | None = None
    progress: dict[str, object] | None = None
    """Mirrored composition progress from the engine's health body
    ({"done": int, "total": int, "phase"?: str}); None once (or while)
    the engine reports no in-flight composition."""
    reason: dict[str, str] | None = None

    def status_wire(self) -> dict[str, object]:
        wire: dict[str, object] = {"protocol": PROTOCOL_VERSION, "state": self.state}
        if self.detail:
            wire["detail"] = self.detail
        if self.state == "failed" and self.reason is not None:
            wire["reason"] = dict(self.reason)
        engine: dict[str, object] = {}
        if self.pid is not None:
            engine["pid"] = self.pid
        if self.instance is not None:
            engine["instance"] = self.instance
        if self.exit_code is not None:
            engine["exitCode"] = self.exit_code
        if engine:
            wire["engine"] = engine
        if self.progress is not None:
            wire["progress"] = dict(self.progress)
        return wire


LINK_KEY: web.AppKey[EngineLink] = web.AppKey("supervisor_link")
SESSION_KEY: web.AppKey[aiohttp.ClientSession] = web.AppKey("supervisor_session")
WEBSOCKETS_KEY: web.AppKey[set[web.WebSocketResponse]] = web.AppKey("supervisor_websockets")
HTTP_TASKS_KEY: web.AppKey[set[asyncio.Task[None]]] = web.AppKey("supervisor_http_tasks")
RESTART_KEY: web.AppKey[Callable[[], Awaitable[None]] | None] = web.AppKey("supervisor_restart")
CORS_KEY: web.AppKey[frozenset[str]] = web.AppKey("supervisor_cors")
INSTANCE_KEY: web.AppKey[str | None] = web.AppKey("supervisor_instance")
SHUTDOWN_TOKEN_KEY: web.AppKey[str | None] = web.AppKey("supervisor_shutdown_token")


def progress_from_health(body: object) -> dict[str, object] | None:
    """The status-wire "progress" value carried by an engine health body,
    or None when the engine reports no in-flight composition.

    Deliberately strict about shape (int done/total, optional non-empty
    str phase): the supervisor mirrors this to clients verbatim, so a
    malformed narration degrades to "no progress", never to a malformed
    status wire. Copies only the contracted keys - engine-side additions
    never leak through the supervisor unreviewed."""
    if not isinstance(body, dict):
        return None
    composition = cast("dict[object, object]", body).get("composition")
    if not isinstance(composition, dict):
        return None
    fields = cast("dict[object, object]", composition)
    done = fields.get("done")
    total = fields.get("total")
    if isinstance(done, bool) or isinstance(total, bool):
        return None
    if not isinstance(done, int) or not isinstance(total, int):
        return None
    wire: dict[str, object] = {"done": done, "total": total}
    phase = fields.get("phase")
    if isinstance(phase, str) and phase:
        wire["phase"] = phase
    return wire


def _loopback_origin(host: str, listeners: Sequence[socket.socket], port: int) -> str | None:
    """This plain loopback listener's exact browser origin, or None for any other listener."""
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return None
    if not loopback:
        return None
    bound = listeners[0].getsockname()[1] if listeners else port
    return f"http://{f'[{host}]' if ':' in host else host}:{bound}" if bound else None


def _free_port(host: str) -> int:
    """Legacy admission for engines without bound-endpoint/1.

    The engine can lose this port between closing this socket and binding.
    """
    with socket.socket() as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class EngineProcess:
    """Spawns and watches one engine host process (protocol v1).

    Engines declaring bound-endpoint/1 bind port 0 and announce their held
    endpoint before health probes start. Legacy engines receive a selected
    fixed port. Health 200 marks the link ready; exit marks it failed.
    close() requests cleanup before bounded termination and marks the link stopped.
    """

    def __init__(
        self,
        command: Sequence[str],
        link: EngineLink,
        *,
        host: str = "127.0.0.1",
        probe_interval: float = 0.25,
        startup_timeout: float = 600.0,
        process_family: ProcessFamily | None = None,
        bound_endpoint: bool = False,
    ) -> None:
        self.command = list(command)
        self.link = link
        self.host = host
        self.probe_interval = probe_interval
        self.startup_timeout = startup_timeout
        self._process: asyncio.subprocess.Process | None = None
        self._watch_task: asyncio.Task[None] | None = None
        self._closing = False
        self._lifecycle_lock = asyncio.Lock()
        self._process_family = process_family
        self.bound_endpoint = bound_endpoint
        self.frontend_listener_origins: tuple[str, ...] = ()
        self._endpoint_directory: tempfile.TemporaryDirectory[str] | None = None
        self._endpoint_file: Path | None = None

    async def start(self) -> None:
        async with self._lifecycle_lock:
            await self._start()

    async def _start(self) -> None:
        self.link.state = "starting"
        self.link.detail = ""
        self.link.reason = None
        self.link.exit_code = None
        self.link.progress = None
        if self.bound_endpoint:
            self._endpoint_directory = tempfile.TemporaryDirectory(prefix="dinkster-endpoint-")
            self._endpoint_file = Path(self._endpoint_directory.name) / "endpoint.json"
            self.link.base_url = ""
            command = [
                *self.command,
                "--host",
                self.host,
                "--port",
                "0",
                "--bound-endpoint",
                str(self._endpoint_file),
            ]
        else:
            log.warning("legacy fixed-port engine admission can lose its port before engine bind")
            port = _free_port(self.host)
            self.link.base_url = f"http://{self.host}:{port}"
            command = [*self.command, "--host", self.host, "--port", str(port)]
        log.info("starting engine: %s", " ".join(command))
        self._process = await asyncio.create_subprocess_exec(
            *command,
            env={
                **os.environ,
                # The engine admits these only when it actually serves a frontend.
                "DINKSTER_FRONTEND_LISTENER_ORIGINS": json.dumps(self.frontend_listener_origins),
            },
        )
        self.link.pid = self._process.pid
        self.link.instance = uuid4().hex
        self._watch_task = asyncio.create_task(self._watch(self._process))

    async def _watch(self, process: asyncio.subprocess.Process) -> None:
        """Probe health until ready, watching for early exit; keep probing
        while the health body narrates in-flight composition (mirrored to
        the link as progress); then wait for exit so a dying engine flips
        the link to "failed" immediately.

        The startup deadline applies only until the first healthy answer:
        once the engine serves, composition may legitimately take as long
        as its packs take to import - the port is already honest about it.
        """
        deadline = time.monotonic() + self.startup_timeout
        timeout = aiohttp.ClientTimeout(total=5)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            while True:
                if process.returncode is not None:
                    label = (
                        "engine exited"
                        if self.link.state == "ready"
                        else "engine exited during startup"
                    )
                    self._mark_dead(
                        process.returncode,
                        label,
                        "engine-exited"
                        if self.link.state == "ready"
                        else "engine-exited-during-startup",
                    )
                    return
                remaining = deadline - time.monotonic()
                if self.link.state != "ready" and remaining <= 0:
                    process.terminate()
                    try:
                        exit_code = await asyncio.wait_for(process.wait(), timeout=10)
                    except TimeoutError:
                        process.kill()
                        exit_code = await process.wait()
                    self._mark_dead(
                        exit_code,
                        f"engine did not become healthy within {self.startup_timeout}s",
                        "startup-timeout",
                    )
                    return
                if not self.link.base_url:
                    assert self._endpoint_file is not None
                    try:
                        endpoint = json.loads(read_bytes(self._endpoint_file))
                        port = endpoint["port"]
                        if endpoint.get("format") != "dinkster.bound-endpoint/1" or (
                            type(port) is not int or not 1 <= port <= 65535
                        ):
                            raise ValueError("invalid bound endpoint")
                    except FileNotFoundError:
                        await asyncio.sleep(self.probe_interval)
                        continue
                    except (OSError, ValueError, KeyError, TypeError, AttributeError):
                        process.kill()
                        self._mark_dead(
                            await process.wait(), "invalid engine bound endpoint", "startup-failed"
                        )
                        return
                    self.link.base_url = f"http://{self.host}:{port}"
                probe_url = self.link.base_url + HEALTH_PATH
                healthy = False
                progress: dict[str, object] | None = None
                probe_timeout = (
                    timeout
                    if self.link.state == "ready"
                    else aiohttp.ClientTimeout(total=min(5, remaining), ceil_threshold=float("inf"))
                )
                try:
                    async with session.get(probe_url, timeout=probe_timeout) as resp:
                        if resp.status == 200:
                            healthy = True
                            progress = progress_from_health(await resp.json())
                except (aiohttp.ClientError, TimeoutError, ValueError):
                    # Connection refused (still binding), or a health body
                    # that is not JSON (foreign engine): the former retries,
                    # the latter is simply an engine with no narration.
                    pass
                if self.link.state != "ready" and time.monotonic() >= deadline:
                    continue
                if healthy:
                    if self.link.state != "ready":
                        self.link.state = "ready"
                        self.link.detail = ""
                        log.info("engine ready at %s", self.link.base_url)
                    self.link.progress = progress
                    if progress is None:
                        break  # fully composed (or no narration): stop polling
                await asyncio.sleep(self.probe_interval)
        exit_code = await process.wait()
        if not self._closing:
            self._mark_dead(exit_code, "engine exited", "engine-exited")

    def _mark_dead(self, exit_code: int, detail: str, reason: str) -> None:
        self.link.state = "failed"
        self.link.exit_code = exit_code
        self.link.detail = f"{detail} (exit code {exit_code})"
        self.link.reason = {"code": reason}
        self.link.progress = None
        log.error("%s (exit code %d)", detail, exit_code)

    async def restart(self) -> None:
        async with self._lifecycle_lock:
            # Retire the proxy target before the first shutdown wait. Only the
            # replacement's health probe may restore readiness.
            self.link.state = "starting"
            self.link.progress = None
            self.link.detail = ""
            try:
                await self._close()
                self._closing = False
                await self._start()
            except Exception as error:
                self.link.state = "failed"
                self.link.detail = str(error)
                self.link.reason = {"code": "startup-failed"}
                raise

    async def close(self) -> None:
        async with self._lifecycle_lock:
            await self._close()

    async def _close(self) -> None:
        self._closing = True
        if self._watch_task is not None:
            self._watch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watch_task
            self._watch_task = None
        process = self._process
        if process is not None and process.returncode is None:
            if self._endpoint_file is not None:
                try:
                    endpoint = json.loads(read_bytes(self._endpoint_file))
                    if endpoint.get("shutdown") == "file/1":
                        self._endpoint_file.with_suffix(".stop").touch()
                        await asyncio.wait_for(process.wait(), timeout=10)
                except (OSError, ValueError, TimeoutError):
                    log.warning("engine did not complete graceful shutdown")
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=10)
                except TimeoutError:
                    process.kill()
                    await process.wait()
        if self._process_family is not None:
            await asyncio.to_thread(self._process_family.stop_children)
        self._process = None
        if self._endpoint_directory is not None:
            self._endpoint_directory.cleanup()
            self._endpoint_directory = None
            self._endpoint_file = None
        self.link.state = "stopped"
        self.link.pid = None
        self.link.progress = None


async def _status(request: web.Request, project: str | None) -> dict[str, object]:
    status = request.app[LINK_KEY].status_wire()
    status["supervisor"] = {"pid": os.getpid()}
    instance = request.app[INSTANCE_KEY]
    if instance is not None:
        status["instance"] = instance
    return status


async def _restart_engine(request: web.Request) -> dict[str, object]:
    restart = request.app[RESTART_KEY]
    if restart is None:
        raise EndpointError(
            409, "restart-unavailable", "This supervisor has no engine process to restart."
        )
    await restart()
    return request.app[LINK_KEY].status_wire()


async def _handle_supervisor_unknown(request: web.Request) -> web.Response:
    """The /supervisor/ prefix is reserved: unknown management paths answer
    locally and NEVER fall through to the engine proxy. This keeps the
    supervisor free to grow its API without engine-route collisions, and
    makes 'this supervisor doesn't know that route' distinguishable from
    an engine 404."""
    return web.json_response(
        {"error": "unknown-supervisor-path", "status": STATUS_PATH}, status=404
    )


def _not_ready(link: EngineLink) -> web.Response:
    return web.json_response(
        {"error": "engine-not-ready", "state": link.state, "status": STATUS_PATH},
        status=503,
    )


async def proxy_to_engine(request: web.Request, *, origin: str | None = None) -> web.StreamResponse:
    operation = _proxy_to_engine(request, origin=origin)
    if (
        request.method in {"GET", "HEAD"}
        and request.headers.get("Upgrade", "").lower() != "websocket"
    ):
        return await while_connected(request, operation)
    return await operation


async def _proxy_to_engine(
    request: web.Request, *, origin: str | None = None
) -> web.StreamResponse:
    link = request.app[LINK_KEY]
    if link.state != "ready":
        return _not_ready(link)
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return await _proxy_ws(request, link, origin=origin)

    session = request.app[SESSION_KEY]
    url = link.base_url + str(request.rel_url)
    headers = {
        name: value for name, value in request.headers.items() if name.lower() not in _HOP_BY_HOP
    }
    if origin is not None:
        headers = {name: value for name, value in headers.items() if name.lower() != "origin"}
        headers["Origin"] = origin
    replayable = request.method in {"GET", "HEAD", "OPTIONS"}
    # A host guard can forward after decoding but before any local operation ran.
    # Such a request has a cached body, not a remaining stream; mutations still
    # make exactly one upstream attempt.
    data = (
        (await request.read() if replayable or not request.can_read_body else request.content)
        if request.body_exists
        else None
    )
    tasks = request.app[HTTP_TASKS_KEY]
    tasks.add(request.task)
    response: web.StreamResponse | None = None
    try:
        async with contextlib.AsyncExitStack() as stack:
            try:
                upstream = await stack.enter_async_context(
                    session.request(
                        request.method, url, headers=headers, data=data, allow_redirects=False
                    )
                )
            except aiohttp.ClientConnectionError as error:
                if not replayable or isinstance(
                    error, (aiohttp.ClientConnectorError, aiohttp.ServerTimeoutError)
                ):
                    raise
                # A second pooled socket may be closing too. Retry before headers only,
                # with a private connector, and keep mutations and response streams single-shot.
                fresh = await stack.enter_async_context(
                    aiohttp.ClientSession(
                        connector=aiohttp.TCPConnector(force_close=True),
                        timeout=session.timeout,
                        auto_decompress=False,
                        skip_auto_headers={"Accept-Encoding"},
                    )
                )
                # aiohttp has no public switch for its own implicit connection retry.
                fresh._retry_connection = False  # pyright: ignore[reportPrivateUsage]
                upstream = await stack.enter_async_context(
                    fresh.request(
                        request.method, url, headers=headers, data=data, allow_redirects=False
                    )
                )
            response = web.StreamResponse(status=upstream.status)
            # When the supervisor owns CORS, upstream CORS headers are
            # stripped: the stamp hook is the single writer, so a child
            # that happens to be CORS-configured can never double-stamp.
            strip_cors = bool(request.app[CORS_KEY])
            for name, value in upstream.headers.items():
                lowered = name.lower()
                if lowered in _RESPONSE_DROP:
                    continue
                if strip_cors and lowered.startswith("access-control-"):
                    continue
                response.headers.add(name, value)
            await response.prepare(request)
            async for chunk in upstream.content.iter_chunked(64 * 1024):
                try:
                    await response.write(chunk)
                except ConnectionResetError:
                    # A departing reader no longer needs the upstream render.
                    response.force_close()
                    return response
            await response.write_eof()
            return response
    except aiohttp.ClientError as exc:
        if response is not None and response.prepared:
            raise
        log.warning("proxy error for %s %s: %s", request.method, url, exc)
        return web.json_response({"error": "engine-unreachable", "status": STATUS_PATH}, status=502)
    finally:
        tasks.discard(request.task)


async def _proxy_ws(
    request: web.Request, link: EngineLink, *, origin: str | None = None
) -> web.WebSocketResponse:
    """Proxy engine events and frontend development sockets; close both sides together."""
    protocols = tuple(
        value.strip()
        for value in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
        if value.strip()
    )
    session = request.app[SESSION_KEY]
    url = link.base_url + str(request.rel_url)
    headers = {
        name: value
        for name, value in request.headers.items()
        if name.lower() not in _HOP_BY_HOP and not name.lower().startswith("sec-websocket-")
    }
    if origin is not None:
        headers = {name: value for name, value in headers.items() if name.lower() != "origin"}
        headers["Origin"] = origin
    try:
        client_ws = await session.ws_connect(
            url,
            protocols=protocols,
            headers=headers,
            max_msg_size=ENGINE_EVENT_FRAME_LIMIT_BYTES + 1,
        )
    except aiohttp.ClientError as exc:
        raise web.HTTPBadGateway(text="engine websocket unavailable") from exc
    server_ws = web.WebSocketResponse(
        heartbeat=30,
        protocols=(client_ws.protocol,) if client_ws.protocol else (),
        max_msg_size=ENGINE_EVENT_FRAME_LIMIT_BYTES + 1,
    )

    async def pump(
        source: web.WebSocketResponse | aiohttp.ClientWebSocketResponse,
        sink: web.WebSocketResponse | aiohttp.ClientWebSocketResponse,
    ) -> None:
        async for message in source:
            if message.type == WSMsgType.TEXT:
                await sink.send_str(message.data)
            elif message.type == WSMsgType.BINARY:
                await sink.send_bytes(message.data)
            elif message.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.ERROR):
                break
        code = source.close_code or 1000
        error = source.exception()
        if isinstance(error, aiohttp.WebSocketError):
            code = error.code
        if code == 1006:
            code = 1001  # Abnormal closure is transport-only, never a wire close code.
        await sink.close(code=code)

    sockets = request.app[WEBSOCKETS_KEY]
    sockets.add(server_ws)
    try:
        async with client_ws:
            await server_ws.prepare(request)
            up = asyncio.create_task(pump(server_ws, client_ws))
            down = asyncio.create_task(pump(client_ws, server_ws))
            try:
                await asyncio.wait((up, down), return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in (up, down):
                    task.cancel()
                for task in (up, down):
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    except Exception:  # noqa: BLE001 - log pump failures, then close both
                        log.exception("websocket proxy pump failed for %s", url)
    except aiohttp.ClientError as exc:
        log.warning("websocket proxy error for %s: %s", url, exc)
    finally:
        sockets.discard(server_ws)
        await server_ws.close()
    return server_ws


def create_supervisor_app(
    link: EngineLink,
    *,
    restart: Callable[[], Awaitable[None]] | None = None,
    host: str = "127.0.0.1",
    allow_hosts: Sequence[str] = (),
    allow_origins: Sequence[str] = (),
    instance: str | None = None,
    shutdown_token: str | None = None,
    shutdown: Callable[[], None] | None = None,
    validate_origins: bool = False,
    runtime_offline: bool = False,
) -> web.Application:
    """The supervisor's HTTP surface over an EngineLink. Process management
    is the caller's (main() wires an EngineProcess; tests drive the link
    directly and point base_url at an in-process engine)."""
    app = web.Application()
    if (
        os.environ.get("DINKSTER_MOVE_HEALTH") is not None
        or os.environ.get("DINKSTER_LIBRARY_MOVE") is not None
    ):

        @web.middleware
        async def restrict_move_health(
            request: web.Request,
            handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
        ) -> web.StreamResponse:
            if (request.method, request.path) not in {
                ("GET", STATUS_PATH),
                ("GET", HEALTH_PATH),
                ("POST", "/supervisor/shutdown"),
            }:
                return web.json_response({"error": "library-move-prepared"}, status=503)
            return await handler(request)

        app.middlewares.append(restrict_move_health)
    install_runtime_network_policy(app, offline=runtime_offline)
    app[LINK_KEY] = link
    app[WEBSOCKETS_KEY] = set()
    app[HTTP_TASKS_KEY] = set()
    app[RESTART_KEY] = restart
    app[CORS_KEY] = frozenset(allow_origins)
    app[INSTANCE_KEY] = instance
    app[SHUTDOWN_TOKEN_KEY] = shutdown_token
    app[SHUTDOWN_KEY] = shutdown
    install_host_validation(app, (host, *allow_hosts))
    if validate_origins:

        @web.middleware
        async def browser_boundary(
            request: web.Request,
            handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
        ) -> web.StreamResponse:
            origins = request.headers.getall("Origin", [])
            if origins and (
                len(origins) != 1
                or origins[0] not in {*app[CORS_KEY], f"{request.scheme}://{request.host}"}
            ):
                return web.json_response({"error": "origin-not-allowed"}, status=403)
            return await handler(request)

        app.middlewares.append(browser_boundary)
    install_cors(app, app[CORS_KEY])

    async def manage_session(app: web.Application) -> None:
        # No total timeout: proxied requests may legitimately stream for a
        # long time (events, large values); connect failures still surface.
        app[SESSION_KEY] = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, connect=10),
            auto_decompress=False,
            skip_auto_headers={"Accept-Encoding"},
        )
        # The proxy owns the one fresh-connection retry, including replaying request bodies.
        app[SESSION_KEY]._retry_connection = False  # pyright: ignore[reportPrivateUsage]

    async def close_session(app: web.Application) -> None:
        await app[SESSION_KEY].close()

    async def close_websockets(app: web.Application) -> None:
        # Request draining must not wait for clients that are waiting for an engine event.
        await asyncio.gather(
            *(ws.close(code=aiohttp.WSCloseCode.GOING_AWAY) for ws in tuple(app[WEBSOCKETS_KEY]))
        )

    async def close_http_requests(app: web.Application) -> None:
        # A client that stopped reading must not keep a replaced engine's proxy alive.
        tasks = tuple(app[HTTP_TASKS_KEY])
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    app.on_startup.append(manage_session)
    app.on_shutdown.append(close_websockets)
    app.on_shutdown.append(close_http_requests)
    app.on_cleanup.append(close_session)
    app[STATUS_KEY] = _status
    app[RESTART_ENGINE_KEY] = _restart_engine
    for routes in (status_routes, engine_routes, shutdown_routes):
        install_routes(app, routes)
    install_gates(app)
    # Reserved namespace: installed before the proxy catch-all, so any
    # /supervisor path not claimed above answers locally, never proxies.
    install_fallback(app, _handle_supervisor_unknown, "/supervisor")
    install_fallback(app, proxy_to_engine)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Dinkster supervisor: bind the public port "
        "instantly, start the engine behind it, proxy when ready",
        epilog="Everything after '--' is the engine command (default: "
        "'<this python> -m dinkster.serve'); the supervisor appends "
        "--host/--port for the internal address the engine must bind.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3639)
    parser.add_argument(
        "--engine-bound-endpoint",
        action="store_true",
        help="engine declares bound-endpoint/1; bind port 0 and announce its held endpoint",
    )
    parser.add_argument("--activation-journal", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--activation-name", help=argparse.SUPPRESS)
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST",
        help="accept this HTTP Host in addition to the bind address and loopback IPs (repeatable)",
    )
    parser.add_argument(
        "--instance",
        help="opaque launcher identifier echoed by /supervisor/status",
    )
    parser.add_argument(
        "--shutdown-token",
        help="opaque token required with the matching instance to stop this supervisor",
    )
    parser.add_argument(
        "--process-state",
        type=Path,
        help="private launcher lifecycle directory; requires --instance",
    )
    parser.add_argument(
        "--environment-root",
        type=Path,
        help="managed environment for snapshot maintenance; requires --process-state",
    )
    parser.add_argument(
        "--engine-host",
        default="127.0.0.1",
        metavar="HOST",
        help="internal address the engine binds (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="enable CORS for this browser origin (repeatable; '*' allows "
        "any); applies to supervisor routes AND proxied engine routes - "
        "the engine behind a supervisor needs no CORS of its own "
        "(default: no CORS headers)",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=600.0,
        metavar="SECONDS",
        help="how long the engine may take to become healthy (default: 600)",
    )
    parser.add_argument(
        "engine",
        nargs=argparse.REMAINDER,
        help="engine command after '--' (default: '<this python> -m dinkster.serve')",
    )
    args = parser.parse_args()
    if args.process_state is not None and not args.instance:
        parser.error("--process-state requires --instance")
    if args.environment_root is not None and (
        args.process_state is None or not args.environment_root.is_absolute()
    ):
        parser.error("--environment-root requires --process-state and an absolute environment path")
    if args.activation_journal is not None and (
        args.environment_root is None or not args.activation_name
    ):
        parser.error("--activation-journal requires --environment-root and --activation-name")
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    command = list(args.engine)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        command = [sys.executable, "-m", "dinkster.serve"]

    from .environment_listener import PublicListener, read_runtime_offline
    from .environment_state import read_document
    from .security.origins import listener_origins

    runtime_offline = (
        read_runtime_offline(
            read_document(args.environment_root / "environment.json").get("runtimeOffline", False)
        )
        if args.environment_root and (args.environment_root / "environment.json").is_file()
        else False
    )
    public_listener = (
        PublicListener.project(args.environment_root) if args.environment_root else None
    )
    tls_context = public_listener.server_context() if public_listener else None
    family = ProcessFamily()
    link = EngineLink()
    engine = EngineProcess(
        command,
        link,
        host=args.engine_host,
        startup_timeout=args.startup_timeout,
        process_family=family,
        bound_endpoint=args.engine_bound_endpoint,
    )

    async def serve() -> None:
        stopped = asyncio.Event()
        if os.name == "posix":
            # Exit through cleanup and the lifecycle receipt, not SystemExit.
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stopped.set)
        app = create_supervisor_app(
            link,
            restart=engine.restart,
            host=public_listener.addresses[0] if public_listener else args.host,
            allow_hosts=(*public_listener.addresses, *public_listener.allowed_hosts)
            if public_listener
            else args.allow_host,
            allow_origins=public_listener.allowed_origins if public_listener else args.allow_origin,
            instance=args.instance,
            shutdown_token=args.shutdown_token,
            shutdown=stopped.set,
            validate_origins=public_listener is not None,
            runtime_offline=runtime_offline,
        )

        async def start_engine(app: web.Application) -> None:
            await engine.start()

        async def stop_engine(app: web.Application) -> None:
            await engine.close()

        app.on_startup.append(start_engine)
        # Engine streams must end before the HTTP server drains their proxy handlers.
        app.on_shutdown.append(stop_engine)
        runner = web.AppRunner(app, access_log_class=SupervisorAccessLogger)
        maintenance: asyncio.Task[None] | None = None
        listeners: list[socket.socket] = []

        def bind_listeners(port: int) -> list[socket.socket]:
            return (
                public_listener.bind(port)
                if public_listener is not None
                else [socket.create_server((args.host, port))]
            )

        try:
            if args.activation_journal is not None:
                from .environment_state import EnvironmentError, Journal, write_document

                journal = Journal.read(args.activation_journal)
                if (
                    args.activation_journal.parent != args.environment_root / "journal"
                    or journal.stage != "starting"
                    or not any(
                        row["name"] == args.activation_name and row["targetPort"] == args.port
                        for row in journal.bindings
                    )
                ):
                    raise EnvironmentError("activation listener does not match its journal")
                try:
                    listeners = bind_listeners(args.port)
                except (OSError, EnvironmentError) as exc:
                    failure = exc.__cause__ if isinstance(exc, EnvironmentError) else exc
                    if not isinstance(failure, OSError) or (
                        failure.errno != errno.EADDRINUSE
                        and not (
                            os.name == "nt"
                            and (
                                failure.errno == errno.EACCES
                                or getattr(failure, "winerror", None) == 10013
                            )
                        )
                    ):
                        raise
                    other_ports = {
                        row["targetPort"]
                        for row in journal.bindings
                        if row["name"] != args.activation_name
                    }
                    with contextlib.ExitStack() as reservations:
                        while True:
                            listeners = bind_listeners(0)
                            if listeners[0].getsockname()[1] not in other_ports:
                                break
                            for bound in listeners:
                                reservations.enter_context(bound)
                port = listeners[0].getsockname()[1]
                replace(
                    journal,
                    bindings=tuple(
                        row | {"targetPort": port} if row["name"] == args.activation_name else row
                        for row in journal.bindings
                    ),
                ).write(args.activation_journal)
                # Recovery can find the owned listener even if its launcher exits now.
                write_document(
                    args.process_state / "listener.json",
                    {"instance": args.instance, "port": port},
                )
            elif public_listener is not None and public_listener != PublicListener():
                listeners = bind_listeners(args.port)
            if not listeners:
                listeners = bind_listeners(args.port)
            engine.frontend_listener_origins = listener_origins(
                public_listener.addresses if public_listener else (args.host,),
                listeners[0].getsockname()[1],
                secure=bool(public_listener and public_listener.certificate),
            )
            if public_listener is not None and public_listener != PublicListener():
                port = listeners[0].getsockname()[1]
                origins = list(public_listener.allowed_origins)
                for address in (*public_listener.addresses, *public_listener.allowed_hosts):
                    host = f"[{address}]" if ":" in address else address
                    scheme = "https" if public_listener.certificate else "http"
                    origins.append(f"{scheme}://{host}:{port}")
                    if port == (443 if public_listener.certificate else 80):
                        origins.append(f"{scheme}://{host}")
                for origin in origins:
                    engine.command.extend(["--allow-origin", origin])
            elif (origin := _loopback_origin(args.host, listeners, args.port)) is not None:
                # The browser's origin is this listener's, which the engine
                # behind this proxy never sees as its own Host.
                engine.command.extend(["--allow-origin", origin])
            await runner.setup()
            if listeners:
                for bound in listeners:
                    await web.SockSite(runner, bound, ssl_context=tls_context).start()
            else:
                await web.TCPSite(runner, args.host, args.port).start()
            if args.environment_root is not None:
                from .environment_collection import maintain_generations

                maintenance = asyncio.create_task(
                    maintain_generations(args.environment_root, stopped)
                )
            await stopped.wait()
        finally:
            stopped.set()
            try:
                if maintenance is not None:
                    await maintenance
            finally:
                try:
                    await runner.cleanup()
                finally:
                    try:
                        await engine.close()
                    finally:
                        for bound in listeners:
                            bound.close()
            if args.process_state is not None:
                complete_process(args.process_state, args.instance, descendants=family.proven)

    with family:
        if args.process_state is None:
            asyncio.run(serve())
        else:
            with process_lifetime(args.process_state, args.instance) as admitted:
                if admitted:
                    asyncio.run(serve())


if __name__ == "__main__":
    main()
