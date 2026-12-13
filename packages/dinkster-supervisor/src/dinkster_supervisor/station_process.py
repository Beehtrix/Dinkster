"""Station-owned supervisors with installation-native request authority."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from aiohttp import web

from .environment_process import (
    cancel_pending_process,
    prepare_process,
    process_document,
    process_state,
    request_process,
)
from .environment_state import EnvironmentError, read_document, writer_lock
from .supervisor import EngineLink

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.auth import NativeCaller


@dataclass
class _Runtime:
    root: Path
    instance: str
    processes: list[subprocess.Popen[bytes]] = field(default_factory=list[subprocess.Popen[bytes]])
    launch: asyncio.Task[None] | None = None
    bound: bool = False
    stopped: bool = False

    @property
    def source(self) -> Path:
        return self.root / "process"

    @property
    def authority(self) -> Path:
        return self.source / "authority"


class NativeStationProcess:
    """Keep each installation's authority in its own supervisor, not Station's stores."""

    def __init__(
        self,
        command: Sequence[str],
        link: EngineLink,
        signer: Ed25519PrivateKey,
        *,
        startup_timeout: float = 600,
    ) -> None:
        self.command = list(command)
        self.link = link
        self.startup_timeout = startup_timeout
        self._public_key = base64.b64encode(signer.public_key().public_bytes_raw()).decode("ascii")
        self._lifecycle_lock = asyncio.Lock()
        self._runtime: _Runtime | None = None
        self._runtimes: list[_Runtime] = []
        self._watch: asyncio.Task[None] | None = None

    async def start(self) -> None:
        async with self._lifecycle_lock:
            await self._start()

    async def _start(self) -> None:
        runtime = _Runtime(Path(tempfile.mkdtemp(prefix="dinkster-station-")), uuid4().hex)
        self._runtimes.append(runtime)
        self._runtime = runtime
        self.link.state = "starting"
        self.link.detail = self.link.base_url = ""
        self.link.reason = self.link.progress = None
        self.link.pid = self.link.instance = self.link.exit_code = None
        # Cancellation cannot stop a launch already executing in a worker thread.
        # Retain it so close waits for every spawned process before stopping them.
        runtime.launch = asyncio.create_task(asyncio.to_thread(self._launch, runtime))
        await asyncio.shield(runtime.launch)
        self._watch = asyncio.create_task(self._monitor(runtime))

    def _launch(self, runtime: _Runtime) -> None:
        from dinkster_security.browser_account import BROWSER_BINDING_PATH_ENV
        from dinkster_security.forwarding import ENTRY_AUTHENTICATION_ENV, ENTRY_PUBLIC_KEY_ENV

        prepare_process(runtime.source, runtime.instance)
        prepare_process(runtime.authority, runtime.instance)
        environment = dict(os.environ)
        environment.pop(ENTRY_AUTHENTICATION_ENV, None)
        environment.pop(BROWSER_BINDING_PATH_ENV, None)
        environment[ENTRY_PUBLIC_KEY_ENV] = self._public_key
        commands = (
            (
                runtime.authority,
                [
                    sys.executable,
                    "-m",
                    "dinkster_supervisor.authority_host",
                    "--",
                    str(runtime.authority),
                    str(runtime.source),
                    runtime.instance,
                ],
            ),
            (
                runtime.source,
                [
                    sys.executable,
                    "-m",
                    "dinkster_supervisor.supervisor",
                    "--process-state",
                    str(runtime.source),
                    "--authority-state",
                    str(runtime.authority),
                    "--instance",
                    runtime.instance,
                    "--port",
                    "0",
                    "--engine-bound-endpoint",
                    "--startup-timeout",
                    str(self.startup_timeout),
                    "--",
                    *self.command,
                ],
            ),
        )
        log_path = runtime.root / "supervisor.log"
        with log_path.open("ab") as log:
            if os.name != "nt":
                log_path.chmod(0o600)
            try:
                for directory, command in commands:
                    if sys.platform == "darwin":
                        from .macos_process_family import launch_supervisor

                        launch_supervisor(command, directory, runtime.root, environment, log_path)
                    else:
                        runtime.processes.append(
                            subprocess.Popen(
                                command,
                                env=environment,
                                stdout=log,
                                stderr=log,
                                start_new_session=os.name != "nt",
                            )
                        )
            except BaseException:
                cancel_pending_process(runtime.source, runtime.instance)
                cancel_pending_process(runtime.authority, runtime.instance)
                raise

    async def _control(
        self, runtime: _Runtime, operation: str, *, arguments: dict[str, object] | None = None
    ) -> dict[str, object]:
        return await asyncio.to_thread(
            request_process,
            runtime.source,
            runtime.instance,
            operation,
            entry_public_key=self._public_key,
            arguments=arguments,
        )

    async def _monitor(self, runtime: _Runtime) -> None:
        deadline = time.monotonic() + self.startup_timeout
        ready = False
        try:
            while True:
                status = await self._control(runtime, "status")
                if status.get("instance") != runtime.instance or status.get("protocol") != 1:
                    raise EnvironmentError("installation supervisor identity mismatch")
                if not runtime.bound:
                    binding = await self._control(runtime, "bind-entry")
                    if (
                        binding.get("instance") != runtime.instance
                        or binding.get("trustedEntry") != self._public_key
                    ):
                        raise EnvironmentError("installation authority belongs to another entry")
                    listener = read_document(runtime.source / "listener.json")
                    port = listener.get("port")
                    if (
                        listener.get("instance") != runtime.instance
                        or type(port) is not int
                        or not 0 < port <= 65535
                    ):
                        raise EnvironmentError("invalid installation supervisor listener")
                    self.link.base_url = f"http://127.0.0.1:{port}"
                    runtime.bound = True
                state = status.get("state")
                if state not in {"starting", "ready", "failed", "stopped"}:
                    raise EnvironmentError("invalid installation supervisor state")
                self.link.state = cast(str, state)
                engine = cast("dict[str, object]", status.get("engine", {}))
                self.link.pid = cast("int | None", engine.get("pid"))
                self.link.instance = cast("str | None", engine.get("instance"))
                self.link.exit_code = cast("int | None", engine.get("exitCode"))
                self.link.detail = cast(str, status.get("detail", ""))
                self.link.reason = cast("dict[str, str] | None", status.get("reason"))
                self.link.progress = cast("dict[str, object] | None", status.get("progress"))
                ready = ready or state == "ready"
                if not ready and time.monotonic() >= deadline:
                    raise EnvironmentError("installation supervisor did not become ready")
                await asyncio.sleep(0.25)
        except (EnvironmentError, OSError, ValueError):
            self.link.state = "failed"
            self.link.detail = "Installation supervisor or its native authority is unavailable."
            self.link.reason = {"code": "native-supervisor-unavailable"}

    async def resolve_native(self, request: web.Request) -> NativeCaller | None:
        from dinkster_security.auth import NativeCaller, caller_is_local, entry_request_id
        from dinkster_security.browser_account import ACCOUNT_COOKIE

        runtime = self._runtime
        if runtime is None or runtime.stopped:
            return None
        if not runtime.bound:
            raise web.HTTPServiceUnavailable(text="installation authority is not ready")

        async def call(operation: str, arguments: dict[str, object]) -> dict[str, object]:
            return await asyncio.to_thread(
                request_process,
                runtime.authority,
                runtime.instance,
                operation,
                entry_public_key=self._public_key,
                arguments=arguments,
            )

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
        if self._runtime is not runtime:
            await caller.close()
            raise web.HTTPConflict(text="installation supervisor changed during admission")
        return caller

    async def restart(self, authorize: Callable[[], Awaitable[None]] | None = None) -> None:
        async with self._lifecycle_lock:
            if authorize is not None:
                await authorize()
            runtime = self._runtime
            if runtime is None or runtime.stopped:
                await self._start()
            else:
                await self._control(runtime, "restart")
                self.link.state = "starting"

    @staticmethod
    async def _wait_stopped(directory: Path, instance: str, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while True:
            state = process_state(directory, instance)
            if state == "cancelled" or (
                state == "stopped" and process_document(directory).get("descendantsStopped") is True
            ):
                try:
                    with writer_lock(directory):
                        return
                except EnvironmentError:
                    pass
            if time.monotonic() >= deadline:
                raise EnvironmentError("installation process cleanup is unproven")
            await asyncio.sleep(0.05)

    async def close(
        self,
        *,
        authorize: Callable[[], Awaitable[None]] | None = None,
        prepare_completion: Callable[[], Awaitable[str | None]] | None = None,
    ) -> None:
        async with self._lifecycle_lock:
            if authorize is not None:
                await authorize()
            runtime = self._runtime
            if runtime is None or runtime.stopped:
                return
            if runtime.launch is not None:
                with contextlib.suppress(Exception):
                    await asyncio.shield(runtime.launch)
            completion = await prepare_completion() if prepare_completion is not None else None
            if authorize is not None:
                await authorize()
            if cancel_pending_process(runtime.source, runtime.instance):
                await self._control(
                    runtime,
                    "shutdown",
                    arguments={"completion": completion} if completion is not None else None,
                )
            if self._watch is not None:
                self._watch.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._watch
                self._watch = None
            await self._wait_stopped(runtime.source, runtime.instance, 45)
            if sys.platform == "darwin":
                from .macos_process_family import remove_supervisor

                await asyncio.to_thread(remove_supervisor, runtime.source)
            runtime.stopped = True
            self.link.state = "stopped"
            self.link.base_url = ""
            self.link.pid = self.link.progress = None

    async def cleanup(self) -> None:
        """Called after Station's HTTP runners release their retained native callers."""
        for runtime in self._runtimes:
            await self._wait_stopped(runtime.source, runtime.instance, 45)
            await self._wait_stopped(runtime.authority, runtime.instance, 120)
            for process in runtime.processes:
                await asyncio.to_thread(process.wait, timeout=10)
            if sys.platform == "darwin":
                from .macos_process_family import remove_supervisor

                await asyncio.to_thread(remove_supervisor, runtime.authority)
            shutil.rmtree(runtime.root)
        self._runtimes.clear()
