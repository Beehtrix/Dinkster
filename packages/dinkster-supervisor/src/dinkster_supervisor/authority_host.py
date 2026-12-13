"""OS-private request authority outside the supervisor's process family."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import signal
import sys
import time
from pathlib import Path
from typing import cast

from aiohttp import web
from dinkster_library import LibraryClient, LibraryError
from dinkster_security.auth import (
    BROWSER_AUTH_KEY,
    NATIVE_AUTHORITY_KEY,
    PrincipalPermissionStore,
    authenticator_from_configuration,
    install_auth,
)
from dinkster_security.browser_account import BrowserAccount
from dinkster_security.machine_access import MachineAccessPolicy

from .environment_process import (
    complete_process,
    process_document,
    process_lifetime,
    process_state,
    request_process,
    serve_process_requests,
)
from .environment_state import EnvironmentError, writer_lock
from .process_family import ProcessFamily


def _key(value: object) -> bytes:
    if not isinstance(value, str) or len(value) != 44:
        raise ValueError("invalid authority entry key")
    key = base64.b64decode(value, validate=True)
    if len(key) != 32:
        raise ValueError("invalid authority entry key")
    return key


async def serve(directory: Path, source: Path, instance: str) -> None:
    stopped = asyncio.Event()
    if hasattr(signal, "SIGTERM") and hasattr(signal, "SIGINT"):
        with contextlib.suppress(NotImplementedError):
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stopped.set)
    supervisor_key: bytes | None = None
    entry_key: bytes | None = None
    app: web.Application | None = None
    runner: web.AppRunner | None = None
    library: LibraryClient | None = None
    permissions: PrincipalPermissionStore | None = None
    resources = contextlib.ExitStack()

    def source_alive() -> bool:
        if process_state(source, instance) != "running":
            return False
        try:
            with writer_lock(source):
                return False
        except EnvironmentError:
            return True

    async def lifecycle(
        operation: str, public_key: str | None, arguments: dict[str, object] | None
    ) -> dict[str, object]:
        nonlocal entry_key
        if arguments is not None or operation != "bind-entry" or app is None or not source_alive():
            raise ValueError("authority source unavailable")
        key = _key(public_key)
        if entry_key is not None and entry_key != key:
            raise ValueError("authority already belongs to another entry")
        entry_key = key
        return {"instance": instance}

    async def authority(
        operation: str, public_key: str | None, arguments: dict[str, object] | None
    ) -> dict[str, object]:
        nonlocal app, runner, supervisor_key, entry_key, permissions
        key = _key(public_key)
        if arguments is None:
            raise ValueError("missing authority arguments")
        if operation == "configure-authority":
            if app is not None or not source_alive():
                raise ValueError("authority configuration unavailable")
            if set(arguments) != {
                "authentication",
                "machineAccessPath",
                "machineAccess",
                "libraryRoot",
                "browserBindingPath",
                "forwardedBy",
                "userSessionFreshnessSeconds",
            }:
                raise ValueError("invalid authority configuration")
            configuration = arguments["authentication"]
            if not isinstance(configuration, dict):
                raise ValueError("invalid authority authentication")
            authenticator = authenticator_from_configuration(
                cast("dict[str, object]", configuration)
            )
            access_path, level, library_root = (
                arguments[name] for name in ("machineAccessPath", "machineAccess", "libraryRoot")
            )
            freshness = arguments["userSessionFreshnessSeconds"]
            browser_path = arguments["browserBindingPath"]
            if (
                not isinstance(access_path, str)
                or not isinstance(level, str)
                or not isinstance(library_root, str)
                or not isinstance(browser_path, str)
                or not isinstance(freshness, int | float)
                or isinstance(freshness, bool)
            ):
                raise ValueError("invalid authority settings")
            policy = MachineAccessPolicy.from_settings(Path(access_path), level=level)
            inherited = arguments["forwardedBy"]
            entry_key = _key(inherited) if inherited is not None else None

            def library_authority() -> LibraryClient:
                nonlocal library
                if library is None:
                    # Only the engine performs compatibility checks and migration.
                    # Once acquired, this helper survives engine restarts and teardown.
                    status = request_process(source, instance, "status")
                    if status.get("state") != "ready":
                        raise LibraryError(
                            "unavailable", "engine authorization records are not ready"
                        )
                    library = resources.enter_context(LibraryClient(Path(library_root)))
                return library

            permissions = PrincipalPermissionStore(library_authority if library_root else None)
            candidate = web.Application()
            candidate[BROWSER_AUTH_KEY] = BrowserAccount(path=Path(browser_path))
            install_auth(
                candidate,
                authenticator,
                permission_store=permissions,
                machine_access=policy,
                trusted_entry=lambda: entry_key,
                user_session_freshness_seconds=float(freshness),
            )
            runner = web.AppRunner(candidate)
            await runner.setup()
            supervisor_key = key
            app = candidate
            return {"instance": instance}
        if app is None or key not in {supervisor_key, entry_key}:
            raise ValueError("native authority requires its bound entry")
        if operation != "release-caller" and not source_alive():
            completion = app[NATIVE_AUTHORITY_KEY].shutdown_completion(arguments.get("handle"))
            receipt = process_document(source)
            if (
                operation != "current-caller"
                or completion is None
                or receipt.get("state") != "stopped"
                or receipt.get("descendantsStopped") is not True
                or receipt.get("shutdownCompletion") != completion
            ):
                return {"status": 503, "error": "authority-source-ended"}
        return await app[NATIVE_AUTHORITY_KEY].handle(operation, arguments)

    async def lifetime() -> None:
        deadline = time.monotonic() + 600
        while not stopped.is_set():
            if app is None:
                state = process_state(source, instance)
                if (
                    state in {"stopped", "cancelled"}
                    or (state == "running" and not source_alive())
                    or time.monotonic() >= deadline
                ):
                    stopped.set()
            elif not source_alive() and not app[NATIVE_AUTHORITY_KEY].has_callers():
                stopped.set()
            try:
                await asyncio.wait_for(stopped.wait(), timeout=0.1)
            except TimeoutError:
                pass

    try:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(lifetime())
            tasks.create_task(
                serve_process_requests(
                    directory, instance, stopped, lifecycle, handle_authority=authority
                )
            )
    finally:
        if runner is not None:
            await runner.cleanup()
        if permissions is not None:
            permissions.close()
        resources.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("instance")
    args = parser.parse_args()
    with process_lifetime(args.directory, args.instance) as admitted:
        if admitted:
            with ProcessFamily() as family:
                try:
                    asyncio.run(serve(args.directory, args.source, args.instance))
                finally:
                    family.stop_children()
            complete_process(args.directory, args.instance, descendants=family.proven)
    if admitted and sys.platform == "darwin":
        from .macos_process_family import remove_supervisor

        # Retained callers and child cleanup finish before this job is unloaded.
        remove_supervisor(args.directory)


if __name__ == "__main__":
    main()
