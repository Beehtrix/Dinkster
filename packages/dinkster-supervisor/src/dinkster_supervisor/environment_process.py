"""Durable launch cancellation and supervisor-owned child cleanup receipts."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast
from uuid import uuid4

from filelock import FileLock

from .environment_state import EnvironmentError, read_document, write_document, writer_lock

AUTHORITY_OPERATIONS = frozenset(
    {"configure-authority", "resolve-caller", "current-caller", "release-caller", "security-caller"}
)
AuthorityHandler = Callable[
    [str, str | None, dict[str, object] | None], Awaitable[dict[str, object]]
]


def _write_message(path: Path, value: dict[str, object], *, authority: bool) -> None:
    if not authority:
        write_document(path, value)
        return
    # Both readers and writers hold the mailbox lock. Caller handles belong to
    # the live authority and cannot survive a crash, so these messages need no fsync.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=True)


def request_process(
    directory: Path,
    instance: str,
    operation: str,
    *,
    entry_public_key: str | None = None,
    arguments: dict[str, object] | None = None,
) -> dict[str, object]:
    """Use the OS-owned process directory, never the public HTTP listener."""
    if not directory.is_dir():
        raise EnvironmentError("supervisor control directory is unavailable")
    prefix = "authority." if operation in AUTHORITY_OPERATIONS else ""
    if arguments is not None and not prefix and operation != "shutdown":
        raise EnvironmentError("only shutdown accepts lifecycle arguments")
    # Restart waits for the child's bounded graceful shutdown before spawning it.
    timeout = 45 if operation == "restart" else 5
    poll_interval = 0.001 if prefix else 0.05
    with FileLock(directory / f".{prefix}control.lock").acquire(
        timeout=5 if prefix else 45, poll_interval=poll_interval
    ):
        request_id = uuid4().hex
        deadline = time.monotonic() + timeout
        document: dict[str, object] = {
            "id": request_id,
            "instance": instance,
            "operation": operation,
            "entryPublicKey": entry_public_key,
            "expiresAt": time.time() + timeout,
        }
        if prefix or arguments is not None:
            document["arguments"] = arguments
        with FileLock(directory / f".{prefix}request.lock").acquire(
            timeout=5, poll_interval=poll_interval
        ):
            _write_message(
                directory / f"{prefix}request.json",
                document,
                authority=bool(prefix),
            )
        try:
            while time.monotonic() < deadline:
                with FileLock(directory / f".{prefix}response.lock").acquire(
                    timeout=5, poll_interval=poll_interval
                ):
                    path = directory / f"{prefix}response.json"
                    response = read_document(path) if path.is_file() else {}
                if response.get("id") == request_id:
                    if response.get("instance") != instance:
                        raise EnvironmentError("supervisor control identity mismatch")
                    result = response.get("result")
                    if not isinstance(result, dict):
                        raise EnvironmentError("supervisor control request failed")
                    return cast("dict[str, object]", result)
                if process_state(directory, instance) in {"stopped", "cancelled"}:
                    raise EnvironmentError("supervisor control process stopped")
                time.sleep(poll_interval)
            raise EnvironmentError("supervisor control request timed out")
        finally:
            with FileLock(directory / f".{prefix}request.lock").acquire(
                timeout=5, poll_interval=poll_interval
            ):
                with FileLock(directory / f".{prefix}response.lock").acquire(
                    timeout=5, poll_interval=poll_interval
                ):
                    (directory / f"{prefix}request.json").unlink(missing_ok=True)
                    path = directory / f"{prefix}response.json"
                    if path.is_file() and read_document(path).get("id") == request_id:
                        path.unlink()


async def serve_process_requests(
    directory: Path,
    instance: str,
    stopped: asyncio.Event,
    handle: AuthorityHandler,
    *,
    handle_authority: AuthorityHandler | None = None,
) -> None:
    """Serve bounded native lifecycle operations without opening a network bypass."""

    async with asyncio.TaskGroup() as tasks:
        authority_task: asyncio.Task[None] | None = None
        if handle_authority is not None:
            authority_task = tasks.create_task(
                _serve_process_channel(
                    directory, instance, stopped, handle_authority, authority=True
                )
            )
        try:
            await _serve_process_channel(directory, instance, stopped, handle)
        finally:
            if authority_task is not None:
                authority_task.cancel()


async def _serve_process_channel(
    directory: Path,
    instance: str,
    stopped: asyncio.Event,
    handle: AuthorityHandler,
    *,
    authority: bool = False,
) -> None:
    # Identity-service waits must not hold the lifecycle mailbox or its handler.
    prefix = "authority." if authority else ""
    operations = (
        AUTHORITY_OPERATIONS
        if authority
        else frozenset(
            {"status", "health", "idle", "restart", "shutdown", "security", "bind-entry"}
        )
    )
    last_id: object = None
    response: dict[str, object] | None = None
    active_until = 0.0
    while not stopped.is_set():
        try:
            if response is None:
                path = directory / f"{prefix}request.json"
                # Never block the public listener behind a suspended native client.
                with FileLock(directory / f".{prefix}request.lock", timeout=0):
                    request = read_document(path) if path.is_file() else {}
                request_id = request.get("id")
                if request_id and request_id != last_id:
                    last_id = request_id
                    expiry = request.get("expiresAt")
                    operation = request.get("operation")
                    public_key = request.get("entryPublicKey")
                    arguments = request.get("arguments")
                    response = {"id": request_id, "instance": instance}
                    if (
                        request.get("instance") == instance
                        and isinstance(expiry, int | float)
                        and expiry > time.time()
                        and isinstance(operation, str)
                        and operation in operations
                        and (public_key is None or isinstance(public_key, str))
                        and (arguments is None or isinstance(arguments, dict))
                    ):
                        try:
                            pending = handle(
                                operation, public_key, cast("dict[str, object] | None", arguments)
                            )
                            response["result"] = (
                                await asyncio.wait_for(
                                    pending, timeout=min(5, expiry - time.time())
                                )
                                if authority
                                else await pending
                            )
                        except (OSError, ValueError, EnvironmentError):
                            pass
            if response is not None:
                with FileLock(directory / f".{prefix}request.lock", timeout=0):
                    with FileLock(directory / f".{prefix}response.lock", timeout=0):
                        path = directory / f"{prefix}request.json"
                        current = read_document(path) if path.is_file() else {}
                        if current.get("id") == response["id"]:
                            _write_message(
                                directory / f"{prefix}response.json", response, authority=authority
                            )
                response = None
                active_until = time.monotonic() + 0.25
        except (OSError, EnvironmentError):
            # Retry transient lock/I/O failures without replaying the operation.
            pass
        try:
            # HTTP admission and streaming issue consecutive live-authority checks.
            # Keep their burst responsive without fast-polling an idle authority.
            interval = 0.001 if authority and time.monotonic() < active_until else 0.05
            await asyncio.wait_for(stopped.wait(), timeout=interval)
        except TimeoutError:
            pass


def prepare_process(directory: Path, instance: str) -> None:
    directory.mkdir(parents=True, mode=0o700)
    _write(directory, instance, "pending", 0)


def process_document(directory: Path) -> dict[str, object]:
    # Windows cannot replace an open destination, even with delete sharing.
    # This lock covers I/O only; the supervisor holds its lifetime lock separately.
    with FileLock(directory / ".state.lock", timeout=30):
        return read_document(directory / "state.json")


def process_state(directory: Path, instance: str, *, pid: int = 0) -> str:
    document = process_document(directory)
    state, recorded_pid = document.get("state"), document.get("pid")
    if (
        document.get("instance") != instance
        or not isinstance(state, str)
        or state not in {"pending", "running", "stopped", "cancelled"}
        or type(recorded_pid) is not int
        or recorded_pid < 0
        or (state in {"running", "stopped"} and recorded_pid == 0)
        or (state in {"pending", "cancelled"} and recorded_pid != 0)
        or (state == "stopped" and pid not in {0, recorded_pid})
    ):
        raise EnvironmentError("invalid supervisor lifecycle record")
    return str(document["state"])


def _write(
    directory: Path,
    instance: str,
    state: str,
    pid: int,
    *,
    descendants: bool = False,
    shutdown_completion: str | None = None,
) -> None:
    with FileLock(directory / ".state.lock", timeout=30):
        write_document(
            directory / "state.json",
            {
                "instance": instance,
                "state": state,
                "pid": pid,
                "descendantsStopped": descendants,
                "updatedAt": time.time(),
                **({"shutdownCompletion": shutdown_completion} if shutdown_completion else {}),
            },
        )


@contextmanager
def process_lifetime(directory: Path, instance: str) -> Generator[bool]:
    """Claim a pending launch; hold its lock until child cleanup and supervisor exit."""
    with writer_lock(directory):
        state = process_state(directory, instance)
        if state == "cancelled":
            yield False
            return
        if state != "pending":
            raise EnvironmentError("supervisor launch was already claimed")
        _write(directory, instance, "running", os.getpid())
        yield True


def complete_process(
    directory: Path,
    instance: str,
    *,
    descendants: bool = False,
    shutdown_completion: str | None = None,
) -> None:
    """Called only by the lock-holding supervisor after listener and child cleanup."""
    if process_state(directory, instance) != "running":
        raise EnvironmentError("supervisor lifecycle was not running")
    _write(
        directory,
        instance,
        "stopped",
        os.getpid(),
        descendants=descendants,
        shutdown_completion=shutdown_completion,
    )


def cancel_pending_process(directory: Path, instance: str) -> bool:
    """Cancel unclaimed launches; return True while a supervisor owns the guard."""
    lock = writer_lock(directory)
    try:
        lock.__enter__()
    except EnvironmentError:
        return True
    try:
        state = process_state(directory, instance)
        if state == "pending":
            _write(directory, instance, "cancelled", 0)
        return False
    finally:
        lock.__exit__(None, None, None)
