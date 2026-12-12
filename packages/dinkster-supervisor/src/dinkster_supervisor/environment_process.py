"""Durable launch cancellation and supervisor-owned child cleanup receipts."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast
from uuid import uuid4

from filelock import FileLock

from .environment_state import EnvironmentError, read_document, write_document, writer_lock


def request_process(
    directory: Path, instance: str, operation: str, *, entry_public_key: str | None = None
) -> dict[str, object]:
    """Use the OS-owned process directory, never the public HTTP listener."""
    if not directory.is_dir():
        raise EnvironmentError("supervisor control directory is unavailable")
    # Restart waits for the child's bounded graceful shutdown before spawning it.
    timeout = 45 if operation == "restart" else 5
    with FileLock(directory / ".control.lock", timeout=45):
        request_id = uuid4().hex
        deadline = time.monotonic() + timeout
        with FileLock(directory / ".request.lock", timeout=5):
            write_document(
                directory / "request.json",
                {
                    "id": request_id,
                    "instance": instance,
                    "operation": operation,
                    "entryPublicKey": entry_public_key,
                    "expiresAt": time.time() + timeout,
                },
            )
        try:
            while time.monotonic() < deadline:
                with FileLock(directory / ".response.lock", timeout=5):
                    path = directory / "response.json"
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
                time.sleep(0.05)
            raise EnvironmentError("supervisor control request timed out")
        finally:
            with FileLock(directory / ".request.lock", timeout=5):
                with FileLock(directory / ".response.lock", timeout=5):
                    (directory / "request.json").unlink(missing_ok=True)
                    path = directory / "response.json"
                    if path.is_file() and read_document(path).get("id") == request_id:
                        path.unlink()


async def serve_process_requests(
    directory: Path,
    instance: str,
    stopped: asyncio.Event,
    handle: Callable[[str, str | None], Awaitable[dict[str, object]]],
) -> None:
    """Serve bounded native lifecycle operations without opening a network bypass."""
    last_id: object = None
    response: dict[str, object] | None = None
    while not stopped.is_set():
        try:
            if response is None:
                path = directory / "request.json"
                # Never block the public listener behind a suspended native client.
                with FileLock(directory / ".request.lock", timeout=0):
                    request = read_document(path) if path.is_file() else {}
                request_id = request.get("id")
                if request_id and request_id != last_id:
                    last_id = request_id
                    expiry = request.get("expiresAt")
                    operation = request.get("operation")
                    public_key = request.get("entryPublicKey")
                    response = {"id": request_id, "instance": instance}
                    if (
                        request.get("instance") == instance
                        and isinstance(expiry, int | float)
                        and expiry > time.time()
                        and isinstance(operation, str)
                        and operation
                        in {
                            "status",
                            "health",
                            "idle",
                            "restart",
                            "shutdown",
                            "security",
                            "bind-entry",
                        }
                        and (public_key is None or isinstance(public_key, str))
                    ):
                        try:
                            response["result"] = await handle(operation, public_key)
                        except (OSError, ValueError, EnvironmentError):
                            pass
            if response is not None:
                with FileLock(directory / ".request.lock", timeout=0):
                    with FileLock(directory / ".response.lock", timeout=0):
                        path = directory / "request.json"
                        current = read_document(path) if path.is_file() else {}
                        if current.get("id") == response["id"]:
                            write_document(directory / "response.json", response)
                response = None
        except (OSError, EnvironmentError):
            # Retry transient lock/I/O failures without replaying the operation.
            pass
        try:
            await asyncio.wait_for(stopped.wait(), timeout=0.05)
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
    directory: Path, instance: str, state: str, pid: int, *, descendants: bool = False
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


def complete_process(directory: Path, instance: str, *, descendants: bool = False) -> None:
    """Called only by the lock-holding supervisor after listener and child cleanup."""
    if process_state(directory, instance) != "running":
        raise EnvironmentError("supervisor lifecycle was not running")
    _write(directory, instance, "stopped", os.getpid(), descendants=descendants)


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
