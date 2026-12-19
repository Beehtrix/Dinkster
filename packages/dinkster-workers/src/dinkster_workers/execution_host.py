"""Run independent remote worker services under one local memory governor."""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from pathlib import Path

from dinkster_memory import MemoryGovernor, parse_budgets
from dinkster_store.primitives import read_text

from .device_memory import cuda_free_bytes
from .host_memory import HostAdmission, reap_service
from .interpreter import module_command
from .transport import BoundaryListener


async def run_child(authority: HostAdmission, args: Sequence[str]) -> int:
    with tempfile.TemporaryDirectory(prefix="dk-host-") as directory:
        listener = await BoundaryListener.create(Path(directory))
        try:
            process = await asyncio.create_subprocess_exec(
                *module_command([sys.executable, "-m", "dinkster_workers.service", *args]),
                env={
                    **os.environ,
                    **listener.child_env,
                    "DINKSTER_HOST_MEMORY_ENDPOINT": listener.endpoint,
                },
            )
            exited = asyncio.create_task(process.wait())
            try:
                done, _ = await asyncio.wait(
                    (listener.connected, exited), return_when=asyncio.FIRST_COMPLETED
                )
                if listener.connected in done:
                    reader, writer = listener.connected.result()
                    await authority.serve(reader, writer, process)
                return await exited
            finally:
                if process.returncode is None:
                    await reap_service(process)
        finally:
            await listener.close()


async def run(governor: MemoryGovernor, services: Sequence[Sequence[str]]) -> int:
    authority = HostAdmission(governor)
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(run_child(authority, args)) for args in services]

        def stop() -> None:
            for task in tasks:
                if not task.cancelling():
                    task.cancel()

        if sys.platform != "win32":
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop)
    return int(any(task.result() != 0 for task in tasks if not task.cancelled()))


def main() -> None:
    parser = argparse.ArgumentParser(
        usage="%(prog)s memory.toml -- SERVICE_ARGS [-- SERVICE_ARGS ...]"
    )
    parser.add_argument("memory", type=Path)
    parser.add_argument("services", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    services: list[list[str]] = [[]]
    for arg in args.services:
        if arg == "--":
            services.append([])
        else:
            services[-1].append(arg)
    if not all(services):
        parser.error("expected service arguments for each daemon")
    data = tomllib.loads(read_text(args.memory, encoding="utf-8"))
    governor = MemoryGovernor(parse_budgets(data, str(args.memory)), free_vram=cuda_free_bytes)
    raise SystemExit(asyncio.run(run(governor, services)))


if __name__ == "__main__":
    main()
