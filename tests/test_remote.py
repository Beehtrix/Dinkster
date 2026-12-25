"""The boundary crosses machines. A RemoteWorker talks to a
dinkster_workers.service daemon over authenticated TCP and the engine cannot
tell (hazard H3): same graph, same fingerprints (H4), payloads inline or
content-addressed both ways (never shm - the peers do not share memory),
device facts qualified into the remote's namespace, and every failure
conservative - a dead connection fails invocations as NodeErrors and
collapses relay footprints to zero, never claiming bytes were freed. The
daemon outlives its clients: disconnecting is not shutdown."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import ssl
import sys
import time
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import psutil
import pytest
from aiohttp import web
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from dinkster_caches import MemoryLRUCache
from dinkster_engine import (
    Engine,
    EngineEvent,
    ExecutionError,
    ExecutionRuntime,
    GraphValidationError,
)
from dinkster_graph import Graph, GraphNode, Link
from dinkster_memory import (
    GovernorReservationService,
    MemoryGovernor,
    PressureSignal,
    ReservationRequest,
)
from dinkster_protocol import AccountSecretResolver
from dinkster_server import Principal
from dinkster_server.machines import MachineTrustStore
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import (
    BoundaryDiagnostic,
    RemoteWorker,
)
from dinkster_workers.boundary import read_frame, write_frame
from dinkster_workers.host_memory import HostAdmission, HostMemoryClient
from dinkster_workers.service import READY_LINE_PREFIX
from dinkster_workers.transport import BoundaryListener
from test_isolated import DEV_MANIFEST, core_registry, image_graph
from test_relay import eventually, load_graph, write_manifest

from dinkster.account import AccountSession
from dinkster.machine_identity import IdentityMachineIssuer
from dinkster.services import resolve_services
from tests.async_scenarios import run_scenario

TESTS_DIR = Path(__file__).parent
TOKEN = "remote-secret-token-0123456789ab"

TLS_DIR = TESTS_DIR / "tls"
"""Committed test-only certificates (see tests/tls/README.md)."""
TLS_CERT = TLS_DIR / "service-cert.pem"
TLS_KEY = TLS_DIR / "service-key.pem"
TLS_OTHER_CERT = TLS_DIR / "other-cert.pem"
TLS_ARGS = ("--tls-cert", str(TLS_CERT), "--tls-key", str(TLS_KEY))


async def start_service(
    manifest: Path,
    tmp_path: Path,
    *extra_args: str,
    pythonpath: tuple[Path, ...] = (),
    port: int = 0,
    env: Mapping[str, str] | None = None,
) -> tuple[asyncio.subprocess.Process, str, int]:
    """Launch the daemon on an ephemeral port (or ``port``, for a restart
    that must reuse an endpoint) and read the announced endpoint from its
    stdout ready line."""
    token_file = tmp_path / "remote-token.txt"
    token_file.write_text(TOKEN, encoding="utf-8")
    search_path = os.pathsep.join(str(entry) for entry in (*pythonpath, TESTS_DIR))
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "dinkster_workers.service",
        "--listen",
        f"127.0.0.1:{port}",
        "--manifest",
        str(manifest),
        "--token-file",
        str(token_file),
        *extra_args,
        stdout=asyncio.subprocess.PIPE,
        env={**os.environ, **(env or {}), "PYTHONPATH": search_path},
    )
    assert proc.stdout is not None
    try:
        line = (await asyncio.wait_for(proc.stdout.readline(), 60.0)).decode()
    except BaseException:
        proc.kill()
        await proc.wait()
        raise
    assert line.startswith(READY_LINE_PREFIX), f"unexpected ready line: {line!r}"
    endpoint = line[len(READY_LINE_PREFIX) :].strip()
    kind, host, port_text = endpoint.split(":")
    assert kind == "tcp"
    return proc, host, int(port_text)


async def stop_service(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        # Windows venv launchers exit before their service children finish terminating.
        children = (
            psutil.Process(proc.pid).children(recursive=True) if sys.platform == "win32" else []
        )
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), 10.0)
        except TimeoutError:
            proc.kill()
            await proc.wait()
        if children:
            _, alive = await asyncio.to_thread(psutil.wait_procs, children, timeout=10.0)
            assert not alive, f"service children did not exit: {[child.pid for child in alive]}"


def remote_worker(host: str, port: int, registry: TypeRegistry, **kwargs: object) -> RemoteWorker:
    return RemoteWorker(
        host,
        port,
        TOKEN,
        registry,
        name="box1",
        **kwargs,  # type: ignore[arg-type]
    )


def make_engine(registry: TypeRegistry, worker: RemoteWorker) -> Engine:
    return Engine(
        schemas=dict(worker.schemas),
        registry=registry,
        worker=worker,
        cache=MemoryLRUCache(),
    )


def test_remote_admission_rejects_and_same_connection_accepts(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        try:
            registry = core_registry()
            worker = remote_worker(host, port, registry)
            await worker.start()
            try:
                engine = make_engine(registry, worker)
                with pytest.raises(GraphValidationError, match="value must be a float literal"):
                    await asyncio.wait_for(
                        engine.run(
                            Graph({"check": GraphNode("dev.execution.admission", {"value": 9})}),
                            ["check"],
                        ),
                        timeout=5,
                    )
                result = await engine.run(
                    Graph({"check": GraphNode("dev.execution.admission", {"value": 9.25})}),
                    ["check"],
                )
                assert result.outputs["check"]["value"].resolve() == 9.25
            finally:
                await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def big_image_graph() -> Graph:
    """Payloads far above DEFAULT_SHM_THRESHOLD: locally these would ride
    shm; remotely they must ride inline and still work."""
    return Graph(
        nodes={
            "g": GraphNode("dev.image.gradient", {"width": 512, "height": 256}),
            "i": GraphNode("dev.image.invert", {"image": Link("g", "image")}),
            "s": GraphNode("dev.image.stats", {"image": Link("i", "image")}),
        }
    )


@pytest.mark.parametrize("selected", (False, True))
def test_remote_switch_executes_only_the_selected_input(tmp_path: Path, selected: bool) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        try:
            registry = core_registry()
            worker = remote_worker(host, port, registry)
            await worker.start()
            try:
                engine = make_engine(registry, worker)
                graph = Graph(
                    {
                        "first": GraphNode("dev.execution.value", {"value": 17}),
                        "second": GraphNode("dev.execution.value", {"value": 43}),
                        "route": GraphNode(
                            "dev.execution.lazy_select",
                            {
                                "choose_right": selected,
                                "left": Link("first", "value"),
                                "right": Link("second", "value"),
                            },
                        ),
                    }
                )

                result = await engine.run(graph, ["route"])
                expected = "second" if selected else "first"
                assert result.outputs["route"]["value"].resolve() == (43 if selected else 17)
                assert set(result.executed) == {expected, "route"}
            finally:
                await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_remote_graph_matches_local_fingerprints_and_never_shm(
    tmp_path: Path,
) -> None:
    """The engine runs the same graph through a remote service and through
    an in-process-launched isolated worker; fingerprints must be identical
    (H4: location independence), and no remote crossing may ever report
    shm - big payloads ride cas (negotiated), small ones inline."""

    async def run_remote() -> tuple[dict[str, str], dict[str, str]]:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        diagnostics: list[BoundaryDiagnostic] = []
        try:
            registry = core_registry()
            worker = remote_worker(host, port, registry, on_diagnostic=diagnostics.append)
            await worker.start()
            assert worker.machine_id is None
            try:
                engine = make_engine(registry, worker)
                small = await engine.run(image_graph(), ["s", "b"])
                big = await engine.run(big_image_graph(), ["s"])
                assert diagnostics, "remote invocations must report diagnostics"
                for diag in diagnostics:
                    for edge in (*diag.inputs, *diag.outputs):
                        assert edge.transport in ("inline", "cas")
                return (
                    {o: v.fingerprint for o, v in small.outputs["s"].items()},
                    {o: v.fingerprint for o, v in big.outputs["s"].items()},
                )
            finally:
                await worker.close()
        finally:
            await stop_service(proc)

    async def run_local() -> tuple[dict[str, str], dict[str, str]]:
        from dinkster_workers import IsolatedWorker

        registry = core_registry()
        worker = IsolatedWorker(DEV_MANIFEST, registry)
        await worker.start()
        try:
            engine = make_engine(registry, worker)  # type: ignore[arg-type]
            small = await engine.run(image_graph(), ["s", "b"])
            big = await engine.run(big_image_graph(), ["s"])
            return (
                {o: v.fingerprint for o, v in small.outputs["s"].items()},
                {o: v.fingerprint for o, v in big.outputs["s"].items()},
            )
        finally:
            await worker.close()

    async def scenario() -> None:
        assert await run_remote() == await run_local()

    run_scenario(scenario())


def test_remote_big_payloads_ride_cas_and_dedup(tmp_path: Path) -> None:
    """A big value consumed by two invocations crosses the wire once: the
    first crossing negotiates cas and carries bytes, the second is
    digest-only - and if dedup resolution were broken, the second
    invocation would fail instead of blending correctly."""

    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        diagnostics: list[BoundaryDiagnostic] = []
        try:
            registry = core_registry()
            worker = remote_worker(host, port, registry, on_diagnostic=diagnostics.append)
            await worker.start()
            try:
                engine = make_engine(registry, worker)
                # g's big image feeds both i and b: same payload, two
                # invocations, two crossings - one blob.
                graph = Graph(
                    nodes={
                        "g": GraphNode("dev.image.gradient", {"width": 512, "height": 256}),
                        "i": GraphNode("dev.image.invert", {"image": Link("g", "image")}),
                        "b": GraphNode(
                            "dev.image.blend",
                            {
                                "a": Link("g", "image"),
                                "b": Link("i", "image"),
                                "ratio": 0.5,
                            },
                        ),
                        "s": GraphNode("dev.image.stats", {"image": Link("b", "image")}),
                    }
                )
                result = await engine.run(graph, ["s"])
                assert result.outputs["s"]["mean"].resolve() == pytest.approx(0.5)
                big_edges = [
                    edge
                    for diag in diagnostics
                    for edge in (*diag.inputs, *diag.outputs)
                    if edge.size_bytes >= 256 * 1024
                ]
                assert big_edges, "the gradient must be big enough to matter"
                assert all(edge.transport == "cas" for edge in big_edges)
            finally:
                await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_wrong_token_is_refused(tmp_path: Path) -> None:
    from dinkster_workers import TransportError

    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        try:
            worker = RemoteWorker(
                host,
                port,
                "x" * len(TOKEN),
                core_registry(),
                name="box1",
                connect_timeout=10.0,
            )
            with pytest.raises((TransportError, RuntimeError), match="handshake"):
                await worker.start()
            await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_stale_protocol_client_is_refused_at_hello(tmp_path: Path) -> None:
    from dinkster_workers import PROTOCOL_VERSION
    from dinkster_workers.boundary import read_frame, write_frame

    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        try:
            reader, writer = await asyncio.open_connection(host, port)
            try:
                writer.write(TOKEN.encode("utf-8"))
                await writer.drain()
                await write_frame(
                    writer,
                    {
                        "type": "clientHello",
                        "protocol": PROTOCOL_VERSION - 1,
                        "payloadTransports": ["inline", "cas"],
                    },
                    [],
                )
                frame = await asyncio.wait_for(read_frame(reader), timeout=10.0)
                assert frame is not None
                header, _ = frame
                assert header["type"] == "error"
                assert "protocol mismatch" in str(header["message"])
                assert f"service speaks {PROTOCOL_VERSION}" in str(header["message"])
            finally:
                writer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_daemon_outlives_clients_and_refuses_concurrent_ones(tmp_path: Path) -> None:
    """One conversation at a time: a second authenticated client is refused
    with the service's own words. Disconnecting the first client ends only
    that conversation - the daemon serves the next engine, warm."""

    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        try:
            registry = core_registry()
            first = remote_worker(host, port, registry)
            await first.start()
            try:
                second = remote_worker(host, port, core_registry())
                with pytest.raises(RuntimeError, match="busy"):
                    await second.start()
                await second.close()
            finally:
                await first.close()

            # The daemon frees its one-conversation slot when it notices the
            # first client's disconnect - eventually, not instantly. Poll
            # until the slot opens rather than assuming a timing window.
            third = remote_worker(host, port, core_registry())
            deadline = asyncio.get_running_loop().time() + 10.0
            while True:
                try:
                    await third.start()
                    break
                except RuntimeError as exc:
                    if "busy" not in str(exc):
                        raise
                    if asyncio.get_running_loop().time() > deadline:
                        raise
                    await third.close()
                    await asyncio.sleep(0.05)
                    third = remote_worker(host, port, core_registry())
            try:
                engine = make_engine(core_registry(), third)
                result = await engine.run(image_graph(), ["s"])
                assert result.outputs["s"]
            finally:
                await third.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


@pytest.mark.parametrize(("local", "host"), [("ram", "ram"), ("vram:cuda:0", "vram:cuda:1")])
def test_host_cancel_and_resident_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local: str, host: str
) -> None:
    inventory = iter([("GPU-a", "GPU-b"), ("GPU-b",)])
    monkeypatch.setattr("dinkster_workers.host_memory.cuda_device_uuids", lambda: next(inventory))

    class Scratch:
        held = 0

        def footprint(self, device: str) -> int:
            return self.held if device == local else 0

        async def shed(self, pressure: PressureSignal) -> int:
            assert pressure.device == local
            trimming.set()
            await resume.wait()
            self.held -= 50
            return pressure.bytes_needed

    trimming = asyncio.Event()
    resume = asyncio.Event()

    async def scenario() -> None:
        governor = MemoryGovernor({"vram:cuda:0": 1, host: 750})
        available: list[int | None] = []
        governor.subscribe_reserved(
            lambda device, total: available.append(governor.available(device))
        )
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(60)"
        )
        authority = HostAdmission(governor)
        listener = await BoundaryListener.create(tmp_path, transport="tcp")
        try:
            for name, value in listener.child_env.items():
                monkeypatch.setenv(name, value)
            client = await HostMemoryClient.connect(
                listener.endpoint, lambda: pytest.fail("unexpected host loss")
            )
            reader, writer = await listener.connected
            serving = asyncio.create_task(authority.serve(reader, writer, proc))
            try:
                scratch = Scratch()
                await client.bind({"model": scratch, "alias": scratch})
                batch = [ReservationRequest(local, 500)]
                first, granted = await client.reserve(batch, wait=True)
                assert granted == {local: 500}
                assert governor.reserved(host) == 500
                assert governor.reserved("vram:cuda:0") == 0
                waiting = asyncio.create_task(client.reserve(batch, wait=True))
                await asyncio.sleep(0)
                with pytest.raises(RuntimeError, match="could not reserve"):
                    await client.reserve(batch, wait=False)
                waiting.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiting
                scratch.held = 300
                await client.report({"model": {"footprints": {local: 300}}}, release=first)
                exact, granted = await client.reserve(
                    [ReservationRequest(local, 600, minimum_bytes=440)], wait=False
                )
                assert granted == {local: 450}
                assert available == [250, 450, 0]
                await client.release(exact)
                trim = asyncio.create_task(governor.shed(host, 100))
                await asyncio.wait_for(trimming.wait(), 5)
                grant, _ = await asyncio.wait_for(
                    client.reserve([ReservationRequest(local, 1)], wait=False), 5
                )
                await client.release(grant)
                resume.set()
                assert await trim == 50
                assert governor.footprint(host) == 250
            finally:
                await client.close()
                await serving
            assert governor.available(host) == 750
            assert proc.returncode is not None
        finally:
            await listener.close()
            if proc.returncode is None:
                await stop_service(proc)

    run_scenario(scenario())


def test_execution_host_limits_services_and_stops_them_on_loss(tmp_path: Path) -> None:
    async def scenario() -> None:
        manifest = write_manifest(tmp_path)
        with manifest.open("a") as stream:
            stream.write('reservations = "memorypack_nodes:reserve_load"\n')
        config = tmp_path / "memory.toml"
        config.write_text("[budgets]\nram = 499\n")
        args = ("--listen", "127.0.0.1:0", "--manifest", str(manifest))
        host = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "dinkster_workers.execution_host",
            str(config),
            "--",
            *args,
            "--",
            *args,
            stdout=asyncio.subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": str(TESTS_DIR), "DINKSTER_REMOTE_TOKEN": TOKEN},
        )
        assert host.stdout is not None
        workers: list[RemoteWorker] = []
        try:
            for cap in (620, 460):
                line = (await asyncio.wait_for(host.stdout.readline(), 30)).decode()
                assert line.startswith(READY_LINE_PREFIX)
                registry = core_registry()
                controller = MemoryGovernor({"ram@box1": cap})
                worker = remote_worker(
                    "127.0.0.1",
                    int(line.rsplit(":", 1)[1]),
                    registry,
                    reservations=GovernorReservationService(controller),
                )
                workers.append(worker)
                await worker.start()
                graph = Graph({"hold": GraphNode("mem.hold", {"milliseconds": 0})})
                result = await make_engine(registry, worker).run(graph, ["hold"])
                assert result.outputs["hold"]["grant"].resolve() == min(cap, 499)
                controller.set_budget("ram@box1", 700)
                with pytest.raises(ExecutionError, match="499-byte budget"):
                    await make_engine(registry, worker).run(load_graph(), ["load"])
            host.kill()
            await asyncio.wait_for(host.wait(), 10)
            assert await eventually(lambda: all(not worker.alive for worker in workers))
        finally:
            for worker in workers:
                await worker.close()
            if host.returncode is None:
                await stop_service(host)

    run_scenario(scenario())


@pytest.mark.parametrize("kill", [False, True])
def test_services_share_execution_host_budget(tmp_path: Path, kill: bool) -> None:
    async def scenario() -> None:
        manifest = write_manifest(tmp_path)
        with manifest.open("a") as stream:
            stream.write('reservations = "memorypack_nodes:reserve_load"\n')
        governor = MemoryGovernor({"ram": 750})
        authority = HostAdmission(governor)
        services: list[asyncio.subprocess.Process] = []
        workers: list[RemoteWorker] = []
        engines: list[Engine] = []
        controllers = [MemoryGovernor({"ram@box1": 750}) for _ in range(2)]
        entered = tmp_path / "entered"
        finish = tmp_path / "finish"
        async with asyncio.TaskGroup() as group:
            try:
                for controller in controllers:
                    listener = await BoundaryListener.create(tmp_path, transport="tcp")
                    try:
                        proc, host, port = await start_service(
                            manifest,
                            tmp_path,
                            env={
                                **listener.child_env,
                                "DINKSTER_HOST_MEMORY_ENDPOINT": listener.endpoint,
                            },
                        )
                        services.append(proc)
                        reader, writer = await asyncio.wait_for(listener.connected, 5)
                        group.create_task(authority.serve(reader, writer, proc))
                    finally:
                        group.create_task(listener.close())
                    registry = core_registry()
                    worker = remote_worker(
                        host,
                        port,
                        registry,
                        governor=controller,
                        reservations=GovernorReservationService(controller),
                    )
                    workers.append(worker)
                    await worker.start()
                    engines.append(make_engine(registry, worker))
                graph = Graph(
                    {
                        "hold": GraphNode(
                            "mem.thread_hold", {"entered": str(entered), "finish": str(finish)}
                        )
                    }
                )
                first = asyncio.create_task(engines[0].run(graph, ["hold"]))
                assert await eventually(entered.exists)
                assert governor.reserved("ram") == 500
                second = asyncio.create_task(engines[1].run(load_graph(vram=0), ["load"]))
                assert await eventually(lambda: controllers[1].reserved("ram@box1") == 500)
                assert not await eventually(second.done, timeout=0.2)
                if kill:
                    services[0].kill()
                    await services[0].wait()
                else:
                    finish.touch()
                    await first
                assert (await asyncio.wait_for(second, 8)).outputs["load"]
                assert await eventually(lambda: governor.available("ram") == 450)
                await workers[1].close()
                assert await governor.shed("ram", 300) == 0
                assert governor.footprint("ram") == 300
                if kill:
                    first.cancel()
                    await asyncio.gather(first, return_exceptions=True)
            finally:
                finish.touch()
                for worker in workers:
                    await worker.close()
                for proc in services:
                    await stop_service(proc)
            assert await eventually(lambda: governor.available("ram") == 750)

    run_scenario(scenario())


def test_daemon_waits_for_detached_sync_invocation_before_handover(tmp_path: Path) -> None:
    """A disconnected engine's synchronous node keeps the conversation slot
    until its thread exits. The next engine cannot overlap it, and the warm
    pack's resident memory remains accounted when handover completes."""

    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "memorypack"\npublisher = "dinkster"\n'
            'type-namespaces = ["mem"]\n\n[pack.entry]\n'
            'nodes = "memorypack_nodes:NODES"\ntypes = "memorypack_nodes:register_types"\n'
            'consumers = "memorypack_nodes:memory_consumers"\n'
        )
        entered = tmp_path / "thread-entered"
        finish = tmp_path / "thread-finish"
        vram_remote = "vram:cuda:0@box1"
        ram_remote = "ram@box1"
        governor = MemoryGovernor({vram_remote: 1000, ram_remote: 1000})
        proc, host, port = await start_service(manifest, tmp_path)

        def footprint(device: str) -> int:
            consumers = governor.status().get(device, {}).get("consumers", {})
            return int(consumers.get("memorypack:models", 0))  # type: ignore[union-attr, arg-type]

        try:
            registry = core_registry()
            first = remote_worker(host, port, registry, governor=governor)
            await first.start()
            first_engine = make_engine(registry, first)
            loaded = await first_engine.run(
                Graph(
                    nodes={
                        "load": GraphNode(
                            "mem.load",
                            {"name": "retained", "vram": 400, "ram": 300},
                        )
                    }
                ),
                ["load"],
            )
            assert loaded.outputs["load"]
            assert await eventually(lambda: footprint(vram_remote) == 400)
            assert footprint(ram_remote) == 300

            blocked_run = asyncio.create_task(
                first_engine.run(
                    Graph(
                        nodes={
                            "hold": GraphNode(
                                "mem.thread_hold",
                                {"entered": str(entered), "finish": str(finish)},
                            )
                        }
                    ),
                    ["hold"],
                )
            )
            assert await eventually(entered.exists)
            await first.close()
            assert await eventually(lambda: footprint(vram_remote) == 0)
            assert footprint(ram_remote) == 0

            refusal_deadline = asyncio.get_running_loop().time() + 0.5
            refusals = 0
            while asyncio.get_running_loop().time() < refusal_deadline:
                refused = remote_worker(host, port, core_registry(), governor=governor)
                with pytest.raises(RuntimeError, match="busy"):
                    await refused.start()
                await refused.close()
                refusals += 1
                await asyncio.sleep(0.05)
            assert refusals >= 3
            assert not finish.exists()

            finish.touch()
            with pytest.raises(ExecutionError, match="remote worker 'box1' is not running"):
                await blocked_run

            second_registry = core_registry()
            second = remote_worker(host, port, second_registry, governor=governor)
            deadline = asyncio.get_running_loop().time() + 10.0
            while True:
                try:
                    await second.start()
                    break
                except RuntimeError as exc:
                    if "busy" not in str(exc):
                        raise
                    if asyncio.get_running_loop().time() > deadline:
                        raise
                    await second.close()
                    await asyncio.sleep(0.05)
                    second = remote_worker(host, port, second_registry, governor=governor)
            try:
                assert await eventually(lambda: footprint(vram_remote) == 400)
                assert footprint(ram_remote) == 300
                result = await make_engine(second_registry, second).run(
                    Graph(nodes={"state": GraphNode("mem.consumer_state", {})}),
                    ["state"],
                )
                assert result.outputs["state"]["created"].resolve() == 1
                assert result.outputs["state"]["live"].resolve() == 1
            finally:
                await second.close()
        finally:
            finish.touch(exist_ok=True)
            await stop_service(proc)

    run_scenario(scenario())


def test_service_death_fails_pending_invocations(tmp_path: Path) -> None:
    """Killing the service mid-invocation must resolve the pending call as
    a NodeError naming the worker - never a hang, never a fabricated
    result."""

    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "isopack"\npublisher = "dinkster"\n'
            'type-namespaces = ["iso"]\n\n[pack.entry]\n'
            'nodes = "isopack_nodes:NODES"\ntypes = "isopack_nodes:register_types"\n'
        )
        proc, host, port = await start_service(manifest, tmp_path)
        try:
            registry = core_registry()
            worker = remote_worker(host, port, registry)
            await worker.start()
            try:
                entered = asyncio.Event()

                def on_event(event: EngineEvent) -> None:
                    if event.kind == "node_event" and event.detail.get("name") == "progress":
                        entered.set()

                engine = Engine(
                    schemas=dict(worker.schemas),
                    registry=registry,
                    worker=worker,
                    cache=MemoryLRUCache(),
                    on_event=on_event,
                )
                graph = Graph(
                    nodes={"sleep": GraphNode("iso.chatty", {"value": "zzz", "seconds": 30.0})}
                )
                run = asyncio.create_task(engine.run(graph, ["sleep"]))
                await asyncio.wait_for(entered.wait(), 5)
                proc.kill()
                await proc.wait()
                with pytest.raises(ExecutionError, match="remote worker 'box1' is not running"):
                    await asyncio.wait_for(run, 30.0)
            finally:
                await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_remote_relay_qualifies_devices_and_collapses_on_death(
    tmp_path: Path,
) -> None:
    """The remote's memory consumers register with the local governor under
    remote-qualified residency classes - its cuda:0 is never our cuda:0,
    its ram is never our ram - and the moment the connection dies their
    footprints read zero."""

    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "memorypack"\npublisher = "dinkster"\n'
            'type-namespaces = ["mem"]\n\n[pack.entry]\n'
            'nodes = "memorypack_nodes:NODES"\ntypes = "memorypack_nodes:register_types"\n'
            'consumers = "memorypack_nodes:memory_consumers"\n'
        )
        vram_remote = "vram:cuda:0@box1"
        ram_remote = "ram@box1"
        # The worker can discover a device before the operator sets a cap.
        governor = MemoryGovernor({vram_remote: 1000})
        proc, host, port = await start_service(manifest, tmp_path)
        try:
            registry = core_registry()
            worker = remote_worker(host, port, registry, governor=governor)
            await worker.start()
            try:
                consumers = governor.status()[vram_remote]["consumers"]
                assert "memorypack:models" in consumers  # type: ignore[operator]

                engine = make_engine(registry, worker)
                await engine.run(
                    Graph(
                        nodes={
                            "load": GraphNode(
                                "mem.load",
                                {"name": "sd15.safetensors", "vram": 400, "ram": 300},
                            )
                        }
                    ),
                    ["load"],
                )

                def footprint(device: str) -> int:
                    consumers = governor.status().get(device, {}).get("consumers", {})
                    return int(consumers.get("memorypack:models", 0))  # type: ignore[union-attr, arg-type]

                assert await eventually(lambda: footprint(vram_remote) == 400)
                assert footprint(ram_remote) == 300
                assert governor.status()[ram_remote]["budgetBytes"] is None
                # Nothing unqualified: the remote's bytes never land on
                # local-namespace lanes.
                assert footprint("vram:cuda:0") == 0
                assert footprint("ram") == 0

                proc.kill()
                await proc.wait()
                assert await eventually(lambda: footprint(vram_remote) == 0)
                assert footprint(ram_remote) == 0
            finally:
                await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_remote_never_accepts_shm_descriptors() -> None:
    """Defense in depth: even if a peer advertised an shm payload, the
    remote codec must refuse it - a segment name from another machine
    would attach to unrelated local memory."""
    from dinkster_workers import BoundaryError, ValueCodec

    registry = TypeRegistry()
    register_core_types(registry)
    codec = ValueCodec(registry, use_shm=False, accept_shm=False)
    wire = {
        "typeId": "STRING",
        "fingerprint": "f",
        "metaBlob": 0,
        "payload": {"transport": "shm", "segment": "dinksterdeadbeef", "size": 4},
    }
    from dinkster_values import default_encode

    with pytest.raises(BoundaryError, match="shm payloads are not accepted"):
        codec.decode(wire, [default_encode({})], [])


def test_tls_round_trip_executes(tmp_path: Path) -> None:
    """A daemon serving with --tls-cert/--tls-key and a client pinning that
    certificate complete the handshake and execute a graph exactly like the
    plaintext pair; the wire protocol is untouched by the wrapping."""

    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path, *TLS_ARGS)
        try:
            registry = core_registry()
            # An engine that judges account proofs still serves a peer that
            # offers none; that peer is simply unproven.
            worker = remote_worker(
                host,
                port,
                registry,
                tls_ca_file=TLS_CERT,
                machine_issuer=IdentityMachineIssuer("http://127.0.0.1:9"),
            )
            assert worker.machine_id is None
            await worker.start()
            try:
                # Fingerprint independently recorded with openssl x509 -sha256.
                assert worker.machine_id == (
                    "tls-sha256:1c87c4e3861e3eb02f4717cd71810fdc00836a8b31377c2f44e5e1aefafb94c3"
                )
                engine = make_engine(registry, worker)
                result = await engine.run(image_graph(), ["s", "b"])
                assert result.outputs["s"], "TLS round trip must produce outputs"
                assert await worker.approve_machine() is None
            finally:
                await worker.close()
            assert worker.machine_id is None
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def secret_manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "dinkster-pack.toml"
    manifest.write_text(
        '[pack]\nname = "secretpack"\npublisher = "dinkster"\n\n'
        '[pack.entry]\nnodes = "secretpack_nodes:NODES"\n'
    )
    return manifest


def test_tls_worker_receives_a_secret_only_while_its_account_trusts_that_machine(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        manifest = secret_manifest(tmp_path)
        proc, host, port = await start_service(manifest, tmp_path, *TLS_ARGS)
        trusted: set[str | None] = set()
        resolver = AccountSecretResolver(
            lambda name: (
                ("synthetic-credential", "account") if name == "image-host" else (None, None)
            ),
            lambda owner, machine, approved: machine in trusted,
        )
        graph = Graph(nodes={"n": GraphNode("secretpack.length", {"key": "image-host"})})
        try:
            registry = core_registry()
            worker = remote_worker(host, port, registry, tls_ca_file=TLS_CERT)
            await worker.start()
            try:
                engine = make_engine(registry, worker)
                execution = ExecutionRuntime(
                    worker, resolve_secret=resolver, secret_account_id="alice"
                )
                with pytest.raises(ExecutionError, match="box1 is not trusted to use this secret"):
                    await engine.run(graph, ["n"], execution=execution, cache_enabled=False)
                trusted.add(worker.machine_id)
                result = await engine.run(graph, ["n"], execution=execution, cache_enabled=False)
                assert result.outputs["n"]["length"].resolve() == len("synthetic-credential")
                # A resolver without its account's machine trust never leaves this engine.
                with pytest.raises(ExecutionError, match="box1 is not trusted to use this secret"):
                    await engine.run(
                        graph,
                        ["n"],
                        execution=replace(execution, resolve_secret=lambda name: resolver(name)),
                        cache_enabled=False,
                    )
                trusted.clear()
                with pytest.raises(ExecutionError, match="box1 is not trusted to use this secret"):
                    await engine.run(graph, ["n"], execution=execution, cache_enabled=False)
            finally:
                await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_a_resumed_connection_gets_no_secret_for_an_invocation_admitted_before_it(
    tmp_path: Path,
) -> None:
    """The daemon's secret request for an invocation admitted on the old stream
    arrives only after the connection is cut and resumed; the resumed stream
    carries no secret authority of its own, so the value is never sent."""

    async def scenario() -> None:
        proc, host, port = await start_service(secret_manifest(tmp_path), tmp_path, *TLS_ARGS)
        held: list[tuple[dict[str, Any], list[bytes]]] = []
        answers: list[tuple[dict[str, Any], list[bytes]]] = []
        request_held = asyncio.Event()
        streams: list[tuple[asyncio.StreamWriter, asyncio.StreamWriter, asyncio.Lock]] = []
        upstream_tls = ssl.create_default_context(cafile=str(TLS_CERT))
        downstream_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        downstream_tls.load_cert_chain(TLS_CERT, TLS_KEY)

        async def relay(
            engine_reader: asyncio.StreamReader, engine_writer: asyncio.StreamWriter
        ) -> None:
            first = not streams
            service_reader, service_writer = await asyncio.open_connection(
                host, port, ssl=upstream_tls
            )
            to_engine_lock = asyncio.Lock()
            streams.append((engine_writer, service_writer, to_engine_lock))

            async def to_service() -> None:
                service_writer.write(await engine_reader.readexactly(len(TOKEN)))
                while (frame := await read_frame(engine_reader)) is not None:
                    if frame[0].get("type") == "secretResult":
                        answers.append(frame)
                    await write_frame(service_writer, *frame)

            async def to_engine() -> None:
                while (frame := await read_frame(service_reader)) is not None:
                    if first and frame[0].get("type") == "resolveSecret":
                        # Delivered only once the connection has been resumed.
                        held.append(frame)
                        request_held.set()
                        continue
                    async with to_engine_lock:
                        await write_frame(engine_writer, *frame)

            try:
                await asyncio.wait(
                    (asyncio.create_task(to_service()), asyncio.create_task(to_engine())),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            except (ConnectionError, asyncio.IncompleteReadError, ssl.SSLError):
                pass
            finally:
                service_writer.close()
                engine_writer.close()

        trusted: set[str | None] = set()
        resolver = AccountSecretResolver(
            lambda name: ("synthetic-credential", "account"),
            lambda owner, machine, approved: machine in trusted,
        )
        server = await asyncio.start_server(relay, "127.0.0.1", 0, ssl=downstream_tls)
        relay_port = server.sockets[0].getsockname()[1]
        registry = core_registry()
        worker = remote_worker(
            "127.0.0.1",
            relay_port,
            registry,
            tls_ca_file=TLS_CERT,
            engine_instance_id="resumed-secret-engine",
        )
        resumed: RemoteWorker | None = None
        try:
            await worker.start()
            trusted.add(worker.machine_id)
            engine = make_engine(registry, worker)
            run = asyncio.create_task(
                engine.run(
                    Graph(nodes={"n": GraphNode("secretpack.length", {"key": "image-host"})}),
                    ["n"],
                    execution=ExecutionRuntime(
                        worker, resolve_secret=resolver, secret_account_id="alice"
                    ),
                    cache_enabled=False,
                )
            )
            await asyncio.wait_for(request_held.wait(), 10)
            engine_writer, service_writer, _ = streams[0]
            engine_writer.transport.abort()
            service_writer.transport.abort()
            assert await eventually(lambda: not worker.alive, timeout=10.0)
            resumed = remote_worker(
                "127.0.0.1",
                relay_port,
                registry,
                tls_ca_file=TLS_CERT,
                engine_instance_id="resumed-secret-engine",
                resume_from=worker,
            )
            await resumed.start()
            # The same daemon and certificate: only the stream changed.
            assert worker.machine_id in trusted
            engine_writer, _, lock = streams[-1]
            async with lock:
                await write_frame(engine_writer, *held[0])
            with pytest.raises(ExecutionError, match="Secret execution failed"):
                await asyncio.wait_for(run, 30)
            ((answer, payloads),) = answers
            assert answer["requestId"] == held[0][0]["requestId"]
            assert (answer["available"], payloads) == (False, [])
        finally:
            if resumed is not None:
                await resumed.close()
            await worker.close()
            server.close()
            await stop_service(proc)

    run_scenario(scenario())


ACCESS_TOKEN = "synthetic-access-token"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


class FakeIssuer:
    """A local identity issuer with a test key: JWKS, machine enrollment and status.

    Switches make it issue the proofs an engine must refuse.
    """

    def __init__(self) -> None:
        self.key = Ed25519PrivateKey.generate()
        self.signer = self.key
        self.subject = "u_alice"
        self.machine_class = "account"
        self.certificate: str | None = None
        self.issued_at_offset = 0
        self.active = True
        self.issued = 0
        self.base = ""
        self._challenges: dict[str, tuple[str, str, bytes]] = {}

    async def start(self) -> web.AppRunner:
        app = web.Application()
        app.router.add_get("/.well-known/jwks.json", self._jwks)
        app.router.add_post("/machines/challenges", self._challenge)
        app.router.add_post("/machines/assertions", self._assertion)
        app.router.add_post("/machines/status", self._status)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self.base = f"http://127.0.0.1:{runner.addresses[0][1]}"
        return runner

    async def _jwks(self, request: web.Request) -> web.Response:
        public = _b64(self.key.public_key().public_bytes_raw())
        jwk = {"kty": "OKP", "crv": "Ed25519", "x": public, "kid": "test", "alg": "Ed25519"}
        return web.json_response({"keys": [jwk]})

    async def _challenge(self, request: web.Request) -> web.Response:
        if request.headers.get("Authorization") != f"Bearer {ACCESS_TOKEN}":
            raise web.HTTPUnauthorized()
        body = await request.json()
        challenge_id = str(uuid4())
        key, certificate = body["public_key"]["x"], body["certificate_sha256"]
        message = "dinkster-machine-enrollment-v1\n" + json.dumps(
            {"public_key": key, "certificate_sha256": certificate, "nonce": challenge_id},
            sort_keys=True,
            separators=(",", ":"),
        )
        self._challenges[challenge_id] = (key, certificate, message.encode("ascii"))
        return web.json_response({"challenge_id": challenge_id, "message": message})

    async def _assertion(self, request: web.Request) -> web.Response:
        if request.headers.get("Authorization") != f"Bearer {ACCESS_TOKEN}":
            raise web.HTTPUnauthorized()
        body = await request.json()
        key, certificate, message = self._challenges.pop(body["challenge_id"])
        Ed25519PublicKey.from_public_bytes(_unb64(key)).verify(_unb64(body["signature"]), message)
        now = int(time.time()) + self.issued_at_offset
        claims = {
            "iss": self.base,
            "aud": "dinkster-machine",
            "token_use": "machine_identity",
            "sub": self.subject,
            "client_id": "machine-client",
            "sid": "synthetic-family",
            "machine_id": "synthetic-enrollment",
            "generation": str(uuid4()),
            "jwk": {"kty": "OKP", "crv": "Ed25519", "x": key},
            "certificate_sha256": self.certificate or certificate,
            "class": self.machine_class,
            "iat": now,
            "exp": now + 300,
            "jti": str(uuid4()),
        }
        signed = (
            _b64(json.dumps({"alg": "Ed25519", "kid": "test", "typ": "JWT"}).encode())
            + "."
            + _b64(json.dumps(claims).encode())
        )
        token = signed + "." + _b64(self.signer.sign(signed.encode("ascii")))
        self.issued += 1
        return web.json_response({"assertion": token, "enrollment_id": "synthetic-enrollment"})

    async def _status(self, request: web.Request) -> web.Response:
        return web.json_response({"active": self.active})


def signed_in_install(tmp_path: Path, issuer: str) -> dict[str, str]:
    """A synthetic machine sign-in for the service's install; returns the service environment."""
    home = tmp_path / "account-home"
    gateway = "https://gateway.invalid"
    account = AccountSession(
        resolve_services(identity_base=issuer, catalog_base="", gateway_base=gateway),
        home=home,
        install_root=tmp_path / "install",
    )
    account.state_path.parent.mkdir(parents=True)
    account.state_path.write_text(
        json.dumps(
            {
                "format": "dinkster.account/1",
                "client_id": "machine-client",
                "session_id": "synthetic-session",
                "access_token": ACCESS_TOKEN,
                "refresh_token": "synthetic-refresh-token",
                "expires_at": time.time() + 3600,
                "scope": "openid profile email projects:gateway offline_access machines:manage",
            }
        )
    )
    account.machine_key_path.write_bytes(
        Ed25519PrivateKey.generate().private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return {
        "DINKSTER_HOME": str(home),
        "DINKSTER_ACCOUNT_IDENTITY_BASE": issuer,
        "DINKSTER_REMOTE_CATALOG_BASE": "",
        "DINKSTER_REMOTE_GATEWAY_BASE": gateway,
    }


def account_resolver(
    trust: MachineTrustStore, account: str, issuer: str, owner: str = "account"
) -> AccountSecretResolver:
    principal = Principal(account, {}, issuer=issuer)
    return AccountSecretResolver(
        lambda name: ("synthetic-credential", owner) if name == "image-host" else (None, None),
        lambda owner, machine, approved: trust.trusted(principal, machine, approved, owner=owner),
    )


@pytest.mark.parametrize(
    "proof", ["account", "service", "other-certificate", "other-issuer-key", "expired"]
)
def test_tls_worker_signed_in_to_an_account_receives_its_secrets_without_a_mark(
    tmp_path: Path, proof: str
) -> None:
    async def scenario() -> None:
        issuer = FakeIssuer()
        runner = await issuer.start()
        if proof == "service":
            issuer.machine_class, issuer.subject = "service", "u_dinkster_service"
        elif proof == "other-certificate":
            issuer.certificate = "0" * 64
        elif proof == "other-issuer-key":
            issuer.signer = Ed25519PrivateKey.generate()
        elif proof == "expired":
            issuer.issued_at_offset = -400
        trust = MachineTrustStore()
        graph = Graph(nodes={"n": GraphNode("secretpack.length", {"key": "image-host"})})
        try:
            proc, host, port = await start_service(
                secret_manifest(tmp_path),
                tmp_path,
                *TLS_ARGS,
                "--account-root",
                str(tmp_path / "install"),
                env=signed_in_install(tmp_path, issuer.base),
            )
            try:
                assert await eventually(lambda: issuer.issued > 0, timeout=30.0)
                registry = core_registry()
                worker = remote_worker(
                    host,
                    port,
                    registry,
                    tls_ca_file=TLS_CERT,
                    machine_issuer=IdentityMachineIssuer(issuer.base),
                )
                await worker.start()
                engine = make_engine(registry, worker)

                async def run(account: str, owner: str = "account") -> object:
                    execution = ExecutionRuntime(
                        worker,
                        resolve_secret=account_resolver(trust, account, issuer.base, owner),
                        secret_account_id=account,
                    )
                    result = await engine.run(
                        graph, ["n"], execution=execution, cache_enabled=False
                    )
                    return result.outputs["n"]["length"].resolve()

                refused = partial(
                    pytest.raises, ExecutionError, match="box1 is not trusted to use this secret"
                )
                try:
                    if proof == "account":
                        assert await run("u_alice") == len("synthetic-credential")
                        with refused():
                            await run("u_bob")
                        # A deployment value never follows one account's own machine.
                        with refused():
                            await run("u_alice", "deployment")
                        # Revoked at the issuer: the very next invocation refuses.
                        issuer.active = False
                        with refused():
                            await run("u_alice")
                    elif proof == "service":
                        assert await run("u_bob") == len("synthetic-credential")
                        assert await run("u_bob", "deployment") == len("synthetic-credential")
                    else:
                        with refused():
                            await run("u_alice")
                finally:
                    await worker.close()
            finally:
                await stop_service(proc)
        finally:
            await runner.cleanup()

    run_scenario(scenario())


def test_a_machine_proof_replayed_on_another_connection_proves_nothing(tmp_path: Path) -> None:
    """A peer holding the service's TLS key replays a valid proof it relayed
    on an earlier connection; the fresh nonce makes it worthless."""

    async def scenario() -> None:
        issuer = FakeIssuer()
        runner = await issuer.start()
        trust = MachineTrustStore()
        graph = Graph(nodes={"n": GraphNode("secretpack.length", {"key": "image-host"})})
        recorded: list[dict[str, Any]] = []
        connections = 0
        upstream_tls = ssl.create_default_context(cafile=str(TLS_CERT))
        downstream_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        downstream_tls.load_cert_chain(TLS_CERT, TLS_KEY)

        async def relay(
            engine_reader: asyncio.StreamReader, engine_writer: asyncio.StreamWriter
        ) -> None:
            nonlocal connections
            connections += 1
            replaying = connections > 1
            service_reader, service_writer = await asyncio.open_connection(
                host, port, ssl=upstream_tls
            )

            async def to_service() -> None:
                service_writer.write(await engine_reader.readexactly(len(TOKEN)))
                while (frame := await read_frame(engine_reader)) is not None:
                    await write_frame(service_writer, *frame)

            async def to_engine() -> None:
                while (frame := await read_frame(service_reader)) is not None:
                    header, blobs = frame
                    if header.get("type") == "machineProofResult" and "assertion" in header:
                        if replaying:
                            header = {**header, **recorded[-1]}
                        else:
                            recorded.append(
                                {"assertion": header["assertion"], "signature": header["signature"]}
                            )
                    await write_frame(engine_writer, header, blobs)

            try:
                await asyncio.wait(
                    (asyncio.create_task(to_service()), asyncio.create_task(to_engine())),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                service_writer.close()
                engine_writer.close()

        try:
            proc, host, port = await start_service(
                secret_manifest(tmp_path),
                tmp_path,
                *TLS_ARGS,
                "--account-root",
                str(tmp_path / "install"),
                env=signed_in_install(tmp_path, issuer.base),
            )
            proxy = await asyncio.start_server(relay, "127.0.0.1", 0, ssl=downstream_tls)
            proxy_port = proxy.sockets[0].getsockname()[1]
            try:
                assert await eventually(lambda: issuer.issued > 0, timeout=30.0)
                registry = core_registry()
                for replayed in (False, True):
                    worker = remote_worker(
                        "127.0.0.1",
                        proxy_port,
                        registry,
                        tls_ca_file=TLS_CERT,
                        machine_issuer=IdentityMachineIssuer(issuer.base),
                        engine_instance_id="synthetic-engine",
                    )
                    await worker.start()
                    try:
                        engine = make_engine(registry, worker)
                        execution = ExecutionRuntime(
                            worker,
                            resolve_secret=account_resolver(trust, "u_alice", issuer.base),
                            secret_account_id="u_alice",
                        )
                        if replayed:
                            assert recorded
                            with pytest.raises(
                                ExecutionError, match="box1 is not trusted to use this secret"
                            ):
                                await engine.run(
                                    graph, ["n"], execution=execution, cache_enabled=False
                                )
                        else:
                            result = await engine.run(
                                graph, ["n"], execution=execution, cache_enabled=False
                            )
                            assert result.outputs["n"]["length"].resolve() == len(
                                "synthetic-credential"
                            )
                    finally:
                        await worker.close()
            finally:
                proxy.close()
                await proxy.wait_closed()
                await stop_service(proc)
        finally:
            await runner.cleanup()

    run_scenario(scenario())


def test_tls_wrong_ca_is_refused_and_daemon_serves_the_next_client(tmp_path: Path) -> None:
    """A client pinning an unrelated certificate is refused with a message
    naming the verification failure, and the failed handshake leaves the
    daemon free for a correctly configured client."""
    from dinkster_workers import TransportError

    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path, *TLS_ARGS)
        try:
            registry = core_registry()
            wrong = remote_worker(host, port, registry, tls_ca_file=TLS_OTHER_CERT)
            with pytest.raises(TransportError, match="certificate verification"):
                await wrong.start()
            await wrong.close()

            good = remote_worker(host, port, registry, tls_ca_file=TLS_CERT)
            await good.start()
            await good.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_plaintext_client_against_tls_daemon_fails_fast(tmp_path: Path) -> None:
    """A client without tls_ca_file dialing a TLS daemon gets a prompt
    TransportError that names the TLS possibility, never a hang: the
    daemon's handshake rejects the plaintext bytes and closes."""
    from dinkster_workers import TransportError

    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path, *TLS_ARGS)
        try:
            worker = remote_worker(host, port, core_registry(), connect_timeout=10.0)
            with pytest.raises(TransportError, match="TLS daemon reached without tls_ca_file"):
                await worker.start()
            await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_tls_client_against_plaintext_daemon_fails_fast(tmp_path: Path) -> None:
    """A client with tls_ca_file dialing a plaintext daemon fails the
    handshake promptly with a message naming the mismatch: the daemon reads
    the TLS ClientHello as a wrong token and hangs up."""
    from dinkster_workers import TransportError

    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        try:
            worker = remote_worker(
                host, port, core_registry(), tls_ca_file=TLS_CERT, connect_timeout=10.0
            )
            with pytest.raises(TransportError, match="TLS was requested"):
                await worker.start()
            await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_wrong_token_over_tls_is_refused_silently(tmp_path: Path) -> None:
    """TLS wraps the stream; token auth is unchanged inside it. A bad token
    still gets the silent hangup, never a distinguishable refusal."""
    from dinkster_workers import TransportError

    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path, *TLS_ARGS)
        try:
            worker = RemoteWorker(
                host,
                port,
                "x" * len(TOKEN),
                core_registry(),
                name="box1",
                tls_ca_file=TLS_CERT,
                connect_timeout=10.0,
            )
            with pytest.raises(TransportError, match="wrong token"):
                await worker.start()
            await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_service_main_requires_cert_and_key_together(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    token_file = tmp_path / "remote-token.txt"
    token_file.write_text(TOKEN, encoding="utf-8")
    from dinkster_workers import service as service_module

    base = [
        "dinkster_workers.service",
        "--listen",
        "127.0.0.1:0",
        "--manifest",
        str(DEV_MANIFEST),
        "--token-file",
        str(token_file),
    ]
    for lonely in (["--tls-cert", str(TLS_CERT)], ["--tls-key", str(TLS_KEY)]):
        monkeypatch.setattr(sys, "argv", [*base, *lonely])
        with pytest.raises(SystemExit):
            service_module.main()
