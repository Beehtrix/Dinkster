"""Remote worker reconnect: a composed remote whose session died is
redialed and swapped back in atomically (reattach_remote) - adopting a
redeployed daemon's changed surface, refusing a change that would strand
dependents, and telling a daemon restart (cache-clearing) from a
transport-only reconnect - while the serve-side supervisor drives redials
from liveness polling with bounded backoff."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Mapping, Sequence
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest
from aiohttp import ClientResponse
from aiohttp.test_utils import TestClient, TestServer
from dinkster_caches import BudgetedDiskCAS
from dinkster_engine.control import EngineRunContext
from dinkster_graph import Graph, GraphNode, Link, graph_to_wire
from dinkster_memory import GovernorReservationService, MemoryGovernor
from dinkster_protocol import Invocation
from dinkster_server import STATE_KEY, create_app
from dinkster_workers import TransportError
from dinkster_workers.run_control import dispatch_run_control
from dinkster_workers.session import WorkerDied
from test_isolated import DEV_MANIFEST, write_iso_manifest
from test_remote import big_image_graph, start_service, stop_service
from test_serve_remote import (
    composition_snapshot,
    daemon_accepts_a_client,
    remote_spec,
    wait_for_job,
    write_composed_iso_manifest,
)

from dinkster.compose import CompositionError, ServingComposer, UnknownPackError
from dinkster.remote_reconnect import (
    ReconnectPolicy,
    RemoteReconnectSupervisor,
)
from dinkster.remotes import RemoteSpec
from tests.async_scenarios import run_scenario

TESTS_DIR = Path(__file__).parent


def write_variant_manifest(root: Path, dropped: str) -> Path:
    """A daemon manifest announcing the isopack surface minus one node
    type, through a generated module beside the manifest (add ``root`` to
    the daemon's pythonpath)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "isopack_nodes_variant.py").write_text(
        "from isopack_nodes import NODES as _ALL, register_types as register_types\n"
        f"NODES = [node for node in _ALL if node.define_schema().node_type != {dropped!r}]\n",
        encoding="utf-8",
    )
    manifest = root / "dinkster-pack.toml"
    manifest.write_text(
        '[pack]\nname = "isopack"\npublisher = "dinkster"\n'
        'type-namespaces = ["iso"]\n\n[pack.entry]\n'
        'nodes = "isopack_nodes_variant:NODES"\ntypes = "isopack_nodes_variant:register_types"\n'
    )
    return manifest


async def wait_for_connected(composer: ServingComposer, name: str, value: bool) -> None:
    async with asyncio.timeout(10):
        while composer.remote_connected(name) is not value:
            await asyncio.sleep(0.02)


def worker_status(composer: ServingComposer, spec: RemoteSpec) -> str:
    (entry,) = [info for info in composer.workers((spec,)) if info.name != "local"]
    return entry.status


def test_reattach_after_daemon_restart_swaps_in_a_new_session(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path)
        composer = ServingComposer()
        restarted = None
        try:
            spec = remote_spec(host, port, tmp_path)
            with pytest.raises(UnknownPackError, match="no composed remote"):
                await composer.reattach_remote(spec)
            await composer.add_remote(spec)
            first_token = composer._remotes["box1"].instance_token
            assert first_token is not None
            proc.kill()
            await proc.wait()
            await wait_for_connected(composer, "box1", False)
            assert worker_status(composer, spec) == "disconnected"
            # A failed redial (daemon still down) changes nothing.
            before = composition_snapshot(composer)
            with pytest.raises(TransportError, match="could not connect"):
                await composer.reattach_remote(spec)
            assert composition_snapshot(composer) == before
            assert worker_status(composer, spec) == "disconnected"

            restarted, _, _ = await start_service(write_iso_manifest(tmp_path), tmp_path, port=port)
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is False
            assert outcome.result.pack == "box1"
            assert "iso.chatty" in outcome.result.removed_types
            assert "iso.chatty" in outcome.result.delta.schemas
            assert composer.remote_connected("box1") is True
            assert worker_status(composer, spec) == "connected"
            assert composer._remotes["box1"].instance_token not in (None, first_token)
            assert composer._routing.has_route("iso.chatty")
            # Exactly one live remote connection survives the swap.
            assert len(composer.composition._isolated) == 1
        finally:
            await composer.close()
            if restarted is not None:
                await stop_service(restarted)
            await stop_service(proc)

    run_scenario(scenario())


def test_fresh_conversation_on_same_daemon_recomputes_only_lost_handles(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        composer = ServingComposer()
        try:
            spec = remote_spec(host, port, tmp_path, trust_reserved=True)
            await composer.add_remote(spec)
            engine = composer.composition.make_engine(lambda event: None)
            graph = big_image_graph()
            first = await engine.run(graph, ["s"])
            assert first.outputs["s"]["mean"].resolve() == pytest.approx(0.5)
            warm = await engine.run(graph, ["s"])
            assert not warm.executed

            await composer._remotes["box1"].worker.close()
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance
            again = await engine.run(graph, ["s"])
            assert set(again.executed) == {"g", "i"}
            assert again.cached == ("s",)
            assert again.outputs["s"]["mean"].resolve() == pytest.approx(0.5)

            image = await engine.run(graph, ["i"])
            assert not image.executed
            await composer._remotes["box1"].worker.close()
            await composer.reattach_remote(spec)
            copied = await engine.run(graph, ["i"])
            assert copied.executed == ("g",)
            assert copied.cached == ("i",)
            assert (
                copied.outputs["i"]["image"].fingerprint == image.outputs["i"]["image"].fingerprint
            )
        finally:
            await composer.close()
            await stop_service(proc)

    run_scenario(scenario())


def test_inflight_invocation_resumes_after_same_daemon_network_cut(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path)
        composer = ServingComposer()
        try:
            spec = remote_spec(host, port, tmp_path)
            await composer.add_remote(spec)
            engine = composer.composition.make_engine(lambda event: None)
            graph = Graph(
                nodes={
                    "slow": GraphNode(
                        "iso.sleepy",
                        {"value": "survived", "seconds": 1.0},
                    )
                }
            )
            run = asyncio.create_task(engine.run(graph, ["slow"], run_id="resume-job"))
            async with asyncio.timeout(10):
                session = composer._remotes["box1"].worker._session
                while not session._accepted_invocations:
                    await asyncio.sleep(0)
                (accepted,) = session._accepted_invocations.values()
                await accepted.wait()
            writer = composer._remotes["box1"].worker._session._writer
            assert writer is not None
            writer.transport.abort()
            await wait_for_connected(composer, "box1", False)
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is True
            result = await asyncio.wait_for(run, 10.0)
            assert result.outputs["slow"]["value"].resolve() == "survived"
        finally:
            await composer.close()
            await stop_service(proc)

    run_scenario(scenario())


@pytest.mark.parametrize("lost_reservation", ["1", "3"])
def test_image_conversion_grant_survives_reconnect(tmp_path: Path, lost_reservation: str) -> None:
    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "media-contract"\npublisher = "dinkster"\n'
            '[pack.entry]\nnodes = "test_media_contract:SEMANTIC_NODES"\n'
            'types = "test_media_contract:register_semantic_types"\n'
            'reservations = "test_run_control_boundary:reserve"\n',
            encoding="ascii",
        )
        proc, host, port = await start_service(manifest, tmp_path)
        governor = MemoryGovernor({"ram@box1": 4096})
        composer = ServingComposer(reservations=GovernorReservationService(governor))
        lost = asyncio.Event()
        try:
            spec = remote_spec(host, port, tmp_path)
            await composer.add_remote(spec)
            worker = composer._remotes["box1"].worker
            session = worker._session
            send = session.send

            async def lose_grant(
                header: Mapping[str, object],
                blobs: Sequence[bytes],
                segments: Sequence[SharedMemory] = (),
            ) -> None:
                if (
                    header.get("type") == "memoryGrant"
                    and header.get("reservationId") == lost_reservation
                    and not lost.is_set()
                ):
                    assert session._writer is not None
                    session._writer.transport.abort()
                    lost.set()
                    return
                await send(header, blobs, segments)

            session.send = lose_grant  # type: ignore[method-assign]
            run = asyncio.create_task(
                worker.invoke(
                    Invocation(
                        "compact",
                        "source",
                        "test.semantic-source",
                        {},
                        worker.schemas["test.semantic-source"],
                        job_ref="compact-reconnect",
                        image_storage_float16=True,
                    )
                )
            )
            await asyncio.wait_for(lost.wait(), 10)
            await wait_for_connected(composer, "box1", False)
            # The base byte and all granted conversion buffers remain admitted.
            assert governor.reserved("ram@box1") == (73 if lost_reservation == "1" else 109)
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is True
            result = await asyncio.wait_for(run, 10)
            assert result.error is None, result.error
            assert result.outputs is not None
            np.testing.assert_array_equal(
                np.asarray(result.outputs["ordinary"].resolve())[:, :, 1, :], 0.50146484375
            )
            assert result.outputs["ordinary"].meta.get("storage_dtype") == "fp16"
            assert governor.reserved("ram@box1") == 0
        finally:
            await composer.close()
            await stop_service(proc)

    run_scenario(scenario())


def test_run_control_wait_and_reply_survive_same_daemon_reconnect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "control"\nnamespaces = ["control"]\n'
            '[pack.entry]\nnodes = "test_run_control_boundary:PACK_NODES"\n'
            'reservations = "test_run_control_boundary:reserve"\n',
            encoding="ascii",
        )
        proc, host, port = await start_service(
            manifest,
            tmp_path,
            pythonpath=(Path(__file__).parent,),
        )
        composer = ServingComposer()
        entered = asyncio.Event()
        publisher_entered = asyncio.Event()
        release_publisher = asyncio.Event()
        operations: list[str] = []
        import dinkster_workers.session as session_module

        await_run_value = EngineRunContext.await_run_value

        async def observe_await(context: EngineRunContext, node_id: str) -> Mapping[str, Any]:
            entered.set()
            return await await_run_value(context, node_id)

        async def pause_publisher_dispatch(*args: Any, **kwargs: Any) -> None:
            header = args[2]
            operation = header["operation"]
            assert type(operation) is str
            operations.append(operation)
            if operation == "publishRunValue":
                publisher_entered.set()
                await release_publisher.wait()
            await dispatch_run_control(*args, **kwargs)

        monkeypatch.setattr(EngineRunContext, "await_run_value", observe_await)
        monkeypatch.setattr(session_module, "dispatch_run_control", pause_publisher_dispatch)
        try:
            spec = remote_spec(host, port, tmp_path, name="control")
            await composer.add_remote(spec)
            engine = composer.composition.make_engine(lambda event: None)
            run = asyncio.create_task(
                engine.run(
                    Graph(
                        {
                            "waiter": GraphNode("control.wait"),
                            "publisher": GraphNode("control.publish", {"value": 23}),
                        }
                    ),
                    ["waiter", "publisher"],
                    run_id="control-reconnect",
                )
            )
            await asyncio.wait_for(entered.wait(), 10)
            await asyncio.wait_for(publisher_entered.wait(), 10)
            session = composer._remotes["control"].worker._session
            assert session._writer is not None
            session._writer.transport.abort()
            await wait_for_connected(composer, "control", False)
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is True
            send = session.send
            reply_lost = asyncio.Event()

            async def lose_first_control_reply(
                header: dict[str, object],
                blobs: Sequence[bytes],
                segments: Sequence[SharedMemory] = (),
            ) -> None:
                if header.get("type") == "runControlResult" and not reply_lost.is_set():
                    assert session._writer is not None
                    session._writer.transport.abort()
                    reply_lost.set()
                    raise WorkerDied()
                await send(header, blobs, segments)

            session.send = lose_first_control_reply  # type: ignore[method-assign]
            release_publisher.set()
            await asyncio.wait_for(reply_lost.wait(), 10)
            await wait_for_connected(composer, "control", False)
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is True
            result = await asyncio.wait_for(run, 10)
            assert result.outputs["waiter"]["value"].resolve() == 23
            assert operations.count("awaitRunValue") == 1
            assert operations.count("publishRunValue") == 3
        finally:
            release_publisher.set()
            await composer.close()
            await stop_service(proc)

    run_scenario(scenario())


def test_failed_resume_publication_preserves_invocation_for_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path)
        composer = ServingComposer()
        try:
            spec = remote_spec(host, port, tmp_path)
            await composer.add_remote(spec)
            engine = composer.composition.make_engine(lambda event: None)
            graph = Graph(
                nodes={
                    "slow": GraphNode(
                        "iso.sleepy",
                        {"value": "retried", "seconds": 1.0},
                    )
                }
            )
            run = asyncio.create_task(engine.run(graph, ["slow"], run_id="retry-job"))
            session = composer._remotes["box1"].worker._session
            async with asyncio.timeout(10):
                while not session._accepted_invocations:
                    await asyncio.sleep(0)
                (accepted,) = session._accepted_invocations.values()
                await accepted.wait()
            assert session._writer is not None
            session._writer.transport.abort()
            await wait_for_connected(composer, "box1", False)

            validate = composer._validated_remote_surface

            def fail_validation(*args: object, **kwargs: object) -> object:
                del args, kwargs
                raise CompositionError("injected publication failure")

            monkeypatch.setattr(composer, "_validated_remote_surface", fail_validation)
            with pytest.raises(CompositionError, match="injected"):
                await composer.reattach_remote(spec)
            assert not run.done()
            assert session._invocation_keys

            monkeypatch.setattr(composer, "_validated_remote_surface", validate)
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is True
            result = await asyncio.wait_for(run, 10.0)
            assert result.outputs["slow"]["value"].resolve() == "retried"
        finally:
            await composer.close()
            await stop_service(proc)

    run_scenario(scenario())


def test_completed_result_replays_after_reconnect(tmp_path: Path) -> None:
    finish = tmp_path / "finish"
    retained = tmp_path / "retained"
    (tmp_path / "resume_probe.py").write_text(
        "import asyncio\n"
        "from pathlib import Path\n"
        "from dinkster_workers.resume import ResumableConversation\n"
        "from isopack_nodes import NODES, Sleepy, register_types\n"
        "\n"
        "async def execute(cls, *, value, seconds):\n"
        "    async with asyncio.timeout(10):\n"
        f"        while not Path({str(finish)!r}).exists():\n"
        "            await asyncio.sleep(0.005)\n"
        "    return cls.outputs(value=value)\n"
        "\n"
        "Sleepy.execute = classmethod(execute)\n"
        "send = ResumableConversation.send\n"
        "\n"
        "async def observed_send(self, header, blobs=()):\n"
        "    await send(self, header, blobs)\n"
        "    if header.get('type') == 'result':\n"
        f"        Path({str(retained)!r}).touch()\n"
        "\n"
        "ResumableConversation.send = observed_send\n"
    )
    manifest = write_iso_manifest(tmp_path)
    manifest.write_text(manifest.read_text().replace("isopack_nodes:", "resume_probe:"))

    async def scenario() -> None:
        proc, host, port = await start_service(manifest, tmp_path, pythonpath=(tmp_path,))
        composer = ServingComposer()
        try:
            spec = remote_spec(host, port, tmp_path)
            await composer.add_remote(spec)
            engine = composer.composition.make_engine(lambda event: None)
            graph = Graph(
                nodes={
                    "slow": GraphNode(
                        "iso.sleepy",
                        {"value": "replayed", "seconds": 0.2},
                    )
                }
            )
            run = asyncio.create_task(engine.run(graph, ["slow"], run_id="replay-job"))
            session = composer._remotes["box1"].worker._session
            async with asyncio.timeout(10):
                while not session._accepted_invocations:
                    await asyncio.sleep(0)
                (accepted,) = session._accepted_invocations.values()
                await accepted.wait()
            assert session._writer is not None
            session._writer.transport.abort()
            await wait_for_connected(composer, "box1", False)
            finish.touch()
            async with asyncio.timeout(10):
                while not retained.exists():
                    await asyncio.sleep(0.005)
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is True
            result = await asyncio.wait_for(run, 10.0)
            assert result.outputs["slow"]["value"].resolve() == "replayed"
        finally:
            await composer.close()
            await stop_service(proc)

    run_scenario(scenario())


def test_result_replays_when_acknowledgement_transport_is_lost(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path)
        composer = ServingComposer()
        try:
            spec = remote_spec(host, port, tmp_path)
            await composer.add_remote(spec)
            session = composer._remotes["box1"].worker._session
            send = session.send
            cut = asyncio.Event()

            async def cut_first_ack(
                header: dict[str, object],
                blobs: Sequence[bytes],
                segments: Sequence[SharedMemory] = (),
            ) -> None:
                if header.get("type") == "resultAck" and not cut.is_set():
                    assert session._writer is not None
                    session._writer.transport.abort()
                    cut.set()
                    raise WorkerDied()
                await send(header, blobs, segments)

            session.send = cut_first_ack  # type: ignore[method-assign]
            engine = composer.composition.make_engine(lambda event: None)
            graph = Graph(
                nodes={
                    "slow": GraphNode(
                        "iso.sleepy",
                        {"value": "acknowledged", "seconds": 0.1},
                    )
                }
            )
            run = asyncio.create_task(engine.run(graph, ["slow"], run_id="ack-job"))
            await asyncio.wait_for(cut.wait(), 10.0)
            await wait_for_connected(composer, "box1", False)
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is True
            result = await asyncio.wait_for(run, 10.0)
            assert result.outputs["slow"]["value"].resolve() == "acknowledged"
            assert not session._invocation_keys
        finally:
            await composer.close()
            await stop_service(proc)

    run_scenario(scenario())


def test_persistent_result_transfer_restarts_after_network_cut(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(
            write_iso_manifest(tmp_path),
            tmp_path,
            "--value-store",
            str(tmp_path / "daemon-store"),
        )
        composer = ServingComposer(remote_value_store=BudgetedDiskCAS(tmp_path / "engine-store"))
        try:
            spec = remote_spec(host, port, tmp_path)
            await composer.add_remote(spec)
            session = composer._remotes["box1"].worker._session
            transfer = session._blob_transfer
            assert transfer is not None
            answer_query = transfer.answer_query
            cut = asyncio.Event()

            async def cut_before_answer(header: dict[str, Any]) -> None:
                if not cut.is_set():
                    assert session._writer is not None
                    session._writer.transport.abort()
                    cut.set()
                await answer_query(header)

            transfer.answer_query = cut_before_answer  # type: ignore[method-assign]
            engine = composer.composition.make_engine(lambda event: None)
            graph = Graph(
                nodes={
                    "out": GraphNode("iso.blob_out", {"size": 512 * 1024}),
                    "len": GraphNode("iso.blob_len", {"blob": Link("out", "blob")}),
                }
            )
            run = asyncio.create_task(engine.run(graph, ["len"], run_id="blob-job"))
            await asyncio.wait_for(cut.wait(), 10.0)
            await wait_for_connected(composer, "box1", False)
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is True
            result = await asyncio.wait_for(run, 20.0)
            assert result.outputs["len"]["length"].resolve() == 512 * 1024
        finally:
            await composer.close()
            await stop_service(proc)

    run_scenario(scenario())


def test_cancellation_during_disconnect_is_applied_before_rebind(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path)
        composer = ServingComposer()
        try:
            spec = remote_spec(host, port, tmp_path)
            await composer.add_remote(spec)
            engine = composer.composition.make_engine(lambda event: None)
            graph = Graph(
                nodes={
                    "slow": GraphNode(
                        "iso.sleepy",
                        {"value": "cancelled", "seconds": 30.0},
                    )
                }
            )
            run = asyncio.create_task(engine.run(graph, ["slow"], run_id="cancel-job"))
            session = composer._remotes["box1"].worker._session
            async with asyncio.timeout(10):
                while not session._accepted_invocations:
                    await asyncio.sleep(0)
                (accepted,) = session._accepted_invocations.values()
                await accepted.wait()
            assert session._writer is not None
            session._writer.transport.abort()
            await wait_for_connected(composer, "box1", False)
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
            outcome = await composer.reattach_remote(spec)
            assert outcome.same_instance is True
            assert not session._invocation_keys
            quick = Graph(nodes={"quick": GraphNode("iso.sleepy", {"value": "ok", "seconds": 0.0})})
            result = await engine.run(quick, ["quick"])
            assert result.outputs["quick"]["value"].resolve() == "ok"
        finally:
            await composer.close()
            await stop_service(proc)

    run_scenario(scenario())


def test_reattach_adopts_a_changed_daemon_surface(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path)
        composer = ServingComposer()
        restarted = None
        try:
            spec = remote_spec(host, port, tmp_path)
            await composer.add_remote(spec)
            assert "iso.chatty" in composer.composition.schemas
            proc.kill()
            await proc.wait()
            await wait_for_connected(composer, "box1", False)

            variant_root = tmp_path / "variant"
            manifest = write_variant_manifest(variant_root, "iso.chatty")
            restarted, _, _ = await start_service(
                manifest, tmp_path, pythonpath=(variant_root,), port=port
            )
            outcome = await composer.reattach_remote(spec)
            assert "iso.chatty" in outcome.result.removed_types
            assert "iso.chatty" not in outcome.result.delta.schemas
            assert "iso.chatty" not in composer.composition.schemas
            assert "iso.chatty" not in composer._remotes["box1"].node_types
            assert not composer._routing.has_route("iso.chatty")
            assert "iso.sleepy" in composer.composition.schemas
            assert composer._routing.has_route("iso.sleepy")
        finally:
            await composer.close()
            if restarted is not None:
                await stop_service(restarted)
            await stop_service(proc)

    run_scenario(scenario())


def test_reattach_refuses_a_surface_change_that_strands_dependents(tmp_path: Path) -> None:
    async def scenario() -> None:
        owner_root = tmp_path / "owner"
        owner_root.mkdir()
        arm_root = tmp_path / "arm"
        arm_root.mkdir()
        proc1, host1, port1 = await start_service(write_iso_manifest(owner_root), owner_root)
        proc2, host2, port2 = await start_service(write_iso_manifest(arm_root), arm_root)
        composer = ServingComposer()
        restarted = None
        try:
            spec1 = remote_spec(host1, port1, owner_root)
            spec2 = remote_spec(host2, port2, arm_root, name="box2")
            await composer.add_remote(spec1)
            await composer.add_remote(spec2)
            assert composer._owners["iso.chatty"] == "box1"
            assert "iso.chatty" in composer._remotes["box2"].node_types

            proc1.kill()
            await proc1.wait()
            await wait_for_connected(composer, "box1", False)
            variant_root = tmp_path / "variant"
            manifest = write_variant_manifest(variant_root, "iso.chatty")
            restarted, _, _ = await start_service(
                manifest, owner_root, pythonpath=(variant_root,), port=port1
            )
            before = composition_snapshot(composer)
            with pytest.raises(CompositionError, match="cannot reattach.*box2.*iso.chatty"):
                await composer.reattach_remote(spec1)
            assert composition_snapshot(composer) == before
            assert composer.remote_connected("box1") is False
            assert composer.remote_connected("box2") is True
            # The refused dial released the daemon's conversation slot.
            await daemon_accepts_a_client(host1, port1)
        finally:
            await composer.close()
            if restarted is not None:
                await stop_service(restarted)
            await stop_service(proc2)
            await stop_service(proc1)

    run_scenario(scenario())


def test_supervisor_redials_and_hinted_jobs_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        local_manifest = write_composed_iso_manifest(tmp_path / "local", "local-iso")
        remote_root = tmp_path / "remote"
        remote_manifest = write_composed_iso_manifest(remote_root, "remote-iso")
        proc, host, port = await start_service(remote_manifest, remote_root)
        composer = ServingComposer(worker_env={"PYTHONPATH": str(TESTS_DIR)})
        client: TestClient | None = None
        supervisor_task: asyncio.Task[None] | None = None
        restarted = None
        try:
            await composer.add_pack(local_manifest)
            spec = remote_spec(host, port, remote_root)
            await composer.add_remote(spec)
            composition = composer.composition
            app = create_app(
                composition.make_engine,
                composition.schemas,
                packs=composition.packs,
                node_packs=composition.node_packs,
                execution_arms=composition.execution_arms,
                choices=composition.choices,
                compat_skips=composition.compat_skips,
                workers=lambda: composer.workers((spec,)),
                place_execution=composer.place_execution,
            )
            client = TestClient(TestServer(app))
            await client.start_server()
            state = app[STATE_KEY]
            (key,) = state.seed_composition(["box1"])
            state.mark_pack_announced(key, 1)
            prepare_replace = AsyncMock(wraps=state.prepare_replace)
            monkeypatch.setattr(state, "prepare_replace", prepare_replace)
            supervisor = RemoteReconnectSupervisor(
                state,
                composer,
                (spec,),
                (key,),
                policy=ReconnectPolicy(
                    initial_delay=0.05, max_delay=0.2, jitter=0.0, poll_interval=0.02
                ),
            )
            supervisor_task = asyncio.create_task(supervisor.run())

            async def hinted_job(client_id: str) -> ClientResponse:
                graph = Graph(nodes={"n": GraphNode("iso.chatty", {"value": client_id})})
                return await client.post(
                    "/api/jobs",
                    json={
                        "clientId": client_id,
                        "jobId": "one",
                        "graph": graph_to_wire(graph),
                        "targets": ["n"],
                        "placement": {"n": "box1"},
                    },
                )

            assert (await hinted_job("warm")).status == 202
            assert (await wait_for_job(client, "warm", "one"))["state"] == "completed"

            proc.kill()
            await proc.wait()
            await wait_for_connected(composer, "box1", False)
            # While down: submission hints naming box1 are refused and the
            # composition report row flips to failed.
            assert (await hinted_job("down")).status == 400
            async with asyncio.timeout(10):
                while state.composition_packs[key].get("state") != "failed":
                    await asyncio.sleep(0.02)

            restarted, _, _ = await start_service(remote_manifest, remote_root, port=port)
            async with asyncio.timeout(30):
                while state.composition_packs[key].get("state") != "announced":
                    await asyncio.sleep(0.02)
            prepare_replace.assert_awaited_once()
            assert composer.remote_connected("box1") is True
            assert (await hinted_job("back")).status == 202
            assert (await wait_for_job(client, "back", "one"))["state"] == "completed"
            job = state.queue.get("back", "one")
            assert job is not None
            assert job.node_receipts["n"]["worker"] == "box1"
        finally:
            if supervisor_task is not None:
                supervisor_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await supervisor_task
            if client is not None:
                await client.close()
            await composer.close()
            if restarted is not None:
                await stop_service(restarted)
            await stop_service(proc)

    run_scenario(scenario())
