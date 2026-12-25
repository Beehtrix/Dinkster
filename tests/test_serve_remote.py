"""Remote workers on the composed serving surface: add_remote folds a
dinkster_workers.service daemon's announced node types into a ServingComposer
exactly like a pack - attribution through node_packs, provenance through
PackInfo.source, execution routed over the wire with events intact - and
every misconfiguration (schema mismatch, allowlist miss, reserved root without
trust, dead daemon) is refused ATOMICALLY: registries untouched, the
connection closed, the daemon free for the next client."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
from collections.abc import Mapping
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import AssetRef, AssetVault, LibraryStore, digest_bytes
from dinkster_engine import EngineEvent, ExecutionError, ExecutionSelection
from dinkster_graph import (
    PORTS_NODE_ID,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    RegionOutput,
    graph_from_wire,
    graph_to_wire,
)
from dinkster_protocol import AttentionRouteToken
from dinkster_schema import (
    TypeExpr,
    schema_signature,
)
from dinkster_server import STATE_KEY, ServerLibrary, create_app
from dinkster_values import CORE_STRING, list_children, value_resource_provenance_refs
from dinkster_workers import RemoteWorker, TransportError
from test_choices import write_choice_manifest
from test_compose_dispatch import _write_vision_provider_packs
from test_isolated import DEV_MANIFEST, core_registry, write_iso_manifest
from test_remote import TLS_ARGS, TLS_CERT, TOKEN, start_service, stop_service

from dinkster.compose import (
    CompositionError,
    PackSpec,
    ServingComposer,
)
from dinkster.model_licenses import LicenseSource, ModelLicenseRules
from dinkster.remotes import RemoteSpec
from tests.async_scenarios import run_scenario

TESTS_DIR = Path(__file__).parent


def remote_spec(host: str, port: int, tmp_path: Path, **overrides: object) -> RemoteSpec:
    """A spec pointing at a daemon start_service launched (its token file
    lives at tmp_path/remote-token.txt)."""
    fields: dict[str, object] = {
        "name": "box1",
        "host": host,
        "port": port,
        "token_file": tmp_path / "remote-token.txt",
    }
    fields.update(overrides)
    return RemoteSpec(**fields)  # type: ignore[arg-type]


async def daemon_accepts_a_client(host: str, port: int) -> None:
    """Prove the daemon's single conversation slot is free: a fresh client
    must complete the handshake (a leaked composer connection would hold
    the slot and time this out)."""
    probe = RemoteWorker(host, port, TOKEN, core_registry(), name="probe", connect_timeout=10.0)
    await probe.start()
    await probe.close()


def composition_snapshot(composer: ServingComposer) -> tuple[object, ...]:
    composition = composer.composition
    return (
        dict(composition.schemas),
        dict(composition.packs),
        dict(composition.node_packs),
        dict(composition.choices),
        len(composition._isolated),
        dict(composer._remotes),
        dict(composer._owners),
        dict(composer._seen_names),
        dict(composer._choice_owners),
        dict(composer._compat_skip_owners),
    )


async def wait_for_job(client: TestClient, client_id: str, job_id: str) -> dict[str, object]:
    async with asyncio.timeout(10):
        while True:
            response = await client.get(f"/api/jobs/{client_id}/{job_id}")
            body = await response.json()
            if body["state"] in ("completed", "failed", "cancelled"):
                return body
            await asyncio.sleep(0.01)


def write_composed_iso_manifest(root: Path, name: str) -> Path:
    root.mkdir()
    manifest = write_iso_manifest(root, name=name)
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(
        text.replace(
            f'name = "{name}"',
            f'name = "{name}"\nnamespaces = ["iso"]',
        ),
        encoding="utf-8",
    )
    return manifest


def test_add_remote_composes_surface_and_executes_remotely(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path)
        try:
            composer = ServingComposer()
            try:
                delta = await composer.add_remote(remote_spec(host, port, tmp_path))
                composition = composer.composition
                assert delta.pack == "box1"
                assert "iso.chatty" in composition.schemas
                assert composition.node_packs["iso.chatty"] == "box1"
                assert composition.packs["box1"].source == f"remote:{host}:{port}"
                assert composition.packs["box1"].version == ""

                events: list[EngineEvent] = []
                engine = composition.make_engine(on_event=events.append)
                graph = Graph(nodes={"c": GraphNode("iso.chatty", {"value": "hello"})})
                result = await engine.run(
                    graph,
                    ["c"],
                    run_id="hinted",
                    execution=composer.place_execution(
                        engine.pin_execution(),
                        {"c": "box1"},
                    ),
                )
                assert result.outputs["c"]["value"].resolve() == "HELLO"
                progress = [
                    event
                    for event in events
                    if event.kind == "node_event" and event.detail.get("name") == "progress"
                ]
                assert progress, "remote report_progress must reach the engine's listener"
                assert all(event.detail["worker"] == "box1" for event in progress)

                unhinted = await engine.run(graph, ["c"], run_id="unhinted")
                assert unhinted.cached == ("c",)
                keys = {
                    event.run_id: event.detail["cache_key"]
                    for event in events
                    if event.kind in ("node_finished", "node_cached") and event.node_id == "c"
                }
                assert keys["hinted"] == keys["unhinted"]
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_add_remote_composes_eager_choices_from_service(tmp_path: Path) -> None:
    async def scenario() -> None:
        manifest = write_choice_manifest(tmp_path / "pack")
        proc, host, port = await start_service(manifest, tmp_path)
        try:
            composer = ServingComposer()
            try:
                delta = await composer.add_remote(remote_spec(host, port, tmp_path))
                assert delta.choices == {
                    "cp.empty": (),
                    "cp.samplers": ("euler", "ddim", "heun"),
                }
                assert not {"cp.empty", "cp.samplers"} & composer.composition.lazy_choices.keys()
                assert composer._choice_owners["cp.empty"] == "box1"
                assert composer._choice_owners["cp.samplers"] == "box1"
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


@pytest.mark.parametrize("allowlist", [False, True])
def test_remote_records_get_host_helpers_across_daemon_replacement(
    tmp_path: Path, allowlist: bool
) -> None:
    def manifest(
        version: str, field: str, *, collision: bool = False, migration_from: str | None = None
    ) -> Path:
        root = tmp_path / version
        root.mkdir()
        (root / "remote_records.py").write_text(
            "from dinkster_schema import Input, Node, NodeSchema, Output, RecordField, TypeExpr\n"
            "from dinkster_schema import MappingSource, ReplacementCase, ReplacementRule\n"
            "INT = TypeExpr.concrete('INT')\n"
            "INNER = TypeExpr.record_of('remoteowned.settings', "
            f"RecordField('stable', {field!r}, INT))\n"
            "COMPLETE = TypeExpr.record_of('remoteowned.settings', *INNER.fields, "
            "RecordField('extra', 'guidance', INT, optional=True))\n"
            + (
                "COMPLETE = TypeExpr.record_of('remoteowned.settings', *COMPLETE.fields, "
                "RecordField('added', 'iterations', INT))\n"
                if version in ("required", "migrated")
                else ""
            )
            + "OUTER = TypeExpr.record_of('remoteowned.outer', "
            "RecordField('inner', 'settings', INNER))\n"
            "BORROWED = TypeExpr.record_of('borrowed.settings', RecordField('s', 'seed', INT))\n"
            "class Consume(Node):\n"
            "    @classmethod\n"
            "    def define_schema(cls):\n"
            "        return NodeSchema('remotenodes.consume', body=(Input('value', OUTER), "
            "Input('guidance_only', TypeExpr.record_of('remoteowned.settings', "
            "COMPLETE.fields[1]), required=False), "
            "Input('other', BORROWED, required=False), Output('answer', INT)))\n"
            "    @classmethod\n"
            "    def execute(cls, value):\n"
            f"        return cls.outputs(answer=value['settings'][{field!r}]*3)\n"
            "class Declare(Node):\n"
            "    @classmethod\n"
            "    def define_schema(cls):\n"
            "        return NodeSchema('remotenodes.declare', body=(Output('record', COMPLETE),), "
            "replacements=("
            + (
                "ReplacementRule(from_type='remoteowned.settings.make', "
                f"from_signature={migration_from!r}, note='Set iterations on saved Make nodes.', "
                "cases=(ReplacementCase.build('remoteowned.settings.make', inputs={"
                "'field_737461626c65': MappingSource.copy('field_737461626c65'), "
                "'field_6578747261': MappingSource.copy('field_6578747261'), "
                "'field_6164646564': MappingSource.constant(23)}, "
                "outputs={'record': 'record'}),)),"
                if migration_from is not None
                else ""
            )
            + "))\n"
            "    @classmethod\n"
            "    def execute(cls):\n"
            f"        return cls.outputs(record={{{field!r}: 7, 'guidance': 11}} | "
            f"({{'iterations': 23}} if {version in ('required', 'migrated')!r} else {{}}))\n"
            + (
                "class Collision(Consume):\n"
                "    @classmethod\n"
                "    def define_schema(cls):\n"
                "        return NodeSchema('remoteowned.settings.make', "
                "body=(Output('value', INT),))\n"
                "NODES = (Consume, Declare, Collision)\n"
                if collision
                else "NODES = (Consume, Declare)\n"
            ),
            encoding="ascii",
        )
        path = root / "dinkster-pack.toml"
        path.write_text(
            '[pack]\nname="remote-records"\npublisher="dinkster"\n'
            'namespaces=["remotenodes", "remoteowned"]\n'
            'type-namespaces=["remoteowned"]\n'
            '[pack.entry]\nnodes="remote_records:NODES"\n',
            encoding="ascii",
        )
        return path

    async def scenario() -> None:
        first = manifest("first", "seed")
        proc, host, port = await start_service(first, tmp_path, pythonpath=(first.parent,))
        duplicate = None
        composer = ServingComposer()
        try:
            spec = remote_spec(
                host, port, tmp_path, nodes=("remotenodes.consume",) if allowlist else None
            )
            delta = await composer.add_remote(spec)
            helpers = {
                f"remoteowned.{record}.{operation}"
                for record in ("settings", "outer")
                for operation in ("make", "read", "change")
            }
            assert helpers <= delta.schemas.keys()
            assert not any(name.startswith("borrowed.") for name in delta.schemas)
            assert all(delta.node_packs[name] == "box1" for name in helpers)
            old_signature = schema_signature(delta.schemas["remoteowned.settings.make"])
            graph = Graph(
                {
                    "make": GraphNode(
                        "remoteowned.settings.make",
                        {"field_737461626c65": 29, "field_6578747261": 11},
                        schema_signature=old_signature,
                    ),
                    "change": GraphNode(
                        "remoteowned.settings.change",
                        {"record": Link("make", "record"), "field": '["stable"]', "value": 41},
                    ),
                    "outer": GraphNode(
                        "remoteowned.outer.make", {"field_696e6e6572": Link("change", "record")}
                    ),
                    "read": GraphNode(
                        "remoteowned.outer.read",
                        {"record": Link("outer", "record"), "field": '["inner", "stable"]'},
                    ),
                    "consume": GraphNode("remotenodes.consume", {"value": Link("outer", "record")}),
                }
            )
            graph = graph_from_wire(json.loads(json.dumps(graph_to_wire(graph))))
            engine = composer.composition.make_engine(lambda event: None)
            result = await engine.run(graph, ["consume", "read"])
            assert result.outputs["consume"]["answer"].resolve() == 123
            assert result.outputs["read"]["value"].resolve() == 41
            duplicate, other_host, other_port = await start_service(
                first, tmp_path, pythonpath=(first.parent,)
            )
            shared = await composer.add_remote(
                remote_spec(
                    other_host,
                    other_port,
                    tmp_path,
                    name="box2",
                    nodes=("remotenodes.consume",) if allowlist else None,
                )
            )
            assert not shared.schemas
            engine = composer.composition.make_engine(lambda event: None)
            shared_result = await engine.run(
                graph,
                ["consume", "read"],
                execution=composer.place_execution(engine.pin_execution(), {"consume": "box2"}),
            )
            assert shared_result.outputs["consume"]["answer"].resolve() == 123
            assert shared_result.outputs["read"]["value"].resolve() == 41
            await stop_service(proc)
            async with asyncio.timeout(10):
                while composer.remote_connected("box1"):
                    await asyncio.sleep(0.01)
            bad = manifest("collision", "seed", collision=True)
            proc, _, _ = await start_service(bad, tmp_path, pythonpath=(bad.parent,), port=port)
            before = composition_snapshot(composer)
            with pytest.raises(CompositionError, match="generated record node.*collides"):
                await composer.reattach_remote(spec)
            assert composition_snapshot(composer) == before
            await stop_service(proc)
            required = manifest("required", "seed")
            proc, _, _ = await start_service(
                required, tmp_path, pythonpath=(required.parent,), port=port
            )
            with pytest.raises(CompositionError, match="adds required fields.*iterations"):
                await composer.reattach_remote(spec)
            assert composition_snapshot(composer) == before
            await stop_service(proc)
            second = manifest("second", "noise")
            proc, _, _ = await start_service(
                second, tmp_path, pythonpath=(second.parent,), port=port
            )
            replacement = await composer.reattach_remote(spec)
            assert helpers <= replacement.result.delta.schemas.keys()
            engine = composer.composition.make_engine(lambda event: None)
            renamed = await engine.run(graph, ["consume", "read", "change"])
            assert renamed.outputs["consume"]["answer"].resolve() == 123
            assert renamed.outputs["read"]["value"].resolve() == 41
            assert renamed.outputs["change"]["record"].resolve() == {"noise": 41, "guidance": 11}
            await composer.close()
            await stop_service(proc)
            migrated = manifest("migrated", "noise", migration_from=old_signature)
            proc, _, _ = await start_service(
                migrated, tmp_path, pythonpath=(migrated.parent,), port=port
            )
            composer = ServingComposer()
            await composer.add_remote(spec)
            engine = composer.composition.make_engine(lambda event: None)
            upgraded = await engine.run(graph, ["make"])
            assert upgraded.outputs["make"]["record"].resolve() == {
                "noise": 29,
                "guidance": 11,
                "iterations": 23,
            }
        finally:
            await composer.close()
            await stop_service(proc)
            if duplicate is not None:
                await stop_service(duplicate)

    run_scenario(scenario())


def test_add_remote_over_tls_composes_and_executes(tmp_path: Path) -> None:
    """tls_ca_file in the spec reaches the connection: a TLS daemon is
    composed and executes exactly like a plaintext one."""

    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path, *TLS_ARGS)
        try:
            composer = ServingComposer()
            try:
                await composer.add_remote(remote_spec(host, port, tmp_path, tls_ca_file=TLS_CERT))
                composition = composer.composition
                assert "iso.chatty" in composition.schemas
                engine = composition.make_engine(on_event=lambda event: None)
                graph = Graph(nodes={"c": GraphNode("iso.chatty", {"value": "tls"})})
                result = await engine.run(graph, ["c"])
                assert result.outputs["c"]["value"].resolve() == "TLS"
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_add_remote_refuses_unreadable_tls_ca_file_before_dialing(tmp_path: Path) -> None:
    """A misconfigured tls_ca_file fails with the file named, before any
    connection attempt: the endpoint here is unreachable, so a dial would
    produce a different error."""

    async def scenario() -> None:
        composer = ServingComposer()
        try:
            token_file = tmp_path / "remote-token.txt"
            token_file.write_text(TOKEN, encoding="utf-8")
            spec = remote_spec("127.0.0.1", 1, tmp_path, tls_ca_file=tmp_path / "absent-ca.pem")
            with pytest.raises(CompositionError, match="cannot read TLS CA file"):
                await composer.add_remote(spec)
        finally:
            await composer.close()

    run_scenario(scenario())


def test_submission_hint_splits_workers_and_separates_worker_cache_identity(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        local_manifest = write_composed_iso_manifest(tmp_path / "local", "local-iso")
        remote_root = tmp_path / "remote"
        remote_manifest = write_composed_iso_manifest(remote_root, "remote-iso")
        proc, host, port = await start_service(remote_manifest, remote_root)
        try:
            composer = ServingComposer(worker_env={"PYTHONPATH": str(TESTS_DIR)})
            client: TestClient | None = None
            try:
                await composer.add_pack(local_manifest)
                spec = remote_spec(host, port, remote_root)
                await composer.add_remote(spec)
                composition = composer.composition
                app = create_app(
                    composition.make_engine,
                    composition.schemas,
                    workers=lambda: composer.workers((spec,)),
                    place_execution=composer.place_execution,
                )
                client = TestClient(TestServer(app))
                await client.start_server()

                workers = await (await client.get("/api/workers")).json()
                by_name = {entry["name"]: entry for entry in workers["workers"]}
                assert by_name["local"]["status"] == "connected"
                assert by_name["box1"] == {
                    "name": "box1",
                    "status": "connected",
                    "routedNodeTypes": sorted(composer._remotes["box1"].node_types),
                    "deviceQualifiers": ["@box1"],
                }

                split = Graph(
                    nodes={
                        "light": GraphNode("iso.chatty", {"value": "light"}),
                        "heavy": GraphNode("iso.chatty", {"value": "heavy"}),
                    }
                )
                response = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "split",
                        "jobId": "one",
                        "graph": graph_to_wire(split),
                        "targets": ["light", "heavy"],
                        "placement": {"heavy": "box1"},
                    },
                )
                assert response.status == 202
                submitted = await response.json()
                assert (await wait_for_job(client, "split", "one"))["state"] == "completed"
                job = app[STATE_KEY].queue.get("split", "one")
                assert job is not None and job.result is not None
                assert job.result.outputs["light"]["value"].resolve() == "LIGHT"
                assert job.result.outputs["heavy"]["value"].resolve() == "HEAVY"
                assert job.node_receipts["light"]["worker"] == "local"
                assert job.node_receipts["heavy"]["worker"] == "box1"
                replay = await (
                    await client.get(f"/api/jobs/by-ref/{submitted['jobRef']}/events?after=0")
                ).json()
                finished = {
                    event["nodeId"]: event["detail"]["worker"]
                    for event in replay["events"]
                    if event["type"] == "node_finished"
                }
                assert finished == {"light": "local", "heavy": "box1"}
                remote_reports = [
                    event
                    for event in replay["events"]
                    if event["type"] == "node_event" and event["nodeId"] == "heavy"
                ]
                assert remote_reports
                assert {event["worker"] for event in remote_reports} == {"box1"}
                assert {event["executionArm"] for event in remote_reports} == {"native"}
                assert any(event["event"] == "progress" for event in remote_reports)
                preview = next(event for event in remote_reports if event["event"] == "preview")
                assert preview["blobOmitted"] is True

                cache_graph = Graph(
                    nodes={"cached": GraphNode("iso.chatty", {"value": "same-work"})}
                )
                for client_id, placement in (
                    ("cache-local", None),
                    ("cache-remote", {"cached": "box1"}),
                ):
                    body: dict[str, object] = {
                        "clientId": client_id,
                        "jobId": "one",
                        "graph": graph_to_wire(cache_graph),
                        "targets": ["cached"],
                    }
                    if placement is not None:
                        body["placement"] = placement
                    assert (await client.post("/api/jobs", json=body)).status == 202
                    assert (await wait_for_job(client, client_id, "one"))["state"] == "completed"
                local_job = app[STATE_KEY].queue.get("cache-local", "one")
                remote_job = app[STATE_KEY].queue.get("cache-remote", "one")
                assert local_job is not None and remote_job is not None
                assert local_job.node_receipts["cached"]["disposition"] == "executed"
                assert remote_job.node_receipts["cached"] == {
                    "nodeId": "cached",
                    "disposition": "executed",
                    "executionArm": "native",
                    "worker": "box1",
                    "pack": "remote-iso",
                }
                assert app[STATE_KEY].run_cache_key(local_job.run_id, "cached") != (
                    app[STATE_KEY].run_cache_key(remote_job.run_id, "cached")
                )

                region = RegionNode(
                    kind="repeat",
                    body=Graph(
                        nodes={
                            "first": GraphNode(
                                "iso.chatty", {"value": Link(PORTS_NODE_ID, "item")}
                            ),
                            "second": GraphNode("iso.chatty", {"value": Link("first", "value")}),
                        }
                    ),
                    ports={"item": TypeExpr.concrete(CORE_STRING)},
                    inputs={"item": ["alpha", "beta"]},
                    element_ports=("item",),
                    outputs={"values": RegionOutput(Link("second", "value"))},
                )
                nested = {
                    "clientId": "nested",
                    "jobId": "two",
                    "graph": graph_to_wire(Graph(nodes={"loop": region})),
                    "targets": ["loop"],
                    "placement": {"loop": "local", "loop/second": "box1"},
                }
                assert (await client.post("/api/jobs", json=nested)).status == 202
                assert (await wait_for_job(client, "nested", "two"))["state"] == "completed"
                mixed = app[STATE_KEY].queue.get("nested", "two")
                assert mixed is not None
                for iteration in range(2):
                    assert mixed.node_receipts[f"loop[{iteration}]/first"]["worker"] == "local"
                    assert mixed.node_receipts[f"loop[{iteration}]/second"]["worker"] == "box1"

                await composer._remotes["box1"].worker.close()
                refused = await client.post("/api/jobs", json={**nested, "jobId": "offline"})
                assert (
                    refused.status == 400 and "not connected" in (await refused.json())["message"]
                )
                local_only = {**nested, "jobId": "here", "placement": {"loop": "local"}}
                assert (await client.post("/api/jobs", json=local_only)).status == 202
                assert (await wait_for_job(client, "nested", "here"))["state"] == "completed"
            finally:
                if client is not None:
                    await client.close()
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_remote_vision_provider_preflights_with_consent_and_reports_actual_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))

    async def scenario() -> None:
        model_bytes = b"provider-model"
        model_digest = digest_bytes(model_bytes)
        source_requests = 0

        async def serve_model(_request: web.Request) -> web.Response:
            nonlocal source_requests
            source_requests += 1
            if _request.path == "/model.bin":
                raise web.HTTPNotFound()
            return web.Response(body=model_bytes)

        source_app = web.Application()
        source_app.router.add_get("/model.bin", serve_model)
        source_app.router.add_get("/alternate.bin", serve_model)
        source = TestServer(source_app)
        await source.start_server()
        owner_manifest, provider_manifest = _write_vision_provider_packs(tmp_path / "packs")
        preview_bytes = b"provider-preview"
        (provider_manifest.parent / "assets" / "preview.bin").write_bytes(preview_bytes)
        provider_manifest.write_text(
            provider_manifest.read_text(encoding="utf-8")
            .replace(
                'file = "assets/model.bin"',
                f'urls = ["{source.make_url("/model.bin")}"]',
            )
            .replace('artifacts = ["model"]', 'artifacts = ["model", "preview"]')
            + f'''\n[[pack.assets]]
id = "preview"
name = "Provider preview"
kind = "media/image"
digest = "{digest_bytes(preview_bytes)}"
file = "assets/preview.bin"
''',
            encoding="utf-8",
        )
        daemon_root = tmp_path / "daemon"
        daemon_root.mkdir()
        daemon_vault = daemon_root / "vault"
        with AssetVault(daemon_vault).writer(digest_bytes(preview_bytes)) as writer:
            writer.write(preview_bytes)
            writer.commit()
        proc, host, port = await start_service(
            provider_manifest,
            daemon_root,
            "--asset-vault",
            str(daemon_vault),
            pythonpath=(provider_manifest.parent,),
        )
        try:
            composer = ServingComposer(worker_env={"PYTHONPATH": str(owner_manifest.parent)})
            client: TestClient | None = None
            try:
                await composer.add_pack(owner_manifest)
                spec = remote_spec(host, port, daemon_root)
                await composer.add_remote(spec)
                remote = composer._remotes["box1"].worker
                assert remote.vision_providers is not None
                assert remote.vision_providers[0].artifacts == ("model", "preview")
                assert remote.generation_providers == ()

                composition = composer.composition
                vault = AssetVault(tmp_path / "host-vault")
                with vault.writer(model_digest) as writer:
                    writer.write(model_bytes)
                    writer.commit()
                rules = ModelLicenseRules()
                local_path = vault.resolve(model_digest)
                assert local_path is not None
                rules.bind(
                    local_path,
                    LicenseSource("huggingface", "publisher/local", "a" * 40, "model.bin", "mit"),
                )
                assert rules.inspect(
                    AssetRef(model_digest, "model.bin", len(model_bytes), resolver=vault), "local"
                )["permitted"]
                rules.update(
                    {"commercial": "allow", "non-commercial": "refuse", "unknown": "refuse"}, 0
                )
                app = create_app(
                    composition.make_engine,
                    composition.schemas,
                    choices=composition.choices,
                    workers=lambda: composer.workers((spec,)),
                    place_execution=composer.place_execution,
                    library=ServerLibrary(
                        vault,
                        LibraryStore(tmp_path / "library.sqlite"),
                        resolver=vault,
                        pack_assets=composition.asset_catalog,
                        model_license_review=rules.review_selection,
                    ),
                )
                client = TestClient(TestServer(app))
                await client.start_server()
                graph = Graph(nodes={"n": GraphNode("vision.process", {"value": "remote"})})
                body = {
                    "clientId": "provider",
                    "jobId": "first",
                    "graph": graph_to_wire(graph),
                    "targets": ["n"],
                    "placement": {"n": "box1"},
                }

                license_refused = await client.post(
                    "/api/jobs", json={**body, "acquireAssets": [model_digest]}
                )
                license_body = await license_refused.json()
                assert license_refused.status == 409, license_body
                assert license_body["error"] == "model-license-required"
                assert [model["name"] for model in license_body["models"]] == ["Test model"]
                assert license_body["models"][0]["category"] == "unknown"
                assert source_requests == 0
                assert not AssetVault(daemon_vault).has(model_digest)
                body["assetSources"] = {model_digest: [str(source.make_url("/alternate.bin"))]}
                changed_source = await client.post(
                    "/api/jobs", json={**body, "acquireAssets": [model_digest]}
                )
                changed_source_body = await changed_source.json()
                assert changed_source.status == 409, changed_source_body
                assert changed_source_body["error"] == "model-license-required"
                assert (
                    changed_source_body["models"][0]["token"] != license_body["models"][0]["token"]
                )
                assert source_requests == 0
                assert not AssetVault(daemon_vault).has(model_digest)
                rules.update(
                    {"commercial": "allow", "non-commercial": "refuse", "unknown": "allow"}, 1
                )

                refused = await client.post("/api/jobs", json=body)
                refused_body = await refused.json()
                assert refused.status == 409, refused_body
                assert refused_body == {
                    "error": "assets-missing",
                    "message": "Required assets are unavailable.",
                    "assets": [
                        {
                            "digest": model_digest,
                            "name": "Test model",
                            "status": "missing",
                            "sources": [
                                str(source.make_url("/model.bin")),
                                str(source.make_url("/alternate.bin")),
                            ],
                            "fetchable": True,
                        }
                    ],
                }
                assert source_requests == 0
                assert not AssetVault(daemon_vault).has(model_digest)
                assert app[STATE_KEY].queue.jobs() == []

                body["acquireAssets"] = [model_digest]
                accepted = await client.post("/api/jobs", json=body)
                assert accepted.status == 202
                status = await wait_for_job(client, "provider", "first")
                assert status["state"] == "completed"
                job = app[STATE_KEY].queue.get("provider", "first")
                assert job is not None and job.result is not None
                assert job.result.outputs["n"]["value"].resolve() == "provider-model:remote"
                assert job.node_receipts["n"] == {
                    "nodeId": "n",
                    "disposition": "executed",
                    "executionArm": "native",
                    "worker": "box1",
                    "provider": "depth-provider",
                    "pack": "depth-provider",
                }
                assert source_requests == 2
                assert AssetVault(daemon_vault).has(model_digest)

                rules.update(
                    {"commercial": "allow", "non-commercial": "refuse", "unknown": "refuse"}, 2
                )
                held_refused = await client.post(
                    "/api/jobs", json={**body, "jobId": "held-refused"}
                )
                assert held_refused.status == 409, await held_refused.text()
                assert (await held_refused.json())["error"] == "model-license-required"
                assert source_requests == 2
                rules.update(
                    {"commercial": "allow", "non-commercial": "refuse", "unknown": "allow"}, 3
                )

                app[STATE_KEY].queue.pause()
                changed = await client.post("/api/jobs", json={**body, "jobId": "policy-changed"})
                assert changed.status == 202, await changed.text()
                rules.update(
                    {"commercial": "allow", "non-commercial": "refuse", "unknown": "refuse"}, 4
                )
                app[STATE_KEY].queue.resume()
                changed_job = await wait_for_job(client, "provider", "policy-changed")
                assert changed_job["state"] == "failed"
                changed_error = changed_job["error"]
                assert isinstance(changed_error, dict)
                assert "Model license refused" in changed_error["message"]
                assert source_requests == 2
                rules.update(
                    {"commercial": "allow", "non-commercial": "refuse", "unknown": "allow"}, 5
                )

                app[STATE_KEY].queue.pause()
                body["jobId"] = "asset-disappeared"
                body["graph"] = graph_to_wire(
                    Graph(nodes={"n": GraphNode("vision.process", {"value": "remote-again"})})
                )
                queued = await client.post("/api/jobs", json=body)
                assert queued.status == 202
                for path in daemon_vault.rglob("*"):
                    if path.is_file():
                        path.unlink()
                app[STATE_KEY].queue.resume()
                disappeared = await wait_for_job(client, "provider", "asset-disappeared")
                assert disappeared["state"] == "failed"
                error = disappeared["error"]
                assert isinstance(error, dict)
                assert error["nodeId"] == "n"
                message = error["message"]
                assert isinstance(message, str)
                assert "provider assets disappeared after job admission" in message
                assert model_digest in message
                assert "resubmit the job" in message
                assert source_requests == 2
            finally:
                if client is not None:
                    await client.close()
                await composer.close()
        finally:
            await stop_service(proc)
            await source.close()

    run_scenario(scenario())


def test_remote_hint_overrides_policy_requiring_an_unavailable_native_arm(tmp_path: Path) -> None:
    class RequiresNativeArm:
        calls = 0

        async def select(
            self,
            node_type: str,
            inputs: object,
            arms: tuple[str, object],
            *,
            run_id: str | None = None,
            extension_behavior_hash: str | None = None,
            attention_routes: object,
        ) -> ExecutionSelection:
            del node_type, inputs, run_id, extension_behavior_hash, attention_routes
            self.calls += 1
            return ExecutionSelection(
                target=f"{arms[0]}@native",
                cache_tag="policy-native",
            )

    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path)
        try:
            policy = RequiresNativeArm()
            composer = ServingComposer(native_policy=policy)  # type: ignore[arg-type]
            try:
                await composer.add_remote(remote_spec(host, port, tmp_path))
                engine = composer.composition.make_engine(lambda event: None)
                graph = Graph(nodes={"c": GraphNode("iso.chatty", {"value": "hinted"})})
                result = await engine.run(
                    graph,
                    ["c"],
                    execution=composer.place_execution(
                        engine.pin_execution(),
                        {"c": "box1"},
                    ),
                )
                assert result.outputs["c"]["value"].resolve() == "HINTED"
                # The policy is consulted (managed types derive their
                # execution identity from its selection), but its choice of
                # an arm this remote does not offer is overridden by the hint.
                assert policy.calls == 1
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_region_hint_is_recursive_and_residency_conflict_is_loud(tmp_path: Path) -> None:
    async def scenario() -> None:
        local_manifest = write_composed_iso_manifest(tmp_path / "local", "local-iso")
        remote_root = tmp_path / "remote"
        remote_manifest = write_composed_iso_manifest(remote_root, "remote-iso")
        proc, host, port = await start_service(remote_manifest, remote_root)
        try:
            composer = ServingComposer(worker_env={"PYTHONPATH": str(TESTS_DIR)})
            try:
                await composer.add_pack(local_manifest)
                await composer.add_remote(remote_spec(host, port, remote_root))
                events: list[EngineEvent] = []
                engine = composer.composition.make_engine(events.append)
                string = TypeExpr.concrete(CORE_STRING)
                region = RegionNode(
                    kind="repeat",
                    body=Graph(
                        nodes={
                            "chat": GraphNode(
                                "iso.chatty",
                                {"value": Link(PORTS_NODE_ID, "item")},
                            )
                        }
                    ),
                    ports={"item": string},
                    inputs={"item": ["first", "second"]},
                    element_ports=("item",),
                    outputs={"values": RegionOutput(Link("chat", "value"))},
                )
                graph = Graph(nodes={"region": region})
                execution = composer.place_execution(engine.pin_execution(), {"region": "box1"})
                result = await engine.run(graph, ["region"], execution=execution)
                children = list_children(result.outputs["region"]["values"])
                assert children is not None
                assert [value.resolve() for value in children] == [
                    "FIRST",
                    "SECOND",
                ]
                body_workers = {
                    event.node_id: event.detail["worker"]
                    for event in events
                    if event.kind == "node_finished"
                    and isinstance(event.node_id, str)
                    and event.node_id.startswith("region[")
                }
                assert body_workers == {
                    "region[0]/chat": "box1",
                    "region[1]/chat": "box1",
                }

                conflict = Graph(
                    nodes={
                        "produce": GraphNode("iso.gpu_blob_out", {}),
                        "consume": GraphNode(
                            "iso.gpu_blob_identity",
                            {"blob": Link("produce", "blob")},
                        ),
                    }
                )
                conflict_execution = composer.place_execution(
                    engine.pin_execution(), {"consume": "box1"}
                )
                with pytest.raises(
                    ExecutionError,
                    match="resident state cannot cross workers",
                ):
                    await engine.run(conflict, ["consume"], execution=conflict_execution)
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_remote_surface_survives_pack_reload(tmp_path: Path) -> None:
    """reload_pack rebuilds the registries from the live records AND the
    composed remotes: the remote's schemas, pack-table entry, ownership
    rows, and dispatch must all survive a pack reload intact."""

    async def scenario() -> None:
        proc, host, port = await start_service(write_iso_manifest(tmp_path), tmp_path)
        try:
            composer = ServingComposer()
            try:
                await composer.add_pack(PackSpec(DEV_MANIFEST, trust_reserved=True))
                await composer.add_remote(remote_spec(host, port, tmp_path))
                await composer.reload_pack("dinkster-nodes-dev")
                composition = composer.composition
                assert "iso.chatty" in composition.schemas
                assert composition.node_packs["iso.chatty"] == "box1"
                assert composition.packs["box1"].source == f"remote:{host}:{port}"
                assert composer._owners["iso.chatty"] == "box1"
                assert composer._seen_names.get("box1") == "box1"
                assert "iso.chatty" in composition.execution_arms

                engine = composition.make_engine(on_event=lambda event: None)
                graph = Graph(nodes={"c": GraphNode("iso.chatty", {"value": "post-reload"})})
                result = await engine.run(graph, ["c"])
                assert result.outputs["c"]["value"].resolve() == "POST-RELOAD"
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_remote_resident_producer_and_consumer_on_the_same_remote(tmp_path: Path) -> None:
    """The daemon's worker host stamps resident provenance with ITS local
    pack name ('respack'), which means nothing in this composition's arm
    namespace - the engine requalifies the session's outputs to the remote
    arm, so a same-remote consumer passes producer-arm affinity and the
    provenance carries the engine-side arm name."""

    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "respack"\npublisher = "dinkster"\n'
            'type-namespaces = ["res"]\n\n[pack.entry]\n'
            'nodes = "respack_nodes:NODES"\ntypes = "respack_nodes:register_types"\n'
        )
        proc, host, port = await start_service(manifest, tmp_path)
        try:
            composer = ServingComposer()
            try:
                await composer.add_remote(remote_spec(host, port, tmp_path))
                engine = composer.composition.make_engine(lambda event: None)
                graph = Graph(
                    nodes={
                        "produce": GraphNode("res.load", {"token": "secret"}),
                        "consume": GraphNode(
                            "res.use",
                            {
                                "heavy": Link("produce", "heavy"),
                                "oid": Link("produce", "oid"),
                            },
                        ),
                    }
                )
                result = await engine.run(
                    graph,
                    ["produce", "consume"],
                    execution=composer.place_execution(
                        engine.pin_execution(),
                        {"produce": "box1", "consume": "box1"},
                    ),
                )
                assert result.outputs["consume"]["same"].resolve() is True
                assert result.outputs["consume"]["token"].resolve() == "secret"
                producers = {
                    producer
                    for _rid, _owner, producer, present in value_resource_provenance_refs(
                        result.outputs["produce"]["heavy"]
                    )
                    if present
                }
                assert producers == {"box1"}
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def _dev_pack_variant(tmp_path: Path, name: str, old: str, new: str) -> Path:
    """Copy the dev pack and rewrite one schema fact in the copy; a service
    launched from it (with the copy's src on PYTHONPATH) announces the
    mutated schema while the local composition serves the original."""
    root = tmp_path / name
    shutil.copytree(DEV_MANIFEST.parent, root)
    gallery = root / "src" / "dinkster_nodes_dev" / "gallery.py"
    text = gallery.read_text(encoding="utf-8")
    assert text.count(old) == 1
    gallery.write_text(text.replace(old, new), encoding="utf-8")
    return root


def test_computationally_divergent_matching_type_is_refused(tmp_path: Path) -> None:
    root = _dev_pack_variant(
        tmp_path,
        "interface-variant",
        '                    "count",',
        '                    "count_total",',
    )

    async def scenario() -> None:
        proc, host, port = await start_service(
            root / "dinkster-pack.toml", tmp_path, pythonpath=(root / "src",)
        )
        try:
            composer = ServingComposer()
            try:
                await composer.add_pack(PackSpec(DEV_MANIFEST, trust_reserved=True))
                before = composition_snapshot(composer)
                with pytest.raises(CompositionError, match="does not match the schema signature"):
                    await composer.add_remote(
                        remote_spec(host, port, tmp_path, trust_reserved=True)
                    )
                assert composition_snapshot(composer) == before
                await daemon_accepts_a_client(host, port)
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_nodes_allowlist_filters_announced_types(tmp_path: Path) -> None:
    async def scenario() -> None:
        proc, host, port = await start_service(DEV_MANIFEST, tmp_path)
        try:
            composer = ServingComposer()
            try:
                await composer.add_remote(
                    remote_spec(
                        host,
                        port,
                        tmp_path,
                        nodes=("dev.image.invert",),
                        trust_reserved=True,
                    )
                )
                composition = composer.composition
                assert "dev.image.invert" in composition.schemas
                assert "dev.image.gradient" not in composition.schemas
                assert composition.node_packs["dev.image.invert"] == "box1"
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def test_dead_daemon_fails_atomically(tmp_path: Path) -> None:
    async def scenario() -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            dead_port = probe.getsockname()[1]
        token_file = tmp_path / "remote-token.txt"
        token_file.write_text(TOKEN, encoding="utf-8")
        composer = ServingComposer()
        try:
            before = composition_snapshot(composer)
            with pytest.raises(TransportError, match="could not connect"):
                await composer.add_remote(remote_spec("127.0.0.1", dead_port, tmp_path))
            assert composition_snapshot(composer) == before
            assert composer.composition._isolated == []
        finally:
            await composer.close()

    run_scenario(scenario())


ARMED_NODES_MODULE = '''\
"""Pack announcing a native body arm for its echo node."""

from collections.abc import Mapping

from dinkster_schema import Input, Node, NodeSchema, Output, TypeExpr
from dinkster_values import CORE_STRING, TypeRegistry

STRING = TypeExpr.concrete(CORE_STRING)


def register_types(registry: TypeRegistry) -> None:
    pass


class ArmedEcho(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="armed.echo",
            body=(Input("value", STRING),
            Output("value", STRING),),
        )

    @classmethod
    async def execute(cls, *, value: str, **kwargs: object) -> Mapping[str, object]:
        return cls.outputs(value="pack:" + value)


class NativeEcho(ArmedEcho):
    @classmethod
    async def execute(cls, *, value: str, **kwargs: object) -> Mapping[str, object]:
        return cls.outputs(value="native:" + value)


NODES = [ArmedEcho]
ARM_NODES = {"native": [NativeEcho]}
'''


def write_armed_manifest(root: Path) -> Path:
    """Write a pack whose manifest declares a native body arm."""
    root.mkdir()
    (root / "armedpack_nodes.py").write_text(ARMED_NODES_MODULE, encoding="utf-8")
    manifest = root / "dinkster-pack.toml"
    manifest.write_text(
        '[pack]\nname = "armedpack"\npublisher = "dinkster"\n'
        'namespaces = ["armed"]\n\n'
        '[pack.arms]\nnative = ["armed.echo"]\n\n'
        '[pack.entry]\nnodes = "armedpack_nodes:NODES"\n'
        'types = "armedpack_nodes:register_types"\n'
        'arm_nodes = "armedpack_nodes:ARM_NODES"\n'
    )
    return manifest


def test_remote_body_arm_is_policy_selectable_only_under_placement(tmp_path: Path) -> None:
    """A remote's announced body arms compose as placement-scoped dispatch
    arms: the native policy can pick one when the node is placed on that
    remote, while unhinted planning never sees them."""

    class PrefersNativeArm:
        def __init__(self) -> None:
            self.candidates: list[tuple[str, ...]] = []

        async def select(
            self,
            node_type: str,
            inputs: object,
            arms: tuple[str, object],
            *,
            run_id: str | None = None,
            extension_behavior_hash: str | None = None,
            attention_routes: Mapping[str, AttentionRouteToken | None],
        ) -> ExecutionSelection:
            del node_type, inputs, run_id, extension_behavior_hash
            names = tuple(arms[1])  # type: ignore[call-overload]
            self.candidates.append(names)
            native = next((name for name in names if name.endswith("@native")), None)
            if native is not None:
                return ExecutionSelection(
                    target=native,
                    cache_tag="policy-native",
                    attention_route_token=attention_routes[native],
                )
            return ExecutionSelection(
                target=arms[0],
                cache_tag="policy-default",
                attention_route_token=attention_routes[arms[0]],
            )

    async def scenario() -> None:
        root = tmp_path / "armed"
        manifest = write_armed_manifest(root)
        proc, host, port = await start_service(manifest, tmp_path, pythonpath=(root,))
        try:
            policy = PrefersNativeArm()
            composer = ServingComposer(native_policy=policy)  # type: ignore[arg-type]
            try:
                await composer.add_remote(remote_spec(host, port, tmp_path))
                events: list[EngineEvent] = []
                engine = composer.composition.make_engine(on_event=events.append)
                graph = Graph(nodes={"c": GraphNode("armed.echo", {"value": "hello"})})

                hinted = await engine.run(
                    graph,
                    ["c"],
                    run_id="hinted",
                    execution=composer.place_execution(engine.pin_execution(), {"c": "box1"}),
                )
                assert hinted.outputs["c"]["value"].resolve() == "native:hello"
                assert policy.candidates[-1] == ("box1", "box1@native")
                finished = [
                    event
                    for event in events
                    if event.kind == "node_finished" and event.node_id == "c"
                ]
                assert finished[-1].detail["worker"] == "box1"
                assert finished[-1].detail["executionArm"] == "native"

                unhinted = await engine.run(graph, ["c"], run_id="unhinted")
                assert unhinted.cached == ()
                assert unhinted.outputs["c"]["value"].resolve() == "pack:hello"
                assert policy.candidates[-1] == ("box1",)
            finally:
                await composer.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())
