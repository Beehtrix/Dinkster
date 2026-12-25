from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from dinkster_assets import MountDef, MountTable

from dinkster.model_licenses import LicenseSource, ModelLicenseError, ModelLicenseRules


def test_saved_warning_rules_migrate_once_preserving_explicit_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import sqlite3

    allowed = {"commercial": "allow", "non-commercial": "allow", "unknown": "allow"}
    old_defaults = {"commercial": "allow", "non-commercial": "warn", "unknown": "warn"}
    custom = {"commercial": "warn", "non-commercial": "refuse", "unknown": "allow"}
    explicit = {"commercial": "refuse", "non-commercial": "allow", "unknown": "refuse"}
    source = LicenseSource("huggingface", "publisher/model", "a" * 40, "weights", "cc-by-nc-4.0")
    for name, saved, expected, version, revision in (
        ("fresh", None, allowed, 0, 0),
        ("old-defaults", old_defaults, allowed, 0, 8),
        ("configured", custom, {**custom, "commercial": "allow"}, 0, 8),
        ("upgraded-configured", custom, {**custom, "commercial": "allow"}, 1, 8),
        ("explicit", explicit, explicit, 1, 7),
    ):
        home = tmp_path / name
        home.mkdir()
        monkeypatch.setenv("DINKSTER_HOME", str(home))
        if saved is not None:
            with sqlite3.connect(home / "model-license-rules.sqlite") as connection:
                connection.execute(
                    "CREATE TABLE rules (id INTEGER PRIMARY KEY, revision INTEGER, actions TEXT)"
                )
                connection.execute("INSERT INTO rules VALUES (1, 7, ?)", (json.dumps(saved),))
                connection.execute(f"PRAGMA user_version={version}")
        rules = ModelLicenseRules()
        settings = rules.settings()
        assert settings["rules"] == expected
        assert settings["revision"] == revision
        assert ModelLicenseRules().settings() == settings
        assert rules.decision(source, "weights", "alice")["permitted"] == (
            expected["non-commercial"] == "allow"
        )
        with pytest.raises(ValueError):
            rules.update(old_defaults, settings["revision"])
        rules.update({**allowed, "non-commercial": "refuse"}, settings["revision"])
        assert ModelLicenseRules().settings()["rules"] == {**allowed, "non-commercial": "refuse"}
        with pytest.raises(ModelLicenseError):
            ModelLicenseRules().require(source, "weights", "alice")


def test_source_rules_do_not_inherit_permission_from_identical_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    rules = ModelLicenseRules()
    permitted = LicenseSource(
        "huggingface", "publisher/allowed", "a" * 40, "weights.safetensors", "mit"
    )
    restricted = LicenseSource(
        "huggingface", "publisher/restricted", "b" * 40, "weights.safetensors", "cc-by-nc-4.0"
    )
    rules.update({"commercial": "allow", "non-commercial": "refuse", "unknown": "refuse"}, 0)
    assert rules.decision(permitted, "same-bytes", "alice")["permitted"] is True
    warning = rules.decision(restricted, "same-bytes", "alice")
    assert warning["category"] == "non-commercial"
    assert warning["permitted"] is False
    with pytest.raises(ModelLicenseError):
        rules.require(restricted, "same-bytes", "alice")
    with pytest.raises(ModelLicenseError):
        rules.require(restricted, "same-bytes", "bob")
    with pytest.raises(ModelLicenseError):
        rules.require(replace(restricted, revision="c" * 40), "same-bytes", "alice")
    assert rules.decision(permitted, "same-bytes", "alice")["permitted"] is True
    custom = rules.decision(
        replace(permitted, reported_license="MIT OR custom-license"), "same-bytes", "alice"
    )
    assert custom["category"] == "unknown"
    assert custom["permitted"] is False
    assert (
        custom["evidence"] == f"https://huggingface.co/publisher/allowed/blob/{'a' * 40}/README.md"
    )
    conflicting = rules.decision(
        LicenseSource(
            "huggingface",
            "black-forest-labs/FLUX.1-dev",
            "45d95c497444bbaebe766e1528792fc9158c0c3a",
            "flux1-dev.safetensors",
            "mit",
        ),
        "same-bytes",
        "alice",
    )
    assert conflicting["category"] == "unknown"
    assert conflicting["permitted"] is False
    assert conflicting["evidence"] == (
        "https://huggingface.co/black-forest-labs/FLUX.1-dev/"
        "blob/45d95c497444bbaebe766e1528792fc9158c0c3a/README.md"
    )
    assert rules.decision(None, "same-bytes", "alice")["evidence"] == ""


def test_linked_model_use_rechecks_rules_before_cached_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Mapping

    from aiohttp.test_utils import TestClient, TestServer
    from dinkster_assets import AssetVault, LibraryStore
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine, EventListener
    from dinkster_graph import Graph, GraphNode, Link
    from dinkster_schema import (
        AssetWidget,
        Input,
        Node,
        NodeSchema,
        Output,
        TypeExpr,
        build_node_types,
        build_schemas,
    )
    from dinkster_server import STATE_KEY, ServerLibrary, create_app
    from dinkster_values import TypeRegistry, register_core_types
    from dinkster_workers import InProcessWorker

    from tests.async_scenarios import run_scenario
    from tests.test_server import submit_body, wait_for_state

    string = TypeExpr.concrete("STRING")

    class Choose(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema("license.choose", body=(Output("name", string),))

        @classmethod
        async def execute(cls) -> Mapping[str, object]:
            return cls.outputs(name="weights.safetensors")

    class Load(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "license.load",
                body=(
                    Input("model", string, widget=AssetWidget(kind="model/checkpoint")),
                    Output("loaded", string),
                ),
            )

        @classmethod
        async def execute(cls, *, model: str) -> Mapping[str, object]:
            ref = table.bind_name(model, "model/checkpoint")
            assert ref is not None
            return cls.outputs(loaded=ref.read_bytes().decode())

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    models = tmp_path / "models"
    models.mkdir()
    (models / "weights.safetensors").write_bytes(b"existing local weights")
    table = MountTable(tmp_path / "mounts.json", index_root=tmp_path / "indexes")
    table.add(MountDef("models", models, kind="model/checkpoint"))
    rules = ModelLicenseRules(table)
    nodes = [Choose, Load]
    schemas = build_schemas(nodes)

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        library = ServerLibrary(
            AssetVault(tmp_path / "vault"),
            LibraryStore(tmp_path / "library.sqlite"),
            resolver=table,
            model_license_review=rules.review_selection,
        )
        app = create_app(factory, schemas, library=library)
        graph = Graph(
            {
                "choose": GraphNode("license.choose", {}),
                "load": GraphNode("license.load", {"model": Link("choose", "name")}),
            }
        )
        async with TestClient(TestServer(app)) as client:
            for index, action in enumerate(("refuse", "allow", "refuse")):
                rules.update(
                    {"commercial": "allow", "non-commercial": "refuse", "unknown": action},
                    index,
                )
                response = await client.post(
                    "/api/jobs", json=submit_body(graph, ["load"], jobId=str(index))
                )
                assert response.status == 202, await response.text()
                job = app[STATE_KEY].queue.get("c1", str(index))
                assert job is not None
                await wait_for_state(job, "completed", "failed")
                assert job.state == ("completed" if action == "allow" else "failed")
                if action == "allow":
                    assert job.result is not None
                    assert (
                        job.result.outputs["load"]["loaded"].resolve() == "existing local weights"
                    )
                else:
                    assert job.error is not None
                    assert "license" in str(job.error["message"]).lower()
                    response = await client.get(f"/api/jobs/c1/{index}")
                    assert response.status == 200
                    error = (await response.json())["error"]
                    assert error["kind"] == "model-license"
                    decision = error["models"][0]
                    assert decision["name"] == "weights.safetensors"
                    assert decision["action"] == action

    run_scenario(scenario())


@pytest.mark.parametrize("kind,name", [("model/vae", "taesd"), ("model/diffusers", "pipeline")])
def test_multi_file_model_selections_review_each_current_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, name: str
) -> None:
    from tests.test_asset_selections import grants, seed

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    root = tmp_path / "models"
    if kind == "model/vae":
        seed(root, "taesd_encoder.safetensors", b"encoder")
        changed = seed(root, "taesd_decoder.safetensors", b"decoder")
    else:
        seed(root, "pipeline/model_index.json", b"{}")
        changed = seed(root, "pipeline/unet/weights.safetensors", b"weights")
    grant_kind = "model/vae-approx" if kind == "model/vae" else kind
    for key, value in grants(tmp_path, (grant_kind, root)).items():
        monkeypatch.setenv(key, value)
    rules = ModelLicenseRules()
    rules.update({"commercial": "allow", "non-commercial": "refuse", "unknown": "refuse"}, 0)
    reviewed = rules.review_selection(name, kind, "alice")
    assert len(reviewed) == 2
    assert all(not item["permitted"] for item in reviewed)
    rules.update({"commercial": "allow", "non-commercial": "refuse", "unknown": "allow"}, 1)
    assert all(item["permitted"] for item in rules.review_selection(name, kind, "alice"))
    assert all(item["permitted"] for item in rules.review_selection(name, kind, "bob"))
    changed.write_bytes(b"replacement with different terms and bytes")
    current = rules.review_selection(name, kind, "alice")
    assert all(item["permitted"] for item in current)


def test_http_license_authority_follows_current_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aiohttp.test_utils import TestClient, TestServer
    from dinkster_assets.provenance import ProvenanceStore
    from dinkster_library import LibraryClient
    from dinkster_server import create_app
    from dinkster_server.auth import Principal, StaticBearerAuthenticator

    from dinkster.model_downloads import ModelDownloads
    from dinkster.model_licenses_api import add_model_license_routes
    from dinkster.mounts_api import MountService
    from tests.async_scenarios import run_scenario
    from tests.test_mounts import SCHEMAS, make_engine

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "weights.safetensors").write_bytes(b"local weights")
    table = MountTable(tmp_path / "mounts.json", index_root=tmp_path / "indexes")
    table.add(MountDef("models", folder, kind="model/checkpoint"))
    helper = LibraryClient(tmp_path / "library")
    downloads = ModelDownloads(
        MountService(table, tmp_path / "mounts.toml"), ProvenanceStore(helper)
    )
    reader = frozenset({"assets:read", "settings:read", "jobs:submit"})
    operator = reader | {"settings:write"}
    auth = StaticBearerAuthenticator(
        {
            "operator": Principal("owner", {"local": operator}),
            "alice": Principal("alice", {"local": reader}),
            "bob": Principal("bob", {"local": reader}),
            "agent": Principal("agent", {"local": operator}, kind="agent"),
        }
    )
    review_body = {
        "models": [{"name": "weights.safetensors", "kind": "model/checkpoint"}],
        "project": "default",
        "scope": "local",
    }

    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS, authenticator=auth)
        add_model_license_routes(app, downloads)
        async with TestClient(TestServer(app)) as client:

            async def review(who: str) -> dict[str, object]:
                response = await client.post(
                    "/api/models/licenses/review",
                    json=review_body,
                    headers={"Authorization": f"Bearer {who}"},
                )
                assert response.status == 200, await response.text()
                return (await response.json())["models"][0]

            async def save(who: str, revision: int, action: str) -> int:
                response = await client.put(
                    "/api/models/licenses",
                    json={
                        "revision": revision,
                        "rules": {
                            "commercial": "allow",
                            "non-commercial": "refuse",
                            "unknown": action,
                        },
                    },
                    headers={"Authorization": f"Bearer {who}"},
                )
                return response.status

            initial = await review("alice")
            assert initial["permitted"] is True
            settings = await client.get(
                "/api/models/licenses", headers={"Authorization": "Bearer agent"}
            )
            assert settings.status == 403
            assert await settings.json() == {
                "error": "operator-required",
                "message": "A local operator is required.",
            }
            for payload in ("{", "{}", '{"rules": {}, "revision": true}'):
                invalid = await client.put(
                    "/api/models/licenses",
                    data=payload,
                    headers={
                        "Authorization": "Bearer operator",
                        "Content-Type": "application/json",
                    },
                )
                assert invalid.status == 400
                assert (await invalid.json())["error"] == "invalid-request"
            refused_rules = await client.put(
                "/api/models/licenses",
                json={"rules": None, "revision": 0},
                headers={"Authorization": "Bearer operator"},
            )
            assert refused_rules.status == 409
            assert (await refused_rules.json())["error"] == "model-license-rules-refused"
            assert await save("operator", 0, "warn") == 409
            assert await save("operator", 0, "refuse") == 200
            assert (await review("alice"))["permitted"] is False
            assert (await review("bob"))["permitted"] is False
            assert await save("alice", 1, "allow") == 403
            assert await save("agent", 1, "allow") == 403
            assert await save("operator", 1, "refuse") == 200
            assert await save("operator", 1, "allow") == 409
            refused = await review("alice")
            assert refused["action"] == "refuse"
            assert refused["permitted"] is False
            assert await save("operator", 2, "allow") == 200
            current = await review("alice")
            assert current["permitted"] is True
            operator_headers = {"Authorization": "Bearer operator"}
            settings = await client.get("/api/models/licenses", headers=operator_headers)
            assert (await settings.json())["changedBy"] == {"principalId": "owner", "kind": "human"}

            # An operator's agent may accept licenses once its owner lets it operate,
            # and the acceptance is recorded as the agent's, with its owner.
            minted = await client.post(
                "/api/auth/delegations",
                json={"scope": "local", "displayName": "License agent"},
                headers=operator_headers,
            )
            delegation = await minted.json()
            agent_id = "agent:" + delegation["id"]
            assert await save(delegation["token"], 3, "refuse") == 403
            switched = await client.put(
                f"/api/principals/{agent_id}/permissions",
                json={"operate": True, "settings": True},
                headers=operator_headers,
            )
            assert switched.status == 200
            assert await save(delegation["token"], 3, "refuse") == 200
            settings = await client.get("/api/models/licenses", headers=operator_headers)
            assert (await settings.json())["changedBy"] == {
                "principalId": agent_id,
                "kind": "agent",
                "ownerId": "owner",
            }

    with helper:
        run_scenario(scenario())


@pytest.mark.parametrize("change_during_run", [False, True])
def test_queued_compiled_internal_model_uses_current_license_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change_during_run: bool
) -> None:
    import asyncio
    from collections.abc import Mapping

    from aiohttp.test_utils import TestClient, TestServer
    from dinkster_assets import AssetNeed, AssetVault, DeclaredAsset, LibraryStore, digest_bytes
    from dinkster_assets.pack_assets import PackAssetCatalog
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import CompiledGraph, Engine, EventListener
    from dinkster_graph import Graph, GraphNode, Link
    from dinkster_schema import (
        Input,
        Node,
        NodeSchema,
        Output,
        TypeExpr,
        build_node_types,
        build_schemas,
    )
    from dinkster_server import STATE_KEY, ServerLibrary, create_app
    from dinkster_values import TypeRegistry, register_core_types
    from dinkster_workers import InProcessWorker

    from tests.async_scenarios import run_scenario
    from tests.test_server import wait_for_state

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    path = tmp_path / "internal.safetensors"
    path.write_bytes(b"compiled internal model")
    digest = digest_bytes(path.read_bytes())
    vault = AssetVault(tmp_path / "vault")
    with vault.writer(digest) as writer:
        writer.write(path.read_bytes())
        writer.commit()
    gate_started = asyncio.Event()
    gate_release = asyncio.Event()

    class Gate(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "license.gate",
                body=(
                    Input("revision", TypeExpr.concrete("INT")),
                    Output("ready", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        async def execute(cls, *, revision: int) -> Mapping[str, object]:
            gate_started.set()
            await gate_release.wait()
            return cls.outputs(ready="ready")

    class Read(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "license.internal",
                body=(
                    Input("gate", TypeExpr.concrete("STRING")),
                    Output("loaded", TypeExpr.concrete("STRING")),
                ),
            )

        @classmethod
        async def execute(cls, *, gate: str) -> Mapping[str, object]:
            return cls.outputs(loaded=path.read_bytes().decode())

    schemas = build_schemas([Gate, Read])

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types([Gate, Read]), registry),
            cache=MemoryLRUCache(),
            on_event=on_event,
        )

    async def scenario() -> None:
        rules = ModelLicenseRules()
        catalog = PackAssetCatalog()
        catalog.replace_all(
            [
                (
                    "compiled",
                    None,
                    (
                        DeclaredAsset(
                            "internal",
                            AssetNeed("Internal model", digest, "model/checkpoint"),
                            nodes=("license.internal",),
                        ),
                    ),
                )
            ]
        )
        library = ServerLibrary(
            vault,
            LibraryStore(tmp_path / "library.sqlite"),
            pack_assets=catalog,
            model_license_review=rules.review_selection,
        )
        app = create_app(factory, schemas, library=library)
        async with TestClient(TestServer(app)):
            queue = app[STATE_KEY].queue
            runtime = app[STATE_KEY].engine.pin_execution()
            for revision, action in enumerate(("allow", "refuse")):
                queue.pause()
                gate_started.clear()
                gate_release.clear()
                compiled = CompiledGraph(
                    Graph(
                        {
                            "gate": GraphNode("license.gate", {"revision": revision}),
                            "read": GraphNode("license.internal", {"gate": Link("gate", "ready")}),
                        }
                    ),
                    ["read"],
                    runtime.extension_snapshot_digest,
                    {},
                )
                job = queue.submit(
                    "c1",
                    str(revision),
                    Graph({}),
                    [],
                    principal_id="local",
                    execution=runtime,
                    compiled_graph=compiled,
                )
                rules.update(
                    {
                        "commercial": "allow",
                        "non-commercial": "refuse",
                        "unknown": "allow" if change_during_run else action,
                    },
                    revision,
                )
                if not change_during_run or action == "allow":
                    gate_release.set()
                queue.resume()
                if change_during_run and action == "refuse":
                    await asyncio.wait_for(gate_started.wait(), 10)
                    rules.update(
                        {"commercial": "allow", "non-commercial": "refuse", "unknown": "refuse"},
                        revision + 1,
                    )
                    gate_release.set()
                await wait_for_state(job, "completed", "failed")
                if action == "allow":
                    assert job.state == "completed"
                    assert job.result is not None
                    assert (
                        job.result.outputs["read"]["loaded"].resolve() == "compiled internal model"
                    )
                else:
                    assert job.state == "failed"
                    assert job.error is not None
                    assert job.error["kind"] == "model-license"
                    assert job.error["models"][0]["action"] == "refuse"

    run_scenario(scenario())
