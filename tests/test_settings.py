"""Runtime settings permissions, validation, application, and persistence."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from aiohttp.test_utils import TestClient, TestServer
from dinkster_caches import DiskCacheStore, LayeredCache, MemoryLRUCache
from dinkster_engine import Engine, EventListener
from dinkster_library import LibraryClient, LibraryError
from dinkster_memory import MemoryGovernor
from dinkster_schema import build_node_types
from dinkster_server import (
    SETTING_DEFAULTS,
    STATE_KEY,
    Principal,
    RuntimeSettings,
    SettingsError,
    create_app,
    load_settings,
)
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker
from test_cache_budget import entry
from test_server import NODES, SCHEMAS, StubAuthenticator, make_engine

from tests.async_scenarios import run_scenario


def settings(
    *,
    granted: frozenset[str] = frozenset(),
    path: Path | LibraryClient | None = None,
    persisted: Mapping[str, object] | None = None,
    features: object = None,
    environment: str | None = None,
) -> RuntimeSettings:
    return RuntimeSettings(
        {
            "memory-budgets": {"ram": 1024},
            "memory-headroom": 256 * 1024**2,
            "aimdo-policy": "auto",
            "dtype-policy": {
                "diffusion": "auto",
                "textEncoder": "auto",
                "vae": "auto",
            },
            "fp8-matmul": False,
            "worker-comfy-args": (),
            "jobs": {"maxRunningJobs": 1},
            "logging": {"level": "info", "overrides": {}},
            "execution-cache-ram": SETTING_DEFAULTS["execution-cache-ram"],
            "execution-cache-disk": SETTING_DEFAULTS["execution-cache-disk"],
            "agent-presence-seconds": None,
        },
        {
            "memory-budgets": "config",
            "memory-headroom": "default",
            "aimdo-policy": "default",
            "dtype-policy": "default",
            "fp8-matmul": "default",
            "worker-comfy-args": "default",
            "jobs": "default",
            "logging": "default",
            "execution-cache-ram": "default",
            "execution-cache-disk": "default",
            "agent-presence-seconds": "default",
        },
        granted=granted,
        path=path,
        persisted_values=persisted,
        features=features,
        environment=environment,
    )


@pytest.mark.parametrize("failure", ["disconnected", "migration"])
def test_helper_runtime_settings_preserve_extensions_and_bind_http_edits_to_a_view(
    tmp_path: Path,
    failure: str,
) -> None:
    async def scenario() -> None:
        root = tmp_path / "library"
        with LibraryClient(root) as helper, LibraryClient(root) as peer:
            peer.call(
                "settings.patch",
                environment="env-one",
                revision=0,
                patch={
                    "future": {"keep": True},
                    "jobs": {"maxRunningJobs": 3, "future": "keep"},
                    "memory-budgets": {"ram": "4K"},
                    "logging": {
                        "level": "info",
                        "overrides": {"dinkster.executor": "debug", "future.logger": "trace"},
                        "future": "keep",
                    },
                    "features": {"resolver": {"enabled": True, "future": "keep"}},
                },
            )
            assert load_settings(helper, environment="env-one") == {
                "jobs": {"maxRunningJobs": 3},
                "memory-budgets": {"ram": 4096},
                "logging": {"level": "info", "overrides": {"dinkster.executor": "debug"}},
                "features": {"resolver": {"enabled": True}, "templates": {"enabled": False}},
            }
            assert load_settings(helper, environment="env-two") == {}
            pushed: list[int] = []
            runtime = settings(
                granted=frozenset({"jobs", "memory-headroom", "memory-budgets", "logging"}),
                path=helper,
                environment="env-one",
            )
            assert runtime.memory_budgets == {"ram": 4096}
            assert runtime.features["resolver"]["enabled"] is True
            governor = MemoryGovernor({"ram": 4096})
            app = create_app(
                make_engine,
                SCHEMAS,
                settings=runtime,
                governor=governor,
                max_running_jobs=3,
                memory_headroom_changed=pushed.append,
            )
            async with TestClient(TestServer(app)) as client:
                response = await client.get("/api/settings")
                assert response.status == 200
                payload = await response.json()
                assert payload["settings"]["jobs"]["value"] == {"maxRunningJobs": 3}
                assert payload["settings"]["jobs"]["source"] == "persisted"
                assert payload["settings"]["jobs"]["persistence"] == {
                    "available": True,
                    "persisted": True,
                }
                effective = {
                    category: runtime.section(category)["value"] for category in payload["settings"]
                }
                cli = RuntimeSettings(
                    {**effective, "jobs": {"maxRunningJobs": 7}},
                    {
                        category: "cli" if category == "jobs" else "default"
                        for category in effective
                    },
                    path=helper,
                    environment="env-one",
                )
                assert cli.section("jobs")["value"] == {"maxRunningJobs": 7}
                assert cli.section("jobs")["source"] == "cli"
                before = peer.call("changes", after=0)
                response = await client.put(
                    "/api/settings/jobs", json={"maxRunningJobs": 4, "future": "drop"}
                )
                assert response.status == 400
                assert peer.call("changes", after=0) == before
                peer.call(
                    "settings.patch",
                    environment="env-one",
                    revision=1,
                    patch={"jobs": {"maxRunningJobs": 5}, "memory-budgets": {"ram": "6K"}},
                )
                record = peer.call("settings.get", environment="env-one")
                before = peer.call("changes", after=0)
                response = await client.put("/api/settings/memory-headroom", json="64M")
                assert response.status == 409
                assert (await response.json())["error"] == "settings-stale"
                assert runtime.memory_headroom == 256 * 1024**2
                assert pushed == []
                assert peer.call("settings.get", environment="env-one") == record
                assert peer.call("changes", after=0) == before
                response = await client.get("/api/settings")
                assert response.status == 200
                assert (await response.json())["settings"]["jobs"]["value"] == {"maxRunningJobs": 3}
                response = await client.put("/api/settings/memory-headroom", json="64M")
                assert response.status == 200
                assert pushed == [64 * 1024**2]
                assert (await response.json())["persistence"]["persisted"] is True
                response = await client.put("/api/settings/memory-budgets", json={"cpu": "8K"})
                assert response.status == 200
                assert runtime.memory_budgets == {"ram": 4096, "cpu": 8192}
                response = await client.put(
                    "/api/settings/logging", json={"level": "info", "overrides": {}}
                )
                assert response.status == 200
                record = cast(
                    "dict[str, object]",
                    peer.call("settings.get", environment="env-one")["settings"],
                )
                stored = cast("dict[str, object]", record["values"])
                assert stored["future"] == {"keep": True}
                assert stored["jobs"] == {"maxRunningJobs": 5, "future": "keep"}
                assert stored["memory-budgets"] == {"ram": "6K", "cpu": 8192}
                assert stored["logging"] == {
                    "level": "info",
                    "overrides": {"future.logger": "trace"},
                    "future": "keep",
                }
                assert stored["features"] == {"resolver": {"enabled": True, "future": "keep"}}
                for identity in ({"environment": "env-two"}, {"pack": "env-one"}):
                    other = cast(
                        "dict[str, object]", peer.call("settings.get", **identity)["settings"]
                    )
                    assert other["revision"] == 0
                peer.call(
                    "settings.patch",
                    environment="env-one",
                    revision=record["revision"],
                    patch={
                        "jobs": {"maxRunningJobs": None},
                        "aimdo-policy": "future-mode",
                        "worker-comfy-args": ["--port=9999"],
                        "features": {"resolver": {"enabled": "future-mode"}},
                    },
                )
                with pytest.raises(SettingsError):
                    settings(path=peer, environment="env-one")
                response = await client.get("/api/settings")
                assert response.status == 200
                active = await response.json()
                assert active["settings"]["jobs"]["value"] == {"maxRunningJobs": 3}
                assert active["settings"]["aimdo-policy"]["value"] == "auto"
                assert active["settings"]["worker-comfy-args"]["value"] == []
                assert active["features"]["resolver"]["enabled"] is True
                response = await client.put("/api/settings/jobs", json={"maxRunningJobs": 6})
                assert response.status == 200
                assert runtime.section("jobs")["value"] == {"maxRunningJobs": 6}
                record = cast(
                    "dict[str, object]",
                    peer.call("settings.get", environment="env-one")["settings"],
                )
                stored = cast("dict[str, object]", record["values"])
                assert stored["features"] == {
                    "resolver": {"enabled": "future-mode", "future": "keep"}
                }
                assert stored["aimdo-policy"] == "future-mode"
                assert stored["worker-comfy-args"] == ["--port=9999"]
                peer.call(
                    "settings.patch",
                    environment="env-one",
                    revision=record["revision"],
                    patch={
                        "aimdo-policy": "auto",
                        "worker-comfy-args": [],
                        "features": {"resolver": {"enabled": True}},
                    },
                )
                legacy = root / "settings.json"
                if failure == "disconnected":
                    helper.close()
                else:
                    legacy.write_bytes(b"untouched")
                response = await client.get("/api/settings")
                assert response.status == 503
                response = await client.put("/api/settings/memory-headroom", json="32M")
                assert response.status == 503
                assert runtime.memory_headroom == 64 * 1024**2
                assert pushed == [64 * 1024**2]
                if failure == "migration":
                    assert legacy.read_bytes() == b"untouched"
                    legacy.unlink()
            reopened = settings(path=peer, environment="env-one")
            assert reopened.memory_headroom == 64 * 1024**2
            assert reopened.memory_budgets == {"ram": 6144, "cpu": 8192}
            assert reopened.section("jobs")["value"] == {"maxRunningJobs": 6}
            assert not (root / "settings.json").exists()
            app = create_app(make_engine, SCHEMAS, settings=reopened)
            async with TestClient(TestServer(app)) as client:
                response = await client.get("/api/settings")
                assert response.status == 200
            assert peer.call("settings.get", environment="env-one")["settings"]
        with LibraryClient(root) as helper:
            assert settings(path=helper, environment="env-one").memory_headroom == 64 * 1024**2

    run_scenario(scenario())


@pytest.mark.parametrize("legacy", ["settings.json", "pack-settings", "library.sqlite"])
def test_helper_runtime_settings_refuse_legacy_storage(tmp_path: Path, legacy: str) -> None:
    root = tmp_path / "library"
    with LibraryClient(root) as helper:
        path = root / legacy
        path.write_bytes(b"untouched")
        with pytest.raises(LibraryError, match="migration"):
            settings(path=helper, environment="env-one")
        assert path.read_bytes() == b"untouched"


def test_settings_get_is_ungated_and_reports_mutability() -> None:
    async def scenario() -> None:
        app = create_app(make_engine, SCHEMAS, settings=settings())
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get("/api/settings")
            assert response.status == 200
            body = await response.json()
            assert body["categories"]["granted"] == []
            assert body["settings"]["memory-headroom"]["mutability"] == "live"
            assert body["settings"]["aimdo-policy"]["mutability"] == ("on-worker-restart")
            assert body["settings"]["fp8-matmul"] == {
                "value": False,
                "default": False,
                "source": "default",
                "mutability": "on-worker-restart",
                "writable": False,
                "persistence": {"available": False, "persisted": False},
            }
            assert body["settings"]["worker-comfy-args"]["mutability"] == ("on-worker-restart")
            assert body["settings"]["worker-comfy-args"]["value"] == []
            assert body["settings"]["jobs"]["mutability"] == "live"
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("storage", ["memory", "file", "helper"])
def test_settings_clear_restores_defaults_without_resetting_siblings(
    tmp_path: Path, storage: str
) -> None:
    async def scenario(path: Path | LibraryClient | None) -> None:
        runtime = settings(
            granted=frozenset({"jobs", "dtype-policy", "memory-budgets", "logging"}),
            path=path,
            environment="env-clear" if isinstance(path, LibraryClient) else None,
        )
        governor = MemoryGovernor({"ram": 1024})
        app = create_app(make_engine, SCHEMAS, settings=runtime, governor=governor)
        async with TestClient(TestServer(app)) as client:
            response = await client.get("/api/settings")
            initial = (await response.json())["settings"]
            assert initial["jobs"]["default"] == {"maxRunningJobs": 1}
            assert initial["fp8-matmul"]["default"] is False
            response = await client.put("/api/settings/jobs", json={"maxRunningJobs": 4})
            assert response.status == 200
            assert (await response.json())["default"] == {"maxRunningJobs": 1}
            response = await client.delete("/api/settings/jobs")
            assert response.status == 200
            cleared = await response.json()
            assert cleared["value"] == {"maxRunningJobs": 1}
            assert cleared["source"] == "default"
            assert cleared["persistence"]["persisted"] is False
            response = await client.put(
                "/api/settings/dtype-policy",
                json={"diffusion": "float16", "textEncoder": "bfloat16", "vae": "auto"},
            )
            assert response.status == 200
            response = await client.delete("/api/settings/dtype-policy?field=diffusion")
            assert response.status == 200
            assert (await response.json())["value"] == {
                "diffusion": "auto",
                "textEncoder": "bfloat16",
                "vae": "auto",
            }
            response = await client.put("/api/settings/memory-budgets", json={"cpu": 4096})
            assert response.status == 200
            assert governor.status()["cpu"]["budgetBytes"] == 4096
            response = await client.delete("/api/settings/memory-budgets")
            assert response.status == 200
            assert governor.available("cpu") is None
            response = await client.put(
                "/api/settings/logging",
                json={"level": "warning", "overrides": {"dinkster.server": "error"}},
            )
            assert response.status == 200
            response = await client.delete("/api/settings/logging?field=level")
            assert response.status == 200
            assert (await response.json())["value"] == {
                "level": "info",
                "overrides": {"dinkster.server": "error"},
            }
            response = await client.delete("/api/settings/logging")
            assert response.status == 200
            assert (await response.json())["source"] == "default"
            response = await client.delete("/api/settings/fp8-matmul")
            assert response.status == 403
            assert (await response.json())["error"] == "settings-changes-disabled"
            response = await client.get("/api/settings")
            final = (await response.json())["settings"]
            assert final["jobs"]["value"] == {"maxRunningJobs": 1}
            assert final["jobs"]["source"] == "default"
            assert final["fp8-matmul"]["value"] is False
        if path is not None:
            loaded = load_settings(
                path, environment="env-clear" if isinstance(path, LibraryClient) else None
            )
            assert "jobs" not in loaded
            assert "logging" not in loaded
            assert loaded["dtype-policy"] == {
                "diffusion": "auto",
                "textEncoder": "bfloat16",
                "vae": "auto",
            }
            if isinstance(path, LibraryClient):
                reopened = settings(path=path, environment="env-clear")
                assert reopened.dtype_policy == {
                    "diffusion": "auto",
                    "textEncoder": "bfloat16",
                    "vae": "auto",
                }
                assert reopened.section("jobs")["source"] == "default"

    if storage == "helper":
        with LibraryClient(tmp_path / "library") as helper:
            run_scenario(scenario(helper))
    else:
        run_scenario(scenario(tmp_path / "settings.json" if storage == "file" else None))


def test_memory_headroom_put_pushes_live_persists_and_updates_reload_value(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        path = tmp_path / "settings.json"
        pushed: list[int] = []
        runtime = settings(
            granted=frozenset({"memory-headroom"}),
            path=path,
        )
        app = create_app(
            make_engine,
            SCHEMAS,
            settings=runtime,
            memory_headroom_changed=pushed.append,
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.put("/api/settings/memory-headroom", json="192M")
            assert response.status == 200
            assert (await response.json())["value"] == 192 * 1024**2
            assert pushed == [192 * 1024**2]
            assert load_settings(path)["memory-headroom"] == 192 * 1024**2
            assert runtime.memory_headroom == 192 * 1024**2
        finally:
            await client.close()

    run_scenario(scenario())


def test_settings_put_permission_validation_and_happy_path_matrix() -> None:
    categories = {
        "memory-budgets": ({"ram": "2K"}, {"ram": -1}),
        "memory-headroom": ("128M", -1),
        "aimdo-policy": ("on", "sticky"),
        "dtype-policy": (
            {"diffusion": "bfloat16", "textEncoder": "float16", "vae": "float32"},
            {"diffusion": "bf16", "textEncoder": "float16", "vae": "float32"},
        ),
        "fp8-matmul": (True, "true"),
        "worker-comfy-args": (["--preview-size", "256"], ["--port=8188"]),
        "jobs": ({"maxRunningJobs": 2}, {"maxRunningJobs": 0}),
        "logging": (
            {"level": "debug", "overrides": {"dinkster.server": "warning"}},
            {"level": "loud", "overrides": {}},
        ),
        "execution-cache-ram": (
            {"activeHeadroomBytes": "2G", "inactiveHeadroomBytes": None, "capBytes": "1G"},
            {"activeHeadroomBytes": -1, "inactiveHeadroomBytes": None, "capBytes": None},
        ),
        "execution-cache-disk": (
            {"enabled": False, "budgetBytes": "1G"},
            {"enabled": "yes", "budgetBytes": "1G"},
        ),
    }

    async def scenario() -> None:
        governor = MemoryGovernor({"ram": 1024})
        denied_app = create_app(make_engine, SCHEMAS, governor=governor, settings=settings())
        denied = TestClient(TestServer(denied_app))
        await denied.start_server()
        try:
            for category, (valid, _) in categories.items():
                response = await denied.put(f"/api/settings/{category}", json=valid)
                assert response.status == 403
                assert await response.json() == {
                    "error": "settings-changes-disabled",
                    "message": "Runtime changes are disabled for this settings category.",
                    "category": category,
                    "granted": [],
                }
        finally:
            await denied.close()

        allowed_app = create_app(
            make_engine,
            SCHEMAS,
            governor=governor,
            settings=settings(granted=frozenset(categories)),
        )
        allowed = TestClient(TestServer(allowed_app))
        await allowed.start_server()
        try:
            response = await allowed.put("/api/settings/jobs", data="{")
            assert response.status == 400
            malformed = await response.json()
            assert malformed["error"] == "invalid-request"
            assert malformed["message"].startswith("invalid JSON:")
            for category, (valid, invalid) in categories.items():
                response = await allowed.put(f"/api/settings/{category}", json=invalid)
                assert response.status == 400, (category, await response.text())
                error = await response.json()
                assert error["error"] == "invalid-settings"
                assert error["category"] == category

                response = await allowed.put(f"/api/settings/{category}", json=valid)
                assert response.status == 200, (category, await response.text())
                section = await response.json()
                assert section["source"] == "runtime"
                assert section["writable"] is True
            assert governor.status()["ram"]["budgetBytes"] == 2048
        finally:
            await allowed.close()

    run_scenario(scenario())


def test_execution_cache_settings_apply_live_without_a_restart(tmp_path: Path) -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        memory = MemoryLRUCache()
        disk = DiskCacheStore(tmp_path / "cache", registry)
        cache = LayeredCache(memory, disk)

        def engine(on_event: EventListener | None = None) -> Engine:
            return Engine(
                schemas=SCHEMAS,
                registry=registry,
                worker=InProcessWorker(build_node_types(NODES), registry),
                cache=cache,
                on_event=on_event,
            )

        granted = frozenset({"execution-cache-ram", "execution-cache-disk"})
        app = create_app(engine, SCHEMAS, settings=settings(granted=granted))
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            await cache.put("old", entry(40, text="old"))
            await cache.put("new", entry(30, text="new"))
            await cache.flush()
            on_disk = sum(
                f.stat().st_size
                for f in (tmp_path / "cache").rglob("*")
                if f.is_file() and f.name != ".lock"
            )
            assert memory.footprint("ram") == 70 and on_disk > 0
            status = await (await client.get("/memory/status")).json()
            assert status["executionCache"]["disk"]["usedBytes"] == on_disk

            # A lower cap evicts down to it at once.
            response = await client.put(
                "/api/settings/execution-cache-ram",
                json={"activeHeadroomBytes": None, "inactiveHeadroomBytes": None, "capBytes": 30},
            )
            assert response.status == 200
            await cast("asyncio.Task[None]", app[STATE_KEY].ram_relief)
            assert memory.footprint("ram") == 30
            assert await memory.get("old") is None

            # Off, the disk layer is emptied and nothing more reaches it.
            response = await client.put(
                "/api/settings/execution-cache-disk",
                json={"enabled": False, "budgetBytes": "1G"},
            )
            assert response.status == 200
            await cast("asyncio.Task[None]", app[STATE_KEY].ram_relief)
            assert disk.used_bytes() == 0
            assert await cache.get("old") is None
            await cache.put("later", entry(30, text="later"))
            await cache.flush()
            assert disk.used_bytes() == 0
            status = await (await client.get("/memory/status")).json()
            assert status["executionCache"]["disk"] == {
                "enabled": False,
                "budgetBytes": 1024**3,
                "usedBytes": 0,
            }
        finally:
            await client.close()

    run_scenario(scenario())


def test_settings_write_rbac_composes_with_operator_category_grants() -> None:
    async def scenario() -> None:
        granted_runtime = settings(granted=frozenset({"jobs"}))
        no_capability = TestClient(
            TestServer(
                create_app(
                    make_engine,
                    SCHEMAS,
                    settings=granted_runtime,
                    authenticator=StubAuthenticator(Principal("reader", {"scope": frozenset()})),
                )
            )
        )
        await no_capability.start_server()
        try:
            response = await no_capability.put(
                "/api/settings/jobs",
                json={"maxRunningJobs": 2},
                headers={"Authorization": "Bearer accepted"},
            )
            assert response.status == 403
            assert (await response.json())["error"] == "capability-required"
            assert granted_runtime.section("jobs")["value"] == {"maxRunningJobs": 1}
        finally:
            await no_capability.close()

        ungranted_runtime = settings()
        has_capability = TestClient(
            TestServer(
                create_app(
                    make_engine,
                    SCHEMAS,
                    settings=ungranted_runtime,
                    authenticator=StubAuthenticator(
                        Principal(
                            "operator",
                            {"scope": frozenset({"settings:write"})},
                        )
                    ),
                )
            )
        )
        await has_capability.start_server()
        try:
            response = await has_capability.put(
                "/api/settings/jobs",
                json={"maxRunningJobs": 2},
                headers={"Authorization": "Bearer accepted"},
            )
            assert response.status == 403
            assert await response.json() == {
                "error": "settings-changes-disabled",
                "message": "Runtime changes are disabled for this settings category.",
                "category": "jobs",
                "granted": [],
            }
            assert ungranted_runtime.section("jobs")["value"] == {"maxRunningJobs": 1}
        finally:
            await has_capability.close()

    run_scenario(scenario())


def test_settings_persistence_round_trip_is_atomic_and_preserves_prior_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "settings.json"
    initial = {"aimdo-policy": "on"}
    runtime = settings(granted=frozenset({"memory-headroom"}), path=path, persisted=initial)
    replaced: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def recording_replace(source: str | Path, destination: str | Path) -> None:
        source_path, destination_path = Path(source), Path(destination)
        assert source_path.name == "settings.json.tmp"
        assert source_path.is_file()
        replaced.append((source_path, destination_path))
        real_replace(source_path, destination_path)

    monkeypatch.setattr("dinkster_server.settings.os.replace", recording_replace)
    runtime.update("memory-headroom", "128M")

    assert replaced == [(path.with_name("settings.json.tmp"), path)]
    assert load_settings(path) == {
        "aimdo-policy": "on",
        "memory-headroom": 128 * 1024**2,
    }
    assert not path.with_name("settings.json.tmp").exists()


def test_settings_without_library_root_visibly_reports_unpersisted() -> None:
    runtime = settings(granted=frozenset({"aimdo-policy"}))
    section = runtime.update("aimdo-policy", "off")
    assert section["value"] == "off"
    assert section["persistence"] == {"available": False, "persisted": False}


@pytest.mark.parametrize(
    ("category", "value"),
    [
        ("memory-budgets", {"ram": True}),
        ("memory-headroom", "1.5G"),
        ("aimdo-policy", 1),
        ("fp8-matmul", 1),
        ("worker-comfy-args", "--preview-size"),
        ("jobs", {"maxRunningJobs": True}),
        ("logging", {"level": "info", "overrides": {"urllib3": "debug"}}),
    ],
)
def test_settings_file_rejects_each_invalid_value_kind(
    tmp_path: Path, category: str, value: object
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({category: value}), "utf-8")
    with pytest.raises(SettingsError):
        load_settings(path)


@pytest.mark.parametrize(
    ("argument", "flag", "owner"),
    [
        ("--listen", "--listen", "Dinkster server"),
        ("--front-end-version=x", "--front-end-version", "Dinkster server"),
        ("--reserve-vram=1", "--reserve-vram", "Dinkster memory/aimdo policy"),
        ("--lowvram", "--lowvram", "Dinkster memory/aimdo policy"),
        ("--front-end-v=x", "--front-end-v", "Dinkster server"),
        ("--disable-dynamic-vram", "--disable-dynamic-vram", "Dinkster memory/aimdo policy"),
    ],
)
def test_worker_comfy_args_put_deny_list_is_structured_and_precedes_mutation(
    tmp_path: Path, argument: str, flag: str, owner: str
) -> None:
    async def scenario() -> None:
        path = tmp_path / "settings.json"
        runtime = settings(
            granted=frozenset({"worker-comfy-args"}),
            path=path,
        )
        app = create_app(make_engine, SCHEMAS, settings=runtime)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.put("/api/settings/worker-comfy-args", json=[argument])
            assert response.status == 400
            body = await response.json()
            assert body["offendingFlag"] == flag
            assert body["owner"] == owner
            assert flag in body["message"]
            assert owner in body["message"]
            assert runtime.worker_comfy_args == ()
            assert not path.exists()
        finally:
            await client.close()

    run_scenario(scenario())


def test_worker_comfy_args_put_round_trip_persists_unknown_passthrough(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        path = tmp_path / "settings.json"
        runtime = settings(
            granted=frozenset({"worker-comfy-args"}),
            path=path,
        )
        app = create_app(make_engine, SCHEMAS, settings=runtime)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            value = ["--future-comfy-flag", "value"]
            response = await client.put("/api/settings/worker-comfy-args", json=value)
            assert response.status == 200
            assert (await response.json())["value"] == value
            assert runtime.worker_comfy_args == tuple(value)
            assert load_settings(path)["worker-comfy-args"] == tuple(value)
        finally:
            await client.close()

    run_scenario(scenario())
