"""Produced publication recovery and storage route safety."""

from __future__ import annotations

import asyncio
import os
import signal
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from typing import Literal

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import AssetError, AssetVault, LibraryStore, digest_bytes
from dinkster_assets.declared import produced_output_scratch, use_produced_output_job
from dinkster_assets.scratch import ProducedScratchState, hold_produced_job
from dinkster_library import LibraryClient, produced_scratch
from dinkster_library._journal import connect_journal
from dinkster_server import Principal, ServerLibrary, create_app
from dinkster_server.auth import StaticBearerAuthenticator
from dinkster_server.cleanup import grant_produced_publications, recover_produced_publications
from test_server import SCHEMAS, make_engine

from tests.async_scenarios import run_scenario


@pytest.mark.parametrize("barrier", ["CREATE TABLE owner", "COMMIT"])
def test_grant_during_sibling_first_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, barrier: str
) -> None:
    scratch = tmp_path / "scratch"
    paused, resume = Event(), Event()

    def trace(sql: str) -> None:
        if sql.startswith(barrier):
            paused.set()
            resume.wait(20)

    def observe(path: Path, *, mode: Literal["rwc", "rw", "ro"] = "rwc") -> sqlite3.Connection:
        db = connect_journal(path, mode=mode)
        if mode == "rwc":
            db.set_trace_callback(trace)
        return db

    def output(pack: str) -> AssetVault:
        vault = produced_output_scratch({"DINKSTER_PACK_SCRATCH": str(scratch / "packs" / pack)})
        assert vault is not None
        return vault

    def bind() -> Path:
        with use_produced_output_job("job", 1):
            return output("initializing").root

    with use_produced_output_job("job", 1), closing(LibraryStore(tmp_path / "library")) as store:
        ready = output("ready")
        digest = digest_bytes(b"asset")
        with ready.writer(digest) as writer:
            writer.write(b"asset")
            writer.commit()
        ProducedScratchState(ready.root).offer([digest])
        monkeypatch.setattr(produced_scratch, "connect_journal", observe)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(bind)
            try:
                assert paused.wait(10)
                grant_produced_publications(scratch, store, job="job", attempt=1, scope="local")
                assert store.has_asset_grant("local", digest)
                assert not future.done()
            finally:
                resume.set()
            assert ProducedScratchState(future.result()).owner() == ("job", 1)


@pytest.mark.parametrize("temporary", [False, True])
def test_recovery_adopts_only_offered_publications(tmp_path: Path, temporary: bool) -> None:
    scratch = tmp_path / "scratch"
    vault = AssetVault(tmp_path / "vault")
    preview = AssetVault(tmp_path / "preview") if temporary else None
    offered_data, unoffered_data = b"offered", b"unoffered"
    offered, unoffered = digest_bytes(offered_data), digest_bytes(unoffered_data)

    with closing(hold_produced_job(scratch, "finished")), use_produced_output_job("finished", 1):
        source = produced_output_scratch(
            {"DINKSTER_PACK_SCRATCH": str(scratch / "packs" / "media")}
        )
        assert source is not None
        for digest, data in ((offered, offered_data), (unoffered, unoffered_data)):
            with source.writer(digest) as writer:
                writer.write(data)
                writer.commit()
        ProducedScratchState(source.root).offer([offered])

        unrelated = source.root.parent / "unrelated"
        unrelated.write_bytes(b"not a job directory")
        with closing(LibraryStore(tmp_path / "library")) as store:
            grant_produced_publications(scratch, store, job="other", attempt=1, scope="local")
            grant_produced_publications(scratch, store, job="finished", attempt=2, scope="local")
            assert not store.has_asset_grant("local", offered)
            grant_produced_publications(scratch, store, job="finished", attempt=1, scope="local")
            assert store.has_asset_grant("local", offered)
            assert not store.has_asset_grant("local", unoffered)
            assert not store.has_asset_grant("other", offered)
        unrelated.unlink()

    result = recover_produced_publications(
        vault, scratch, preview_vaults=(preview,) if preview is not None else ()
    )
    assert result["verifiedPublications"] == 1
    destination = preview if preview is not None else vault
    path = destination.resolve(offered)
    assert path is not None and path.read_bytes() == offered_data
    assert destination.resolve(unoffered) is None
    if preview is not None:
        assert vault.resolve(offered) is None


def test_recovery_preserves_corrupt_source_for_a_retry(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    vault = AssetVault(tmp_path / "vault")
    data = b"offered"
    digest = digest_bytes(data)

    with closing(hold_produced_job(scratch, "finished")), use_produced_output_job("finished", 1):
        source = produced_output_scratch(
            {"DINKSTER_PACK_SCRATCH": str(scratch / "packs" / "media")}
        )
        assert source is not None
        with source.writer(digest) as writer:
            writer.write(data)
            path = writer.commit()
        ProducedScratchState(source.root).offer([digest])
    path.write_bytes(b"changed!")

    with closing(LibraryStore(tmp_path / "library")) as store:
        with pytest.raises(AssetError):
            grant_produced_publications(scratch, store, job="finished", attempt=1, scope="local")
        assert not store.has_asset_grant("local", digest)

    result = recover_produced_publications(vault, scratch)
    assert result == {"verifiedPublications": 0, "blockedInspections": 1}
    assert path.read_bytes() == b"changed!"
    assert vault.resolve(digest) is None


def test_storage_routes_are_operator_only_and_reject_paths(tmp_path: Path) -> None:
    async def scenario() -> None:
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library"))
        principal = Principal(
            "reader", {"local": frozenset({"assets:read", "assets:write"})}, kind="human"
        )
        client = TestClient(
            TestServer(
                create_app(
                    make_engine,
                    SCHEMAS,
                    library=library,
                    authenticator=StaticBearerAuthenticator({"reader": principal}),
                )
            )
        )
        await client.start_server()
        try:
            headers = {"Authorization": "Bearer reader"}
            assert (await client.get("/api/library/storage")).status == 401
            assert (await client.get("/api/library/storage", headers=headers)).status == 403
            response = await client.post("/api/library/storage/clear", json={}, headers=headers)
            assert response.status == 403
            assert await response.json() == {
                "error": "operator-required",
                "message": "A local operator is required.",
            }
            assert response.headers["Cache-Control"] == "no-store"
        finally:
            await client.close()

    run_scenario(scenario())


def test_storage_routes_reject_filesystem_targets(tmp_path: Path) -> None:
    async def scenario() -> None:
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library"))
        client = TestClient(TestServer(create_app(make_engine, SCHEMAS, library=library)))
        await client.start_server()
        try:
            assert (await client.get("/api/library/storage?path=/")).status == 400
            assert (
                await client.post("/api/library/storage/clear", json={"path": "/"})
            ).status == 400
            assert (
                await client.put("/api/library/storage/policy?path=/", json={"limitBytes": None})
            ).status == 400
            for body in ({}, {"limitBytes": True}, {"limitBytes": 0}, {"limitBytes": 2**53}):
                response = await client.put("/api/library/storage/policy", json=body)
                assert response.status == 400
                assert (await response.json())["error"] == "invalid-request"
                assert response.headers["Cache-Control"] == "no-store"
            for limit in (1, 2**53 - 1, None):
                response = await client.put(
                    "/api/library/storage/policy", json={"limitBytes": limit}
                )
                assert response.status == 200
                assert await response.json() == {"limitBytes": limit, "collectionEnabled": False}
                response = await client.get("/api/library/storage")
                assert (await response.json())["limitBytes"] == limit
        finally:
            await client.close()

    run_scenario(scenario())


def test_storage_clear_without_temporary_vaults_keeps_durable_assets(tmp_path: Path) -> None:
    async def scenario() -> None:
        vault = AssetVault(tmp_path / "vault")
        data = b"saved document"
        digest = digest_bytes(data)
        with vault.writer(digest) as writer:
            writer.write(data)
            writer.commit()
        library = ServerLibrary(vault, LibraryStore(tmp_path / "library"))
        client = TestClient(TestServer(create_app(make_engine, SCHEMAS, library=library)))
        await client.start_server()
        try:
            response = await client.post("/api/library/storage/clear", json={})
            assert response.status == 200
            assert vault.resolve(digest) is not None
        finally:
            await client.close()

    run_scenario(scenario())


def test_cleanup_policy_cancellation_survives_a_disconnected_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_server.cleanup import (
        POLICY_KEY,
        POLICY_WAKE_KEY,
        CleanupPolicy,
        maintain_cleanup_policy,
    )
    from dinkster_server.library import LIBRARY_KEY

    async def scenario() -> None:
        entered, release = asyncio.Event(), Event()
        loop = asyncio.get_running_loop()
        with (
            LibraryClient(tmp_path / "helper") as helper,
            closing(LibraryStore(tmp_path / "store")) as store,
        ):
            policy = CleanupPolicy(helper)
            read_limit = policy.cleanup_limit

            def blocked_limit(*, observe: bool = True) -> int | None:
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5), "cleanup operation was not released"
                return read_limit(observe=observe)

            monkeypatch.setattr(policy, "cleanup_limit", blocked_limit)
            app = web.Application()
            app[LIBRARY_KEY] = ServerLibrary(
                AssetVault(tmp_path / "vault"), store, cleanup_policy=policy
            )
            app[POLICY_KEY] = {}
            app[POLICY_WAKE_KEY] = asyncio.Event()
            app[POLICY_WAKE_KEY].set()
            task = asyncio.create_task(maintain_cleanup_policy(app))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                os.kill(helper.pid, signal.SIGTERM)
                helper.close()
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done(), "the cleanup operation still owns its resources"
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(task), timeout=5)
            finally:
                release.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    run_scenario(scenario())
