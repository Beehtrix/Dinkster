"""Asset distribution: bytes move by identity (DESIGN 3.12).

The vault ingests streams and lands files only when they hash to the
digest the caller already knew; provenance records are leads, never
authorities; fetch tries candidates conservatively; and a peer instance's
/assets endpoints are just more candidates. A wrong or malicious source
can waste bandwidth - it can never plant wrong bytes.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from dinkster_assets import (
    AssetError,
    AssetVault,
    FetchingResolver,
    LibraryStore,
    LocalAssetLibrary,
    ProvenanceRecord,
    ProvenanceStore,
    digest_bytes,
    fetch_asset,
)
from dinkster_library import LibraryClient
from dinkster_server import ServerLibrary, create_app
from test_server import SCHEMAS, make_engine

from tests.async_scenarios import run_scenario

MODEL_BYTES = b"pretend this is a 7 GB checkpoint" * 64
MODEL_DIGEST = digest_bytes(MODEL_BYTES)


# --- vault: verifying, atomic, idempotent ------------------------------------


def test_vault_streaming_ingest_and_resolve(tmp_path: Path) -> None:
    vault = AssetVault(tmp_path / "vault")
    with vault.writer(MODEL_DIGEST) as writer:
        for offset in range(0, len(MODEL_BYTES), 100):
            writer.write(MODEL_BYTES[offset : offset + 100])
        path = writer.commit()
    assert path.read_bytes() == MODEL_BYTES
    assert vault.resolve(MODEL_DIGEST) == path
    assert vault.has(MODEL_DIGEST)
    assert vault.digests() == [MODEL_DIGEST]


def test_vault_delete_unlinks_derived_siblings(tmp_path: Path) -> None:
    vault = AssetVault(tmp_path / "vault")
    with vault.writer(MODEL_DIGEST) as writer:
        writer.write(MODEL_BYTES)
        path = writer.commit()
    sidecar = path.parent / f"{path.name}.0123456789abcdef.dinkster.safetensors"
    sidecar.write_bytes(b"derived")
    unrelated = path.parent / f"other.{path.name}.dinkster.safetensors"
    unrelated.write_bytes(b"keep")

    assert vault.delete(MODEL_DIGEST) is True
    assert not path.exists()
    assert not sidecar.exists()
    assert unrelated.exists()


def test_vault_refuses_bytes_that_do_not_verify(tmp_path: Path) -> None:
    vault = AssetVault(tmp_path / "vault")
    with pytest.raises(AssetError, match="did not verify"):
        with vault.writer(MODEL_DIGEST) as writer:
            writer.write(b"not the model at all")
            writer.commit()
    assert vault.resolve(MODEL_DIGEST) is None
    assert not list(vault.root.rglob("*.ingest-*"))  # rollback left nothing


def test_vault_abandoned_writer_leaves_nothing(tmp_path: Path) -> None:
    vault = AssetVault(tmp_path / "vault")
    with pytest.raises(RuntimeError, match="download died"):
        with vault.writer(MODEL_DIGEST) as writer:
            writer.write(MODEL_BYTES[:100])
            raise RuntimeError("download died")
    assert vault.resolve(MODEL_DIGEST) is None
    assert not [p for p in vault.root.rglob("*") if p.is_file()]


def test_vault_temp_files_are_ignored_by_library_scans(tmp_path: Path) -> None:
    """A partial ingest must never be cataloged as an asset - the ignore
    rule that protects the index file protects downloads too."""
    root = tmp_path / "shared-folder"
    root.mkdir()
    (root / "real.safetensors").write_bytes(b"real model")
    vault = AssetVault(root)
    writer = vault.writer(MODEL_DIGEST)  # left open: a download in flight
    writer.write(MODEL_BYTES[:100])
    library = LocalAssetLibrary(root)
    assert library.scan() == 1  # only the real file; dot-temp invisible
    writer._discard()  # noqa: SLF001 - test cleanup


# --- provenance: leads, additive, persistent ----------------------------------


def test_provenance_store_merges_and_persists(tmp_path: Path) -> None:
    with LibraryClient(tmp_path / "library") as helper:
        store = ProvenanceStore(helper)
        store.add(
            ProvenanceRecord(
                digest=MODEL_DIGEST,
                sources=("https://hub.example/model.safetensors",),
                license="apache-2.0",
            )
        )
        merged = store.add(
            ProvenanceRecord(
                digest=MODEL_DIGEST,
                sources=(
                    "https://mirror.example/model.safetensors",
                    "https://hub.example/model.safetensors",  # duplicate: unioned away
                ),
                note="community mirror added",
            )
        )
        assert merged.sources == (
            "https://hub.example/model.safetensors",
            "https://mirror.example/model.safetensors",
        )
        assert merged.license == "apache-2.0"  # earlier scalar survives the merge

    with LibraryClient(tmp_path / "library") as helper:
        reloaded = ProvenanceStore(helper)
        assert reloaded.sources(MODEL_DIGEST) == merged.sources
        assert reloaded.get(MODEL_DIGEST) is not None
        assert reloaded.get(MODEL_DIGEST).note == "community mirror added"  # type: ignore[union-attr]


# --- fetch: digest is the only authority --------------------------------------


def make_asset_app(assets: dict[str, bytes]) -> web.Application:
    """A plain HTTP host for asset bytes: a hub, a mirror, whatever."""

    async def serve(request: web.Request) -> web.Response:
        data = assets.get(request.match_info["name"])
        if data is None:
            return web.Response(status=404)
        return web.Response(body=data)

    app = web.Application()
    app.router.add_get("/files/{name}", serve)
    return app


def test_fetch_verifies_and_falls_through_mirrors(tmp_path: Path) -> None:
    async def scenario() -> None:
        server = TestServer(make_asset_app({"good": MODEL_BYTES, "lying": b"wrong bytes entirely"}))
        await server.start_server()
        try:
            vault = AssetVault(tmp_path / "vault")
            urls = [
                "file:///etc/passwd",  # non-http lead: skipped, never opened
                str(server.make_url("/files/missing")),  # 404: next
                str(server.make_url("/files/lying")),  # fails verification: next
                str(server.make_url("/files/good")),
            ]
            path = await asyncio.to_thread(fetch_asset, MODEL_DIGEST, urls, vault)
            assert path is not None and path.read_bytes() == MODEL_BYTES
            # Held identities never touch the network again.
            again = await asyncio.to_thread(
                fetch_asset, MODEL_DIGEST, ["http://nowhere.invalid/x"], vault
            )
            assert again == path
        finally:
            await server.close()

    run_scenario(scenario())


def test_fetch_every_candidate_failing_is_none(tmp_path: Path) -> None:
    vault = AssetVault(tmp_path / "vault")
    assert fetch_asset(MODEL_DIGEST, [], vault) is None
    assert fetch_asset(MODEL_DIGEST, ["file:///etc/passwd"], vault) is None
    assert vault.digests() == []


# --- instance endpoints + HTTP acquisition ------------------------------------


def test_asset_endpoints_and_http_fetch(tmp_path: Path) -> None:
    """Instance A holds a model; instance B resolves it by digest through
    the verified HTTP fetch path and afterwards serves it locally."""

    async def scenario() -> None:
        vault_a = AssetVault(tmp_path / "a")
        with vault_a.writer(MODEL_DIGEST) as writer:
            writer.write(MODEL_BYTES)
            writer.commit()
        library = ServerLibrary(vault_a, LibraryStore(tmp_path / "a.sqlite"))
        library.store.grant_asset("local", MODEL_DIGEST, MODEL_BYTES)
        server = TestServer(create_app(make_engine, SCHEMAS, asset_export=vault_a, library=library))
        await server.start_server()
        try:
            async with aiohttp.ClientSession() as http:
                bad = await http.get(server.make_url("/assets/not-a-digest"))
                assert bad.status == 400
                missing = await http.get(server.make_url(f"/assets/blake3:{'0' * 64}"))
                assert missing.status == 404

            vault_b = AssetVault(tmp_path / "b")
            endpoint = str(server.make_url("")).rstrip("/")
            resolver = FetchingResolver(vault_b, lambda digest: [f"{endpoint}/assets/{digest}"])
            path = await asyncio.to_thread(resolver.resolve, MODEL_DIGEST)
            assert path is not None and path.read_bytes() == MODEL_BYTES
            assert vault_b.has(MODEL_DIGEST)  # promoted: held locally now
        finally:
            await server.close()
        # The peer is gone; B still resolves from its own vault.
        assert vault_b.resolve(MODEL_DIGEST) is not None

    run_scenario(scenario())


# --- the node-facing path: AssetRef.local_path() through the chain ------------
