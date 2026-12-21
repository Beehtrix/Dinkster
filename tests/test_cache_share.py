"""The shared remote cache - one instance's computed entries are
another's hits.

Instance A persists cache entries in a DiskCacheStore and serves them over
the cache-sharing endpoints (read-only pull). Instance B composes a
PeerCacheStore behind its local layers: a peer hit is verified against its
digests, rehydrated through the same wire code a disk hit uses, promoted
onto B's local layers, and keys identically because fingerprints travel
verbatim (hazard H4). Every failure - miss, tamper, malformed digest - is
conservative: a miss, never a corrupt Value.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from dinkster_caches import DiskCacheStore, LayeredCache, MemoryLRUCache
from dinkster_engine import Engine
from dinkster_inference_wire.media_wire import register_media_types
from dinkster_schema import build_schemas
from dinkster_server import PeerCacheStore, create_app
from dinkster_values import IMAGE_TYPE, TypeRegistry, register_core_types
from scaffold_nodes import SCAFFOLD_NODES, register_scaffold_types
from test_cas import PoisonWorker
from test_engine import InProcessWorkerFactory, image_graph
from test_server import SCHEMAS, make_engine

from tests.async_scenarios import run_scenario


def make_registry() -> TypeRegistry:
    registry = TypeRegistry()
    register_core_types(registry)
    register_scaffold_types(registry)
    return registry


async def serve_cache(store: DiskCacheStore) -> TestServer:
    """A live instance A: real app, its disk store exported."""
    server = TestServer(create_app(make_engine, SCHEMAS, cache_export=store))
    await server.start_server()
    return server


def test_cache_endpoints(tmp_path: Path) -> None:
    async def scenario() -> None:
        registry = make_registry()
        store = DiskCacheStore(tmp_path, registry)
        await store.put("known-key", {"out": registry.wrap("INT", 5)})
        server = await serve_cache(store)
        try:
            async with aiohttp.ClientSession() as http:
                resp = await http.get(server.make_url("/cache/entry/known-key"))
                assert resp.status == 200
                manifest = await resp.json()
                assert manifest["key"] == "known-key"
                digest = manifest["outputs"]["out"]["digest"]

                resp = await http.get(server.make_url("/cache/entry/unknown"))
                assert resp.status == 404

                resp = await http.get(server.make_url(f"/cache/cas/{digest}"))
                assert resp.status == 200
                assert (await resp.read()) == b"json:5"

                resp = await http.get(server.make_url("/cache/cas/not-a-digest"))
                assert resp.status == 400

                resp = await http.get(server.make_url("/cache/cas/blake3:" + "0" * 64))
                assert resp.status == 404
        finally:
            await server.close()

    run_scenario(scenario())


def test_endpoints_absent_without_export() -> None:
    async def scenario() -> None:
        server = TestServer(create_app(make_engine, SCHEMAS))
        await server.start_server()
        try:
            async with aiohttp.ClientSession() as http:
                resp = await http.get(server.make_url("/cache/entry/x"))
                assert resp.status == 404  # route not registered
        finally:
            await server.close()

    run_scenario(scenario())


class TamperingExport:
    """A peer whose blob bytes do not match their digests."""

    def __init__(self, inner: DiskCacheStore) -> None:
        self._inner = inner

    async def entry_wire(self, key: str) -> Mapping[str, Any] | None:
        return await self._inner.entry_wire(key)

    async def blob(self, digest: str) -> bytes | None:
        data = await self._inner.blob(digest)
        return None if data is None else data + b"!"


def test_peer_cache_store_rejects_tampered_bytes(tmp_path: Path) -> None:
    """Bytes from the wire are only trusted to be what they claim: a blob
    that does not hash to its manifest digest is a miss, never a Value."""

    async def scenario() -> None:
        registry = make_registry()
        store = DiskCacheStore(tmp_path, registry)
        await store.put("key", {"out": registry.wrap("INT", 5)})
        server = TestServer(create_app(make_engine, SCHEMAS, cache_export=TamperingExport(store)))
        await server.start_server()
        try:
            async with PeerCacheStore(str(server.make_url("")), make_registry()) as peer:
                assert await peer.get("key") is None
                assert peer.misses == 1
        finally:
            await server.close()

    run_scenario(scenario())


def test_peer_down_is_a_miss() -> None:
    async def scenario() -> None:
        async with PeerCacheStore(
            "http://127.0.0.1:9", make_registry(), request_timeout=2.0
        ) as peer:
            assert await peer.get("any-key") is None  # conservative, no raise

    run_scenario(scenario())


@pytest.mark.parametrize("chunked", [False, True], ids=["content-length", "chunked"])
@pytest.mark.parametrize(
    "case",
    [
        "hit",
        "aggregate_limit",
        "wrong_key",
        "manifest_limit",
        "manifest_truncated",
        "manifest_extra",
        "manifest_timeout",
        "blob_limit",
        "blob_truncated",
        "blob_extra",
        "blob_digest",
        "blob_timeout",
    ],
)
def test_peer_cache_streamed_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunked: bool, case: str
) -> None:
    import numpy as np
    from dinkster_server import cache_client

    async def scenario() -> None:
        registry = TypeRegistry()
        register_media_types(registry)
        pixels = np.arange(128 * 256 * 3, dtype=np.float32).reshape(1, 128, 256, 3)
        value = registry.wrap(IMAGE_TYPE, pixels)
        store = DiskCacheStore(tmp_path, registry)
        await store.put("key", {"image": value})
        manifest = await store.entry_wire("key")
        assert manifest is not None
        blob_size = manifest["outputs"]["image"]["size"]
        if case == "aggregate_limit":
            manifest["outputs"]["another"] = manifest["outputs"]["image"]
        if case == "wrong_key":
            manifest = {**manifest, "key": "other"}
        manifest_limit = 8192
        monkeypatch.setattr(cache_client, "_MAX_MANIFEST_BYTES", manifest_limit)
        first_read = asyncio.Event()
        finished = asyncio.Event()
        original_read = aiohttp.StreamReader.read

        async def read(content: aiohttp.StreamReader, n: int = -1) -> bytes:
            data = await original_read(content, n)
            if data:
                first_read.set()
            return data

        monkeypatch.setattr(aiohttp.StreamReader, "read", read)

        @web.middleware
        async def fragment(request: web.Request, handler: Any) -> web.StreamResponse:
            response = await handler(request)
            is_manifest = "/entry/" in request.path
            body = (
                json.dumps(manifest).encode().ljust(manifest_limit, b" ")
                if is_manifest
                else bytes(response.body)
            )
            target = case.startswith("manifest_" if is_manifest else "blob_")
            declared_size = len(body)
            if target:
                if case == "manifest_extra":
                    body = json.dumps(manifest).encode() + b"!"
                elif case.endswith("limit") or case.endswith("extra"):
                    body += b"!"
                elif case.endswith("truncated"):
                    body = body.rstrip()[:-1] if is_manifest else body[:-1]
                elif case.endswith("digest"):
                    body = body[:-1] + bytes([body[-1] ^ 1])
            stream = web.StreamResponse()
            if not chunked:
                stream.content_length = declared_size if target else len(body)
                if target and case.endswith(("limit", "extra")):
                    stream.content_length = len(body)
            await stream.prepare(request)
            first_read.clear()
            await stream.write(body[:1])
            # The second write cannot coalesce with the client's first read.
            await first_read.wait()
            if target and case.endswith("timeout"):
                await finished.wait()
                return stream
            await stream.write(body[1:])
            if target and case.endswith("limit"):
                # A limit breach must return without waiting for EOF or timeout.
                await finished.wait()
            elif target and case.endswith("truncated") and not chunked:
                assert request.transport is not None
                request.transport.close()
            else:
                await stream.write_eof()
            return stream

        app = create_app(make_engine, SCHEMAS, cache_export=store)
        app.middlewares.append(fragment)
        server = TestServer(app)
        await server.start_server()
        try:
            async with PeerCacheStore(
                str(server.make_url("")),
                registry,
                max_blob_bytes=blob_size,
                request_timeout=0.1 if case.endswith("timeout") else 30,
            ) as peer:
                result = await asyncio.wait_for(peer.get("key"), timeout=5)
                if case == "hit":
                    assert result is not None
                    assert result["image"].fingerprint == value.fingerprint
                    np.testing.assert_array_equal(result["image"].resolve(), pixels)
                    assert (peer.hits, peer.misses) == (1, 0)
                else:
                    assert result is None
                    assert (peer.hits, peer.misses) == (0, 1)
        finally:
            finished.set()
            first_read.set()
            await server.close()

    run_scenario(scenario())


def test_second_instance_hits_shared_cache(tmp_path: Path) -> None:
    """The demo that matters: instance A runs the graph; instance B - a
    different process's worth of state, a worker that cannot execute at all
    - runs the same graph entirely from A's cache, and the entry it pulled
    is promoted onto B's local layers so the network is crossed once."""

    async def scenario() -> None:
        schemas = build_schemas(SCAFFOLD_NODES)

        # Instance A computes and persists.
        registry_a = make_registry()
        store_a = DiskCacheStore(tmp_path / "a", registry_a)
        engine_a = Engine(
            schemas=schemas,
            registry=registry_a,
            worker=InProcessWorkerFactory(registry_a),
            cache=store_a,
        )
        result_a = await engine_a.run(image_graph(), ["s"])
        assert set(result_a.executed) == {"g", "i", "b", "s"}

        server = await serve_cache(store_a)
        try:
            # Instance B: fresh registry, local layers, A as the last resort.
            registry_b = make_registry()
            memory_b = MemoryLRUCache()
            disk_b = DiskCacheStore(tmp_path / "b", registry_b)
            peer = PeerCacheStore(str(server.make_url("")), registry_b)
            engine_b = Engine(
                schemas=schemas,
                registry=registry_b,
                worker=PoisonWorker(),
                cache=LayeredCache(memory_b, disk_b, peer),
            )
            try:
                result_b = await engine_b.run(image_graph(), ["s"])
                assert result_b.executed == ()
                assert set(result_b.cached) == {"g", "i", "b", "s"}
                assert result_b.outputs["s"]["mean"].resolve() == pytest.approx(0.5)
                assert peer.hits == 4

                # Promotion: the second run never leaves this process.
                again = await engine_b.run(image_graph(), ["s"])
                assert set(again.cached) == {"g", "i", "b", "s"}
                assert peer.hits == 4  # unchanged - local layers answered
            finally:
                await peer.close()
        finally:
            await server.close()

    run_scenario(scenario())
