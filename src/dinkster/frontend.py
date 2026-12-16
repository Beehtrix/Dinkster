"""Serve the browser application from the engine's public origin."""

from __future__ import annotations

import asyncio
import importlib.resources
import mimetypes
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import cast
from urllib.parse import urlparse

import aiohttp
from aiohttp import WSMsgType, web
from aiohttp.abc import AbstractStreamWriter
from dinkster_store.http_endpoints import install_fallback
from yarl import URL

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)


def discover_frontend_bundle() -> Path | None:
    """Find the installed release bundle or a sibling development build."""
    try:
        released = Path(str(importlib.resources.files("dinkster_frontend").joinpath("static")))
    except ModuleNotFoundError:
        pass
    else:
        if (released / "index.html").is_file():
            return released

    packaged = importlib.resources.files("dinkster").joinpath("frontend_bundle", "static")
    packaged_path = Path(str(packaged))
    if (packaged_path / "index.html").is_file():
        return packaged_path

    repository = Path(__file__).resolve().parents[2]
    sibling = repository.parent / "Dinkster-Frontend" / "packages" / "app" / "dist"
    return sibling if (sibling / "index.html").is_file() else None


def _safe_asset(root: Path, request_path: str) -> Path:
    candidate = (root / request_path.lstrip("/")).resolve()
    if not candidate.is_relative_to(root):
        raise web.HTTPForbidden()
    return candidate if candidate.is_file() else root / "index.html"


def _forward_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        name: value
        for name, value in headers.items()
        if name.lower() not in _HOP_BY_HOP and name.lower() not in {"host", "content-length"}
    }


async def _proxy_websocket(
    request: web.Request, session: aiohttp.ClientSession, target: str
) -> web.WebSocketResponse:
    protocols = tuple(
        value.strip()
        for value in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
        if value.strip()
    )
    async with session.ws_connect(
        target,
        protocols=protocols,
        headers=_forward_headers(request.headers),
    ) as vite:
        browser = web.WebSocketResponse(protocols=(vite.protocol,) if vite.protocol else ())
        await browser.prepare(request)

        async def browser_to_vite() -> None:
            async for message in browser:
                if message.type == WSMsgType.TEXT:
                    await vite.send_str(message.data)
                elif message.type == WSMsgType.BINARY:
                    await vite.send_bytes(message.data)
                elif message.type == WSMsgType.CLOSE:
                    await vite.close()

        async def vite_to_browser() -> None:
            async for message in vite:
                if message.type == WSMsgType.TEXT:
                    await browser.send_str(message.data)
                elif message.type == WSMsgType.BINARY:
                    await browser.send_bytes(message.data)
                elif message.type == WSMsgType.CLOSE:
                    await browser.close()

        pumps = (
            asyncio.create_task(browser_to_vite()),
            asyncio.create_task(vite_to_browser()),
        )
        try:
            await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for pump in pumps:
                pump.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
    await browser.close()
    return browser


class _FrontendFileResponse(web.FileResponse):
    async def prepare(self, request: web.BaseRequest) -> AbstractStreamWriter | None:
        # FileResponse's sibling selection ignores encoding weights and the managed policy.
        headers = request.headers.copy()
        headers.popall("Accept-Encoding", None)
        return await super().prepare(request.clone(headers=headers))


def install_frontend(
    app: web.Application,
    *,
    bundle: Path | None = None,
    development_url: str | None = None,
) -> None:
    """Install the final catch-all route for a static bundle or Vite proxy."""
    if (bundle is None) == (development_url is None):
        raise ValueError("configure exactly one frontend source")

    async def missing_api(_request: web.Request) -> web.StreamResponse:
        raise web.HTTPNotFound()

    # Owned API routes precede these fallbacks; neither frontend source owns API misses.
    install_fallback(app, missing_api, "/api")

    if development_url is not None:
        parsed = urlparse(development_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("frontend development URL must be an http(s) origin")
        base = development_url.rstrip("/") + "/"
        session_key = web.AppKey("frontend_proxy_session", aiohttp.ClientSession)

        async def proxy_context(_: web.Application) -> AsyncIterator[None]:
            async def check_redirect(
                _session: aiohttp.ClientSession,
                _context: object,
                parameters: aiohttp.TraceRequestRedirectParams,
            ) -> None:
                location = parameters.response.headers.get(
                    "Location"
                ) or parameters.response.headers.get("URI")
                try:
                    destination = parameters.response.url.join(URL(location or ""))
                    if destination.user is None and destination.origin() == URL(base).origin():
                        return
                except ValueError:
                    pass
                parameters.response.close()
                raise web.HTTPBadGateway(text="frontend redirect leaves the approved origin")

            trace = aiohttp.TraceConfig()
            trace.on_request_redirect.append(check_redirect)
            session = aiohttp.ClientSession(
                trace_configs=[trace], auto_decompress=False, skip_auto_headers={"Accept-Encoding"}
            )
            app[session_key] = session
            try:
                yield
            finally:
                await session.close()

        async def proxy(request: web.Request) -> web.StreamResponse:
            target = base + request.path_qs.lstrip("/")
            if request.headers.get("Upgrade", "").lower() == "websocket":
                return await _proxy_websocket(request, app[session_key], target)
            body = await request.read()
            async with app[session_key].request(
                request.method,
                target,
                headers=_forward_headers(request.headers),
                data=body,
                allow_redirects=False,
            ) as response:
                return web.Response(
                    status=response.status,
                    headers=_forward_headers(response.headers),
                    body=await response.read(),
                )

        app.cleanup_ctx.append(proxy_context)
        install_fallback(app, proxy)
        return

    root = cast("Path", bundle).resolve()
    if not (root / "index.html").is_file():
        raise ValueError(f"frontend bundle has no index.html: {root}")

    async def static(request: web.Request) -> web.StreamResponse:
        if request.method not in {"GET", "HEAD"}:
            raise web.HTTPNotFound()
        asset = _safe_asset(root, request.match_info["tail"])
        content_type = (
            "text/javascript"
            if asset.suffix.lower() in {".js", ".mjs"}
            else mimetypes.guess_type(asset.name)[0]
        )
        return _FrontendFileResponse(
            asset, headers={"Content-Type": content_type or "application/octet-stream"}
        )

    install_fallback(app, static)
