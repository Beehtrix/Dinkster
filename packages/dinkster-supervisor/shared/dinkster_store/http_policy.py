"""HTTP response policy shared by the public host and private engine."""

from __future__ import annotations

import asyncio
import ipaddress
from collections.abc import Awaitable, Callable

from aiohttp import web
from aiohttp.abc import AbstractStreamWriter
from aiohttp.web_response import ContentCoding


class FrontendFileResponse(web.FileResponse):
    async def prepare(self, request: web.BaseRequest) -> AbstractStreamWriter | None:
        # FileResponse's sibling selection ignores encoding weights and the managed policy.
        headers = request.headers.copy()
        headers.popall("Accept-Encoding", None)
        return await super().prepare(request.clone(headers=headers))

    async def _do_start_compression(self, coding: ContentCoding) -> None:
        # FileResponse resolves validators after middleware negotiates gzip. On a 304
        # even an empty gzip stream would precede the next keep-alive response.
        if self.status == 304:
            self.headers["Content-Encoding"] = coding.value
        elif self.status == 200:
            await super()._do_start_compression(coding)


async def while_connected[T](request: web.Request, operation: Awaitable[T]) -> T:
    """Cancel a read on disconnect, including while it waits for response headers."""
    reader = asyncio.current_task()
    assert reader is not None

    async def watch() -> None:
        while True:
            if request.transport is None or request.transport.is_closing():
                reader.cancel()
                return
            await asyncio.sleep(0.05)

    watcher = asyncio.create_task(watch())
    try:
        return await operation
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


def authority_hostname(authority: str) -> str | None:
    if not authority or authority != authority.strip():
        return None
    if authority.startswith("["):
        closing = authority.find("]")
        if closing < 0:
            return None
        hostname = authority[1:closing]
        suffix = authority[closing + 1 :]
        if suffix and (not suffix.startswith(":") or not suffix[1:].isdigit()):
            return None
    else:
        if authority.count(":") > 1:
            return None
        hostname, separator, port = authority.partition(":")
        if separator and not port.isdigit():
            return None
    if not hostname or any(character.isspace() or character in "/\\@?#" for character in hostname):
        return None
    hostname = hostname.rstrip(".").lower()
    try:
        return str(ipaddress.ip_address(hostname))
    except ValueError:
        return hostname


def cors_origin(request: web.Request, allowed: frozenset[str]) -> str | None:
    origin = request.headers.get("Origin")
    if origin is None or not allowed:
        return None
    if "*" in allowed:
        return "*"
    return origin if origin in allowed else None


def install_cors(app: web.Application, allowed: frozenset[str], *, expose_headers: str) -> None:
    """Answer preflights before routing and stamp ordinary or streamed responses."""
    if not allowed:
        return

    @web.middleware
    async def preflight(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if request.method == "OPTIONS" and "Access-Control-Request-Method" in request.headers:
            origin = cors_origin(request, allowed)
            if origin is not None:
                headers = {
                    "Access-Control-Allow-Origin": origin,
                    "Access-Control-Allow-Methods": request.headers[
                        "Access-Control-Request-Method"
                    ],
                    "Access-Control-Max-Age": "600",
                }
                requested = request.headers.get("Access-Control-Request-Headers")
                if requested:
                    headers["Access-Control-Allow-Headers"] = requested
                if origin != "*":
                    headers["Vary"] = "Origin"
                return web.Response(status=204, headers=headers)
        return await handler(request)

    async def stamp(request: web.Request, response: web.StreamResponse) -> None:
        origin = cors_origin(request, allowed)
        if origin is None:
            return
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Expose-Headers"] = expose_headers
        if origin != "*" and not any(
            "origin" in value.lower() for value in response.headers.getall("Vary", [])
        ):
            response.headers.add("Vary", "Origin")

    app.middlewares.append(preflight)
    app.on_response_prepare.append(stamp)


def install_runtime_network_policy(app: web.Application, *, offline: bool) -> None:
    async def stamp(request: web.Request, response: web.StreamResponse) -> None:
        response.headers["X-Dinkster-Runtime-Network"] = "offline" if offline else "online"
        if offline:
            websocket_origin = f"{'wss' if request.secure else 'ws'}://{request.host}"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self' data: blob:; "
                f"connect-src 'self' {websocket_origin} http://127.0.0.1:*/prove; "
                "script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; "
                "style-src 'self' 'unsafe-inline'; "
                "worker-src 'self' blob:; frame-src 'self'; "
                "object-src 'none'; base-uri 'self'; form-action 'self'"
            )

    app.on_response_prepare.append(stamp)


def install_response_compression(app: web.Application) -> None:
    """Negotiate gzip without changing streaming protocols or binary payloads."""

    @web.middleware
    async def compress(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        response = await handler(request)
        if (
            response.prepared
            or not isinstance(response, (web.Response, web.FileResponse))
            or request.method not in {"GET", "HEAD"}
            or response.status != 200
            or "Range" in request.headers
            or "Content-Encoding" in response.headers
            or "no-transform" in response.headers.get("Cache-Control", "").lower()
            or response.content_type == "text/event-stream"
        ):
            return response
        media_type = response.content_type
        if not (
            media_type.startswith("text/")
            or media_type in {"application/json", "application/javascript", "application/xml"}
            or media_type.endswith(("+json", "+xml"))
        ):
            return response
        if isinstance(response, web.FileResponse):
            try:
                # aiohttp exposes no public path or size until FileResponse prepares.
                size = (await asyncio.to_thread(response._path.stat)).st_size  # pyright: ignore[reportPrivateUsage]
            except OSError:
                return response
            if size < 1024:
                return response
        elif not isinstance(response.body, bytes) or len(response.body) < 1024:
            return response
        if not any(
            item.strip().lower() in {"accept-encoding", "*"}
            for value in response.headers.getall("Vary", [])
            for item in value.split(",")
        ):
            response.headers.add("Vary", "Accept-Encoding")
        qualities: dict[str, float] = {}
        for value in request.headers.getall("Accept-Encoding", []):
            for item in value.split(","):
                coding, *parameters = item.lower().strip().split(";")
                quality = 1.0
                for parameter in parameters:
                    name, _, weight = parameter.strip().partition("=")
                    if name == "q":
                        try:
                            quality = float(weight)
                        except ValueError:
                            quality = 0.0
                qualities[coding.strip()] = quality if 0 <= quality <= 1 else 0.0
        gzip_quality = qualities.get("gzip", qualities.get("*", 0.0))
        if gzip_quality > 0 and gzip_quality >= qualities.get("identity", 0.0):
            if request.method == "HEAD":
                response.headers["Content-Encoding"] = "gzip"
            else:
                response.enable_compression(force=ContentCoding.gzip)
        return response

    async def weaken_etag(request: web.Request, response: web.StreamResponse) -> None:
        if response.headers.get("Content-Encoding") == "gzip":
            # HEAD advertises GET's encoding without flushing a gzip body or claiming
            # the uncompressed file length is its encoded length.
            if request.method == "HEAD":
                response.headers.popall("Content-Length", None)
            etag = response.headers.get("ETag")
            if etag and not etag.startswith("W/"):
                response.headers["ETag"] = "W/" + etag

    app.middlewares.append(compress)
    app.on_response_prepare.append(weaken_etag)
