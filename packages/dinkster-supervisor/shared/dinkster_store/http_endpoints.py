"""Declared HTTP endpoints: the one way to add a route to the engine or the supervisor.

An area module declares its routes on a ``Routes`` group; ``install_routes``
registers them. A group belongs to the listener whose root list names it:
the engine's ``dinkster_server.routes.ENGINE_ROUTES`` or the supervisor's
``dinkster_supervisor.routes.SUPERVISOR_ROUTES``. The route catalog records
that listener with each route. A declaration owns the method and path template, the
audience that calls it, the capability the auth middleware enforces, and
dataclass models for path parameters, query, and JSON body. The seam decodes
those models before the handler runs, so handlers never read
``match_info``, ``request.query``, or the body themselves.

Decoding rules, shared by path, query, and body:

- Wire names are the camelCase form of the dataclass field names, and a path
  template's ``{placeholders}`` are exactly the path model's wire names.
- Field types are ``str``, ``int`` (never bool), ``float`` (int accepted),
  ``bool``, dataclasses, lists of these, or one of those ``| None``. ``JsonBody``
  fields carry domain-defined JSON values without imposing a schema. Query values are
  strings; a query bool is ``1``/``true`` or ``0``/``false``.
- Unknown body and query fields are ignored by default so peers on different
  versions can talk. A route with ``strict=True`` rejects undeclared fields
  and repeated scalar query fields, including queries without a model.
  A strict route without a body model rejects a non-empty body.
- Absent or null optional fields take their default. Domain rules belong in
  the model's ``__post_init__``; a ``ValueError`` there answers 400.
- Query ``list[str]`` fields preserve repeated values, including empty strings,
  so domain handlers can validate cardinality without reading the request.
- ``field(metadata={"required": True})`` requires a key to be present even
  when its value may be null, such as a secret's explicit delete value.
- ``field(metadata={"reject_null": True})`` distinguishes an omitted default
  from an explicit null that the route's contract refuses.
- ``field(metadata={"single": True})`` refuses a repeated scalar query field
  even when other query fields remain tolerant.
- A query-only ``dict[str, list[str]]`` field marked ``query_extra`` captures
  undeclared selectors, including repeated values. Registry-defined rendition
  parameters use this field so their domain decoder can reject ambiguous input.
- A body larger than the route's limit, ``DEFAULT_BODY_LIMIT`` unless the
  route declares ``body_limit``, answers 413. The catalog records the limit
  as ``bodyLimit`` on every route that takes a body. Named policies also
  record ``bodyLimitPolicy``; ``set_body_limits`` overrides their
  effective bytes without changing the catalog's default.
- ``StreamBody`` passes the incoming byte stream directly, without buffering,
  cloning the request, or applying JSON limits. Its consumer retains its byte,
  time, and concurrency policies. The catalog states ``bodyFormat: stream``
  and ``bodyLimit: null``; a JSON body policy cannot be attached to a stream.
- ``Routes.options`` declares a preflight on its actual listener, with the
  same decoding, guard, and error rules as other methods.
- ``body_decoder`` reuses a versioned domain codec to construct the declared
  dataclass after the seam parses bounded JSON. Codec ValueErrors answer 400.
- ``path_config`` names a host-configured fixed path. ``install_routes(paths=...)``
  binds it without changing its declaration's capability or decoding rules.
  The catalog records both the default path and its configuration key.
- A WebSocket route that a browser opens with a single-use ticket in its
  ``ticket`` query declares ``socket_ticket=True``; the catalog records it as
  ``socketTicket``, and only those routes redeem a ticket.
- A route only a person may call, never an agent whatever its switches,
  declares ``person_only=True``; the catalog records it as ``personOnly``.
- ``field(metadata={"wire_name": "pack_id"})`` preserves an existing wire
  name instead of camel-casing it. ``allow_head=False`` keeps GET-only pack
  handlers from acquiring HEAD dispatch. ``require_json=True`` refuses other
  media types before decoding. Both policies are recorded in the catalog.
- ``pack_surface`` identifies snapshot-selected extension dispatch for a front
  door: lookups and functions resolve the body's nodeType to its owning pack;
  routes resolve pack_id/route_id; frontend modules resolve pack_id/entry_id
  and digest without starting a worker. These are not arbitrary HTTP proxies.
  The pack's domain schema still validates the seam-decoded JSON value.
  ``response_format`` describes non-JSON success streams or module bytes.

Programmatic errors produced by the seam or raised by a handler default to::

    {"error": "<kebab-code>", "message": "<sentence>", ...code-specific fields}

which is also the shape the auth middleware answers in. Handlers raise
``EndpointError``; a handler may still return any response for a successful
or domain answer, including a browser-facing refusal page. Errors can preserve
response headers, such as ``no-store``.
Shared guards that raise HTTP errors cross this same boundary: an existing
kebab-case code survives, while sentence-valued errors become ``message``.
An external compatibility route may declare ``error_envelope="openai"``;
the same engine codes then serialize as nested OpenAI errors with snake-case
codes and status-derived types. Successful streams and WebSocket responses
pass through unchanged.

``endpoint_for(request)`` gives any middleware the declaration behind the
matched route, so per-principal access, quotas, and metering hook every
declared route in one place. The engine's auth middleware and the
supervisor's gate middleware enforce ``capability`` this way.

``install_fallback`` answers every path under a prefix that no declared route
claims, such as a proxy to the engine or a reserved namespace's 404. A
fallback forwards or refuses; it declares no route and stays out of the
catalog.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import types
import typing
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from http import HTTPStatus
from typing import Any, Literal, cast, get_args, get_origin

from aiohttp import StreamReader, web
from aiohttp.web_urldispatcher import ResourceRoute
from multidict import MultiMapping

Audience = Literal["frontend", "peer", "operator", "supervisor", "worker", "external"]
"""Who calls a route: ``frontend`` is the Dinkster frontend client; ``peer``
is another engine; ``operator`` is a person, script, or Desktop native host
operating this engine; ``supervisor`` is the supervisor process; ``worker``
is a remote worker; ``external`` is a third-party API client or browser
redirect. A route can serve several audiences. Only routes containing
``frontend`` need a frontend client method; the cross-repository check
enforces that."""

Method = Literal["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
Listener = Literal["engine", "supervisor", "local-upload"]
"""The process that answers a route at the address a client holds: the
engine, or the supervisor in front of it (Home, a plain supervisor, a station,
or an ingress), which answers ``/supervisor/*`` and its own routes itself.
``local-upload`` is the private, direct loopback proof listener, never an
engine or supervisor proxy path. Listener identity names a transport role,
not the process hosting it."""
Handler = Callable[..., Awaitable[web.StreamResponse]]
RouteGuard = Callable[[web.Request, Handler], Awaitable[web.StreamResponse]]
ErrorEnvelope = Literal["dinkster", "openai"]
PackSurface = Literal["lookup", "function", "route", "frontend-module"]
ResponseFormat = Literal["json", "ndjson", "javascript"]

_PLACEHOLDER = re.compile(r"\{([^}:]+)(?::[^}]+)?\}")
_CAMEL = re.compile(r"_([a-z0-9])")


@dataclasses.dataclass(frozen=True)
class JsonBody:
    """A whole JSON value whose shape depends on domain input, such as a setting.

    The seam parses JSON; the handler's domain validates ``value``. Ordinary
    fixed-shape bodies use a field dataclass instead.
    """

    value: object


@dataclasses.dataclass(frozen=True)
class StreamBody:
    """The incoming byte stream, without JSON decoding, buffering, or cloning.

    The domain consumer enforces its byte, idle-time, and concurrency limits;
    the seam's JSON body limit does not apply. ``length`` is None for chunked
    requests, whose size must be checked while reading.
    """

    content: StreamReader
    length: int | None


class EndpointError(Exception):
    """An error answer with an engine code, independent of its wire envelope."""

    def __init__(self, status: int, code: str, message: str, **fields: object) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.fields = fields
        self.headers: Mapping[str, str] | None = None

    def payload(self, envelope: ErrorEnvelope = "dinkster") -> dict[str, object]:
        return _ERROR_FORMATTERS[envelope](self)

    def response(self, envelope: ErrorEnvelope = "dinkster") -> web.Response:
        return web.json_response(
            self.payload(envelope),
            status=self.status,
            headers=self.headers,
        )


def _dinkster_error(error: EndpointError) -> dict[str, object]:
    return {"error": error.code, "message": error.message, **error.fields}


_OPENAI_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    429: "rate_limit_error",
    500: "server_error",
}
# Generation's existing missing-model/session contract uses this type on 404.
_OPENAI_ERROR_TYPE_OVERRIDES = {("generation-request-failed", 404): "invalid_request_error"}


def _openai_error(error: EndpointError) -> dict[str, object]:
    error_type = _OPENAI_ERROR_TYPE_OVERRIDES.get(
        (error.code, error.status),
        _OPENAI_ERROR_TYPES.get(
            error.status, _OPENAI_ERROR_TYPES[500 if error.status >= 500 else 400]
        ),
    )
    return {
        "error": {
            "message": error.message,
            "type": error_type,
            "param": None,
            "code": error.code.replace("-", "_"),
            **error.fields,
        }
    }


_ERROR_FORMATTERS: Mapping[ErrorEnvelope, Callable[[EndpointError], dict[str, object]]] = {
    "dinkster": _dinkster_error,
    "openai": _openai_error,
}


@dataclasses.dataclass(frozen=True)
class BodyLimit:
    """A default byte limit, refusal code, and optional operator policy name."""

    size: int
    code: str = "request-entity-too-large"
    name: str = ""


DEFAULT_BODY_LIMIT = BodyLimit(1024 * 1024)
"""The body limit of every declared route that does not declare its own."""

WORKFLOW_BODY_LIMIT = BodyLimit(100 * 1024 * 1024, name="workflow")
"""Whole workflow documents and plans share this operator-configurable policy."""

# Control-sized JSON stays inline; larger text decoding and parsing run off-loop.
_JSON_OFFLOAD_THRESHOLD = DEFAULT_BODY_LIMIT.size


def invalid_request(message: str) -> EndpointError:
    return EndpointError(400, "invalid-request", message)


@dataclasses.dataclass(frozen=True)
class Endpoint:
    area: str
    name: str
    method: Method
    path: str
    audience: frozenset[Audience]
    capability: str | None
    error_headers: Mapping[str, str]
    params: type | None
    query: type | None
    body: type | None
    body_optional: bool
    strict: bool | Literal["query", "body"]
    body_limit: BodyLimit
    handler: Handler
    operator: bool = False
    socket_ticket: bool = False
    person_only: bool = False
    body_decoder: Callable[[object], object] | None = None
    path_config: str | None = None
    error_envelope: ErrorEnvelope = "dinkster"
    allow_head: bool = True
    require_json: bool = False
    pack_surface: PackSurface | None = None
    response_format: ResponseFormat = "json"

    def parameters(self, request: web.Request) -> object:
        """Decode the path model for a guard that pins domain state before the body."""
        return _decode(self.params, request.match_info, strings=True) if self.params else None

    def path_value(self, request: web.Request, field: str) -> str | None:
        """The matched path value of the params model's ``field``, or None when
        the route declares no such field."""
        if self.params is None or field not in {f.name for f in _fields(self.params)}:
            return None
        return request.match_info[
            next(_field_wire(f) for f in _fields(self.params) if f.name == field)
        ]

    def catalog_entry(self, listener: Listener) -> dict[str, object]:
        return {
            "listener": listener,
            "area": self.area,
            "name": _wire(self.name),
            "method": self.method,
            "path": self.path,
            "params": _PLACEHOLDER.findall(self.path),
            "audience": sorted(self.audience),
            "capability": self.capability,
            "operator": self.operator,
            "socketTicket": self.socket_ticket,
            "personOnly": self.person_only,
            "bodyLimit": None if self.body in (None, StreamBody) else self.body_limit.size,
            **({"bodyFormat": "stream"} if self.body is StreamBody else {}),
            **({"bodyLimitPolicy": self.body_limit.name} if self.body_limit.name else {}),
            **({"pathConfig": self.path_config} if self.path_config else {}),
            **({"errorEnvelope": self.error_envelope} if self.error_envelope != "dinkster" else {}),
            **({"allowHead": False} if self.method == "GET" and not self.allow_head else {}),
            **({"contentType": "application/json"} if self.require_json else {}),
            **({"packSurface": self.pack_surface} if self.pack_surface else {}),
            **({"responseFormat": self.response_format} if self.response_format != "json" else {}),
        }


class Routes:
    """One area's declared routes, registered together by ``install_routes``.

    ``capability=None`` declares authenticated-only access. Handlers may
    further restrict ownership. ``error_headers`` preserves area privacy
    policy on both decoding and handler errors. ``body_optional`` decodes an
    absent body as an empty object; a supplied body must still be valid JSON.
    ``strict`` rejects undeclared fields and repeated scalar query fields.
    Set it to ``"query"`` or ``"body"`` to restrict only that input.
    ``operator`` requires the engine's nondelegated human settings authority,
    or an agent its operator owner switched on to operate, after capability
    checks and before decoding. ``person_only`` refuses every agent.
    ``socket_ticket`` lets a GET WebSocket route authenticate with a ticket.
    ``body_limit`` replaces ``DEFAULT_BODY_LIMIT`` for one route: a larger
    body answers 413 with its code and a sentence naming the limit. The
    handler can still read the bytes the seam read, such as to forward them.
    """

    def __init__(self, area: str, *, error_headers: Mapping[str, str] | None = None) -> None:
        self.area = area
        self.error_headers = dict(error_headers or {})
        self._endpoints: list[Endpoint] = []

    def __iter__(self) -> Iterator[Endpoint]:
        return iter(self._endpoints)

    def route(
        self,
        method: Method,
        path: str,
        *,
        audience: Iterable[Audience],
        capability: str | None,
        operator: bool = False,
        socket_ticket: bool = False,
        person_only: bool = False,
        params: type | None = None,
        query: type | None = None,
        body: type | None = None,
        body_optional: bool = False,
        strict: bool | Literal["query", "body"] = False,
        body_limit: BodyLimit = DEFAULT_BODY_LIMIT,
        body_decoder: Callable[[object], object] | None = None,
        path_config: str | None = None,
        error_envelope: ErrorEnvelope = "dinkster",
        allow_head: bool = True,
        require_json: bool = False,
        pack_surface: PackSurface | None = None,
        response_format: ResponseFormat = "json",
    ) -> Callable[[Handler], Handler]:
        def declare(handler: Handler) -> Handler:
            placeholders = _PLACEHOLDER.findall(path)
            declared = [_field_wire(f) for f in _fields(params)] if params is not None else []
            if sorted(placeholders) != sorted(declared):
                raise TypeError(
                    f"{method} {path}: path placeholders {placeholders} "
                    f"must match the params model fields {declared}"
                )
            if body is not None and method == "GET":
                raise TypeError(f"{method} {path}: {method} routes take no body")
            if body_limit is not DEFAULT_BODY_LIMIT and body is None:
                raise TypeError(f"{method} {path}: body_limit needs a body model")
            if body is StreamBody and (body_optional or body_limit is not DEFAULT_BODY_LIMIT):
                raise TypeError(f"{method} {path}: a streaming consumer owns its body policy")
            if require_json and body in (None, StreamBody):
                raise TypeError("require_json needs a JSON body model")
            if body_decoder is not None and (
                body in (None, JsonBody, StreamBody) or not dataclasses.is_dataclass(body)
            ):
                raise TypeError("body_decoder requires a dataclass body model")
            if path_config is not None and (params is not None or placeholders):
                raise TypeError("configured paths must be fixed paths without params")
            if socket_ticket and method != "GET":
                raise TypeError(f"{method} {path}: only a GET WebSocket route takes a ticket")
            for model in (params, query, body):
                if model is not None:
                    if model is body and body_decoder is not None:
                        continue
                    _fields(model)
                    if model is not query and any(
                        field.metadata.get("query_extra") for field in _fields(model)
                    ):
                        raise TypeError("query_extra fields are only supported in query models")
            if params in (JsonBody, StreamBody) or query in (JsonBody, StreamBody):
                raise TypeError("JsonBody and StreamBody are only supported for request bodies")
            endpoint = Endpoint(
                area=self.area,
                name=handler.__name__,
                method=method,
                path=path,
                audience=frozenset(audience),
                capability=capability,
                error_headers=self.error_headers,
                params=params,
                query=query,
                body=body,
                body_optional=body_optional,
                strict=strict,
                body_limit=body_limit,
                handler=handler,
                operator=operator,
                socket_ticket=socket_ticket,
                person_only=person_only,
                body_decoder=body_decoder,
                path_config=path_config,
                error_envelope=error_envelope,
                allow_head=allow_head,
                require_json=require_json,
                pack_surface=pack_surface,
                response_format=response_format,
            )
            if not endpoint.audience:
                raise TypeError(f"{method} {path}: declare at least one audience")
            self._endpoints.append(endpoint)
            return handler

        return declare

    def get(self, path: str, **kwargs: Any) -> Callable[[Handler], Handler]:
        return self.route("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> Callable[[Handler], Handler]:
        return self.route("POST", path, **kwargs)

    def put(self, path: str, **kwargs: Any) -> Callable[[Handler], Handler]:
        return self.route("PUT", path, **kwargs)

    def patch(self, path: str, **kwargs: Any) -> Callable[[Handler], Handler]:
        return self.route("PATCH", path, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> Callable[[Handler], Handler]:
        return self.route("DELETE", path, **kwargs)

    def options(self, path: str, **kwargs: Any) -> Callable[[Handler], Handler]:
        return self.route("OPTIONS", path, **kwargs)


ENDPOINTS_KEY: web.AppKey[dict[tuple[str, str], Endpoint]] = web.AppKey("dinkster_endpoints")
BODY_LIMITS_KEY: web.AppKey[Mapping[str, int]] = web.AppKey("dinkster_body_limits")


def set_body_limits(app: web.Application, limits: Mapping[str, int]) -> None:
    """Configure named body policies for the whole app, independently of groups.

    Overrides are startup configuration, not catalog facts. The catalog always
    records the declaration's default bytes and policy name.
    """
    if any(type(size) is not int or size < 1 for size in limits.values()):
        raise ValueError("body limits must be positive integer byte counts")
    app[BODY_LIMITS_KEY] = dict(limits)


def install_routes(
    app: web.Application,
    routes: Routes,
    *,
    guard: RouteGuard | None = None,
    paths: Mapping[str, str] | None = None,
) -> None:
    """Register a group; a host guard runs before decoding on the limited request.

    A guard may forward a request the host does not own, or catch a host
    selection change. A decoded body remains readable on that same request.
    """
    endpoints = app.setdefault(ENDPOINTS_KEY, {})
    for endpoint in routes:
        if paths is not None and endpoint.path_config is not None:
            path = paths[endpoint.path_config]
            if not path.startswith("/") or "{" in path or "}" in path:
                raise ValueError("configured endpoint paths must be fixed absolute paths")
            endpoint = dataclasses.replace(endpoint, path=path)
        key = (endpoint.method, endpoint.path)
        if key in endpoints:
            raise ValueError(f"{endpoint.method} {endpoint.path} is declared twice")
        endpoints[key] = endpoint
        app.router.add_route(endpoint.method, endpoint.path, _dispatch(endpoint, guard))
        if endpoint.method == "GET" and endpoint.allow_head:
            app.router.add_route("HEAD", endpoint.path, _dispatch(endpoint, guard))


def endpoint_for(request: web.Request) -> Endpoint | None:
    """The declaration behind the request's matched route, if it has one."""
    route = request.match_info.route
    endpoints = request.app.get(ENDPOINTS_KEY)
    if endpoints is None or not isinstance(route, ResourceRoute) or route.resource is None:
        return None
    method = "GET" if route.method == "HEAD" else route.method
    return endpoints.get((method, route.resource.canonical))


def install_fallback(app: web.Application, handler: Handler, prefix: str = "") -> None:
    """Answer ``prefix`` and every path under it that no declared route claims.

    Install after the routes it falls back from: the first registered route
    whose path matches answers, and a method a declared route does not take
    falls through to the fallback.
    """
    if prefix:
        app.router.add_route("*", prefix, handler)
    app.router.add_route("*", f"{prefix}/{{tail:.*}}", handler)


def catalog(
    listeners: Mapping[Listener, Iterable[Routes]],
    *,
    mirrors: Mapping[Listener, Iterable[Routes]] | None = None,
) -> list[dict[str, object]]:
    """The route catalog entries for each listener's groups, sorted by area and name.

    An area and route name pair names one route across every listener, and
    an area belongs to one listener, so a client builds each area's client on
    one transport.
    """
    entries = [
        endpoint.catalog_entry(listener)
        for listener, groups in listeners.items()
        for group in groups
        for endpoint in group
    ]
    owners: dict[object, object] = {}
    for entry in entries:
        owner = owners.setdefault(entry["area"], entry["listener"])
        if owner != entry["listener"]:
            raise ValueError(
                f"area {entry['area']} is declared on both the {owner} and the "
                f"{entry['listener']} listener"
            )
    seen: set[tuple[object, object]] = set()
    for entry in entries:
        key = (entry["area"], entry["name"])
        if key in seen:
            raise ValueError(f"route {key[0]}.{key[1]} is declared twice")
        seen.add(key)
    by_route = {(entry["area"], entry["name"]): entry for entry in entries}
    for listener, groups in (mirrors or {}).items():
        for group in groups:
            for endpoint in group:
                key = (endpoint.area, _wire(endpoint.name))
                entry = by_route[key]
                if entry != endpoint.catalog_entry(cast(Listener, entry["listener"])):
                    raise ValueError(f"mirror {key[0]}.{key[1]} differs from its declaration")
                if listener == entry["listener"]:
                    raise ValueError(f"route {key[0]}.{key[1]} mirrors its own listener")
                entry["otherListeners"] = [listener]
    return sorted(entries, key=lambda entry: (str(entry["area"]), str(entry["name"])))


def _dispatch(
    endpoint: Endpoint, guard: RouteGuard | None
) -> Callable[[web.Request], Awaitable[web.StreamResponse]]:
    async def dispatch(request: web.Request) -> web.StreamResponse:
        try:
            if endpoint.body not in (None, StreamBody):
                size = request.app.get(BODY_LIMITS_KEY, dict[str, int]()).get(
                    endpoint.body_limit.name, endpoint.body_limit.size
                )
                request = _limited(request, size)
            if guard is not None:
                return await guard(request, decode)
            return await decode(request)
        except EndpointError as error:
            response = error.response(endpoint.error_envelope)
            response.headers.update(endpoint.error_headers)
            return response

    async def decode(request: web.Request) -> web.StreamResponse:
        try:
            arguments: dict[str, object] = {}
            if endpoint.params is not None:
                arguments["params"] = endpoint.parameters(request)
            if endpoint.query is not None:
                arguments["query"] = _decode(
                    endpoint.query,
                    request.query,
                    strings=True,
                    strict=endpoint.strict in (True, "query"),
                )
            elif endpoint.strict in (True, "query") and request.query:
                raise invalid_request("query fields are not accepted")
            if endpoint.body is StreamBody:
                arguments["body"] = StreamBody(request.content, request.content_length)
            elif endpoint.body is not None:
                if endpoint.require_json and request.content_type != "application/json":
                    raise EndpointError(
                        415, "unsupported-media-type", "The request body must be application/json."
                    )
                raw = (
                    dict[str, object]()
                    if endpoint.body_optional and not request.can_read_body
                    else await _json_value(request, endpoint.body_limit)
                )
                if endpoint.body_decoder is not None:
                    try:
                        arguments["body"] = endpoint.body_decoder(raw)
                    except (ValueError, OverflowError, RecursionError) as error:
                        raise invalid_request(str(error)) from error
                elif endpoint.body is JsonBody:
                    arguments["body"] = JsonBody(raw)
                else:
                    if not isinstance(raw, dict):
                        raise invalid_request("request body must be an object")
                    arguments["body"] = _decode(
                        endpoint.body,
                        cast(dict[str, object], raw),
                        strict=endpoint.strict in (True, "body"),
                    )
            elif endpoint.strict in (True, "body") and await request.content.read(1):
                raise invalid_request("request body is not accepted")
            return await endpoint.handler(request, **arguments)
        except web.HTTPException as error:
            if error.status < 400:
                raise
            # Shared project and asset guards still raise HTTP exceptions.
            # Their refusal crosses the same envelope boundary as a handler's.
            try:
                document: object = json.loads(error.text or "")
            except ValueError:
                document = None
            fields = dict(cast(dict[str, object], document)) if isinstance(document, dict) else {}
            old_error = fields.pop("error", error.text or error.reason)
            message = fields.pop("message", old_error)
            code = (
                "invalid-request"
                if error.status == 400
                else HTTPStatus(error.status).name.lower().replace("_", "-")
            )
            if isinstance(old_error, str) and re.fullmatch(
                r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", old_error
            ):
                code = old_error
                message = message if message != old_error else error.reason
            headers = {
                name: value
                for name, value in error.headers.items()
                if name.lower() not in {"content-type", "content-length"}
            }
            failure = EndpointError(error.status, code, str(message), **fields)
            failure.headers = headers
            response = failure.response(endpoint.error_envelope)
            response.headers.update(endpoint.error_headers)
            return response

    return dispatch


def _limited(request: web.Request, size: int) -> web.Request:
    # A clone drops a middleware's peer, host, and scheme unless they are passed again.
    if request.remote is None:
        return request.clone(client_max_size=size, host=request.host, scheme=request.scheme)
    return request.clone(
        client_max_size=size, host=request.host, scheme=request.scheme, remote=request.remote
    )


def _decode_json(body: bytes, encoding: str) -> object:
    return cast(object, json.loads(body.decode(encoding)))


async def _json_value(request: web.Request, limit: BodyLimit) -> object:
    try:
        body = await request.read()
        encoding = request.charset or "utf-8"
        if len(body) > _JSON_OFFLOAD_THRESHOLD:
            return await asyncio.to_thread(_decode_json, body, encoding)
        return _decode_json(body, encoding)
    except web.HTTPRequestEntityTooLarge as exc:
        raise EndpointError(
            413, limit.code, f"The request body is larger than {request.client_max_size} bytes."
        ) from exc
    except (ValueError, UnicodeError, OverflowError, RecursionError) as exc:
        raise invalid_request(f"invalid JSON: {exc}") from exc


def _wire(name: str) -> str:
    return _CAMEL.sub(lambda match: match.group(1).upper(), name)


def _field_wire(field: dataclasses.Field[Any]) -> str:
    return cast(str, field.metadata.get("wire_name", _wire(field.name)))


def _fields(model: type) -> tuple[dataclasses.Field[Any], ...]:
    if not dataclasses.is_dataclass(model):
        raise TypeError(f"{model!r} must be a dataclass")
    if model in (JsonBody, StreamBody):
        return dataclasses.fields(model)
    hints = typing.get_type_hints(model)
    for field in dataclasses.fields(model):
        if field.metadata.get("query_extra"):
            if hints[field.name] != dict[str, list[str]]:
                raise TypeError("query_extra fields must have type dict[str, list[str]]")
            continue
        _field_kind(hints[field.name], f"{model.__name__}.{field.name}")
    return dataclasses.fields(model)


def _field_kind(hint: object, where: str) -> tuple[type, bool]:
    """The scalar or list type a field decodes to, and whether it is optional."""
    optional = False
    if isinstance(hint, types.UnionType) or get_origin(hint) is typing.Union:
        options = [arg for arg in get_args(hint) if arg is not type(None)]
        if len(options) != 1 or len(get_args(hint)) != 2:
            raise TypeError(f"{where}: only 'T | None' unions are supported")
        hint, optional = options[0], True
    if any(hint is scalar for scalar in (str, int, float, bool)):
        return cast(type, hint), optional
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        _fields(hint)
        return hint, optional
    if get_origin(hint) is list:
        _field_kind(get_args(hint)[0], where)
        return cast(type, hint), optional
    raise TypeError(f"{where}: unsupported field type {hint!r}")


def _decode(
    model: type, raw: Mapping[str, object], *, strings: bool = False, strict: bool = False
) -> object:
    hints = typing.get_type_hints(model)
    values: dict[str, object] = {}
    if strict and not any(f.metadata.get("query_extra") for f in dataclasses.fields(model)):
        unknown = set(raw) - {_field_wire(f) for f in dataclasses.fields(model)}
        if unknown:
            raise invalid_request(f"unknown field: {sorted(unknown)[0]}")
    for field in dataclasses.fields(model):
        if field.metadata.get("query_extra"):
            known = {
                _field_wire(f)
                for f in dataclasses.fields(model)
                if not f.metadata.get("query_extra")
            }
            values[field.name] = {
                key: cast(MultiMapping[str], raw).getall(key) for key in raw if key not in known
            }
            continue
        wire = _field_wire(field)
        if field.metadata.get("required") and wire not in raw:
            raise invalid_request(f"'{wire}' is required")
        kind, optional = _field_kind(hints[field.name], field.name)
        if (
            (strict or field.metadata.get("single"))
            and strings
            and isinstance(raw, MultiMapping)
            and get_origin(kind) is not list
            and len(raw.getall(wire, [])) > 1
        ):
            raise invalid_request(f"'{wire}' must not be repeated")
        value = raw.get(wire)
        if strings and isinstance(raw, MultiMapping) and get_origin(kind) is list:
            value = cast("MultiMapping[str]", raw).getall(wire, None)
        if kind is JsonBody and not optional and wire in raw:
            values[field.name] = JsonBody(value)
            continue
        if value is None:
            if wire in raw and field.metadata.get("reject_null"):
                raise invalid_request(f"'{wire}' must not be null")
            has_default = (
                field.default is not dataclasses.MISSING
                or field.default_factory is not dataclasses.MISSING
            )
            if has_default:
                continue
            if optional:
                values[field.name] = None
                continue
            raise invalid_request(f"'{wire}' is required")
        values[field.name] = _value(kind, value, wire, strings=strings, strict=strict)
    try:
        return model(**values)
    except ValueError as exc:
        raise invalid_request(str(exc)) from exc


def _value(kind: type, value: object, wire: str, *, strings: bool, strict: bool) -> object:
    if kind is JsonBody:
        return JsonBody(value)
    if dataclasses.is_dataclass(kind):
        if not isinstance(value, dict):
            raise invalid_request(f"'{wire}' must be an object")
        return _decode(kind, cast("dict[str, object]", value), strict=strict)
    if get_origin(kind) is list:
        if not isinstance(value, list):
            raise invalid_request(f"'{wire}' must be a list")
        element, _ = _field_kind(get_args(kind)[0], wire)
        return [
            _value(element, item, f"{wire}[{index}]", strings=strings, strict=strict)
            for index, item in enumerate(cast("list[object]", value))
        ]
    if strings and isinstance(value, str):
        if kind is bool:
            if value in ("1", "true"):
                return True
            if value in ("0", "false"):
                return False
            raise invalid_request(f"'{wire}' must be 1, true, 0, or false")
        if kind is int:
            try:
                return int(value)
            except ValueError:
                raise invalid_request(f"'{wire}' must be an integer") from None
        if kind is float:
            try:
                return float(value)
            except ValueError:
                raise invalid_request(f"'{wire}' must be a number") from None
    if kind is str:
        if isinstance(value, str):
            return value
        raise invalid_request(f"'{wire}' must be a string")
    if kind is bool:
        if isinstance(value, bool):
            return value
        raise invalid_request(f"'{wire}' must be a boolean")
    if kind is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise invalid_request(f"'{wire}' must be an integer")
    if kind is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        raise invalid_request(f"'{wire}' must be a number")
    raise TypeError(f"unsupported field type {kind!r}")
