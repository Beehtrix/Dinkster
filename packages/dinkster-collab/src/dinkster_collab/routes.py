"""HTTP/WS surface for document sessions - thin routes over
SessionService, mounted by the host app (dinkster-serve today; the package
has no dependency on dinkster-server, so the surface can move to its own
process later without a wire change).

Surface (all JSON; scope discipline mirrors /api/history - explicit
non-empty scope, single-user mode is the reserved scope "local"):

- POST   /api/sessions                    open a session:
                                          {scope, documentId, documentKind?, snapshot, title?}
                                          -> 201 session descriptor
- GET    /api/sessions?scope=             list one scope's sessions
- GET    /api/sessions/{sessionId}        session descriptor; 404 gone
- PUT    /api/sessions/{sessionId}/title  replace {title}, editor required;
                                          descriptor response, session_title
                                          event to all subscribers
- DELETE /api/sessions/{sessionId}        close (session_closed to
                                          subscribers, sockets closed;
                                          owner role required)
- GET    /api/sessions/{sessionId}/acl    owner-managed defaultRole and
                                          principal role entries
- PUT    /api/sessions/{sessionId}/acl    replace the full ACL; at least
                                          one owner must remain
- POST   /api/sessions/{sessionId}/actors bind {actorId} to its principal;
                                          409 actor-principal-mismatch
                                          or 429 actor-limit on refusal
- POST   /api/sessions/{sessionId}/ops    append one op (the pinned
                                          envelope: protocolVersion,
                                          opId, actorId ([A-Za-z0-9_-]+
                                          and never __proto__, joint
                                          pin - see _ACTOR_ID_RE),
                                          baseRevision,
                                          patch, numericCorrections?) -> ordered envelope
                                          with server revision +
                                          timestamp; "replayed": true
                                          on idempotent resubmission;
                                          409 stale-base {revision} on
                                          a lost race (client rebases);
                                          409 op-content-mismatch if a
                                          retained opId changes correction
                                          provenance; 400 numeric-corrections-invalid
                                          for malformed provenance or an
                                          owner without a changed number;
                                          an actorId is bound to the
                                          authenticated principal that
                                          first binds it, and another
                                          principal receives 409
                                          actor-principal-mismatch;
                                          409 snapshot-required at the
                                          retention cap; 422 with the
                                          host's refusal when its write
                                          check refuses the op; 406 on an
                                          unsupported protocolVersion;
                                          429 rate-limited with
                                          retryAfterMs above 60 ops/sec,
                                          burst 240, per principal; agents
                                          also have a half-size sub-budget
- GET    /api/sessions/{sessionId}/ops?after=N
                                          catch-up: retained ops with
                                          revision > N, in order; 410
                                          resync-required
                                          {snapshotRevision} when N
                                          predates the retained log
- GET    /api/sessions/{sessionId}/snapshot
                                          {revision, document} checkpoint
- PUT    /api/sessions/{sessionId}/snapshot
                                          install a client-materialized
                                          checkpoint {revision, document};
                                          prunes covered ops; 409 when
                                          the revision does not advance
                                          the checkpoint or is ahead of
                                          the session; 400 when kind
                                          validation refuses the document
- GET    /api/sessions/{sessionId}/events WebSocket: session descriptor
                                          on connect, then every ordered
                                          op ("op" envelopes) live;
                                          inbound {"type": "presence",
                                          "actorId", "payload"?} frames
                                          are relayed to the OTHER
                                          subscribers and never stored;
                                          excess frames above 100/sec,
                                          burst 200, per principal are
                                          dropped; agents also have a
                                          half-size sub-budget

Every route is declared on ``routes`` (dinkster_store.http_endpoints), so
refusals use the engine's one error shape ``{"error", "message", ...}``
with the codes named above.

Ops mutate through HTTP POST only - the WS is delivery plus ephemeral
presence, never an ingestion path, so ordering has exactly one door.
When mounted on an authenticated host, route-layer checks bind every
session operation to the session's scope. The standalone package keeps
its implicit local-superuser posture. Session ACL refusals are 403
{"error": "session-role"}; operations and snapshots require editor,
reads and event sockets require viewer, and close/ACL management require
owner. Legacy persisted sessions without an owner retain open editor
access, can be closed by editors, expose their ACL, and refuse ACL
replacement with 409 no-owner.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from aiohttp import WSMsgType, web
from dinkster_store.http_endpoints import (
    EndpointError,
    JsonBody,
    Routes,
    install_routes,
    invalid_request,
)

from .sessions import (
    DOCUMENT_KINDS,
    PROTOCOL_VERSION,
    ActorLimitError,
    ActorPrincipalMismatchError,
    DocumentSession,
    InvalidNumericCorrectionsError,
    InvalidSnapshotError,
    NoSessionOwnerError,
    OpContentMismatchError,
    ResyncRequiredError,
    SessionOp,
    SessionRoleError,
    SessionService,
    SnapshotRequiredError,
    StaleBaseError,
    UnknownSessionError,
    WriteCheck,
    WriteRefusedError,
    validate_patch,
)
from .store import SessionStore

SESSIONS_KEY = web.AppKey("dinkster_collab_sessions", SessionService)
_SUBSCRIBER_QUEUE_SIZE = 256


class ScopePrincipal(Protocol):
    @property
    def principal_id(self) -> str: ...

    def allows_in(self, scope: str, capability: str) -> bool: ...

    def scopes_for(self, capability: str) -> frozenset[str]: ...


class _LocalPrincipal:
    @property
    def principal_id(self) -> str:
        return "local"

    def allows_in(self, scope: str, capability: str) -> bool:
        return True

    def scopes_for(self, capability: str) -> frozenset[str]:
        return frozenset({"local"})


_LOCAL_PRINCIPAL = _LocalPrincipal()
_PRINCIPAL_FOR_KEY: web.AppKey[Callable[[web.Request], ScopePrincipal]] = web.AppKey(
    "dinkster_collab_principal_for"
)
_RESOLVE_SCOPE_KEY: web.AppKey[Callable[[Any, str, object | None], str]] = web.AppKey(
    "dinkster_collab_resolve_scope"
)
_DOCUMENT_ADMISSION_KEY: web.AppKey[Callable[[web.Request, str, str, object], None]] = web.AppKey(
    "dinkster_collab_document_admission"
)


def _admission_check(request: web.Request) -> Callable[[str, str, object], None] | None:
    check = request.app.get(_DOCUMENT_ADMISSION_KEY)
    if check is None:
        return None
    return lambda scope, kind, document: check(request, scope, kind, document)


_ACTOR_ID_RE = re.compile(r"[A-Za-z0-9_-]+")  # used with fullmatch
"""actorId is ``[A-Za-z0-9_-]+`` and never ``__proto__``.

The frontend embeds actor ids in document node ids (``n5-a1``) and cursor-map keys, where ``.``
is reserved for graph addressing and ``__proto__`` is a JS
prototype-pollution hazard as an object key - so the server refuses
such ids at the door rather than letting a foreign client mint
documents the frontend's validator rejects. UUIDs fit."""

_ACTOR_ID_PROBLEM = (
    "'actorId' must be a non-empty string of [A-Za-z0-9_-] and not "
    "'__proto__' (embedded in document ids and cursor-map keys by "
    "collaborating clients)"
)


@dataclass(eq=False)
class _Subscriber:
    ws: web.WebSocketResponse
    queue: asyncio.Queue[str]
    sender: asyncio.Task[None]
    principal_id: str
    authorized: Callable[[], bool]
    can_edit: Callable[[], bool]
    authorization_reason: Callable[[], str] = lambda: "authorization-expired"
    session_id: str = ""
    identities: dict[str, dict[str, object]] = field(default_factory=dict[str, dict[str, object]])


_SUBSCRIBERS_KEY = web.AppKey("dinkster_collab_subscribers", dict[str, set[_Subscriber]])


class _PresenceNames:
    """One guest number across every live membership on this engine."""

    def __init__(self) -> None:
        self.members: set[_Subscriber] = set()
        self.guests: dict[tuple[str, str], int] = {}
        self.next_number = 1
        self.guest_count = 0

    def identity(self, subscriber: _Subscriber, actor_id: str) -> dict[str, object]:
        identity = dict(subscriber.identities[actor_id])
        number = self.guests.get((subscriber.principal_id, actor_id))
        if (
            number is not None
            and identity.get("kind") == "human"
            and not identity.get("displayName")
        ):
            identity.update(guestNumber=number, guestCount=self.guest_count)
        return identity

    def update(
        self, subscriber: _Subscriber, actor_id: str, identity: dict[str, object] | None
    ) -> None:
        previous = subscriber.identities.get(actor_id)
        if identity is None:
            subscriber.identities.pop(actor_id, None)
        else:
            subscriber.identities[actor_id] = identity
            self.members.add(subscriber)
        if previous != identity:
            self.refresh()

    def remove(self, subscriber: _Subscriber) -> None:
        self.members.discard(subscriber)
        self.refresh()

    def refresh(self) -> None:
        active = {
            (member.principal_id, actor_id)
            for member in self.members
            if member.authorized()
            for actor_id, identity in member.identities.items()
            if identity.get("kind") == "human" and not identity.get("displayName")
        }
        self.guest_count = len(active)
        if not active:
            self.guests.clear()
            self.next_number = 1
        for key in active:
            if key not in self.guests:
                self.guests[key] = self.next_number
                self.next_number += 1
        # Only the count is engine-wide. Names are disclosed within the same
        # shared session, never across unrelated documents or scopes.
        for recipient in list(self.members):
            if not recipient.authorized():
                continue
            people = {
                actor_id: self.identity(member, actor_id)
                for member in self.members
                if member.session_id == recipient.session_id and member.authorized()
                for actor_id in member.identities
            }
            encoded = json.dumps(
                {
                    "type": "presence",
                    "actorId": "_people",
                    "payload": {"v": 1, "people": people},
                }
            )
            try:
                recipient.queue.put_nowait(encoded)
            except asyncio.QueueFull:
                recipient.sender.cancel()
                asyncio.create_task(recipient.ws.close())


_PRESENCE_NAMES_KEY = web.AppKey("dinkster_collab_presence_names", _PresenceNames)


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class _TokenBucketLimiter:
    def __init__(self, rate: float, burst: int, clock: Callable[[], float]) -> None:
        if rate <= 0 or burst < 1:
            raise ValueError("rate must be > 0 and burst must be >= 1")
        self._rate = rate
        self._burst = float(burst)
        self._clock = clock
        self._principal_buckets: dict[str, _Bucket] = {}
        self._agent_buckets: dict[str, _Bucket] = {}

    def consume(self, principal_id: str, actor_kind: str) -> int | None:
        now = self._clock()
        lifetime = self._burst / self._rate * 2
        self._principal_buckets = {
            key: bucket
            for key, bucket in self._principal_buckets.items()
            if now - bucket.updated_at < lifetime
        }
        self._agent_buckets = {
            key: bucket
            for key, bucket in self._agent_buckets.items()
            if now - bucket.updated_at < lifetime
        }

        def bucket(buckets: dict[str, _Bucket], burst: float, rate: float) -> _Bucket | None:
            found = buckets.get(principal_id)
            if found is None:
                if len(buckets) >= 4096:
                    return None
                found = _Bucket(burst, now)
                buckets[principal_id] = found
            else:
                elapsed = max(0.0, now - found.updated_at)
                found.tokens = min(burst, found.tokens + elapsed * rate)
                found.updated_at = now
            return found

        limits = [(bucket(self._principal_buckets, self._burst, self._rate), self._rate)]
        if actor_kind == "agent":
            limits.append(
                (
                    bucket(
                        self._agent_buckets,
                        max(1.0, self._burst * 0.5),
                        self._rate * 0.5,
                    ),
                    self._rate * 0.5,
                )
            )
        if any(found is None for found, _rate in limits):
            return 1000
        waits = [
            max(1, math.ceil((1.0 - found.tokens) / rate * 1000))
            for found, rate in limits
            if found is not None and found.tokens < 1.0
        ]
        if waits:
            return max(waits)
        for found, _rate in limits:
            assert found is not None
            found.tokens -= 1.0
        return None


_OPS_LIMITER_KEY = web.AppKey("dinkster_collab_ops_limiter", _TokenBucketLimiter)
_PRESENCE_LIMITER_KEY = web.AppKey("dinkster_collab_presence_limiter", _TokenBucketLimiter)


routes = Routes("collab")
"""The session surface's declared routes. Grants are per scope, so each
handler checks the session's own scope; a route's capability is the
coarse any-scope gate the host's auth middleware applies first."""


def _session_role_error() -> EndpointError:
    return EndpointError(403, "session-role", "your role in this session does not allow this")


def _principal(request: web.Request) -> ScopePrincipal:
    """Use host authentication when installed; standalone collab stays local."""
    return request.app[_PRINCIPAL_FOR_KEY](request)


def _local_scope(principal: ScopePrincipal, capability: str, explicit_scope: object | None) -> str:
    if explicit_scope is None:
        return "local"
    if not isinstance(explicit_scope, str) or not _valid_scope(explicit_scope):
        raise invalid_request("scope must be a non-empty whitespace-free string")
    return explicit_scope


def _local_principal_for(_request: web.Request) -> ScopePrincipal:
    return _LOCAL_PRINCIPAL


def _valid_scope(scope: str) -> bool:
    return bool(scope) and scope == scope.strip() and not any(ch.isspace() for ch in scope)


def _object(body: JsonBody) -> dict[str, Any]:
    value = body.value
    if not isinstance(value, dict):
        raise invalid_request("request body must be a JSON object")
    return cast(dict[str, Any], value)


def _valid_actor_id(actor_id: object) -> str:
    if (
        not isinstance(actor_id, str)
        or not _ACTOR_ID_RE.fullmatch(actor_id)
        or actor_id == "__proto__"
    ):
        raise invalid_request(_ACTOR_ID_PROBLEM)
    return actor_id


def _session_wire(session: DocumentSession, request: web.Request) -> dict[str, object]:
    principal = _principal(request)
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "sessionId": session.session_id,
        "scope": session.scope,
        "documentId": session.document_id,
        "documentKind": session.document_kind,
        "revision": session.revision,
        "snapshotRevision": session.snapshot_revision,
        "createdAt": session.created_at,
        "canEdit": principal.allows_in(session.scope, "sessions:write")
        and _can_access(
            request.app[SESSIONS_KEY], session.session_id, principal.principal_id, "editor"
        ),
        **({"title": session.title} if session.title is not None else {}),
    }


def _op_wire(session_id: str, op: SessionOp) -> dict[str, object]:
    """The pinned envelope, exactly: protocolVersion, sessionId, opId,
    actorId, baseRevision, server-assigned revision, forward patch,
    server timestamp and optional numeric correction provenance.
    Inverse patches never appear - they are client-local."""
    wire: dict[str, object] = {
        "protocolVersion": PROTOCOL_VERSION,
        "sessionId": session_id,
        "opId": op.op_id,
        "actorId": op.actor_id,
        "baseRevision": op.base_revision,
        "revision": op.revision,
        "patch": [dict(entry) for entry in op.patch],
        "timestamp": op.timestamp,
    }
    if op.numeric_corrections:
        wire["numericCorrections"] = list(op.numeric_corrections)
    return wire


@dataclass(frozen=True)
class SessionParams:
    session_id: str


def _get_session(
    request: web.Request,
    params: SessionParams,
    capability: str,
    minimum_role: str | None = None,
) -> DocumentSession:
    service = request.app[SESSIONS_KEY]
    unknown = EndpointError(404, "unknown-session", "no such session")
    try:
        session = service.get(params.session_id)
    except UnknownSessionError:
        raise unknown from None
    # A session outside the caller's grants does not exist for them.
    if not _principal(request).allows_in(session.scope, capability):
        raise unknown
    if minimum_role is not None:
        try:
            service.require_role(session.session_id, _principal(request).principal_id, minimum_role)
        except SessionRoleError:
            raise _session_role_error() from None
    return session


def _can_access(
    service: SessionService, session_id: str, principal_id: str, minimum_role: str
) -> bool:
    try:
        service.require_role(session_id, principal_id, minimum_role)
    except (SessionRoleError, UnknownSessionError):
        return False
    return True


async def _broadcast(app: web.Application, session_id: str, payload: dict[str, object]) -> None:
    """Queue best-effort fan-out without doing socket I/O in mutation paths.

    Each socket has a bounded sender queue. A dead or overflowing subscriber
    is dropped and closed rather than delaying an append response.
    """
    subscribers = app[_SUBSCRIBERS_KEY].get(session_id)
    if not subscribers:
        return
    encoded = json.dumps(payload)
    for subscriber in list(subscribers):
        try:
            subscriber.queue.put_nowait(encoded)
        except asyncio.QueueFull:
            subscribers.discard(subscriber)
            subscriber.sender.cancel()
            asyncio.create_task(subscriber.ws.close())


async def _send_frames(subscriber: _Subscriber, subscribers: set[_Subscriber]) -> None:
    try:
        while True:
            if not subscriber.authorized():
                await subscriber.ws.close(
                    code=1008, message=subscriber.authorization_reason().encode()
                )
                return
            try:
                encoded = await asyncio.wait_for(subscriber.queue.get(), timeout=1)
            except TimeoutError:
                continue
            try:
                if not subscriber.authorized():
                    await subscriber.ws.close(
                        code=1008, message=subscriber.authorization_reason().encode()
                    )
                    return
                await subscriber.ws.send_str(encoded)
            finally:
                subscriber.queue.task_done()
    except (asyncio.CancelledError, ConnectionError, RuntimeError):
        pass
    finally:
        subscribers.discard(subscriber)
        # Mark anything still queued as done: the close paths await
        # queue.join() to sequence session_closed before the socket
        # close, and a sender that died on a broken connection with
        # frames still queued must fail that join FORWARD (undelivered,
        # socket gone anyway), never hang it.
        while True:
            try:
                subscriber.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            subscriber.queue.task_done()


@routes.post("/api/sessions", audience={"frontend"}, capability="sessions:write", body=JsonBody)
async def create_session(request: web.Request, *, body: JsonBody) -> web.Response:
    service = request.app[SESSIONS_KEY]
    fields = _object(body)
    scope = request.app[_RESOLVE_SCOPE_KEY](
        _principal(request), "sessions:write", fields.get("scope")
    )
    document_id = fields.get("documentId")
    if not isinstance(document_id, str) or not document_id:
        raise invalid_request("'documentId' must be a non-empty string")
    document_kind = fields.get("documentKind", "workflow")
    if not isinstance(document_kind, str) or document_kind not in DOCUMENT_KINDS:
        raise invalid_request(f"'documentKind' must be one of {list(DOCUMENT_KINDS)}")
    if "snapshot" not in fields:
        raise invalid_request("'snapshot' is required (the document at revision 0)")
    if "title" in fields and not isinstance(fields["title"], str):
        raise invalid_request("'title' must be a string")
    try:
        session = service.create(
            scope=scope,
            document_id=document_id,
            document_kind=document_kind,
            snapshot=fields["snapshot"],
            principal_id=_principal(request).principal_id,
            admission_check=_admission_check(request),
            title=fields.get("title"),
        )
    except ValueError as exc:
        raise invalid_request(str(exc)) from exc
    return web.json_response(_session_wire(session, request), status=201)


@dataclass(frozen=True)
class ListQuery:
    scope: str | None = None

    def __post_init__(self) -> None:
        if self.scope is not None and not _valid_scope(self.scope):
            raise ValueError("scope must be a non-empty whitespace-free string")


@routes.get("/api/sessions", audience={"frontend"}, capability="sessions:read", query=ListQuery)
async def list_sessions(request: web.Request, *, query: ListQuery) -> web.Response:
    service = request.app[SESSIONS_KEY]
    principal = _principal(request)
    explicit_scope = query.scope
    scopes = (
        [explicit_scope]
        if explicit_scope is not None and principal.allows_in(explicit_scope, "sessions:read")
        else sorted(principal.scopes_for("sessions:read"))
        if explicit_scope is None
        else []
    )
    return web.json_response(
        {
            "sessions": [
                _session_wire(session, request)
                for scope in scopes
                for session in service.sessions(scope)
                if _can_access(service, session.session_id, principal.principal_id, "viewer")
            ]
        }
    )


@routes.get(
    "/api/sessions/{sessionId}",
    audience={"frontend"},
    capability="sessions:read",
    params=SessionParams,
)
async def get_session(request: web.Request, *, params: SessionParams) -> web.Response:
    session = _get_session(request, params, "sessions:read", "viewer")
    return web.json_response(_session_wire(session, request))


@dataclass(frozen=True)
class TitleBody:
    title: str


@routes.put(
    "/api/sessions/{sessionId}/title",
    audience={"frontend"},
    capability="sessions:write",
    params=SessionParams,
    body=TitleBody,
)
async def rename_session(
    request: web.Request, *, params: SessionParams, body: TitleBody
) -> web.Response:
    service = request.app[SESSIONS_KEY]
    session = _get_session(request, params, "sessions:write", "editor")
    try:
        updated = service.rename(
            session.session_id, body.title, principal_id=_principal(request).principal_id
        )
    except ValueError as exc:
        raise invalid_request(str(exc)) from exc
    await _broadcast(
        request.app, session.session_id, {"type": "session_title", "title": updated.title}
    )
    return web.json_response(_session_wire(updated, request))


@routes.delete(
    "/api/sessions/{sessionId}",
    audience={"frontend"},
    capability="sessions:write",
    params=SessionParams,
)
async def close_session(request: web.Request, *, params: SessionParams) -> web.Response:
    service = request.app[SESSIONS_KEY]
    session = _get_session(request, params, "sessions:write")
    try:
        service.close(session.session_id, principal_id=_principal(request).principal_id)
    except SessionRoleError:
        raise _session_role_error() from None
    await _close_subscribers(request.app, session.session_id)
    return web.json_response({"closed": True})


async def close_scope(
    app: web.Application, scope: str, *, created_before: float | None = None
) -> None:
    """Close a removed host resource's sessions and notify its connected clients."""
    for session in app[SESSIONS_KEY].close_scope(scope, created_before=created_before):
        await _close_subscribers(app, session.session_id)


async def _close_subscribers(app: web.Application, session_id: str) -> None:
    await _broadcast(app, session_id, {"type": "session_closed"})
    subscribers = app[_SUBSCRIBERS_KEY].pop(session_id, set())
    if subscribers:
        await asyncio.gather(*(subscriber.queue.join() for subscriber in subscribers))
    for subscriber in list(subscribers):
        subscriber.sender.cancel()
        try:
            await subscriber.ws.close()
        except (ConnectionError, RuntimeError):
            pass


@dataclass(frozen=True)
class ActorBody:
    actor_id: str

    def __post_init__(self) -> None:
        _valid_actor_id(self.actor_id)


def _actor_mismatch() -> EndpointError:
    return EndpointError(
        409, "actor-principal-mismatch", "this actor id belongs to another principal"
    )


def _actor_limit() -> EndpointError:
    return EndpointError(429, "actor-limit", "this session has too many actors")


# Binding is read access: a viewer binds the actor id its presence uses.
@routes.post(
    "/api/sessions/{sessionId}/actors",
    audience={"frontend"},
    capability="sessions:read",
    params=SessionParams,
    body=ActorBody,
)
async def bind_actor(
    request: web.Request, *, params: SessionParams, body: ActorBody
) -> web.Response:
    service = request.app[SESSIONS_KEY]
    session = _get_session(request, params, "sessions:read", "viewer")
    try:
        service.bind_actor(session.session_id, body.actor_id, _principal(request).principal_id)
    except ActorPrincipalMismatchError:
        raise _actor_mismatch() from None
    except ActorLimitError:
        raise _actor_limit() from None
    return web.json_response({"actorId": body.actor_id})


def _write_refused(exc: WriteRefusedError) -> EndpointError:
    fields = dict(exc.refusal)
    code = fields.pop("error", "write-refused")
    message = fields.pop("message", str(exc))
    return EndpointError(422, str(code), str(message), **fields)


def _document_invalid(exc: InvalidSnapshotError) -> EndpointError:
    return EndpointError(400, "document-invalid", str(exc))


# The op envelope carries a JSON patch, so the handler decodes it.
@routes.post(
    "/api/sessions/{sessionId}/ops",
    audience={"frontend"},
    capability="sessions:write",
    params=SessionParams,
    body=JsonBody,
)
async def append_op(request: web.Request, *, params: SessionParams, body: JsonBody) -> web.Response:
    service = request.app[SESSIONS_KEY]
    session = _get_session(request, params, "sessions:write", "editor")
    envelope = _object(body)
    protocol = envelope.get("protocolVersion")
    if protocol != PROTOCOL_VERSION:
        # An unsupported version is a loud, machine-readable refusal, never a
        # silent reinterpretation.
        raise EndpointError(
            406,
            "protocol-version-unsupported",
            f"protocol version {protocol!r} is not supported",
            requested=protocol,
            supported=[PROTOCOL_VERSION],
        )
    op_id = envelope.get("opId")
    if not isinstance(op_id, str) or not op_id:
        raise invalid_request("'opId' must be a non-empty string")
    actor_id = _valid_actor_id(envelope.get("actorId"))
    base_revision = envelope.get("baseRevision")
    if not isinstance(base_revision, int) or isinstance(base_revision, bool):
        raise invalid_request("'baseRevision' must be an integer")
    patch = envelope.get("patch")
    problem = validate_patch(patch)
    if problem is not None:
        raise invalid_request(problem)
    try:
        service.check_actor_principal(
            session.session_id, actor_id, _principal(request).principal_id
        )
    except ActorPrincipalMismatchError:
        raise _actor_mismatch() from None
    except ActorLimitError:
        raise _actor_limit() from None
    principal = _principal(request)
    kind = getattr(principal, "kind", "human")
    retry_after_ms = request.app[_OPS_LIMITER_KEY].consume(principal.principal_id, kind)
    if retry_after_ms is not None:
        raise EndpointError(
            429, "rate-limited", "too many ops; retry later", retryAfterMs=retry_after_ms
        )
    try:
        op, replayed = service.append(
            session.session_id,
            op_id=op_id,
            actor_id=actor_id,
            base_revision=base_revision,
            patch=cast(list[dict[str, Any]], patch),
            principal_id=_principal(request).principal_id,
            actor_kind=kind,
            admission_check=_admission_check(request),
            numeric_corrections=envelope.get("numericCorrections", ()),
        )
    except ActorPrincipalMismatchError:
        raise _actor_mismatch() from None
    except OpContentMismatchError:
        raise EndpointError(
            409, "op-content-mismatch", "this opId was already used with different content"
        ) from None
    except InvalidNumericCorrectionsError as exc:
        raise EndpointError(400, "numeric-corrections-invalid", str(exc)) from exc
    except StaleBaseError as exc:
        raise EndpointError(
            409,
            "stale-base",
            "the session moved past this op's base revision",
            revision=exc.revision,
        ) from exc
    except WriteRefusedError as exc:
        raise _write_refused(exc) from exc
    except InvalidSnapshotError as exc:
        raise _document_invalid(exc) from exc
    except SnapshotRequiredError as exc:
        raise EndpointError(
            409,
            "snapshot-required",
            "the op log is full; post a checkpoint first",
            revision=exc.revision,
            snapshotRevision=exc.snapshot_revision,
        ) from exc
    wire = _op_wire(session.session_id, op)
    if replayed:
        wire["replayed"] = True
    else:
        await _broadcast(
            request.app, session.session_id, {"type": "op", **_op_wire(session.session_id, op)}
        )
    return web.json_response(wire)


@dataclass(frozen=True)
class OpsQuery:
    after: int

    def __post_init__(self) -> None:
        if self.after < 0:
            raise ValueError("'after' must be >= 0")


@routes.get(
    "/api/sessions/{sessionId}/ops",
    audience={"frontend"},
    capability="sessions:read",
    params=SessionParams,
    query=OpsQuery,
)
async def ops_after(
    request: web.Request, *, params: SessionParams, query: OpsQuery
) -> web.Response:
    service = request.app[SESSIONS_KEY]
    session = _get_session(request, params, "sessions:read", "viewer")
    try:
        ops = service.ops_after(
            session.session_id, query.after, principal_id=_principal(request).principal_id
        )
    except ResyncRequiredError as exc:
        raise EndpointError(
            410,
            "resync-required",
            "the cursor predates the retained op log; load the snapshot",
            snapshotRevision=exc.snapshot_revision,
        ) from exc
    return web.json_response(
        {
            "protocolVersion": PROTOCOL_VERSION,
            "sessionId": session.session_id,
            "revision": session.revision,
            "snapshotRevision": session.snapshot_revision,
            "ops": [_op_wire(session.session_id, op) for op in ops],
        }
    )


@routes.get(
    "/api/sessions/{sessionId}/snapshot",
    audience={"frontend"},
    capability="sessions:read",
    params=SessionParams,
)
async def get_snapshot(request: web.Request, *, params: SessionParams) -> web.Response:
    session = _get_session(request, params, "sessions:read", "viewer")
    return web.json_response({"revision": session.snapshot_revision, "document": session.snapshot})


# The checkpoint carries the whole document, so the handler decodes it.
@routes.put(
    "/api/sessions/{sessionId}/snapshot",
    audience={"frontend"},
    capability="sessions:write",
    params=SessionParams,
    body=JsonBody,
)
async def put_snapshot(
    request: web.Request, *, params: SessionParams, body: JsonBody
) -> web.Response:
    service = request.app[SESSIONS_KEY]
    session = _get_session(request, params, "sessions:write", "editor")
    checkpoint = _object(body)
    revision = checkpoint.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool):
        raise invalid_request("'revision' must be an integer")
    if "document" not in checkpoint:
        raise invalid_request("'document' is required (the materialized state)")
    try:
        service.checkpoint(
            session.session_id,
            revision=revision,
            document=checkpoint["document"],
            principal_id=_principal(request).principal_id,
            admission_check=_admission_check(request),
        )
    except WriteRefusedError as exc:
        raise _write_refused(exc) from exc
    except InvalidSnapshotError as exc:
        raise _document_invalid(exc) from exc
    except ValueError as exc:
        raise EndpointError(409, "snapshot-invalid", str(exc)) from exc
    session = service.get(session.session_id)
    return web.json_response(
        {"snapshotRevision": session.snapshot_revision, "revision": session.revision}
    )


@routes.get(
    "/api/sessions/{sessionId}/events",
    audience={"frontend"},
    capability="sessions:read",
    params=SessionParams,
)
async def session_events(request: web.Request, *, params: SessionParams) -> web.WebSocketResponse:
    service = request.app[SESSIONS_KEY]
    session = _get_session(request, params, "sessions:read", "viewer")
    principal_id = _principal(request).principal_id
    ws = web.WebSocketResponse(heartbeat=30)
    await ws.prepare(request)
    # Capture before registration. Appends may run while ws.prepare
    # yields; the replay below closes that window before live delivery.
    captured_revision = session.revision
    try:
        # Titles have no operation log to replay after the handshake.
        session.title = service.get(session.session_id).title
    except UnknownSessionError:
        pass
    # Registration, the descriptor frame, the gap-free replay, and the
    # closed-in-the-window check form ONE synchronous block - no awaits -
    # so a concurrent DELETE is strictly ordered against it: running
    # AFTER, its broadcast finds this subscriber registered and
    # close_session drains the queue before closing the socket;
    # running BEFORE, the replay finds the session gone and this handler
    # synthesizes the terminal frame the broadcast could not have
    # reached it with. session_closed cannot fall between registration
    # and replay.
    subscribers = request.app[_SUBSCRIBERS_KEY].setdefault(session.session_id, set())
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=_SUBSCRIBER_QUEUE_SIZE)
    placeholder = asyncio.create_task(asyncio.sleep(0))
    subscriber = _Subscriber(
        ws=ws,
        queue=queue,
        sender=placeholder,
        principal_id=principal_id,
        session_id=session.session_id,
        authorized=lambda: _principal(request).allows_in(session.scope, "sessions:read"),
        can_edit=lambda: (
            _principal(request).allows_in(session.scope, "sessions:write")
            and _can_access(service, session.session_id, principal_id, "editor")
        ),
        authorization_reason=lambda: (
            (
                f"delegation-revoked:{getattr(_principal(request), 'delegation_id', '')}"
                if getattr(_principal(request), "authorization_error", None) == "delegation-revoked"
                else getattr(_principal(request), "authorization_error", None)
            )
            or "authorization-expired"
        ),
    )
    subscriber.sender = asyncio.create_task(_send_frames(subscriber, subscribers))
    subscribers.add(subscriber)
    queue.put_nowait(json.dumps({"type": "session", **_session_wire(session, request)}))
    closed_in_window = False
    try:
        try:
            for op in service.ops_after(
                session.session_id, captured_revision, principal_id=principal_id
            ):
                queue.put_nowait(json.dumps({"type": "op", **_op_wire(session.session_id, op)}))
        except UnknownSessionError:
            queue.put_nowait(json.dumps({"type": "session_closed"}))
            closed_in_window = True
        if closed_in_window:
            # Deliver descriptor + terminal frame, then close: the
            # DELETE that won the race popped this session's subscriber
            # set before this handler registered, so nobody else will.
            await queue.join()
            try:
                await ws.close()
            except (ConnectionError, RuntimeError):
                pass
            return ws
        async for message in ws:
            if message.type != WSMsgType.TEXT:
                continue
            try:
                decoded: object = json.loads(message.data)
            except json.JSONDecodeError:
                continue
            if not isinstance(decoded, dict):
                continue
            frame = cast(dict[str, object], decoded)
            if frame.get("type") != "presence":
                continue  # ops enter via HTTP only; unknown frames are noise
            actor_id = frame.get("actorId")
            if (
                not isinstance(actor_id, str)
                or not _ACTOR_ID_RE.fullmatch(actor_id)
                or actor_id == "__proto__"
            ):
                # Same actorId pin as the ops door. A WS frame has no
                # status code to refuse with, and presence is ephemeral
                # noise-tolerant fan-out - so out-of-charset ids drop
                # like any other malformed frame, never relayed.
                continue
            try:
                service.require_role(session.session_id, principal_id, "viewer")
                service.check_actor_principal(session.session_id, actor_id, principal_id)
            except (ActorPrincipalMismatchError, ActorLimitError):
                continue
            except (SessionRoleError, UnknownSessionError):
                continue
            principal = _principal(request)
            if not principal.allows_in(session.scope, "sessions:read"):
                await ws.close(code=1008)
                break
            kind = getattr(principal, "kind", "human")
            if request.app[_PRESENCE_LIMITER_KEY].consume(principal_id, kind) is not None:
                continue
            try:
                service.bind_actor(session.session_id, actor_id, principal_id)
            except (ActorPrincipalMismatchError, SessionRoleError, UnknownSessionError):
                continue
            relay: dict[str, object] = {"type": "presence", "actorId": actor_id}
            if "payload" in frame:
                payload = frame["payload"]
                if isinstance(payload, dict) and (
                    "identity" in payload or cast("dict[str, object]", payload).get("v") == 1
                ):
                    payload = dict(cast(dict[str, object], payload))
                    # The roster and guest ordinals are server-owned, not
                    # client display hints that can impersonate another guest.
                    payload.pop("people", None)
                    identity = payload.get("identity")
                    identity = (
                        dict(cast(dict[str, object], identity))
                        if isinstance(identity, dict)
                        else {}
                    )
                    identity.pop("guestNumber", None)
                    identity.pop("guestCount", None)
                    identity.update(kind=kind, owner=principal_id)
                    name = getattr(principal, "display_name", None)
                    if isinstance(name, str) and name.strip():
                        identity["displayName"] = name
                    elif kind == "human":
                        identity.pop("displayName", None)
                    names = request.app[_PRESENCE_NAMES_KEY]
                    if payload.get("gone") is True:
                        names.update(subscriber, actor_id, None)
                    else:
                        names.update(subscriber, actor_id, identity)
                        identity = names.identity(subscriber, actor_id)
                    payload["identity"] = identity
                relay["payload"] = payload
            encoded = json.dumps(relay)
            for peer in list(subscribers):
                if peer is subscriber:
                    continue  # ephemeral fan-out to OTHERS, never echoed
                try:
                    peer.queue.put_nowait(encoded)
                except asyncio.QueueFull:
                    subscribers.discard(peer)
                    peer.sender.cancel()
                    asyncio.create_task(peer.ws.close())
    finally:
        subscribers.discard(subscriber)
        request.app[_PRESENCE_NAMES_KEY].remove(subscriber)
        subscriber.sender.cancel()
        if not subscribers:
            # A subscriber that lost the DELETE race recreated this
            # session's map entry after the pop; registration is atomic
            # with set membership, so an empty set has no other holder -
            # drop it rather than accumulating one per dead session.
            request.app[_SUBSCRIBERS_KEY].pop(session.session_id, None)
    return ws


@routes.get(
    "/api/sessions/{sessionId}/acl",
    audience={"operator"},
    capability="sessions:read",
    params=SessionParams,
)
async def get_acl(request: web.Request, *, params: SessionParams) -> web.Response:
    service = request.app[SESSIONS_KEY]
    session = _get_session(request, params, "sessions:read")
    default_role, entries = service.acl_policy(session.session_id)
    if "owner" in entries.values() and not _can_access(
        service, session.session_id, _principal(request).principal_id, "owner"
    ):
        raise _session_role_error()
    return web.json_response({"defaultRole": default_role, "entries": entries})


def _no_owner() -> EndpointError:
    return EndpointError(409, "no-owner", "this session has no owner to manage its access")


# Entries map principal ids to roles, so the handler decodes the body.
@routes.put(
    "/api/sessions/{sessionId}/acl",
    audience={"operator"},
    capability="sessions:write",
    params=SessionParams,
    body=JsonBody,
)
async def put_acl(request: web.Request, *, params: SessionParams, body: JsonBody) -> web.Response:
    service = request.app[SESSIONS_KEY]
    session = _get_session(request, params, "sessions:write")
    _default_role, current_entries = service.acl_policy(session.session_id)
    if "owner" not in current_entries.values():
        raise _no_owner()
    if not _can_access(service, session.session_id, _principal(request).principal_id, "owner"):
        raise _session_role_error()
    policy = _object(body)
    default_role = policy.get("defaultRole")
    entries = policy.get("entries")
    if not isinstance(default_role, str):
        raise invalid_request("'defaultRole' must be a string")
    if not isinstance(entries, dict):
        raise invalid_request("'entries' must be an object of principal ids to roles")
    raw_entries = cast(dict[object, object], entries)
    if any(
        not isinstance(key, str) or not isinstance(role, str) for key, role in raw_entries.items()
    ):
        raise invalid_request("'entries' must be an object of principal ids to roles")
    try:
        updated = service.replace_acl(
            session.session_id,
            principal_id=_principal(request).principal_id,
            default_role=default_role,
            entries=cast(dict[str, str], raw_entries),
        )
    except NoSessionOwnerError:
        raise _no_owner() from None
    except SessionRoleError:
        raise _session_role_error() from None
    except ValueError as exc:
        raise EndpointError(409, "acl-invalid", str(exc)) from exc
    subscribers = request.app[_SUBSCRIBERS_KEY].get(session.session_id, set())
    for subscriber in list(subscribers):
        if _can_access(service, session.session_id, subscriber.principal_id, "viewer"):
            try:
                subscriber.queue.put_nowait(
                    json.dumps({"type": "session_permissions", "canEdit": subscriber.can_edit()})
                )
                continue
            except asyncio.QueueFull:
                pass
        subscribers.discard(subscriber)
        subscriber.sender.cancel()
        asyncio.create_task(subscriber.ws.close())
    return web.json_response({"defaultRole": updated.default_role, "entries": updated.acl})


def add_session_routes(
    app: web.Application,
    service: SessionService,
    *,
    principal_for: Callable[[web.Request], ScopePrincipal] | None = None,
    resolve_scope: Callable[[Any, str, object | None], str] | None = None,
    document_admission: Callable[[web.Request, str, str, object], None] | None = None,
    op_rate: float = 60.0,
    op_burst: int = 240,
    presence_rate: float = 100.0,
    presence_burst: int = 200,
    monotonic_clock: Callable[[], float] = time.monotonic,
) -> None:
    """Mount the document-session surface onto a host aiohttp app."""
    if (principal_for is None) != (resolve_scope is None):
        raise ValueError("principal_for and resolve_scope must be provided together")
    app[SESSIONS_KEY] = service
    app[_PRINCIPAL_FOR_KEY] = principal_for or _local_principal_for
    app[_RESOLVE_SCOPE_KEY] = resolve_scope or _local_scope
    if document_admission is not None:
        app[_DOCUMENT_ADMISSION_KEY] = document_admission
    app[_SUBSCRIBERS_KEY] = {}
    app[_PRESENCE_NAMES_KEY] = _PresenceNames()
    app[_OPS_LIMITER_KEY] = _TokenBucketLimiter(op_rate, op_burst, monotonic_clock)
    app[_PRESENCE_LIMITER_KEY] = _TokenBucketLimiter(presence_rate, presence_burst, monotonic_clock)
    install_routes(app, routes)


def install_session_extension(
    app: web.Application,
    *,
    database: Path | None,
    principal_for: Callable[[web.Request], ScopePrincipal],
    resolve_scope: Callable[[Any, str, object | None], str],
    snapshot_validator: Callable[[str, str, object], str | None] | None = None,
    write_check: WriteCheck | None = None,
    document_admission: Callable[[web.Request, str, str, object], None] | None = None,
) -> None:
    """Install collaboration state, routes, and persistence cleanup on a host app."""
    store = SessionStore(database) if database is not None else None
    try:
        service = SessionService(
            store=store, snapshot_validator=snapshot_validator, write_check=write_check
        )
        add_session_routes(
            app,
            service,
            principal_for=principal_for,
            resolve_scope=resolve_scope,
            document_admission=document_admission,
        )
    except BaseException:
        if store is not None:
            store.close()
        raise

    if store is not None:

        async def close_collaborative_sessions(_: web.Application) -> None:
            await asyncio.to_thread(store.close)

        app.on_cleanup.append(close_collaborative_sessions)
