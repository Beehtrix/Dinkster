"""Request-bound caller assertions for private proxy connections."""

from __future__ import annotations

import base64
import hashlib
import time
from dataclasses import dataclass, fields
from typing import Any, cast

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_security.principals import Principal

from .signatures import sign_envelope, verify_envelope

CALLER_HEADER = "X-Dinkster-Caller"
ENTRY_PUBLIC_KEY_ENV = "DINKSTER_ENTRY_PUBLIC_KEY"
ENTRY_AUTHENTICATION_ENV = "DINKSTER_ENTRY_AUTHENTICATION_SHA256"
_CONTEXT_LIFETIME = 30
_FORMAT = "dinkster.forwarded-caller/1"


@dataclass(frozen=True, slots=True)
class ForwardedCaller:
    principal: Principal
    local_to_machine: bool
    expires_at: float
    machine_access_enabled: bool
    browser_owner: str | None
    request_id: str
    request_origin: str | None
    browser_origin: str | None


def sign_caller(
    key: Ed25519PrivateKey,
    principal: Principal,
    *,
    method: str,
    target: str,
    local_to_machine: bool,
    machine_access_enabled: bool = False,
    expires_at: float | None = None,
    browser_owner: str | None = None,
    request_id: str = "",
    request_origin: str | None = None,
    browser_origin: str | None = None,
) -> str:
    """Sign the resolved caller, never headers supplied by the public client."""
    record = {field.name: getattr(principal, field.name) for field in fields(Principal)}
    record["grants"] = {scope: sorted(grants) for scope, grants in principal.grants.items()}
    record["machine_permissions"] = sorted(principal.machine_permissions)
    envelope = sign_envelope(
        {
            "format": _FORMAT,
            "method": method,
            "target": target,
            "principal": record,
            "localToMachine": local_to_machine,
            "machineAccessEnabled": machine_access_enabled,
            "browserOwner": browser_owner,
            "requestId": request_id,
            "requestOrigin": request_origin,
            "browserOrigin": browser_origin,
            "expiresAt": min(time.time() + _CONTEXT_LIFETIME, expires_at)
            if expires_at is not None
            else time.time() + _CONTEXT_LIFETIME,
        },
        key,
    )
    return base64.b64encode(envelope).decode("ascii")


def verify_caller(
    public_key: bytes,
    header: str,
    *,
    method: str,
    target: str,
) -> ForwardedCaller:
    """Accept only the pinned entry's assertion for this exact request target."""
    if len(header) > 32_768:
        raise ValueError("invalid forwarded caller")
    key_id = "sha256:" + hashlib.sha256(public_key).hexdigest()
    payload = verify_envelope(base64.b64decode(header, validate=True), {key_id: public_key})
    expiry = payload.get("expiresAt")
    local = payload.get("localToMachine")
    machine_access = payload.get("machineAccessEnabled")
    browser_owner = payload.get("browserOwner")
    request_id = payload.get("requestId")
    request_origin = payload.get("requestOrigin")
    browser_origin = payload.get("browserOrigin")
    record = payload.get("principal")
    now = time.time()
    if (
        set(payload)
        != {
            "format",
            "method",
            "target",
            "principal",
            "localToMachine",
            "machineAccessEnabled",
            "browserOwner",
            "requestId",
            "requestOrigin",
            "browserOrigin",
            "expiresAt",
        }
        or payload["format"] != _FORMAT
        or payload["method"] != method
        or payload["target"] != target
        or type(expiry) not in (int, float)
        or not now < cast(float, expiry) <= now + _CONTEXT_LIFETIME
        or type(local) is not bool
        or type(machine_access) is not bool
        or (browser_owner is not None and not isinstance(browser_owner, str))
        or not isinstance(request_id, str)
        or (request_origin is not None and not isinstance(request_origin, str))
        or (browser_origin is not None and not isinstance(browser_origin, str))
        or not isinstance(record, dict)
        or set(cast("dict[str, object]", record)) != {field.name for field in fields(Principal)}
    ):
        raise ValueError("invalid forwarded caller")
    # The pinned entry signs this versioned dataclass, including all scope and
    # credential bindings. Never recover a different identity from proxy headers.
    principal = Principal(**cast("dict[str, Any]", record))
    if principal.expires_at is not None and principal.expires_at <= now:
        raise ValueError("expired forwarded caller")
    return ForwardedCaller(
        principal,
        local,
        cast(float, expiry),
        machine_access,
        browser_owner,
        request_id,
        request_origin,
        browser_origin,
    )
