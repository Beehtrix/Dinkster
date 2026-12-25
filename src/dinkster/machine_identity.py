"""Account machine proofs between remote worker services and engines.

A worker service on a signed-in install keeps a short-lived issuer assertion
binding its machine key to the TLS certificate it serves, and signs each
engine nonce with that key (:class:`AccountMachineProver`). The engine checks
both against its own configured identity issuer only, then asks the issuer
whether the enrollment is still active (:class:`IdentityMachineIssuer`).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import aiohttp
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding
from dinkster_store.primitives import read_bytes
from dinkster_workers.remote import machine_hello_message

from .account import AccountSession
from .services import resolve_services

log = logging.getLogger("dinkster.machine_identity")

AUDIENCE = "dinkster-machine"
TOKEN_USE = "machine_identity"
MAX_LIFETIME_SECONDS = 300
_ISSUED_AT_LEEWAY_SECONDS = 30
_RETRY_SECONDS = 30.0
_RENEW_BEFORE_SECONDS = 60
_MIN_RENEW_SECONDS = 5.0
_JWKS_TTL_SECONDS = 300.0
_UNKNOWN_KID_REFRESH_SECONDS = 5.0
_MAX_ASSERTION_LENGTH = 8192
_HEX64 = re.compile(r"[0-9a-f]{64}")
_KEY_X = re.compile(r"[A-Za-z0-9_-]{43}")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def certificate_sha256(path: Path) -> str:
    """SHA-256 hex of the leaf DER certificate a TLS service presents from ``path``."""
    leaf = x509.load_pem_x509_certificates(read_bytes(path))[0]
    return hashlib.sha256(leaf.public_bytes(Encoding.DER)).hexdigest()


@dataclass(frozen=True)
class _Assertion:
    token: str
    session_id: str


class AccountMachineProver:
    """Prove a worker service's machine belongs to the account signed in on its install."""

    def __init__(self, account: AccountSession, certificate_sha256: str) -> None:
        self._account = account
        self._certificate = certificate_sha256
        self._current: _Assertion | None = None

    @classmethod
    def from_environment(cls, install_root: Path, certificate: Path) -> AccountMachineProver:
        services = resolve_services(
            os.environ.get("DINKSTER_SERVICES", "production"),
            identity_base=os.environ.get("DINKSTER_ACCOUNT_IDENTITY_BASE"),
            catalog_base=os.environ.get("DINKSTER_REMOTE_CATALOG_BASE"),
            gateway_base=os.environ.get("DINKSTER_REMOTE_GATEWAY_BASE"),
            machine_client_id=os.environ.get("DINKSTER_ACCOUNT_MACHINE_CLIENT_ID"),
        )
        return cls(
            AccountSession(services, install_root=install_root), certificate_sha256(certificate)
        )

    async def maintain(self) -> None:
        enrollment: str | None = None
        while True:
            try:
                result = await asyncio.to_thread(
                    self._account.machine_assertion, self._certificate, enrollment
                )
            except Exception as exc:  # noqa: BLE001 - keep proving after any failure
                # A busy account lock or an unreachable issuer: keep the current
                # assertion, which engines refuse once it expires, and enroll
                # afresh on the next attempt.
                log.warning("machine account proof renewal failed: %s", exc)
                enrollment = None
                await asyncio.sleep(_RETRY_SECONDS)
                continue
            if result is None:
                # Not signed in with machine permission: answer no proof.
                self._current = None
                enrollment = None
                await asyncio.sleep(_RETRY_SECONDS)
                continue
            token, enrollment, session_id = result
            self._current = _Assertion(token, session_id)
            try:
                expires = json.loads(_b64decode(token.split(".")[1]))["exp"]
                wait = float(expires) - time.time() - _RENEW_BEFORE_SECONDS
            except (IndexError, KeyError, TypeError, ValueError):
                wait = 0.0
            await asyncio.sleep(max(wait, _MIN_RENEW_SECONDS))

    async def prove(self, engine_instance_id: str, nonce: bytes) -> Mapping[str, str] | None:
        current = self._current
        if current is None:
            return None
        signature = await asyncio.to_thread(
            self._account.machine_signature,
            current.session_id,
            machine_hello_message(engine_instance_id, nonce, self._certificate),
        )
        if signature is None:
            # Signed out or replaced: stop answering until a new enrollment.
            if self._current is current:
                self._current = None
            return None
        return {"assertion": current.token, "signature": _b64encode(signature)}


class IdentityMachineIssuer:
    """The engine's configured identity issuer; peers never choose an issuer or key URL."""

    def __init__(self, issuer: str, *, timeout: float = 10.0) -> None:
        self._issuer = issuer.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=timeout)
        self._keys: dict[str, Ed25519PublicKey] = {}
        self._keys_expire = 0.0
        self._fetched = 0.0
        self._lock = asyncio.Lock()
        self._client: aiohttp.ClientSession | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    def _http_client(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        if (
            self._client is None
            or self._client.closed
            or self._client_loop is not loop
            or loop.is_closed()
        ):
            self._client = aiohttp.ClientSession(timeout=self._timeout)
            self._client_loop = loop
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.closed:
            await self._client.close()
        self._client = None
        self._client_loop = None

    async def _key(self, kid: str) -> Ed25519PublicKey | None:
        now = time.monotonic()
        if kid in self._keys and now < self._keys_expire:
            return self._keys[kid]
        async with self._lock:
            now = time.monotonic()
            if kid in self._keys and now < self._keys_expire:
                return self._keys[kid]
            if now < self._keys_expire and now - self._fetched < _UNKNOWN_KID_REFRESH_SECONDS:
                return None
            self._fetched = now
            client = self._http_client()
            async with client.get(self._issuer + "/.well-known/jwks.json") as response:
                response.raise_for_status()
                document = await response.json()
            keys: dict[str, Ed25519PublicKey] = {}
            for raw in cast("list[dict[str, object]]", document["keys"]):
                if not isinstance(raw, dict):
                    continue
                if (
                    raw.get("kty") == "OKP"
                    and raw.get("crv") == "Ed25519"
                    and raw.get("alg") in (None, "Ed25519")
                    and raw.get("use") in (None, "sig")
                    and type(raw.get("kid")) is str
                    and type(raw.get("x")) is str
                ):
                    try:
                        keys[cast(str, raw["kid"])] = Ed25519PublicKey.from_public_bytes(
                            _b64decode(cast(str, raw["x"]))
                        )
                    except (ValueError, binascii.Error):
                        continue
            self._keys = keys
            self._keys_expire = time.monotonic() + _JWKS_TTL_SECONDS
            return keys.get(kid)

    async def verify(
        self, assertion: str, message: bytes, signature: str
    ) -> Mapping[str, object] | None:
        try:
            if len(assertion) > _MAX_ASSERTION_LENGTH:
                return None
            encoded_header, encoded_claims, encoded_signature = assertion.split(".")
            header = json.loads(_b64decode(encoded_header))
            if (
                not isinstance(header, dict)
                or header.get("alg") != "Ed25519"
                or header.get("typ", "JWT") != "JWT"
                or type(header.get("kid")) is not str
            ):
                return None
            key = await self._key(cast("dict[str, str]", header)["kid"])
            if key is None:
                return None
            key.verify(
                _b64decode(encoded_signature), f"{encoded_header}.{encoded_claims}".encode("ascii")
            )
            claims = json.loads(_b64decode(encoded_claims))
            if not isinstance(claims, dict):
                return None
            claims = cast("dict[str, object]", claims)
            now = int(time.time())
            issued, expires = claims.get("iat"), claims.get("exp")
            jwk = claims.get("jwk")
            if (
                claims.get("iss") != self._issuer
                or claims.get("aud") != AUDIENCE
                or claims.get("token_use") != TOKEN_USE
                or type(issued) is not int
                or type(expires) is not int
                or not issued - _ISSUED_AT_LEEWAY_SECONDS <= now < expires
                or not 0 < expires - issued <= MAX_LIFETIME_SECONDS
                or type(claims.get("sub")) is not str
                or not claims["sub"]
                or claims.get("class") not in ("account", "service")
                or type(claims.get("certificate_sha256")) is not str
                or _HEX64.fullmatch(cast(str, claims["certificate_sha256"])) is None
                or not isinstance(jwk, dict)
                or set(cast("dict[str, object]", jwk)) != {"kty", "crv", "x"}
                or cast("dict[str, object]", jwk).get("kty") != "OKP"
                or cast("dict[str, object]", jwk).get("crv") != "Ed25519"
                or type(cast("dict[str, object]", jwk).get("x")) is not str
                or _KEY_X.fullmatch(cast("dict[str, str]", jwk)["x"]) is None
            ):
                return None
            Ed25519PublicKey.from_public_bytes(_b64decode(cast("dict[str, str]", jwk)["x"])).verify(
                _b64decode(signature), message
            )
            return claims
        except (
            InvalidSignature,
            ValueError,
            binascii.Error,
            KeyError,
            TypeError,
            aiohttp.ClientError,
            TimeoutError,
        ):
            return None

    async def active(self, assertion: str) -> bool:
        try:
            client = self._http_client()
            async with client.post(
                self._issuer + "/machines/status", json={"assertion": assertion}
            ) as response:
                if response.status != 200:
                    return False
                document = await response.json()
        except (aiohttp.ClientError, TimeoutError, ValueError):
            return False
        return isinstance(document, dict) and document.get("active") is True
