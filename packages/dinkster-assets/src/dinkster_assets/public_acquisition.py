"""Durable evidence for verified acquisition from public HTTPS sources."""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, cast
from urllib.parse import urlsplit

from dinkster_library import LibraryClient, LibraryError

from .fetch import FetchResult
from .identity import AssetError, require_digest

PUBLIC_ACQUISITION_RECEIPT_VERSION = 1
PUBLIC_ACQUISITION_MAX_URL = 4096

PublicSourceType = Literal[
    "official-provider",
    "declarative-resolver",
    "code-resolver",
    "manual",
]
_SOURCE_TYPES = frozenset({"official-provider", "declarative-resolver", "code-resolver", "manual"})
_RECEIPT_FIELDS = {
    "version",
    "receiptId",
    "digest",
    "sizeBytes",
    "sourceType",
    "sourceId",
    "sourceRevision",
    "listedUrl",
    "finalUrl",
    "fetchedAt",
}


def _opaque(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise AssetError(f"{field} must be a non-empty trimmed string")
    if len(value) > 512 or any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise AssetError(f"{field} must be bounded and contain no control characters")
    return value


def _timestamp(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssetError(f"{field} must be a finite non-negative timestamp")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise AssetError(f"{field} must be a finite non-negative timestamp") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise AssetError(f"{field} must be a finite non-negative timestamp")
    return parsed


def _size(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AssetError("sizeBytes must be a non-negative integer")
    return value


def _public_url(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise AssetError(f"{field} must be a public HTTPS URL")
    if len(value) > PUBLIC_ACQUISITION_MAX_URL or any(
        character.isspace() or ord(character) < 32 for character in value
    ):
        raise AssetError(f"{field} must contain no whitespace or control characters")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise AssetError(f"{field} is malformed") from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.netloc.rsplit("@", 1)[-1].endswith(":")
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise AssetError(f"{field} must use HTTPS without userinfo, query, or fragment")
    return value


@dataclass(frozen=True)
class PublicAcquisitionSourceV1:
    """Trusted listing identity used to attempt receipt-bearing acquisition."""

    digest: str
    size_bytes: int
    source_type: PublicSourceType
    source_id: str
    source_revision: str
    listed_urls: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "digest", require_digest(self.digest))
        object.__setattr__(self, "size_bytes", _size(self.size_bytes))
        if self.source_type not in _SOURCE_TYPES:
            raise AssetError(f"unknown public source type: {self.source_type!r}")
        object.__setattr__(self, "source_id", _opaque(self.source_id, "sourceId"))
        object.__setattr__(
            self,
            "source_revision",
            _opaque(self.source_revision, "sourceRevision"),
        )
        urls = tuple(_public_url(url, "listedUrl") for url in self.listed_urls)
        if not urls or len(urls) != len(set(urls)):
            raise AssetError("listed URLs must be a non-empty unique sequence")
        object.__setattr__(self, "listed_urls", urls)


@dataclass(frozen=True)
class PublicAcquisitionReceiptV1:
    version: int
    receipt_id: str
    digest: str
    size_bytes: int
    source_type: PublicSourceType
    source_id: str
    source_revision: str
    listed_url: str
    final_url: str
    fetched_at: float

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != PUBLIC_ACQUISITION_RECEIPT_VERSION:
            raise AssetError(f"unsupported public acquisition receipt version {self.version}")
        receipt_id = _opaque(self.receipt_id, "receiptId")
        if len(receipt_id) != 32 or any(
            character not in "0123456789abcdef" for character in receipt_id
        ):
            raise AssetError("receiptId must be 32 lowercase hexadecimal characters")
        object.__setattr__(self, "receipt_id", receipt_id)
        object.__setattr__(self, "digest", require_digest(self.digest))
        object.__setattr__(self, "size_bytes", _size(self.size_bytes))
        if self.source_type not in _SOURCE_TYPES:
            raise AssetError(f"unknown public source type: {self.source_type!r}")
        object.__setattr__(self, "source_id", _opaque(self.source_id, "sourceId"))
        object.__setattr__(
            self,
            "source_revision",
            _opaque(self.source_revision, "sourceRevision"),
        )
        object.__setattr__(self, "listed_url", _public_url(self.listed_url, "listedUrl"))
        object.__setattr__(self, "final_url", _public_url(self.final_url, "finalUrl"))
        object.__setattr__(self, "fetched_at", _timestamp(self.fetched_at, "fetchedAt"))

    def to_wire(self) -> dict[str, object]:
        return {
            "version": self.version,
            "receiptId": self.receipt_id,
            "digest": self.digest,
            "sizeBytes": self.size_bytes,
            "sourceType": self.source_type,
            "sourceId": self.source_id,
            "sourceRevision": self.source_revision,
            "listedUrl": self.listed_url,
            "finalUrl": self.final_url,
            "fetchedAt": self.fetched_at,
        }

    @classmethod
    def from_wire(cls, wire: Mapping[str, object]) -> PublicAcquisitionReceiptV1:
        if set(wire) != _RECEIPT_FIELDS:
            raise AssetError("public acquisition receipt fields do not match version 1")
        return cls(
            version=cast("int", wire["version"]),
            receipt_id=cast("str", wire["receiptId"]),
            digest=cast("str", wire["digest"]),
            size_bytes=cast("int", wire["sizeBytes"]),
            source_type=cast("PublicSourceType", wire["sourceType"]),
            source_id=cast("str", wire["sourceId"]),
            source_revision=cast("str", wire["sourceRevision"]),
            listed_url=cast("str", wire["listedUrl"]),
            final_url=cast("str", wire["finalUrl"]),
            fetched_at=cast("float", wire["fetchedAt"]),
        )


class PublicAcquisitionReceiptStore:
    """Verified receipts kept by a caller-owned library helper."""

    def __init__(
        self,
        helper: LibraryClient,
        *,
        clock: Callable[[], float] = time.time,
        id_factory: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self._helper = helper
        self._clock = clock
        self._id_factory = id_factory

    def record(
        self,
        source: PublicAcquisitionSourceV1,
        result: FetchResult,
    ) -> PublicAcquisitionReceiptV1:
        """Persist a receipt only for a complete verified public fetch result."""
        if not result.public_https_verified:
            raise AssetError("fetch result does not prove a public HTTPS chain")
        if result.digest != source.digest:
            raise AssetError("fetch result digest does not match the trusted declaration")
        if result.listed_url not in source.listed_urls:
            raise AssetError("fetch result does not match the trusted listed URL")
        if result.size_bytes != source.size_bytes:
            raise AssetError("fetch result size does not match the trusted declaration")
        receipt = PublicAcquisitionReceiptV1(
            version=PUBLIC_ACQUISITION_RECEIPT_VERSION,
            receipt_id=self._id_factory(),
            digest=source.digest,
            size_bytes=source.size_bytes,
            source_type=source.source_type,
            source_id=source.source_id,
            source_revision=source.source_revision,
            listed_url=result.listed_url,
            final_url=result.final_url,
            fetched_at=_timestamp(self._clock(), "receipt clock"),
        )
        try:
            stored = self._helper.call("sources.receipts.put", receipt=receipt.to_wire())
        except LibraryError as error:
            raise AssetError(str(error)) from error
        if not stored["created"]:
            raise AssetError("public acquisition receipt id already exists")
        return receipt

    def records(self, digest: str | None = None) -> tuple[PublicAcquisitionReceiptV1, ...]:
        if digest is not None:
            digest = require_digest(digest)
        receipts: list[PublicAcquisitionReceiptV1] = []
        cursor = None
        while True:
            try:
                page = self._helper.call(
                    "sources.receipts.list", digest=digest, limit=100, cursor=cursor
                )
            except LibraryError as error:
                raise AssetError(str(error)) from error
            for row in cast("list[dict[str, object]]", page["items"]):
                # Parsing a v1 view must not rewrite the helper's raw extensions.
                receipts.append(
                    PublicAcquisitionReceiptV1.from_wire({key: row[key] for key in _RECEIPT_FIELDS})
                )
            cursor = page["cursor"]
            if cursor is None:
                return tuple(receipts)

    def matching(self, source: PublicAcquisitionSourceV1) -> tuple[PublicAcquisitionReceiptV1, ...]:
        return tuple(
            receipt
            for receipt in self.records(source.digest)
            if receipt.size_bytes == source.size_bytes
            and receipt.source_type == source.source_type
            and receipt.source_id == source.source_id
            and receipt.source_revision == source.source_revision
            and receipt.listed_url in source.listed_urls
        )
