"""Provenance: where content can be obtained (DESIGN 3.12).

A provenance record is metadata *about an identity*: source URLs and
mirrors, license, free-form notes. It is what finally decouples "which
model does this workflow need" (a digest in the graph) from "where do I
get it" (records anyone can maintain, merge, and ship separately from
hand-made templates). A machine that lacks the bytes consults provenance,
fetches from a mirror it chooses, and verifies the digest it already knew
- the record is a *lead*, never an authority: verification is always
against the digest, so a wrong or malicious URL can waste bandwidth but
can never plant wrong bytes (fetch.py enforces this via AssetVault).

The library helper keeps the store, keyed by digest. Merging ordinary records
is additive because provenance accretes. Named source layers are replaceable
and removable so a subscription can withdraw only the leads it contributed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

from dinkster_library import LibraryClient, LibraryError

from .identity import AssetError, require_digest


@dataclass(frozen=True)
class ProvenanceRecord:
    """Everything known about where one identity's bytes can be obtained."""

    digest: str
    sources: tuple[str, ...] = ()
    license: str = ""
    note: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict[str, object])

    def __post_init__(self) -> None:
        require_digest(self.digest)

    def merged(self, other: ProvenanceRecord) -> ProvenanceRecord:
        """Union of two records for one digest: sources accrete in order
        (self's first), later non-empty scalars win."""
        seen = dict.fromkeys(self.sources)
        seen.update(dict.fromkeys(other.sources))
        return ProvenanceRecord(
            digest=self.digest,
            sources=tuple(seen),
            license=other.license or self.license,
            note=other.note or self.note,
            metadata={**self.metadata, **other.metadata},
        )

    def to_wire(self) -> dict[str, object]:
        return {
            "digest": self.digest,
            "sources": list(self.sources),
            "license": self.license,
            "note": self.note,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_wire(cls, wire: Mapping[str, object]) -> ProvenanceRecord | None:
        digest = wire.get("digest")
        if not isinstance(digest, str):
            return None
        sources_raw = wire.get("sources")
        sources = (
            tuple(str(url) for url in cast("list[object]", sources_raw))
            if isinstance(sources_raw, list)
            else ()
        )
        metadata_raw = wire.get("metadata")
        metadata = (
            {str(k): v for k, v in cast("Mapping[object, object]", metadata_raw).items()}
            if isinstance(metadata_raw, Mapping)
            else {}
        )
        try:
            return cls(
                digest=digest,
                sources=sources,
                license=str(wire.get("license", "")),
                note=str(wire.get("note", "")),
                metadata=metadata,
            )
        except Exception:  # noqa: BLE001 - malformed rows are skipped, not fatal
            return None


class ProvenanceStore:
    """Digest-keyed acquisition leads kept by the library helper.

    Reads always observe current rows, including the layers resolver
    subscriptions publish. Records remain additive. The helper belongs to its
    caller, not to this store.
    """

    def __init__(self, helper: LibraryClient) -> None:
        self._helper = helper

    def _call(self, operation: str, **arguments: object) -> dict[str, object]:
        try:
            return self._helper.call("sources.provenance." + operation, **arguments)
        except LibraryError as error:
            raise AssetError(str(error)) from error

    def _items(self, operation: str) -> list[object]:
        items: list[object] = []
        cursor = None
        while True:
            page = self._call(operation, limit=100, cursor=cursor)
            items.extend(cast("list[object]", page["items"]))
            cursor = page["cursor"]
            if cursor is None:
                return items

    @staticmethod
    def _record(value: object) -> ProvenanceRecord:
        record = ProvenanceRecord.from_wire(cast("Mapping[str, object]", value))
        if record is None:
            raise AssetError("library helper returned invalid provenance")
        return record

    def add(self, record: ProvenanceRecord) -> ProvenanceRecord:
        """Insert or additively merge; returns the stored record."""
        return self._record(self._call("add", record=record.to_wire())["record"])

    def get(self, digest: str) -> ProvenanceRecord | None:
        digest = require_digest(digest)
        value = self._call("get", digest=digest)["record"]
        return self._record(value) if value is not None else None

    def sources(self, digest: str) -> tuple[str, ...]:
        """Advisory URLs, best-first; unavailable metadata supplies no leads."""
        digest = require_digest(digest)
        try:
            record = self.get(digest)
        except (OSError, AssetError):
            return ()
        return record.sources if record is not None else ()

    def records(self) -> tuple[ProvenanceRecord, ...]:
        return tuple(self._record(value) for value in self._items("list"))
