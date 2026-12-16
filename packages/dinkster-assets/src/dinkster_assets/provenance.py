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

The store can use the library helper or a legacy JSON file keyed by digest.
Merging ordinary records is additive because provenance accretes. Named source
layers are replaceable and removable so a subscription can withdraw only the
leads it contributed.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from dinkster_library import LibraryClient, LibraryError
from dinkster_store.primitives import open_read, replace_file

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
    """Digest-keyed acquisition leads in a helper or a legacy JSON file.

    Helper-backed reads always observe current rows. Named source layers can
    be replaced or removed as a unit, while ordinary records remain additive.
    A supplied helper belongs to its caller, not to this store.
    """

    def __init__(self, path: Path | str | LibraryClient) -> None:
        self._helper = path if isinstance(path, LibraryClient) else None
        self._lock = threading.RLock()
        self._records: dict[str, ProvenanceRecord] = {}
        self._source_records: dict[str, dict[str, ProvenanceRecord]] = {}
        if isinstance(path, LibraryClient):
            return
        self._path = Path(path)
        try:
            with open_read(self._path, encoding="utf-8") as handle:
                loaded: object = json.load(handle)
        except (OSError, ValueError):
            return
        if isinstance(loaded, list):
            self._records = self._load_records(cast("list[object]", loaded))
            return
        if not isinstance(loaded, Mapping):
            return
        loaded_wire = cast("Mapping[str, object]", loaded)
        if loaded_wire.get("dinksterProvenance") != 1:
            return
        records = loaded_wire.get("records")
        if isinstance(records, list):
            self._records = self._load_records(cast("list[object]", records))
        source_records = loaded_wire.get("sourceRecords")
        if not isinstance(source_records, Mapping):
            return
        for source, rows in cast("Mapping[object, object]", source_records).items():
            if isinstance(source, str) and source and isinstance(rows, list):
                self._source_records[source] = self._load_records(cast("list[object]", rows))

    @staticmethod
    def _load_records(rows: list[object]) -> dict[str, ProvenanceRecord]:
        records: dict[str, ProvenanceRecord] = {}
        for row in rows:
            if isinstance(row, Mapping):
                record = ProvenanceRecord.from_wire(cast("Mapping[str, object]", row))
                if record is not None:
                    records[record.digest] = record
        return records

    def _call(self, operation: str, **arguments: object) -> dict[str, object]:
        assert self._helper is not None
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
        if self._helper is not None:
            return self._record(self._call("add", record=record.to_wire())["record"])
        with self._lock:
            existing = self._records.get(record.digest)
            merged = existing.merged(record) if existing is not None else record
            self._records[record.digest] = merged
            try:
                self._save()
            except OSError:
                if existing is None:
                    del self._records[record.digest]
                else:
                    self._records[record.digest] = existing
                raise
            return self._merged_record(record.digest)

    def replace_source(self, source: str, records: tuple[ProvenanceRecord, ...]) -> None:
        """Replace every record contributed by one removable source."""
        if not source:
            raise ValueError("provenance source must be non-empty")
        if self._helper is not None:
            self._call("replace", source=source, records=[record.to_wire() for record in records])
            return
        replacement: dict[str, ProvenanceRecord] = {}
        for record in records:
            existing = replacement.get(record.digest)
            replacement[record.digest] = existing.merged(record) if existing is not None else record
        with self._lock:
            if self._source_records.get(source) == replacement or (
                not replacement and source not in self._source_records
            ):
                return
            existing = self._source_records.get(source)
            if replacement:
                self._source_records[source] = replacement
            else:
                self._source_records.pop(source, None)
            try:
                self._save()
            except OSError:
                if existing is None:
                    self._source_records.pop(source, None)
                else:
                    self._source_records[source] = existing
                raise

    def remove_source(self, source: str) -> bool:
        """Remove one named source without disturbing any other records."""
        if self._helper is not None:
            return cast(bool, self._call("remove", source=source)["removed"])
        with self._lock:
            if source not in self._source_records:
                return False
            existing = self._source_records.pop(source)
            try:
                self._save()
            except OSError:
                self._source_records[source] = existing
                raise
            return True

    def source_names(self) -> tuple[str, ...]:
        if self._helper is not None:
            return tuple(cast("list[str]", self._items("layers")))
        with self._lock:
            return tuple(self._source_records)

    def _merged_record(self, digest: str) -> ProvenanceRecord:
        record = self._records.get(digest)
        for records in self._source_records.values():
            contributed = records.get(digest)
            if contributed is not None:
                record = contributed if record is None else record.merged(contributed)
        assert record is not None
        return record

    def get(self, digest: str) -> ProvenanceRecord | None:
        digest = require_digest(digest)
        if self._helper is not None:
            value = self._call("get", digest=digest)["record"]
            return self._record(value) if value is not None else None
        with self._lock:
            if digest not in self._records and not any(
                digest in records for records in self._source_records.values()
            ):
                return None
            return self._merged_record(digest)

    def sources(self, digest: str) -> tuple[str, ...]:
        """Advisory URLs, best-first; unavailable metadata supplies no leads."""
        digest = require_digest(digest)
        try:
            record = self.get(digest)
        except (OSError, AssetError):
            return ()
        return record.sources if record is not None else ()

    def records(self) -> tuple[ProvenanceRecord, ...]:
        if self._helper is not None:
            return tuple(self._record(value) for value in self._items("list"))
        with self._lock:
            digests = set(self._records)
            for records in self._source_records.values():
                digests.update(records)
            return tuple(self._merged_record(digest) for digest in sorted(digests))

    def _save(self) -> None:
        serialized = json.dumps(
            {
                "dinksterProvenance": 1,
                "records": [self._records[digest].to_wire() for digest in sorted(self._records)],
                "sourceRecords": {
                    source: [records[digest].to_wire() for digest in sorted(records)]
                    for source, records in self._source_records.items()
                },
            },
            indent=1,
        )
        tmp = self._path.with_name(self._path.name + f".tmp-{os.getpid()}")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp.write_text(serialized, "utf-8")
            replace_file(tmp, self._path, durable=False)
        except OSError:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise
