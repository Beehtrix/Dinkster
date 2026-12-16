"""Library reference reservations and engine-owned reference manifests."""

from __future__ import annotations

import bisect
import json
import re
import sqlite3
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from filelock import FileLock, Timeout

from .client import LibraryError


def _digest(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"blake3:[0-9a-f]{64}", value) is None:
        raise LibraryError("references", "asset reference is invalid")
    return value


def dependency_closure(db: sqlite3.Connection, roots: set[str]) -> set[str]:
    roots = set(roots)
    pending = list(roots)
    while pending:
        row = db.execute(
            "SELECT document FROM dependency_manifests WHERE digest=?", (pending.pop(),)
        ).fetchone()
        if row is None:
            continue
        loaded = json.loads(row[0])
        if not isinstance(loaded, list):
            raise LibraryError("references", "asset dependencies are invalid")
        for raw_dependency in cast("list[object]", loaded):
            if not isinstance(raw_dependency, dict):
                raise LibraryError("references", "asset dependency is invalid")
            dependency = cast("dict[str, object]", raw_dependency)
            child = _digest(dependency.get("digest"))
            if child not in roots:
                roots.add(child)
                pending.append(child)
    return roots


def _manifest(raw: str) -> dict[str, object]:
    value: object = json.loads(raw)
    if not isinstance(value, dict):
        raise LibraryError("references", "engine reference manifest is invalid")
    document = cast("dict[str, object]", value)
    revision = document.get("revision")
    if type(revision) is not int or revision < 1:
        raise LibraryError("references", "engine reference revision is invalid")
    return document


def _vaults(value: object) -> set[Path]:
    if not isinstance(value, list):
        raise LibraryError("invalid", "engine produced vaults must be a list")
    roots: set[Path] = set()
    for item in cast("list[object]", value):
        if not isinstance(item, str) or not Path(item).is_absolute() or ".." in Path(item).parts:
            raise LibraryError("invalid", "engine produced vault directories must be absolute")
        roots.add(Path(item))
    return roots


def require_engine_vaults(db: sqlite3.Connection, engine: str, selected: object) -> None:
    row = db.execute(
        "SELECT document FROM engine_reference_manifests WHERE engine=?", (engine,)
    ).fetchone()
    assert row is not None
    if not _vaults(_manifest(row[0]).get("vaults", [])) <= _vaults(selected):
        raise LibraryError("references", "include every retained engine produced vault")


class References:
    def __init__(self, root: Path) -> None:
        self._root = root
        self._lock = FileLock(root / "records-references.lock")
        self._lease: str | None = None
        self._snapshot: tuple[str, ...] = ()
        self._engine: str | None = None
        self._engine_lock: FileLock | None = None
        self._suspended_manifest: str | None = None

    @property
    def engine_id(self) -> str:
        if self._engine is None:
            raise LibraryError("invalid", "attach this helper to its engine first")
        return self._engine

    @contextmanager
    def writing(self) -> Generator[None]:
        # Collection snapshots cannot change, even through their own helper.
        if self._lease is not None:
            raise LibraryError("busy", "asset references are reserved for collection")
        try:
            with self._lock.acquire(timeout=30):
                yield
        except Timeout as error:
            raise LibraryError("busy", "asset references are reserved for collection") from error

    def close(self) -> None:
        self._release()
        if self._engine_lock is not None:
            self._engine_lock.release()
            self._engine_lock = None
        self._engine = None
        self._suspended_manifest = None

    @property
    def reserved(self) -> bool:
        return self._lease is not None

    def suspend(self, db: sqlite3.Connection) -> None:
        if self.reserved:
            raise LibraryError("busy", "asset references are reserved for collection")
        if self._engine_lock is not None:
            row = db.execute(
                "SELECT document FROM engine_reference_manifests WHERE engine=?", (self._engine,)
            ).fetchone()
            if row is None:
                raise LibraryError("references", "the engine reference binding was removed")
            self._suspended_manifest = row[0]
            self._engine_lock.release()
            self._engine_lock = None

    def resume(self, db: sqlite3.Connection) -> None:
        if self._engine is None:
            return
        lock = FileLock(self._root / f"engine-references-{self._engine}.lock")
        try:
            lock.acquire(timeout=0)
        except Timeout as error:
            raise LibraryError("disconnected", "the engine reference publisher changed") from error
        try:
            row = db.execute(
                "SELECT document FROM engine_reference_manifests WHERE engine=?", (self._engine,)
            ).fetchone()
            if row is None or row[0] != self._suspended_manifest:
                raise LibraryError("disconnected", "the engine reference binding changed")
            self._engine_lock = lock
            self._suspended_manifest = None
        except BaseException:
            lock.release()
            raise

    def _release(self) -> None:
        if self._lease is not None:
            self._lock.release()
            self._lease = None
            self._snapshot = ()

    def _lifetime_held(self, engine: str, token: object) -> bool:
        if not isinstance(token, str) or re.fullmatch(r"[0-9a-f]{32}", token) is None:
            raise LibraryError("invalid", "engine lifetime must be 32 lowercase hex digits")
        from ._engine_lifetime import held

        try:
            return held(self._root, engine, token)
        except OSError as error:
            raise LibraryError("references", "engine lifetime cannot be verified") from error

    def recover_stopped(self, db: sqlite3.Connection) -> int:
        """Called under writing(); never infer parent exit from a dead helper alone."""
        from .asset_identity import AssetError
        from .produced_assets import ProducedAssetInventory
        from .produced_collection import claim_produced_vaults

        recovered = 0
        for engine, raw in db.execute(
            "SELECT engine,document FROM engine_reference_manifests ORDER BY engine"
        ).fetchall():
            document = _manifest(raw)
            if engine == self._engine or "lifetime" not in document or document.get("recovered"):
                continue
            publisher = FileLock(self._root / f"engine-references-{engine}.lock")
            try:
                publisher.acquire(timeout=0)
            except Timeout:
                continue
            try:
                if self._lifetime_held(engine, document["lifetime"]):
                    continue
                # Incomplete views may omit produced roots. A complete view
                # already names them and must not pin unrelated peer output.
                with claim_produced_vaults(document.get("vaults")) as roots:
                    inventory = [
                        row for root in roots for row in ProducedAssetInventory(root).entries()
                    ]
                    if document.get("complete") is not True:
                        document["digests"] = sorted(
                            {_digest(value) for value in cast(list[object], document["digests"])}
                            | {row.digest for row in inventory}
                        )
                    document.update(complete=True, recovered=True)
                    document["revision"] = cast(int, document["revision"]) + 1
                    with db:
                        db.execute("BEGIN IMMEDIATE")
                        db.execute(
                            "UPDATE engine_reference_manifests SET document=? WHERE engine=?",
                            (json.dumps(document, allow_nan=False), engine),
                        )
                        db.execute(
                            "INSERT INTO changes(kind,id,revision) "
                            "VALUES ('engine-references',?,?)",
                            (engine, document["revision"]),
                        )
                recovered += 1
            except (AssetError, OSError) as error:
                raise LibraryError(
                    "references", "stopped engine vaults cannot be inspected"
                ) from error
            finally:
                publisher.release()
        return recovered

    def engine(
        self, db: sqlite3.Connection, operation: str, arguments: dict[str, object]
    ) -> dict[str, object]:
        if operation == "references.engine.attach":
            identifier = arguments.get("engine")
            if (
                set(arguments) - {"engine", "lifetime"}
                or not isinstance(identifier, str)
                or re.fullmatch(r"[0-9a-f]{32}", identifier) is None
            ):
                raise LibraryError("invalid", "engine identity must be 32 lowercase hex digits")
            if self._engine is not None:
                raise LibraryError("invalid", "this helper is already bound to an engine")
            lock = FileLock(self._root / f"engine-references-{identifier}.lock")
            try:
                lock.acquire(timeout=0)
            except Timeout as error:
                raise LibraryError(
                    "busy", "this engine already has a reference publisher"
                ) from error
            try:
                with self.writing(), db:
                    row = db.execute(
                        "SELECT document FROM engine_reference_manifests WHERE engine=?",
                        (identifier,),
                    ).fetchone()
                    document: dict[str, object] = (
                        _manifest(row[0])
                        if row
                        else {"engine": identifier, "revision": 0, "digests": []}
                    )
                    lifetime = arguments.get("lifetime")
                    if previous := document.get("lifetime"):
                        if self._lifetime_held(identifier, previous):
                            raise LibraryError("busy", "the previous engine is still running")
                        if lifetime is None:
                            raise LibraryError("invalid", "this engine requires a lifetime binding")
                    if "lifetime" in arguments:
                        if not self._lifetime_held(identifier, lifetime):
                            raise LibraryError(
                                "references", "hold the engine lifetime before attaching"
                            )
                        document["lifetime"] = lifetime
                    # A bound lifetime must end before resetting its pending
                    # reads and streams. Helper death alone does not prove that.
                    db.execute("BEGIN IMMEDIATE")
                    document["revision"] = cast(int, document["revision"]) + 1
                    document["complete"] = False
                    document.pop("recovered", None)
                    db.execute(
                        "INSERT INTO engine_reference_manifests VALUES (?,?) "
                        "ON CONFLICT(engine) DO UPDATE SET document=excluded.document",
                        (identifier, json.dumps(document, allow_nan=False)),
                    )
                    db.execute(
                        "INSERT INTO changes(kind,id,revision) VALUES ('engine-references',?,?)",
                        (identifier, document["revision"]),
                    )
                self._engine, self._engine_lock = identifier, lock
                return {"manifest": document}
            except BaseException:
                lock.release()
                raise
        if operation not in ("references.engine.get", "references.engine.patch"):
            raise LibraryError("operation", f"unknown library operation: {operation}")
        if self._engine is None:
            raise LibraryError("invalid", "attach this helper to its engine first")
        allowed: set[str] = set() if operation.endswith(".get") else {"revision", "patch"}
        if set(arguments) - allowed:
            raise LibraryError("invalid", "unknown engine reference field")
        if operation.endswith(".get"):
            row = db.execute(
                "SELECT document FROM engine_reference_manifests WHERE engine=?", (self._engine,)
            ).fetchone()
            assert row is not None
            return {"manifest": _manifest(row[0])}
        with self.writing(), db:
            row = db.execute(
                "SELECT document FROM engine_reference_manifests WHERE engine=?", (self._engine,)
            ).fetchone()
            assert row is not None
            document = _manifest(row[0])
            revision = arguments.get("revision")
            if type(revision) is not int or revision != document["revision"]:
                raise LibraryError("stale", "engine references changed; read them again")
            patch = arguments.get("patch")
            if not isinstance(patch, dict) or set(cast("dict[str, object]", patch)) - {
                "digests",
                "complete",
                "vaults",
            }:
                raise LibraryError("invalid", "unknown engine reference patch field")
            fields = dict(cast("dict[str, object]", patch))
            if "digests" in fields:
                digests = fields["digests"]
                if not isinstance(digests, list):
                    raise LibraryError("invalid", "engine reference digests must be a list")
                fields["digests"] = sorted(
                    {_digest(value) for value in cast("list[object]", digests)}
                )
            if "complete" in fields and type(fields["complete"]) is not bool:
                raise LibraryError("invalid", "engine reference completeness must be a boolean")
            if "vaults" in fields:
                from .produced_scratch import is_link_or_junction

                roots: list[Path] = []
                try:
                    # Keep the previous spelling when two paths name one vault.
                    # Missing locations remain protected, not inferred empty.
                    for root in (
                        *sorted(_vaults(document.get("vaults", []))),
                        *sorted(_vaults(fields["vaults"])),
                    ):
                        if any(is_link_or_junction(path) for path in (root, *root.parents)):
                            raise LibraryError(
                                "invalid", "engine produced vaults must not contain links"
                            )
                        if root.exists():
                            identity = root.stat()
                            if identity.st_dev == 0 or identity.st_ino == 0:
                                raise LibraryError(
                                    "references", "produced vault identity is unavailable"
                                )
                        if not any(
                            root == previous
                            or (root.exists() and previous.exists() and root.samefile(previous))
                            for previous in roots
                        ):
                            roots.append(root)
                except OSError as error:
                    raise LibraryError(
                        "references", "produced vault identity is unavailable"
                    ) from error
                fields["vaults"] = [str(root) for root in sorted(roots)]
            # Filesystem identity checks run under the reference barrier, not a
            # SQLite transaction. Reread the authoritative document for the write.
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT document FROM engine_reference_manifests WHERE engine=?", (self._engine,)
            ).fetchone()
            assert row is not None
            document = _manifest(row[0])
            if revision != document["revision"]:
                raise LibraryError("stale", "engine references changed; read them again")
            document.update(fields)
            document["revision"] = cast(int, document["revision"]) + 1
            db.execute(
                "UPDATE engine_reference_manifests SET document=? WHERE engine=?",
                (json.dumps(document, allow_nan=False), self._engine),
            )
            db.execute(
                "INSERT INTO changes(kind,id,revision) VALUES ('engine-references',?,?)",
                (self._engine, document["revision"]),
            )
            return {"manifest": document}

    def dispatch(
        self,
        db: sqlite3.Connection,
        operation: str,
        arguments: dict[str, object],
        *,
        progress: Callable[[], None] | None = None,
    ) -> dict[str, object]:
        if operation.startswith("references.engine."):
            return self.engine(db, operation, arguments)
        if operation == "references.acquire":
            if set(arguments) - {"limit"}:
                raise LibraryError("invalid", "unknown asset reference field")
            if self._lease is not None:
                raise LibraryError("busy", "this helper already holds asset references")
            try:
                self._lock.acquire(timeout=0)
            except Timeout as error:
                raise LibraryError("busy", "asset references are already reserved") from error
            try:
                roots: set[str] = set()
                for (raw,) in db.execute(
                    "SELECT document FROM finished_history WHERE deleted=0"
                ).fetchall():
                    loaded: object = json.loads(raw)
                    if not isinstance(loaded, dict):
                        raise LibraryError("references", "history record is invalid")
                    document = cast("dict[str, object]", loaded)
                    source = document.get("sourceDocument", "")
                    if source != "":
                        roots.add(_digest(source))
                    digests = document.get("assetDigests")
                    if not isinstance(digests, list):
                        raise LibraryError("references", "history asset references are unknown")
                    roots.update(_digest(value) for value in cast("list[object]", digests))
                for (raw,) in db.execute(
                    "SELECT document FROM engine_reference_manifests"
                ).fetchall():
                    manifest = _manifest(raw)
                    if manifest.get("complete") is not True or not isinstance(
                        digests := manifest.get("digests"), list
                    ):
                        raise LibraryError("references", "engine asset references are incomplete")
                    roots.update(_digest(value) for value in cast("list[object]", digests))
                for (raw,) in db.execute("SELECT document FROM saved_records WHERE deleted=0"):
                    loaded = json.loads(raw)
                    if not isinstance(loaded, dict):
                        raise LibraryError("references", "saved record is invalid")
                    roots.add(_digest(cast("dict[str, object]", loaded).get("digest")))
                for table in ("asset_observations", "media_grants"):
                    for (digest,) in db.execute(f"SELECT digest FROM {table}"):
                        roots.add(_digest(digest))
                from ._results import result_roots

                roots.update(result_roots(db))
                for (raw,) in db.execute("SELECT asset_digests FROM derivation_manifests"):
                    loaded = json.loads(raw) if raw is not None else None
                    if not isinstance(loaded, list):
                        raise LibraryError("references", "derivation asset references are unknown")
                    roots.update(_digest(value) for value in cast("list[object]", loaded))
                self._snapshot = tuple(sorted(dependency_closure(db, roots)))
                self._lease = uuid.uuid4().hex
                return self._page(arguments)
            except BaseException:
                self._lease = None
                self._snapshot = ()
                self._lock.release()
                raise
        if operation in ("references.collect", "references.retire"):
            if self._lease is None or arguments.get("lease") != self._lease:
                raise LibraryError("invalid", "asset reference reservation is no longer active")
            from .produced_collection import collect_reserved, retire_reserved_scratch

            if self._engine is not None:
                require_engine_vaults(db, self._engine, arguments.get("vaults"))
            if operation == "references.retire":
                if self._engine is None:
                    raise LibraryError("invalid", "attach this helper to its engine first")
                return retire_reserved_scratch(
                    arguments, frozenset(self._snapshot), progress=progress
                )
            return collect_reserved(arguments, frozenset(self._snapshot), progress=progress)
        if operation not in ("references.page", "references.release"):
            raise LibraryError("operation", f"unknown library operation: {operation}")
        allowed = {"lease", "cursor", "limit"} if operation.endswith(".page") else {"lease"}
        if set(arguments) - allowed:
            raise LibraryError("invalid", "unknown asset reference field")
        if self._lease is None or arguments.get("lease") != self._lease:
            raise LibraryError("invalid", "asset reference reservation is no longer active")
        if operation.endswith(".release"):
            self._release()
            return {}
        return self._page(arguments)

    def _page(self, arguments: dict[str, object]) -> dict[str, object]:
        limit = arguments.get("limit", 200)
        if type(limit) is not int or not 1 <= limit <= 200:
            raise LibraryError("invalid", "asset reference page size must be from 1 to 200")
        cursor = arguments.get("cursor")
        start = 0
        if cursor is not None:
            cursor = _digest(cursor)
            start = bisect.bisect_right(self._snapshot, cursor)
            if start == 0 or self._snapshot[start - 1] != cursor:
                raise LibraryError("invalid", "asset reference cursor is not in this reservation")
        selected = self._snapshot[start : start + limit]
        return {
            "lease": self._lease,
            "digests": list(selected),
            "cursor": selected[-1] if start + limit < len(self._snapshot) else None,
        }
