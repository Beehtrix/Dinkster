"""Private, library-local custody of individually verified asset locations."""

from __future__ import annotations

import json
import mimetypes
import os
import sqlite3
import stat
import time
import uuid
from collections.abc import Callable, Generator, Mapping
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast

from dinkster_assets import AssetError, MountDef, MountTable, is_digest
from dinkster_assets.integrity import AssetVerificationRecord, digest_file_with_record
from dinkster_assets.library import append_write_record
from dinkster_assets.model import AssetResolution
from dinkster_store.primitives import lock_file, open_sqlite


class TrashConflict(Exception):
    pass


@dataclass(frozen=True)
class Output:
    id: str
    owner: str
    scope: str
    project: str
    project_uid: str
    mount: str
    relative: str
    root_device: int
    root_inode: int
    proof: AssetVerificationRecord
    state: str = "live"
    removed: float | None = None
    expires: float | None = None
    publication: bool = True
    exclude: bool = False

    @property
    def location(self) -> str:
        return f"mounts/{self.mount}/{self.relative}"

    def public(self) -> dict[str, object]:
        return dict(
            id=self.id,
            location=self.location,
            mediaType=mimetypes.guess_type(self.relative)[0] or "application/octet-stream",
            size=self.proof.size,
            removed=self.removed,
            expires=self.expires,
        )

    @classmethod
    def decode(cls, raw: str) -> Output:
        data = json.loads(raw)
        data["proof"] = AssetVerificationRecord(**data["proof"])
        row = cls(**data)
        if uuid.UUID(hex=row.id).hex != row.id or not is_digest(row.proof.digest):
            raise TrashConflict
        return row


def _directory(path: Path) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or path.is_junction() or not info.st_ino:
        raise TrashConflict
    return info


def _file(path: Path, links: int = 1) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != links:
        raise TrashConflict
    return info


def _check(path: Path, proof: AssetVerificationRecord) -> None:
    _file(path)
    if not proof.matches(path):
        raise TrashConflict


def _after_move(
    path: Path, proof: AssetVerificationRecord, links: int = 1
) -> AssetVerificationRecord:
    # Rename and hard-link publication change ctime. Rebind only the same inode and bytes.
    info = _file(path, links)
    if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != (
        proof.device,
        proof.inode,
        proof.size,
        proof.mtime_ns,
    ):
        raise TrashConflict
    digest, current = digest_file_with_record(path)
    if digest != proof.digest or current is None or not current.matches(path):
        raise TrashConflict
    return current


@contextmanager
def _parent(path: Path) -> Generator[int | None]:
    if os.name == "nt":
        yield None
        return
    descriptor = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not os.path.samestat(os.fstat(descriptor), _directory(path.parent)):
            raise TrashConflict
        yield descriptor
    finally:
        os.close(descriptor)


class OutputTrash:
    def __init__(
        self,
        library: Path,
        grant: Callable[[str, str], MountDef | None],
        table: MountTable,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.library = library.resolve()
        self.private = self.library / ".trash"
        self.root = self.library / "output"
        self.grant = grant
        self.table = table
        self.clock = clock
        self._excluded: dict[tuple[int, int], frozenset[str]] = {}
        if self.private.exists():
            with self.locked() as db:
                self._refresh_exclusions(db)
        table.exclusions = self.exclusions

    def exclusions(self, mount: MountDef) -> frozenset[str]:
        if not self._excluded:
            return frozenset()
        info = mount.path.stat()
        return self._excluded.get((info.st_dev, info.st_ino), frozenset())

    def _refresh_exclusions(self, db: sqlite3.Connection) -> None:
        paths: dict[tuple[int, int], set[str]] = {}
        for (raw,) in db.execute("SELECT document FROM outputs WHERE state='excluded'"):
            row = Output.decode(raw)
            paths.setdefault((row.root_device, row.root_inode), set()).add(row.relative)
        self._excluded = {key: frozenset(value) for key, value in paths.items()}

    @contextmanager
    def locked(self) -> Generator[sqlite3.Connection]:
        self.private.mkdir(mode=0o700, exist_ok=True)
        _directory(self.private)
        with lock_file(self.private / "lock", timeout=5):
            database = self.private / "receipts.sqlite"
            if database.exists() or database.is_symlink():
                _file(database)
            with closing(open_sqlite(database, isolation_level=None)) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS outputs (id TEXT PRIMARY KEY, "
                    "location TEXT, state TEXT, document TEXT)"
                )
                db.execute("CREATE INDEX IF NOT EXISTS outputs_by_state ON outputs(state,location)")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS policy (id INTEGER PRIMARY KEY, seconds INTEGER)"
                )
                db.execute("INSERT OR IGNORE INTO policy VALUES (1,604800)")
                db.execute("CREATE TABLE IF NOT EXISTS linked_trash (folder TEXT PRIMARY KEY)")
                yield db

    @staticmethod
    def retention(db: sqlite3.Connection) -> int | None:
        return cast(int | None, db.execute("SELECT seconds FROM policy WHERE id=1").fetchone()[0])

    @staticmethod
    def _save(db: sqlite3.Connection, row: Output) -> Output:
        db.execute(
            "INSERT OR REPLACE INTO outputs VALUES (?,?,?,?)",
            (row.id, row.location, row.state, json.dumps(asdict(row))),
        )
        return row

    def _mount(self, project: str, mount: str) -> MountDef:
        current = self.grant(project, mount)
        if current is None or current.path.resolve(strict=True) != current.path:
            raise TrashConflict
        return current

    def managed(self, mount: MountDef) -> bool:
        return mount.path in (self.root, self.library / "imports")

    @staticmethod
    def folder(row: Output) -> str:
        return json.dumps([row.mount, row.root_device, row.root_inode])

    def inspect(
        self,
        db: sqlite3.Connection,
        owner: str,
        scope: str,
        project: str,
        uid: str,
        location: str,
        digest: str,
    ) -> Output:
        parts = location.split("/", 2)
        if len(parts) != 3 or parts[0] != "mounts" or not is_digest(digest):
            raise TrashConflict
        _, mount, relative = parts
        current = self._mount(project, mount)
        root = _directory(current.path)
        proof = self.table.location_proof(mount, relative, digest)
        if proof is None:
            raise TrashConflict
        row = Output(
            "",
            owner,
            scope,
            project,
            uid,
            mount,
            relative,
            root.st_dev,
            root.st_ino,
            proof,
            publication=False,
        )
        if not self.managed(current):
            physical = (
                current.mode == "readwrite"
                and db.execute(
                    "SELECT 1 FROM linked_trash WHERE folder=?", (self.folder(row),)
                ).fetchone()
            )
            row = replace(row, exclude=not physical)
        self.original(row)
        # Bind the inspection to the principal, project, file and action without
        # writing a new receipt each time the user changes selection.
        return replace(row, id=uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(asdict(row))).hex)

    def original(self, row: Output) -> Path:
        current = self._mount(row.project, row.mount)
        root = _directory(current.path)
        if (root.st_dev, root.st_ino) != (row.root_device, row.root_inode):
            raise TrashConflict
        if row.publication and current.path != self.root:
            raise TrashConflict
        if not row.exclude and (
            current.mode != "readwrite" or root.st_dev != self.library.stat().st_dev
        ):
            raise TrashConflict
        parts = row.relative.split("/")
        path = current.path
        for part in parts:
            if not part or part.startswith(".") or "\\" in part or ":" in part or "\0" in part:
                raise TrashConflict
            path /= part
            if path != current.path / row.relative:
                _directory(path)
        if path.parent.resolve(strict=True) != path.parent:
            raise TrashConflict
        if row.state in ("live", "excluded"):
            _check(path, row.proof)
            if not row.exclude and (
                not path.stat().st_mode & 0o222
                or not os.access(path, os.W_OK)
                or not os.access(path.parent, os.W_OK)
            ):
                raise TrashConflict
        return path

    def record(
        self,
        owner: str,
        scope: str,
        project: str,
        project_uid: str,
        location: str,
        digest: str,
        publication: Mapping[str, object],
    ) -> None:
        proof = AssetVerificationRecord.from_json(digest, publication)
        if not proof or not location.startswith("mounts/"):
            return
        _, mount, relative = location.split("/", 2)
        root = _directory(self.root)
        row = Output(
            uuid.uuid4().hex,
            owner,
            scope,
            project,
            project_uid,
            mount,
            relative,
            root.st_dev,
            root.st_ino,
            proof,
        )
        with self.locked() as db, db:
            _check(self.original(row), proof)
            # A replay of a cached save is not a new publication or an ownership transfer.
            existing = db.execute(
                "SELECT document FROM outputs WHERE location=? AND state='live'", (location,)
            ).fetchone()
            if existing and Output.decode(existing[0]).proof == proof:
                return
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM outputs WHERE location=? AND state='live'", (location,))
            self._save(db, row)

    def _payload(self, row: Output) -> Path:
        folder = self.private / row.id
        _directory(folder)
        return folder / "file"

    def media(self, row: Output) -> AssetResolution:
        if row.state != "trash" or (row.expires is not None and row.expires <= self.clock()):
            raise TrashConflict
        path = self._payload(row)
        _check(path, row.proof)
        return AssetResolution(path, row.proof)

    def move(self, db: sqlite3.Connection, row: Output) -> Output:
        if row.state != "live":
            raise TrashConflict
        source = self.original(row)
        # Linked folders can carry their own writer sidecars. Verify the bytes
        # before taking custody, not just the sidecar's descriptor metadata.
        if not row.publication and digest_file_with_record(source)[1] != row.proof:
            raise TrashConflict
        _check(source, row.proof)
        if row.exclude:
            excluded = self._save(db, replace(row, state="excluded"))
            self._refresh_exclusions(db)
            return excluded
        seconds = self.retention(db)
        now = self.clock()
        (self.private / row.id).mkdir(mode=0o700)
        target = self._payload(row)
        pending = self._save(
            db,
            replace(
                row, state="moving", removed=now, expires=None if seconds is None else now + seconds
            ),
        )
        with _parent(source) as src, _parent(target) as dst:
            _check(self.original(row), row.proof)
            os.rename(
                source if src is None else source.name,
                target if dst is None else target.name,
                src_dir_fd=src,
                dst_dir_fd=dst,
            )
        return self._finish_move(db, pending)

    def _finish_move(self, db: sqlite3.Connection, row: Output) -> Output:
        payload = self._payload(row)
        proof = _after_move(payload, row.proof)
        return self._save(db, replace(row, state="trash", proof=proof))

    def restore(self, db: sqlite3.Connection, row: Output) -> Output:
        if row.state == "excluded":
            self.original(row)
            db.execute("DELETE FROM outputs WHERE id=?", (row.id,))
            self._refresh_exclusions(db)
            return replace(row, state="live")
        if row.state != "trash":
            raise TrashConflict
        target = self.original(row)
        payload = self._payload(row)
        _check(payload, row.proof)
        pending = self._save(db, replace(row, state="restoring"))
        try:
            with _parent(target) as dst:
                self.original(row)
                os.link(
                    payload,
                    target if dst is None else target.name,
                    dst_dir_fd=dst,
                    follow_symlinks=False,
                )
        except OSError:
            self._save(db, row)
            raise
        return self._finish_restore(db, pending)

    def _finish_restore(self, db: sqlite3.Connection, row: Output) -> Output:
        target = self.original(row)
        payload = self._payload(row)
        if payload.exists():
            _after_move(target, row.proof, 2)
            if not os.path.samestat(_file(payload, 2), _file(target, 2)):
                raise TrashConflict
            payload.unlink()
        proof = _after_move(target, row.proof)
        append_write_record(
            self._mount(row.project, row.mount).path,
            row.relative,
            proof.digest,
            proof.size,
            proof.mtime_ns,
            proof,
        )
        # A new id prevents a stale confirmation from applying after Undo and a second move.
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM outputs WHERE id=?", (row.id,))
            live = replace(
                row, state="live", id=uuid.uuid4().hex, proof=proof, removed=None, expires=None
            )
            if row.publication:
                self._save(db, live)
        payload.parent.rmdir()
        return live

    def purge(self, db: sqlite3.Connection, row: Output) -> None:
        if row.state != "trash":
            raise TrashConflict
        payload = self._payload(row)
        _check(payload, row.proof)
        self._save(db, replace(row, state="purging"))
        with _parent(payload) as parent:
            _check(payload, row.proof)
            os.unlink(payload if parent is None else payload.name, dir_fd=parent)
        db.execute("DELETE FROM outputs WHERE id=?", (row.id,))
        payload.parent.rmdir()

    def maintain(self) -> bool:
        if not self.private.exists():
            return False
        with self.locked() as db:
            before = db.total_changes
            rows = db.execute(
                "SELECT document FROM outputs WHERE state NOT IN ('live','excluded')"
            ).fetchall()
            for (document,) in rows:
                try:
                    row = Output.decode(document)
                    payload = self._payload(row)
                    if row.state == "moving":
                        if payload.exists():
                            self._finish_move(db, row)
                        else:
                            _check(self.original(row), row.proof)
                            payload.parent.rmdir()
                            self._save(db, replace(row, state="live", removed=None, expires=None))
                    elif row.state == "restoring":
                        if payload.exists() and payload.lstat().st_nlink == 1:
                            _check(payload, row.proof)
                            self._save(db, replace(row, state="trash"))
                        else:
                            self._finish_restore(db, row)
                    elif row.state == "purging":
                        if not payload.exists():
                            db.execute("DELETE FROM outputs WHERE id=?", (row.id,))
                            payload.parent.rmdir()
                        else:
                            _check(payload, row.proof)
                            self._save(db, replace(row, state="trash"))
                    elif (
                        row.state == "trash"
                        and row.expires is not None
                        and row.expires <= self.clock()
                    ):
                        self.purge(db, row)
                except (OSError, AssetError, TrashConflict, TypeError, ValueError, KeyError):
                    # Do not guess which file to keep after an external change.
                    continue
            return db.total_changes != before
