"""Publication refuses direct-engine libraries and resumes its committed snapshot."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest
from dinkster_assets import LibraryStore, digest_bytes
from dinkster_library import LibraryClient, LibraryError
from dinkster_library._helper_locks import stopped_cutover
from dinkster_library._migration import stage_records
from filelock import FileLock


@pytest.mark.parametrize("linked", [False, True], ids=["stores", "linked"])
def test_direct_engine_library_is_refused_and_left_untouched(tmp_path: Path, linked: bool) -> None:
    root, account, state = [tmp_path / name for name in ("library", "account", "engine")]
    if linked:
        root.mkdir()
        try:
            (root / "history.sqlite").symlink_to(tmp_path / "missing-store")
        except OSError:
            pytest.skip("symlink creation is unavailable")
    else:
        store = LibraryStore(root / "library.sqlite")
        store.create("private", "Original", digest_bytes(b"workflow"), "application/json")
        store.close()
        (root / "settings.json").write_text('{"jobs":{"maxRunningJobs":3}}')
    account.mkdir()

    def snapshot() -> dict[str, str | bytes]:
        return {
            path.relative_to(tmp_path).as_posix(): (
                os.readlink(path) if path.is_symlink() else path.read_bytes()
            )
            for path in tmp_path.rglob("*")
            if path.is_symlink() or path.is_file()
        }

    before = snapshot()
    refused = subprocess.run(
        [
            sys.executable,
            "-m",
            "dinkster_library",
            "--library",
            str(root),
            "--migrate-records",
            "--engine",
            "12" * 16,
            "--engine-state",
            str(state),
        ],
        env=dict(os.environ, DINKSTER_HOME=str(account)),
        capture_output=True,
        text=True,
    )
    assert refused.returncode != 0
    assert "The library format is not supported by these tools." in refused.stderr
    with pytest.raises(LibraryError, match="The library format is not supported"):
        LibraryClient(root)
    assert snapshot() == before
    assert not state.exists()


def test_publication_follows_grants_saved_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library._migration import publish_records
    from dinkster_library._settings import selected_directories

    root, account, state, models = [
        tmp_path / name for name in ("library", "account", "engine", "models")
    ]
    account.mkdir()
    models.mkdir()
    monkeypatch.setenv("DINKSTER_HOME", str(account))
    with LibraryClient(root) as helper:
        grants = cast("dict[str, object]", helper.call("folders.grants.get")["folders"])
        helper.call(
            "folders.grants.patch",
            revision=grants["revision"],
            patch={"mounts": {"extra": {"path": str(models), "mode": "readwrite"}}},
        )
    publish_records(root, account, "12" * 16, state)
    assert (root / "library-format.json").is_file()
    assert selected_directories() == [models.resolve()]


@pytest.mark.parametrize("damage", (None, "missing", "changed", "manifest", "extra"))
def test_killed_staging_retries_the_verified_wal_snapshot(
    tmp_path: Path, damage: str | None
) -> None:
    root, account = tmp_path / "library", tmp_path / "account"
    root.mkdir()
    # Keep the connection open: the committed row has not been checkpointed out of WAL.
    with closing(sqlite3.connect(root / "records.sqlite")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE committed (value TEXT)")
        db.execute("INSERT INTO committed VALUES ('original')")
        db.commit()
        stopped_cutover(root)
        script = """
import sys
from pathlib import Path
from dinkster_library._migration import record_backup
with record_backup(Path(sys.argv[1]), Path(sys.argv[2])):
    print('snapshot committed', flush=True)
    sys.stdin.read()
"""
        child = subprocess.Popen(
            [sys.executable, "-c", script, str(root), str(account)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert child.stdout is not None
            assert child.stdout.readline().strip() == "snapshot committed"
        finally:
            child.kill()
            child.communicate(timeout=10)
        journal = (root / "record-migration.json").read_bytes()
        backup = root / "backups" / json.loads(journal)["backup"]
        with closing(sqlite3.connect(backup / "library/records.sqlite")) as snapshot:
            assert snapshot.execute("SELECT value FROM committed").fetchall() == [("original",)]
        db.execute("UPDATE committed SET value='partially replaced live source'")
        db.commit()
        if damage == "missing":
            (backup / "library/records.sqlite").unlink()
        elif damage == "changed":
            with (backup / "library/records.sqlite").open("ab") as stream:
                stream.write(b"corrupt")
        elif damage == "extra":
            (backup / "library/settings.json").write_text('{"unverified": true}')
        elif damage == "manifest":
            manifest = backup / "manifest.json"
            document = json.loads(manifest.read_text())
            document["files"] = {}
            manifest.write_text(json.dumps(document))
        from dinkster_library._migration import record_backup

        if damage:
            with pytest.raises(LibraryError):
                with record_backup(root, account):
                    pytest.fail("damaged snapshot accepted")
        else:
            with record_backup(root, account) as recovered:
                assert recovered == backup
                with closing(sqlite3.connect(recovered / "library/records.sqlite")) as snapshot:
                    assert snapshot.execute("SELECT value FROM committed").fetchall() == [
                        ("original",)
                    ]
        assert (root / "record-migration.json").read_bytes() == journal


@pytest.mark.parametrize("existing", (False, True))
def test_direct_engine_refuses_migration_lock_before_staging(
    tmp_path: Path, existing: bool
) -> None:
    if existing:
        (tmp_path / ".engine.lock").write_bytes(b'\0{"name":"previous engine"}')
    script = """
import sys
from pathlib import Path
from dinkster_store.library_lock import engine_lock, LibraryInUse
try:
    with engine_lock(Path(sys.argv[1]), 'competing engine'):
        with engine_lock(Path(sys.argv[1]), 'nested engine'):
            pass
except LibraryInUse:
    raise SystemExit(42)
"""
    with FileLock(tmp_path / ".engine.lock", timeout=0, preserve_lock_file=True):
        assert subprocess.run([sys.executable, "-c", script, str(tmp_path)]).returncode == 42
    for _ in range(2):
        assert subprocess.run([sys.executable, "-c", script, str(tmp_path)]).returncode == 0


def test_staging_drains_attached_helper_and_refuses_competing_direct_engine(tmp_path: Path) -> None:
    root, account = tmp_path / "library", tmp_path / "account"
    with LibraryClient(root) as helper:
        with stage_records(root, account) as (records, _):
            assert records.dispatch("projects.get", {"id": "default"})["project"] is not None
        with pytest.raises(LibraryError) as incomplete:
            helper.call("projects.get", id="default")
        assert incomplete.value.code == "migration"
    with stage_records(root, account):
        script = """
import sys
from pathlib import Path
from dinkster_store.library_lock import engine_lock, LibraryInUse
try:
    with engine_lock(Path(sys.argv[1]), 'competing engine'):
        raise SystemExit('migration did not exclude direct engine')
except LibraryInUse:
    raise SystemExit(42)
"""
        assert (
            subprocess.run([sys.executable, "-c", script, str(root)], check=False).returncode == 42
        )
