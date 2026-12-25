"""Storage callers observe complete publications and native exclusion."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest
from dinkster_library.produced_scratch import (
    ProducedScratchState,
    claim_inactive_produced_job,
    hold_produced_job,
    produced_job_scratch_root,
)
from dinkster_store.primitives import (
    atomic_write,
    filesystem_path,
    lock_file,
    open_read,
    open_sqlite,
    replace_file,
)


@pytest.mark.skipif(os.name != "nt", reason="Windows MAX_PATH")
def test_deep_install_reads_and_job_ownership(tmp_path: Path) -> None:
    root = tmp_path / ("installation" * 8)
    member = root / "builds" / "1" / "python" / ("vendor" * 24) / "LICENSE.rst"
    native = filesystem_path(member)
    native.parent.mkdir(parents=True)
    native.write_bytes(b"license")
    with open_read(member, "rb") as stream:
        assert stream.read() == b"license"

    scratch = root / "engine-state" / "main" / ("working-" + "a" * 32) / "scratch"
    with closing(hold_produced_job(scratch, "job")):
        with claim_inactive_produced_job(filesystem_path(scratch), "job") as idle:
            assert not idle
        pack = filesystem_path(scratch) / "packs" / "example"
        state = ProducedScratchState(produced_job_scratch_root(pack, "job", 1))
        state.bind_managed("job", 1)
        assert state.owner() == ("job", 1)
    with claim_inactive_produced_job(scratch, "job") as idle:
        assert idle


@pytest.fixture
def publication_directory(tmp_path: Path) -> Iterator[Path]:
    root = os.environ.get("DINKSTER_STORAGE_TEST_ROOT")
    if root is None:
        yield tmp_path
    else:
        with tempfile.TemporaryDirectory(dir=root) as directory:
            yield Path(directory)


@pytest.mark.parametrize("durable", [True, False])
def test_publication_replaces_old_bytes(publication_directory: Path, durable: bool) -> None:
    path = publication_directory / "state"
    path.write_bytes(b"old")
    atomic_write(path, b"new atomic bytes", durable=durable)
    assert path.read_bytes() == b"new atomic bytes"
    staged = publication_directory / "staged"
    staged.write_bytes(b"new staged bytes")
    replace_file(staged, path, durable=durable)
    assert path.read_bytes() == b"new staged bytes"
    assert list(publication_directory.iterdir()) == [path]


def test_failed_write_keeps_old_bytes_and_removes_temporary(
    publication_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = publication_directory / "state"
    path.write_bytes(b"old")

    def fail(fd: int) -> None:
        raise OSError("storage unavailable")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="storage unavailable"):
        atomic_write(path, b"replacement")
    assert path.read_bytes() == b"old"
    assert list(publication_directory.iterdir()) == [path]
    staged = publication_directory / "staged"
    staged.write_bytes(b"caller owned")
    with pytest.raises(OSError, match="storage unavailable"):
        replace_file(staged, path)
    assert staged.read_bytes() == b"caller owned"
    assert path.read_bytes() == b"old"


@pytest.mark.parametrize("durable", [True, False])
def test_open_reader_keeps_old_snapshot_during_publication(tmp_path: Path, durable: bool) -> None:
    path = tmp_path / "state"
    path.write_bytes(b"old \xc3\xa9\r\nsnapshot")
    staged = tmp_path / "staged"
    staged.write_bytes(b"different new snapshot")
    if os.name == "nt":
        with open(path, "rb"), pytest.raises(OSError) as refused:
            replace_file(staged, path, durable=durable)
        assert refused.value.winerror == 32
        assert staged.read_bytes() == b"different new snapshot"
        assert path.read_bytes() == b"old \xc3\xa9\r\nsnapshot"
    with (
        open_read(path, "rb") as reader,
        open_read(path, encoding="utf-8", newline="") as text_reader,
    ):
        assert not os.get_inheritable(reader.fileno())
        assert not os.get_inheritable(text_reader.fileno())
        replace_file(staged, path, durable=durable)
        with open_read(path, encoding="utf-8") as current:
            assert current.read() == "different new snapshot"
        assert reader.read() == b"old \xc3\xa9\r\nsnapshot"
        assert text_reader.read() == "old \u00e9\r\nsnapshot"
        atomic_write(path, b"third snapshot", durable=durable)
        assert path.read_bytes() == b"third snapshot"


def test_library_open_reader_keeps_digest_snapshot_during_publication(tmp_path: Path) -> None:
    from dinkster_library.asset_identity import digest_bytes, digest_file

    original = b"old snapshot" * (1024 * 1024)
    path = tmp_path / "asset"
    path.write_bytes(original)
    staged = tmp_path / "staged"
    staged.write_bytes(b"different replacement")

    def publish() -> None:
        if staged.exists():
            replace_file(staged, path, durable=False)

    assert digest_file(path, progress=publish) == digest_bytes(original)
    assert path.read_bytes() == b"different replacement"


@pytest.mark.parametrize("produced", [False, True])
def test_asset_open_reader_keeps_verified_snapshot_and_lease(
    tmp_path: Path, produced: bool
) -> None:
    from dinkster_assets import digest_bytes, open_verified
    from dinkster_assets.scratch import ProducedScratchState, claim_inactive_produced_scratch

    original = b"old verified snapshot" * 2048
    digest = digest_bytes(original)
    state = ProducedScratchState(tmp_path)
    if produced:
        state.bind("streaming job", 1)
    name = digest.split(":", 1)[1]
    path = tmp_path / name[:2] / name
    path.parent.mkdir()
    path.write_bytes(original)
    if produced:
        state.published(digest, len(original))
    staged = tmp_path / "staged"
    staged.write_bytes(b"different replacement")
    with open_verified(path, digest) as reader:
        assert reader.read(17) == original[:17]
        replace_file(staged, path, durable=False)
        assert reader.read() == original[17:]
        assert path.read_bytes() == b"different replacement"
        if produced:
            with claim_inactive_produced_scratch(tmp_path) as inactive:
                assert not inactive
    if produced:
        with claim_inactive_produced_scratch(tmp_path) as inactive:
            assert inactive


def test_supervisor_open_reader_keeps_verified_download_snapshot(tmp_path: Path) -> None:
    from dinkster_supervisor.environment_downloads import fetch_artifact
    from dinkster_supervisor.environment_progress import observe_preparation

    mirror = tmp_path / "mirror"
    mirror.mkdir()
    original = b"old artifact snapshot" * (128 * 1024)
    path = mirror / "archive"
    path.write_bytes(original)
    staged = tmp_path / "replacement"
    staged.write_bytes(b"different published artifact")
    destination = tmp_path / "download"

    def publish(stage: str, completed: int, total: int) -> None:
        if completed == 0:
            replace_file(staged, path, durable=False)

    with observe_preparation(publish):
        result = fetch_artifact(
            (str(mirror),),
            "archive",
            destination,
            hashlib.sha256(original).hexdigest(),
            len(original),
        )
    assert result.read_bytes() == original
    assert path.read_bytes() == b"different published artifact"


def test_published_mode_is_set_before_visibility(publication_directory: Path) -> None:
    path = publication_directory / "state"
    atomic_write(path, b"private")
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
    atomic_write(path, b"shared", mode=0o640)
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o640
    staged = publication_directory / "staged"
    staged.write_bytes(b"staged")
    before = staged.stat().st_mode
    replace_file(staged, path, durable=False)
    assert path.stat().st_mode == before


def test_memory_databases_are_private_and_never_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with closing(open_sqlite(":memory:")) as first, closing(open_sqlite(":memory:")) as second:
        first.execute("CREATE TABLE items (value TEXT)")
        first.execute("INSERT INTO items VALUES ('only first')")
        first.commit()
        assert first.execute("SELECT value FROM items").fetchall() == [("only first",)]
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            second.execute("SELECT value FROM items")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows native filenames")
@pytest.mark.parametrize("kind", ["unc", "extended", "extended-unc"])
def test_sqlite_windows_paths_preserve_open_modes(tmp_path: Path, kind: str) -> None:
    local = tmp_path / "database # percent %.sqlite"
    unc = "\\\\localhost\\" + local.drive[0] + "$\\" + str(local.relative_to(local.anchor))
    filename = {
        "unc": unc,
        "extended": "\\\\?\\" + str(local),
        "extended-unc": "\\\\?\\UNC\\" + unc[2:],
    }[kind]
    with closing(open_sqlite(filename)) as connection:
        connection.execute("CREATE TABLE items (value TEXT)")
        connection.execute("INSERT INTO items VALUES ('network bytes')")
        connection.commit()
    assert local.is_file()
    for immutable in (False, True):
        with closing(
            open_sqlite(Path(filename).resolve(), mode="ro", immutable=immutable)
        ) as reader:
            assert reader.execute("SELECT value FROM items").fetchall() == [("network bytes",)]
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                reader.execute("INSERT INTO items VALUES ('refused')")
    with closing(open_sqlite(filename, mode="rw")) as writer:
        writer.execute("INSERT INTO items VALUES ('second')")
        writer.commit()
    with closing(open_sqlite(local)) as reader:
        assert reader.execute("SELECT count(*) FROM items").fetchone() == (2,)


def test_native_lock_excludes_another_process_and_supports_shared_readers(tmp_path: Path) -> None:
    path = tmp_path / "gate"
    command = [
        sys.executable,
        "-c",
        "from pathlib import Path; import sys; "
        "from dinkster_store.primitives import lock_file\n"
        "try:\n"
        " with lock_file(Path(sys.argv[1]), timeout=0.1, existing=True, "
        "shared=sys.argv[2]=='shared'): print('acquired')\n"
        "except TimeoutError: print('timeout')\n",
        str(path),
        "exclusive",
    ]

    def attempt(shared: bool = False) -> str:
        result = subprocess.run(
            [*command[:-1], "shared" if shared else "exclusive"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return result.stdout.strip()

    with lock_file(path):
        assert attempt() == "timeout"
        assert attempt(shared=True) == "timeout"
    with lock_file(path, shared=True):
        assert attempt(shared=True) == "acquired"
        assert attempt() == "timeout"
    assert attempt() == "acquired"
    assert path.is_file()
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError), lock_file(missing, existing=True):
        pytest.fail("a probe created its lock identity")
    assert not missing.exists()
