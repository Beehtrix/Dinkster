"""Storage callers observe complete publications and native exclusion."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest
from dinkster_store.primitives import atomic_write, lock_file, open_sqlite, replace_file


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
    path.write_bytes(b"old snapshot")
    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)  # noqa: B009
        kernel.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        # Match R1's existing reader contract: allow reads, writes and deletion.
        native = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x80, None)
        assert native != ctypes.c_void_p(-1).value
        try:
            fd = msvcrt.open_osfhandle(native, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            kernel.CloseHandle(native)
            raise
        snapshot = os.fdopen(fd, "rb")
    else:
        snapshot = path.open("rb")
    with snapshot as reader:
        atomic_write(path, "different new snapshot", durable=durable)
        assert path.read_bytes() == b"different new snapshot"
        assert reader.read() == b"old snapshot"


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
