"""Standard-library file publication, SQLite opening and retained-inode locks."""

from __future__ import annotations

import errno
import os
import stat
import tempfile
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, TextIO, cast, overload
from urllib.parse import quote

if TYPE_CHECKING:
    import sqlite3
    from io import BufferedReader, FileIO


class LockIdentityError(OSError):
    """A lock path does not identify an ordinary file with exactly one name."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"Cannot lock {path}: it is not an ordinary file, is a link, or has a second name. "
            "Close Dinkster, delete that file, and try again."
        )


def filesystem_path(path: Path) -> Path:
    """Use the Windows extended namespace for I/O, not persisted path identities."""
    if os.name != "nt":
        return path
    name = os.path.abspath(path)
    if name.startswith(("\\\\?\\", "\\\\.\\")):
        return Path(name)
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def _windows_file_api() -> Any:
    import ctypes
    from ctypes import wintypes

    win_dll = getattr(ctypes, "WinDLL")  # noqa: B009 - Linux stubs omit it
    kernel: Any = win_dll("kernel32", use_last_error=True)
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
    kernel.CloseHandle.restype = wintypes.BOOL
    return kernel


@overload
def open_read(
    path: Path | str, mode: Literal["rb"], *, buffering: int = -1
) -> BufferedReader | FileIO: ...


@overload
def open_read(
    path: Path | str,
    mode: Literal["r", "rt"] = "r",
    *,
    buffering: int = -1,
    encoding: str | None = None,
    errors: str | None = None,
    newline: str | None = None,
) -> TextIO: ...


def open_read(
    path: Path | str,
    mode: Literal["r", "rt", "rb"] = "r",
    *,
    buffering: int = -1,
    encoding: str | None = None,
    errors: str | None = None,
    newline: str | None = None,
) -> BufferedReader | FileIO | TextIO:
    """Open read-only bytes or text, permitting Windows snapshot replacement."""
    if mode not in {"r", "rt", "rb"}:
        raise ValueError("open_read requires a read-only mode")
    if os.name != "nt":
        return cast(
            "BufferedReader | FileIO | TextIO",
            open(path, mode, buffering, encoding, errors, newline),
        )
    import ctypes
    import msvcrt

    kernel = _windows_file_api()
    name = str(filesystem_path(Path(path)))
    handle = kernel.CreateFileW(name, 0x80000000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        error = getattr(ctypes, "get_last_error")()  # noqa: B009 - Linux stubs omit it
        raise getattr(ctypes, "WinError")(error)  # noqa: B009 - Linux stubs omit it
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    try:
        return cast(
            "BufferedReader | FileIO | TextIO",
            os.fdopen(fd, mode, buffering, encoding, errors, newline),
        )
    except BaseException:
        # Text wrapper construction can already have closed its underlying fd.
        with suppress(OSError):
            os.close(fd)
        raise


def read_bytes(path: Path | str) -> bytes:
    """Read a complete byte snapshot through the shared opener."""
    with open_read(path, "rb", buffering=0) as handle:
        return handle.read()


def read_text(
    path: Path | str,
    encoding: str | None = None,
    errors: str | None = None,
    *,
    newline: str | None = None,
) -> str:
    """Read a complete text snapshot with explicit decoding and newline policy."""
    with open_read(path, encoding=encoding, errors=errors, newline=newline) as handle:
        return handle.read()


def _windows_replace(source: str, destination: Path) -> None:
    import ctypes
    from ctypes import wintypes

    kernel = _windows_file_api()
    kernel.SetFileInformationByHandle.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel.SetFileInformationByHandle.restype = wintypes.BOOL
    name = str(destination.absolute()).encode("utf-16-le", errors="surrogatepass")

    class RenameInfo(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("RootDirectory", wintypes.HANDLE),
            ("FileNameLength", wintypes.DWORD),
            ("FileName", ctypes.c_ubyte * (len(name) + 2)),
        ]

    info = RenameInfo()
    # REPLACE_IF_EXISTS | POSIX_SEMANTICS keeps open readers on the old snapshot.
    info.Flags = 3
    info.FileNameLength = len(name)
    # Win32 scans for NUL even though FileNameLength excludes the terminator.
    info.FileName[:] = name + b"\0\0"
    # DELETE access is required for rename; the flushed temporary file is closed.
    handle = kernel.CreateFileW(source, 0x10000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        error = getattr(ctypes, "get_last_error")()  # noqa: B009 - Linux stubs omit it
        raise getattr(ctypes, "WinError")(error)  # noqa: B009 - Linux stubs omit it
    try:
        # FileRenameInfoEx publishes the new name without a delete-pending interval.
        if kernel.SetFileInformationByHandle(handle, 22, ctypes.byref(info), ctypes.sizeof(info)):
            return
        error = getattr(ctypes, "get_last_error")()  # noqa: B009 - Linux stubs omit it
        # Some filesystems and redirectors do not implement FileRenameInfoEx.
        if error not in (1, 50, 87):
            raise getattr(ctypes, "WinError")(error)  # noqa: B009 - Linux stubs omit it
    finally:
        kernel.CloseHandle(handle)
    os.replace(source, destination)


def replace_file(source: Path, target: Path, *, durable: bool = True) -> None:
    """Publish staged bytes; retain the source if publication fails.

    Durability syncs the file and immediate target parent, not newly created
    ancestors or the removal of a source in a different directory.
    Windows readers must allow delete sharing. Held readers keep their snapshot
    only where the filesystem supports FileRenameInfoEx with POSIX semantics;
    other filesystems use ordinary replacement.
    """
    if durable:
        with source.open("r+b" if os.name == "nt" else "rb") as handle:
            os.fsync(handle.fileno())
    if os.name == "nt":
        _windows_replace(str(source), target)
    else:
        os.replace(source, target)
    if durable and os.name != "nt":
        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def atomic_write(path: Path, data: str | bytes, *, durable: bool = True, mode: int = 0o600) -> None:
    """Write a unique sibling, publish it, and clean up on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            if os.name != "nt":
                os.fchmod(handle.fileno(), mode)
            handle.write(data.encode("utf-8") if isinstance(data, str) else data)
        replace_file(Path(temporary), path, durable=durable)
    finally:
        Path(temporary).unlink(missing_ok=True)


def open_sqlite(
    path: Path | str,
    *,
    mode: Literal["rwc", "rw", "ro"] = "rwc",
    immutable: bool = False,
    timeout: float = 5.0,
    isolation_level: str | None = "",
    check_same_thread: bool = True,
    row_factory: Any = None,
    wal: bool = False,
) -> sqlite3.Connection:
    """Open a database with explicit policy and no schema changes."""
    import sqlite3

    if immutable and mode != "ro":
        raise ValueError("immutable requires mode='ro'")
    if wal and mode == "ro":
        raise ValueError("read-only connections cannot establish WAL")
    if str(path) == ":memory:":
        if mode != "rwc":
            raise ValueError("in-memory databases require mode='rwc'")
        uri = ":memory:"
    else:
        filename = str(Path(path).absolute())
        # SQLite needs both a larger VFS path buffer and a verbatim Win32 name.
        # Leave room for journal siblings and encode the backslashes and '?' as data.
        long_path = os.name == "nt" and len(filename.encode("utf-16-le")) // 2 >= 248
        if long_path:
            filename = "/" + str(filesystem_path(Path(path)))
        elif os.name == "nt":
            if filename.startswith("\\\\?\\UNC\\"):
                filename = "\\\\" + filename[8:]
            elif filename.startswith("\\\\?\\"):
                filename = filename[4:]
            filename = filename.replace("\\", "/")
            if not filename.startswith("/"):
                filename = "/" + filename
        # Keep UNC hosts in the path, not SQLite's restricted URI authority.
        uri = "file://" + quote(filename, safe="/:") + f"?mode={mode}"
        if long_path:
            uri += "&vfs=win32-longpath"
    if immutable:
        uri += "&immutable=1"
    connection = sqlite3.connect(
        uri,
        uri=True,
        timeout=timeout,
        isolation_level=cast(Any, isolation_level),
        check_same_thread=check_same_thread,
    )
    try:
        connection.row_factory = row_factory
        if wal:
            connection.execute("PRAGMA journal_mode=WAL")
        return connection
    except BaseException:
        connection.close()
        raise


@contextmanager
def lock_open_file(handle: BinaryIO) -> Generator[None]:
    """Hold an exclusive byte-zero lock without choosing or opening its inode."""
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        while True:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if (
                    exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}
                    and getattr(exc, "winerror", None) != 33
                ):
                    raise
                time.sleep(0.05)
            else:
                break
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def lock_file(
    path: Path,
    *,
    shared: bool = False,
    timeout: float | None = None,
    existing: bool = False,
    on_contention: Callable[[BinaryIO], None] | None = None,
) -> Generator[BinaryIO]:
    """Hold a native lock on a regular single-link file; never unlink its inode.

    Separate opens do not provide recursion. Timeout zero makes one attempt;
    only contention is retried. Existing-only probes never create a file.
    A contention callback may inspect the retained inode's holder metadata and
    raise a caller-specific refusal; returning keeps the normal retry policy.
    """
    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel = _windows_file_api()
        # OPEN_REPARSE_POINT avoids following links; full sharing retains identity.
        path = filesystem_path(path)
        native = kernel.CreateFileW(
            str(path), 0xC0000000, 7, None, 3 if existing else 4, 0x00200000, None
        )
        if native == ctypes.c_void_p(-1).value:
            error = getattr(ctypes, "get_last_error")()  # noqa: B009
            raise getattr(ctypes, "WinError")(error)  # noqa: B009
        try:
            fd = msvcrt.open_osfhandle(native, os.O_RDWR | os.O_BINARY)
        except BaseException:
            kernel.CloseHandle(native)
            raise

        class Overlapped(ctypes.Structure):
            _fields_ = [
                ("Internal", ctypes.c_size_t),
                ("InternalHigh", ctypes.c_size_t),
                ("Offset", wintypes.DWORD),
                ("OffsetHigh", wintypes.DWORD),
                ("hEvent", wintypes.HANDLE),
            ]

        overlap = Overlapped()
        kernel.LockFileEx.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(Overlapped),
        ]
        kernel.LockFileEx.restype = wintypes.BOOL
        kernel.UnlockFileEx.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(Overlapped),
        ]
        kernel.UnlockFileEx.restype = wintypes.BOOL
    else:
        import fcntl

        try:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | (0 if existing else os.O_CREAT), 0o600)
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise LockIdentityError(path) from None
            raise
    with os.fdopen(fd, "r+b", buffering=0) as handle:
        info = os.fstat(handle.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & 0x400
        ):
            raise LockIdentityError(path)
        deadline = None if timeout is None else time.monotonic() + timeout
        nonblocking = deadline is not None or on_contention is not None
        while True:
            try:
                if os.name == "nt":
                    if not kernel.LockFileEx(
                        native,
                        (1 if nonblocking else 0) | (0 if shared else 2),
                        0,
                        1,
                        0,
                        ctypes.byref(overlap),
                    ):
                        error = getattr(ctypes, "get_last_error")()  # noqa: B009
                        if error != 33:  # ERROR_LOCK_VIOLATION
                            raise getattr(ctypes, "WinError")(error)  # noqa: B009
                        raise BlockingIOError(errno.EAGAIN, "lock is held")
                else:
                    fcntl.flock(
                        fd,
                        (fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
                        | (fcntl.LOCK_NB if nonblocking else 0),
                    )
                break
            except OSError as error:
                if error.errno not in (errno.EAGAIN, errno.EACCES) or (
                    getattr(error, "winerror", None) is not None
                ):
                    raise
                if on_contention is not None:
                    on_contention(handle)
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out locking {path}") from error
                time.sleep(
                    0.05 if deadline is None else min(0.05, max(0, deadline - time.monotonic()))
                )
        try:
            yield handle
        finally:
            if os.name == "nt":
                if not kernel.UnlockFileEx(native, 0, 1, 0, ctypes.byref(overlap)):
                    error = getattr(ctypes, "get_last_error")()  # noqa: B009
                    raise getattr(ctypes, "WinError")(error)  # noqa: B009
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
