"""One disposable, bounded Linux frame-inspection child per engine."""

from __future__ import annotations

import json
import os
import select
import struct
import subprocess
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from threading import Condition, Event, Lock, Timer
from typing import Any, BinaryIO

from dinkster_values.media_work import check_media_work, media_work
from dinkster_values.registry import InvalidRenditionRequest, Rendition, RenditionUnavailable

from .inspection_handoff import InspectionSnapshot, InspectionTooLarge

_BOOTSTRAP = """
import os, resource, sys
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
from dinkster_video_runtime.inspection_worker import main
main()
"""
_RESPONSE_BYTES = 8 * 1024 * 1024
_WORK_BYTES = 40 * 1024 * 1024


class _Credits:
    def __init__(self) -> None:
        self.changed = Condition()
        self.used = 0
        self.peak = 0

    def acquire(self, size: int) -> _Reservation | None:
        with self.changed:
            if self.used + size > 64 * 1024 * 1024:
                return None
            self.used += size
            self.peak = max(self.peak, self.used)
            return _Reservation(self, size)


class _Reservation:
    def __init__(self, credits: _Credits, size: int) -> None:
        self.credits = credits
        self.size = size

    def split(self, size: int) -> _Reservation:
        if not 0 <= size <= self.size:
            raise ValueError("inspection allocation exceeds its reservation")
        self.size -= size
        return _Reservation(self.credits, size)

    def close(self) -> None:
        with self.credits.changed:
            self.credits.used -= self.size
            self.size = 0
            self.credits.changed.notify_all()


class InspectionPNG(bytes):
    """One immutable PNG allocation, charged until its last alias disappears."""

    reservation: _Reservation

    def __new__(cls, data: bytearray, reservation: _Reservation) -> InspectionPNG:
        result = super().__new__(cls, data)
        result.reservation = reservation
        return result

    def __del__(self) -> None:
        self.reservation.close()


class _Session:
    def __init__(self, snapshot: InspectionSnapshot, reservation: _Reservation) -> None:
        self.snapshot = snapshot
        self.reservation = reservation
        self.stopping = Lock()
        self.sequence = 0
        self.process = subprocess.Popen(
            [sys.executable, "-c", _BOOTSTRAP, snapshot.admission, *map(str, snapshot.descriptors)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
            pass_fds=snapshot.descriptors,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2"},
        )

    def stop(self) -> None:
        # Never release a borrowed source on a kill trigger alone. The wait is
        # the ownership boundary, including when two cancellation paths meet.
        with self.stopping:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()

    def dispose(self) -> None:
        self.stop()
        # Disposal holds the caller gate as well: a parent slice read may
        # still own the buffer after a concurrent pause has stopped the child.
        self.snapshot.close()
        self.reservation.close()
        if self.process.stdin is not None:
            self.process.stdin.close()
        if self.process.stdout is not None:
            self.process.stdout.close()


class FrameInspection:
    """Keep cursor reuse behind current per-reader authorization and integrity.

    Only this instance's serialized caller owns payload copies. Eight total
    readers may wait without copying VIDEO. Unsupported platforms retain the
    existing one-shot renderer; supported platforms never bypass containment.
    """

    def __init__(
        self, source_owner: Callable[[], AbstractContextManager[object]] = nullcontext
    ) -> None:
        self.source_owner = source_owner
        self.serial = Lock()
        self.state = Lock()
        self.credits = _Credits()
        self.admitted: ContextVar[_Reservation | None] = ContextVar(
            "frame_inspection_reservation", default=None
        )
        self.reader_admitted: ContextVar[bool] = ContextVar(
            "frame_inspection_reader", default=False
        )
        self.session: _Session | None = None
        self.waiters = 0
        self.paused = 0
        self.preempted = Event()
        self.closed = False
        self.idle: Timer | None = None
        self.activity = 0
        self.supported = sys.platform == "linux" and os.path.isdir("/proc/self/fd")

    def _check(self) -> None:
        check_media_work()
        with self.state:
            if self.paused or self.closed:
                raise RenditionUnavailable("execution takes priority over frame inspection")

    def _write(self, fd: int, data: bytes) -> None:
        view = memoryview(data)
        while view:
            self._check()
            if select.select([], [fd], [], 0.02)[1]:
                count = os.write(fd, view)
                if not count:
                    raise EOFError("inspection child closed")
                view = view[count:]

    def _send(self, session: _Session, data: bytes) -> None:
        handle = session.process.stdin
        assert handle is not None
        self._write(handle.fileno(), struct.pack("!I", len(data)))
        self._write(handle.fileno(), data)

    def _read(self, fd: int, size: int, work: _Reservation | None = None) -> bytes:
        result = bytearray()
        while len(result) < size:
            self._check()
            if select.select([fd], [], [], 0.02)[0]:
                chunk = os.read(fd, min(size - len(result), 64 * 1024))
                if not chunk:
                    raise EOFError("inspection child closed")
                result.extend(chunk)
        if work is None:
            return bytes(result)
        reservation = work.split(size)
        try:
            return InspectionPNG(result, reservation)
        except BaseException:
            reservation.close()
            raise

    def _receive(self, session: _Session, limit: int, work: _Reservation | None = None) -> bytes:
        handle = session.process.stdout
        assert handle is not None
        size = struct.unpack("!I", self._read(handle.fileno(), 4))[0]
        if size > limit:
            raise ValueError("inspection response exceeds its budget")
        return self._read(handle.fileno(), size, work)

    def _metadata(self, session: _Session) -> dict[str, Any]:
        while True:
            metadata = json.loads(self._receive(session, 64 * 1024))
            if "read" not in metadata:
                return metadata
            if metadata.get("sequence") != session.sequence:
                raise ValueError("component read belongs to another inspection request")
            buffer = session.snapshot.buffers.get(metadata["read"])
            if buffer is None:
                raise ValueError("component read refers outside the admitted value")
            self._check()
            self._send(session, buffer.read(metadata["offset"], metadata["size"]))

    @contextmanager
    def reader(self) -> Generator[None]:
        """Count HTTP aliases before sharing work, and direct callers once."""
        self._check()
        if self.reader_admitted.get():
            yield
            return
        with self.state:
            if self.waiters >= 8:
                raise RenditionUnavailable("frame inspection is busy")
            self.waiters += 1
        token = self.reader_admitted.set(True)
        try:
            yield
        finally:
            self.reader_admitted.reset(token)
            with self.state:
                self.waiters -= 1

    @contextmanager
    def _admit(self) -> Generator[_Reservation]:
        self._check()
        active = self.admitted.get()
        if active is not None:
            yield active
            return
        with self.reader():
            acquired = False
            work: _Reservation | None = None
            try:
                while not self.serial.acquire(timeout=0.02):
                    self._check()
                acquired = True
                self._check()
                # Reserve the maximum input, receive-copy and parser scratch set
                # before fetching or allocating. Retained PNGs keep their own
                # split credits, including after they leave this method.
                while work is None:
                    self._check()
                    work = self.credits.acquire(_WORK_BYTES)
                    if work is not None:
                        break
                    # A slow HTTP reader may hold credits, never decoder/source
                    # ownership. Execution can preempt this wait without it.
                    if self.session is not None:
                        self.session.dispose()
                        self.session = None
                    with self.credits.changed:
                        self.credits.changed.wait(timeout=0.02)
                with self.state:
                    self.activity += 1
                    if self.idle is not None:
                        self.idle.cancel()
                        self.idle = None
                token = self.admitted.set(work)
                try:
                    yield work
                finally:
                    self.admitted.reset(token)
            finally:
                if work is not None:
                    work.close()
                if acquired:
                    # Component leases end with the request, never the idle cursor.
                    if self.session is not None and self.session.snapshot.buffers:
                        self.session.dispose()
                        self.session = None
                    with self.state:
                        if self.session is not None and not self.paused and not self.closed:
                            self.idle = Timer(2.0, self._expire, args=(self.activity,))
                            self.idle.daemon = True
                            self.idle.start()
                    self.serial.release()

    def produce(self, read: Callable[[], Rendition]) -> Rendition:
        """Admit source preparation and nested cache/decoder reads together."""
        with self._admit(), media_work(self.preempted):
            result = read()
            self._check()
            return result

    def read_png(self, handle: BinaryIO) -> bytes:
        """Charge cached pictures through the same gate as decoded pictures."""
        with self._admit() as work:
            size = os.fstat(handle.fileno()).st_size
            if not 0 <= size <= _RESPONSE_BYTES:
                raise ValueError("cached inspection response exceeds its budget")
            result = bytearray(size)
            with memoryview(result) as view:
                position = 0
                while position < size:
                    self._check()
                    chunk = handle.read(min(size - position, 64 * 1024))
                    if not chunk:
                        raise ValueError("cached inspection response was truncated")
                    view[position : position + len(chunk)] = chunk
                    position += len(chunk)
            self._check()
            reservation = work.split(size)
            try:
                return InspectionPNG(result, reservation)
            except BaseException:
                reservation.close()
                raise

    def inspect(
        self,
        obj: object,
        parameters: Mapping[str, str],
        source: bool = False,
        *,
        ownership: str = "",
        resolve: Callable[[Callable[[], None]], AbstractContextManager[object]] | None = None,
    ) -> Rendition | None:
        if not self.supported:
            return None
        with self._admit() as work:
            return self._inspect(obj, parameters, source, ownership, resolve, work)

    def _inspect(
        self,
        obj: object,
        parameters: Mapping[str, str],
        source: bool,
        ownership: str,
        resolve: Callable[[Callable[[], None]], AbstractContextManager[object]] | None,
        work: _Reservation,
    ) -> Rendition:
        snapshot: InspectionSnapshot | None = None
        try:
            try:
                snapshot = InspectionSnapshot(
                    obj, self.source_owner(), ownership, self._check, resolve
                )
            except InspectionTooLarge as error:
                raise RenditionUnavailable(str(error)) from error
            self._check()
            session = self.session
            if (
                session is None
                or session.snapshot.key != snapshot.key
                or session.process.poll() is not None
            ):
                if session is not None:
                    session.dispose()
                with self.state:
                    if self.paused or self.closed:
                        raise RenditionUnavailable("execution takes priority over frame inspection")
                    retained = work.split(len(snapshot.header) + len(snapshot.payload))
                    try:
                        self.session = session = _Session(snapshot, retained)
                    except BaseException:
                        retained.close()
                        raise
                    snapshot = None
                self._send(session, session.snapshot.header)
                self._send(session, session.snapshot.payload)
            session.snapshot.check()
            session.sequence += 1
            self._send(
                session,
                json.dumps(
                    {"sequence": session.sequence, "parameters": dict(parameters), "source": source}
                ).encode(),
            )
            metadata = self._metadata(session)
            data = self._receive(session, _RESPONSE_BYTES, work)
            session.snapshot.check()
            self._check()
            if metadata["sequence"] != session.sequence:
                raise ValueError("inspection response sequence disagrees")
            if "error" in metadata:
                error = InvalidRenditionRequest if metadata["invalid"] else RenditionUnavailable
                raise error(metadata["error"])
            return Rendition(
                metadata["kind"],
                metadata["mime"],
                data,
                metadata["frameIndex"],
                metadata["frameTime"],
            )
        except BaseException as error:
            if self.session is not None:
                self.session.dispose()
                self.session = None
            if isinstance(error, InvalidRenditionRequest):
                raise
            if isinstance(error, (EOFError, OSError, ValueError)):
                raise RenditionUnavailable("frame inspection child could not complete") from error
            raise
        finally:
            if snapshot is not None:
                snapshot.close()

    def _expire(self, activity: int) -> None:
        if self.serial.acquire(blocking=False):
            try:
                with self.state:
                    if activity != self.activity:
                        return
                if self.session is not None:
                    self.session.dispose()
                    self.session = None
            finally:
                self.serial.release()

    def pause(self) -> None:
        """Refuse new work and confirm exit before execution or shutdown starts."""
        with self.state:
            self.paused += 1
            self.preempted.set()
            if self.idle is not None:
                self.idle.cancel()
            session = self.session
        if session is not None:
            session.stop()
        with self.serial:
            if self.session is not None:
                self.session.dispose()
                self.session = None

    def retire(self, ownership: str) -> None:
        """Abort a known-ended source context without stopping other owners."""
        with self.state:
            session = self.session
        if session is None or session.snapshot.ownership != ownership:
            return
        session.stop()
        with self.serial:
            if self.session is session:
                session.dispose()
                self.session = None

    def resume(self) -> None:
        with self.state:
            self.paused -= 1
            if not self.paused and not self.closed:
                self.preempted.clear()

    def close(self) -> None:
        with self.state:
            self.closed = True
        self.pause()
