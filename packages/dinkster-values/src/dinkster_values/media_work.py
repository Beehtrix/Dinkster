"""Cooperative cancellation for borrowed media sources and decoder workers."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event

_stopped: ContextVar[Event | None] = ContextVar("media_work_stopped", default=None)


def check_media_work() -> None:
    stopped = _stopped.get()
    if stopped is not None and stopped.is_set():
        raise ConnectionAbortedError("no media consumers remain")


@contextmanager
def media_work(stopped: Event) -> Generator[None]:
    token = _stopped.set(stopped)
    try:
        check_media_work()
        yield
    finally:
        _stopped.reset(token)
