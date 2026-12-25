"""Cooperative cancellation for borrowed media sources and decoder workers."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event

_stopped: ContextVar[tuple[Event, ...]] = ContextVar("media_work_stopped", default=())


@dataclass(frozen=True)
class MediaFeedback:
    cancelled: Callable[[], bool]
    progress: Callable[[int, int, str], None]
    preview: Callable[[bytes, int, int], None] | None


media_feedback: ContextVar[MediaFeedback | None] = ContextVar("media_feedback", default=None)


def check_media_work() -> None:
    feedback = media_feedback.get()
    if feedback is not None and feedback.cancelled():
        raise InterruptedError("media work cancelled")
    if any(stopped.is_set() for stopped in _stopped.get()):
        raise ConnectionAbortedError("no media consumers remain")


@contextmanager
def media_work(stopped: Event) -> Generator[None]:
    token = _stopped.set((*_stopped.get(), stopped))
    try:
        check_media_work()
        yield
    finally:
        _stopped.reset(token)
