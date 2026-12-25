"""Advisory cross-process file locking for content stores.

One writer at a time per store: staging (``acquire``/``apply``) and
collection (``gc``) mutate the same content-addressed directories, and
once a store is shared between install roots those writers live in
different processes. The lock is a plain advisory file lock on a
``.lock`` file at the store's content root - ``flock`` on POSIX,
``LockFileEx`` on Windows - so it needs no daemon, dies with its
holder (no stale-lock cleanup), and costs nothing when uncontended.

Readers never take it: activation is one ``os.replace`` of a pointer,
``packs_for_serving`` reads immutable digest-addressed content, and gc
only deletes content no registered root references - so a serving
engine never races a writer on anything it can observe.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from dinkster_store.primitives import lock_file

__all__ = ["StoreLockTimeout", "hold_lock"]


class StoreLockTimeout(Exception):
    """The store lock stayed held past the timeout - another process is
    mid-stage or mid-gc; the caller should say so, not corrupt."""


@contextmanager
def hold_lock(path: Path, timeout: float) -> Iterator[None]:
    """Hold the exclusive lock at ``path`` for the with-block.

    Polls non-blocking acquisition until ``timeout`` seconds pass, then
    raises :class:`StoreLockTimeout`. Poll-with-timeout rather than a
    blocking wait so a wedged holder produces a loud, attributable
    failure instead of a silently hung CLI.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        try:
            stack.enter_context(lock_file(path, timeout=timeout))
        except TimeoutError as exc:
            raise StoreLockTimeout(
                f"{path}: store lock held by another process for over "
                f"{timeout:.0f}s (a concurrent install/gc may be in "
                "progress; retry when it finishes)"
            ) from exc
        yield
