"""Library helper error statuses and ambiguous-write diagnostics for HTTP hosts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .client import LibraryError

__all__ = [
    "ERROR_STATUS",
    "LIST_ERROR_STATUS",
    "library_error_message",
]

ERROR_STATUS: Mapping[str, int] = {
    "stale": 409,
    "missing": 404,
    "invalid": 400,
    "duplicate-workflow-name": 400,
}
"""HTTP status for a helper error code on a project route; any other code is 503.

A duplicate name is 400, not 409, because clients read 409 as a stale revision.
"""
LIST_ERROR_STATUS: Mapping[str, int] = {"invalid": 400, "missing": 400}
"""The same for ``GET /api/library``."""


def library_error_message(error: LibraryError, *, mutating: bool = False) -> str:
    """The message for a helper error; a lost connection may have saved a write."""
    if mutating and error.code in {"disconnected", "timeout"}:
        return (
            "Lost the library connection. Your last change may have saved; "
            "check it before trying again."
        )
    return str(error)
