"""Library helper error statuses and ambiguous-write diagnostics for HTTP hosts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .client import LibraryError

__all__ = [
    "ERROR_STATUS",
    "LIST_ERROR_STATUS",
    "library_error_body",
]

ERROR_STATUS: Mapping[str, int] = {"stale": 409, "missing": 404, "invalid": 400, "retired": 410}
"""HTTP status for a helper error code on a project route; any other code is 503."""
LIST_ERROR_STATUS: Mapping[str, int] = {"invalid": 400, "missing": 400}
"""The same for ``GET /api/library``."""


def library_error_body(error: LibraryError, *, mutating: bool = False) -> dict[str, object]:
    detail = (
        "Lost the library connection. Your last change may have saved; "
        "check it before trying again."
        if mutating and error.code in {"disconnected", "timeout"}
        else str(error)
    )
    return {"error": detail, "code": error.code, "message": detail}
