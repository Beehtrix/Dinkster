"""HTTP declarations shared by the engine and Home, outside pack environments."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from dinkster_library import LibraryError
from dinkster_library.http_routes import ERROR_STATUS, LIST_ERROR_STATUS, library_error_body
from dinkster_store.http_endpoints import EndpointError, invalid_request


@contextmanager
def library_errors(*, mutating: bool = False, listing: bool = False) -> Generator[None]:
    """Keep helper codes, statuses and ambiguous-save warnings at one boundary."""
    try:
        yield
    except LibraryError as error:
        statuses = LIST_ERROR_STATUS if listing else ERROR_STATUS
        message = str(library_error_body(error, mutating=mutating)["message"])
        raise EndpointError(statuses.get(error.code, 503), error.code, message) from error
    except ValueError as error:
        raise invalid_request(str(error)) from error
