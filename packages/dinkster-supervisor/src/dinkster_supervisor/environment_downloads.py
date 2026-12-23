"""Verified artifact downloads for environment installation."""

from __future__ import annotations

import hashlib
import ipaddress
import re
import time
from collections.abc import Callable
from http.client import HTTPException, HTTPMessage, HTTPResponse
from pathlib import Path, PurePosixPath
from typing import IO, BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dinkster_store.primitives import open_read, replace_file

from .environment_progress import preparation_progress
from .limits import ENVIRONMENT_METADATA_LIMIT_BYTES, ENVIRONMENT_STREAM_CHUNK_BYTES

__all__ = ["DownloadError", "artifact_available", "fetch_artifact", "read_metadata"]

_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_CONTENT_RANGE_PATTERN = re.compile(r"bytes (\d+)-(\d+)/(\d+)\Z")
_USER_AGENT = "dinkster-env"
_REMOTE_ATTEMPTS = 3
_METADATA_BUDGET_SECONDS = 120
_ARTIFACT_BUDGET_SECONDS = 1800
_SOCKET_TIMEOUT_SECONDS = 30
STAGING_ROOT = "https://releases.dinkster.org/dev/v1"


class DownloadError(ValueError):
    """An artifact could not be obtained intact from any configured mirror."""


class _ArtifactIntegrityError(DownloadError):
    """Downloaded bytes do not match the artifact's expected size or digest."""


class _SafeRedirects(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        if req.full_url.startswith(STAGING_ROOT + "/"):
            raise DownloadError("staged artifacts cannot redirect")
        _validate_remote_url(newurl, allow_query=True)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_metadata(mirror: str, relative_path: str) -> bytes:
    """Read a bounded channel or manifest without creating a local project/cache."""
    _validate_path(relative_path)
    maximum = ENVIRONMENT_METADATA_LIMIT_BYTES
    parsed = urlparse(mirror)
    if parsed.scheme and not Path(mirror).is_absolute():
        _validate_remote_url(mirror)
        url = mirror.rstrip("/") + "/" + quote(relative_path, safe="/")
        request = Request(url, headers={"User-Agent": _USER_AGENT})

        def read_remote(deadline: float) -> bytes:
            with build_opener(_SafeRedirects()).open(
                request, timeout=_remaining_timeout(deadline)
            ) as response:
                if response.status != 200:
                    raise DownloadError(f"unexpected metadata HTTP status {response.status}")
                chunks = bytearray()
                while len(chunks) <= maximum:
                    chunk = _read_http(response, maximum + 1 - len(chunks), deadline)
                    if not chunk:
                        if response.length:
                            raise HTTPException("incomplete metadata response")
                        break
                    chunks.extend(chunk)
                return bytes(chunks)

        data = _retry_remote(mirror, read_remote, _METADATA_BUDGET_SECONDS)
    else:
        root = Path(mirror).resolve(strict=True)
        source = (root / relative_path).resolve(strict=True)
        if not source.is_relative_to(root) or not source.is_file():
            raise DownloadError("metadata is missing or escapes its mirror")
        with open_read(source, "rb") as handle:
            data = handle.read(maximum + 1)
    if len(data) > maximum:
        raise DownloadError("metadata exceeds eight MiB")
    return data


def artifact_available(
    mirrors: tuple[str, ...],
    relative_path: str,
    cached: Path,
    sha256: str,
    size: int,
    *,
    source_url: str | None = None,
) -> bool:
    """Probe without writing; acquisition must still verify remote bytes before use."""
    _validate_request(mirrors, relative_path, sha256, size)
    if not cached.is_symlink() and _matches(cached, sha256, size):
        return True
    for mirror in mirrors:
        try:
            parsed = urlparse(mirror)
            if not parsed.scheme or Path(mirror).is_absolute():
                root = Path(mirror).resolve(strict=True)
                source = (root / relative_path).resolve(strict=True)
                if source.is_relative_to(root) and _matches(source, sha256, size):
                    return True
                continue
            url = source_url or mirror.rstrip("/") + "/" + quote(relative_path, safe="/")
            _validate_remote_url(url, allow_query=source_url is not None)
            request = Request(url, method="HEAD", headers={"User-Agent": _USER_AGENT})
            with build_opener(_SafeRedirects()).open(
                request, timeout=_SOCKET_TIMEOUT_SECONDS
            ) as response:
                if response.status == 200 and response.headers.get("Content-Length") == str(size):
                    return True
        except (HTTPError, HTTPException, URLError, OSError, ValueError):
            continue
    return False


def fetch_artifact(
    mirrors: tuple[str, ...],
    relative_path: str,
    destination: Path,
    sha256: str,
    size: int | None,
    *,
    source_url: str | None = None,
) -> Path:
    """Fetch one verified artifact, trying mirrors in the caller's order.

    ``destination.part`` keeps incomplete bytes so a later call can resume an
    interrupted HTTP transfer. The completed destination is only published
    after its SHA-256 and, when supplied, exact size have been verified. A missing
    size is measured from the verified file, without a separate metadata request.
    """
    _validate_request(mirrors, relative_path, sha256, size)
    destination = Path(destination)
    partial = destination.with_name(f"{destination.name}.part")
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_symlink():
        destination.unlink()
    if partial.is_symlink():
        partial.unlink()
    if destination.exists():
        if _matches(destination, sha256, size):
            return destination
        destination.unlink()

    if partial.exists() and size is not None and partial.stat().st_size > size:
        partial.unlink()
    if partial.exists() and (size is None or partial.stat().st_size == size):
        if _matches(partial, sha256, size):
            replace_file(partial, destination, durable=False)
            return destination
        partial.unlink()

    failures: list[str] = []
    for mirror in mirrors:
        try:
            _download_from_mirror(
                mirror, relative_path, partial, sha256, size, source_url=source_url
            )
            replace_file(partial, destination, durable=False)
            return destination
        except (HTTPError, HTTPException, URLError, OSError, ValueError) as exc:
            failures.append(f"{_mirror_label(mirror)}: {_failure_reason(exc)}")
            if partial.exists() and size is not None and partial.stat().st_size > size:
                partial.unlink()

    detail = "; ".join(failures) if failures else "no mirrors configured"
    raise DownloadError(f"artifact {relative_path!r} could not be downloaded: {detail}")


def _validate_request(
    mirrors: tuple[str, ...], relative_path: str, sha256: str, size: int | None
) -> None:
    if not mirrors:
        raise DownloadError("artifact download requires at least one mirror")
    _validate_path(relative_path)
    if not _DIGEST_PATTERN.fullmatch(sha256):
        raise DownloadError("artifact SHA-256 must be 64 lowercase hexadecimal characters")
    if size is not None and (type(size) is not int or size < 0):
        raise DownloadError("artifact size must be a non-negative integer")


def _validate_path(relative_path: str) -> None:
    path = PurePosixPath(relative_path)
    if (
        not relative_path
        or "\\" in relative_path
        or urlparse(relative_path).scheme
        or path.is_absolute()
        or any(part in {"", ".", ".."} or ":" in part for part in relative_path.split("/"))
        or any(ord(character) < 32 for character in relative_path)
    ):
        raise DownloadError(f"unsafe artifact path {relative_path!r}")


def _download_from_mirror(
    mirror: str,
    relative_path: str,
    partial: Path,
    sha256: str,
    size: int | None,
    *,
    source_url: str | None = None,
) -> None:
    parsed = urlparse(mirror)
    remote = bool(parsed.scheme and not Path(mirror).is_absolute())
    if remote:
        _validate_remote_url(mirror)

    def download(deadline: float) -> None:
        def stream() -> str:
            try:
                if remote:
                    return _download_http(
                        mirror, relative_path, partial, size, deadline, source_url=source_url
                    )
                return _download_local(Path(mirror), relative_path, partial, size)
            except _ArtifactIntegrityError:
                partial.unlink(missing_ok=True)
                raise

        resumed = partial.exists() and partial.stat().st_size > 0
        streamed_digest = stream()
        if not remote and streamed_digest != sha256 and partial.stat().st_size == size and resumed:
            # A saved prefix may be corrupt even when the resumed suffix is valid.
            # Remote refetches instead consume the shared retry budget.
            partial.unlink()
            streamed_digest = stream()
        if (size is None or partial.stat().st_size == size) and streamed_digest == sha256:
            return
        if size is None or partial.stat().st_size == size:
            partial.unlink()
        raise _ArtifactIntegrityError("returned corrupt or short data")

    if remote:
        _retry_remote(mirror, download, _ARTIFACT_BUDGET_SECONDS)
    else:
        download(0)


def _remaining_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("mirror time budget exhausted")
    return min(_SOCKET_TIMEOUT_SECONDS, remaining)


def _retry_remote[T](mirror: str, operation: Callable[[float], T], budget: float) -> T:
    # A read1 call performs at most one socket read. The final blocking operation
    # can overrun the shared budget by at most the socket timeout (30 seconds).
    deadline = time.monotonic() + budget
    failures: list[str] = []
    for attempt in range(1, _REMOTE_ATTEMPTS + 1):
        try:
            _remaining_timeout(deadline)
            return operation(deadline)
        except (HTTPException, URLError, OSError, ValueError) as exc:
            failures.append(f"attempt {attempt}: {_failure_reason(exc)}")
            transient = (
                500 <= exc.code < 600
                if isinstance(exc, HTTPError)
                else isinstance(
                    exc,
                    (
                        URLError,
                        HTTPException,
                        ConnectionError,
                        TimeoutError,
                        _ArtifactIntegrityError,
                    ),
                )
            )
            if isinstance(exc, HTTPError):
                exc.close()
            delay = 2 ** (attempt - 1)
            if not transient or attempt == _REMOTE_ATTEMPTS or time.monotonic() + delay >= deadline:
                raise DownloadError(f"{_mirror_label(mirror)}: {'; '.join(failures)}") from exc
            time.sleep(delay)
    raise DownloadError(f"{_mirror_label(mirror)}: {'; '.join(failures)}")


def _download_local(mirror: Path, relative_path: str, partial: Path, size: int | None) -> str:
    root = mirror.resolve(strict=True)
    source = (root / PurePosixPath(relative_path)).resolve(strict=True)
    if not source.is_relative_to(root) or not source.is_file():
        raise ValueError("artifact is missing")
    offset = partial.stat().st_size if partial.exists() else 0
    if size is not None and offset > size:
        partial.unlink()
        offset = 0
    with open_read(source, "rb") as stream:
        stream.seek(offset)
        return _append_stream(stream, partial, offset, size)


def _download_http(
    mirror: str,
    relative_path: str,
    partial: Path,
    size: int | None,
    deadline: float,
    *,
    source_url: str | None = None,
) -> str:
    _validate_remote_url(mirror)
    base = mirror if mirror.endswith("/") else f"{mirror}/"
    url = source_url or urljoin(base, quote(relative_path, safe="/"))
    _validate_remote_url(url, allow_query=source_url is not None)
    offset = partial.stat().st_size if partial.exists() else 0
    # A resolver may supply only a digest; without a total, restart rather than guess a range.
    if partial.exists() and (size is None or offset > size):
        partial.unlink()
        offset = 0
    headers = {"User-Agent": _USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(url, headers=headers)
    with build_opener(_SafeRedirects()).open(
        request, timeout=_remaining_timeout(deadline)
    ) as response:
        status = response.status
        if offset and status == 206:
            assert size is not None
            _validate_content_range(response.headers.get("Content-Range"), offset, size)
        elif offset and status == 200:
            partial.unlink(missing_ok=True)
            offset = 0
        elif status != 200:
            raise ValueError(f"unexpected HTTP status {status}")
        return _append_stream(response, partial, offset, size, deadline=deadline)


def _read_http(response: HTTPResponse, maximum: int, deadline: float) -> bytes:
    _remaining_timeout(deadline)
    return response.read1(maximum)


def _append_stream(
    stream: BinaryIO, partial: Path, offset: int, size: int | None, *, deadline: float | None = None
) -> str:
    digest = hashlib.sha256()
    if offset:
        with open_read(partial, "rb") as prefix:
            while chunk := prefix.read(ENVIRONMENT_STREAM_CHUNK_BYTES):
                digest.update(chunk)
    mode = "ab" if offset else "wb"
    received = offset
    preparation_progress("downloading", received, size or 0)
    with partial.open(mode) as output:
        while chunk := (
            _read_http(stream, ENVIRONMENT_STREAM_CHUNK_BYTES, deadline)
            if isinstance(stream, HTTPResponse) and deadline is not None
            else stream.read(ENVIRONMENT_STREAM_CHUNK_BYTES)
        ):
            received += len(chunk)
            if size is not None and received > size:
                raise _ArtifactIntegrityError("response exceeds expected size")
            output.write(chunk)
            digest.update(chunk)
            preparation_progress("downloading", received, size or 0)
    return digest.hexdigest()


def _validate_content_range(value: str | None, offset: int, size: int) -> None:
    match = _CONTENT_RANGE_PATTERN.fullmatch(value or "")
    if match is None or tuple(int(part) for part in match.groups()) != (offset, size - 1, size):
        raise ValueError("invalid Content-Range for resumed download")


def _matches(path: Path, sha256: str, size: int | None) -> bool:
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    digest = hashlib.sha256()
    with open_read(path, "rb") as source:
        while chunk := source.read(ENVIRONMENT_STREAM_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest() == sha256


def _validate_remote_url(url: str, *, allow_query: bool = False) -> None:
    parsed = urlparse(url)
    if parsed.username or parsed.password or parsed.fragment or (parsed.query and not allow_query):
        raise ValueError("unsafe mirror URL")
    if parsed.scheme == "https" and parsed.hostname:
        return
    if parsed.scheme == "http" and parsed.hostname and _is_loopback(parsed.hostname):
        return
    raise ValueError("mirror URL must use HTTPS or loopback HTTP")


def _is_loopback(hostname: str) -> bool:
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _mirror_label(mirror: str) -> str:
    parsed = urlparse(mirror)
    if not parsed.scheme:
        return "local mirror"
    return f"{parsed.scheme} mirror {parsed.hostname or 'unknown host'}"


def _failure_reason(exc: BaseException) -> str:
    if isinstance(exc, HTTPError):
        ray = exc.headers.get("cf-ray")
        return f"HTTP {exc.code}" + (f" (cf-ray={ray})" if ray else "")
    if isinstance(exc, URLError):
        return "network error"
    return str(exc) or exc.__class__.__name__
