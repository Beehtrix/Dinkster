"""AssetRef: the node-facing asset object (DESIGN 3.12).

Nodes never receive filesystem paths from the graph; they receive AssetRefs.
A ref carries identity (content digest) and cheap metadata everywhere; the
bytes are materialized only where and when a node actually reads them,
through whatever resolver the hosting worker was configured with. Crossing
a boundary drops the resolver and rebinds the receiving side's - the ref's
identity, equality, and fingerprint never change.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import BinaryIO, Protocol, runtime_checkable

from dinkster_values.asset_folders import current_asset_folders, use_asset_folders

from .identity import AssetError, require_digest
from .integrity import AssetVerificationRecord, open_verified, verified_local_path
from .revision import open_local_file, windows_file_revision


class AssetResolver(Protocol):
    """Where digests become local bytes. Implementations: local directory
    libraries, disk CAS, HTTP stores, remote peers (planned). Returns None when
    the digest is not locally materializable."""

    def resolve(self, digest: str) -> Path | None: ...


@dataclass(frozen=True)
class AssetResolution:
    path: Path
    verification: AssetVerificationRecord | None = None


@runtime_checkable
class RecordedAssetResolver(Protocol):
    def resolve_asset(self, digest: str) -> AssetResolution | None: ...


@runtime_checkable
class AssetLocationResolver(Protocol):
    def resolve_location(self, virtual_path: str, digest: str) -> Path | None: ...


LocalFileSignature = tuple[int, ...]


def local_file_signature(stat: os.stat_result, source: Path | int) -> LocalFileSignature:
    if isinstance(source, Path) and sys.platform == "win32":
        with open_local_file(source) as handle:
            return local_file_signature(source.stat(), handle.fileno())
    signature = stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino
    return (*signature, windows_file_revision(source)) if sys.platform == "win32" else signature


class ModelHidden(AssetError):
    def __init__(self) -> None:
        super().__init__("Model hidden for this project; unhide it in model settings")


def model_visibility_ids(path: Path, digest: str = "") -> tuple[str, ...]:
    """Content identity when known, plus a restart-stable, unhashed file revision."""
    revision = json.dumps(
        (os.path.normcase(str(path.resolve(strict=True))), local_file_signature(path.stat(), path)),
        separators=(",", ":"),
    ).encode("utf-8")
    local = "local-revision:" + hashlib.sha256(revision).hexdigest()
    return (require_digest(digest), local) if digest else (local,)


def hidden_model_identities(path: Path | None = None, digest: str = "") -> tuple[str, ...]:
    context = current_asset_folders()
    if context is None or not context.hidden_models:
        return ()
    if digest in context.hidden_models:
        return (digest,)
    if path is None:
        return ()
    try:
        return tuple(
            identity
            for identity in model_visibility_ids(path, digest)
            if identity in context.hidden_models
        )
    except (OSError, RuntimeError):
        return ()


def model_is_hidden(path: Path | None = None, digest: str = "") -> bool:
    return bool(hidden_model_identities(path, digest))


def hidden_model_ref_identities(ref: AssetRef | LocalAssetRef) -> tuple[str, ...]:
    context = current_asset_folders()
    if context is None or not context.hidden_models:
        return ()
    if isinstance(ref, AssetRef):
        if identities := hidden_model_identities(digest=ref.digest):
            return identities
        if not ref.virtual_path:
            return ()
        with use_asset_folders(replace(context, hidden_models=())):
            if ref.virtual_path and isinstance(ref.resolver, AssetLocationResolver):
                path = ref.resolver.resolve_location(ref.virtual_path, ref.digest)
            else:
                path = ref.resolver.resolve(ref.digest) if ref.resolver is not None else None
        return hidden_model_identities(path, ref.digest)
    location = ref.resolver.resolve_local(ref.binding) if ref.resolver is not None else None
    return hidden_model_identities(location[0]) if location is not None else ()


def model_ref_is_hidden(ref: AssetRef | LocalAssetRef) -> bool:
    return bool(hidden_model_ref_identities(ref))


@runtime_checkable
class LocalAssetResolver(Protocol):
    def resolve_local(self, binding: str) -> tuple[Path, LocalFileSignature] | None: ...

    def reconcile_local(self, binding: str) -> AssetRef | None: ...


@runtime_checkable
class NamedAssetResolver(Protocol):
    def bind_name(self, name: str, kind: str) -> AssetRef | LocalAssetRef | None: ...


@dataclass(frozen=True)
class LocalAssetRef:
    """An unverified, host-granted local file, never a content identity.

    The opaque binding is scoped to the granting server and file revision.
    It cannot be used as a digest or transferred to another host's stores.
    """

    binding: str
    name: str
    size: int
    virtual_path: str
    media_type: str = "application/octet-stream"
    resolver: LocalAssetResolver | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.binding or type(self.size) is not int or self.size < 0:
            raise AssetError("local asset requires a binding and nonnegative size")

    def local_revision(self) -> tuple[Path, LocalFileSignature]:
        """Check the grant and return the file revision for process-local reuse."""
        location = self.resolver.resolve_local(self.binding) if self.resolver else None
        if location is None:
            raise AssetError("local asset binding is unavailable, revoked or changed")
        if model_is_hidden(location[0]):
            raise ModelHidden()
        return location

    def verified(self) -> AssetRef | None:
        return self.resolver.reconcile_local(self.binding) if self.resolver else None

    def local_path(self) -> Path:
        return self.local_revision()[0]

    def open(self) -> BinaryIO:
        path, signature = self.local_revision()
        try:
            handle = open_local_file(path)
        except OSError as error:
            raise AssetError("local asset is unavailable or has an active writer") from error
        try:
            opened = local_file_signature(os.fstat(handle.fileno()), handle.fileno())
            # Windows creation time can differ between path and descriptor stats.
            if (
                opened[:2] != signature[:2]
                or opened[3:] != signature[3:]
                or (os.name != "nt" and opened[2] != signature[2])
            ):
                raise AssetError("local asset changed while opening")
        except OSError as error:
            handle.close()
            raise AssetError("local asset revision is unavailable while opening") from error
        except BaseException:
            handle.close()
            raise
        return handle

    def read_bytes(self) -> bytes:
        with self.open() as handle:
            return handle.read()

    def to_wire(self) -> dict[str, object]:
        return {
            "verification": "unverified",
            "localBinding": self.binding,
            "name": self.name,
            "size": self.size,
            "mediaType": self.media_type,
            "virtualPath": self.virtual_path,
        }

    @classmethod
    def from_wire(
        cls, wire: Mapping[str, object], resolver: LocalAssetResolver | None = None
    ) -> LocalAssetRef:
        binding, size = wire.get("localBinding"), wire.get("size")
        if (
            wire.get("verification") != "unverified"
            or "digest" in wire
            or not isinstance(binding, str)
            or type(size) is not int
        ):
            raise AssetError("invalid unverified local asset wire value")
        return cls(
            binding,
            str(wire.get("name", "")),
            size,
            str(wire.get("virtualPath", "")),
            str(wire.get("mediaType", "")),
            resolver,
        )


@dataclass(frozen=True)
class AssetRef:
    """Identity plus metadata; never a path. Node authors receive these for
    schema inputs of type ``dinkster.asset`` and call ``local_path()`` /
    ``open()`` when they need bytes (hazard H9: writing a node stays boring).

    Equality and hashing are identity-and-metadata only: the resolver is a
    location-specific binding, not part of what the value *is*."""

    digest: str
    name: str
    size: int
    media_type: str = "application/octet-stream"
    virtual_path: str = ""
    resolver: AssetResolver | None = field(default=None, compare=False, repr=False, hash=False)

    def __post_init__(self) -> None:
        require_digest(self.digest)
        if self.size < 0:
            raise AssetError(f"asset size must be >= 0, got {self.size}")

    def _resolution(self) -> AssetResolution:
        """Locate a candidate path via the bound resolver - a location hint,
        not yet a content guarantee (resolvers use metadata heuristics)."""
        if model_ref_is_hidden(self):
            raise ModelHidden()
        if self.resolver is None:
            raise AssetError(
                f"asset '{self.name}' ({self.digest}) has no resolver bound in "
                "this process; the hosting worker was not configured with an "
                "asset store"
            )
        if isinstance(self.resolver, RecordedAssetResolver):
            resolution = self.resolver.resolve_asset(self.digest)
        else:
            path = self.resolver.resolve(self.digest)
            resolution = None if path is None else AssetResolution(path)
        if resolution is None:
            raise AssetError(
                f"asset '{self.name}' ({self.digest}) is not materializable "
                "here: no configured store holds its content"
            )
        return resolution

    def _resolved_path(self) -> Path:
        return self._resolution().path

    def local_path(self) -> Path:
        """Materialize the asset and return a real local path whose content
        was verified at ingest and whose descriptor still matches that record.

        The path is a read-only view of content: treat it as scoped to this
        invocation, never store it in outputs (identity is the digest).
        Managed produced bytes retain read ownership until this invocation ends.
        Legacy and direct resolvers without an ingest record hash from the open
        descriptor. A path is rebindable by nature - after return the only
        remaining window is a concurrent writer, which is outside the threat
        model. Prefer :meth:`open` where a handle works."""
        resolution = self._resolution()
        return verified_local_path(resolution.path, self.digest, resolution.verification)

    def open(self) -> BinaryIO:
        """Open the asset for reading. The returned handle's bytes are
        bound to the ingest record through descriptor metadata. Resolvers
        without a record hash the same descriptor. Raises AssetIntegrityError
        on mismatch, never silently falls back from a stale record."""
        resolution = self._resolution()
        return open_verified(resolution.path, self.digest, resolution.verification)

    def read_bytes(self) -> bytes:
        """Read the asset's full content, verified like :meth:`open`."""
        with self.open() as handle:
            return handle.read()

    def to_wire(self) -> dict[str, object]:
        return {
            "digest": self.digest,
            "name": self.name,
            "size": self.size,
            "mediaType": self.media_type,
            "virtualPath": self.virtual_path,
        }

    @classmethod
    def from_wire(
        cls, wire: Mapping[str, object], resolver: AssetResolver | None = None
    ) -> AssetRef:
        digest = wire.get("digest")
        if not isinstance(digest, str):
            raise AssetError(f"asset wire form requires a 'digest' string, got: {wire!r}")
        size = wire.get("size", 0)
        if not isinstance(size, int):
            raise AssetError(f"asset 'size' must be an integer, got {size!r}")
        return cls(
            digest=digest,
            name=str(wire.get("name", "")),
            size=size,
            media_type=str(wire.get("mediaType", "application/octet-stream")),
            virtual_path=str(wire.get("virtualPath", "")),
            resolver=resolver,
        )
