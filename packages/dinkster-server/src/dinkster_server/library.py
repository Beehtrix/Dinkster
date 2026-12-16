"""Workflow persistence surface: client upload + scoped library (DESIGN
roadmap: "Workflow persistence: workflows as assets" + the identity/scoping
constraint).

Two layers with a hard boundary between them:

- BYTES are immutable, content-addressed, globally deduplicated. Generic
  uploads remain opaque; ImageDocument uses a dedicated validation and
  dependency-adoption route before its bytes become a trusted document.
- RECORDS are mutable and scoped: display name, labels, folder, pointing
  at bytes by digest. Every record operation takes an explicit scope
  (single-user mode is the reserved scope "local"); membership is scoped
  even though bytes deduplicate globally, so knowing a digest or record
  id grants nothing across scopes.

Surface (present only when create_app got a ServerLibrary):

- POST   /api/assets?scope=              upload raw bytes; Content-Type is
                                         recorded nowhere (records carry
                                         mediaType); optional X-Dinkster-Digest
                                         header verified against the bytes;
                                         413 over the limit; -> {"digest"}
                                         (201 new scoped grant, 200 already-granted)
- POST   /api/assets?scope=&name=        named file import through a granted
                                         project folder; optional project,
                                         mount and relative folder;
                                         -> {"digest", "asset"} (201)
- POST   /api/assets/media               bounded classified media ingest with
                                         exact scoped immutable authority
- GET    /api/assets/{digest}            bytes back, digest-immutable:
                                         quoted digest ETag, If-None-Match
                                         304, forever cache lifetime (the
                                         icon/blueprint contract)
- GET    /api/assets/{digest}/preview    shared media thumbnail image, edge 512
- GET    /api/assets/{digest}/video      browser playback, or PNG with ?frame=N/Ns;
                                         both accept edits; PNG returns frame index/time
- GET    /api/assets/{digest}/thumbnail  WebP image/video with Duration for video
                                         and X-Dinkster-Source-Size (WxH) for both,
                                         JSON peaks/duration for audio;
                                         fixed size 128/256/512, default 256
- GET    /api/assets/{digest}/metadata   digest-keyed probe facts (probe.py:
                                         safetensors headers today); 404
                                         when not held; immutable-cache
- GET    /api/assets/{digest}/sources    provenance record (leads, never
                                         authorities); empty record when
                                         unknown  [with a ProvenanceStore]
- POST   /api/assets/{digest}/sources    register leads {urls, license?,
                                         note?}; additive merge
                                         [with a ProvenanceStore]
- POST   /api/library                    create record {scope, name, digest,
                                         mediaType, labels?, folder?}; 409
                                         when the digest is not held here
                                         (upload first)
- GET    /api/library?scope=&q=&label=&limit=&cursor=
                                         query-first, cursor-paged; the
                                         cursor binds the query that made
                                         it (400 on mismatch)
- GET    /api/library/{id}?scope=        one record; wrong scope is 404
- PATCH  /api/library/{id}               {scope, revision, name?, digest?,
                                         mediaType?, labels?, folder?};
                                         409 stale-revision, 404 unknown
- DELETE /api/library/{id}?scope=        removes the record, never bytes
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, BinaryIO, TypeVar, cast
from urllib.parse import urlsplit, urlunsplit

from aiohttp import web
from dinkster_assets import (
    LATENT_ASSET_KIND,
    LATENT_MEDIA_TYPE,
    AcquisitionResult,
    AssetError,
    AssetIntegrityError,
    AssetNeed,
    AssetRef,
    AssetResolver,
    AssetSource,
    AssetVault,
    AssetWriter,
    ChainResolver,
    LibraryStore,
    LocalAssetRef,
    MediaGrant,
    PackAssetCatalog,
    ProvenanceRecord,
    ProvenanceStore,
    PublicAcquisitionReceiptStore,
    PublicAcquisitionSourceV1,
    RemoteSource,
    SaveTarget,
    StaleRevision,
    acquire_need,
    classify_media_file,
    is_digest,
    new_hasher,
    open_verified,
    parse_latent_asset,
)
from dinkster_assets.model import AssetResolution, LocalAssetResolver, RecordedAssetResolver
from dinkster_assets.probe import probe_cached
from dinkster_image_document import decode_document
from dinkster_protocol import AssetFolderContext, SavedArtifact
from dinkster_schema.reporting import ImageDocumentArtifact
from dinkster_store.http_endpoints import EndpointError
from dinkster_store.primitives import replace_file
from dinkster_values import (
    LATENT_UPLOAD_HEADROOM_BYTES,
    LATENT_UPLOAD_LIMIT_BYTES,
    MEBIBYTE,
    MEDIA_AUDIO_UPLOAD_LIMIT_BYTES,
    MEDIA_IMAGE_UPLOAD_LIMIT_BYTES,
    MEDIA_MODEL3D_UPLOAD_LIMIT_BYTES,
    MEDIA_VIDEO_UPLOAD_LIMIT_BYTES,
)

from .asset_stream import open_sized, open_verified_sized, stream_verified
from .auth import LOCAL_PRINCIPAL, principal_for, resolve_scope
from .local_uploads import LOCAL_UPLOADS_KEY, install_local_uploads
from .lookups import announce_asset_kinds, recorded_asset_kinds
from .paging import decode_cursor, encode_cursor

if TYPE_CHECKING:
    from .cleanup import CleanupPolicy, EngineReferences
    from .queue import Job
    from .routes.mounts import ImportFileQuery

__all__ = [
    "LIBRARY_KEY",
    "ServerLibrary",
    "add_library_routes",
    "import_file",
    "require_asset_read",
]

DIGEST_HEADER = "X-Dinkster-Digest"
IMAGE_DOCUMENT_MEDIA_TYPE = "application/vnd.dinkster.image-document+json"
#: Ceilings when upload size limits are enabled. The keys also define which
#: classified media kinds the ingest endpoint accepts.
_MEDIA_UPLOAD_LIMITS: Mapping[str, int] = MappingProxyType(
    {
        "media/image": MEDIA_IMAGE_UPLOAD_LIMIT_BYTES,
        "media/audio": MEDIA_AUDIO_UPLOAD_LIMIT_BYTES,
        "media/video": MEDIA_VIDEO_UPLOAD_LIMIT_BYTES,
        "media/model3d": MEDIA_MODEL3D_UPLOAD_LIMIT_BYTES,
    }
)
_MEDIA_KINDS = frozenset(_MEDIA_UPLOAD_LIMITS)
_MEDIA_TYPES = frozenset(
    (
        "image/png",
        "image/jpeg",
        "image/webp",
        "audio/wav",
        "audio/flac",
        "audio/mpeg",
        "audio/ogg",
        "audio/webm",
        "audio/mp4",
        "video/mp4",
        "video/webm",
        "video/x-matroska",
        "model/gltf-binary",
        "model/ply",
    )
)
_MEDIA_NAME_LIMIT = 255
_MEDIA_UPLOAD_CHUNK_SIZE = 8 * MEBIBYTE
_LATENT_UPLOAD_IDLE_SECONDS = 30.0
_LATENT_UPLOAD_HEADROOM = LATENT_UPLOAD_HEADROOM_BYTES
_T = TypeVar("_T")


@dataclass(frozen=True)
class ServerLibrary:
    """What create_app needs to serve persistence: a writable vault for
    the bytes and the scoped record store. Bundled because records that
    cannot check byte presence, or uploads with nowhere to browse, are
    each half a feature."""

    vault: AssetVault
    store: LibraryStore
    cleanup_policy: CleanupPolicy | None = field(default=None, kw_only=True)
    engine_references: EngineReferences | None = field(default=None, kw_only=True)
    preview_vaults: tuple[AssetVault, ...] = field(default=(), kw_only=True)
    temporary_vaults: tuple[AssetVault, ...] = field(default=(), kw_only=True)
    keep_temporary_files: bool = field(default=False, kw_only=True)
    upload_limit: int = 16 * MEBIBYTE
    #: Per-kind bounds for classified media ingest; must cover _MEDIA_KINDS.
    media_upload_limits: Mapping[str, int] = _MEDIA_UPLOAD_LIMITS
    #: None disables size limits; a map enables ceilings with per-kind lowering.
    upload_limits: Mapping[str, int] | None = field(default_factory=dict[str, int], kw_only=True)
    local_upload_limits: Mapping[str, int] | None = field(init=False)
    #: Optional read fallback for digest GETs (e.g. filesystem mounts).
    #: Hits stream rather than buffer: a mount can hold model-sized files.
    resolver: AssetResolver | None = None
    #: Local-only presence checks must never call a fetching resolver.
    #: Embedding hosts explicitly provide their granted local resolver here.
    local_resolver: AssetResolver | None = None
    project_folders_for: Callable[[str], AssetFolderContext] | None = None
    #: Hosts with mount grants publish named files through the same writer as saves.
    #: Vault-only embedding hosts retain digest-only media storage.
    upload_writer: AssetWriter | None = None
    import_mount: str | Callable[[str], str] = "imports"
    #: Optional digest-keyed source leads (where bytes can be obtained).
    #: Enables the sources routes and job-preflight acquisition; records
    #: are leads, never authorities - fetched bytes verify against the
    #: digest or land nowhere.
    provenance: ProvenanceStore | None = None
    #: Optional pack-declared asset catalog ([[pack.assets]]), maintained
    #: by the composed surface: pack artifact roots for verified packaged
    #: acquisition plus declared needs by digest and by requiring node
    #: type. Job preflight consults it; acquisition still verifies every
    #: byte and still waits for digest-exact consent.
    pack_assets: PackAssetCatalog | None = None
    #: Host-declared distribution leads, required only when a graph names the digest.
    asset_needs: Mapping[str, AssetNeed] = field(default_factory=dict[str, AssetNeed])
    #: Receipt evidence is written only by verified public HTTPS acquisition.
    receipts: PublicAcquisitionReceiptStore | None = None
    #: Current trusted declarations, kept separate from advisory provenance.
    public_sources_for: Callable[[str], Sequence[PublicAcquisitionSourceV1]] | None = None
    model_sources_for_name: Callable[[str, str], Sequence[str]] | None = None
    disabled_model_name_locations: Callable[[str, str], tuple[str, ...]] | None = None
    disabled_model_locations: Callable[[str, str], tuple[str, ...]] | None = None
    hidden_model_name: Callable[[str, str], bool] | None = None
    hidden_model: Callable[[str, str], bool] | None = None
    model_license_review: (
        Callable[
            [AssetNeed | AssetRef | LocalAssetRef | str, str, str], Sequence[dict[str, object]]
        ]
        | None
    ) = None
    #: Host-owned metadata classifier; this package does not depend on inference.
    model_output_profile: Callable[[Path, BinaryIO, str, int], Mapping[str, object]] | None = None
    #: Explicit host configuration, never a client-selected filesystem target.
    scratch_root: Path | None = None
    upload_staging_root: Path | None = None
    #: Serialize the two-resource media publication so one request owns the
    #: byte/grant created result used for exact 200/201 semantics.
    media_ingest_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, init=False, repr=False, compare=False
    )
    latent_ingest_slots: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(2), init=False, repr=False, compare=False
    )
    latent_reservation_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, init=False, repr=False, compare=False
    )
    latent_reserved_bytes: list[int] = field(
        default_factory=lambda: [0], init=False, repr=False, compare=False
    )
    image_document_decode_slots: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(2), init=False, repr=False, compare=False
    )
    image_document_decode_reserved_bytes: list[int] = field(
        default_factory=lambda: [0], init=False, repr=False, compare=False
    )
    image_document_render_slots: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(1), init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        limits = self.upload_limits
        object.__setattr__(self, "local_upload_limits", None)
        if limits is None:
            return
        if set(limits) - {"generic", LATENT_ASSET_KIND, *_MEDIA_KINDS} or any(
            type(limit) is not int or limit <= 0 for limit in limits.values()
        ):
            raise ValueError("upload limits require known kinds and positive integer byte counts")
        saved = dict(limits)
        if self.upload_limit != 16 * MEBIBYTE:
            saved["generic"] = min(self.upload_limit, saved.get("generic", self.upload_limit))
        for kind, limit in self.media_upload_limits.items():
            if limit != _MEDIA_UPLOAD_LIMITS[kind]:
                saved[kind] = min(limit, saved.get(kind, limit))
        object.__setattr__(
            self, "upload_limit", min(self.upload_limit, limits.get("generic", self.upload_limit))
        )
        object.__setattr__(
            self,
            "media_upload_limits",
            MappingProxyType(
                {
                    kind: min(limit, limits.get(kind, limit))
                    for kind, limit in self.media_upload_limits.items()
                }
            ),
        )
        effective = {
            "generic": self.upload_limit,
            **self.media_upload_limits,
            LATENT_ASSET_KIND: min(
                LATENT_UPLOAD_LIMIT_BYTES,
                limits.get(LATENT_ASSET_KIND, LATENT_UPLOAD_LIMIT_BYTES),
            ),
        }
        object.__setattr__(self, "upload_limits", MappingProxyType(effective))
        object.__setattr__(
            self,
            "local_upload_limits",
            MappingProxyType({kind: min(limit, effective[kind]) for kind, limit in saved.items()}),
        )

    @property
    def storage_policy(self) -> LibraryStore | CleanupPolicy:
        return self.cleanup_policy if self.cleanup_policy is not None else self.store

    @property
    def stored_assets(self) -> ChainResolver:
        return ChainResolver(self.vault, *self.preview_vaults)

    def import_mount_for(self, project: str) -> str:
        return self.import_mount(project) if callable(self.import_mount) else self.import_mount

    def locate_resolution(self, digest: str) -> AssetResolution | None:
        resolution = self.stored_assets.resolve_asset(digest)
        if resolution is not None:
            return resolution
        if self.resolver is not None:
            if isinstance(self.resolver, RecordedAssetResolver):
                return self.resolver.resolve_asset(digest)
            if (resolved_path := self.resolver.resolve(digest)) is not None:
                return AssetResolution(resolved_path)
        return None

    def locate(self, digest: str) -> Path | None:
        """Locate byte GETs and metadata through the host's read fallback.

        Preflight and availability use asset_available to exclude acquisition.
        """
        resolution = self.locate_resolution(digest)
        return resolution.path if resolution is not None else None

    def metadata(self, digest: str) -> dict[str, object] | None:
        """Read retained source facts after the caller has authorized the digest."""
        resolution = self.locate_resolution(digest)
        if resolution is None:
            return None
        return probe_cached(
            resolution.path,
            digest,
            self.vault.root / "metadata",
            record=resolution.verification,
        )

    def asset_need(self, digest: str) -> AssetNeed | None:
        """Look up distribution metadata without making it an execution requirement."""
        declared = self.pack_assets.need_for(digest) if self.pack_assets is not None else None
        return declared if declared is not None else self.asset_needs.get(digest)

    def asset_available(self, digest: str) -> bool:
        """Check local bytes with read authority, never acquisition or catalog recovery."""
        for resolver in (self.vault, *self.preview_vaults, self.local_resolver):
            if resolver is None:
                continue
            try:
                with AssetRef(digest, "", 0, resolver=resolver).open():
                    return True
            except (AssetError, OSError):
                continue
        return False

    def preserve_asset(self, digest: str) -> None:
        """Copy saved content out of engine temporary storage before publishing it."""
        if self.vault.has(digest):
            return
        path = self.stored_assets.resolve(digest)
        if path is None:
            if self.local_resolver is not None and self.local_resolver.resolve(digest) is not None:
                return
            raise AssetError("saved asset bytes are unavailable")
        with open_verified(path, digest) as source, self.vault.writer(digest) as writer:
            while chunk := source.read(MEBIBYTE):
                writer.write(chunk)
            writer.commit()

    async def publish_image_documents(
        self, node_id: str, claims: Sequence[ImageDocumentArtifact]
    ) -> tuple[SavedArtifact, ...]:
        from .image_document import publish_original_documents

        return await publish_original_documents(self, node_id, claims)

    def record_saved_artifacts(
        self, job: Job, saved: Sequence[SavedArtifact]
    ) -> tuple[SavedArtifact, ...]:
        """Retain required encoded attachments and catalog saves before completion."""

        def prepare(ref: AssetRef, node_id: str, journal: Path) -> None:
            _write_asset_observation_journal(
                journal,
                {
                    "scope": job.scope,
                    "asset": ref.to_wire(),
                    "originalName": ref.name,
                    "kind": "asset/file",
                    "extension": None,
                    "project": job.project,
                    "created": time.time(),
                    "origin": {"kind": "produced", "job": job.run_id, "node": node_id},
                },
            )

        artifacts: list[SavedArtifact] = []
        for artifact in saved:
            journal = self.vault.root / ".upload-observations" / f"{uuid.uuid4().hex}.json"
            ref = AssetRef(
                artifact.digest,
                artifact.name,
                artifact.size,
                artifact.media_type,
                artifact.virtual_path,
            )
            if artifact.virtual_path.startswith("documents/"):
                if (
                    artifact.name != "original.dinkster-image"
                    or artifact.media_type != IMAGE_DOCUMENT_MEDIA_TYPE
                    or artifact.virtual_path
                    != f"documents/{ref.digest[7:]}/original.dinkster-image"
                ):
                    raise AssetError("original document does not name its published vault bytes")
                ref = replace(ref, virtual_path="")
                prepare(ref, artifact.node_id, journal)
            elif artifact.virtual_path.startswith("previews/"):
                self.preserve_asset(ref.digest)
                if artifact.virtual_path != f"previews/{ref.digest[7:]}/{ref.name}":
                    raise AssetError("encoded output does not name its published vault bytes")
                if self.upload_writer is None or self.project_folders_for is None:
                    raise AssetError("retaining encoded output requires a writable output folder")
                folders = self.project_folders_for(job.project)
                if folders.output_mount is None:
                    raise AssetError(
                        "select a writable output folder before keeping encoded output"
                    )
                target = SaveTarget(folders.output_mount, ref.name)

                def before_publish(
                    saved: AssetRef,
                    expected: AssetRef = ref,
                    target: SaveTarget = target,
                    node_id: str = artifact.node_id,
                    journal: Path = journal,
                ) -> None:
                    if saved.digest != expected.digest or saved.size != expected.size:
                        raise AssetError("encoded output changed before retention")
                    assert self.project_folders_for is not None
                    current = self.project_folders_for(job.project)
                    if target.mount not in current.mounts or current.output_mount != target.mount:
                        raise AssetError("output folder changed before retention")
                    prepare(saved, node_id, journal)

                with AssetRef(
                    ref.digest, ref.name, ref.size, ref.media_type, resolver=self.vault
                ).open() as source:
                    retained = self.upload_writer.save_named_stream(
                        target,
                        source,
                        media_type=ref.media_type,
                        limit=ref.size,
                        before_publish=before_publish,
                    )
                artifact = replace(artifact, name=retained.name, virtual_path=retained.virtual_path)
            else:
                prepare(ref, artifact.node_id, journal)
            recover_asset_observations(self, journals=(journal,))
            if journal.exists():
                raise AssetError(
                    "saved output is unavailable or its catalog could not be committed"
                )
            if ref.virtual_path.startswith("previews/"):
                vault_journal = (
                    self.vault.root / ".upload-observations" / f"{uuid.uuid4().hex}.json"
                )
                prepare(replace(ref, virtual_path=""), artifact.node_id, vault_journal)
                recover_asset_observations(self, journals=(vault_journal,))
                if vault_journal.exists():
                    raise AssetError("encoded output vault location could not be cataloged")
            if artifact.preview is not None:
                preview_journal = (
                    self.vault.root / ".upload-observations" / f"{uuid.uuid4().hex}.json"
                )
                preview = artifact.preview
                try:
                    preview_ref = AssetRef(
                        preview.digest,
                        preview.name,
                        preview.size,
                        preview.media_type,
                        resolver=self.stored_assets,
                    )
                    with preview_ref.open() as source:
                        if os.fstat(source.fileno()).st_size != preview.size:
                            raise AssetError("saved-file preview size changed")
                    prepare(preview_ref, artifact.node_id, preview_journal)
                    recover_asset_observations(self, journals=(preview_journal,))
                    if preview_journal.exists():
                        raise AssetError("saved-file preview could not be cataloged")
                except Exception:
                    artifact = replace(artifact, preview=None)
                    with contextlib.suppress(OSError):
                        preview_journal.unlink(missing_ok=True)
            artifacts.append(artifact)
        return tuple(artifacts)


LIBRARY_KEY: web.AppKey[ServerLibrary] = web.AppKey("server_library")
ASSET_GRANTS_KEY: web.AppKey[LibraryStore] = web.AppKey("asset_grants")


def _json_error(status: int, message: str) -> web.Response:
    return web.json_response({"error": message}, status=status)


def _media_error(status: int, code: str, message: str) -> web.Response:
    return web.json_response(
        {"error": {"code": f"asset.media.{code.replace('-', '_')}", "message": message}},
        status=status,
    )


def _import_error(status: int, code: str, message: str) -> web.Response:
    raise EndpointError(status, code, message)


@dataclass(frozen=True)
class UploadDestination:
    project: str | None
    mount: str | None
    folder: str | None


def _safe_asset_name(name: str) -> bool:
    return bool(
        name
        and name == name.strip()
        and len(name) <= _MEDIA_NAME_LIMIT
        and name not in {".", ".."}
        and "/" not in name
        and "\\" not in name
        and not any(ord(character) < 32 or ord(character) == 127 for character in name)
    )


def _base_media_type(value: str) -> str:
    return value.split(";", 1)[0].strip().lower()


def _spool_media_upload_chunk(temporary: Any, hasher: Any, chunk: bytes) -> None:
    temporary.write(chunk)
    hasher.update(chunk)


async def run_owned_thread(function: Callable[[], _T]) -> _T:
    """Return borrowed resources only after an offloaded operation settles."""
    task = asyncio.create_task(asyncio.to_thread(function))
    cancelled = False
    try:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
    finally:
        # A worker failure must not let its caller swallow shutdown cancellation.
        if cancelled:
            if not task.cancelled():
                task.exception()
            raise asyncio.CancelledError
    return task.result()


async def _write_media_upload_chunk(temporary: Any, hasher: Any, chunk: bytes) -> None:
    await run_owned_thread(lambda: _spool_media_upload_chunk(temporary, hasher, chunk))


async def _file_chunks(source: BinaryIO) -> AsyncIterator[bytes]:
    while chunk := await run_owned_thread(lambda: source.read(_MEDIA_UPLOAD_CHUNK_SIZE)):
        yield chunk


def _finish_upload_spool(temporary: BinaryIO) -> None:
    temporary.flush()
    os.fsync(temporary.fileno())
    temporary.close()


def _parse_latent_path(path: Path) -> None:
    with path.open("rb") as source:
        parse_latent_asset(source)


async def json_body(request: web.Request) -> dict[str, Any]:
    # Mirrors app.py's helper (importing it back would be a cycle:
    # app.py imports this module).
    try:
        raw = cast(object, await request.json())
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(
            text=json.dumps({"error": f"invalid JSON: {exc}"}),
            content_type="application/json",
        ) from exc
    if not isinstance(raw, dict):
        raise web.HTTPBadRequest(
            text=json.dumps({"error": "request body must be an object"}),
            content_type="application/json",
        )
    return cast(dict[str, Any], raw)


def _string_labels(value: object) -> list[str] | None:
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in cast(list[Any], value)
    ):
        return None
    return cast(list[str], value)


async def handle_upload_limits(request: web.Request) -> web.Response:
    limits = effective_upload_limits(request)
    return web.json_response(
        dict(limits) if limits is not None else None,
        headers={"Cache-Control": "no-store"},
    )


def effective_upload_limits(
    request: web.Request, *, native: bool = False
) -> Mapping[str, int] | None:
    library = request.app[LIBRARY_KEY]
    proof = request.app.get(LOCAL_UPLOADS_KEY)
    if native or (proof is not None and proof.permits(request)):
        return library.local_upload_limits
    return library.upload_limits


async def handle_upload(request: web.Request) -> web.Response:
    """Named project import or anonymous idempotent digest transfer.

    Both verify declared digests and grant bytes in the authorized scope.
    Anonymous uploads deduplicate in the vault; named imports preserve
    filenames and never overwrite an existing file.
    """
    if set(request.query) - {"scope"}:
        query = _file_upload_query(request, classified=False)
        if isinstance(query, web.Response):
            return query
        scope, _kind, name = query
        return await _ingest_file_upload(
            request,
            scope,
            None,
            name,
            destination=UploadDestination(
                request.query.get("project"),
                request.query.get("mount"),
                request.query.get("folder"),
            ),
        )
    if len(request.query.getall("scope", [])) > 1:
        return _json_error(400, "upload accepts at most one scope")
    scope = resolve_scope(principal_for(request), "assets:write", request.query.get("scope"))
    library = request.app[LIBRARY_KEY]
    limits = effective_upload_limits(request)
    limit = limits.get("generic") if limits is not None else None
    if limit is not None and request.content_length is not None and request.content_length > limit:
        return _json_error(413, f"upload exceeds {limit} bytes")
    temporary = tempfile.NamedTemporaryFile(
        mode="w+b",
        prefix=".media-upload-",
        dir=library.upload_staging_root or library.vault.root,
        delete=False,
    )
    temporary_path = Path(temporary.name)
    hasher = new_hasher()
    received = 0
    publication_handoff = asyncio.Event()
    try:
        try:
            async for chunk in request.content.iter_chunked(_MEDIA_UPLOAD_CHUNK_SIZE):
                received += len(chunk)
                if limit is not None and received > limit:
                    return _json_error(413, f"upload exceeds {limit} bytes")
                await _write_media_upload_chunk(temporary, hasher, chunk)
        except (ConnectionError, OSError, web.RequestPayloadError):
            return _json_error(400, "upload was interrupted")
        finally:
            temporary.close()
        if not received:
            return _json_error(400, "empty upload")
        digest = "blake3:" + hasher.hexdigest()
        declared = request.headers.get(DIGEST_HEADER)
        if declared is not None and declared != digest:
            return _json_error(400, f"declared digest {declared} does not match bytes ({digest})")

        def ingest() -> bool:
            try:
                bytes_created = False
                if not library.vault.has(digest):
                    with (
                        library.vault.writer(digest) as writer,
                        temporary_path.open("rb") as source,
                    ):
                        while chunk := source.read(_MEDIA_UPLOAD_CHUNK_SIZE):
                            writer.write(chunk)
                        _path, bytes_created = writer.commit_with_result()
                grant_created = library.store.grant_asset(scope, digest, temporary_path)
                return bytes_created or grant_created
            finally:
                temporary_path.unlink(missing_ok=True)

        stored = await run_media_publication(
            library, ingest, handoff=publication_handoff, request=request
        )
        return web.json_response({"digest": digest}, status=201 if stored else 200)
    finally:
        temporary.close()
        if not publication_handoff.is_set():
            temporary_path.unlink(missing_ok=True)


def _file_upload_query(
    request: web.Request, *, classified: bool, kinds: frozenset[str] = _MEDIA_KINDS
) -> tuple[str, str | None, str] | web.Response:
    error: Callable[[int, str, str], web.Response] = (
        _media_error if classified else lambda status, _code, message: _json_error(status, message)
    )
    expected = {"scope", "name"}
    if classified:
        expected.add("kind")
    optional = {"project", "mount", "folder"}
    if (
        not expected.issubset(request.query)
        or set(request.query) - expected - optional
        or any(len(request.query.getall(field, [])) != 1 for field in request.query)
    ):
        return error(
            400,
            "invalid_query",
            "exactly one scope, kind, and name query field is required"
            if classified
            else "exactly one scope and name query field is required",
        )
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", request.query.get("project", "default")) is None:
        return error(400, "invalid_project", "project must be a lowercase project id")
    scope = request.query["scope"]
    kind = request.query.get("kind")
    name = request.query["name"]
    if not scope or scope != scope.strip() or any(character.isspace() for character in scope):
        return error(400, "invalid_scope", "scope must be non-empty and whitespace-free")
    if classified and kind not in kinds:
        return error(400, "invalid_kind", "kind is not a supported media kind")
    if not _safe_asset_name(name):
        return error(
            400,
            "invalid_name",
            "name must be a safe display basename of at most 255 characters",
        )
    return scope, kind, name


def _latent_query(request: web.Request) -> tuple[str, str] | web.Response:
    expected = {"scope", "name"}
    if set(request.query) != expected or any(
        len(request.query.getall(field, [])) != 1 for field in expected
    ):
        return _media_error(400, "invalid_query", "exactly one scope and name is required")
    scope, name = request.query["scope"], request.query["name"]
    if not scope or scope != scope.strip() or any(character.isspace() for character in scope):
        return _media_error(400, "invalid_scope", "scope must be non-empty and whitespace-free")
    if not _safe_asset_name(name):
        return _media_error(400, "invalid_name", "name must be a safe display basename")
    return scope, name


async def handle_latent_upload(request: web.Request) -> web.Response:
    """Stream, validate, and publish one classified latent asset."""
    query = _latent_query(request)
    if isinstance(query, web.Response):
        return query
    scope, name = query
    return await _ingest_latent_upload(request, scope, name)


async def _ingest_latent_upload(
    request: web.Request,
    scope: str,
    name: str,
    *,
    source: BinaryIO | None = None,
    source_media_type: str | None = None,
    progress: Callable[[str, int, int | None], Awaitable[None]] | None = None,
    error: Callable[[int, str, str], web.Response] = _media_error,
) -> web.Response:
    principal = principal_for(request)
    if principal is not LOCAL_PRINCIPAL and not principal.allows_in(scope, "assets:write"):
        return error(403, "scope-forbidden", f"scope {scope} does not grant assets:write")
    media_type = (
        (source_media_type or request.headers.get("Content-Type", ""))
        .split(";", 1)[0]
        .strip()
        .lower()
    )
    if media_type not in {LATENT_MEDIA_TYPE, "application/octet-stream"}:
        return error(415, "unsupported-content-type", "unsupported latent Content-Type")
    declared = request.headers.get(DIGEST_HEADER)
    if declared is not None and not is_digest(declared):
        return error(400, "invalid-digest", "X-Dinkster-Digest is not canonical")
    library = request.app[LIBRARY_KEY]
    limits = effective_upload_limits(request, native=source is not None)
    limit = limits.get(LATENT_ASSET_KIND) if limits is not None else None
    content_length = (
        os.fstat(source.fileno()).st_size if source is not None else request.content_length
    )
    if limit is not None and content_length is not None and content_length > limit:
        return error(413, "too-large", f"latent upload exceeds {limit} bytes")
    try:
        await asyncio.wait_for(library.latent_ingest_slots.acquire(), timeout=0.001)
    except TimeoutError:
        return error(429, "busy", "at most two latent uploads may run concurrently")
    handle: BinaryIO | None = None
    temp_name: str | None = None
    reserved = 0
    try:
        handle = cast(
            BinaryIO,
            tempfile.NamedTemporaryFile(
                mode="w+b",
                prefix=".latent-upload-",
                dir=library.upload_staging_root or library.vault.root,
                delete=False,
            ),
        )
        temp_name = handle.name
        assert temp_name is not None
        temporary_path = Path(temp_name)
        hasher = new_hasher()
        size = 0
        chunks = _file_chunks(source) if source is not None else None
        try:
            if progress is not None:
                await progress("copying", 0, content_length)
            while source is not None or not request.content.at_eof():
                chunk = await asyncio.wait_for(
                    anext(chunks, b"")
                    if chunks is not None
                    else request.content.read(_MEDIA_UPLOAD_CHUNK_SIZE),
                    timeout=_LATENT_UPLOAD_IDLE_SECONDS,
                )
                if not chunk:
                    break
                size += len(chunk)
                if limit is not None and size > limit:
                    return error(413, "too-large", f"latent upload exceeds {limit} bytes")
                async with library.latent_reservation_lock:
                    free = await asyncio.to_thread(
                        lambda: min(
                            shutil.disk_usage(library.vault.root).free,
                            shutil.disk_usage(
                                library.upload_staging_root or library.vault.root
                            ).free,
                        )
                    )
                    # Retain room for publication of every spool and this chunk's
                    # staging write, even when the body has no declared length.
                    required = (
                        library.latent_reserved_bytes[0] + 2 * len(chunk) + _LATENT_UPLOAD_HEADROOM
                    )
                    if free < required:
                        return error(
                            507, "disk-reserve", "latent upload would consume disk headroom"
                        )
                    library.latent_reserved_bytes[0] += len(chunk)
                    reserved += len(chunk)
                    await _write_media_upload_chunk(handle, hasher, chunk)
                if progress is not None:
                    await progress("copying", size, content_length)
        except TimeoutError:
            return error(408, "idle-timeout", "latent upload body became idle")
        except (ConnectionError, OSError, web.RequestPayloadError):
            return error(400, "interrupted", "latent upload was interrupted")
        if size == 0:
            return error(400, "empty", "latent upload is empty")
        await run_owned_thread(lambda: _finish_upload_spool(handle))
        try:
            await run_owned_thread(lambda: _parse_latent_path(temporary_path))
        except AssetError:
            return error(415, "invalid-latent", "uploaded bytes are not a supported latent")
        digest = "blake3:" + hasher.hexdigest()
        if declared is not None and declared != digest:
            return error(409, "digest-mismatch", "declared digest does not match bytes")
        grant = MediaGrant(
            scope=scope,
            digest=digest,
            kind=LATENT_ASSET_KIND,
            media_type=LATENT_MEDIA_TYPE,
            extension="latent",
            byte_size=size,
        )

        def publish() -> tuple[bool, bool]:
            bytes_created = False
            try:
                with library.vault.writer(digest) as writer, temporary_path.open("rb") as source:
                    while chunk := source.read(_MEDIA_UPLOAD_CHUNK_SIZE):
                        writer.write(chunk)
                    _path, bytes_created = writer.commit_with_result()
                _stored, grant_created = library.store.grant_latent_result(grant)
                return bytes_created, grant_created
            except Exception:
                if bytes_created:
                    library.vault.delete(digest)
                raise

        # Starting this worker is the commit point. Cancellation waits for the
        # publication result so bytes and scoped authority cannot be abandoned
        # mid-mutation. Serialization makes rollback of newly created bytes safe.
        await library.media_ingest_lock.acquire()
        try:
            if request.transport is None or request.transport.is_closing():
                raise ConnectionResetError("file upload consumer disconnected")
            if progress is not None:
                await progress("publishing", size, content_length)
            bytes_created, grant_created = await run_owned_thread(publish)
        finally:
            library.media_ingest_lock.release()
        body = {
            "asset": {
                "digest": digest,
                "name": name,
                "size": size,
                "mediaType": LATENT_MEDIA_TYPE,
                "virtualPath": "",
            },
            "kind": LATENT_ASSET_KIND,
        }
        return web.json_response(body, status=201 if bytes_created or grant_created else 200)
    except (AssetError, OSError, sqlite3.Error):
        return error(503, "storage-unavailable", "latent storage is unavailable")
    finally:
        if handle is not None:
            handle.close()
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        library.latent_reserved_bytes[0] -= reserved
        library.latent_ingest_slots.release()


async def handle_media_upload(request: web.Request) -> web.Response:
    """Bounded byte-derived media ingest with exact scoped authority."""
    query = _file_upload_query(request, classified=True)
    if isinstance(query, web.Response):
        return query
    scope, claimed_kind, name = query
    assert claimed_kind is not None
    return await _ingest_file_upload(
        request,
        scope,
        claimed_kind,
        name,
        destination=UploadDestination(
            request.query.get("project"), request.query.get("mount"), request.query.get("folder")
        ),
    )


async def handle_transfer_upload(request: web.Request) -> web.Response:
    query = _file_upload_query(request, classified=False)
    if isinstance(query, web.Response):
        return query
    if {"mount", "folder"}.intersection(request.query):
        return _json_error(400, "digest transfers do not accept a folder destination")
    machine = request.headers.get("X-Dinkster-Source-Machine", "")
    if (
        not machine
        or machine != machine.strip()
        or len(machine) > 255
        or any(ord(character) < 32 for character in machine)
    ):
        return _json_error(400, "X-Dinkster-Source-Machine must be a nonempty machine label")
    if not is_digest(request.headers.get(DIGEST_HEADER, "")):
        return _json_error(400, "digest transfers require a canonical X-Dinkster-Digest")
    scope, _kind, name = query
    return await _ingest_file_upload(
        request,
        scope,
        None,
        name,
        transfer_from=machine,
        destination=UploadDestination(request.query.get("project"), None, None),
    )


async def import_file(
    request: web.Request, source: BinaryIO, media_type: str, query: ImportFileQuery
) -> web.StreamResponse:
    """Ingest a host-authorized open file using the upload publication contract."""
    if request.headers.get("Accept") != "application/x-ndjson":
        return await _import_file(request, source, media_type, query)
    response = web.StreamResponse(
        headers={"Content-Type": "application/x-ndjson", "Cache-Control": "no-store"}
    )
    await response.prepare(request)

    async def progress(phase: str, received: int, total: int | None) -> None:
        if request.transport is None or request.transport.is_closing():
            raise ConnectionResetError("file import consumer disconnected")
        await response.write(
            (
                json.dumps(
                    {"type": "progress", "phase": phase, "received": received, "total": total}
                )
                + "\n"
            ).encode()
        )

    try:
        try:
            result = await _import_file(request, source, media_type, query, progress=progress)
        except EndpointError as exc:
            result = exc.response()
        except web.HTTPException as exc:
            result = EndpointError(exc.status, "file-import-failed", exc.reason).response()
        assert result.text is not None
        await response.write(
            (
                json.dumps(
                    {"type": "result", "status": result.status, "body": json.loads(result.text)}
                )
                + "\n"
            ).encode()
        )
        await response.write_eof()
    except ConnectionError:
        # Disconnects stop staging. Publication, once announced, remains atomic.
        pass
    return response


async def _import_file(
    request: web.Request,
    source: BinaryIO,
    media_type: str,
    query: ImportFileQuery,
    *,
    progress: Callable[[str, int, int | None], Awaitable[None]] | None = None,
) -> web.Response:
    scope, claimed_kind, name = query.scope, query.kind, query.name
    project = query.project if query.project is not None else "default"
    if (
        not scope
        or any(character.isspace() for character in scope)
        or not _safe_asset_name(name)
        or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", project) is None
        or claimed_kind is not None
        and claimed_kind not in _MEDIA_KINDS | {LATENT_ASSET_KIND}
    ):
        raise EndpointError(
            400, "invalid-request", "Invalid file import scope, name, project or kind."
        )
    if claimed_kind == LATENT_ASSET_KIND:
        if query.mount is not None or query.folder is not None:
            raise EndpointError(
                400, "invalid-destination", "latent imports do not accept a folder destination"
            )
        from .projects import validate_project

        await validate_project(request, project)
        return await _ingest_latent_upload(
            request,
            scope,
            name,
            source=source,
            source_media_type=media_type,
            progress=progress,
            error=_import_error,
        )
    return await _ingest_file_upload(
        request,
        scope,
        claimed_kind,
        name,
        source=source,
        source_media_type=media_type,
        progress=progress,
        destination=UploadDestination(query.project, query.mount, query.folder),
        error=_import_error,
    )


async def _ingest_file_upload(
    request: web.Request,
    scope: str,
    claimed_kind: str | None,
    name: str,
    *,
    destination: UploadDestination,
    transfer_from: str | None = None,
    source: BinaryIO | None = None,
    source_media_type: str | None = None,
    progress: Callable[[str, int, int | None], Awaitable[None]] | None = None,
    error: Callable[[int, str, str], web.Response] | None = None,
) -> web.Response:
    if error is None:
        error = (
            _media_error
            if claimed_kind is not None
            else lambda status, _code, message: _json_error(status, message)
        )
    upload_label = "media upload" if claimed_kind is not None else "upload"
    principal = principal_for(request)
    if principal is not LOCAL_PRINCIPAL and not principal.allows_in(scope, "assets:write"):
        return error(
            403,
            "scope-forbidden",
            f"scope {scope} does not grant assets:write",
        )

    raw_media_type = (
        source_media_type if source is not None else request.headers.get("Content-Type", "")
    )
    assert raw_media_type is not None
    media_type = raw_media_type.split(";", 1)[0].strip().lower() or "application/octet-stream"
    if media_type == "video/matroska":
        media_type = "video/x-matroska"
    if claimed_kind is not None and media_type not in _MEDIA_TYPES:
        return error(
            415,
            "unsupported-content-type",
            "Content-Type is not a supported media type",
        )

    declared = request.headers.get(DIGEST_HEADER)
    if declared is not None and not is_digest(declared):
        return error(400, "invalid-digest", "X-Dinkster-Digest must be a canonical asset digest")

    library = request.app[LIBRARY_KEY]
    project = destination.project if destination.project is not None else "default"
    from .projects import validate_project

    await validate_project(request, project)
    target: SaveTarget | None = None
    if transfer_from is None and (
        claimed_kind is None
        or library.upload_writer is not None
        or destination.mount is not None
        or destination.folder is not None
        or destination.project is not None
    ):
        if library.upload_writer is None or library.project_folders_for is None:
            return error(503, "destination-unavailable", "upload folders are not configured")
        folder = destination.folder or ""
        try:
            mount = destination.mount
            target = SaveTarget(
                mount if mount is not None else library.import_mount_for(project),
                f"{folder}/{name}" if folder else name,
            )
            context = library.project_folders_for(project)
        except (AssetError, ValueError):
            return error(400, "invalid-destination", "invalid project or upload folder")
        if target.mount not in context.mounts:
            return error(403, "destination-forbidden", "upload folder is not in this project")
    # The claimed kind is binding: classification later rejects any body
    # whose actual kind differs (kind_mismatch), so an oversized image
    # cannot ride in under a roomier video claim.
    limits = effective_upload_limits(request, native=source is not None)
    limit = limits.get(claimed_kind or "generic") if limits is not None else None
    content_length = (
        os.fstat(source.fileno()).st_size if source is not None else request.content_length
    )
    if limit is not None and content_length is not None and content_length > limit:
        return error(413, "too-large", f"{upload_label} exceeds {limit} bytes")
    temporary = tempfile.NamedTemporaryFile(
        mode="w+b",
        prefix=".media-upload-",
        dir=library.upload_staging_root or library.vault.root,
        delete=False,
    )
    temporary_path = Path(temporary.name)
    hasher = new_hasher()
    received = 0
    publication_handoff = asyncio.Event()
    try:
        try:
            chunks = (
                _file_chunks(source)
                if source is not None
                else request.content.iter_chunked(_MEDIA_UPLOAD_CHUNK_SIZE)
            )
            if progress is not None:
                await progress("copying", 0, content_length)
            async for chunk in chunks:
                received += len(chunk)
                if limit is not None and received > limit:
                    return error(
                        413,
                        "too-large",
                        f"{upload_label} exceeds {limit} bytes",
                    )
                await _write_media_upload_chunk(temporary, hasher, chunk)
                if progress is not None:
                    await progress("copying", received, content_length)
        except (ConnectionError, OSError, web.RequestPayloadError):
            return error(400, "interrupted", f"{upload_label} was interrupted")
        finally:
            temporary.close()
        if not received:
            return error(400, "empty", f"{upload_label} is empty")

        digest = "blake3:" + hasher.hexdigest()
        if declared is not None and declared != digest:
            return error(
                409, "digest-mismatch", "X-Dinkster-Digest does not match the uploaded bytes"
            )
        grant: MediaGrant | None = None
        if claimed_kind is not None:
            try:
                classification = await asyncio.to_thread(classify_media_file, temporary_path)
            except AssetError:
                return error(
                    415, "unsupported-media", "uploaded bytes are malformed or unsupported"
                )
            if claimed_kind != classification.kind:
                return error(409, "kind-mismatch", "kind does not match the uploaded bytes")
            if media_type != classification.media_type:
                return error(
                    409,
                    "content-type-mismatch",
                    "Content-Type does not match the uploaded bytes",
                )

            grant = MediaGrant(
                scope=scope,
                digest=digest,
                kind=classification.kind,
                media_type=classification.media_type,
                extension=classification.extension,
                byte_size=received,
            )

        observation_id = uuid.uuid4().hex
        created_at = time.time()
        journal = library.vault.root / ".upload-observations" / f"{observation_id}.json"
        origin = (
            {"kind": "transfer", "machine": transfer_from}
            if transfer_from is not None
            else {"kind": "upload"}
        )

        def prepare(ref: AssetRef) -> None:
            payload = {
                "scope": scope,
                "asset": ref.to_wire(),
                "originalName": name,
                "kind": grant.kind if grant is not None else "asset/file",
                "extension": grant.extension if grant is not None else None,
                "project": project,
                "created": created_at,
                "origin": origin,
            }
            _write_asset_observation_journal(journal, payload)
            if target is not None:
                assert library.project_folders_for is not None
                if target.mount not in library.project_folders_for(project).mounts:
                    raise AssetError("upload folder was removed from this project")

        def publish() -> tuple[AssetRef, bool]:
            try:
                if target is not None:
                    assert (
                        library.upload_writer is not None
                        and library.project_folders_for is not None
                    )
                    if target.mount not in library.project_folders_for(project).mounts:
                        raise AssetError("upload folder was removed from this project")
                    # Adding the same bytes to a folder again uses the copy
                    # already there and records no second observation of it.
                    stored = library.upload_writer.find_identical(
                        target, digest, size=received, media_type=media_type
                    )
                    if stored is not None:
                        if grant is not None:
                            library.store.grant_media_result(grant, temporary_path)
                        else:
                            library.store.grant_asset(scope, digest, temporary_path)
                        return stored, False
                    with temporary_path.open("rb") as source:
                        ref = library.upload_writer.save_named_stream(
                            target,
                            source,
                            media_type=media_type,
                            limit=received,
                            before_publish=prepare,
                        )
                    if grant is not None:
                        library.store.grant_media_result(grant, temporary_path)
                    else:
                        library.store.grant_asset(scope, ref.digest, temporary_path)
                    library.store.record_asset(
                        scope,
                        ref,
                        original_name=name,
                        kind=grant.kind if grant is not None else "asset/file",
                        origin=origin,
                        project=project,
                        observation_id=observation_id,
                        created=created_at,
                    )
                    journal.unlink()
                    return ref, True
                ref = AssetRef(digest, name, received, media_type, "")
                prepare(ref)
                with library.vault.writer(digest) as writer, temporary_path.open("rb") as source:
                    while chunk := source.read(64 * 1024):
                        writer.write(chunk)
                    _path, bytes_created = writer.commit_with_result()
                grant_created = False
                if grant is not None:
                    _stored, grant_created = library.store.grant_media_result(grant, temporary_path)
                else:
                    grant_created = library.store.grant_asset(scope, digest, temporary_path)
                library.store.record_asset(
                    scope,
                    ref,
                    original_name=name,
                    kind=grant.kind if grant is not None else "asset/file",
                    origin=origin,
                    project=project,
                    observation_id=observation_id,
                    created=created_at,
                )
                journal.unlink()
                return ref, bytes_created or grant_created
            finally:
                temporary_path.unlink(missing_ok=True)

        try:
            ref, created = await run_media_publication(
                library,
                publish,
                handoff=publication_handoff,
                request=request,
                before_publish=(lambda: progress("publishing", received, content_length))
                if progress is not None
                else None,
            )
        except (AssetError, OSError, sqlite3.Error):
            logging.getLogger(__name__).exception("Media upload storage publication failed")
            return error(
                503,
                "storage-unavailable",
                "media storage is unavailable"
                if claimed_kind is not None
                else "upload storage is unavailable",
            )
        announce_asset_kinds(
            request.app,
            recorded_asset_kinds(grant.kind if grant is not None else "asset/file", ref.media_type),
        )

        body = (
            {"asset": ref.to_wire(), "kind": grant.kind}
            if grant is not None
            else {"asset": ref.to_wire(), "digest": ref.digest}
        )
        return web.json_response(body, status=201 if created else 200)
    finally:
        temporary.close()
        if not publication_handoff.is_set():
            temporary_path.unlink(missing_ok=True)


async def run_media_publication(
    library: ServerLibrary,
    publish: Callable[[], _T],
    *,
    handoff: asyncio.Event | None = None,
    request: web.Request | None = None,
    before_publish: Callable[[], Awaitable[None]] | None = None,
) -> _T:
    """Keep serialization owned until an uncancellable worker actually settles."""
    from dinkster_assets.scratch import hold_produced_vault

    def owned_publish() -> _T:
        with closing(hold_produced_vault(library.vault.root)):
            return publish()

    await library.media_ingest_lock.acquire()
    try:
        # Waiting for another publication can outlast the upload connection.
        if request is not None and (request.transport is None or request.transport.is_closing()):
            raise ConnectionResetError("file upload consumer disconnected")
        if before_publish is not None:
            await before_publish()
    except BaseException:
        library.media_ingest_lock.release()
        raise
    task = asyncio.ensure_future(asyncio.to_thread(owned_publish))
    if handoff is not None:
        handoff.set()
    handed_off = False
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        handed_off = True

        def release_lock(settled: asyncio.Task[_T]) -> None:
            library.media_ingest_lock.release()
            if not settled.cancelled():
                settled.exception()

        task.add_done_callback(release_lock)
        raise
    finally:
        if not handed_off:
            library.media_ingest_lock.release()


def _write_asset_observation_journal(journal: Path, payload: Mapping[str, object]) -> None:
    journal.parent.mkdir(exist_ok=True)
    if journal.parent.is_symlink():
        raise AssetError("asset recovery directory must not be a symlink")
    temporary = journal.with_suffix(".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(temporary, journal, durable=False)
    finally:
        temporary.unlink(missing_ok=True)


def acquire_library_asset(
    library: ServerLibrary, need: AssetNeed, *, scope: str, project: str
) -> AcquisitionResult:
    """Journal the verified winning source before acquisition publishes bytes."""
    observation_id = uuid.uuid4().hex
    journal = library.vault.root / ".upload-observations" / f"{observation_id}.json"

    def prepare(source: AssetSource, size: int, ref: AssetRef | None = None) -> None:
        origin = {"kind": "unknown"}
        if isinstance(source, RemoteSource):
            url = urlsplit(source.url)
            origin = {
                "kind": "download",
                "url": urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", "")),
            }
        name = need.name.replace("\\", "/").rsplit("/", 1)[-1]
        if not name or name in {".", ".."}:
            name = need.digest.split(":", 1)[1]
        ref = ref or AssetRef(need.digest, name, size, need.media_type, "")
        _write_asset_observation_journal(
            journal,
            {
                "scope": scope,
                "asset": ref.to_wire(),
                "originalName": name,
                "kind": need.kind or "asset/file",
                "extension": None,
                "project": project,
                "created": time.time(),
                "origin": origin,
            },
        )

    reuse_existing = library.store.has_asset_grant(scope, need.digest)
    result = acquire_need(
        need,
        library.vault,
        resolver=library.local_resolver,
        pack_roots=library.pack_assets.pack_roots() if library.pack_assets is not None else {},
        provenance=library.provenance,
        public_sources=(
            library.public_sources_for(need.digest)
            if library.public_sources_for is not None
            else ()
        ),
        receipts=library.receipts,
        before_publish=prepare,
        reuse_existing=reuse_existing,
    )
    if result.ok and journal.exists():
        recover_asset_observations(library, journals=(journal,))
        if journal.exists():
            raise OSError("acquired asset catalog is unavailable")
    return result


def recover_asset_observations(
    library: ServerLibrary, *, journals: Sequence[Path] | None = None
) -> None:
    """Replay completed publications without creating bytes or restoring revoked grants."""
    folder = library.vault.root / ".upload-observations"
    if folder.is_symlink():
        return
    for journal in journals if journals is not None else folder.glob("*.json"):
        if journal.is_symlink():
            continue
        try:
            loaded: object = json.loads(journal.read_text("utf-8"))
            if not isinstance(loaded, dict):
                continue
            payload = cast("dict[str, Any]", loaded)
            if not isinstance(payload.get("asset"), dict):
                continue
            ref = AssetRef.from_wire(payload["asset"])
            project = payload["project"]
            if not isinstance(project, str) or not isinstance(payload["scope"], str):
                continue
            if ref.virtual_path:
                if library.upload_writer is None or library.project_folders_for is None:
                    continue
                mount = ref.virtual_path.split("/", 2)[1]
                if mount not in library.project_folders_for(project).mounts:
                    continue
                path = library.upload_writer.recover_named_asset(ref)
            else:
                path = library.stored_assets.resolve(ref.digest)
                if path is not None:
                    with open_verified(path, ref.digest) as handle:
                        if os.fstat(handle.fileno()).st_size != ref.size:
                            continue
            if path is None:
                continue
            origin = payload.get("origin")
            if (
                isinstance(origin, dict)
                and cast("dict[str, object]", origin).get("kind") == "produced"
            ):
                if _base_media_type(ref.media_type) == IMAGE_DOCUMENT_MEDIA_TYPE:
                    from dinkster_image_document.format import MAX_DOCUMENT_BYTES

                    with open_verified(path, ref.digest) as handle:
                        data = handle.read(MAX_DOCUMENT_BYTES + 1)
                        if len(data) != ref.size:
                            raise AssetError("saved document byte size changed")
                    dependencies = list(decode_document(data).dependencies)
                    for dependency in dependencies:
                        digest = cast(str, dependency["digest"])
                        resource = library.vault.resolve(digest)
                        if resource is None and library.local_resolver is not None:
                            resource = library.local_resolver.resolve(digest)
                        if resource is None:
                            raise AssetError("saved document resource is unavailable")
                        with open_verified(resource, digest) as source:
                            if os.fstat(source.fileno()).st_size != dependency["byteSize"]:
                                raise AssetError("saved document resource byte size changed")
                        classification = classify_media_file(resource)
                        if classification.kind != "media/image":
                            raise AssetError("saved document resource is not a raster image")
                        library.store.grant_media_result(
                            MediaGrant(
                                payload["scope"],
                                digest,
                                classification.kind,
                                classification.media_type,
                                classification.extension,
                                cast(int, dependency["byteSize"]),
                            ),
                            resource,
                        )
                    library.store.put_dependencies(ref.digest, dependencies)
                try:
                    classification = classify_media_file(path)
                except AssetError:
                    classification = None
                if classification is not None:
                    ref = replace(ref, media_type=classification.media_type)
                    payload["kind"] = classification.kind
                    payload["extension"] = classification.extension
            if payload["extension"] is not None:
                library.store.grant_media_result(
                    MediaGrant(
                        payload["scope"],
                        ref.digest,
                        payload["kind"],
                        ref.media_type,
                        payload["extension"],
                        ref.size,
                    ),
                    path,
                )
            else:
                library.store.grant_asset(payload["scope"], ref.digest, path)
            library.store.record_asset(
                payload["scope"],
                ref,
                original_name=payload["originalName"],
                kind=payload["kind"],
                origin=payload.get("origin", {"kind": "upload"}),
                project=project,
                observation_id=journal.stem,
                created=payload["created"],
            )
            journal.unlink(missing_ok=True)
        except (AssetError, OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError):
            # Unavailable/revoked bytes keep their recovery record, not a grant.
            continue
    if journals is None:
        library.store.backfill_asset_observations(library.vault)


async def handle_asset_availability(request: web.Request) -> web.Response:
    scope = resolve_scope(principal_for(request), "assets:read", request.query.get("scope"))
    if (
        set(request.query) - {"scope", "digest"}
        or len(request.query.getall("scope", [])) > 1
        or not request.query.getall("digest", [])
    ):
        return _json_error(400, "availability requires digest query fields and optional scope")
    digests = list(dict.fromkeys(request.query.getall("digest")))
    if any(not is_digest(digest) for digest in digests):
        return _json_error(400, "availability requires canonical asset digests")
    library = request.app[LIBRARY_KEY]

    def check() -> list[dict[str, str]]:
        return [
            {
                "digest": digest,
                "status": "available"
                if library.store.has_asset_grant(scope, digest) and library.asset_available(digest)
                else "missing",
            }
            for digest in digests
        ]

    return web.json_response(
        {"assets": await asyncio.to_thread(check)}, headers={"Cache-Control": "no-store"}
    )


async def handle_asset_catalog(request: web.Request) -> web.Response:
    principal = principal_for(request)
    scope = resolve_scope(principal, "assets:read", request.query.get("scope"))
    source = request.query.get("source", "scoped")
    if source not in {"scoped", "unrecorded"}:
        return _json_error(400, "unknown catalog source")
    if source == "unrecorded" and not principal.is_operator:
        return _json_error(403, "operator-required")
    allowed = {
        "scope",
        "project",
        "q",
        "kind",
        "origin",
        "since",
        "until",
        "limit",
        "cursor",
        "source",
    }
    if set(request.query) - allowed or any(
        len(request.query.getall(field, [])) != 1 for field in request.query
    ):
        return _json_error(400, "unknown or repeated catalog query field")
    project = request.query.get("project", "default")
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", project) is None:
        return _json_error(400, "project must be a lowercase project id")
    from .projects import validate_project

    await validate_project(request, project)
    if source == "unrecorded" and scope != "local":
        return _json_error(400, "unrecorded bytes belong only in the local operator inventory")
    if source == "unrecorded" and (
        project != "default" or set(request.query) & {"kind", "origin", "since", "until"}
    ):
        return _json_error(400, "unrecorded bytes have no project, kind, origin or date")
    try:
        limit = min(200, max(1, int(request.query.get("limit", "50"))))
        since = float(request.query["since"]) if "since" in request.query else None
        until = float(request.query["until"]) if "until" in request.query else None
        if any(value is not None and not math.isfinite(value) for value in (since, until)):
            raise ValueError
        if since is not None and until is not None and since > until:
            raise ValueError
    except ValueError:
        return _json_error(400, "invalid catalog limit or date range")
    bound = {
        field: request.query.get(field, "") for field in ("q", "kind", "origin", "since", "until")
    }
    bound.update(scope=scope, project=project, source=source)
    cursor = request.query.get("cursor")
    after = decode_cursor(cursor, bound) if cursor else None
    library = request.app[LIBRARY_KEY]
    if source == "unrecorded":
        refs = await asyncio.to_thread(
            library.store.unrecorded_vault_assets,
            library.vault,
            text=bound["q"],
            limit=limit + 1,
            after=after[1] if after else None,
        )
        body: dict[str, object] = {
            "source": source,
            "assets": [
                {"asset": ref.to_wire(), "aliases": [ref.name], "observations": []}
                for ref in refs[:limit]
            ],
        }
        if len(refs) > limit:
            body["cursor"] = encode_cursor(bound, (0, refs[limit - 1].digest))
        return web.json_response(body, headers={"Cache-Control": "no-store"})
    try:
        groups = await asyncio.to_thread(
            request.app[LIBRARY_KEY].store.query_assets,
            scope,
            project=project,
            text=bound["q"],
            kind=bound["kind"],
            origin=bound["origin"],
            since=since,
            until=until,
            limit=limit + 1,
            after=after,
        )
    except AssetError as exc:
        from dinkster_library import LibraryError
        from dinkster_library.http_routes import ERROR_STATUS, library_error_body

        if isinstance(exc.__cause__, LibraryError):
            return web.json_response(
                library_error_body(exc.__cause__),
                status=ERROR_STATUS.get(exc.__cause__.code, 503),
            )
        return _json_error(400, "invalid asset kind")
    assets: list[dict[str, object]] = []
    for observations in groups[:limit]:
        assets.append(
            {
                "asset": observations[-1].asset.to_wire(),
                "aliases": list(
                    dict.fromkeys(
                        name
                        for item in observations
                        for name in (item.original_name, item.asset.name)
                    )
                ),
                "observations": [item.to_wire() for item in observations],
            }
        )
    body = {"assets": assets}
    if len(groups) > limit:
        last = groups[limit - 1][-1]
        body["cursor"] = encode_cursor(bound, (last.created, last.asset.digest))
    return web.json_response(body, headers={"Cache-Control": "no-store"})


async def handle_local_asset_get(request: web.Request) -> web.StreamResponse:
    """Read an existing host binding without promoting it to content identity."""
    resolve_scope(principal_for(request), "assets:read", "local")
    if set(request.query) - {"scope"} or len(request.query.getall("scope", [])) > 1:
        return _json_error(400, "local asset reads accept only one optional scope")
    if request.query.get("scope", "local") != "local":
        return _json_error(403, "local asset bindings require local scope")
    resolver = request.app[LIBRARY_KEY].local_resolver
    binding = request.match_info["binding"]

    def open_bound() -> BinaryIO:
        if not isinstance(resolver, LocalAssetResolver):
            raise AssetError("local asset binding is unavailable")
        location = resolver.resolve_local(binding)
        if location is None:
            raise AssetError("local asset binding is unavailable")
        return LocalAssetRef(binding, "", location[1][0], "", resolver=resolver).open()

    try:
        handle, size = await open_sized(open_bound)
    except (AssetError, OSError):
        return web.json_response(
            {"error": "local asset binding is unavailable, revoked or changed"},
            status=404,
            headers={"Cache-Control": "no-store"},
        )
    return await stream_verified(request, handle, size, headers={"Cache-Control": "no-store"})


async def require_asset_read(request: web.Request, digest: str, *, scope: str | None = None) -> str:
    """Require byte authority in a selected resource scope, or the read query's scope.

    A caller passing its resolved resource scope ignores query scope selection,
    but still requires assets:read and a byte grant in that same resource scope.
    """
    if scope is None:
        if len(request.query.getall("scope", [])) > 1:
            raise web.HTTPBadRequest(
                text='{"error": "at most one scope is allowed"}', content_type="application/json"
            )
        scope = request.query.get("scope")
    scope = resolve_scope(principal_for(request), "assets:read", scope)
    store = request.app.get(ASSET_GRANTS_KEY)
    if store is None or not await asyncio.to_thread(store.has_asset_grant, scope, digest):
        raise web.HTTPNotFound(
            text='{"error": "asset not held here"}',
            content_type="application/json",
            headers={"Cache-Control": "no-store"},
        )
    return scope


async def handle_asset_get(request: web.Request) -> web.StreamResponse:
    """Bytes for a digest, with the immutable-cache contract every other
    digest-addressed endpoint honors. Vault or mount, the body streams
    from the SAME descriptor the digest was verified on (asset_stream.py):
    an immutable ETag stamped on unverified bytes would let one stale file
    poison a browser cache forever."""
    digest = request.match_info["digest"]
    if not is_digest(digest):
        return _json_error(400, "malformed digest (expected 'blake3:<64 hex>')")
    await require_asset_read(request, digest)
    library = request.app[LIBRARY_KEY]
    etag = f'"{digest}"'
    resolution = await asyncio.to_thread(library.locate_resolution, digest)
    if resolution is None:
        return _json_error(404, "asset not held here")
    if any(tag.value in (digest, "*") for tag in (request.if_none_match or ())):
        return web.Response(status=304, headers={"ETag": etag, "Vary": "Authorization"})
    try:
        handle, size = await open_verified_sized(
            resolution.path, digest, record=resolution.verification
        )
    except AssetIntegrityError:
        # Deliberately no filesystem path in the public body.
        return web.json_response(
            {"error": f"asset content on disk no longer matches {digest}"},
            status=409,
            headers={"Cache-Control": "no-store"},
        )
    except AssetError as error:
        return _json_error(500, str(error))
    except OSError:
        return _json_error(404, "asset not held here")  # moved since resolve
    return await stream_verified(
        request,
        handle,
        size,
        headers={
            "ETag": etag,
            "Cache-Control": "private, max-age=31536000, immutable",
            "Vary": "Authorization",
        },
    )


async def handle_asset_thumbnail(request: web.Request) -> web.Response:
    """The shared digest thumbnail, or its fixed-size Projects page image."""
    from dinkster_library.previews import (
        PREVIEW_EDGE,
        PREVIEW_MEDIA_TYPE,
        THUMBNAIL_SIZES,
        ContentMismatch,
        ThumbnailUnavailable,
        file_thumbnail,
        thumbnail_etag,
    )

    digest = request.match_info["digest"]
    if not is_digest(digest):
        return _json_error(400, "malformed digest (expected 'blake3:<64 hex>')")
    await require_asset_read(request, digest)
    preview = request.path.endswith("/preview")
    if set(request.query) - {"size", "scope"} or len(request.query.getall("size", [])) > 1:
        return _json_error(400, "thumbnail accepts only one optional size")
    try:
        size = PREVIEW_EDGE if preview else int(request.query.get("size", "256"))
        if size not in THUMBNAIL_SIZES:
            raise ValueError
    except ValueError:
        return _json_error(400, "thumbnail size must be 128, 256 or 512")
    path = await asyncio.to_thread(request.app[LIBRARY_KEY].locate, digest)
    if path is None:
        return _json_error(404, "asset not held here")
    try:
        result = await asyncio.to_thread(file_thumbnail, path, digest, size)
    except OSError:
        return _json_error(404, "asset not held here")
    except ThumbnailUnavailable as error:
        return _json_error(404, str(error))
    except ContentMismatch:
        return web.json_response(
            {"error": f"asset content on disk no longer matches {digest}"},
            status=409,
            headers={"Cache-Control": "no-store"},
        )
    etag = thumbnail_etag(digest, size, preview=preview)
    headers = {
        "ETag": etag,
        "Cache-Control": "private, max-age=31536000, immutable",
        "Vary": "Authorization",
    }
    if result.duration is not None:
        headers["Duration"] = str(result.duration)
    if result.source_size is not None:
        headers["X-Dinkster-Source-Size"] = "{}x{}".format(*result.source_size)
    if any(tag.value in (etag.strip('"'), "*") for tag in (request.if_none_match or ())):
        return web.Response(status=304, headers=headers)
    return web.Response(
        body=result.image if preview else result.body,
        content_type=PREVIEW_MEDIA_TYPE if preview else result.media_type,
        headers=headers,
    )


async def handle_asset_metadata(request: web.Request) -> web.Response:
    """Read authorized, verified source facts retained across engine restarts."""
    digest = request.match_info["digest"]
    if not is_digest(digest):
        return _json_error(400, "malformed digest (expected 'blake3:<64 hex>')")
    await require_asset_read(request, digest)
    library = request.app[LIBRARY_KEY]
    try:
        metadata = await asyncio.to_thread(library.metadata, digest)
    except AssetIntegrityError:
        return web.json_response(
            {"error": f"asset content on disk no longer matches {digest}"},
            status=409,
            headers={"Cache-Control": "no-store"},
        )
    except AssetError as error:
        return _json_error(500, str(error))
    except OSError:
        return _json_error(404, "asset not held here")
    if metadata is None:
        return _json_error(404, "asset not held here")
    etag = f'"{digest}"'
    if any(tag.value in (digest, "*") for tag in (request.if_none_match or ())):
        return web.Response(status=304, headers={"ETag": etag, "Vary": "Authorization"})
    return web.json_response(
        {"digest": digest, "metadata": metadata},
        headers={
            "ETag": etag,
            "Cache-Control": "private, max-age=31536000, immutable",
            "Vary": "Authorization",
        },
    )


async def handle_asset_video(request: web.Request) -> web.Response:
    """Browser playback and indexed pictures of a chosen video, without a run."""
    from dinkster_library.previews import ContentMismatch, file_video_rendition
    from dinkster_values.registry import InvalidRenditionRequest, RenditionUnavailable
    from dinkster_video_runtime.renditions import normalize_frame

    digest = request.match_info["digest"]
    if not is_digest(digest):
        return _json_error(400, "malformed digest (expected 'blake3:<64 hex>')")
    await require_asset_read(request, digest)
    if set(request.query) - {"frame", "edits", "scope"} or any(
        len(request.query.getall(key, [])) > 1 for key in ("frame", "edits")
    ):
        return _json_error(400, "video accepts one frame selector and one edit list")
    selector = request.query.get("frame")
    try:
        frame = None if selector is None else normalize_frame({"frame": selector}, {})["frame"]
    except InvalidRenditionRequest as error:
        return _json_error(400, str(error))
    edits: list[dict[str, object]] = []
    edit_query = request.query.get("edits")
    if edit_query is not None:
        try:
            if len(edit_query) > 4096:
                raise ValueError
            parsed: object = json.loads(edit_query)
            if not isinstance(parsed, list) or len(cast(list[object], parsed)) > 32:
                raise ValueError
            for edit in cast(list[object], parsed):
                if not isinstance(edit, dict):
                    raise ValueError
                item = cast(dict[str, object], edit)
                if len(item) != 1 or next(iter(item)) not in {"trim", "crop", "frames", "scale"}:
                    raise ValueError
                edits.append(item)
        except (ValueError, TypeError):
            return _json_error(400, "edits must be a bounded list of trim, crop, frames or scale")
    library = request.app[LIBRARY_KEY]
    path = await asyncio.to_thread(library.locate, digest)
    if path is None:
        return _json_error(404, "asset not held here")
    try:
        metadata = await asyncio.to_thread(library.metadata, digest)
        facts = metadata.get("facts") if metadata is not None else None
        count = cast(dict[str, object], facts).get("frames") if isinstance(facts, dict) else None
        if (
            frame is not None
            and not frame.endswith("s")
            and not edits
            and (not isinstance(count, int) or int(frame) >= count)
        ):
            return _json_error(400, "frame is outside the video's source frames")
        rendition = await asyncio.to_thread(
            file_video_rendition,
            path,
            digest,
            library.vault.root / "video-renditions",
            frame,
            edits,
        )
    except (AssetIntegrityError, ContentMismatch):
        return _json_error(409, "asset content no longer matches its digest")
    except (ImportError, OSError, ValueError, RenditionUnavailable):
        return _json_error(422, "video picture could not be decoded")
    etag = f'"{digest}-video-v2-{frame or "preview"}"'
    if edits:
        hasher = new_hasher()
        hasher.update(json.dumps(edits, sort_keys=True, allow_nan=False).encode())
        etag = f'"{digest}-video-v2-{frame or "preview"}-edited-{hasher.hexdigest()}"'
    headers = {
        "ETag": etag,
        "Cache-Control": "private, max-age=31536000, immutable",
        "Vary": "Authorization",
    }
    if rendition.frame_index is not None:
        headers["X-Dinkster-Frame-Index"] = str(rendition.frame_index)
        headers["X-Dinkster-Frame-Time"] = str(rendition.frame_time)
    if any(tag.value in (etag.strip('"'), "*") for tag in (request.if_none_match or ())):
        return web.Response(status=304, headers=headers)
    return web.Response(body=rendition.data, content_type=rendition.mime, headers=headers)


async def handle_model_output_profile(request: web.Request) -> web.Response:
    def respond_error(status: int, message: str) -> web.Response:
        response = _json_error(status, message)
        response.headers["Cache-Control"] = "no-cache"
        return response

    digest = request.query.get("digest")
    revision = request.query.get("revision")
    if digest is None or not is_digest(digest):
        return respond_error(400, "digest must be a canonical blake3 asset digest")
    if revision != "1":
        return respond_error(400, "revision must be '1'")
    await require_asset_read(request, digest)
    library = request.app[LIBRARY_KEY]
    callback = library.model_output_profile
    if callback is None:
        return respond_error(404, "model output profile probing is unavailable")
    path = await asyncio.to_thread(library.locate, digest)
    if path is None:
        return respond_error(404, "asset not held here")

    def probe_verified() -> Mapping[str, object]:
        with open_verified(path, digest) as verified:
            return callback(path, verified, digest, os.fstat(verified.fileno()).st_size)

    try:
        profile = await asyncio.to_thread(probe_verified)
    except AssetIntegrityError:
        return web.json_response(
            {"error": f"asset content on disk no longer matches {digest}"},
            status=409,
            headers={"Cache-Control": "no-cache"},
        )
    except OSError:
        return respond_error(404, "asset not held here")
    except ValueError:
        return web.json_response(
            {"error": "model metadata probe failed: invalid safetensors or profile metadata"},
            status=422,
            headers={"Cache-Control": "no-cache"},
        )
    return web.json_response(profile, headers={"Cache-Control": "no-cache"})


async def handle_asset_sources_get(request: web.Request) -> web.Response:
    """GET /api/assets/{digest}/sources - the provenance record for one
    identity: candidate URLs plus license/note. An identity nobody has
    recorded leads for is an EMPTY record, not a 404 - absence of leads
    is a valid, useful answer for acquisition planning."""
    digest = request.match_info["digest"]
    if not is_digest(digest):
        return _json_error(400, "malformed digest (expected 'blake3:<64 hex>')")
    library = request.app[LIBRARY_KEY]
    store = library.provenance
    assert store is not None  # route registered only with a store
    record = store.get(digest)
    empty: dict[str, object] = {
        "digest": digest,
        "sources": [],
        "license": "",
        "note": "",
        "metadata": {},
    }
    wire: dict[str, object] = record.to_wire() if record is not None else empty
    # Declarations merge at read time so withdrawing a pack or host source
    # removes its leads instead of leaving stale URLs in provenance.json.
    declared = library.asset_need(digest)
    if declared is not None:
        known = cast("list[str]", wire["sources"])
        wire["sources"] = known + [
            source.url
            for source in declared.sources
            if isinstance(source, RemoteSource) and source.url not in known
        ]
    return web.json_response(wire)


async def handle_asset_sources_add(request: web.Request) -> web.Response:
    """POST /api/assets/{digest}/sources - register acquisition leads:
    {"urls": [...], "license"?, "note"?}. Additive merge (provenance
    accretes); URLs must be http(s). Safe to accept from any client the
    server trusts to submit jobs: sources are leads, never authorities -
    a hostile URL can waste bandwidth, never plant wrong bytes."""
    digest = request.match_info["digest"]
    if not is_digest(digest):
        return _json_error(400, "malformed digest (expected 'blake3:<64 hex>')")
    library = request.app[LIBRARY_KEY]
    store = library.provenance
    assert store is not None  # route registered only with a store
    body = await json_body(request)
    urls_raw = body.get("urls")
    if not isinstance(urls_raw, list) or not all(
        isinstance(url, str) for url in cast(list[Any], urls_raw)
    ):
        return _json_error(400, "'urls' must be a list of strings")
    urls = cast(list[str], urls_raw)
    if not all(url.startswith(("http://", "https://")) for url in urls):
        return _json_error(400, "source URLs must be http(s)")
    license_value = body.get("license", "")
    note = body.get("note", "")
    if not isinstance(license_value, str) or not isinstance(note, str):
        return _json_error(400, "'license' and 'note' must be strings")
    merged = await asyncio.to_thread(
        store.add,
        ProvenanceRecord(digest=digest, sources=tuple(urls), license=license_value, note=note),
    )
    return web.json_response(merged.to_wire())


def _require_scope(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise web.HTTPBadRequest(
            text=json.dumps({"error": "scope is required (single-user: 'local')"}),
            content_type="application/json",
        )
    return value.strip()


def _unwrap_library_error(exc: BaseException, *, mutating: bool = False) -> web.Response | None:
    from dinkster_library import LibraryError
    from dinkster_library.http_routes import ERROR_STATUS, library_error_body

    cause = exc if isinstance(exc, LibraryError) else exc.__cause__
    if isinstance(cause, LibraryError):
        return web.json_response(
            library_error_body(cause, mutating=mutating),
            status=ERROR_STATUS.get(cause.code, 503),
        )
    return None


async def handle_library_create(request: web.Request) -> web.Response:
    library = request.app[LIBRARY_KEY]
    body = await json_body(request)
    scope = _require_scope(body.get("scope"))
    digest = body.get("digest")
    if not isinstance(digest, str) or not is_digest(digest):
        return _json_error(400, "digest must be 'blake3:<64 hex>'")
    name = body.get("name", "")
    media_type = body.get("mediaType", "")
    folder = body.get("folder", "")
    if not all(isinstance(value, str) for value in (name, media_type, folder)):
        return _json_error(400, "name, mediaType and folder must be strings")
    labels = _string_labels(body.get("labels", []))
    if labels is None:
        return _json_error(400, "labels must be a list of strings")
    from dinkster_library import LibraryError

    from .projects import validate_project, workflow_project, workflow_record_wire

    try:
        await require_asset_read(request, digest, scope=scope)
        if not await asyncio.to_thread(library.vault.has, digest):
            # Membership is scoped but presence is not fabricated: a record
            # must point at bytes this instance actually holds - upload first.
            return _json_error(409, "digest not held here: upload the bytes first")
        if (
            _base_media_type(cast(str, media_type)) == IMAGE_DOCUMENT_MEDIA_TYPE
            and await asyncio.to_thread(library.store.get_dependencies, digest) is None
        ):
            return _json_error(409, "image document must be adopted before it enters the library")
        project = (
            await workflow_project(request, body | {"scope": scope})
            if media_type == "application/x-dinkster-workflow+json"
            else None
        )
        if project is None and "project" in body:
            await validate_project(request, body["project"])
        record = await asyncio.to_thread(
            library.store.create,
            scope,
            cast(str, name),
            digest,
            cast(str, media_type),
            labels=labels,
            folder=cast(str, folder),
            project=project,
        )
        wire = await workflow_record_wire(request, record, project=project)
    except (AssetError, StaleRevision, web.HTTPException, LibraryError) as exc:
        unwrapped = _unwrap_library_error(exc, mutating=True)
        if unwrapped is not None:
            return unwrapped
        if isinstance(exc, AssetError):
            return _json_error(400, str(exc))
        raise
    return web.json_response(wire, status=201)


async def handle_library_list(request: web.Request) -> web.Response:
    library = request.app[LIBRARY_KEY]
    scope = _require_scope(request.query.get("scope"))
    if not principal_for(request).allows_in(scope, "assets:read"):
        return web.json_response({"records": []})
    text = request.query.get("q", "")
    label = request.query.get("label", "")
    try:
        limit = min(200, max(1, int(request.query.get("limit", "50"))))
    except ValueError:
        return _json_error(400, "limit must be an integer")
    from dinkster_library import LibraryError
    from dinkster_library.http_routes import (
        LIST_ERROR_STATUS,
        library_error_body,
        library_list_call,
    )

    from .projects import PROJECTS_KEY

    helper = request.app.get(PROJECTS_KEY)
    if helper is not None:
        try:
            result = await helper.call("records.list", **library_list_call(request.query))
        except LibraryError as error:
            return web.json_response(
                library_error_body(error), status=LIST_ERROR_STATUS.get(error.code, 503)
            )
        if result["cursor"] is None:
            del result["cursor"]
        return web.json_response(result)
    bound = {"s": scope, "q": text, "l": label}
    after = None
    cursor = request.query.get("cursor")
    if cursor:
        after = decode_cursor(cursor, bound)
    records = await asyncio.to_thread(
        library.store.query,
        scope,
        text=text,
        label=label,
        limit=limit + 1,
        after=after,
    )
    wire: dict[str, object] = {"records": [record.to_wire() for record in records[:limit]]}
    if len(records) > limit:
        last = records[limit - 1]
        wire["cursor"] = encode_cursor(bound, (last.modified, last.id))
    return web.json_response(wire)


async def handle_library_get(request: web.Request) -> web.Response:
    library = request.app[LIBRARY_KEY]
    scope = _require_scope(request.query.get("scope"))
    if not principal_for(request).allows_in(scope, "assets:read"):
        return _json_error(404, "no such record")
    from dinkster_library import LibraryError

    from .projects import workflow_record_wire

    try:
        record = await asyncio.to_thread(library.store.get, scope, request.match_info["record_id"])
        if record is None:
            return _json_error(404, "no such record")
        return web.json_response(await workflow_record_wire(request, record))
    except (AssetError, web.HTTPException, LibraryError) as exc:
        unwrapped = _unwrap_library_error(exc)
        if unwrapped is not None:
            return unwrapped
        raise


async def handle_library_update(request: web.Request) -> web.Response:
    library = request.app[LIBRARY_KEY]
    body = await json_body(request)
    scope = _require_scope(body.get("scope"))
    revision = body.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool):
        return _json_error(400, "revision is required (optimistic concurrency)")
    digest = body.get("digest")
    if digest is not None and (not isinstance(digest, str) or not is_digest(digest)):
        return _json_error(400, "digest must be 'blake3:<64 hex>'")
    name = body.get("name")
    media_type = body.get("mediaType")
    folder = body.get("folder")
    for value in (name, media_type, folder):
        if value is not None and not isinstance(value, str):
            return _json_error(400, "name, mediaType and folder must be strings")
    labels: list[str] | None = None
    if body.get("labels") is not None:
        labels = _string_labels(body.get("labels"))
        if labels is None:
            return _json_error(400, "labels must be a list of strings")
    from dinkster_library import LibraryError

    from .projects import PROJECTS_KEY, validate_project, workflow_project, workflow_record_wire

    try:
        if digest is not None:
            await require_asset_read(request, digest, scope=scope)
            if not await asyncio.to_thread(library.vault.has, digest):
                return _json_error(409, "digest not held here: upload the bytes first")
        current = await asyncio.to_thread(library.store.get, scope, request.match_info["record_id"])
        if current is not None:
            target_digest = digest if digest is not None else current.digest
            target_media_type = media_type if media_type is not None else current.media_type
            if (
                _base_media_type(target_media_type) == IMAGE_DOCUMENT_MEDIA_TYPE
                and await asyncio.to_thread(library.store.get_dependencies, target_digest) is None
            ):
                return _json_error(
                    409, "image document must be adopted before it enters the library"
                )
        if (
            current is not None
            and PROJECTS_KEY in request.app
            and (media_type if media_type is not None else current.media_type)
            == "application/x-dinkster-workflow+json"
        ):
            await require_asset_read(
                request, digest if digest is not None else current.digest, scope=scope
            )
        project = (
            await workflow_project(
                request, body | {"scope": scope}, record_id=request.match_info["record_id"]
            )
            if current is not None
            and (media_type if media_type is not None else current.media_type)
            == "application/x-dinkster-workflow+json"
            else None
        )
        if project is None and "project" in body:
            await validate_project(request, body["project"])
        record = await asyncio.to_thread(
            lambda: library.store.update(
                scope,
                request.match_info["record_id"],
                revision,
                name=cast("str | None", name),
                digest=digest,
                media_type=cast("str | None", media_type),
                labels=labels,
                folder=cast("str | None", folder),
            )
        )
        if record is None:
            return _json_error(404, "no such record")
        return web.json_response(await workflow_record_wire(request, record, project=project))
    except (StaleRevision, AssetError, web.HTTPException, LibraryError) as exc:
        unwrapped = _unwrap_library_error(exc, mutating=True)
        if unwrapped is not None:
            return unwrapped
        if isinstance(exc, StaleRevision):
            return _json_error(409, str(exc))
        if isinstance(exc, AssetError):
            return _json_error(400, str(exc))
        raise


async def handle_library_delete(request: web.Request) -> web.Response:
    library = request.app[LIBRARY_KEY]
    scope = _require_scope(request.query.get("scope"))
    from dinkster_library import LibraryError

    try:
        deleted = await asyncio.to_thread(
            library.store.delete, scope, request.match_info["record_id"]
        )
    except (StaleRevision, AssetError, web.HTTPException, LibraryError) as exc:
        unwrapped = _unwrap_library_error(exc, mutating=True)
        if unwrapped is not None:
            return unwrapped
        if isinstance(exc, StaleRevision):
            return _json_error(409, str(exc))
        raise
    if not deleted:
        return _json_error(404, "no such record")
    return web.Response(status=204)


async def handle_result_asset_offer(request: web.Request) -> web.Response:
    """Read a persisted source snapshot, never regenerate it from a cache."""
    scope = resolve_scope(principal_for(request), "assets:read", request.query.get("scope"))
    try:
        offer = await asyncio.to_thread(
            request.app[LIBRARY_KEY].store.result_asset_offer,
            scope,
            request.match_info["token"],
        )
    except AssetError as exc:
        return _json_error(400, str(exc))
    except sqlite3.Error:
        return _json_error(503, "result offer state is unavailable")
    if offer is None:
        return _json_error(404, "no such result offer")
    return web.json_response(offer.to_wire(), headers={"Cache-Control": "no-store"})


async def handle_terminal_result(request: web.Request) -> web.Response:
    scope = resolve_scope(principal_for(request), "assets:read", request.query.get("scope"))
    resolve_scope(principal_for(request), "history:read", scope)
    try:
        result = await asyncio.to_thread(
            request.app[LIBRARY_KEY].store.terminal_result,
            scope,
            request.match_info["job_ref"],
        )
    except (AssetError, sqlite3.Error):
        return _json_error(503, "terminal result state is unavailable")
    if result is None:
        return web.json_response(
            {"available": False, "reason": "publication-unavailable"},
            status=404,
            headers={"Cache-Control": "no-store"},
        )
    return web.json_response(result, headers={"Cache-Control": "no-store"})


async def handle_cleanup_policy(request: web.Request) -> web.Response:
    if not principal_for(request).is_operator:
        raise web.HTTPForbidden(text="asset cleanup policy requires an operator")
    if request.query:
        raise web.HTTPBadRequest(text="cleanup policy accepts no filesystem targets")
    body = await json_body(request)
    if set(body) != {"limitBytes"}:
        raise web.HTTPBadRequest(text="cleanup policy requires only limitBytes")
    limit = body["limitBytes"]
    if limit is not None and (type(limit) is not int or not 0 < limit <= 2**53 - 1):
        raise web.HTTPBadRequest(text="limitBytes must be a positive safe integer or null")
    from dinkster_library import LibraryError

    try:
        await run_owned_thread(
            lambda: request.app[LIBRARY_KEY].storage_policy.set_cleanup_limit(limit)
        )
    except LibraryError as exc:
        if exc.code == "stale":
            raise web.HTTPConflict(
                text="cleanup policy changed; read it again before saving"
            ) from None
        raise web.HTTPServiceUnavailable(text="asset cleanup policy is unavailable") from None
    except (AssetError, sqlite3.Error):
        raise web.HTTPServiceUnavailable(text="asset cleanup policy is unavailable") from None
    from .cleanup import POLICY_KEY, POLICY_WAKE_KEY

    request.app[POLICY_KEY].clear()
    request.app[POLICY_WAKE_KEY].set()
    return web.json_response(
        {"limitBytes": limit, "collectionEnabled": False}, headers={"Cache-Control": "no-store"}
    )


async def handle_cleanup_clear(request: web.Request) -> web.Response:
    if not principal_for(request).is_operator:
        raise web.HTTPForbidden(text="asset cleanup requires an operator")
    if request.query or await json_body(request):
        raise web.HTTPBadRequest(text="asset cleanup accepts only an empty object")
    from .cleanup import inspect_engine_temporary

    result = inspect_engine_temporary(request.app, collect=True)
    if result.get("reclaimedFiles"):
        announce_asset_kinds(request.app, None)
    return web.json_response(
        result,
        status=200 if result["collectionEnabled"] else 409,
        headers={"Cache-Control": "no-store"},
    )


def add_library_routes(
    app: web.Application,
    library: ServerLibrary,
    *,
    trusted_origins: Callable[[], Sequence[str]] = lambda: (),
) -> None:
    from .cleanup import (
        POLICY_KEY,
        POLICY_WAKE_KEY,
        RECOVERY_KEY,
        handle_cleanup_status,
        maintain_cleanup_policy,
        recover_produced_publications,
    )
    from .image_document import handle_dependencies, handle_image_document, handle_render

    async def cleanup_policy(app: web.Application) -> AsyncIterator[None]:
        task = asyncio.create_task(maintain_cleanup_policy(app))
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    if library.engine_references is not None:
        from .app import STATE_KEY

        state = app[STATE_KEY]
        library.engine_references.validate_binding(
            state.engine.cache,
            state.history,
            state.engine.registry,
            library.scratch_root,
            (library.vault, *library.preview_vaults),
        )
    app[LIBRARY_KEY] = library
    app[ASSET_GRANTS_KEY] = library.store
    app[POLICY_KEY] = {}
    app[POLICY_WAKE_KEY] = asyncio.Event()
    install_local_uploads(app, trusted_origins)
    app.cleanup_ctx.append(cleanup_policy)
    app.router.add_post("/api/assets", handle_upload)
    app.router.add_post("/api/assets/transfers", handle_transfer_upload)
    app.router.add_post("/api/assets/media", handle_media_upload)
    app.router.add_post("/api/assets/latent", handle_latent_upload)
    app.router.add_post("/api/assets/image-document", handle_image_document)
    app.router.add_get("/api/assets/upload-limits", handle_upload_limits)
    app.router.add_get("/api/assets/catalog", handle_asset_catalog)
    app.router.add_get("/api/assets/availability", handle_asset_availability)
    app.router.add_get("/api/assets/local/{binding}", handle_local_asset_get)
    app.router.add_get("/api/assets/{digest}", handle_asset_get)
    app.router.add_get("/api/assets/{digest}/dependencies", handle_dependencies)
    app.router.add_post("/api/assets/{digest}/render", handle_render)
    app.router.add_get("/api/assets/{digest}/preview", handle_asset_thumbnail)
    app.router.add_get("/api/assets/{digest}/thumbnail", handle_asset_thumbnail)
    app.router.add_get("/api/assets/{digest}/metadata", handle_asset_metadata)
    app.router.add_get("/api/assets/{digest}/video", handle_asset_video)
    app.router.add_get("/api/output-profiles/model", handle_model_output_profile)
    if library.provenance is not None:
        # Provenance routes exist only when a store exists (the standard
        # not-registered = 404 posture; no half-open surface).
        app.router.add_get("/api/assets/{digest}/sources", handle_asset_sources_get)
        app.router.add_post("/api/assets/{digest}/sources", handle_asset_sources_add)
    app.router.add_post("/api/library", handle_library_create)
    app.router.add_get("/api/library", handle_library_list)
    app.router.add_get("/api/library/storage", handle_cleanup_status)
    app.router.add_put("/api/library/storage/policy", handle_cleanup_policy)
    app.router.add_post("/api/library/storage/clear", handle_cleanup_clear)
    app.router.add_get("/api/library/result-offers/{token}", handle_result_asset_offer)
    app.router.add_get("/api/library/terminal-results/{job_ref}", handle_terminal_result)
    app.router.add_get("/api/library/{record_id}", handle_library_get)
    app.router.add_patch("/api/library/{record_id}", handle_library_update)
    app.router.add_delete("/api/library/{record_id}", handle_library_delete)

    async def recover_upload_observations(app: web.Application) -> None:
        await run_media_publication(library, lambda: recover_asset_observations(library))

    async def recover_produced_handoffs(app: web.Application) -> None:
        scratch_root = library.scratch_root
        if scratch_root is not None:
            app[RECOVERY_KEY] = await run_owned_thread(
                lambda: recover_produced_publications(
                    library.vault,
                    scratch_root,
                    store=library.store
                    if library.cleanup_policy is None and library.engine_references is None
                    else None,
                    preview_vaults=library.preview_vaults,
                )
            )

    async def remove_stale_latent_uploads(app: web.Application) -> None:
        def remove() -> None:
            root = library.upload_staging_root or library.vault.root
            for path in root.glob(".latent-upload-*"):
                if path.is_file() and not path.is_symlink():
                    path.unlink(missing_ok=True)

        await asyncio.to_thread(remove)

    async def close_store(app: web.Application) -> None:
        await library.latent_ingest_slots.acquire()
        await library.latent_ingest_slots.acquire()
        try:
            async with library.media_ingest_lock:
                await asyncio.to_thread(library.store.close)
        finally:
            library.latent_ingest_slots.release()
            library.latent_ingest_slots.release()

    async def clear_temporary_on_start(app: web.Application) -> None:
        from .cleanup import inspect_engine_temporary

        if not library.keep_temporary_files:
            inspect_engine_temporary(app, collect=True, clear_staging=True)
        app[POLICY_WAKE_KEY].set()

    app.on_startup.append(recover_upload_observations)
    app.on_startup.append(recover_produced_handoffs)
    app.on_startup.append(clear_temporary_on_start)
    app.on_startup.append(remove_stale_latent_uploads)
    app.on_cleanup.append(close_store)
