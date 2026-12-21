"""Bind portable IMAGE and MASK edit sources and publish large array sources once."""

from __future__ import annotations

import importlib
import tempfile
from typing import Any

from dinkster_values import (
    IMAGE_TYPE,
    MASK_TYPE,
    MEBIBYTE,
    PNG_CONTAINER_VERSION,
    TypeRegistry,
    decode_image_array,
    decode_mask_array,
    encode_image_array,
    image_array_fingerprint,
    image_array_meta,
    image_input,
    mask_array_meta,
    prepare_image_array_encoding,
    render_image_png,
    render_mask_png,
    validate_image_encoded,
)
from dinkster_values.image_codec import (
    media_semantics,
    normalize_image_png_request,
    normalize_mask_png_request,
)
from dinkster_values.image_edits import (
    ArrayPixelSource,
    EditedImage,
    EditedMask,
    EditedMedia,
    VideoFileSource,
    VideoRecipeSource,
    storage_numpy_dtype,
)
from dinkster_values.limits import MEDIA_ARRAY_ASSET_LIMIT_BYTES, MEDIA_INLINE_LIMIT
from dinkster_values.media_edits import effective_media_facts
from dinkster_values.model import BufferDecoder
from dinkster_values.storage import storage_dtype

from .declared import produced_output_scratch, resolver_from_env
from .identity import AssetError, new_hasher
from .model import AssetRef, AssetResolver

__all__ = [
    "bind_image_value",
    "bind_mask_value",
    "bind_media_value",
    "publish_array_source",
    "register_image_value_type",
    "register_mask_value_type",
]

# Leave headroom for the .npy header so borderline 256 KiB arrays publish cleanly.
_INLINE_ARRAY_NBYTES_THRESHOLD = MEDIA_INLINE_LIMIT - 256


def publish_array_source(
    source: ArrayPixelSource,
    *,
    resolver: AssetResolver | None = None,
    vault: Any = None,
) -> ArrayPixelSource:
    """Stream an in-memory ArrayPixelSource once into content-addressed .npy storage."""
    if source.asset is not None:
        return source
    if source.raw_bytes is None:
        raise ValueError("publish_array_source requires an in-memory array source")
    target_vault = produced_output_scratch() if vault is None else vault
    if target_vault is None:
        raise AssetError(
            "large recorded IMAGE/MASK source requires "
            "DINKSTER_PACK_SCRATCH or DINKSTER_ASSET_VAULT"
        )
    np = importlib.import_module("numpy")
    arr = np.frombuffer(source.raw_bytes, dtype=storage_numpy_dtype(source.storage_dtype)).reshape(
        source.shape
    )
    return _publish_array(arr, target_vault, resolver, source.residency_id)


def bind_video_images(images: Any, resolver: AssetResolver | None) -> object:
    """Publish plain VIDEO frames before either fingerprinting or packing the clip."""
    if isinstance(images, EditedMedia) or images.nbytes <= _INLINE_ARRAY_NBYTES_THRESHOLD:
        return bind_image_value(images, resolver)
    vault = produced_output_scratch()
    if vault is None:
        return images
    try:
        storage_numpy_dtype(storage_dtype(images))
    except ValueError:
        # Legacy inline clips also accept numeric dtypes without a window reader.
        return images
    # Reserve header space and split only between frames. Slices are views, even
    # for strided inputs; each file is streamed in C order by _publish_array.
    stride = max(1, (MEDIA_ARRAY_ASSET_LIMIT_BYTES - 256) // images[0].nbytes)
    if len(images) <= stride:
        source = _publish_array(images, vault, resolver)
    else:
        batch, height, width, channels = images.shape
        effective_media_facts(
            batch=batch,
            height=height,
            width=width,
            channels=channels,
            storage_dtype=storage_dtype(images),
            edits=(),
        )
        shards = tuple(
            _publish_array(images[start : start + stride], vault, resolver)
            for start in range(0, len(images), stride)
        )
        source = ArrayPixelSource(
            shape=tuple(images.shape),
            storage_dtype=shards[0].storage_dtype,
            dtype=shards[0].dtype,
            shards=shards,
        )
    return EditedImage(source=source, semantics=media_semantics(images))


def _publish_array(
    arr: Any, target_vault: Any, resolver: AssetResolver | None, residency_id: object = None
) -> ArrayPixelSource:
    np = importlib.import_module("numpy")
    with tempfile.TemporaryFile() as handle:
        # Frames must be seekable individually, even for a Fortran-order input.
        header = np.lib.format.header_data_from_array_1_0(arr)
        header["fortran_order"] = False
        np.lib.format.write_array_header_1_0(handle, header)
        data_offset = handle.tell()
        size = data_offset + arr.nbytes
        if size > MEDIA_ARRAY_ASSET_LIMIT_BYTES:
            raise ValueError(
                f"published array source ({size} bytes) exceeds limit "
                f"({MEDIA_ARRAY_ASSET_LIMIT_BYTES} bytes)"
            )
        arr.tofile(handle)
        handle.seek(0)
        hasher = new_hasher()
        while chunk := handle.read(MEBIBYTE):
            hasher.update(chunk)
        digest = "blake3:" + hasher.hexdigest()
        if not target_vault.has(digest):
            handle.seek(0)
            with target_vault.writer(digest) as writer:
                while chunk := handle.read(MEBIBYTE):
                    writer.write(chunk)
                writer.commit()
    active_resolver = resolver_from_env() if resolver is None else resolver
    ref = AssetRef(
        digest,
        "media.npy",
        size,
        media_type="application/x-dinkster-ndarray",
        resolver=active_resolver,
    )
    kind = storage_dtype(arr)
    return ArrayPixelSource(
        shape=tuple(arr.shape),
        storage_dtype=kind,
        dtype="float32" if kind == "bf16" else str(arr.dtype),
        asset=ref,
        data_offset=data_offset,
        fortran_order=False,
        residency_id=residency_id,
        content_digest=digest,
    )


def bind_media_value(
    obj: object,
    resolver: AssetResolver | None = None,
    *,
    expected_kind: str | None = None,
    publish_large: bool = True,
) -> object:
    """Bind asset resolvers and publish large recorded-edit sources; keep plain arrays as-is."""
    if not isinstance(obj, EditedMedia):
        return obj
    if expected_kind is not None and obj.kind != expected_kind:
        raise ValueError(f"expected edited {expected_kind}, got {type(obj).__name__}")

    active_resolver = resolver_from_env() if resolver is None else resolver
    source = obj.source
    new_source: VideoFileSource | ArrayPixelSource | VideoRecipeSource = source

    if isinstance(source, VideoRecipeSource):
        new_source = source.bind(lambda wire: AssetRef.from_wire(wire, active_resolver))
    elif isinstance(source, VideoFileSource):
        if source.is_asset_backed:
            new_source = source.bind(lambda wire: AssetRef.from_wire(wire, active_resolver))
    else:
        if (
            source.raw_bytes is not None
            and publish_large
            and source.nbytes > _INLINE_ARRAY_NBYTES_THRESHOLD
        ):
            vault = produced_output_scratch()
            if vault is not None:
                new_source = publish_array_source(source, resolver=active_resolver, vault=vault)
        elif source.is_asset_backed:
            new_source = source.bind(lambda wire: AssetRef.from_wire(wire, active_resolver))

    if new_source is source:
        return obj
    cls = EditedMask if obj.kind == "mask" else EditedImage
    return cls(source=new_source, edits=obj.edits, semantics=obj.semantics)


def bind_image_value(obj: object, resolver: AssetResolver | None = None) -> object:
    return bind_media_value(obj, resolver, expected_kind="image")


def bind_mask_value(obj: object, resolver: AssetResolver | None = None) -> object:
    return bind_media_value(obj, resolver, expected_kind="mask")


def register_image_value_type(
    registry: TypeRegistry,
    type_id: str = IMAGE_TYPE,
    resolver: AssetResolver | None = None,
) -> None:
    registry.register(
        type_id,
        encode=encode_image_array,
        decode=BufferDecoder(lambda data: bind_image_value(decode_image_array(data), resolver)),
        coerce=lambda obj: bind_image_value(obj, resolver),
        prepare_buffer_encoding=prepare_image_array_encoding,
        fingerprint=image_array_fingerprint(type_id),
        meta=image_array_meta,
        input_convert=image_input,
        validate_encoded=lambda data, m: validate_image_encoded(data, m, expected_kind="image"),
        validate_encoded_buffer=lambda data, m: validate_image_encoded(
            data, m, expected_kind="image"
        ),
        asset_references_complete=True,
    )
    if not any(item.kind == "png" for item in registry.renditions_of(type_id)):
        registry.register_rendition(
            type_id,
            "png",
            mime="image/png",
            render=render_image_png,
            version=PNG_CONTAINER_VERSION,
            parameters=("batch",),
            defaults={"batch": "0"},
            normalize=normalize_image_png_request,
        )


def register_mask_value_type(
    registry: TypeRegistry,
    type_id: str = MASK_TYPE,
    resolver: AssetResolver | None = None,
) -> None:
    registry.register(
        type_id,
        encode=encode_image_array,
        decode=BufferDecoder(lambda data: bind_mask_value(decode_mask_array(data), resolver)),
        coerce=lambda obj: bind_mask_value(obj, resolver),
        prepare_buffer_encoding=prepare_image_array_encoding,
        fingerprint=image_array_fingerprint(type_id),
        meta=mask_array_meta,
        input_convert=image_input,
        validate_encoded=lambda data, m: validate_image_encoded(data, m, expected_kind="mask"),
        validate_encoded_buffer=lambda data, m: validate_image_encoded(
            data, m, expected_kind="mask"
        ),
        asset_references_complete=True,
    )
    if not any(item.kind == "png" for item in registry.renditions_of(type_id)):
        registry.register_rendition(
            type_id,
            "png",
            mime="image/png",
            render=render_mask_png,
            version=PNG_CONTAINER_VERSION,
            parameters=("batch",),
            defaults={"batch": "0"},
            normalize=normalize_mask_png_request,
        )
