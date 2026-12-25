"""Apply schema media policies at the ordinary node invocation boundary."""

from __future__ import annotations

import importlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast
from weakref import ReferenceType, ref

from dinkster_memory import ReservationRequest
from dinkster_schema import NodeSchema, Output
from dinkster_values import (
    IMAGE_TYPE,
    LATENT_TYPE,
    MASK_TYPE,
    RecordPayload,
    TypeRegistry,
    Value,
    ValueMeta,
    annotate_image,
    annotate_mask,
    copy_media_semantics,
    image_array_meta,
    iter_value_tree,
    list_children,
    make_list_value,
    make_record_value,
    mask_array_meta,
    media_semantics,
    parse_asset_type_id,
    parse_list_type_id,
    parse_tuple_type_id,
    runtime_type_atom,
    value_children,
)
from dinkster_values.image_edits import is_edited_media
from dinkster_values.model import PyObjPayload
from dinkster_values.storage import storage_dtype

from .latent_inputs import LatentInput, resident_latent
from .reservations import reserve_image_conversion


def _storage_owner(array: Any) -> tuple[str, tuple[str, int], object, int]:
    device = str(getattr(array, "device", "cpu"))
    residency = "ram" if device == "cpu" else f"vram:{device}"
    owner = array
    while getattr(owner, "base", None) is not None:
        owner = owner.base
    if hasattr(owner, "untyped_storage"):
        owner = owner.untyped_storage()
        key = (device, int(owner.data_ptr()))
        size = int(owner.nbytes())
    else:
        key = ("numpy", id(owner))
        size = int(owner.nbytes) if hasattr(owner, "nbytes") else memoryview(owner).nbytes
    return residency, key, owner, size


async def _reserve_source(array: Any, owners: dict[tuple[str, int], object]) -> str:
    residency, key, owner, size = _storage_owner(array)
    previous = owners.get(key)
    if isinstance(previous, ReferenceType) and previous() is None:
        del owners[key]
    if key not in owners:
        await reserve_image_conversion((ReservationRequest(residency, size),))
        owners[key] = owner
    return residency


def record_media_expansion(
    value: Value, obj: object, owners: dict[tuple[str, int], object]
) -> None:
    """Recognize an admitted expansion when a node forwards its input as output."""
    children = value_children(value)
    if children is not None and isinstance(obj, (list, tuple)):
        for child, item in zip(children, cast("Sequence[object]", obj), strict=True):
            record_media_expansion(child, item, owners)
    elif (
        value.type_id in (IMAGE_TYPE, MASK_TYPE)
        and value.meta.get("storage_dtype") == "fp16"
        and hasattr(obj, "shape")
        and storage_dtype(obj) == "fp32"
    ):
        source = cast("Any", value.resolve())
        if is_edited_media(source) or is_edited_media(obj):
            return
        residency, key, owner, size = _storage_owner(obj)
        source_residency, _, _, _ = _storage_owner(source)
        if residency == source_residency and size == math.prod(source.shape) * 4:
            # Forwarded aliases remain admitted without keeping unused input
            # expansions alive during output conversion.
            owners[key] = ref(owner)


async def reserve_media_input(value: Value, owners: dict[tuple[str, int], object]) -> None:
    """Admit compact pixels and their float32 expansion before input adaptation."""
    requests: list[ReservationRequest] = []
    for child in iter_value_tree(value):
        if child.type_id not in (IMAGE_TYPE, MASK_TYPE):
            continue
        if child.meta.get("storage_dtype") != "fp16":
            continue
        array = cast("Any", child.resolve())
        if is_edited_media(array):
            continue
        residency = await _reserve_source(array, owners)
        requests.append(ReservationRequest(residency, math.prod(array.shape) * 4))
    if requests:
        await reserve_image_conversion(requests)


def _pixel_chunks(array: Any, limit: int = 65536) -> Iterator[Any]:
    size = math.prod(array.shape)
    if size <= limit:
        yield array
    elif (row_size := math.prod(array.shape[1:])) <= limit:
        step = limit // row_size
        for start in range(0, array.shape[0], step):
            yield array[start : start + step]
    else:
        for index in range(array.shape[0]):
            yield from _pixel_chunks(array[index], limit)


def _wrap_media_children(obj: Value, children: tuple[object, ...], registry: TypeRegistry) -> Value:
    if isinstance(obj.payload, RecordPayload):
        return make_record_value(
            obj.type_id,
            {
                identity: (name, cast("Value", child))
                for (identity, name), child in zip(obj.payload.fields, children, strict=True)
            },
        )
    return registry.wrap(obj.type_id, children)


async def store_media_output(
    obj: object, type_id: str, registry: TypeRegistry, owners: dict[tuple[str, int], object]
) -> object:
    """Compact declared display pixels without changing their computation dtype."""
    if isinstance(obj, Value):
        children = value_children(obj)
        if children is not None:
            prepared = tuple(
                [
                    await store_media_output(child, child.type_id, registry, owners)
                    for child in children
                ]
            )
            if all(child is original for child, original in zip(prepared, children, strict=True)):
                return obj
            wrapped = _wrap_media_children(obj, prepared, registry)
        elif obj.type_id in (IMAGE_TYPE, MASK_TYPE) and obj.meta.get("preserve_precision") is False:
            pixels = obj.resolve()
            stored = await store_media_output(pixels, obj.type_id, registry, owners)
            if stored is pixels:
                return obj
            wrapped = registry.wrap(obj.type_id, stored)
        else:
            return obj
        return replace(wrapped, meta=ValueMeta({**obj.meta.entries, **wrapped.meta.entries}))
    positions = parse_tuple_type_id(type_id)
    if positions is not None and isinstance(obj, (list, tuple)):
        return tuple(
            [
                await store_media_output(item, position, registry, owners)
                for position, item in zip(positions, cast("Sequence[object]", obj), strict=True)
            ]
        )
    element_type = parse_list_type_id(type_id)
    if element_type is not None and isinstance(obj, (list, tuple)):
        return [
            await store_media_output(item, element_type, registry, owners)
            for item in cast("Sequence[object]", obj)
        ]
    if (
        type_id not in (IMAGE_TYPE, MASK_TYPE)
        or is_edited_media(obj)
        or not hasattr(obj, "shape")
        or str(getattr(obj, "device", "cpu")) != "cpu"
        or storage_dtype(obj) != "fp32"
        or media_semantics(obj).get("preserve_precision") is not False
    ):
        return obj
    array = cast("Any", obj)
    size = math.prod(array.shape)
    if not size:
        return obj
    residency = await _reserve_source(array, owners)
    release_scratch = await reserve_image_conversion(
        (ReservationRequest(residency, min(size, 65536) * 3),)
    )
    tensor = hasattr(array, "detach")
    protected = False
    try:
        for chunk in _pixel_chunks(array):
            if not (0 <= float(chunk.min()) and float(chunk.max()) <= 1):
                protected = True
                break
        coverage = (
            array
            if type_id == MASK_TYPE
            else array[..., -1]
            if len(array.shape) in (3, 4) and array.shape[-1] in (2, 4)
            else None
        )
        if not protected and coverage is not None:
            for chunk in _pixel_chunks(coverage):
                if bool(((chunk > 0) & (chunk < 2**-14)).any()):
                    protected = True
                    break
    finally:
        await release_scratch()
    if protected:
        if type_id == IMAGE_TYPE:
            return annotate_image(array, preserve_precision=True)
        semantics = media_semantics(array)
        return annotate_mask(
            array,
            polarity=cast("str", semantics.get("polarity", "coverage")),
            semantic=cast("str", semantics.get("semantic", "selection")),
            interpretation=cast("str", semantics.get("interpretation", "soft")),
            preserve_precision=True,
        )
    await reserve_image_conversion((ReservationRequest(residency, size * 2),))
    if tensor:
        torch = cast("Any", importlib.import_module("torch"))
        stored = array.to(dtype=torch.float16)
    else:
        np = cast("Any", importlib.import_module("numpy"))
        stored = array.astype(np.float16)
    _, key, owner, _ = _storage_owner(stored)
    owners[key] = owner
    return copy_media_semantics(array, stored)


def media_input_value(obj: object, type_id: str, original: Value) -> Value:
    """Describe invoked pixels without hashing decoded assets into cache identity."""
    element_type = parse_list_type_id(type_id)
    if element_type is not None and type(obj) in (list, tuple):
        originals = list_children(original)
        if originals is not None:
            children = tuple(
                media_input_value(
                    item, child.type_id if element_type == "*" else element_type, child
                )
                for item, child in zip(cast("Sequence[object]", obj), originals, strict=True)
            )
            if all(child is source for child, source in zip(children, originals, strict=True)):
                return original
            return replace(
                make_list_value(element_type, children), fingerprint=original.fingerprint
            )
    if runtime_type_atom(type_id) not in (
        IMAGE_TYPE,
        MASK_TYPE,
    ):
        return original
    if element_type is not None and isinstance(obj, (list, tuple)):
        children = tuple(
            media_input_value(item, element_type, original)
            for item in cast("Sequence[object]", obj)
        )
        return replace(make_list_value(element_type, children), fingerprint=original.fingerprint)
    if not hasattr(obj, "shape"):
        return original
    if type_id == IMAGE_TYPE:
        metadata = image_array_meta(obj)
    elif type_id == MASK_TYPE:
        metadata = mask_array_meta(obj)
    else:
        return original
    return replace(original, type_id=type_id, meta=ValueMeta(metadata), payload=PyObjPayload(obj))


def coercion_drops_alpha(value: Value, result: object) -> bool:
    """Inspect source headers only; unknown formats never block a custom decoder."""
    sources = [
        child
        for child in iter_value_tree(value)
        if parse_asset_type_id(child.type_id) == IMAGE_TYPE
    ]
    if not sources:
        return False
    outputs = cast("Sequence[object]", result) if isinstance(result, (list, tuple)) else [result]
    shapes = [cast("Sequence[int]", getattr(item, "shape", ())) for item in outputs]
    if all(len(shape) in (3, 4) and shape[-1] in (2, 4) for shape in shapes):
        return False
    try:
        image_module = cast("Any", importlib.import_module("PIL.Image"))
    except ImportError:
        return False
    for source in sources:
        try:
            asset = cast("Any", source.resolve())
            with asset.open() as handle, image_module.open(handle) as image:
                if "A" in image.getbands() or "transparency" in image.info:
                    return True
        except (OSError, ValueError, AttributeError):
            continue
    return False


def apply_alpha_policy(
    obj: object, type_id: str, policy: str, value: Value | None = None
) -> object:
    element_type = parse_list_type_id(type_id)
    if element_type is not None and isinstance(obj, (list, tuple)):
        children = list_children(value) if value is not None else None
        if children is not None:
            return [
                apply_alpha_policy(
                    item, child.type_id if element_type == "*" else element_type, policy, child
                )
                for item, child in zip(cast("Sequence[object]", obj), children, strict=True)
            ]
        return [
            apply_alpha_policy(item, element_type, policy) for item in cast("Sequence[object]", obj)
        ]
    if type_id != IMAGE_TYPE or policy not in (
        "require",
        "create_if_missing",
    ):
        return obj
    from dinkster_values.image_edits import is_edited_media, materialize_media

    array = cast("Any", obj)
    if len(array.shape) not in (3, 4):
        raise ValueError("IMAGE alpha policy requires a channels-last image")
    if array.shape[-1] in (2, 4):
        return obj
    if policy == "require":
        raise ValueError("IMAGE input requires an alpha channel")
    if is_edited_media(obj):
        array = materialize_media(obj, normalize=True, writable=True)
        obj = array
    if hasattr(obj, "detach"):
        torch = cast("Any", importlib.import_module("torch"))
        result = torch.cat((array, array.new_ones((*array.shape[:-1], 1))), dim=-1)
    else:
        np = cast("Any", importlib.import_module("numpy"))
        result = np.concatenate(
            (array, np.ones((*array.shape[:-1], 1), dtype=array.dtype)), axis=-1
        )
    return copy_media_semantics(obj, result)


def prepare_media_output(
    obj: object,
    type_id: str,
    spec: Output,
    schema: NodeSchema,
    inputs: Mapping[str, Value],
    registry: TypeRegistry,
) -> object:
    preserve_precision = spec.preserve_precision or any(
        value.meta.get("preserve_precision") is not False
        for root in inputs.values()
        for value in iter_value_tree(root)
        if value.type_id in (IMAGE_TYPE, MASK_TYPE)
    )
    if isinstance(obj, Value):
        children = value_children(obj)
        if children is not None:
            prepared = tuple(
                prepare_media_output(child, child.type_id, spec, schema, inputs, registry)
                for child in children
            )
            if all(child is original for child, original in zip(prepared, children, strict=True)):
                return obj
            wrapped = _wrap_media_children(obj, prepared, registry)
        elif isinstance(obj.payload, LatentInput):
            latent = obj.payload.obj
            return resident_latent(latent, inputs) or registry.wrap(obj.type_id, latent)
        elif obj.type_id in (IMAGE_TYPE, MASK_TYPE):
            pixels = obj.resolve()
            if not hasattr(pixels, "shape"):
                return obj
            protected = prepare_media_output(
                pixels,
                obj.type_id,
                replace(
                    spec,
                    preserve_precision=spec.preserve_precision
                    or obj.meta.get("preserve_precision") is True,
                ),
                schema,
                inputs,
                registry,
            )
            if protected is pixels:
                return obj
            wrapped = registry.wrap(obj.type_id, protected)
        else:
            return obj
        return replace(wrapped, meta=ValueMeta({**obj.meta.entries, **wrapped.meta.entries}))
    positions = parse_tuple_type_id(type_id)
    if positions is not None and isinstance(obj, (list, tuple)):
        return tuple(
            prepare_media_output(item, position, spec, schema, inputs, registry)
            for position, item in zip(positions, cast("Sequence[object]", obj), strict=True)
        )
    element_type = parse_list_type_id(type_id)
    if element_type is not None and isinstance(obj, (list, tuple)):
        return [
            prepare_media_output(item, element_type, spec, schema, inputs, registry)
            for item in cast("Sequence[object]", obj)
        ]
    if type_id == LATENT_TYPE:
        return resident_latent(obj, inputs) or obj
    result = apply_alpha_policy(obj, type_id, spec.alpha_policy)
    is_image = type_id == IMAGE_TYPE
    is_mask = type_id == MASK_TYPE
    if (not is_image and not is_mask) or not hasattr(result, "shape"):
        return result
    preserve_precision |= media_semantics(result).get("preserve_precision") is True
    preserve_precision |= bool(getattr(result, "requires_grad", False))
    explicit = hasattr(result, "_dinkster_media") or (
        is_edited_media(result) and bool(media_semantics(result))
    )
    inherited: dict[str, object] = {}
    sources: list[dict[str, object]] = []
    for input_spec in schema.inputs:
        root = inputs.get(input_spec.id)
        if root is None or input_spec.alpha_policy == "drop":
            continue
        for value in iter_value_tree(root):
            if is_image and value.type_id == IMAGE_TYPE:
                channels = value.meta.get("channels")
                alpha = (
                    cast("Mapping[str, object]", channels).get("alpha")
                    if isinstance(channels, Mapping)
                    else None
                )
                sources.append({"color": value.meta.get("color"), "alpha": alpha})
            elif is_mask and value.type_id == MASK_TYPE:
                sources.append(
                    {
                        "polarity": value.meta.get("polarity", "coverage"),
                        "semantic": value.meta.get("semantic", "selection"),
                        "interpretation": value.meta.get("interpretation", "soft"),
                    }
                )
    if sources and all(source == sources[0] for source in sources):
        inherited = sources[0]
    elif sources:
        preserve_precision = True
    if is_mask:
        current = media_semantics(result) if explicit else inherited
        polarity = spec.mask_polarity or current.get("polarity", "coverage")
        semantic = spec.mask_semantic or current.get("semantic", "selection")
        interpretation = current.get("interpretation", "soft")
        metadata = mask_array_meta(result)
        if (
            polarity == metadata["polarity"]
            and semantic == metadata["semantic"]
            and interpretation == metadata.get("interpretation", "soft")
            and metadata.get("preserve_precision") is preserve_precision
        ):
            return result
        return annotate_mask(
            result,
            polarity=cast("str", polarity),
            semantic=cast("str", semantic),
            interpretation=cast("str", interpretation),
            preserve_precision=preserve_precision,
        )
    if explicit or not inherited:
        return annotate_image(result, preserve_precision=preserve_precision)
    shape = cast("Any", result).shape
    alpha = inherited.get("alpha") if shape[-1] in (2, 4) else None
    return annotate_image(
        result,
        alpha=cast("str", alpha) if alpha in ("straight", "premultiplied") else None,
        color=cast("Mapping[str, object] | None", inherited.get("color")),
        preserve_precision=preserve_precision,
    )
