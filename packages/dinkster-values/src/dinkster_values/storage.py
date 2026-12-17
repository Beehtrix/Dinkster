"""Compact array and byte storage with host-local residency accounting.

Bfloat16 uses a named uint16 field in numpy's portable array format, retaining
the exact bits even in interpreters without torch or a bfloat16 numpy dtype.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any, cast

from .model import RESOURCE_ID_META_KEY
from .resources import COST_META_KEY

BFLOAT16_FIELD = "bfloat16"


def byte_storage_meta(data: bytes) -> dict[str, object]:
    """Account for retained bytes, without interpreting or decoding their contents."""
    size = len(data)
    return {"storage_bytes": size, COST_META_KEY: {"ram": size}}


def encoded_storage_meta(metadata: Mapping[str, object], size: int) -> dict[str, object]:
    """Charge locally held codec bytes, never a sending host's device allocation."""
    local = dict(metadata)
    if ("storage_dtype" in local or "storage_bytes" in local) and RESOURCE_ID_META_KEY not in local:
        local[COST_META_KEY] = {"ram": size}
        if "storage_bytes" in local:
            local["storage_bytes"] = size
    return local


def storage_dtype(array: object) -> str:
    obj = cast(Any, array) if hasattr(array, "dtype") else storage_array(array)
    dtype = obj.dtype
    if (
        getattr(dtype, "names", None) == (BFLOAT16_FIELD,)
        and dtype.itemsize == 2
        and dtype[BFLOAT16_FIELD].kind == "u"
        and dtype[BFLOAT16_FIELD].itemsize == 2
    ):
        return "bf16"
    name = str(dtype).removeprefix("torch.")
    return {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}.get(name, name)


def _array_backing(array: Any) -> Any:
    while getattr(array, "base", None) is not None:
        array = array.base
    owner = array.obj if isinstance(array, memoryview) else None
    return owner if isinstance(owner, (bytes, bytearray)) else cast(Any, array)


def array_storage_identity(array: object) -> object | None:
    """Process-local allocation identity for accounting, never a value or content key."""
    if not hasattr(array, "untyped_storage") and not hasattr(array, "__array_interface__"):
        return None
    backing = _array_backing(array)
    if hasattr(backing, "untyped_storage"):
        address = backing.untyped_storage().data_ptr()
    elif hasattr(backing, "__array_interface__"):
        address = backing.__array_interface__["data"][0]
    else:
        return ("buffer", id(backing))
    if not address:
        return None
    return ("array", str(getattr(backing, "device", "cpu")), address)


def array_storage_meta(array: object) -> dict[str, object]:
    """Describe host or device storage without copying a device tensor to the host."""
    obj = cast(Any, array)
    device = str(getattr(obj, "device", "cpu"))
    if device != "cpu":
        if hasattr(obj, "untyped_storage"):
            size = int(obj.untyped_storage().nbytes())
        elif hasattr(obj, "numel") and hasattr(obj, "element_size"):
            size = int(obj.numel()) * int(obj.element_size())
        else:
            size = 0
        cost = {f"vram:{device}": size} if size > 0 else {}
        return {"storage_dtype": storage_dtype(array), COST_META_KEY: cost}
    backing = obj if hasattr(obj, "numel") or not hasattr(obj, "nbytes") else storage_array(obj)
    backing = _array_backing(backing)
    if hasattr(backing, "untyped_storage"):
        size = int(backing.untyped_storage().nbytes())
    elif hasattr(backing, "numel"):
        size = int(backing.numel()) * int(backing.element_size())
    elif isinstance(backing, (bytes, bytearray, memoryview)):
        size = memoryview(cast(Any, backing)).nbytes
    elif not hasattr(backing, "nbytes"):
        shape = cast("tuple[int, ...]", backing.shape)
        dtype_name = str(backing.dtype).removeprefix("torch.")
        itemsize = (
            2
            if dtype_name == "bfloat16"
            else importlib.import_module("numpy").dtype(dtype_name).itemsize
        )
        size = math.prod(shape) * itemsize
    else:
        size = int(backing.nbytes)
    return {
        "storage_dtype": storage_dtype(array),
        COST_META_KEY: {"ram": size},
    }


def storage_array(obj: object) -> Any:
    """Numpy storage view, preserving tensor dtype including bfloat16 bits."""
    np = importlib.import_module("numpy")
    if hasattr(obj, "detach"):
        tensor = cast(Any, obj).detach().cpu()
        if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
            torch = importlib.import_module("torch")
            return tensor.view(torch.uint16).numpy().view([(BFLOAT16_FIELD, "<u2")])
        obj = tensor.numpy()
    return np.asarray(obj)


def image_input(obj: object) -> object:
    """Normalize integer pixels and materialize recorded edits at a consumer boundary."""
    from .image_codec import copy_media_semantics, media_semantics
    from .image_edits import EditedMedia, materialize_media

    if isinstance(obj, EditedMedia):
        return materialize_media(obj, normalize=True, writable=True)

    kind = storage_dtype(obj)
    if hasattr(obj, "detach"):
        tensor = cast(Any, obj)
        if kind == "fp32":
            return tensor
        result = tensor.float()
    else:
        np = cast(Any, importlib.import_module("numpy"))
        array = np.asarray(obj)
        if kind == "fp32":
            if not array.flags.writeable:
                array = array.copy()
            return copy_media_semantics(obj, array)
        if kind == "bf16":
            result = (array[BFLOAT16_FIELD].astype(np.uint32) << 16).view(np.float32)
            return copy_media_semantics(obj, result)
        result = array.astype(np.float32)
    if kind == "uint8":
        result /= 255.0
    elif kind == "uint16":
        result /= 65535.0
    if kind in ("uint8", "uint16") and media_semantics(obj).get("polarity") == "transparency":
        result = 1.0 - result
    return copy_media_semantics(obj, result)


def image_storage_input(obj: object) -> object:
    """Materialize recorded edits into writable compact storage for accepts_storage-only nodes."""
    from .image_codec import copy_media_semantics
    from .image_edits import EditedMedia, materialize_media

    if isinstance(obj, EditedMedia):
        return materialize_media(obj, normalize=False, writable=True)
    if isinstance(obj, (list, tuple)):
        items = cast("list[object] | tuple[object, ...]", obj)
        converted = [image_storage_input(item) for item in items]
        if all(a is b for a, b in zip(converted, items, strict=True)):
            return items
        return tuple(converted) if isinstance(obj, tuple) else converted
    if isinstance(obj, dict):
        mapping = cast("dict[object, object]", obj)
        converted_map = {k: image_storage_input(v) for k, v in mapping.items()}
        if all(converted_map[k] is mapping[k] for k in mapping):
            return mapping
        return converted_map
    if hasattr(obj, "flags") and not getattr(cast(Any, obj).flags, "writeable", True):
        return copy_media_semantics(obj, cast(Any, obj).copy())
    return obj


def audio_input(obj: object) -> object:
    """Normalize PCM16 while leaving produced float32 audio unchanged."""
    value = cast(Mapping[str, object], obj)
    waveform = value["waveform"]
    if storage_dtype(waveform) != "int16":
        return obj
    if hasattr(waveform, "detach"):
        normalized = cast(Any, waveform).float() / 32768.0
    else:
        np = cast(Any, importlib.import_module("numpy"))
        normalized = np.asarray(waveform).astype(np.float32) / 32768.0
    return {**value, "waveform": normalized}
