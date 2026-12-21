"""Invocation-local views of live latent trees. Encoded payloads already decode privately."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
from typing import Any, cast

from dinkster_values import LATENT_TYPE, Value, iter_value_tree, replace_value_leaves
from dinkster_values.model import PyObjPayload


class LatentInput(PyObjPayload):
    """An input envelope whose fingerprint predates any edits made by the node."""


def _private(obj: object, memo: dict[int, Any]) -> object:
    key = id(obj)
    if key in memo:
        return memo[key]
    result: object
    if isinstance(obj, Mapping):
        result = {k: _private(v, memo) for k, v in cast("Mapping[str, object]", obj).items()}
    elif isinstance(obj, (list, tuple)):
        items = [_private(v, memo) for v in cast("list[object] | tuple[object, ...]", obj)]
        result = tuple(items) if isinstance(obj, tuple) else items
    elif is_dataclass(obj) and not isinstance(obj, type):
        result = replace(obj, **{f.name: _private(getattr(obj, f.name), memo) for f in fields(obj)})
    elif hasattr(obj, "detach") and hasattr(obj, "clone"):
        # Torch can fork allocator-owned storage without copying the samples.
        # External buffers (e.g. from_numpy) cannot participate in that protocol.
        tensor = cast("Any", obj)
        if hasattr(tensor, "const_data_ptr") and hasattr(tensor, "_lazy_clone"):
            try:
                result = tensor._lazy_clone()
            except RuntimeError:
                result = tensor.clone()
        else:
            result = tensor.clone()
    else:
        return deepcopy(obj, memo)
    memo[key] = result
    return result


def isolate_latents(value: Value) -> Value:
    def isolate(leaf: Value) -> Value:
        if leaf.type_id != LATENT_TYPE or not isinstance(leaf.payload, PyObjPayload):
            return leaf
        return replace(leaf, payload=LatentInput(_private(leaf.payload.obj, {})))

    return replace_value_leaves(value, isolate)


def _unchanged(a: object, b: Any) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        left = cast("dict[str, object]", a)
        return tuple(left) == tuple(b) and all(_unchanged(v, b[k]) for k, v in left.items())
    if isinstance(a, (list, tuple)):
        seq = cast("list[object] | tuple[object, ...]", a)
        return len(seq) == len(b) and all(_unchanged(v, b[i]) for i, v in enumerate(seq))
    if is_dataclass(a) and not isinstance(a, type):
        return all(_unchanged(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    # A mutable data_ptr() itself breaks Torch's copy-on-write sharing. Check
    # the view as well: e.g. transpose_ changes the value without a data write.
    tensor = cast("Any", a)
    return (
        hasattr(tensor, "const_data_ptr")
        and tensor.device == b.device
        and tensor.dtype == b.dtype
        and tensor.shape == b.shape
        and tensor.stride() == b.stride()
        and tensor.requires_grad == b.requires_grad
        and tensor.is_neg() == b.is_neg()
        and tensor.const_data_ptr() == b.const_data_ptr()
    )


def resident_latent(obj: object, inputs: Mapping[str, Value]) -> Value | None:
    for root in inputs.values():
        for leaf in iter_value_tree(root):
            if leaf.type_id == LATENT_TYPE and isinstance(leaf.payload, PyObjPayload):
                if _unchanged(obj, leaf.payload.obj):
                    return leaf
    return None
