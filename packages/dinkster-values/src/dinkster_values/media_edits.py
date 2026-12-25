"""Common recorded edit interpreter for IMAGE, MASK, and VIDEO values.

This module owns the canonical edit schemas, strict pre-allocation validation,
pure metadata/index folding, and exact numerical pixel kernels shared across
IMAGE, MASK, VIDEO v2, and VIDEO v3 (timeline) values.

Numerical discipline:
- Spatial operations execute strictly in recorded order: crop/resize are never
  reordered and repeated resizes are never fused.
- Resize kernels distinguish Torch float32 scaling, PyAV swscale, and FFmpeg
  original-format filtering, with explicit ``antialias`` and ``align_corners``.
- Masks operate directly on ``[B, 1, H, W]`` float32 without RGB conversion,
  require an explicit interpolation method on resize, and preserve soft versus
  categorical interpretation.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, cast

from .limits import (
    MEDIA_ARRAY_ASSET_LIMIT_BYTES,
    MEDIA_DEFAULT_WINDOW_BYTES,
    MEDIA_EDIT_LIMIT,
    MEDIA_HEADER_LIMIT,
    MEDIA_INLINE_LIMIT,
    MEDIA_MATERIALIZE_LIMIT_BYTES,
    MEDIA_MAX_BATCH,
    MEDIA_MAX_DIMENSION,
    MEDIA_MAX_TOTAL_PIXELS,
    MEDIA_MAX_WINDOW_BYTES,
)

MEDIA_RECIPE_VERSION = 1
MEDIA_INTERPRETER_VERSION = 1

TORCH_RESIZE_METHODS = frozenset(
    {"nearest", "nearest-exact", "bilinear", "bicubic", "area", "lanczos", "bislerp"}
)
PYAV_RESIZE_METHODS = frozenset({"nearest", "bilinear", "area", "bicubic", "lanczos"})
RESIZE_KERNELS = frozenset({"torch", "pyav", "ffmpeg"})
RESIZE_FITS = frozenset({"stretch", "crop", "pad"})
REPEAT_ORDERS = frozenset({"whole_batch", "each_frame"})
MASK_INTERPRETATIONS = frozenset({"soft", "categorical"})
MEDIA_EDIT_OPS = frozenset(
    {"crop", "flip", "rotate_90", "resize", "select_range", "reverse", "repeat"}
)

__all__ = [
    "FFmpegFrameResize",
    "MASK_INTERPRETATIONS",
    "MEDIA_ARRAY_ASSET_LIMIT_BYTES",
    "MEDIA_DEFAULT_WINDOW_BYTES",
    "MEDIA_EDIT_LIMIT",
    "MEDIA_EDIT_OPS",
    "MEDIA_HEADER_LIMIT",
    "MEDIA_INLINE_LIMIT",
    "MEDIA_INTERPRETER_VERSION",
    "MEDIA_MATERIALIZE_LIMIT_BYTES",
    "MEDIA_MAX_BATCH",
    "MEDIA_MAX_DIMENSION",
    "MEDIA_MAX_TOTAL_PIXELS",
    "MEDIA_MAX_WINDOW_BYTES",
    "MEDIA_RECIPE_VERSION",
    "PYAV_RESIZE_METHODS",
    "REPEAT_ORDERS",
    "RESIZE_FITS",
    "RESIZE_KERNELS",
    "TORCH_RESIZE_METHODS",
    "apply_crop_array",
    "apply_flip_array",
    "apply_media_edits_eager",
    "apply_resize_array",
    "apply_rotate_90_array",
    "apply_spatial_edits",
    "crop_edit",
    "effective_media_facts",
    "flip_edit",
    "map_output_indices",
    "repeat_edit",
    "resize_edit",
    "reverse_edit",
    "rotate_90_dimensions",
    "rotate_90_edit",
    "select_range_edit",
    "validate_crop",
    "validate_flip",
    "validate_media_edit",
    "validate_repeat",
    "validate_resize",
    "validate_reverse",
    "validate_rotate_90",
    "validate_select_range",
]


def _int(
    value: object, name: str, *, minimum: int | None = None, maximum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return value


def _bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(
        not isinstance(k, str) for k in cast("Mapping[object, object]", value)
    ):
        raise ValueError(f"{name} must be an object with string keys")
    return cast("Mapping[str, object]", value)


def _pad_color(value: object, *, is_mask: bool) -> list[float]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("pad_color must be a sequence of finite floats in [0, 1]")
    seq = cast("Sequence[object]", value)
    allowed_lengths = (1,) if is_mask else (3, 4)
    if len(seq) not in allowed_lengths:
        if is_mask:
            raise ValueError("mask pad_color requires 1 sample")
        raise ValueError("pad_color requires 3 or 4 samples")
    result: list[float] = []
    for item in seq:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("pad_color samples must be finite numbers")
        f = float(item)
        if not math.isfinite(f) or not 0.0 <= f <= 1.0:
            raise ValueError("pad_color samples must be in [0, 1]")
        result.append(f)
    return result


# ---------------------------------------------------------------------------
# Operation constructors (produce canonical edit dicts)
# ---------------------------------------------------------------------------


def crop_edit(x: int, y: int, width: int, height: int) -> dict[str, object]:
    return {
        "op": "crop",
        "x": _int(x, "crop x", minimum=0),
        "y": _int(y, "crop y", minimum=0),
        "width": _int(width, "crop width", minimum=1, maximum=MEDIA_MAX_DIMENSION),
        "height": _int(height, "crop height", minimum=1, maximum=MEDIA_MAX_DIMENSION),
    }


def flip_edit(*, horizontal: bool = False, vertical: bool = False) -> dict[str, object]:
    return {
        "op": "flip",
        "horizontal": _bool(horizontal, "flip horizontal"),
        "vertical": _bool(vertical, "flip vertical"),
    }


def rotate_90_edit(clockwise: int) -> dict[str, object]:
    turns = _int(clockwise, "rotate_90 clockwise", minimum=0, maximum=3)
    return {"op": "rotate_90", "clockwise": turns}


def resize_edit(
    width: int,
    height: int,
    *,
    method: str,
    kernel: str = "torch",
    antialias: bool = False,
    align_corners: bool | None = None,
    fit: str = "stretch",
    pad_color: Sequence[float] | None = None,
    preserve_categorical: bool | None = None,
) -> dict[str, object]:
    edit: dict[str, object] = {
        "op": "resize",
        "width": _int(width, "resize width", minimum=1, maximum=MEDIA_MAX_DIMENSION),
        "height": _int(height, "resize height", minimum=1, maximum=MEDIA_MAX_DIMENSION),
        "method": method,
        "kernel": kernel,
        "antialias": _bool(antialias, "resize antialias"),
        "align_corners": (
            False
            if align_corners is None and kernel == "torch" and method in ("bilinear", "bicubic")
            else align_corners
        ),
        "fit": fit,
    }
    if pad_color is not None:
        edit["pad_color"] = list(pad_color)
    if preserve_categorical is not None:
        edit["preserve_categorical"] = _bool(preserve_categorical, "resize preserve_categorical")
    return edit


def select_range_edit(start: int, stop: int | None = None, step: int = 1) -> dict[str, object]:
    return {
        "op": "select_range",
        "start": _int(start, "select_range start", minimum=0),
        "stop": None if stop is None else _int(stop, "select_range stop", minimum=0),
        "step": _int(step, "select_range step", minimum=1),
    }


def reverse_edit() -> dict[str, object]:
    return {"op": "reverse"}


def repeat_edit(times: int, *, order: str = "whole_batch") -> dict[str, object]:
    if order not in REPEAT_ORDERS:
        raise ValueError(f"repeat order must be one of {sorted(REPEAT_ORDERS)}")
    return {
        "op": "repeat",
        "times": _int(times, "repeat times", minimum=1, maximum=MEDIA_MAX_BATCH),
        "order": order,
    }


# ---------------------------------------------------------------------------
# Strict validators (shared by IMAGE, MASK, VIDEO v2, and VIDEO v3)
# ---------------------------------------------------------------------------


def validate_crop(width: int, height: int, params: Mapping[str, object]) -> dict[str, int]:
    """Validate an exact, strictly bounded crop rectangle (no silent clamping)."""
    if set(params) - {"x", "y", "width", "height"}:
        raise ValueError("crop contains unknown fields")
    for field in ("x", "y", "width", "height"):
        if field not in params:
            raise ValueError(f"crop requires {field}")
    x = _int(params["x"], "crop x", minimum=0)
    y = _int(params["y"], "crop y", minimum=0)
    w = _int(params["width"], "crop width", minimum=1, maximum=MEDIA_MAX_DIMENSION)
    h = _int(params["height"], "crop height", minimum=1, maximum=MEDIA_MAX_DIMENSION)
    if x + w > width or y + h > height:
        raise ValueError(
            f"crop ({x}, {y}, {w}, {h}) exceeds current frame dimensions ({width}x{height})"
        )
    return {"x": x, "y": y, "width": w, "height": h}


def validate_flip(params: Mapping[str, object]) -> dict[str, bool]:
    """Validate horizontal/vertical mirror flags (shared with VIDEO v2/v3)."""
    if set(params) - {"horizontal", "vertical"}:
        raise ValueError("flip contains unknown fields")
    horizontal = _bool(params.get("horizontal", False), "flip horizontal")
    vertical = _bool(params.get("vertical", False), "flip vertical")
    return {"horizontal": horizontal, "vertical": vertical}


def validate_rotate_90(params: Mapping[str, object]) -> dict[str, int]:
    """Validate clockwise 90-degree quarter-turn count in {0, 1, 2, 3}."""
    if set(params) - {"clockwise"} or "clockwise" not in params:
        raise ValueError("rotate_90 requires only 'clockwise'")
    clockwise = _int(params["clockwise"], "rotate_90 clockwise", minimum=0, maximum=3)
    return {"clockwise": clockwise}


def rotate_90_dimensions(width: int, height: int, clockwise: int) -> tuple[int, int]:
    """Return (width, height) after ``clockwise`` 90-degree turns."""
    return (height, width) if clockwise % 2 == 1 else (width, height)


def validate_resize(
    width: int,
    height: int,
    params: Mapping[str, object],
    *,
    is_mask: bool = False,
    mask_interpretation: str = "soft",
) -> tuple[dict[str, object], str]:
    """Validate resize parameters and return ``(canonical_params, new_mask_interpretation)``."""
    allowed = {
        "width",
        "height",
        "method",
        "kernel",
        "antialias",
        "align_corners",
        "fit",
        "pad_color",
        "preserve_categorical",
    }
    if set(params) - allowed:
        raise ValueError("resize contains unknown fields")
    out_w = _int(params.get("width"), "resize width", minimum=1, maximum=MEDIA_MAX_DIMENSION)
    out_h = _int(params.get("height"), "resize height", minimum=1, maximum=MEDIA_MAX_DIMENSION)
    if "method" not in params:
        raise ValueError("resize requires an explicit method")
    method = params["method"]
    if not isinstance(method, str):
        raise ValueError("resize method must be a string")
    kernel = params.get("kernel", "torch")
    if not isinstance(kernel, str) or kernel not in RESIZE_KERNELS:
        raise ValueError(f"resize kernel must be one of {sorted(RESIZE_KERNELS)}")
    if is_mask and kernel != "torch":
        raise ValueError("MASK resize supports only the 'torch' kernel")
    valid_methods = TORCH_RESIZE_METHODS if kernel == "torch" else PYAV_RESIZE_METHODS
    if method not in valid_methods:
        raise ValueError(f"unsupported resize method '{method}' for kernel '{kernel}'")
    if kernel == "ffmpeg" and method != "bicubic":
        raise ValueError("ffmpeg resize requires method='bicubic'")
    antialias = _bool(params.get("antialias", False), "resize antialias")
    if antialias and (kernel != "torch" or method not in ("bilinear", "bicubic")):
        raise ValueError("antialias=True is only supported for torch bilinear/bicubic resize")
    align_corners = params.get("align_corners")
    if align_corners is not None:
        align_corners = _bool(align_corners, "resize align_corners")
        if kernel != "torch" or method not in ("bilinear", "bicubic"):
            raise ValueError("align_corners is only supported for torch bilinear/bicubic resize")
    elif kernel == "torch" and method in ("bilinear", "bicubic"):
        align_corners = False
    fit = params.get("fit", "stretch")
    if not isinstance(fit, str) or fit not in RESIZE_FITS:
        raise ValueError(f"resize fit must be one of {sorted(RESIZE_FITS)}")
    if kernel == "pyav" and fit != "stretch" and (out_w % 2 or out_h % 2):
        raise ValueError("pyav crop and pad resize dimensions must be even")
    if kernel == "ffmpeg" and fit == "pad":
        raise ValueError("ffmpeg resize supports stretch and crop fitting")
    # Ensure input dimensions are positive for aspect calculations.
    if width < 1 or height < 1:
        raise ValueError("cannot resize empty spatial dimensions")

    canonical: dict[str, object] = {
        "width": out_w,
        "height": out_h,
        "method": method,
        "kernel": kernel,
        "antialias": antialias,
        "align_corners": align_corners,
        "fit": fit,
    }
    if "pad_color" in params and params["pad_color"] is not None:
        if fit != "pad":
            raise ValueError("pad_color is only valid when fit='pad'")
        canonical["pad_color"] = _pad_color(params["pad_color"], is_mask=is_mask)
    elif fit == "pad":
        canonical["pad_color"] = [0.0] if is_mask else [0.0, 0.0, 0.0, 1.0]

    new_interpretation = mask_interpretation
    if "preserve_categorical" in params:
        if not is_mask:
            raise ValueError("preserve_categorical is only valid for MASK resize")
        preserve = _bool(params["preserve_categorical"], "resize preserve_categorical")
        if not preserve:
            canonical["preserve_categorical"] = False
            new_interpretation = "soft"
    if (
        is_mask
        and mask_interpretation == "categorical"
        and method not in ("nearest", "nearest-exact")
        and canonical.get("preserve_categorical", True) is not False
    ):
        raise ValueError(
            "categorical mask resize requires 'nearest' or 'nearest-exact' interpolation "
            "unless preserve_categorical=False is explicitly set"
        )
    return canonical, new_interpretation


def validate_select_range(
    batch: int | None, params: Mapping[str, object]
) -> tuple[dict[str, object], int]:
    """Validate batch range/stride selection with strict bounds (no silent clamping)."""
    if set(params) - {"start", "stop", "step"}:
        raise ValueError("select_range contains unknown fields")
    if "start" not in params:
        raise ValueError("select_range requires 'start'")
    start = _int(params["start"], "select_range start", minimum=0)
    raw_stop = params.get("stop")
    stop = None if raw_stop is None else _int(raw_stop, "select_range stop", minimum=0)
    step = _int(params.get("step", 1), "select_range step", minimum=1)
    if batch is None:
        raise ValueError("select_range requires a known batch length")
    if start > batch:
        raise ValueError(f"select_range start {start} exceeds batch length {batch}")
    if stop is not None and stop > batch:
        raise ValueError(f"select_range stop {stop} exceeds batch length {batch}")
    effective_stop = batch if stop is None else stop
    selected = len(range(start, effective_stop, step))
    return {"start": start, "stop": stop, "step": step}, selected


def validate_reverse(batch: int | None, params: Mapping[str, object]) -> dict[str, object]:
    if params:
        raise ValueError("reverse takes no parameters")
    if batch is None:
        raise ValueError("reverse requires a known batch length")
    return {}


def validate_repeat(
    batch: int | None, params: Mapping[str, object]
) -> tuple[dict[str, object], int]:
    if set(params) - {"times", "order"} or "times" not in params:
        raise ValueError("repeat requires 'times' and optional 'order'")
    if batch is None:
        raise ValueError("repeat requires a known batch length")
    times = _int(params["times"], "repeat times", minimum=1, maximum=MEDIA_MAX_BATCH)
    order = params.get("order", "whole_batch")
    if not isinstance(order, str) or order not in REPEAT_ORDERS:
        raise ValueError(f"repeat order must be one of {sorted(REPEAT_ORDERS)}")
    new_batch = batch * times
    if new_batch > MEDIA_MAX_BATCH:
        raise ValueError(f"repeat output batch {new_batch} exceeds limit {MEDIA_MAX_BATCH}")
    return {"times": times, "order": order}, new_batch


def validate_media_edit(
    raw: object,
    *,
    batch: int | None,
    height: int,
    width: int,
    is_mask: bool = False,
    mask_interpretation: str = "soft",
) -> tuple[dict[str, object], int | None, int, int, str]:
    """Validate one edit dict against the current logical shape."""
    edit = _mapping(raw, "media edit")
    op = edit.get("op")
    if not isinstance(op, str) or op not in MEDIA_EDIT_OPS:
        raise ValueError(f"unsupported media edit op: {op!r}")
    params = {k: v for k, v in edit.items() if k != "op"}

    if op == "crop":
        validated = validate_crop(width, height, params)
        return (
            {"op": "crop", **validated},
            batch,
            validated["height"],
            validated["width"],
            mask_interpretation,
        )
    if op == "flip":
        validated_flip = validate_flip(params)
        return {"op": "flip", **validated_flip}, batch, height, width, mask_interpretation
    if op == "rotate_90":
        validated_rot = validate_rotate_90(params)
        new_w, new_h = rotate_90_dimensions(width, height, validated_rot["clockwise"])
        return {"op": "rotate_90", **validated_rot}, batch, new_h, new_w, mask_interpretation
    if op == "resize":
        validated_resize, new_interp = validate_resize(
            width,
            height,
            params,
            is_mask=is_mask,
            mask_interpretation=mask_interpretation,
        )
        return (
            {"op": "resize", **validated_resize},
            batch,
            cast(int, validated_resize["height"]),
            cast(int, validated_resize["width"]),
            new_interp,
        )
    if op == "select_range":
        validated_sel, new_batch = validate_select_range(batch, params)
        return (
            {"op": "select_range", **validated_sel},
            new_batch,
            height,
            width,
            mask_interpretation,
        )
    if op == "reverse":
        validate_reverse(batch, params)
        return {"op": "reverse"}, batch, height, width, mask_interpretation
    # op == "repeat"
    validated_rep, new_batch = validate_repeat(batch, params)
    return {"op": "repeat", **validated_rep}, new_batch, height, width, mask_interpretation


# ---------------------------------------------------------------------------
# Metadata folding and index mapping (never touches pixels)
# ---------------------------------------------------------------------------


def effective_media_facts(
    *,
    batch: int | None,
    height: int,
    width: int,
    channels: int | None,
    edits: Sequence[object],
    is_mask: bool = False,
    mask_interpretation: str = "soft",
    storage_dtype: str = "fp32",
) -> dict[str, object]:
    """Fold an ordered edit list over logical geometry/batch without reading pixels."""
    if not isinstance(edits, (list, tuple)):
        raise ValueError("media edits must be a sequence")
    if len(edits) > MEDIA_EDIT_LIMIT:
        raise ValueError(f"media edits exceed limit of {MEDIA_EDIT_LIMIT} operations")
    if batch is not None:
        _int(batch, "media batch", minimum=0, maximum=MEDIA_MAX_BATCH)
    _int(height, "media height", minimum=1, maximum=MEDIA_MAX_DIMENSION)
    _int(width, "media width", minimum=1, maximum=MEDIA_MAX_DIMENSION)
    if is_mask:
        if channels is not None:
            raise ValueError("MASK facts must not specify image channels")
        if mask_interpretation not in MASK_INTERPRETATIONS:
            raise ValueError(f"invalid mask interpretation: {mask_interpretation!r}")
    else:
        if channels is None or _int(channels, "media channels", minimum=1) not in (1, 2, 3, 4):
            raise ValueError("IMAGE channels must be in {1, 2, 3, 4}")

    cur_batch = batch
    cur_h = height
    cur_w = width
    cur_interp = mask_interpretation
    effective_storage = storage_dtype
    max_stage_frame_pixels = cur_h * cur_w
    if cur_batch is not None and cur_batch * cur_h * cur_w > MEDIA_MAX_TOTAL_PIXELS:
        raise ValueError(
            f"media pixel count {cur_batch * cur_h * cur_w} exceeds limit {MEDIA_MAX_TOTAL_PIXELS}"
        )

    canonical_edits: list[dict[str, object]] = []
    for raw in edits:
        canonical, cur_batch, cur_h, cur_w, cur_interp = validate_media_edit(
            raw,
            batch=cur_batch,
            height=cur_h,
            width=cur_w,
            is_mask=is_mask,
            mask_interpretation=cur_interp,
        )
        canonical_edits.append(canonical)
        frame_pixels = cur_h * cur_w
        if frame_pixels > max_stage_frame_pixels:
            max_stage_frame_pixels = frame_pixels
        if cur_batch is not None and cur_batch * frame_pixels > MEDIA_MAX_TOTAL_PIXELS:
            raise ValueError(
                f"media edit output pixel count {cur_batch * frame_pixels} "
                f"exceeds limit {MEDIA_MAX_TOTAL_PIXELS}"
            )
        if canonical["op"] == "resize":
            if canonical["kernel"] in ("torch", "ffmpeg"):
                effective_storage = "fp32"
            elif effective_storage not in ("uint8", "uint16"):
                effective_storage = "fp32"

    shape: tuple[int | None, ...] = (
        (cur_batch, cur_h, cur_w) if is_mask else (cur_batch, cur_h, cur_w, channels)
    )
    return {
        "batch": cur_batch,
        "height": cur_h,
        "width": cur_w,
        "channels": channels,
        "shape": shape,
        "effective_storage_dtype": effective_storage,
        "mask_interpretation": cur_interp if is_mask else None,
        "max_stage_frame_pixels": max_stage_frame_pixels,
        "canonical_edits": tuple(canonical_edits),
    }


def map_output_indices(
    source_batch: int,
    edits: Sequence[Mapping[str, object]],
    start: int,
    count: int,
) -> list[int]:
    """Map output frame indices ``[start, start + count)`` back to source frame indices.

    Only batch-index operations (``select_range``, ``reverse``, ``repeat``) affect
    the mapping; spatial operations act independently per frame.
    """
    _int(source_batch, "source_batch", minimum=0, maximum=MEDIA_MAX_BATCH)
    _int(start, "window start", minimum=0)
    _int(count, "window count", minimum=0)

    # Forward pass to record the batch size before each batch-index operation.
    stages: list[tuple[Mapping[str, object], int]] = []
    cur = source_batch
    for edit in edits:
        op = edit["op"]
        if op == "select_range":
            stages.append((edit, cur))
            raw_stop = cast("int | None", edit.get("stop"))
            eff_stop = cur if raw_stop is None else raw_stop
            cur = len(range(cast(int, edit["start"]), eff_stop, cast(int, edit.get("step", 1))))
        elif op == "reverse":
            stages.append((edit, cur))
        elif op == "repeat":
            stages.append((edit, cur))
            cur = cur * cast(int, edit["times"])

    if start + count > cur:
        raise ValueError(f"window [{start}, {start + count}) exceeds effective batch length {cur}")
    if count == 0:
        return []

    indices = list(range(start, start + count))
    for edit, prev_batch in reversed(stages):
        op = edit["op"]
        if op == "select_range":
            sel_start = cast(int, edit["start"])
            sel_step = cast(int, edit.get("step", 1))
            indices = [sel_start + idx * sel_step for idx in indices]
        elif op == "reverse":
            indices = [prev_batch - 1 - idx for idx in indices]
        elif op == "repeat":
            times = cast(int, edit["times"])
            order = cast(str, edit.get("order", "whole_batch"))
            if order == "whole_batch":
                indices = [idx % prev_batch for idx in indices]
            else:
                indices = [idx // times for idx in indices]
    return indices


# ---------------------------------------------------------------------------
# Exact numerical pixel kernels
# ---------------------------------------------------------------------------


def _numpy() -> Any:
    return importlib.import_module("numpy")


def apply_crop_array(
    frames: Any,
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    batched: bool = True,
) -> Any:
    """Slice ``[B, H, W, ...]`` (or single ``[H, W, ...]`` when ``batched=False``)."""
    if batched:
        return frames[:, y : y + height, x : x + width]
    return frames[y : y + height, x : x + width]


def apply_flip_array(
    frames: Any,
    horizontal: bool = False,
    vertical: bool = False,
    *,
    batched: bool = True,
) -> Any:
    """Exact horizontal/vertical mirror without interpolation or dtype change."""
    np = _numpy()
    result = frames
    h_axis, w_axis = (1, 2) if batched else (0, 1)
    if vertical:
        result = np.flip(result, axis=h_axis)
    if horizontal:
        result = np.flip(result, axis=w_axis)
    return result


def apply_rotate_90_array(
    frames: Any,
    clockwise: int,
    *,
    batched: bool = True,
) -> Any:
    """Exact clockwise quarter-turn permutation matching Transform's convention."""
    turns = clockwise % 4
    if turns == 0:
        return frames
    np = _numpy()
    axes = (1, 2) if batched else (0, 1)
    # numpy.rot90 uses positive k for counterclockwise, so -turns is clockwise.
    return np.rot90(frames, k=-turns, axes=axes)


def _center_crop_torch(tensor: Any, width: int, height: int) -> Any:
    old_width = int(tensor.shape[-1])
    old_height = int(tensor.shape[-2])
    old_aspect = old_width / old_height
    new_aspect = width / height
    x = 0
    y = 0
    if old_aspect > new_aspect:
        x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
    elif old_aspect < new_aspect:
        y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
    return tensor.narrow(-2, y, old_height - y * 2).narrow(-1, x, old_width - x * 2)


def _lanczos_numpy(frames_bhwc: Any, width: int, height: int, *, is_mask: bool) -> Any:
    """PIL uint8 Lanczos matching ``dinkster_inference.utils.lanczos`` bit-for-bit."""
    np = _numpy()
    pil_image = importlib.import_module("PIL.Image")
    out_frames: list[Any] = []
    for frame in frames_bhwc:
        if is_mask:
            u8 = np.clip(255.0 * frame, 0.0, 255.0).astype(np.uint8)
            resized = pil_image.fromarray(u8).resize(
                (width, height), resample=pil_image.Resampling.LANCZOS
            )
            out_frames.append(np.array(resized).astype(np.float32) / 255.0)
        else:
            single_channel = frame.ndim == 3 and frame.shape[2] == 1
            src = frame[:, :, 0] if single_channel else frame
            u8 = np.clip(255.0 * src, 0.0, 255.0).astype(np.uint8)
            resized = pil_image.fromarray(u8).resize(
                (width, height), resample=pil_image.Resampling.LANCZOS
            )
            arr = np.array(resized).astype(np.float32) / 255.0
            if single_channel:
                arr = arr[:, :, None]
            out_frames.append(arr)
    return np.stack(out_frames, axis=0)


def _bislerp_torch(samples: Any, width: int, height: int) -> Any:
    """Normalized spherical interpolation matching ``dinkster_inference.utils.bislerp``."""
    try:
        utils = importlib.import_module("dinkster_inference.utils")
        return cast(Any, utils).bislerp(samples, width, height)
    except ImportError:
        pass
    torch = importlib.import_module("torch")

    def slerp(b1: Any, b2: Any, r: Any) -> Any:
        c = b1.shape[-1]
        b1_norms = torch.norm(b1, dim=-1, keepdim=True)
        b2_norms = torch.norm(b2, dim=-1, keepdim=True)
        b1_norm = b1 / b1_norms
        b2_norm = b2 / b2_norms
        b1_norm[b1_norms.expand(-1, c) == 0.0] = 0.0
        b2_norm[b2_norms.expand(-1, c) == 0.0] = 0.0
        dot = (b1_norm * b2_norm).sum(1)
        omega = torch.acos(dot)
        so = torch.sin(omega)
        res = (torch.sin((1.0 - r.squeeze(1)) * omega) / so).unsqueeze(1) * b1_norm + (
            torch.sin(r.squeeze(1) * omega) / so
        ).unsqueeze(1) * b2_norm
        res *= (b1_norms * (1.0 - r) + b2_norms * r).expand(-1, c)
        res[dot > 1 - 1e-5] = b1[dot > 1 - 1e-5]
        res[dot < 1e-5 - 1] = (b1 * (1.0 - r) + b2 * r)[dot < 1e-5 - 1]
        return res

    def gen_data(length_old: int, length_new: int, device: Any) -> tuple[Any, Any, Any]:
        c1 = torch.arange(length_old, dtype=torch.float32, device=device).reshape((1, 1, 1, -1))
        c1 = torch.nn.functional.interpolate(c1, size=(1, length_new), mode="bilinear")
        ratios = c1 - c1.floor()
        c1 = c1.to(torch.int64)
        c2 = torch.arange(length_old, dtype=torch.float32, device=device).reshape((1, 1, 1, -1)) + 1
        c2[:, :, :, -1] -= 1
        c2 = torch.nn.functional.interpolate(c2, size=(1, length_new), mode="bilinear")
        c2 = c2.to(torch.int64)
        return ratios, c1, c2

    orig_dtype = samples.dtype
    samples = samples.float()
    n, c, h, w = samples.shape
    ratios, c1, c2 = gen_data(w, width, samples.device)
    c1 = c1.expand((n, c, h, -1))
    c2 = c2.expand((n, c, h, -1))
    ratios = ratios.expand((n, 1, h, -1))
    p1 = samples.gather(-1, c1).movedim(1, -1).reshape((-1, c))
    p2 = samples.gather(-1, c2).movedim(1, -1).reshape((-1, c))
    result = slerp(p1, p2, ratios.movedim(1, -1).reshape((-1, 1)))
    result = result.reshape(n, h, width, c).movedim(-1, 1)

    ratios, c1, c2 = gen_data(h, height, samples.device)
    c1 = c1.reshape((1, 1, -1, 1)).expand((n, c, -1, width))
    c2 = c2.reshape((1, 1, -1, 1)).expand((n, c, -1, width))
    ratios = ratios.reshape((1, 1, -1, 1)).expand((n, 1, -1, width))
    p1 = result.gather(-2, c1).movedim(1, -1).reshape((-1, c))
    p2 = result.gather(-2, c2).movedim(1, -1).reshape((-1, c))
    result = slerp(p1, p2, ratios.movedim(1, -1).reshape((-1, 1)))
    result = result.reshape(n, height, width, c).movedim(-1, 1)
    return result.to(orig_dtype)


class FFmpegFrameResize:
    """Reuse a crop/scale graph on original-format frames, producing 16-bit RGBA."""

    def __init__(self, params: Mapping[str, object], *, rotation: int = 0) -> None:
        self._params = dict(params)
        self._rotation = rotation
        self._graph: Any = None
        self._signature: tuple[object, ...] | None = None

    def apply(self, frame: Any) -> Any:
        signature = (frame.width, frame.height, frame.format.name, frame.time_base)
        if self._signature != signature:
            av = importlib.import_module("av")
            graph = av.filter.Graph()
            previous = graph.add_buffer(template=frame)
            rotations = {90: ("cclock",), 180: ("clock", "clock"), 270: ("clock",)}
            for direction in rotations.get(self._rotation % 360, ()):
                rotated = graph.add("transpose", direction)
                previous.link_to(rotated)
                previous = rotated
            width, height = self._params["width"], self._params["height"]
            if self._params.get("fit", "stretch") == "crop":
                aspect = cast(int, width) / cast(int, height)
                crop = graph.add(
                    "crop",
                    f"w=if(gt({aspect},a),iw,ih*{aspect}):h=if(gt({aspect},a),iw/{aspect},ih)",
                )
                previous.link_to(crop)
                previous = crop
            scale = graph.add("scale", f"w={width}:h={height}:flags=bicubic")
            previous.link_to(scale)
            output_format = graph.add("format", "pix_fmts=rgba64le")
            scale.link_to(output_format)
            output_format.link_to(graph.add("buffersink"))
            graph.configure()
            self._graph = graph
            self._signature = signature
        self._graph.push(frame)
        return self._graph.pull()

    def apply_array(self, array: Any) -> Any:
        np = _numpy()
        av = importlib.import_module("av")
        from .storage import image_input

        channels = int(array.shape[-1])
        alpha = channels in (2, 4)
        if array.dtype == np.uint8:
            fmt = "rgba" if alpha else "rgb24"
        elif array.dtype == np.uint16:
            fmt = "rgba64le" if alpha else "rgb48le"
        else:
            fmt = "gbrapf32le" if alpha else "gbrpf32le"
            array = np.asarray(image_input(array), dtype=np.float32)
        if channels == 1:
            array = np.repeat(array, 3, axis=-1)
        elif channels == 2:
            array = np.concatenate(
                (np.repeat(array[..., :1], 3, axis=-1), array[..., 1:2]), axis=-1
            )
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(array), format=fmt)
        frame.time_base = Fraction(1)
        pixels = self.apply(frame).to_ndarray()
        if channels == 2:
            pixels = np.concatenate((pixels[..., :1], pixels[..., 3:4]), axis=-1)
        else:
            pixels = pixels[..., :channels]
        return np.ascontiguousarray(pixels.astype(np.float32) / 65535.0)


def _apply_resize_ffmpeg(frames: Any, params: Mapping[str, object]) -> Any:
    np = _numpy()
    resizer = FFmpegFrameResize(params)
    return np.ascontiguousarray(np.stack([resizer.apply_array(frame) for frame in frames]))


def _apply_resize_pyav(
    frames: Any,
    params: Mapping[str, object],
    *,
    premultiplied: bool = False,
) -> Any:
    """PyAV swscale resize matching ``dinkster_video_runtime._transform``."""
    np = _numpy()
    av = importlib.import_module("av")
    from .video_edits import scale_geometry

    out_w = cast(int, params["width"])
    out_h = cast(int, params["height"])
    fit = cast(str, params.get("fit", "stretch"))
    method = cast(str, params["method"])
    pad_color = cast("list[float] | None", params.get("pad_color"))
    in_h, in_w = int(frames.shape[1]), int(frames.shape[2])
    channels = int(frames.shape[3])

    scale_params: dict[str, object] = {
        "width": out_w,
        "height": out_h,
        "fit": fit,
        "interpolation": method,
    }
    if pad_color is not None:
        scale_params["pad_color"] = pad_color
    resized_w, resized_h, off_x, off_y, final_w, final_h = scale_geometry(in_w, in_h, scale_params)
    interp = {
        "nearest": "POINT",
        "bilinear": "BILINEAR",
        "area": "AREA",
        "bicubic": "BICUBIC",
        "lanczos": "LANCZOS",
    }[method]

    is_u16 = frames.dtype == np.uint16
    is_u8 = frames.dtype == np.uint8
    depth = 16 if is_u16 else 8
    has_alpha = channels in (2, 4)
    fmt = (
        ("rgba64le" if has_alpha else "rgb48le")
        if depth > 8
        else ("rgba" if has_alpha else "rgb24")
    )

    results: list[Any] = []
    for frame in frames:
        arr = frame
        if not (is_u8 or is_u16):
            scale_max = 65535.0 if depth > 8 else 255.0
            arr = np.rint(np.clip(arr.astype(np.float32), 0.0, 1.0) * scale_max).astype(
                np.uint16 if depth > 8 else np.uint8
            )
        if channels == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif channels == 2:
            arr = np.concatenate((np.repeat(arr[..., :1], 3, axis=-1), arr[..., 1:2]), axis=-1)
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format=fmt)
        reformatted = vf.reformat(width=resized_w, height=resized_h, interpolation=interp)
        out = reformatted.to_ndarray(format=fmt)
        if fit == "crop":
            out = out[off_y : off_y + final_h, off_x : off_x + final_w]
        elif fit == "pad":
            color = list(pad_color or [0.0, 0.0, 0.0, 1.0])
            if len(color) == 3:
                color.append(1.0)
            if premultiplied and out.shape[-1] == 4:
                color[:3] = [sample * color[3] for sample in color[:3]]
            padded = np.empty((final_h, final_w, out.shape[-1]), dtype=out.dtype)
            padded[:] = np.rint(np.asarray(color[: out.shape[-1]]) * np.iinfo(out.dtype).max)
            padded[off_y : off_y + resized_h, off_x : off_x + resized_w] = out
            out = padded
        if channels == 1:
            out = out[..., :1]
        elif channels == 2:
            out = np.concatenate((out[..., :1], out[..., 3:4]), axis=-1)
        if not (is_u8 or is_u16):
            out = out.astype(np.float32) / (65535.0 if depth > 8 else 255.0)
        results.append(out)
    return np.ascontiguousarray(np.stack(results, axis=0))


def apply_resize_array(
    frames: Any,
    params: Mapping[str, object],
    *,
    is_mask: bool = False,
    premultiplied: bool = False,
) -> Any:
    """Apply one validated resize operation to a batched ``[B, H, W, C]`` or ``[B, H, W]`` array."""
    np = _numpy()
    out_w = cast(int, params["width"])
    out_h = cast(int, params["height"])
    method = cast(str, params["method"])
    kernel = cast(str, params.get("kernel", "torch"))
    antialias = cast(bool, params.get("antialias", False))
    align_corners = cast("bool | None", params.get("align_corners"))
    fit = cast(str, params.get("fit", "stretch"))
    pad_color = cast("list[float] | None", params.get("pad_color"))

    batch = int(frames.shape[0])
    if batch == 0:
        out_shape = (0, out_h, out_w) if is_mask else (0, out_h, out_w, int(frames.shape[3]))
        out_dtype = (
            frames.dtype
            if kernel == "pyav" and frames.dtype in (np.uint8, np.uint16)
            else np.float32
        )
        return np.empty(out_shape, dtype=out_dtype)

    if kernel == "pyav":
        return _apply_resize_pyav(frames, params, premultiplied=premultiplied)
    if kernel == "ffmpeg":
        return _apply_resize_ffmpeg(frames, params)

    # kernel == "torch": normalize to float32 without early quantization.
    from .storage import image_input

    arr = np.ascontiguousarray(np.asarray(image_input(frames), dtype=np.float32))
    in_h, in_w = int(arr.shape[1]), int(arr.shape[2])

    target_w, target_h = out_w, out_h
    if fit == "pad":
        ratio = min(Fraction(out_w, in_w), Fraction(out_h, in_h))
        target_w = max(1, min(out_w, round(in_w * ratio)))
        target_h = max(1, min(out_h, round(in_h * ratio)))

    if method == "lanczos":
        src = arr
        if fit == "crop":
            old_aspect = in_w / in_h
            new_aspect = out_w / out_h
            x = y = 0
            if old_aspect > new_aspect:
                x = round((in_w - in_w * (new_aspect / old_aspect)) / 2)
            elif old_aspect < new_aspect:
                y = round((in_h - in_h * (old_aspect / new_aspect)) / 2)
            src = src[:, y : in_h - y, x : in_w - x]
        resized = _lanczos_numpy(src, target_w, target_h, is_mask=is_mask)
    else:
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise RuntimeError(
                f"resize with kernel='torch' and method='{method}' "
                "requires torch in this interpreter"
            ) from exc

        if is_mask:
            tensor = torch.from_numpy(arr).unsqueeze(1)  # [B, 1, H, W]
        else:
            tensor = torch.from_numpy(arr).movedim(-1, 1)  # [B, C, H, W]

        if fit == "crop":
            tensor = _center_crop_torch(tensor, out_w, out_h)

        if method == "bislerp":
            out_t = _bislerp_torch(tensor, target_w, target_h)
        else:
            kwargs: dict[str, object] = {"size": (target_h, target_w), "mode": method}
            if method in ("bilinear", "bicubic"):
                kwargs["align_corners"] = False if align_corners is None else align_corners
                if antialias:
                    kwargs["antialias"] = True
            out_t = torch.nn.functional.interpolate(tensor, **kwargs)

        if is_mask:
            resized = np.ascontiguousarray(out_t.squeeze(1).numpy())
        else:
            resized = np.ascontiguousarray(out_t.movedim(1, -1).numpy())

    if fit != "pad":
        return resized

    off_y = (out_h - target_h) // 2
    off_x = (out_w - target_w) // 2
    if is_mask:
        fill = float(pad_color[0]) if pad_color else 0.0
        padded = np.full((batch, out_h, out_w), fill, dtype=np.float32)
        padded[:, off_y : off_y + target_h, off_x : off_x + target_w] = resized
        return padded
    channels = int(resized.shape[3])
    color = list(pad_color or [0.0, 0.0, 0.0, 1.0])
    if len(color) == 3:
        color.append(1.0)
    if premultiplied and channels in (2, 4):
        color[:3] = [sample * color[3] for sample in color[:3]]
    fill_channels = [color[0], color[3]] if channels == 2 else color[:channels]
    padded = np.empty((batch, out_h, out_w, channels), dtype=np.float32)
    padded[:] = np.asarray(fill_channels, dtype=np.float32)
    padded[:, off_y : off_y + target_h, off_x : off_x + target_w, :] = resized
    return padded


def apply_spatial_edits(
    frames: Any,
    edits: Sequence[Mapping[str, object]],
    *,
    is_mask: bool = False,
    premultiplied: bool = False,
) -> Any:
    """Apply spatial edits strictly in recorded order to batched ``frames``."""
    result = frames
    for edit in edits:
        op = edit["op"]
        if op == "crop":
            result = apply_crop_array(
                result,
                cast(int, edit["x"]),
                cast(int, edit["y"]),
                cast(int, edit["width"]),
                cast(int, edit["height"]),
                batched=True,
            )
        elif op == "flip":
            result = apply_flip_array(
                result,
                horizontal=cast(bool, edit["horizontal"]),
                vertical=cast(bool, edit["vertical"]),
                batched=True,
            )
        elif op == "rotate_90":
            result = apply_rotate_90_array(result, cast(int, edit["clockwise"]), batched=True)
        elif op == "resize":
            result = apply_resize_array(result, edit, is_mask=is_mask, premultiplied=premultiplied)
    return result


def apply_media_edits_eager(
    frames: Any,
    edits: Sequence[Mapping[str, object]],
    *,
    is_mask: bool = False,
    mask_interpretation: str = "soft",
    premultiplied: bool = False,
    normalize: bool = True,
) -> Any:
    """Reference eager evaluator: executes every edit sequentially in recorded order."""
    np = _numpy()
    from .image_codec import copy_media_semantics
    from .storage import image_input, storage_array

    arr = storage_array(frames)
    if is_mask:
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3:
            raise ValueError(f"MASK array must be 2D or 3D, got shape {tuple(arr.shape)}")
        batch, height, width = (int(n) for n in arr.shape)
        channels = None
    else:
        if arr.ndim == 3:
            arr = arr[None, :, :, :]
        if arr.ndim != 4:
            raise ValueError(f"IMAGE array must be 3D or 4D, got shape {tuple(arr.shape)}")
        batch, height, width, channels = (int(n) for n in arr.shape)

    facts = effective_media_facts(
        batch=batch,
        height=height,
        width=width,
        channels=channels,
        edits=edits,
        is_mask=is_mask,
        mask_interpretation=mask_interpretation,
    )
    canonical_edits = cast("tuple[Mapping[str, object], ...]", facts["canonical_edits"])
    has_torch_resize = any(
        e["op"] == "resize" and e.get("kernel", "torch") == "torch" for e in canonical_edits
    )
    if is_mask and has_torch_resize:
        result = np.asarray(image_input(copy_media_semantics(frames, arr)), dtype=np.float32)
    else:
        result = arr
    for edit in canonical_edits:
        op = edit["op"]
        if op == "crop":
            result = apply_crop_array(
                result,
                cast(int, edit["x"]),
                cast(int, edit["y"]),
                cast(int, edit["width"]),
                cast(int, edit["height"]),
                batched=True,
            )
        elif op == "flip":
            result = apply_flip_array(
                result,
                horizontal=cast(bool, edit["horizontal"]),
                vertical=cast(bool, edit["vertical"]),
                batched=True,
            )
        elif op == "rotate_90":
            result = apply_rotate_90_array(result, cast(int, edit["clockwise"]), batched=True)
        elif op == "resize":
            result = apply_resize_array(result, edit, is_mask=is_mask, premultiplied=premultiplied)
        elif op == "select_range":
            start = cast(int, edit["start"])
            stop = cast("int | None", edit["stop"])
            step = cast(int, edit["step"])
            result = result[start:stop:step]
        elif op == "reverse":
            result = result[::-1]
        elif op == "repeat":
            times = cast(int, edit["times"])
            order = cast(str, edit["order"])
            if order == "whole_batch":
                reps = (times, 1, 1) if is_mask else (times, 1, 1, 1)
                result = np.tile(result, reps)
            else:
                result = np.repeat(result, times, axis=0)
    if normalize and result.dtype != np.float32:
        result = np.asarray(image_input(copy_media_semantics(frames, result)), dtype=np.float32)
    return np.ascontiguousarray(result).copy()
