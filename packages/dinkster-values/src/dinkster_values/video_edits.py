"""Pure VIDEO edit arithmetic in presentation time and display pixels."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import cast

from .builtin_types import VIDEO_EDIT_TYPE
from .limits import MEDIA_MAX_BATCH
from .media_edits import rotate_90_dimensions, validate_flip, validate_resize, validate_rotate_90
from .registry import TypeRegistry

VIDEO_TREE_CLIP_LIMIT = 256
VIDEO_TEMPORAL_OPS = frozenset(
    {"select_range", "reverse", "repeat", "resample_fps", "reinterpret_fps"}
)


def register_video_edit_type(registry: TypeRegistry) -> None:
    """Retain the shared VIDEO_EDIT JSON wire format and first registration."""
    if VIDEO_EDIT_TYPE not in registry:
        registry.register(
            VIDEO_EDIT_TYPE,
            encode=lambda obj: json.dumps(obj, sort_keys=True, allow_nan=False).encode(),
            decode=json.loads,
        )


def seconds(value: object, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise ValueError(f"{name} must be finite seconds")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite seconds")
        return Fraction(str(value))
    return Fraction(value)


def integer(value: object, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str) for key in cast("Mapping[object, object]", value)
    ):
        raise ValueError(f"{name} must be an object with string keys")
    return cast("Mapping[str, object]", value)


def trim_window(
    current_duration: Fraction | None,
    start_time: object,
    duration: object,
    strict_duration: object = False,
    *,
    check_bounds: bool = True,
) -> tuple[Fraction, Fraction | None]:
    """Resolve a trim against the current clip, never against discarded frames."""
    start = seconds(start_time, "start_time")
    length = seconds(duration, "duration")
    if length < 0:
        raise ValueError("duration must be nonnegative")
    if not isinstance(strict_duration, bool):
        raise ValueError("strict_duration must be a boolean")
    if current_duration is None:
        if start < 0 or strict_duration:
            raise ValueError("end-relative or strict trim requires a known duration")
        # A bound on an unknown clip is not evidence that the clip reaches it.
        return start, None
    if start < 0:
        start = max(Fraction(0), current_duration + start)
    available = max(Fraction(0), current_duration - start)
    if check_bounds and strict_duration and length > available:
        raise ValueError(f"requested duration {length} exceeds available duration {available}")
    selected = min(length, available) if length else available
    if check_bounds and selected <= 0:
        raise ValueError("video trim contains no frames")
    return start, selected


def crop_rectangle(
    width: int, height: int, crop: Mapping[str, object]
) -> tuple[int, int, int, int]:
    """Normalize ComfyUI VIDEO_EDIT pixels after display rotation."""
    if set(crop) - {"x", "y", "width", "height"}:
        raise ValueError("crop contains unknown fields")
    x = integer(crop.get("x", 0), "crop x")
    y = integer(crop.get("y", 0), "crop y")
    w = integer(crop.get("width", 0), "crop width")
    h = integer(crop.get("height", 0), "crop height")
    full = (0, 0, width, height)
    if w <= 0 or h <= 0:
        return full
    x = min(max(x, 0), width - 1) // 2 * 2
    y = min(max(y, 0), height - 1) // 2 * 2
    w = min(w, width - x)
    h = min(h, height - y)
    if (x, y, w, h) == full:
        return full
    w = w // 2 * 2
    h = h // 2 * 2
    return (x, y, w, h) if w and h else full


def scale_geometry(
    width: int, height: int, scale: Mapping[str, object]
) -> tuple[int, int, int, int, int, int]:
    """Return resized size, centered offset, and final size for one scale."""
    if set(scale) - {"width", "height", "fit", "interpolation", "pad_color"}:
        raise ValueError("scale contains unknown fields")
    out_w = integer(scale.get("width"), "scale width", 1)
    out_h = integer(scale.get("height"), "scale height", 1)
    fit = scale.get("fit", "stretch")
    if fit not in ("stretch", "crop", "pad"):
        raise ValueError("scale fit must be stretch, crop, or pad")
    if fit != "stretch" and (out_w % 2 or out_h % 2):
        raise ValueError("crop and pad scale dimensions must be even")
    if scale.get("interpolation", "bilinear") not in (
        "nearest",
        "bilinear",
        "area",
        "bicubic",
        "lanczos",
    ):
        raise ValueError("unsupported scale interpolation")
    color = scale.get("pad_color", [0, 0, 0, 1])
    if not isinstance(color, (list, tuple)):
        raise ValueError("pad_color requires three or four samples")
    samples = cast("list[object] | tuple[object, ...]", color)
    if len(samples) not in (3, 4):
        raise ValueError("pad_color requires three or four samples")
    for sample in samples:
        if not 0 <= seconds(sample, "pad_color sample") <= 1:
            raise ValueError("pad_color samples must be in [0, 1]")
    if fit == "stretch":
        return out_w, out_h, 0, 0, out_w, out_h
    ratios = Fraction(out_w, width), Fraction(out_h, height)
    ratio = max(ratios) if fit == "crop" else min(ratios)
    rounding = math.ceil if fit == "crop" else math.floor
    resized_w = max(2, rounding(width * ratio / 2) * 2)
    resized_h = max(2, rounding(height * ratio / 2) * 2)
    return (
        resized_w,
        resized_h,
        abs(out_w - resized_w) // 2,
        abs(out_h - resized_h) // 2,
        out_w,
        out_h,
    )


def frame_window(
    count: int, rate: Fraction, params: Mapping[str, object]
) -> tuple[Sequence[int], Fraction, Fraction, Fraction]:
    """Select source frame indices and their presentation rate without decoding."""
    if set(params) - {"start_frame", "frame_count", "fps", "pick"}:
        raise ValueError("frames contains unknown fields")
    target = seconds(params.get("fps", 0), "fps")
    if target < 0:
        raise ValueError("fps must be nonnegative")
    target = target or rate
    available = math.ceil(Fraction(count) * target / rate)
    start = integer(params.get("start_frame", 0), "start frame", 0)
    requested = integer(params.get("frame_count", 0), "frame count", 0)
    length = min(requested or available, available - start)
    if length <= 0:
        raise ValueError("video window contains no frames")
    pick = mapping(params.get("pick", {"kind": "every-nth", "nth": 1}), "pick")
    kind = pick.get("kind", "every-nth")
    if kind == "every-nth":
        if set(pick) - {"kind", "nth"}:
            raise ValueError("every nth contains unknown fields")
        nth = integer(pick.get("nth", 1), "nth", 1)
        indices: Sequence[int] = range(0, length, nth)
        selected_rate = target / nth
    elif kind in ("evenly-spaced", "random"):
        if set(pick) - ({"kind", "count", "seed"} if kind == "random" else {"kind", "count"}):
            raise ValueError("pick contains unknown fields")
        size = min(integer(pick.get("count", 1), "pick count", 1), length)
        if kind == "evenly-spaced":
            indices = [
                round(i * (length - 1) / (size - 1)) if size > 1 else length // 2
                for i in range(size)
            ]
        else:
            import numpy as np

            seed = integer(pick.get("seed", 0), "seed", 0) % (2**32 - 1)
            indices = sorted(
                np.random.RandomState(seed).choice(length, size=size, replace=False).tolist()
            )
        selected_rate = target * size / length
    else:
        raise ValueError("pick must be every-nth, evenly-spaced or random")
    source_indices = [min(count - 1, math.floor((start + i) * rate / target)) for i in indices]
    return source_indices, selected_rate, Fraction(start) / target, Fraction(length) / target


def _audio_policy(raw: object, *, field: str, allowed: tuple[str, ...], default: str) -> str:
    value = default if raw is None else raw
    if not isinstance(value, str) or value not in allowed:
        opts = ", ".join(repr(a) for a in allowed)
        raise ValueError(f"{field} must be one of {opts}; got {value!r}")
    return value


def validate_video_select_range(
    params: Mapping[str, object], *, frame_count: int | None = None
) -> dict[str, object]:
    """Validate and canonicalize a VIDEO select_range edit."""
    if set(params) - {"start", "stop", "step", "timing", "audio"}:
        raise ValueError("select_range contains unknown fields")
    start = integer(params.get("start", 0), "select_range start", 0)
    raw_stop = params.get("stop")
    stop = None if raw_stop is None else integer(raw_stop, "select_range stop", 0)
    step = integer(params.get("step", 1), "select_range step", 1)
    timing = params.get("timing", "preserve")
    if not isinstance(timing, str) or timing not in ("preserve", "pack"):
        raise ValueError(f"select_range timing must be 'preserve' or 'pack'; got {timing!r}")
    if timing == "pack":
        audio = _audio_policy(
            params.get("audio"),
            field="select_range audio (timing='pack')",
            allowed=("drop",),
            default="drop",
        )
    else:
        audio = _audio_policy(
            params.get("audio"),
            field="select_range audio",
            allowed=("follow", "drop"),
            default="follow",
        )
    if frame_count is not None:
        if start > frame_count:
            raise ValueError(
                f"select_range start={start} is outside allowed range [0, {frame_count}]"
            )
        if stop is not None and stop > frame_count:
            raise ValueError(
                f"select_range stop={stop} is outside allowed range [0, {frame_count}]"
            )
        eff_stop = frame_count if stop is None else stop
        selected = max(0, (eff_stop - start + step - 1) // step)
        if selected == 0:
            raise ValueError(
                f"select_range [{start}, {eff_stop}) step {step} produces an empty selection"
            )
        if selected > MEDIA_MAX_BATCH:
            raise ValueError(
                f"select_range output frame count {selected} exceeds MEDIA_MAX_BATCH "
                f"({MEDIA_MAX_BATCH})"
            )
    elif stop is not None and start >= stop:
        raise ValueError(
            f"select_range [{start}, {stop}) step {step} produces an empty selection "
            "(start must be less than stop)"
        )
    if stop is not None and (stop - start + step - 1) // step > MEDIA_MAX_BATCH:
        raise ValueError(f"select_range output exceeds allowed maximum {MEDIA_MAX_BATCH} frames")
    return {
        "start": start,
        "stop": stop,
        "step": step,
        "timing": timing,
        "audio": audio,
    }


def validate_video_reverse(params: Mapping[str, object]) -> dict[str, object]:
    """Validate and canonicalize a VIDEO reverse edit."""
    if set(params) - {"audio"}:
        raise ValueError("reverse contains unknown fields")
    audio = _audio_policy(
        params.get("audio"),
        field="reverse audio",
        allowed=("follow", "drop"),
        default="follow",
    )
    return {"audio": audio}


def validate_video_repeat(
    params: Mapping[str, object], *, frame_count: int | None = None
) -> dict[str, object]:
    """Validate and canonicalize a VIDEO repeat edit."""
    if set(params) - {"times", "order", "audio"}:
        raise ValueError("repeat contains unknown fields")
    if "times" not in params:
        raise ValueError("repeat times is required and must be an integer >= 1")
    times = integer(params["times"], "repeat times", 1)
    order = params.get("order", "whole_clip")
    if not isinstance(order, str) or order not in ("whole_clip", "each_frame"):
        raise ValueError(f"repeat order must be 'whole_clip' or 'each_frame'; got {order!r}")
    if order == "each_frame":
        audio = _audio_policy(
            params.get("audio"),
            field="repeat audio (order='each_frame')",
            allowed=("drop",),
            default="drop",
        )
    else:
        audio = _audio_policy(
            params.get("audio"),
            field="repeat audio",
            allowed=("follow", "drop"),
            default="follow",
        )
    if times > MEDIA_MAX_BATCH:
        raise ValueError(f"repeat times={times} exceeds allowed maximum {MEDIA_MAX_BATCH}")
    if frame_count is not None and frame_count * times > MEDIA_MAX_BATCH:
        raise ValueError(
            f"repeat times={times} on {frame_count} frames produces {frame_count * times} frames, "
            f"exceeding MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
        )
    return {"times": times, "order": order, "audio": audio}


def validate_video_resample_fps(
    params: Mapping[str, object], *, duration: Fraction | None = None
) -> dict[str, object]:
    """Validate and canonicalize a duration-preserving VIDEO resample_fps edit."""
    if set(params) - {"fps", "audio"}:
        raise ValueError("resample_fps contains unknown fields")
    if "fps" not in params:
        raise ValueError("resample_fps fps is required and must be > 0")
    target = seconds(params["fps"], "resample_fps fps")
    if target <= 0:
        raise ValueError(f"resample_fps fps must be > 0; got {target}")
    audio = _audio_policy(
        params.get("audio"),
        field="resample_fps audio",
        allowed=("follow", "drop"),
        default="follow",
    )
    if duration is not None:
        if duration <= 0:
            raise ValueError("resample_fps requires positive duration")
        out_count = math.ceil(duration * target)
        if out_count > MEDIA_MAX_BATCH:
            raise ValueError(
                f"resample_fps fps={target} over duration {duration} produces {out_count} frames, "
                f"exceeding MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
            )
    return {"fps": target, "audio": audio}


def validate_video_reinterpret_fps(params: Mapping[str, object]) -> dict[str, object]:
    """Validate and canonicalize a speed-changing VIDEO reinterpret_fps edit."""
    if set(params) - {"fps", "audio"}:
        raise ValueError("reinterpret_fps contains unknown fields")
    if "fps" not in params:
        raise ValueError("reinterpret_fps fps is required and must be > 0")
    target = seconds(params["fps"], "reinterpret_fps fps")
    if target <= 0:
        raise ValueError(f"reinterpret_fps fps must be > 0; got {target}")
    audio = _audio_policy(
        params.get("audio"),
        field="reinterpret_fps audio",
        allowed=("drop",),
        default="drop",
    )
    return {"fps": target, "audio": audio}


def effective_video_facts(
    video: Mapping[str, object], *, _depth: int = 0, _budget: list[int] | None = None
) -> dict[str, object]:
    """Fold the ordered edits without opening, probing, or decoding the source."""
    if "timeline" in video:
        from .timeline_video import timeline_facts

        return timeline_facts(video)
    if _depth > 16:
        raise ValueError("VIDEO nesting exceeds 16")
    budget = _budget if _budget is not None else [0, 0]
    budget[1] += 1
    if budget[1] > VIDEO_TREE_CLIP_LIMIT:
        raise ValueError(f"VIDEO tree exceeds {VIDEO_TREE_CLIP_LIMIT} clips")
    probe = mapping(video.get("probe"), "VIDEO probe")
    width = integer(probe.get("width"), "probe width", 1)
    height = integer(probe.get("height"), "probe height", 1)
    rotation = seconds(probe.get("rotation", 0), "rotation")
    if rotation % 180:
        if rotation % 90:
            raise ValueError("VIDEO display rotation must be a multiple of 90 degrees")
        width, height = height, width
    duration = probe.get("duration")
    length = seconds(duration, "probe duration") if duration is not None else None
    fps = probe.get("fps")
    rate = seconds(fps, "probe fps") if fps is not None else None
    constant_rate = "source" not in video
    exact_duration = constant_rate or probe.get("duration_kind") in ("stream", "frames")
    if (rate is not None and rate <= 0) or (length is not None and length < 0):
        raise ValueError("probe fps must be positive and duration nonnegative")
    count = probe.get("frame_count")
    if count is not None:
        integer(count, "probe frame_count", 0)
    count_kind = probe.get("frame_count_kind", "unknown")
    edits = video.get("edits")
    if not isinstance(edits, list) or len(cast("list[object]", edits)) > 256:
        raise ValueError("VIDEO edits must be a list of at most 256 operations")
    budget[0] += len(cast("list[object]", edits))
    if budget[0] > 256:
        raise ValueError("VIDEO tree exceeds 256 operations")
    for raw in cast("list[object]", edits):
        edit = mapping(raw, "VIDEO edit")
        operations = set(edit) & {
            "trim",
            "crop",
            "scale",
            "resize",
            "concat",
            "frames",
            "flip",
            "rotate_90",
            "select_range",
            "reverse",
            "repeat",
            "resample_fps",
            "reinterpret_fps",
        }
        if len(operations) != 1:
            raise ValueError("VIDEO edit must contain exactly one operation")
        op = next(iter(operations))
        if set(edit) - ({op, "strict_duration"} if op == "trim" else {op}):
            raise ValueError("VIDEO edit contains unknown fields")
        if op == "trim":
            params = mapping(edit[op], "trim")
            if set(params) - {"start_time", "duration"}:
                raise ValueError("trim contains unknown fields")
            start, length = trim_window(
                length,
                params.get("start_time", 0),
                params.get("duration", 0),
                edit.get("strict_duration", False),
                check_bounds=exact_duration,
            )
            count = math.ceil(length * rate) if length is not None and rate else None
            count_kind = "estimated" if count is not None else "unknown"
            constant_rate = constant_rate and rate is not None and (start * rate).denominator == 1
            exact_duration = exact_duration and constant_rate
        elif op == "crop":
            _, _, width, height = crop_rectangle(width, height, mapping(edit[op], "crop"))
        elif op == "scale":
            *_, width, height = scale_geometry(width, height, mapping(edit[op], "scale"))
        elif op == "resize":
            resize, _ = validate_resize(width, height, mapping(edit[op], "resize"))
            width, height = cast(int, resize["width"]), cast(int, resize["height"])
        elif op == "flip":
            validate_flip(mapping(edit[op], "flip"))
        elif op == "rotate_90":
            rot = validate_rotate_90(mapping(edit[op], "rotate_90"))
            width, height = rotate_90_dimensions(width, height, rot["clockwise"])
        elif op == "select_range":
            known_count = cast("int | None", count) if count_kind == "header" else None
            sel = validate_video_select_range(
                mapping(edit[op], "select_range"), frame_count=known_count
            )
            start = cast(int, sel["start"])
            stop = cast("int | None", sel["stop"])
            step = cast(int, sel["step"])
            timing = cast(str, sel["timing"])
            if timing == "pack":
                if rate is None:
                    raise ValueError("select_range with timing='pack' requires a known frame rate")
                if count is not None:
                    eff_stop = cast(int, count) if stop is None else min(cast(int, count), stop)
                    count = max(0, (eff_stop - start + step - 1) // step)
                    if not count and known_count is None:
                        count = None
                    length = (
                        Fraction(count) / rate
                        if known_count is not None and count is not None
                        else None
                    )
                else:
                    length = None
                constant_rate = True
                exact_duration = length is not None
            else:
                if count is not None:
                    eff_stop = cast(int, count) if stop is None else min(cast(int, count), stop)
                    count = max(0, (eff_stop - start + step - 1) // step)
                    if not count and known_count is None:
                        count = None
                    length = (
                        min(length, Fraction(eff_stop) / rate) - Fraction(start) / rate
                        if constant_rate and rate is not None and length is not None and count
                        else None
                    )
                else:
                    length = None
                rate = rate / step if constant_rate and rate is not None else None
            if count is None:
                count_kind = "unknown"
        elif op == "reverse":
            rev = validate_video_reverse(mapping(edit[op], "reverse"))
            if rev["audio"] == "follow" and length is None:
                raise ValueError("reverse with audio='follow' requires a known duration")
            if count_kind == "header" and count is not None and cast(int, count) > MEDIA_MAX_BATCH:
                raise ValueError(f"reverse frame count exceeds allowed maximum {MEDIA_MAX_BATCH}")
            if not exact_duration:
                length = None
            if not constant_rate:
                rate = None
            if constant_rate and rate is not None and length is not None and count is not None:
                if length * rate != count:
                    constant_rate = False
                    rate = None
        elif op == "repeat":
            rep = validate_video_repeat(
                mapping(edit[op], "repeat"),
                frame_count=cast("int | None", count) if count_kind == "header" else None,
            )
            times = cast(int, rep["times"])
            if count is not None:
                count = cast(int, count) * times
            if not exact_duration:
                length = None
            elif length is not None:
                length = length * times
            if times > 1 and constant_rate and rate is not None and length is not None:
                # Repeating a partial final interval breaks the uniform timestamp grid.
                if count is not None and length * rate != count:
                    constant_rate = False
                    rate = None
        elif op == "resample_fps":
            if not exact_duration:
                length = None
            res = validate_video_resample_fps(mapping(edit[op], "resample_fps"), duration=length)
            rate = cast(Fraction, res["fps"])
            constant_rate = True
            count = math.ceil(length * rate) if length is not None else None
            count_kind = "header" if count is not None else "unknown"
        elif op == "reinterpret_fps":
            rei = validate_video_reinterpret_fps(mapping(edit[op], "reinterpret_fps"))
            if count_kind == "header" and count is not None and cast(int, count) > MEDIA_MAX_BATCH:
                raise ValueError(
                    f"reinterpret_fps frame count exceeds allowed maximum {MEDIA_MAX_BATCH}"
                )
            rate = cast(Fraction, rei["fps"])
            constant_rate = True
            length = (
                Fraction(cast(int, count)) / rate
                if count is not None and count_kind == "header"
                else None
            )
            exact_duration = length is not None
        elif op == "frames":
            if count is None or rate is None:
                raise ValueError("frame selection requires recorded frame count and rate")
            params = mapping(edit[op], "frames")
            if count_kind != "header" and seconds(params.get("fps", 0), "fps") == 0:
                # Estimated counts cannot reject an ordinal window before the decoder runs.
                start = integer(params.get("start_frame", 0), "start frame", 0)
                requested = integer(params.get("frame_count", 0), "frame count", 0)
                count = max(cast(int, count), start + max(1, requested))
            indices, rate, _, _ = frame_window(cast(int, count), rate, params)
            count = len(indices)
            length = Fraction(count) / rate
            constant_rate = True
            # Ordinal windows over estimates need decoded counts before validating trims.
            exact_duration = count_kind == "header"
        else:
            clips = edit[op]
            if (
                not isinstance(clips, list)
                or not 1 <= len(cast("list[object]", clips)) <= VIDEO_TREE_CLIP_LIMIT
            ):
                raise ValueError(f"concat requires between 1 and {VIDEO_TREE_CLIP_LIMIT} clips")
            for child in cast("list[object]", clips):
                facts = effective_video_facts(
                    mapping(child, "concat clip"), _depth=_depth + 1, _budget=budget
                )
                if (facts["width"], facts["height"]) != (width, height):
                    raise ValueError("concat clips must have matching effective dimensions")
                child_length = facts["duration"]
                length = (
                    length + cast("Fraction", child_length)
                    if length is not None and child_length is not None
                    else None
                )
                child_count = facts["frame_count"]
                count = (
                    cast("int", count) + cast("int", child_count)
                    if count is not None and child_count is not None
                    else None
                )
                if count is None:
                    count_kind = "unknown"
                elif facts["frame_count_kind"] != "header" or count_kind != "header":
                    count_kind = "estimated"
                if facts["fps"] != rate:
                    rate = None
                constant_rate = False
                exact_duration = False
    return {
        "width": width,
        "height": height,
        "duration": length,
        "fps": rate,
        "frame_count": count,
        "frame_count_kind": count_kind,
    }
