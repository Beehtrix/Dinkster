"""Bounded-memory streaming runtime for temporal VIDEO edits."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import closing
from fractions import Fraction
from typing import TYPE_CHECKING, Any, cast

from dinkster_values import (
    MEDIA_MAX_BATCH,
    annotate_image,
    coerce_audio,
    coerce_video,
    copy_media_semantics,
    edit_video,
    effective_video_facts,
    media_semantics,
    open_video_source,
    video_source,
)
from dinkster_values.limits import VIDEO_AUDIO_COMPONENT_LIMIT_BYTES
from dinkster_values.video_edits import (
    VIDEO_TEMPORAL_OPS,
    frame_window,
    mapping,
    seconds,
    trim_window,
    validate_video_reinterpret_fps,
    validate_video_repeat,
    validate_video_resample_fps,
    validate_video_reverse,
    validate_video_select_range,
)
from dinkster_values.video_probe import open_video_container

if TYPE_CHECKING:
    import numpy as np


def _edits_list(value: Mapping[str, object]) -> list[Mapping[str, object]]:
    if "timeline" in value:
        from dinkster_values.timeline_video import timeline_plan

        return [mapping(e, "edit") for e in cast("list[object]", timeline_plan(value)["edits"])]
    return [mapping(e, "edit") for e in cast("list[object]", value.get("edits", []))]


def has_temporal_edits(value: Mapping[str, object], *, include_frames: bool = True) -> bool:
    """Return True if value or any nested concat clip contains a temporal edit."""
    for edit in _edits_list(value):
        if (
            include_frames
            and "frames" in edit
            and seconds(mapping(edit["frames"], "frames").get("fps", 0), "fps") == 0
        ) or any(op in edit for op in VIDEO_TEMPORAL_OPS):
            return True
        if "concat" in edit:
            for child in cast("list[object]", edit["concat"]):
                if has_temporal_edits(mapping(child, "concat clip"), include_frames=include_frames):
                    return True
    return False


def _decoded_frame_window(
    prefix: Mapping[str, object], params: Mapping[str, object]
) -> tuple[Sequence[int], Fraction, Fraction, Fraction]:
    facts = temporal_video_facts(prefix)
    rate = cast("Fraction | None", facts["fps"])
    if rate is None:
        raise ValueError("frame selection requires a recorded frame rate")
    edits = _edits_list(prefix)
    idx = _last_temporal_index(edits)
    # An explicit FPS retains the timestamp grid, rather than selecting decode ordinals.
    if (
        seconds(params.get("fps", 0), "fps") > 0
        or facts["frame_count_kind"] == "header"
        or (idx >= 0 and "frames" in edits[idx] and has_temporal_edits(prefix))
    ):
        return frame_window(cast(int, facts["frame_count"]), rate, params)
    # Trims and variable timing make duration * average rate an inexact frame count.
    with closing(temporal_frame_timing(prefix)) as frames:
        count = sum(1 for _ in frames)
    return frame_window(count, rate, params)


def temporal_video_facts(value: Mapping[str, object]) -> dict[str, object]:
    """Resolve frame-window cadence and duration from its decoded input count."""
    facts = dict(effective_video_facts(value))
    edits = _edits_list(value)
    idx = _last_temporal_index(edits)
    if idx < 0 or "frames" not in edits[idx] or not has_temporal_edits(value):
        return facts
    indices, rate, _, _ = _decoded_frame_window(
        _prefix_value(value, idx), mapping(edits[idx]["frames"], "frames")
    )
    count = len(indices)
    duration: Fraction | None = Fraction(count) / rate
    first = Fraction(0)
    for edit in edits[idx + 1 :]:
        if "trim" in edit:
            params = mapping(edit["trim"], "trim")
            start, duration = trim_window(
                duration,
                params.get("start_time", 0),
                params.get("duration", 0),
                edit.get("strict_duration", False),
            )
            assert duration is not None
            stop = min(count, math.ceil((start + duration - first) * rate))
            begin = min(count, max(0, math.ceil((start - first) * rate)))
            count = max(0, stop - begin)
            first += Fraction(begin) / rate - start
    return {**facts, "fps": rate, "duration": duration, "frame_count": count}


def temporal_audio_count(value: Mapping[str, object], count: int) -> int:
    """Fold audio availability in edit order, including appended clips."""
    from .runtime import _audio_count  # pyright: ignore[reportPrivateUsage]

    start = cast(int, value.get("complete_audio_start", 0))
    if "complete_audio" in value:
        count = 1
    for edit in _edits_list(value)[start:]:
        if "concat" in edit:
            for child in cast(list[object], edit["concat"]):
                count = max(count, _audio_count(mapping(child, "concat clip")))
        if "reinterpret_fps" in edit:
            count = 0
        for op in ("select_range", "reverse", "repeat", "resample_fps"):
            if op in edit:
                params = mapping(edit[op], op)
                if op == "select_range":
                    validated = validate_video_select_range(params)
                elif op == "reverse":
                    validated = validate_video_reverse(params)
                elif op == "repeat":
                    validated = validate_video_repeat(params)
                else:
                    validated = validate_video_resample_fps(params)
                if validated["audio"] == "drop":
                    count = 0
    return count


def _prefix_value(value: Mapping[str, object], stop: int) -> dict[str, object]:
    if "timeline" in value:
        from dinkster_values.timeline_video import TimelineVideo
        from dinkster_values.video_document import document, extension, set_extension

        doc = document(value["timeline"])
        edits = extension(doc["timeline"]).get("presentation_edits", [])
        set_extension(doc["timeline"], presentation_edits=edits[:stop])
        factory = value.factory if isinstance(value, TimelineVideo) else None
        return TimelineVideo(doc, factory)
    result = {**value, "edits": cast(list[object], value.get("edits", []))[:stop]}
    if cast(int, result.get("complete_audio_start", 0)) > stop:
        result.pop("complete_audio", None)
        result.pop("complete_audio_start", None)
    return result


def _last_temporal_index(edits: list[Mapping[str, object]]) -> int:
    for idx in range(len(edits) - 1, -1, -1):
        if (
            "concat" in edits[idx]
            or "frames" in edits[idx]
            or any(op in edits[idx] for op in VIDEO_TEMPORAL_OPS)
        ):
            return idx
    return -1


def _positive_last_duration(
    last_t: Fraction,
    last_recorded_d: Fraction | None,
    prev_t: Fraction | None,
    known_duration: Fraction | None,
    known_rate: Fraction | None,
) -> Fraction:
    """Compute a strictly positive duration for the final frame of a clip."""
    if last_recorded_d is not None and last_recorded_d > 0:
        return last_recorded_d
    if known_duration is not None and known_duration > last_t:
        return known_duration - last_t
    if prev_t is not None and last_t > prev_t:
        return last_t - prev_t
    if known_rate is not None and known_rate > 0:
        return Fraction(1) / known_rate
    raise ValueError("video final frame requires a positive duration or timing interval")


def _apply_single_spatial(
    array: np.ndarray, edit: Mapping[str, object], depth: int, *, scale_converter: Any = None
) -> np.ndarray:
    from .runtime import (
        _Segment,  # pyright: ignore[reportPrivateUsage]
        _transform,  # pyright: ignore[reportPrivateUsage]
    )

    segment = _Segment({"probe": {"rotation": 0}}, Fraction(0), None, spatial=(edit,))
    return _transform(array, segment, depth, scale_converter=scale_converter)


def _base_timed_frames(
    value: Mapping[str, object],
    *,
    raw: bool,
    timing_only: bool = False,
) -> Generator[tuple[Fraction, Fraction | None, Any]]:
    """Yield timestamps and durations with decoded frames or transformed pixels."""
    import numpy as np
    from dinkster_values.image_edits import EditedImage

    from .runtime import (
        _FrameTransform,  # pyright: ignore[reportPrivateUsage]
        _pixels,  # pyright: ignore[reportPrivateUsage]
        _plan,  # pyright: ignore[reportPrivateUsage]
        _video_frames,  # pyright: ignore[reportPrivateUsage]
        decoded_segment_frames,
    )

    plan = _plan(value)
    offset = Fraction(0)
    for segment in plan:
        seg_val = segment.value
        probe = mapping(seg_val["probe"], "probe")
        depth = int(cast(int, probe["bit_depth"]) or 8)
        if timing_only and ("components" in seg_val or "timeline_value" in seg_val):
            # These producers emit an explicit grid, independent of source pictures.
            if "timeline_value" in seg_val:
                from .timeline import compile_timeline

                obj, _, total = compile_timeline(
                    mapping(seg_val["timeline_value"], "VIDEO")["timeline"]
                )
                rate = seconds(obj["settings"]["rate"], "rate")
            else:
                components = mapping(seg_val["components"], "components")
                rate = cast(Fraction, components["fps"])
                images = components["images"]
                count = (
                    images.batch_size
                    if isinstance(images, EditedImage)
                    else len(cast(np.ndarray, images))
                )
                if count is None:
                    raise ValueError("EditedImage VIDEO component requires a known batch length")
                total = Fraction(count) / rate
            end = (
                min(total, segment.start + segment.duration)
                if segment.duration is not None
                else total
            )
            if segment.samples is not None:
                times = (
                    Fraction(i) / cast(Fraction, segment.sample_rate)
                    for i in range(len(segment.samples))
                )
            else:
                times = (
                    Fraction(i) / rate - segment.start
                    for i in range(math.ceil(segment.start * rate), math.ceil(end * rate))
                )
            for t in times:
                d = Fraction(1) / rate
                if segment.duration is not None:
                    d = min(d, segment.duration - t)
                yield offset + t, d, True
            if segment.duration is not None:
                offset += segment.duration
        elif (
            segment.samples is None
            and "timeline_value" not in seg_val
            and "components" not in seg_val
        ):
            transform = _FrameTransform(segment, depth)
            end = segment.start + segment.duration if segment.duration is not None else None
            with (
                open_video_source(video_source(seg_val)) as handle,
                open_video_container(handle) as opened,
            ):
                for t, frame in decoded_segment_frames(opened, probe, segment.start, end):
                    pkt_dur = (
                        Fraction(frame.duration) * frame.time_base
                        if frame.duration and frame.time_base
                        else None
                    )
                    if probe["container"] == "gif" and pkt_dur is not None:
                        pkt_dur -= t - Fraction(frame.pts) * frame.time_base
                    if end is not None and pkt_dur is not None:
                        pkt_dur = min(pkt_dur, end - t)
                    pixels = True if timing_only else frame if raw else transform.apply(frame)
                    yield offset + t - segment.start, pkt_dur, pixels
            if segment.duration is not None:
                offset += segment.duration
        else:
            rate = cast("Fraction | None", probe.get("fps"))
            default_d = Fraction(1) / rate if rate is not None and rate > 0 else None
            with closing(_video_frames([segment], transform_pixels=not timing_only)) as frames:
                for t, item in frames:
                    if isinstance(item, np.ndarray):
                        pixels = cast(np.ndarray, item)
                        pkt_dur = default_d
                    else:
                        pkt_dur = (
                            Fraction(item.duration) * item.time_base
                            if item.duration and item.time_base
                            else default_d
                        )
                        pixels = True if timing_only else _pixels(item, depth, bool(probe["alpha"]))
                    if segment.duration is not None and pkt_dur is not None:
                        pkt_dur = min(pkt_dur, segment.duration - t)
                    yield offset + t, pkt_dur, pixels
            if segment.duration is not None:
                offset += segment.duration


def temporal_timed_frames(
    value: Mapping[str, object],
) -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
    convert = deferred_frame_converter(value)
    with closing(_timed_frames(value, raw=convert is not None)) as frames:
        for t, duration, frame in frames:
            yield t, duration, convert(frame) if convert is not None else frame


def temporal_frame_timing(
    value: Mapping[str, object],
) -> Generator[tuple[Fraction, Fraction | None]]:
    """Yield exact presentation intervals without converting or retaining pictures."""
    with closing(_timed_frames(value, raw=True, timing_only=True)) as frames:
        for t, duration, _ in frames:
            yield t, duration


def deferred_frame_spatial(value: Mapping[str, object]) -> list[Mapping[str, object]] | None:
    """Return ordered spatial edits when frame windows and trims preserve pictures."""
    if "source" not in value:
        return None
    edits = _edits_list(value)
    idx = _last_temporal_index(edits)
    if idx < 0 or "frames" not in edits[0]:
        return None
    if any("crop" in edit for edit in edits) and not has_temporal_edits(value):
        # Ordinary frame-grid plans already select first and can crop planar YUV.
        return None
    # A fit can resize between sampling and limiting. Neither window reads pixels.
    spatial: list[Mapping[str, object]] = []
    for index, edit in enumerate(edits):
        if "frames" in edit or (index > idx and "trim" in edit):
            continue
        if "crop" in edit:
            spatial.append(edit)
            continue
        if "scale" not in edit:
            return None
        spatial.append(edit)
    return spatial


def _timed_frames(
    value: Mapping[str, object],
    *,
    raw: bool,
    timing_only: bool = False,
) -> Generator[tuple[Fraction, Fraction | None, Any]]:
    import numpy as np

    value = coerce_video(value)
    edits = _edits_list(value)
    idx = _last_temporal_index(edits)
    if idx < 0:
        yield from _base_timed_frames(value, raw=raw, timing_only=timing_only)
        return

    prefix = _prefix_value(value, idx)
    op_edit = edits[idx]
    trailing = edits[idx + 1 :]
    # Index/time-only edits preserve samples. Filter before them to retain decoded YUV,
    # without crossing another spatial edit or combining repeated resizes.
    if "concat" not in op_edit:
        while (
            trailing and mapping(trailing[0].get("resize", {}), "resize").get("kernel") == "ffmpeg"
        ):
            prefix = edit_video(prefix, trailing[0])
            trailing = trailing[1:]
    prefix_facts = temporal_video_facts(prefix)
    prefix_rate = cast("Fraction | None", prefix_facts["fps"])
    prefix_duration = cast("Fraction | None", prefix_facts["duration"])
    probe = mapping(
        prefix["probe"] if "probe" in prefix else value.get("probe", {"bit_depth": 8}), "probe"
    )
    depth = int(cast(int, probe.get("bit_depth") or 8))

    def apply_trailing(
        stream: Generator[tuple[Fraction, Fraction | None, np.ndarray]],
    ) -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
        if not trailing:
            yield from stream
            return
        cur_duration = temporal_video_facts(_prefix_value(value, idx + 1))["duration"]
        trim_windows: list[tuple[Fraction, Fraction | None]] = []
        spatial_ops: list[Mapping[str, object]] = []
        for tr in trailing:
            if "trim" in tr:
                params = mapping(tr["trim"], "trim")
                start, length = trim_window(
                    cast("Fraction | None", cur_duration),
                    params.get("start_time", 0),
                    params.get("duration", 0),
                    tr.get("strict_duration", False),
                )
                req = seconds(params.get("duration", 0), "duration")
                end = start + length if length is not None else (start + req if req else None)
                trim_windows.append((start, end))
                cur_duration = length
            elif any(k in tr for k in ("crop", "scale", "resize", "flip", "rotate_90")):
                if not raw:
                    spatial_ops.append(tr)
            else:
                raise ValueError(f"unsupported trailing edit after temporal op: {list(tr)}")
        with closing(stream) as items:
            for t, d, pixels in items:
                out_t = t
                out_duration = d
                keep = True
                for w_start, w_end in trim_windows:
                    if out_t < w_start or (w_end is not None and out_t >= w_end):
                        keep = False
                        break
                    if w_end is not None and out_duration is not None:
                        out_duration = min(out_duration, w_end - out_t)
                    out_t = out_t - w_start
                if not keep:
                    continue
                out_pixels = pixels
                for sp in spatial_ops:
                    out_pixels = copy_media_semantics(
                        out_pixels, _apply_single_spatial(out_pixels, sp, depth)
                    )
                yield out_t, out_duration, out_pixels

    if "frames" in op_edit:
        from .runtime import frame_selection_time

        params = mapping(op_edit["frames"], "frames")
        indices, rate, _, _ = _decoded_frame_window(prefix, params)
        resampling = seconds(params.get("fps", 0), "fps") > 0
        if len(indices) > MEDIA_MAX_BATCH:
            raise ValueError(f"frames output exceeds allowed maximum {MEDIA_MAX_BATCH}")

        def _run_frames() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            cursor = 0
            with closing(_timed_frames(prefix, raw=raw, timing_only=timing_only)) as src:
                for index, (t, _, pixels) in enumerate(src):
                    position = Fraction(index)
                    if resampling:
                        assert prefix_rate is not None
                        position = (
                            frame_selection_time(
                                t, prefix_rate, cast(Fraction | None, probe.get("time_base"))
                            )
                            * prefix_rate
                        )
                    while cursor < len(indices) and indices[cursor] <= position:
                        yield Fraction(cursor) / rate, Fraction(1) / rate, pixels
                        cursor += 1
                    if cursor == len(indices):
                        break
            if cursor != len(indices):
                raise ValueError("frames selection exceeds decoded clip timing")

        yield from apply_trailing(_run_frames())
        return

    if "concat" in op_edit:
        clips = [
            prefix,
            *[mapping(child, "concat clip") for child in cast(list[object], op_edit["concat"])],
        ]

        def _run_concat() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            offset = Fraction(0)
            for child in clips:
                last_t: Fraction | None = None
                prev_t: Fraction | None = None
                last_d: Fraction | None = None
                with closing(_timed_frames(child, raw=raw, timing_only=timing_only)) as frames:
                    for t, d, pixels in frames:
                        yield offset + t, d, pixels
                        prev_t, last_t, last_d = last_t, t, d
                if last_t is None:
                    raise ValueError("concat clip contains no frames")
                facts = effective_video_facts(child)
                offset += last_t + _positive_last_duration(
                    last_t,
                    last_d,
                    prev_t,
                    cast("Fraction | None", facts["duration"]),
                    cast("Fraction | None", facts["fps"]),
                )

        yield from apply_trailing(_run_concat())
        return

    if "select_range" in op_edit:
        params = validate_video_select_range(mapping(op_edit["select_range"], "select_range"))
        start = cast(int, params["start"])
        stop = cast("int | None", params["stop"])
        step = cast(int, params["step"])
        timing = cast(str, params["timing"])

        def _run_select() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            if timing == "pack" and prefix_rate is None:
                raise ValueError("select_range with timing='pack' requires a known frame rate")
            total = 0
            emitted = 0
            first_pts: Fraction | None = None
            pending: tuple[Fraction, np.ndarray] | None = None
            last_t: Fraction | None = None
            last_d: Fraction | None = None
            prev_t: Fraction | None = None
            with closing(_timed_frames(prefix, raw=raw, timing_only=timing_only)) as src:
                for t, d, pixels in src:
                    if stop == total:
                        if timing == "preserve" and pending is not None:
                            yield pending[0] - cast(Fraction, first_pts), t - pending[0], pending[1]
                            pending = None
                        break
                    if (
                        total >= start
                        and (stop is None or total < stop)
                        and (total - start) % step == 0
                    ):
                        if emitted >= MEDIA_MAX_BATCH:
                            raise ValueError(
                                "select_range output frame count exceeds "
                                f"MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                            )
                        if timing == "preserve":
                            if first_pts is None:
                                first_pts = t
                            if pending is not None:
                                yield pending[0] - first_pts, t - pending[0], pending[1]
                            pending = (t, pixels)
                        else:
                            assert prefix_rate is not None
                            yield Fraction(emitted) / prefix_rate, Fraction(1) / prefix_rate, pixels
                        emitted += 1
                    prev_t, last_t, last_d = last_t, t, d
                    total += 1
            if pending is not None and last_t is not None:
                end_t = last_t + _positive_last_duration(
                    last_t, last_d, prev_t, prefix_duration, prefix_rate
                )
                yield pending[0] - cast(Fraction, first_pts), end_t - pending[0], pending[1]
            if start > total:
                raise ValueError(
                    f"select_range start={start} is outside allowed range [0, {total}]"
                )
            if stop is not None and stop > total:
                raise ValueError(f"select_range stop={stop} is outside allowed range [0, {total}]")
            if emitted == 0:
                eff_stop = total if stop is None else stop
                raise ValueError(
                    f"select_range [{start}, {eff_stop}) step {step} produces an empty selection"
                )

        yield from apply_trailing(_run_select())
        return

    if "reverse" in op_edit:
        validate_video_reverse(mapping(op_edit["reverse"], "reverse"))

        def _run_reverse() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            records: list[tuple[int, Fraction, Fraction | None, dict[str, object]]] = []
            with tempfile.TemporaryFile(mode="w+b") as spool:
                with closing(_timed_frames(prefix, raw=raw, timing_only=timing_only)) as src:
                    for t, d, pixels in src:
                        if len(records) >= MEDIA_MAX_BATCH:
                            raise ValueError(
                                f"reverse frame count exceeds allowed maximum {MEDIA_MAX_BATCH}"
                            )
                        records.append(
                            (spool.tell(), t, d, {} if timing_only else media_semantics(pixels))
                        )
                        if not timing_only:
                            np.save(spool, pixels, allow_pickle=False)
                if not records:
                    raise ValueError("video selection contains no frames")
                n = len(records)
                durations: list[Fraction] = []
                for k in range(n):
                    if k < n - 1:
                        delta = records[k + 1][1] - records[k][1]
                        if delta > 0:
                            durations.append(delta)
                        else:
                            durations.append(
                                _positive_last_duration(
                                    records[k][1], records[k][2], None, prefix_duration, prefix_rate
                                )
                            )
                    else:
                        prev_t = records[k - 1][1] if n >= 2 else None
                        durations.append(
                            _positive_last_duration(
                                records[k][1], records[k][2], prev_t, prefix_duration, prefix_rate
                            )
                        )
                out_t = Fraction(0)
                for k in range(n - 1, -1, -1):
                    if timing_only:
                        yield out_t, durations[k], cast(Any, True)
                        out_t += durations[k]
                        continue
                    spool.seek(records[k][0])
                    semantics = records[k][3]
                    pixels = annotate_image(
                        np.load(spool, allow_pickle=False),
                        alpha=cast(str | None, semantics.get("alpha")),
                        color=cast(Mapping[str, object] | None, semantics.get("color")),
                    )
                    d_k = durations[k]
                    yield out_t, d_k, pixels
                    out_t += d_k

        yield from apply_trailing(_run_reverse())
        return

    if "repeat" in op_edit:
        params = validate_video_repeat(mapping(op_edit["repeat"], "repeat"))
        times = cast(int, params["times"])
        order = cast(str, params["order"])

        def _run_repeat() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            if order == "whole_clip":
                count = 0
                prev_t: Fraction | None = None
                last_t: Fraction | None = None
                last_d: Fraction | None = None
                with closing(_timed_frames(prefix, raw=raw, timing_only=timing_only)) as src:
                    for t, d, pixels in src:
                        count += 1
                        if count * times > MEDIA_MAX_BATCH:
                            raise ValueError(
                                f"repeat times={times} exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                            )
                        yield t, d, pixels
                        prev_t = last_t
                        last_t = t
                        last_d = d
                if last_t is None:
                    raise ValueError("video selection contains no frames")
                clip_duration = last_t + _positive_last_duration(
                    last_t, last_d, prev_t, prefix_duration, prefix_rate
                )
                for cycle in range(1, times):
                    shift = cycle * clip_duration
                    with closing(_timed_frames(prefix, raw=raw, timing_only=timing_only)) as src:
                        for t, d, pixels in src:
                            yield t + shift, d, pixels
            else:
                out_t = Fraction(0)
                emitted = 0
                prev_item: tuple[Fraction, Fraction | None, np.ndarray] | None = None
                prev_prev_t: Fraction | None = None
                with closing(_timed_frames(prefix, raw=raw, timing_only=timing_only)) as src:
                    for t, d, pixels in src:
                        if prev_item is not None:
                            p_t, p_d, p_px = prev_item
                            step_d = (
                                t - p_t
                                if t > p_t
                                else _positive_last_duration(
                                    p_t, p_d, prev_prev_t, prefix_duration, prefix_rate
                                )
                            )
                            for _ in range(times):
                                if emitted >= MEDIA_MAX_BATCH:
                                    raise ValueError(
                                        f"repeat output exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                                    )
                                yield out_t, step_d, p_px
                                out_t += step_d
                                emitted += 1
                            prev_prev_t = p_t
                        prev_item = (t, d, pixels)
                if prev_item is None:
                    raise ValueError("video selection contains no frames")
                p_t, p_d, p_px = prev_item
                step_d = _positive_last_duration(
                    p_t, p_d, prev_prev_t, prefix_duration, prefix_rate
                )
                for _ in range(times):
                    if emitted >= MEDIA_MAX_BATCH:
                        raise ValueError(
                            f"repeat output exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                        )
                    yield out_t, step_d, p_px
                    out_t += step_d
                    emitted += 1

        yield from apply_trailing(_run_repeat())
        return

    if "resample_fps" in op_edit:
        params = validate_video_resample_fps(mapping(op_edit["resample_fps"], "resample_fps"))
        target_fps = cast(Fraction, params["fps"])

        def _run_resample() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            frame_d = Fraction(1) / target_fps
            k = 0
            cur_t: Fraction | None = None
            cur_d: Fraction | None = None
            cur_px: np.ndarray | None = None
            prev_t: Fraction | None = None
            pending: tuple[Fraction, np.ndarray] | None = None
            with closing(_timed_frames(prefix, raw=raw, timing_only=timing_only)) as src:
                for nxt_t, nxt_d, nxt_px in src:
                    if cur_px is None:
                        cur_t, cur_d, cur_px = nxt_t, nxt_d, nxt_px
                        continue
                    assert cur_t is not None
                    while Fraction(k) / target_fps < nxt_t:
                        if k >= MEDIA_MAX_BATCH:
                            raise ValueError(
                                f"resample_fps output exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                            )
                        if pending is not None:
                            yield pending[0], frame_d, pending[1]
                        pending = Fraction(k) / target_fps, cur_px
                        k += 1
                    prev_t = cur_t
                    cur_t, cur_d, cur_px = nxt_t, nxt_d, nxt_px
            if cur_px is None or cur_t is None:
                raise ValueError("video selection contains no frames")
            measured_end = cur_t + _positive_last_duration(
                cur_t, cur_d, prev_t, prefix_duration, prefix_rate
            )
            total_duration = measured_end
            total_out = math.ceil(total_duration * target_fps)
            if total_out > MEDIA_MAX_BATCH:
                raise ValueError(
                    f"resample_fps output frame count {total_out} exceeds MEDIA_MAX_BATCH "
                    f"({MEDIA_MAX_BATCH})"
                )
            while k < total_out:
                t = Fraction(k) / target_fps
                if pending is not None:
                    yield pending[0], frame_d, pending[1]
                pending = t, cur_px
                k += 1
            if pending is not None:
                yield pending[0], min(frame_d, total_duration - pending[0]), pending[1]

        yield from apply_trailing(_run_resample())
        return

    if "reinterpret_fps" in op_edit:
        params = validate_video_reinterpret_fps(
            mapping(op_edit["reinterpret_fps"], "reinterpret_fps")
        )
        target_fps = cast(Fraction, params["fps"])

        def _run_reinterpret() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            frame_d = Fraction(1) / target_fps
            k = 0
            with closing(_timed_frames(prefix, raw=raw, timing_only=timing_only)) as src:
                for _, _, pixels in src:
                    if k >= MEDIA_MAX_BATCH:
                        raise ValueError(
                            f"reinterpret_fps frame count exceeds allowed maximum {MEDIA_MAX_BATCH}"
                        )
                    yield Fraction(k) / target_fps, frame_d, pixels
                    k += 1
            if k == 0:
                raise ValueError("video selection contains no frames")

        yield from apply_trailing(_run_reinterpret())
        return

    raise ValueError(f"unsupported temporal video edit: {list(op_edit)}")


def temporal_video_frames(value: Mapping[str, object]) -> Generator[tuple[Fraction, np.ndarray]]:
    """Yield (timestamp, pixels_ndarray) for a VIDEO with temporal edits."""
    with closing(temporal_timed_frames(value)) as stream:
        for t, _, pixels in stream:
            yield t, pixels


def deferred_frame_converter(
    value: Mapping[str, object], *, browser_preview: bool = False
) -> Callable[[Any], Any] | None:
    """Apply ordered spatial edits after selection, reusing scale contexts."""
    from av.video.reformatter import VideoReformatter

    from .runtime import (
        _FrameTransform,  # pyright: ignore[reportPrivateUsage]
        _Segment,  # pyright: ignore[reportPrivateUsage]
    )

    scales = deferred_frame_spatial(value)
    if scales is None:
        return None
    probe = mapping(value["probe"], "probe")
    depth = int(cast(int, probe["bit_depth"]) or 8)
    # Crop chains previously ran entirely in RGB. Keep that pixel contract,
    # including scales before the first crop, rather than scaling YUV first.
    rgb_pipeline = (
        not browser_preview
        or bool(probe["rotation"] or probe["alpha"] or depth != 8)
        or any(
            "crop" in edit
            or mapping(edit["scale"], "scale").get("interpolation", "bilinear") != "bilinear"
            for edit in scales
        )
    )
    base_transform = _FrameTransform(_Segment(value, Fraction(0), None), depth)
    stages: list[tuple[VideoReformatter, int, int]] = []
    for edit in scales:
        if rgb_pipeline:
            break
        scale = mapping(edit["scale"], "scale")
        if scale.get("fit", "stretch") != "stretch":
            break
        stages.append((VideoReformatter(), cast(int, scale["width"]), cast(int, scale["height"])))
    remaining = scales[len(stages) :]
    converters = [VideoReformatter() if "scale" in edit else None for edit in remaining]

    def convert(frame: Any) -> Any:
        for converter, width, height in stages:
            frame = converter.reformat(
                frame, width=width, height=height, interpolation="BILINEAR", threads=4
            )
        if not remaining and not rgb_pipeline:
            return frame
        pixels = base_transform.apply(frame) if rgb_pipeline else frame.to_ndarray(format="rgb24")
        for edit, converter in zip(remaining, converters, strict=True):
            pixels = copy_media_semantics(
                pixels, _apply_single_spatial(pixels, edit, depth, scale_converter=converter)
            )
        return pixels

    return convert


def temporal_encode_frames(
    value: Mapping[str, object],
    convert: Callable[[Any], Any] | None,
) -> Generator[tuple[Fraction, tuple[Fraction | None, Any]]]:
    with closing(_timed_frames(value, raw=convert is not None)) as stream:
        for t, duration, frame in stream:
            yield t, (duration, convert(frame) if convert is not None else frame)


def deferred_frame_pixels(value: Mapping[str, object]) -> Generator[tuple[Fraction, Any]]:
    with closing(_timed_frames(value, raw=True)) as stream:
        for t, _, frame in stream:
            yield t, frame


def _measure_clip_span(value: Mapping[str, object]) -> tuple[Fraction, Fraction]:
    """Return exact presentation bounds without materializing spatial edits."""
    facts = effective_video_facts(value)
    known_duration = cast("Fraction | None", facts["duration"])
    known_rate = cast("Fraction | None", facts["fps"])
    first_t: Fraction | None = None
    prev_t: Fraction | None = None
    last_t: Fraction | None = None
    last_d: Fraction | None = None
    with closing(temporal_frame_timing(value)) as stream:
        for t, d in stream:
            if first_t is None:
                first_t = t
            prev_t = last_t
            last_t = t
            last_d = d
    if first_t is None or last_t is None:
        raise ValueError("video selection contains no frames")
    end_t = last_t + _positive_last_duration(last_t, last_d, prev_t, known_duration, known_rate)
    return first_t, end_t


def _measure_select_range_span(
    prefix: Mapping[str, object], start: int, stop: int | None
) -> tuple[Fraction, Fraction]:
    """Return (t_start, t_end) of the selected range in prefix's timeline."""
    facts = effective_video_facts(prefix)
    known_duration = cast("Fraction | None", facts["duration"])
    known_rate = cast("Fraction | None", facts["fps"])
    idx = 0
    first: Fraction | None = None
    last_t: Fraction | None = None
    last_d: Fraction | None = None
    prev_t: Fraction | None = None
    end_t: Fraction | None = None
    with closing(temporal_frame_timing(prefix)) as stream:
        for t, d in stream:
            if idx == stop:
                end_t = t
                break
            if idx == start:
                first = t
            prev_t, last_t, last_d = last_t, t, d
            idx += 1
    if stop is not None and idx < stop:
        raise ValueError(f"select_range stop={stop} is outside allowed range [0, {idx}]")
    if first is None or last_t is None:
        raise ValueError("select_range produces an empty selection")
    if end_t is None:
        end_t = last_t + _positive_last_duration(last_t, last_d, prev_t, known_duration, known_rate)
    return first, end_t


def _trim_audio_stream(
    frames: Generator[tuple[Fraction, Any]], start: Fraction, end: Fraction
) -> Generator[tuple[Fraction, Any]]:
    import av
    import numpy as np

    with closing(frames) as src:
        for t, frame in src:
            rate = frame.sample_rate
            frame_end = t + Fraction(frame.samples, rate)
            if frame_end <= start:
                continue
            if t >= end:
                break
            first = max(0, math.ceil((start - t) * rate))
            last = min(frame.samples, math.ceil((end - t) * rate))
            if first >= last:
                continue
            arr = frame.to_ndarray()[:, first:last]
            clipped = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(arr, dtype=np.float32),
                format="fltp",
                layout=frame.layout.name,
            )
            clipped.sample_rate = rate
            yield t + Fraction(first, rate) - start, clipped


def _complete_audio_frames(audio: object) -> Generator[tuple[Fraction, Any]]:
    import av
    import numpy as np
    from dinkster_values import AudioWindowReader, effective_audio_facts

    facts = effective_audio_facts(audio)
    with AudioWindowReader(audio) as reader:
        start = 0
        while facts["frames"] is None or start < facts["frames"]:
            count = 1024 if facts["frames"] is None else min(1024, facts["frames"] - start)
            waveform = reader.read(start, count, batch_index=0)["waveform"][0]
            if not waveform.shape[1]:
                break
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(waveform), format="fltp", layout=facts["layout"]
            )
            frame.sample_rate = facts["sample_rate"]
            yield Fraction(start, facts["sample_rate"]), frame
            start += waveform.shape[1]


def temporal_audio_frames(
    value: Mapping[str, object], index: int = 0
) -> Generator[tuple[Fraction, Any]]:
    """Yield edited audio frames for a VIDEO with temporal edits."""
    import av
    import numpy as np

    from .runtime import (
        _audio_count,  # pyright: ignore[reportPrivateUsage]
        _audio_frames,  # pyright: ignore[reportPrivateUsage]
        _fit_audio,  # pyright: ignore[reportPrivateUsage]
        _plan,  # pyright: ignore[reportPrivateUsage]
    )

    value = coerce_video(value)
    if not _audio_count(value):
        return
    edits = _edits_list(value)
    idx = _last_temporal_index(edits)
    audio_start = cast(int, value.get("complete_audio_start", 0))
    attached = "complete_audio" in value and idx < audio_start
    if attached:
        idx = audio_start - 1
    elif idx < 0:
        with closing(_audio_frames(_plan(value, audio=True), index)) as src:
            yield from src
        return

    prefix = _prefix_value(value, max(0, idx))
    op_edit: Mapping[str, object] = edits[idx] if not attached else {}
    trailing = edits[idx + 1 :]

    def _apply_trailing_audio(
        stream: Generator[tuple[Fraction, Any]],
    ) -> Generator[tuple[Fraction, Any]]:
        cur = stream
        cur_dur = cast(
            "Fraction | None",
            temporal_video_facts(_prefix_value(value, idx + 1))["duration"],
        )
        if cur_dur is None and any("trim" in tr for tr in trailing):
            _, cur_dur = _measure_clip_span(_prefix_value(value, idx + 1))
        for tr in trailing:
            if "trim" in tr:
                params = mapping(tr["trim"], "trim")
                start, length = trim_window(
                    cur_dur,
                    params.get("start_time", 0),
                    params.get("duration", 0),
                    tr.get("strict_duration", False),
                )
                req = seconds(params.get("duration", 0), "duration")
                end = start + length if length is not None else (start + req if req else None)
                if end is not None:
                    cur = _trim_audio_stream(cur, start, end)
                cur_dur = length
        yield from cur

    if attached:
        if index != 0:
            raise ValueError("complete_audio has one audio stream")
        _, end = _measure_clip_span(_prefix_value(value, audio_start))
        yield from _apply_trailing_audio(
            _fit_audio(_complete_audio_frames(value["complete_audio"]), end, pad=True)
        )
        return

    if "frames" in op_edit:
        indices, rate, start, length = _decoded_frame_window(
            prefix, mapping(op_edit["frames"], "frames")
        )
        duration = Fraction(len(indices)) / rate
        yield from _apply_trailing_audio(
            _fit_audio(
                _trim_audio_stream(
                    temporal_audio_frames(prefix, index), start, start + min(length, duration)
                ),
                duration,
                pad=has_temporal_edits(prefix, include_frames=False),
            )
        )
        return

    if "concat" in op_edit:

        def _run_concat_audio() -> Generator[tuple[Fraction, Any]]:
            offset = Fraction(0)
            clips = [
                prefix,
                *[mapping(child, "concat clip") for child in cast(list[object], op_edit["concat"])],
            ]
            for child in clips:
                _, end = _measure_clip_span(child)
                with closing(_fit_audio(temporal_audio_frames(child, index), end, pad=True)) as src:
                    for t, frame in src:
                        yield offset + t, frame
                offset += end

        yield from _apply_trailing_audio(_run_concat_audio())
        return

    if "resample_fps" in op_edit:
        yield from _apply_trailing_audio(temporal_audio_frames(prefix, index))
        return

    if "select_range" in op_edit:
        sel = validate_video_select_range(mapping(op_edit["select_range"], "select_range"))
        if sel["audio"] == "drop":
            return
        t_start, t_end = _measure_select_range_span(
            prefix, cast(int, sel["start"]), cast("int | None", sel["stop"])
        )
        yield from _apply_trailing_audio(
            _trim_audio_stream(temporal_audio_frames(prefix, index), t_start, t_end)
        )
        return

    if "reverse" in op_edit:
        rev = validate_video_reverse(mapping(op_edit["reverse"], "reverse"))
        if rev["audio"] == "drop":
            return
        prefix_facts = effective_video_facts(prefix)
        if prefix_facts["duration"] is None:
            raise ValueError("reverse with audio='follow' requires a known duration")
        clip_start, clip_end = _measure_clip_span(prefix)

        def _run_reverse_audio() -> Generator[tuple[Fraction, Any]]:
            offsets: list[int] = []
            sample_rate: int | None = None
            layout_name: str | None = None
            total_bytes = 0
            with (
                tempfile.TemporaryFile(mode="w+b") as spool,
                closing(
                    _trim_audio_stream(
                        _fit_audio(temporal_audio_frames(prefix, index), clip_end, pad=True),
                        clip_start,
                        clip_end,
                    )
                ) as src,
            ):
                for _, frame in src:
                    arr = np.asarray(frame.to_ndarray(), dtype=np.float32)
                    total_bytes += arr.nbytes
                    if total_bytes > VIDEO_AUDIO_COMPONENT_LIMIT_BYTES:
                        raise ValueError("reversed video audio exceeds the 256 MiB component limit")
                    offsets.append(spool.tell())
                    np.save(spool, arr, allow_pickle=False)
                    sample_rate = frame.sample_rate
                    layout_name = frame.layout.name
                if not offsets or sample_rate is None or layout_name is None:
                    return
                pos = 0
                for offset in reversed(offsets):
                    spool.seek(offset)
                    chunk = np.ascontiguousarray(np.load(spool, allow_pickle=False)[:, ::-1])
                    out = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=layout_name)
                    out.sample_rate = sample_rate
                    yield Fraction(pos, sample_rate), out
                    pos += chunk.shape[1]

        yield from _apply_trailing_audio(_run_reverse_audio())
        return

    if "repeat" in op_edit:
        rep = validate_video_repeat(mapping(op_edit["repeat"], "repeat"))
        if rep["audio"] == "drop":
            return
        times = cast(int, rep["times"])
        _, clip_end = _measure_clip_span(prefix)

        def _run_repeat_audio() -> Generator[tuple[Fraction, Any]]:
            for cycle in range(times):
                shift = cycle * clip_end
                with closing(
                    _fit_audio(temporal_audio_frames(prefix, index), clip_end, pad=True)
                ) as src:
                    for t, frame in src:
                        yield t + shift, frame

        yield from _apply_trailing_audio(_run_repeat_audio())
        return


def temporal_extract_audio(value: Mapping[str, object], measured_end: Fraction) -> object:
    """Extract edited AUDIO dict for disassemble_video on temporal VIDEO."""
    import numpy as np

    from .runtime import _audio_count, _fit_audio  # pyright: ignore[reportPrivateUsage]

    if not _audio_count(value):
        return None
    chunks: list[np.ndarray] = []
    sample_rate: int | None = None
    total_bytes = 0
    # Frame windows retain the selected audio span; encoding can pad its presentation tail.
    pad = "complete_audio" in value or has_temporal_edits(value, include_frames=False)
    with closing(_fit_audio(temporal_audio_frames(value, 0), measured_end, pad=pad)) as src:
        for _, frame in src:
            arr = np.asarray(frame.to_ndarray(), dtype=np.float32)
            total_bytes += arr.nbytes
            if total_bytes > VIDEO_AUDIO_COMPONENT_LIMIT_BYTES:
                raise ValueError("temporal video audio exceeds the 256 MiB component limit")
            chunks.append(arr)
            sample_rate = frame.sample_rate
    if not chunks or sample_rate is None:
        return None
    return coerce_audio(
        {"waveform": np.concatenate(chunks, axis=1)[None], "sample_rate": sample_rate}
    )


__all__ = [
    "has_temporal_edits",
    "temporal_audio_count",
    "temporal_audio_frames",
    "temporal_extract_audio",
    "temporal_frame_timing",
    "temporal_timed_frames",
    "temporal_video_facts",
    "temporal_video_frames",
]
