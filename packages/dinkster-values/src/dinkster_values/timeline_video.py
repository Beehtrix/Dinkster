"""VIDEO v3 document variant; no source probe claims or inline media chunks."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import Any, cast

from .video_document import (
    TimelineError,
    document,
    document_meta,
    effective_document,
    encode_document,
    extension,
    item_duration,
    time_seconds,
)
from .video_edits import effective_video_facts, mapping, seconds

TIMELINE_MAGIC = b"DINKSTER-VIDEO\x03"


class TimelineVideo(dict[str, object]):
    """The local resolver is not a wire field and grants no authority until used."""

    def __init__(self, value: object, factory: Callable[[Mapping[str, object]], Any] | None = None):
        super().__init__(timeline=document(value))
        self.factory = factory
        timeline_facts(self)


def coerce_timeline_video(value: object) -> TimelineVideo:
    obj = mapping(value, "VIDEO v3")
    if set(obj) != {"timeline"}:
        raise TimelineError("invalid_document", "$", "VIDEO v3 has exactly one timeline field")
    factory = value.factory if isinstance(value, TimelineVideo) else None
    return TimelineVideo(obj["timeline"], factory)


def timeline_plan(value: object) -> dict[str, object]:
    """Adapt document facts and presentation edits to the shared lazy VIDEO plan."""
    obj = effective_document(mapping(value, "VIDEO v3")["timeline"])
    settings = obj["settings"]
    length = item_duration(obj["timeline"]["tracks"])
    rate = seconds(settings["rate"], "rate")
    edits = extension(obj["timeline"]).get("presentation_edits", [])
    if not isinstance(edits, list) or any(
        "concat" in mapping(edit, "edit") for edit in cast(list[object], edits)
    ):
        raise ValueError(
            "timeline presentation edits require trim, frames, crop, scale, flip or rotate_90"
        )
    normalized: list[dict[str, object]] = []
    for raw in cast(list[object], edits):
        edit = dict(mapping(raw, "edit"))
        if "trim" in edit:
            edit["trim"] = {
                key: time_seconds(cast(Mapping[str, object], item))
                if isinstance(item, Mapping)
                else item
                for key, item in mapping(edit["trim"], "trim").items()
            }
        for rate_op in ("resample_fps", "reinterpret_fps"):
            if rate_op in edit:
                rate_params = dict(mapping(edit[rate_op], rate_op))
                if isinstance(rate_params.get("fps"), Mapping):
                    rate_params["fps"] = time_seconds(
                        cast(Mapping[str, object], rate_params["fps"])
                    )
                edit[rate_op] = rate_params
        normalized.append(edit)
    return {
        "probe": {
            "width": settings["width"],
            "height": settings["height"],
            "duration": length,
            "fps": rate,
            "frame_count": math.ceil(length * rate),
            "frame_count_kind": "header",
            "rotation": 0,
            "bit_depth": 8,
            "alpha": False,
            "primaries": 1,
            "transfer": 13,
            "matrix": 1,
            "range": 1,
            "color_space": "sRGB",
            "audio": [],
        },
        "edits": normalized,
    }


def timeline_facts(value: object) -> dict[str, object]:
    return effective_video_facts(timeline_plan(value))


def timeline_meta(value: object) -> dict[str, object]:
    obj = coerce_timeline_video(value)
    facts = {
        key: [fact.numerator, fact.denominator] if isinstance(fact, Fraction) else fact
        for key, fact in timeline_facts(obj).items()
    }
    return {
        "codec_version": 3,
        "representation": "timeline",
        "container": None,
        "byte_size": 0,
        "effective": facts,
        "asset_refs": document_meta(obj["timeline"])["asset_refs"],
        "cost": {"ram": len(encode_document(obj["timeline"]))},
    }
