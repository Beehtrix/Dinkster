"""Camera recordings use the same source-relative clock for cuts and sound."""

from __future__ import annotations

import io
from fractions import Fraction
from typing import Any, cast

import av
import numpy as np
import pytest
from dinkster_assets import AssetError, classify_media
from dinkster_values import edit_video
from dinkster_values.file_facts import decoded_file_facts
from dinkster_values.video_codec import video_from_source
from dinkster_video_runtime.runtime import iter_video_audio, iter_video_pixels


def _record(start: int, *, marked: bool, m2ts: bool, gap: int = 0) -> bytes:
    target = io.BytesIO()
    options = {"mpegts_m2ts_mode": str(int(m2ts))}
    if marked:
        options["mpegts_flags"] = "+initial_discontinuity"
    with av.open(target, "w", format="mpegts", options=options) as opened:
        output = cast(Any, opened)
        video = output.add_stream("libx264", rate=25)
        video.width, video.height, video.pix_fmt = 64, 32, "yuv420p"
        video.options = {"bf": "2"}
        audio = output.add_stream("aac", rate=48000)
        audio.layout = "mono"
        for index in range(16):
            pixels = np.full((32, 64, 3), index * 15, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = start * 25 + index + (gap if index >= 8 else 0)
            frame.time_base = Fraction(1, 25)
            output.mux(video.encode(frame))
            if index < 12:
                sound = av.AudioFrame.from_ndarray(
                    np.zeros((1, 1920), np.float32), format="fltp", layout="mono"
                )
                sound.sample_rate = 48000
                sound.pts = start * 48000 + 4800 + index * 1920
                sound.time_base = Fraction(1, 48000)
                output.mux(audio.encode(sound))
        output.mux(video.encode(None))
        output.mux(audio.encode(None))
    return target.getvalue()


@pytest.mark.parametrize(("start", "marked", "m2ts"), [(3, False, False), (43, True, True)])
def test_transport_cuts_keep_reordered_pictures_and_audio_offset(
    start: int, marked: bool, m2ts: bool
) -> None:
    data = _record(3, marked=False, m2ts=m2ts) + _record(start, marked=marked, m2ts=m2ts)
    assert classify_media(data).media_type == "video/mp2t"
    facts, _ = decoded_file_facts(io.BytesIO(data), "video/mp2t")
    assert (facts["startTime"], facts["frames"], facts["duration"], facts["unevenFrames"]) == (
        3,
        32,
        1.28,
        0,
    )
    value = video_from_source(data)
    cut = edit_video(value, {"trim": {"start_time": Fraction(15, 25), "duration": Fraction(5, 25)}})
    pictures = list(iter_video_pixels(cut))
    assert [t for t, _ in pictures] == [Fraction(i, 25) for i in range(5)]
    assert [float(p.mean()) * 255 for _, p in pictures] == pytest.approx(
        [225, 0, 15, 30, 45], abs=4
    )
    first_audio = next(iter_video_audio(value))[0]
    assert first_audio == Fraction(4800 - 1024, 48000)
    assert next(iter_video_audio(cut))[0] == first_audio + Fraction(1, 25)


def test_transport_keeps_unmarked_gaps_and_rejects_false_sync() -> None:
    data = _record(3, marked=False, m2ts=False, gap=500)
    assert [t for t, _ in iter_video_pixels(video_from_source(data))] == [
        Fraction(i + (500 if i >= 8 else 0), 25) for i in range(16)
    ]
    for invalid in (b"export const x = 1;", (b"G\x40\x10\x10" + bytes(184)) * 12):
        with pytest.raises(AssetError):
            classify_media(invalid)
