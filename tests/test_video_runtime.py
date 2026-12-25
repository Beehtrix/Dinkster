"""Executable VIDEO v2 source, edit, serialization, and streaming contracts."""

from __future__ import annotations

import io
import json
import struct
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from threading import Event
from typing import Any, BinaryIO, cast

import av
import numpy as np
import pytest
from av.filter import Graph
from dinkster_api.v1 import VIDEO_TYPE
from dinkster_assets import AssetRef, AssetVault, digest_bytes, register_video_value_type
from dinkster_assets.value import value_asset_references
from dinkster_values import (
    TypeRegistry,
    decode_video,
    edit_video,
    effective_video_facts,
    encode_video,
    validate_video_encoded,
    video_fingerprint,
    video_from_source,
    video_meta,
)
from dinkster_values.audio_codec import audio_from_source
from dinkster_values.storage import image_input
from dinkster_video_runtime import (
    assemble_video,
    concatenate_video,
    disassemble_video,
    iter_video_pixels,
    save_video_stream,
)

from tests.async_scenarios import run_scenario


@pytest.mark.parametrize(
    "delays", [(None, None, None, None), (0, 0, 0, 0), (200, None, 40, None), (10, 40, 200, 500)]
)
def test_gif_effective_timing_agrees_for_facts_trim_execution_and_preview(
    delays: tuple[int | None, ...],
    tmp_path: Path,
) -> None:
    import re

    from dinkster_api.v1 import open_image_components
    from dinkster_values.file_facts import decoded_file_facts
    from dinkster_values.video_probe import probe_video
    from dinkster_video_runtime.renditions import render_preview
    from PIL import Image

    frames = [Image.new("RGB", (32, 16), color) for color in ("red", "green", "blue", "yellow")]
    encoded = io.BytesIO()
    frames[0].save(
        encoded,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=[delay or 100 for delay in delays],
    )
    extensions = iter(delays)

    def keep_control(match: re.Match[bytes]) -> bytes:
        delay = next(extensions)
        if delay is None:
            return b""
        control = bytearray(match.group())
        struct.pack_into("<H", control, 4, delay // 10)
        return bytes(control)

    data = re.sub(rb"\x21\xf9\x04.{4}\x00", keep_control, encoded.getvalue(), flags=re.DOTALL)
    effective = [Fraction(delay if delay else 100, 1000) for delay in delays]
    times = [sum(effective[:index], Fraction(0)) for index in range(4)]
    duration = sum(effective, Fraction(0))
    facts, metadata = decoded_file_facts(io.BytesIO(data), "image/gif")
    assert facts["duration"] == float(duration)
    assert facts["fps"] == float(4 / duration)
    assert metadata == {
        "gifTiming": {"fallbackFrames": sum(not delay for delay in delays), "fallbackDelayMs": 100}
    }
    value = video_from_source(data)
    assert effective_video_facts(value)["duration"] == duration
    decoded = list(iter_video_pixels(value))
    assert [time for time, _ in decoded] == times
    for (_, pixels), channel in zip(decoded[:3], (0, 1, 2), strict=True):
        assert pixels[0, 0, channel] > pixels[0, 0, (channel + 1) % 3]
    expected_pixels = np.stack([pixels for _, pixels in decoded])
    for deferred in (False, True):
        np.testing.assert_array_equal(
            image_input(disassemble_video(value, deferred=deferred)["images"]), expected_pixels
        )
    vault = AssetVault(tmp_path / "assets")
    digest = digest_bytes(data)
    with vault.writer(digest) as writer:
        writer.write(data)
        writer.commit()
    asset = AssetRef(digest, "animation.gif", len(data), resolver=vault)
    with open_image_components(asset) as components:
        assert len(list(components)) == 4
    trimmed = edit_video(value, {"trim": {"start_time": times[1], "duration": sum(effective[1:3])}})
    selected = list(iter_video_pixels(trimmed))
    assert [time for time, _ in selected] == [Fraction(0), effective[1]]
    np.testing.assert_array_equal(selected[0][1], decoded[1][1])
    np.testing.assert_array_equal(selected[1][1], decoded[2][1])
    preview = render_preview(value)
    assert probe_video(preview)["duration"] == duration


def _source(
    *,
    depth: int = 8,
    b_frames: int = 0,
    container: str = "mp4",
    offset: int = 0,
    patterned: bool = False,
    codec: str = "libx264",
    timestamps: tuple[int, ...] | None = None,
) -> bytes:
    output = io.BytesIO()
    with av.open(output, "w", format=container) as opened:
        mux = cast(Any, opened)
        stream = mux.add_stream(codec, rate=10)
        stream.width, stream.height = 64, 32
        stream.pix_fmt = "yuv420p10le" if depth == 10 else "yuv420p"
        stream.codec_context.thread_count = 1
        stream.codec_context.max_b_frames = b_frames
        stream.gop_size = 5
        if timestamps is not None:
            stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        if codec == "libx264":
            stream.options = {"crf": "0", "x264-params": "scenecut=0"}
        if depth == 10 or codec == "libvpx":
            stream.codec_context.color_primaries = 9
            stream.codec_context.color_trc = 18
            stream.codec_context.colorspace = 9
            stream.codec_context.color_range = 1
        for i in range(20 if timestamps is None else len(timestamps)):
            pixels = np.full((32, 64, 3), (i * 10 + offset) % 256, np.uint8)
            if patterned:
                y, x, c = np.indices(pixels.shape)
                pixels = ((x * 17 + y * 31 + c * 71 + i * 19) % 256).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = (
                (i, Fraction(1, 10)) if timestamps is None else (timestamps[i], Fraction(1, 1000))
            )
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    return output.getvalue()


def _packets(data: bytes) -> list[bytes]:
    packets: list[bytes] = []
    with av.open(io.BytesIO(data), mode="r") as source:
        packets = [bytes(p) for p in source.demux(video=0) if p.size]
    return packets


@pytest.mark.parametrize("fit", ["stretch", "crop", "pad"])
def test_selected_temporal_crop_keeps_spatial_order_and_pixels(fit: str) -> None:
    from dinkster_video_runtime.runtime import select_video_pixels

    source = video_from_source(_source(patterned=True))
    reference = assemble_video(
        np.stack([pixels for _, pixels in iter_video_pixels(source)]), fps=10
    )
    crop = {"crop": {"x": 3, "y": 5, "width": 41, "height": 21}}
    scale = {"scale": {"width": 28, "height": 26, "fit": fit}}
    for spatial in ([crop], [crop, scale], [scale, crop]):
        values = [source, reference]
        for edit in (
            {"frames": {"start_frame": 2, "frame_count": 15}},
            *spatial,
            {"frames": {"start_frame": 1, "pick": {"kind": "every-nth", "nth": 3}}},
            {"trim": {"start_time": Fraction(1, 10)}},
        ):
            values = [edit_video(value, edit) for value in values]
        value, reference_value = values
        expected = list(iter_video_pixels(reference_value))
        actual = list(iter_video_pixels(value))
        assert [t for t, _ in actual] == [t for t, _ in expected]
        np.testing.assert_array_equal(
            np.stack([pixels for _, pixels in actual]), np.stack([pixels for _, pixels in expected])
        )
        for index in (0, len(expected) // 2, len(expected) - 1):
            selected = select_video_pixels(value, index, None)
            assert selected is not None
            assert selected[:2] == (index, expected[index][0])
            np.testing.assert_array_equal(selected[2], expected[index][1])
            by_time = select_video_pixels(value, None, expected[index][0])
            assert by_time is not None
            assert by_time[:2] == selected[:2]
            np.testing.assert_array_equal(by_time[2], expected[index][1])


def test_edited_source_extraction_reads_bounded_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from dinkster_values import decode_image_array, encode_image_array, open_media_window
    from dinkster_values.image_edits import EditedImage, VideoRecipeSource
    from dinkster_video_runtime import runtime

    source = video_from_source(_source(patterned=True))
    selected = edit_video(source, {"frames": {"start_frame": 2, "frame_count": 8}})
    known_prefixes = [
        selected,
        edit_video(
            video_from_source(_source(patterned=True, b_frames=2)),
            {"frames": {"start_frame": 0, "frame_count": 12}},
        ),
    ]
    trimmed = edit_video(source, {"trim": {"start_time": 0.3, "duration": 0.7}})
    joined = edit_video(trimmed, {"concat": [selected]})
    variable = video_from_source(_source(patterned=True, timestamps=(0, 80, 310, 360, 920)))
    variable_trims = [
        edit_video(variable, {"trim": {"start_time": start, "duration": duration}})
        for start, duration in ((0, 0.2), (0.05, 0.4), (0.1, 0.5))
    ]
    for value in (
        *known_prefixes,
        trimmed,
        joined,
        *variable_trims,
        edit_video(variable, {"frames": {"start_frame": 1, "frame_count": 3}}),
        edit_video(variable_trims[1], {"concat": [variable_trims[0]]}),
    ):
        eager = disassemble_video(value)
        expected = np.asarray(image_input(eager["images"]))
        # A whole extraction exceeds this budget, while an individual picture fits.
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "VIDEO_DECODE_WORKING_SET_LIMIT_BYTES", expected[0].nbytes)
            with monkeypatch.context() as construction:
                if any(value is prefix for prefix in known_prefixes):
                    construction.setattr(
                        runtime,
                        "_decoded_video",
                        lambda *_: pytest.fail("known prefix decoded before the first window read"),
                    )
                lazy = disassemble_video(value, deferred=True)
            restored = decode_image_array(encode_image_array(lazy["images"]))
            with open_media_window(restored) as reader:
                np.testing.assert_array_equal(reader.read(len(expected) - 1, 1), expected[-1:])
                np.testing.assert_array_equal(reader.read(0, 1), expected[:1])
                actual = np.concatenate(list(reader.iter_chunks(chunk_frames=1)))
        np.testing.assert_array_equal(actual, expected)
        recipe = cast(VideoRecipeSource, cast(EditedImage, restored).source)
        assert [t for t, _ in iter_video_pixels(recipe.plain_video())] == [
            t for t, _ in iter_video_pixels(value)
        ]
        assert (lazy["frame_count"], lazy["fps"], lazy["duration"]) == (
            eager["frame_count"],
            eager["fps"],
            eager["duration"],
        )


def test_frame_window_keeps_selected_pictures_and_lazy_timing(tmp_path: Path) -> None:
    from dinkster_values.audio_codec import audio_window
    from dinkster_values.timeline_video import TimelineVideo
    from dinkster_values.video_document import video_reference
    from dinkster_video_runtime.document import clip, make, mutate

    pixels = np.broadcast_to(
        np.arange(20, dtype=np.float32)[:, None, None, None] / 20, (20, 8, 12, 3)
    ).copy()
    waveform = np.arange(200, dtype=np.float32)[None, None] / 200
    source = assemble_video(pixels, fps=10, audio={"waveform": waveform, "sample_rate": 100})
    for pick, expected, fps in (
        ({"kind": "every-nth", "nth": 3}, [2, 5, 8], Fraction(10, 3)),
        ({"kind": "evenly-spaced", "count": 3}, [2, 6, 9], Fraction(15, 4)),
        ({"kind": "random", "count": 3, "seed": 13}, [3, 5, 6], Fraction(15, 4)),
    ):
        video = edit_video(source, {"frames": {"start_frame": 2, "frame_count": 8, "pick": pick}})
        restored = decode_video(encode_video(video))
        metadata = disassemble_video(restored, images=False)
        assert "images" not in metadata
        assert (metadata["frame_count"], metadata["fps"]) == (len(expected), float(fps))
        np.testing.assert_array_equal(
            audio_window(metadata["audio"], 0, 100)["waveform"], waveform[..., 20:100]
        )
        result = disassemble_video(restored)
        np.testing.assert_array_equal(result["images"], pixels[expected])
        cropped = edit_video(video, {"crop": {"x": 2, "y": 2, "width": 6, "height": 4}})
        trimmed = edit_video(cropped, {"trim": {"start_time": 1 / fps, "duration": 1 / fps}})
        np.testing.assert_array_equal(
            disassemble_video(trimmed)["images"], pixels[expected[1:2], 2:6, 2:8]
        )
    resampled = edit_video(source, {"frames": {"fps": 5, "start_frame": 1, "frame_count": 3}})
    np.testing.assert_array_equal(disassemble_video(resampled)["images"], pixels[[2, 4, 6]])
    second = assemble_video(pixels, fps=10, audio={"waveform": -waveform, "sample_rate": 100})
    joined = edit_video(source, {"concat": [second]})
    sampled = edit_video(
        joined,
        {
            "frames": {
                "start_frame": 5,
                "frame_count": 30,
                "pick": {"kind": "evenly-spaced", "count": 1},
            }
        },
    )
    result = disassemble_video(sampled, images=False)
    np.testing.assert_array_equal(
        audio_window(result["audio"], 0, 300)["waveform"],
        np.concatenate((waveform[..., 50:], -waveform[..., :150]), axis=-1),
    )
    encoded = _source()
    with av.open(io.BytesIO(encoded), mode="r") as opened:
        expected = np.stack([frame.to_ndarray(format="rgb24") for frame in opened.decode(video=0)])
    selected = edit_video(
        video_from_source(encoded),
        {"frames": {"start_frame": 2, "frame_count": 8, "pick": {"kind": "every-nth", "nth": 3}}},
    )
    np.testing.assert_allclose(
        cast(np.ndarray, disassemble_video(selected)["images"]), expected[[2, 5, 8]], atol=1
    )
    output = io.BytesIO()
    save_video_stream(selected, output, codec="h264", crf=0)
    with av.open(io.BytesIO(output.getvalue()), mode="r") as opened:
        decoded = list(opened.decode(video=0))
        assert [cast(int, frame.pts) * cast(Fraction, frame.time_base) for frame in decoded] == [
            0,
            Fraction(3, 10),
            Fraction(6, 10),
        ]
        np.testing.assert_allclose(
            np.stack([frame.to_ndarray(format="rgb24") for frame in decoded]),
            expected[[2, 5, 8]],
            atol=1,
        )
    colors = np.broadcast_to(
        (np.arange(17, dtype=np.uint8) * 11)[:, None, None, None], (17, 8, 12, 3)
    ).copy()
    output = io.BytesIO()
    save_video_stream(assemble_video(colors, fps=7), output, container="mkv", codec="ffv1")
    data = output.getvalue()
    vault = AssetVault(tmp_path / "vault")
    digest = digest_bytes(data)
    with vault.writer(digest) as writer:
        writer.write(data)
        writer.commit()
    value = video_from_source(AssetRef(digest, "source.mkv", len(data), resolver=vault))
    for source, start, count, kind in (
        (value, 15, 3, "estimated"),
        (value, 16, 2, "estimated"),
        (assemble_video(colors, fps=7), 16, 1, "header"),
    ):
        selected = edit_video(source, {"frames": {"start_frame": start, "frame_count": 8}})
        facts = effective_video_facts(selected)
        assert (facts["frame_count"], facts["frame_count_kind"], facts["duration"]) == (
            count,
            kind,
            Fraction(count, 7),
        )
        result = disassemble_video(selected)
        assert result["frame_count"] == 17 - start
        np.testing.assert_array_equal(
            image_input(result["images"]), colors[start:].astype(np.float32) / 255
        )
    document = make(width=12, height=8, rate=7, clips=[clip("video", duration=17 / 7)])
    document = mutate(
        document, "bind_source", {"source": "video", "reference": video_reference(value)}
    )
    timeline = TimelineVideo(document, lambda wire: AssetRef.from_wire(wire, vault))
    for video in (value, timeline):
        for pick, indices in (
            ({"kind": "every-nth", "nth": 4}, [3, 7, 11]),
            ({"kind": "evenly-spaced", "count": 4}, [3, 6, 10, 13]),
            ({"kind": "random", "count": 5, "seed": 4294967323}, [5, 6, 10, 11, 13]),
        ):
            selected = edit_video(
                video, {"frames": {"start_frame": 3, "frame_count": 11, "pick": pick}}
            )
            result = disassemble_video(selected)
            np.testing.assert_allclose(
                cast(np.ndarray, image_input(result["images"])), colors[indices] / 255
            )
            output = io.BytesIO()
            save_video_stream(selected, output, container="mkv", codec="ffv1")
            saved = disassemble_video(video_from_source(output.getvalue()))
            np.testing.assert_allclose(
                cast(np.ndarray, image_input(saved["images"])), colors[indices] / 255
            )

    irregular = io.BytesIO()
    ticks = (0, 40, 190, 230, 510, 600, 940, 1010, 1300, 1340, 1800, 2000)
    with av.open(irregular, "w", format="matroska") as opened:
        mux = cast(Any, opened)
        stream = mux.add_stream("ffv1", rate=5)
        stream.width, stream.height, stream.pix_fmt = 12, 8, "bgr0"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.thread_count = 1
        for i, tick in enumerate(ticks):
            frame = av.VideoFrame.from_ndarray(
                np.full((8, 12, 3), i * 20, np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = tick, Fraction(1, 1000)
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    data = irregular.getvalue()
    with av.open(io.BytesIO(data), mode="r") as opened:
        decoded = list(opened.decode(video=0))
    assert [cast(int, f.pts) * cast(Fraction, f.time_base) for f in decoded] == [
        Fraction(tick, 1000) for tick in ticks
    ]
    expected = np.stack([frame.to_ndarray(format="rgb24") for frame in decoded])
    normalized = expected.astype(np.float32) / 255
    source = video_from_source(data)
    trimmed = edit_video(source, {"trim": {"start_time": 0.19, "duration": 1.16}})
    for prefix, params, indices in (
        (source, {"pick": {"kind": "every-nth", "nth": 3}}, [0, 3, 6, 9]),
        (source, {"pick": {"kind": "evenly-spaced", "count": 4}}, [0, 4, 7, 11]),
        (source, {"pick": {"kind": "random", "count": 3, "seed": 13}}, [3, 5, 9]),
        (source, {"fps": 5, "frame_count": 4}, [0, 3, 4, 5]),
        (trimmed, {"pick": {"kind": "every-nth", "nth": 3}}, [2, 5, 8]),
        (trimmed, {"start_frame": 2, "frame_count": 4}, [4, 5, 6, 7]),
        (
            edit_video(source, {"trim": {"duration": 0.24}}),
            {"start_frame": 2},
            [2, 3],
        ),
    ):
        selected = edit_video(prefix, {"frames": params})
        result = disassemble_video(selected)
        np.testing.assert_array_equal(image_input(result["images"]), normalized[indices])
        times = [time for time, _ in iter_video_pixels(selected)]
        assert result["fps"] == float(1 / (times[1] - times[0]))
        metadata = disassemble_video(selected, images=False)
        assert (metadata["frame_count"], metadata["fps"], metadata["duration"]) == (
            len(indices),
            result["fps"],
            result["duration"],
        )
        output = io.BytesIO()
        save_video_stream(selected, output, container="mkv", codec="ffv1")
        with av.open(io.BytesIO(output.getvalue()), mode="r") as opened:
            saved_pixels = np.stack(
                [frame.to_ndarray(format="rgb24") for frame in opened.decode(video=0)]
            )
        np.testing.assert_array_equal(saved_pixels, expected[indices])
    short = edit_video(
        edit_video(source, {"trim": {"duration": 0.24}}),
        {"frames": {"start_frame": 2}},
    )
    for edit in (
        {"trim": {"start_time": 0.2}},
        {"trim": {"start_time": -0.2}},
        {"frames": {"start_frame": 1}},
    ):
        selected = edit_video(short, edit)
        result = disassemble_video(selected)
        np.testing.assert_array_equal(image_input(result["images"]), normalized[[3]])
        assert [time for time, _ in iter_video_pixels(selected)] == [Fraction(0)]
        metadata = disassemble_video(selected, images=False)
        assert (metadata["frame_count"], metadata["fps"], metadata["duration"]) == (1, 5, 0.2)
    with pytest.raises(ValueError, match="video trim contains no frames"):
        disassemble_video(edit_video(short, {"trim": {"start_time": 0.4}}))
    with pytest.raises(ValueError, match="exceeds available duration"):
        disassemble_video(edit_video(short, {"trim": {"duration": 0.5}, "strict_duration": True}))
    nested = edit_video(
        edit_video(source, {"frames": {"pick": {"kind": "every-nth", "nth": 3}}}),
        {"frames": {"start_frame": 1, "frame_count": 2}},
    )
    np.testing.assert_array_equal(
        image_input(disassemble_video(nested)["images"]), normalized[[3, 6]]
    )
    tail = edit_video(
        edit_video(trimmed, {"frames": {"pick": {"kind": "every-nth", "nth": 3}}}),
        {"trim": {"start_time": -0.6}},
    )
    np.testing.assert_array_equal(image_input(disassemble_video(tail)["images"]), normalized[[8]])
    nested = edit_video(
        edit_video(source, {"frames": {"pick": {"kind": "evenly-spaced", "count": 4}}}),
        {"frames": {"pick": {"kind": "every-nth", "nth": 2}}},
    )
    result = disassemble_video(nested)
    np.testing.assert_array_equal(image_input(result["images"]), normalized[[0, 7]])
    assert result["fps"] == float(Fraction(5, 6))


def test_cancelled_frame_read_closes_source_and_does_not_poison_next_read() -> None:
    from dinkster_values.media_work import media_work
    from dinkster_values.registry import RenditionUnavailable
    from dinkster_video_runtime.renditions import render_frame
    from PIL import Image

    data = _source()
    stopped = Event()
    handles: list[io.BytesIO] = []

    class Source:
        cancel_on_open = False

        def to_wire(self) -> dict[str, object]:
            return {"digest": digest_bytes(data), "size": len(data)}

        def open(self) -> io.BytesIO:
            handle = io.BytesIO(data)
            handles.append(handle)
            if self.cancel_on_open:
                stopped.set()
            return handle

    source = Source()
    value = video_from_source(source)
    source.cancel_on_open = True
    with (
        media_work(stopped),
        media_work(Event()),
        pytest.raises((ConnectionAbortedError, RenditionUnavailable)),
    ):
        render_frame(value, {"frame": "17"})
    assert stopped.is_set()
    assert handles and all(handle.closed for handle in handles)

    source.cancel_on_open = False
    result = render_frame(value, {"frame": "17"})
    assert (result.frame_index, result.frame_time) == (17, 1.7)
    with Image.open(io.BytesIO(result.data)) as image:
        np.testing.assert_allclose(np.asarray(image), 170, atol=3)
    assert all(handle.closed for handle in handles)


def test_preview_and_exact_seek_agree_after_sampling_and_limiting_frames() -> None:
    from dinkster_video_runtime.renditions import render_frame, render_preview
    from PIL import Image

    source = video_from_source(_source())
    sampled = edit_video(
        source, {"frames": {"fps": 10, "start_frame": 1, "pick": {"kind": "every-nth", "nth": 3}}}
    )
    limited = edit_video(sampled, {"frames": {"frame_count": 4}})
    scaled = edit_video(limited, {"scale": {"width": 48, "height": 24}})
    still = render_frame(scaled, {"frame": "0.899s"})
    assert (still.frame_index, still.frame_time) == (2, 0.6)
    with Image.open(io.BytesIO(still.data)) as image:
        assert image.size == (48, 24)
        np.testing.assert_allclose(np.asarray(image), 70, atol=3)
    with av.open(io.BytesIO(render_preview(scaled)), mode="r") as opened:
        frames = list(opened.decode(video=0))
        assert [frame.time for frame in frames] == pytest.approx([0, 0.3, 0.6, 0.9])
        for frame, expected in zip(frames, [10, 40, 70, 100], strict=True):
            assert (frame.width, frame.height) == (48, 24)
            np.testing.assert_allclose(frame.to_ndarray(format="rgb24"), expected, atol=3)


def test_gif_holds_disposal_and_alpha_survive_scrubbing_and_sampling() -> None:
    from dinkster_video_runtime.renditions import render_frame, render_preview
    from PIL import Image

    frames = [Image.new("RGBA", (64, 32)) for _ in range(4)]
    for i, picture in enumerate(frames):
        picture.paste("red", (i * 16, 0, i * 16 + 16, 32))
    data = io.BytesIO()
    frames[0].save(
        data,
        "GIF",
        save_all=True,
        append_images=frames[1:],
        duration=[100, 400, 150, 350],
        disposal=[1, 3, 2, 1],
        loop=0,
    )
    value = video_from_source(data.getvalue())
    alpha = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]])
    times = [0, 0.1, 0.5, 0.65]
    for time, index in [(0.9, 3), (0.499, 1), (0.5, 2), (0.099, 0)]:
        still = render_frame(value, {"frame": f"{time}s"})
        assert (still.frame_index, still.frame_time) == (index, times[index])
        with Image.open(io.BytesIO(still.data)) as image:
            np.testing.assert_array_equal(np.asarray(image)[0, 8::16, 3], alpha[index] * 255)
    clip = edit_video(value, {"trim": {"start_time": 0.3}})
    samples = edit_video(clip, {"frames": {"fps": 10}})
    np.testing.assert_array_equal(
        [p[0, 8::16, 3] for _, p in iter_video_pixels(samples)], alpha[[1, 1, 2, 2, 3, 3, 3]]
    )
    with av.open(io.BytesIO(render_preview(value)), mode="r") as preview:
        assert [frame.time for frame in preview.decode(video=0)] == times
        assert preview.duration == av.time_base


def test_frame_rendition_selects_real_vfr_pictures_and_presentation_times() -> None:
    from dinkster_values.registry import InvalidRenditionRequest
    from PIL import Image

    encoded = io.BytesIO()
    ticks = (0, 80, 310, 360, 920)
    colors = ((230, 20, 40), (20, 210, 60), (30, 50, 240), (220, 190, 10), (160, 30, 180))
    with av.open(encoded, "w", format="matroska") as opened:
        output = cast(Any, opened)
        stream = output.add_stream("ffv1", rate=25)
        stream.width, stream.height, stream.pix_fmt = 1056, 32, "bgr0"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.thread_count = 1
        for tick, color in zip(ticks, colors, strict=True):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 1056, 3), color, np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = tick, Fraction(1, 1000)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

    registry = TypeRegistry()
    register_video_value_type(registry, VIDEO_TYPE)
    value = registry.wrap(VIDEO_TYPE, video_from_source(encoded.getvalue()))
    spec = next(item for item in registry.renditions_of(VIDEO_TYPE) if item.kind == "frame")
    # These fall on both sides of irregular frame boundaries; average FPS is not an oracle.
    for selector, offset, expected in (
        ("0s", 0, 0),
        ("0.079s", 0, 0),
        ("0.08s", 0, 1),
        ("0.30s", 0, 1),
        ("0.31s", 0, 2),
        ("0.7s", 0, 3),
        ("4", 0, 4),
        ("5s", 0, 4),
        ("0.30s", 1, 2),
        ("0.31s", -1, 1),
        ("0.31s", 2, 4),
        ("0.7s", -3, 0),
        ("5s", -1, 3),
        ("0", -1, 0),
        ("4", 1, 4),
        ("1", 2, 3),
        ("4", -2, 2),
    ):
        rendition = registry.render(
            value,
            "frame",
            spec.normalize_parameters(
                {"frame": selector, "offset": str(offset)}, value.meta.entries
            ),
        )
        # A timestamp seek proves a picture and PTS, not an absolute ordinal.
        assert rendition.frame_index == (None if selector == "5s" else expected)
        assert rendition.frame_time == ticks[expected] / 1000
        with Image.open(io.BytesIO(rendition.data)) as image:
            assert image.size == (1024, 31)
            assert image.getpixel((512, 15)) == colors[expected]

    for selector, offset in (("5", "0"), ("5", "-1"), ("-1", "1"), ("0", "1.5")):
        with pytest.raises(InvalidRenditionRequest):
            registry.render(
                value,
                "frame",
                spec.normalize_parameters(
                    {"frame": selector, "offset": offset}, value.meta.entries
                ),
            )

    edited = registry.wrap(
        VIDEO_TYPE,
        edit_video(value.payload.load(), {"trim": {"start_time": 0.08, "duration": 0.5}}),
    )
    selected = registry.render(edited, "frame", {"frame": "1"})
    assert (selected.frame_index, selected.frame_time) == (1, 0.23)
    with Image.open(io.BytesIO(selected.data)) as image:
        assert image.getpixel((512, 15)) == colors[2]
    inspected = registry.render(edited, "source-frame", {"frame": "1"})
    assert (inspected.frame_index, inspected.frame_time) == (1, 0.23)
    with Image.open(io.BytesIO(inspected.data)) as image:
        assert image.size == (1056, 32)
        assert image.getpixel((1055, 31)) == colors[2]

    between_frames = registry.wrap(
        VIDEO_TYPE,
        edit_video(value.payload.load(), {"trim": {"start_time": 0.15, "duration": 0.5}}),
    )
    assert registry.render(between_frames, "frame", {"frame": "0"}).frame_time == 0.16
    for clip, expected_ticks, expected_colors in (
        (value, ticks, colors),
        (edited, (0, 230, 280), colors[1:4]),
        (between_frames, (0, 210), colors[2:4]),
    ):
        preview = registry.render(clip, "preview")
        assert preview.mime == "video/mp4"
        with av.open(io.BytesIO(preview.data), mode="r") as opened:
            decoded = list(opened.decode(video=0))
        assert [
            float(cast(int, frame.pts) * cast(Fraction, frame.time_base)) for frame in decoded
        ] == [tick / 1000 for tick in expected_ticks]
        for frame, color in zip(decoded, expected_colors, strict=True):
            assert max(frame.width, frame.height) <= 1024
            assert (
                np.max(np.abs(frame.to_ndarray(format="rgb24")[15, 512].astype(int) - color)) <= 8
            )

    from dinkster_values.registry import RenditionUnavailable

    too_long = registry.wrap(
        VIDEO_TYPE, assemble_video(np.zeros((1, 16, 16, 3), np.uint8), fps=Fraction(1, 121))
    )
    with pytest.raises(RenditionUnavailable, match="at most 120 seconds"):
        registry.render(too_long, "preview")

    noise = registry.wrap(
        VIDEO_TYPE,
        assemble_video(
            np.random.default_rng(1720).integers(0, 256, (80, 1024, 1024, 3), dtype=np.uint8),
            fps=Fraction(30),
        ),
    )
    with pytest.raises(RenditionUnavailable, match="exceeds 32 MiB"):
        registry.render(noise, "preview")


def _x264_options(data: bytes) -> bytes:
    payload = b"".join(_packets(data))
    start = payload.index(b"x264 -")
    return payload[start : payload.index(b"\x00", start)]


def _source_style_video(
    images: np.ndarray,
    *,
    fps: Fraction,
    depth: int,
    color: str,
    crf: float | None = None,
    preset: str | None = None,
    codec: str = "h264",
) -> bytes:
    """Encode source components independently of the public VIDEO writer."""
    output = io.BytesIO()
    rate = Fraction(round(fps * 1000), 1000)
    pix_fmt = "yuv420p10le" if depth > 8 else "yuv420p"
    color_values = {"sRGB": (1, 13, 1, 1), "HDR PQ": (9, 16, 9, 1)}[color]
    with av.open(output, "w", format="mp4", options={"movflags": "use_metadata_tags"}) as opened:
        mux = cast(Any, opened)
        stream = mux.add_stream("libsvtav1" if codec == "av1" else "libx264", rate=rate)
        stream.width, stream.height = images.shape[2], images.shape[1]
        stream.pix_fmt = pix_fmt
        stream.options = {"crf": str((24 if codec == "av1" else 18) if crf is None else crf)}
        if preset is not None:
            stream.options["preset"] = preset
        (
            stream.codec_context.color_primaries,
            stream.codec_context.color_trc,
            stream.codec_context.colorspace,
            stream.codec_context.color_range,
        ) = color_values
        for samples in images:
            if depth > 8:
                pixels = np.rint(np.clip(samples.astype(np.float32) * 65535, 0, 65535)).astype(
                    "<u2"
                )
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb48le")
            else:
                pixels = np.rint(np.clip(samples * 255, 0, 255)).astype(np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame = frame.reformat(format=pix_fmt, dst_colorspace=color_values[2])
            (
                frame.color_primaries,
                frame.color_trc,
                frame.colorspace,
                frame.color_range,
            ) = color_values
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    return output.getvalue()


@pytest.mark.parametrize("chroma", ["444", "422", "420"])
@pytest.mark.parametrize("depth", [8, 10])
def test_component_chroma_survives_transport_and_controls_encoded_color_resolution(
    chroma: str, depth: int
) -> None:
    images = np.random.default_rng(785).random((2, 32, 64, 3), dtype=np.float32)
    value = assemble_video(images, fps=7, bit_depth=str(depth), chroma_subsampling=chroma)
    restored = decode_video(encode_video(value))
    output = io.BytesIO()
    save_video_stream(restored, output, container="mkv", codec="h264", source_components=True)
    with av.open(io.BytesIO(output.getvalue()), mode="r") as container:
        stream = container.streams.video[0]
        assert stream.pix_fmt == f"yuv{chroma}p" + ("10le" if depth == 10 else "")
        assert len(list(container.decode(video=0))) == 2


@pytest.mark.parametrize(
    ("depth", "color", "crf", "preset", "compact"),
    [
        (8, "sRGB", None, None, False),
        (10, "HDR PQ", 18.5, "slow", False),
        (8, "sRGB", None, None, True),
    ],
)
def test_source_component_h264_matches_nearest_encoding(
    depth: int, color: str, crf: float | None, preset: str | None, compact: bool
) -> None:
    fps = Fraction(30000, 1001)
    images = np.linspace(-0.01, 1.01, 4 * 64 * 64 * 3, dtype=np.float64).reshape(4, 64, 64, 3)
    if compact:
        images = (np.arange(4 * 64 * 64 * 3) % 256).reshape(4, 64, 64, 3).astype(np.float32) / 255
    value = assemble_video(
        images.astype(np.float16).astype(np.float32) if compact else images,
        fps=fps,
        bit_depth=str(depth),
        color_space=color,
    )
    expected = _source_style_video(
        images, fps=fps, depth=depth, color=color, crf=crf, preset=preset
    )
    actual = io.BytesIO()
    save_video_stream(
        value,
        actual,
        codec="h264",
        crf=crf,
        preset=preset,
        source_components=True,
    )
    assert cast(dict[str, object], value["probe"])["fps"] == fps
    with av.open(io.BytesIO(actual.getvalue()), mode="r") as container:
        stream = container.streams.video[0]
        assert stream.average_rate == Fraction(2997, 100)
        assert stream.pix_fmt == ("yuv420p10le" if depth > 8 else "yuv420p")
        assert (
            stream.codec_context.color_primaries,
            stream.codec_context.color_trc,
            stream.codec_context.colorspace,
            stream.codec_context.color_range,
        ) == {"sRGB": (1, 13, 1, 1), "HDR PQ": (9, 16, 9, 1)}[color]
    assert len(_packets(actual.getvalue())) == len(_packets(expected))
    assert _x264_options(actual.getvalue()) == _x264_options(expected)
    np.testing.assert_array_equal(
        disassemble_video(video_from_source(actual.getvalue()))["images"],
        disassemble_video(video_from_source(expected))["images"],
    )


def test_av1_file_defaults_preserve_timestamps_and_explicit_crf() -> None:
    value = assemble_video(
        np.random.default_rng(97).integers(0, 256, (4, 64, 64, 3), dtype=np.uint8), fps=30
    )
    defaults, explicit_default, explicit = io.BytesIO(), io.BytesIO(), io.BytesIO()
    save_video_stream(value, defaults, container="mkv", codec="av1")
    save_video_stream(value, explicit_default, container="mkv", codec="av1", crf=24)
    save_video_stream(value, explicit, container="mkv", codec="av1", crf=18)
    assert _packets(defaults.getvalue()) == _packets(explicit_default.getvalue())
    assert _packets(defaults.getvalue()) != _packets(explicit.getvalue())
    for encoded in (defaults, explicit_default, explicit):
        with av.open(io.BytesIO(encoded.getvalue()), mode="r") as container:
            frames = list(container.decode(video=0))
            assert len(frames) == 4
            for i, frame in enumerate(frames):
                assert frame.pts is not None and frame.time_base is not None
                assert frame.pts * frame.time_base == Fraction(round(i * 1000 / 30), 1000)


@pytest.mark.parametrize("encoded", (False, True))
def test_public_pixel_iterator_applies_edits_to_components_and_encoded_video(encoded: bool) -> None:
    from dinkster_api.v1 import iter_video_pixels

    pixels = np.arange(4 * 4 * 6 * 3, dtype=np.uint16).reshape(4, 4, 6, 3).astype(np.uint8)
    video = assemble_video(pixels, fps=Fraction(5))
    if encoded:
        output = io.BytesIO()
        save_video_stream(video, output, codec="ffv1", container="mkv")
        video = video_from_source(output.getvalue())
    video = edit_video(video, {"trim": {"start_time": Fraction(1, 5), "duration": Fraction(2, 5)}})
    video = edit_video(video, {"crop": {"x": 2, "y": 2, "width": 4, "height": 2}})
    frames = iter_video_pixels(video)
    try:
        actual = list(frames)
    finally:
        frames.close()
    assert [time for time, _pixels in actual] == [Fraction(0), Fraction(1, 5)]
    expected = pixels[1:3, 2:4, 2:6].astype(np.float32) / 255
    for (_time, frame), wanted in zip(actual, expected, strict=True):
        assert frame.dtype == np.float32
        np.testing.assert_array_equal(frame, wanted)


@pytest.mark.parametrize("encoded", (False, True))
@pytest.mark.parametrize("reverse", (False, True))
def test_shared_resize_preserves_pixels_across_video_readers_and_saving(
    encoded: bool, reverse: bool
) -> None:
    from PIL import Image

    y, x = np.indices((46, 70))
    pixels = np.stack(
        [
            np.stack(
                ((x * 13 + i * 19) % 256, (y * 29 + i * 7) % 256, ((x + y) * 37 + i * 11) % 256),
                axis=-1,
            )
            for i in range(3)
        ]
    ).astype(np.uint8)
    value = assemble_video(pixels, fps=12)
    if encoded:
        output = io.BytesIO()
        save_video_stream(value, output, codec="ffv1", container="mkv")
        value = video_from_source(output.getvalue())
    original_probe = dict(cast(Mapping[str, object], value["probe"]))
    if reverse:
        value = edit_video(value, {"reverse": {}})
    value = edit_video(
        value,
        {"resize": {"width": 44, "height": 28, "method": "lanczos", "fit": "crop"}},
    )
    value = decode_video(encode_video(value))
    expected = (
        np.stack(
            [
                np.asarray(
                    Image.fromarray(frame)
                    .crop((0, 1, 70, 45))
                    .resize((44, 28), Image.Resampling.LANCZOS)
                )
                for frame in (pixels[::-1] if reverse else pixels)
            ]
        ).astype(np.float32)
        / 255
    )
    facts = effective_video_facts(value)
    assert (facts["width"], facts["height"], facts["frame_count"], facts["fps"]) == (
        44,
        28,
        3,
        None if encoded and reverse else Fraction(12),
    )
    assert value["probe"] == original_probe
    np.testing.assert_array_equal(np.stack([p for _, p in iter_video_pixels(value)]), expected)
    for deferred in (False, True):
        np.testing.assert_array_equal(
            image_input(disassemble_video(value, deferred=deferred)["images"]), expected
        )
    output = io.BytesIO()
    save_video_stream(value, output, codec="ffv1", container="mkv")
    np.testing.assert_array_equal(
        image_input(disassemble_video(video_from_source(output.getvalue()))["images"]), expected
    )
    with pytest.raises(ValueError, match="unsupported resize method"):
        edit_video(value, {"resize": {"width": 44, "height": 28, "method": "unknown"}})


@pytest.mark.parametrize(("depth", "codec"), ((8, "libx264"), (10, "libx264"), (8, "libvpx")))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("components", (False, True))
def test_ffmpeg_resize_filters_yuv_before_rgb_across_readers(
    depth: int, codec: str, reverse: bool, components: bool
) -> None:
    from dinkster_api.v1 import open_media_window

    data = _source(
        depth=depth,
        patterned=True,
        codec=codec,
        container="matroska" if codec == "libvpx" else "mp4",
    )
    expected = []
    source_pixels = []
    with av.open(io.BytesIO(data), mode="r") as container:
        graph = None
        for frame in container.decode(video=0):
            if codec == "libvpx":
                frame.colorspace = 9
            if components:
                pixels = frame.to_ndarray(format="rgb24")
                source_pixels.append(pixels)
                original = frame
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts, frame.time_base = original.pts, original.time_base
            if graph is None:
                graph = Graph()
                graph.link_nodes(
                    graph.add_buffer(
                        width=frame.width,
                        height=frame.height,
                        format=frame.format,
                        time_base=frame.time_base,
                    ),
                    graph.add("crop", "if(gt(23/15,a),iw,ih*23/15):if(gt(23/15,a),iw*15/23,ih)"),
                    graph.add("scale", "23:15"),
                    graph.add("format", "rgba64le"),
                    graph.add("buffersink"),
                )
                graph.configure()
            graph.push(frame)
            expected.append(graph.pull().to_ndarray()[..., :3].astype(np.float32) / 65535)
    expected = np.stack(expected)
    source = (
        assemble_video(np.stack(source_pixels), fps=10) if components else video_from_source(data)
    )
    if codec != "libvpx":
        expected = expected[[2, 5, 8]]
        source = edit_video(
            source,
            {
                "frames": {
                    "start_frame": 2,
                    "frame_count": 8,
                    "pick": {"kind": "every-nth", "nth": 3},
                }
            },
        )
    if reverse:
        source = edit_video(source, {"reverse": {}})
        expected = expected[::-1]
    value = edit_video(
        source,
        {
            "resize": {
                "width": 23,
                "height": 15,
                "method": "bicubic",
                "kernel": "ffmpeg",
                "fit": "crop",
            }
        },
    )
    value = decode_video(encode_video(value))
    np.testing.assert_array_equal(np.stack([p for _, p in iter_video_pixels(value)]), expected)
    for deferred in (False, True):
        images = disassemble_video(value, deferred=deferred)["images"]
        np.testing.assert_array_equal(image_input(images), expected)
        with open_media_window(images) as reader:
            np.testing.assert_array_equal(reader.read(2, 1, normalize=False), expected[2:3])
            np.testing.assert_array_equal(reader.read(0, 2), expected[:2])


def test_explicit_shared_resize_keeps_unchanged_size_precision_consistent() -> None:
    from dinkster_values import annotate_image

    pixels = np.broadcast_to(np.array([8193, 16385, 32769], np.uint16), (2, 4, 6, 3)).copy()
    value = assemble_video(
        annotate_image(pixels, color={"primaries": 1, "transfer": 13, "range": 2, "bit_depth": 16}),
        fps=12,
    )
    output = io.BytesIO()
    save_video_stream(value, output, codec="ffv1", container="mkv")
    value = edit_video(
        video_from_source(output.getvalue()),
        {"resize": {"width": 6, "height": 4, "method": "lanczos"}},
    )
    expected = np.broadcast_to(np.array([31, 63, 127], np.float32) / 255, (2, 4, 6, 3))
    np.testing.assert_array_equal(np.stack([p for _, p in iter_video_pixels(value)]), expected)
    for deferred in (False, True):
        np.testing.assert_array_equal(
            image_input(disassemble_video(value, deferred=deferred)["images"]), expected
        )


def test_public_pixel_iterator_early_close_releases_encoded_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_api.v1 import iter_video_pixels

    data = _source()
    vault = AssetVault(tmp_path)
    digest = digest_bytes(data)
    with vault.writer(digest) as writer:
        writer.write(data)
        writer.commit()
    video = video_from_source(AssetRef(digest, "source.mp4", len(data), resolver=vault))
    opened: list[BinaryIO] = []
    original = AssetRef.open

    def track_open(ref: AssetRef) -> BinaryIO:
        handle = original(ref)
        opened.append(handle)
        return handle

    monkeypatch.setattr(AssetRef, "open", track_open)
    frames = iter_video_pixels(video)
    try:
        timestamp, pixels = next(frames)
        assert timestamp == 0
        assert pixels.shape == (32, 64, 3)
        assert opened and any(not handle.closed for handle in opened)
    finally:
        frames.close()
    assert all(handle.closed for handle in opened)


def test_asset_codec_does_not_open_and_rebinds_at_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _source()
    vault = AssetVault(tmp_path)
    digest = digest_bytes(data)
    with vault.writer(digest) as writer:
        writer.write(data)
        writer.commit()
    ref = AssetRef(digest, "source.mp4", len(data), resolver=vault)
    value = video_from_source(ref)
    with monkeypatch.context() as patch:
        patch.setattr(
            AssetRef, "open", lambda self: pytest.fail("serialization must not open source")
        )
        encoded = encode_video(value)
        assert len(encoded) < 2000
    registry = TypeRegistry()
    register_video_value_type(registry, VIDEO_TYPE, vault)
    decoded = registry.spec(VIDEO_TYPE).decode(encoded)
    audio_refs = []
    for count in (16, 24):
        buffer = io.BytesIO()
        buffer.write(struct.pack("<Q", 8000))
        np.save(buffer, np.ones((1, 1, count), np.float32), allow_pickle=False)
        audio_data = buffer.getvalue()
        audio_digest = digest_bytes(audio_data)
        with vault.writer(audio_digest) as writer:
            writer.write(audio_data)
            writer.commit()
        audio_refs.append(AssetRef(audio_digest, "track.pcm", len(audio_data), resolver=vault))
    component = assemble_video(
        np.zeros((1, 32, 64, 3), np.uint8), fps=10, audio=audio_from_source(audio_refs[0])
    )
    compound = {
        **value,
        "edits": [{"concat": [component]}],
        "complete_audio": audio_from_source(audio_refs[1]),
    }
    wrapped = registry.wrap(VIDEO_TYPE, compound)
    assert value_asset_references({"video": wrapped}, complete_registry=registry) == {
        item.digest: item for item in (ref, *audio_refs)
    }
    compound_wire = encode_video(compound)
    validate_video_encoded(compound_wire, wrapped.meta.entries)
    restored = registry.wrap(VIDEO_TYPE, decode_video(compound_wire))
    assert value_asset_references({"video": restored}, complete_registry=registry) == {
        item.digest: item for item in (ref, *audio_refs)
    }
    with pytest.raises(ValueError, match="asset_refs"):
        validate_video_encoded(
            compound_wire,
            {key: item for key, item in wrapped.meta.entries.items() if key != "asset_refs"},
        )
    with monkeypatch.context() as patch:
        patch.setattr(AssetRef, "open", lambda self: pytest.fail("admitted edits must not probe"))
        assert video_meta(decoded)["asset_refs"] == [ref.to_wire()]
        edit_video(decoded, {"trim": {"start_time": 0.5, "duration": 1}})
        conflicting = {
            **value,
            "edits": [{"concat": [{**value, "source": {**ref.to_wire(), "size": ref.size + 1}}]}],
        }
        with pytest.raises(ValueError, match="size"):
            video_meta(conflicting)
        with pytest.raises(ValueError, match="size"):
            video_meta(decode_video(encode_video(conflicting)))
    result = io.BytesIO()
    save_video_stream(decoded, result)
    assert result.getvalue() == data


@pytest.mark.parametrize("depth", [8, 10])
def test_exact_closed_trim_copies_packet_payloads(
    depth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_video_runtime import runtime

    data = _source(depth=depth)
    value = edit_video(video_from_source(data), {"trim": {"start_time": 0.5, "duration": 1}})
    monkeypatch.setattr(runtime, "_decoded_video", lambda *a: pytest.fail("safe trim must copy"))
    output = io.BytesIO()
    save_video_stream(value, output)
    assert _packets(output.getvalue()) == _packets(data)[5:15]
    facts = cast(dict[str, Any], video_from_source(output.getvalue())["probe"])
    assert facts["bit_depth"] == depth
    assert facts["duration"] == 1
    if depth == 10:
        assert [facts[k] for k in ("primaries", "transfer", "matrix", "range")] == [9, 18, 9, 1]


def test_non_packet_aligned_trim_transcodes_without_snapping() -> None:
    value = edit_video(
        video_from_source(_source()), {"trim": {"start_time": 0.11, "duration": 0.4}}
    )
    output = io.BytesIO()
    save_video_stream(value, output)
    decoded = disassemble_video(video_from_source(output.getvalue()))
    assert decoded["frame_count"] == 4
    images = cast(np.ndarray, image_input(decoded["images"]))
    assert np.max(np.abs(images[:, 0, 0, 0] - np.arange(2, 6) * 10 / 255)) < 0.02


def test_fractional_float_trim_frame_origin_preserves_real_offsets() -> None:
    from dinkster_video_runtime.renditions import render_frame

    pixels = np.zeros((43, 4, 32, 3), dtype=np.uint8)
    pixels[40, :, :, 0] = 255
    encoded = io.BytesIO()
    with av.open(encoded, "w", format="mp4") as opened:
        output = cast(Any, opened)
        stream = output.add_stream("libx264", rate=12)
        stream.width, stream.height, stream.pix_fmt = 32, 4, "yuv420p"
        stream.codec_context.thread_count = 1
        for index, array in enumerate(pixels):
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 12)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    source = video_from_source(encoded.getvalue())
    boundary = Fraction(40, 12)
    for start in (40 / 12, 40 / 12 - 1e-6, 40 / 12 + 1e-6):
        trimmed = edit_video(source, {"trim": {"start_time": start}})
        expected = Fraction(0) if start == float(boundary) else boundary - Fraction(str(start))
        rendition = render_frame(trimmed, {"frame": "0"})
        assert rendition.frame_index == 0
        assert rendition.frame_time == float(max(0, expected))
        frames = list(iter_video_pixels(trimmed))
        assert frames[0][0] == expected
        assert frames[0][1][0, 0, 0] > 0.9
        assert frames[1][0] == Fraction(41, 12) - Fraction(str(start))


@pytest.mark.parametrize("first", [0, 4])
@pytest.mark.parametrize("origin", [0, 2])
def test_fractional_encoded_trim_uses_half_open_stream_ticks(first: int, origin: int) -> None:
    from dinkster_video_runtime import iter_video_pixels
    from dinkster_video_runtime.renditions import render_frame, render_source_frame

    rate = Fraction(30000, 1001)
    pixels = (np.arange(7 * 4 * 32 * 3).reshape(7, 4, 32, 3) % 251).astype(np.uint8)
    encoded = io.BytesIO()
    save_video_stream(assemble_video(pixels, fps=rate), encoded, codec="ffv1", container="mkv")
    if origin:
        shifted = io.BytesIO()
        with (
            av.open(io.BytesIO(encoded.getvalue()), "r") as source,
            av.open(shifted, "w", format="matroska") as destination,
        ):
            target = cast(Any, destination).add_stream_from_template(source.streams.video[0])
            for packet in source.demux(video=0):
                if packet.dts is not None:
                    assert packet.pts is not None
                    shift = int(Fraction(origin) / packet.time_base)
                    packet.pts += shift
                    packet.dts += shift
                    packet.stream = target
                    destination.mux(packet)
        encoded = shifted
    value = video_from_source(encoded.getvalue())
    assert cast(dict[str, Any], value["probe"])["start_time"] == origin
    assert cast(dict[str, Any], value["probe"])["time_base"] == Fraction(1, 1000)
    assert cast(dict[str, Any], value["probe"])["duration"] == origin + Fraction(233, 1000)
    start, duration = first / rate, 3 / rate
    selected_duration = min(duration, origin + Fraction(233, 1000) - start)
    trimmed = edit_video(value, {"trim": {"start_time": start, "duration": duration}})
    # Fixed F truncates these bounds to ticks: head [0,100), tail [133,233).
    expected = pixels[first : first + 3].astype(np.float32) / 255
    frames = list(iter_video_pixels(trimmed))
    np.testing.assert_array_equal(np.stack([array for _, array in frames]), expected)
    source_ticks = [0, 33, 67] if first == 0 else [133, 167, 200]
    assert [time for time, _ in frames] == [Fraction(tick, 1000) - start for tick in source_ticks]
    # The opening picture can straddle the cut. Public clip time begins at
    # zero while execution retains its negative PTS and exact later offsets.
    for render in (render_frame, render_source_frame):
        for selector in ("0", "0s"):
            picture = render(trimmed, {"frame": selector})
            assert (picture.frame_index, picture.frame_time) == (0, 0.0)
    decoded = disassemble_video(trimmed)
    np.testing.assert_array_equal(image_input(decoded["images"]), expected)
    assert decoded["duration"] == float(selected_duration)
    assert decoded["fps"] == float(rate)
    assert effective_video_facts(trimmed)["duration"] == selected_duration
    chained = edit_video(
        edit_video(value, {"trim": {"start_time": 0, "duration": 7 / rate}}),
        {"trim": {"start_time": start, "duration": duration}},
    )
    np.testing.assert_array_equal(disassemble_video(chained)["images"], decoded["images"])
    saved = io.BytesIO()
    save_video_stream(trimmed, saved, codec="ffv1", container="mkv")
    np.testing.assert_array_equal(
        image_input(disassemble_video(video_from_source(saved.getvalue()))["images"]), expected
    )
    assert value["edits"] == []


@pytest.mark.parametrize("encoded", [False, True])
def test_fractional_trim_keeps_rational_timeline_and_audio_samples(encoded: bool) -> None:
    from dinkster_video_runtime import iter_video_pixels
    from dinkster_video_runtime.runtime import iter_video_audio

    rate = Fraction(30000, 1001)
    pixels = (np.arange(7 * 4 * 32 * 3).reshape(7, 4, 32, 3) % 251).astype(np.uint8)
    pcm = np.arange(2 * 12000, dtype=np.float32).reshape(1, 2, 12000) / 32768
    value = assemble_video(pixels, fps=rate, audio={"waveform": pcm, "sample_rate": 48000})
    if encoded:
        output = io.BytesIO()
        save_video_stream(value, output, codec="ffv1", container="mkv")
        value = video_from_source(output.getvalue())
    start, duration = 4 / rate, 3 / rate
    trimmed = edit_video(value, {"trim": {"start_time": start, "duration": duration}})
    frames = list(iter_video_pixels(trimmed))
    expected_times = (
        [Fraction(tick, 1000) - start for tick in (133, 167, 200)]
        if encoded
        else [0, 1 / rate, 2 / rate]
    )
    assert [time for time, _ in frames] == expected_times
    np.testing.assert_array_equal(
        np.stack([array for _, array in frames]), pixels[4:].astype(np.float32) / 255
    )
    audio = list(iter_video_audio(trimmed))
    assert audio[0][0] == Fraction(6407, 48000) - start
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in audio], axis=1), pcm[0, :, 6407:11212]
    )
    assert effective_video_facts(trimmed)["duration"] == duration
    assert value["edits"] == []


@pytest.mark.parametrize("edit", [{"crop": {}}, {"scale": {"width": 64, "height": 32}}])
def test_full_frame_edits_keep_source_copy(
    edit: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _source(depth=10)
    value = edit_video(video_from_source(data), edit)
    monkeypatch.setattr(av, "open", lambda *a, **kw: pytest.fail("no-op edits must not decode"))
    output = io.BytesIO()
    save_video_stream(value, output)
    assert output.getvalue() == data


def test_stretched_video_keeps_odd_dimensions() -> None:
    images = np.broadcast_to(np.array([13, 71, 203], dtype=np.uint8), (2, 4, 6, 3)).copy()
    value = edit_video(
        assemble_video(images, fps=8),
        {"scale": {"width": 7, "height": 5, "fit": "stretch", "interpolation": "nearest"}},
    )
    result = disassemble_video(value)["images"]
    np.testing.assert_array_equal(result, np.broadcast_to([13, 71, 203], (2, 5, 7, 3)))
    facts = effective_video_facts(value)
    assert (facts["width"], facts["height"]) == (7, 5)


def test_deferred_components_are_exact_across_codec_and_cropped() -> None:
    images = np.random.default_rng(5).random((8, 32, 64, 4), dtype=np.float32)
    value = assemble_video(images, fps=8, bit_depth="10", color_space="HDR PQ")
    value = edit_video(value, {"crop": {"x": 11, "y": 3, "width": 24, "height": 20}})
    result = disassemble_video(decode_video(encode_video(value)))
    assert np.array_equal(cast(np.ndarray, result["images"]), images[:, 2:22, 10:34])
    assert result["bit_depth"] == 10
    assert result["color_space"] == "HDR PQ"
    registry = TypeRegistry()
    register_video_value_type(registry, VIDEO_TYPE)
    assert (
        value_asset_references(
            {"video": registry.wrap(VIDEO_TYPE, value)}, complete_registry=registry
        )
        == {}
    )


def test_concat_matches_templates_and_spatial_dimensions() -> None:
    value = video_from_source(_source())
    joined = edit_video(value, {"concat": [value]})
    output = io.BytesIO()
    save_video_stream(joined, output)
    assert _packets(output.getvalue()) == _packets(_source()) * 2
    different = video_from_source(_source(depth=10))
    incompatible = edit_video(value, {"concat": [different]})
    with pytest.raises(ValueError, match="identical"):
        save_video_stream(incompatible, io.BytesIO())


def test_public_concatenate_video_encodes_components_and_preserves_soundtrack() -> None:
    first = assemble_video(np.zeros((2, 16, 16, 3), np.uint8), fps=2)
    second = assemble_video(np.full((2, 16, 16, 3), 255, np.uint8), fps=2)
    audio = {"waveform": np.ones((1, 1, 48000), np.float32), "sample_rate": 48000}
    joined = concatenate_video([first, second], complete_audio=audio)
    assert "components" not in joined
    assert joined["complete_audio"] != audio
    result = disassemble_video(joined)
    assert result["frame_count"] == 4
    images = cast(np.ndarray, result["images"])
    np.testing.assert_array_equal(images[0], np.zeros((16, 16, 3), np.uint8))
    np.testing.assert_allclose(images[-1], 255, atol=1)
    assert result["audio"] is not None
    saved = io.BytesIO()
    save_video_stream(joined, saved, container="mkv", codec="ffv1")
    assert cast(dict[str, Any], video_from_source(saved.getvalue())["probe"])["audio"]


@pytest.mark.parametrize("count", (64, 65, 100))
def test_public_concatenate_video_limits_direct_inputs_not_unrelated_trees(count: int) -> None:
    source = video_from_source(_source())
    joined = decode_video(encode_video(concatenate_video([source] * count)))
    # Hand-derived: the local source fixture has 20 frames per clip.
    assert effective_video_facts(joined)["frame_count"] == 20 * count
    with pytest.raises(ValueError, match="1 and 100"):
        concatenate_video([source] * 101)


def test_public_concatenate_video_preserves_nonflattened_first_clip_edits() -> None:
    from dinkster_values.audio_codec import audio_window

    source = video_from_source(_source())
    trimmed = edit_video(source, {"trim": {"start_time": 0.5, "duration": 0.5}})
    # Hand-derived: attaching audio after the source trim starts at sample zero.
    waveform = np.repeat(np.array([0.125, 0.5], np.float32), 4000)[None, None]
    single = concatenate_video(
        [trimmed], complete_audio={"waveform": waveform, "sample_rate": 8000}
    )
    multiple = concatenate_video([trimmed, source])
    assert effective_video_facts(single)["frame_count"] == 5
    assert effective_video_facts(multiple)["frame_count"] == 25
    np.testing.assert_array_equal(
        audio_window(disassemble_video(single)["audio"], 0, 4000)["waveform"],
        waveform[..., :4000],
    )
    assert cast(np.ndarray, disassemble_video(multiple)["images"]).shape[0] == 25


@pytest.mark.parametrize("inherited", (False, True))
@pytest.mark.parametrize(
    ("windows", "start", "count"),
    [([(1, 1)], 48000, 48000), ([(0.5, 1.5), (-0.5, 0.5)], 72000, 24000)],
)
def test_complete_soundtrack_follows_post_concat_trims(
    inherited: bool,
    windows: list[tuple[float, float]],
    start: int,
    count: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinkster_assets.value import bind_video_value
    from dinkster_values.audio_codec import audio_window
    from dinkster_video_runtime.runtime import iter_video_audio

    # Hand-derived local fixture: two one-second clips, 48kHz mono audio
    # changing every quarter second. The windows select [1,2) or [1.5,2).
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path))
    waveform = np.repeat(np.arange(8, dtype=np.float32) / 16, 12000)[None, None]
    first = assemble_video(np.zeros((2, 16, 16, 3), np.uint8), fps=2)
    second = assemble_video(np.full((2, 16, 16, 3), 255, np.uint8), fps=2)
    joined = concatenate_video(
        [first, second],
        codec="ffv1",
        complete_audio={"waveform": waveform, "sample_rate": 48000},
    )
    if inherited:
        joined = concatenate_video([joined])
    for offset, duration in windows:
        joined = edit_video(joined, {"trim": {"start_time": offset, "duration": duration}})
    joined = bind_video_value(
        decode_video(encode_video(bind_video_value(joined))), AssetVault(tmp_path)
    )
    expected = waveform[..., start : start + count]
    result = disassemble_video(joined)
    np.testing.assert_array_equal(audio_window(result["audio"], 0, count)["waveform"], expected)
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in iter_video_audio(joined)], axis=1)[None],
        expected,
    )
    saved = io.BytesIO()
    save_video_stream(joined, saved, container="mkv", codec="ffv1")
    reloaded = video_from_source(saved.getvalue())
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in iter_video_audio(reloaded)], axis=1)[
            None
        ],
        expected,
    )
    assert cast(np.ndarray, result["images"]).shape[0] == count // 24000
    np.testing.assert_array_equal(result["images"], np.full((count // 24000, 16, 16, 3), 255))


@pytest.mark.parametrize("codec", ("h264", "ffv1"))
def test_concatenate_replaces_audio_without_changing_video_packets(
    codec: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # VideoFromList in comfy_api/latest/_input_impl/video_types.py at ComfyUI
    # bc5f880dbdd43e426077f42ccec53bb577ffee9f preserves compatible packets and
    # uses explicit complete_audio instead of carried tracks. Exact inputs:
    # two local 20-frame, 10-FPS fixtures (offsets 0 and 70), stereo 48kHz
    # constant +/-0.25 soundtrack. Expected 40 frames/192000 samples is hand-derived.
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path))
    data = [_source(offset=offset) for offset in (0, 70)]
    if codec == "ffv1":
        encoded = []
        for source in data:
            output = io.BytesIO()
            save_video_stream(video_from_source(source), output, container="mkv", codec=codec)
            encoded.append(output.getvalue())
        data = encoded
    waveform = np.full((1, 2, 240000), 0.25, np.float32)
    waveform[:, 1] *= -1
    value = concatenate_video(
        [video_from_source(source) for source in data],
        complete_audio={"waveform": waveform, "sample_rate": 48000},
    )
    output = io.BytesIO()
    save_video_stream(value, output, container="mkv")
    assert _packets(output.getvalue()) == [packet for source in data for packet in _packets(source)]
    from dinkster_assets.value import bind_video_value
    from dinkster_values.audio_codec import audio_window

    reloaded = bind_video_value(video_from_source(output.getvalue()), for_audio_extraction=True)
    result = disassemble_video(reloaded)
    assert result["frame_count"] == 40
    actual = audio_window(result["audio"], 0, 192000)["waveform"]
    assert actual.shape == (1, 2, 192000)
    if codec == "ffv1":
        np.testing.assert_array_equal(actual, waveform[..., :192000])
    else:
        assert actual[0, 0, 10000:180000].mean() > 0.2
        assert actual[0, 1, 10000:180000].mean() < -0.2


def test_concat_validates_templates_for_disassembly_and_accepts_matching_edits() -> None:
    value = video_from_source(_source())
    crop = {"crop": {"x": 4, "y": 2, "width": 32, "height": 16}}
    cropped = edit_video(value, crop)
    with pytest.raises(ValueError, match="effective dimensions"):
        edit_video(cropped, {"concat": [value]})
    joined = edit_video(cropped, {"concat": [cropped]})
    assert cast(np.ndarray, disassemble_video(joined)["images"]).shape == (40, 16, 32, 3)
    output = io.BytesIO()
    save_video_stream(joined, output)
    assert cast(
        np.ndarray, disassemble_video(video_from_source(output.getvalue()))["images"]
    ).shape == (40, 16, 32, 3)
    incompatible = edit_video(value, {"concat": [video_from_source(_source(depth=10))]})
    with pytest.raises(ValueError, match="identical"):
        disassemble_video(incompatible)


def test_edit_parameters_are_snapshots_not_caller_owned_mappings() -> None:
    crop = {"x": 4, "y": 2, "width": 32, "height": 16}
    value = edit_video(video_from_source(_source()), {"crop": crop})
    crop["width"] = 64
    assert cast(dict[str, Any], video_meta(value)["effective"])["width"] == 32


def test_disassembly_measures_missing_header_timing_without_mutating_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dinkster_values import video_codec

    data = _source()
    probe = dict(cast(dict[str, object], video_from_source(data)["probe"]))
    probe.update(fps=None, duration=None, duration_kind="unknown")
    monkeypatch.setattr(video_codec, "probe_video", lambda source: probe)
    value = video_from_source(data)
    result = disassemble_video(value)
    assert result["fps"] == 10
    assert result["duration"] == 2
    assert probe["fps"] is None and probe["duration"] is None


@pytest.mark.parametrize("in_process", (True, False))
def test_native_video_values_cross_ordinary_hosts_twice_with_layered_cache(
    tmp_path: Path, in_process: bool
) -> None:
    from dinkster_graph import Graph, GraphNode, Link
    from dinkster_values import VIDEO_EDIT_TYPE, effective_video_facts, video_source
    from video_native_value_nodes import register_public_types

    from dinkster.compose import PackSpec, ServingComposer

    edit = {"trim": {"duration": 1.0, "start_time": 0.5}, "unused": {"preserved": True}}
    trim_edit = {"trim": edit["trim"]}
    source = video_from_source(_source(depth=10))
    expected = edit_video(source, trim_edit)
    expected_facts = effective_video_facts(expected)
    expected_fingerprint = video_fingerprint(VIDEO_TYPE)(expected)

    registry = TypeRegistry()
    register_public_types(registry)
    video_spec = registry.spec(VIDEO_TYPE)
    edit_spec = registry.spec(VIDEO_EDIT_TYPE)
    register_public_types(registry)
    assert registry.spec(VIDEO_TYPE) is video_spec
    assert registry.spec(VIDEO_EDIT_TYPE) is edit_spec
    encoded_edit = edit_spec.encode(edit)
    assert (
        encoded_edit
        == b'{"trim": {"duration": 1.0, "start_time": 0.5}, "unused": {"preserved": true}}'
    )
    assert edit_spec.decode(encoded_edit) == edit

    async def scenario() -> None:
        fixture_manifest = Path(__file__).with_name("video-native-value-fixture.toml")
        composer = ServingComposer(
            cache_mode="layered",
            cache_dir=tmp_path / "cache",
            worker_env={
                "CUDA_VISIBLE_DEVICES": "",
                "DINKSTER_ACCELERATOR": "cpu",
                "PYTHONPATH": str(Path(__file__).parent),
            },
        )
        try:
            await composer.add_pack(
                PackSpec(
                    manifest=fixture_manifest,
                    host_types=register_public_types,
                    in_process=in_process,
                    worker_group=None if in_process else "video-native-value-fixture",
                    group_manifests=() if in_process else (fixture_manifest,),
                )
            )
            graph = Graph(
                nodes={
                    "source": GraphNode("video-native-value-fixture.source", {}),
                    "consumer": GraphNode(
                        "video-native-value-fixture.consumer",
                        {
                            "video": Link("source", "video"),
                            "video_edit": Link("source", "video_edit"),
                        },
                    ),
                    "reverse": GraphNode(
                        "video-native-value-fixture.consumer",
                        {
                            "video": Link("consumer", "edited"),
                            "video_edit": {"reverse": {"audio": "drop"}},
                        },
                    ),
                    "resample": GraphNode(
                        "video-native-value-fixture.consumer",
                        {
                            "video": Link("reverse", "edited"),
                            "video_edit": {"resample_fps": {"fps": 7.5}},
                        },
                    ),
                }
            )
            engine = composer.composition.make_engine(lambda _event: None)
            for repeat in range(2):
                result = await engine.run(graph, ["consumer", "resample"])
                assert result.outputs["consumer"]["video_edit"].resolve() == edit
                assert result.outputs["consumer"]["facts"].resolve() == json.dumps(
                    expected_facts, default=str, sort_keys=True
                )
                assert result.outputs["consumer"]["fingerprint"].resolve() == expected_fingerprint
                assert video_source(result.outputs["consumer"]["source"].resolve()) == _source(
                    depth=10
                )
                assert encode_video(result.outputs["consumer"]["edited"].resolve()) == encode_video(
                    expected
                )
                temporal = result.outputs["resample"]["edited"].resolve()
                frames = list(iter_video_pixels(temporal))
                assert [time for time, _ in frames] == [Fraction(2 * k, 15) for k in range(8)]
                source_pixels = cast(np.ndarray, disassemble_video(source)["images"])
                np.testing.assert_array_equal(
                    np.stack([pixels for _, pixels in frames]),
                    source_pixels[[14, 13, 12, 10, 9, 8, 6, 5]].astype(np.float32) / 65535,
                )
                assert disassemble_video(temporal)["duration"] == 1.0
                if repeat:
                    assert set(result.cached) == {"source", "consumer", "reverse", "resample"}
                else:
                    assert set(result.executed) == {"source", "consumer", "reverse", "resample"}
        finally:
            await composer.close()

    run_scenario(scenario())


def test_concat_trim_to_second_source_never_exports_first_source() -> None:
    first, second = _source(), _source(offset=60)
    joined = edit_video(video_from_source(first), {"concat": [video_from_source(second)]})
    selected = edit_video(joined, {"trim": {"start_time": 2, "duration": 2}})
    output = io.BytesIO()
    save_video_stream(selected, output)
    assert _packets(output.getvalue()) == _packets(second)
    assert _packets(output.getvalue()) != _packets(first)
    np.testing.assert_array_equal(
        disassemble_video(video_from_source(output.getvalue()))["images"],
        disassemble_video(selected)["images"],
    )


@pytest.mark.parametrize(
    "color,depth,kr",
    [(None, 8, 0.2126), ("sRGB", 8, 0.2126), ("HDR", 10, 0.2627), ("HDR PQ", 10, 0.2627)],
)
@pytest.mark.parametrize("source_components", [False, True])
def test_rgb_encode_uses_declared_yuv_matrix(
    color: str | None, depth: int, kr: float, source_components: bool
) -> None:
    from dinkster_values import annotate_image

    images = np.zeros((1, 32, 64, 3), np.float32)
    images[..., 0] = 1
    if color is None:
        images = annotate_image(images, color={"primaries": 2, "transfer": 2, "range": 0})
    output = io.BytesIO()
    save_video_stream(
        assemble_video(images, bit_depth=str(depth), color_space=color),
        output,
        crf=0,
        source_components=source_components,
    )
    with av.open(io.BytesIO(output.getvalue()), mode="r") as container:
        frame = next(container.decode(video=0))
        plane = frame.planes[0]
        y = np.frombuffer(plane, dtype=np.uint8 if depth == 8 else "<u2")
        y = y.reshape(plane.height, plane.line_size // (1 if depth == 8 else 2))[:, :64]
        expected = round((16 + 219 * kr) * 2 ** (depth - 8))
        assert np.max(np.abs(y.astype(int) - expected)) <= 1
        if color is None:
            assert (
                frame.color_primaries,
                frame.color_trc,
                frame.colorspace,
                frame.color_range,
            ) == (
                1,
                1,
                1,
                1,
            )


@pytest.mark.parametrize("depth", [8, 16])
@pytest.mark.parametrize("alpha", [False, True])
@pytest.mark.parametrize("encoded_source", [False, True])
def test_ffv1_explicit_output_depth_preserves_selected_precision(
    depth: int, alpha: bool, encoded_source: bool
) -> None:
    levels = np.array([1, 32639, 32897, 65535], np.uint16)[: 4 if alpha else 3]
    pixels = np.broadcast_to(levels, (2, 32, 64, len(levels))).copy()
    if alpha:
        pixels[:, :, :32, 3] = 0
    value = assemble_video(pixels.astype(np.float32) / 65535, fps=7)
    if encoded_source:
        source = io.BytesIO()
        save_video_stream(value, source, codec="ffv1", bit_depth="16")
        value = video_from_source(source.getvalue())
        expected_pixels = pixels.astype(np.float32) / 65535
        np.testing.assert_array_equal(
            np.stack([frame for _, frame in iter_video_pixels(value)]), expected_pixels
        )
        for deferred in (False, True):
            np.testing.assert_array_equal(
                image_input(disassemble_video(value, deferred=deferred)["images"]),
                expected_pixels,
            )
    original_depth = cast(dict[str, object], value["probe"])["bit_depth"]
    output = io.BytesIO()
    save_video_stream(
        value, output, codec="auto" if encoded_source else "ffv1", bit_depth=str(depth)
    )
    with av.open(io.BytesIO(output.getvalue()), mode="r") as container:
        stream = container.streams.video[0]
        assert stream.codec_context.codec.canonical_name == "ffv1"
        pixel_format = stream.codec_context.format
        assert pixel_format is not None
        assert pixel_format.components[0].bits == depth
        frames = list(container.decode(stream))
        assert len(frames) == 2
        assert [cast(int, frame.pts) * cast(Fraction, frame.time_base) for frame in frames] == [
            0,
            Fraction(143, 1000),
        ]
        actual = np.stack(
            [
                frame.to_ndarray(
                    format=("rgba64le" if alpha else "rgb48le")
                    if depth == 16
                    else "rgba"
                    if alpha
                    else "rgb24"
                )
                for frame in frames
            ]
        )
    # FFmpeg reduces decoded 16-bit RGB on a 256 scale; image quantization uses 255.
    reduced = [0, 127, 129 if encoded_source else 128, 255]
    expected = (
        pixels
        if depth == 16
        else np.broadcast_to(np.array(reduced, np.uint8)[: len(levels)], pixels.shape).copy()
    )
    if alpha:
        expected[:, :, :32, 3] = 0
    np.testing.assert_array_equal(actual, expected)
    assert cast(dict[str, object], value["probe"])["bit_depth"] == original_depth


@pytest.mark.parametrize("codec", ["h265", "av1"])
@pytest.mark.parametrize("depth", [8, 10])
def test_explicit_video_depth_writes_selected_420_format(codec: str, depth: int) -> None:
    pixels = np.random.default_rng(2165).random((2, 64, 96, 3), dtype=np.float32)
    value = assemble_video(
        pixels, fps=8, bit_depth="10" if depth == 8 else "8", chroma_subsampling="444"
    )
    original_probe = dict(cast(dict[str, object], value["probe"]))
    output = io.BytesIO()
    save_video_stream(value, output, codec=codec, bit_depth=str(depth))
    with av.open(io.BytesIO(output.getvalue()), mode="r") as container:
        stream = container.streams.video[0]
        assert stream.codec_context.codec.canonical_name == ("hevc" if codec == "h265" else "av1")
        expected_format = "yuv420p" if depth == 8 else "yuv420p10le"
        assert stream.codec_context.pix_fmt == expected_format
        frames = list(container.decode(stream))
        assert [frame.format.name for frame in frames] == [expected_format, expected_format]
        assert [cast(int, frame.pts) * cast(Fraction, frame.time_base) for frame in frames] == [
            0,
            Fraction(1, 8),
        ]
    assert value["probe"] == original_probe
    components = cast(dict[str, object], value["components"])
    assert components["chroma_subsampling"] == "444"
    assert components["bit_depth"] == (10 if depth == 8 else 8)


@pytest.mark.parametrize("source_kind", ["eager", "recorded", "file"])
@pytest.mark.parametrize("codec", ["h265", "av1", "prores"])
def test_opaque_rgba_keeps_explicit_video_format(source_kind: str, codec: str) -> None:
    from dinkster_values import edited_image_from_array

    rgb = np.random.default_rng(2517).integers(0, 256, (3, 64, 96, 3), dtype=np.uint8)
    rgba = np.concatenate([rgb, np.full((*rgb.shape[:-1], 1), 255, np.uint8)], axis=-1)

    def source(pixels: np.ndarray) -> dict[str, object]:
        if source_kind == "file":
            encoded = io.BytesIO()
            with av.open(encoded, "w", format="matroska") as opened:
                mux = cast(Any, opened)
                stream = mux.add_stream("ffv1", rate=8)
                stream.width, stream.height = 96, 64
                stream.pix_fmt = "bgra" if pixels.shape[-1] == 4 else "bgr0"
                for index, array in enumerate(pixels):
                    frame = av.VideoFrame.from_ndarray(
                        array, format="rgba" if pixels.shape[-1] == 4 else "rgb24"
                    )
                    frame.pts, frame.time_base = index, Fraction(1, 8)
                    for packet in stream.encode(frame):
                        mux.mux(packet)
                for packet in stream.encode():
                    mux.mux(packet)
            return video_from_source(encoded.getvalue())
        images = pixels.astype(np.float32) / 255
        return assemble_video(
            edited_image_from_array(images) if source_kind == "recorded" else images, fps=8
        )

    decoded = []
    for pixels in (rgb, rgba):
        value = source(pixels)
        original_probe = dict(cast(dict[str, object], value["probe"]))
        output = io.BytesIO()
        diagnostics: list[Mapping[str, object]] = []
        save_video_stream(
            value,
            output,
            codec=codec,
            bit_depth="8" if codec == "h265" else "10" if codec == "av1" else "auto",
            profile="lt" if codec == "prores" else "auto",
            on_diagnostic=diagnostics.append,
        )
        with av.open(io.BytesIO(output.getvalue()), mode="r") as container:
            stream = container.streams.video[0]
            assert stream.codec_context.codec.canonical_name == (
                "hevc" if codec == "h265" else codec
            )
            assert stream.codec_context.pix_fmt == (
                "yuv420p" if codec == "h265" else "yuv420p10le" if codec == "av1" else "yuv422p10le"
            )
            if codec == "prores":
                assert stream.codec_context.profile == "LT"
            frames = list(container.decode(stream))
            assert [cast(int, f.pts) * cast(Fraction, f.time_base) for f in frames] == [
                Fraction(index, 8) for index in range(3)
            ]
            decoded.append(np.stack([f.to_ndarray(format="rgb48le") for f in frames]))
        assert value["probe"] == original_probe
        assert not any("opacity" in str(report).lower() for report in diagnostics)
    np.testing.assert_array_equal(decoded[0], decoded[1])
    np.testing.assert_array_equal(rgba[..., :3], rgb)
    assert np.all(rgba[..., 3] == 255)

    rgba[-1, 5:19, 7:31, 3] = 127
    output = io.BytesIO()
    if codec == "prores":
        save_video_stream(source(rgba), output, codec="prores")
        with av.open(io.BytesIO(output.getvalue()), mode="r") as container:
            frames = list(container.decode(video=0))
            assert container.streams.video[0].codec_context.profile == "4444"
            assert np.all(frames[0].to_ndarray(format="rgba")[..., 3] == 255)
            alpha = frames[-1].to_ndarray(format="rgba")[5:19, 7:31, 3]
            assert np.all((alpha > 0) & (alpha < 255))
    else:
        diagnostics = []
        save_video_stream(
            source(rgba), output, codec=codec, bit_depth="8", on_diagnostic=diagnostics.append
        )
        assert [notice["code"] for notice in diagnostics] == ["transparency_over_black"]
        with av.open(io.BytesIO(output.getvalue()), mode="r") as container:
            assert container.streams.video[0].codec_context.codec.canonical_name == (
                "hevc" if codec == "h265" else codec
            )


def test_fractional_crf_reaches_h264_encoder_without_rounding() -> None:
    pixels = np.random.default_rng(174).integers(0, 256, (3, 32, 64, 3), dtype=np.uint8)
    value = assemble_video(pixels, fps=3)
    encoded: dict[float, bytes] = {}
    for crf in (18, 18.5, 19):
        output = io.BytesIO()
        save_video_stream(value, output, codec="h264", crf=crf)
        encoded[crf] = output.getvalue()
        # libx264 records its effective rate-control settings in the encoded SEI.
        assert f"crf={crf:.1f}".encode() in b"".join(_packets(encoded[crf]))
        with av.open(io.BytesIO(encoded[crf]), mode="r") as container:
            assert len(list(container.decode(video=0))) == 3
    assert _packets(encoded[18.5]) != _packets(encoded[18])
    assert _packets(encoded[18.5]) != _packets(encoded[19])


@pytest.mark.parametrize("codec,limit", [("h264", 51), ("vp9", 63)])
@pytest.mark.parametrize(
    "crf", [True, False, float("nan"), float("inf"), float("-inf"), -0.01, 10**1000]
)
def test_video_crf_rejects_nonfinite_boolean_and_out_of_range(
    codec: str, limit: int, crf: float
) -> None:
    value = assemble_video(np.zeros((1, 32, 64, 3), np.uint8))
    output = io.BytesIO()
    with pytest.raises(ValueError, match=f"crf must be a finite number in 0..{limit}"):
        save_video_stream(value, output, codec=codec, crf=crf)
    assert output.getvalue() == b""


def test_video_crf_unsupported_codec_policy_is_unchanged() -> None:
    value = assemble_video(np.zeros((1, 32, 64, 3), np.uint8))
    output = io.BytesIO()
    diagnostics: list[object] = []
    save_video_stream(value, output, codec="ffv1", crf=18.5, on_diagnostic=diagnostics.append)
    assert any(
        item["requested"] == {"crf": 18.5} and item["effective"] == {"crf": None, "codec": "ffv1"}
        for report in cast(list[dict[str, object]], diagnostics)
        for item in cast(list[dict[str, object]], report["substitutions"])
    )
    assert (
        cast(dict[str, object], video_from_source(output.getvalue())["probe"])["video_codec"]
        == "ffv1"
    )


@pytest.mark.parametrize("depth", [8, 10])
def test_av1_trim_uses_codec_identity_not_decoder_name(depth: int) -> None:
    value = assemble_video(
        np.zeros((3, 64, 64, 3), np.float32),
        fps=3,
        bit_depth=str(depth),
        color_space="HDR PQ" if depth == 10 else "sRGB",
    )
    encoded = io.BytesIO()
    save_video_stream(value, encoded, codec="av1", crf=20)
    source = video_from_source(encoded.getvalue())
    assert cast(dict[str, object], source["probe"])["video_codec"] == "av1"
    trimmed = edit_video(source, {"trim": {"start_time": 0.4, "duration": 0.4}})
    output = io.BytesIO()
    save_video_stream(trimmed, output)
    probe = cast(dict[str, object], video_from_source(output.getvalue())["probe"])
    assert probe["video_codec"] == "av1"
    assert probe["bit_depth"] == depth
    assert probe["frame_count"] == 1
    assert probe["color_space"] == ("HDR PQ" if depth == 10 else "sRGB")


@pytest.mark.parametrize(
    "matrix,depth,transfer,kr,kb",
    [(1, 8, 13, 0.2126, 0.0722), (9, 10, 18, 0.2627, 0.0593), (9, 10, 16, 0.2627, 0.0593)],
)
@pytest.mark.parametrize("full", [False, True])
def test_source_decode_and_spatial_encode_use_source_matrix_and_range(
    matrix: int, depth: int, transfer: int, kr: float, kb: float, full: bool
) -> None:
    # Independent YCbCr red samples, derived from the matrix coefficients, not an RGB roundtrip.
    unit = 2 ** (depth - 8)
    y_scale, c_scale = (2**depth - 1, 2**depth - 1) if full else (219 * unit, 224 * unit)
    levels = [
        round((0 if full else 16 * unit) + y_scale * kr),
        round(128 * unit - c_scale * kr / (2 * (1 - kb))),
        round(128 * unit + c_scale / 2),
    ]
    levels = [min(2**depth - 1, n) for n in levels]
    output = io.BytesIO()
    with av.open(output, "w", format="mp4") as opened:
        mux = cast(Any, opened)
        stream = mux.add_stream("libx264", rate=1)
        stream.width, stream.height = 64, 32
        stream.pix_fmt = "yuv420p" if depth == 8 else "yuv420p10le"
        stream.codec_context.thread_count = 1
        stream.codec_context.colorspace = matrix
        stream.codec_context.color_primaries = matrix
        stream.codec_context.color_trc = transfer
        stream.codec_context.color_range = 2 if full else 1
        stream.options = {"crf": "0"}
        frame = av.VideoFrame(64, 32, stream.pix_fmt)
        for plane, level in zip(frame.planes, levels, strict=True):
            plane.update(
                np.full(
                    plane.buffer_size // (1 if depth == 8 else 2),
                    level,
                    dtype=np.uint8 if depth == 8 else "<u2",
                ).tobytes()
            )
        frame.pts, frame.time_base = 0, Fraction(1)
        for packet in (*stream.encode(frame), *stream.encode()):
            mux.mux(packet)
    source = video_from_source(output.getvalue())
    pixels = cast(np.ndarray, image_input(disassemble_video(source)["images"]))
    np.testing.assert_allclose(pixels.mean(axis=(0, 1, 2)), [1, 0, 0], atol=0.01)
    cropped = edit_video(source, {"crop": {"width": 32, "height": 16}})
    encoded = io.BytesIO()
    save_video_stream(cropped, encoded, crf=0)
    with av.open(io.BytesIO(encoded.getvalue()), mode="r") as container:
        frame = next(container.decode(video=0))
        plane = frame.planes[0]
        y = np.frombuffer(plane, dtype=np.uint8 if depth == 8 else "<u2")
        y = y.reshape(plane.height, plane.line_size // (1 if depth == 8 else 2))[:, :32]
        assert np.max(np.abs(y.astype(int) - levels[0])) <= 1


@pytest.mark.parametrize("kind", ["mp4", "mov", "mkv"])
@pytest.mark.parametrize("path", ["remux", "cut", "transcode", "components"])
def test_video_custom_metadata_is_json_on_every_mux_path(kind: str, path: str) -> None:
    value = video_from_source(_source())
    if path in ("cut", "transcode"):
        value = edit_video(
            value, {"trim": {"start_time": 0.5 if path == "cut" else 0.11, "duration": 1}}
        )
    elif path == "components":
        value = assemble_video(np.zeros((2, 32, 64, 3), np.float32))
    output = io.BytesIO()
    workflow = {"nodes": [{"id": 1}], "enabled": True, "extra": None}
    save_video_stream(
        value, output, container=kind, metadata={"workflow": workflow, "custom": "retained"}
    )
    with av.open(io.BytesIO(output.getvalue())) as container:
        tags = {k.lower(): v for k, v in container.metadata.items()}
        assert tags["custom"] == "retained"
        assert json.loads(tags["workflow"]) == workflow


@pytest.mark.parametrize("field,replacement", [("width", 128), ("bit_depth", 10), ("alpha", True)])
@pytest.mark.parametrize("asset", [False, True])
def test_probe_claims_must_match_authorized_source(
    tmp_path: Path, field: str, replacement: object, asset: bool
) -> None:
    from dinkster_assets.value import bind_video_value

    data = _source()
    value = video_from_source(data)
    cast(dict[str, object], value["probe"])[field] = replacement
    vault = AssetVault(tmp_path)
    if asset:
        digest = digest_bytes(data)
        with vault.writer(digest) as writer:
            writer.write(data)
            writer.commit()
        value["source"] = AssetRef(digest, "source.mp4", len(data)).to_wire()
    with pytest.raises(ValueError, match="probe does not match source"):
        bind_video_value(value, vault)


@pytest.mark.parametrize(
    "invalid", ["unknown", "nested", "duplicate", "probe", "array", "dtype", "total"]
)
def test_invalid_video_tree_never_calls_component_decoder(
    invalid: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_values import video_codec

    value = assemble_video(np.zeros((2, 32, 64, 3), np.float32))
    data = encode_video(value)
    prefix = len(b"DINKSTER-VIDEO\x02")
    length = struct.unpack_from("<Q", data, prefix)[0]
    header = json.loads(data[prefix + 8 : prefix + 8 + length])
    body = data[prefix + 8 + length :]
    wire = header["video"]
    if invalid == "unknown":
        wire["edits"] = [{"unknown_op": {}}]
    elif invalid == "nested":
        child = json.loads(json.dumps(wire))
        child["components"]["images"]["chunk"] = 1
        child["edits"] = [{"unknown_op": {}}]
        wire["edits"] = [{"concat": [child]}]
        header["chunks"] *= 2
        body *= 2
    elif invalid == "duplicate":
        wire["edits"] = [{"concat": [json.loads(json.dumps(wire))]}]
    elif invalid == "probe":
        wire["probe"]["width"] = 128
    elif invalid == "array":
        wire["components"]["images"]["meta"]["shape"][0] = 1000
    elif invalid == "dtype":
        wire["components"]["images"]["meta"]["dtype"] = ">f4"
        body = body.replace(b"'<f4'", b"'>f4'", 1)
    else:
        body += b"extra"
    header = json.dumps(header).encode()
    damaged = data[:prefix] + struct.pack("<Q", len(header)) + header + body
    monkeypatch.setattr(
        video_codec, "decode_image_array", lambda *a: pytest.fail("decoder ran before preflight")
    )
    monkeypatch.setattr(
        video_codec, "decode_audio", lambda *a: pytest.fail("decoder ran before preflight")
    )
    with pytest.raises(ValueError):
        decode_video(damaged)


def test_alpha_source_codec_and_samples_survive_crop() -> None:
    data = io.BytesIO()
    pixels = np.zeros((32, 64, 4), np.uint8)
    pixels[..., :3] = (25, 50, 100)
    pixels[..., 3] = np.arange(64, dtype=np.uint8) * 4
    with av.open(data, "w", format="matroska") as opened:
        output = cast(Any, opened)
        stream = output.add_stream("ffv1", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 32, "bgra"
        for i in range(3):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgba")
            frame.pts, frame.time_base = i, Fraction(1, 10)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    value = edit_video(
        video_from_source(data.getvalue()), {"crop": {"x": 4, "y": 2, "width": 32, "height": 16}}
    )
    saved = io.BytesIO()
    save_video_stream(value, saved)
    result = video_from_source(saved.getvalue())
    probe = cast(dict[str, Any], result["probe"])
    assert (probe["video_codec"], probe["alpha"]) == ("ffv1", True)
    actual = cast(np.ndarray, image_input(disassemble_video(result)["images"]))
    np.testing.assert_array_equal(np.rint(actual[0] * 255).astype(np.uint8), pixels[2:18, 4:36])


def test_nested_video_source_preflight_and_remote_staging_fetch_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aiohttp import web
    from dinkster_graph import Graph, GraphNode, TypedLiteral
    from dinkster_protocol import Invocation
    from dinkster_server.preflight import graph_asset_names
    from test_remote import start_service, stop_service
    from test_remote_asset_staging import ENDPOINT_TOKEN, AssetHost
    from test_remote_job_assets import job_worker, write_assetpack_manifest

    data = _source()
    digest = digest_bytes(data)
    wire = AssetRef(digest, "source.mp4", len(data)).to_wire()
    clip = {**video_from_source(data), "source": wire}
    joined = edit_video(clip, {"concat": [clip]})
    graph = Graph(nodes={"n": GraphNode("apack.read", {"data": TypedLiteral(VIDEO_TYPE, joined)})})
    assert graph_asset_names(graph) == {digest: "source.mp4"}

    class VideoHost(AssetHost):
        async def _handle(self, request: web.Request) -> web.StreamResponse:
            self.requests += 1
            assert request.headers.get("Authorization") == f"Bearer {ENDPOINT_TOKEN}"
            assert request.match_info["digest"] == digest
            return web.Response(body=data)

    async def scenario() -> None:
        root = tmp_path / "daemon-vault"
        proc, host, port = await start_service(
            write_assetpack_manifest(tmp_path), tmp_path, "--asset-vault", str(root)
        )
        try:
            async with VideoHost() as endpoint:
                worker = job_worker(host, port, endpoint.endpoint)
                await worker.start()
                try:
                    registry = TypeRegistry()
                    register_video_value_type(registry, VIDEO_TYPE)
                    value = registry.wrap(VIDEO_TYPE, joined)
                    invocation = Invocation(
                        invocation_id="video",
                        node_id="n",
                        node_type="apack.read",
                        inputs={"data": value},
                        effective_schema=worker.schemas["apack.read"],
                    )
                    monkeypatch.setattr(
                        av,
                        "open",
                        lambda *a, **kw: pytest.fail("staging must not decode on producer"),
                    )
                    await worker._stage_job_assets(invocation)
                    await worker._stage_job_assets(invocation)
                    assert endpoint.requests == 1
                    stored = AssetVault(root).resolve(digest)
                    assert stored is not None and stored.read_bytes() == data
                finally:
                    await worker.close()
        finally:
            await stop_service(proc)

    run_scenario(scenario())


def _vfr_audio_clip(
    pts_ms: tuple[int, ...] = (0, 40, 140, 190, 350),
    width: int = 12,
    height: int = 8,
    duration_ms: int = 500,
) -> tuple[bytes, np.ndarray]:
    """Build a real irregular-timestamp FFV1 MKV clip with asymmetric RGB frames and mono FLAC."""
    import av

    frames = []
    for idx in range(len(pts_ms)):
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        for y in range(height):
            for x in range(width):
                arr[y, x, 0] = (idx * 41 + y * 19 + x * 7) % 256
                arr[y, x, 1] = (idx * 17 + y * 29 + x * 11 + 50) % 256
                arr[y, x, 2] = (idx * 23 + y * 13 + x * 31 + 100) % 256
        frames.append(arr)
    stacked = np.stack(frames)

    sample_rate = 48_000
    total_samples = sample_rate * duration_ms // 1000
    samples_i16 = (
        np.sin(2 * np.pi * 440.0 * np.arange(total_samples) / sample_rate) * 16_000
    ).astype(np.int16)

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="matroska") as out:
        vstream = cast(Any, out.add_stream("ffv1", rate=25))
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "bgr0"
        vstream.codec_context.time_base = Fraction(1, 1000)
        astream = cast(Any, out.add_stream("flac", rate=sample_rate))
        astream.layout = "mono"

        for t_ms, arr in zip(pts_ms, stacked, strict=True):
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="bgr0")
            vf.time_base = Fraction(1, 1000)
            vf.pts = t_ms
            for pkt in vstream.encode(vf):
                out.mux(pkt)
        for pkt in vstream.encode():
            out.mux(pkt)

        pos = 0
        while pos < total_samples:
            chunk = samples_i16[pos : pos + 1024]
            af = av.AudioFrame.from_ndarray(chunk[None, :], format="s16", layout="mono")
            af.sample_rate = sample_rate
            af.time_base = Fraction(1, sample_rate)
            af.pts = pos
            for pkt in astream.encode(af):
                out.mux(pkt)
            pos += len(chunk)
        for pkt in astream.encode():
            out.mux(pkt)
    return buf.getvalue(), stacked


def test_indexed_preview_keeps_variable_frame_times_and_aac_priming(tmp_path: Path) -> None:
    from dinkster_video_runtime.renditions import index_preview, render_preview

    source, _ = _vfr_audio_clip()
    fragments = render_preview(video_from_source(source), emit=lambda _: None)
    target = tmp_path / "indexed.mp4"
    index_preview(fragments, target)
    indexed = target.read_bytes()
    assert indexed.index(b"moov") < indexed.index(b"mdat")

    def samples(data: bytes) -> tuple[list[Fraction], list[tuple[int | None, bytes]]]:
        with av.open(io.BytesIO(data), "r") as video:
            times = [
                Fraction(frame.pts) * frame.time_base
                for frame in video.decode(video=0)
                if frame.pts is not None and frame.time_base is not None
            ]
        with av.open(io.BytesIO(data), "r") as audio:
            return times, [
                (frame.pts, frame.to_ndarray().tobytes()) for frame in audio.decode(audio=0)
            ]

    times, audio = samples(fragments)
    assert times == [Fraction(ms, 1000) for ms in (0, 40, 140, 190, 350)]
    assert audio[0][0] == 0
    assert samples(indexed) == (times, audio)


@pytest.mark.parametrize(
    ("edit", "indices", "times", "duration", "audio_indices"),
    [
        (
            {"select_range": {"start": 1, "stop": 4, "step": 2}},
            [1, 3],
            [Fraction(0), Fraction(1, 5)],
            Fraction(3, 10),
            list(range(10, 40)),
        ),
        (
            {"select_range": {"start": 1, "stop": 4, "step": 2, "timing": "pack"}},
            [1, 3],
            [Fraction(0), Fraction(1, 10)],
            Fraction(1, 5),
            [],
        ),
        (
            {"reverse": {}},
            [4, 3, 2, 1, 0],
            [Fraction(k, 10) for k in range(5)],
            Fraction(1, 2),
            list(range(49, -1, -1)),
        ),
        (
            {"repeat": {"times": 2}},
            [0, 1, 2, 3, 4, 0, 1, 2, 3, 4],
            [Fraction(k, 10) for k in range(10)],
            Fraction(1),
            list(range(50)) * 2,
        ),
        (
            {"repeat": {"times": 2, "order": "each_frame"}},
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
            [Fraction(k, 10) for k in range(10)],
            Fraction(1),
            [],
        ),
        (
            {"resample_fps": {"fps": Fraction(5)}},
            [0, 2, 4],
            [Fraction(0), Fraction(1, 5), Fraction(2, 5)],
            Fraction(1, 2),
            list(range(50)),
        ),
        (
            {"reinterpret_fps": {"fps": Fraction(5)}},
            [0, 1, 2, 3, 4],
            [Fraction(k, 5) for k in range(5)],
            Fraction(1),
            [],
        ),
    ],
)
def test_temporal_video_edits_keep_pixels_timing_and_audio_in_sync(
    edit: dict[str, object],
    indices: list[int],
    times: list[Fraction],
    duration: Fraction,
    audio_indices: list[int],
) -> None:
    from dinkster_video_runtime.runtime import iter_video_audio, iter_video_pixels

    pixels = np.arange(5 * 4 * 6 * 3, dtype=np.float32).reshape(5, 4, 6, 3) / 512
    waveform = np.arange(50, dtype=np.float32)[None, None] / 64
    base = assemble_video(
        pixels, fps=Fraction(10), audio={"waveform": waveform, "sample_rate": 100}
    )
    edited = edit_video(base, edit)
    decoded = list(iter_video_pixels(edited))
    assert [time for time, _ in decoded] == times
    np.testing.assert_array_equal(np.stack([frame for _, frame in decoded]), pixels[indices])
    assert effective_video_facts(edited)["duration"] == duration
    audio_frames = list(iter_video_audio(edited))
    if audio_indices:
        np.testing.assert_array_equal(
            np.concatenate([frame.to_ndarray() for _, frame in audio_frames], axis=1),
            waveform[0][:, audio_indices],
        )
    else:
        assert audio_frames == []

    restored = decode_video(encode_video(edited))
    assert video_fingerprint(VIDEO_TYPE)(restored) == video_fingerprint(VIDEO_TYPE)(edited)
    assert [time for time, _ in iter_video_pixels(restored)] == times
    saved = io.BytesIO()
    save_video_stream(edited, saved, container="mkv", codec="ffv1")
    reloaded = video_from_source(saved.getvalue())
    assert [time for time, _ in iter_video_pixels(reloaded)] == times


def test_temporal_video_composition_keeps_partial_last_interval_and_operation_order() -> None:
    from dinkster_video_runtime.runtime import iter_video_audio, iter_video_pixels

    pixels = np.arange(5 * 4 * 6 * 3, dtype=np.float32).reshape(5, 4, 6, 3) / 512
    waveform = np.arange(50, dtype=np.float32)[None, None] / 64
    base = assemble_video(
        pixels, fps=Fraction(10), audio={"waveform": waveform, "sample_rate": 100}
    )
    trimmed_reverse = edit_video(
        edit_video(base, {"trim": {"start_time": Fraction(1, 20), "duration": Fraction(4, 25)}}),
        {"reverse": {}},
    )
    trimmed_frames = list(iter_video_pixels(trimmed_reverse))
    assert [time for time, _ in trimmed_frames] == [Fraction(0), Fraction(1, 100)]
    np.testing.assert_array_equal(np.stack([frame for _, frame in trimmed_frames]), pixels[[2, 1]])
    assert effective_video_facts(trimmed_reverse)["duration"] is None
    assert disassemble_video(trimmed_reverse)["duration"] == 0.11
    np.testing.assert_array_equal(
        np.concatenate(
            [frame.to_ndarray() for _, frame in iter_video_audio(trimmed_reverse)], axis=1
        ),
        waveform[0, :, 10:21][:, ::-1],
    )
    resampled = edit_video(base, {"resample_fps": {"fps": Fraction(5)}})
    last_only = edit_video(resampled, {"select_range": {"start": 2, "stop": 3}})
    assert effective_video_facts(last_only)["duration"] == Fraction(1, 10)
    assert disassemble_video(last_only)["duration"] == 0.1
    reversed_video = edit_video(resampled, {"reverse": {}})
    frames = list(iter_video_pixels(reversed_video))
    assert [time for time, _ in frames] == [Fraction(0), Fraction(1, 10), Fraction(3, 10)]
    np.testing.assert_array_equal(np.stack([frame for _, frame in frames]), pixels[[4, 2, 0]])
    looped = io.BytesIO()
    save_video_stream(
        edit_video(reversed_video, {"repeat": {"times": 1, "audio": "drop"}}),
        looped,
        container="mkv",
        codec="ffv1",
        loop_count=1,
    )
    assert [time for time, _ in iter_video_pixels(video_from_source(looped.getvalue()))] == [
        Fraction(t, 10) for t in (0, 1, 3, 5, 6, 8)
    ]
    assert effective_video_facts(video_from_source(looped.getvalue()))["duration"] == 1

    edited = base
    for edit in (
        {"select_range": {"start": 1, "stop": 5, "step": 2}},
        {"reverse": {}},
        {"repeat": {"times": 2}},
        {"resample_fps": {"fps": Fraction(15, 2)}},
        {"rotate_90": {"clockwise": 1}},
    ):
        edited = edit_video(edited, edit)
    frames = list(iter_video_pixels(edited))
    assert [time for time, _ in frames] == [Fraction(2 * k, 15) for k in range(6)]
    np.testing.assert_array_equal(
        np.stack([frame for _, frame in frames]),
        np.rot90(pixels[[3, 3, 1, 3, 3, 1]], k=-1, axes=(1, 2)),
    )
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in iter_video_audio(edited)], axis=1),
        np.concatenate([waveform[0, :, 10:50][:, ::-1]] * 2, axis=1),
    )
    assert effective_video_facts(edited)["duration"] == Fraction(4, 5)
    windowed = edit_video(
        edit_video(base, {"reverse": {}}),
        {"frames": {"start_frame": 1, "frame_count": 3, "pick": {"kind": "every-nth", "nth": 2}}},
    )
    windowed_frames = list(iter_video_pixels(windowed))
    assert [time for time, _ in windowed_frames] == [Fraction(0), Fraction(1, 5)]
    np.testing.assert_array_equal(np.stack([frame for _, frame in windowed_frames]), pixels[[3, 1]])
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in iter_video_audio(windowed)], axis=1),
        np.pad(waveform[0, :, ::-1][:, 10:40], ((0, 0), (0, 10))),
    )


@pytest.mark.parametrize("order", ["whole_clip", "each_frame"])
@pytest.mark.parametrize("frame_count", [5, 6])
def test_selection_after_repetition_preserves_the_final_frame_interval(
    order: str, frame_count: int
) -> None:
    pixels = np.arange(frame_count * 4 * 6 * 3, dtype=np.float32).reshape(frame_count, 4, 6, 3)
    pixels /= 512
    selected = edit_video(assemble_video(pixels, fps=Fraction(10)), {"select_range": {"step": 2}})
    repeated = edit_video(selected, {"repeat": {"times": 2, "order": order}})
    last = edit_video(repeated, {"select_range": {"start": 5, "stop": 6}})
    duration = Fraction(frame_count - 4, 10)
    for value in (last, decode_video(encode_video(last))):
        assert effective_video_facts(value)["duration"] in (None, duration)
        assert disassemble_video(value)["duration"] == float(duration)
        resampled = edit_video(value, {"resample_fps": {"fps": 20}})
        frames = list(iter_video_pixels(resampled))
        assert [time for time, _ in frames] == [Fraction(k, 20) for k in range(frame_count * 2 - 8)]
        np.testing.assert_array_equal(
            np.stack([frame for _, frame in frames]),
            np.repeat(pixels[4:5], frame_count * 2 - 8, axis=0),
        )


@pytest.mark.parametrize(
    "edit",
    [
        {"select_range": {"start": 5}},
        {"select_range": {"stop": 6}},
        {"select_range": {"start": 2, "stop": 2}},
        {"select_range": {"step": 0}},
        {"select_range": {"step": True}},
        {"select_range": {"timing": "pack", "audio": "follow"}},
        {"repeat": {"times": 0}},
        {"repeat": {"times": 10**100}},
        {"repeat": {"times": 2, "order": "each_frame", "audio": "follow"}},
        {"resample_fps": {"fps": 0}},
        {"resample_fps": {"fps": 10**100}},
        {"reinterpret_fps": {"fps": Fraction(-1, 3)}},
        {"reinterpret_fps": {"fps": 24, "audio": "follow"}},
    ],
)
def test_temporal_video_refuses_invalid_bounds_limits_and_audio_modes(
    edit: dict[str, object],
) -> None:
    base = assemble_video(np.zeros((5, 4, 6, 3), dtype=np.float32), fps=10)
    with pytest.raises(ValueError, match="select_range|repeat|fps"):
        edit_video(base, edit)


def test_fragmented_preview_can_restart_after_aac_priming_without_shifting_frames() -> None:
    from dinkster_video_runtime.renditions import render_preview

    # A scene cut would insert a keyframe even without the startup fix.
    waveform = np.sin(np.arange(48000, dtype=np.float32) * 0.1)[None, None]
    source = assemble_video(
        np.zeros((8, 64, 96, 3), dtype=np.float32),
        fps=8,
        audio={"waveform": waveform, "sample_rate": 48000},
    )
    chunks: list[bytes] = []
    render_preview(source, emit=chunks.append)
    fragmented = b"".join(chunks)
    with av.open(io.BytesIO(fragmented), mode="r") as preview:
        frames = list(preview.decode(video=0))
        assert frames[1].key_frame
        assert [frame.time for frame in frames] == [index / 8 for index in range(8)]

    def audio(data: bytes) -> list[tuple[int | None, bytes]]:
        with av.open(io.BytesIO(data), mode="r") as preview:
            return [(packet.pts, bytes(packet)) for packet in preview.demux(audio=0) if packet.size]

    packets = audio(fragmented)
    assert packets and packets == audio(render_preview(source))


@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize("audio_duration_ms", [390, 500])
def test_temporal_video_edits_preserve_irregular_timing_and_trimmed_audio(
    attached: bool, audio_duration_ms: int
) -> None:
    from dinkster_values import audio_window
    from dinkster_video_runtime.renditions import render_preview
    from dinkster_video_runtime.runtime import iter_video_audio, iter_video_pixels

    encoded, pixels = _vfr_audio_clip(duration_ms=audio_duration_ms)
    base = video_from_source(encoded)
    waveform = np.arange(24000, dtype=np.float32)[None, None] / 32768
    if attached:
        base = concatenate_video(
            [base], complete_audio={"waveform": waveform, "sample_rate": 48000}
        )
    audio = np.concatenate([frame.to_ndarray() for _, frame in iter_video_audio(base)], axis=1)[
        :, :18720
    ]
    selected = edit_video(base, {"select_range": {"start": 1, "stop": 4, "step": 2}})
    selected_frames = list(iter_video_pixels(selected))
    assert [time for time, _ in selected_frames] == [Fraction(0), Fraction(3, 20)]
    np.testing.assert_array_equal(
        np.stack([frame for _, frame in selected_frames]), pixels[[1, 3]].astype(np.float32) / 255
    )
    assert effective_video_facts(selected)["duration"] is None
    assert effective_video_facts(selected)["fps"] is None
    assert disassemble_video(selected)["duration"] == 0.31
    with av.open(io.BytesIO(render_preview(selected)), mode="r") as preview:
        assert [
            Fraction(cast(int, frame.pts)) * cast(Fraction, frame.time_base)
            for frame in preview.decode(video=0)
        ] == [
            Fraction(0),
            Fraction(3, 20),
        ]
    trimmed = edit_video(selected, {"trim": {"duration": Fraction(1, 5)}})
    assert disassemble_video(trimmed)["duration"] == 0.2
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in iter_video_audio(trimmed)], axis=1),
        audio[:, 1920:11520],
    )
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in iter_video_audio(selected)], axis=1),
        audio[:, 1920:16800],
    )

    reversed_video = edit_video(base, {"reverse": {}})
    reversed_frames = list(iter_video_pixels(reversed_video))
    assert effective_video_facts(reversed_video)["duration"] is None
    assert disassemble_video(reversed_video)["duration"] == 0.39
    assert [time for time, _ in reversed_frames] == [
        Fraction(ms, 1000) for ms in (0, 40, 200, 250, 350)
    ]
    np.testing.assert_array_equal(
        np.stack([frame for _, frame in reversed_frames]), pixels[::-1].astype(np.float32) / 255
    )
    np.testing.assert_array_equal(
        np.concatenate(
            [frame.to_ndarray() for _, frame in iter_video_audio(reversed_video)], axis=1
        ),
        audio[:, ::-1],
    )

    trimmed_reverse = edit_video(
        edit_video(base, {"trim": {"start_time": Fraction(1, 25), "duration": Fraction(17, 100)}}),
        {"reverse": {}},
    )
    trimmed_frames = list(iter_video_pixels(trimmed_reverse))
    assert [time for time, _ in trimmed_frames] == [Fraction(ms, 1000) for ms in (0, 20, 70)]
    np.testing.assert_array_equal(
        np.stack([frame for _, frame in trimmed_frames]), pixels[[3, 2, 1]].astype(np.float32) / 255
    )
    assert disassemble_video(trimmed_reverse)["duration"] == 0.17
    np.testing.assert_array_equal(
        np.concatenate(
            [frame.to_ndarray() for _, frame in iter_video_audio(trimmed_reverse)], axis=1
        ),
        audio[:, 1920:10080][:, ::-1],
    )
    resampled = edit_video(base, {"resample_fps": {"fps": 10}})
    resampled_frames = list(iter_video_pixels(resampled))
    assert [time for time, _ in resampled_frames] == [Fraction(k, 10) for k in range(4)]
    np.testing.assert_array_equal(
        np.stack([frame for _, frame in resampled_frames]),
        pixels[[0, 1, 3, 3]].astype(np.float32) / 255,
    )
    assert disassemble_video(resampled)["duration"] == 0.39

    repeated = edit_video(base, {"repeat": {"times": 2}})
    assert [time for time, _ in iter_video_pixels(repeated)] == [
        Fraction(ms, 1000) for ms in (0, 40, 140, 190, 350, 390, 430, 530, 580, 740)
    ]
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in iter_video_audio(repeated)], axis=1),
        np.concatenate([audio, audio], axis=1),
    )

    for edited, expected, expected_duration in (
        (selected, selected_frames, Fraction(31, 100)),
        (reversed_video, reversed_frames, Fraction(39, 100)),
        (resampled, resampled_frames, Fraction(39, 100)),
    ):
        restored = decode_video(encode_video(edited))
        assert [time for time, _ in iter_video_pixels(restored)] == [time for time, _ in expected]
        saved = io.BytesIO()
        save_video_stream(edited, saved, container="mkv", codec="ffv1")
        reloaded = video_from_source(saved.getvalue())
        actual = list(iter_video_pixels(reloaded))
        assert [time for time, _ in actual] == [time for time, _ in expected]
        np.testing.assert_array_equal(
            np.stack([frame for _, frame in actual]), np.stack([frame for _, frame in expected])
        )
        assert effective_video_facts(reloaded)["duration"] == expected_duration
        silent = io.BytesIO()
        save_video_stream(
            edit_video(edited, {"repeat": {"times": 1, "audio": "drop"}}),
            silent,
            container="mkv",
            codec="ffv1",
        )
        assert (
            effective_video_facts(video_from_source(silent.getvalue()))["duration"]
            == expected_duration
        )

    joined = concatenate_video([base, reversed_video])
    joined_frames = list(iter_video_pixels(joined))
    assert [time for time, _ in joined_frames] == [
        Fraction(ms, 1000) for ms in (0, 40, 140, 190, 350, 390, 430, 590, 640, 740)
    ]
    np.testing.assert_array_equal(
        np.stack([frame for _, frame in joined_frames]),
        np.concatenate([pixels, pixels[::-1]]).astype(np.float32) / 255,
    )
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in iter_video_audio(joined)], axis=1),
        np.pad(waveform[0], ((0, 0), (0, 13440)))
        if attached
        else np.concatenate([audio, audio[:, ::-1]], axis=1),
    )
    dropped = edit_video(base, {"reinterpret_fps": {"fps": 10}})
    restored_audio = list(iter_video_audio(concatenate_video([dropped, reversed_video])))
    assert restored_audio[0][0] == Fraction(1, 2)
    np.testing.assert_array_equal(
        np.concatenate([frame.to_ndarray() for _, frame in restored_audio], axis=1),
        audio[:, ::-1],
    )
    materialized_audio = disassemble_video(concatenate_video([dropped, reversed_video]))["audio"]
    np.testing.assert_array_equal(
        audio_window(materialized_audio, 0, 42720)["waveform"][0],
        np.concatenate([np.zeros((1, 24000), np.float32), audio[:, ::-1]], axis=1),
    )
    assert list(iter_video_audio(edit_video(joined, {"reverse": {"audio": "drop"}}))) == []
    reattached = concatenate_video(
        [dropped], complete_audio={"waveform": waveform, "sample_rate": 48000}
    )
    repeated_soundtrack = edit_video(reattached, {"repeat": {"times": 2}})
    np.testing.assert_array_equal(
        np.concatenate(
            [frame.to_ndarray() for _, frame in iter_video_audio(repeated_soundtrack)], axis=1
        ),
        np.concatenate([waveform[0], waveform[0]], axis=1),
    )


def test_video_flip_and_quarter_turns_preserve_vfr_timestamps_and_audio() -> None:
    from dinkster_values import (
        apply_media_edits_eager,
        crop_edit,
        decode_video,
        encode_video,
        flip_edit,
        rotate_90_edit,
        video_fingerprint,
    )
    from dinkster_video_runtime.renditions import render_frame, render_preview
    from dinkster_video_runtime.runtime import iter_video_audio, iter_video_pixels
    from PIL import Image

    mkv_bytes, frames_u8 = _vfr_audio_clip()
    base = video_from_source(mkv_bytes)
    base_facts = effective_video_facts(base)
    base_pts = [t for t, _ in iter_video_pixels(base)]
    assert base_pts == [Fraction(ms, 1000) for ms in (0, 40, 140, 190, 350)]
    base_audio = [(t, f.to_ndarray()) for t, f in iter_video_audio(base)]
    base_audio_cat = np.concatenate([chunk for _, chunk in base_audio], axis=1)

    # Noncommuting chain: crop -> flip(H) -> rotate_90(1) swaps (10, 6) -> (6, 10).
    edited = edit_video(base, {"crop": {"x": 2, "y": 2, "width": 10, "height": 6}})
    edited = edit_video(edited, {"flip": {"horizontal": True}})
    edited = edit_video(edited, {"rotate_90": {"clockwise": 1}})

    facts = effective_video_facts(edited)
    assert (facts["width"], facts["height"]) == (6, 10)
    assert facts["duration"] == base_facts["duration"]
    assert facts["fps"] == base_facts["fps"]
    assert facts["frame_count"] == base_facts["frame_count"]

    expected = apply_media_edits_eager(
        frames_u8.astype(np.float32) / 255.0,
        [crop_edit(2, 2, 10, 6), flip_edit(horizontal=True), rotate_90_edit(1)],
    )
    edit_frames = list(iter_video_pixels(edited))
    assert [t for t, _ in edit_frames] == base_pts
    np.testing.assert_array_equal(np.stack([p for _, p in edit_frames]), expected)

    edit_audio = [(t, f.to_ndarray()) for t, f in iter_video_audio(edited)]
    assert [t for t, _ in edit_audio] == [t for t, _ in base_audio]
    np.testing.assert_array_equal(
        np.concatenate([chunk for _, chunk in edit_audio], axis=1), base_audio_cat
    )

    # Opposite order (rotate_90 -> flip -> crop) must yield distinct pixels on asymmetric input.
    swapped = edit_video(base, {"rotate_90": {"clockwise": 1}})
    swapped = edit_video(swapped, {"flip": {"horizontal": True}})
    swapped = edit_video(swapped, {"crop": {"x": 2, "y": 2, "width": 6, "height": 10}})
    swapped_pixels = np.stack([p for _, p in iter_video_pixels(swapped)])
    assert not np.array_equal(swapped_pixels, expected)

    # Lossless save preserves exact irregular timestamps, oriented pixels, and audio.
    saved = io.BytesIO()
    save_video_stream(edited, saved, container="mkv", codec="ffv1")
    reloaded = video_from_source(saved.getvalue())
    reloaded_frames = list(iter_video_pixels(reloaded))
    assert [t for t, _ in reloaded_frames] == base_pts
    np.testing.assert_array_equal(np.stack([p for _, p in reloaded_frames]), expected)
    reloaded_audio = np.concatenate([f.to_ndarray() for _, f in iter_video_audio(reloaded)], axis=1)
    assert reloaded_audio.shape[1] >= base_audio_cat.shape[1]
    np.testing.assert_allclose(
        reloaded_audio[:, : base_audio_cat.shape[1]], base_audio_cat, atol=1e-4
    )

    # Wire round-trip, canonical fingerprint, and frame/preview renditions.
    decoded = decode_video(encode_video(edited))
    fp = video_fingerprint(VIDEO_TYPE)
    assert fp(edited) == fp(decoded)
    assert fp(edit_video(base, {"flip": {"horizontal": True}})) == fp(
        edit_video(base, {"flip": {"horizontal": True, "vertical": False}})
    )
    rendition = render_frame(edited, {"frame": "2"})
    assert rendition.frame_index == 2
    assert rendition.frame_time == float(Fraction(140, 1000))
    with Image.open(io.BytesIO(rendition.data)) as img:
        assert img.size == (6, 10)
    assert len(render_preview(edited)) > 0


def test_timeline_video_flip_and_rotate_90_canonicalize_and_validate(tmp_path: Path) -> None:
    from dinkster_assets import AssetRef, AssetVault, digest_bytes
    from dinkster_values import video_fingerprint
    from dinkster_values.timeline_video import TimelineVideo
    from dinkster_values.video_document import video_reference
    from dinkster_video_runtime.document import clip, make, mutate

    mkv_bytes, _ = _vfr_audio_clip()
    vault = AssetVault(tmp_path / "vault")
    digest = digest_bytes(mkv_bytes)
    with vault.writer(digest) as writer:
        writer.write(mkv_bytes)
        writer.commit()
    ref = AssetRef(digest, "clip.mkv", len(mkv_bytes), resolver=vault)
    video = video_from_source(ref)

    doc = make(width=12, height=8, rate=25, clips=[clip("video", duration=0.5)])
    doc = mutate(doc, "bind_source", {"source": "video", "reference": video_reference(video)})
    tl = TimelineVideo(doc, lambda wire: AssetRef.from_wire(wire, vault))

    fp = video_fingerprint(VIDEO_TYPE)
    short_flip = edit_video(tl, {"flip": {"horizontal": True}})
    full_flip = edit_video(tl, {"flip": {"horizontal": True, "vertical": False}})
    assert fp(short_flip) == fp(full_flip)

    rotated = edit_video(short_flip, {"rotate_90": {"clockwise": 3}})
    facts = effective_video_facts(rotated)
    assert (facts["width"], facts["height"]) == (8, 12)
    assert facts["duration"] == Fraction(1, 2)

    with pytest.raises(ValueError):
        edit_video(tl, {"rotate_90": {"clockwise": 4}})
    with pytest.raises(ValueError):
        edit_video(tl, {"flip": {"unknown": True}})


@pytest.mark.parametrize(
    "frames",
    [
        np.zeros((4, 16, 24, 3), np.float32)[1:2],
        np.broadcast_to(np.zeros((1, 16, 24, 1), np.float32), (1, 16, 24, 3)),
    ],
    ids=["slice of a batch", "broadcast gray"],
)
def test_component_video_with_shared_frame_storage_is_readable_after_transport(
    frames: np.ndarray,
) -> None:
    # Frames kept in place share storage with the array they were taken from,
    # so the sender's cost is neither the decoded size nor the encoded length.
    video = assemble_video(frames, fps=24)
    encoded = encode_video(video)
    validate_video_encoded(encoded, video_meta(video))
    np.testing.assert_array_equal(disassemble_video(decode_video(encoded))["images"], frames)
