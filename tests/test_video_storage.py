"""Compact VIDEO pixels and PCM components normalize only at consumer boundaries."""

from __future__ import annotations

import io
import json
import struct
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import av
import numpy as np
import pytest
from dinkster_assets.value import bind_video_value
from dinkster_values import (
    annotate_image,
    decode_image_array,
    decode_video,
    edit_video,
    encode_image_array,
    encode_video,
    image_array_meta,
    video_from_source,
)
from dinkster_video_runtime import (
    assemble_video,
    concatenate_video,
    disassemble_video,
    runtime,
    save_video_stream,
)


def test_nested_complete_soundtrack_precedence_roundtrip_and_fingerprint() -> None:
    from dinkster_api.v1 import VIDEO_TYPE, video_fingerprint
    from dinkster_values.audio_codec import audio_window

    # VideoFromList in comfy_api/latest/_input_impl/video_types.py at immutable
    # ComfyUI bc5f880dbdd43e426077f42ccec53bb577ffee9f uses the last non-None
    # nested soundtrack unless explicitly overridden. Exact local inputs below:
    # one-frame/2-FPS clips and 8kHz constants 0.125/0.375/-0.25; expected sample
    # counts and values are hand-derived, not recorded reference outputs.
    source = assemble_video(np.zeros((1, 16, 16, 3), np.uint8), fps=2)
    tracks = [
        {"waveform": np.full((1, 1, 40000), level, np.float32), "sample_rate": 8000}
        for level in (0.125, 0.375, -0.25)
    ]
    first = concatenate_video([source, source], complete_audio=tracks[0])
    second = concatenate_video([first, source], complete_audio=tracks[1])
    inherited = concatenate_video([first, second, source])
    explicit = concatenate_video([first, second, source], complete_audio=tracks[2])
    original = encode_video(second)
    # The outer second soundtrack must beat the older first descendant's value.
    for value, level, frames in ((second, 0.375, 3), (inherited, 0.375, 6), (explicit, -0.25, 6)):
        rebound = decode_video(encode_video(value))
        result = disassemble_video(rebound)
        assert result["frame_count"] == frames
        count = frames * 4000
        actual = audio_window(result["audio"], 0, 40000)["waveform"]
        np.testing.assert_array_equal(actual, np.full((1, 1, count), level, np.float32))
    assert encode_video(second) == original
    fingerprint = video_fingerprint(VIDEO_TYPE)
    assert fingerprint(inherited) == fingerprint(decode_video(encode_video(inherited)))
    assert fingerprint(inherited) != fingerprint(explicit)


def test_complete_audio_wire_rejects_forged_metadata() -> None:
    from dinkster_values import video_meta
    from dinkster_values.video_codec import validate_video_encoded

    source = assemble_video(np.zeros((1, 16, 16, 3), np.uint8), fps=2)
    value = concatenate_video(
        [source],
        complete_audio={"waveform": np.ones((1, 1, 8000), np.float32), "sample_rate": 8000},
    )
    data = encode_video(value)
    start = len(b"DINKSTER-VIDEO\x02")
    length = struct.unpack_from("<Q", data, start)[0]
    offset = start + 8
    header = json.loads(data[offset : offset + length])
    header["video"]["complete_audio"]["meta"]["sample_rate"] = 16000
    changed = json.dumps(header, separators=(",", ":")).encode()
    corrupted = data[:start] + struct.pack("<Q", len(changed)) + changed + data[offset + length :]
    with pytest.raises(ValueError, match="metadata does not match payload"):
        validate_video_encoded(corrupted, video_meta(value))


def _gray_source(depth: int, transfer: int = 16) -> bytes:
    data = io.BytesIO()
    with av.open(data, "w", format="mp4") as opened:
        mux = cast(Any, opened)
        stream = mux.add_stream("libx264", rate=2)
        stream.width, stream.height = 64, 32
        stream.pix_fmt = "yuv420p" if depth == 8 else "yuv420p10le"
        stream.codec_context.thread_count = 1
        stream.codec_context.colorspace = 9 if depth == 10 else 1
        stream.codec_context.color_primaries = 9 if depth == 10 else 1
        stream.codec_context.color_trc = transfer if depth == 10 else 13
        stream.codec_context.color_range = 1
        stream.options = {"crf": "0"}
        for index in range(2):
            frame = av.VideoFrame(64, 32, stream.pix_fmt)
            for plane_index, plane in enumerate(frame.planes):
                level = 2 ** (depth - 1) + (index if plane_index == 0 else 0)
                plane.update(
                    np.full(
                        plane.buffer_size // (1 if depth == 8 else 2),
                        level,
                        np.uint8 if depth == 8 else np.uint16,
                    ).tobytes()
                )
            frame.pts, frame.time_base = index, Fraction(1, 2)
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    return data.getvalue()


@pytest.mark.parametrize("depth", [8, 10])
def test_decoded_storage_retains_source_precision_and_color_math(depth: int) -> None:
    data = _gray_source(depth)
    result = disassemble_video(video_from_source(data))
    images = cast(np.ndarray, result["images"])
    dtype = np.uint8 if depth == 8 else np.uint16
    maximum = np.iinfo(dtype).max
    assert images.dtype == dtype
    assert images.nbytes == images.size * np.dtype(dtype).itemsize
    assert result["color_space"] == ("HDR PQ" if depth == 10 else "sRGB")
    assert result["bit_depth"] == depth
    with av.open(io.BytesIO(data), mode="r") as container:
        for actual, decoded in zip(images, container.decode(video=0), strict=True):
            frame = cast(Any, decoded)
            reference = frame.reformat(
                format="gbrpf32le",
                src_colorspace=frame.colorspace,
                dst_colorspace=0,
                src_color_range=1,
                dst_color_range=2,
            ).to_ndarray()
            expected = np.rint(np.clip(reference, 0, 1) * maximum).astype(dtype)
            np.testing.assert_array_equal(actual, expected)
    if depth == 10:
        assert images[1].mean() > images[0].mean()
        assert np.unique(np.rint(images / 257)).size == 1


@pytest.mark.parametrize("transfer", [16, 18])
def test_hdr_color_and_source_depth_survive_image_hop_and_reencode(transfer: int) -> None:
    source = video_from_source(_gray_source(10, transfer))
    images = disassemble_video(source)["images"]
    color = {"primaries": 9, "transfer": transfer, "matrix": 9, "range": 2, "bit_depth": 10}
    assert image_array_meta(images)["color"] == color
    carried = cast(np.ndarray, decode_image_array(encode_image_array(images)))
    video = assemble_video(carried, fps=2)
    probe = cast(dict[str, Any], video["probe"])
    assert [probe[key] for key in ("primaries", "transfer", "matrix", "range")] == [
        9,
        transfer,
        9,
        1,
    ]
    assert probe["bit_depth"] == 10
    target = io.BytesIO()
    save_video_stream(video, target, container="mp4", codec="h264", crf=0)
    saved = video_from_source(target.getvalue())
    saved_probe = cast(dict[str, Any], saved["probe"])
    for key in ("primaries", "transfer", "matrix", "range", "bit_depth"):
        assert saved_probe[key] == probe[key]
    decoded = cast(np.ndarray, disassemble_video(saved)["images"])
    # One ten-bit quantization step, expressed in the full uint16 storage scale.
    np.testing.assert_allclose(decoded.astype(float), carried.astype(float), rtol=0, atol=65)
    explicit = cast(
        dict[str, Any], assemble_video(carried, color_space="sRGB", bit_depth="8")["probe"]
    )
    assert [explicit[key] for key in ("primaries", "transfer", "matrix", "range")] == [1, 13, 1, 1]
    assert explicit["bit_depth"] == 8


def test_unspecified_image_color_stays_unknown_until_video_export() -> None:
    images = annotate_image(
        np.zeros((2, 32, 64, 3), dtype=np.uint8),
        color={"primaries": 2, "transfer": 2, "range": 2},
    )
    video = assemble_video(decode_image_array(encode_image_array(images)))
    probe = cast(dict[str, Any], video["probe"])
    assert probe["color_space"] == "unknown"
    assert [probe[key] for key in ("primaries", "transfer", "matrix")] == [2, 2, 2]
    target = io.BytesIO()
    save_video_stream(video, target, container="mp4", codec="h264", crf=0)
    saved = cast(dict[str, Any], video_from_source(target.getvalue())["probe"])
    assert saved["color_space"] == "sRGB"
    assert [saved[key] for key in ("primaries", "transfer", "matrix", "range")] == [1, 1, 1, 1]
    assert probe["color_space"] == "unknown"
    assert [probe[key] for key in ("primaries", "transfer", "matrix")] == [2, 2, 2]


def test_source_depth_is_not_inferred_from_storage_width() -> None:
    images = np.zeros((1, 4, 4, 3), dtype=np.uint16)
    assert cast(dict[str, Any], assemble_video(images)["probe"])["bit_depth"] == 8
    tagged = annotate_image(
        images, color={"primaries": 1, "transfer": 13, "range": 2, "bit_depth": 12}
    )
    assert cast(dict[str, Any], assemble_video(tagged)["probe"])["bit_depth"] == 12


def test_rgb_source_transcode_tags_match_yuv_conversion() -> None:
    source = io.BytesIO()
    pixels = np.full((32, 64, 3), [128, 64, 32], dtype=np.uint8)
    with av.open(source, "w", format="matroska") as opened:
        mux = cast(Any, opened)
        stream = mux.add_stream("ffv1", rate=2)
        stream.width, stream.height, stream.pix_fmt = 64, 32, "bgr0"
        stream.codec_context.color_primaries = 1
        stream.codec_context.color_trc = 13
        stream.codec_context.colorspace = 0
        stream.codec_context.color_range = 2
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        for packet in stream.encode(frame):
            mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    video = video_from_source(source.getvalue())
    assert cast(dict[str, Any], video["probe"])["matrix"] == 0
    target = io.BytesIO()
    save_video_stream(video, target, container="mp4", codec="h264", crf=0)
    saved = video_from_source(target.getvalue())
    assert cast(dict[str, Any], saved["probe"])["matrix"] == 1
    actual = cast(np.ndarray, disassemble_video(saved)["images"])
    np.testing.assert_allclose(actual[0].astype(float), pixels.astype(float), rtol=0, atol=2)


@pytest.mark.parametrize("asset_limit", [512 * 1024, 300 * 1024])
def test_video_batch_survives_inline_limit_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, asset_limit: int
) -> None:
    from dinkster_assets import AssetVault, image, register_video_value_type
    from dinkster_values import VIDEO_TYPE, TypeRegistry, video_codec

    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path))
    monkeypatch.setattr(image, "MEDIA_ARRAY_ASSET_LIMIT_BYTES", asset_limit)
    monkeypatch.setattr(video_codec, "VIDEO_BYTE_LIMIT", 64 * 1024)
    registry = TypeRegistry()
    register_video_value_type(registry, VIDEO_TYPE, AssetVault(tmp_path))
    frames = np.asfortranarray(np.arange(4 * 128 * 64 * 3, dtype=np.float32).reshape(4, 128, 64, 3))
    clip = assemble_video(frames, fps=Fraction(24000, 1001))
    with pytest.raises(ValueError, match=r"VIDEO media .*65536 bytes"):
        encode_video(clip)
    edited = edit_video(clip, {"crop": {"x": 2, "y": 4, "width": 32, "height": 64}})
    value = registry.wrap(VIDEO_TYPE, edited)
    refs = cast(list[dict[str, Any]], value.meta.get("asset_refs"))
    assert len(refs) == (1 if frames.nbytes < asset_limit else 2)
    assert all(ref["size"] <= asset_limit for ref in refs)
    encoded = encode_video(value.resolve())
    restored = registry.spec(VIDEO_TYPE).decode(encoded)
    assert registry.wrap(VIDEO_TYPE, restored).fingerprint == value.fingerprint
    result = disassemble_video(restored)
    assert result["fps"] == 24000 / 1001
    np.testing.assert_array_equal(cast(np.ndarray, result["images"]), frames[:, 4:68, 2:34])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float16])
def test_component_wire_and_crop_keep_storage(dtype: Any) -> None:
    images = np.arange(2 * 8 * 16 * 3).reshape(2, 8, 16, 3).astype(dtype)
    value = assemble_video(images)
    decoded = decode_video(encode_video(value))
    actual = cast(np.ndarray, disassemble_video(decoded)["images"])
    assert actual.dtype == images.dtype
    np.testing.assert_array_equal(actual, images)
    cropped = edit_video(value, {"crop": {"x": 2, "y": 2, "width": 8, "height": 4}})
    actual = cast(np.ndarray, disassemble_video(cropped)["images"])
    assert actual.dtype == images.dtype
    np.testing.assert_array_equal(actual, images[:, 2:6, 2:10])


@pytest.mark.parametrize("depth", [8, 10])
def test_compact_alpha_and_padding_retain_levels(depth: int) -> None:
    dtype = np.uint8 if depth == 8 else np.uint16
    maximum = np.iinfo(dtype).max
    images = np.empty((2, 16, 32, 4), dtype)
    images[..., :3] = np.rint(np.array([0.25, 0.5, 0.75]) * maximum)
    images[..., 3] = np.rint(np.linspace(0, 1, 32) * maximum)
    for source in images:
        actual = runtime._pixels(runtime._frame(source, depth), depth, True)
        np.testing.assert_array_equal(actual, source)
    value = edit_video(
        assemble_video(images, bit_depth=str(depth)),
        {"scale": {"width": 32, "height": 32, "fit": "pad", "pad_color": [0.25, 0.5, 0.75, 1]}},
    )
    result = cast(np.ndarray, disassemble_video(value)["images"])
    assert result.dtype == dtype
    np.testing.assert_array_equal(result[:, 8:24], images)
    np.testing.assert_array_equal(
        result[0, 0, 0], np.rint(np.array([0.25, 0.5, 0.75, 1]) * maximum)
    )


@pytest.mark.parametrize("depth", [8, 10])
def test_decode_limits_charge_compact_array_bytes(
    depth: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _gray_source(depth)
    size = 2 * 32 * 64 * 3 * (1 if depth == 8 else 2)
    # Eager extraction retains decoded frames while allocating the stacked output.
    monkeypatch.setattr(runtime, "VIDEO_DECODE_WORKING_SET_LIMIT_BYTES", 2 * size)
    images = cast(np.ndarray, disassemble_video(video_from_source(data))["images"])
    assert images.nbytes == size
    monkeypatch.setattr(runtime, "VIDEO_DECODE_WORKING_SET_LIMIT_BYTES", 2 * size - 1)
    with pytest.raises(ValueError, match="decoded video frames exceed"):
        disassemble_video(video_from_source(data))


def test_pcm16_components_encode_like_normalized_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_PACK_SCRATCH", str(tmp_path))
    rate = 8000
    waveform = np.rint(np.sin(np.arange(rate) * 2 * np.pi * 440 / rate) * 8192).astype(np.int16)
    waveform = waveform[None, None, :]
    audio = {"waveform": waveform, "sample_rate": rate}
    images = np.full((2, 32, 64, 3), 128, np.uint8)
    actual = cast(
        dict[str, Any], disassemble_video(assemble_video(images, fps=2, audio=audio))["audio"]
    )
    pcm = cast(dict[str, Any], actual["source"])["pcm"]
    np.testing.assert_array_equal(pcm, waveform)
    assert pcm.dtype == np.int16
    results: list[np.ndarray] = []
    for samples in (waveform, waveform.astype(np.float32) / 32768):
        selected_audio = {"waveform": samples, "sample_rate": rate}
        output = io.BytesIO()
        save_video_stream(assemble_video(images, fps=2, audio=selected_audio), output, crf=0)
        data = output.getvalue()
        decoded = cast(
            dict[str, Any],
            disassemble_video(bind_video_value(video_from_source(data), for_audio_extraction=True))[
                "audio"
            ],
        )
        results.append(decoded["waveform"])
    np.testing.assert_array_equal(results[0], results[1])


@pytest.mark.parametrize("container", ["mp4", "mov"])
@pytest.mark.parametrize(
    "rate,count,frames",
    [(48000, 96006, 25), (48000, 98000, 25), (44100, 88205, 25), (8000, 16000, 24)],
)
def test_saved_audio_duration_retains_partial_millisecond(
    container: str, rate: int, count: int, frames: int
) -> None:
    images = np.full((26, 16, 16, 3), 128, np.uint8)
    waveform = (np.sin(np.arange(count) * 2 * np.pi * 440 / rate) * 0.25).astype(np.float32)
    audio = {"waveform": waveform[None, None, :], "sample_rate": rate}
    output = io.BytesIO()
    save_video_stream(
        assemble_video(images, fps=12, audio=audio),
        output,
        container=container,
        crf=0,
        trim_to_audio=True,
    )
    output.seek(0)
    with av.open(output, mode="r") as saved:
        track = saved.streams.audio[0]
        assert track.duration is not None and track.time_base is not None
        assert track.duration * track.time_base == Fraction(count, rate)
        assert len(list(saved.decode(video=0))) == frames
