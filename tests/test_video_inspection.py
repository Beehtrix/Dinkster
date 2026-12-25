"""Contained frame inspection preserves presentation order and source distrust."""

from __future__ import annotations

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from fractions import Fraction
from threading import Event

import numpy as np
import pytest
from dinkster_assets import AssetRef, AssetVault, digest_bytes
from dinkster_values import edit_video, video_from_source
from dinkster_values.image_codec import render_image_png
from dinkster_values.media_work import media_work
from dinkster_values.registry import InvalidRenditionRequest, RenditionUnavailable
from dinkster_video_runtime import assemble_video, iter_video_pixels
from dinkster_video_runtime.inspection import FrameInspection
from dinkster_video_runtime.inspection_buffers import ComponentBuffer
from dinkster_video_runtime.inspection_handoff import InspectionAdmission, InspectionSnapshot
from dinkster_video_runtime.renditions import render_frame, render_source_frame
from PIL import Image

from tests.test_video_runtime import _source

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux descriptor containment")


@pytest.mark.parametrize("representation", ["file", "edited", "components"])
def test_inspection_steps_keep_pixels_and_real_presentation_times(tmp_path, representation):
    ticks = tuple(sum((80, 230, 50, 400)[j % 4] for j in range(i)) for i in range(90))
    data = _source(patterned=True, timestamps=ticks, b_frames=2, container="matroska")
    vault = AssetVault(tmp_path / "vault")
    digest = digest_bytes(data)
    with vault.writer(digest) as writer:
        writer.write(data)
        writer.commit()
    value = video_from_source(AssetRef(digest, "clip.mkv", len(data), resolver=vault))
    if representation == "edited":
        value = edit_video(value, {"trim": {"start_time": Fraction(80, 1000)}})
        value = edit_video(value, {"flip": {"horizontal": True, "vertical": False}})
    elif representation == "components":
        value = assemble_video(
            np.arange(5 * 8 * 16 * 3, dtype=np.uint8).reshape(5, 8, 16, 3), fps=3
        )
    pictures = list(iter_video_pixels(value))
    with closing(FrameInspection()) as inspection:
        # Forward continuation, reversal in and behind the window, and EOF
        # clamping must all select the same independent presentation oracle.
        for selector, offset in (
            ("0.30s", 1),
            ("8s", 1),
            ("8s", -1),
            ("8s", -8),
            ("2", 1),
            ("3", -1),
            ("2", -2),
            ("1", 99),
        ):
            if selector.endswith("s"):
                time = Fraction(selector[:-1])
                base = max((i for i, (pts, _) in enumerate(pictures) if pts <= time), default=0)
            else:
                base = int(selector)
            expected = min(len(pictures) - 1, max(0, base + offset))
            result = inspection.inspect(value, {"frame": selector, "offset": str(offset)})
            assert result is not None
            assert (result.frame_index, result.frame_time) == (
                None if selector == "8s" and representation != "components" else expected,
                float(pictures[expected][0]),
            )
            with (
                Image.open(io.BytesIO(result.data)) as actual,
                Image.open(io.BytesIO(render_image_png(pictures[expected][1]))) as oracle,
            ):
                np.testing.assert_array_equal(np.asarray(actual), np.asarray(oracle))
        with pytest.raises(InvalidRenditionRequest):
            inspection.inspect(value, {"frame": str(len(pictures)), "offset": "-1"})


def test_inspection_admission_rejects_other_snapshots_descriptors_and_replay(tmp_path, monkeypatch):
    data = _source()
    path = tmp_path / "source.mp4"
    path.write_bytes(data)

    class Source:
        def open(self):
            return path.open("rb")

        def to_wire(self):
            return {"digest": digest_bytes(data), "size": len(data)}

    value = video_from_source(Source(), preview_packets=0)
    with closing(InspectionSnapshot(value)) as snapshot:
        from dinkster_values import video_codec

        # The receiver starts without the parent's process-local cache.
        monkeypatch.setattr(video_codec, "_VERIFIED_PROBES", {})

        def must_probe(*args, **kwargs):
            raise RuntimeError("portable VIDEO must verify its source")

        monkeypatch.setattr(video_codec, "probe_video", must_probe)
        admission = InspectionAdmission(snapshot.admission, snapshot.descriptors)
        admission.restore(snapshot.header, snapshot.payload)
        with pytest.raises(RuntimeError, match="portable VIDEO must verify"):
            video_codec.video_source(
                video_codec.bind_video_sources(
                    video_codec.decode_video(snapshot.payload), lambda wire: Source()
                )
            )
        with pytest.raises(ValueError, match="already consumed"):
            admission.restore(snapshot.header, snapshot.payload)
        edited = edit_video(value, {"trim": {"start_time": Fraction(1, 10)}})
        with closing(InspectionSnapshot(edited)) as other:
            with pytest.raises(ValueError, match="another snapshot"):
                InspectionAdmission(snapshot.admission, snapshot.descriptors).restore(
                    snapshot.header, other.payload
                )
        with pytest.raises(ValueError, match="different descriptors"):
            InspectionAdmission(snapshot.admission, ()).restore(snapshot.header, snapshot.payload)
        evidence = json.loads(snapshot.header)
        evidence["sources"][0]["fingerprint"][2] += 1
        with pytest.raises(ValueError, match="another snapshot"):
            InspectionAdmission(snapshot.admission, snapshot.descriptors).restore(
                json.dumps(evidence).encode(), snapshot.payload
            )
        path.write_bytes(data + b"changed")
        with pytest.raises(ValueError, match="descriptor changed"):
            InspectionAdmission(snapshot.admission, snapshot.descriptors).restore(
                snapshot.header, snapshot.payload
            )
    with pytest.raises(ValueError, match="stale or closed"):
        snapshot.check()


def test_inspection_execution_barrier_releases_child_and_refuses_new_work():
    value = video_from_source(_source())
    with closing(FrameInspection()) as inspection:
        assert inspection.inspect(value, {"frame": "0"}) is not None
        session = inspection.session
        assert session is not None
        inspection.pause()
        assert session.process.returncode is not None
        assert session.snapshot.closed
        with pytest.raises(RenditionUnavailable, match="execution takes priority"):
            inspection.inspect(value, {"frame": "1"})
        inspection.resume()
        result = inspection.inspect(value, {"frame": "1"})
        assert result is not None and result.frame_index == 1


@pytest.mark.parametrize("frames", [3, 12])
@pytest.mark.parametrize("representation", ["object", "mapped", "compact"])
def test_inspection_large_components_keep_pixels_without_copying_the_whole_video(
    frames, representation
):
    import gc
    import mmap
    import tracemalloc

    from dinkster_values import EncodedPayload
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_values.video_codec import decode_video, encode_video

    # A strided selection must never expose the interleaved neighboring value.
    backing = np.zeros((frames * 2, 1080, 1920, 3), dtype=np.uint8)
    backing[1::2] = 253
    images = backing[::2]
    images[:, :, :, 0] = np.arange(1920, dtype=np.uint16) % 251
    images[:, :, :, 1] = np.arange(1080, dtype=np.uint16)[:, None] % 241
    images[:, :, :, 2] = np.arange(frames, dtype=np.uint8)[:, None, None] * 7
    value = assemble_video(images, fps=30)
    parameters = {"frame": "1"}
    expected = render_frame(value, parameters)
    mapping = None
    if representation != "object":
        if frames == 3:
            value = assemble_video(np.asfortranarray(images), fps=30)
        value = edit_video(value, {"flip": {"horizontal": True, "vertical": False}})
        expected = render_frame(value, parameters)
        data = encode_video(value)
        if representation == "compact":
            import struct

            from dinkster_values.image_codec import encode_image_array_compact

            prefix = len(b"DINKSTER-VIDEO\x02")
            size = struct.unpack_from("<Q", data, prefix)[0]
            header = json.loads(data[prefix + 8 : prefix + 8 + size])
            assert isinstance(value, dict)
            components = value["components"]
            assert isinstance(components, dict)
            compact = encode_image_array_compact(components["images"])
            assert len(header["chunks"]) == 1
            header["chunks"] = [len(compact)]
            wire = json.dumps(header, separators=(",", ":")).encode()
            data = data[:prefix] + struct.pack("<Q", len(wire)) + wire + compact
        mapping = mmap.mmap(-1, len(data))
        mapping[:] = data
        value = EncodedPayload.from_buffer(
            VIDEO_TYPE, memoryview(mapping), decode_video, "shm", lambda: None
        )
        del data
    tracemalloc.start()
    try:
        with closing(FrameInspection()) as inspection:
            actual = inspection.inspect(value, parameters)
            assert actual is not None and actual.frame_index == expected.frame_index
            assert tracemalloc.get_traced_memory()[1] < 64 * 1024 * 1024
            with (
                Image.open(io.BytesIO(actual.data)) as result,
                Image.open(io.BytesIO(expected.data)) as oracle,
            ):
                np.testing.assert_array_equal(np.asarray(result), np.asarray(oracle))
    finally:
        tracemalloc.stop()
    del value
    gc.collect()
    if mapping is not None:
        # Inspection must not retain the borrowed mapping after completion.
        mapping.close()


@pytest.mark.parametrize("scaled", [False, True])
def test_inspection_full_size_png_keeps_room_after_decoding_history(tmp_path, scaled):
    import av

    pixels = np.random.default_rng(2878).integers(0, 256, (4, 1280, 2048, 3), dtype=np.uint8)
    output = io.BytesIO()
    with av.open(output, "w", format="matroska") as opened:
        stream = opened.add_stream("ffv1", rate=30)
        stream.width, stream.height, stream.pix_fmt = 2048, 1280, "bgr0"
        stream.codec_context.thread_count = 2
        for picture in pixels:
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, "rgb24")):
                opened.mux(packet)
        for packet in stream.encode():
            opened.mux(packet)
    data = output.getvalue()
    vault = AssetVault(tmp_path / "vault")
    digest = digest_bytes(data)
    with vault.writer(digest) as writer:
        writer.write(data)
        writer.commit()
    value = video_from_source(AssetRef(digest, "noise.mkv", len(data), resolver=vault))
    if scaled:
        value = edit_video(value, {"scale": {"width": 2048, "height": 1280}})
    with closing(FrameInspection()) as inspection:
        # Native look-behind pictures must leave room for a near-limit PNG in
        # the same contained child, including after continuation and reversal.
        for index in (0, 1, 2, 3, 2):
            result = inspection.inspect(value, {"frame": str(index)}, source=True)
            assert result is not None and result.frame_index == index
            with Image.open(io.BytesIO(result.data)) as image:
                np.testing.assert_array_equal(np.asarray(image), pixels[index])


@pytest.mark.parametrize(("compact", "clips"), [(False, 1), (True, 1), (False, 96), (True, 96)])
def test_inspection_video_image_recipe_keeps_portable_metadata_and_pixels(compact, clips):
    import struct
    import zlib

    from dinkster_values import EncodedPayload
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_values.image_codec import IMAGE_COMPACT_MAGIC, encode_image_array
    from dinkster_values.image_edits import EditedImage, VideoRecipeSource
    from dinkster_values.video_codec import decode_video, encode_video

    if clips == 1:
        source = video_from_source(_source(patterned=True))
    else:
        import av

        output = io.BytesIO()
        with av.open(output, "w", format="matroska") as opened:
            stream = opened.add_stream("ffv1", rate=30)
            stream.width, stream.height, stream.pix_fmt = 128, 128, "bgr0"
            stream.codec_context.thread_count = 2
            random = np.random.default_rng(2878)
            for _ in range(3):
                frame = av.VideoFrame.from_ndarray(
                    random.integers(0, 256, (128, 128, 3), dtype=np.uint8), "rgb24"
                )
                for packet in stream.encode(frame):
                    opened.mux(packet)
            for packet in stream.encode():
                opened.mux(packet)
        source = video_from_source(output.getvalue())
        source = edit_video(source, {"concat": [source] * (clips - 1)})
    source = edit_video(source, {"flip": {"horizontal": True, "vertical": False}})
    assert isinstance(source, dict)
    probe = source["probe"]
    assert isinstance(probe, dict)
    count = probe["frame_count"] * clips
    images = EditedImage(VideoRecipeSource(source, count))
    value = assemble_video(images, fps=30)
    parameters = {"frame": str(count - 2)}
    expected = render_frame(value, parameters)
    data = encode_video(value)
    prefix = len(b"DINKSTER-VIDEO\x02")
    size = struct.unpack_from("<Q", data, prefix)[0]
    header = json.loads(data[prefix + 8 : prefix + 8 + size])
    chunk = encode_image_array(images)
    if compact:
        chunk = IMAGE_COMPACT_MAGIC + struct.pack("<Q", len(chunk)) + zlib.compress(chunk, 1)
    header["chunks"] = [len(chunk)]

    def payload():
        encoded = json.dumps(header, separators=(",", ":")).encode()
        return EncodedPayload(
            VIDEO_TYPE,
            data[:prefix] + struct.pack("<Q", len(encoded)) + encoded + chunk,
            decode_video,
        )

    with closing(FrameInspection()) as inspection:
        result = inspection.inspect(payload(), parameters)
        assert result is not None and result.data == expected.data
        del result
        # Private source identities must neither reject valid portable facts
        # nor allow a forged declaration to bypass ordinary validation.
        header["video"]["components"]["images"]["meta"]["shape"][2] += 1
        with pytest.raises(RenditionUnavailable):
            inspection.inspect(payload(), parameters)
        assert inspection.credits.used == 0


def test_inspection_compact_recipe_releases_mapping_without_cyclic_collection():
    import gc
    import mmap
    import struct
    import zlib

    from dinkster_values import EncodedPayload
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_values.image_codec import IMAGE_COMPACT_MAGIC, encode_image_array
    from dinkster_values.image_edits import EditedImage, VideoRecipeSource
    from dinkster_values.video_codec import decode_video, encode_video

    source = video_from_source(_source(patterned=True))
    assert isinstance(source, dict)
    probe = source["probe"]
    assert isinstance(probe, dict)
    images = EditedImage(VideoRecipeSource(source, probe["frame_count"]))
    data = encode_video(assemble_video(images, fps=30))
    prefix = len(b"DINKSTER-VIDEO\x02")
    size = struct.unpack_from("<Q", data, prefix)[0]
    header = json.loads(data[prefix + 8 : prefix + 8 + size])
    chunk = encode_image_array(images)
    chunk = IMAGE_COMPACT_MAGIC + struct.pack("<Q", len(chunk)) + zlib.compress(chunk, 1)
    header["chunks"] = [len(chunk)]
    wire = json.dumps(header, separators=(",", ":")).encode()
    data = data[:prefix] + struct.pack("<Q", len(wire)) + wire + chunk
    mapping = mmap.mmap(-1, len(data))
    mapping[:] = data
    collected = gc.isenabled()
    gc.disable()
    try:
        value = EncodedPayload.from_buffer(
            VIDEO_TYPE, memoryview(mapping), decode_video, "shm", lambda: None
        )
        with closing(FrameInspection()) as inspection:
            result = inspection.inspect(value, {"frame": "1"})
            assert result is not None and result.data.startswith(b"\x89PNG")
        del result, value
        assert inspection.credits.used == 0
        mapping.close()
    finally:
        if collected:
            gc.enable()
        gc.collect()
        mapping.close()


def test_inspection_mixed_compact_plain_aliases_keep_pixel_offsets():
    import struct

    from dinkster_values import EncodedPayload
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_values.image_codec import encode_image_array_compact
    from dinkster_values.video_codec import decode_video, encode_video

    images = np.full((1, 32, 64, 3), 173, np.uint8)
    source = assemble_video(images, fps=30)
    data = encode_video(edit_video(source, {"concat": [source]}))
    prefix = len(b"DINKSTER-VIDEO\x02")
    size = struct.unpack_from("<Q", data, prefix)[0]
    header = json.loads(data[prefix + 8 : prefix + 8 + size])
    first, second = header["chunks"]
    assert first == second
    compact = encode_image_array_compact(images)
    header["chunks"][0] = len(compact)
    wire = json.dumps(header, separators=(",", ":")).encode()
    mixed = data[:prefix] + struct.pack("<Q", len(wire)) + wire + compact + data[-second:]
    expected = render_frame(decode_video(mixed), {"frame": "1"})
    with closing(FrameInspection()) as inspection:
        result = inspection.inspect(EncodedPayload(VIDEO_TYPE, mixed, decode_video), {"frame": "1"})
        assert result is not None and result.data == expected.data


def test_inspection_concurrent_worker_reads_share_one_parent_copy_budget():
    import asyncio
    import gc
    import mmap
    import tracemalloc
    from threading import Barrier

    from dinkster_server.media_reads import read_video_payload
    from dinkster_values import EncodedPayload
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_values.video_codec import decode_video, encode_video

    images = np.random.default_rng(2878).integers(0, 256, (12, 1280, 2048, 3), dtype=np.uint8)
    value = assemble_video(images, fps=30)
    expected = render_source_frame(value, {"frame": "7"})
    encoded = encode_video(value)
    mapping = mmap.mmap(-1, len(encoded))
    mapping[:] = encoded
    del encoded, images, value
    active, peak, reads = 0, 0, 0

    @contextmanager
    def source_owner():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            yield
        finally:
            active -= 1

    async def read(_profile):
        nonlocal reads
        reads += 1
        assert active == 1
        return mapping

    async def scenario():
        payload = EncodedPayload.from_deferred(
            VIDEO_TYPE, "component", "worker", len(mapping), decode_video, read, lambda: None
        )
        loop = asyncio.get_running_loop()
        ready = Barrier(8)
        with closing(FrameInspection(source_owner)) as inspection:

            def request():
                ready.wait(timeout=10)
                return inspection.inspect(
                    payload,
                    {"frame": "7"},
                    source=True,
                    resolve=lambda check: read_video_payload(payload, loop, check),
                )

            tracemalloc.start()
            try:
                # Completed readers release their storage before later ones
                # can consume the same finite response budget.
                for completed in asyncio.as_completed(asyncio.to_thread(request) for _ in range(8)):
                    result = await completed
                    assert result is not None and result.frame_index == 7
                    assert result.data == expected.data
                    del result, completed
                assert tracemalloc.get_traced_memory()[1] < 64 * 1024 * 1024
            finally:
                tracemalloc.stop()
            assert active == 0 and peak == 1 and reads == 8
            assert payload.is_deferred_unmaterialized
            gc.collect()
            assert inspection.credits.used == 0
        mapping.close()

    asyncio.run(scenario())


def test_inspection_rejects_encoded_extents_before_leasing_a_child():
    import gc
    import mmap

    from dinkster_values import EncodedPayload
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_values.video_codec import decode_video, encode_video

    data = encode_video(assemble_video(np.zeros((3, 8, 16, 3), np.uint8), fps=30))
    owners = 0

    @contextmanager
    def source_owner():
        nonlocal owners
        owners += 1
        try:
            yield
        finally:
            owners -= 1

    with closing(FrameInspection(source_owner)) as inspection:
        for malformed in (data[:-1], data.replace(b'"chunk":0', b'"chunk":1', 1)):
            assert malformed != data
            mapping = mmap.mmap(-1, len(malformed))
            mapping[:] = malformed
            payload = EncodedPayload.from_buffer(
                VIDEO_TYPE, memoryview(mapping), decode_video, "shm", lambda: None
            )
            with pytest.raises(RenditionUnavailable):
                inspection.inspect(payload, {"frame": "1"})
            assert owners == 0 and inspection.session is None
            del payload
            gc.collect()
            mapping.close()


def test_inspection_audio_tree_keeps_video_preview_within_parent_budget():
    import gc
    import mmap
    import tracemalloc

    from dinkster_values import EncodedPayload
    from dinkster_values.audio_lazy import append_audio_edit
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_values.video_codec import decode_video, encode_video

    chunks = [
        {"waveform": np.full((1, 1, 65536), i / 64, dtype=np.float32), "sample_rate": 48000}
        for i in range(64)
    ]
    audio = append_audio_edit(chunks[0], {"concat": chunks[1:]})
    images = np.arange(3 * 8 * 16 * 3, dtype=np.uint8).reshape(3, 8, 16, 3)
    value = assemble_video(images, fps=30, audio=audio)
    expected = render_frame(value, {"frame": "1"})
    data = encode_video(value)
    mapping = mmap.mmap(-1, len(data))
    mapping[:] = data
    payload = EncodedPayload.from_buffer(
        VIDEO_TYPE, memoryview(mapping), decode_video, "shm", lambda: None
    )
    tracemalloc.start()
    try:
        with closing(FrameInspection()) as inspection:
            result = inspection.inspect(payload, {"frame": "1"})
            assert result is not None and result.data == expected.data
            assert tracemalloc.get_traced_memory()[1] < 8 * 1024 * 1024
    finally:
        tracemalloc.stop()
    del payload
    gc.collect()
    mapping.close()


@pytest.mark.parametrize("interrupt", ["cancel", "child-failure", "execution"])
@pytest.mark.parametrize("representation", ["object", "mapped"])
def test_inspection_interrupted_component_reads_release_ownership(
    monkeypatch, interrupt, representation
):
    import gc
    import mmap

    from dinkster_values import EncodedPayload
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_values.video_codec import decode_video, encode_video

    entered, release, stopped = Event(), Event(), Event()
    owners = 0

    @contextmanager
    def source_owner():
        nonlocal owners
        owners += 1
        try:
            yield
        finally:
            owners -= 1

    inspection = FrameInspection(source_owner)
    read = ComponentBuffer.read

    def blocked_read(self, offset, size):
        session = inspection.session
        if session is not None and session.sequence and not entered.is_set():
            entered.set()
            assert release.wait(10)
        return read(self, offset, size)

    monkeypatch.setattr(ComponentBuffer, "read", blocked_read)
    value = assemble_video(np.zeros((3, 1080, 1920, 3), dtype=np.uint8), fps=30)
    mapping = None
    if representation == "mapped":
        data = encode_video(value)
        mapping = mmap.mmap(-1, len(data))
        mapping[:] = data
        value = EncodedPayload.from_buffer(
            VIDEO_TYPE, memoryview(mapping), decode_video, "shm", lambda: None
        )
        del data

    def inspect():
        with media_work(stopped):
            return inspection.inspect(value, {"frame": "1"})

    with closing(inspection), ThreadPoolExecutor(max_workers=2) as pool:
        rendering = pool.submit(inspect)
        try:
            assert entered.wait(10)
            session = inspection.session
            assert session is not None and owners == 1
            pausing = None
            if interrupt == "cancel":
                stopped.set()
            elif interrupt == "child-failure":
                session.process.kill()
                session.process.wait(timeout=5)
            else:
                pausing = pool.submit(inspection.pause)
                session.process.wait(timeout=5)
            release.set()
            with pytest.raises(RenditionUnavailable):
                rendering.result(timeout=10)
            if pausing is not None:
                pausing.result(timeout=10)
                inspection.resume()
            assert session.process.returncode is not None
            assert session.snapshot.closed and owners == 0
            assert inspection.session is None
        finally:
            release.set()
    value = None
    del rendering
    gc.collect()
    if mapping is not None:
        mapping.close()
