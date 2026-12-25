"""Behavior tests for streaming video save and editor previews over recorded edits."""

from __future__ import annotations

import asyncio
import io
import threading
from collections.abc import Mapping
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import (
    AssetRef,
    AssetVault,
    bind_video_value,
    register_video_value_type,
)
from dinkster_caches import DiskCacheStore, LayeredCache, MemoryLRUCache
from dinkster_engine import Engine, EventListener
from dinkster_graph import Graph, GraphNode, Link
from dinkster_inference_wire.media_wire import register_media_types
from dinkster_schema import (
    Input,
    Node,
    NodeSchema,
    Output,
    SlotValue,
    TypeChoice,
    TypeExpr,
    Variant,
    schema_from_wire,
    schema_to_wire,
)
from dinkster_schema.flatten import flatten_body
from dinkster_server import create_app
from dinkster_values import (
    CORE_BOOLEAN,
    IMAGE_TYPE,
    MASK_TYPE,
    VIDEO_TYPE,
    EditedImage,
    TypeRegistry,
    decode_video,
    edit_video,
    edited_image_from_array,
    edited_mask_from_array,
    effective_video_facts,
    encode_video,
    is_edited_media,
    materialize_media,
    register_core_types,
    render_image_png,
    render_mask_png,
    validate_video_encoded,
    video_fingerprint,
    video_from_source,
    video_meta,
)
from dinkster_video_runtime import (
    assemble_video,
    disassemble_video,
    iter_video_pixels,
    save_video_stream,
)
from dinkster_workers import InProcessWorker
from PIL import Image

from tests.async_scenarios import run_scenario
from tests.test_server import build_node_types, build_schemas, finish_job, values_url


def _make_lossless_mkv(frames: np.ndarray, *, fps: int = 30, alpha: bool = False) -> bytes:
    """Encode an asymmetric uint8 [B, H, W, 3|4] batch as lossless MKV."""
    import av

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="matroska") as out:
        if alpha:
            stream = out.add_stream("ffv1", rate=fps)
            stream.pix_fmt = "bgra"
        else:
            stream = out.add_stream("libx264rgb", rate=fps)
            stream.pix_fmt = "rgb24"
            stream.options = {"crf": "0", "preset": "ultrafast", "threads": "1"}
        stream.width = int(frames.shape[2])
        stream.height = int(frames.shape[1])
        for i in range(frames.shape[0]):
            if alpha:
                bgra = np.ascontiguousarray(frames[i][..., [2, 1, 0, 3]])
                vf = av.VideoFrame.from_ndarray(bgra, format="bgra")
            else:
                vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames[i]), format="rgb24")
            for packet in stream.encode(vf):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


def _decode_mkv_frames(data: bytes, *, alpha: bool = False) -> np.ndarray:
    import av

    fmt = "rgba" if alpha else "rgb24"
    with av.open(io.BytesIO(data), mode="r") as container:
        return np.stack([frame.to_ndarray(format=fmt) for frame in container.decode(video=0)])


def _asymmetric_rgb_frames(count: int, height: int, width: int) -> np.ndarray:
    y = np.arange(height, dtype=np.uint16)[:, None]
    x = np.arange(width, dtype=np.uint16)[None, :]
    frames = np.empty((count, height, width, 3), dtype=np.uint8)
    for i in range(count):
        frames[i, :, :, 0] = (x * 5 + i * 23) % 256
        frames[i, :, :, 1] = (y * 7 + i * 31) % 256
        frames[i, :, :, 2] = (x * 3 + y * 2 + i * 41) % 256
    return frames


def _publish_bytes(vault: AssetVault, data: bytes, name: str) -> AssetRef:
    from dinkster_assets import digest_bytes

    digest = digest_bytes(data)
    if not vault.has(digest):
        with vault.writer(digest) as writer:
            writer.write(data)
            writer.commit()
    return AssetRef(digest, name, len(data), resolver=vault)


@pytest.mark.parametrize(
    ("timestamps", "selected_indices"),
    [
        ([0, 10, 20, 30, 40, 50, 60, 70, 80], [4, 7]),
        ([0, 10, 21, 35, 46, 57, 67, 78, 91], [3, 6]),
    ],
)
def test_deferred_extraction_preserves_frames_beyond_probe_estimate(
    timestamps: list[int],
    selected_indices: list[int],
) -> None:
    import av

    frames = _asymmetric_rgb_frames(9, 48, 64)
    buf = io.BytesIO()
    with av.open(buf, "w", format="matroska") as out:
        stream = out.add_stream("ffv1", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "bgr0"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for pixels, timestamp in zip(frames, timestamps, strict=True):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = timestamp, Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    source = video_from_source(buf.getvalue())
    assert cast(int, cast(Mapping[str, object], source["probe"])["frame_count"]) < len(frames)
    for video, expected in (
        (source, frames),
        (edit_video(source, {"frames": {"start_frame": 1}}), frames[1:]),
        (edit_video(source, {"frames": {"start_frame": 1, "fps": 30}}), frames[selected_indices]),
        (edit_video(source, {"trim": {"start_time": 0.04, "duration": 0.04}}), frames[4:8]),
        (
            edit_video(
                edit_video(source, {"trim": {"duration": 0.04}}),
                {"frames": {"start_frame": 2}},
            ),
            frames[2:4],
        ),
        (
            edit_video(
                edit_video(source, {"frames": {"start_frame": 1}}),
                {"frames": {"start_frame": 2}},
            ),
            frames[3:],
        ),
    ):
        parts = disassemble_video(video, deferred=True)
        images = parts["images"]
        assert parts["frame_count"] == len(expected)
        assembled = decode_video(encode_video(assemble_video(images, fps=30)))
        output = io.BytesIO()
        save_video_stream(assembled, output, container="mkv", codec="ffv1")
        np.testing.assert_array_equal(_decode_mkv_frames(output.getvalue()), expected)
        with Image.open(
            io.BytesIO(render_image_png(images, {"batch": str(len(expected) - 1)}))
        ) as preview:
            np.testing.assert_array_equal(np.asarray(preview), expected[-1])


def test_file_backed_streaming_video_save_matches_eager_and_preserves_alpha(
    tmp_path: Path,
) -> None:
    """File-backed frames stay file-backed across spatial/batch edits and stream into save."""
    vault = AssetVault(tmp_path / "vault")
    rgb_src = _asymmetric_rgb_frames(10, 48, 64)
    mkv_bytes = _make_lossless_mkv(rgb_src, fps=30, alpha=False)
    ref = _publish_bytes(vault, mkv_bytes, "clip.mkv")

    video = video_from_source(ref)
    parts = disassemble_video(video, images=True, deferred=True)
    edited = parts["images"]
    assert isinstance(edited, EditedImage)
    assert edited.source_kind == "video"
    assert parts["frame_count"] == 10

    # H.264-in-MKV streams often leave DTS unset on initial packets; packet counting
    # must count non-empty packets rather than dropping frames without DTS.
    import av

    h264_buf = io.BytesIO()
    with av.open(h264_buf, "w", format="matroska") as out:
        stream = cast(Any, out).add_stream("libx264rgb", rate=30)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0", "preset": "ultrafast", "threads": "2"}
        for frame in rgb_src:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        out.mux(stream.encode())
    h264_ref = _publish_bytes(vault, h264_buf.getvalue(), "clip_h264.mkv")
    h264_parts = disassemble_video(video_from_source(h264_ref), images=True, deferred=True)
    assert h264_parts["frame_count"] == 10
    assert isinstance(h264_parts["images"], EditedImage)
    assert h264_parts["images"].batch_size == 10

    # Non-commuting chain: crop -> torch bilinear resize -> horizontal flip -> every 2nd frame.
    edited = (
        edited.with_edit({"op": "crop", "x": 6, "y": 4, "width": 52, "height": 40})
        .with_edit(
            {
                "op": "resize",
                "width": 32,
                "height": 24,
                "method": "bilinear",
                "kernel": "torch",
                "antialias": False,
                "align_corners": None,
                "fit": "stretch",
            }
        )
        .with_edit({"op": "flip", "horizontal": True, "vertical": False})
        .with_edit({"op": "select_range", "start": 0, "stop": 10, "step": 2})
    )
    assert edited.shape == (5, 24, 32, 3)

    # Assemble component VIDEO without materializing; round-trip through v2 wire and metadata.
    comp_video = assemble_video(edited, fps=Fraction(30))
    facts = effective_video_facts(comp_video)
    assert facts["width"] == 32
    assert facts["height"] == 24
    assert facts["frame_count"] == 5
    assert facts["fps"] == Fraction(30)

    meta = video_meta(comp_video)
    assert any(
        cast(dict[str, object], r)["digest"] == ref.digest
        for r in cast(list[object], meta["asset_refs"])
    )

    encoded = encode_video(comp_video)
    validate_video_encoded(encoded, meta)
    decoded = bind_video_value(decode_video(encoded), vault)
    assert isinstance(cast(dict[str, object], decoded["components"])["images"], EditedImage)

    # Stream save via EditedImage component VIDEO.
    streamed_out = io.BytesIO()
    save_video_stream(decoded, streamed_out, container="mkv", codec="ffv1")
    streamed_frames = _decode_mkv_frames(streamed_out.getvalue(), alpha=False)

    # Eager dense control through the same encoder.
    eager_pixels = materialize_media(edited, normalize=True, writable=True)
    eager_video = assemble_video(eager_pixels, fps=Fraction(30))
    eager_out = io.BytesIO()
    save_video_stream(eager_video, eager_out, container="mkv", codec="ffv1")
    eager_frames = _decode_mkv_frames(eager_out.getvalue(), alpha=False)

    assert streamed_frames.shape == (5, 24, 32, 3)
    assert np.array_equal(streamed_frames, eager_frames)

    # Alpha preservation on a real BGRA FFV1 clip.
    rgba_src = np.empty((4, 24, 32, 4), dtype=np.uint8)
    rgba_src[..., :3] = _asymmetric_rgb_frames(4, 24, 32)
    rgba_src[..., 3] = np.linspace(40, 220, 4 * 24 * 32, dtype=np.uint8).reshape(4, 24, 32)
    rgba_ref = _publish_bytes(vault, _make_lossless_mkv(rgba_src, fps=24, alpha=True), "alpha.mkv")
    rgba_parts = disassemble_video(video_from_source(rgba_ref), images=True, deferred=True)
    rgba_edited = cast(EditedImage, rgba_parts["images"]).with_edit(
        {"op": "flip", "horizontal": False, "vertical": True}
    )
    rgba_video = assemble_video(rgba_edited, fps=Fraction(24))
    rgba_out = io.BytesIO()
    save_video_stream(rgba_video, rgba_out, container="mkv", codec="ffv1")
    decoded_rgba = _decode_mkv_frames(rgba_out.getvalue(), alpha=True)
    assert decoded_rgba.shape == (4, 24, 32, 4)
    assert np.array_equal(decoded_rgba, rgba_src[:, ::-1, :, :])


@pytest.mark.parametrize("file_backed", [False, True])
def test_recorded_component_source_encoding_matches_selected_pixels(file_backed: bool) -> None:
    frames = _asymmetric_rgb_frames(6, 64, 64)
    if file_backed:
        parts = disassemble_video(
            video_from_source(_make_lossless_mkv(frames)), images=True, deferred=True
        )
        source = cast(EditedImage, parts["images"])
    else:
        source = edited_image_from_array(frames)
    selected = source.with_edit({"op": "select_range", "start": 1, "stop": 6, "step": 2})
    rate = Fraction(30000, 1001)
    actual, expected = io.BytesIO(), io.BytesIO()
    for images, output in (
        (selected, actual),
        (frames[1:6:2].astype(np.float32) / 255, expected),
    ):
        save_video_stream(
            assemble_video(images, fps=rate, color_space="sRGB"),
            output,
            codec="h264",
            source_components=True,
        )
    actual_frames = _decode_mkv_frames(actual.getvalue())
    assert actual_frames.shape == (3, 64, 64, 3)
    np.testing.assert_array_equal(actual_frames, _decode_mkv_frames(expected.getvalue()))
    assert effective_video_facts(video_from_source(actual.getvalue()))["duration"] == Fraction(
        100, 999
    )


@pytest.mark.parametrize("file_backed", [False, True])
def test_large_source_resize_streams_and_previews_selected_frame(file_backed: bool) -> None:
    from dinkster_video_runtime.renditions import render_frame

    frames = np.full((2, 2160, 3840, 3), 77, dtype=np.uint8)
    frames[1] = 153
    if file_backed:
        source = cast(
            EditedImage,
            disassemble_video(video_from_source(_make_lossless_mkv(frames)), deferred=True)[
                "images"
            ],
        )
    else:
        source = edited_image_from_array(frames)
    edited = source.with_edit(
        {
            "op": "resize",
            "width": 80,
            "height": 64,
            "method": "bilinear",
            "kernel": "torch",
            "antialias": False,
            "align_corners": None,
            "fit": "stretch",
        }
    ).with_edit({"op": "reverse"})
    video = assemble_video(edited, fps=30, color_space="sRGB")
    output = io.BytesIO()
    save_video_stream(video, output, container="mkv", codec="ffv1")
    expected = np.full((2, 64, 80, 3), 153, dtype=np.uint8)
    expected[1] = 77
    np.testing.assert_array_equal(_decode_mkv_frames(output.getvalue()), expected)
    for index in range(2):
        rendition = render_frame(video, {"frame": str(index)})
        with Image.open(io.BytesIO(rendition.data)) as preview:
            np.testing.assert_array_equal(np.asarray(preview), expected[index])
        with Image.open(io.BytesIO(render_image_png(edited, {"batch": str(index)}))) as preview:
            np.testing.assert_array_equal(np.asarray(preview), expected[index])


def test_array_backed_recipe_streams_through_same_video_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large array-backed EditedImage publishes once as .npy asset and streams into save."""
    vault = AssetVault(tmp_path / "vault")
    # > 256 KiB so bind_video_value publishes it once as a content-addressed .npy asset.
    arr = _asymmetric_rgb_frames(8, 128, 128)
    assert arr.nbytes > 256 * 1024

    edited = (
        edited_image_from_array(arr)
        .with_edit({"op": "crop", "x": 8, "y": 12, "width": 100, "height": 96})
        .with_edit(
            {
                "op": "resize",
                "width": 64,
                "height": 48,
                "method": "bilinear",
                "kernel": "torch",
                "antialias": False,
                "align_corners": None,
                "fit": "stretch",
            }
        )
        .with_edit({"op": "reverse"})
        .with_edit({"op": "select_range", "start": 0, "stop": 8, "step": 2})
    )

    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(vault.root))
    comp_video = bind_video_value(assemble_video(edited, fps=Fraction(30)), vault)

    meta = video_meta(comp_video)
    assert len(cast(list[object], meta["asset_refs"])) == 1
    comp_video_again = bind_video_value(assemble_video(edited, fps=Fraction(30)), vault)
    assert video_fingerprint(VIDEO_TYPE)(comp_video) == video_fingerprint(VIDEO_TYPE)(
        comp_video_again
    )

    encoded = encode_video(comp_video)
    validate_video_encoded(encoded, meta)
    decoded = bind_video_value(decode_video(encoded), vault)

    streamed_out = io.BytesIO()
    save_video_stream(decoded, streamed_out, container="mkv", codec="ffv1")
    streamed_frames = _decode_mkv_frames(streamed_out.getvalue(), alpha=False)

    eager_pixels = materialize_media(edited, normalize=True, writable=True)
    eager_out = io.BytesIO()
    save_video_stream(
        assemble_video(eager_pixels, fps=Fraction(30)), eager_out, container="mkv", codec="ffv1"
    )
    eager_frames = _decode_mkv_frames(eager_out.getvalue(), alpha=False)

    assert streamed_frames.shape == (4, 48, 64, 3)
    assert np.array_equal(streamed_frames, eager_frames)


def test_variant_accepts_edits_wire_and_worker_delivery() -> None:
    """TypeChoice Variant accepts_edits round-trips on wire and opts nodes into EditedImage."""
    received_opt_in: list[object] = []
    received_ordinary: list[object] = []

    class OptInSink(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.opt_in_sink",
                body=(
                    TypeChoice(
                        "media",
                        variants=(
                            Variant("video", TypeExpr.concrete(VIDEO_TYPE)),
                            Variant("images", TypeExpr.concrete(IMAGE_TYPE), accepts_edits=True),
                        ),
                        default="images",
                    ),
                    Output("ok", TypeExpr.concrete(IMAGE_TYPE)),
                ),
            )

        @classmethod
        def execute(cls, *, media: SlotValue) -> Mapping[str, object]:
            received_opt_in.append(media.value)
            return cls.outputs(ok=media.value)

    class OrdinarySink(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.ordinary_sink",
                body=(
                    TypeChoice(
                        "media",
                        variants=(
                            Variant("video", TypeExpr.concrete(VIDEO_TYPE)),
                            Variant("images", TypeExpr.concrete(IMAGE_TYPE)),
                        ),
                        default="images",
                    ),
                    Output("ok", TypeExpr.concrete(IMAGE_TYPE)),
                ),
            )

        @classmethod
        def execute(cls, *, media: SlotValue) -> Mapping[str, object]:
            received_ordinary.append(media.value)
            # Ordinary consumer gets writable pixels; mutating must succeed without error.
            cast(np.ndarray, media.value)[0, 0, 0, 0] = 0.0
            return cls.outputs(ok=media.value)

    class Producer(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.edited_producer",
                body=(Output("images", TypeExpr.concrete(IMAGE_TYPE)),),
            )

        @classmethod
        def execute(cls) -> Mapping[str, object]:
            arr = _asymmetric_rgb_frames(3, 8, 12)
            return cls.outputs(
                images=edited_image_from_array(arr).with_edit(
                    {"op": "flip", "horizontal": True, "vertical": False}
                )
            )

    # Wire round-trip and flattening preserve Variant.accepts_edits.
    schema = OptInSink.define_schema()
    roundtripped = schema_from_wire(schema_to_wire(schema))
    flat = flatten_body(roundtripped.body, {}, {}, {"media": "images"})
    media_input = next(item for item in flat.inputs if item.id == "media")
    assert media_input.accepts_edits is True

    nodes: list[type[Node]] = [Producer, OptInSink, OrdinarySink]
    schemas = build_schemas(nodes)
    registry = TypeRegistry()
    register_core_types(registry)
    register_media_types(registry)
    register_video_value_type(registry, VIDEO_TYPE)
    engine = Engine(
        schemas=schemas,
        registry=registry,
        worker=InProcessWorker(build_node_types(nodes), registry),
        cache=MemoryLRUCache(),
    )
    graph = Graph(
        nodes={
            "prod": GraphNode("test.edited_producer", {}),
            "opt": GraphNode("test.opt_in_sink", {"media": Link("prod", "images")}),
            "ord": GraphNode("test.ordinary_sink", {"media": Link("prod", "images")}),
        }
    )
    run_scenario(engine.run(graph, ["opt", "ord"]))
    assert len(received_opt_in) == 1
    assert is_edited_media(received_opt_in[0])
    assert len(received_ordinary) == 1
    assert isinstance(received_ordinary[0], np.ndarray)
    assert received_ordinary[0].flags.writeable


def test_http_editor_previews_metadata_cache_identity_cancellation_and_replay(
    tmp_path: Path,
) -> None:
    """HTTP /api/values serves edited previews, cache identity, cancellation, and replay."""
    vault = AssetVault(tmp_path / "vault")
    rgb_src = _asymmetric_rgb_frames(6, 24, 32)
    mkv_ref = _publish_bytes(vault, _make_lossless_mkv(rgb_src, fps=30, alpha=False), "src.mkv")

    open_calls = 0

    class CountingAsset:
        def __init__(self, inner: AssetRef) -> None:
            self._inner = inner

        def to_wire(self) -> dict[str, object]:
            return self._inner.to_wire()

        def open(self) -> Any:
            nonlocal open_calls
            open_calls += 1
            return self._inner.open()

    mask_src = np.stack(
        [np.full((16, 20), (i + 1) / 5.0, dtype=np.float32) for i in range(4)],
        axis=0,
    )

    class ProduceEdited(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.produce_edited",
                body=(
                    Input("flip_h", TypeExpr.concrete(CORE_BOOLEAN), default=True),
                    Output("images", TypeExpr.concrete(IMAGE_TYPE), preview=True),
                    Output("mask", TypeExpr.concrete(MASK_TYPE), preview=True),
                    Output("video", TypeExpr.concrete(VIDEO_TYPE), preview=True),
                ),
            )

        @classmethod
        def execute(cls, *, flip_h: bool = True) -> Mapping[str, object]:
            base_video = video_from_source(mkv_ref)
            edited_img = cast(
                EditedImage, disassemble_video(base_video, images=True, deferred=True)["images"]
            )
            edited_img = (
                edited_img.with_edit({"op": "crop", "x": 4, "y": 2, "width": 24, "height": 20})
                .with_edit({"op": "flip", "horizontal": flip_h, "vertical": False})
                .with_edit({"op": "reverse"})
                .with_edit({"op": "select_range", "start": 0, "stop": 6, "step": 2})
            )
            edited_mask = edited_mask_from_array(mask_src).with_edit({"op": "reverse"})
            comp_video = assemble_video(edited_img, fps=Fraction(30))
            return cls.outputs(images=edited_img, mask=edited_mask, video=comp_video)

    class PixelControl(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.pixel_control",
                body=(
                    Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("images", TypeExpr.concrete(IMAGE_TYPE), preview=True),
                ),
            )

        @classmethod
        def execute(cls, *, images: Any) -> Mapping[str, object]:
            assert isinstance(images, np.ndarray)
            assert images.flags.writeable
            return cls.outputs(images=images)

    nodes: list[type[Node]] = [ProduceEdited, PixelControl]
    schemas = build_schemas(nodes)
    memory_cache = MemoryLRUCache()
    disk_registry = TypeRegistry()
    register_core_types(disk_registry)
    register_media_types(disk_registry, resolver=vault)
    register_video_value_type(disk_registry, VIDEO_TYPE, resolver=vault)
    disk_cache = DiskCacheStore(tmp_path / "disk_cache", disk_registry)
    layered_cache = LayeredCache(memory_cache, disk_cache)

    def factory(on_event: EventListener) -> Engine:
        registry = TypeRegistry()
        register_core_types(registry)
        register_media_types(registry, resolver=vault)
        register_video_value_type(registry, VIDEO_TYPE, resolver=vault)
        return Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=layered_cache,
            on_event=on_event,
        )

    async def scenario() -> None:
        from dinkster_assets import LibraryStore
        from dinkster_server.library import ASSET_GRANTS_KEY

        store = LibraryStore(tmp_path / "library.db")
        store.grant_asset("local", mkv_ref.digest, mkv_ref)
        app = create_app(factory, schemas)
        app[ASSET_GRANTS_KEY] = store
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            # 1. Execute via HTTP with deferred branch + conventional pixel control.
            graph_a = Graph(
                nodes={
                    "p": GraphNode("test.produce_edited", {"flip_h": True}),
                    "ctrl": GraphNode("test.pixel_control", {"images": Link("p", "images")}),
                }
            )
            await finish_job(client, graph_a, ["p", "ctrl"], job_id="job-a")

            # 2. Effective metadata available via HTTP without full decode.
            img_disc = await (
                await client.get(values_url("p", job_id="job-a", output_id="images"))
            ).json()
            assert img_disc["descriptor"]["meta"]["shape"] == [3, 20, 24, 3]
            vid_disc = await (
                await client.get(values_url("p", job_id="job-a", output_id="video"))
            ).json()
            assert vid_disc["descriptor"]["meta"]["effective"]["width"] == 24
            assert vid_disc["descriptor"]["meta"]["effective"]["height"] == 20
            assert vid_disc["descriptor"]["meta"]["effective"]["frame_count"] == 3

            # 3. Edited image PNG preview: reverse + every-2nd means batch=0 is source frame 5!
            # Expected: source frame 5, cropped (4, 2, 24, 20), horizontally flipped.
            expected_frame0 = rgb_src[5, 2:22, 4:28, :][:, ::-1, :]
            expected_frame2 = rgb_src[1, 2:22, 4:28, :][:, ::-1, :]
            expected_png0 = render_image_png(expected_frame0)
            expected_png2 = render_image_png(expected_frame2)

            resp0 = await client.get(
                values_url("p", job_id="job-a", output_id="images") + "&rendition=png&batch=0"
            )
            assert resp0.status == 200
            png0 = await resp0.read()
            etag0 = resp0.headers["ETag"]
            assert png0 == expected_png0

            resp2 = await client.get(
                values_url("p", job_id="job-a", output_id="images") + "&rendition=png&batch=2"
            )
            assert resp2.status == 200
            png2 = await resp2.read()
            etag2 = resp2.headers["ETag"]
            assert png2 == expected_png2
            # Preview parameter changes thumbnail cache identity.
            assert etag0 != etag2

            # 4. Edited mask PNG preview supports batch selection and shows reversed frames.
            mask_resp0 = await client.get(
                values_url("p", job_id="job-a", output_id="mask") + "&rendition=png&batch=0"
            )
            assert mask_resp0.status == 200
            assert await mask_resp0.read() == render_mask_png(mask_src[3])
            mask_resp2 = await client.get(
                values_url("p", job_id="job-a", output_id="mask") + "&rendition=png&batch=2"
            )
            assert mask_resp2.status == 200
            assert await mask_resp2.read() == render_mask_png(mask_src[1])
            assert mask_resp0.headers["ETag"] != mask_resp2.headers["ETag"]

            # 5. Component VIDEO frame & poster previews evaluate edited frames.
            vframe0 = await client.get(
                values_url("p", job_id="job-a", output_id="video") + "&rendition=frame&frame=0"
            )
            assert vframe0.status == 200
            assert vframe0.headers["X-Dinkster-Frame-Index"] == "0"
            vimg0 = np.asarray(Image.open(io.BytesIO(await vframe0.read())))
            assert np.array_equal(vimg0, expected_frame0)

            vframe2 = await client.get(
                values_url("p", job_id="job-a", output_id="video") + "&rendition=frame&frame=2"
            )
            assert vframe2.status == 200
            assert vframe2.headers["X-Dinkster-Frame-Index"] == "2"
            vimg2 = np.asarray(Image.open(io.BytesIO(await vframe2.read())))
            assert np.array_equal(vimg2, expected_frame2)
            assert vframe0.headers["ETag"] != vframe2.headers["ETag"]

            # 6. Different edit recipe on same source gets distinct thumbnail cache identity.
            graph_b = Graph(nodes={"p": GraphNode("test.produce_edited", {"flip_h": False})})
            await finish_job(client, graph_b, ["p"], job_id="job-b")
            resp_b0 = await client.get(
                values_url("p", job_id="job-b", output_id="images") + "&rendition=png&batch=0"
            )
            assert resp_b0.status == 200
            assert resp_b0.headers["ETag"] != etag0
            expected_unflipped0 = rgb_src[5, 2:22, 4:28, :]
            assert await resp_b0.read() == render_image_png(expected_unflipped0)

            # 7. Cache replay condition: clear memory cache, replay from disk cache via HTTP.
            memory_cache.clear()
            await finish_job(client, graph_a, ["p"], job_id="job-replay")
            replay_resp = await client.get(
                values_url("p", job_id="job-replay", output_id="images") + "&rendition=png&batch=0"
            )
            assert replay_resp.status == 200
            assert await replay_resp.read() == expected_png0

            # 8. Cancellation releases owned reader without poisoning cache or sibling references.
            from dinkster_server.app import STATE_KEY

            entered = threading.Event()
            release = threading.Event()
            state = app[STATE_KEY]
            orig_render = state.engine.registry.render
            call_count = 0

            def gated_render(value: Any, kind: str | None = None, parameters: Any = None) -> Any:
                nonlocal call_count
                call_count += 1
                if parameters == {"batch": "1"} and call_count == 1:
                    entered.set()
                    release.wait(timeout=5.0)
                return orig_render(value, kind, parameters)

            state.engine.registry.render = gated_render  # type: ignore[method-assign]
            try:
                url_batch1 = (
                    values_url("p", job_id="job-a", output_id="images") + "&rendition=png&batch=1"
                )
                req_task = asyncio.create_task(client.get(url_batch1))
                assert await asyncio.to_thread(entered.wait, 5.0)
                req_task.cancel()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await req_task
                # Cache must not hold stale/cancelled entry; sibling requests succeed.
                sibling = await client.get(url_batch1)
                assert sibling.status == 200
                expected_frame1 = rgb_src[3, 2:22, 4:28, :][:, ::-1, :]
                assert await sibling.read() == render_image_png(expected_frame1)
            finally:
                state.engine.registry.render = orig_render  # type: ignore[method-assign]
        finally:
            await client.close()

    run_scenario(scenario())

    # Also verify early reader close via closing(iter_video_pixels(...)) leaves sibling valid.
    counting = CountingAsset(mkv_ref)
    edited = cast(
        EditedImage,
        disassemble_video(video_from_source(counting), images=True, deferred=True)["images"],
    )
    comp = assemble_video(edited, fps=Fraction(30))
    open_calls = 0
    with closing(iter_video_pixels(comp)) as frames:
        _, first = next(frames)
    assert first.shape == (24, 32, 3)
    assert open_calls == 1
    # Sibling still works cleanly after early close.
    with closing(iter_video_pixels(comp)) as frames:
        all_frames = [f for _, f in frames]
    assert len(all_frames) == 6
    assert open_calls == 2
