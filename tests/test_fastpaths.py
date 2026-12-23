"""Focused regression tests for execution, verification, and video fast paths."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO, cast

import av
import numpy as np
import pytest
from dinkster_assets import AssetError, AssetWriter
from dinkster_assets import integrity as asset_integrity
from dinkster_assets.identity import digest_bytes
from dinkster_assets.library import load_write_records
from dinkster_library import previews as library_previews
from dinkster_library.asset_identity import new_hasher as original_new_hasher
from dinkster_library.previews import ContentMismatch, file_thumbnail, file_video_rendition
from dinkster_values import coerce_video, edit_video, video_from_source
from dinkster_values.image_codec import decode_image_file, render_image_png
from dinkster_video_runtime.runtime import iter_video_pixels, save_video_stream
from PIL import Image, ImageCms

from dinkster import lazy_worker as lazy_worker_mod
from dinkster.lazy_worker import LazyWorker


class _SimpleWriteAuthority:
    def __init__(self, root: Path) -> None:
        self._root = root

    def writable_root(self, mount_id: str) -> Path:
        if mount_id != "outputs":
            raise AssetError(f"unknown mount {mount_id}")
        return self._root


def _make_sample_mp4() -> bytes:
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as container:
        mux = cast(Any, container)
        stream = mux.add_stream("libx264", rate=8)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        for idx in range(4):
            arr = np.zeros((48, 64, 3), dtype=np.uint8)
            arr[:24, :32, 0] = 220
            arr[24:, 32:, 1] = 200
            arr[:, :, 2] = idx * 40
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = idx
            frame.time_base = Fraction(1, 8)
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    return buf.getvalue()


def test_direct_save_reports_encoded_format_for_small_av1(tmp_path: Path) -> None:
    writer = AssetWriter(_SimpleWriteAuthority(tmp_path))
    video = video_from_source(_make_sample_mp4())
    notices: list[Mapping[str, object]] = []
    ref = writer.save_direct(
        {"mount": "outputs", "prefix": "Clip"},
        lambda stream: save_video_stream(
            video, stream, container="webm", codec="av1", on_diagnostic=notices.append
        ),
        limit=1024 * 1024,
    )
    (notice,) = notices
    assert notice["code"] == "media_format_fallback"
    path = writer.recover_named_asset(ref)
    assert path is not None
    with av.open(path) as saved:
        assert saved.streams.video[0].codec_context.codec.canonical_name == "ffv1"
        frames = list(saved.decode(video=0))
        assert len(frames) == 4
        assert notice["effective"] == {
            "container": "mkv",
            "codec": "ffv1",
            "pixelFormat": frames[0].format.name,
            "channelLayout": None,
        }


def test_video_save_reports_frames_and_cancels_before_publication(tmp_path: Path) -> None:
    from threading import Event

    from dinkster_schema.reporting import use_reporter
    from dinkster_workers.execution import ExecutionContext, use_execution_context

    writer = AssetWriter(_SimpleWriteAuthority(tmp_path))
    video = video_from_source(_make_sample_mp4())
    stop = Event()
    reports: list[Mapping[str, object]] = []
    previews: list[bytes] = []

    def observe(name: str, data: Mapping[str, object], blob: bytes | None) -> None:
        if name == "progress":
            reports.append(data)
            if data.get("text") == "Finalizing video":
                stop.set()
        elif name == "preview" and blob is not None:
            previews.append(blob)

    context = ExecutionContext(None, None, preview_mode="auto", cancelled=stop.is_set)
    with use_execution_context(context), use_reporter(observe):
        with pytest.raises(InterruptedError):
            writer.save_direct(
                {"mount": "outputs", "prefix": "Clip"},
                lambda stream: save_video_stream(video, stream, crf=18),
                limit=1024 * 1024,
            )
        assert not list(tmp_path.iterdir())
        assert any(row["step"] == 1 and row["total"] == 4 for row in reports)
        assert all(
            not row["total"] or cast(int, row["step"]) < cast(int, row["total"]) for row in reports
        )
        with Image.open(io.BytesIO(previews[0])) as preview:
            assert preview.size == (64, 48)
            assert np.asarray(preview)[8, 8, 0] > 180

        stop.clear()
        previews.clear()
        target = io.BytesIO()
        save_video_stream(video, target)
        assert not previews
        assert target.getvalue() == video["source"]


def test_save_direct_and_recover_named_asset_preserve_verification_without_rehash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mount_root = tmp_path / "outputs"
    mount_root.mkdir()
    writer = AssetWriter(_SimpleWriteAuthority(mount_root))
    payload = _make_sample_mp4()

    def encode_fn(stream: BinaryIO) -> tuple[str, str]:
        stream.write(payload)
        return ".mp4", "video/mp4"

    ref = writer.save_direct(
        {"mount": "outputs", "prefix": "video/Clip"},
        encode_fn,
        limit=10 * 1024 * 1024,
    )
    assert ref.size == len(payload)
    assert ref.digest == digest_bytes(payload)
    relative = ref.virtual_path.split("/", 2)[2]
    initial_row = load_write_records(mount_root)[relative]
    assert isinstance(initial_row.get("verification"), dict)

    asset_integrity.clear_verified_cache()
    hash_calls = 0
    original_hash = asset_integrity._hash_handle

    def counting_hash(handle: BinaryIO) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return original_hash(handle)

    monkeypatch.setattr(asset_integrity, "_hash_handle", counting_hash)
    recovered = writer.recover_named_asset(ref)
    assert recovered == mount_root / relative
    assert hash_calls == 0

    after_row = load_write_records(mount_root)[relative]
    assert after_row.get("verification") == initial_row.get("verification")


def test_preview_and_thumbnail_cache_hits_skip_rehash_and_detect_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (40, 30), "teal").save(img_path, format="PNG")
    img_digest = digest_bytes(img_path.read_bytes())

    hash_calls = 0

    def counting_hasher() -> Any:
        nonlocal hash_calls
        hash_calls += 1
        return original_new_hasher()

    monkeypatch.setattr(library_previews, "new_hasher", counting_hasher)
    library_previews._verified_stats.clear()
    library_previews._cache.clear()

    first_thumb = file_thumbnail(img_path, img_digest, 128)
    assert hash_calls == 1
    second_thumb = file_thumbnail(img_path, img_digest, 128)
    assert second_thumb == first_thumb
    assert hash_calls == 1

    vid_path = tmp_path / "sample.mp4"
    vid_bytes = _make_sample_mp4()
    vid_path.write_bytes(vid_bytes)
    vid_digest = digest_bytes(vid_bytes)
    rendition_cache = tmp_path / "renditions"

    hash_calls = 0
    first_rendition = file_video_rendition(vid_path, vid_digest, rendition_cache, frame="0")
    assert hash_calls == 1
    second_rendition = file_video_rendition(vid_path, vid_digest, rendition_cache, frame="0")
    assert second_rendition.data == first_rendition.data
    assert hash_calls == 1

    vid_path.write_bytes(b"corrupted video payload")
    with pytest.raises(ContentMismatch):
        file_video_rendition(vid_path, vid_digest, rendition_cache, frame="0")


def test_scrub_cache_shares_resolved_pictures_and_evicts_only_disposable_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library import video_cache
    from dinkster_values.registry import InvalidRenditionRequest
    from dinkster_video_runtime import renditions

    source = tmp_path / "original.mp4"
    data = _make_sample_mp4()
    source.write_bytes(data)
    digest = digest_bytes(data)
    cache = tmp_path / "renditions"
    zero = file_video_rendition(source, digest, cache, frame="0")
    one = file_video_rendition(source, digest, cache, frame="1")
    with monkeypatch.context() as cached_only:

        def unavailable(*args: object, **kwargs: object) -> None:
            raise AssertionError("cached relative frame should not decode again")

        cached_only.setattr(renditions, "render_frame", unavailable)
        assert file_video_rendition(source, digest, cache, frame="0", offset=1) == one
        assert file_video_rendition(source, digest, cache, frame="1", offset=-1) == zero
        assert file_video_rendition(source, digest, cache, frame="1", offset=-10) == zero
    with pytest.raises(InvalidRenditionRequest):
        file_video_rendition(source, digest, cache, frame="1000", offset=-1000)
    monkeypatch.setattr(video_cache, "MAX_FILES", 4)
    first = file_video_rendition(source, digest, cache, frame="0.001s")
    assert file_video_rendition(source, digest, cache, frame="0.002s") == first
    assert file_video_rendition(source, digest, cache, frame="0") == first
    assert sum(f.stat().st_size == len(first.data) for f in cache.rglob("frame-*")) == 1
    monkeypatch.setattr(video_cache, "MAX_BYTES", len(first.data) + 512)
    second = file_video_rendition(source, digest, cache, frame="1")
    assert second.frame_index == 1
    assert sum(f.stat().st_size for f in cache.rglob("frame-*")) <= video_cache.MAX_BYTES
    assert file_video_rendition(source, digest, cache, frame="0.001s") == first
    assert source.read_bytes() == data


@pytest.mark.parametrize("size", [128, 256, 512])
@pytest.mark.parametrize(
    "kind",
    ["jpeg", "png", "icc", "exif", "rgba", "palette", "transparent-rgb", "late-trns", "uint16"],
)
def test_file_thumbnail_preserves_image_codec_output(tmp_path: Path, kind: str, size: int) -> None:
    y, x = np.indices((293, 607))
    pixels = np.stack(((x * 7 + y) % 256, (y * 3) % 256, (x + y * 11) % 256), axis=-1)
    image = Image.fromarray(pixels.astype(np.uint8))
    options: dict[str, Any] = {}
    if kind == "icc":
        options["icc_profile"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    elif kind == "exif":
        exif = Image.Exif()
        exif[274] = 6
        options["exif"] = exif
    elif kind == "rgba":
        image.putalpha(Image.fromarray(((x * 13 + y) % 256).astype(np.uint8)))
    elif kind == "palette":
        image = image.quantize(colors=16)
        options["transparency"] = 3
    elif kind in {"transparent-rgb", "late-trns"}:
        image.paste((0, 0, 0), (0, 0, 303, 146))
        options["transparency"] = (0, 0, 0)
    elif kind == "uint16":
        image = Image.fromarray(((x * 89 + y * 31) % 65536).astype(np.uint16))
    path = tmp_path / "image"
    image.save(path, "JPEG" if kind == "jpeg" else "PNG", **options)
    if kind == "late-trns":
        data = path.read_bytes()
        chunks: list[bytes] = []
        offset = 8
        while offset < len(data):
            end = offset + int.from_bytes(data[offset : offset + 4], "big") + 12
            chunks.append(data[offset:end])
            offset = end
        transparency = next(chunk for chunk in chunks if chunk[4:8] == b"tRNS")
        # Pillow accepts metadata after IDAT and exposes it only after load().
        path.write_bytes(
            data[:8]
            + b"".join(chunk for chunk in chunks[:-1] if chunk != transparency)
            + transparency
            + chunks[-1]
        )
    source = SimpleNamespace(open=lambda: path.open("rb"))
    decoded = cast(Any, decode_image_file(source))
    with Image.open(io.BytesIO(render_image_png(decoded))) as reference:
        reference.thumbnail((size, size), Image.Resampling.LANCZOS)
        expected = io.BytesIO()
        reference.save(expected, "WEBP", quality=82)

    result = file_thumbnail(path, digest_bytes(path.read_bytes()), size)
    assert result.image == expected.getvalue()
    assert result.source_size == (decoded.shape[-2], decoded.shape[-3])
    assert result.media_type == "image/webp"


def test_planar_yuv_crop_and_verified_probe_cache_preserve_pixels() -> None:
    mp4_bytes = _make_sample_mp4()
    video = video_from_source(mp4_bytes)
    cropped = edit_video(video, {"crop": {"x": 8, "y": 8, "width": 32, "height": 24}})
    re_coerced = coerce_video(
        {
            "source": mp4_bytes,
            "probe": dict(cast(dict[str, object], video["probe"])),
            "edits": cropped["edits"],
        }
    )
    frames = [arr for _t, arr in iter_video_pixels(re_coerced)]
    assert len(frames) == 4
    assert frames[0].shape == (24, 32, 3)

    out_buf = io.BytesIO()
    suffix, mime = save_video_stream(re_coerced, out_buf, container="mp4", codec="h264", crf=18)
    assert (suffix, mime) == (".mp4", "video/mp4")
    saved = video_from_source(out_buf.getvalue())
    saved_frames = [arr for _t, arr in iter_video_pixels(saved)]
    assert len(saved_frames) == 4
    assert saved_frames[0].shape == (24, 32, 3)


def test_lazy_worker_close_cancels_inflight_prewarm_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lazy_worker_mod, "source_digest", lambda _manifest: "sha256:fixed")
    started = asyncio.Event()
    cancelled = False
    closed_calls = 0

    async def slow_start() -> Any:
        nonlocal cancelled
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def fast_close() -> None:
        nonlocal closed_calls
        closed_calls += 1

    worker = LazyWorker(
        cast(Any, SimpleNamespace(name="demo-pack")),
        cast(Any, SimpleNamespace(source="sha256:fixed", schemas={})),
        slow_start,
        fast_close,
    )

    async def scenario() -> None:
        prewarm = asyncio.create_task(worker.ensure_started())
        await started.wait()
        await asyncio.wait_for(worker.close(), timeout=0.5)
        prewarm.cancel()
        await asyncio.gather(prewarm, return_exceptions=True)

    asyncio.run(scenario())
    assert cancelled is True
    assert closed_calls >= 1
