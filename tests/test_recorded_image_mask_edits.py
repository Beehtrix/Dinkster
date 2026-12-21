"""Contract, parity, metadata, and window-reader tests for recorded media edits (#2204)."""

from __future__ import annotations

import io
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import av
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from av.filter import Graph
from dinkster_api.v1 import (
    MEDIA_EDIT_LIMIT,
    MEDIA_MAX_BATCH,
    MEDIA_MAX_DIMENSION,
    MEDIA_MAX_WINDOW_BYTES,
    ArrayPixelSource,
    EditedImage,
    MediaWindowReader,
    VideoFileSource,
    annotate_image,
    annotate_mask,
    append_media_edit,
    crop_edit,
    edit_video,
    edited_image_from_array,
    edited_image_from_video,
    edited_mask_from_array,
    effective_video_facts,
    flip_edit,
    image_array_meta,
    image_input,
    image_storage_input,
    mask_array_meta,
    materialize_media,
    open_media_window,
    render_image_png,
    render_mask_png,
    repeat_edit,
    resize_edit,
    reverse_edit,
    rotate_90_edit,
    select_range_edit,
    video_from_source,
)
from dinkster_assets import AssetRef, AssetVault, digest_bytes, publish_array_source
from dinkster_inference.utils import common_upscale
from dinkster_values.media_edits import apply_media_edits_eager
from dinkster_values.timeline_video import TimelineVideo
from dinkster_values.video_document import video_reference
from dinkster_video_runtime import assemble_video, disassemble_video, save_video_stream
from dinkster_video_runtime.document import clip, make, mutate


def _asymmetric_image(
    batch: int = 7, height: int = 13, width: int = 19, channels: int = 3
) -> np.ndarray:
    """Distinct asymmetric (b, y, x, c) pixels so flips, rotations, and crops never collide."""
    rng = np.random.default_rng(20261204 + batch * 100 + height * 10 + width)
    return rng.uniform(0.02, 0.98, size=(batch, height, width, channels)).astype(np.float32)


def _asymmetric_soft_mask(batch: int = 7, height: int = 13, width: int = 19) -> np.ndarray:
    """Continuous soft float32 mask in [0, 1] with non-quantized values."""
    rng = np.random.default_rng(999123 + batch * 100 + height * 10 + width)
    return rng.uniform(0.01, 0.99, size=(batch, height, width)).astype(np.float32)


def _asymmetric_uint8_image(
    batch: int = 7, height: int = 13, width: int = 19, channels: int = 3
) -> np.ndarray:
    b = np.arange(batch, dtype=np.uint32)[:, None, None, None]
    y = np.arange(height, dtype=np.uint32)[None, :, None, None]
    x = np.arange(width, dtype=np.uint32)[None, None, :, None]
    c = np.arange(channels, dtype=np.uint32)[None, None, None, :]
    return ((b * 41 + y * 11 + x * 5 + c * 67) % 256).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Immutability, source sharing, and writable output isolation
# ---------------------------------------------------------------------------


def test_immutability_source_sharing_and_mutation_isolation() -> None:
    pixels = _asymmetric_image(batch=5, height=11, width=17, channels=4)
    snapshot = pixels.copy()
    base = edited_image_from_array(pixels)

    # Mutating caller's original writable array after construction must not affect EditedImage.
    pixels[:] = 0.0
    np.testing.assert_array_equal(materialize_media(base), snapshot)

    # A read-only numpy view over a writable base must also be isolated (own=False and own=True).
    from dinkster_api.v1 import IMAGE_TYPE, image_array_fingerprint

    backing = _asymmetric_image(batch=3, height=7, width=10)
    backing_snapshot = backing.copy()
    ro_view = backing[:]
    ro_view.setflags(write=False)
    for own_flag in (False, True):
        wrapped = edited_image_from_array(ro_view, own=own_flag)
        sibling = wrapped.with_edit(flip_edit(horizontal=True))
        fp_before = image_array_fingerprint(IMAGE_TYPE)(wrapped)
        expected_sibling = materialize_media(sibling).copy()
        backing[:] = 0.0
        np.testing.assert_array_equal(materialize_media(wrapped), backing_snapshot)
        np.testing.assert_array_equal(materialize_media(sibling), expected_sibling)
        assert image_array_fingerprint(IMAGE_TYPE)(wrapped) == fp_before
        # Mutating exposed source.array (via setflags or torch.from_numpy) cannot alter backing.
        exposed = cast(ArrayPixelSource, wrapped.source).array
        exposed.setflags(write=True)
        exposed[:] = 0.75
        torch.from_numpy(cast(ArrayPixelSource, wrapped.source).array).zero_()
        np.testing.assert_array_equal(materialize_media(wrapped), backing_snapshot)
        np.testing.assert_array_equal(materialize_media(sibling), expected_sibling)
        assert image_array_fingerprint(IMAGE_TYPE)(wrapped) == fp_before
        backing[:] = backing_snapshot

    # Appending edits returns a new value sharing the exact same immutable source.
    cropped = base.with_edit(crop_edit(2, 1, 9, 7))
    flipped = cropped.with_edit(flip_edit(horizontal=True))
    assert cropped.source is base.source
    assert flipped.source is base.source
    assert len(base.edits) == 0
    assert len(cropped.edits) == 1
    assert len(flipped.edits) == 2

    # Frozen containers reject attribute and mapping mutation.
    with pytest.raises((TypeError, AttributeError)):
        cast(Any, cropped).edits = ()
    with pytest.raises(TypeError):
        cast(Any, cropped.edits[0])["width"] = 1

    # Buffers from read_window, materialize_media, image_input, and torch views are isolated.
    win = flipped.read_window(0, 3)
    assert win.flags.writeable
    expected = win.copy()
    win[:] = -999.0
    np.testing.assert_array_equal(flipped.read_window(0, 3), expected)

    mat = cast(np.ndarray, image_input(flipped))
    assert mat.flags.writeable
    expected_all = mat.copy()
    t = torch.as_tensor(mat)
    t.zero_()
    np.testing.assert_array_equal(materialize_media(flipped), expected_all)


# ---------------------------------------------------------------------------
# 2. Exact numerical parity against eager evaluation
# ---------------------------------------------------------------------------


def test_rotate_90_matches_clockwise_convention_and_swaps_dimensions() -> None:
    # Matches dinkster_nodes_image Transform rotate=90 (clockwise).
    frame = np.array(
        [[[0.0], [0.25], [1.0]], [[0.5], [0.75], [0.0]]],
        dtype=np.float32,
    )[None, :, :, :]  # (1, H=2, W=3, C=1)
    expected = np.array(
        [[[0.5], [0.0]], [[0.75], [0.25]], [[0.0], [1.0]]],
        dtype=np.float32,
    )[None, :, :, :]  # (1, H=3, W=2, C=1)

    edited = edited_image_from_array(frame).with_edit(rotate_90_edit(1))
    assert edited.shape == (1, 3, 2, 1)
    np.testing.assert_array_equal(materialize_media(edited), expected)

    # Full 4 quarter turns return bit-exact original.
    full_turn = edited.with_edits([rotate_90_edit(1), rotate_90_edit(2)])
    assert full_turn.shape == (1, 2, 3, 1)
    np.testing.assert_array_equal(materialize_media(full_turn), frame)


def test_noncommuting_crop_resize_and_repeated_resizes_never_reorder_or_fuse() -> None:
    pixels = _asymmetric_image(batch=5, height=19, width=29, channels=3)

    crop_then_resize = [
        crop_edit(3, 2, 17, 13),
        resize_edit(11, 9, method="bilinear", kernel="torch", antialias=False),
    ]
    resize_then_crop = [
        resize_edit(22, 16, method="bilinear", kernel="torch", antialias=False),
        crop_edit(3, 2, 11, 9),
    ]
    res_a = materialize_media(edited_image_from_array(pixels, edits=crop_then_resize))
    res_b = materialize_media(edited_image_from_array(pixels, edits=resize_then_crop))
    eager_a = apply_media_edits_eager(pixels, crop_then_resize)
    eager_b = apply_media_edits_eager(pixels, resize_then_crop)
    np.testing.assert_array_equal(res_a, eager_a)
    np.testing.assert_array_equal(res_b, eager_b)
    assert not np.allclose(res_a, res_b)

    # Two sequential resizes must NOT be fused into one direct resize.
    repeated = [
        resize_edit(9, 7, method="bilinear", kernel="torch", antialias=False),
        resize_edit(15, 11, method="bilinear", kernel="torch", antialias=False),
    ]
    direct = [resize_edit(15, 11, method="bilinear", kernel="torch", antialias=False)]
    res_rep = materialize_media(edited_image_from_array(pixels, edits=repeated))
    res_dir = materialize_media(edited_image_from_array(pixels, edits=direct))
    eager_rep = apply_media_edits_eager(pixels, repeated)
    np.testing.assert_array_equal(res_rep, eager_rep)
    assert not np.allclose(res_rep, res_dir)


@pytest.mark.parametrize(
    ("method", "antialias", "fit"),
    [
        ("nearest", False, "stretch"),
        ("nearest-exact", False, "stretch"),
        ("bilinear", False, "stretch"),
        ("bilinear", True, "stretch"),
        ("bicubic", False, "stretch"),
        ("bicubic", True, "stretch"),
        ("area", False, "stretch"),
        ("lanczos", False, "stretch"),
        ("bislerp", False, "stretch"),
        ("bilinear", False, "crop"),
        ("bilinear", False, "pad"),
    ],
)
def test_resize_kernels_match_reference_eager_and_chunked(
    method: str, antialias: bool, fit: str
) -> None:
    pixels = _asymmetric_image(batch=5, height=17, width=23, channels=3)
    op = resize_edit(
        14,
        10,
        method=method,
        kernel="torch",
        antialias=antialias,
        fit=fit,
        pad_color=[0.2, 0.4, 0.6] if fit == "pad" else None,
    )
    edited = edited_image_from_array(pixels, edits=[op])
    eager = apply_media_edits_eager(pixels, [op])

    # Chunk evaluation must match eager per-operation result bit-for-bit.
    # For bislerp, dinkster_inference.utils.bislerp flattens (N, H, W, C) into (-1, C)
    # before torch.norm/acos/sin, causing up to 1 ULP (~1.8e-7) SIMD lane variance when
    # batch size changes from 5 to 1; whole-batch materialize_media stays bit-exact.
    with open_media_window(edited) as reader:
        chunks = list(reader.iter_chunks(chunk_frames=2))
    chunked = np.concatenate(chunks, axis=0)
    np.testing.assert_array_equal(materialize_media(edited), eager)
    if method == "bislerp":
        np.testing.assert_allclose(chunked, eager, atol=2e-7, rtol=0.0)
    else:
        np.testing.assert_array_equal(chunked, eager)

    # Cross-check against dinkster_inference.utils.common_upscale and torch.nn.functional directly.
    if fit in ("stretch", "crop") and not antialias:
        t_in = torch.from_numpy(pixels).movedim(-1, 1)
        crop_mode = "center" if fit == "crop" else "disabled"
        ref = common_upscale(t_in, 14, 10, method, crop_mode).movedim(1, -1).numpy()
        np.testing.assert_array_equal(materialize_media(edited), ref)
        if method == "bislerp":
            np.testing.assert_allclose(chunked, ref, atol=2e-7, rtol=0.0)
        else:
            np.testing.assert_array_equal(chunked, ref)
    elif fit == "stretch" and antialias:
        t_in = torch.from_numpy(pixels).movedim(-1, 1)
        ref = (
            F.interpolate(t_in, size=(10, 14), mode=method, align_corners=False, antialias=True)
            .movedim(1, -1)
            .numpy()
        )
        np.testing.assert_array_equal(chunked, ref)
        # Verify antialias=True actually differs from antialias=False on downscaling.
        no_aa = materialize_media(
            edited_image_from_array(
                pixels,
                edits=[resize_edit(14, 10, method=method, kernel="torch", antialias=False)],
            )
        )
        assert not np.allclose(chunked, no_aa)


@pytest.mark.parametrize(
    ("dtype", "channels", "fit"),
    [
        ("uint8", 3, "stretch"),
        ("uint8", 4, "crop"),
        ("uint16", 3, "crop"),
        ("float32", 4, "stretch"),
    ],
)
def test_ffmpeg_resize_preserves_filter_precision_and_window_values(
    dtype: str, channels: int, fit: str
) -> None:
    pixels = _asymmetric_uint8_image(batch=3, height=17, width=23, channels=channels)
    if dtype == "uint16":
        pixels = pixels.astype(np.uint16) * 251
    elif dtype == "float32":
        pixels = pixels.astype(np.float32) / 263.0
    original = pixels.copy()
    expected = []
    fmt = {
        "uint8": "rgba" if channels == 4 else "rgb24",
        "uint16": "rgb48le",
        "float32": "gbrapf32le",
    }[dtype]
    for index, array in enumerate(pixels):
        frame = av.VideoFrame.from_ndarray(array, format=fmt)
        frame.pts, frame.time_base = index, Fraction(1)
        graph = Graph()
        filters = [
            graph.add_buffer(
                width=frame.width,
                height=frame.height,
                format=frame.format,
                time_base=frame.time_base,
            )
        ]
        if fit == "crop":
            filters.append(graph.add("crop", "if(gt(14/9,a),iw,ih*14/9):if(gt(14/9,a),iw*9/14,ih)"))
        filters.extend(
            (graph.add("scale", "14:9"), graph.add("format", "rgba64le"), graph.add("buffersink"))
        )
        graph.link_nodes(*filters)
        graph.configure()
        graph.push(frame)
        expected.append(graph.pull().to_ndarray()[..., :channels].astype(np.float32) / 65535)
    edited = edited_image_from_array(
        pixels, edits=[resize_edit(14, 9, method="bicubic", kernel="ffmpeg", fit=fit)]
    )
    assert edited.effective_storage_dtype == "fp32"
    np.testing.assert_array_equal(materialize_media(edited), expected)
    with open_media_window(edited) as reader:
        np.testing.assert_array_equal(reader.read(2, 1), expected[2:3])
        np.testing.assert_array_equal(reader.read(0, 2), expected[:2])
    np.testing.assert_array_equal(pixels, original)


def test_complex_chain_odd_batches_endpoints_reverse_repeat_and_swaps() -> None:
    pixels = _asymmetric_image(batch=7, height=15, width=23, channels=3)
    edits = [
        crop_edit(2, 1, 19, 13),
        rotate_90_edit(1),  # swaps (19, 13) -> (13, 19)
        flip_edit(horizontal=True, vertical=False),
        select_range_edit(1, 7, 2),  # odd batch -> indices [1, 3, 5] (len 3)
        resize_edit(11, 14, method="bilinear", kernel="torch", antialias=True),
        reverse_edit(),  # [5, 3, 1]
        repeat_edit(2, order="whole_batch"),  # [5, 3, 1, 5, 3, 1]
        repeat_edit(2, order="each_frame"),  # len 12
        select_range_edit(1, 11, 3),  # indices [1, 4, 7, 10] (len 4)
        rotate_90_edit(3),  # swaps (11, 14) -> (14, 11)
        flip_edit(horizontal=False, vertical=True),
    ]
    edited = edited_image_from_array(pixels, edits=edits)
    assert edited.shape == (4, 11, 14, 3)

    eager = apply_media_edits_eager(pixels, edits)
    np.testing.assert_array_equal(materialize_media(edited), eager)

    # Every chunk size produces identical output to eager.
    for chunk_frames in (1, 2, 3, 4):
        with open_media_window(edited) as reader:
            assembled = np.concatenate(list(reader.iter_chunks(chunk_frames=chunk_frames)), axis=0)
        np.testing.assert_array_equal(assembled, eager)

    # Empty selection preserves empty-batch semantics without error.
    empty = edited_image_from_array(pixels, edits=[select_range_edit(5, 5, 1)])
    assert empty.shape == (0, 15, 23, 3)
    mat_empty = materialize_media(empty)
    assert mat_empty.shape == (0, 15, 23, 3)
    assert mat_empty.dtype == np.float32


def test_mask_contract_soft_vs_categorical_and_polarity() -> None:
    # Soft float32 mask preserves continuous values and 3D [B, H, W] shape without RGB expansion.
    soft = _asymmetric_soft_mask(batch=5, height=13, width=19)
    edits = [
        crop_edit(2, 1, 15, 11),
        rotate_90_edit(1),
        flip_edit(horizontal=True, vertical=True),
        resize_edit(9, 12, method="bilinear", kernel="torch", antialias=True),
        select_range_edit(0, None, 2),
        reverse_edit(),
    ]
    edited_soft = edited_mask_from_array(soft, edits=edits)
    assert edited_soft.shape == (3, 12, 9)
    assert edited_soft.mask_interpretation == "soft"

    eager_soft = apply_media_edits_eager(soft, edits, is_mask=True)
    mat_soft = materialize_media(edited_soft)
    assert mat_soft.ndim == 3
    np.testing.assert_array_equal(mat_soft, eager_soft)
    # Soft values are not quantized to {0, 1}.
    assert np.any((mat_soft > 0.1) & (mat_soft < 0.9))

    # Resize on MASK requires an explicit method (no hidden image default).
    with pytest.raises(ValueError, match="explicit method"):
        edited_mask_from_array(soft, edits=[{"op": "resize", "width": 8, "height": 8}])

    # Categorical mask rejects soft interpolation unless preserve_categorical=False is explicit.
    cat_arr = np.array(
        [[[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]]],
        dtype=np.float32,
    )
    cat = edited_mask_from_array(cat_arr, interpretation="categorical")
    assert cat.mask_interpretation == "categorical"
    assert mask_array_meta(cat)["interpretation"] == "categorical"

    with pytest.raises(ValueError, match="categorical mask resize"):
        cat.with_edit(resize_edit(8, 6, method="bilinear", kernel="torch"))

    cat_nn = cat.with_edit(resize_edit(8, 6, method="nearest-exact", kernel="torch"))
    assert cat_nn.mask_interpretation == "categorical"
    assert set(np.unique(materialize_media(cat_nn)).tolist()) <= {0.0, 1.0}

    cat_downgraded = cat.with_edit(
        resize_edit(8, 6, method="bilinear", kernel="torch", preserve_categorical=False)
    )
    assert cat_downgraded.mask_interpretation == "soft"
    assert mask_array_meta(cat_downgraded)["interpretation"] == "soft"

    # Transparency polarity on uint8 mask matches image_input normalization.
    u8_mask = annotate_mask(
        np.array([[[0, 64, 128, 255], [32, 96, 192, 224]]], dtype=np.uint8),
        polarity="transparency",
        semantic="alpha",
    )
    edited_u8 = edited_mask_from_array(u8_mask).with_edit(flip_edit(horizontal=True))
    expected_u8 = np.flip(1.0 - np.asarray(u8_mask, dtype=np.float32) / 255.0, axis=2)
    np.testing.assert_allclose(materialize_media(edited_u8), expected_u8, atol=1e-6)
    # Compact storage preserves uint8 for lossless edits.
    compact = image_storage_input(edited_u8)
    assert isinstance(compact, np.ndarray)
    assert compact.dtype == np.uint8


# ---------------------------------------------------------------------------
# 3. Metadata without materialization and single-frame PNG rendition
# ---------------------------------------------------------------------------


def test_metadata_never_opens_asset_and_png_reads_only_requested_frame(tmp_path: Path) -> None:
    vault = AssetVault(tmp_path / "vault")
    pixels = _asymmetric_uint8_image(batch=8, height=16, width=20, channels=3)
    raw_source = ArrayPixelSource.from_array(pixels, is_mask=False, own=True)
    published = publish_array_source(raw_source, resolver=vault, vault=vault)
    asset_ref = cast(AssetRef, published.asset)

    class PoisonAsset:
        """Fails immediately if open() is ever called."""

        def __init__(self, ref: AssetRef) -> None:
            self._ref = ref

        def to_wire(self) -> dict[str, object]:
            return self._ref.to_wire()

        def open(self) -> Any:
            raise AssertionError("metadata must not open or decode the source asset")

    poison_source = ArrayPixelSource(
        shape=published.shape,
        storage_dtype=published.storage_dtype,
        dtype=published.dtype,
        asset=PoisonAsset(asset_ref),
        data_offset=published.data_offset,
        fortran_order=published.fortran_order,
    )
    edited = EditedImage(
        source=poison_source,
        edits=(
            crop_edit(2, 2, 16, 12),
            rotate_90_edit(1),
            select_range_edit(1, 8, 2),
        ),
        semantics={"color": {"primaries": 1, "transfer": 13, "range": 2}},
    )
    meta = image_array_meta(edited)
    assert meta["shape"] == (4, 16, 12, 3)
    assert meta["dtype"] == "float32"
    assert meta["storage_dtype"] == "uint8"
    assert meta["codec_version"] == 2
    assert meta["source_kind"] == "array"
    assert meta["edit_count"] == 3
    assert meta["asset_refs"] == [asset_ref.to_wire()]

    # Wrap with a counting reader to verify PNG rendition and window reads touch only needed bytes.
    bytes_read = 0

    class CountingHandle:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._inner.seek(offset, whence)

        def tell(self) -> int:
            return self._inner.tell()

        def read(self, size: int = -1) -> bytes:
            nonlocal bytes_read
            data = self._inner.read(size)
            bytes_read += len(data)
            return data

        def readline(self, size: int = -1) -> bytes:
            nonlocal bytes_read
            data = self._inner.readline(size)
            bytes_read += len(data)
            return data

    class CountingAsset:
        def __init__(self, ref: AssetRef) -> None:
            self._ref = ref

        def to_wire(self) -> dict[str, object]:
            return self._ref.to_wire()

        @contextmanager
        def open(self) -> Any:
            with self._ref.open() as fh:
                yield CountingHandle(fh)

    counted_source = ArrayPixelSource(
        shape=published.shape,
        storage_dtype=published.storage_dtype,
        dtype=published.dtype,
        asset=CountingAsset(asset_ref),
        data_offset=published.data_offset,
        fortran_order=published.fortran_order,
    )
    counted_edited = EditedImage(
        source=counted_source,
        edits=(
            crop_edit(2, 2, 16, 12),
            rotate_90_edit(1),
            select_range_edit(1, 8, 2),
        ),
    )
    png_bytes = render_image_png(counted_edited, {"batch": "2"})
    eager_all = apply_media_edits_eager(pixels, counted_edited.plain_edits())
    expected_png = render_image_png(eager_all, {"batch": "2"})
    assert png_bytes == expected_png

    # Only the .npy header + 1 frame (16*20*3 = 960 bytes) should be read, not all 8 frames.
    frame_bytes = 16 * 20 * 3
    assert bytes_read < 3 * frame_bytes, f"expected ~1 frame read, got {bytes_read} bytes"

    # Even the source frame exceeds this window. Read partial lines and preserve
    # filter coordinates across tile boundaries, including the last narrow tile.
    scaled = counted_edited.with_edit(resize_edit(9, 7, method="bicubic", antialias=True))
    expected = F.interpolate(
        torch.from_numpy(eager_all.copy()).movedim(-1, 1),
        size=(7, 9),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    )
    with open_media_window(scaled, max_window_bytes=3072) as reader:
        chunks = list(reader.iter_pixel_chunks())
    assert sum(tile.size for tile in chunks) == expected.numel()
    assert sum(tile.sum(dtype=np.float64) for tile in chunks) == pytest.approx(
        expected.double().sum().item(), abs=1e-5
    )

    # Also verify render_mask_png works on EditedMask.
    mask = edited_mask_from_array(_asymmetric_soft_mask(batch=4, height=12, width=16)).with_edit(
        flip_edit(vertical=True)
    )
    assert render_mask_png(mask) == render_mask_png(materialize_media(mask))


# ---------------------------------------------------------------------------
# 4. Video-backed EditedImage + VIDEO v2 & timeline v3 common interpreter
# ---------------------------------------------------------------------------


def _make_lossless_video_bytes(frames: np.ndarray, fps: float = 24.0) -> bytes:
    """Encode an exact lossless FFV1 MKV video so pixel parity can be checked bit-for-bit."""
    video_comp = assemble_video(frames, fps=fps)
    out = io.BytesIO()
    save_video_stream(video_comp, out, container="mkv", codec="ffv1")
    return out.getvalue()


def test_video_file_source_and_video_v2_v3_share_common_interpreter(tmp_path: Path) -> None:
    frames = _asymmetric_uint8_image(batch=9, height=16, width=24, channels=3)
    mkv_bytes = _make_lossless_video_bytes(frames, fps=24.0)
    vault = AssetVault(tmp_path / "video-vault")
    digest = digest_bytes(mkv_bytes)
    with vault.writer(digest) as writer:
        writer.write(mkv_bytes)
        writer.commit()
    ref = AssetRef(digest, "clip.mkv", len(mkv_bytes), resolver=vault)
    video = video_from_source(ref)

    # 4a. VIDEO v2 flip + rotate_90 fold dimensions without changing duration/fps/frame_count.
    v_flipped = edit_video(video, {"flip": {"horizontal": True, "vertical": False}})
    v_rot = edit_video(v_flipped, {"rotate_90": {"clockwise": 1}})
    orig_facts = effective_video_facts(video)
    rot_facts = effective_video_facts(v_rot)
    assert (rot_facts["width"], rot_facts["height"]) == (orig_facts["height"], orig_facts["width"])
    assert rot_facts["duration"] == orig_facts["duration"]
    assert rot_facts["fps"] == orig_facts["fps"]
    assert rot_facts["frame_count"] == orig_facts["frame_count"]

    v_dis = disassemble_video(v_rot)
    v_pixels = cast(np.ndarray, image_input(v_dis["images"]))
    expected_v = apply_media_edits_eager(frames, [flip_edit(horizontal=True), rotate_90_edit(1)])
    np.testing.assert_allclose(v_pixels, expected_v, atol=1e-6)

    # 4b. VIDEO v3 (TimelineVideo) uses the exact same flip + rotate_90 presentation edits.
    tl_doc = make(width=24, height=16, rate=24, clips=[clip("video", duration=9 / 24)])
    tl_doc = mutate(tl_doc, "bind_source", {"source": "video", "reference": video_reference(video)})
    tl_value = TimelineVideo(tl_doc, lambda wire: AssetRef.from_wire(wire, vault))
    tl_edited = edit_video(
        edit_video(tl_value, {"flip": {"horizontal": True, "vertical": False}}),
        {"rotate_90": {"clockwise": 1}},
    )
    tl_facts = effective_video_facts(tl_edited)
    assert (tl_facts["width"], tl_facts["height"]) == (16, 24)
    assert tl_facts["duration"] == Fraction(9, 24)
    tl_pixels = cast(np.ndarray, image_input(disassemble_video(tl_edited)["images"]))
    np.testing.assert_allclose(tl_pixels, expected_v, atol=1e-6)

    # 4c. Bridging file-backed VIDEO v2 -> EditedImage + chaining torch resize + reverse + stride.
    bridged = edited_image_from_video(v_rot)
    assert isinstance(bridged.source, VideoFileSource)
    assert bridged.shape == (9, 24, 16, 3)

    chained = bridged.with_edits(
        [
            crop_edit(2, 4, 12, 16),
            resize_edit(10, 12, method="bilinear", kernel="torch", antialias=False),
            select_range_edit(0, None, 2),  # 5 frames: [0, 2, 4, 6, 8]
            reverse_edit(),  # [8, 6, 4, 2, 0]
        ]
    )
    assert chained.shape == (5, 12, 10, 3)
    expected_chain = apply_media_edits_eager(
        frames,
        [
            flip_edit(horizontal=True),
            rotate_90_edit(1),
            crop_edit(2, 4, 12, 16),
            resize_edit(10, 12, method="bilinear", kernel="torch", antialias=False),
            select_range_edit(0, None, 2),
            reverse_edit(),
        ],
    )
    with open_media_window(chained) as reader:
        out = np.concatenate(list(reader.iter_chunks(chunk_frames=2)), axis=0)
    np.testing.assert_allclose(out, expected_chain, atol=1e-6)

    # 4d. Real FFV1/BGRA video with alpha preserves 4 channels and exact pixels across bridge.
    rgba_frames = _asymmetric_uint8_image(batch=3, height=8, width=12, channels=4)
    alpha_mkv = _make_lossless_video_bytes(rgba_frames, fps=24.0)
    alpha_digest = digest_bytes(alpha_mkv)
    with vault.writer(alpha_digest) as writer:
        writer.write(alpha_mkv)
        writer.commit()
    alpha_ref = AssetRef(alpha_digest, "alpha.mkv", len(alpha_mkv), resolver=vault)
    alpha_video = video_from_source(alpha_ref)
    assert cast(dict[str, object], alpha_video["probe"])["alpha"] is True
    bridged_alpha = edited_image_from_video(alpha_video)
    assert bridged_alpha.shape == (3, 8, 12, 4)
    assert image_array_meta(bridged_alpha)["shape"] == (3, 8, 12, 4)
    dis_alpha = cast(np.ndarray, disassemble_video(alpha_video)["images"])
    np.testing.assert_array_equal(materialize_media(bridged_alpha, normalize=False), dis_alpha)
    np.testing.assert_array_equal(
        materialize_media(bridged_alpha, normalize=True),
        cast(np.ndarray, image_input(dis_alpha)),
    )

    # 4e. Impossible source_indices or clip extents against known frame_count fail before decode.
    alpha_probe = cast(dict[str, object], alpha_video["probe"])
    with pytest.raises(ValueError, match="out of bounds for frame_count"):
        VideoFileSource(source=alpha_ref, probe=alpha_probe, source_indices=(1_000_000,))
    with pytest.raises(ValueError, match="exceeds frame_count"):
        VideoFileSource(
            source=alpha_ref, probe=alpha_probe, clip_start_frame=1_000_000, clip_frame_count=2
        )
    # Tampered v2 wire descriptor with out-of-bounds video extents also fails validate/decode.
    import json
    import struct

    from dinkster_api.v1 import (
        IMAGE_EDIT_MAGIC,
        decode_image_array,
        encode_image_array,
        validate_image_encoded,
    )

    valid_wire = encode_image_array(bridged_alpha)
    hdr_start = len(IMAGE_EDIT_MAGIC) + 4
    hdr_len = struct.unpack("<I", valid_wire[len(IMAGE_EDIT_MAGIC) : hdr_start])[0]
    wire_hdr = json.loads(valid_wire[hdr_start : hdr_start + hdr_len])
    for bad_fields in (
        {"source_indices": [1_000_000]},
        {"clip_start_frame": 1_000_000, "clip_frame_count": 2},
    ):
        tampered = {**wire_hdr, "source": {**wire_hdr["source"], **bad_fields}}
        raw_h = json.dumps(tampered, separators=(",", ":")).encode()
        bad_wire = IMAGE_EDIT_MAGIC + struct.pack("<I", len(raw_h)) + raw_h
        with pytest.raises(ValueError, match="frame_count"):
            validate_image_encoded(bad_wire, {})
        with pytest.raises(ValueError, match="frame_count"):
            decode_image_array(bad_wire)

    # 4f. Audio-bearing video clip round-trips through encode/validate/decode/fingerprint/registry
    # and deeply freezes nested probe['audio'] containers against mutation.
    from dinkster_api.v1 import IMAGE_TYPE, bind_image_value, image_array_fingerprint
    from dinkster_inference_wire.media_wire import register_media_types
    from dinkster_values import TypeRegistry

    audio_frames = _asymmetric_uint8_image(batch=3, height=8, width=12, channels=3)
    waveform = np.zeros((1, 1, 6000), dtype=np.float32)  # 0.125s mono at 48 kHz
    av_comp = assemble_video(
        audio_frames,
        fps=24.0,
        audio={"waveform": waveform, "sample_rate": 48000},
    )
    av_buf = io.BytesIO()
    save_video_stream(av_comp, av_buf, container="mkv", codec="ffv1")
    av_bytes = av_buf.getvalue()
    av_digest = digest_bytes(av_bytes)
    with vault.writer(av_digest) as writer:
        writer.write(av_bytes)
        writer.commit()
    av_ref = AssetRef(av_digest, "clip-audio.mkv", len(av_bytes), resolver=vault)
    av_video = video_from_source(av_ref)
    assert len(cast("list[object]", cast("dict[str, object]", av_video["probe"])["audio"])) == 1

    av_edited = edited_image_from_video(av_video)
    av_sibling = av_edited.with_edit(flip_edit(horizontal=True))
    fp_fn = image_array_fingerprint(IMAGE_TYPE)
    fp_before = fp_fn(av_edited)
    sib_fp_before = fp_fn(av_sibling)

    # Nested audio list and stream mapping are deeply frozen.
    audio_streams = cast(VideoFileSource, av_edited.source).probe["audio"]
    assert isinstance(audio_streams, tuple)
    with pytest.raises(AttributeError):
        cast(Any, audio_streams).append({})
    with pytest.raises(TypeError):
        cast(Any, audio_streams[0])["channels"] = 99
    assert fp_fn(av_sibling) == sib_fp_before

    # Full wire round-trip and production registry wrap preserve identity and pixels.
    av_wire = encode_image_array(av_edited)
    validate_image_encoded(av_wire, image_array_meta(av_edited), expected_kind="image")
    av_decoded = cast(EditedImage, bind_image_value(decode_image_array(av_wire), vault))
    assert fp_fn(av_decoded) == fp_before
    np.testing.assert_array_equal(
        materialize_media(av_decoded, normalize=False),
        materialize_media(av_edited, normalize=False),
    )

    prod_reg = TypeRegistry()
    register_media_types(prod_reg, resolver=vault)
    wrapped_val = prod_reg.wrap(IMAGE_TYPE, av_sibling)
    assert wrapped_val.fingerprint == sib_fp_before
    np.testing.assert_array_equal(
        materialize_media(cast(EditedImage, wrapped_val.resolve())),
        materialize_media(av_sibling),
    )


# ---------------------------------------------------------------------------
# 5. Published limits and pre-allocation rejection
# ---------------------------------------------------------------------------


def test_limits_and_bounds_reject_invalid_descriptions_before_allocation() -> None:
    pixels = _asymmetric_image(batch=5, height=12, width=16, channels=3)
    base = edited_image_from_array(pixels)

    # Exceeding edit limit (256).
    with pytest.raises(ValueError, match=str(MEDIA_EDIT_LIMIT)):
        base.with_edits([flip_edit(horizontal=True)] * (MEDIA_EDIT_LIMIT + 1))

    # Out-of-bounds crop (no silent clamping).
    with pytest.raises(ValueError, match="exceeds current frame dimensions"):
        base.with_edit(crop_edit(10, 0, 7, 12))
    with pytest.raises(ValueError, match="at least 0"):
        base.with_edit(crop_edit(-1, 0, 4, 4))

    # Out-of-bounds select_range (no silent clamping).
    with pytest.raises(ValueError, match="exceeds batch length"):
        base.with_edit(select_range_edit(6, None, 1))
    with pytest.raises(ValueError, match="exceeds batch length"):
        base.with_edit(select_range_edit(0, 6, 1))
    with pytest.raises(ValueError, match="at least 1"):
        base.with_edit(select_range_edit(0, 5, 0))

    # Overflowing repeat count rejected before allocation.
    with pytest.raises(ValueError, match=str(MEDIA_MAX_BATCH)):
        base.with_edit(repeat_edit(MEDIA_MAX_BATCH))

    # Dimension limit rejected before allocation.
    with pytest.raises(ValueError, match=str(MEDIA_MAX_DIMENSION)):
        base.with_edit(resize_edit(MEDIA_MAX_DIMENSION + 1, 8, method="bilinear"))

    # Window reader bounds rejected before allocation.
    with pytest.raises(ValueError, match=str(MEDIA_MAX_WINDOW_BYTES)):
        MediaWindowReader(base, max_window_bytes=MEDIA_MAX_WINDOW_BYTES + 1)

    with open_media_window(base, max_window_bytes=512) as tiny_reader:
        with pytest.raises(ValueError, match="exceeds max_window_bytes"):
            tiny_reader.read(0, 5)

    # Deliberate whole-batch materialization cap rejects oversized request before allocating.
    with pytest.raises(ValueError, match="exceeds limit"):
        materialize_media(base, max_bytes=100)


def test_pyav_vs_torch_resize_kernels_stay_distinct() -> None:
    import av

    pixels = _asymmetric_uint8_image(batch=3, height=16, width=24, channels=3)
    torch_op = resize_edit(12, 8, method="bilinear", kernel="torch", antialias=False)
    pyav_op = resize_edit(12, 8, method="bilinear", kernel="pyav", antialias=False)
    t_out = materialize_media(edited_image_from_array(pixels, edits=[torch_op]))
    p_out = materialize_media(edited_image_from_array(pixels, edits=[pyav_op]))
    assert t_out.shape == p_out.shape == (3, 8, 12, 3)
    # PyAV byte swscale and Torch float32 bilinear are distinct kernels.
    assert not np.array_equal(t_out, p_out)

    # uint16 source with PyAV resize retains 16-bit precision for both compact and normalized reads.
    rng = np.random.default_rng(20261205)
    u16 = rng.integers(0, 65536, size=(2, 8, 12, 3), dtype=np.uint16)
    pyav_small = resize_edit(6, 4, method="bilinear", kernel="pyav", antialias=False)
    edited_u16 = edited_image_from_array(u16, edits=[pyav_small])
    expected_u16 = np.stack(
        [
            av.VideoFrame.from_ndarray(frame, format="rgb48le")
            .reformat(width=6, height=4, interpolation="BILINEAR")
            .to_ndarray(format="rgb48le")
            for frame in u16
        ],
        axis=0,
    )
    np.testing.assert_array_equal(materialize_media(edited_u16, normalize=False), expected_u16)
    np.testing.assert_array_equal(
        materialize_media(edited_u16, normalize=True),
        expected_u16.astype(np.float32) / 65535.0,
    )

    # 2-channel gray-alpha IMAGE works with PyAV resize for both uint8 and uint16.
    for arr_ga, fmt_ga in (
        (rng.integers(0, 256, size=(1, 8, 12, 2), dtype=np.uint8), "rgba"),
        (rng.integers(0, 65536, size=(1, 8, 12, 2), dtype=np.uint16), "rgba64le"),
    ):
        edited_ga = edited_image_from_array(arr_ga, edits=[pyav_small])
        rgba_in = np.concatenate(
            (np.repeat(arr_ga[..., :1], 3, axis=-1), arr_ga[..., 1:2]), axis=-1
        )
        rgba_out = (
            av.VideoFrame.from_ndarray(np.ascontiguousarray(rgba_in[0]), format=fmt_ga)
            .reformat(width=6, height=4, interpolation="BILINEAR")
            .to_ndarray(format=fmt_ga)
        )
        expected_ga = np.concatenate((rgba_out[..., :1], rgba_out[..., 3:4]), axis=-1)[None, ...]
        np.testing.assert_array_equal(materialize_media(edited_ga, normalize=False), expected_ga)

    # Gray-alpha pad uses [gray, alpha] (not green as alpha) for both Torch and PyAV,
    # including premultiplied alpha.
    ga_src = np.full((1, 4, 8, 2), 0.5, dtype=np.float32)
    pad_op_torch = resize_edit(
        8,
        8,
        method="nearest",
        kernel="torch",
        antialias=False,
        fit="pad",
        pad_color=[0.2, 0.4, 0.6, 1.0],
    )
    pad_torch = materialize_media(edited_image_from_array(ga_src, edits=[pad_op_torch]))
    np.testing.assert_allclose(pad_torch[0, 0, 0], [0.2, 1.0], atol=1e-6)
    pad_op_premul = resize_edit(
        8,
        8,
        method="nearest",
        kernel="torch",
        antialias=False,
        fit="pad",
        pad_color=[0.2, 0.4, 0.6, 0.5],
    )
    ga_premul = annotate_image(ga_src, alpha="premultiplied")
    pad_premul = materialize_media(edited_image_from_array(ga_premul, edits=[pad_op_premul]))
    np.testing.assert_allclose(pad_premul[0, 0, 0], [0.1, 0.5], atol=1e-6)

    # Explicit image alpha semantics survive edited wrap and materialization.
    rgba = annotate_image(
        _asymmetric_image(batch=2, height=10, width=14, channels=4), alpha="premultiplied"
    )
    edited_rgba = append_media_edit(rgba, flip_edit(horizontal=True))
    assert image_array_meta(edited_rgba)["channels"] == {
        "layout": "rgba",
        "alpha": "premultiplied",
    }
    mat_rgba = materialize_media(edited_rgba)
    assert image_array_meta(mat_rgba)["channels"] == {
        "layout": "rgba",
        "alpha": "premultiplied",
    }
