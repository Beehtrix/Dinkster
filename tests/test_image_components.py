from __future__ import annotations

import io
import struct
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import av
import cv2
import numpy as np
import pytest
from dinkster_api.v1 import ImageComponents, decode_image_components, open_image_components
from dinkster_assets import AssetRef, digest_file
from PIL import Image
from PIL.PngImagePlugin import PngInfo


class _Resolver:
    def __init__(self, path: Path) -> None:
        self.path = path

    def resolve(self, digest: str) -> Path | None:
        return self.path if digest == digest_file(self.path) else None


def _asset(path: Path) -> AssetRef:
    return AssetRef(
        digest=digest_file(path),
        name=path.name,
        size=path.stat().st_size,
        resolver=_Resolver(path),
    )


def _first_frame(path: Path) -> Any:
    with av.open(path) as container:
        return next(container.decode(video=0))


def _reference_nonbyte_pixels(path: Path) -> np.ndarray:
    with av.open(path) as container:
        stream = container.streams.video[0]
        frame = next(container.decode(stream))
        if frame.width % 32 == 0:
            return frame.to_ndarray(format="gbrpf32le")
        width = ((frame.width + 31) // 32) * 32
        height = ((frame.height + 31) // 32) * 32
        graph = cast(Any, av).filter.Graph()
        source = graph.add_buffer(
            width=frame.width,
            height=frame.height,
            format=frame.format.name,
            time_base=stream.time_base,
        )
        pad = graph.add("pad", f"{width}:{height}:0:0")
        fill = graph.add(
            "fillborders",
            f"left=0:right={width - frame.width}:top=0:bottom={height - frame.height}:mode=smear",
        )
        sink = graph.add("buffersink")
        source.link_to(pad)
        pad.link_to(fill)
        fill.link_to(sink)
        graph.configure()
        source.push(frame)
        return sink.pull().to_ndarray(format="gbrpf32le")[: frame.height, : frame.width]


@pytest.mark.parametrize(
    ("primaries", "transfer", "protected"),
    ((1, 13, False), (2, 2, True), (9, 13, True), (9, 14, True), (9, 16, True), (9, 18, True)),
)
def test_decode_image_components_preserves_rgb_rgba_and_odd_width(
    tmp_path: Path, primaries: int, transfer: int, protected: bool
) -> None:
    rgb = np.array(
        [[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[10, 11, 12], [13, 14, 15], [16, 17, 18]]],
        dtype=np.uint8,
    )
    rgba = np.concatenate(
        (rgb, np.array([[[0], [128], [255]], [[17], [34], [51]]], dtype=np.uint8)), axis=-1
    )
    for name, pixels, expected_alpha in (
        ("rgb.png", rgb, None),
        ("rgba.png", rgba, rgba[..., 3:] / 255),
    ):
        path = tmp_path / name
        metadata = PngInfo()
        metadata.add(b"cICP", bytes([primaries, transfer, 0, 1]))
        Image.fromarray(pixels).save(path, pnginfo=metadata)

        decoded = decode_image_components(_asset(path))

        assert isinstance(decoded, ImageComponents)
        assert decoded.preserve_precision is protected
        assert decoded.pixels.dtype == np.float32
        np.testing.assert_array_equal(decoded.pixels, pixels[..., :3].astype(np.float32) / 255)
        if expected_alpha is None:
            assert decoded.alpha is None
        else:
            assert decoded.alpha is not None
            np.testing.assert_array_equal(decoded.alpha, expected_alpha.astype(np.float32))


def test_packed_png_fits_frame_budget_but_still_checks_expansion(tmp_path: Path) -> None:
    path = tmp_path / "packed.png"
    Image.new("RGBA", (384, 216), (11, 97, 254, 63)).save(path)
    decoded = decode_image_components(_asset(path), max_working_set_bytes=3 * 1024**2)
    assert decoded.alpha is not None
    np.testing.assert_array_equal(decoded.pixels[-1, -1], np.array([11, 97, 254], np.float32) / 255)
    assert decoded.alpha[0, 0, 0] == np.float32(63 / 255)
    with pytest.raises(ValueError, match="working-set"):
        decode_image_components(_asset(path), max_working_set_bytes=1024**2)


@pytest.mark.parametrize(
    "consumer", ["image", "components", "facts", "video", "thumbnail", "timeline"]
)
def test_oversized_gif_canvas_is_refused_before_codec_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer: str
) -> None:
    from dinkster_library.previews import ThumbnailUnavailable, file_thumbnail
    from dinkster_values import IMAGE_TYPE, decode_image_file
    from dinkster_values.file_facts import decoded_file_facts
    from dinkster_values.video_document import TimelineError
    from dinkster_values.video_probe import probe_video
    from dinkster_video_runtime.timeline_runtime import SourceMedia

    encoded = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(encoded, format="GIF")
    data = bytearray(encoded.getvalue())
    # A tiny encoded rectangle can request a canvas much larger than the decode budget.
    struct.pack_into("<HH", data, 6, 8192, 8192)
    path = tmp_path / "large-canvas.gif"
    path.write_bytes(data)
    asset = _asset(path)

    def refuse_codec(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("over-budget canvas reached a decoder")

    monkeypatch.setattr(Image, "open", refuse_codec)
    monkeypatch.setattr(av, "open", refuse_codec)
    with pytest.raises((ValueError, ThumbnailUnavailable, TimelineError), match="working-set"):
        if consumer == "image":
            decode_image_file(asset)
        elif consumer == "components":
            decode_image_components(asset)
        elif consumer == "facts":
            decoded_file_facts(io.BytesIO(data), "image/gif")
        elif consumer == "video":
            probe_video(bytes(data))
        elif consumer == "thumbnail":
            file_thumbnail(path, asset.digest)
        else:
            next(
                SourceMedia(lambda _: asset).frames(
                    {"type": IMAGE_TYPE, "asset": asset.to_wire()}, Fraction(0), Fraction(1)
                )
            )


def test_decode_image_components_preserves_sixteen_bit_grayscale(tmp_path: Path) -> None:
    grayscale = np.linspace(0, 65535, 64, dtype=np.uint16)[None]
    path = tmp_path / "sixteen-bit.png"
    Image.fromarray(grayscale).save(path)

    decoded = decode_image_components(_asset(path))

    assert decoded.preserve_precision is True
    assert decoded.pixels.dtype == np.float32
    np.testing.assert_allclose(
        decoded.pixels,
        np.repeat(grayscale[..., None], 3, axis=-1).astype(np.float32) / 65535,
    )
    assert decoded.alpha is None


def test_decode_image_components_matches_reference_nonbyte_odd_width(tmp_path: Path) -> None:
    grayscale = np.linspace(0, 65535, 17 * 17, dtype=np.uint16).reshape(17, 17)
    path = tmp_path / "sixteen-bit-17x17.png"
    Image.fromarray(grayscale).save(path)

    expected = _reference_nonbyte_pixels(path)
    decoded = decode_image_components(_asset(path))

    np.testing.assert_array_equal(decoded.pixels, expected[..., :3])
    assert decoded.alpha is None


@pytest.mark.parametrize(
    ("width", "height"), ((1, 1), (2, 2), (15, 17), (17, 15), (16, 16), (33, 1), (32, 8))
)
def test_open_image_components_preserves_narrow_rgb16_pixels(
    tmp_path: Path, width: int, height: int
) -> None:
    y, x = np.indices((height, width), dtype=np.uint32)
    pixels = np.stack(
        (
            (x * 1733 + y * 619 + 3280) % 65536,
            (x * 3571 + y * 977 + 20348) % 65536,
            (x * 6211 + y * 293 + 60006) % 65536,
        ),
        axis=-1,
    ).astype(np.uint16)
    path = tmp_path / "narrow-rgb16.png"
    assert cv2.imwrite(str(path), pixels[..., ::-1])
    # A known RGB array at an aligned size needs no pad/fill filter graph.
    # Use FFmpeg's direct conversion as the oracle for its float color math.
    aligned = np.pad(pixels, ((0, (-height) % 32), (0, (-width) % 32), (0, 0)), mode="edge")
    expected = av.VideoFrame.from_ndarray(aligned, format="rgb48le").to_ndarray(format="gbrpf32le")[
        :height, :width
    ]

    with open_image_components(_asset(path)) as frames:
        decoded = next(frames)
        np.testing.assert_array_equal(decoded.pixels, expected)
        assert decoded.preserve_precision is True
        assert decoded.alpha is None
        with pytest.raises(StopIteration):
            next(frames)
    budget_pixels = width * height if width % 32 == 0 else aligned.shape[0] * aligned.shape[1]
    with pytest.raises(ValueError, match="image working-set limit"):
        with open_image_components(
            _asset(path), max_working_set_bytes=budget_pixels * 96 + 32767
        ) as frames:
            next(frames)


@pytest.mark.parametrize(
    ("orientation", "quadrant"),
    ((1, 0), (2, 2), (3, 2), (4, 0), (5, 3), (6, 3), (7, 1), (8, 1)),
)
def test_decode_image_components_matches_reference_exif_rotation(
    tmp_path: Path, orientation: int, quadrant: int
) -> None:
    pixels = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 0]],
            [[0, 255, 255], [255, 0, 255]],
        ],
        dtype=np.uint8,
    )
    image = Image.fromarray(pixels)
    exif = image.getexif()
    exif[274] = orientation
    path = tmp_path / f"orientation-{orientation}.jpg"
    image.save(path, quality=100, subsampling=0, exif=exif)

    frame = _first_frame(path)
    expected = np.rot90(frame.to_ndarray(format="rgb24").astype(np.float32) / 255, k=quadrant)
    decoded = decode_image_components(_asset(path))

    assert int(round(frame.rotation // 90)) % 4 == quadrant
    np.testing.assert_array_equal(decoded.pixels, expected)


@pytest.mark.parametrize("suffix", ("gif", "png"))
def test_open_image_components_preserves_animation_order_and_alpha(
    tmp_path: Path, suffix: str
) -> None:
    colors = ((19, 73, 211), (241, 5, 91), (37, 183, 13))
    arrays = [
        np.full(
            (2, 3, 4),
            (*color, 255 if suffix == "gif" else 71 + i * 61),
            np.uint8,
        )
        for i, color in enumerate(colors)
    ]
    path = tmp_path / f"animation.{suffix}"
    images = [Image.fromarray(array) for array in arrays]
    images[0].save(path, save_all=True, append_images=images[1:], duration=80, loop=0)
    expected_frames = [array.astype(np.float32) / 255 for array in arrays]

    with open_image_components(_asset(path)) as frames:
        decoded = list(frames)

    assert len(decoded) == 3
    for result, expected in zip(decoded, expected_frames, strict=True):
        assert result.pixels.dtype == np.float32
        np.testing.assert_array_equal(result.pixels, expected[..., :3])
        assert result.alpha is not None
        np.testing.assert_array_equal(result.alpha, expected[..., 3:])
    first = decode_image_components(_asset(path))
    np.testing.assert_array_equal(first.pixels, decoded[0].pixels)
    np.testing.assert_array_equal(first.alpha, decoded[0].alpha)


@pytest.mark.parametrize("finish", ("exhaust", "stop", "error"))
def test_open_image_components_closes_source_and_iterator_on_exit(
    tmp_path: Path, finish: str
) -> None:
    path = tmp_path / "animation.png"
    Image.new("RGB", (3, 2), (17, 92, 211)).save(
        path, save_all=True, append_images=[Image.new("RGB", (3, 2), (201, 3, 47))], duration=80
    )

    class Source:
        handle: Any = None

        def open(self):
            assert self.handle is None
            self.handle = path.open("rb")
            return self.handle

    source = Source()
    frames = None
    first = None
    try:
        with open_image_components(source) as frames:
            first = next(frames)
            assert not source.handle.closed
            if finish == "exhaust":
                assert len(list(frames)) == 1
            elif finish == "error":
                raise RuntimeError("consumer failed")
    except RuntimeError as error:
        assert finish == "error" and str(error) == "consumer failed"
    assert source.handle.closed
    assert frames is not None and first is not None
    with pytest.raises(StopIteration):
        next(frames)
    np.testing.assert_array_equal(first.pixels[0, 0], np.array([17, 92, 211], np.float32) / 255)
