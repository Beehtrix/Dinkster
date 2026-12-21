"""Decode bound image frames into RGB and straight-alpha components."""

from __future__ import annotations

from collections.abc import Generator, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol, cast

from .image_codec import canonical_media_semantics
from .limits import IMAGE_WORKING_SET_LIMIT_BYTES

if TYPE_CHECKING:
    import numpy as np


class ReadableImageSource(Protocol):
    def open(self) -> BinaryIO: ...


@dataclass(frozen=True)
class ImageComponents:
    pixels: np.ndarray
    alpha: np.ndarray | None
    preserve_precision: bool = True
    color: Mapping[str, object] | None = None


def _rotation_quadrant(frame: Any) -> int:
    return int(round(frame.rotation // 90)) % 4 if frame.rotation else 0


def _float_pixels(frame: Any) -> np.ndarray:
    import numpy as np

    byte_order = ">" if frame.format.is_big_endian else "<"
    dtype = np.dtype(f"{byte_order}f{frame.format.components[0].bits // 8}")
    planes: list[Any] = []
    for component in frame.format.components:
        plane = frame.planes[component.plane]
        planes.append(
            np.ndarray(
                (frame.height, frame.width),
                dtype=dtype,
                buffer=plane,
                strides=(plane.line_size, dtype.itemsize),
            )
        )
    return np.stack(planes * 3 if len(planes) == 1 else planes, axis=-1, dtype=np.float32)


def _convert(frame: Any, image_format: str, time_base: object) -> np.ndarray:
    import av
    import numpy as np

    if frame.format.name in {
        "gbrpf16le",
        "gbrpf16be",
        "gbrapf16le",
        "gbrapf16be",
        "grayf16le",
        "grayf16be",
        "gbrpf32le",
        "gbrpf32be",
        "gbrapf32le",
        "gbrapf32be",
        "grayf32le",
        "grayf32be",
    }:
        return _float_pixels(frame)
    if image_format not in {"gbrpf32le", "gbrapf32le"} or frame.width % 32 == 0:
        return cast(np.ndarray, frame.to_ndarray(format=image_format))
    width = ((frame.width + 31) // 32) * 32
    height = ((frame.height + 31) // 32) * 32
    graph = cast(Any, av).filter.Graph()
    source = graph.add_buffer(
        width=frame.width,
        height=frame.height,
        format=frame.format.name,
        time_base=time_base,
    )
    previous = source
    current_width, current_height = frame.width, frame.height
    # fillborders rejects borders larger than half the padded frame, even in
    # smear mode. Grow in steps so tiny sources can reach the aligned size.
    while current_width < width or current_height < height:
        next_width = min(width, current_width * 2)
        next_height = min(height, current_height * 2)
        pad = graph.add("pad", f"{next_width}:{next_height}:0:0")
        fill = graph.add(
            "fillborders",
            f"left=0:right={next_width - current_width}:top=0:"
            f"bottom={next_height - current_height}:mode=smear",
        )
        previous.link_to(pad)
        pad.link_to(fill)
        previous = fill
        current_width, current_height = next_width, next_height
    sink = graph.add("buffersink")
    previous.link_to(sink)
    graph.configure()
    source.push(frame)
    return np.ascontiguousarray(
        sink.pull().to_ndarray(format=image_format)[: frame.height, : frame.width]
    )


def _check_dimensions(
    width: int, height: int, max_dimension: int, max_working_set_bytes: int, pixel_format: str
) -> None:
    if min(width, height) < 1 or max(width, height) > max_dimension:
        raise ValueError(f"image dimensions must be between 1 and {max_dimension}")
    # Packed bytes need one float output (16 bytes/pixel) plus the decoded
    # plane, byte array and decoder scratch. Other formats may need padded planes.
    bytes_per_pixel = 32 if pixel_format in {"rgb24", "rgba"} else 96
    if width * height * bytes_per_pixel + 32_768 > max_working_set_bytes:
        raise ValueError("decoded image exceeds the image working-set limit")


def _png_color(handle: BinaryIO, source_size: int) -> Mapping[str, object] | None:
    # FFmpeg reports identical unspecified enums for absent and explicit unknown
    # PNG tags. Inspect cICP before decoding so explicit unknowns stay protected.
    position = handle.tell()
    try:
        if handle.read(8) != b"\x89PNG\r\n\x1a\n":
            return None
        while handle.tell() + 12 <= source_size:
            header = handle.read(8)
            length = int.from_bytes(header[:4], "big")
            kind = header[4:]
            if handle.tell() + length + 4 > source_size:
                raise ValueError("PNG chunk exceeds the input byte limit")
            if kind == b"cICP":
                if length != 4:
                    raise ValueError("invalid PNG cICP chunk")
                primaries, transfer, matrix, full_range = handle.read(4)
                return {
                    "primaries": primaries,
                    "transfer": transfer,
                    "matrix": matrix,
                    "range": full_range + 1 if full_range in (0, 1) else 0,
                }
            if kind in (b"IDAT", b"IEND"):
                return None
            handle.seek(length + 4, 1)
        return None
    finally:
        handle.seek(position)


def decode_image_components(
    source: ReadableImageSource,
    *,
    max_dimension: int = 16_384,
    max_working_set_bytes: int = IMAGE_WORKING_SET_LIMIT_BYTES,
    max_source_bytes: int = IMAGE_WORKING_SET_LIMIT_BYTES,
) -> ImageComponents:
    """Decode only the first frame, closing the source before returning."""
    with open_image_components(
        source,
        max_dimension=max_dimension,
        max_working_set_bytes=max_working_set_bytes,
        max_source_bytes=max_source_bytes,
    ) as frames:
        return next(frames)


@contextmanager
def open_image_components(
    source: ReadableImageSource,
    *,
    max_dimension: int = 16_384,
    max_working_set_bytes: int = IMAGE_WORKING_SET_LIMIT_BYTES,
    max_source_bytes: int = IMAGE_WORKING_SET_LIMIT_BYTES,
) -> Generator[Iterator[ImageComponents]]:
    """Own a bounded, demand-driven frame iterator until context exit.

    Source length is checked before FFmpeg opens the asset. Stream dimensions
    are checked before explicit decoding; each frame's dimensions and aligned
    scratch are checked before conversion. Retained frames require a separate
    caller budget. FFmpeg probing is not an allocation sandbox.
    """
    import av

    for name, limit in (
        ("max_dimension", max_dimension),
        ("max_working_set_bytes", max_working_set_bytes),
        ("max_source_bytes", max_source_bytes),
    ):
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{name} must be a positive integer")
    opener = getattr(source, "open", None)
    if not callable(opener):
        raise TypeError(
            f"open_image_components expects an asset with open(), got {type(source).__name__}"
        )
    with cast(Any, opener()) as handle:
        position = handle.tell()
        source_size = handle.seek(0, 2)
        handle.seek(position)
        if source_size > max_source_bytes:
            raise ValueError("image asset exceeds the input byte limit")
        color = _png_color(handle, source_size)
        with av.open(handle, mode="r") as opened:
            container = cast(Any, opened)
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream is None:
                raise ValueError("image source has no decodable video stream")
            _check_dimensions(
                stream.codec_context.width,
                stream.codec_context.height,
                max_dimension,
                max_working_set_bytes,
                stream.codec_context.pix_fmt,
            )
            with closing(
                _iter_components(container, stream, max_dimension, max_working_set_bytes, color)
            ) as frames:
                yield frames


def _iter_components(
    container: Any,
    stream: Any,
    max_dimension: int,
    max_working_set_bytes: int,
    source_color: Mapping[str, object] | None,
) -> Generator[ImageComponents]:
    import numpy as np

    found_frame = False
    for frame in container.decode(stream):
        found_frame = True
        _check_dimensions(
            frame.width, frame.height, max_dimension, max_working_set_bytes, frame.format.name
        )
        alpha = (
            any(component.is_alpha for component in frame.format.components)
            or frame.format.name == "pal8"
        )
        byte_format = frame.format.name in {
            "yuvj420p",
            "yuvj422p",
            "yuvj444p",
            "rgb24",
            "rgba",
            "bgra",
            "pal8",
        }
        image_format = (
            "rgba"
            if alpha and byte_format
            else "rgb24"
            if byte_format
            else "gbrapf32le"
            if alpha
            else "gbrpf32le"
        )
        if image_format in {"gbrpf32le", "gbrapf32le"} and frame.width % 32:
            aligned_width = ((frame.width + 31) // 32) * 32
            aligned_height = ((frame.height + 31) // 32) * 32
            _check_dimensions(
                aligned_width,
                aligned_height,
                max_dimension + 31,
                max_working_set_bytes,
                frame.format.name,
            )
        image = _convert(frame, image_format, stream.time_base)
        quadrant = _rotation_quadrant(frame)
        if quadrant:
            image = np.rot90(image, k=quadrant, axes=(0, 1))
            if not byte_format:
                image = image.copy()
        if byte_format:
            image = np.divide(image, 255, dtype=np.float32, order="C")
        color = source_color
        if color is None and (frame.color_primaries != 2 or frame.color_trc != 2):
            color = {
                "primaries": int(frame.color_primaries),
                "transfer": int(frame.color_trc),
                "matrix": int(frame.colorspace),
                "range": int(frame.color_range),
            }
        semantics = canonical_media_semantics({"color": color}, image.shape) if color else {}
        yield ImageComponents(
            image[..., :3],
            image[..., -1:] if alpha else None,
            preserve_precision=not byte_format or semantics.get("preserve_precision") is True,
            color=color,
        )
        del image, frame
    if not found_frame:
        raise ValueError("image source contains no decodable frame")
