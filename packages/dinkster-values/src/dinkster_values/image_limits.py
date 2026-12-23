"""Source-canvas checks before image decoding and pixel conversion."""

from __future__ import annotations

import struct
from typing import BinaryIO

from .limits import IMAGE_WORKING_SET_LIMIT_BYTES, MEDIA_MAX_DIMENSION


def check_image_decode_budget(
    width: int,
    height: int,
    max_dimension: int = MEDIA_MAX_DIMENSION,
    max_working_set_bytes: int = IMAGE_WORKING_SET_LIMIT_BYTES,
    pixel_format: str = "",
) -> None:
    if min(width, height) < 1 or max(width, height) > max_dimension:
        raise ValueError(f"image dimensions must be between 1 and {max_dimension}")
    # Packed bytes need one float output plus decoded planes and conversion
    # scratch. Other formats can require aligned float planes as well.
    bytes_per_pixel = 32 if pixel_format in {"rgb24", "rgba"} else 96
    if width * height * bytes_per_pixel + 32_768 > max_working_set_bytes:
        raise ValueError("decoded image exceeds the image working-set limit")


def check_gif_decode_budget(
    handle: BinaryIO,
    *,
    max_dimension: int = MEDIA_MAX_DIMENSION,
    max_working_set_bytes: int = IMAGE_WORKING_SET_LIMIT_BYTES,
    pixel_format: str = "",
) -> None:
    """Check GIF's logical canvas before a codec can allocate it.

    This is a decode budget, not structural validation or asset admission.
    The borrowed source position is preserved for the decoder.
    """
    position = handle.tell()
    try:
        handle.seek(0)
        header = handle.read(10)
    finally:
        handle.seek(position)
    if header[:6] not in (b"GIF87a", b"GIF89a"):
        return
    if len(header) < 10:
        raise ValueError("truncated GIF header")
    width, height = struct.unpack_from("<HH", header, 6)
    check_image_decode_budget(width, height, max_dimension, max_working_set_bytes, pixel_format)
