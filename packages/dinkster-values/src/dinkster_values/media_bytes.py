"""Read-only encoded extents for codecs whose caller owns bounded storage."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class MediaExtent:
    """Slice without copying; only an explicit bytes conversion reads an extent."""

    size: int
    read: Callable[[int, int], bytes]
    charge: Callable[[int], None]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, key: slice) -> MediaExtent:
        start, end, step = key.indices(self.size)
        if step != 1:
            raise ValueError("encoded media extents require contiguous slices")
        return MediaExtent(
            max(0, end - start), lambda offset, size: self.read(start + offset, size), self.charge
        )

    def __bytes__(self) -> bytes:
        # Joining several slices briefly owns both those slices and the result.
        self.charge(self.size * (2 if self.size > 256 * 1024 else 1))
        return b"".join(
            self.read(start, min(256 * 1024, self.size - start))
            for start in range(0, self.size, 256 * 1024)
        )


MediaBytes = bytes | memoryview | MediaExtent


def media_view(
    data: MediaBytes, start: int = 0, end: int | None = None
) -> memoryview | MediaExtent:
    return data[start:end] if isinstance(data, MediaExtent) else memoryview(data)[start:end]
