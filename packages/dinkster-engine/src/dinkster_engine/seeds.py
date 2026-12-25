"""Release-stable seed derivation from the complete enclosing round path."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence


def round_seed(
    stored: int,
    rounds: Sequence[int],
    minimum: int,
    maximum: int,
    step: int = 1,
    offset: int | None = None,
) -> int:
    """Mix a seed and ordered round path onto the field's integer step grid.

    The domain tag, decimal encoding, SHA-256 and big-endian interpretation
    are workflow semantics. An all-zero path deliberately preserves the seed
    so a recorded round can be reproduced by running it once on its own.
    """
    if not any(rounds):
        return stored
    origin = minimum if offset is None else offset
    first = minimum + (origin - minimum) % step
    slots = (maximum - first) // step + 1
    payload = (
        b"dinkster.round-seed.v1\0"
        + str(stored).encode("ascii")
        + b"\0"
        + ",".join(str(index) for index in rounds).encode("ascii")
    )
    mixed = int.from_bytes(hashlib.sha256(payload).digest(), "big")
    return first + (mixed % slots) * step
