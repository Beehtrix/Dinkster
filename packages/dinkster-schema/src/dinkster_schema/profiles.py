"""Pack-declared starting values for a connected model family."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast


@dataclass(frozen=True)
class ModelProfile:
    family: str
    input: str
    defaults: tuple[tuple[str, str | int | float | bool], ...]
    source_types: tuple[str, ...] = ()
    filenames: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.defaults or not (self.source_types or self.filenames):
            raise ValueError("model profiles need defaults and at least one model selector")
        fields = [key for key, _ in self.defaults]
        for name in (self.family, self.input, *fields, *self.source_types, *self.filenames):
            if not isinstance(cast("object", name), str) or not name.strip():
                raise ValueError("model profile names must be non-empty strings")
        if self.input in fields or len(set(fields)) != len(fields):
            raise ValueError("model profile defaults must name distinct non-model inputs")
        for _, value in self.defaults:
            if not isinstance(cast("object", value), str | int | float) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise ValueError("model profile defaults must be finite scalar values")
