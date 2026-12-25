"""Fixed-size execution for operations that treat pictures independently."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

from dinkster_values import MEDIA_MAX_WINDOW_BYTES, is_edited_image, open_media_window

from .media_wire import materialize_image
from .process import inference_mode


@dataclass(frozen=True)
class IndependentImageOperation:
    """Declare a picture-independent inference operation's canonical part size.

    The operation must preserve the leading picture count and must not mix
    pictures or depend on batch statistics. Its output is one tensor. The final
    output remains resident, but input materialization and operation scratch
    cover only one part. Undeclared operations keep their existing execution.
    """

    part_size: int

    def __post_init__(self) -> None:
        if type(self.part_size) is not int or self.part_size < 1:
            raise ValueError("part_size must be a positive integer")

    def run(self, images: Any, operation: Callable[[Any], Any]) -> Any:
        with inference_mode(), ExitStack() as resources:
            reader = None
            if is_edited_image(images):
                reader = resources.enter_context(
                    open_media_window(images, max_window_bytes=MEDIA_MAX_WINDOW_BYTES)
                )
                count = reader.batch_size
                if count is None:
                    raise ValueError("independent image operation requires a known picture count")
            else:
                if not hasattr(images, "shape"):
                    images = materialize_image(images)
                count = int(images.shape[0])
            if count == 0:
                return operation(materialize_image(images))

            result = None
            for start in range(0, count, self.part_size):
                size = min(self.part_size, count - start)
                part = materialize_image(
                    reader.read(start, size) if reader is not None else images[start : start + size]
                )
                if size != self.part_size:
                    # Keep the kernel's batch dimension fixed even at the tail.
                    padded = part.new_empty((self.part_size, *part.shape[1:]))
                    padded[:size] = part
                    padded[size:] = part[-1:]
                    part = padded
                output = operation(part)
                if output.shape[0] != self.part_size:
                    raise ValueError("independent image operation must preserve picture count")
                if result is None:
                    result = output.new_empty((count, *output.shape[1:]))
                result[start : start + size] = output[:size]
                del part, output
            return result
