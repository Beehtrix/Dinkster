"""Report a save without opening another reader or retaining frames."""

from __future__ import annotations

import io
import time
from typing import Any

from dinkster_values.media_work import check_media_work, media_feedback


class SaveProgress:
    def __init__(self, *, browser_preview: bool) -> None:
        self.feedback = None if browser_preview else media_feedback.get()
        self.next_preview = self.next_update = 0.0
        self.total = 0
        self.stage("Preparing video")

    def stage(self, text: str, count: int = 0) -> None:
        check_media_work()
        if self.feedback is not None:
            self.feedback.progress(count, 0, text)

    def encoded(self, count: int, frame: Any) -> None:
        if self.feedback is None:
            return
        now = time.monotonic()
        # The encoder still buffers packets. Only node success signals completion.
        if now >= self.next_update and (not self.total or count < self.total):
            self.feedback.progress(count, self.total, "Encoding video")
            self.next_update = now + 0.1
        if self.feedback.preview is not None and now >= self.next_preview:
            from PIL import Image

            scale = min(1.0, 384 / max(frame.width, frame.height))
            width = max(1, round(frame.width * scale))
            height = max(1, round(frame.height * scale))
            rgb = frame.reformat(width=width, height=height, format="rgb24")
            data = io.BytesIO()
            Image.fromarray(rgb.to_ndarray()).save(data, "JPEG", quality=75)
            self.feedback.preview(data.getvalue(), width, height)
            self.next_preview = now + 0.5
