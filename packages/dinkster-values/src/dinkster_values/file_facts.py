"""Formula facts from source bytes, without names, previews or run results."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, BinaryIO, cast

from .audio_lazy import probe_audio_handle
from .image_limits import check_gif_decode_budget, check_image_decode_budget
from .media_containers import GIF_DEFAULT_DELAY, gif_source_frames
from .media_work import check_media_work
from .transport_stream import transport_packets
from .video_probe import probe_video


def decoded_file_facts(
    handle: BinaryIO, media_type: str, *, preview: bool = False
) -> tuple[dict[str, int | float], dict[str, object] | None]:
    """Read applicable facts and error metadata from a borrowed, verified source descriptor."""
    handle.seek(0)
    if media_type.startswith("image/"):
        from PIL import Image

        check_gif_decode_budget(handle, pixel_format="rgba")
        gif = gif_source_frames(handle) if media_type == "image/gif" else None
        with Image.open(handle) as image:
            check_image_decode_budget(*image.size, pixel_format="rgba")
            width, height = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
            count = len(gif[2]) if gif is not None else getattr(image, "n_frames", 1)
            first = 1 if image.info.get("default_image") else 0
            duration = 0.0
            timed = True
            for index in range(first, count):
                check_media_work()
                image.seek(index)
                check_image_decode_budget(*image.size, pixel_format="rgba")
                image.load()
                delay = image.info.get("duration")
                if not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay <= 0:
                    timed = False
                else:
                    duration += delay / 1000
            if gif is not None:
                duration = sum(delay or GIF_DEFAULT_DELAY for delay in gif[2]) / 100
                timed = True
            frames = count - first
            facts: dict[str, int | float] = {
                "width": width,
                "height": height,
                "frames": frames,
            }
            if frames > 1 and timed and duration > 0:
                facts.update(duration=duration, fps=frames / duration)
            if gif is not None and frames > 1:
                elapsed = uneven = 0
                total = sum(delay or GIF_DEFAULT_DELAY for delay in gif[2])
                for index, delay in enumerate(gif[2]):
                    uneven += elapsed * frames != index * total
                    elapsed += delay or GIF_DEFAULT_DELAY
                if uneven:
                    facts["unevenFrames"] = uneven
            timing: dict[str, object] | None = (
                {
                    "gifTiming": {
                        "fallbackFrames": sum(not delay for delay in gif[2]),
                        "fallbackDelayMs": GIF_DEFAULT_DELAY * 10,
                    }
                }
                if gif is not None and frames > 1
                else None
            )
            return facts, timing
    if media_type.startswith("video/"):
        source = probe_video(handle, exact_frames=not preview, check_first=preview)
        width, height = cast(int, source["width"]), cast(int, source["height"])
        rotation = cast(float, source["rotation"])
        facts = {} if preview else {"frames": cast(int, source["frame_count"])}
        reason: dict[str, object] | None = None
        if rotation % 90:
            reason = {
                "factsError": (
                    f"This video is stored turned {rotation:g} degrees. Only quarter turns are "
                    "supported, so its width and height are unknown."
                ),
                "factsErrorCode": "unsupported_rotation",
                "factsErrorParams": {"degrees": rotation},
            }
        else:
            if rotation % 180:
                width, height = height, width
            facts.update(width=width, height=height)
        for name in ("fps", "duration"):
            value = source[name]
            if value is not None:
                facts[name] = float(cast(float | Fraction, value))
        if preview:
            return facts, reason
        # A run keeps the frames whose stream ticks fall in a trim's window, so
        # a picture before a run needs the ticks and where the stream starts,
        # and how many frames sit off the even spacing that picture assumes.
        time_base = cast("Fraction | None", source.get("time_base"))
        if time_base:
            facts["tickRate"] = float(1 / time_base)
            facts["startTime"] = float(cast(Fraction, source.get("start_time") or 0))
            if "fps" in facts:
                add_video_clock(handle, facts)
        return facts, reason
    if media_type.startswith("audio/"):
        duration = probe_audio_handle(handle).get("duration")
        return ({} if duration is None else {"duration": cast(float, duration)}), None
    return {}, None


def picture_rate(fps: float) -> Fraction:
    """The rate a picture before a run places frames at: the nearest fraction to
    `fps` with a denominator of at most 1001, which recovers 24000/1001 and
    30000/1001 from their decimals. The frontend's `pictureRate` in
    `packages/app/src/media-before-run.ts` (Dinkster-Frontend) follows the same
    rule; change both together."""
    return Fraction(str(fps)).limit_denominator(1001)


def add_video_clock(handle: BinaryIO, facts: dict[str, int | float]) -> None:
    """Check native timing, reusing the packet count for previously probed files."""
    import av

    rate = picture_rate(cast(float, facts["fps"]))
    ticks = Fraction(str(facts["tickRate"]))
    origin = math.floor(Fraction(str(facts["startTime"])) * ticks + Fraction(1, 2))
    handle.seek(0)
    with av.open(handle, mode="r") as opened:
        container = cast("Any", opened)
        stream = container.streams.video[0]
        audio = container.streams.audio
        # Native playback selects tracks itself. Only use its clock when the
        # whole file shares one unambiguous, zero-based presentation interval.
        aligned = (
            len(container.streams.video) == 1
            and stream.start_time == 0
            and stream.duration is not None
            and stream.duration * stream.time_base == facts["frames"] / rate
            and (
                not audio
                or (
                    len(audio) == 1
                    and audio[0].start_time == 0
                    and audio[0].duration is not None
                    and audio[0].duration * audio[0].time_base == stream.duration * stream.time_base
                )
            )
        )
        if "unevenFrames" not in facts:
            packets = (
                transport_packets(container, stream)
                if container.format.name == "mpegts"
                else container.demux(stream)
            )
            stamps = sorted(
                packet.pts for packet in packets if packet.size and packet.pts is not None
            )
            facts["unevenFrames"] = abs(int(facts["frames"]) - len(stamps)) + sum(
                stamp != origin + math.floor(index / rate * ticks + Fraction(1, 2))
                for index, stamp in enumerate(stamps)
            )
    facts["nativeClock"] = int(aligned and not facts["unevenFrames"] and ticks % rate == 0)
