"""Byte-derived upload media authority and immutable scoped grants."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import struct
import threading
import wave
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import closing, nullcontext, suppress
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import cast

import pytest
from aiohttp import StreamReader, web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from dinkster_assets import (
    AssetError,
    AssetVault,
    AssetWriter,
    LibraryStore,
    MediaClassification,
    MediaGrant,
    MountDef,
    MountSnapshotWriter,
    MountTable,
    classify_media,
    classify_media_file,
    digest_bytes,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EventListener
from dinkster_protocol import AssetFolderContext
from dinkster_schema import Node, NodeSchema, build_node_types, build_schemas
from dinkster_server import Principal, ServerLibrary, create_app
from dinkster_server.auth import LOCAL_PRINCIPAL, PRINCIPAL_KEY
from dinkster_server.library import (
    LIBRARY_KEY,
    handle_media_upload,
    require_asset_read,
)
from dinkster_server.media_reads import read_media
from dinkster_server.routes.assets import UploadQuery
from dinkster_store.http_endpoints import EndpointError, StreamBody
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker
from multidict import MultiDict, MultiDictProxy
from PIL import Image

from tests.async_scenarios import run_scenario


@pytest.fixture(autouse=True)
def _sufficient_latent_disk_space(monkeypatch: pytest.MonkeyPatch) -> None:
    # Upload behavior must not depend on runner disk pressure. Reserve tests
    # override this probe to exercise insufficient headroom explicitly.
    monkeypatch.setattr(
        "dinkster_server.library.shutil.disk_usage",
        lambda _path: SimpleNamespace(free=8 * 1024**3),
    )


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))


def _png() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", b"")
        + _png_chunk(b"IEND", b"")
    )


def _jpeg() -> bytes:
    sof = b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
    sos = b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00"
    return b"\xff\xd8" + sof + sos + b"\x00\xff\xd9"


def _riff(form: bytes, chunks: list[tuple[bytes, bytes]]) -> bytes:
    body = form
    for kind, payload in chunks:
        body += kind + struct.pack("<I", len(payload)) + payload
        if len(payload) % 2:
            body += b"\x00"
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _webp() -> bytes:
    frame = b"\x10\x00\x00\x9d\x01\x2a\x01\x00\x01\x00"
    return _riff(b"WEBP", [(b"VP8 ", frame)])


def _animated_webp() -> bytes:
    extended = b"\x02" + bytes(3) + bytes(6)
    frame = bytes(16) + _webp()[12:]
    return _riff(b"WEBP", [(b"VP8X", extended), (b"ANIM", bytes(6)), (b"ANMF", frame)])


def _wav() -> bytes:
    fmt = struct.pack("<HHIIHH", 1, 1, 8_000, 16_000, 2, 16)
    return _riff(b"WAVE", [(b"fmt ", fmt), (b"data", b"\x00\x00")])


def _flac_streaminfo() -> bytes:
    packed = (44_100 << 44) | (1 << 41) | (15 << 36) | 1
    return struct.pack(">HH", 4_096, 4_096) + bytes(6) + packed.to_bytes(8, "big") + bytes(16)


def _flac() -> bytes:
    streaminfo = _flac_streaminfo()
    frame_header = b"\xff\xf8\x89\x18\x00"
    crc = 0
    for byte in frame_header:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return b"fLaC" + b"\x80\x00\x00\x22" + streaminfo + frame_header + bytes([crc, 0])


def _mp3() -> bytes:
    # MPEG-1 Layer III, 128 kbps, 44.1 kHz, no padding: 417-byte frame.
    return b"\xff\xfb\x90\x00" + bytes(413)


def _ogg_page(payload: bytes, *, flags: int = 0x06) -> bytes:
    assert len(payload) < 255
    page = bytearray(
        b"OggS"
        + bytes([0, flags])
        + bytes(8)
        + struct.pack("<I", 1)
        + struct.pack("<I", 0)
        + bytes(4)
        + b"\x01"
        + bytes([len(payload)])
        + payload
    )
    crc = 0
    for byte in page:
        crc ^= byte << 24
        for _ in range(8):
            crc = (
                ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
                if crc & 0x80000000
                else (crc << 1) & 0xFFFFFFFF
            )
    page[22:26] = struct.pack("<I", crc)
    return bytes(page)


def _ogg() -> bytes:
    return _ogg_page(b"OpusHead" + b"\x01\x01" + bytes(9))


def _ogg_speex() -> bytes:
    header = bytearray(80)
    header[:8] = b"Speex   "
    header[32:36] = (80).to_bytes(4, "little")
    header[36:40] = (16_000).to_bytes(4, "little")
    header[40:44] = (1).to_bytes(4, "little")
    header[48:52] = (1).to_bytes(4, "little")
    header[56:60] = (320).to_bytes(4, "little")
    header[64:68] = (1).to_bytes(4, "little")
    return _ogg_page(bytes(header))


def _ogg_flac() -> bytes:
    packet = b"\x7fFLAC\x01\x00\x00\x01fLaC" + b"\x00\x00\x00\x22" + _flac_streaminfo()
    return _ogg_page(packet)


def _box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload) + 8) + kind + payload


def _mp4_track(handler: bytes, sample: bytes, *, minf: bytes | None = None) -> bytes:
    if minf is None:
        stsd = _box(b"stsd", bytes(4) + struct.pack(">I", 1) + sample)
        minf = _box(b"stbl", stsd)
    hdlr = _box(b"hdlr", bytes(8) + handler + bytes(12))
    mdia = _box(b"mdia", _box(b"mdhd", bytes(24)) + hdlr + _box(b"minf", minf))
    return _box(b"trak", _box(b"tkhd", bytes(84)) + mdia)


def _video_mp4_track() -> bytes:
    sample_payload = bytearray(78)
    sample_payload[6:8] = b"\x00\x01"
    sample_payload[24:28] = b"\x00\x01\x00\x01"
    sample = _box(b"avc1", bytes(sample_payload))
    return _mp4_track(b"vide", sample)


def _descriptor(kind: int, payload: bytes) -> bytes:
    assert len(payload) < 128
    return bytes([kind, len(payload)]) + payload


def _aac_esds() -> bytes:
    audio_specific_config = _descriptor(0x05, b"\x11\x88")
    decoder_config = _descriptor(0x04, b"\x40\x15" + bytes(11) + audio_specific_config)
    elementary_stream = _descriptor(0x03, b"\x00\x01\x00" + decoder_config)
    return _box(b"esds", bytes(4) + elementary_stream)


def _audio_mp4_track(sample_type: bytes = b"mp4a", *, descriptor: bytes | None = None) -> bytes:
    sample_payload = bytearray(28)
    sample_payload[6:8] = b"\x00\x01"
    sample_payload[16:20] = b"\x00\x01\x00\x10"
    sample_payload[24:28] = (48_000 << 16).to_bytes(4, "big")
    if descriptor is None:
        descriptor = _aac_esds()
    return _mp4_track(b"soun", _box(sample_type, bytes(sample_payload) + descriptor))


def _mp4(*tracks: bytes) -> bytes:
    ftyp = _box(b"ftyp", b"isom" + bytes(4) + b"isom")
    moov = _box(b"moov", _box(b"mvhd", bytes(100)) + b"".join(tracks or (_video_mp4_track(),)))
    return ftyp + moov + _box(b"mdat", b"")


def _vint(value: int) -> bytes:
    assert 0 <= value < 127
    return bytes([0x80 | value])


def _element(element_id: bytes, payload: bytes) -> bytes:
    return element_id + _vint(len(payload)) + payload


def _webm_container(track: bytes, *, doc_type: bytes = b"webm") -> bytes:
    ebml = _element(b"\x1aE\xdf\xa3", _element(b"B\x82", doc_type))
    info = _element(
        b"\x15I\xa9f",
        _element(b"M\x80", b"dinkster") + _element(b"WA", b"dinkster"),
    )
    tracks = _element(b"\x16T\xaek", track)
    cluster = _element(b"\x1fC\xb6u", _element(b"\xe7", b"\x00"))
    segment = _element(b"\x18S\x80g", info + tracks + cluster)
    return ebml + segment


def _video_webm_track(*, codec: bytes = b"V_VP9") -> bytes:
    video = _element(b"\xe0", _element(b"\xb0", b"\x01") + _element(b"\xba", b"\x01"))
    return _element(
        b"\xae",
        _element(b"\xd7", b"\x01")
        + _element(b"s\xc5", b"\x01")
        + _element(b"\x83", b"\x01")
        + _element(b"\x86", codec)
        + video,
    )


def _audio_webm_track(*, number: int = 1) -> bytes:
    audio = _element(
        b"\xe1",
        _element(b"\xb5", struct.pack(">d", 48_000.0)) + _element(b"\x9f", b"\x01"),
    )
    return _element(
        b"\xae",
        _element(b"\xd7", bytes([number]))
        + _element(b"s\xc5", bytes([number]))
        + _element(b"\x83", b"\x02")
        + _element(b"\x86", b"A_OPUS")
        + audio,
    )


def _webm() -> bytes:
    return _webm_container(_video_webm_track())


def _audio_webm() -> bytes:
    return _webm_container(_audio_webm_track())


def _glb_chunks(*chunks: tuple[bytes, bytes]) -> bytes:
    body = b"".join(struct.pack("<I4s", len(payload), kind) + payload for kind, payload in chunks)
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _glb_json(payload: bytes) -> bytes:
    return _glb_chunks((b"JSON", payload + b" " * (-len(payload) % 4)))


def _glb(
    document: dict[str, object] | None = None,
    bin_payload: bytes | None = b"\x00\x00\x00\x00",
) -> bytes:
    if document is None:
        document = {"asset": {"version": "2.0"}}
        if bin_payload is not None:
            document["buffers"] = [{"byteLength": len(bin_payload)}]
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    chunks = [(b"JSON", encoded)]
    if bin_payload is not None:
        chunks.append((b"BIN\x00", bin_payload))
    return _glb_chunks(*chunks)


def _ply(
    header: bytes | None = None,
    vertices: int = 2,
    properties: tuple[tuple[bytes, bytes], ...] = (
        (b"float", b"x"),
        (b"float", b"y"),
        (b"float", b"z"),
    ),
    body: bytes | None = None,
) -> bytes:
    if header is None:
        header = (
            b"ply\nformat binary_little_endian 1.0\ncomment gaussian splat\n"
            + b"element vertex %d\n" % vertices
            + b"".join(b"property %s %s\n" % entry for entry in properties)
            + b"end_header\n"
        )
    if body is None:
        sizes = {b"float": 4, b"double": 8, b"uchar": 1, b"short": 2, b"int": 4}
        body = bytes(vertices * sum(sizes[kind] for kind, _ in properties))
    return header + body


def _latent(metadata: dict[str, str] | None = None) -> bytes:
    body = struct.pack("<f", 1.25)
    table: dict[str, object] = {
        "latent_tensor": {
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [0, len(body)],
        }
    }
    if metadata is not None:
        table["__metadata__"] = metadata
    header = json.dumps(table, separators=(",", ":")).encode("utf-8")
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + body


MEDIA_CASES = (
    (_png(), MediaClassification("media/image", "image/png", "png")),
    (_jpeg(), MediaClassification("media/image", "image/jpeg", "jpg")),
    (_webp(), MediaClassification("media/image", "image/webp", "webp")),
    (_wav(), MediaClassification("media/audio", "audio/wav", "wav")),
    (_flac(), MediaClassification("media/audio", "audio/flac", "flac")),
    (_mp3(), MediaClassification("media/audio", "audio/mpeg", "mp3")),
    (_ogg(), MediaClassification("media/audio", "audio/ogg", "ogg")),
    (_audio_webm(), MediaClassification("media/audio", "audio/webm", "webm")),
    (_mp4(_audio_mp4_track()), MediaClassification("media/audio", "audio/mp4", "m4a")),
    (_mp4(), MediaClassification("media/video", "video/mp4", "mp4")),
    (_webm(), MediaClassification("media/video", "video/webm", "webm")),
    (_glb(), MediaClassification("media/model3d", "model/gltf-binary", "glb")),
    (_ply(), MediaClassification("media/model3d", "model/ply", "ply")),
)


@pytest.mark.parametrize(
    ("image_format", "expected"),
    [
        ("PNG", MediaClassification("media/image", "image/png", "png")),
        ("JPEG", MediaClassification("media/image", "image/jpeg", "jpg")),
        ("WEBP", MediaClassification("media/image", "image/webp", "webp")),
        ("GIF", MediaClassification("media/image", "image/gif", "gif")),
    ],
)
def test_classify_media_accepts_real_image_encoder_output(
    image_format: str, expected: MediaClassification
) -> None:
    output = BytesIO()
    Image.new("RGB", (2, 2), (10, 20, 30)).save(output, format=image_format)
    assert classify_media(output.getvalue()) == expected


def test_gif_requires_complete_bounded_frames() -> None:
    output = BytesIO()
    Image.new("RGB", (2, 2), "red").save(
        output,
        format="GIF",
        save_all=True,
        append_images=[Image.new("RGB", (2, 2), "blue")],
        duration=[100, 350],
        loop=0,
    )
    data = output.getvalue()
    assert classify_media(data) == MediaClassification("media/image", "image/gif", "gif")
    animation = BytesIO()
    frames = [Image.new("RGB", (2, 2), (index, 41, 97)) for index in range(52)]
    frames[0].save(animation, format="GIF", save_all=True, append_images=frames[1:], duration=100)
    # Small patches still occupy a full logical canvas. The animation exceeds
    # whole-batch capacity but fits bounded playback's per-canvas budget.
    large = animation.getvalue()
    large = large[:6] + struct.pack("<HH", 512, 512) + large[10:]
    assert classify_media(large).media_type == "image/gif"
    for broken, reason in (
        (data[:-1], "GIF"),
        (data[:-5], "GIF"),
        (data[:6] + b"\x01\x00" + data[8:], "GIF"),
        (data[:6] + b"\x00\x0c" * 2 + data[10:], "decoded image exceeds"),
    ):
        with pytest.raises(AssetError, match=reason):
            classify_media(broken)


def test_classify_media_accepts_real_wave_writer_output() -> None:
    output = BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8_000)
        writer.writeframes(b"\x00\x00")
    assert classify_media(output.getvalue()) == MediaClassification(
        "media/audio", "audio/wav", "wav"
    )


def test_classify_media_accepts_structural_animated_webp() -> None:
    assert classify_media(_animated_webp()) == MediaClassification(
        "media/image", "image/webp", "webp"
    )


def test_classify_media_uses_mp4_track_types_and_prefers_video() -> None:
    assert classify_media(_mp4(_audio_mp4_track())) == MediaClassification(
        "media/audio", "audio/mp4", "m4a"
    )
    assert classify_media(_mp4(_audio_mp4_track(), _video_mp4_track())).media_type == "video/mp4"


def test_classify_media_uses_webm_track_type_and_rejects_trackless_container() -> None:
    assert classify_media(_audio_webm()) == MediaClassification("media/audio", "audio/webm", "webm")
    assert classify_media(_webm()).media_type == "video/webm"
    assert (
        classify_media(
            _webm_container(_video_webm_track() + _audio_webm_track(number=2))
        ).media_type
        == "video/webm"
    )
    with pytest.raises(AssetError):
        classify_media(_webm_container(b""))


@pytest.mark.parametrize(
    ("doc_type", "codec", "media_type"),
    [
        (b"webm\x00", b"V_VP8", "video/webm"),
        (b"webm", b"V_VP8\x00", "video/webm"),
        (b"webm\x00ignored", b"V_VP8\x00ignored", "video/webm"),
        (b"matroska\x00", b"V_FFV1\x00", "video/x-matroska"),
        (b"webmore\x00", b"V_VP8\x00", None),
        (b"webm\x00", b"V_VP8more\x00", None),
    ],
)
def test_classify_media_honors_ebml_string_termination(
    tmp_path: Path, doc_type: bytes, codec: bytes, media_type: str | None
) -> None:
    data = _webm_container(_video_webm_track(codec=codec), doc_type=doc_type)
    path = tmp_path / "chosen-video"
    path.write_bytes(data)
    for classify in (lambda: classify_media(data), lambda: classify_media_file(path)):
        if media_type is None:
            with pytest.raises(AssetError):
                classify()
        else:
            extension = "mkv" if media_type == "video/x-matroska" else "webm"
            assert classify() == MediaClassification("media/video", media_type, extension)


def test_classify_media_accepts_speex_and_flac_ogg_identification() -> None:
    for data in (_ogg_speex(), _ogg_flac()):
        assert classify_media(data) == MediaClassification("media/audio", "audio/ogg", "ogg")


@pytest.mark.parametrize(("data", "expected"), MEDIA_CASES)
def test_classify_media_rejects_every_truncated_prefix(
    data: bytes, expected: MediaClassification
) -> None:
    del expected
    for length in range(len(data)):
        with pytest.raises(AssetError):
            classify_media(data[:length])


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not media",
        _png() + _jpeg(),
        _webp().replace(b"\x9d\x01\x2a", b"\x9c\x01\x2a"),
        _wav()[:4] + struct.pack("<I", 1) + _wav()[8:],
        b"fLaC" + b"\x80\x00\x00\x21" + bytes(33) + b"\xff\xf8",
        _mp3() + b"foreign trailer",
        _ogg_page(b"\x80theora" + bytes(8)),
        _ogg_page(b"OpusHead" + b"\x10\x01" + bytes(9)),
        _ogg_page(b"OpusHead" + b"\x01\x01" + bytes(8) + b"\x01\x00\x00\x00"),
        _mp4().replace(b"vide", b"soun"),
        _audio_webm().replace(b"A_OPUS", b"A_FAKE"),
    ],
)
def test_classify_media_rejects_unknown_near_miss_and_ambiguous_bytes(
    data: bytes,
) -> None:
    with pytest.raises(AssetError):
        classify_media(data)


def test_classify_media_rejects_glb_json_depth_and_size_bombs() -> None:
    # Built inside the test: these payloads are too large for parametrize IDs.
    deeply_nested = _glb_json(b"[" * 60_000 + b"]" * 60_000)
    oversized = _glb_chunks((b"JSON", b" " * (64 * 1024 * 1024 + 4)))
    for data in (deeply_nested, oversized):
        with pytest.raises(AssetError):
            classify_media(data)


def test_classify_media_accepts_spec_conforming_glb_variants() -> None:
    expected = MediaClassification("media/model3d", "model/gltf-binary", "glb")
    # A BIN chunk may be padded with up to three zero bytes past the buffer.
    for declared in (1, 2, 3, 4):
        assert (
            classify_media(
                _glb({"asset": {"version": "2.0"}, "buffers": [{"byteLength": declared}]})
            )
            == expected
        )
    # An integral JSON number is a valid buffer byteLength.
    assert (
        classify_media(_glb({"asset": {"version": "2.0"}, "buffers": [{"byteLength": 4.0}]}))
        == expected
    )
    # Chunks with unknown types after JSON and BIN are ignored per the spec.
    trailing = _glb_chunks(
        (b"JSON", b'{"asset":{"version":"2.0"}} '),
        (b"ABCD", b"\xff\xff\xff\xff"),
    )
    assert classify_media(trailing) == expected
    document = json.dumps(
        {"asset": {"version": "2.0"}, "buffers": [{"byteLength": 4}]},
        separators=(",", ":"),
    ).encode()
    document += b" " * (-len(document) % 4)
    with_unknown = _glb_chunks((b"JSON", document), (b"BIN\x00", bytes(4)), (b"ABCD", b""))
    assert classify_media(with_unknown) == expected
    assert classify_media(_glb(bin_payload=None)) == expected


def _grant(scope: str = "alice", data: bytes = _png()) -> MediaGrant:
    facts = classify_media(data)
    return MediaGrant(
        scope=scope,
        digest=digest_bytes(data),
        kind=facts.kind,
        media_type=facts.media_type,
        extension=facts.extension,
        byte_size=len(data),
    )


def test_media_grant_concurrent_exact_and_conflicting_writes_are_atomic(
    tmp_path: Path,
) -> None:
    path = tmp_path / "library.sqlite"
    grant = _grant()
    conflict = MediaGrant(**{**grant.__dict__, "byte_size": grant.byte_size + 1})
    barrier = threading.Barrier(8)
    results: list[MediaGrant] = []
    errors: list[Exception] = []
    stores = [LibraryStore(path) for _ in range(8)]

    def write(store: LibraryStore, candidate: MediaGrant) -> None:
        try:
            barrier.wait()
            results.append(store.grant_media(candidate, _png()))
        except Exception as error:  # noqa: BLE001 - evidence captures competing result
            errors.append(error)
        finally:
            store.close()

    threads = [
        threading.Thread(
            target=write,
            args=(store, grant if index < 4 else conflict),
        )
        for index, store in enumerate(stores)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    with closing(LibraryStore(path)) as reopened:
        stored = reopened.media_grant(grant.scope, grant.digest, grant.kind)
    assert stored == grant
    assert results and all(result == grant for result in results)
    assert errors and all(isinstance(error, AssetError) for error in errors)


@pytest.mark.parametrize("backend", ("sqlite", "helper"))
def test_media_grants_verify_bytes_before_recording_authority(tmp_path: Path, backend: str) -> None:
    from dinkster_library import LibraryClient

    root = tmp_path / "library"
    with (
        LibraryClient(root)
        if backend == "helper"
        else nullcontext(tmp_path / "catalog.sqlite") as storage
    ):
        store = LibraryStore(storage)
        grant = _grant()
        with pytest.raises(AssetError, match="facts do not match"):
            store.grant_media_result(
                MediaGrant(**{**grant.__dict__, "byte_size": grant.byte_size + 1}), _png()
            )
        assert store.media_grant(grant.scope, grant.digest, grant.kind) is None
        assert store.grant_media_result(grant, _png()) == (grant, True)
        path = tmp_path / "image.png"
        path.write_bytes(_png())
        assert store.grant_media_result(grant, path) == (grant, False)
        assert store.grant_media(grant, _png()) == grant
        assert store.media_grant("other", grant.digest, grant.kind) is None
        assert store.has_asset_grant("alice", grant.digest)
        assert not store.has_asset_grant("other", grant.digest)
        opaque = b'{"workflow":"not classified media"}'
        opaque_digest = digest_bytes(opaque)
        with pytest.raises(AssetError, match="digest"):
            store.grant_asset("alice", opaque_digest, _png())
        assert store.media_grant("alice", opaque_digest, "asset/file") is None
        path.write_bytes(_png())
        with pytest.raises(AssetError):
            store.grant_asset("alice", opaque_digest, path)
        path.write_bytes(opaque)
        assert store.grant_asset("alice", opaque_digest, path)
        assert not store.grant_asset("alice", opaque_digest, opaque)
        assert store.media_grant("other", opaque_digest, "asset/file") is None
        assert store.grant_asset("other", opaque_digest, opaque)
        assert store.has_asset_grant("alice", opaque_digest)
        assert store.has_asset_grant("other", opaque_digest)
        assert not store.has_asset_grant("absent", opaque_digest)
        stored = store.media_grant("alice", opaque_digest, "asset/file")
        assert stored == MediaGrant(
            "alice", opaque_digest, "asset/file", "application/octet-stream", "bin", len(opaque)
        )
        assert store.grant_asset("alice", grant.digest, _png())
        assert store.media_grant("alice", grant.digest, "media/image") == grant
        assert store.grant_asset("other", grant.digest, _png())
        assert store.media_grant("other", grant.digest, "media/image") is None
        assert store.grant_asset("alice", digest_bytes(b""), b"")
        empty = store.media_grant("alice", digest_bytes(b""), "asset/file")
        assert empty is not None and empty.byte_size == 0
        mounts = MountTable(index_root=tmp_path / "grant-indexes")
        mount_root = tmp_path / "grant-source"
        mount_root.mkdir()
        (mount_root / "source.txt").write_bytes(opaque)
        mounts.add(MountDef("source", mount_root))
        mounts.scan("source")
        ref = mounts.ref("mounts/source/source.txt")
        with pytest.raises(AssetError, match="digest"):
            store.grant_asset("bound", grant.digest, ref)
        assert store.grant_asset("bound", opaque_digest, ref)
        assert not store.grant_asset("bound", opaque_digest, ref)
        (mount_root / "source.txt").write_bytes(b"changed")
        with pytest.raises(AssetError):
            store.grant_asset("changed", opaque_digest, ref)
        assert not store.has_asset_grant("changed", opaque_digest)
        store.close()
    assert not (root / "library.sqlite").exists()


class _Noop(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(node_type="test.media_noop", body=())

    @classmethod
    async def execute(cls) -> Mapping[str, object]:
        return cls.outputs()


_MEDIA_SCHEMAS = build_schemas((_Noop,))


def _media_engine(on_event: EventListener | None = None) -> Engine:
    registry = TypeRegistry()
    register_core_types(registry)
    return Engine(
        schemas=_MEDIA_SCHEMAS,
        registry=registry,
        worker=InProcessWorker(build_node_types((_Noop,)), registry),
        cache=MemoryLRUCache(),
        on_event=on_event,
    )


class _Tokens:
    def __init__(self, principals: Mapping[str, Principal]) -> None:
        self.principals = dict(principals)

    async def authenticate(self, token: str) -> Principal | None:
        return self.principals.get(token)


def _uniform_media_limits(limit: int) -> dict[str, int]:
    return dict.fromkeys(("media/image", "media/audio", "media/video", "media/model3d"), limit)


async def _media_client(
    tmp_path: Path,
    *,
    upload_limit: int = 1024 * 1024,
    media_upload_limits: Mapping[str, int] | None = None,
    upload_limits: Mapping[str, int] | None = MappingProxyType({}),
    authenticator: _Tokens | None = None,
    mounts: MountTable | None = None,
    collaboration: bool = False,
) -> tuple[TestClient, ServerLibrary]:
    library = ServerLibrary(
        vault=AssetVault(tmp_path / "vault"),
        store=LibraryStore(tmp_path / "library.sqlite"),
        upload_limit=upload_limit,
        upload_limits=upload_limits,
        media_upload_limits=(
            _uniform_media_limits(upload_limit)
            if media_upload_limits is None
            else media_upload_limits
        ),
        resolver=mounts,
        upload_writer=AssetWriter(mounts) if mounts is not None else None,
        project_folders_for=(
            (
                lambda project: AssetFolderContext(
                    ("imports", "project") if project == "film" else ()
                )
            )
            if mounts is not None
            else None
        ),
    )
    app = create_app(
        _media_engine,
        _MEDIA_SCHEMAS,
        library=library,
        asset_export=library.vault,
        authenticator=authenticator,
    )
    if collaboration:
        from dinkster.serve import _add_collaboration_routes

        assert _add_collaboration_routes(app, tmp_path / "sessions.sqlite")
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, library


def _large_wav(byte_count: int) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(44_100)
        writer.writeframes(bytes(byte_count // 2 * 2))
    return output.getvalue()


def test_verified_mount_sources_grant_only_local_bytes(tmp_path: Path) -> None:
    from dinkster.mounts_api import MountService, add_mount_routes

    root = tmp_path / "mounted"
    root.mkdir()
    scanned = b"verified during the folder scan"
    selected = b"verified through explicit native selection"
    (root / "scanned.txt").write_bytes(scanned)
    mounts = MountTable(index_root=tmp_path / "indexes")
    mounts.add(MountDef("input", root))
    service = MountService(mounts)

    async def scenario() -> None:
        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"),
            store=LibraryStore(tmp_path / "catalog.sqlite"),
            resolver=mounts,
        )
        app = create_app(_media_engine, _MEDIA_SCHEMAS, library=library)
        add_mount_routes(app, service)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            assert (await client.get(f"/api/assets/{digest_bytes(scanned)}")).status == 404
            await service.scan(app, "input")
            (root / "selected.txt").write_bytes(selected)
            response = await client.post(
                "/api/mounts/resolve-path",
                json={"path": str(root / "selected.txt"), "project": "default", "scope": "local"},
            )
            assert response.status == 200
            assert (await response.json())["status"] == "resolved"
            foreign = b"native selection is not remote-scope adoption"
            (root / "foreign.txt").write_bytes(foreign)
            response = await client.post(
                "/api/mounts/resolve-path",
                json={
                    "path": str(root / "foreign.txt"),
                    "project": "default",
                    "scope": "shared",
                },
            )
            assert response.status == 200
            assert (await response.json())["status"] == "resolved"
            for scope in ("local", "shared"):
                response = await client.get(f"/api/assets/{digest_bytes(foreign)}?scope={scope}")
                assert response.status == 404
            for data in (scanned, selected):
                digest = digest_bytes(data)
                response = await client.get(f"/api/assets/{digest}")
                assert response.status == 200
                assert await response.read() == data
                response = await client.get(f"/api/assets/{digest}?scope=shared")
                assert response.status == 404
            replacement = b"changed bytes require a fresh verified scan"
            (root / "scanned.txt").write_bytes(replacement)
            await service.scan(app, "input")
            response = await client.get(f"/api/assets/{digest_bytes(replacement)}")
            assert response.status == 200
            assert await response.read() == replacement
            assert (await client.get(f"/api/assets/{digest_bytes(scanned)}")).status == 404
            mounts.remove("input")
            for data in (replacement, selected):
                assert (await client.get(f"/api/assets/{digest_bytes(data)}")).status == 404
        finally:
            await client.close()

    run_scenario(scenario())


def test_streaming_media_bypasses_aiohttp_buffer_limit_while_buffered_routes_remain_bounded(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        generic_limit = 16 * 1024 * 1024
        client, _library = await _media_client(
            tmp_path,
            upload_limit=generic_limit,
            media_upload_limits=_uniform_media_limits(32 * 1024 * 1024),
        )
        try:
            media = _large_wav(2 * 1024 * 1024)
            uploaded = await client.post(
                _media_path("local", "media/audio", "large.wav"),
                data=media,
                headers=_media_headers("audio/wav"),
            )
            assert uploaded.status == 201, await uploaded.text()
            generic = await client.post("/api/assets", data=bytes(generic_limit + 1))
            assert generic.status == 413
            oversized_json = await client.post(
                "/api/library",
                data=b'{"padding":"' + bytes(2 * 1024 * 1024) + b'"}',
                headers={"Content-Type": "application/json"},
            )
            assert oversized_json.status == 413
        finally:
            await client.close()

    run_scenario(scenario())


def test_large_media_classification_does_not_block_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_server import library as library_module

    async def scenario() -> None:
        media = _large_wav(2 * 1024 * 1024)
        client, _library = await _media_client(tmp_path, upload_limit=16 * 1024 * 1024)
        entered = threading.Event()
        release = threading.Event()
        real_classify = classify_media_file

        def blocked_classify(path: Path) -> MediaClassification:
            entered.set()
            assert release.wait(timeout=5)
            return real_classify(path)

        monkeypatch.setattr(library_module, "classify_media_file", blocked_classify)
        upload = asyncio.create_task(
            client.post(
                _media_path("local", "media/audio", "large.wav"),
                data=media,
                headers=_media_headers("audio/wav"),
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            health = await asyncio.wait_for(client.get("/api/health"), timeout=1)
            assert health.status == 200
            release.set()
            response = await asyncio.wait_for(upload, timeout=5)
            assert response.status == 201
        finally:
            release.set()
            if not upload.done():
                upload.cancel()
            await client.close()

    run_scenario(scenario())


def test_media_upload_spool_write_does_not_block_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_server import library as library_module

    async def scenario() -> None:
        client, _library = await _media_client(tmp_path)
        entered = threading.Event()
        release = threading.Event()
        real_spool = library_module._spool_media_upload_chunk

        def blocked_spool(temporary: object, hasher: object, chunk: bytes) -> None:
            entered.set()
            assert release.wait(timeout=5)
            real_spool(temporary, hasher, chunk)

        monkeypatch.setattr(library_module, "_spool_media_upload_chunk", blocked_spool)
        upload = asyncio.create_task(
            client.post(
                _media_path("local", "media/image", "concurrent.png"),
                data=_png(),
                headers=_media_headers("image/png"),
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            health = await asyncio.wait_for(client.get("/api/health"), timeout=1)
            assert health.status == 200
            release.set()
            response = await asyncio.wait_for(upload, timeout=5)
            assert response.status == 201
        finally:
            release.set()
            if not upload.done():
                upload.cancel()
                with suppress(asyncio.CancelledError):
                    await upload
            await client.close()

    run_scenario(scenario())


def test_media_upload_repeated_cancellation_waits_for_spool_write_before_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_server import library as library_module

    class Content:
        async def iter_chunked(self, _size: int) -> AsyncIterator[bytes]:
            yield _png()

    class Request:
        def __init__(self, library: ServerLibrary) -> None:
            self.app = {LIBRARY_KEY: library}
            self.content_length = len(_png())
            self.content = Content()
            self.query = MultiDictProxy(
                MultiDict({"scope": "local", "kind": "media/image", "name": "cancel.png"})
            )
            self.headers = {"Content-Type": "image/png"}

        def __getitem__(self, key: web.RequestKey[Principal]) -> Principal:
            assert key is PRINCIPAL_KEY
            return LOCAL_PRINCIPAL

    async def scenario() -> None:
        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"),
            store=LibraryStore(tmp_path / "library.sqlite"),
        )
        entered = threading.Event()
        release = threading.Event()
        real_spool = library_module._spool_media_upload_chunk

        def blocked_spool(temporary: object, hasher: object, chunk: bytes) -> None:
            entered.set()
            assert release.wait(timeout=5)
            real_spool(temporary, hasher, chunk)

        monkeypatch.setattr(library_module, "_spool_media_upload_chunk", blocked_spool)
        request = Request(library)
        task = asyncio.create_task(
            handle_media_upload(
                cast(web.Request, request),
                UploadQuery(scope="local", kind="media/image", name="cancel.png"),
                StreamBody(cast(StreamReader, request.content), request.content_length),
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert len(list(library.vault.root.glob(".media-upload-*"))) == 1
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert list(library.vault.root.glob(".media-upload-*")) == []
            assert library.vault.digests() == []
        finally:
            release.set()
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            library.store.close()

    run_scenario(scenario())


@pytest.mark.parametrize("route", ("named", "media", "latent", "digest"))
def test_byte_upload_disconnect_before_publication_leaves_no_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    from aiohttp.web_protocol import RequestHandler

    async def scenario() -> None:
        queued = asyncio.Event()
        disconnected = asyncio.Event()
        completed = asyncio.Event()
        request_task: asyncio.Task[object] | None = None

        connection_lost = RequestHandler.connection_lost

        def closed(handler: RequestHandler, exc: Exception | None) -> None:
            connection_lost(handler, exc)
            disconnected.set()

        monkeypatch.setattr(RequestHandler, "connection_lost", closed)

        @web.middleware
        async def completion(
            request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
        ) -> web.StreamResponse:
            nonlocal request_task
            request_task = asyncio.current_task()
            try:
                return await handler(request)
            finally:
                completed.set()

        imports = tmp_path / "imports"
        imports.mkdir()
        staging = tmp_path / "staging"
        staging.mkdir()
        mounts = MountTable(index_root=tmp_path / "indexes")
        mounts.add(MountDef("imports", imports, "readwrite"))
        mounts.scan("imports")
        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"),
            store=LibraryStore(tmp_path / "library.sqlite"),
            upload_writer=AssetWriter(mounts),
            project_folders_for=lambda _project: AssetFolderContext(("imports",)),
            upload_limits=None,
            upload_staging_root=staging,
        )
        acquire = library.media_ingest_lock.acquire

        async def publication_wait() -> bool:
            if library.media_ingest_lock.locked() and asyncio.current_task() is request_task:
                queued.set()
            return await acquire()

        monkeypatch.setattr(library.media_ingest_lock, "acquire", publication_wait)
        data = _latent() if route == "latent" else _wav() if route == "media" else b"stopped bytes"
        media_type = (
            "application/x-comfy-latent"
            if route == "latent"
            else "audio/wav"
            if route == "media"
            else "application/octet-stream"
        )
        path = {
            "named": "/api/assets?scope=local&name=stopped.bin&mount=imports",
            "media": _media_path("local", "media/audio", "stopped.wav") + "&mount=imports",
            "latent": "/api/assets/latent?scope=local&name=stopped.latent",
            "digest": "/api/assets",
        }[route]
        app = create_app(_media_engine, _MEDIA_SCHEMAS, library=library)
        app.middlewares.append(completion)
        async with TestClient(TestServer(app)) as client:
            assert client.server.runner is not None and client.server.runner.server is not None
            # A complete body does not imply the caller still wants publication.
            client.server.runner.server.handler_cancellation = False
            existing_files = set(imports.iterdir())
            await library.media_ingest_lock.acquire()
            try:
                _reader, writer = await asyncio.open_connection(client.host, client.port)
                try:
                    writer.write(
                        (
                            f"POST {path} HTTP/1.1\r\nHost: {client.host}:{client.port}\r\n"
                            f"Content-Type: {media_type}\r\nContent-Length: {len(data)}\r\n\r\n"
                        ).encode()
                        + data
                    )
                    await writer.drain()
                    await asyncio.wait_for(queued.wait(), timeout=5)
                    writer.transport.abort()
                    await asyncio.wait_for(disconnected.wait(), timeout=5)
                finally:
                    writer.close()
                    await writer.wait_closed()
            finally:
                library.media_ingest_lock.release()
            await asyncio.wait_for(completed.wait(), timeout=5)
            assert list(staging.iterdir()) == []
            assert set(imports.iterdir()) == existing_files
            assert library.store.query_assets("local", limit=10) == []
            assert library.vault.resolve(digest_bytes(data)) is None
            assert library.store.media_grant("local", digest_bytes(data), "media/audio") is None
            assert library.store.media_grant("local", digest_bytes(data), "data/latent") is None
            response = await client.post(
                path.replace("stopped", "kept"), data=data, headers={"Content-Type": media_type}
            )
            assert response.status == 201, await response.text()
            if route in ("named", "media"):
                assert (
                    imports / ("kept.wav" if route == "media" else "kept.bin")
                ).read_bytes() == data
            else:
                stored = library.vault.resolve(digest_bytes(data))
                assert stored is not None and stored.read_bytes() == data

    run_scenario(scenario())


def _media_path(scope: str, kind: str, name: str) -> str:
    return f"/api/assets/media?scope={scope}&kind={kind}&name={name}"


def _media_headers(media_type: str, token: str | None = None) -> dict[str, str]:
    headers = {"Content-Type": media_type}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return headers


@pytest.mark.parametrize(
    ("data", "kind", "media_type"),
    (
        (_png(), "media/image", "image/png"),
        (_mp4(_video_mp4_track()), "media/video", "video/mp4"),
        (_glb(), "media/model3d", "model/gltf-binary"),
    ),
)
@pytest.mark.parametrize("unrelated_scan", (False, True))
def test_named_media_upload_uses_project_folder_without_vault_copy(
    tmp_path: Path, data: bytes, kind: str, media_type: str, unrelated_scan: bool
) -> None:
    async def scenario() -> None:
        mounts = MountTable()
        entered, release = threading.Event(), threading.Event()

        def held_scan(_root: Path, _index: Path, _progress: object) -> None:
            entered.set()
            if not release.wait(30):
                raise RuntimeError("model scan barrier deadline")

        scan = None
        if unrelated_scan:
            models = tmp_path / "models"
            models.mkdir()
            mounts.add(MountDef(id="models", path=models, mode="readwrite", kind="model/diffusion"))
            scan = asyncio.create_task(
                asyncio.to_thread(mounts.scan, "models", scan_index=held_scan)
            )
        for mount_id in ("imports", "project"):
            root = tmp_path / mount_id
            root.mkdir()
            mounts.add(MountDef(id=mount_id, path=root, mode="readwrite"))
            if not unrelated_scan:
                mounts.scan(mount_id)
        client, library = await _media_client(tmp_path, mounts=mounts)
        try:
            if unrelated_scan:
                assert await asyncio.to_thread(entered.wait, 10)
            # The same bytes added to a folder again reuse the copy already there.
            for destination, folder, expected, status in (
                (None, None, "mounts/imports/portrait.png", 201),
                (None, None, "mounts/imports/portrait.png", 200),
                ("project", "plates", "mounts/project/plates/portrait.png", 201),
            ):
                params = {
                    "scope": "local",
                    "kind": kind,
                    "name": "portrait.png",
                    "project": "film",
                }
                if destination is not None:
                    params["mount"] = destination
                    assert folder is not None
                    params["folder"] = folder
                response = await client.post(
                    "/api/assets/media",
                    params=params,
                    data=data,
                    headers=_media_headers(media_type),
                )
                assert response.status == status, await response.text()
                body = await response.json()
                assert body["asset"]["virtualPath"] == expected
                assert body["asset"]["digest"] == digest_bytes(data)
                assert body["asset"]["mediaType"] == media_type
                assert (tmp_path / expected.removeprefix("mounts/")).read_bytes() == data
                fetched = await client.get(f"/api/assets/{digest_bytes(data)}")
                assert fetched.status == 200
                assert await fetched.read() == data
            assert library.vault.digests() == []
            assert not list(library.vault.root.glob(".media-upload-*"))
            assert library.store.media_grant("local", digest_bytes(data), kind) is not None
            assert library.store.media_grant("other", digest_bytes(data), kind) is None
            response = await client.get(
                "/api/assets/catalog",
                params={"scope": "local", "project": "film", "kind": kind, "origin": "upload"},
            )
            assert response.status == 200
            catalog = await response.json()
            assert len(catalog["assets"]) == 1
            asset = catalog["assets"][0]
            assert asset["asset"]["digest"] == digest_bytes(data)
            assert asset["aliases"] == ["portrait.png"]
            assert [item["asset"]["virtualPath"] for item in asset["observations"]] == [
                "mounts/imports/portrait.png",
                "mounts/project/plates/portrait.png",
            ]
            assert str(tmp_path) not in json.dumps(catalog)
            if unrelated_scan:
                assert not release.is_set()
        finally:
            release.set()
            if scan is not None:
                await asyncio.wait_for(scan, 10)
            await client.close()
            mounts.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    "condition",
    (
        "readonly",
        "offline",
        "pending-offline",
        "failed",
        "scanning",
        "revoked",
        "other-project",
        "traversal",
        "symlink",
    ),
)
@pytest.mark.parametrize("route", ("/api/assets/media", "/api/assets"))
def test_named_media_upload_refuses_destination_without_fallback(
    tmp_path: Path, condition: str, route: str
) -> None:
    async def scenario() -> None:
        root = tmp_path / "project"
        root.mkdir()
        snapshot = tmp_path / "mounts.json"
        mounts = MountTable(snapshot)
        mounts.add(
            MountDef(
                id="project", path=root, mode="read" if condition == "readonly" else "readwrite"
            )
        )
        if condition != "pending-offline":
            mounts.scan("project")
        entered, release = threading.Event(), threading.Event()

        def held_scan(_root: Path, _index: Path, _progress: object) -> None:
            entered.set()
            if not release.wait(30):
                raise RuntimeError("destination scan barrier deadline")

        scan = None
        if condition == "scanning":
            scan = asyncio.create_task(
                asyncio.to_thread(mounts.scan, "project", scan_index=held_scan)
            )
        if condition in {"offline", "pending-offline", "failed"}:
            root.rename(tmp_path / "disconnected")
            if condition == "failed":
                with pytest.raises(AssetError):
                    mounts.scan("project")
                (tmp_path / "disconnected").rename(root)
        elif condition == "revoked":
            mounts.remove("project")
        elif condition == "symlink":
            from tests.platform_support import symlink_or_skip

            outside = tmp_path / "outside"
            outside.mkdir()
            symlink_or_skip(root / "plates", outside, target_is_directory=True)
        client, library = await _media_client(tmp_path, mounts=mounts)
        try:
            if condition == "scanning":
                assert await asyncio.to_thread(entered.wait, 10)
            if condition in {
                "readonly",
                "offline",
                "pending-offline",
                "failed",
                "scanning",
                "revoked",
            }:
                worker = AssetWriter(MountSnapshotWriter(snapshot))
                with pytest.raises(AssetError):
                    worker.save_bytes(
                        {"mount": "project", "prefix": "plates/worker"},
                        b"worker bytes",
                        suffix=".bin",
                    )
                assert not list(root.glob("plates/worker*"))
            params = {
                "scope": "local",
                "name": "portrait.png",
                "project": "other" if condition == "other-project" else "film",
                "mount": "project",
                "folder": "../outside" if condition == "traversal" else "plates",
            }
            if route == "/api/assets/media":
                params["kind"] = "media/image"
            response = await client.post(
                route,
                params=params,
                data=_png(),
                headers=_media_headers("image/png"),
            )
            expected = {"other-project": 403, "traversal": 400}.get(condition, 503)
            assert response.status == expected, await response.text()
            assert str(tmp_path) not in await response.text()
            assert library.vault.digests() == []
            assert not list(library.vault.root.glob(".media-upload-*"))
            assert not (root / "plates" / "portrait.png").exists()
            assert not (tmp_path / "outside" / "portrait.png").exists()
            assert library.store.media_grant("local", digest_bytes(_png()), "media/image") is None
            if condition in {"offline", "pending-offline"}:
                assert not root.exists()
        finally:
            release.set()
            if scan is not None:
                await asyncio.wait_for(scan, 10)
            await client.close()
            mounts.close()

    run_scenario(scenario())


def test_media_ingest_auth_scope_idempotence_and_canonical_response(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        auth = _Tokens(
            {
                "none": Principal("none", {"a": frozenset()}),
                "a": Principal("alice", {"a": frozenset({"assets:read", "assets:write"})}),
                "both": Principal(
                    "alice",
                    {
                        "a": frozenset({"assets:write"}),
                        "b": frozenset({"assets:write"}),
                    },
                ),
            }
        )
        client, library = await _media_client(tmp_path, authenticator=auth)
        path = _media_path("a", "media/image", "portrait.png")
        try:
            missing = await client.post(path, data=_png(), headers=_media_headers("image/png"))
            assert missing.status == 401
            assert await missing.json() == {
                "error": "authentication-required",
                "message": "a valid Bearer credential is required",
            }
            denied = await client.post(
                path, data=_png(), headers=_media_headers("image/png", "none")
            )
            assert denied.status == 403
            assert (await denied.json())["error"] == "capability-required"
            wrong_scope = await client.post(
                _media_path("b", "media/image", "portrait.png"),
                data=_png(),
                headers=_media_headers("image/png", "a"),
            )
            assert wrong_scope.status == 403
            assert await wrong_scope.json() == {
                "error": "asset-media-scope-forbidden",
                "message": "scope b does not grant assets:write",
            }
            generic_wrong_scope = await client.post(
                "/api/assets",
                params={"scope": "b", "name": "model.safetensors"},
                data=b"unclassified model bytes",
                headers=_media_headers("application/octet-stream", "a"),
            )
            assert generic_wrong_scope.status == 403
            assert await generic_wrong_scope.json() == {
                "error": "forbidden",
                "message": "scope b does not grant assets:write",
            }
            assert library.vault.digests() == []
            catalog_wrong_scope = await client.get(
                "/api/assets/catalog?scope=b", headers={"Authorization": "Bearer a"}
            )
            assert catalog_wrong_scope.status == 403
            availability_wrong_scope = await client.get(
                "/api/assets/availability",
                params={"scope": "b", "digest": digest_bytes(_png())},
                headers={"Authorization": "Bearer a"},
            )
            assert availability_wrong_scope.status == 403
            availability_read = await client.get(
                "/api/assets/availability",
                params={"scope": "a", "digest": digest_bytes(_png())},
                headers={"Authorization": "Bearer a"},
            )
            assert availability_read.status == 200
            assert await availability_read.json() == {
                "assets": [{"digest": digest_bytes(_png()), "status": "missing"}]
            }

            generic_get = await client.get("/api/assets/media")
            assert generic_get.status == 401
            assert await generic_get.json() == {
                "error": "authentication-required",
                "message": "a valid Bearer credential is required",
            }
            generic_denied = await client.get(
                "/api/assets/media", headers={"Authorization": "Bearer none"}
            )
            assert generic_denied.status == 403
            assert await generic_denied.json() == {
                "error": "capability-required",
                "capability": "assets:read",
                "message": "this route requires assets:read",
            }

            response = await client.post(
                path, data=_png(), headers=_media_headers("IMAGE/PNG", "a")
            )
            digest = digest_bytes(_png())
            expected = {
                "asset": {
                    "digest": digest,
                    "name": "portrait.png",
                    "size": len(_png()),
                    "mediaType": "image/png",
                    "virtualPath": "",
                },
                "kind": "media/image",
            }
            assert response.status == 201
            assert await response.json() == expected
            repeated = await client.post(
                path, data=_png(), headers=_media_headers("image/png", "a")
            )
            assert repeated.status == 200
            assert await repeated.json() == expected
            cross_scope = await client.post(
                _media_path("b", "media/image", "other.png"),
                data=_png(),
                headers=_media_headers("image/png", "both"),
            )
            assert cross_scope.status == 201
            assert library.store.media_grant("a", digest, "media/image") is not None
            assert library.store.media_grant("b", digest, "media/image") is not None

            opaque = b"unclassified scoped bytes"
            opaque_digest = digest_bytes(opaque)
            ambiguous = await client.post(
                "/api/assets", data=opaque, headers=_media_headers("text/plain", "both")
            )
            assert ambiguous.status == 400
            assert (await ambiguous.json())["error"] == "scope-required"
            forbidden = await client.post(
                "/api/assets?scope=b", data=opaque, headers=_media_headers("text/plain", "a")
            )
            assert forbidden.status == 403
            assert library.store.media_grant("b", opaque_digest, "asset/file") is None
            for scope in ("a", "b"):
                uploaded = await client.post(
                    f"/api/assets?scope={scope}",
                    data=opaque,
                    headers=_media_headers("image/png", "both"),
                )
                assert uploaded.status == 201, await uploaded.text()
                assert await uploaded.json() == {"digest": opaque_digest}
                grant = library.store.media_grant(scope, opaque_digest, "asset/file")
                assert grant is not None and grant.byte_size == len(opaque)
                assert library.store.media_grant(scope, opaque_digest, "media/image") is None
                repeated = await client.post(
                    f"/api/assets?scope={scope}",
                    data=opaque,
                    headers=_media_headers("text/plain", "both"),
                )
                assert repeated.status == 200
        finally:
            await client.close()

    run_scenario(scenario())


def test_digest_reads_require_a_grant_in_the_authorized_scope(tmp_path: Path) -> None:
    async def scenario() -> None:
        capabilities = frozenset({"assets:read", "assets:write"})
        auth = _Tokens(
            {
                "a": Principal("alice", {"a": capabilities}),
                "viewer": Principal("viewer", {"a": frozenset({"assets:read"})}),
                "b": Principal("bob", {"b": capabilities}),
                "both": Principal("both", {"a": capabilities, "b": capabilities}),
            }
        )
        client, library = await _media_client(tmp_path, authenticator=auth)
        image = BytesIO()
        Image.new("RGB", (2, 3), (47, 91, 133)).save(image, format="PNG")
        cases = (
            ("media/image", "image/png", "picture.png", image.getvalue()),
            ("media/video", "video/mp4", "movie.mp4", _mp4()),
            ("media/audio", "audio/wav", "sound.wav", _wav()),
            ("asset/file", "application/octet-stream", "model.bin", b"opaque model bytes"),
        )
        try:
            for kind, media_type, name, data in cases:
                digest = digest_bytes(data)
                path = f"/api/assets/{digest}"
                upload_path = (
                    "/api/assets?scope=a" if kind == "asset/file" else _media_path("a", kind, name)
                )
                uploaded = await client.post(
                    upload_path, data=data, headers=_media_headers(media_type, "a")
                )
                assert uploaded.status == 201, await uploaded.text()
                headers = {"Authorization": "Bearer viewer"}
                good = await client.get(path, params={"scope": "a"}, headers=headers)
                assert good.status == 200
                assert await good.read() == data
                metadata = await client.get(path + "/metadata", headers=headers)
                assert metadata.status == 200
                answer = (await metadata.json())["metadata"]
                if kind == "media/image":
                    assert answer["facts"] == {"width": 2, "height": 3, "frames": 1}
                    preview = await client.get(path + "/preview", headers=headers)
                    assert preview.status == 200
                    assert (await preview.read())[8:12] == b"WEBP"
                elif kind == "asset/file":
                    assert answer == {"format": "unknown"}
                repeated = await client.get(path + "/metadata", headers=headers)
                assert repeated.status == 200
                assert (await repeated.json())["metadata"] == answer

                for actor in ("b", "both"):
                    denied_headers = {"Authorization": f"Bearer {actor}"}
                    for suffix, extra in (
                        ("", {}),
                        ("", {"Range": "bytes=1-7"}),
                        ("", {"If-None-Match": f'"{digest}"'}),
                        ("/metadata", {}),
                        ("/metadata", {"If-None-Match": f'"{digest}"'}),
                        ("/preview", {}),
                        ("/preview", {"If-None-Match": f'"{digest}-preview"'}),
                    ):
                        denied = await client.get(
                            path + suffix,
                            params={"scope": "b"},
                            headers={**denied_headers, **extra},
                        )
                        assert denied.status == 404, (kind, actor, suffix, await denied.read())
                        assert await denied.json() == {
                            "error": "not-found",
                            "message": "asset not held here",
                        }
                        assert "ETag" not in denied.headers
                    missing = await client.get(
                        "/api/assets/availability",
                        params={"scope": "b", "digest": digest},
                        headers=denied_headers,
                    )
                    assert await missing.json() == {
                        "assets": [{"digest": digest, "status": "missing"}]
                    }
                    legacy = await client.get(
                        f"/assets/{digest}", params={"scope": "b"}, headers=denied_headers
                    )
                    assert legacy.status == 404
                    profile = await client.get(
                        "/api/output-profiles/model",
                        params={"scope": "b", "digest": digest, "revision": "1"},
                        headers=denied_headers,
                    )
                    assert profile.status == 404
                    assert await profile.json() == {
                        "error": "not-found",
                        "message": "asset not held here",
                    }

                queue_request = make_mocked_request(
                    "POST", "/api/jobs?scope=a&scope=a", app=client.app
                )
                queue_request[PRINCIPAL_KEY] = Principal(
                    "both", {"a": capabilities, "b": capabilities}
                )
                assert await require_asset_read(queue_request, digest, scope="a") == "a"
                with pytest.raises(web.HTTPNotFound):
                    await require_asset_read(queue_request, digest, scope="b")
                queue_request[PRINCIPAL_KEY] = Principal(
                    "submitter", {"a": capabilities, "b": frozenset({"jobs:submit"})}
                )
                with pytest.raises(web.HTTPForbidden):
                    await require_asset_read(queue_request, digest, scope="b")
                with pytest.raises(web.HTTPBadRequest):
                    await require_asset_read(queue_request, digest, scope="")
                assert library.store.media_grant("b", digest, kind) is None
                independent = await client.post(
                    upload_path.replace("scope=a", "scope=b"),
                    data=data,
                    headers=_media_headers(media_type, "b"),
                )
                assert independent.status == 201, await independent.text()
                queue_request[PRINCIPAL_KEY] = Principal(
                    "both", {"a": capabilities, "b": capabilities}
                )
                assert await require_asset_read(queue_request, digest, scope="b") == "b"
                for actor, scope in (("viewer", "a"), ("b", "b")):
                    for route in (path, f"/assets/{digest}"):
                        partial = await client.get(
                            route,
                            params={"scope": scope},
                            headers={"Authorization": f"Bearer {actor}", "Range": "bytes=1-7"},
                        )
                        assert partial.status == 206
                        assert await partial.read() == data[1:8]
                        assert partial.headers["Content-Range"] == f"bytes 1-7/{len(data)}"
                ambiguous = await client.get(path, headers={"Authorization": "Bearer both"})
                assert ambiguous.status == 400
                assert (await ambiguous.json())["error"] == "scope-required"
                repeated = await client.get(
                    path,
                    params=[("scope", "a"), ("scope", "b")],
                    headers={"Authorization": "Bearer both"},
                )
                assert repeated.status == 400
                assert library.vault.delete(digest)
                for suffix, validator in (
                    ("", digest),
                    ("/metadata", digest),
                    ("/preview", f"{digest}-preview"),
                ):
                    absent = await client.get(
                        path + suffix,
                        headers={**headers, "If-None-Match": f'"{validator}"'},
                    )
                    assert absent.status == 404
        finally:
            await client.close()

    run_scenario(scenario())


def test_project_facts_require_scopes_and_skip_unreadable_workflows(tmp_path: Path) -> None:
    from dinkster_library import AsyncLibraryClient, LibraryClient
    from dinkster_library._records import Records
    from dinkster_server.projects import PROJECTS_KEY, call_project
    from dinkster_shared_routes.projects import PROJECT_CALL_KEY
    from dinkster_shared_routes.projects import routes as project_routes
    from dinkster_store.http_endpoints import install_routes

    async def scenario() -> None:
        capabilities = frozenset({"assets:read", "assets:write"})
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(helper))
        data = json.dumps(
            {
                "format": "dinkster-workflow",
                "formatVersion": 1,
                "graphs": {"root": {"nodes": {"one": {"type": "test.media_noop"}}}},
                "environment": {
                    "nodes": {"test.media_noop": {"pack": "private-tools"}},
                    "packs": {"private-tools": {"version": "1.2.3"}},
                },
            }
        ).encode()
        digest = digest_bytes(data)
        with library.vault.writer(digest) as writer:
            writer.write(data)
            writer.commit()
        library.store.grant_asset("a", digest, data)
        media_type = "application/x-dinkster-workflow+json"
        private = library.store.create("a", "Private A", digest, media_type)
        record = library.store.create("b", "Legacy B", digest, media_type)
        records = Records(tmp_path)

        class InProcessProjects:
            async def call(self, operation: str, **arguments: object) -> dict[str, object]:
                return records.dispatch(operation, arguments)

        app = create_app(
            _media_engine,
            _MEDIA_SCHEMAS,
            library=library,
            authenticator=_Tokens(
                {
                    "b": Principal("b", {"b": capabilities}),
                    "both": Principal("both", {"a": capabilities, "b": capabilities}),
                }
            ),
        )
        app[PROJECTS_KEY] = cast("AsyncLibraryClient", InProcessProjects())
        app[PROJECT_CALL_KEY] = call_project
        install_routes(app, project_routes)
        b = {"Authorization": "Bearer b"}
        both = {"Authorization": "Bearer both"}
        try:
            async with TestClient(TestServer(app)) as client:
                before = records.dispatch("workflows.get", {"scope": "b", "id": record.id})
                denied = await client.get("/api/projects/default/needs", headers=b)
                denied_wire = await denied.json()
                ungranted = await client.get("/api/library/" + record.id + "?scope=b", headers=b)
                assert denied.status == 403, denied_wire
                assert "private-tools" not in json.dumps(denied_wire)
                assert "scope" not in denied_wire and "unknown" not in denied_wire
                assert ungranted.status == 404, await ungranted.text()
                refused = await client.patch(
                    "/api/library/" + record.id,
                    json={"scope": "b", "revision": record.revision, "name": "Changed"},
                    headers=b,
                )
                assert refused.status == 404, await refused.text()
                assert library.store.get("b", record.id) == record
                assert records.dispatch("workflows.get", {"scope": "b", "id": record.id}) == before
                catalog = await client.get("/api/nodes?project=default", headers=both)
                assert catalog.status == 200, await catalog.text()
                assert "test.media_noop" in (await catalog.json())["nodes"]
                denied = await client.get("/api/projects/default/needs", headers=both)
                assert denied.status == 200, await denied.text()
                needs = await denied.json()
                assert [pack["pack"] for pack in needs["packs"]] == ["private-tools"]
                assert needs["unknown"] == [{"scope": "b", "id": record.id}]
                assert not library.store.has_asset_grant("b", digest)
                uploaded = await client.post("/api/assets?scope=b", data=data, headers=both)
                assert uploaded.status == 201, await uploaded.text()
                authorized = await client.get("/api/projects/default/needs", headers=both)
                assert authorized.status == 200, await authorized.text()
                needs = await authorized.json()
                assert [pack["pack"] for pack in needs["packs"]] == ["private-tools"]
                assert needs["unknown"] == []
                assert (
                    await client.get("/api/library/" + record.id + "?scope=b", headers=b)
                ).status == 200
                cached = records.dispatch("workflows.get", {"scope": "b", "id": record.id})
                assert cached["facts"] is not None
                with sqlite3.connect(tmp_path / "records.sqlite") as connection:
                    connection.execute(
                        "DELETE FROM media_grants WHERE scope = ? AND digest = ?", ("b", digest)
                    )
                refused = await client.get("/api/library/" + record.id + "?scope=b", headers=b)
                assert refused.status == 404, await refused.text()
                assert records.dispatch("workflows.get", {"scope": "b", "id": record.id}) == cached
                assert (
                    await client.post("/api/assets?scope=b", data=data, headers=b)
                ).status == 201
                malformed = b"not a workflow"
                uploaded = await client.post("/api/assets?scope=b", data=malformed, headers=b)
                assert uploaded.status == 201
                malformed_digest = (await uploaded.json())["digest"]
                invalid = library.store.create("b", "Malformed", malformed_digest, media_type)
                needs = await (await client.get("/api/projects/default/needs", headers=both)).json()
                assert [pack["pack"] for pack in needs["packs"]] == ["private-tools"]
                assert needs["unknown"] == [{"scope": "b", "id": invalid.id}]
                library.vault.delete(digest)
                needs = await (await client.get("/api/projects/default/needs", headers=both)).json()
                assert needs["packs"] == []
                assert {(entry["scope"], entry["id"]) for entry in needs["unknown"]} == {
                    ("a", private.id),
                    ("b", record.id),
                    ("b", invalid.id),
                }
                catalog = await client.get("/api/nodes?project=default", headers=both)
                assert catalog.status == 200, await catalog.text()
                assert "test.media_noop" in (await catalog.json())["nodes"]
        finally:
            records.close()

    with LibraryClient(tmp_path) as helper:
        run_scenario(scenario())


def test_library_metadata_reads_require_the_record_scope(tmp_path: Path) -> None:
    from dinkster_library import LibraryClient
    from dinkster_server.projects import add_project_routes

    async def scenario() -> None:
        capabilities = frozenset({"assets:read", "assets:write"})
        helper = LibraryClient(tmp_path)
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(helper))

        app = create_app(
            _media_engine,
            _MEDIA_SCHEMAS,
            library=library,
            authenticator=_Tokens(
                {
                    "a": Principal("alice", {"a": capabilities}),
                    "viewer": Principal("viewer", {"a": frozenset({"assets:read"})}),
                    "b": Principal("bob", {"b": capabilities}),
                    "both": Principal("both", {"a": capabilities, "b": capabilities}),
                    "local": LOCAL_PRINCIPAL,
                }
            ),
        )
        add_project_routes(app, helper, engine_version="0.0.21")
        headers = {
            token: {"Authorization": "Bearer " + token}
            for token in ("a", "viewer", "b", "both", "local")
        }
        try:
            async with TestClient(TestServer(app)) as client:
                image = BytesIO()
                Image.new("RGB", (3, 5), (19, 73, 151)).save(image, format="PNG")
                uploaded = await client.post(
                    "/api/assets?scope=a", data=image.getvalue(), headers=headers["a"]
                )
                assert uploaded.status == 201, await uploaded.text()
                digest = (await uploaded.json())["digest"]
                created = await client.post(
                    "/api/library",
                    json={
                        "scope": "a",
                        "name": "Private picture",
                        "digest": digest,
                        "mediaType": "image/png",
                    },
                    headers=headers["a"],
                )
                assert created.status == 201, await created.text()
                record = await created.json()
                detail = "/api/library/" + record["id"]
                for token in ("a", "viewer", "both", "local"):
                    listed = await client.get("/api/library?scope=a", headers=headers[token])
                    assert listed.status == 200, await listed.text()
                    assert await listed.json() == {"records": [record | {"project": "default"}]}
                    fetched = await client.get(detail + "?scope=a", headers=headers[token])
                    assert fetched.status == 200, await fetched.text()
                    assert await fetched.json() == record
                for scope in ("a", "absent"):
                    listed = await client.get(
                        "/api/library",
                        params={"scope": scope, "limit": "1", "q": "Private"},
                        headers=headers["b"],
                    )
                    assert listed.status == 200, await listed.text()
                    assert await listed.json() == {"records": []}
                missing = await client.get("/api/library/absent?scope=b", headers=headers["b"])
                assert missing.status == 404
                for path in (
                    detail + "?scope=a",
                    "/api/library/absent?scope=a",
                    detail + "?scope=b",
                ):
                    refused = await client.get(path, headers=headers["b"])
                    assert refused.status == 404, await refused.text()
                    assert await refused.json() == await missing.json()
        finally:
            helper.close()

    run_scenario(scenario())


def test_library_references_require_independently_granted_bytes(tmp_path: Path) -> None:
    async def scenario() -> None:
        capabilities = frozenset({"assets:read", "assets:write"})
        client, library = await _media_client(
            tmp_path,
            authenticator=_Tokens(
                {scope: Principal(scope, {scope: capabilities}) for scope in ("a", "b")}
            ),
        )
        a = {"Authorization": "Bearer a"}
        b = {"Authorization": "Bearer b"}
        try:
            for media_type in (
                "application/x-dinkster-workflow+json",
                "application/octet-stream",
            ):
                private_bytes = ("private " + media_type).encode()
                digest = digest_bytes(private_bytes)
                uploaded = await client.post("/api/assets?scope=a", data=private_bytes, headers=a)
                assert uploaded.status == 201
                body = {"scope": "b", "name": "Document", "digest": digest, "mediaType": media_type}
                before = library.store.query("b")
                refused = await client.post("/api/library", json=body, headers=b)
                assert refused.status == 404, await refused.text()
                missing = await client.post(
                    "/api/library", json=body | {"digest": digest_bytes(b"absent")}, headers=b
                )
                assert missing.status == 404
                assert await missing.json() == await refused.json()
                assert library.store.query("b") == before
                assert not library.store.has_asset_grant("b", digest)

                own_bytes = ("own " + media_type).encode()
                own_digest = digest_bytes(own_bytes)
                uploaded = await client.post("/api/assets?scope=b", data=own_bytes, headers=b)
                assert uploaded.status == 201
                created = await client.post(
                    "/api/library", json=body | {"digest": own_digest}, headers=b
                )
                assert created.status == 201, await created.text()
                record = await created.json()
                path = "/api/library/" + record["id"]
                patch = {"scope": "b", "revision": record["revision"], "digest": digest}
                refused = await client.patch(path, json=patch, headers=b)
                assert refused.status == 404, await refused.text()
                assert await (await client.get(path + "?scope=b", headers=b)).json() == record
                assert not library.store.has_asset_grant("b", digest)

                uploaded = await client.post("/api/assets?scope=b", data=private_bytes, headers=b)
                assert uploaded.status == 201
                updated = await client.patch(path, json=patch, headers=b)
                assert updated.status == 200, await updated.text()
                updated_record = await updated.json()
                assert updated_record["digest"] == digest
                assert updated_record["revision"] == record["revision"] + 1
                created = await client.post("/api/library", json=body, headers=b)
                assert created.status == 201
                for reader in (a, b):
                    fetched = await client.get("/api/assets/" + digest, headers=reader)
                    assert fetched.status == 200
                    assert await fetched.read() == private_bytes
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("document_kind", ("workflow", "workflow value source"))
def test_shared_documents_admit_only_exact_scope_asset_grants(
    tmp_path: Path, document_kind: str
) -> None:
    from copy import deepcopy

    async def scenario() -> None:
        capabilities = frozenset({"assets:read", "assets:write", "sessions:read", "sessions:write"})
        auth = _Tokens(
            {
                "a": Principal("alice", {"a": capabilities}),
                "b": Principal("bob", {"b": capabilities}),
                "both": Principal("both", {"a": capabilities, "b": capabilities}),
                "writer": Principal("writer", {"a": frozenset({"sessions:write"})}),
            }
        )
        client, _library = await _media_client(tmp_path, authenticator=auth, collaboration=True)
        image = BytesIO()
        Image.new("RGBA", (2, 1), (11, 57, 133, 255)).save(image, "PNG")
        data = image.getvalue()
        digest = digest_bytes(data)
        metadata = {"digest": digest_bytes(b"opaque metadata, not an asset reference")}
        empty_workflow = {
            "format": "dinkster-workflow",
            "formatVersion": 1,
            "metadata": metadata,
            "environment": {"packs": {"example": metadata}},
            "graphs": {
                "main": {
                    "nodes": {
                        "source": {
                            "id": "source",
                            "type": "example",
                            "metadata": metadata,
                            "values": {"digest": metadata["digest"]},
                        }
                    }
                }
            },
        }
        workflow = deepcopy(empty_workflow)
        workflow["graphs"]["main"]["nodes"]["source"]["values"].update(
            {"images": [{"nested": {"digest": digest, "name": "image.png"}}]}
        )
        source_workflow = deepcopy(empty_workflow)
        source_workflow["graphs"]["main"]["valueSources"] = {
            "shared": {"value": [{"nested": {"digest": digest, "name": "image.png"}}]}
        }
        cases = (
            ("workflow", "workflow", "workflow-one", workflow, empty_workflow),
            ("workflow value source", "workflow", "workflow-two", source_workflow, empty_workflow),
        )

        def headers(token: str) -> dict[str, str]:
            return {"Authorization": f"Bearer {token}"}

        try:
            upload = await client.post("/api/assets?scope=a", data=data, headers=headers("a"))
            assert upload.status == 201
            for case, kind, identity, document, empty in cases:
                if case != document_kind:
                    continue
                body = {
                    "scope": "b",
                    "documentKind": kind,
                    "documentId": identity,
                    "snapshot": document,
                }
                denied = await client.post(
                    "/api/sessions?scope=a", json=body, headers=headers("both")
                )
                assert denied.status == 404, await denied.text()
                assert await denied.json() == {
                    "error": "not-found",
                    "message": "asset not held here",
                }
                listed = await client.get("/api/sessions?scope=b", headers=headers("b"))
                assert await listed.json() == {"sessions": []}
                no_read = await client.post(
                    "/api/sessions", json={**body, "scope": "a"}, headers=headers("writer")
                )
                assert no_read.status == 403
                accepted = await client.post(
                    "/api/sessions", json={**body, "scope": "a"}, headers=headers("a")
                )
                assert accepted.status == 201, await accepted.text()
                created = await client.post(
                    "/api/sessions", json={**body, "snapshot": empty}, headers=headers("b")
                )
                assert created.status == 201, await created.text()
                session_id = (await created.json())["sessionId"]
                path = f"/api/sessions/{session_id}"
                op = {
                    "protocolVersion": 1,
                    "opId": "media",
                    "actorId": "actor",
                    "baseRevision": 0,
                    "patch": [{"op": "replace", "path": [], "value": document}],
                }
                denied = await client.post(path + "/ops?scope=a", json=op, headers=headers("b"))
                assert denied.status == 404, await denied.text()
                snapshot = await client.get(path + "/snapshot", headers=headers("b"))
                assert await snapshot.json() == {"revision": 0, "document": empty}
                operations = await client.get(path + "/ops?after=0", headers=headers("b"))
                assert (await operations.json())["ops"] == []
                clean_op = deepcopy(op)
                clean_op["patch"][0]["value"] = empty
                clean = await client.post(path + "/ops", json=clean_op, headers=headers("b"))
                assert clean.status == 200, await clean.text()
                # Independently supplied bytes authorize the same reference in B, not A's identity.
                upload = await client.post("/api/assets?scope=b", data=data, headers=headers("b"))
                assert upload.status == 201
                op["baseRevision"] = 1
                op["opId"] = "granted"
                accepted = await client.post(path + "/ops", json=op, headers=headers("b"))
                assert accepted.status == 200, await accepted.text()
                with sqlite3.connect(tmp_path / "library.sqlite") as connection:
                    connection.execute(
                        "DELETE FROM media_grants WHERE scope = ? AND digest = ?",
                        ("b", digest_bytes(data)),
                    )
                op["baseRevision"] = 2
                op["opId"] = "revoked"
                revoked = await client.post(path + "/ops", json=op, headers=headers("b"))
                assert revoked.status == 404, await revoked.text()
                assert await revoked.json() == {
                    "error": "not-found",
                    "message": "asset not held here",
                }
                operations = await client.get(path + "/ops?after=0", headers=headers("b"))
                assert [item["revision"] for item in (await operations.json())["ops"]] == [1, 2]
                upload = await client.post("/api/assets?scope=b", data=data, headers=headers("b"))
                assert upload.status == 201
                regranted = await client.post(path + "/ops", json=op, headers=headers("b"))
                assert regranted.status == 200, await regranted.text()
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("limited", (False, True))
def test_latent_ingest_is_classified_scoped_and_idempotent(tmp_path: Path, limited: bool) -> None:
    async def scenario() -> None:
        client, library = await _media_client(
            tmp_path, upload_limits={"data/latent": len(_latent()) - 1} if limited else None
        )
        path = "/api/assets/latent?scope=local&name=sample.png"
        try:
            first = await client.post(
                path,
                data=_latent(),
                headers={"Content-Type": "application/octet-stream"},
            )
            digest = digest_bytes(_latent())
            if limited:
                assert first.status == 413
                assert library.vault.digests() == []
                return
            assert first.status == 201, await first.text()
            assert await first.json() == {
                "asset": {
                    "digest": digest,
                    "name": "sample.png",
                    "size": len(_latent()),
                    "mediaType": "application/x-comfy-latent",
                    "virtualPath": "",
                },
                "kind": "data/latent",
            }
            repeated = await client.post(
                path,
                data=_latent(),
                headers={"Content-Type": "application/x-comfy-latent"},
            )
            assert repeated.status == 200
            assert library.vault.resolve(digest) is not None
            assert library.store.media_grant("local", digest, "data/latent") is not None
            metadata = await client.get(f"/api/assets/{digest}/metadata")
            assert metadata.status == 200
            assert (await metadata.json())["metadata"]["latent"] == {
                "profile": "comfyui-single",
                "streams": [{"name": "latent_tensor", "dtype": "F32", "shape": [1]}],
                "vaeHint": "",
            }
        finally:
            await client.close()

    run_scenario(scenario())


def test_latent_ingest_refuses_malformed_and_cleans_startup_orphan(tmp_path: Path) -> None:
    async def scenario() -> None:
        vault = tmp_path / "vault"
        vault.mkdir()
        orphan = vault / ".latent-upload-orphan"
        orphan.write_bytes(b"partial")
        client, library = await _media_client(tmp_path)
        try:
            assert not orphan.exists()
            response = await client.post(
                "/api/assets/latent?scope=local&name=bad.latent",
                data=b"not safetensors",
                headers={"Content-Type": "application/x-comfy-latent"},
            )
            assert response.status == 415
            assert library.vault.digests() == []
            assert not list(vault.glob(".latent-upload-*"))
        finally:
            await client.close()

    run_scenario(scenario())


def test_latent_ingest_normalizes_integer_digit_limit_to_invalid_input(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, library = await _media_client(tmp_path)
        raw = b'{"value":' + b"9" * 5000 + b"}"
        raw += b" " * (-len(raw) % 8)
        payload = struct.pack("<Q", len(raw)) + raw
        try:
            response = await client.post(
                "/api/assets/latent?scope=local&name=bad-number.latent",
                data=payload,
                headers={"Content-Type": "application/x-comfy-latent"},
            )
            assert response.status == 415
            assert (await response.json())["error"] == "asset-media-invalid-latent"
            assert library.vault.digests() == []
            assert library.latent_reserved_bytes == [0]
            assert not list(library.vault.root.glob(".latent-upload-*"))
        finally:
            await client.close()

    run_scenario(scenario())


def test_latent_ingest_requires_auth_scope_and_admission_capacity(tmp_path: Path) -> None:
    async def scenario() -> None:
        auth = _Tokens(
            {
                "none": Principal("none", {"a": frozenset()}),
                "a": Principal("alice", {"a": frozenset({"assets:write"})}),
            }
        )
        client, library = await _media_client(tmp_path, authenticator=auth)
        path = "/api/assets/latent?scope=a&name=sample.latent"
        try:
            missing = await client.post(path, data=_latent())
            assert missing.status == 401
            denied = await client.post(
                path,
                data=_latent(),
                headers={"Authorization": "Bearer none"},
            )
            assert denied.status == 403
            wrong_scope = await client.post(
                "/api/assets/latent?scope=b&name=sample.latent",
                data=_latent(),
                headers={"Authorization": "Bearer a"},
            )
            assert wrong_scope.status == 403

            await library.latent_ingest_slots.acquire()
            await library.latent_ingest_slots.acquire()
            try:
                busy = await client.post(
                    path,
                    data=_latent(),
                    headers={"Authorization": "Bearer a"},
                )
                assert busy.status == 429
                assert library.latent_reserved_bytes == [0]
            finally:
                library.latent_ingest_slots.release()
                library.latent_ingest_slots.release()
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("free_bytes", "expected_status"),
    [(1024**3 + 2 * len(_latent()) - 1, 507), (1024**3 + 2 * len(_latent()), 201)],
)
def test_latent_ingest_preserves_filesystem_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free_bytes: int, expected_status: int
) -> None:
    monkeypatch.setattr(
        "dinkster_server.library.shutil.disk_usage",
        lambda _path: SimpleNamespace(free=free_bytes),
    )

    async def scenario() -> None:
        client, library = await _media_client(tmp_path)
        try:
            response = await client.post(
                "/api/assets/latent?scope=local&name=sample.latent",
                data=_latent(),
            )
            assert response.status == expected_status
            assert library.latent_reserved_bytes == [0]
            assert library.vault.digests() == (
                [] if expected_status == 507 else [digest_bytes(_latent())]
            )
        finally:
            await client.close()

    run_scenario(scenario())


def test_latent_grant_failure_rolls_back_new_bytes_and_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        client, library = await _media_client(tmp_path)

        def fail(_grant: MediaGrant) -> tuple[MediaGrant, bool]:
            raise sqlite3.OperationalError("injected grant failure")

        monkeypatch.setattr(library.store, "grant_latent_result", fail)
        try:
            response = await client.post(
                "/api/assets/latent?scope=local&name=sample.latent",
                data=_latent(),
                headers={"Content-Type": "application/x-comfy-latent"},
            )
            assert response.status == 503
            digest = digest_bytes(_latent())
            assert library.vault.resolve(digest) is None
            assert library.store.media_grant("local", digest, "data/latent") is None
            assert library.latent_reserved_bytes == [0]
            assert list(library.vault.root.glob(".latent-upload-*")) == []
            await asyncio.wait_for(library.latent_ingest_slots.acquire(), timeout=1)
            await asyncio.wait_for(library.latent_ingest_slots.acquire(), timeout=1)
            library.latent_ingest_slots.release()
            library.latent_ingest_slots.release()
        finally:
            await client.close()

    run_scenario(scenario())


def test_media_ingest_concurrent_same_scope_has_one_creator(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, _library = await _media_client(tmp_path)
        try:
            path = _media_path("local", "media/image", "same.png")

            async def upload() -> int:
                response = await client.post(path, data=_png(), headers=_media_headers("image/png"))
                return response.status

            assert sorted(await asyncio.gather(upload(), upload())) == [200, 201]
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize(("data", "facts"), MEDIA_CASES)
def test_media_ingest_accepts_every_canonical_format(
    tmp_path: Path, data: bytes, facts: MediaClassification
) -> None:
    async def scenario() -> None:
        client, _library = await _media_client(tmp_path)
        try:
            response = await client.post(
                _media_path("local", facts.kind, f"sample.{facts.extension}"),
                data=data,
                headers=_media_headers(facts.media_type),
            )
            assert response.status == 201, await response.text()
            body = await response.json()
            assert body["kind"] == facts.kind
            assert body["asset"]["mediaType"] == facts.media_type
            assert body["asset"]["digest"] == digest_bytes(data)
            assert body["asset"]["size"] == len(data)
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    ("container", "codec", "mime", "extension"),
    [
        ("matroska", "ffv1", "video/x-matroska", "mkv"),
        ("matroska", "ffv1", "video/matroska", "mkv"),
        ("mpegts", "libx264", "video/mp2t", "mts"),
        ("mp4", "libx264", "video/mp4", "mp4"),
        ("webm", "libvpx", "video/webm", "webm"),
    ],
)
def test_chosen_video_has_facts_and_browser_pictures_without_execution(
    tmp_path: Path, container: str, codec: str, mime: str, extension: str
) -> None:
    import av
    import numpy as np

    source = BytesIO()
    with av.open(source, mode="w", format=container) as output:
        stream = cast(av.VideoStream, output.add_stream(codec, rate=6))
        stream.width, stream.height = 96, 64
        stream.pix_fmt = "yuv420p"
        for color in ((220, 20, 10), (20, 210, 30), (10, 30, 220)):
            pixels = np.full((64, 96, 3), color, dtype=np.uint8)
            pixels[:, :24] = (30, 30, 30)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    data = source.getvalue()
    if container == "webm":
        # Grow only the EBML header; Segment-relative seek offsets stay valid.
        assert 0x80 <= data[4] < 0xFE
        header_end = 5 + (data[4] & 0x7F)
        header = data[5:header_end].replace(
            _element(b"B\x82", b"webm"), _element(b"B\x82", b"webm\x00"), 1
        )
        assert len(header) == header_end - 4
        data = _element(b"\x1aE\xdf\xa3", header) + data[header_end:]

    async def scenario() -> None:
        client, library = await _media_client(tmp_path)
        try:
            response = await client.post(
                _media_path("local", "media/video", f"chosen.{extension}"),
                data=data,
                headers=_media_headers(mime),
            )
            assert response.status == 201, await response.text()
            asset = (await response.json())["asset"]
            digest = asset["digest"]
            stale = library.vault.root / "metadata" / "v3" / digest[7:9] / f"{digest[7:]}.json"
            stale.parent.mkdir(parents=True, exist_ok=True)
            stale.write_text('{"format":"unknown"}')
            metadata = await client.get(f"/api/assets/{digest}/metadata")
            facts = (await metadata.json())["metadata"]["facts"]
            assert (facts["frames"], facts["width"], facts["height"], facts["fps"]) == (
                3,
                96,
                64,
                6,
            )
            for index, channel in ((0, 0), (2, 2)):
                picture = await client.get(f"/api/assets/{digest}/video?frame={index}")
                assert picture.status == 200, await picture.text() if picture.status != 200 else ""
                with Image.open(BytesIO(await picture.read())) as image:
                    pixel = cast(tuple[int, int, int], image.convert("RGB").getpixel((48, 32)))
                    assert pixel[channel] > 180
                    assert all(value < 60 for at, value in enumerate(pixel) if at != channel)
            for selector, offset, expected in (("0", 1, 1), ("2", 1, 2), ("0.2s", -1, 0)):
                picture = await client.get(
                    f"/api/assets/{digest}/video", params={"frame": selector, "offset": offset}
                )
                assert picture.status == 200, await picture.text() if picture.status != 200 else ""
                assert int(picture.headers["X-Dinkster-Frame-Index"]) == expected
                with Image.open(BytesIO(await picture.read())) as image:
                    pixel = cast(tuple[int, int, int], image.convert("RGB").getpixel((48, 32)))
                    assert pixel[expected] > 180
                    assert all(value < 60 for at, value in enumerate(pixel) if at != expected)
            for parameters in ({"offset": "1"}, {"frame": "3", "offset": "-1"}):
                invalid = await client.get(f"/api/assets/{digest}/video", params=parameters)
                assert invalid.status == 400
            playback = await client.get(f"/api/assets/{digest}/video")
            assert playback.status == 200
            assert playback.content_type == "video/mp4"
            with av.open(BytesIO(await playback.read()), mode="r") as video:
                frames = list(video.decode(video=0))
                assert len(frames) == 3
                assert frames[-1].to_ndarray(format="rgb24")[32, 48, 2] > 180
            edits = [
                {"crop": {"x": 24, "y": 16, "width": 48, "height": 32}},
                {"trim": {"start_time": 1 / 6, "duration": 2 / 6}},
            ]
            edited = await client.get(
                f"/api/assets/{digest}/video", params={"edits": json.dumps(edits)}
            )
            assert edited.status == 200
            assert edited.content_type == "video/mp4"
            assert edited.headers["ETag"] != playback.headers["ETag"]
            fragments = []
            for _ in range(2):
                streamed = await client.get(
                    f"/api/assets/{digest}/video",
                    params={"edits": json.dumps(edits)},
                    headers={"Accept": "video/mp4;profile=fragmented"},
                )
                assert streamed.headers["Content-Type"] == "video/mp4;profile=fragmented"
                fragments.append(await streamed.read())
            assert fragments[0] == fragments[1]
            assert b"moof" in fragments[0] and fragments[0].endswith(b"\x00\x00\x00\x08free")
            with av.open(BytesIO(fragments[0]), mode="r") as video:
                green, blue = video.decode(video=0)
                assert green.to_ndarray(format="rgb24")[8, 8, 1] > 180
                assert blue.to_ndarray(format="rgb24")[8, 8, 2] > 180
            with av.open(BytesIO(await edited.read()), mode="r") as video:
                frames = list(video.decode(video=0))
                assert len(frames) == 2
                assert (frames[0].width, frames[0].height) == (48, 32)
                for frame, channel in zip(frames, (1, 2), strict=True):
                    pixel = frame.to_ndarray(format="rgb24")[8, 8]
                    assert pixel[channel] > 180
                    assert all(value < 60 for at, value in enumerate(pixel) if at != channel)
            sampled = await client.get(
                f"/api/assets/{digest}/video",
                params={
                    "edits": json.dumps([{"frames": {"pick": {"kind": "every-nth", "nth": 2}}}])
                },
            )
            assert sampled.status == 200
            assert sampled.headers["ETag"] not in (edited.headers["ETag"], playback.headers["ETag"])
            with av.open(BytesIO(await sampled.read()), mode="r") as video:
                frames = list(video.decode(video=0))
                assert len(frames) == 2
                # The MP4 encoder quantizes presentation times to its stream ticks.
                assert frames[1].time_base is not None
                assert frames[0].pts == 0
                assert frames[1].pts == round(Fraction(1, 3) / frames[1].time_base)
                assert frames[0].to_ndarray(format="rgb24")[32, 48, 0] > 180
                assert frames[1].to_ndarray(format="rgb24")[32, 48, 2] > 180
            cached = await client.get(
                f"/api/assets/{digest}/video",
                params={"edits": json.dumps(edits)},
                headers={"If-None-Match": edited.headers["ETag"]},
            )
            assert cached.status == 304
            for invalid_edits in ({}, [{"concat": {}}], [{"crop": {}, "trim": {}}], [None]):
                invalid = await client.get(
                    f"/api/assets/{digest}/video", params={"edits": json.dumps(invalid_edits)}
                )
                assert invalid.status == 400
            for index in (-1, 3, 2**53):
                invalid = await client.get(f"/api/assets/{digest}/video?frame={index}")
                assert invalid.status == 400
        finally:
            await client.close()

    run_scenario(scenario())


def test_edited_stream_offers_only_finished_authorized_playback(tmp_path: Path) -> None:
    from tests.test_video_runtime import _source

    async def scenario() -> None:
        auth = _Tokens(
            {"owner": Principal("alice", {"a": frozenset({"assets:read", "assets:write"})})}
        )
        client, _ = await _media_client(tmp_path, authenticator=auth)
        try:
            uploaded = await client.post(
                _media_path("a", "media/video", "movie.mp4"),
                data=_source(),
                headers=_media_headers("video/mp4", "owner"),
            )
            digest = (await uploaded.json())["asset"]["digest"]
            path = f"/api/assets/{digest}/video"
            params = {"scope": "a", "edits": json.dumps([{"trim": {"duration": 1}}])}
            headers = {
                "Authorization": "Bearer owner",
                "Accept": "video/mp4;profile=fragmented",
                "Prefer": "indexed-video",
                "Range": "bytes=0-",
            }
            cold = await client.get(path, params=params, headers=headers)
            assert cold.status == 200 and b"moof" in await cold.read()
            warm = await client.get(path, params=params, headers=headers)
            assert warm.status == 204
            params["playback"] = warm.headers["X-Dinkster-Playback"]
            native = {"Authorization": "Bearer owner", "Range": "bytes=0-63"}
            partial = await client.get(path, params=params, headers=native)
            assert partial.status == 206 and b"moov" in await partial.read()
            stale = await client.get(
                path, params={**params, "edits": '[{"trim":{"duration":2}}]'}, headers=native
            )
            assert stale.status == 410
            auth.principals.clear()
            denied = await client.get(path, params=params, headers=native)
            assert denied.status == 401 and "Content-Range" not in denied.headers
        finally:
            await client.close()

    run_scenario(scenario())


def test_small_player_reuses_only_a_complete_smaller_saved_file(tmp_path: Path) -> None:
    from tests.test_video_runtime import _source

    async def scenario() -> None:
        client, library = await _media_client(tmp_path)
        try:
            data = _source() + _box(b"free", bytes(8192))
            uploaded = await client.post(
                _media_path("local", "media/video", "movie.mp4"),
                data=data,
                headers=_media_headers("video/mp4"),
            )
            digest = (await uploaded.json())["asset"]["digest"]
            original = f"/api/assets/{digest}"
            path = original + "/video"
            probe = path + "?playback=smaller"
            miss = await client.get(probe)
            assert miss.status == 204 and "X-Dinkster-Playback" not in miss.headers
            assert not list((library.vault.root / "video-renditions").rglob("preview"))
            cached = await (await client.get(path)).read()
            async with library.video_rendition_slots, library.video_rendition_slots:
                busy = await asyncio.wait_for(client.get(probe), timeout=5)
                assert busy.status == 204 and "X-Dinkster-Playback" not in busy.headers
                assert busy.headers["Cache-Control"] == "no-store"
            offer = await client.get(probe)
            playback = offer.headers["X-Dinkster-Playback"]
            assert await (await client.get(path, params={"playback": playback})).read() == cached
            assert len(cached) < len(data) and await (await client.get(original)).read() == data
        finally:
            await client.close()

    run_scenario(scenario())


def test_completed_video_ranges_require_live_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library import previews
    from dinkster_values.registry import Rendition

    cached = Rendition("preview", "video/mp4", b"cached video")
    monkeypatch.setattr(previews, "file_video_rendition", lambda *args, **kwargs: cached)

    async def scenario() -> None:
        owner = Principal("alice", {"a": frozenset({"assets:read", "assets:write"})})
        auth = _Tokens({"owner": owner})
        client, _ = await _media_client(tmp_path, authenticator=auth)
        try:
            uploaded = await client.post(
                _media_path("a", "media/video", "movie.mp4"),
                data=_mp4(),
                headers=_media_headers("video/mp4", "owner"),
            )
            digest = (await uploaded.json())["asset"]["digest"]
            path = f"/api/assets/{digest}/video"
            params = {"scope": "a", "edits": json.dumps([{"trim": {"duration": 1}}])}
            for mime in ("video/mp4", "video/mp4;profile=fragmented"):
                auth.principals["owner"] = owner
                headers = {"Authorization": "Bearer owner", "Accept": mime}
                full = await client.get(path, params=params, headers=headers)
                data = await full.read()
                assert full.status == 200 and data.startswith(cached.data)
                assert full.headers["Accept-Ranges"] == "bytes"
                headers["Range"] = "bytes=-9"
                partial = await client.get(path, params=params, headers=headers)
                assert partial.status == 206 and await partial.read() == data[-9:]
                assert partial.headers["Content-Type"] == mime
                assert partial.headers["Cache-Control"] == "no-store"
                assert (
                    partial.headers["Content-Range"]
                    == f"bytes {len(data) - 9}-{len(data) - 1}/{len(data)}"
                )
                headers["Range"] = f"bytes={len(data)}-"
                invalid = await client.get(path, params=params, headers=headers)
                assert invalid.status == 416
                assert invalid.headers["Content-Range"] == f"bytes */{len(data)}"
                del auth.principals["owner"]
                denied = await client.get(path, params=params, headers=headers)
                assert denied.status == 401 and "Content-Range" not in denied.headers
        finally:
            await client.close()

    run_scenario(scenario())


def test_edited_video_readers_share_progress_before_encoding_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_library import previews
    from dinkster_values.registry import Rendition

    release = threading.Event()
    calls = 0

    def render(*args: object, emit: Callable[[bytes], None], **kwargs: object) -> Rendition:
        nonlocal calls
        calls += 1
        emit(b"first")
        assert release.wait(10)
        emit(b"last")
        return Rendition("preview", "video/mp4", b"firstlast")

    monkeypatch.setattr(previews, "file_video_rendition", render)

    async def scenario() -> None:
        client, _ = await _media_client(tmp_path)
        try:
            uploaded = await client.post(
                _media_path("local", "media/video", "movie.mp4"),
                data=_mp4(),
                headers=_media_headers("video/mp4"),
            )
            digest = (await uploaded.json())["asset"]["digest"]
            async with asyncio.timeout(5):
                readers = [
                    await client.get(
                        f"/api/assets/{digest}/video",
                        params={"edits": json.dumps([{"frames": {"frame_count": 2}}])},
                        headers={"Accept": "video/mp4;profile=fragmented", "Range": "bytes=0-"},
                    )
                    for _ in range(2)
                ]
                for reader in readers:
                    assert await reader.content.readexactly(5) == b"first"
                readers[0].close()
                release.set()
                assert (await readers[1].content.read()).startswith(b"last")
                assert calls == 1
        finally:
            release.set()
            await client.close()

    run_scenario(scenario())


def test_video_frame_completion_rechecks_each_readers_grant(tmp_path, monkeypatch):
    from dinkster_server import library as server_library
    from dinkster_values.registry import Rendition

    from tests.test_video_runtime import _source

    completed, release = threading.Barrier(3), threading.Event()

    async def hold_completion(*args, **kwargs):
        result = await read_media(*args, **kwargs)
        if isinstance(result, Rendition) and result.kind == "frame":
            await asyncio.to_thread(completed.wait, 10)
            assert await asyncio.to_thread(release.wait, 10)
        return result

    monkeypatch.setattr(server_library, "read_media", hold_completion)

    async def scenario():
        principal = Principal(
            "both", {scope: frozenset({"assets:read", "assets:write"}) for scope in ("a", "b")}
        )
        client, library = await _media_client(tmp_path, authenticator=_Tokens({"both": principal}))
        requests = []
        try:
            data = _source()
            digest = digest_bytes(data)
            for scope in ("a", "b"):
                response = await client.post(
                    _media_path(scope, "media/video", "movie.mp4"),
                    data=data,
                    headers=_media_headers("video/mp4", "both"),
                )
                assert response.status == 201, await response.text()
            for scope in ("a", "b"):
                requests.append(
                    asyncio.ensure_future(
                        client.get(
                            f"/api/assets/{digest}/video",
                            params={"scope": scope, "frame": "1"},
                            headers={"Authorization": "Bearer both"},
                        )
                    )
                )
            await asyncio.to_thread(completed.wait, 10)
            with sqlite3.connect(tmp_path / "library.sqlite") as connection:
                connection.execute(
                    "DELETE FROM media_grants WHERE scope = ? AND digest = ?", ("b", digest)
                )
            assert library.asset_access("b", digest) == "denied"
            release.set()
            allowed, refused = await asyncio.gather(*requests)
            assert allowed.status == 200 and (await allowed.read()).startswith(b"\x89PNG")
            assert refused.status == 404 and not (await refused.read()).startswith(b"\x89PNG")
        finally:
            release.set()
            await asyncio.gather(*requests, return_exceptions=True)
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("mixed", [False, True])
def test_pending_video_readers_share_asset_value_admission(tmp_path, monkeypatch, mixed):
    import numpy as np
    from dinkster_assets import register_video_value_type
    from dinkster_server import app as server_app
    from dinkster_server import library as server_library
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_video_runtime import assemble_video

    from tests.test_video_runtime import _source

    async def scenario():
        client, _library = await _media_client(tmp_path)
        release, full, departed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        replaced = asyncio.Event()
        entered = 0

        async def held_read(request, pending, key, render, **kwargs):
            nonlocal entered
            entered += 1
            if entered == 8:
                full.set()
            if entered == 9:
                replaced.set()

            async def held_render():
                await release.wait()
                return await render()

            try:
                return await read_media(request, pending, key, held_render, **kwargs)
            finally:
                departed.set()

        monkeypatch.setattr(server_app, "read_media", held_read)
        monkeypatch.setattr(server_library, "read_media", held_read)
        tasks = []
        try:
            response = await client.post(
                _media_path("local", "media/video", "movie.mp4"),
                data=_source(),
                headers=_media_headers("video/mp4"),
            )
            assert response.status == 201, await response.text()
            digest = (await response.json())["asset"]["digest"]
            state = cast(TestServer, client.server).app[server_app.STATE_KEY]
            register_video_value_type(state.engine.registry, VIDEO_TYPE)
            value = state.engine.registry.wrap(
                VIDEO_TYPE, assemble_video(np.full((2, 16, 32, 3), 173, np.uint8), fps=30)
            )
            job = SimpleNamespace(
                scope="local",
                run_id="retained-video",
                result_offers={},
                result=SimpleNamespace(outputs={"source": {"video": value}}),
            )
            monkeypatch.setattr(state.queue, "get", lambda *_: job)

            def read(index):
                if mixed and index % 2:
                    return client.get(
                        "/api/values",
                        params={
                            "clientId": "c",
                            "jobId": "j",
                            "nodeId": "source",
                            "outputId": "video",
                            "rendition": "frame",
                            "frame": "1",
                        },
                    )
                return client.get(f"/api/assets/{digest}/video", params={"frame": "1"})

            tasks = [asyncio.ensure_future(read(index)) for index in range(8)]
            async with asyncio.timeout(10):
                await full.wait()
            # Aliases consume reader capacity, not additional producer slots.
            async with asyncio.timeout(10):
                excess = await asyncio.gather(*(read(index) for index in range(8, 16)))
            assert [response.status for response in excess] == (
                [422, 404] * 4 if mixed else [422] * 8
            )
            for response in excess:
                assert not (await response.read()).startswith(b"\x89PNG")
            tasks[0].cancel()
            await asyncio.gather(tasks[0], return_exceptions=True)
            async with asyncio.timeout(10):
                await departed.wait()
            tasks.append(asyncio.ensure_future(read(16)))
            async with asyncio.timeout(10):
                await replaced.wait()
            release.set()
            responses = await asyncio.gather(*tasks[1:])
            bodies = [await response.read() for response in responses]
            assert all(response.status == 200 for response in responses)
            assert all(body.startswith(b"\x89PNG") for body in bodies)
            assert len(set(bodies)) == (2 if mixed else 1)
            # Refused aliases never poison the completed shared or cached PNG.
            state.inspection.pause()
            refused = await read(0)
            assert refused.status == 422
            state.inspection.resume()
            recovered = await read(0)
            assert recovered.status == 200 and await recovered.read() == bodies[-1]
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("with_library", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_video_value_completion_rechecks_job_permission(
    tmp_path, monkeypatch, with_library, cached
):
    import numpy as np
    from dinkster_assets import register_video_value_type
    from dinkster_server import app as server_app
    from dinkster_server.auth import PRINCIPAL_PERMISSIONS_KEY
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_video_runtime import assemble_video

    async def scenario():
        principal = Principal("reader", {"local": frozenset({"jobs:read"})}, kind="agent")
        tokens = _Tokens({"reader": principal})
        if with_library:
            client, _ = await _media_client(tmp_path, authenticator=tokens)
        else:
            client = TestClient(
                TestServer(create_app(_media_engine, _MEDIA_SCHEMAS, authenticator=tokens))
            )
            await client.start_server()
        try:
            app = cast(TestServer, client.server).app
            state = app[server_app.STATE_KEY]
            register_video_value_type(state.engine.registry, VIDEO_TYPE)
            value = state.engine.registry.wrap(
                VIDEO_TYPE, assemble_video(np.full((2, 16, 32, 3), 173, np.uint8), fps=30)
            )
            job = SimpleNamespace(
                scope="local",
                run_id="retained-video",
                result_offers={},
                result=SimpleNamespace(outputs={"source": {"video": value}}),
            )
            monkeypatch.setattr(state.queue, "get", lambda *_: job)
            params = {
                "clientId": "c",
                "jobId": "j",
                "nodeId": "source",
                "outputId": "video",
                "rendition": "frame",
                "frame": "1",
            }
            headers = {"Authorization": "Bearer reader"}
            if cached:
                response = await client.get("/api/values", params=params, headers=headers)
                assert response.status == 200 and (await response.read()).startswith(b"\x89PNG")
                original = state.cached_rendition

                def revoke_after_lookup(*args):
                    result = original(*args)
                    assert result is not None
                    app[PRINCIPAL_PERMISSIONS_KEY].update("reader", {"read": False})
                    return result

                monkeypatch.setattr(state, "cached_rendition", revoke_after_lookup)
            else:

                async def revoke_after_render(*args, **kwargs):
                    result = await read_media(*args, **kwargs)
                    app[PRINCIPAL_PERMISSIONS_KEY].update("reader", {"read": False})
                    return result

                monkeypatch.setattr(server_app, "read_media", revoke_after_render)
            response = await client.get("/api/values", params=params, headers=headers)
            assert response.status == 404
            assert (await response.json())["reason"] == "unknown-job"
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("with_library", [False, True])
def test_video_value_handler_cancellation_settles_shared_source_reads(
    tmp_path, monkeypatch, with_library
):
    import numpy as np
    from dinkster_assets import register_video_value_type
    from dinkster_server import app as server_app
    from dinkster_server.library import run_owned_thread
    from dinkster_server.routes import execution
    from dinkster_values.builtin_types import VIDEO_TYPE
    from dinkster_values.media_work import check_media_work
    from dinkster_video_runtime import assemble_video

    started, cleaning, release = threading.Event(), threading.Event(), threading.Event()

    def render():
        started.set()
        try:
            while not release.wait(0.01):
                check_media_work()
        finally:
            cleaning.set()
            assert release.wait(10)

    async def slow_read(request, pending, key, _produce, **kwargs):
        return await read_media(request, pending, key, lambda: run_owned_thread(render), **kwargs)

    monkeypatch.setattr(server_app, "read_media", slow_read)

    async def scenario():
        if with_library:
            client, _ = await _media_client(tmp_path)
        else:
            client = TestClient(TestServer(create_app(_media_engine, _MEDIA_SCHEMAS)))
            await client.start_server()
        handlers = []
        requests = []
        original_handler = server_app.handle_value

        async def capture(request, **kwargs):
            handlers.append(asyncio.current_task())
            return await original_handler(request, **kwargs)

        monkeypatch.setattr(execution, "handle_value", capture)
        try:
            state = cast(TestServer, client.server).app[server_app.STATE_KEY]
            register_video_value_type(state.engine.registry, VIDEO_TYPE)
            value = state.engine.registry.wrap(
                VIDEO_TYPE, assemble_video(np.full((2, 16, 32, 3), 173, np.uint8), fps=30)
            )
            job = SimpleNamespace(
                scope="local",
                run_id="retained-video",
                result_offers={},
                result=SimpleNamespace(outputs={"source": {"video": value}}),
            )
            monkeypatch.setattr(state.queue, "get", lambda *_: job)
            requests.append(
                asyncio.ensure_future(
                    client.get(
                        "/api/values",
                        params={
                            "clientId": "c",
                            "jobId": "j",
                            "nodeId": "source",
                            "outputId": "video",
                            "rendition": "frame",
                            "frame": "1",
                        },
                    )
                )
            )
            assert await asyncio.to_thread(started.wait, 5)
            handler = handlers[0]
            handler.cancel()
            assert await asyncio.to_thread(cleaning.wait, 5)
            # A second cancellation must not return borrowed storage while the
            # offloaded read still owns it, even with a live HTTP connection.
            handler.cancel()
            await asyncio.sleep(0)
            assert not handler.done()
            release.set()
            await asyncio.gather(handler, return_exceptions=True)
            assert handler.cancelled() and not state.media_reads
        finally:
            release.set()
            for pending in requests:
                pending.cancel()
            await asyncio.gather(*requests, return_exceptions=True)
            await client.close()

    run_scenario(scenario())


def test_chosen_video_frame_timing_survives_edits_and_cached_reads(tmp_path: Path) -> None:
    import av
    import numpy as np

    source = BytesIO()
    ticks = (0, 80, 310, 360, 920)
    colors = ((230, 20, 40), (20, 210, 60), (30, 50, 240), (220, 190, 10), (160, 30, 180))
    with av.open(source, mode="w", format="matroska") as output:
        stream = cast(av.VideoStream, output.add_stream("ffv1", rate=25))
        stream.width, stream.height, stream.pix_fmt = 1152, 64, "bgr0"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for tick, color in zip(ticks, colors, strict=True):
            frame = av.VideoFrame.from_ndarray(np.full((64, 1152, 3), color, np.uint8), "rgb24")
            frame.pts, frame.time_base = tick, Fraction(1, 1000)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

    async def scenario() -> None:
        client, _library = await _media_client(tmp_path)
        try:
            uploaded = await client.post(
                _media_path("local", "media/video", "irregular.mkv"),
                data=source.getvalue(),
                headers=_media_headers("video/x-matroska"),
            )
            assert uploaded.status == 201, await uploaded.text()
            digest = (await uploaded.json())["asset"]["digest"]
            url = f"/api/assets/{digest}/video"
            edits = [{"trim": {"start_time": 0.08, "duration": 0.5}}]
            for selector, operations, index, timestamp, color in (
                ("2", [], 2, 0.31, colors[2]),
                ("0.079s", [], 0, 0.0, colors[0]),
                ("0.08s", [], 1, 0.08, colors[1]),
                ("1", edits, 1, 0.23, colors[2]),
                ("0.279s", edits, 1, 0.23, colors[2]),
                ("0.28s", edits, 2, 0.28, colors[3]),
            ):
                params = {"frame": selector, "edits": json.dumps(operations)}
                for _ in range(2):
                    response = await client.get(url, params=params)
                    assert response.status == 200, (
                        await response.text() if response.status != 200 else ""
                    )
                    assert response.headers["X-Dinkster-Frame-Index"] == str(index)
                    assert float(response.headers["X-Dinkster-Frame-Time"]) == timestamp
                    with Image.open(BytesIO(await response.read())) as image:
                        assert image.width == 1024
                        assert image.getpixel((48, 32)) == color
                    inspected = await client.get(
                        url,
                        params={**params, "quality": "source"},
                        headers={"If-None-Match": response.headers["ETag"]},
                    )
                    assert inspected.status == 200
                    assert inspected.headers["ETag"] != response.headers["ETag"]
                    assert inspected.headers["X-Dinkster-Frame-Index"] == str(index)
                    assert float(inspected.headers["X-Dinkster-Frame-Time"]) == timestamp
                    with Image.open(BytesIO(await inspected.read())) as image:
                        assert image.size == (1152, 64)
                        assert image.getpixel((1151, 63)) == color
                    cached = await client.get(
                        url, params=params, headers={"If-None-Match": response.headers["ETag"]}
                    )
                    assert cached.status == 304
                    assert float(cached.headers["X-Dinkster-Frame-Time"]) == timestamp
        finally:
            await client.close()

    run_scenario(scenario())


def test_audio_m4a_upload_rejects_descriptor_free_track(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, library = await _media_client(tmp_path)
        try:
            response = await client.post(
                _media_path("local", "media/audio", "empty.m4a"),
                data=_mp4(_audio_mp4_track(descriptor=b"")),
                headers=_media_headers("audio/mp4"),
            )
            assert response.status == 415, await response.text()
            assert (await response.json())["error"] == "asset-media-unsupported-media"
            assert library.vault.digests() == []
        finally:
            await client.close()

    run_scenario(scenario())


def test_media_ingest_validation_refuses_without_publication(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, library = await _media_client(tmp_path)
        good_path = _media_path("local", "media/image", "safe name.png")
        gif = BytesIO()
        Image.new("RGB", (32, 32), "red").save(gif, format="GIF")
        # Keep framing intact but replace the first LZW codes with invalid references.
        damaged = bytearray(gif.getvalue())
        start = damaged.index(b"\x2c") + 12
        damaged[start : start + 4] = b"\xff" * 4
        cases = (
            ("/api/assets/media?kind=media/image&name=x.png", _png(), "image/png", 400),
            (
                _media_path("local", "model/checkpoint", "x.png"),
                _png(),
                "image/png",
                400,
            ),
            (_media_path("local", "media/image", "../x.png"), _png(), "image/png", 400),
            (_media_path("local", "media/image", "x/y.png"), _png(), "image/png", 400),
            (_media_path("local", "media/image", "x\\y.png"), _png(), "image/png", 400),
            (_media_path("local", "media/image", "x" * 256), _png(), "image/png", 400),
            (good_path, b"", "image/png", 400),
            (good_path, b"not media", "image/png", 415),
            (good_path, bytes(damaged), "image/gif", 415),
            (good_path, _png(), "application/octet-stream", 415),
            (good_path, _png(), "video/mp4", 409),
            (_media_path("local", "media/video", "x.png"), _png(), "image/png", 409),
        )
        try:
            for path, data, media_type, status in cases:
                response = await client.post(path, data=data, headers=_media_headers(media_type))
                assert response.status == status, (path, await response.text())
                body = await response.json()
                assert set(body) == {"error", "message"}
                assert body["error"].startswith("asset-media-")
            assert library.vault.digests() == []
            assert library.store.media_grant("local", digest_bytes(_png()), "media/image") is None
        finally:
            await client.close()

    run_scenario(scenario())


def test_media_ingest_digest_and_exact_byte_limits(tmp_path: Path) -> None:
    base = _jpeg()
    limit = len(base) + 2
    bodies = (
        base,
        base[:-2] + b"\x00" + base[-2:],
        base[:-2] + b"\x00\x00" + base[-2:],
        base[:-2] + b"\x00\x00\x00" + base[-2:],
    )
    assert [len(data) for data in bodies[1:]] == [limit - 1, limit, limit + 1]

    async def chunks(data: bytes) -> AsyncIterator[bytes]:
        yield data[:5]
        await asyncio.sleep(0)
        yield data[5:]

    async def scenario() -> None:
        for index, data in enumerate(bodies[1:]):
            case_root = tmp_path / str(index)
            client, library = await _media_client(
                case_root, upload_limit=limit + 100, upload_limits={"media/image": limit}
            )
            try:
                response = await client.post(
                    _media_path("local", "media/image", "x.jpg"),
                    data=data,
                    headers=_media_headers("image/jpeg"),
                )
                assert response.status == (201 if len(data) <= limit else 413)
                if len(data) > limit:
                    assert library.vault.digests() == []
            finally:
                await client.close()

        client, library = await _media_client(
            tmp_path / "chunked", upload_limit=limit + 100, upload_limits={"media/image": limit}
        )
        data = bodies[2]
        try:
            missing_length = await client.post(
                _media_path("local", "media/image", "x.jpg"),
                data=chunks(data),
                headers=_media_headers("image/jpeg"),
            )
            assert missing_length.status == 201
            oversized = await client.post(
                _media_path("local", "media/image", "oversized.jpg"),
                data=chunks(bodies[3]),
                headers=_media_headers("image/jpeg"),
            )
            assert oversized.status == 413
            assert library.vault.resolve(digest_bytes(bodies[3])) is None
            assert (
                library.store.media_grant("local", digest_bytes(bodies[3]), "media/image") is None
            )
            assert not list(library.vault.root.glob(".media-upload-*"))
            guidance = await (await client.get("/api/assets/upload-limits")).json()
            assert guidance["generic"] == limit + 100
            assert guidance["media/image"] == limit
            malformed_digest = await client.post(
                _media_path("local", "media/image", "bad.jpg"),
                data=base,
                headers={**_media_headers("image/jpeg"), "X-Dinkster-Digest": "sha256:no"},
            )
            assert malformed_digest.status == 400
            mismatch = await client.post(
                _media_path("local", "media/image", "bad.jpg"),
                data=base,
                headers={
                    **_media_headers("image/jpeg"),
                    "X-Dinkster-Digest": digest_bytes(_png()),
                },
            )
            assert mismatch.status == 409
            assert library.vault.resolve(digest_bytes(base)) is None
        finally:
            await client.close()

    run_scenario(scenario())


@pytest.mark.parametrize("limited", (False, True))
def test_media_upload_limit_is_selected_by_claimed_kind(tmp_path: Path, limited: bool) -> None:
    async def scenario() -> None:
        image = _png()
        audio = _large_wav(4096)
        assert len(audio) > len(image)
        limits = {
            "media/image": len(image) - 1,
            "media/audio": 8 * 1024 * 1024,
            "media/video": 8 * 1024 * 1024,
        }
        client, library = await _media_client(
            tmp_path, media_upload_limits=limits, upload_limits={} if limited else None
        )
        try:
            rejected = await client.post(
                _media_path("local", "media/image", "big.png"),
                data=image,
                headers=_media_headers("image/png"),
            )
            assert rejected.status == (413 if limited else 201)
            if limited:
                assert library.vault.digests() == []
            else:
                uploaded = await client.get(f"/api/assets/{digest_bytes(image)}")
                assert await uploaded.read() == image
            # A body larger than the image bound is accepted under the
            # audio bound: the claimed kind selects the limit.
            accepted = await client.post(
                _media_path("local", "media/audio", "long.wav"),
                data=audio,
                headers=_media_headers("audio/wav"),
            )
            assert accepted.status == 201, await accepted.text()
        finally:
            await client.close()

    run_scenario(scenario())


def test_default_image_bound_rejects_oversized_content_length_before_reading(
    tmp_path: Path,
) -> None:
    class UnreadBody:
        async def iter_chunked(self, _size: int) -> AsyncIterator[bytes]:
            raise AssertionError("the body must not be read past the length precheck")
            yield b""  # pragma: no cover - makes this an async generator

    class OversizedRequest:
        def __init__(self, library: ServerLibrary) -> None:
            self.app = {LIBRARY_KEY: library}
            self.content_length = 256 * 1024 * 1024 + 1
            self.content = UnreadBody()
            self.query = MultiDictProxy(
                MultiDict({"scope": "local", "kind": "media/image", "name": "big.png"})
            )
            self.headers = {"Content-Type": "image/png"}

        def __getitem__(self, key: web.RequestKey[Principal]) -> Principal:
            assert key is PRINCIPAL_KEY
            return LOCAL_PRINCIPAL

    async def scenario() -> None:
        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"),
            store=LibraryStore(tmp_path / "library.sqlite"),
            upload_limits={},
        )
        try:
            request = OversizedRequest(library)
            with pytest.raises(EndpointError) as refused:
                await handle_media_upload(
                    cast(web.Request, request),
                    UploadQuery(scope="local", kind="media/image", name="big.png"),
                    StreamBody(cast(StreamReader, request.content), request.content_length),
                )
            assert refused.value.status == 413
            assert library.vault.digests() == []
        finally:
            library.store.close()

    run_scenario(scenario())


def test_media_ingest_interruption_and_store_failure_are_atomic(tmp_path: Path) -> None:
    class BrokenContent:
        async def iter_chunked(self, _size: int) -> AsyncIterator[bytes]:
            yield _png()[:10]
            raise ConnectionResetError("client vanished from /private/host/path")

    class MalformedContent:
        async def iter_chunked(self, _size: int) -> AsyncIterator[bytes]:
            yield _png()[:10]
            raise web.RequestPayloadError("malformed body at /private/host/path")

    class BrokenRequest:
        def __init__(
            self,
            library: ServerLibrary,
            content: object,
            content_length: int | None,
        ) -> None:
            self.app = {LIBRARY_KEY: library}
            self.content_length = content_length
            self.content = content
            self.query = MultiDictProxy(
                MultiDict({"scope": "local", "kind": "media/image", "name": "x.png"})
            )
            self.headers = {"Content-Type": "image/png"}

        def __getitem__(self, key: web.RequestKey[Principal]) -> Principal:
            assert key is PRINCIPAL_KEY
            return LOCAL_PRINCIPAL

    class FixedContent:
        def __init__(self, data: bytes) -> None:
            self.data = data

        async def iter_chunked(self, _size: int) -> AsyncIterator[bytes]:
            yield self.data

    async def scenario() -> None:
        library = ServerLibrary(
            vault=AssetVault(tmp_path / "vault"),
            store=LibraryStore(tmp_path / "library.sqlite"),
        )
        request = cast(web.Request, BrokenRequest(library, BrokenContent(), 1))
        query = UploadQuery(scope="local", kind="media/image", name="x.png")
        with pytest.raises(EndpointError) as interrupted:
            await handle_media_upload(request, query, StreamBody(request.content, 1))
        assert interrupted.value.status == 400
        assert "private/host/path" not in interrupted.value.message
        assert library.vault.digests() == []

        malformed_request = cast(web.Request, BrokenRequest(library, MalformedContent(), None))
        with pytest.raises(EndpointError) as malformed:
            await handle_media_upload(
                malformed_request, query, StreamBody(malformed_request.content, None)
            )
        assert malformed.value.status == 400
        assert malformed.value.message == interrupted.value.message
        assert malformed.value.code == interrupted.value.code
        assert library.vault.digests() == []

        limited = ServerLibrary(
            vault=AssetVault(tmp_path / "limited-vault"),
            store=LibraryStore(tmp_path / "limited.sqlite"),
            upload_limit=len(_png()) - 1,
            media_upload_limits=_uniform_media_limits(len(_png()) - 1),
            upload_limits={},
        )
        misleading = cast(
            web.Request,
            BrokenRequest(limited, FixedContent(_png()), 1),
        )
        with pytest.raises(EndpointError) as too_large:
            await handle_media_upload(misleading, query, StreamBody(misleading.content, 1))
        assert too_large.value.status == 413
        assert limited.vault.digests() == []
        limited.store.close()

        original = library.store.grant_media_result

        def fail(_grant: MediaGrant, _data: bytes) -> tuple[MediaGrant, bool]:
            raise sqlite3.OperationalError("database at /private/host/path failed")

        library.store.grant_media_result = fail  # type: ignore[method-assign]
        client = TestClient(TestServer(create_app(_media_engine, _MEDIA_SCHEMAS, library=library)))
        await client.start_server()
        try:
            failed = await client.post(
                _media_path("local", "media/image", "x.png"),
                data=_png(),
                headers=_media_headers("image/png"),
            )
            assert failed.status == 503
            assert await failed.json() == {
                "error": "asset-media-storage-unavailable",
                "message": "media storage is unavailable",
            }
            digest = digest_bytes(_png())
            assert library.vault.resolve(digest) is not None
            assert library.store.media_grant("local", digest, "media/image") is None
            generic = await client.post("/api/assets", data=_png())
            assert generic.status == 201
            assert await generic.json() == {"digest": digest}
            assert library.store.media_grant("local", digest, "asset/file") is not None
            assert library.store.media_grant("local", digest, "media/image") is None
        finally:
            library.store.grant_media_result = original  # type: ignore[method-assign]
            await client.close()

    run_scenario(scenario())


def test_generic_asset_upload_contract_is_unchanged(tmp_path: Path) -> None:
    async def scenario() -> None:
        client, _library = await _media_client(tmp_path)
        try:
            data = b"opaque and intentionally not media"
            first = await client.post("/api/assets", data=data)
            assert first.status == 201
            assert await first.json() == {"digest": digest_bytes(data)}
            second = await client.post("/api/assets", data=data)
            assert second.status == 200
            assert await second.json() == {"digest": digest_bytes(data)}
        finally:
            await client.close()

    run_scenario(scenario())
