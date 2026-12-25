"""CLIP vision attributes survive host transport without a model runtime."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

from dinkster_api.v1 import CLIP_VISION_OUTPUT_TYPE, TypeRegistry, register_inference_types
from dinkster_values import EncodedLatentTensor


def test_vision_output_preserves_all_attributes_and_cache_identity() -> None:
    registry = TypeRegistry()
    register_inference_types(registry)
    register_inference_types(registry)
    spec = registry.spec(CLIP_VISION_OUTPUT_TYPE)
    half = EncodedLatentTensor("float16", (1, 2), b"\x00\x3c\x00\xc0")
    bfloat = EncodedLatentTensor("bfloat16", (1, 1), b"\x80\x3f")
    source = SimpleNamespace(
        last_hidden_state=half,
        image_embeds=bfloat,
        penultimate_hidden_states=EncodedLatentTensor("float32", (0, 3), b""),
        image_sizes=[(224, 336, 3), (448, 224, 3)],
        mm_projected=None,
        all_hidden_states=(half, {"layer": 2, "selected": True, "label": "last", "$": "map"}),
    )
    before = vars(source).copy()
    encoded = spec.encode(source)
    assert spec.validate_encoded is not None
    spec.validate_encoded(encoded, {})
    decoded = spec.decode(encoded)
    assert decoded == {
        "last_hidden_state": half,
        "image_embeds": bfloat,
        "penultimate_hidden_states": EncodedLatentTensor("float32", (0, 3), b""),
        "image_sizes": [(224, 336, 3), (448, 224, 3)],
        "mm_projected": None,
        "all_hidden_states": (
            half,
            {"layer": 2, "selected": True, "label": "last", "$": "map"},
        ),
    }
    assert vars(source) == before
    assert spec.fingerprint is not None
    identity = spec.fingerprint(source)
    assert identity == spec.fingerprint(decoded)
    assert identity == spec.fingerprint(dict(reversed(tuple(before.items()))))
    without_optional = {key: value for key, value in before.items() if key != "mm_projected"}
    decoded_without_optional = spec.decode(spec.encode(without_optional))
    assert isinstance(decoded_without_optional, dict)
    assert "mm_projected" not in decoded_without_optional
    assert spec.fingerprint(without_optional) != identity
    assert spec.fingerprint({**before, "image_sizes": [(336, 224, 3)]}) != identity
    assert spec.fingerprint({**before, "image_embeds": half}) != identity


def test_structural_inference_values_relay_without_model_runtime() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["torch"] = None
sys.modules["dinkster_inference"] = None

from dinkster_api.v1 import (
    AUDIO_ENCODER_OUTPUT_TYPE, CLIP_VISION_OUTPUT_TYPE,
    WAN_CAMERA_EMBEDDING_TYPE, TypeRegistry, register_inference_types,
)
from dinkster_inference_wire.wan_wire import register_wan_type
from dinkster_values import EncodedLatentTensor

registry = TypeRegistry()
register_inference_types(registry)
with registry.registering_pack(
    "cold-relay-fixture", (WAN_CAMERA_EMBEDDING_TYPE,), allow_bare=True
):
    register_wan_type(registry, WAN_CAMERA_EMBEDDING_TYPE)

half = EncodedLatentTensor("float16", (1, 2), bytes.fromhex("003c00c0"))
empty = EncodedLatentTensor("bool", (0, 3), b"")
values = (
    (CLIP_VISION_OUTPUT_TYPE, {
        "image_embeds": half, "image_sizes": [(224, 336, 3)], "mm_projected": None,
    }),
    (WAN_CAMERA_EMBEDDING_TYPE, empty),
    (AUDIO_ENCODER_OUTPUT_TYPE, {
        "encoded_audio": half, "encoded_audio_all_layers": [empty, half],
        "audio_samples": 0,
    }),
    (AUDIO_ENCODER_OUTPUT_TYPE, {"audio_feature": half, "fps": 15.0}),
)
for type_id, source in values:
    spec = registry.spec(type_id)
    encoded = spec.encode(source)
    spec.validate_encoded(encoded, {})
    decoded = spec.decode(encoded)
    assert decoded == source, (type_id, decoded)
    assert spec.fingerprint(decoded) == spec.fingerprint(source), type_id
""",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
