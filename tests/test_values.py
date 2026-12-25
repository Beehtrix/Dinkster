import gc
import json
from typing import cast

import pytest
from dinkster_values import (
    ARRAY_TYPE,
    CORE_COMBO,
    CORE_INT,
    CORE_STRING,
    CURVE_TYPE,
    DICT_TYPE,
    INLINE_STRING_CAP,
    JSON_TYPE,
    Curve,
    EncodedPayload,
    RenditionUnavailable,
    TypeRegistry,
    default_encode,
    register_core_types,
)


def make_registry() -> TypeRegistry:
    registry = TypeRegistry()
    register_core_types(registry)
    return registry


def test_json_preserves_nested_values_across_the_worker_boundary() -> None:
    from dinkster_workers.boundary import ValueCodec

    registry = make_registry()
    codec = ValueCodec(registry)
    expected = {"nested": [None, True, -3, 0.25, {"text": "hello"}], "empty": {}}
    for obj in (expected, [expected, "other"], None, False, 17, -0.5, "text"):
        value = registry.wrap(JSON_TYPE, obj)
        blobs, segments = [], []
        wire, _ = codec.encode(value, blobs, segments)
        received, _ = codec.decode(wire, blobs, [])
        assert received.type_id == "json"
        assert received.resolve() == obj
        assert received.fingerprint == value.fingerprint
    for obj in ({1: "key"}, [float("nan")], {"bad": float("inf")}, (1, 2), 2**53, b"bytes"):
        with pytest.raises((TypeError, ValueError), match="json"):
            registry.wrap(JSON_TYPE, obj)


def test_json_retains_nested_content_identities_without_binding_authority() -> None:
    from dinkster_assets import AssetRef, digest_bytes
    from dinkster_assets.value import value_asset_references
    from dinkster_workers.boundary import BoundaryError, ValueCodec

    registry = make_registry()
    codec = ValueCodec(registry)
    ref = AssetRef(digest_bytes(b"capture"), "frame.png", 7)
    document = {"views": [{"image": ref.to_wire()}], "ordinary": {"digest": "not an asset"}}
    value = registry.wrap(JSON_TYPE, document)
    blobs, segments = [], []
    wire, _ = codec.encode(value, blobs, segments)
    received, _ = codec.decode(wire, blobs, [])
    assert received.resolve() == document
    assert value_asset_references({"state": received}) == {ref.digest: ref}
    for references in ([], [{**ref.to_wire(), "size": 99}]):
        blobs[cast(int, wire["metaBlob"])] = default_encode({"asset_refs": references})
        with pytest.raises(BoundaryError, match="metadata"):
            codec.decode(wire, blobs, [])


def test_resident_exposes_invocation_plan_without_charging_it_as_storage() -> None:
    from dinkster_values import COST_META_KEY, register_resident_type
    from dinkster_values.resident import comfy_resident_meta

    class Deferred:
        _dinkster_reservation_plan = ("weights", 400, 2, 0)

    registry = make_registry()
    register_resident_type(registry, "custom.RESIDENT", meta=comfy_resident_meta)
    value = registry.wrap("custom.RESIDENT", Deferred())
    assert value.meta.get("reservationPlan") == Deferred._dinkster_reservation_plan
    assert value.meta.get(COST_META_KEY) is None
    assert registry.wrap("custom.RESIDENT", object()).meta.get("reservationPlan") is None


def test_residency_declarations_include_mixed_and_custom_types_not_portable_sigmas() -> None:
    from dinkster_inference_wire import register_inference_types
    from dinkster_values import register_resident_type

    registry = make_registry()
    register_inference_types(registry)
    register_resident_type(registry, "custom.RESIDENT")
    registry.register("custom.MIXED", may_hold_resident=True)
    for type_id in (
        "MODEL",
        "CLIP",
        "VAE",
        "CONTROL_NET",
        "CONDITIONING",
        "SAMPLER",
        "NOISE",
        "custom.RESIDENT",
        "custom.MIXED",
    ):
        assert registry.spec(type_id).may_hold_resident, type_id
    for type_id in ("SIGMAS", "INT", "STRING"):
        assert not registry.spec(type_id).may_hold_resident, type_id
    assert registry.copy().spec("custom.MIXED").may_hold_resident


def test_curve_boundary_preserves_declared_dependencies_and_source_forms() -> None:
    from dinkster_assets import AssetRef, digest_bytes
    from dinkster_assets.value import value_asset_references
    from dinkster_workers.boundary import ValueCodec

    registry = make_registry()
    codec = ValueCodec(registry)
    curve = Curve(((2, -3), (-1, 4), (2, 7)), "linear")
    wrapped = registry.wrap(CURVE_TYPE, curve)
    assert value_asset_references({"curve": wrapped}, complete_registry=registry) == {}
    blobs, segments = [], []
    wire, _ = codec.encode(wrapped, blobs, segments)
    ref = AssetRef(digest_bytes(b"curve-source"), "source.json", 12)
    blobs[cast(int, wire["metaBlob"])] = default_encode(
        {**wrapped.meta.entries, "asset_refs": [ref.to_wire()]}
    )
    received, _ = codec.decode(wire, blobs, [])
    assert received.resolve() == curve
    assert received.fingerprint == wrapped.fingerprint
    assert value_asset_references({"curve": received}, complete_registry=registry) == {
        ref.digest: ref
    }
    payload = cast("dict[str, object]", wire["payload"])
    oversized = Curve(tuple((index, -index) for index in range(4097)))
    for encoded, expected in (
        (b'{"points":[{"position":0,"value":1}]}', Curve(((0, 1),))),
        (b"[]", Curve(())),
        (registry.spec(CURVE_TYPE).encode(oversized), oversized),
    ):
        blobs[cast(int, payload["blob"])] = encoded
        received, _ = codec.decode(wire, blobs, [])
        assert received.resolve() == expected


def test_type_claims_refuse_overlapping_owners_and_preserve_reference_access() -> None:
    registry = make_registry()
    with registry.registering_pack("mypack", ("mypack",)):
        registry.register("mypack.thing")
    assert registry.owner_of("mypack.thing") == "mypack"
    assert registry.owner_of(CORE_INT) == "core"
    for claim in ("mypack", "mypack.child", "mypack-child"):
        with pytest.raises(ValueError, match="overlaps"):
            registry.claim_types("other", (claim,))
    with registry.registering_pack("consumer", ("consumer",)):
        assert registry.wrap("mypack.thing", {"count": 3}).payload.load() == {"count": 3}
        with pytest.raises(ValueError, match="must be prefixed"):
            registry.register("foreign.thing")
    assert registry.type_owners()["mypack.thing"] == "mypack"
    peer = make_registry()
    peer.inherit_types(registry)
    assert peer.wrap("mypack.thing", {"count": 7}).resolve() == {"count": 7}
    assert peer.owner_of("mypack.thing") == "mypack"
    with peer.registering_pack("consumer", ("consumer",)):
        with pytest.raises(ValueError, match="must be prefixed"):
            peer.register("mypack.stolen")
    conflicting = make_registry()
    with conflicting.registering_pack("official", ("mypack",), allow_bare=True):
        conflicting.register("mypack.thing", encode=lambda _: b"other", decode=lambda _: "other")
    peer.inherit_types(conflicting)
    assert peer.owner_of("mypack.thing") == "mypack"
    encoded = registry.spec("mypack.thing").encode({"count": 9})
    assert peer.spec("mypack.thing").decode(encoded) == {"count": 9}
    with conflicting.registering_pack("official", ("mypack",), allow_bare=True):
        conflicting.register("mypack.new")
    with pytest.raises(ValueError, match="owned by 'mypack'"):
        peer.inherit_types(conflicting)


def test_type_registration_enforces_exact_claim_and_pack_prefix() -> None:
    registry = make_registry()
    with registry.registering_pack("mypack", ("mypack.thing",)):
        with pytest.raises(ValueError, match="outside its declared type claims"):
            registry.register("mypack.other")
        with pytest.raises(ValueError, match="must be prefixed"):
            registry.register("THING")
        registry.register("mypack.thing")
    with registry.registering_pack("official", ("THING",), allow_bare=True):
        registry.register("THING")
    with pytest.raises(ValueError, match="overlaps"):
        registry.claim_types("another-official", ("THING",))


def test_declared_type_can_activate_and_release_its_codec_and_providers() -> None:
    registry = make_registry()
    registry.declare_types("mypack", ("mypack",), ("mypack.thing",))
    assert registry.owner_of("mypack.thing") == "mypack"
    assert "mypack.thing" not in registry
    with registry.registering_pack("mypack", ("mypack",)):
        registry.register("mypack.thing")
    registry.register_asset_decoder(
        "list<mypack.thing>", provider_id="mypack.decoder", decode=lambda obj: obj
    )
    registry.register_batch_merge("mypack.thing", provider_id="mypack.merge", merge=list)
    registry.remove_pack_types("mypack")
    assert registry.owner_of("mypack.thing") is None
    assert "mypack.thing" not in registry
    assert registry.asset_decoder_for("list<mypack.thing>") is None
    assert registry.batch_merge_for("mypack.thing") is None
    assert registry.owner_of(CORE_INT) == "core"
    assert registry.wrap(CORE_INT, 17).payload.load() == 17
    with registry.registering_pack("mypack", ("mypack",)):
        registry.register("mypack.thing")
    assert registry.wrap("mypack.thing", 23).payload.load() == 23


def test_sibling_type_claims_preserve_concrete_ownership() -> None:
    registry = make_registry()
    registry.declare_types("multipart", ("multipart",), ("multipart.main",))
    registry.declare_types("multipart~plain", ("multipart",), ("multipart.plain",))
    with registry.registering_pack("multipart~plain", ("multipart",)):
        registry.register("multipart.plain")
        with pytest.raises(ValueError, match="owned by 'multipart'"):
            registry.register("multipart.main")
    with pytest.raises(ValueError, match="owned by 'multipart~plain'"):
        registry.declare_types("multipart", ("multipart",), ("multipart.plain",))
    with pytest.raises(ValueError, match="overlaps"):
        registry.claim_types("other", ("multipart",))
    registry.remove_pack_types("multipart")
    assert registry.owner_of("multipart.plain") == "multipart~plain"
    assert registry.wrap("multipart.plain", 47).resolve() == 47


def test_builtin_curve_owner_survives_pack_removal_in_core_registry() -> None:
    registry = TypeRegistry()
    assert registry.owner_of(CURVE_TYPE) == "core"
    with registry.registering_pack("official-provider", (), allow_bare=True):
        register_core_types(registry)
    registry.declare_types("official-provider", (), (CURVE_TYPE,), allow_bare=True)
    assert registry.owner_of(CURVE_TYPE) == "core"
    assert CURVE_TYPE in registry
    for pack in ("another-official", "dinkster-nodes-foundation"):
        with pytest.raises(ValueError, match="overlaps"):
            registry.claim_types(pack, (CURVE_TYPE,))
    registry.remove_pack_types("official-provider")
    registry.remove_pack_types("dinkster-nodes-foundation")
    assert registry.type_owners()[CURVE_TYPE] == "core"
    assert registry.wrap(CURVE_TYPE, {"points": [[2, 7]]}).resolve() == Curve(((2, 7),))
    assert registry.wrap(CORE_INT, 17).resolve() == 17


def test_encoded_buffer_borrow_pins_owner_past_payload_lifetime() -> None:
    released: list[bool] = []
    payload = EncodedPayload.from_buffer(
        "test.value",
        memoryview(b"payload"),
        None,
        "shm",
        lambda: released.append(True),
    )
    borrowed = payload.borrow_data()
    view = borrowed.__enter__()

    del payload
    gc.collect()
    assert bytes(view) == b"payload"
    assert released == []

    borrowed.__exit__(None, None, None)
    del borrowed, view
    gc.collect()
    assert released == [True]


def test_resident_reader_borrows_mapping_without_copying_or_retiring_worker() -> None:
    import asyncio
    import mmap
    import tracemalloc

    mapping = mmap.mmap(-1, 16 * 1024 * 1024)
    mapping[:7] = b"payload"
    released: list[bool] = []

    async def read(_profile: object) -> mmap.mmap:
        return mapping

    async def scenario() -> None:
        payload = EncodedPayload.from_deferred(
            "test.value",
            "handle",
            "worker",
            len(mapping),
            None,
            read,
            lambda: released.append(True),
        )
        tracemalloc.start()
        try:
            readable = await payload.readable_here_async()
            with readable.borrow_data() as view:
                assert view.readonly and bytes(view[:7]) == b"payload"
                # This is an allocation budget, not a timing bound. A mapping
                # reader must not allocate another complete encoded value.
                assert tracemalloc.get_traced_memory()[1] < 1024 * 1024
                del readable
                gc.collect()
                with pytest.raises(BufferError):
                    mapping.close()
        finally:
            tracemalloc.stop()
        del view
        gc.collect()
        assert payload.handle_ref == ("worker", "handle")
        assert payload.is_deferred_unmaterialized and released == []
        mapping.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "selected", [False, True, 0, 1, 8, 10, 1.5, -2.75, "8", -(2**53 - 1), 2**53 - 1]
)
def test_core_combo_preserves_scalar_type_and_identity(selected: object) -> None:
    registry = make_registry()
    value = registry.wrap(CORE_COMBO, selected)
    spec = registry.spec(CORE_COMBO)
    decoded = spec.decode(spec.encode(value.resolve()))
    assert type(decoded) is type(selected)
    assert decoded == selected
    assert type(registry.inline_of(value)) is type(selected)
    assert registry.inline_of(value) == selected
    assert spec.validate_encoded is not None
    spec.validate_encoded(spec.encode(selected), {})
    assert (
        value.fingerprint != registry.wrap(CORE_COMBO, str(selected)).fingerprint
        or type(selected) is str
    )
    if type(selected) is bool:
        assert value.fingerprint != registry.wrap(CORE_COMBO, int(selected)).fingerprint


class Odd:
    """Module-level so pickle can serialize it."""

    def __init__(self) -> None:
        self.x = 7

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Odd) and other.x == self.x

    def __hash__(self) -> int:
        return hash(self.x)


# -- inline scalars (DESIGN 3.5) ----------------------------------------------


def test_long_strings_do_not_inline() -> None:
    """INLINE_STRING_CAP is a central policy, not a per-type opt-out: the
    inline channel carries peeks, never documents."""
    registry = make_registry()
    at_cap = registry.wrap(CORE_STRING, "x" * INLINE_STRING_CAP)
    text = "y" * (INLINE_STRING_CAP + 1) + "\u03a9\n"
    over_cap = registry.wrap(CORE_STRING, text)
    assert registry.inline_of(at_cap) == "x" * INLINE_STRING_CAP
    assert registry.inline_of(over_cap) is None
    rendered = registry.render(over_cap, "text")
    assert rendered.mime == "text/plain"
    assert rendered.data == text.encode("utf-8")
    assert registry.render(at_cap).data == b"x" * INLINE_STRING_CAP


# -- renditions (DESIGN 3.5) ---------------------------------------------------


def test_dictionaries_arrays_and_json_render_as_json() -> None:
    registry = make_registry()
    document = {"zeta": [1, 2.5, None], "alpha": {"text": "\u03a9"}}
    for type_id, obj in (
        (DICT_TYPE, document),
        (ARRAY_TYPE, [document, "x"]),
        (JSON_TYPE, document),
    ):
        rendered = registry.render(registry.wrap(type_id, obj), "json")
        assert rendered.mime == "application/json"
        assert json.loads(rendered.data) == obj
    with pytest.raises(RenditionUnavailable):
        registry.render(registry.wrap(DICT_TYPE, {"set": {1, 2}}), "json")
    with pytest.raises(RenditionUnavailable):
        registry.render(registry.wrap(ARRAY_TYPE, [float("nan")]), "json")


def test_rendition_default_negotiation() -> None:
    registry = make_registry()
    registry.register("mypack.doc")
    registry.register_rendition("mypack.doc", "txt", mime="text/plain", render=lambda obj: b"t")
    registry.register_rendition("mypack.doc", "html", mime="text/html", render=lambda obj: b"h")
    kinds = {(s.kind, s.default) for s in registry.renditions_of("mypack.doc")}
    assert kinds == {("txt", True), ("html", False)}
    assert registry.render(registry.wrap("mypack.doc", "x")).kind == "txt"
    assert registry.render(registry.wrap("mypack.doc", "x"), "html").data == b"h"
