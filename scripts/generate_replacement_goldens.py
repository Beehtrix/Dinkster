"""Generate the replacement-rule golden fixtures (goldens/replacements/).

Everything here goes through the real encoders (schema_to_wire, which calls
rule_to_wire for carried rules) so the committed JSON is encoder-authored,
never hand-written. Run this script to refresh them after an intentional
encoder change.

The fixture content is the coverage set agreed with Dinkster-Frontend: every
predicate/mapping/transform union member, deep predicate nesting,
multi-successor fan-out, deprecation + searchVisibility + replacements on
one schema, a two-hop replacement chain with per-hop transforms, and the
COMBO socket contract with the unchanged ComboWidget shape. The dynamic
fixture selects nested target constructs and maps their
materialized input paths.
"""

from __future__ import annotations

import json
from pathlib import Path

from dinkster_schema import (
    Choice,
    ColorWidget,
    ComboOption,
    ComboWidget,
    Deprecation,
    DiscardInputRange,
    Group,
    Input,
    InputFamilyMapping,
    MappingSource,
    MultiComboWidget,
    NodeSchema,
    Numbered,
    NumberWidget,
    Option,
    Output,
    ReplacementCase,
    ReplacementNotice,
    ReplacementPredicate,
    ReplacementRule,
    StringWidget,
    TypeExpr,
    Use,
    ValueTransform,
    WidgetRepresentation,
    WidgetRepresentations,
    schema_to_wire,
    validate_replacement_references,
)
from dinkster_values import CORE_BOOLEAN, CORE_COMBO, CORE_FLOAT, CORE_INT, CORE_STRING

GOLDENS_DIR = Path(__file__).resolve().parent.parent / "goldens" / "replacements"

_INT = TypeExpr.concrete(CORE_INT)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_STRING = TypeExpr.concrete(CORE_STRING)
_COMBO = TypeExpr.concrete(CORE_COMBO)
_COMBO_LIST = TypeExpr.list_of(_COMBO)
_BOOLEAN = TypeExpr.concrete(CORE_BOOLEAN)
_IMAGE_LIST = TypeExpr.list_of(TypeExpr.concrete(CORE_STRING))


def _vocabulary_schemas() -> dict[str, NodeSchema]:
    """One rule exercising every union member of the closed vocabulary."""
    predecessor = NodeSchema(
        node_type="fixture.legacy",
        body=(
            Input("image", _STRING),
            Input("strength", _FLOAT, required=False),
            Input("mode", _STRING, required=False),
            Input("label", _STRING, required=False),
            Input("enabled", _BOOLEAN, required=False),
            Input("frames", _IMAGE_LIST, required=False),
            Output("result", _STRING),
            Output("mask", _STRING),
        ),
    )
    modern = NodeSchema(
        node_type="fixture.modern",
        body=(
            Input("picture", _STRING),
            Input(
                "intensity",
                _FLOAT,
                required=False,
                widget=NumberWidget(display="slider"),
            ),
            Input("quality", _STRING, required=False),
            Input("caption", _STRING, required=False),
            Input("frames", _IMAGE_LIST, required=False),
            Output("output", _STRING),
            Output("alpha", _STRING),
        ),
        replacements=(
            ReplacementRule(
                from_type="fixture.legacy",
                note="renamed and re-ranged in fixture pack 2.0",
                cases=(
                    # Deeply nested guard: all[ inputConnected, any[
                    # valueEquals, not(valuePresent) ] ] - every predicate
                    # kind except bare `always` (the fallback covers that).
                    ReplacementCase.build(
                        "fixture.modern",
                        when=ReplacementPredicate.all_of(
                            ReplacementPredicate.input_connected("image"),
                            ReplacementPredicate.any_of(
                                ReplacementPredicate.value_equals("mode", "fast"),
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.value_present("label")
                                ),
                            ),
                        ),
                        inputs={
                            # All 4 mapping kinds; both transforms.
                            "picture": MappingSource.copy("image"),
                            "intensity": MappingSource.from_value(
                                "strength",
                                ValueTransform.scale(0.01, offset=0.5),
                            ),
                            "quality": MappingSource.from_value(
                                "mode",
                                ValueTransform.enum_rename({"fast": "draft", "slow": "final"}),
                            ),
                            "frames": MappingSource.link("frames"),
                            "caption": MappingSource.constant("migrated"),
                        },
                        outputs={"output": "result", "alpha": "mask"},
                    ),
                    # Fan-out: a guarded case may target a DIFFERENT
                    # successor than the carrying schema.
                    ReplacementCase.build(
                        "fixture.alternate",
                        when=ReplacementPredicate.value_equals("enabled", False),
                        inputs={
                            "source": MappingSource.copy("image"),
                            # scale without offset: the wire omits offset at 0.
                            "amount": MappingSource.from_value(
                                "strength", ValueTransform.scale(2.0)
                            ),
                        },
                        outputs={"out": "result"},
                    ),
                    # The required unconditional fallback.
                    ReplacementCase.build(
                        "fixture.modern",
                        inputs={"picture": MappingSource.copy("image")},
                        outputs={"output": "result"},
                    ),
                ),
            ),
        ),
    )
    alternate = NodeSchema(
        node_type="fixture.alternate",
        body=(
            Input("source", _STRING),
            Input("amount", _FLOAT, required=False),
            Output("out", _STRING),
        ),
    )
    indexed_legacy = NodeSchema(
        node_type="fixture.indexed-legacy",
        body=(
            Input("inputcount", _INT, default=2),
            Input("item_1", _STRING),
            Input("item_2", _STRING, required=False),
            Input("item_3", _STRING, required=False),
            Input("item_4", _STRING, required=False),
            Input("extra", _STRING, required=False),
            Output("result", _STRING),
        ),
    )
    indexed_modern = NodeSchema(
        node_type="fixture.indexed-modern",
        body=(
            Group(
                "items",
                value=Input("item", _STRING),
                keys=Numbered("item", start=0),
                min_members=1,
                max_members=4,
            ),
            Output("output", _STRING),
        ),
        replacements=(
            ReplacementRule(
                from_type="fixture.indexed-legacy",
                cases=(
                    ReplacementCase.build(
                        "fixture.indexed-modern",
                        input_families={
                            "items": InputFamilyMapping.indexed(
                                member_prefix="item",
                                member_first=0,
                                member_input="item",
                                source_prefix="item_",
                                source_first=1,
                                count=2,
                            )
                        },
                        outputs={"output": "result"},
                        discard_inputs=("inputcount", "extra"),
                        discard_input_ranges=(DiscardInputRange(prefix="item_", first=3, last=4),),
                        notices=(
                            ReplacementNotice(
                                when=ReplacementPredicate.indexed_input_unconnected(
                                    prefix="item_",
                                    first=2,
                                    count_input="inputcount",
                                    max=4,
                                    default_count=2,
                                ),
                                text="Unwired indexed inputs are skipped.",
                            ),
                            ReplacementNotice(
                                when=ReplacementPredicate.input_connected("extra"),
                                text="The extra wire is not kept.",
                                inputs=("extra",),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    return {
        schema.node_type: schema
        for schema in (predecessor, modern, alternate, indexed_legacy, indexed_modern)
    }


def _chain_schemas() -> dict[str, NodeSchema]:
    """A->B on B's schema, B->C on C's schema, per-hop transforms, with
    deprecation pointers and searchVisibility riding the same wire - B is
    the requested deprecation + searchVisibility + replacements combo."""
    chain_a = NodeSchema(
        node_type="fixture.chain-a",
        body=(Input("level", _INT), Input("mode", _STRING, required=False), Output("value", _INT)),
        deprecation=Deprecation(
            message="chain-a is superseded; use chain-b",
            since="1.2.0",
            replacement="fixture.chain-b",
        ),
        search_visibility="deprecated",
    )
    chain_b = NodeSchema(
        node_type="fixture.chain-b",
        body=(
            Input("amount", _INT),
            Input("preset", _STRING, required=False),
            Output("value", _INT),
        ),
        deprecation=Deprecation(
            message="chain-b was an interim shape; use chain-c",
            since="2.0.0",
            replacement="fixture.chain-c",
        ),
        search_visibility="hidden",
        replacements=(
            ReplacementRule(
                from_type="fixture.chain-a",
                note="hop 1: level scaled x10 into amount",
                cases=(
                    ReplacementCase.build(
                        "fixture.chain-b",
                        inputs={
                            "amount": MappingSource.from_value("level", ValueTransform.scale(10.0)),
                            "preset": MappingSource.copy("mode"),
                        },
                        outputs={"value": "value"},
                    ),
                ),
            ),
        ),
    )
    chain_c = NodeSchema(
        node_type="fixture.chain-c",
        body=(
            Input("amount", _INT),
            Input("profile", _STRING, required=False),
            Output("value", _INT),
        ),
        replacements=(
            ReplacementRule(
                from_type="fixture.chain-b",
                note="hop 2: preset vocabulary renamed into profile",
                cases=(
                    ReplacementCase.build(
                        "fixture.chain-c",
                        inputs={
                            "amount": MappingSource.copy("amount"),
                            "profile": MappingSource.from_value(
                                "preset",
                                ValueTransform.enum_rename({"lo": "low", "hi": "high"}),
                            ),
                        },
                        outputs={"value": "value"},
                    ),
                ),
            ),
        ),
    )
    return {schema.node_type: schema for schema in (chain_a, chain_b, chain_c)}


def _combo_schemas() -> dict[str, NodeSchema]:
    """The frontend announcement fixture for current widget facts."""
    combo = NodeSchema(
        node_type="fixture.combo-contract",
        body=(
            Input(
                "choice",
                _COMBO,
                default="alpha",
                widget=ComboWidget(
                    options=(
                        ComboOption(
                            value="alpha",
                            label="Alpha",
                            info="Primary choice",
                            folder="Featured",
                        ),
                        "beta",
                    ),
                    remote_route="/api/choices/fixture.combo",
                    refresh_button=True,
                    control_after_refresh="last",
                    remote_timeout_ms=4096,
                    remote_max_retries=2,
                    remote_refresh_ms=0,
                ),
                after_run="randomize",
            ),
            Input(
                "providers",
                _COMBO_LIST,
                required=False,
                default=["beta", "alpha", "beta"],
                widget=MultiComboWidget(
                    options=(
                        ComboOption(
                            value="beta",
                            label="Beta provider",
                            info="Preferred provider",
                            folder="Providers/Featured",
                        ),
                        "alpha",
                        "beta",
                    ),
                    remote_route="/api/choices/fixture.providers",
                    refresh_button=True,
                    control_after_refresh="last",
                    remote_timeout_ms=4096,
                    remote_max_retries=2,
                    remote_refresh_ms=0,
                    placeholder="Select providers",
                    chip=False,
                ),
            ),
            Input(
                "prompt",
                _STRING,
                widget=WidgetRepresentations(
                    representations=(
                        WidgetRepresentation(
                            "single-line",
                            StringWidget(
                                multiline=False,
                                placeholder="Describe an image",
                                dynamic_prompts=False,
                            ),
                            display_name="Single line",
                        ),
                        WidgetRepresentation(
                            "multiline",
                            StringWidget(
                                multiline=True,
                                placeholder="Describe an image",
                                dynamic_prompts=True,
                            ),
                            display_name="Multiline",
                        ),
                    ),
                    default="multiline",
                    user_switchable=True,
                ),
            ),
            Input("scale", _FLOAT, widget=NumberWidget(precision=3)),
            Input("color", _STRING, widget=ColorWidget()),
            Output("choice", _COMBO),
            Output("providers", _COMBO_LIST),
        ),
    )
    return {combo.node_type: combo}


def _dynamic_schemas() -> dict[str, NodeSchema]:
    color_source = Choice(
        "color_source",
        options=(
            Option("hex", rows=(Input("color", _STRING),)),
            Option("integer", rows=(Input("color_value", _INT),)),
            Option(
                "channels",
                rows=(Input("red", _INT), Input("green", _INT), Input("blue", _INT)),
            ),
        ),
    )

    predecessor = NodeSchema(
        node_type="fixture.dynamic-legacy",
        body=(Input("color_value", _INT), Input("tolerance", _FLOAT), Input("metric", _STRING)),
    )
    target = NodeSchema(
        node_type="fixture.dynamic-target",
        body=(
            Choice(
                "policy",
                options=(
                    Option("channel", rows=(Input("channel", _STRING),)),
                    Option("exact_color", rows=(Use("color_source"),)),
                    Option(
                        "tolerance_color",
                        rows=(
                            Use("color_source"),
                            Input("tolerance", _FLOAT),
                            Input("metric", _STRING),
                        ),
                    ),
                ),
                shared=(color_source,),
            ),
        ),
        replacements=(
            ReplacementRule(
                from_type=predecessor.node_type,
                cases=(
                    ReplacementCase.build(
                        "fixture.dynamic-target",
                        slot_variants={
                            "policy": "tolerance_color",
                            "policy.color_source": "integer",
                        },
                        inputs={
                            "policy.color_source.color_value": MappingSource.copy("color_value"),
                            "policy.tolerance": MappingSource.copy("tolerance"),
                            "policy.metric": MappingSource.copy("metric"),
                        },
                    ),
                ),
            ),
        ),
    )
    return {schema.node_type: schema for schema in (predecessor, target)}


def build_goldens() -> dict[str, dict[str, object]]:
    """Filename -> JSON content, everything through the real encoders."""
    goldens: dict[str, dict[str, object]] = {}
    fixtures = [
        ("vocabulary.json", _vocabulary_schemas()),
        ("chain.json", _chain_schemas()),
        ("combo.json", _combo_schemas()),
        ("dynamic.json", _dynamic_schemas()),
    ]
    for name, schemas in fixtures:
        problems = validate_replacement_references(schemas)
        if problems:
            raise AssertionError(
                f"{name}: fixture schemas must validate clean, got {[p.message for p in problems]}"
            )
        goldens[name] = {
            "schemas": [
                schema_to_wire(schema, replacement_schemas=schemas) for schema in schemas.values()
            ]
        }
    return goldens


def main() -> None:
    GOLDENS_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in build_goldens().items():
        path = GOLDENS_DIR / name
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
