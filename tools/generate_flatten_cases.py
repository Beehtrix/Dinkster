"""Write the flattening case file that the engine and the editor both load.

Usage: python tools/generate_flatten_cases.py [--check]

Each case is a node body on the schema wire, one node's stored state, and the
answer written out by hand below: the flattened inputs (id, type, required,
default) and outputs in order and the chosen keys, or a refusal, either when
the declaration loads or when the node is flattened. A case with automatic
fields also gives, for each one with nothing stored and no wire, the value in
use and whether it was worked out or is the default. The answers are not
computed by the engine, so the engine's test and the editor's test both check
against what the node plan says. ``--check`` regenerates in memory and fails if
the committed file differs. After a change, copy the file into Dinkster-Frontend
``packages/core/test/fixtures/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dinkster_schema.body import (
    MAX_DEPTH,
    BodyRow,
    Button,
    Call,
    Choice,
    Count,
    Described,
    Formula,
    Group,
    Lookup,
    Named,
    Note,
    Numbered,
    Option,
    Randomize,
    Row,
    Section,
    SetEach,
    SetMode,
    TypeChoice,
    Use,
    Variant,
)
from dinkster_schema.model import (
    AssetWidget,
    ComboWidget,
    Input,
    NumberWidget,
    Output,
    StringWidget,
    TypeExpr,
)
from dinkster_schema.wire import SCHEMA_WIRE_VERSION, body_row_to_wire
from dinkster_values import (
    ASSET_TYPE,
    AUDIO_ENCODER_OUTPUT_TYPE,
    AUDIO_TYPE,
    CLIP_TYPE,
    CLIP_VISION_OUTPUT_TYPE,
    CONDITIONING_TYPE,
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    DICT_TYPE,
    IMAGE_TYPE,
    LATENT_TYPE,
    MASK_TYPE,
    MODEL_PATCH_TYPE,
    MODEL_TYPE,
    VAE_TYPE,
    VIDEO_TYPE,
    CustomWidgetDescriptor,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests" / "fixtures" / f"flatten_v{SCHEMA_WIRE_VERSION}.json"

INT = TypeExpr.concrete(CORE_INT)
FLOAT = TypeExpr.concrete(CORE_FLOAT)
STRING = TypeExpr.concrete(CORE_STRING)
LINK = {"link": True}

type Flat = list[object]


def row(
    row_id: str, type_id: str | None = CORE_STRING, required: bool = True, default: object = None
) -> Flat:
    """One expected flattened input: id, type id, required, default."""
    return [row_id, type_id, required, default]


def case(
    case_id: str,
    body: tuple[BodyRow, ...],
    *,
    stored: dict[str, object] | None = None,
    members: dict[str, list[str]] | None = None,
    choices: dict[str, str] | None = None,
    inputs: list[Flat] | None = None,
    outputs: list[str] | None = None,
    chose: dict[str, str] | None = None,
    refused: str | None = None,
    refused_at_load: str | None = None,
    automatic: dict[str, list[object]] | None = None,
    lookup_calls: list[str] | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": case_id,
        "body": [body_row_to_wire(item, SCHEMA_WIRE_VERSION) for item in body],
        # A list of pairs: the stored order is the run's member order.
        "stored": [[key, value] for key, value in (stored or {}).items()],
        "members": members or {},
        "choices": choices or {},
    }
    if refused_at_load is not None:
        entry["outcome"] = "refused-at-load"
        entry["message"] = refused_at_load
    elif refused is not None:
        entry["outcome"] = "refused"
        entry["message"] = refused
    else:
        entry["outcome"] = "flattened"
        entry["inputs"] = inputs or []
        entry["outputs"] = outputs or []
        entry["chose"] = chose or {}
        if automatic is not None:
            entry["automatic"] = automatic
        if lookup_calls is not None:
            entry["lookupCalls"] = lookup_calls
    return entry


def nested(depth: int) -> tuple[BodyRow, ...]:
    """Boxes ``depth`` levels deep, alternating sections and groups of records,
    with a Row of two inputs as the innermost box."""
    inner: tuple[BodyRow, ...] = (
        Row(rows=(Input("a", INT, default=0), Input("b", INT, default=0))),
    )
    for level in range(depth - 1, 0, -1):
        if level % 2:
            inner = (Section(f"s{level}", rows=inner),)
        else:
            inner = (Group(f"g{level}", member=inner, keys=Numbered("")),)
    return inner


def deep_ids(depth: int) -> list[Flat]:
    """The flattened ids of ``nested(depth)`` with member 1 of every group stored."""
    prefix = "".join(f"g{level}.1." for level in range(2, depth, 2))
    return [row(prefix + "a", CORE_INT, True, 0), row(prefix + "b", CORE_INT, True, 0)]


def deep_stored(depth: int) -> dict[str, object]:
    prefix = "".join(f"g{level}.1." for level in range(2, depth, 2))
    return {prefix + "a": 1}


SHARED_FORMAT = Choice(
    "format",
    options=(
        Option("mp4", rows=(Use("crf"),)),
        Option(
            "webm",
            rows=(
                Use("crf", default=31),
                Input("deadline", STRING, default="good"),
                Choice(
                    "audio",
                    options=(
                        Option("none"),
                        Option("opus", rows=(Input("bitrate", INT, default=96),)),
                    ),
                ),
            ),
        ),
    ),
    shared=(Input("crf", INT, default=23),),
)

LED = (
    Input("vae", INT, required=False),
    Choice(
        "mode",
        options=(Option("plain"), Option("decode", rows=(Input("tile", INT, default=64),))),
        leader=Formula('"decode" if linked(vae) else "plain"'),
    ),
)

COUNTED = (
    Input("n", INT, default=2),
    Group(
        "layers",
        member=(Input("w", INT, default=0),),
        keys=Numbered(""),
        grows=Count(Formula("n")),
        max_members=3,
    ),
)


# The count reads mode.n while option b is chosen: unknown, so min_members.
HIDDEN_OUTSIDE = (
    Choice("mode", options=(Option("a", rows=(Input("n", INT, default=1),)), Option("b"))),
    Group(
        "layers",
        value=Output("layer", INT),
        keys=Numbered(""),
        grows=Count(Formula("mode.n")),
        max_members=3,
    ),
)

HIDDEN_INSIDE = (
    Choice(
        "mode",
        options=(
            Option("a", rows=(Input("n", INT, default=1),)),
            Option(
                "b",
                rows=(
                    Group(
                        "layers",
                        value=Output("layer", INT),
                        keys=Numbered(""),
                        grows=Count(Formula("n")),
                        max_members=3,
                    ),
                ),
            ),
        ),
    ),
)


def counted_by(choice: Choice) -> tuple[BodyRow, ...]:
    """A group of outputs counted by ``mode.n``, beside ``choice``."""
    return (
        choice,
        Group(
            "layers",
            value=Output("layer", INT),
            keys=Numbered(""),
            grows=Count(Formula("mode.n")),
            max_members=4,
        ),
    )


# Nothing stored for mode.n: the count reads its default under the chosen option.
NESTED_DEFAULT = counted_by(
    Choice("mode", options=(Option("a", rows=(Input("n", INT, default=2),)), Option("b")))
)

# Nothing stored for mode.n: the count reads the default the option's Use gives.
USE_DEFAULT = counted_by(
    Choice(
        "mode",
        options=(Option("a", rows=(Use("n", default=3),)), Option("b", rows=(Use("n"),))),
        shared=(Input("n", INT, default=1),),
    )
)


# Option a holds a group; b is chosen, so its size and rows read unknown and
# each count falls back to its minimum.
GROUP_UNCHOSEN = (
    Choice(
        "c",
        options=(
            Option(
                "a", rows=(Group("g", member=(Input("s", INT, default=1),), keys=Numbered("")),)
            ),
            Option("b"),
        ),
    ),
    Group(
        "o",
        value=Output("v", INT),
        keys=Numbered(""),
        grows=Count(Formula("len(c.g)")),
        min_members=1,
        max_members=5,
    ),
    Group(
        "p",
        value=Output("v", INT),
        keys=Numbered(""),
        grows=Count(Formula("sum(c.g.s)")),
        min_members=1,
        max_members=5,
    ),
)

# The count reads mode.n while b is chosen: unknown, so min_members.
UNKNOWN_COUNT = (
    Choice("mode", options=(Option("a", rows=(Input("n", INT, default=1),)), Option("b"))),
    Group(
        "layers",
        value=Output("layer", INT),
        keys=Numbered(""),
        grows=Count(Formula("mode.n")),
        min_members=2,
        max_members=3,
    ),
)

# The leader reads mode.k while b is chosen: unknown, so the first option.
UNKNOWN_LEADER = (
    Choice("mode", options=(Option("a", rows=(Input("k", STRING, default="y"),)), Option("b"))),
    Choice(
        "led",
        options=(Option("x", rows=(Input("w", INT, default=0),)), Option("y")),
        leader=Formula("mode.k"),
    ),
)


# Member 1 stores nothing for s: sum(g.s) reads its default, 2, plus member 2's 3.
MEMBER_DEFAULT = (
    Group("g", member=(Input("s", INT, default=2), Input("t", INT, default=0)), keys=Numbered("")),
    Group(
        "o",
        value=Output("v", INT),
        keys=Numbered(""),
        grows=Count(Formula("sum(g.s)")),
        max_members=9,
    ),
)


def selected_variant_cases() -> list[dict[str, object]]:
    variants = (
        Variant("image", TypeExpr.concrete(IMAGE_TYPE)),
        Variant("mask", TypeExpr.concrete(MASK_TYPE)),
        Variant("video", TypeExpr.concrete(VIDEO_TYPE)),
        Variant("alternate", TypeExpr.concrete(VIDEO_TYPE)),
    )
    result = Choice(
        "a_result",
        options=tuple(
            Option(key, rows=(Output(key, STRING),))
            for key in ("unknown", "image", "mask", "video", "alternate")
        ),
        leader=Formula(
            'selected_variant(z_input) if known(selected_variant(z_input)) else "unknown"'
        ),
    )
    found: list[dict[str, object]] = []
    for key, type_id in (
        ("image", IMAGE_TYPE),
        ("mask", MASK_TYPE),
        ("video", VIDEO_TYPE),
        ("alternate", VIDEO_TYPE),
    ):
        for linked in (False, True):
            found.append(
                case(
                    f"selected-variant/{key}-{'linked' if linked else 'retained'}",
                    (result, TypeChoice("z_input", variants=variants)),
                    stored={"z_input": LINK} if linked else {},
                    choices={"z_input": key},
                    inputs=[row("z_input", type_id)],
                    outputs=[f"a_result.{key}"],
                    chose={"a_result": key, "z_input": key},
                )
            )
    found.append(
        case(
            "selected-variant/effective-default-overrides-retained-key-without-input",
            (result, TypeChoice("z_input", variants=variants, default="image")),
            choices={"z_input": "video"},
            inputs=[row("z_input", IMAGE_TYPE)],
            outputs=["a_result.image"],
            chose={"a_result": "image", "z_input": "image"},
        )
    )
    found.append(
        case(
            "selected-variant/no-selection-is-unknown",
            (result, TypeChoice("z_input", variants=variants, required=False)),
            outputs=["a_result.unknown"],
            chose={"a_result": "unknown"},
        )
    )
    found.append(
        case(
            "selected-variant/invalid-selection-still-refused",
            (result, TypeChoice("z_input", variants=variants)),
            choices={"z_input": "removed"},
            refused="unknown variant 'removed'",
        )
    )
    for pin in (Input("z_input", STRING), TypeChoice("z_input", type=STRING, required=False)):
        found.append(
            case(
                f"selected-variant/refuses-{type(pin).__name__}",
                (result, pin),
                refused_at_load="selected_variant() takes the name of a closed TypeChoice input",
            )
        )
    for active in (False, True):
        source = Choice(
            "z_source",
            shared=(TypeChoice("z_input", variants=variants),),
            options=(Option("on", rows=(Use("z_input"),)), Option("off")),
            leader=Formula('"on" if enabled else "off"'),
        )
        scoped_result = Choice(
            "a_result",
            options=result.options,
            leader=Formula(
                "selected_variant(z_source.z_input) "
                'if known(selected_variant(z_source.z_input)) else "unknown"'
            ),
        )
        answer = "video" if active else "unknown"
        found.append(
            case(
                f"selected-variant/led-enclosing-choice-{'active' if active else 'inactive'}",
                (
                    scoped_result,
                    Input("enabled", TypeExpr.concrete(CORE_BOOLEAN), default=active),
                    source,
                ),
                choices={"z_source.z_input": "video"},
                inputs=[row("enabled", CORE_BOOLEAN, True, active)]
                + ([row("z_source.z_input", VIDEO_TYPE)] if active else []),
                outputs=[f"a_result.{answer}"],
                chose={"a_result": answer, "z_source": "on" if active else "off"}
                | ({"z_source.z_input": "video"} if active else {}),
            )
        )
    for restricted in (True, False):
        answer = "unknown" if restricted else "video"
        enclosing = Choice(
            "outer",
            shared=(
                Choice(
                    "inner",
                    options=(
                        Option("off"),
                        Option("on", rows=(TypeChoice("pin", variants=variants),)),
                    ),
                    leader=Formula('"on"'),
                ),
            ),
            options=(
                Option("restricted", rows=(Use("inner", only=("off",)),)),
                Option("unrestricted", rows=(Use("inner"),)),
            ),
        )
        consumers = tuple(
            Choice(
                name,
                options=result.options,
                leader=Formula(
                    "selected_variant(outer.inner.pin) "
                    'if known(selected_variant(outer.inner.pin)) else "unknown"'
                ),
            )
            for name in ("a_result", "z_result")
        )
        selection = "restricted" if restricted else "unrestricted"
        found.append(
            case(
                f"selected-variant/use-{selection}-before-and-after-consumers",
                (*consumers, enclosing),
                choices={"outer": selection, "outer.inner.pin": "video"},
                inputs=[] if restricted else [row("outer.inner.pin", VIDEO_TYPE)],
                outputs=[f"a_result.{answer}", f"z_result.{answer}"],
                chose={
                    "a_result": answer,
                    "z_result": answer,
                    "outer": selection,
                    "outer.inner": "off" if restricted else "on",
                }
                | ({} if restricted else {"outer.inner.pin": "video"}),
            )
        )
    found.append(
        case(
            "selected-variant/member-local-name",
            (
                Group(
                    "sources",
                    member=(result, TypeChoice("z_input", variants=variants)),
                    keys=Named(("first", "second")),
                ),
            ),
            stored={"sources.first.z_input": LINK, "sources.second.z_input": LINK},
            choices={"sources.first.z_input": "video", "sources.second.z_input": "mask"},
            inputs=[
                row("sources.first.z_input", VIDEO_TYPE),
                row("sources.second.z_input", MASK_TYPE),
            ],
            outputs=["sources.first.a_result.video", "sources.second.a_result.mask"],
            chose={
                "sources.first.a_result": "video",
                "sources.first.z_input": "video",
                "sources.second.a_result": "mask",
                "sources.second.z_input": "mask",
            },
        )
    )
    found.append(
        case(
            "selected-variant/counted-members-use-effective-default-without-stored-fields",
            (
                Group(
                    "sources",
                    member=(result, TypeChoice("z_input", variants=variants, default="image")),
                    keys=Named(("first", "second")),
                    grows=Count(Formula("2")),
                ),
            ),
            inputs=[
                row("sources.first.z_input", IMAGE_TYPE),
                row("sources.second.z_input", IMAGE_TYPE),
            ],
            outputs=["sources.first.a_result.image", "sources.second.a_result.image"],
            chose={
                "sources.first.a_result": "image",
                "sources.first.z_input": "image",
                "sources.second.a_result": "image",
                "sources.second.z_input": "image",
            },
        )
    )
    for key, type_id, size, areas, answer, output_type in (
        ("image", IMAGE_TYPE, "set", "each_one", "batch", "IMAGE"),
        ("mask", MASK_TYPE, "set", "each_one", "batch", "MASK"),
        ("video", VIDEO_TYPE, "set", "each_one", "list", "list<VIDEO>"),
        ("image", IMAGE_TYPE, "as_cropped", "each_one", "list", "list<IMAGE>"),
        ("mask", MASK_TYPE, "as_cropped", "each_one", "list", "list<MASK>"),
        ("video", VIDEO_TYPE, "as_cropped", "each_one", "list", "list<VIDEO>"),
        ("image", IMAGE_TYPE, "set", "around_all", "batch", "IMAGE"),
        ("mask", MASK_TYPE, "set", "around_all", "batch", "MASK"),
        ("video", VIDEO_TYPE, "set", "around_all", "batch", "VIDEO"),
        ("image", IMAGE_TYPE, "as_cropped", "around_all", "batch", "IMAGE"),
        ("mask", MASK_TYPE, "as_cropped", "around_all", "batch", "MASK"),
        ("video", VIDEO_TYPE, "as_cropped", "around_all", "batch", "VIDEO"),
    ):
        value_type = TypeExpr.variable("T")
        entry = case(
            f"selected-variant/crop-{key}-{areas}-{size}",
            (
                Choice(
                    "result_kind",
                    options=(
                        Option("batch", rows=(Output("result", value_type),)),
                        Option("list", rows=(Output("result", TypeExpr.list_of(value_type)),)),
                    ),
                    leader=Formula(
                        '"list" if areas == "each_one" and '
                        '(selected_variant(z_input) == "video" or size == "as_cropped") '
                        'else "batch"'
                    ),
                ),
                Input("areas", STRING, default=areas),
                Input("size", STRING, default=size),
                TypeChoice("z_input", variants=variants, type_variable="T"),
            ),
            stored={"z_input": LINK},
            choices={"z_input": key},
            inputs=[
                row("areas", CORE_STRING, True, areas),
                row("size", CORE_STRING, True, size),
                row("z_input", type_id),
            ],
            outputs=["result_kind.result"],
            chose={"result_kind": answer, "z_input": key},
        )
        entry["outputTypes"] = [output_type]
        found.append(entry)
    return found


def cases() -> list[dict[str, object]]:
    return [
        *selected_variant_cases(),
        case(
            "group-of-values/ids-are-group-dot-key-in-run-order",
            (Group("images", value=Input("image", STRING), keys=Numbered("image", start=0)),),
            stored={"images.image2": "b", "images.image0": "a"},
            inputs=[row("images.image2"), row("images.image0")],
        ),
        case(
            "group-of-records/ids-are-group-dot-key-dot-row",
            (
                Group(
                    "loras",
                    member=(Input("strength", FLOAT, default=1.0), Input("name", STRING)),
                    keys=Numbered(""),
                ),
            ),
            stored={"loras.3.name": "x", "loras.1.name": "y"},
            inputs=[
                row("loras.3.name"),
                row("loras.3.strength", CORE_FLOAT, True, 1.0),
                row("loras.1.name"),
                row("loras.1.strength", CORE_FLOAT, True, 1.0),
            ],
        ),
        case(
            "group/key-the-naming-rule-cannot-make-is-refused",
            (Group("g", value=Input("v", INT), keys=Named(("a", "b"))),),
            stored={"g.c": 1},
            refused="naming rule cannot make",
        ),
        case(
            "group/more-members-than-the-maximum-is-refused",
            (Group("g", value=Input("v", INT), keys=Numbered(""), max_members=2),),
            stored={"g.1": 1, "g.2": 2, "g.3": 3},
            refused="more than 2 members",
        ),
        case(
            "group-minimum/optional-rows-run-with-fewer-members",
            (
                Group(
                    "any",
                    value=Input("any", STRING, required=False),
                    keys=Numbered("any_", start=1, pad=2),
                    min_members=5,
                ),
            ),
            stored={"any.any_05": "x", "any.any_02": "y"},
            inputs=[row("any.any_05", required=False), row("any.any_02", required=False)],
        ),
        case(
            "group-minimum/a-required-row-with-fewer-members-is-refused-naming-the-group",
            (
                Group(
                    "pairs",
                    member=(Input("x", INT),),
                    keys=Numbered("m_", start=1, pad=2),
                    min_members=2,
                ),
            ),
            stored={"pairs.m_01.x": 1},
            refused="pairs needs at least 2 members; the run has 1",
        ),
        case(
            "group-minimum/optional-after-minimum-counts-the-run-order",
            (
                Group(
                    "g",
                    member=(Input("x", INT),),
                    keys=Numbered("m_", start=1, pad=2),
                    min_members=2,
                    optional_after_minimum=True,
                ),
            ),
            stored={"g.m_03.x": 3, "g.m_01.x": 1, "g.m_07.x": 7},
            inputs=[
                row("g.m_03.x", CORE_INT),
                row("g.m_01.x", CORE_INT),
                row("g.m_07.x", CORE_INT, required=False),
            ],
        ),
        case(
            "choice/shared-row-under-the-chosen-option-with-its-override",
            (SHARED_FORMAT,),
            choices={"format": "webm", "format.audio": "none"},
            inputs=[
                row("format.crf", CORE_INT, True, 31),
                row("format.deadline", CORE_STRING, True, "good"),
            ],
            chose={"format": "webm", "format.audio": "none"},
        ),
        case(
            "choice/nested-choice-rows-join-the-path",
            (SHARED_FORMAT,),
            choices={"format": "webm", "format.audio": "opus"},
            stored={"format.audio.bitrate": 128},
            inputs=[
                row("format.audio.bitrate", CORE_INT, True, 96),
                row("format.crf", CORE_INT, True, 31),
                row("format.deadline", CORE_STRING, True, "good"),
            ],
            chose={"format": "webm", "format.audio": "opus"},
        ),
        case(
            "choice/the-other-option-keeps-the-shared-row-id",
            (SHARED_FORMAT,),
            choices={"format": "mp4"},
            inputs=[row("format.crf", CORE_INT, True, 23)],
            chose={"format": "mp4"},
        ),
        case(
            "choice/an-option-key-is-a-stored-value-and-may-hold-spaces-and-hyphens",
            (
                Choice(
                    "resize",
                    options=(
                        Option("keep resolution"),
                        Option("scale-to fit", rows=(Input("width", INT, default=512),)),
                    ),
                ),
            ),
            choices={"resize": "scale-to fit"},
            inputs=[row("resize.width", CORE_INT, True, 512)],
            chose={"resize": "scale-to fit"},
        ),
        case(
            "group/the-runs-member-list-orders-members-with-no-stored-input",
            (
                Group(
                    "g",
                    member=(
                        Choice(
                            "c",
                            options=(Option("x"), Option("y", rows=(Input("v", INT, default=1),))),
                        ),
                    ),
                    keys=Numbered(""),
                ),
            ),
            stored={"g.1.c.v": 5},
            members={"g": ["2", "1"]},
            choices={"g.1.c": "y", "g.2.c": "y"},
            inputs=[row("g.2.c.v", CORE_INT, True, 1), row("g.1.c.v", CORE_INT, True, 1)],
            chose={"g.2.c": "y", "g.1.c": "y"},
        ),
        case(
            "choice/a-required-choice-with-nothing-stored-is-refused",
            (SHARED_FORMAT,),
            refused="has no stored option",
        ),
        case(
            "choice/an-optional-choice-with-nothing-chosen-has-no-rows",
            (
                Choice(
                    "extra",
                    options=(Option("on", rows=(Input("x", INT, default=0),)),),
                    required=False,
                ),
            ),
        ),
        case(
            "choice-leader/a-wired-pin-picks-the-option",
            LED,
            stored={"vae": LINK},
            inputs=[row("mode.tile", CORE_INT, True, 64), row("vae", CORE_INT, False)],
            chose={"mode": "decode"},
        ),
        case(
            "choice-leader/no-wire-picks-the-other-option",
            LED,
            inputs=[row("vae", CORE_INT, False)],
            chose={"mode": "plain"},
        ),
        case(
            "choice-leader/a-stored-key-that-disagrees-is-refused",
            LED,
            stored={"vae": LINK},
            choices={"mode": "plain"},
            refused="led by a formula",
        ),
        case(
            "group-count/members-are-the-first-keys-of-the-naming-rule",
            COUNTED,
            stored={"n": 2},
            inputs=[
                row("layers.1.w", CORE_INT, True, 0),
                row("layers.2.w", CORE_INT, True, 0),
                row("n", CORE_INT, True, 2),
            ],
        ),
        case(
            "group-count/a-count-above-the-maximum-uses-the-maximum",
            COUNTED,
            stored={"n": 5},
            inputs=[
                row("layers.1.w", CORE_INT, True, 0),
                row("layers.2.w", CORE_INT, True, 0),
                row("layers.3.w", CORE_INT, True, 0),
                row("n", CORE_INT, True, 2),
            ],
        ),
        case(
            "group-count/a-row-under-an-option-not-chosen-is-unknown-outside-the-choice",
            HIDDEN_OUTSIDE,
            stored={"mode.n": 2},
            choices={"mode": "b"},
            chose={"mode": "b"},
        ),
        case(
            "group-count/a-row-of-another-option-is-unknown-inside-the-choice",
            HIDDEN_INSIDE,
            stored={"mode.n": 2},
            choices={"mode": "b"},
            chose={"mode": "b"},
        ),
        case(
            "group-count/a-row-under-the-chosen-option-counts-by-its-default",
            NESTED_DEFAULT,
            choices={"mode": "a"},
            inputs=[row("mode.n", CORE_INT, True, 2)],
            outputs=["layers.1", "layers.2"],
            chose={"mode": "a"},
        ),
        case(
            "group-count/a-shared-row-counts-by-the-default-its-use-gives",
            USE_DEFAULT,
            choices={"mode": "a"},
            inputs=[row("mode.n", CORE_INT, True, 3)],
            outputs=["layers.1", "layers.2", "layers.3"],
            chose={"mode": "a"},
        ),
        case(
            "group-count/the-same-shared-row-keeps-its-own-default-under-another-option",
            USE_DEFAULT,
            choices={"mode": "b"},
            inputs=[row("mode.n", CORE_INT, True, 1)],
            outputs=["layers.1"],
            chose={"mode": "b"},
        ),
        case(
            "group-count/a-group-under-an-option-not-chosen-has-no-size",
            GROUP_UNCHOSEN,
            stored={"c.g.1.s": 4},
            members={"c.g": ["1"]},
            choices={"c": "b"},
            outputs=["o.1", "p.1"],
            chose={"c": "b"},
        ),
        case(
            "group-count/a-count-that-reads-unknown-gives-min-members",
            UNKNOWN_COUNT,
            stored={"mode.n": 3},
            choices={"mode": "b"},
            outputs=["layers.1", "layers.2"],
            chose={"mode": "b"},
        ),
        case(
            "choice-leader/a-leader-that-reads-unknown-gives-the-first-option",
            UNKNOWN_LEADER,
            stored={"mode.k": "y"},
            choices={"mode": "b"},
            inputs=[row("led.w", CORE_INT, True, 0)],
            chose={"mode": "b", "led": "x"},
        ),
        case(
            "group-count/a-member-row-with-nothing-stored-counts-by-its-default",
            MEMBER_DEFAULT,
            stored={"g.1.t": 5, "g.2.s": 3},
            inputs=[
                row("g.1.s", CORE_INT, True, 2),
                row("g.1.t", CORE_INT, True, 0),
                row("g.2.s", CORE_INT, True, 2),
                row("g.2.t", CORE_INT, True, 0),
            ],
            outputs=["o.1", "o.2", "o.3", "o.4", "o.5"],
        ),
        case(
            "group-outputs/an-output-in-a-member-exists-with-its-member",
            (
                Group(
                    "parts",
                    member=(Input("text", STRING), Output("shout", STRING)),
                    keys=Numbered(""),
                ),
            ),
            stored={"parts.2.text": "a"},
            inputs=[row("parts.2.text")],
            outputs=["parts.2.shout"],
        ),
        case(
            "group-outputs/a-group-of-outputs-takes-its-stored-membership",
            (Group("parts", value=Output("part", STRING), keys=Numbered("")),),
            members={"parts": ["2", "1"]},
            outputs=["parts.2", "parts.1"],
        ),
        case(
            "described/entries-become-rows-under-the-described-id",
            (Described("exposed", kinds=(Input("number", INT),), max_entries=4),),
            stored={
                "exposed": json.dumps({"entries": [{"id": "a", "label": "A", "kind": "number"}]}),
                "exposed.a": 5,
            },
            inputs=[row("exposed", CORE_STRING, False), row("exposed.a", CORE_INT)],
        ),
        case(
            "type-choice/the-chosen-variant-types-the-pin-and-adds-its-rows",
            (
                TypeChoice(
                    "pixels",
                    variants=(
                        Variant("int", INT, rows=(Input("scale", INT, default=1),)),
                        Variant("float", FLOAT),
                    ),
                ),
            ),
            choices={"pixels": "int"},
            inputs=[row("pixels", CORE_INT), row("pixels.scale", CORE_INT, True, 1)],
            chose={"pixels": "int"},
        ),
        case(
            "layout/sections-and-rows-open-no-scope",
            (
                Input("z", INT, default=0),
                Section(
                    "size",
                    rows=(
                        Row(
                            rows=(
                                Input("width", INT, default=8),
                                Input("height", INT, default=8),
                            )
                        ),
                    ),
                ),
            ),
            inputs=[
                row("height", CORE_INT, True, 8),
                row("width", CORE_INT, True, 8),
                row("z", CORE_INT, True, 0),
            ],
        ),
        case(
            f"depth/{MAX_DEPTH}-boxes-of-sections-groups-and-a-row-load",
            nested(MAX_DEPTH),
            stored=deep_stored(MAX_DEPTH),
            inputs=deep_ids(MAX_DEPTH),
        ),
        case(
            f"depth/{MAX_DEPTH + 1}-boxes-are-refused-when-the-pack-loads",
            nested(MAX_DEPTH + 1),
            refused_at_load=f"nests deeper than {MAX_DEPTH}",
        ),
        case(
            "ids/options-of-one-choice-may-each-hold-a-section-with-one-id",
            (
                Choice(
                    "format",
                    options=(
                        Option(
                            "png",
                            rows=(Section("advanced", rows=(Input("level", INT, default=6),)),),
                        ),
                        Option(
                            "exr",
                            rows=(Section("advanced", rows=(Input("half", INT, default=0),)),),
                        ),
                    ),
                ),
            ),
            choices={"format": "exr"},
            inputs=[row("format.half", CORE_INT, True, 0)],
            chose={"format": "exr"},
        ),
        case(
            "ids/options-of-one-choice-may-each-hold-a-note-with-one-id",
            (
                Choice(
                    "format",
                    options=(
                        Option("png", rows=(Note("about", "Lossless"),)),
                        Option(
                            "jpg", rows=(Note("about", "Lossy"), Input("quality", INT, default=90))
                        ),
                    ),
                ),
            ),
            choices={"format": "jpg"},
            inputs=[row("format.quality", CORE_INT, True, 90)],
            chose={"format": "jpg"},
        ),
        case(
            "shared/a-section-in-shared-is-refused-when-the-pack-loads",
            (
                Choice(
                    "format",
                    options=(Option("png", rows=(Use("level"),)),),
                    shared=(Section("level", rows=(Input("level", INT, default=6),)),),
                ),
            ),
            refused_at_load="in shared is layout",
        ),
        case(
            "shared/a-note-in-shared-is-refused-when-the-pack-loads",
            (
                Choice(
                    "format",
                    options=(Option("png", rows=(Use("about"),)),),
                    shared=(Note("about", "Lossless"),),
                ),
            ),
            refused_at_load="in shared holds no value",
        ),
        case(
            "counted/reading-across-a-counted-group-is-refused-when-the-pack-loads",
            (
                Input("n", INT, default=3),
                Group(
                    "g",
                    member=(Input("s", INT, default=2),),
                    keys=Numbered(""),
                    grows=Count(Formula("n")),
                    max_members=5,
                ),
                Group(
                    "o",
                    value=Output("v", INT),
                    keys=Numbered(""),
                    grows=Count(Formula("sum(g.s)")),
                    max_members=9,
                ),
            ),
            refused_at_load="is not built yet",
        ),
        case(
            "ids/one-option-may-not-hold-two-sections-with-one-id",
            (
                Choice(
                    "format",
                    options=(
                        Option(
                            "png",
                            rows=(
                                Section("advanced", rows=(Input("level", INT, default=6),)),
                                Section("advanced", rows=(Input("fast", INT, default=0),)),
                            ),
                        ),
                    ),
                ),
            ),
            refused_at_load="declared twice",
        ),
        case(
            "choice/a-use-may-not-make-a-choice-with-a-default-optional",
            (
                Choice(
                    "format",
                    options=(Option("webm", rows=(Use("audio", required=False),)),),
                    shared=(
                        Choice("audio", options=(Option("opus"), Option("none")), default="opus"),
                    ),
                ),
            ),
            refused_at_load="an optional choice cannot declare a default",
        ),
        case(
            "ids/a-group-and-an-input-of-one-scope-may-not-share-an-id",
            (
                Input("loras", INT, default=0),
                Group("loras", value=Input("v", INT), keys=Numbered("")),
            ),
            refused_at_load="loras",
        ),
        case(
            "member-label/key-in-a-numbered-group-is-refused",
            (
                Group(
                    "g",
                    value=Input("v", INT),
                    keys=Numbered(""),
                    member_label=Formula("key()"),
                ),
            ),
            refused_at_load="key()",
        ),
    ]


def _pack(type_id: str) -> TypeExpr:
    """A type a pack declares, which has no built-in constant."""
    return TypeExpr.concrete(type_id)


APP_WORKFLOW = (
    Input("app", STRING),
    Input("overrides", STRING, default="{}", widget=StringWidget(multiline=True)),
    Choice(
        "source",
        leader=Formula('"wired" if linked(app) else "picked"'),
        options=(
            Option(
                "picked",
                rows=(
                    Button(
                        "load_inputs",
                        "Load inputs",
                        steps=(
                            Call(
                                "app_pack.exposure", args=("app",), writes=("exposed", "overrides")
                            ),
                        ),
                    ),
                    Described(
                        "exposed",
                        max_entries=32,
                        kinds=(
                            Input("number", INT),
                            Input("decimal", FLOAT),
                            Input("toggle", TypeExpr.concrete(CORE_BOOLEAN)),
                            Input("text", STRING),
                            Input("choice", TypeExpr.concrete(CORE_COMBO)),
                            Input("color", STRING),
                            Input("wire", TypeExpr.variable("A")),
                            Output("result", TypeExpr.variable("A")),
                        ),
                    ),
                ),
            ),
            Option(
                "wired",
                rows=(
                    Group(
                        "generic_in",
                        grows=Count(Formula("4")),
                        keys=Numbered("input_", start=1),
                        member=(Input("value", TypeExpr.variable("A"), required=False),),
                    ),
                    Group(
                        "generic_out",
                        grows=Count(Formula("4")),
                        keys=Numbered("output_", start=1),
                        member=(Output("value", TypeExpr.variable("A")),),
                    ),
                ),
            ),
        ),
    ),
    Output("exposed_info", TypeExpr.concrete(DICT_TYPE), label="exposed"),
)

_AUDIO_OUT = TypeExpr.concrete(AUDIO_ENCODER_OUTPUT_TYPE)
_MASK = TypeExpr.concrete(MASK_TYPE)
INFINITE_TALK = (
    Choice(
        "mode",
        default="single_speaker",
        options=(
            Option("single_speaker"),
            Option(
                "two_speakers",
                rows=(
                    Input("audio_encoder_output_2", _AUDIO_OUT, required=False),
                    Input("mask_1", _MASK, required=False),
                    Input("mask_2", _MASK, required=False),
                ),
            ),
        ),
    ),
    *(
        Input(name, TypeExpr.concrete(type_id))
        for name, type_id in (
            ("model", "MODEL"),
            ("model_patch", "MODEL_PATCH"),
            ("positive", "CONDITIONING"),
            ("negative", "CONDITIONING"),
            ("vae", "VAE"),
        )
    ),
    Input("width", INT, default=832, widget=NumberWidget(min=16, max=16384, step=16)),
    Input("height", INT, default=480, widget=NumberWidget(min=16, max=16384, step=16)),
    Input("length", INT, default=81, widget=NumberWidget(min=1, max=16384, step=4)),
    Input("clip_vision_output", TypeExpr.concrete(CLIP_VISION_OUTPUT_TYPE), required=False),
    Input("start_image", TypeExpr.concrete(IMAGE_TYPE), required=False),
    Input("audio_encoder_output_1", _AUDIO_OUT),
    Input("audio_scale", FLOAT, default=1.0, widget=NumberWidget(min=-10.0, max=10.0, step=0.01)),
    Input("previous_frames", TypeExpr.concrete(IMAGE_TYPE), required=False),
    Section(
        "advanced",
        label="Advanced",
        rows=(
            Input("motion_frame_count", INT, default=9, widget=NumberWidget(min=1, max=33, step=1)),
        ),
    ),
    Output("model", TypeExpr.concrete(MODEL_TYPE)),
    Output("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
    Output("negative", TypeExpr.concrete(CONDITIONING_TYPE)),
    Output("latent", TypeExpr.concrete(LATENT_TYPE)),
    Output("trim_image", INT),
)


_ALGOS = ("nearest", "bilinear", "bicubic", "lanczos", "box", "hamming")


def _inpaint_size(row_id: str, default: int, low: int) -> Input:
    return Input(row_id, INT, default=default, widget=NumberWidget(min=low, max=16384, step=1))


def _inpaint_factor(row_id: str) -> Input:
    return Input(row_id, FLOAT, default=1.0, widget=NumberWidget(min=0.01, max=100.0, step=0.01))


def _combo(row_id: str, default: str, options: tuple[str, ...], required: bool = True) -> Input:
    return Input(
        row_id,
        TypeExpr.concrete(CORE_COMBO),
        required=required,
        default=default,
        widget=ComboWidget(options=options),
    )


_BOOLEAN = TypeExpr.concrete(CORE_BOOLEAN)
INPAINT_CROP = (
    Input("image", TypeExpr.concrete(IMAGE_TYPE)),
    _combo("downscale_algorithm", "bilinear", _ALGOS),
    _combo("upscale_algorithm", "bicubic", _ALGOS),
    Input("preresize", _BOOLEAN, default=False),
    _combo(
        "preresize_mode",
        "ensure minimum resolution",
        (
            "ensure minimum resolution",
            "ensure maximum resolution",
            "ensure minimum and maximum resolution",
        ),
    ),
    _inpaint_size("preresize_min_width", 1024, 0),
    _inpaint_size("preresize_min_height", 1024, 0),
    _inpaint_size("preresize_max_width", 16384, 0),
    _inpaint_size("preresize_max_height", 16384, 0),
    Input("mask_fill_holes", _BOOLEAN, default=True),
    Input("mask_expand_pixels", INT, default=0, widget=NumberWidget(min=0, max=16384, step=1)),
    Input("mask_invert", _BOOLEAN, default=False),
    Input("mask_blend_pixels", INT, default=32, widget=NumberWidget(min=0, max=256, step=1)),
    Input(
        "mask_hipass_filter", FLOAT, default=0.1, widget=NumberWidget(min=0.0, max=1.0, step=0.01)
    ),
    Input("extend_for_outpainting", _BOOLEAN, default=False),
    _inpaint_factor("extend_up_factor"),
    _inpaint_factor("extend_down_factor"),
    _inpaint_factor("extend_left_factor"),
    _inpaint_factor("extend_right_factor"),
    Input(
        "context_from_mask_extend_factor",
        FLOAT,
        default=1.2,
        widget=NumberWidget(min=1.0, max=100.0, step=0.01),
    ),
    Input("output_resize_to_target_size", _BOOLEAN, default=True),
    _inpaint_size("output_target_width", 512, 64),
    _inpaint_size("output_target_height", 512, 64),
    _combo("output_padding", "32", ("0", "8", "16", "32", "64", "128", "256", "512")),
    _combo("device_mode", "cpu (compatible)", ("cpu (compatible)", "gpu (much faster)")),
    Input("mask", TypeExpr.concrete(MASK_TYPE), required=False),
    Input("optional_context_mask", TypeExpr.concrete(MASK_TYPE), required=False),
    Output("stitcher", _pack("STITCHER")),
    Output("cropped_image", TypeExpr.concrete(IMAGE_TYPE)),
    Output("cropped_mask", TypeExpr.concrete(MASK_TYPE)),
)

_ANCHORS = ("center", "top", "bottom", "left", "right")
_SIZE = NumberWidget(min=0, max=16384, step=1)


def _padding(choice_id: str, label: str, value_id: str, color_id: str) -> Choice:
    return Choice(
        choice_id,
        label=label,
        default="constant",
        options=(
            Option(
                "constant",
                rows=(
                    Input(
                        value_id,
                        FLOAT,
                        required=False,
                        default=0.0,
                        label="Value",
                        widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    ),
                    Section(
                        choice_id + "_advanced",
                        label="Advanced",
                        rows=(
                            Input(
                                color_id,
                                STRING,
                                required=False,
                                default="",
                                label="Color override",
                                widget=StringWidget(multiline=False),
                            ),
                        ),
                    ),
                ),
            ),
            Option("edge_average"),
            Option("edge_pixel"),
            Option("blurred_background"),
        ),
    )


_IMAGE_OR_MASK = TypeExpr.variable("input_type", (IMAGE_TYPE, MASK_TYPE))
RESIZE = (
    Input("image", _IMAGE_OR_MASK),
    Input("mask", TypeExpr.concrete(MASK_TYPE), required=False),
    Choice(
        "target",
        label="Target",
        default="dimensions",
        shared=(
            Input("width", INT, required=False, default=512, label="Width", widget=_SIZE),
            Input("height", INT, required=False, default=512, label="Height", widget=_SIZE),
            Input(
                "size",
                INT,
                required=False,
                default=512,
                label="Size",
                widget=NumberWidget(min=1, max=16384, step=1),
            ),
        ),
        options=(
            Option("dimensions", rows=(Use("width"), Use("height"))),
            Option("width", rows=(Use("width"),)),
            Option("height", rows=(Use("height"),)),
            Option("longest", rows=(Use("size"),)),
            Option("shortest", rows=(Use("size"),)),
            Option(
                "factor",
                rows=(
                    Input(
                        "factor",
                        FLOAT,
                        required=False,
                        default=1.0,
                        label="Scale factor",
                        widget=NumberWidget(min=0.01, max=64.0, step=0.01),
                    ),
                ),
            ),
            Option(
                "total_pixels",
                rows=(
                    Input(
                        "megapixels",
                        FLOAT,
                        required=False,
                        default=1.0,
                        label="Megapixels",
                        widget=NumberWidget(min=0.001, max=268.0, step=0.01),
                    ),
                    Section(
                        "target_advanced",
                        label="Advanced",
                        rows=(
                            Input(
                                "resolution_steps",
                                INT,
                                required=False,
                                default=1,
                                label="Resolution steps",
                                widget=NumberWidget(min=1, max=1024, step=1),
                            ),
                        ),
                    ),
                ),
            ),
            Option(
                "match",
                rows=(
                    Input(
                        "reference",
                        TypeExpr.union(IMAGE_TYPE, MASK_TYPE),
                        required=False,
                        label="Reference image or mask",
                    ),
                ),
            ),
            Option("multiple_cover"),
        ),
    ),
    Choice(
        "mode",
        label="Mode",
        default="stretch",
        shared=(_combo("mode_anchor", "center", _ANCHORS, required=False),),
        options=(
            Option("stretch"),
            Option("fit"),
            Option("fill", rows=(Use("mode_anchor"),)),
            Option(
                "pad",
                rows=(
                    Use("mode_anchor"),
                    _padding("mode_padding", "Padding style", "pad_value", "pad_color"),
                ),
            ),
        ),
    ),
    Choice(
        "divisibility",
        label="Divisibility finalization",
        default="none",
        shared=(_combo("final_anchor", "center", _ANCHORS, required=False),),
        options=(
            Option("none"),
            Option("nearest"),
            Option("crop", rows=(Use("final_anchor"),)),
            Option(
                "pad",
                rows=(
                    Use("final_anchor"),
                    _padding("final_padding", "Final pad", "final_pad_value", "final_pad_color"),
                ),
            ),
        ),
    ),
    Input(
        "multiple_of",
        INT,
        required=False,
        default=8,
        label="Multiple of",
        widget=NumberWidget(min=0, max=1024, step=1),
        visible=Formula('target == "multiple_cover" or divisibility != "none"'),
    ),
    Section(
        "advanced",
        label="Advanced",
        rows=(
            _combo("fit_rounding", "round", ("round", "floor"), required=False),
            _combo(
                "apply",
                "always",
                (
                    "always",
                    "only_if_bigger",
                    "only_if_smaller",
                    "only_if_bigger_area",
                    "only_if_smaller_area",
                ),
                required=False,
            ),
            _combo(
                "interpolation",
                "bilinear",
                ("nearest", "nearest-exact", "bilinear", "bicubic", "lanczos", "area"),
                required=False,
            ),
        ),
    ),
    Output("image", _IMAGE_OR_MASK, preview=True),
    Output("mask", TypeExpr.concrete(MASK_TYPE), optional=True, preview=True),
)


def example_cases() -> list[dict[str, object]]:
    """The section 11 gallery examples that use only what the tree builds,
    each with one stored state. Steps written as tuples in the gallery are
    the step classes here; fields the tree does not build are left out where
    they are layout, and listed on the pull request."""
    image, mask = TypeExpr.concrete(IMAGE_TYPE), TypeExpr.concrete(MASK_TYPE)
    boolean, combo = TypeExpr.concrete(CORE_BOOLEAN), TypeExpr.concrete(CORE_COMBO)
    return [
        case(
            "example/3-image-batch-splitter",
            (
                Input("images", image),
                Input(
                    "split_count",
                    INT,
                    default=4,
                    pin=False,
                    widget=NumberWidget(min=0, max=50, step=1),
                ),
                Group(
                    "images_out",
                    grows=Count(Formula("split_count")),
                    keys=Numbered("image_", start=1),
                    max_members=50,
                    member=(Output("image", image, label=Formula('"image " + str(index() + 1)')),),
                ),
                Output("remained", image),
            ),
            stored={"split_count": 2},
            inputs=[row("images", IMAGE_TYPE), row("split_count", CORE_INT, True, 4)],
            outputs=["images_out.image_1.image", "images_out.image_2.image", "remained"],
        ),
        case(
            "example/11-painter",
            (
                Input("image", image, widget=CustomWidgetDescriptor("alekpet.painter")),
                Input("images", image, required=False),
                Output("image", image),
                Output("mask", mask),
            ),
            inputs=[row("image", IMAGE_TYPE), row("images", IMAGE_TYPE, False)],
            outputs=["image", "mask"],
        ),
        case(
            "example/12-timestep-keyframe",
            (
                Input(
                    "start_percent",
                    FLOAT,
                    default=0.0,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                ),
                Input("prev_timestep_kf", _pack("TIMESTEP_KEYFRAME"), required=False),
                Input(
                    "strength",
                    FLOAT,
                    required=False,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=10.0, step=0.001),
                ),
                Input("cn_weights", _pack("CONTROL_NET_WEIGHTS"), required=False),
                Input("latent_keyframe", _pack("LATENT_KEYFRAME"), required=False),
                Input(
                    "null_latent_kf_strength",
                    FLOAT,
                    required=False,
                    default=0.0,
                    widget=NumberWidget(min=0.0, max=10.0, step=0.001),
                ),
                Input("inherit_missing", boolean, required=False, default=True),
                Input(
                    "guarantee_steps",
                    INT,
                    required=False,
                    default=1,
                    widget=NumberWidget(min=0, max=9007199254740991),
                ),
                Input("mask_optional", mask, required=False, label="mask"),
                Output("TIMESTEP_KF", _pack("TIMESTEP_KEYFRAME")),
            ),
            inputs=[
                row("cn_weights", "CONTROL_NET_WEIGHTS", False),
                row("guarantee_steps", CORE_INT, False, 1),
                row("inherit_missing", CORE_BOOLEAN, False, True),
                row("latent_keyframe", "LATENT_KEYFRAME", False),
                row("mask_optional", MASK_TYPE, False),
                row("null_latent_kf_strength", CORE_FLOAT, False, 0.0),
                row("prev_timestep_kf", "TIMESTEP_KEYFRAME", False),
                row("start_percent", CORE_FLOAT, True, 0.0),
                row("strength", CORE_FLOAT, False, 1.0),
            ],
            outputs=["TIMESTEP_KF"],
        ),
        case(
            "example/14-kling-text-to-video",
            (
                Input("prompt", STRING, widget=StringWidget(multiline=True)),
                Input("negative_prompt", STRING, widget=StringWidget(multiline=True)),
                Input("cfg_scale", FLOAT, default=1.0, widget=NumberWidget(min=0.0, max=1.0)),
                Input(
                    "aspect_ratio",
                    combo,
                    default="16:9",
                    widget=ComboWidget(options=("16:9", "9:16", "1:1")),
                ),
                Input(
                    "mode",
                    combo,
                    default="pro mode / 5s duration / kling-v2-5-turbo",
                    widget=ComboWidget(
                        options=(
                            "pro mode / 5s duration / kling-v2-5-turbo",
                            "pro mode / 10s duration / kling-v2-5-turbo",
                        )
                    ),
                ),
                Output("video", TypeExpr.concrete(VIDEO_TYPE)),
                Output("video_id", STRING),
                Output("duration", STRING),
            ),
            inputs=[
                row("aspect_ratio", CORE_COMBO, True, "16:9"),
                row("cfg_scale", CORE_FLOAT, True, 1.0),
                row("mode", CORE_COMBO, True, "pro mode / 5s duration / kling-v2-5-turbo"),
                row("negative_prompt"),
                row("prompt"),
            ],
            outputs=["duration", "video", "video_id"],
        ),
        case(
            "example/15-replace-text-regex",
            (
                Input("string", STRING, widget=StringWidget(multiline=True)),
                Input("regex_pattern", STRING, widget=StringWidget(multiline=True)),
                Input("replace", STRING, widget=StringWidget(multiline=True)),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input("case_insensitive", boolean, required=False, default=True),
                        Input("multiline", boolean, required=False, default=False),
                        Input("dotall", boolean, required=False, default=False),
                        Input(
                            "count",
                            INT,
                            required=False,
                            default=0,
                            widget=NumberWidget(min=0, max=100),
                        ),
                    ),
                ),
                Output("STRING", STRING),
            ),
            inputs=[
                row("case_insensitive", CORE_BOOLEAN, False, True),
                row("count", CORE_INT, False, 0),
                row("dotall", CORE_BOOLEAN, False, False),
                row("multiline", CORE_BOOLEAN, False, False),
                row("regex_pattern"),
                row("replace"),
                row("string"),
            ],
            outputs=["STRING"],
        ),
        case(
            "example/5-text-switch-case",
            (
                Input(
                    "switch_cases",
                    STRING,
                    default="",
                    widget=StringWidget(
                        multiline=True,
                        dynamic_prompts=False,
                        placeholder="case_1:output_1\ncase_2:output_2",
                    ),
                ),
                Input("default_value", STRING, default=""),
                Input("delimiter", STRING, default=":"),
                Input("condition", STRING, default=""),
                Output("STRING", STRING),
            ),
            inputs=[
                row("condition", CORE_STRING, True, ""),
                row("default_value", CORE_STRING, True, ""),
                row("delimiter", CORE_STRING, True, ":"),
                row("switch_cases", CORE_STRING, True, ""),
            ],
            outputs=["STRING"],
        ),
        case(
            "example/6-wanvideo-decode-tiles",
            (
                Input("vae", _pack("WANVAE")),
                Input("samples", TypeExpr.concrete(LATENT_TYPE)),
                Input("enable_vae_tiling", boolean, default=False),
                *(
                    Input(
                        tile_id,
                        INT,
                        default=default,
                        widget=NumberWidget(min=low, max=high, step=8),
                    )
                    for tile_id, default, low, high in (
                        ("tile_x", 272, 40, 2048),
                        ("tile_y", 272, 40, 2048),
                        ("tile_stride_x", 144, 32, 2040),
                        ("tile_stride_y", 128, 32, 2040),
                    )
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    rows=(
                        Input(
                            "normalization",
                            combo,
                            required=False,
                            default="default",
                            widget=ComboWidget(options=("default", "minmax", "none")),
                        ),
                    ),
                ),
                Output("images", image),
            ),
            inputs=[
                row("enable_vae_tiling", CORE_BOOLEAN, True, False),
                row("normalization", CORE_COMBO, False, "default"),
                row("samples", LATENT_TYPE),
                row("tile_stride_x", CORE_INT, True, 144),
                row("tile_stride_y", CORE_INT, True, 128),
                row("tile_x", CORE_INT, True, 272),
                row("tile_y", CORE_INT, True, 272),
                row("vae", "WANVAE"),
            ],
            outputs=["images"],
        ),
        case(
            "example/7-app-workflow-picked",
            APP_WORKFLOW,
            stored={
                "app": "upscale.app.json",
                "source.exposed": json.dumps(
                    {
                        "entries": [
                            {"id": "steps", "label": "Steps", "kind": "number"},
                            {"id": "upscaled", "label": "Upscaled", "kind": "result"},
                        ]
                    }
                ),
                "source.exposed.steps": 20,
            },
            inputs=[
                row("app"),
                row("overrides", CORE_STRING, True, "{}"),
                row("source.exposed", CORE_STRING, False),
                row("source.exposed.steps", CORE_INT),
            ],
            outputs=["exposed_info", "source.exposed.upscaled"],
            chose={"source": "picked"},
        ),
        case(
            "example/7-app-workflow-wired",
            APP_WORKFLOW,
            stored={"app": {"link": True}},
            inputs=[
                row("app"),
                row("overrides", CORE_STRING, True, "{}"),
                *(row(f"source.generic_in.input_{n}.value", None, False) for n in range(1, 5)),
            ],
            outputs=[
                "exposed_info",
                *(f"source.generic_out.output_{n}.value" for n in range(1, 5)),
            ],
            chose={"source": "wired"},
        ),
        case(
            "example/10-prompt-relay-timeline",
            (
                Input("model", TypeExpr.concrete(MODEL_TYPE)),
                Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                Input("latent", TypeExpr.concrete(LATENT_TYPE)),
                Input("global_prompt", STRING, default="", widget=StringWidget(multiline=True)),
                Input(
                    "max_frames",
                    INT,
                    default=129,
                    widget=NumberWidget(min=1, max=10000, step=1),
                ),
                Input(
                    "timeline_data",
                    STRING,
                    default="",
                    widget=CustomWidgetDescriptor(
                        "promptrelay.timeline",
                        writes={
                            "prompts": "local_prompts",
                            "lengths": "segment_lengths",
                        },
                        reads={"frames": "max_frames", "fps": "fps", "units": "time_units"},
                    ),
                ),
                Input("local_prompts", STRING, default="", hidden=True),
                Input("segment_lengths", STRING, default="", hidden=True),
                Input(
                    "epsilon",
                    FLOAT,
                    default=1e-3,
                    widget=NumberWidget(min=1e-6, max=0.99, step=1e-4),
                ),
                Input(
                    "fps",
                    FLOAT,
                    required=False,
                    default=24.0,
                    widget=NumberWidget(min=0.1, max=240.0, step=0.1),
                ),
                Input(
                    "time_units",
                    combo,
                    required=False,
                    default="frames",
                    widget=ComboWidget(options=("frames", "seconds")),
                ),
                Input("relay_options", _pack("RELAY_OPTIONS"), required=False),
                Output("model", TypeExpr.concrete(MODEL_TYPE)),
                Output("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
            ),
            inputs=[
                row("clip", CLIP_TYPE),
                row("epsilon", CORE_FLOAT, True, 1e-3),
                row("fps", CORE_FLOAT, False, 24.0),
                row("global_prompt", CORE_STRING, True, ""),
                row("latent", LATENT_TYPE),
                row("local_prompts", CORE_STRING, True, ""),
                row("max_frames", CORE_INT, True, 129),
                row("model", MODEL_TYPE),
                row("relay_options", "RELAY_OPTIONS", False),
                row("segment_lengths", CORE_STRING, True, ""),
                row("time_units", CORE_COMBO, False, "frames"),
                row("timeline_data", CORE_STRING, True, ""),
            ],
            outputs=["model", "positive"],
        ),
        case(
            "example/17-wan-infinite-talk-two-speakers",
            INFINITE_TALK,
            choices={"mode": "two_speakers"},
            inputs=[
                row("audio_encoder_output_1", AUDIO_ENCODER_OUTPUT_TYPE),
                row("audio_scale", CORE_FLOAT, True, 1.0),
                row("clip_vision_output", CLIP_VISION_OUTPUT_TYPE, False),
                row("height", CORE_INT, True, 480),
                row("length", CORE_INT, True, 81),
                row("mode.audio_encoder_output_2", AUDIO_ENCODER_OUTPUT_TYPE, False),
                row("mode.mask_1", MASK_TYPE, False),
                row("mode.mask_2", MASK_TYPE, False),
                row("model", MODEL_TYPE),
                row("model_patch", MODEL_PATCH_TYPE),
                row("motion_frame_count", CORE_INT, True, 9),
                row("negative", CONDITIONING_TYPE),
                row("positive", CONDITIONING_TYPE),
                row("previous_frames", IMAGE_TYPE, False),
                row("start_image", IMAGE_TYPE, False),
                row("vae", VAE_TYPE),
                row("width", CORE_INT, True, 832),
            ],
            outputs=["latent", "model", "negative", "positive", "trim_image"],
            chose={"mode": "two_speakers"},
        ),
        case(
            "example/21-minimax-reference-prompt",
            (
                Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                Input("vae", TypeExpr.concrete(VAE_TYPE), required=False),
                Input("audio_vae", TypeExpr.concrete(VAE_TYPE), required=False),
                Input(
                    "prompt",
                    STRING,
                    widget=StringWidget(multiline=True, dynamic_prompts=True),
                ),
                Input("width", INT, default=1344, widget=NumberWidget(min=32, max=16384, step=32)),
                Input("height", INT, default=768, widget=NumberWidget(min=32, max=16384, step=32)),
                Input("length", INT, default=124, widget=NumberWidget(min=5, max=3600, step=17)),
                Input(
                    "ref_image_size",
                    combo,
                    default="match",
                    widget=ComboWidget(options=("match", "max")),
                ),
                Group(
                    "ref_images",
                    keys=Numbered("ref_image_", start=1),
                    max_members=9,
                    member_label=Formula('"Picture " + str(index() + 1)'),
                    member=(Input("image", image, required=False),),
                ),
                Group(
                    "ref_videos",
                    keys=Numbered("ref_video_", start=1),
                    max_members=3,
                    member_label=Formula('"Video " + str(index() + 1)'),
                    member=(
                        Input("frames", image, required=False),
                        Input("audio", TypeExpr.concrete(AUDIO_TYPE), required=False),
                    ),
                ),
                Group(
                    "ref_audios",
                    keys=Numbered("ref_audio_", start=1),
                    max_members=3,
                    member_label=Formula('"Audio " + str(index() + 1)'),
                    member=(Input("audio", TypeExpr.concrete(AUDIO_TYPE), required=False),),
                ),
                Output("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
                Output("LATENT", TypeExpr.concrete(LATENT_TYPE)),
            ),
            stored={"ref_images.ref_image_2.image": {"link": True}},
            members={"ref_images": ["ref_image_2", "ref_image_1"], "ref_videos": ["ref_video_1"]},
            inputs=[
                row("audio_vae", VAE_TYPE, False),
                row("clip", CLIP_TYPE),
                row("height", CORE_INT, True, 768),
                row("length", CORE_INT, True, 124),
                row("prompt"),
                row("ref_image_size", CORE_COMBO, True, "match"),
                row("ref_images.ref_image_2.image", IMAGE_TYPE, False),
                row("ref_images.ref_image_1.image", IMAGE_TYPE, False),
                row("ref_videos.ref_video_1.audio", AUDIO_TYPE, False),
                row("ref_videos.ref_video_1.frames", IMAGE_TYPE, False),
                row("vae", VAE_TYPE, False),
                row("width", CORE_INT, True, 1344),
            ],
            outputs=["LATENT", "positive"],
        ),
        case(
            "example/2-inpaint-crop",
            INPAINT_CROP,
            inputs=[
                row("context_from_mask_extend_factor", CORE_FLOAT, True, 1.2),
                row("device_mode", CORE_COMBO, True, "cpu (compatible)"),
                row("downscale_algorithm", CORE_COMBO, True, "bilinear"),
                row("extend_down_factor", CORE_FLOAT, True, 1.0),
                row("extend_for_outpainting", CORE_BOOLEAN, True, False),
                row("extend_left_factor", CORE_FLOAT, True, 1.0),
                row("extend_right_factor", CORE_FLOAT, True, 1.0),
                row("extend_up_factor", CORE_FLOAT, True, 1.0),
                row("image", IMAGE_TYPE),
                row("mask", MASK_TYPE, False),
                row("mask_blend_pixels", CORE_INT, True, 32),
                row("mask_expand_pixels", CORE_INT, True, 0),
                row("mask_fill_holes", CORE_BOOLEAN, True, True),
                row("mask_hipass_filter", CORE_FLOAT, True, 0.1),
                row("mask_invert", CORE_BOOLEAN, True, False),
                row("optional_context_mask", MASK_TYPE, False),
                row("output_padding", CORE_COMBO, True, "32"),
                row("output_resize_to_target_size", CORE_BOOLEAN, True, True),
                row("output_target_height", CORE_INT, True, 512),
                row("output_target_width", CORE_INT, True, 512),
                row("preresize", CORE_BOOLEAN, True, False),
                row("preresize_max_height", CORE_INT, True, 16384),
                row("preresize_max_width", CORE_INT, True, 16384),
                row("preresize_min_height", CORE_INT, True, 1024),
                row("preresize_min_width", CORE_INT, True, 1024),
                row("preresize_mode", CORE_COMBO, True, "ensure minimum resolution"),
                row("upscale_algorithm", CORE_COMBO, True, "bicubic"),
            ],
            outputs=["cropped_image", "cropped_mask", "stitcher"],
        ),
        case(
            "example/9-multi-image-loader",
            (
                Group(
                    "images",
                    reorderable=True,
                    keys=Numbered("image_", start=1),
                    member=(
                        Input("image", image),
                        Output("image", image, label=Formula('"image_" + str(index() + 1)')),
                    ),
                ),
                Input("width", INT, default=0, widget=NumberWidget(min=0, max=8192, step=1)),
                Input("height", INT, default=0, widget=NumberWidget(min=0, max=8192, step=1)),
                Input(
                    "interpolation",
                    combo,
                    default="lanczos",
                    widget=ComboWidget(
                        options=(
                            "lanczos",
                            "nearest",
                            "bilinear",
                            "bicubic",
                            "area",
                            "nearest-exact",
                        )
                    ),
                ),
                Input(
                    "resize_method",
                    combo,
                    default="keep proportion",
                    widget=ComboWidget(
                        options=("keep proportion", "stretch", "pad", "pad green", "crop")
                    ),
                ),
                Input("multiple_of", INT, default=32, widget=NumberWidget(min=0, max=512, step=1)),
                Input(
                    "img_compression", INT, default=18, widget=NumberWidget(min=0, max=100, step=1)
                ),
                Output("multi_output", image),
            ),
            stored={"images.image_2.image": {"link": True}, "images.image_1.image": {"link": True}},
            members={"images": ["image_2", "image_1"]},
            inputs=[
                row("height", CORE_INT, True, 0),
                row("images.image_2.image", IMAGE_TYPE),
                row("images.image_1.image", IMAGE_TYPE),
                row("img_compression", CORE_INT, True, 18),
                row("interpolation", CORE_COMBO, True, "lanczos"),
                row("multiple_of", CORE_INT, True, 32),
                row("resize_method", CORE_COMBO, True, "keep proportion"),
                row("width", CORE_INT, True, 0),
            ],
            outputs=["images.image_2.image", "images.image_1.image", "multi_output"],
        ),
        case(
            "example/16-resize-image-or-mask-pad",
            RESIZE,
            choices={
                "target": "dimensions",
                "mode": "pad",
                "mode.mode_padding": "constant",
                "divisibility": "none",
            },
            inputs=[
                row("apply", CORE_COMBO, False, "always"),
                row("fit_rounding", CORE_COMBO, False, "round"),
                row("image", None),
                row("interpolation", CORE_COMBO, False, "bilinear"),
                row("mask", MASK_TYPE, False),
                row("mode.mode_anchor", CORE_COMBO, False, "center"),
                row("mode.mode_padding.pad_color", CORE_STRING, False, ""),
                row("mode.mode_padding.pad_value", CORE_FLOAT, False, 0.0),
                row("multiple_of", CORE_INT, False, 8),
                row("target.height", CORE_INT, False, 512),
                row("target.width", CORE_INT, False, 512),
            ],
            outputs=["image", "mask"],
            chose={
                "divisibility": "none",
                "mode": "pad",
                "mode.mode_padding": "constant",
                "target": "dimensions",
            },
        ),
        case(
            "example/16-resize-image-or-mask-total-pixels",
            RESIZE,
            choices={"target": "total_pixels", "mode": "fit", "divisibility": "crop"},
            inputs=[
                row("apply", CORE_COMBO, False, "always"),
                row("divisibility.final_anchor", CORE_COMBO, False, "center"),
                row("fit_rounding", CORE_COMBO, False, "round"),
                row("image", None),
                row("interpolation", CORE_COMBO, False, "bilinear"),
                row("mask", MASK_TYPE, False),
                row("multiple_of", CORE_INT, False, 8),
                row("target.megapixels", CORE_FLOAT, False, 1.0),
                row("target.resolution_steps", CORE_INT, False, 1),
            ],
            outputs=["image", "mask"],
            chose={"divisibility": "crop", "mode": "fit", "target": "total_pixels"},
        ),
        case(
            "example/24-translate-with-a-button",
            (
                Input(
                    "from_translate",
                    combo,
                    default="auto",
                    widget=ComboWidget(options=("auto", "de", "en", "fr", "ja")),
                ),
                Input(
                    "to_translate",
                    combo,
                    default="en",
                    widget=ComboWidget(options=("de", "en", "fr", "ja")),
                ),
                Input("manual_translate", boolean, default=False),
                Button(
                    "translate",
                    "Manual Translate",
                    enabled=Formula("manual_translate"),
                    disabled_reason=(
                        "Manual translate is off. The translation works when you press Run."
                    ),
                    steps=(
                        Call(
                            "translate_pack.translate_now",
                            args=("text", "from_translate", "to_translate"),
                            writes=("text",),
                        ),
                    ),
                ),
                Input(
                    "text",
                    STRING,
                    widget=StringWidget(multiline=True, placeholder="Input prompt"),
                ),
                Output("text", STRING),
            ),
            inputs=[
                row("from_translate", CORE_COMBO, True, "auto"),
                row("manual_translate", CORE_BOOLEAN, True, False),
                row("text"),
                row("to_translate", CORE_COMBO, True, "en"),
            ],
            outputs=["text"],
        ),
        case(
            "example/18-lora-stack",
            (
                Input("model", TypeExpr.concrete(MODEL_TYPE), required=False),
                Input("clip", TypeExpr.concrete(CLIP_TYPE), required=False),
                Input(
                    "separate_clip",
                    boolean,
                    default=False,
                    label="Separate model and clip strength",
                ),
                Group(
                    "loras",
                    grows="button",
                    keys=Numbered("lora_", start=1),
                    member=(
                        Row(
                            rows=(
                                Input("on", boolean, default=True),
                                Input(
                                    "lora",
                                    TypeExpr.concrete(ASSET_TYPE),
                                    pin=False,
                                    widget=AssetWidget(kind="model/lora"),
                                ),
                                Input(
                                    "strength",
                                    FLOAT,
                                    default=1.0,
                                    pin=False,
                                    label=Formula('"Model" if separate_clip else "Strength"'),
                                    widget=NumberWidget(step=0.05, precision=2),
                                ),
                                Input(
                                    "clip_strength",
                                    FLOAT,
                                    default=1.0,
                                    automatic=Formula("strength"),
                                    pin=False,
                                    visible=Formula("separate_clip"),
                                    label="Clip",
                                    widget=NumberWidget(step=0.05, precision=2),
                                ),
                            )
                        ),
                    ),
                ),
                Button(
                    "toggle_all",
                    "Toggle all",
                    steps=(SetEach("loras", "on", Formula("not all(loras.on)")),),
                ),
                Output("MODEL", TypeExpr.concrete(MODEL_TYPE)),
                Output("CLIP", TypeExpr.concrete(CLIP_TYPE)),
            ),
            stored={
                "separate_clip": True,
                "loras.lora_1.strength": 0.75,
                "loras.lora_2.strength": 0.5,
                "loras.lora_2.clip_strength": 0.2,
            },
            members={"loras": ["lora_1", "lora_2"]},
            inputs=[
                row("clip", CLIP_TYPE, False),
                row("loras.lora_1.clip_strength", CORE_FLOAT, True, 1.0),
                row("loras.lora_1.lora", ASSET_TYPE),
                row("loras.lora_1.on", CORE_BOOLEAN, True, True),
                row("loras.lora_1.strength", CORE_FLOAT, True, 1.0),
                row("loras.lora_2.clip_strength", CORE_FLOAT, True, 1.0),
                row("loras.lora_2.lora", ASSET_TYPE),
                row("loras.lora_2.on", CORE_BOOLEAN, True, True),
                row("loras.lora_2.strength", CORE_FLOAT, True, 1.0),
                row("model", MODEL_TYPE, False),
                row("separate_clip", CORE_BOOLEAN, True, False),
            ],
            outputs=["CLIP", "MODEL"],
            automatic={"loras.lora_1.clip_strength": [0.75, "worked-out"]},
        ),
        case(
            "example/23-seed-with-reuse",
            (
                Input(
                    "seed",
                    INT,
                    default=0,
                    widget=NumberWidget(min=-1125899906842624, max=1125899906842624),
                    after_run="randomize",
                ),
                Button(
                    "new_fixed_random",
                    "New fixed random",
                    steps=(SetMode("seed", "fixed"), Randomize("seed")),
                ),
                Output("SEED", INT),
            ),
            inputs=[row("seed", CORE_INT, True, 0)],
            outputs=["SEED"],
        ),
    ]


def automatic_cases() -> list[dict[str, object]]:
    """Fields that declare ``automatic``: the value in use of each one with
    nothing stored and no wire, as ``[value, "worked-out" | "default"]``."""
    a = Input("a", FLOAT, default=2.0)
    doubled = Input("b", FLOAT, default=1.0, automatic=Formula("a * 2"))
    return [
        case(
            "automatic/worked-out-from-another-field",
            (a, doubled),
            stored={"a": 5.0},
            inputs=[row("a", CORE_FLOAT, True, 2.0), row("b", CORE_FLOAT, True, 1.0)],
            automatic={"b": [10.0, "worked-out"]},
        ),
        case(
            "automatic/a-stored-value-is-fixed",
            (a, doubled),
            stored={"a": 5.0, "b": 10.0},
            inputs=[row("a", CORE_FLOAT, True, 2.0), row("b", CORE_FLOAT, True, 1.0)],
            automatic={},
        ),
        case(
            "automatic/a-wired-field-is-not-worked-out",
            (a, doubled),
            stored={"b": LINK},
            inputs=[row("a", CORE_FLOAT, True, 2.0), row("b", CORE_FLOAT, True, 1.0)],
            automatic={},
        ),
        case(
            "automatic/reading-a-wired-field-gives-the-default",
            (a, doubled),
            stored={"a": LINK},
            inputs=[row("a", CORE_FLOAT, True, 2.0), row("b", CORE_FLOAT, True, 1.0)],
            automatic={"b": [1.0, "default"]},
        ),
        case(
            "automatic/a-failing-formula-gives-the-default",
            (
                Input("rate", FLOAT, default=48.0),
                Input("divisor", INT, default=2),
                Input("fps", FLOAT, default=24.0, automatic=Formula("rate / divisor")),
            ),
            stored={"divisor": 0},
            inputs=[
                row("divisor", CORE_INT, True, 2),
                row("fps", CORE_FLOAT, True, 24.0),
                row("rate", CORE_FLOAT, True, 48.0),
            ],
            automatic={"fps": [24.0, "default"]},
        ),
        case(
            "automatic/an-exactly-whole-decimal-fills-a-whole-number-field",
            (a, Input("n", INT, default=3, automatic=Formula("a * 2"))),
            inputs=[row("a", CORE_FLOAT, True, 2.0), row("n", CORE_INT, True, 3)],
            automatic={"n": [4, "worked-out"]},
        ),
        case(
            "automatic/a-decimal-that-is-not-whole-for-a-whole-number-gives-the-default",
            (a, Input("n", INT, default=3, automatic=Formula("a / 4"))),
            inputs=[row("a", CORE_FLOAT, True, 2.0), row("n", CORE_INT, True, 3)],
            automatic={"n": [3, "default"]},
        ),
        case(
            "automatic/a-whole-number-fills-a-decimal-field",
            (
                Input("n", INT, default=3),
                Input("x", FLOAT, default=1.0, automatic=Formula("n * 2")),
            ),
            inputs=[row("n", CORE_INT, True, 3), row("x", CORE_FLOAT, True, 1.0)],
            automatic={"x": [6.0, "worked-out"]},
        ),
        case(
            "automatic/a-formula-reads-the-worked-out-value-of-another",
            (
                a,
                doubled,
                Input("c", FLOAT, default=0.0, automatic=Formula("b + 1")),
            ),
            stored={"a": 5.0},
            inputs=[
                row("a", CORE_FLOAT, True, 2.0),
                row("b", CORE_FLOAT, True, 1.0),
                row("c", CORE_FLOAT, True, 0.0),
            ],
            automatic={"b": [10.0, "worked-out"], "c": [11.0, "worked-out"]},
        ),
        case(
            "automatic/outside-the-limits-is-used-as-it-is",
            (
                a,
                Input(
                    "b",
                    FLOAT,
                    default=1.0,
                    automatic=Formula("a * 100"),
                    widget=NumberWidget(min=1, max=10),
                ),
            ),
            inputs=[row("a", CORE_FLOAT, True, 2.0), row("b", CORE_FLOAT, True, 1.0)],
            automatic={"b": [200.0, "worked-out"]},
        ),
        case(
            "automatic/a-choice-not-in-the-options-gives-the-default",
            (
                Input("name", STRING, default="slow"),
                Input(
                    "mode",
                    TypeExpr.concrete(CORE_COMBO),
                    default="fast",
                    automatic=Formula("name"),
                    widget=ComboWidget(options=("fast", "slow")),
                ),
            ),
            stored={"name": "medium"},
            inputs=[row("mode", CORE_COMBO, True, "fast"), row("name", CORE_STRING, True, "slow")],
            automatic={"mode": ["fast", "default"]},
        ),
        case(
            "automatic/each-member-works-out-its-own",
            (
                Group(
                    "g",
                    keys=Numbered("m", start=1),
                    member=(
                        Input("s", FLOAT, default=1.0),
                        Input("t", FLOAT, default=1.0, automatic=Formula("s")),
                    ),
                ),
            ),
            stored={"g.m1.s": 0.25, "g.m2.s": 0.5, "g.m2.t": 0.1},
            members={"g": ["m1", "m2"]},
            inputs=[
                row("g.m1.s", CORE_FLOAT, True, 1.0),
                row("g.m1.t", CORE_FLOAT, True, 1.0),
                row("g.m2.s", CORE_FLOAT, True, 1.0),
                row("g.m2.t", CORE_FLOAT, True, 1.0),
            ],
            automatic={"g.m1.t": [0.25, "worked-out"]},
        ),
        case(
            "automatic/a-lookup-argument-of-none-gives-the-default-without-a-call",
            (
                Input("name", STRING, default="x"),
                Input(
                    "fps", FLOAT, default=24.0, automatic=Lookup("cases.case_rate", args=("name",))
                ),
            ),
            stored={"name": None},
            inputs=[row("fps", CORE_FLOAT, True, 24.0), row("name", CORE_STRING, True, "x")],
            automatic={"fps": [24.0, "default"]},
            lookup_calls=[],
        ),
    ]


def render() -> str:
    data = {
        "schemaVersion": SCHEMA_WIRE_VERSION,
        "cases": [*cases(), *automatic_cases(), *example_cases()],
    }
    return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    text = render()
    if parser.parse_args().check:
        if OUTPUT.read_text("ascii") != text:
            print(f"{OUTPUT} differs from the generator", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(text, "ascii")
    return 0


if __name__ == "__main__":
    sys.exit(main())
