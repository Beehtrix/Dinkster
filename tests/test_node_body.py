from typing import Any, cast

import pytest
from dinkster_assets.model import AssetRef
from dinkster_schema import TextCompletionSource
from dinkster_schema.body import ASSET_REF_CLASS, CallContext, lookup, pack_function


@lookup
def loras_in(folder: str, strength: float) -> list[str]:
    return [folder] * int(strength)


@lookup
def loras_by_name(folder: str) -> dict[str, str]:
    return {folder: folder}


@lookup
def loras_named(folder: str) -> list[str]:
    return [folder]


@lookup
def widest(folder: str) -> int | None:
    return len(folder) or None


@pack_function
def bake_note(count: int) -> dict[str, object]:
    return {"note": str(count)}


@pack_function
def missing_answer(count: int):
    return {"note": str(count)}


def unmarked(count: int) -> dict[str, object]:
    return {"note": str(count)}


def test_lookup_asset_parameter_names_the_class_execute_receives() -> None:
    # The schema matches the annotation by module and name so it needs no
    # dependency on dinkster-assets; this keeps the string on the real class.
    assert (AssetRef.__module__, AssetRef.__qualname__) == ASSET_REF_CLASS


def test_preview_places_a_surface_without_changing_the_execution_interface() -> None:
    from dinkster_schema import Input, NodeSchema, Output, Preview, Section, TypeExpr, elaborate
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    number = TypeExpr.concrete("FLOAT")
    expression = Input("expression", TypeExpr.concrete("STRING"), default="a * 3")
    a = Input("a", number, default=7.0)
    result = Output("result", number)
    plain = NodeSchema("test.math", body=(expression, a, result))
    placed = NodeSchema("test.math", body=(expression, Preview(), a, result))
    decoded = schema_from_wire(schema_to_wire(placed))
    assert decoded.body == placed.body
    assert schema_signature(decoded) == schema_signature(plain)
    effective = elaborate(decoded, {})
    assert [row.id for row in effective.inputs] == ["a", "expression"]
    assert [row.id for row in effective.outputs] == ["result"]
    with pytest.raises(ValueError, match="one Preview"):
        NodeSchema("test.two", body=(Preview(), Preview("second")))
    with pytest.raises(ValueError, match="top level"):
        NodeSchema("test.nested", body=(Section("values", rows=(Preview(),)),))


def test_choice_outputs_keep_their_id_while_changing_type() -> None:
    from dinkster_schema import elaborate
    from dinkster_schema.body import Choice, Option
    from dinkster_schema.model import NodeSchema, Output, TypeExpr

    image = TypeExpr.concrete("IMAGE")
    images = TypeExpr.list_of(image)
    schema = NodeSchema(
        "test.load",
        body=(
            Choice(
                "load_as",
                options=(
                    Option("list", rows=(Output("images", images),)),
                    Option("batch", rows=(Output("images", image),)),
                ),
            ),
        ),
    )
    for key, expected in (("list", images), ("batch", image)):
        effective = elaborate(schema, {}, slot_variants={"load_as": key})
        assert [(row.id, row.type) for row in effective.outputs] == [("load_as.images", expected)]
    with pytest.raises(ValueError, match="declared twice"):
        NodeSchema(
            "test.bad",
            body=(
                Choice(
                    "load_as",
                    options=(
                        Option("batch", rows=(Output("images", image), Output("images", image))),
                    ),
                ),
            ),
        )


def test_each_declared_field_moves_the_signatures_its_class_names() -> None:
    from tools.probe_declaration_signatures import main

    lines: list[str] = []
    assert main(lines.append) == 0, "\n".join(line for line in lines if "DIFFERS" in line)


def test_output_follows_first_present_member_without_constraining_later_media() -> None:
    from dinkster_schema import elaborate
    from dinkster_schema.body import Group, Numbered
    from dinkster_schema.model import Input, NodeSchema, Output, TypeExpr
    from dinkster_schema.solve import bind_type_variables, resolved_type_id
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    media = TypeExpr.variable("media", ("IMAGE", "MASK"))
    schema = NodeSchema(
        "test.stitch",
        body=(
            Output("out", media, type_from_first="items"),
            Group(
                "items",
                value=Input("item", media, required=False),
                keys=Numbered("item", start=0),
                grows="link",
                min_members=1,
                max_members=50,
                independent_types=True,
                optional_after_minimum=True,
            ),
        ),
    )
    schema = schema_from_wire(schema_to_wire(schema))
    for members, expected in (
        ((), None),
        (("item0",), "IMAGE"),
        (("item0", "item7"), "IMAGE"),
        (("item7",), "MASK"),
        (("item7", "item0"), "MASK"),
    ):
        received = {f"items.{key}": "IMAGE" if key == "item0" else "MASK" for key in members}
        effective = elaborate(schema, received, {"items": members})
        bindings = bind_type_variables(effective.inputs, received)
        assert resolved_type_id(effective.outputs[0].type, bindings) == expected
        assert effective.outputs[0].type.types == ("IMAGE", "MASK")
        for spec in effective.inputs:
            assert resolved_type_id(spec.type, bindings) == received[spec.id]


def test_a_body_schema_takes_a_replaced_body_and_derives_its_inputs_again() -> None:
    from dataclasses import replace

    from dinkster_schema.body import Row, Section, replace_rows
    from dinkster_schema.model import Input, NodeSchema, TypeExpr

    int_type = TypeExpr.concrete("INT")
    schema = NodeSchema(
        "test.provider",
        body=(
            Input("a", int_type, default=0),
            Section(
                "advanced",
                rows=(
                    Row(
                        rows=(
                            Input("provider", int_type, default=1),
                            Input("b", int_type, default=0),
                        )
                    ),
                ),
            ),
        ),
    )
    shown = replace(
        schema,
        body=replace_rows(schema.body, {"provider": Input("provider", int_type, default=7)}),
    )
    provider = shown.input("provider")
    assert provider is not None and provider.default == 7
    assert [spec.id for spec in shown.inputs] == ["a", "provider", "b"]
    with pytest.raises(ValueError, match="not both"):
        NodeSchema("test.both", body=schema.body, inputs=(Input("z", int_type),))


def test_identity_replacement_migrates_into_a_body_with_groups_and_choices() -> None:
    from dinkster_graph import Graph, GraphNode
    from dinkster_graph.migrate import migrate_node_replacements
    from dinkster_schema.body import Choice, Group, Named, Numbered, Option, Section, Use
    from dinkster_schema.identity import with_identity_replacement
    from dinkster_schema.model import Input, NodeSchema, Output, TypeExpr
    from dinkster_schema.replace import validate_replacement_references

    text = TypeExpr.concrete("STRING")
    number = TypeExpr.concrete("INT")
    audio = Choice(
        "audio",
        options=(Option("none"), Option("opus", rows=(Input("bitrate", number, default=96),))),
    )
    schema = with_identity_replacement(
        NodeSchema(
            "new.save",
            body=(
                Section("advanced", rows=(Input("seed", number, default=0),)),
                Group("images", value=Input("image", text), keys=Numbered("image", start=0)),
                Group(
                    "loras",
                    member=(Input("name", text), Input("strength", number, default=1)),
                    keys=Named(("first", "second")),
                ),
                Choice(
                    "format",
                    options=(
                        Option("mp4", rows=(Use("crf"),)),
                        Option("webm", rows=(Use("crf", default=31), audio)),
                    ),
                    shared=(Input("crf", number, default=23),),
                ),
                Output("file", text),
            ),
        ),
        "Old.Save",
    )
    old = GraphNode(
        "Old.Save",
        {
            "seed": 3,
            "images.image2": "b",
            "images.image0": "a",
            "loras.second.name": "x",
            "loras.second.strength": 2,
            "format": "webm",
            "format.crf": 30,
            "format.audio": "opus",
            "format.audio.bitrate": 128,
        },
    )
    assert validate_replacement_references({"new.save": schema}) == ()
    migrated = migrate_node_replacements(Graph({"n": old}), {"new.save": schema}).nodes["n"]
    assert isinstance(migrated, GraphNode)
    assert migrated.node_type == "new.save"
    assert dict(migrated.slot_variants) == {"format": "webm", "format.audio": "opus"}
    # The chosen keys move to the stored choices; every other value keeps its id.
    values = {key: value for key, value in old.inputs.items() if key not in migrated.slot_variants}
    assert {key: migrated.inputs[key] for key in values} == values
    # Member order survives: image2 was stored before image0.
    assert [key for key in migrated.inputs if key.startswith("images.")] == [
        "images.image2",
        "images.image0",
    ]


def test_identity_replacement_migrates_a_fixed_input_to_the_default_type_choice() -> None:
    from dinkster_graph import Graph, GraphNode, Link
    from dinkster_graph.migrate import migrate_node_replacements
    from dinkster_schema import elaborate
    from dinkster_schema.body import TypeChoice, Variant
    from dinkster_schema.identity import with_identity_replacement
    from dinkster_schema.model import Input, NodeSchema, Output, TypeExpr

    image = TypeExpr.concrete("IMAGE")
    integer = TypeExpr.concrete("INT")
    schema = with_identity_replacement(
        NodeSchema(
            "new.save",
            body=(
                TypeChoice(
                    "images",
                    variants=(
                        Variant("many", TypeExpr.list_of(image)),
                        Variant("one", image, rows=(Input("quality", integer, default=73),)),
                    ),
                    type_variable="T",
                    default="one",
                ),
                Input("prefix", TypeExpr.concrete("STRING"), default="image"),
                Output("images", TypeExpr.variable("T")),
            ),
        ),
        "Old.Save",
    )
    source = Link("load", "image")
    graph = Graph(
        {
            "save": GraphNode("Old.Save", {"images": source, "prefix": "holiday"}),
            "sink": GraphNode("sink", {"image": Link("save", "images")}),
        }
    )
    migrated = migrate_node_replacements(graph, {schema.node_type: schema})
    saved = migrated.nodes["save"]
    assert isinstance(saved, GraphNode)
    assert saved.node_type == "new.save"
    assert dict(saved.inputs) == {"images": source, "prefix": "holiday", "images.quality": 73}
    assert dict(saved.slot_variants) == {"images": "one"}
    assert migrated.nodes["sink"].inputs["image"] == Link("save", "images")
    effective = elaborate(schema, saved.inputs, slot_variants=saved.slot_variants)
    assert effective.inputs[0].type == image
    assert effective.outputs[0].type == image


def test_identity_replacement_offers_only_the_options_a_use_names() -> None:
    from dinkster_schema.body import Choice, Option, Use
    from dinkster_schema.identity import with_identity_replacement
    from dinkster_schema.model import NodeSchema

    codec = Choice("codec", options=(Option("h264"), Option("vp9"), Option("av1")))
    mp4 = Option("mp4", rows=(Use("codec", only=("h264", "av1")),))
    webm = Option("webm", rows=(Use("codec", only=("vp9",)),))
    schema = with_identity_replacement(
        NodeSchema("new.save", body=(Choice("format", (mp4, webm), shared=(codec,)),)),
        "Old.Save",
    )
    offered = {case.slot_variants for case in schema.replacements[0].cases}
    assert offered == {
        (("format", "mp4"), ("format.codec", "h264")),
        (("format", "mp4"), ("format.codec", "av1")),
        (("format", "webm"), ("format.codec", "vp9")),
    }


def test_a_fields_change_applies_only_steps_that_set_fields_and_may_read_previous() -> None:
    from dinkster_schema import elaborate
    from dinkster_schema.body import Button, Choice, Formula, Keep, Option, Reset, Set, Toggle, Use
    from dinkster_schema.model import Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    float_type = TypeExpr.concrete("FLOAT")
    x = Input("x", float_type, default=0.0)
    convert = (
        Set("x", Formula('x / 100 if previous(unit) == "percent" else x * 100')),
        Keep(("x",), Formula('previous(unit) == "pixels"'), "No conversion is available."),
    )
    unit = Choice("unit", (Option("pixels"), Option("percent")), on_edit=convert)
    schema = NodeSchema("test.crop", body=(x, unit, Input("y", float_type, on_edit=(Reset("x"),))))
    back = schema_from_wire(schema_to_wire(schema))
    assert back.body == schema.body
    assert schema_signature(schema) == schema_signature(
        NodeSchema("test.crop", body=(x, Choice("unit", unit.options), Input("y", float_type)))
    )
    with pytest.raises(ValueError, match="unit on_edit: Toggle is not allowed"):
        NodeSchema("test.toggle", body=(x, Choice("unit", unit.options, on_edit=(Toggle("x"),))))
    with pytest.raises(ValueError, match="previous"):
        NodeSchema("test.button", body=(x, Button("convert", "Convert", steps=convert)))

    inherited = (Reset("x"),)
    replaced = (Set("x", Formula("previous(x) + x")),)
    shared = Input("unit", float_type, default=1.0, on_edit=inherited)
    placed = Choice(
        "box",
        shared=(shared, x),
        options=(
            Option("inherit", rows=(Use("unit"), Use("x"))),
            Option("replace", rows=(Use("unit", on_edit=replaced), Use("x"))),
            Option("clear", rows=(Use("unit", on_edit=()), Use("x"))),
        ),
        default="replace",
    )
    for selection, expected in (("inherit", inherited), ("replace", replaced), ("clear", ())):
        restored = schema_from_wire(schema_to_wire(NodeSchema("test.placed", body=(placed,))))
        effective = elaborate(restored, {}, slot_variants={"box": selection})
        assert (
            next(field for field in effective.inputs if field.id == "box.unit").on_edit == expected
        )

    for override, expected in (
        (Use("unit"), replaced),
        (Use("unit", on_edit=()), ()),
        (Use("unit", on_edit=inherited), inherited),
    ):
        outer = Choice(
            "mode",
            shared=(placed,),
            options=(Option("crop", rows=(Use("box", inside=(override,)),)),),
        )
        restored = schema_from_wire(schema_to_wire(NodeSchema("test.inner", body=(outer,))))
        effective = elaborate(restored, {}, slot_variants={"mode": "crop", "mode.box": "replace"})
        assert (
            next(field for field in effective.inputs if field.id == "mode.box.unit").on_edit
            == expected
        )

    for target in (Input("field", float_type), Choice("field", (Option("one"),))):
        steps = (Toggle("field"),) if isinstance(target, Input) else ()
        with pytest.raises(
            ValueError, match="Toggle is not allowed|on_edit applies to a shared input"
        ):
            NodeSchema(
                "test.refused",
                body=(
                    Choice(
                        "mode",
                        shared=(target,),
                        options=(Option("one", rows=(Use("field", on_edit=steps),)),),
                    ),
                ),
            )


def test_input_and_output_labels_and_visible_take_formulas_outside_the_signature() -> None:
    from dinkster_schema.body import Formula
    from dinkster_schema.model import Input, NodeSchema, Output, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    int_type = TypeExpr.concrete("INT")
    mode = Input("mode", TypeExpr.concrete("BOOLEAN"), default=False)
    plain = (mode, Input("x", int_type), Output("y", int_type))
    schema = NodeSchema(
        "test.shown",
        body=(
            mode,
            Input("x", int_type, label=Formula('"Width" if mode else "Size"')),
            Output("y", int_type, label=Formula('"W" if mode else "S"'), visible=Formula("mode")),
        ),
    )
    wire = schema_to_wire(schema)
    rows = cast("list[dict[str, object]]", wire["body"])
    output = next(row for row in rows if row.get("id") == "y")
    assert output["label"] == {"formula": '"W" if mode else "S"'}
    assert output["visible"] == {"formula": "mode"}
    assert schema_from_wire(wire).body == schema.body
    assert schema_signature(schema) == schema_signature(NodeSchema("test.shown", body=plain))
    with pytest.raises(ValueError, match="missing"):
        NodeSchema("test.unknown", body=(mode, Output("y", int_type, visible=Formula("missing"))))
    with pytest.raises(ValueError, match="text or a Formula"):
        Output("y", int_type, label=cast("Any", 3))


def test_text_formula_fallbacks_round_trip_without_changing_execution_identity() -> None:
    from dataclasses import replace

    from dinkster_schema.body import Button, Formula, Note, Reset
    from dinkster_schema.elaborate import elaborate
    from dinkster_schema.model import (
        Input,
        NodeSchema,
        NumberWidget,
        Output,
        StringWidget,
        TypeExpr,
    )
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    string = TypeExpr.concrete("STRING")
    hint = Formula("'Describe the ' + subject", fallback="Describe the picture")
    subject = Input("subject", string, default="cat")
    prompt = Input("prompt", string, default="", label=hint, widget=StringWidget(placeholder=hint))
    schema = NodeSchema(
        "test.hint",
        body=(subject, prompt, Note("summary", hint), Button("clear", hint, (Reset("prompt"),))),
        title_suffix=hint,
    )
    wire = schema_to_wire(schema)
    expected = {"formula": "'Describe the ' + subject", "fallback": "Describe the picture"}
    rows = cast("list[dict[str, Any]]", wire["body"])
    assert rows[1]["widget"]["placeholder"] == expected
    assert (
        rows[1]["label"] == rows[2]["text"] == rows[3]["label"] == wire["titleSuffix"] == expected
    )
    assert schema_from_wire(wire) == schema
    plain = replace(schema, body=(subject, Input("prompt", string, default="")), title_suffix="")
    assert schema_signature(schema) == schema_signature(plain)
    assert schema_signature(elaborate(schema, {"subject": "cat"}, {}, {})) == schema_signature(
        elaborate(plain, {"subject": "cat"}, {}, {})
    )

    for fallback in (None, ""):
        changed = replace(prompt, widget=StringWidget(placeholder=Formula(hint.text, fallback)))
        changed_schema = replace(schema, body=(subject, changed))
        encoded = schema_to_wire(changed_schema)
        descriptor = cast("list[dict[str, Any]]", encoded["body"])[1]["widget"]["placeholder"]
        assert descriptor == {"formula": hint.text, **({"fallback": ""} if fallback == "" else {})}
        assert schema_from_wire(encoded) == changed_schema

    for widget in (
        NumberWidget(min=Formula("1", fallback="one")),
        NumberWidget(step=2, offset=Formula("1", fallback="one")),
        StringWidget(completions=(TextCompletionSource(Formula("['cat']", fallback="cat")),)),
    ):
        socket = string if isinstance(widget, StringWidget) else TypeExpr.concrete("INT")
        with pytest.raises(ValueError, match="fallback.*text presentation"):
            NodeSchema("test.bad_hint", body=(Input("value", socket, widget=widget),))
    with pytest.raises(ValueError, match="fallback.*text presentation"):
        replace(schema, body=(subject, replace(prompt, visible=Formula("True", fallback="yes"))))
    with pytest.raises(ValueError, match="fallback.*text presentation"):
        Output("result", TypeExpr.concrete("INT"), mirror=Formula("1", fallback="one"))
    mirrored = NodeSchema(
        "test.mirrored_hint",
        body=(Output("result", TypeExpr.concrete("INT"), mirror=Formula("1")),),
    )
    bad_mirror = schema_to_wire(mirrored)
    cast("list[dict[str, Any]]", bad_mirror["body"])[0]["mirror"]["fallback"] = "one"
    with pytest.raises(ValueError, match="fallback.*text presentation"):
        schema_from_wire(bad_mirror)
    with pytest.raises(ValueError, match="fallback must be text"):
        Formula("subject", fallback=cast("Any", 42))
    for malformed in (None, 7, {"formula": "subject", "fallback": "hint", "extra": True}):
        bad = schema_to_wire(schema)
        cast("list[dict[str, Any]]", bad["body"])[1]["widget"]["placeholder"] = (
            malformed
            if isinstance(malformed, dict)
            else {"formula": "subject", "fallback": malformed}
        )
        with pytest.raises(ValueError):
            schema_from_wire(bad)


def test_read_only_and_disabled_inputs_are_layout_and_may_read_editor_only_state() -> None:
    from dinkster_schema.body import Formula, State
    from dinkster_schema.model import Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    int_type = TypeExpr.concrete("INT")
    locked = State("locked", TypeExpr.concrete("BOOLEAN"), default=False, part_of_run=False)
    plain = NodeSchema("test.blocked", body=(locked, Input("x", int_type), Input("y", int_type)))
    schema = NodeSchema(
        "test.blocked",
        body=(
            locked,
            Input("x", int_type, read_only=Formula("locked")),
            Input(
                "y",
                int_type,
                disabled=True,
                disabled_reason=Formula('"Set by x" if x > 0 else ""'),
            ),
        ),
    )
    wire = schema_to_wire(schema)
    rows = {row.get("id"): row for row in cast("list[dict[str, object]]", wire["body"])}
    assert rows["x"]["readOnly"] == {"formula": "locked"}
    assert "disabled" not in rows["x"] and "disabledReason" not in rows["x"]
    assert rows["y"]["disabled"] is True
    assert rows["y"]["disabledReason"] == {"formula": '"Set by x" if x > 0 else ""'}
    assert "readOnly" not in rows["y"]
    assert schema_from_wire(wire).body == schema.body
    assert schema_signature(schema) == schema_signature(plain)
    with pytest.raises(ValueError, match="missing"):
        NodeSchema("test.unknown", body=(Input("x", int_type, disabled=Formula("missing")),))
    with pytest.raises(ValueError, match="read_only must be a bool or a Formula"):
        Input("x", int_type, read_only=cast("Any", "yes"))
    with pytest.raises(ValueError, match="text or a Formula"):
        Input("x", int_type, disabled_reason=cast("Any", 3))


def test_an_editor_names_the_rows_it_writes_and_reads_where_it_stands() -> None:
    from dinkster_schema.body import Choice, Editor, Group, Numbered, Option, Row, State
    from dinkster_schema.model import (
        CompositorWidget,
        Input,
        MountWidget,
        NodeSchema,
        Output,
        SaveTargetWidget,
        TypeExpr,
    )
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire
    from dinkster_values import CustomWidgetDescriptor

    int_type = TypeExpr.concrete("INT")
    state = State("viewport_state", TypeExpr.concrete("STRING"), part_of_run=False)
    width = Input("width", int_type, default=512)
    mode = Choice("mode", (Option("a", rows=(Input("inner", int_type),)), Option("b")))
    viewport = Editor(
        "viewport",
        CustomWidgetDescriptor(
            "LOAD_3D",
            {"zoom": 2},
            writes={"state": "viewport_state", "size": "mode.inner"},
            reads={"width": "width", "mode": "mode"},
        ),
    )
    compositor = Editor("canvas", CompositorWidget(writes={"value": "width"}))
    body = (width, state, mode, viewport, compositor, Output("out", int_type))
    schema = NodeSchema("test.editor", body=body)
    wire = schema_to_wire(schema)
    rows = cast("list[dict[str, object]]", wire["body"])
    by_id = {row.get("id"): row for row in rows}
    assert by_id["viewport"]["widget"] == {
        "type": "LOAD_3D",
        "zoom": 2,
        "writes": {"state": "viewport_state", "size": "mode.inner"},
        "reads": {"width": "width", "mode": "mode"},
    }
    assert by_id["canvas"]["widget"] == {"type": "COMPOSITOR", "writes": {"value": "width"}}
    assert schema_from_wire(wire).body == schema.body
    # Layout: no stored interface, no signature.
    bare = NodeSchema("test.editor", body=(width, state, mode, Output("out", int_type)))
    assert schema.inputs == bare.inputs
    assert schema_signature(schema) == schema_signature(bare)
    # A member's editor names the member's rows.
    in_member = Editor("e", CompositorWidget(reads={"w": "width"}))
    NodeSchema("test.member", body=(Group("items", member=(width, in_member), keys=Numbered("")),))

    refused = {
        "writes 'mode', which is no Input or State": Editor(
            "e", CustomWidgetDescriptor("LOAD_3D", writes={"state": "mode"})
        ),
        "names no row here: 'missing'": Editor(
            "e", CustomWidgetDescriptor("LOAD_3D", reads={"model": "missing"})
        ),
        "names no row here: 'inner'": Editor(
            "e", CustomWidgetDescriptor("LOAD_3D", reads={"model": "inner"})
        ),
    }
    for message, editor in refused.items():
        with pytest.raises(ValueError, match=message):
            NodeSchema("test.refused", body=(width, state, mode, editor))
    with pytest.raises(ValueError, match="editor e is declared twice"):
        NodeSchema("test.twice", body=(width, in_member, in_member))
    with pytest.raises(ValueError, match="names no row in writes or reads"):
        Editor("e", CompositorWidget())
    with pytest.raises(ValueError, match="in both writes and reads"):
        CompositorWidget(writes={"value": "width"}, reads={"size": "width"})
    with pytest.raises(ValueError, match="Row holds Input, Button and Note rows only"):
        Row(cast("Any", (width, compositor)))
    own = CustomWidgetDescriptor("RESOLUTION", reads={"width": "width"})
    with pytest.raises(ValueError, match="names its own input"):
        NodeSchema("test.own", body=(Input("width", int_type, widget=own),))
    NodeSchema(
        "test.other",
        body=(width, Input("height", int_type, widget=own)),
    )

    mount = Input("mount", TypeExpr.union("MOUNT", "STRING"), required=False, widget=MountWidget())
    name = Input("filename_prefix", TypeExpr.concrete("STRING"), default="renders/portrait")
    target = Editor(
        "target", SaveTargetWidget(".png", writes={"mount": "mount", "name": "filename_prefix"})
    )
    save = NodeSchema("test.save", body=(mount, name, target))
    restored = schema_from_wire(schema_to_wire(save))
    assert restored.body == save.body
    assert restored.inputs == (mount, name)
    assert schema_signature(save) == schema_signature(NodeSchema("test.save", body=(mount, name)))
    with pytest.raises(ValueError, match="names no row here: 'missing'"):
        NodeSchema(
            "test.refused",
            body=(mount, name, Editor("e", SaveTargetWidget(reads={"name": "missing"}))),
        )
    with pytest.raises(ValueError, match="in both writes and reads"):
        SaveTargetWidget(writes={"mount": "mount"}, reads={"name": "mount"})
    with pytest.raises(ValueError, match="mount widget requires"):
        Input("mount", TypeExpr.union("MOUNT", "INT"), widget=MountWidget())


def test_a_state_outside_the_run_is_kept_but_never_read_by_the_engine() -> None:
    from dinkster_schema.body import (
        Choice,
        Count,
        Formula,
        Group,
        Note,
        Numbered,
        Option,
        Rule,
        State,
    )
    from dinkster_schema.model import Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    int_type = TypeExpr.concrete("INT")
    last = State("last_width", int_type, default=0, part_of_run=False)
    x = Input("x", int_type, default=0)
    shown = Note("was", Formula('"was " + str(last_width)'))
    schema = NodeSchema("test.crop", body=(x, last, shown))
    assert [spec.id for spec in schema.inputs] == ["x"]
    assert schema_from_wire(schema_to_wire(schema)).body == schema.body
    assert schema_signature(schema) == schema_signature(NodeSchema("test.crop", body=(x,)))
    # A derived formula carries the read into the engine-worked formula that uses it.
    derived = {"wide": Formula("last_width > 100")}
    refused = {
        "choice mode leader": (
            Choice("mode", (Option("a"), Option("b")), leader=Formula('"a" if wide else "b"')),
        ),
        "group items count": (
            Group(
                "items",
                value=Input("v", int_type),
                keys=Numbered(""),
                grows=Count(Formula("last_width")),
            ),
        ),
    }
    for where, rows in refused.items():
        with pytest.raises(ValueError, match=f"{where}: reads 'last_width'"):
            NodeSchema("test.refused", body=(x, last, *rows), derived=derived)
    with pytest.raises(ValueError, match="validate rule: reads 'last_width'"):
        NodeSchema(
            "test.rule",
            body=(x, last),
            validate=(Rule(Formula("x <= last_width"), "too wide"),),
        )


def test_a_field_not_sent_is_kept_but_never_read_by_the_engine() -> None:
    from dinkster_schema.body import Choice, Formula, Option, Rule
    from dinkster_schema.model import Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    int_type = TypeExpr.concrete("INT")
    x = Input("x", int_type, default=0)
    last = Input("last_width", int_type, default=0, pin=False, sent=False)
    schema = NodeSchema("test.unsent", body=(x, last))
    assert [spec.id for spec in schema.inputs] == ["x"]
    wire = schema_to_wire(schema)
    assert {"id": "last_width", "sent": False}.items() <= cast("Any", wire["body"])[1].items()
    assert schema_from_wire(wire).body == schema.body
    assert schema_signature(schema) == schema_signature(NodeSchema("test.unsent", body=(x,)))
    with pytest.raises(ValueError, match="not sent cannot be wired"):
        Input("last_width", int_type, default=0, sent=False)
    leader = Choice(
        "mode", (Option("a"), Option("b")), leader=Formula('"a" if last_width else "b"')
    )
    with pytest.raises(ValueError, match="choice mode leader: reads 'last_width'.*sent=False"):
        NodeSchema("test.refused", body=(x, last, leader))
    with pytest.raises(ValueError, match="validate rule: reads 'last_width'"):
        NodeSchema(
            "test.rule",
            body=(x, last),
            validate=(Rule(Formula("x < last_width"), "no"),),
        )


def test_group_key_formulas_use_current_member_order_and_inactive_scope() -> None:
    from dinkster_schema.automatic import work_out_automatic
    from dinkster_schema.body import Choice, Formula, Group, Named, Option
    from dinkster_schema.model import ComboWidget, Input, NodeSchema, TypeExpr

    string = TypeExpr.concrete("STRING")
    group = Group(
        "layers",
        value=Input("name", string, default=""),
        keys=Named(("red", "blue", "gold")),
        grows="button",
    )
    schema = NodeSchema(
        "test.group_keys",
        body=(
            group,
            Input(
                "pick",
                TypeExpr.concrete("COMBO"),
                widget=ComboWidget(options=Formula("keys(layers)")),
            ),
            Input("order", string, default="unknown", automatic=Formula('join(",", keys(layers))')),
            Choice("mode", (Option("on", rows=(group,)), Option("off"))),
            Input(
                "branch",
                string,
                default="unknown",
                automatic=Formula('join(",", keys(mode.layers))'),
            ),
        ),
    )
    members = {"layers": ("gold", "red"), "mode.layers": ("blue", "gold")}
    active = work_out_automatic(schema.body, {}, members, {"mode": "on"})
    assert (active["order"].value, active["branch"].value) == ("gold,red", "blue,gold")
    inactive = work_out_automatic(schema.body, {}, members, {"mode": "off"})
    assert inactive["order"].value == "gold,red"
    assert (inactive["branch"].value, inactive["branch"].reason) == ("unknown", "unknown")
    reordered = work_out_automatic(schema.body, {}, {"layers": ("red", "gold")}, {"mode": "off"})
    assert reordered["order"].value == "red,gold"
    empty = work_out_automatic(schema.body, {}, {"layers": ()}, {"mode": "off"})
    assert (empty["order"].value, empty["order"].worked_out) == ("", True)


def test_number_precision_formula_round_trips_and_checks_its_field_reads() -> None:
    from dinkster_schema import Formula, Input, NodeSchema, NumberWidget, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    def schema(precision: object) -> NodeSchema:
        return NodeSchema(
            "test.precision",
            body=(
                Input("unit", TypeExpr.concrete("STRING"), default="pixels"),
                Input(
                    "size",
                    TypeExpr.concrete("FLOAT"),
                    default=640.0,
                    widget=NumberWidget(precision=cast("Any", precision)),
                ),
            ),
        )

    for precision in (0, 1, Formula("0 if unit == 'pixels' else 1")):
        original = schema(precision)
        restored = schema_from_wire(schema_to_wire(original))
        assert restored.inputs[1].widget == original.inputs[1].widget
    for precision in (-1, 101, 0.5, True):
        with pytest.raises(ValueError, match="precision"):
            schema(precision)
    with pytest.raises(ValueError, match="missing"):
        schema(Formula("missing"))
    with pytest.raises(ValueError, match="fallback"):
        schema(Formula("unit", fallback="0"))


def test_options_completions_and_limits_take_a_formula_or_a_lookup() -> None:
    from dinkster_schema.body import Formula, Lookup, State
    from dinkster_schema.model import (
        ComboWidget,
        Input,
        NodeSchema,
        NumberWidget,
        StringWidget,
        TypeExpr,
    )
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    string = TypeExpr.concrete("STRING")
    int_type = TypeExpr.concrete("INT")

    def node(lora: object = None, width: object = None, prompt: object = None) -> NodeSchema:
        return NodeSchema(
            "test.looked",
            body=(
                Input("folder", string, default="sd"),
                Input("seen", string, default="", pin=False, sent=False),
                State("count", int_type, default=0, part_of_run=False),
                Input("lora", TypeExpr.concrete("COMBO"), widget=cast("Any", lora)),
                Input("width", int_type, default=8, widget=cast("Any", width)),
                Input("prompt", string, default="", widget=cast("Any", prompt)),
            ),
        )

    # Formulas and lookups here may read what a run never receives.
    loaded = node(
        ComboWidget(options=Lookup(loras_named, args=("seen",))),
        NumberWidget(
            min=Formula("count"),
            max=Lookup(widest, args=("folder",)),
            step=2,
            offset=Lookup(widest, args=("seen",)),
        ),
        StringWidget(completions=(TextCompletionSource(Formula('split(seen, ",")')),)),
    )
    wire = schema_to_wire(loaded)
    widgets = [row.get("widget") for row in cast("list[dict[str, Any]]", wire["body"])]
    assert widgets[3:] == [
        {"type": "COMBO", "options": {"lookup": f"{__name__}.loras_named", "args": ["seen"]}},
        {
            "type": "NUMBER",
            "min": {"formula": "count"},
            "max": {"lookup": f"{__name__}.widest", "args": ["folder"]},
            "step": 2,
            "offset": {"lookup": f"{__name__}.widest", "args": ["seen"]},
        },
        {
            "type": "STRING",
            "multiline": True,
            "completions": [{"items": {"formula": 'split(seen, ",")'}}],
        },
    ]
    assert schema_to_wire(schema_from_wire(wire)) == wire

    with pytest.raises(ValueError, match="loras_in: takes 2 to 2 arguments, given 1"):
        node(ComboWidget(options=Lookup(loras_in, args=("folder",))))
    with pytest.raises(ValueError, match="answers .*str.* where a list of options is used"):
        node(ComboWidget(options=Lookup(loras_by_name, args=("folder",))))
    with pytest.raises(ValueError, match="where a number or None for max is used"):
        node(width=NumberWidget(max=Lookup(loras_named, args=("folder",))))
    with pytest.raises(ValueError, match="where a number or None for offset is used"):
        node(width=NumberWidget(step=2, offset=Lookup(loras_named, args=("folder",))))
    # The literal offset's refusals hold for a looked offset too.
    with pytest.raises(ValueError, match="offset needs a step"):
        NumberWidget(min=0, offset=Formula("count"))
    with pytest.raises(ValueError, match="not a FLOAT input"):
        Input(
            "scale",
            TypeExpr.concrete("FLOAT"),
            default=1.0,
            widget=NumberWidget(step=0.5, offset=Lookup(widest, args=("folder",))),
        )
    with pytest.raises(ValueError, match="a number, a Formula or a Lookup"):
        NumberWidget(min=cast("Any", "low"))
    with pytest.raises(ValueError, match="where a list of completions is used"):
        node(
            prompt=StringWidget(
                completions=(TextCompletionSource(Lookup(widest, args=("folder",))),)
            )
        )
    with pytest.raises(ValueError, match="height"):
        node(width=NumberWidget(max=Formula("height")))
    with pytest.raises(ValueError, match="no other option source"):
        ComboWidget(options=Lookup(loras_named, args=("folder",)), refresh_button=True)


def test_a_combo_reads_a_named_list_from_that_lists_route() -> None:
    from dinkster_schema.model import ComboWidget, NamedList

    named = ComboWidget(options=NamedList("devices.gpu"), refresh_button=True)
    assert named == ComboWidget(remote_route="/api/choices/devices.gpu", refresh_button=True)
    with pytest.raises(ValueError, match="not both"):
        ComboWidget(options=NamedList("devices.gpu"), remote_route="/api/choices/devices.cpu")


def test_a_whole_float_in_a_table_stays_a_float_on_the_wire() -> None:
    import json

    from dinkster_schema.model import Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    tables = {"scale": {"half": 0.5, "same": 1.0, "double": 2}}
    schema = NodeSchema("test.table", body=(Input("x", TypeExpr.concrete("INT")),), tables=tables)
    wire = json.loads(json.dumps(schema_to_wire(schema)))
    # A JavaScript reader parses 1.0 as 1, so a whole float is marked.
    assert wire["tables"]["scale"] == {
        "table": [["half", 0.5], ["same", {"float": 1.0}], ["double", 2]]
    }
    back = schema_from_wire(wire).tables["scale"]
    assert isinstance(back, dict)
    assert back == tables["scale"]
    assert [type(back[key]) for key in ("half", "same", "double")] == [float, float, int]


def test_an_optional_choice_cannot_declare_a_default() -> None:
    from dinkster_schema.body import Choice, Option

    with pytest.raises(ValueError, match="an optional choice cannot declare a default"):
        Choice("audio", options=(Option("opus"),), required=False, default="opus")


def test_applies_on_a_body_node_names_a_required_choice_and_resolves_by_its_option() -> None:
    from dinkster_schema.body import Choice, Option
    from dinkster_schema.elaborate import elaborate
    from dinkster_schema.model import Input, MirrorSpec, MirrorTolerance, NodeSchema, TypeExpr

    mirror = MirrorSpec(
        kind="glsl",
        precision="bounded",
        tolerance=MirrorTolerance(per_channel=1.0 / 255.0),
        source="void main() {}",
        applies={"operation": ("blur", "sharpen")},
    )
    operation = Choice("operation", options=(Option("blur"), Option("sharpen"), Option("noise")))
    body = (Input("a", TypeExpr.concrete("INT")), operation)
    schema = NodeSchema("test.scoped", body=body, mirror=mirror)
    covered = elaborate(schema, ("a",), slot_variants={"operation": "sharpen"}).mirror
    assert covered is not None and covered.applies is None
    assert elaborate(schema, ("a",), slot_variants={"operation": "noise"}).mirror is None
    optional = (body[0], Choice("operation", options=operation.options, required=False))
    with pytest.raises(ValueError, match="must name a required choice"):
        NodeSchema("test.optional", body=optional, mirror=mirror)


def test_lookups_and_pack_functions_are_checked_against_the_fields_they_are_handed() -> None:
    from dinkster_schema import Node
    from dinkster_schema.body import Button, Call, Lookup, Pick
    from dinkster_schema.model import Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    def node(*steps: object) -> NodeSchema:
        return NodeSchema(
            "test.lookups",
            body=(
                Input("folder", TypeExpr.concrete("STRING"), default="loras"),
                Input("count", TypeExpr.concrete("INT"), default=1),
                Input("scale", TypeExpr.concrete("FLOAT"), default=0.5),
                Input("note", TypeExpr.concrete("STRING"), default=""),
                Button("go", "Go", steps=cast("Any", steps)),
            ),
        )

    # A whole-number field fits a float parameter; the names survive the wire.
    loaded = node(
        Pick("lora", Lookup(loras_in, args=("folder", "count"))),
        Call(bake_note, args=("count",), writes=("note",)),
    )
    wire = schema_to_wire(loaded)
    assert f"{__name__}.loras_in" in str(wire) and f"{__name__}.bake_note" in str(wire)
    assert schema_to_wire(schema_from_wire(wire)) == wire

    class WireOnlyNode(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return schema_from_wire(wire)

    with pytest.raises(ValueError, match="function object with annotations"):
        WireOnlyNode.schema()

    # A field holding a decimal number does not fit an int parameter.
    with pytest.raises(ValueError, match="field 'scale' does not fit parameter count"):
        node(Call(bake_note, args=("scale",), writes=("note",)))
    with pytest.raises(ValueError, match="takes 2 to 2 arguments, given 1"):
        node(Pick("lora", Lookup(loras_in, args=("folder",))))
    with pytest.raises(ValueError, match="a list of options"):
        node(Pick("lora", Lookup(loras_by_name, args=("folder",))))
    with pytest.raises(ValueError, match="unmarked is used without @pack_function"):
        Call(unmarked, args=("count",), writes=("note",))
    with pytest.raises(ValueError, match="cannot be a lambda"):
        lookup(lambda folder: [folder])

    def nested(folder: str) -> list[str]:
        return [folder]

    with pytest.raises(ValueError, match="not inside a function or a class"):
        pack_function(nested)


@pack_function
def with_context(context: CallContext, count: int) -> dict[str, object]:
    return {"note": str(count)}


@pack_function
def with_optional_label(count: int, *, label: str = "note") -> dict[str, "object"]:
    return {label: str(count)}


@pytest.mark.parametrize(
    ("parameter", "annotation", "message"),
    (
        ("return", "dict[str, 'NotDefined']", "annotations cannot be resolved"),
        ("label", None, "parameter label has no annotation"),
    ),
)
def test_pack_function_validates_nested_and_optional_annotations(
    monkeypatch: pytest.MonkeyPatch, parameter: str, annotation: object, message: str
) -> None:
    from dinkster_schema.body import Button, Call
    from dinkster_schema.model import Input, NodeSchema, TypeExpr

    def schema() -> NodeSchema:
        return NodeSchema(
            "test.optional-call",
            body=(
                Input("count", TypeExpr.concrete("INT"), default=1),
                Input("note", TypeExpr.concrete("STRING"), default=""),
                Button("go", "Go", (Call(with_optional_label, ("count",), ("note",)),)),
            ),
        )

    schema()
    if annotation is None:
        monkeypatch.delitem(with_optional_label.__annotations__, parameter)
    else:
        monkeypatch.setitem(with_optional_label.__annotations__, parameter, annotation)
    with pytest.raises(ValueError, match=message):
        schema()


@pack_function
def context_second(count: int, context: CallContext) -> dict[str, object]:
    return {"note": str(count)}


@pack_function
def takes_asset(image: AssetRef) -> dict[str, object]:
    return {"note": str(image)}


@lookup
def looks_with_context(context: CallContext, folder: str) -> list[str]:
    return [folder]


def test_rule_messages_report_the_values_that_failed_and_keep_unknown_checks_quiet() -> None:
    from dinkster_graph import Graph, GraphNode, Link, validate
    from dinkster_schema import Formula, Input, NodeSchema, Output, Rule, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    integer = TypeExpr.concrete("INT")
    schema = NodeSchema(
        "test.sizes",
        body=(Input("width", integer), Input("height", integer)),
        validate=(
            Rule(Formula("width == height"), Formula("str(width) + ' x ' + str(height)")),
            Rule(Formula("width > 0"), "Width must be positive."),
            Rule(Formula("height > 0"), Formula("str(1 // 0)", fallback="Height is invalid.")),
        ),
    )
    decoded = schema_from_wire(schema_to_wire(schema))
    source = NodeSchema("test.source", body=(Output("out", integer),))

    def messages(width: object, height: int) -> list[str]:
        graph = Graph(
            {
                "sizes": GraphNode("test.sizes", {"width": width, "height": height}),
                "source": GraphNode("test.source", {}),
            }
        )
        return [
            item.message
            for item in validate(graph, {"test.sizes": decoded, "test.source": source}, ["sizes"])
            if item.code == "rule-failed"
        ]

    assert messages(512, 312) == ["test.sizes: 512 x 312"]
    assert messages(312, 312) == []
    assert messages(-2, -3) == [
        "test.sizes: -2 x -3",
        "test.sizes: Width must be positive.",
        "test.sizes: Height is invalid.",
    ]
    assert messages(Link("source", "out"), 312) == []


def test_rule_fixes_keep_their_declared_button_label_and_refuse_unlabeled_fixes() -> None:
    from dataclasses import replace

    from dinkster_schema.body import Formula, Lookup, Queue, Randomize, Rule, Set
    from dinkster_schema.model import Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    def schema(rule: Rule) -> NodeSchema:
        return NodeSchema(
            "test.count",
            body=(Input("count", TypeExpr.concrete("INT"), default=0),),
            validate=(rule,),
        )

    fix = (Set("count", 3),)
    rule = Rule(Formula("count > 0"), "Needs a count", fix=fix, fix_label="Use three")
    labeled = schema(rule)
    wire = schema_to_wire(labeled)
    wire_rule = cast("list[dict[str, Any]]", wire["validate"])[0]
    assert wire_rule["fixLabel"] == "Use three"
    assert wire_rule == {
        "check": {"formula": "count > 0"},
        "message": "Needs a count",
        "fix": [{"step": "set", "field": "count", "value": {"value": 3}}],
        "fixLabel": "Use three",
    }
    assert "fixDescription" not in wire_rule
    assert rule.fix_description is None
    assert "automaticFix" not in wire_rule
    assert schema_from_wire(wire) == labeled

    automatic = schema(
        Rule(
            Formula("count > 0"),
            "Needs a count",
            fix=(Set("count", Formula("3")),),
            fix_label="Use three",
            automatic_fix="itemOutsideList",
        )
    )
    automatic_wire = schema_to_wire(automatic)
    assert cast("list[dict[str, Any]]", automatic_wire["validate"])[0]["automaticFix"] == (
        "itemOutsideList"
    )
    assert schema_from_wire(automatic_wire) == automatic
    for description in ("Set the count to three so the node can run.", ""):
        for original in (labeled, automatic):
            described = schema(replace(original.validate[0], fix_description=description))
            described_wire = schema_to_wire(described)
            described_rule = cast("list[dict[str, Any]]", described_wire["validate"])[0]
            assert described_rule["fixDescription"] == description
            assert described_rule["fixLabel"] == "Use three"
            assert schema_from_wire(described_wire) == described
            if original is automatic:
                assert described_rule["automaticFix"] == "itemOutsideList"
            described_rule["unknownFixField"] = "still unknown"
            with pytest.raises(ValueError, match="unknown fields.*unknownFixField"):
                schema_from_wire(described_wire)
    for invalid_description in (False, 7, [], {}):
        with pytest.raises(ValueError, match="fix_description"):
            Rule(
                Formula("count > 0"),
                "Needs a count",
                fix=fix,
                fix_label="Use three",
                fix_description=cast("Any", invalid_description),
            )
    for invalid_description in (None, False, 7, [], {}):
        wire_rule["fixDescription"] = invalid_description
        with pytest.raises(ValueError, match="fixDescription"):
            schema_from_wire(wire)
    del wire_rule["fixDescription"]
    for invalid in ("", "numberOutsideLimits", False, 1, []):
        with pytest.raises(ValueError, match="automatic"):
            Rule(
                Formula("count > 0"),
                "Needs a count",
                fix,
                "Use three",
                automatic_fix=cast("Any", invalid),
            )
        cast("list[dict[str, Any]]", automatic_wire["validate"])[0]["automaticFix"] = invalid
        with pytest.raises(ValueError, match="automatic"):
            schema_from_wire(automatic_wire)
    for unsafe in (
        (),
        (Randomize("count"),),
        (Queue(),),
        (Set("count", Lookup(widest, ("count",))),),
    ):
        with pytest.raises(ValueError, match="automatic"):
            Rule(
                Formula("count > 0"),
                "Needs a count",
                unsafe,
                "Use three",
                automatic_fix="itemOutsideList",
            )

    with pytest.raises(ValueError, match="label"):
        Rule(Formula("count > 0"), "Needs a count", fix=fix)
    for label in ("", " ", None, 7):
        with pytest.raises(ValueError, match="label"):
            Rule(Formula("count > 0"), "Needs a count", fix=fix, fix_label=cast("Any", label))
        wire_rule["fixLabel"] = label
        with pytest.raises(ValueError, match="label|fixLabel"):
            schema_from_wire(wire)
    del wire_rule["fixLabel"]
    with pytest.raises(ValueError, match="label|fixLabel"):
        schema_from_wire(wire)

    no_fix = schema(Rule(Formula("count > 0"), "Needs a count"))
    no_fix_wire = schema_to_wire(no_fix)
    assert "fixLabel" not in cast("list[dict[str, Any]]", no_fix_wire["validate"])[0]
    assert schema_from_wire(no_fix_wire) == no_fix
    assert "severity" not in cast("list[dict[str, Any]]", no_fix_wire["validate"])[0]
    for severity in ("warning", "error"):
        explicit = schema(
            Rule(Formula("count > 0"), "Needs a count", severity=cast("Any", severity))
        )
        assert schema_from_wire(schema_to_wire(explicit)) == explicit
    for severity in ("info", "", False, 1, []):
        with pytest.raises(ValueError, match="severity"):
            Rule(Formula("count > 0"), "Needs a count", severity=cast("Any", severity))
        cast("list[dict[str, Any]]", no_fix_wire["validate"])[0]["severity"] = severity
        with pytest.raises(ValueError, match="severity"):
            schema_from_wire(no_fix_wire)
    cast("list[dict[str, Any]]", no_fix_wire["validate"])[0]["severity"] = None
    with pytest.raises(ValueError, match="severity"):
        schema_from_wire(no_fix_wire)


def test_button_steps_are_checked_where_they_run() -> None:
    from dinkster_schema.body import (
        AddNode,
        Button,
        Call,
        Disconnect,
        Formula,
        Group,
        Lookup,
        Numbered,
        Pick,
        Rule,
        SetEach,
    )
    from dinkster_schema.model import Input, NodeSchema, TypeExpr

    def node(*steps: object) -> NodeSchema:
        return NodeSchema(
            "test.steps",
            body=(
                Input("folder", TypeExpr.concrete("STRING"), default="loras"),
                Input("count", TypeExpr.concrete("INT"), default=1),
                Input("note", TypeExpr.concrete("STRING"), default=""),
                Input("image", TypeExpr.concrete("IMAGE"), required=False),
                Group(
                    "loras",
                    keys=Numbered("lora_"),
                    grows="button",
                    member=(Input("strength", TypeExpr.concrete("FLOAT"), default=1.0),),
                ),
                Button("go", "Go", steps=cast("Any", steps)),
            ),
        )

    # The host fills a first CallContext; the button hands only the rest.
    node(Call(with_context, args=("count",), writes=("note",)))
    with pytest.raises(ValueError, match="its answer has no annotation"):
        node(Call(missing_answer, args=("count",), writes=("note",)))
    with pytest.raises(ValueError, match="takes 1 to 1 arguments, given 2"):
        node(Call(with_context, args=("count", "count"), writes=("note",)))
    with pytest.raises(ValueError, match="the CallContext parameter is the first one"):
        node(Call(context_second, args=("count",), writes=("note",)))
    with pytest.raises(ValueError, match="a lookup gets no CallContext"):
        node(Pick("lora", Lookup(looks_with_context, args=("folder",))))
    # A group is never a Call's write.
    with pytest.raises(ValueError, match="'loras' names no field"):
        node(Call(bake_note, args=("count",), writes=("loras",)))

    # SetEach works its value out in each member's scope, where the member's rows are names.
    node(SetEach("loras", "strength", Formula("strength / 2")))
    node(SetEach("loras", "strength", Formula("loras.strength[0]")))
    with pytest.raises(ValueError, match="unknown name 'strength'"):
        node(Call(bake_note, args=(Formula("int(strength)"),), writes=("note",)))

    # Disconnect and AddNode name an input of this node.
    node(Disconnect("image"), AddNode("dev.image.gradient", to="image"))
    with pytest.raises(ValueError, match="'loras' names no input of this node"):
        node(AddNode("dev.image.gradient", to="loras"))
    with pytest.raises(ValueError, match="'missing' names no field"):
        node(Disconnect("missing"))

    # Opaque images are not assets; rule fixes cannot Call and pinless inputs cannot disconnect.
    with pytest.raises(ValueError, match="field 'image' does not fit parameter image"):
        node(Call(takes_asset, args=("image",), writes=("note",)))
    with pytest.raises(ValueError, match="a Rule's fix cannot Call"):
        Rule(
            Formula("count > 0"),
            "Needs a count",
            fix=(Call(bake_note, ("count",), ("note",)),),
            fix_label="Bake note",
        )
    with pytest.raises(ValueError, match="input 'seen' has no pin"):
        NodeSchema(
            "test.hidden",
            body=(
                Input("seen", TypeExpr.concrete("STRING"), default="", pin=False, sent=False),
                Button("go", "Go", steps=(Disconnect("seen"),)),
            ),
        )

    # The node's menu sees the body's fields and groups as a body button does.
    NodeSchema(
        "test.menu",
        body=node(Disconnect("image")).body[:-1],
        menu=(
            Button(
                "spread",
                "Spread",
                steps=cast("Any", (SetEach("loras", "strength", Formula("strength / 2")),)),
            ),
        ),
    )


def test_randomize_takes_a_number_a_yes_or_no_field_or_written_options() -> None:
    from dinkster_schema.body import Button, Lookup, Randomize
    from dinkster_schema.model import ComboWidget, Input, NamedList, NodeSchema, TypeExpr

    combo = TypeExpr.concrete("COMBO")

    def node(*steps: object) -> NodeSchema:
        return NodeSchema(
            "test.random",
            body=(
                Input("seed", TypeExpr.concrete("INT"), default=1),
                Input("cfg", TypeExpr.concrete("FLOAT"), default=1.0),
                Input("flag", TypeExpr.concrete("BOOLEAN"), default=False),
                Input("note", TypeExpr.concrete("STRING"), default=""),
                Input("seen", TypeExpr.concrete("STRING"), default="", pin=False, sent=False),
                Input("size", combo, default="m", widget=ComboWidget(options=("s", "m", "l"))),
                Input(
                    "lora", combo, widget=ComboWidget(options=Lookup(loras_named, args=("seen",)))
                ),
                Input("gpu", combo, widget=ComboWidget(options=NamedList("devices.gpu"))),
                Button("go", "Go", steps=cast("Any", steps)),
            ),
        )

    node(Randomize("seed", 1, 9), Randomize("cfg"), Randomize("flag"), Randomize("size"))
    with pytest.raises(ValueError, match="'note' is a text field"):
        node(Randomize("note"))
    for listed in ("lora", "gpu"):
        with pytest.raises(
            ValueError, match=f"'{listed}' is a choice whose options are not written"
        ):
            node(Randomize(listed))
    with pytest.raises(ValueError, match="'flag' is a yes or no field; low and high"):
        node(Randomize("flag", 0))
    with pytest.raises(ValueError, match="'size' is a choice; low and high"):
        node(Randomize("size", high="l"))
    # A menu button names the same fields.
    NodeSchema(
        "test.random",
        body=node(Randomize("seed")).body[:-1],
        menu=(Button("roll", "Roll", steps=(Randomize("size"),)),),
    )


def test_identity_replacement_starts_a_choice_with_nothing_stored_where_the_editor_does() -> None:
    from dinkster_schema.body import Choice, Option
    from dinkster_schema.identity import with_identity_replacement
    from dinkster_schema.model import Input, NodeSchema, TypeExpr

    int_type = TypeExpr.concrete("INT")
    options = (
        Option("a", rows=(Input("x", int_type, default=1),)),
        Option("b", rows=(Input("y", int_type, default=2),)),
    )

    def fallback(choice: Choice) -> tuple[list[str], dict[str, str]]:
        schema = with_identity_replacement(NodeSchema("new.node", body=(choice,)), "Old")
        (case,) = [case for case in schema.replacements[0].cases if case.when is None]
        return sorted(dict(case.inputs)), dict(case.slot_variants)

    # A required choice starts on its default; an optional one on none.
    assert fallback(Choice("c", options, default="b")) == (["c.y"], {"c": "b"})
    assert fallback(Choice("c", options)) == (["c.x"], {"c": "a"})
    assert fallback(Choice("c", options, required=False)) == ([], {})


def test_number_shape_pairs_round_trip_in_a_choice_without_storing_the_known_value() -> None:
    from dinkster_schema.body import Choice, Formula, Option
    from dinkster_schema.model import Input, NodeSchema, NumberChain, NumberWidget, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    whole = TypeExpr.concrete("INT")
    chain = NumberChain(("width", "height"), "follow_picture")
    width = Input(
        "width",
        whole,
        default=512,
        widget=NumberWidget(
            special={0: "auto"},
            chain=chain,
            auto_value=Formula("round(width(input) * height / height(input))"),
        ),
    )
    height = Input(
        "height",
        whole,
        default=0,
        widget=NumberWidget(
            special={0: "auto"},
            chain=chain,
            auto_value=Formula("round(height(input) * width / width(input))"),
        ),
    )
    schema = NodeSchema(
        "test.resize",
        body=(
            Input("input", TypeExpr.concrete("IMAGE")),
            Choice(
                "size",
                options=(
                    Option(
                        "pixels",
                        rows=(
                            width,
                            height,
                            Choice(
                                "fit",
                                options=(Option("stretch"), Option("crop")),
                                disabled=Formula("(width == 0) != (height == 0)"),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    wire = schema_to_wire(schema)
    assert schema_from_wire(wire).body == schema.body
    rows = cast("Any", wire["body"])[1]["options"][0]["rows"]
    assert rows[0]["widget"]["chain"] == {
        "members": ["width", "height"],
        "behavior": "follow_picture",
    }
    assert rows[1]["widget"]["chain"] == rows[0]["widget"]["chain"]
    assert rows[1]["default"] == 0
    assert rows[1]["widget"]["autoValue"] == {
        "formula": "round(height(input) * width / width(input))"
    }
    with pytest.raises(ValueError, match="same chain declaration"):
        NodeSchema(
            "test.bad",
            body=(Input("width", whole, widget=NumberWidget(special={0: "auto"}, chain=chain)),),
        )
    with pytest.raises(ValueError, match="special label for zero"):
        NumberWidget(min=1, chain=chain)
    with pytest.raises(ValueError, match="needs a follow-picture chain"):
        NumberWidget(special={0: "auto"}, auto_value=Formula("1"))
    for behavior, members in (
        ("keep_ratio", ("width", "height")),
        ("share_number", ("left", "top", "right", "bottom")),
    ):
        chain = NumberChain(members, cast("Any", behavior))
        schema = NodeSchema(
            "test.chain",
            body=tuple(
                Input(member, whole, default=32, widget=NumberWidget(chain=chain))
                for member in members
            ),
        )
        assert schema_from_wire(schema_to_wire(schema)).body == schema.body
    with pytest.raises(ValueError, match="exactly two"):
        NumberChain(("left", "top", "right"), "keep_ratio")


def test_a_number_field_declares_its_step_offset_special_values_and_reason() -> None:
    from dinkster_schema.model import Input, NodeSchema, NumberWidget, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    whole = TypeExpr.concrete("INT")
    frames = NumberWidget(min=1, step=4, offset=1, special={0: "off", -1: "all"}, reason="Up to 8")
    schema = NodeSchema("test.frames", body=(Input("frames", whole, default=0, widget=frames),))
    wire = schema_to_wire(schema)
    widget = cast("list[dict[str, Any]]", wire["body"])[0]["widget"]
    assert widget == {
        "type": "NUMBER",
        "min": 1,
        "step": 4,
        "offset": 1,
        "special": [[-1, "all"], [0, "off"]],
        "reason": "Up to 8",
    }
    assert schema_from_wire(wire).body == schema.body
    # Each counts as a presentation field on its own.
    assert NumberWidget(special={0: "off"}).special == {0: "off"}
    with pytest.raises(ValueError, match="special value 0.5 must be integral"):
        Input("frames", whole, widget=NumberWidget(special={0.5: "half"}))
    with pytest.raises(ValueError, match="special label for 0 must be non-empty text"):
        NumberWidget(special={0: ""})
    with pytest.raises(ValueError, match="special must map each value to its label"):
        NumberWidget(special=cast("Any", [(0, "off")]))
    # Refused when the pack loads: an offset with no step, an offset on a decimal
    # field, and a reason with no limit to explain.
    with pytest.raises(ValueError, match="offset needs a step"):
        NumberWidget(min=1, offset=1)
    with pytest.raises(ValueError, match="offset applies to whole numbers"):
        Input("scale", TypeExpr.concrete("FLOAT"), widget=NumberWidget(step=0.5, offset=0.25))
    with pytest.raises(ValueError, match="reason needs a min, a max or a step"):
        NumberWidget(special={0: "off"}, reason="Up to 8")
    for bad_reason in ("", 1):
        with pytest.raises(ValueError, match="reason must be non-empty text"):
            NumberWidget(min=0, reason=cast("str", bad_reason))
    # Allowed: special on a decimal field, and a special value that is already on a step.
    Input("scale", TypeExpr.concrete("FLOAT"), widget=NumberWidget(min=0.5, special={0.0: "off"}))
    NumberWidget(min=0, step=4, special={4: "four"})
    widget["special"] = {"0": "off"}
    with pytest.raises(ValueError, match="special must be a list of"):
        schema_from_wire(wire)


def test_a_color_field_that_uses_opacity_says_so_on_the_wire() -> None:
    from dinkster_schema.model import ColorWidget, Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    string = TypeExpr.concrete("STRING")
    schema = NodeSchema(
        "test.colors",
        body=(
            Input("fill", string, default="#33669980", widget=ColorWidget(alpha=True)),
            Input("line", string, default="#336699", widget=ColorWidget()),
        ),
    )
    wire = schema_to_wire(schema)
    fill, line = (row["widget"] for row in cast("list[dict[str, Any]]", wire["body"]))
    assert fill == {"type": "COLOR", "alpha": True}
    assert line == {"type": "COLOR"}
    assert schema_from_wire(wire).body == schema.body
    fill["alpha"] = "yes"
    with pytest.raises(ValueError, match="COLOR widget alpha must be a boolean"):
        schema_from_wire(wire)


def test_a_curve_declares_its_color_strips_outside_both_signatures() -> None:
    from dinkster_schema.model import CurveWidget, Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    curve = TypeExpr.concrete("CURVE")
    strips = CurveWidget(input_strip=("#000000", "#FF0000"), output_strip=("#000000", "#ffffff"))
    # Either case of hex digit is accepted and kept in lower case.
    assert strips.input_strip == ("#000000", "#ff0000")
    assert strips.output_strip == ("#000000", "#ffffff")
    schema = NodeSchema("test.curve", body=(Input("curve", curve, widget=strips),))
    wire = schema_to_wire(schema)
    widget = cast("list[dict[str, Any]]", wire["body"])[0]["widget"]
    assert widget == {
        "type": "CURVE",
        "inputStrip": ["#000000", "#ff0000"],
        "outputStrip": ["#000000", "#ffffff"],
    }
    assert schema_from_wire(wire).body == schema.body
    # A curve with no strip encodes as before.
    plain = NodeSchema("test.curve", body=(Input("curve", curve, widget=CurveWidget()),))
    assert cast("list[dict[str, Any]]", schema_to_wire(plain)["body"])[0]["widget"] == {
        "type": "CURVE"
    }

    # Turning a strip on or off moves neither signature, declared in a body or flat.
    def signatures(widget: CurveWidget) -> tuple[str, str]:
        row = Input("curve", curve, widget=widget)
        return (
            schema_signature(NodeSchema("test.curve", body=(row,))),
            schema_signature(NodeSchema("test.curve", inputs=(row,), effective=True)),
        )

    assert signatures(CurveWidget()) == signatures(strips)
    assert signatures(CurveWidget()) == signatures(CurveWidget(input_strip=("#000000", "#ffffff")))
    for bad in ("#000", "#00000000", "black", 1, ("#000000",), ("#000000", "#ffffff", "#ffffff")):
        with pytest.raises(ValueError, match="input_strip must be a pair of #rrggbb colors"):
            CurveWidget(input_strip=cast("Any", bad))
    for bad_wire in (["#000000", "#FFFFFF"], "#000000", ["#000000"], ("#000000", "#ffffff")):
        widget["inputStrip"] = bad_wire
        with pytest.raises(ValueError, match="inputStrip must be two lower-case #rrggbb colors"):
            schema_from_wire(wire)
    widget["inputStrip"] = ["#000000", "#ffffff"]
    widget["strip"] = ["#000000", "#ffffff"]
    with pytest.raises(ValueError, match="CURVE widget"):
        schema_from_wire(wire)


def test_curve_editor_interpolation_choices_roundtrip_without_changing_signatures() -> None:
    from dinkster_schema.model import CurveWidget, Input, NodeSchema, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    def schema(widget: CurveWidget, *, effective: bool = False) -> NodeSchema:
        row = Input("curve", TypeExpr.concrete("CURVE"), widget=widget)
        return (
            NodeSchema("test.curve", inputs=(row,), effective=True)
            if effective
            else NodeSchema("test.curve", body=(row,))
        )

    plain = CurveWidget()
    for kinds in (("step",), ("step", "linear")):
        widget = CurveWidget(interpolations=cast("Any", kinds))
        wire = schema_to_wire(schema(widget))
        descriptor = cast("list[dict[str, Any]]", wire["body"])[0]["widget"]
        assert descriptor == {"type": "CURVE", "interpolations": list(kinds)}
        assert schema_from_wire(wire).body == schema(widget).body
        for effective in (False, True):
            assert schema_signature(schema(widget, effective=effective)) == schema_signature(
                schema(plain, effective=effective)
            )
    wire = schema_to_wire(schema(plain))
    descriptor = cast("list[dict[str, Any]]", wire["body"])[0]["widget"]
    assert descriptor == {"type": "CURVE"}
    assert schema_from_wire(wire).body == schema(plain).body
    for bad in ([], ["step", "step"], ["unknown"], [None], [["step"]]):
        descriptor["interpolations"] = bad
        with pytest.raises(ValueError, match="interpolations"):
            schema_from_wire(wire)
        with pytest.raises(ValueError, match="interpolations"):
            CurveWidget(interpolations=cast("Any", tuple(bad)))
    for bad in (None, "step", ("step",)):
        descriptor["interpolations"] = bad
        with pytest.raises(ValueError, match="interpolations"):
            schema_from_wire(wire)


def test_a_curve_names_the_input_beside_it_that_is_its_histogram() -> None:
    from dataclasses import replace

    from dinkster_schema.body import Group, Numbered
    from dinkster_schema.model import (
        CurveWidget,
        Input,
        NodeSchema,
        TypeExpr,
        WidgetRepresentation,
        WidgetRepresentations,
    )
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    curve = TypeExpr.concrete("CURVE")
    histogram = TypeExpr.concrete("HISTOGRAM")
    tied = Input("curve", curve, widget=CurveWidget(histogram="bins"))
    schema = NodeSchema("test.curve", body=(tied, Input("bins", histogram, required=False)))
    wire = schema_to_wire(schema)
    widget = cast("list[dict[str, Any]]", wire["body"])[0]["widget"]
    assert widget == {"type": "CURVE", "histogram": "bins"}
    assert schema_from_wire(wire).body == schema.body
    assert CurveWidget().histogram_visible is True
    hidden = replace(tied, widget=CurveWidget(histogram="bins", histogram_visible=False))
    hidden_schema = replace(schema, body=(hidden, schema.body[1]))
    hidden_wire = schema_to_wire(hidden_schema)
    hidden_widget = cast("list[dict[str, Any]]", hidden_wire["body"])[0]["widget"]
    assert hidden_widget == {"type": "CURVE", "histogram": "bins", "histogramVisible": False}
    assert schema_from_wire(hidden_wire).body == hidden_schema.body
    widget["histogramVisible"] = True
    assert schema_from_wire(wire).body == schema.body
    for bad in (None, 0, 1, "false"):
        hidden_widget["histogramVisible"] = bad
        with pytest.raises(ValueError, match="CURVE widget histogramVisible must be a boolean"):
            schema_from_wire(hidden_wire)
        with pytest.raises(ValueError, match="curve widget histogram_visible must be a bool"):
            CurveWidget(histogram="bins", histogram_visible=cast("Any", bad))

    # The tie is layout: naming the histogram moves neither signature, in a body or flat.
    def signatures(curve_widget: CurveWidget) -> tuple[str, str]:
        rows = (
            Input("curve", curve, widget=curve_widget),
            Input("bins", histogram, required=False),
        )
        return (
            schema_signature(NodeSchema("test.curve", body=rows)),
            schema_signature(NodeSchema("test.curve", inputs=rows, effective=True)),
        )

    assert signatures(CurveWidget()) == signatures(CurveWidget(histogram="bins"))
    assert signatures(CurveWidget()) == signatures(
        CurveWidget(histogram="bins", histogram_visible=False)
    )
    # Each member of a group of curves names the histogram beside it.
    member = (
        Input("curve", curve, widget=CurveWidget(histogram="histogram")),
        Input("histogram", histogram, required=False),
    )
    NodeSchema("test.curves", body=(Group("curves", member=member, keys=Numbered("")),))

    def refused(body: tuple[Any, ...], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            NodeSchema("test.curve", body=body)

    refused((tied,), "curve curve: histogram 'bins' names no input beside the curve")
    refused(
        (tied, Input("bins", TypeExpr.concrete("INT"), required=False)),
        "curve curve: histogram 'bins' is not a HISTOGRAM input",
    )
    refused(
        (tied, Input("bins", histogram)),
        "curve curve: histogram 'bins' must be an input that may be left empty",
    )
    refused(
        (
            tied,
            Input("second", curve, widget=CurveWidget(histogram="bins")),
            Input("bins", histogram, required=False),
        ),
        "curve second: histogram 'bins' is already the histogram of curve curve",
    )
    # An input outside the curve's member is not beside it.
    refused(
        (
            Input("histogram", histogram, required=False),
            Group("curves", member=member[:1], keys=Numbered("")),
        ),
        "curve curve: histogram 'histogram' names no input beside the curve",
    )

    # A curve shown in more than one way is checked in each, and names one histogram.
    def shown(*names: str) -> Input:
        return Input(
            "curve",
            curve,
            widget=WidgetRepresentations(
                tuple(
                    WidgetRepresentation(f"curve-{index}", CurveWidget(histogram=name))
                    for index, name in enumerate(names)
                ),
                default="curve-0",
                user_switchable=True,
            ),
        )

    refused((shown("", "bins"),), "curve curve: histogram 'bins' names no input beside the curve")
    refused(
        (shown("bins", "other"), Input("bins", histogram, required=False)),
        "curve curve: its representations name more than one histogram",
    )
    widget["histogram"] = ""
    with pytest.raises(ValueError, match="CURVE widget histogram must name an input"):
        schema_from_wire(wire)


def test_a_schema_with_no_rows_keeps_its_body_fields_on_the_wire() -> None:
    from dinkster_schema.body import Button, Formula, Queue
    from dinkster_schema.model import NodeSchema
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    schema = NodeSchema(
        "test.title", title_suffix=Formula('"draft"'), menu=(Button("go", "Go", (Queue(),)),)
    )
    assert schema_from_wire(schema_to_wire(schema)) == schema


@pytest.mark.parametrize(
    ("row", "field", "value"),
    [(0, "adjacentTo", "a"), (0, "advanced", True), (1, "advanced", True)],
)
def test_the_wire_refuses_the_layout_flags_sections_and_rows_replaced(
    row: int, field: str, value: object
) -> None:
    from dinkster_schema.model import Input, NodeSchema, Output, TypeExpr
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    int_type = TypeExpr.concrete("INT")
    wire = schema_to_wire(
        NodeSchema("test.old", body=(Input("a", int_type), Output("o", int_type)))
    )
    cast("list[dict[str, object]]", wire["body"])[row][field] = value
    with pytest.raises(ValueError, match=f"unknown fields: \\['{field}'\\]"):
        schema_from_wire(wire)


def test_mirror_only_derived_values_cannot_drive_execution_or_invalidate_caches() -> None:
    from dataclasses import replace

    from dinkster_schema import (
        Formula,
        Group,
        Input,
        MirrorBinding,
        Named,
        NodeSchema,
        Output,
        Rule,
        TypeChoice,
        TypeExpr,
        Variant,
    )
    from dinkster_schema.elaborate import elaborate
    from dinkster_schema.wire import schema_from_wire, schema_signature, schema_to_wire

    integer = TypeExpr.concrete("INT")
    source = Input("source", integer)
    output = Output("result", integer, mirror=Formula("computed"))
    preview = NodeSchema(
        "test.computed",
        body=(source, output),
        derived={"computed": Formula("payload + 1")},
        mirror_bindings={"payload": MirrorBinding("source")},
    )
    plain = NodeSchema("test.computed", body=(source, replace(output, mirror=None)))
    decoded = schema_from_wire(schema_to_wire(preview))
    assert schema_signature(decoded) == schema_signature(plain)
    for outputs in ((output,), (replace(output, mirror=Formula("source + 2")),)):
        flat = NodeSchema(
            "test.computed",
            inputs=(source,),
            outputs=outputs,
            effective=True,
            mirror_bindings=preview.mirror_bindings,
        )
        assert schema_signature(flat) == schema_signature(
            replace(flat, outputs=(replace(output, mirror=None),), mirror_bindings={})
        )
    with pytest.raises(ValueError, match="unknown name 'payload'"):
        replace(preview, validate=(Rule(Formula("computed > 0"), "positive"),))
    with pytest.raises(ValueError, match="collides"):
        replace(preview, mirror_bindings={"source": MirrorBinding("source")})
    with pytest.raises(ValueError, match="no declared input"):
        replace(preview, mirror_bindings={"payload": MirrorBinding("missing")})

    pin = TypeChoice("source", variants=(Variant("number", integer),))
    for body, path, values, members, choices, output_id in (
        ((pin, output), "source", {"source": 7}, {}, {"source": "number"}, "result"),
        (
            (Group("items", member=(pin, output), keys=Named(("a", "b"))),),
            "items.source",
            {"items.b.source": 7},
            {"items": ("b",)},
            {"items.b.source": "number"},
            "items.b.result",
        ),
    ):
        declared = NodeSchema(
            "test.pin",
            body=body,
            derived=preview.derived,
            mirror_bindings={"payload": MirrorBinding(path)},
        )
        decoded_pin = schema_from_wire(schema_to_wire(declared))
        effective = elaborate(decoded_pin, values, members, choices)
        assert next(item for item in effective.outputs if item.id == output_id).mirror == Formula(
            "computed"
        )
        assert effective.inputs[0].id == next(iter(values))


def test_an_output_represents_a_drawn_state_row_while_its_condition_holds() -> None:
    from dinkster_schema import (
        Formula,
        Input,
        NodeSchema,
        Output,
        OutputRepresents,
        Section,
        State,
        TypeExpr,
    )
    from dinkster_schema.wire import schema_from_wire, schema_to_wire

    def boxes(
        input_id: str, when: Formula | None, rendition: str | Formula = "regions"
    ) -> NodeSchema:
        return NodeSchema(
            "test.boxes",
            body=(
                Input("incoming", TypeExpr.concrete("REGION"), required=False),
                Input("keep", TypeExpr.concrete("BOOLEAN"), default=False),
                # A section is layout only: the state row stays at top level.
                Section("editor", rows=(State("drawn", TypeExpr.concrete("json"), default=None),)),
                Output(
                    "regions",
                    TypeExpr.concrete("REGION"),
                    represents=OutputRepresents(input_id, rendition, when=when),
                ),
            ),
        )

    schema = boxes("drawn", Formula("not linked(incoming) or keep"))
    wire = schema_to_wire(schema)
    represents = next(
        row["represents"]
        for row in cast("list[dict[str, Any]]", wire["body"])
        if row["id"] == "regions"
    )
    assert represents == {
        "input": "drawn",
        "rendition": "regions",
        "when": {"formula": "not linked(incoming) or keep"},
    }
    assert schema_from_wire(wire).outputs[0].represents == schema.outputs[0].represents
    assert schema_from_wire(schema_to_wire(schema, wire_version=2)) == schema
    conditional = boxes("drawn", None, Formula("'regions' if keep else 'outline'"))
    restored = schema_from_wire(schema_to_wire(conditional))
    assert restored.outputs[0].represents == conditional.outputs[0].represents
    with pytest.raises(ValueError, match="formula renditions require schema wire 3"):
        schema_to_wire(conditional, wire_version=2)
    with pytest.raises(ValueError, match="formula renditions require schema wire 3"):
        schema_from_wire({**schema_to_wire(conditional), "schemaVersion": 2})
    # A plain input is neither a chosen asset nor a drawn value.
    with pytest.raises(ValueError, match="asset widget or be a state row"):
        boxes("keep", None)
    with pytest.raises(ValueError):
        boxes("drawn", Formula("linked(missing)"))
