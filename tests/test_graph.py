import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from dinkster_graph import (
    PORTS_NODE_ID,
    Graph,
    GraphCycleError,
    GraphNode,
    Link,
    RegionNode,
    RegionOutput,
    TypedLiteral,
    graph_from_wire,
    graph_to_wire,
    has_errors,
    migrate_node_replacements,
    plan,
    validate,
)
from dinkster_graph.residency import ResidentRoute, ResidentTopology
from dinkster_schema import (
    ComboWidget,
    Formula,
    Group,
    IndexedInputChain,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    Named,
    Node,
    NodeSchema,
    Numbered,
    Output,
    OutputFamilyMapping,
    ReplacementCase,
    ReplacementLink,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Rule,
    SelectorSpec,
    TypeExpr,
    build_schemas,
    schema_from_wire,
    schema_to_wire,
)
from scaffold_nodes import SCAFFOLD_NODES

SCHEMAS = build_schemas(SCAFFOLD_NODES)
SCHEMAS["test.list_input"] = NodeSchema(
    node_type="test.list_input",
    body=(Input("list", TypeExpr.list_of(TypeExpr.variable("T"))),),
)


@pytest.mark.parametrize("kind", ["video", "picture", None])
@pytest.mark.parametrize("route", ["direct", "forwarded", "into-region", "out-of-region"])
def test_picture_only_rule_uses_declared_connected_kind(kind: str | None, route: str) -> None:
    latent = TypeExpr.concrete("LATENT")
    schemas = {
        "producer": NodeSchema(
            "producer",
            body=(
                Output(
                    "result",
                    latent,
                    declared_facts={} if kind is None else {"latent_kind": Formula(repr(kind))},
                    media_facts={"frames": Formula("9")},
                ),
            ),
        ),
        "forward": NodeSchema(
            "forward",
            body=(
                Input("value", latent),
                Input("other", latent, required=False),
                Output(
                    "result",
                    latent,
                    declared_facts={
                        "latent_kind": Formula(
                            'declared(other, "latent_kind") '
                            'if known(declared(other, "latent_kind")) '
                            'else declared(value, "latent_kind")'
                        )
                    },
                ),
            ),
        ),
        "consumer": NodeSchema(
            "consumer",
            body=(Input("value", latent), Output("result", latent)),
            validate=(
                Rule(
                    Formula('declared(value, "latent_kind") != "video"'),
                    "This operation only works on picture latents.",
                ),
            ),
        ),
    }
    schemas = {name: schema_from_wire(schema_to_wire(schema)) for name, schema in schemas.items()}
    nodes: dict[str, GraphNode | RegionNode] = {"producer": GraphNode("producer")}
    if route == "forwarded":
        nodes["forward"] = GraphNode("forward", {"value": Link("producer", "result")})
    nodes["consumer"] = GraphNode(
        "consumer", {"value": Link("forward" if route == "forwarded" else "producer", "result")}
    )
    target = "consumer"
    consumer_path = "consumer"
    if route == "into-region":
        nodes.pop("consumer")
        nodes["region"] = RegionNode(
            "repeat",
            Graph({"consumer": GraphNode("consumer", {"value": Link(PORTS_NODE_ID, "value")})}),
            ports={"value": latent, "count": TypeExpr.concrete("INT")},
            inputs={"value": Link("producer", "result"), "count": 1},
            count_port="count",
            outputs={"result": RegionOutput(Link("consumer", "result"), mode="last")},
        )
        target = "region"
        consumer_path = "region/consumer"
    elif route == "out-of-region":
        nodes.pop("producer")
        nodes["region"] = RegionNode(
            "repeat",
            Graph({"producer": GraphNode("producer")}),
            ports={"count": TypeExpr.concrete("INT")},
            inputs={"count": 1},
            count_port="count",
            outputs={"result": RegionOutput(Link("producer", "result"), mode="last")},
        )
        nodes["consumer"] = GraphNode("consumer", {"value": Link("region", "result")})
    diagnostics = validate(Graph(nodes), schemas, [target])
    assert [(d.node_id, d.code, d.message) for d in diagnostics] == (
        [(consumer_path, "rule-failed", "consumer: This operation only works on picture latents.")]
        if kind == "video"
        else []
    )


@pytest.mark.parametrize("mode", ["unmatched", "matched", "fallback", "later-rule"])
def test_guarded_replacement_keeps_unmatched_source_and_unknown_diagnostic(mode: str) -> None:
    integer = TypeExpr.concrete("INT")
    guarded = ReplacementCase.build(
        "current",
        when=ReplacementPredicate.value_equals("value", 7),
        inputs={"value": MappingSource.copy("value")},
        outputs={"result": "result"},
    )
    fallback = ReplacementCase.build(
        "current",
        inputs={"value": MappingSource.copy("value")},
        outputs={"result": "result"},
    )
    cases = (guarded, fallback) if mode == "fallback" else (guarded,)
    rules = (ReplacementRule("retired", cases),)
    if mode == "later-rule":
        rules += (ReplacementRule("retired", (fallback,)),)
    current = schema_from_wire(
        schema_to_wire(
            NodeSchema(
                "current",
                body=(Input("value", integer), Output("result", integer)),
                replacements=rules,
            )
        )
    )
    sink = NodeSchema("sink", body=(Input("value", integer),))
    original = Graph(
        {
            "old": GraphNode("retired", {"value": 7 if mode == "matched" else 19}),
            "sink": GraphNode("sink", {"value": Link("old", "result")}),
        }
    )
    available = {"current": current, "sink": sink}
    migrated = migrate_node_replacements(original, available)
    assert migrated.nodes["sink"] == original.nodes["sink"]
    diagnostics = validate(migrated, available, ["sink"])
    if mode == "unmatched":
        assert migrated == original
        assert any(d.code == "unknown-node-type" and d.node_id == "old" for d in diagnostics)
    else:
        replaced = migrated.nodes["old"]
        assert isinstance(replaced, GraphNode) and replaced.node_type == "current"
        assert replaced.inputs == original.nodes["old"].inputs
        assert diagnostics == []


@pytest.mark.parametrize("inputs", [{}, {"batch": None}, {"batch": Link("source", "batch")}])
def test_saved_wire_type_guard_does_not_guess_from_native_values_or_schemas(
    inputs: dict[str, object],
) -> None:
    integer = TypeExpr.concrete("INT")
    current = schema_from_wire(
        schema_to_wire(
            NodeSchema(
                "current",
                body=(Input("notice", integer),),
                replacements=(
                    ReplacementRule(
                        "previous",
                        (
                            ReplacementCase.build(
                                "current",
                                when=ReplacementPredicate.all_of(
                                    ReplacementPredicate.input_type_not_in("batch", "IMAGE", "MASK")
                                ),
                                inputs={"notice": MappingSource.constant(1)},
                                discard_inputs=("batch",),
                            ),
                            ReplacementCase.build(
                                "current",
                                inputs={"notice": MappingSource.constant(0)},
                                discard_inputs=("batch",),
                            ),
                        ),
                    ),
                ),
            )
        )
    )
    source = NodeSchema("source", body=(Output("batch", TypeExpr.concrete("LATENT")),))
    graph = Graph({"source": GraphNode("source"), "old": GraphNode("previous", inputs)})
    migrated = migrate_node_replacements(graph, {"current": current, "source": source})
    node = migrated.nodes["old"]
    assert isinstance(node, GraphNode) and node.node_type == "current"
    assert node.inputs == {"notice": 0}


@pytest.mark.parametrize(
    "consumer", ["none", "other-output", "input", "region-input", "export", "continue", "until"]
)
def test_output_connected_selects_loss_case_only_for_the_named_live_output(consumer: str) -> None:
    integer = TypeExpr.concrete("INT")
    predicate = ReplacementPredicate.all_of(
        ReplacementPredicate.not_(
            ReplacementPredicate.not_(ReplacementPredicate.output_connected("lost"))
        ),
        ReplacementPredicate.any_of(ReplacementPredicate.always()),
    )
    schema = schema_from_wire(
        schema_to_wire(
            NodeSchema(
                "current",
                body=(Input("loss", integer), Output("kept", integer), Output("other", integer)),
                replacements=(
                    ReplacementRule(
                        "retired",
                        (
                            ReplacementCase.build(
                                "current",
                                when=predicate,
                                warning="The connected output changes.",
                                inputs={"loss": MappingSource.constant(1)},
                                outputs={"kept": "lost", "other": "other"},
                            ),
                            ReplacementCase.build(
                                "current",
                                inputs={"loss": MappingSource.constant(0)},
                                outputs={"kept": "lost", "other": "other"},
                            ),
                        ),
                    ),
                ),
            )
        )
    )
    nodes: dict[str, GraphNode | RegionNode] = {"old": GraphNode("retired", {"lost": 123})}
    if consumer in ("input", "other-output"):
        nodes["sink"] = GraphNode(
            "sink", {"value": Link("old", "other" if consumer == "other-output" else "lost")}
        )
    elif consumer == "region-input":
        nodes["sink"] = RegionNode("map", Graph({}), inputs={"value": Link("old", "lost")})
    graph = Graph(nodes)
    nested = consumer in ("export", "continue", "until")
    if nested:
        graph = Graph(
            {
                "frame": RegionNode(
                    "repeat",
                    graph,
                    outputs={"result": RegionOutput(Link("old", "lost"))}
                    if consumer == "export"
                    else {},
                    continue_source=Link("old", "lost") if consumer == "continue" else None,
                    until_source=Link("old", "lost") if consumer == "until" else None,
                ),
                "old": GraphNode("unrelated"),
            }
        )
    migrated = migrate_node_replacements(graph, {schema.node_type: schema})
    if nested:
        frame = migrated.nodes["frame"]
        assert isinstance(frame, RegionNode)
        expected = Link("old", "kept")
        if consumer == "export":
            assert frame.outputs["result"].source == expected
        elif consumer == "continue":
            assert frame.continue_source == expected
        else:
            assert frame.until_source == expected
        migrated = frame.body
    result = migrated.nodes["old"]
    assert isinstance(result, GraphNode)
    assert result.node_type == "current"
    assert result.inputs["loss"] == (0 if consumer in ("none", "other-output") else 1)
    if consumer in ("input", "region-input", "other-output"):
        assert migrated.nodes["sink"].inputs["value"] == Link(
            "old", "other" if consumer == "other-output" else "kept"
        )


@pytest.mark.parametrize("capacity", [2, 3, 50])
def test_indexed_import_chain_preserves_order_and_output_consumers(capacity: int) -> None:
    integer = TypeExpr.concrete("INT")
    case = ReplacementCase.build(
        "batch",
        indexed_inputs=IndexedInputChain(
            "count", 2, 1000, "value", "items", "item", "item", capacity
        ),
        outputs={"result": "values"},
    )
    schema = NodeSchema(
        "batch",
        body=(
            Group(
                "items",
                value=Input("item", integer),
                keys=Numbered("item", start=0),
                min_members=1,
                max_members=capacity,
                optional_after_minimum=True,
            ),
            Output("result", integer),
        ),
        replacements=(ReplacementRule("old.batch", (case,)),),
    )
    schemas = {"batch": schema, "sink": NodeSchema("sink", body=(Input("value", integer),))}
    for count in (2, 50, 51, 99, 100, 1000):
        original = Graph(
            {
                "old": GraphNode(
                    "old.batch",
                    {"count": count, **{f"value_{i}": i * 7 - 13 for i in range(1, count + 1)}},
                ),
                "sink1": GraphNode("sink", {"value": Link("old", "values")}),
                "sink2": GraphNode("sink", {"value": Link("old", "values")}),
            }
        )
        migrated = migrate_node_replacements(original, schemas)

        def values(node_id: str, graph: Graph = migrated) -> list[object]:
            result: list[object] = []
            pending: list[object] = [Link(node_id, "values")]
            while pending:
                value = pending.pop()
                if not isinstance(value, Link):
                    result.append(value)
                    continue
                node = graph.nodes[value.node_id]
                assert isinstance(node, GraphNode)
                ports = (
                    sorted(node.inputs, key=lambda port: int(port.removeprefix("items.item")))
                    if node.node_type == "batch"
                    else list(node.inputs)
                )
                pending.extend(node.inputs[port] for port in reversed(ports))
            return result

        for target in ("sink1", "sink2"):
            assert values(target) == [i * 7 - 13 for i in range(1, count + 1)]
    for count in (True, None, "50", 2.5, 1, 1001, Link("other", "count")):
        with pytest.raises(ValueError, match="indexed input count"):
            migrate_node_replacements(
                Graph({"old": GraphNode("old.batch", {"count": count})}), schemas
            )


@pytest.mark.parametrize("shared", [True, False])
def test_resident_chain_requires_one_common_process(shared: bool) -> None:
    model = TypeExpr.concrete("custom.RESIDENT")
    schemas = {
        name: NodeSchema(name, body=(Input("value", model), Output("out", model)))
        for name in ("source", "middle", "sink")
    }
    topology = ResidentTopology(
        frozenset({"custom.RESIDENT"}),
        {
            "source": (ResidentRoute("left", "producer"),),
            "middle": (ResidentRoute("left", "middle"), ResidentRoute("right", "middle")),
            "sink": (ResidentRoute("left" if shared else "right", "consumer"),),
        },
    )
    graph = Graph(
        {
            "a": GraphNode("source"),
            "b": GraphNode("middle", {"value": Link("a", "out")}),
            "c": GraphNode("sink", {"value": Link("b", "out")}),
        }
    )
    problems = topology.validate(graph, schemas)
    assert bool(problems) is not shared
    if not shared:
        assert problems[0].node_id == "c"
        assert problems[0].input_id == "value"


@pytest.mark.parametrize(
    ("provider", "worker", "refused"),
    [(None, None, True), ("alternate", None, False), (None, "remote", False)],
)
def test_resident_routes_follow_default_provider_and_worker_placement(
    provider: str | None, worker: str | None, refused: bool
) -> None:
    model = TypeExpr.concrete("custom.RESIDENT")
    schemas = {
        "source": NodeSchema("source", body=(Output("out", model),)),
        "sink": NodeSchema("sink", body=(Input("value", model),)),
    }
    topology = ResidentTopology(
        frozenset({"custom.RESIDENT"}),
        {
            "source": (
                ResidentRoute("isolated", "source", provider="builtin"),
                ResidentRoute("shared", "source", provider="alternate"),
                ResidentRoute("shared", "source", "remote", False, "builtin"),
            ),
            "sink": (ResidentRoute("shared", "sink"),),
        },
    )
    graph = Graph(
        {
            "a": GraphNode(
                "source", {} if provider is None else {"provider": TypedLiteral("STRING", provider)}
            ),
            "b": GraphNode("sink", {"value": Link("a", "out")}),
        }
    )
    problems = topology.validate(graph, schemas, lambda path: worker if path == "a" else None)
    assert bool(problems) is refused
    if refused:
        assert problems[0].node_id == "b"
        assert "pack 'source'" in problems[0].message
        assert "Pack 'sink'" in problems[0].message


@pytest.mark.parametrize("lost", ["incoming", "outgoing", "region-input"])
def test_retired_node_refuses_to_silently_drop_live_connections(lost: str) -> None:
    integer = TypeExpr.concrete("INT")
    schemas = {
        "current": NodeSchema(
            "current",
            body=(Input("value", integer, default=99), Output("value", integer)),
            replacements=(
                ReplacementRule(
                    "retired", (ReplacementCase.build("current", outputs={"value": "result"}),)
                ),
            ),
        )
    }
    nodes: dict[str, GraphNode | RegionNode] = {"old": GraphNode("retired")}
    if lost == "incoming":
        nodes["source"] = GraphNode("current", {"value": 37})
        nodes["old"] = GraphNode("retired", {"operand": Link("source", "value")})
    elif lost == "outgoing":
        nodes["sink"] = GraphNode("current", {"value": Link("old", "unmapped")})
    else:
        nodes["region"] = RegionNode("map", Graph({}), inputs={"input": Link("old", "unmapped")})
    original = Graph(nodes)
    with pytest.raises(ValueError, match="connection"):
        migrate_node_replacements(original, schemas)
    assert original == Graph(nodes)


def test_replacement_explicitly_discards_only_the_lower_priority_connection() -> None:
    integer = TypeExpr.concrete("INT")
    target = NodeSchema(
        "current",
        body=(Input("value", integer), Output("result", integer)),
        replacements=(
            ReplacementRule(
                "retired",
                (
                    ReplacementCase.build(
                        "current",
                        inputs={"value": MappingSource.copy("primary")},
                        outputs={"result": "result"},
                        discard_inputs=("fallback",),
                    ),
                ),
            ),
        ),
    )
    from dinkster_schema import schema_to_wire

    target = schema_from_wire(schema_to_wire(target))
    original = Graph(
        {
            "chosen": GraphNode("source"),
            "unused": GraphNode("source"),
            "old": GraphNode(
                "retired",
                {
                    "primary": Link("chosen", "out"),
                    "fallback": Link("unused", "out"),
                },
            ),
            "sink": GraphNode("sink", {"value": Link("old", "result")}),
        }
    )
    migrated = migrate_node_replacements(original, {target.node_type: target})
    assert migrated.nodes["old"].inputs == {"value": Link("chosen", "out")}
    assert migrated.nodes["sink"] == original.nodes["sink"]
    assert migrated.nodes["unused"] == original.nodes["unused"]


def test_replacement_prefix_preserves_text_and_refuses_nontext() -> None:
    from dinkster_schema.replace import rule_from_wire, rule_to_wire

    rule = rule_from_wire(
        {
            "from": "retired",
            "cases": [
                {
                    "to": "current",
                    "inputs": {
                        "path": {
                            "kind": "value",
                            "input": "directory",
                            "transform": {"kind": "prefix", "text": "mounts/input/"},
                        }
                    },
                }
            ],
        }
    )
    schema = NodeSchema(
        "current", body=(Input("path", TypeExpr.concrete("STRING")),), replacements=(rule,)
    )
    schemas = {"current": schema}
    for source, expected in (("frames/shot1", "mounts/input/frames/shot1"), ("", "mounts/input/")):
        result = migrate_node_replacements(
            Graph({"old": GraphNode("retired", {"directory": source})}), schemas
        )
        assert result.nodes["old"].inputs == {"path": expected}
    missing = migrate_node_replacements(Graph({"old": GraphNode("retired")}), schemas)
    assert missing.nodes["old"].inputs == {}
    for value in (None, False, 3, [], {}):
        with pytest.raises(ValueError, match="must be text to prefix"):
            migrate_node_replacements(
                Graph({"old": GraphNode("retired", {"directory": value})}), schemas
            )
    wire: Any = rule_to_wire(rule)
    for invalid in (None, False, 3, [], {}):
        wire["cases"][0]["inputs"]["path"]["transform"]["text"] = invalid
        with pytest.raises(ValueError, match="prefix text must be a string"):
            rule_from_wire(wire)


def test_replacement_guards_and_values_read_stored_slot_choices_alongside_connections() -> None:
    string = TypeExpr.concrete("STRING")
    case = ReplacementCase.build(
        "current",
        when=ReplacementPredicate.all_of(
            ReplacementPredicate.value_present("payload"),
            ReplacementPredicate.value_equals("payload", "image"),
            ReplacementPredicate.input_connected("payload"),
        ),
        inputs={
            "kind": MappingSource.from_value("payload"),
            "payload": MappingSource.link("payload"),
        },
        input_families={
            "kinds": InputFamilyMapping.copy(
                "oldKinds",
                inputs={"value": MappingSource.from_value("value")},
                source_template=("value",),
            ),
        },
    )
    schemas = {
        "current": NodeSchema(
            "current",
            body=(
                Input("kind", string),
                Input("payload", string),
                Group("kinds", value=Input("value", string), keys=Named(("a", "z"))),
            ),
            replacements=(ReplacementRule("retired", (case, ReplacementCase.build("wrong"))),),
        ),
        "wrong": NodeSchema("wrong"),
        "source": NodeSchema("source", body=(Output("value", string),)),
    }
    graph = Graph(
        {
            "old": GraphNode(
                "retired",
                {"payload": Link("source", "value")},
                slot_variants={"payload": "image", "oldKinds.z": "text", "oldKinds.a": "audio"},
            ),
            "source": GraphNode("source"),
        }
    )
    migrated = migrate_node_replacements(graph, schemas)
    node = migrated.nodes["old"]
    assert isinstance(node, GraphNode) and node.node_type == "current"
    assert node.inputs == {
        "kind": "image",
        "payload": Link("source", "value"),
        "kinds.z": "text",
        "kinds.a": "audio",
    }
    assert list(node.inputs) == ["kind", "payload", "kinds.z", "kinds.a"]


@pytest.mark.parametrize(("stored", "pick"), [(True, "b2"), (False, "b1")])
@pytest.mark.parametrize("selected_by_link_growth", [False, True])
def test_a_rule_naming_a_foreign_nodes_inputs_renames_them_and_moves_its_stored_value(
    stored: bool, pick: str, selected_by_link_growth: bool
) -> None:
    from dinkster_schema import ReplacementMigration
    from dinkster_schema.replace import rule_from_wire, rule_to_wire

    integer = TypeExpr.concrete("INT")
    branches = {
        "branch": InputFamilyMapping.from_members(
            InputFamilyMember.build("b1", inputs={"value": MappingSource.copy("on_false")}),
            InputFamilyMember.build("b2", inputs={"value": MappingSource.copy("on_true")}),
        )
    }
    rule = ReplacementRule(
        "ForeignSwitch",
        tuple(
            ReplacementCase.build(
                "test.switch",
                when=when,
                inputs={"pick": source},
                input_families=branches,
                outputs={"result": "output"},
            )
            for when, source in (
                (ReplacementPredicate.input_connected("switch"), MappingSource.link("switch")),
                (ReplacementPredicate.value_equals("switch", True), MappingSource.constant("b2")),
                (None, MappingSource.constant("b1")),
            )
        ),
        migration=ReplacementMigration(("switch", "on_false", "on_true")),
    )
    assert rule_from_wire(json.loads(json.dumps(rule_to_wire(rule)))) == rule
    pick_types = (
        ("INT", "BOOLEAN", "STRING", "COMBO") if selected_by_link_growth else ("BOOLEAN", "STRING")
    )
    names = (
        (
            Input(
                "names", TypeExpr.list_of(TypeExpr.concrete("STRING")), required=False, hidden=True
            ),
        )
        if selected_by_link_growth
        else ()
    )
    schemas = {
        "test.switch": NodeSchema(
            "test.switch",
            body=(
                Input("pick", TypeExpr.union(*pick_types), required=False),
                *names,
                Group(
                    "branch",
                    value=Input("value", integer, required=False, lazy=selected_by_link_growth),
                    keys=Named(("b1", "b2")),
                    grows="link" if selected_by_link_growth else "button",
                    min_members=1 if selected_by_link_growth else 0,
                ),
                Output("result", integer),
            ),
            replacements=(rule,),
            selector=SelectorSpec("pick", "branch", names="names")
            if selected_by_link_growth
            else None,
        ),
        "source": NodeSchema("source", body=(Output("value", integer),)),
        "sink": NodeSchema("sink", body=(Input("value", integer),)),
    }
    graph = Graph(
        {
            "a": GraphNode("source"),
            "b": GraphNode("source"),
            "old": GraphNode(
                "ForeignSwitch",
                {
                    "switch": stored,
                    "on_false": Link("a", "value"),
                    **({} if selected_by_link_growth else {"on_true": Link("b", "value")}),
                },
            ),
            "use": GraphNode("sink", {"value": Link("old", "output")}),
        }
    )
    migrated = migrate_node_replacements(graph, schemas)
    node = migrated.nodes["old"]
    assert isinstance(node, GraphNode) and node.node_type == "test.switch"
    # A plain pick on a union input carries its type. A button group keeps its
    # members, and so does a selector's group grown by links, unwired ones too:
    # the pick names them by key and position.
    assert node.inputs == {
        "pick": TypedLiteral("STRING", pick),
        "branch.b1": Link("a", "value"),
        **({} if selected_by_link_growth else {"branch.b2": Link("b", "value")}),
    }
    assert node.output_members == {"branch": ("b1", "b2")}
    assert migrated.nodes["use"].inputs["value"] == Link("old", "result")
    assert [d.code for d in validate(migrated, schemas, ["use"]) if d.severity == "error"] == []


def test_a_copied_counted_output_group_keeps_each_wire_on_its_member_or_reports_it() -> None:
    from dinkster_schema import Count, Formula, validate_replacement_references

    integer = TypeExpr.concrete("INT")

    def counted(group_id: str, count: str, start: int = 0) -> Group:
        return Group(
            group_id,
            value=Output("v", integer),
            keys=Numbered("", start=start),
            grows=Count(Formula(count)),
            max_members=8,
        )

    old = NodeSchema("old.node", body=(Input("n", integer, default=1), counted("results", "n")))
    consumer = NodeSchema("use.node", body=(Input("x", integer), Output("y", integer)))

    def target(count: MappingSource, start: int = 0) -> NodeSchema:
        case = ReplacementCase.build(
            "new.node",
            inputs={"count": count},
            output_families={"values": OutputFamilyMapping.copy("results")},
        )
        return NodeSchema(
            "new.node",
            body=(Input("count", integer, default=1), counted("values", "count", start)),
            replacements=(ReplacementRule("old.node", (case,)),),
        )

    # Three members, not the default one; the consumer reads the third.
    graph = Graph(
        {
            "old": GraphNode("old.node", {"n": 3}, output_members={"results": ("0", "1", "2")}),
            "use": GraphNode("use.node", {"x": Link("old", "results.2")}),
        }
    )

    def opened(new: NodeSchema) -> list[tuple[str, str | None]]:
        schemas = {"new.node": new, "use.node": consumer}
        migrated = migrate_node_replacements(graph, schemas)
        assert migrated.nodes["use"].inputs["x"] == Link("old", "values.2")
        return [
            (d.code, d.node_id)
            for d in validate(migrated, schemas, ["use"])
            if d.severity == "error"
        ]

    same = target(MappingSource.copy("n"))
    assert validate_replacement_references({"old.node": old, "new.node": same}) == ()
    assert opened(same) == []
    # Fewer members than the wires need: the wire stays and the node it feeds reports it.
    fewer = target(MappingSource.constant(2))
    assert validate_replacement_references({"old.node": old, "new.node": fewer}) == ()
    assert opened(fewer) == [("dangling-output", "use")]
    # Another naming would move the wire to another member: refused when the pack loads.
    shifted = target(MappingSource.copy("n"), start=1)
    problems = validate_replacement_references({"old.node": old, "new.node": shifted})
    assert len(problems) == 1
    assert problems[0].message.endswith(
        "output group 'values' of new.node names its members differently from output group "
        "'results' of old.node, so a copied wire would reach another member; give the two "
        "groups the same naming"
    )


def test_retired_family_node_keeps_order_links_helpers_and_region_exports_on_reopen() -> None:
    integer = TypeExpr.concrete("INT")
    case = ReplacementCase.build(
        "current",
        when=ReplacementPredicate.value_equals("metadata", [1, {"revision": 2}]),
        nodes={"relay": ReplacementNode("relay")},
        input_families={
            "items": InputFamilyMapping.copy(
                "oldItems",
                inputs={"value": MappingSource.copy("value")},
                source_template=("value",),
                member_ids="targetPositions",
            )
        },
        output_families={"results": OutputFamilyMapping.copy("oldResults")},
        links=(ReplacementLink("results.1", "relay:input"),),
        outputs={"relay:value": "final"},
    )
    schemas = {
        "current": NodeSchema(
            "current",
            body=(
                Group("items", value=Input("item", integer), keys=Numbered("n", start=0)),
                Group("results", value=Output("result", integer), keys=Numbered("", start=0)),
            ),
            replacements=(ReplacementRule("retired", (case, ReplacementCase.build("wrong"))),),
        ),
        "wrong": NodeSchema("wrong"),
        "relay": NodeSchema("relay", body=(Input("input", integer), Output("value", integer))),
    }
    body = Graph(
        {
            "old": GraphNode(
                "retired",
                {"oldItems.second": 91, "oldItems.first": 37, "metadata": [1.0, {"revision": 2.0}]},
                output_members={"oldResults": ("1", "0")},
            ),
            "sink": GraphNode("relay", {"input": Link("old", "oldResults.0")}),
        }
    )
    graph = Graph(
        {
            "region": RegionNode(
                "map",
                body,
                outputs={"result": RegionOutput(Link("old", "final"))},
            )
        }
    )
    migrated = migrate_node_replacements(graph, schemas)
    region = migrated.nodes["region"]
    assert isinstance(region, RegionNode)
    current = region.body.nodes["old"]
    assert isinstance(current, GraphNode) and current.node_type == "current"
    assert list(current.inputs.items()) == [("items.n0", 91), ("items.n1", 37)]
    assert current.output_members == {"results": ("1", "0")}
    assert region.body.nodes["old:relay"].inputs == {"input": Link("old", "results.1")}
    assert region.body.nodes["sink"].inputs == {"input": Link("old", "results.0")}
    assert region.outputs["result"].source == Link("old:relay", "value")
    reopened = graph_from_wire(graph_to_wire(migrated))
    assert migrate_node_replacements(reopened, schemas) == migrated
    assert graph.nodes["region"] == RegionNode(
        "map",
        body,
        outputs={"result": RegionOutput(Link("old", "final"))},
    )


SPREAD_GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures" / "replace_spread_v1.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", SPREAD_GOLDEN["cases"], ids=lambda case: case["name"])
def test_a_spread_turns_one_stored_list_into_group_members_in_order(
    case: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    schemas = {wire["nodeType"]: schema_from_wire(wire) for wire in SPREAD_GOLDEN["schemas"]}
    graph = Graph({"old": GraphNode(case["type"], dict(case["values"]))})
    expect = case["expect"]
    if "error" in expect:
        with pytest.raises(ValueError) as raised:
            migrate_node_replacements(graph, schemas)
        assert expect["error"]["message"] in str(raised.value)
        return
    with caplog.at_level("WARNING", logger="dinkster_graph.migrate"):
        node = migrate_node_replacements(graph, schemas).nodes["old"]
    assert isinstance(node, GraphNode) and node.node_type == expect["type"]
    (family,) = expect["members"]
    in_group = {key: value for key, value in node.inputs.items() if key.startswith(family + ".")}
    assert in_group == expect["values"]
    members = list(dict.fromkeys(key.split(".")[1] for key in in_group))
    assert members == expect["members"][family]
    assert [record.getMessage() for record in caplog.records] == [
        warning["message"] for warning in expect["warnings"]
    ]


STRING = TypeExpr.concrete("STRING")
COMBO = TypeExpr.concrete("COMBO")


class _StringSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(node_type="test.string_source", body=(Output("value", STRING),))

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(value="text")


class _ComboRelayA(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.combo_a",
            body=(
                Input("value", COMBO, widget=ComboWidget(options=("a", "b"))),
                Output("value", COMBO),
            ),
        )

    @classmethod
    def execute(cls, *, value: str) -> Mapping[str, object]:
        return cls.outputs(value=value)


class _ComboRelayB(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.combo_b",
            body=(
                Input("value", COMBO, widget=ComboWidget(options=("x", "y"))),
                Output("value", COMBO),
            ),
        )

    @classmethod
    def execute(cls, *, value: str) -> Mapping[str, object]:
        return cls.outputs(value=value)


class _StringSink(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(node_type="test.string_sink", body=(Input("value", STRING),))


class _AcceptsComboOrString(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.combo_union",
            body=(Input("value", TypeExpr.union("COMBO", "STRING")),),
        )


class _AcceptsAnything(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="test.combo_wildcard",
            body=(Input("value", TypeExpr.wildcard()),),
        )


COMBO_SCHEMAS = build_schemas(
    (
        _StringSource,
        _ComboRelayA,
        _ComboRelayB,
        _StringSink,
        _AcceptsComboOrString,
        _AcceptsAnything,
    )
)


def valid_graph() -> Graph:
    return Graph(
        nodes={
            "g": GraphNode("dev.image.gradient", {"width": 8, "height": 8}),
            "i": GraphNode("dev.image.invert", {"image": Link("g", "image")}),
            "s": GraphNode("dev.image.stats", {"image": Link("i", "image")}),
        }
    )


def test_valid_graph_has_no_errors() -> None:
    assert not has_errors(validate(valid_graph(), SCHEMAS, ["s"]))


def test_plan_is_topological_and_output_driven() -> None:
    graph = Graph(
        nodes={
            **valid_graph().nodes,
            "orphan": GraphNode("dev.image.gradient", {}),
        }
    )
    order = plan(graph, ["s"])
    assert order.index("g") < order.index("i") < order.index("s")
    assert "orphan" not in order


def test_validation_codes() -> None:
    graph = Graph(
        nodes={
            "bad": GraphNode("no.such.type", {}),
            "missing": GraphNode("dev.image.invert", {}),
            "dangling": GraphNode("dev.image.invert", {"image": Link("ghost", "image")}),
            "wrongout": GraphNode("dev.image.invert", {"image": Link("missing", "nope")}),
        }
    )
    codes = {d.code for d in validate(graph, SCHEMAS, ["nowhere"])}
    assert {
        "unknown-target",
        "unknown-node-type",
        "missing-input",
        "dangling-link",
        "dangling-output",
    } <= codes


def test_type_mismatch_is_warning_not_error() -> None:
    graph = Graph(
        nodes={
            "a": GraphNode("dev.execution.value", {"value": 3}),
            "i": GraphNode("dev.image.invert", {"image": Link("a", "value")}),
        }
    )
    diags = validate(graph, SCHEMAS, ["i"])
    mismatches = [d for d in diags if d.code == "type-mismatch"]
    assert mismatches and all(d.severity == "warning" for d in mismatches)
    assert not has_errors(diags)


def test_combo_boundary_is_hard_both_directions_and_inside_lists() -> None:
    direct = Graph(
        nodes={
            "s": GraphNode("test.string_source", {}),
            "c": GraphNode("test.combo_a", {"value": Link("s", "value")}),
            "from_combo": GraphNode("test.combo_a", {"value": "a"}),
            "text": GraphNode("test.string_sink", {"value": Link("from_combo", "value")}),
        }
    )
    diags = validate(direct, COMBO_SCHEMAS, ["c", "text"])
    mismatches = [diag for diag in diags if diag.code == "type-mismatch"]
    assert len(mismatches) == 2
    assert all(diag.severity == "error" for diag in mismatches)
    assert has_errors(diags)

    class StringListSource(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.string_list_source",
                body=(Output("values", TypeExpr.list_of(STRING)),),
            )

    class ComboListSink(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.combo_list_sink",
                body=(Input("values", TypeExpr.list_of(COMBO)),),
            )

    class ComboListSource(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.combo_list_source",
                body=(Output("values", TypeExpr.list_of(COMBO)),),
            )

    class StringListSink(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.string_list_sink",
                body=(Input("values", TypeExpr.list_of(STRING)),),
            )

    class ComboScalarSink(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                node_type="test.combo_scalar_sink",
                body=(Input("value", COMBO),),
            )

    list_schemas = build_schemas(
        (
            StringListSource,
            ComboListSink,
            ComboListSource,
            StringListSink,
            ComboScalarSink,
            _ComboRelayA,
        )
    )
    list_graph = Graph(
        nodes={
            "strings": GraphNode("test.string_list_source", {}),
            "combos": GraphNode("test.combo_list_source", {}),
            "combo_sink": GraphNode("test.combo_list_sink", {"values": Link("strings", "values")}),
            "string_sink": GraphNode("test.string_list_sink", {"values": Link("combos", "values")}),
            "list_to_scalar": GraphNode(
                "test.combo_scalar_sink", {"value": Link("combos", "values")}
            ),
            "scalar": GraphNode("test.combo_a", {"value": "a"}),
            "scalar_to_list": GraphNode(
                "test.combo_list_sink", {"values": Link("scalar", "value")}
            ),
        }
    )
    list_mismatches = [
        diag
        for diag in validate(list_graph, list_schemas, ["combo_sink", "string_sink"])
        if diag.code == "type-mismatch"
    ]
    assert len(list_mismatches) == 2
    assert all(diag.severity == "error" for diag in list_mismatches)
    cardinality = validate(list_graph, list_schemas, ["list_to_scalar", "scalar_to_list"])
    assert {diag.code for diag in cardinality if "-into-" in diag.code} == {
        "list-into-scalar",
        "scalar-into-list",
    }


@pytest.mark.parametrize(
    ("type_id", "value", "valid"),
    [
        ("INT", True, False),
        ("INT", 2.5, False),
        ("INT", -3, True),
        ("FLOAT", "normal", False),
        ("FLOAT", False, False),
        ("FLOAT", 3, True),
        ("FLOAT", 0.375, True),
        ("STRING", 3, False),
        ("STRING", "", True),
        ("BOOLEAN", 1, False),
        ("BOOLEAN", False, True),
        ("COMBO", {"value": "a"}, False),
        ("COMBO", True, True),
        ("FLOAT", None, False),
    ],
)
@pytest.mark.parametrize("stamped", [False, True])
def test_primitive_literal_payload_matches_declared_type(
    type_id: str, value: object, valid: bool, stamped: bool
) -> None:
    schema = NodeSchema(
        node_type="test.literal", body=(Input("value", TypeExpr.concrete(type_id)),)
    )
    graph = Graph(
        nodes={
            "n": GraphNode(
                "test.literal", {"value": TypedLiteral(type_id, value) if stamped else value}
            )
        }
    )
    diagnostics = validate(graph, {"test.literal": schema}, ["n"])
    assert has_errors(diagnostics) is not valid
    if not valid:
        assert any(
            d.code == "literal-type" and d.node_id == "n" and d.input_id == "value"
            for d in diagnostics
        )


def test_nested_list_and_stamp_cannot_hide_invalid_primitive_literal() -> None:
    schema = NodeSchema(
        node_type="test.literal",
        body=(Input("value", TypeExpr.list_of(TypeExpr.list_of(TypeExpr.concrete("INT")))),),
    )
    for value in ([[2, True]], TypedLiteral("list<list<INT>>", [[2, True]])):
        graph = Graph(nodes={"n": GraphNode("test.literal", {"value": value})})
        assert has_errors(validate(graph, {"test.literal": schema}, ["n"]))
    assert not has_errors(
        validate(
            Graph(nodes={"n": GraphNode("test.literal", {"value": [[2, -3], []]})}),
            {"test.literal": schema},
            ["n"],
        )
    )
    scalar = NodeSchema(node_type="test.scalar", body=(Input("value", TypeExpr.concrete("FLOAT")),))
    assert has_errors(
        validate(
            Graph(
                nodes={"n": GraphNode("test.scalar", {"value": TypedLiteral("STRING", "normal")})}
            ),
            {"test.scalar": scalar},
            ["n"],
        )
    )


@pytest.mark.parametrize(
    ("extra", "expected_code"),
    (
        (TypedLiteral("INT", 7), None),
        (TypedLiteral("STRING", "seven"), None),
        (7, "literal-on-nonconcrete"),
        (TypedLiteral("missing.type", 7), "typed-literal-unknown-type"),
        (TypedLiteral("list<INT>", 7), "literal-shape"),
    ),
)
@pytest.mark.parametrize("in_body", (False, True))
def test_authored_inputs_use_ordinary_typed_literal_admission(
    extra: object, expected_code: str | None, in_body: bool
) -> None:
    declared = (Input("choice", STRING),)
    wildcard = TypeExpr.wildcard()
    schemas = {
        "test.authored": NodeSchema("test.authored", body=declared, additional_inputs=wildcard)
        if in_body
        else NodeSchema("test.authored", body=(*declared,), additional_inputs=wildcard)
    }
    graph = Graph(
        nodes={
            "authored": GraphNode(
                "test.authored",
                {"choice": "outside-menu", "2": extra, "9": TypedLiteral("STRING", "nine")},
            )
        }
    )
    diagnostics = validate(graph, schemas, ["authored"], known_types={"INT", "STRING"})
    if expected_code is None:
        assert diagnostics == []
    else:
        assert any(d.code == expected_code and d.severity == "error" for d in diagnostics)


def test_typed_literal_cardinality_is_structural() -> None:
    # A list stamp into a definitely-scalar input (union) and a scalar stamp
    # into a definitely-list input are errors, mirroring the link path.
    graph = Graph(
        nodes={
            "s": GraphNode(
                "dev.gallery.sockets",
                {"union2": TypedLiteral("list<INT>", [1])},
            ),
            "l": GraphNode("test.list_input", {"list": TypedLiteral("INT", 7)}),
        }
    )
    codes = {d.code for d in validate(graph, SCHEMAS, ["s", "l"], known_types={"INT"})}
    assert "list-into-scalar" in codes
    assert "scalar-into-list" in codes


def test_cycle_detected() -> None:
    graph = Graph(
        nodes={
            "x": GraphNode("dev.image.invert", {"image": Link("y", "image")}),
            "y": GraphNode("dev.image.invert", {"image": Link("x", "image")}),
        }
    )
    assert any(d.code == "cycle" for d in validate(graph, SCHEMAS, ["x"]))
    with pytest.raises(GraphCycleError):
        plan(graph, ["x"])


@pytest.mark.parametrize(
    ("nodes", "targets", "expected"),
    [
        ({"end": GraphNode("dinkster.utilities.end_loop")}, ["end"], "loop.unmatchedEnd"),
        ({"start": GraphNode("dinkster.utilities.start_loop")}, ["start"], "loop.unmatchedStart"),
        (
            {
                "a": GraphNode("dinkster.utilities.start_loop"),
                "b": GraphNode("dinkster.utilities.start_loop"),
                "end": GraphNode(
                    "dinkster.utilities.end_loop",
                    {"x": Link("a", "value"), "y": Link("b", "value")},
                ),
            },
            ["end"],
            "loop.ambiguousNesting",
        ),
        (
            {
                "start": GraphNode("dinkster.utilities.start_loop"),
                "end": GraphNode("dinkster.utilities.end_loop", {"x": Link("start", "value")}),
                "escape": GraphNode("relay", {"x": Link("start", "value")}),
            },
            ["end", "escape"],
            "loop.bodyEscape",
        ),
        (
            {
                "start": GraphNode("dinkster.utilities.start_loop"),
                "body": GraphNode("relay", {"x": Link("start", "value")}),
                "end": GraphNode(
                    "dinkster.utilities.end_loop", {"accumulate": Link("body", "value")}
                ),
            },
            ["end"],
            "loop.accumulateFromBody",
        ),
    ],
)
@pytest.mark.parametrize("inside_region", [False, True])
def test_loop_boundary_diagnostics_are_structural(nodes, targets, expected, inside_region) -> None:
    schemas = {
        kind: NodeSchema(
            kind,
            body=(
                *tuple(
                    Input(name, TypeExpr.wildcard(), required=False)
                    for name in ("x", "y", "accumulate")
                ),
                Output("value", TypeExpr.concrete("INT")),
            ),
        )
        for kind in ("dinkster.utilities.start_loop", "dinkster.utilities.end_loop", "relay")
    }
    graph = Graph(nodes)
    if inside_region:
        graph = Graph(
            {
                "region": RegionNode(
                    "fold",
                    graph,
                    ports={"item": TypeExpr.concrete("INT")},
                    inputs={"item": [1]},
                    element_ports=("item",),
                    outputs={
                        target: RegionOutput(Link(target, "value"), "last") for target in targets
                    },
                )
            }
        )
        targets = ["region"]
    diagnostics = validate(graph, schemas, targets)
    assert [(item.code, item.severity) for item in diagnostics] == [(expected, "error")]
    if inside_region:
        assert diagnostics[0].node_id is not None
        assert diagnostics[0].node_id.startswith("region/")


def test_nested_loop_pairing_consumes_inner_ends_before_outer_ends() -> None:
    from dinkster_graph.validate import LoopPair, validate_loops

    graph = Graph(
        {
            "outer": GraphNode("dinkster.utilities.start_loop"),
            "first": GraphNode("dinkster.utilities.start_loop", {"x": Link("outer", "value")}),
            "first_end": GraphNode("dinkster.utilities.end_loop", {"x": Link("first", "value")}),
            "second": GraphNode("dinkster.utilities.start_loop", {"x": Link("first_end", "value")}),
            "second_end": GraphNode("dinkster.utilities.end_loop", {"x": Link("second", "value")}),
            "outer_end": GraphNode(
                "dinkster.utilities.end_loop", {"x": Link("second_end", "value")}
            ),
        }
    )
    pairs, diagnostics = validate_loops(graph, ["outer_end"])
    assert diagnostics == []
    assert pairs == {
        "first": LoopPair("first_end", ()),
        "second": LoopPair("second_end", ()),
        "outer": LoopPair("outer_end", ("first", "first_end", "second", "second_end")),
    }
    rewritten = Graph(
        {
            **graph.nodes,
            "outer_end": GraphNode("dinkster.utilities.end_loop"),
            "first_end": GraphNode("dinkster.utilities.end_loop"),
            "second_end": GraphNode("dinkster.utilities.end_loop"),
            "new_start": GraphNode("dinkster.utilities.start_loop"),
            "new_end": GraphNode("dinkster.utilities.end_loop", {"x": Link("new_start", "value")}),
        }
    )
    new_pairs, diagnostics = validate_loops(rewritten, ["outer_end", "new_end"], pairs)
    assert diagnostics == []
    assert new_pairs == {"new_start": LoopPair("new_end", ())}
    _, diagnostics = validate_loops(
        Graph({**rewritten.nodes, "orphan": GraphNode("dinkster.utilities.end_loop")}),
        ["orphan"],
        pairs,
    )
    assert [diag.code for diag in diagnostics] == ["loop.unmatchedEnd"]
