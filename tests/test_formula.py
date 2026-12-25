"""The engine evaluator gives every answer in the formula vector file.

The editor loads the same file (Dinkster-Frontend
``packages/core/test/fixtures/formula_v1.json``), so a formula a pack declares
gives the same answer in the browser and when a run is submitted.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import pytest
from dinkster_schema.formula import (
    UNKNOWN,
    Failed,
    FormulaRefused,
    FormulaScope,
    FormulaValues,
    parse_formula,
)

VECTORS = Path(__file__).parent / "fixtures" / "formula_v1.json"
VECTORS_SHA256 = "daa41745f0880c7f57ff5709a3b7495376dac579b3e04c118c260ed1307b68a2"


def _decode(data: object) -> object:
    ((tag, body),) = cast(Mapping[str, object], data).items()
    if tag == "none":
        return None
    if tag == "bool":
        return body
    if tag == "int":
        text = cast(str, body)
        return -int(text[1:], 16) if text.startswith("-") else int(text, 16)
    if tag == "float":
        return struct.unpack(">d", bytes.fromhex(cast(str, body)))[0]
    if tag == "text":
        return body
    if tag == "list":
        return [_decode(item) for item in cast(list[object], body)]
    if tag == "table":
        return {_decode(key): _decode(value) for key, value in cast(list[list[object]], body)}
    raise AssertionError(f"bad encoding {data!r}")


def _same(actual: object, expected: object) -> bool:
    """Equal in value and in type, with floats compared bit for bit."""
    if isinstance(expected, list):
        items = cast(list[object], expected)
        return (
            isinstance(actual, tuple)
            and len(actual) == len(items)
            and all(
                _same(a, e) for a, e in zip(cast(tuple[object, ...], actual), items, strict=True)
            )
        )
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, float):
        return struct.pack(">d", cast(float, actual)) == struct.pack(">d", expected)
    return actual == expected


def file_counts(rows: list[list[object]]) -> Callable[[str, bool, int], int | None] | None:
    """A host's place counts, from rows of input name, subfolders and count."""
    if not rows:
        return None
    counts = {
        (cast(str, name), cast(bool, recursive)): cast(int, count)
        for name, recursive, count in rows
    }
    return lambda name, recursive, _at_most: counts.get((name, recursive))


def _values(values_data: Mapping[str, object]) -> FormulaValues:
    previous = values_data.get("previous")
    return FormulaValues(
        values={
            name: UNKNOWN if value == "unknown" else _decode(value)
            for name, value in cast(Mapping[str, object], values_data.get("values", {})).items()
        },
        linked=cast(dict[str, bool], values_data.get("linked", {})),
        linked_types=cast(dict[str, str | None], values_data.get("linked_types", {})),
        group_sizes=cast(dict[str, int], values_data.get("group_sizes", {})),
        member_index=cast(int | None, values_data.get("member_index")),
        member_key=cast(str | None, values_data.get("member_key")),
        facts={
            (cast(str, fact), cast(str, name)): _decode(value)
            for fact, name, value in cast(list[list[object]], values_data.get("facts", []))
        },
        previous=None if previous is None else _values(cast(Mapping[str, object], previous)),
        file_count=file_counts(cast(list[list[object]], values_data.get("file_counts", []))),
    )


def _run(case: Mapping[str, object]) -> str | None:
    scope_data = cast(Mapping[str, object], case.get("scope", {}))
    scope = FormulaScope(
        names=cast(dict[str, str], scope_data.get("names", {})),
        inputs=frozenset(cast(list[str], scope_data.get("inputs", []))),
        assets=frozenset(cast(list[str], scope_data.get("assets", []))),
        tables={
            name: _decode(table)
            for name, table in cast(Mapping[str, object], scope_data.get("tables", {})).items()
        },
        derived=cast(dict[str, str], scope_data.get("derived", {})),
        in_member=bool(scope_data.get("in_member", False)),
        in_on_edit=bool(scope_data.get("in_on_edit", False)),
    )
    values = _values(cast(Mapping[str, object], case.get("values", {})))
    expected = case["outcome"]
    try:
        formula = parse_formula(cast(str, case["formula"]), scope)
    except FormulaRefused as exc:
        return None if expected == "refused" else f"refused ({exc}), expected {expected}"
    if expected == "refused":
        return "accepted, expected refused"
    result = formula.evaluate(values)
    if result is UNKNOWN:
        return None if expected == "unknown" else f"unknown, expected {expected}"
    if isinstance(result, Failed):
        return None if expected == "failed" else f"failed ({result.reason}), expected {expected}"
    if expected != "value":
        return f"value {result!r}, expected {expected}"
    wanted = _decode(case["value"])
    return None if _same(result, wanted) else f"value {result!r}, expected {wanted!r}"


def test_vector_file_is_the_one_both_sides_check() -> None:
    assert hashlib.sha256(VECTORS.read_bytes()).hexdigest() == VECTORS_SHA256


def test_engine_gives_every_vector_answer() -> None:
    cases = cast(list[Mapping[str, object]], json.loads(VECTORS.read_text("ascii"))["cases"])
    assert len(cases) > 5000
    mismatches = [
        f"{case['id']} {case['formula']!r}: {problem}"
        for case in cases
        if (problem := _run(case)) is not None
    ]
    assert not mismatches, "\n".join(mismatches[:50])


def test_sizes_rejects_malformed_host_facts_without_claiming_known_sizes() -> None:
    scope = FormulaScope(names={"items": "group"})
    sizes = parse_formula("sizes(items)", scope)
    known = parse_formula("known(sizes(items))", scope)
    second = parse_formula("sizes(items)[1]", scope)
    for fact in ("512 x 512", 512, None, True, {}, [512, 512], [None], [["512 x 512"]], [UNKNOWN]):
        values = FormulaValues(facts={("sizes", "items"): fact})
        assert sizes.evaluate(values) is UNKNOWN
        assert known.evaluate(values) is False
        assert second.evaluate(values) is UNKNOWN
    for fact in (["512 x 512", "768 x 512"], ("512 x 512", "768 x 512")):
        values = FormulaValues(facts={("sizes", "items"): fact})
        assert sizes.evaluate(values) == ("512 x 512", "768 x 512")
        assert known.evaluate(values) is True
        assert second.evaluate(values) == "768 x 512"


def test_clip_counts_distinguish_empty_outputs_without_accepting_invalid_counts() -> None:
    scope = FormulaScope(names={"latent": "opaque"}, inputs=frozenset({"latent"}))
    second = parse_formula("max(0, clip_count(latent) - 2)", scope)
    known = parse_formula("known(clip_count(latent))", scope)
    for count, remaining in ((0, 0), (1, 0), (5, 3)):
        values = FormulaValues(facts={("clip_count", "latent"): count})
        assert second.evaluate(values) == remaining
        assert known.evaluate(values) is True
    for count in (UNKNOWN, None, True, -1, 2.5, "5", [5]):
        values = FormulaValues(facts={("clip_count", "latent"): count})
        assert second.evaluate(values) is UNKNOWN
        assert known.evaluate(values) is False


def test_frame_sizes_keep_guide_cells_out_of_frame_ranges() -> None:
    scope = FormulaScope(names={"latent": "opaque"}, inputs=frozenset({"latent"}))
    count = parse_formula("sum(frame_sizes(latent))", scope)
    cut = parse_formula("sum([frame_sizes(latent)[i] for i in range(2)])", scope)
    known = parse_formula("known(frame_sizes(latent))", scope)
    for sizes in ([1, 4, 0, 3, 0], (1, 4, 0, 3, 0)):
        values = FormulaValues(facts={("frame_sizes", "latent"): sizes})
        assert count.evaluate(values) == 8
        assert cut.evaluate(values) == 5
        assert known.evaluate(values) is True
    assert count.evaluate(FormulaValues(facts={("frame_sizes", "latent"): []})) == 0
    for sizes in (None, "1,4", [True], [1.5], [-1], [[1]], ["4"]):
        values = FormulaValues(facts={("frame_sizes", "latent"): sizes})
        assert count.evaluate(values) is UNKNOWN
        assert known.evaluate(values) is False
    assert count.evaluate(FormulaValues()) is UNKNOWN


def test_group_keys_preserve_member_identity_order_and_unknown_state() -> None:
    scope = FormulaScope(names={"layers": "group", "mode.layers": "group", "count": "int"})
    formula = parse_formula('join(",", keys(layers))', scope)
    assert (
        formula.evaluate(FormulaValues(group_keys={"layers": ("layer9", "layer2")}))
        == "layer9,layer2"
    )
    assert formula.evaluate(FormulaValues(group_keys={"layers": ()})) == ""
    assert formula.evaluate(FormulaValues()) is UNKNOWN
    assert parse_formula("keys(mode.layers)", scope).evaluate(
        FormulaValues(group_keys={"mode.layers": ("blue", "red")})
    ) == ("blue", "red")
    for text in ("keys(count)", "keys(missing)", 'keys("layers")', "keys([])"):
        with pytest.raises(FormulaRefused, match="keys\\(\\) takes the name of a group"):
            parse_formula(text, scope)


def test_a_refused_character_is_named_by_code_point_and_position() -> None:
    # A no-break space looks like a space to the author.
    with pytest.raises(FormulaRefused, match=r"U\+00A0 at position 4"):
        parse_formula("1 +\u00a02", FormulaScope())
    # Positions count characters, so a character outside the Basic Multilingual Plane is one.
    with pytest.raises(FormulaRefused, match=r"U\+000D at position 6"):
        parse_formula("'\U0001f600' +\r1", FormulaScope())
    with pytest.raises(FormulaRefused, match=r"U\+00E9 at position 6"):
        parse_formula("'\U0001f600' +\u00e91", FormulaScope())


def test_mirror_aliases_preserve_primitive_kinds_and_lazy_unknowns() -> None:
    scope = FormulaScope(mirror_names={"value": "scalar", "items": "list"})
    scalar = parse_formula("value", scope)
    for value in (2**80 + 1, 2.0, True, "text", None):
        result = scalar.evaluate(FormulaValues(values={"value": value}))
        assert type(result) is type(value) and result == value
    mixed = [2**80 + 1, 2.0, True, "text", None]
    result = parse_formula("items", scope).evaluate(FormulaValues(values={"items": mixed}))
    assert isinstance(result, tuple)
    assert [(type(item), item) for item in result] == [(type(item), item) for item in mixed]
    for unsupported in (UNKNOWN, object(), {}, [], [1], (1,)):
        assert scalar.evaluate(FormulaValues(values={"value": unsupported})) is UNKNOWN
    for unsupported in ([1, [2]], [1, UNKNOWN], [object()], None):
        assert (
            parse_formula("items", scope).evaluate(FormulaValues(values={"items": unsupported}))
            is UNKNOWN
        )
    assert parse_formula("42 if True else value", scope).evaluate(FormulaValues()) == 42
    assert parse_formula("value", scope).evaluate(FormulaValues()) is UNKNOWN
    with pytest.raises(FormulaRefused, match="unknown name 'value'"):
        parse_formula("value", FormulaScope())


def test_list_count_rules_read_facts_without_reading_opaque_list_values() -> None:
    scope = FormulaScope(
        names={"left": "opaque", "right": "opaque", "index": "int"},
        inputs=frozenset({"left", "right", "index"}),
        derived={
            "first_index": "index[0]",
            "effective_index": "first_index if known(first_index) else index",
        },
    )
    bounds = parse_formula("-list_count(left) <= effective_index < list_count(left)", scope)
    paired = parse_formula("list_count(left) == list_count(right)", scope)
    available = parse_formula("known(list_count(left))", scope)
    for index, expected in ((-5, False), (-4, True), (3, True), (4, False)):
        for stored in (index, [index, 99], (index, 99)):
            values = FormulaValues(
                values={"index": stored},
                facts={("list_count", "left"): 4, ("list_count", "right"): 3},
            )
            assert bounds.evaluate(values) is expected
            assert paired.evaluate(values) is False
            assert available.evaluate(values) is True
    empty = FormulaValues(values={"index": 0}, facts={("list_count", "left"): 0})
    assert bounds.evaluate(empty) is False
    assert available.evaluate(empty) is True
    assert paired.evaluate(empty) is UNKNOWN
    assert bounds.evaluate(FormulaValues(values={"index": 0})) is UNKNOWN
    assert available.evaluate(FormulaValues()) is False
    assert (
        paired.evaluate(
            FormulaValues(facts={("list_count", "left"): 4, ("list_count", "right"): 4})
        )
        is True
    )
    for text in ("list_count(missing)", 'list_count("left")', "len(left)"):
        with pytest.raises(FormulaRefused):
            parse_formula(text, scope)
