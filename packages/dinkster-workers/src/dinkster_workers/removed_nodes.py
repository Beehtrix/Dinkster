"""``[[pack.removed]]``: node types a pack no longer serves, each with a note.

A pack that drops a node type, or does not port a ComfyUI node, declares one
entry per name, so a ComfyUI name and a removed id are two entries::

    [[pack.removed]]
    from = "PerpNeg"
    note = "Perp-Neg was removed. Use the CFG guider with a negative prompt."

Each entry becomes a ``ReplacementRule`` without cases: it migrates nothing,
and clients show its note where a saved node of that type cannot load. A rule
that rewrites the node into a successor is declared on the successor node.

The loader warns and drops a malformed entry, keeping the pack; doctor
reports the same problems as errors. Both read ``parse_removed_nodes``.
"""

from __future__ import annotations

from typing import cast

from dinkster_schema import ReplacementRule

_FIELDS = frozenset({"from", "note"})


def parse_removed_nodes(raw: object) -> tuple[tuple[ReplacementRule, ...], tuple[str, ...]]:
    """The valid ``[[pack.removed]]`` rules, and one problem per dropped entry.

    A repeated ``from`` keeps the first entry."""
    if raw is None:
        return (), ()
    if not isinstance(raw, list):
        return (), ("[[pack.removed]] must be an array of tables",)
    rules: list[ReplacementRule] = []
    problems: list[str] = []
    seen: set[str] = set()
    for index, entry in enumerate(cast("list[object]", raw)):
        where = f"[[pack.removed]] entry {index}"
        if not isinstance(entry, dict):
            problems.append(f"{where} must be a table")
            continue
        table = cast("dict[str, object]", entry)
        if extra := sorted(set(table) - _FIELDS):
            problems.append(
                f"{where} declares {', '.join(extra)}; an entry has only from and note, "
                "and a rule with cases is declared on its successor node"
            )
            continue
        source, note = table.get("from"), table.get("note")
        if not isinstance(source, str) or not source.strip():
            problems.append(f"{where} needs from, the removed node type")
            continue
        if not isinstance(note, str) or not note.strip():
            problems.append(f"{where} ({source!r}) needs a note saying what to use instead")
            continue
        if source in seen:
            problems.append(f"{where} repeats {source!r}; the first entry wins")
            continue
        seen.add(source)
        rules.append(ReplacementRule(from_type=source, note=note))
    return tuple(rules), tuple(problems)
