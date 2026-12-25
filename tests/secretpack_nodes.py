"""Test pack for remote secret delivery. Imported by the worker service
process (via a manifest entry), never by the test process's engine side."""

from __future__ import annotations

from collections.abc import Mapping

from dinkster_schema import Input, Node, NodeSchema, Output, TypeExpr
from dinkster_values import CORE_INT, CORE_STRING


class SecretLength(Node):
    """Reports only the length of its credential, never the credential."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="secretpack.length",
            body=(
                Input("key", TypeExpr.concrete(CORE_STRING), secret=True, pin=False),
                Output("length", TypeExpr.concrete(CORE_INT)),
            ),
        )

    @classmethod
    def execute(cls, **kwargs: object) -> Mapping[str, object]:
        return cls.outputs(length=len(str(kwargs["key"])))


NODES = [SecretLength]
