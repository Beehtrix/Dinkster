"""Run-scoped control available through the hidden execution_context parameter."""

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

from dinkster_values import Value

_needed_outputs: ContextVar[frozenset[str] | None] = ContextVar("needed_outputs", default=None)


def needed_outputs() -> frozenset[str] | None:
    """Output ids needed by this invocation, or None when all outputs are needed.

    Ids are the elaborated, dotted output ids. Outside an engine invocation,
    None preserves ordinary direct-call behavior. A node may omit only ids
    outside this set; None and ABSENT retain their existing value semantics.
    """
    return _needed_outputs.get()


@contextmanager
def use_needed_outputs(outputs: tuple[str, ...] | None) -> Generator[None]:
    token = _needed_outputs.set(None if outputs is None else frozenset(outputs))
    try:
        yield
    finally:
        _needed_outputs.reset(token)


class RunExecutionContext(Protocol):
    @property
    def node_id(self) -> str: ...

    @property
    def inputs(self) -> Mapping[str, Value]: ...

    async def get_graph(self) -> Mapping[str, object]: ...

    async def await_run_value(self, node_id: str) -> Mapping[str, Value]: ...

    async def publish_run_value(self, node_id: str, value: Mapping[str, Value]) -> None: ...

    async def inhibit(self, node_ids: Sequence[str]) -> None: ...

    async def override_node(self, node_id: str, inputs: Mapping[str, object]) -> None: ...
