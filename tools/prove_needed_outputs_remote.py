"""Exercise a remote demand test pack with the committed test-only credential.

Serve tests.test_needed_outputs:NODES on a second machine over a private
tunnel, then run this module through scripts/develop.py run. No model or GPU
is needed. The service must be fresh because its counting fixture retains
state between clients.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket

from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EngineEvent
from dinkster_graph import Graph, GraphNode, Link
from dinkster_schema import build_schemas
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import RemoteWorker

from tests.test_needed_outputs import NODES
from tests.test_remote import TOKEN


async def prove(host: str, port: int) -> None:
    registry = TypeRegistry()
    register_core_types(registry)
    worker = RemoteWorker(host, port, TOKEN, registry, name="demand")
    await worker.start()
    events: list[EngineEvent] = []
    engine = Engine(
        schemas=build_schemas(NODES),
        worker=worker,
        registry=registry,
        cache=MemoryLRUCache(),
        on_event=events.append,
    )
    graph = Graph(
        {
            "source": GraphNode("demand.components"),
            "cheap": GraphNode("demand.consume", {"value": Link("source", "cheap")}),
            "expensive": GraphNode("demand.consume", {"value": Link("source", "expensive")}),
        }
    )
    try:
        first = await engine.run(graph, ["cheap"])
        assert first.outputs["cheap"]["result"].resolve() == 51
        source = next(
            event for event in events if event.node_id == "source" and event.kind == "node_finished"
        )
        assert source.detail["unmadeOutputs"] == ["expensive"]
        replay = await engine.run(graph, ["cheap"])
        assert set(replay.cached) == {"source", "cheap"}
        later = await engine.run(graph, ["expensive"])
        assert later.outputs["expensive"]["result"].resolve() == 249
        assert "source" in later.executed
        recovered = await engine.run(graph, ["cheap", "expensive"])
        assert "source" in recovered.cached
        assert {
            name: outputs["result"].resolve() for name, outputs in recovered.outputs.items()
        } == {"cheap": 51, "expensive": 249}
        for node_type, expected, calls in (
            ("demand.components", 100, 2),
            ("demand.counting", 84, 1),
        ):
            dynamic = await engine.run(
                Graph(
                    {
                        "source": GraphNode(node_type),
                        "sink": GraphNode(
                            "demand.lazy",
                            {
                                "first": Link("source", "cheap"),
                                "second": Link("source", "expensive"),
                            },
                        ),
                    }
                ),
                ["sink"],
                cache_enabled=False,
            )
            assert dynamic.outputs["sink"]["result"].resolve() == expected
            assert dynamic.executed.count("source") == calls
        for same_producer in (False, True):
            events.clear()
            ignored = await engine.run(
                Graph(
                    {
                        "source": GraphNode("demand.components"),
                        "other": GraphNode("demand.components"),
                        "sink": GraphNode(
                            "demand.ignore_lazy",
                            {
                                "first": Link("source", "cheap"),
                                "second": Link("source" if same_producer else "other", "expensive"),
                            },
                        ),
                    }
                ),
                ["sink"],
                cache_enabled=False,
            )
            assert ignored.outputs["sink"]["result"].resolve() == 51
            assert "other" not in ignored.executed
            source = next(
                event
                for event in events
                if event.node_id == "source" and event.kind == "node_finished"
            )
            assert source.detail["unmadeOutputs"] == ["expensive"]
        print(
            json.dumps(
                {
                    "engineHost": socket.gethostname(),
                    "remoteHost": host,
                    "remotePort": port,
                    "first": 51,
                    "later": 249,
                    "fullerCacheReplay": True,
                    "dynamicIdempotent": 100,
                    "dynamicNonIdempotentOnce": 84,
                    "ignoredLazySameAndSeparateProducer": 51,
                }
            )
        )
    finally:
        await worker.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    asyncio.run(asyncio.wait_for(prove(args.host, args.port), timeout=60))


if __name__ == "__main__":
    main()
