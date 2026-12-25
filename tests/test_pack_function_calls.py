"""A button's Call step reaches a declared pack function in the pack's own worker."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import AssetRef, AssetVault, digest_bytes
from dinkster_protocol.lookups import LOOKUP_CALLS_UNDER_WAY
from dinkster_protocol.pack_functions import (
    EXTRA_KEY_MESSAGE,
    PACK_FUNCTION_NOTES_MAX,
    PACK_FUNCTION_PATH,
    PAUSED_MESSAGE,
    TIMEOUT_MESSAGE,
    PackFunctionAnswer,
    PackFunctionRequest,
)
from dinkster_schema import NodeSchema, TypeExpr
from dinkster_schema.body import Button, Call, CallContext, pack_function
from dinkster_schema.formula import FormulaScope, FormulaValues, parse_formula
from dinkster_schema.model import Input
from dinkster_server import Principal, StaticBearerAuthenticator, create_app
from dinkster_server.auth import install_auth
from dinkster_server.call_budget import CallBudget
from dinkster_server.pack_functions import install_pack_functions
from dinkster_server.secrets import SECRETS_KEY, SecretStore
from dinkster_workers.pack_functions import run_pack_function

from dinkster.compose import PackSpec, ServingComposer
from tests.async_scenarios import run_scenario

DEV_PACK = Path(__file__).parents[1] / "packages/dinkster-nodes-dev/dinkster-pack.toml"
TRANSLATE = "dinkster_nodes_dev.buttons.translate_now"
PROBE = "dinkster_nodes_dev.buttons.call_probe"


async def _call(
    client: TestClient[Any, Any], wire: dict[str, object]
) -> tuple[int, list[Any], bytes]:
    """POST one call; the progress and final lines, and the file bytes after a file line."""
    response = await client.post(PACK_FUNCTION_PATH, json=wire)
    if response.status != 200:
        return response.status, [await response.json()], b""
    lines: list[Any] = []
    while True:
        raw = await response.content.readline()
        if not raw:
            return response.status, lines, b""
        line = json.loads(raw)
        lines.append(line)
        if "file" in line:
            return response.status, lines, await response.content.readexactly(line["file"])


def _probe(mode: str, delay: float = 0.0, *, download: bool = False) -> dict[str, object]:
    return PackFunctionRequest(
        "dev.buttons.call_probe",
        PROBE,
        (mode, delay),
        () if download else ("first", "second"),
        "probe.txt" if download else None,
    ).to_wire()


def test_a_call_runs_the_declared_function_and_answers_each_way() -> None:
    async def scenario() -> None:
        composer = ServingComposer()
        try:
            await composer.add_pack(PackSpec(DEV_PACK, trust_reserved=True))
            composition = composer.composition
            app = create_app(
                composition.make_engine,
                composition.schemas,
                packs=composition.packs,
                node_packs=composition.node_packs,
                choices=composition.choices,
                lazy_choices=composition.lazy_choices,
                schema_owners=composition.schema_owners,
                choice_owners=composition.choice_owners,
                pack_function_dispatch=composer.call_pack_function,
            )
            async with TestClient(TestServer(app)) as client:
                translate = PackFunctionRequest(
                    "dev.buttons.translate",
                    TRANSLATE,
                    ("hola, un gato en la playa", "auto", "en", 0.2),
                    ("text",),
                ).to_wire()
                status, lines, _ = await _call(client, translate)
                assert status == 200
                assert lines[-1] == {"answer": {"text": "hello, a cat on the beach"}, "notes": []}
                assert any("progress" in line for line in lines[:-1])

                translate["args"] = ["hola perro", "es", "en", 0.0]
                _, lines, _ = await _call(client, translate)
                assert lines[-1] == {
                    "answer": {"text": "hello perro"},
                    "notes": ["Kept as written: perro."],
                }

                _, lines, _ = await _call(client, _probe("answer"))
                assert lines[-1] == {"answer": {"first": "one", "second": 2}, "notes": []}
                _, lines, _ = await _call(client, _probe("partial"))
                assert lines[-1] == {
                    "answer": {"first": "only"},
                    "notes": ["The second field was left out."],
                }
                _, lines, _ = await _call(client, _probe("raise"))
                assert lines[-1] == {
                    "error": "raised",
                    "message": "No sheet named video in this file.",
                }
                _, lines, _ = await _call(client, _probe("extra"))
                assert lines[-1] == {"error": "extra-key", "message": EXTRA_KEY_MESSAGE}
                _, lines, _ = await _call(client, _probe("many_notes"))
                assert lines[-1]["answer"] == {"first": "one"}
                assert lines[-1]["notes"][-1] == "Row 19 was skipped."
                assert len(lines[-1]["notes"]) == PACK_FUNCTION_NOTES_MAX

                # A body larger than what one read hands back still arrives whole.
                long_text = "hola " * 60_000
                translate["args"] = [long_text, "es", "en", 0.0]
                status, lines, _ = await _call(client, translate)
                assert status == 200 and lines[-1]["answer"]["text"].startswith("hello hello")

                _, lines, _ = await _call(client, _probe("slow"))
                assert lines[-1] == {"error": "timeout", "message": TIMEOUT_MESSAGE}

                status, lines, data = await _call(client, _probe("file", download=True))
                assert lines[-1] == {"file": 10, "notes": []} and data == b"pack file\n"
                _, lines, _ = await _call(client, _probe("large_file", download=True))
                assert lines[-1]["error"] == "too-large"

                # A function, writes or node type the declaration does not name is refused,
                # and no module is imported for it.
                for wire in (
                    {**_probe("answer"), "writes": ["first"]},
                    {**_probe("answer"), "nodeType": "dev.buttons.translate"},
                    {**_probe("answer"), "function": "os.system"},
                    {**_probe("answer"), "nodeType": "dev.image.gradient"},
                ):
                    _, lines, _ = await _call(client, wire)
                    assert lines[-1]["error"] == "not-declared", wire
                _, lines, _ = await _call(client, {**_probe("answer"), "args": [3, 0.0]})
                assert lines[-1]["error"] == "wrong-arguments"
                _, lines, _ = await _call(
                    client, {**_probe("answer"), "args": ["answer", {"$float": 0}]}
                )
                assert lines[-1]["answer"] == {"first": "one", "second": 2}
                assert (await client.post(PACK_FUNCTION_PATH, json={"nodeType": 1})).status == 400
        finally:
            await composer.close()

    run_scenario(scenario())


def test_closing_the_request_cancels_the_call_and_the_worker_takes_the_next() -> None:
    async def scenario() -> None:
        composer = ServingComposer()
        try:
            await composer.add_pack(PackSpec(DEV_PACK, trust_reserved=True))
            composition = composer.composition
            app = create_app(
                composition.make_engine,
                composition.schemas,
                packs=composition.packs,
                node_packs=composition.node_packs,
                choices=composition.choices,
                lazy_choices=composition.lazy_choices,
                schema_owners=composition.schema_owners,
                choice_owners=composition.choice_owners,
                pack_function_dispatch=composer.call_pack_function,
            )
            async with TestClient(TestServer(app)) as client:
                response = await client.post(PACK_FUNCTION_PATH, json=_probe("answer", 1.8))
                assert "progress" in json.loads(await response.content.readline())
                response.close()
                _, lines, _ = await _call(client, _probe("answer"))
                assert lines[-1]["answer"] == {"first": "one", "second": 2}
        finally:
            await composer.close()

    run_scenario(scenario())


def test_asset_arguments_reach_the_pack_with_verified_bytes(tmp_path: Path) -> None:
    (tmp_path / "asset_calls.py").write_text(
        "from __future__ import annotations\n"
        "from dinkster_assets import ASSET_TYPE, AssetRef\n"
        "from dinkster_schema import Input, Node, NodeSchema, TypeExpr\n"
        "from dinkster_schema.body import Button, Call, CallContext, pack_function\n"
        "@pack_function\n"
        "def read_asset(context: 'CallContext', source: AssetRef) -> dict[str, object]:\n"
        "    context.note('Read the asset.')\n"
        "    return {'text': source.name + ':' + source.read_bytes().decode()}\n"
        "class ReadAsset(Node):\n"
        "    @classmethod\n"
        "    def define_schema(cls):\n"
        "        return NodeSchema('assetcalls.read', body=(\n"
        "            Input('source', TypeExpr.concrete(ASSET_TYPE)),\n"
        "            Input('text', TypeExpr.concrete('STRING'), default=''),\n"
        "            Button('read', 'Read', (Call(read_asset, ('source',), ('text',)),)),))\n"
        "    @classmethod\n"
        "    def execute(cls, **kwargs):\n"
        "        return cls.outputs()\n"
        "NODES = (ReadAsset,)\n",
        encoding="ascii",
    )
    manifest = tmp_path / "dinkster-pack.toml"
    manifest.write_text(
        '[pack]\nname="assetcalls"\nnamespaces=["assetcalls"]\n'
        '[pack.entry]\nnodes="asset_calls:NODES"\n',
        encoding="ascii",
    )
    content = b"asset contents"
    vault = AssetVault(tmp_path / "vault")
    digest = digest_bytes(content)
    with vault.writer(digest) as writer:
        writer.write(content)
        writer.commit()
    source = AssetRef(digest, "report.txt", len(content), "text/plain")

    async def scenario() -> None:
        composer = ServingComposer()
        try:
            await composer.add_pack(
                PackSpec(
                    manifest,
                    env={"PYTHONPATH": str(tmp_path), "DINKSTER_ASSET_VAULT": str(vault.root)},
                )
            )
            composition = composer.composition
            app = create_app(
                composition.make_engine,
                composition.schemas,
                packs=composition.packs,
                node_packs=composition.node_packs,
                schema_owners=composition.schema_owners,
                pack_function_dispatch=composer.call_pack_function,
            )
            async with TestClient(TestServer(app)) as client:
                request = PackFunctionRequest(
                    "assetcalls.read", "asset_calls.read_asset", (source.to_wire(),), ("text",)
                ).to_wire()
                status, lines, _ = await _call(client, request)
                assert status == 200
                assert lines[-1] == {
                    "answer": {"text": "report.txt:asset contents"},
                    "notes": ["Read the asset."],
                }
                for invalid in (
                    str(tmp_path / "report.txt"),
                    {"path": str(tmp_path / "report.txt")},
                    {**source.to_wire(), "digest": "not-a-digest"},
                    {"verification": "unverified", "binding": "ungranted", "size": 14},
                ):
                    _, lines, _ = await _call(client, {**request, "args": [invalid]})
                    assert lines[-1]["error"] == "wrong-arguments", invalid
        finally:
            await composer.close()

    run_scenario(scenario())


def test_the_route_refuses_agents_and_over_budget_presses() -> None:
    calls: list[PackFunctionRequest] = []
    gate = asyncio.Event()

    async def dispatch(request: PackFunctionRequest, on_progress: Any) -> PackFunctionAnswer:
        calls.append(request)
        await gate.wait()
        return PackFunctionAnswer({"first": "one"}, None)

    async def scenario() -> None:
        app = web.Application()
        budget = CallBudget()
        install_pack_functions(app, dispatch, budget)
        auth = StaticBearerAuthenticator(
            {
                "person": Principal("person", grants={"local": frozenset({"jobs:submit"})}),
                "agent": Principal(
                    "agent", grants={"local": frozenset({"jobs:submit"})}, kind="agent"
                ),
                "reader": Principal("reader", grants={"local": frozenset({"jobs:read"})}),
            }
        )
        install_auth(app, auth)
        async with TestClient(TestServer(app)) as client:
            wire = _probe("answer")
            reader = await client.post(
                PACK_FUNCTION_PATH, json=wire, headers={"Authorization": "Bearer reader"}
            )
            assert reader.status == 403
            agent = await client.post(
                PACK_FUNCTION_PATH, json=wire, headers={"Authorization": "Bearer agent"}
            )
            assert agent.status == 403 and (await agent.json())["error"] == "person-required"
            client.session.headers["Authorization"] = "Bearer person"
            held = [budget.admit("person") for _ in range(LOOKUP_CALLS_UNDER_WAY - 1)]
            running = asyncio.ensure_future(client.post(PACK_FUNCTION_PATH, json=wire))
            while not calls:
                await asyncio.sleep(0.01)
            paused = await client.post(PACK_FUNCTION_PATH, json=wire)
            assert paused.status == 429
            assert await paused.json() == {"error": "paused", "message": PAUSED_MESSAGE}
            gate.set()
            response = await running
            assert json.loads(await response.content.readline()) == {
                "answer": {"first": "one"},
                "notes": [],
            }
            assert len(calls) == 1
            for end in held:
                end()
            assert budget.admit("bob") and budget.admit("person")

    run_scenario(scenario())


saw_cancel: list[bool] = []


@pack_function(time_limit=5.0)
def waits_for_cancel(context: CallContext, seconds: float) -> dict[str, object]:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if context.cancelled:
            saw_cancel.append(True)
            return {"note": "late"}
        time.sleep(0.01)
    saw_cancel.append(False)
    return {"note": "done"}


def test_a_cancelled_call_tells_the_function_and_sends_no_answer() -> None:
    schema = NodeSchema(
        "test.cancel",
        body=(
            Input("seconds", TypeExpr.concrete("FLOAT"), default=2.0),
            Input("note", TypeExpr.concrete("STRING"), default=""),
            Button("go", "Go", (Call(waits_for_cancel, args=("seconds",), writes=("note",)),)),
        ),
    )
    request = PackFunctionRequest("test.cancel", f"{__name__}.waits_for_cancel", (2.0,), ("note",))
    sent: list[dict[str, object]] = []

    async def send(header: dict[str, object], blobs: Any) -> None:
        sent.append(header)

    async def scenario() -> None:
        cancelled = threading.Event()
        task = asyncio.ensure_future(
            run_pack_function(
                {"requestId": "r", "call": request.to_wire()},
                {"test.cancel": schema},
                send,
                cancelled,
                asset=lambda value: value,
            )
        )
        await asyncio.sleep(0.2)
        cancelled.set()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        started = time.monotonic()
        while not saw_cancel and time.monotonic() - started < 1.5:
            await asyncio.sleep(0.01)
        assert saw_cancel == [True]
        assert [header for header in sent if header["type"] == "packFunctionResult"] == []

    run_scenario(scenario())


def test_numbers_keep_whole_and_decimal_apart_on_the_wire() -> None:
    import pytest
    from dinkster_protocol.pack_functions import value_from_wire, value_to_wire

    # Every whole decimal is wrapped, so the editor never reads it as a whole number.
    assert value_to_wire(2.0) == {"$float": 2}
    assert value_to_wire(1e20) == {"$float": 1e20}
    assert json.dumps(value_to_wire(-0.0)) == '{"$float": -0.0}'
    assert value_to_wire(2**60) == {"$int": str(2**60)}
    assert value_from_wire({"$float": 1e20}) == 1e20
    assert value_from_wire({"$int": "-12"}) == -12
    for bad in ({"$int": "\u0661\u0662"}, {"$float": 10**400}, {"$float": True}):
        with pytest.raises(ValueError):
            value_from_wire(bad)


def test_call_arguments_and_answers_keep_formula_integers_above_the_decimal_digit_cap() -> None:
    from decimal import Decimal

    import pytest
    from dinkster_protocol.pack_functions import PackFunctionRefused, check_answer

    expression = "2 ** 4000 * 2 ** 4000 * 2 ** 4000 * 2 ** 3000"
    digits = parse_formula(f"str({expression})", FormulaScope()).evaluate(FormulaValues())
    assert isinstance(digits, str) and len(digits) == 4516

    async def scenario() -> None:
        seen: list[object] = []

        async def dispatch(request: PackFunctionRequest, on_progress: Any) -> PackFunctionAnswer:
            seen.append(request.args[0])
            return PackFunctionAnswer(check_answer({"count": request.args[0]}, ("count",)), None)

        app = web.Application()
        install_pack_functions(app, dispatch, CallBudget())
        install_auth(app)
        async with TestClient(TestServer(app)) as client:
            for sign in (1, -1):
                text = digits if sign == 1 else "-" + digits
                wire = {
                    "nodeType": "test.integer",
                    "function": "test.echo",
                    "writes": ["count"],
                    "args": [{"$int": text}],
                }
                status, lines, _ = await _call(client, wire)
                assert status == 200
                assert seen[-1] == sign * (1 << 15000)
                assert lines == [{"answer": {"count": {"$int": text}}, "notes": []}]

            for sign in (1, -1):
                largest = sign * ((1 << 16384) - 1)
                text = format(Decimal(largest), "f")
                wire["args"] = [{"$int": text}]
                status, lines, _ = await _call(client, wire)
                assert status == 200
                assert seen[-1] == largest
                assert lines == [{"answer": {"count": {"$int": text}}, "notes": []}]

                too_large = sign * (1 << 16384)
                for invalid in (format(Decimal(too_large), "f"), "9" * 1_000_000):
                    accepted = len(seen)
                    wire["args"] = [{"$int": invalid}]
                    status, _, _ = await _call(client, wire)
                    assert status == 400
                    assert len(seen) == accepted
                with pytest.raises(PackFunctionRefused) as refused:
                    check_answer({"count": too_large}, ("count",))
                assert refused.value.code == "wrong-shape"

    run_scenario(scenario())


@pack_function
async def uses_secret(ctx: CallContext, first: str, second: str, mode: str) -> dict[str, str]:
    from dinkster_schema.log import pack_logger

    print(first)
    pack_logger("test").warning(second)
    ctx.note(first)
    ctx.progress(1.0, second)
    await asyncio.sleep(0)
    if mode == "raise":
        raise RuntimeError(first)
    if mode == "return":
        return {"result": first}
    if first != second:
        raise ValueError("Secret snapshot changed")
    if first == "synthetic-call-alice-key":
        return {"result": "alice"}
    if first == "synthetic-call-bob-key":
        return {"result": "bob"}
    raise ValueError("Unresolved name")


@pytest.mark.parametrize("execution_available", [False, True])
def test_secret_calls_use_the_pressers_account_without_reporting_or_returning_keys(
    capsys: Any,
    execution_available: bool,
) -> None:
    schema = NodeSchema(
        "test.secret_call",
        body=(
            Input("key", TypeExpr.concrete("STRING"), secret=True, pin=False),
            Input("mode", TypeExpr.concrete("STRING")),
            Input("result", TypeExpr.concrete("STRING")),
            Button(
                "go", "Go", (Call(uses_secret, args=("key", "key", "mode"), writes=("result",)),)
            ),
        ),
    )
    credentials = {"alice": "synthetic-call-alice-key", "bob": "synthetic-call-bob-key"}
    seen: list[str] = []

    async def scenario() -> None:
        app = web.Application()
        store = SecretStore(execution_available=execution_available)
        app[SECRETS_KEY] = store
        people = {
            name: Principal(name, grants={"local": frozenset({"jobs:submit"})})
            for name in (*credentials, "outsider")
        }
        for name, value in credentials.items():
            store.write(people[name], "caption", value)

        async def dispatch(request: PackFunctionRequest, on_progress: Any) -> PackFunctionAnswer:
            sent: list[tuple[dict[str, object], Any]] = []

            async def send(header: dict[str, object], blobs: Any) -> None:
                if header["type"] == "packFunctionProgress":
                    on_progress(header["fraction"], header["text"])
                else:
                    sent.append((header, blobs))

            async def get_credential(request_id: str, input_id: str) -> str | None:
                assert request_id == "test-call"
                assert request.resolve_secret is not None
                name = str(request.args[int(input_id)])
                seen.append(name)
                return request.resolve_secret(name)

            assert all(
                value not in repr(request) + json.dumps(request.to_wire())
                for value in credentials.values()
            )
            await run_pack_function(
                {"requestId": "test-call", "call": request.to_wire()},
                {schema.node_type: schema},
                send,
                threading.Event(),
                asset=lambda value: value,
                resolve_secret=get_credential,
            )
            header, blobs = sent[-1]
            return PackFunctionAnswer.from_reply(header, blobs, request)

        install_pack_functions(
            app, dispatch, CallBudget(), schemas=lambda: {schema.node_type: schema}
        )
        install_auth(app, StaticBearerAuthenticator(people))
        async with TestClient(TestServer(app)) as client:
            for account in people:
                client.session.headers["Authorization"] = "Bearer " + account
                for mode in ("safe", "return", "raise"):
                    before = len(seen)
                    request = PackFunctionRequest(
                        schema.node_type,
                        f"{__name__}.uses_secret",
                        ("caption", "caption", mode),
                        ("result",),
                    )
                    status, lines, _ = await _call(client, request.to_wire())
                    if not execution_available:
                        assert status == 409
                        assert lines == [
                            {
                                "error": "secret-channel-unavailable",
                                "message": "This dependency base does not support secret execution",
                            }
                        ]
                        assert len(seen) == before
                        assert store.status(people[account], "caption")["set"] == (
                            account != "outsider"
                        )
                        continue
                    assert status == 200
                    assert len(seen) == before + 1
                    if account != "outsider" and mode == "safe":
                        assert lines[-1] == {"answer": {"result": account}, "notes": []}
                    else:
                        assert lines[-1] == {
                            "error": "failed",
                            "message": "The pack could not do this.",
                        }
                    assert all(value not in json.dumps(lines) for value in credentials.values())
                    assert all(line.get("text", "") == "" for line in lines)

    run_scenario(scenario())
    captured = capsys.readouterr()
    assert all(value not in captured.out + captured.err for value in credentials.values())


secret_call_started = threading.Event()
secret_call_release = threading.Event()
secret_call_finished = threading.Event()


@pack_function
def late_secret_call(key: str) -> dict[str, str]:
    secret_call_started.set()
    try:
        assert secret_call_release.wait(10)
        print(key)
        return {"result": key}
    finally:
        secret_call_finished.set()


def test_cancelled_secret_calls_keep_the_running_thread_private(capsys: Any) -> None:
    started, release, finished = secret_call_started, secret_call_release, secret_call_finished
    for event in (started, release, finished):
        event.clear()
    credential = "synthetic-cancelled-call-key"
    call = Call(late_secret_call, args=("key",), writes=("result",))
    schema = NodeSchema(
        "test.late_secret_call",
        body=(
            Input("key", TypeExpr.concrete("STRING"), secret=True, pin=False),
            Input("result", TypeExpr.concrete("STRING")),
            Button("go", "Go", (call,)),
        ),
    )
    sent: list[dict[str, object]] = []

    async def scenario() -> None:
        async def send(header: dict[str, object], blobs: Any) -> None:
            sent.append(header)

        async def get_credential(request_id: str, input_id: str) -> str:
            return credential

        request = PackFunctionRequest(schema.node_type, call.name, ("caption",), ("result",))
        task = asyncio.create_task(
            run_pack_function(
                {"requestId": "cancelled-call", "call": request.to_wire()},
                {schema.node_type: schema},
                send,
                threading.Event(),
                asset=lambda value: value,
                resolve_secret=get_credential,
            )
        )
        try:
            assert await asyncio.to_thread(started.wait, 10)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 10)
        assert sent == []

    run_scenario(scenario())
    print("public-after-cancelled-call")
    captured = capsys.readouterr()
    assert credential not in captured.out + captured.err
    assert "public-after-cancelled-call" in captured.out
