"""Training inspection preserves scope privacy and replay cursors over HTTP."""

from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from dinkster_server import Principal, StaticBearerAuthenticator, create_app
from dinkster_server.journal import JournalStore
from dinkster_server.training_sessions import TrainingSessionStore
from test_server import SCHEMAS, make_engine

from tests.async_scenarios import run_scenario


def test_training_inspection_is_scoped_and_replay_is_bounded(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = TrainingSessionStore(JournalStore(tmp_path / "training.sqlite"))
        session_id = "a" * 32
        record = store.create_session(
            session_id,
            scope="project:alpha",
            config_digest="blake3:" + "b" * 64,
            extension_snapshot_digest="blake3:" + "c" * 64,
            initial_manifest_digest="blake3:" + "d" * 64,
        )
        store.acquire_fence(session_id)
        app = create_app(
            make_engine,
            SCHEMAS,
            training_sessions=store,
            authenticator=StaticBearerAuthenticator(
                {
                    "alpha": Principal("reader", {"project:alpha": frozenset({"training:read"})}),
                    "beta": Principal("other", {"project:beta": frozenset({"training:read"})}),
                }
            ),
        )
        async with TestClient(TestServer(app)) as client:
            root = f"/api/training/sessions/{session_id}"
            alpha = {"Authorization": "Bearer alpha"}
            for suffix in ("", "/events", "/checkpoints"):
                response = await client.get(root + suffix, headers=alpha)
                assert response.status == 200
                body = await response.json()
                if suffix == "":
                    assert body["handle"]["sessionId"] == session_id
                    assert body["scope"] == "project:alpha"
                elif suffix == "/events":
                    assert len(body["records"]) == 2
                else:
                    assert body["checkpoints"][0]["manifestDigest"] == "blake3:" + "d" * 64
                head = await client.head(root + suffix, headers=alpha)
                assert head.status == 200
                assert await head.read() == b""
                for headers, query in (
                    ({"Authorization": "Bearer beta"}, ""),
                    (alpha, "?scope=project:beta"),
                ):
                    refused = await client.get(root + suffix + query, headers=headers)
                    assert refused.status == 404
                    assert await refused.json() == {
                        "error": "unknown-training-session",
                        "message": "no such training session",
                    }
                    assert refused.headers["Cache-Control"] == "no-store"
            response = await client.get(
                root + f"/events?after={record.committed_journal_seq}&limit=0", headers=alpha
            )
            page = await response.json()
            assert response.status == 200
            assert len(page["records"]) == 1
            assert page["records"][0]["seq"] > record.committed_journal_seq
            for query in ("after=-1", "after=no", "limit=no", "scope=%20"):
                response = await client.get(root + "/events?" + query, headers=alpha)
                assert response.status == 400
                refusal = await response.json()
                assert refusal["error"] == "invalid-request"
                assert refusal["message"]

    run_scenario(scenario())
