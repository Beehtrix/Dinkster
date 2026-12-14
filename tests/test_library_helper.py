"""Public pipe contracts for shared project records and helper lifetime."""

from __future__ import annotations

import base64
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
import tomllib
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from typing import cast

import pytest
from dinkster_library import LibraryClient, LibraryError


def _stopped_cutover(root: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", "dinkster_library", "--library", str(root), "--stopped-cutover"],
        check=True,
    )


@pytest.mark.parametrize("exit_kind", ("graceful", "killed"))
def test_engine_lifetime_outlives_helper_and_blocks_premature_reattachment(
    tmp_path: Path, exit_kind: str
) -> None:
    from dinkster_library import EngineLifetime

    engine = "12" * 16
    digest = "blake3:" + "34" * 32
    with LibraryClient(tmp_path) as helper, LibraryClient(tmp_path) as peer:
        parent = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f"""
import sys
from pathlib import Path
from dinkster_library import EngineLifetime
with EngineLifetime(Path({str(tmp_path)!r}), {engine!r}) as lifetime:
    print(lifetime.token, flush=True)
    sys.stdin.read()
""",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert parent.stdout is not None
            token = parent.stdout.readline().strip()
            assert len(token) == 32
            assert "references.engine.lifetime" in cast(list[str], helper.hello["capabilities"])
            manifest = cast(
                dict[str, object],
                helper.call("references.engine.attach", engine=engine, lifetime=token)["manifest"],
            )
            assert manifest["lifetime"] == token
            helper.call("references.engine.patch", revision=1, patch={"digests": [digest]})
            os.kill(helper.pid, signal.SIGTERM)
            helper.close()
            with pytest.raises(LibraryError, match="previous engine is still running"):
                EngineLifetime(tmp_path, engine)
            for arguments in ({}, {"lifetime": token}):
                with pytest.raises(LibraryError):
                    peer.call("references.engine.attach", engine=engine, **arguments)
            if exit_kind == "killed":
                parent.kill()
            parent.communicate(timeout=5)
            paths = set(tmp_path.glob("engine-lifetime-*.lock"))
            with EngineLifetime(tmp_path, engine) as replacement:
                assert replacement.token != token
                # Neither omission nor an ended lifetime may bypass the binding.
                for arguments in ({}, {"lifetime": token}):
                    with pytest.raises(LibraryError):
                        peer.call("references.engine.attach", engine=engine, **arguments)
                manifest = cast(
                    dict[str, object],
                    peer.call(
                        "references.engine.attach", engine=engine, lifetime=replacement.token
                    )["manifest"],
                )
                assert manifest == {
                    "engine": engine,
                    "revision": 3,
                    "digests": [digest],
                    "complete": False,
                    "lifetime": replacement.token,
                }
                assert manifest == peer.call("references.engine.get")["manifest"]
            assert set(tmp_path.glob("engine-lifetime-*.lock")) == paths
        finally:
            if parent.poll() is None:
                parent.kill()
            parent.communicate(timeout=5)


def test_engine_restarts_reuse_native_identity_and_clean_only_idle_history(tmp_path: Path) -> None:
    from dinkster_library import EngineLifetime
    from filelock import FileLock

    engine, other = "12" * 16, "ab" * 16
    permanent = tmp_path / f"engine-lifetime-{engine}.lock"
    payload = b"unrelated contents that must not be overwritten" * 3
    permanent.write_bytes(payload)
    with pytest.raises(LibraryError):
        EngineLifetime(tmp_path, engine)
    assert permanent.read_bytes() == payload
    permanent.rename(tmp_path / "unrelated-permanent-payload")
    historical = [tmp_path / f"engine-lifetime-{engine}-{uuid.uuid4().hex}.lock" for _ in range(20)]
    for path in historical:
        path.touch()
    busy = tmp_path / f"engine-lifetime-{other}-{'cd' * 16}.lock"
    nonempty = tmp_path / f"engine-lifetime-{other}-{'ef' * 16}.lock"
    nonempty.write_bytes(b"not an engine lock")
    unrelated = tmp_path / "engine-lifetime-not-an-engine.lock"
    unrelated.touch()
    with FileLock(busy):
        with pytest.raises(LibraryError):
            EngineLifetime(tmp_path, engine)
        assert busy.exists()
        assert nonempty.read_bytes() == b"not an engine lock"
        assert unrelated.exists()
    with pytest.raises(LibraryError):
        EngineLifetime(tmp_path, engine)
    assert nonempty.read_bytes() == b"not an engine lock"
    nonempty.rename(tmp_path / "unrelated-payload")
    with EngineLifetime(tmp_path, engine):
        assert not busy.exists()
    retained = {unrelated, permanent}
    for _ in range(20):
        with EngineLifetime(tmp_path, engine):
            assert unrelated.exists()
        assert set(tmp_path.glob("engine-lifetime-*.lock")) == retained
    assert not any(path.exists() for path in historical)


@pytest.mark.parametrize("scope", ("packs", "groups"))
def test_scratch_retirement_requires_owned_verified_handoffs_and_is_retryable(
    tmp_path: Path, scope: str
) -> None:
    from dinkster_assets import AssetVault, digest_bytes, open_verified
    from dinkster_assets.declared import produced_output_scratch, use_produced_output_job
    from dinkster_assets.produced import ProducedAssetInventory
    from dinkster_assets.scratch import ProducedScratchState, hold_produced_job, hold_produced_vault

    scratch = tmp_path / "scratch"
    main, preview = AssetVault(tmp_path / "main"), AssetVault(tmp_path / "preview")
    payloads = (b"main handoff", b"longer preview handoff", b"unoffered work")
    digests = [digest_bytes(payload) for payload in payloads]
    with closing(hold_produced_job(scratch, "job")), use_produced_output_job("job", 1):
        temporary = produced_output_scratch(
            {"DINKSTER_PACK_SCRATCH": str(scratch / scope / "media")}
        )
        assert temporary is not None
        staged = []
        for digest, payload in zip(digests, payloads, strict=True):
            with temporary.writer(digest) as writer:
                writer.write(payload)
                staged.append(writer.commit())
        state = ProducedScratchState(temporary.root)
        state.offer(digests[:2])
    with closing(hold_produced_job(scratch, "job")), use_produced_output_job("job", 2):
        other = produced_output_scratch({"DINKSTER_PACK_SCRATCH": str(scratch / scope / "media")})
        assert other is not None
        with other.writer(digests[2]) as writer:
            writer.write(payloads[2])
            other_path = writer.commit()
    durable = []
    inventories = []
    for vault, digest, payload in zip((main, preview), digests[:2], payloads[:2], strict=True):
        inventory = ProducedAssetInventory(vault.root)
        inventory.pending(digest, len(payload))
        with vault.writer(digest) as writer:
            writer.write(payload)
            durable.append(writer.commit())
        inventories.append(inventory)
    arguments = dict(
        scratch=str(scratch),
        scope=scope,
        pack="media",
        job="job",
        attempt=1,
        vaults=[str(main.root), str(preview.root)],
    )
    command = None
    if scope == "groups":
        command = [
            sys.executable,
            "-c",
            f"""
import os
from pathlib import Path
from dinkster_library.__main__ import main
unlink = Path.unlink
def interrupted(path, *args, **kwargs):
    result = unlink(path, *args, **kwargs)
    if path.is_relative_to(Path({str(temporary.root)!r})):
        os._exit(47)
    return result
Path.unlink = interrupted
main()
""",
        ]
    with (
        LibraryClient(tmp_path / "library", command=command) as helper,
        LibraryClient(tmp_path / "library") as peer,
    ):
        assert "references.retire" in cast("list[str]", helper.hello["capabilities"])
        helper.call("references.engine.attach", engine="ab" * 16)
        helper.call("references.engine.patch", revision=1, patch={"complete": True})
        held = helper.call("references.acquire")
        with pytest.raises(LibraryError) as unreported:
            helper.call("references.retire", lease=held["lease"], **arguments)
        assert unreported.value.code == "collection"
        helper.call("references.release", lease=held["lease"])
        helper.call("references.engine.patch", revision=2, patch={"digests": digests[:2]})
        held = helper.call("references.acquire")
        with pytest.raises(LibraryError) as pending:
            helper.call("references.retire", lease=held["lease"], **arguments)
        assert pending.value.code == "collection"
        for inventory, digest, payload in zip(inventories, digests[:2], payloads[:2], strict=True):
            inventory.adopted(digest, len(payload))
        for changed in (
            {"pack": "../media"},
            {"pack": "C:"},
            {"attempt": True},
            {"scratch": "relative"},
        ):
            with pytest.raises(LibraryError) as invalid:
                helper.call("references.retire", lease=held["lease"], **(arguments | changed))
            assert invalid.value.code == "invalid"
        with pytest.raises(LibraryError) as foreign:
            peer.call("references.retire", lease=held["lease"], **arguments)
        assert foreign.value.code == "invalid"
        for lease_factory in (
            lambda: hold_produced_job(scratch, "job"),
            lambda: hold_produced_vault(preview.root),
        ):
            with closing(lease_factory()):
                with pytest.raises(LibraryError) as busy:
                    helper.call("references.retire", lease=held["lease"], **arguments)
                assert busy.value.code == "busy"
        with open_verified(staged[0], digests[0]):
            with pytest.raises(LibraryError) as reading:
                helper.call("references.retire", lease=held["lease"], **arguments)
            assert reading.value.code == "busy"
        durable[1].write_bytes(b"x" * len(payloads[1]))
        with pytest.raises(LibraryError) as corrupt:
            helper.call("references.retire", lease=held["lease"], **arguments)
        assert corrupt.value.code == "collection"
        assert all(path.exists() for path in staged)
        assert len(state.publications()) == 3
        durable[1].write_bytes(payloads[1])
        expected = [
            p
            for p in temporary.root.rglob("*")
            if p.is_file() and not p.name.startswith(".produced-scratch.sqlite")
        ]
        expected_bytes = sum(path.stat().st_size for path in expected)
        if scope == "groups":
            with pytest.raises(LibraryError) as lost:
                helper.call("references.retire", lease=held["lease"], **arguments)
            assert lost.value.code == "disconnected"
            remaining = [path for path in expected if path.exists()]
            assert len(remaining) == len(expected) - 1
            assert len(state.publications()) == 3
            attached = cast(
                "dict[str, object]",
                peer.call("references.engine.attach", engine="ab" * 16)["manifest"],
            )
            peer.call(
                "references.engine.patch", revision=attached["revision"], patch={"complete": True}
            )
            helper = peer
            held = helper.call("references.acquire")
            remaining_bytes = sum(path.stat().st_size for path in remaining)
            assert helper.call("references.retire", lease=held["lease"], **arguments) == {
                "reclaimedBytes": remaining_bytes,
                "reclaimedFiles": len(remaining),
            }
        else:
            assert helper.call("references.retire", lease=held["lease"], **arguments) == {
                "reclaimedBytes": expected_bytes,
                "reclaimedFiles": len(expected),
            }
        assert not any(path.exists() for path in staged)
        assert state.publications() == ()
        assert state.owner() == ("job", 1)
        assert other_path.read_bytes() == payloads[2]
        assert [path.read_bytes() for path in durable] == list(payloads[:2])
        assert helper.call("references.retire", lease=held["lease"], **arguments) == {
            "reclaimedBytes": 0,
            "reclaimedFiles": 0,
        }
        helper.call("references.release", lease=held["lease"])
        with pytest.raises(LibraryError) as released:
            helper.call("references.retire", lease=held["lease"], **arguments)
        assert released.value.code == "invalid"


def test_collection_keeps_dependency_roots_and_collects_main_and_preview_vaults(
    tmp_path: Path,
) -> None:
    from dinkster_assets import AssetVault, digest_bytes
    from dinkster_assets.produced import ProducedAssetInventory

    main, preview = AssetVault(tmp_path / "vault"), AssetVault(tmp_path / "preview")
    retained, child, discarded, previewed = (
        b"kept root",
        b"dependency",
        b"main discard",
        b"preview discard",
    )
    for vault, payload in (
        (main, retained),
        (main, child),
        (main, discarded),
        (preview, previewed),
    ):
        digest = digest_bytes(payload)
        inventory = ProducedAssetInventory(vault.root)
        inventory.pending(digest, len(payload))
        with vault.writer(digest) as writer:
            writer.write(payload)
            path = writer.commit()
        inventory.adopted(digest, len(payload))
        if payload == discarded:
            path.with_suffix(".extra").write_bytes(b"metadata")
    discarded_files = [
        path
        for vault, payload in ((main, discarded), (preview, previewed))
        for path in (vault.root / digest_bytes(payload).split(":", 1)[1][:2]).glob(
            digest_bytes(payload).split(":", 1)[1] + "*"
        )
    ]
    discarded_bytes = sum(path.stat().st_size for path in discarded_files)
    paths = [str(main.root), str(preview.root)]
    with LibraryClient(tmp_path / "library") as helper, LibraryClient(tmp_path / "library") as peer:
        helper.call("references.engine.attach", engine="ab" * 16)
        helper.call(
            "references.engine.patch",
            revision=1,
            patch={"complete": True, "digests": [digest_bytes(retained)]},
        )
        helper.call(
            "dependencies.put",
            digest=digest_bytes(retained),
            dependencies=[{"digest": digest_bytes(child)}],
        )
        held = helper.call("references.acquire")
        with pytest.raises(LibraryError) as foreign:
            peer.call("references.collect", lease=held["lease"], vaults=paths, collect=True)
        assert foreign.value.code == "invalid"
        for invalid in (
            {"vaults": [str(main.root), str(main.root)]},
            {"vaults": ["relative"]},
            {"collect": 1},
            {"limitBytes": -1},
            {"limitBytes": True},
        ):
            with pytest.raises(LibraryError) as refused:
                helper.call(
                    "references.collect", **({"lease": held["lease"], "vaults": paths} | invalid)
                )
            assert refused.value.code == "invalid"
        measured = helper.call("references.collect", lease=held["lease"], vaults=paths)
        assert measured == {
            "reclaimedBytes": 0,
            "reclaimedFiles": 0,
            "reclaimableBytes": discarded_bytes,
            "retainedFiles": 2,
            "failedItems": 0,
            "vaultBytes": 46,
            "adoptedBytes": 46,
        }
        assert main.has(digest_bytes(discarded)) and preview.has(digest_bytes(previewed))
        assert (
            helper.call(
                "references.collect", lease=held["lease"], vaults=paths, collect=True, limitBytes=46
            )
            == measured
        )
        assert main.has(digest_bytes(discarded)) and preview.has(digest_bytes(previewed))
        result = helper.call(
            "references.collect", lease=held["lease"], vaults=paths, collect=True, limitBytes=19
        )
        assert result == {
            "reclaimedBytes": discarded_bytes,
            "reclaimedFiles": len(discarded_files),
            "reclaimableBytes": 0,
            "retainedFiles": 2,
            "failedItems": 0,
            "vaultBytes": 19,
            "adoptedBytes": 19,
        }
        assert main.has(digest_bytes(retained)) and main.has(digest_bytes(child))
        assert not main.has(digest_bytes(discarded)) and not preview.has(digest_bytes(previewed))
        assert main.resolve(digest_bytes(discarded)) is None
        assert [entry.digest for entry in ProducedAssetInventory(main.root).entries()] == [
            digest_bytes(retained),
            digest_bytes(child),
        ]
        assert ProducedAssetInventory(preview.root).entries() == ()
        helper.call("references.release", lease=held["lease"])
        with pytest.raises(LibraryError) as released:
            helper.call("references.collect", lease=held["lease"], vaults=paths, collect=True)
        assert released.value.code == "invalid"


@pytest.mark.parametrize("fault", ("pending", "reader", "inventory"))
def test_collection_validates_every_vault_before_deleting(tmp_path: Path, fault: str) -> None:
    from dinkster_assets import AssetVault, digest_bytes
    from dinkster_assets.produced import ProducedAssetInventory
    from dinkster_assets.scratch import hold_produced_vault

    main, preview = AssetVault(tmp_path / "vault"), AssetVault(tmp_path / "preview")
    digest = digest_bytes(b"produced bytes")
    for vault in (main, preview):
        inventory = ProducedAssetInventory(vault.root)
        inventory.pending(digest, 14)
        with vault.writer(digest) as writer:
            writer.write(b"produced bytes")
            writer.commit()
        if vault is main or fault != "pending":
            inventory.adopted(digest, 14)
    lease = hold_produced_vault(preview.root) if fault == "reader" else None
    if fault == "inventory":
        (preview.root / ".produced-assets.sqlite").unlink()
    try:
        with LibraryClient(tmp_path / "library") as helper:
            held = helper.call("references.acquire")
            with pytest.raises(LibraryError) as refused:
                helper.call(
                    "references.collect",
                    lease=held["lease"],
                    vaults=[str(main.root), str(preview.root)],
                    collect=True,
                )
            assert refused.value.code == ("busy" if fault == "reader" else "collection")
            assert main.has(digest) and preview.has(digest)
            assert len(ProducedAssetInventory(main.root).entries()) == 1
    finally:
        if lease is not None:
            lease.close()


@pytest.mark.parametrize("fault", ("content", "sidecar"))
def test_collection_preserves_unverified_adoptions(tmp_path: Path, fault: str) -> None:
    from dinkster_assets import AssetVault, digest_bytes
    from dinkster_assets.produced import ProducedAssetInventory

    vault = AssetVault(tmp_path / "vault")
    payload = b"original content"
    digest = digest_bytes(payload)
    inventory = ProducedAssetInventory(vault.root)
    inventory.pending(digest, len(payload))
    with vault.writer(digest) as writer:
        writer.write(payload)
        path = writer.commit()
    inventory.adopted(digest, len(payload))
    before = inventory.entries()
    if fault == "content":
        path.write_bytes(b"x" * len(payload))
    else:
        path.with_suffix(".unsafe").mkdir()
    with LibraryClient(tmp_path / "library") as helper:
        held = helper.call("references.acquire")
        result = helper.call(
            "references.collect", lease=held["lease"], vaults=[str(vault.root)], collect=True
        )
        assert result["failedItems"] == 1
        assert result["reclaimableBytes"] is None
        assert result["reclaimedBytes"] == result["reclaimedFiles"] == 0
        assert path.read_bytes() == (b"x" * len(payload) if fault == "content" else payload)
        assert inventory.entries() == before


@pytest.mark.parametrize("mode", ("measure", "delete", "under-budget", "retire"))
def test_collection_reports_progress_beyond_request_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import threading
    from collections.abc import Callable

    import dinkster_library.client as client_module
    from dinkster_assets import AssetVault, digest_bytes
    from dinkster_assets.produced import ProducedAssetInventory
    from dinkster_library._framing import MessageReader

    vault = AssetVault(tmp_path / "vault")
    payload = b"slow but progressing collection"
    digest = digest_bytes(payload)
    inventory = ProducedAssetInventory(vault.root)
    inventory.pending(digest, len(payload))
    with vault.writer(digest) as writer:
        writer.write(payload)
        writer.commit()
    inventory.adopted(digest, len(payload))
    arguments: dict[str, object] = {"vaults": [str(vault.root)]}
    staged = None
    if mode == "retire":
        from dinkster_assets.declared import produced_output_scratch, use_produced_output_job
        from dinkster_assets.scratch import ProducedScratchState, hold_produced_job

        scratch = tmp_path / "scratch"
        with closing(hold_produced_job(scratch, "job")), use_produced_output_job("job", 1):
            temporary = produced_output_scratch(
                {"DINKSTER_PACK_SCRATCH": str(scratch / "packs" / "media")}
            )
            assert temporary is not None
            with temporary.writer(digest) as writer:
                writer.write(payload)
                staged = writer.commit()
            ProducedScratchState(temporary.root).offer([digest])
        arguments.update(scratch=str(scratch), scope="packs", pack="media", job="job", attempt=1)
    else:
        arguments.update(
            collect=mode != "measure", limitBytes=len(payload) if mode == "under-budget" else None
        )
    command = [
        sys.executable,
        "-c",
        """
from itertools import count
from types import SimpleNamespace
from dinkster_library import asset_identity
import dinkster_library.__main__ as helper_main
asset_identity.CHUNK_SIZE = 1
helper_main.time = SimpleNamespace(monotonic=lambda ticks=count(): next(ticks))
helper_main.main()
""",
    ]
    with LibraryClient(tmp_path / "library", command=command) as helper:
        if mode == "retire":
            helper.call("references.engine.attach", engine="ab" * 16)
            helper.call(
                "references.engine.patch", revision=1, patch={"complete": True, "digests": [digest]}
            )
        held = helper.call("references.acquire")
        now = 0.0
        timers: list[ManualDeadline] = []
        accept = MessageReader.accept

        class ManualDeadline:
            def __init__(self, interval: float, function: Callable[[], None]) -> None:
                self.expires = now + interval
                self.function = function
                self.cancelled = False
                self.daemon = False

            def start(self) -> None:
                timers.append(self)

            def cancel(self) -> None:
                self.cancelled = True

            def join(self) -> None:
                pass

        def receive(reader: MessageReader, raw: bytes) -> dict[str, object] | None:
            nonlocal now
            reply = accept(reader, raw)
            if reply is not None:
                # One clock tick per work report; the final reply accounts for all
                # hash chunks even when no progress was requested or delivered.
                now = now + 1 if reply == {"progress": True} else max(now + 1, len(payload))
                for timer in timers:
                    if not timer.cancelled and now >= timer.expires:
                        timer.cancel()
                        timer.function()
            return reply

        with monkeypatch.context() as clock:
            clock.setattr(client_module, "REQUEST_TIMEOUT", 3)
            clock.setattr(threading, "Timer", ManualDeadline)
            clock.setattr(MessageReader, "accept", receive)
            result = helper.call(
                "references.retire" if mode == "retire" else "references.collect",
                lease=held["lease"],
                **arguments,
            )
        if mode == "retire":
            assert staged is not None and not staged.exists()
            assert cast(int, result["reclaimedFiles"]) > 0
        else:
            assert result["failedItems"] == 0
        assert vault.has(digest) is (mode != "delete")
        assert len(inventory.entries()) == (0 if mode == "delete" else 1)
        assert helper.call("projects.get", id="default")["project"] is not None
        helper.call("references.release", lease=held["lease"])


@pytest.mark.parametrize("termination", ("signal", "timeout"))
@pytest.mark.parametrize("operation", ("collect", "retire"))
def test_collection_stops_with_helper_without_holding_sqlite_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, termination: str, operation: str
) -> None:
    from dinkster_assets import AssetVault, digest_bytes
    from dinkster_assets.produced import ProducedAssetInventory
    from dinkster_assets.scratch import claim_inactive_produced_vault

    vault = AssetVault(tmp_path / "vault")
    digest = digest_bytes(b"must survive helper death")
    inventory = ProducedAssetInventory(vault.root)
    inventory.pending(digest, 25)
    with vault.writer(digest) as writer:
        writer.write(b"must survive helper death")
        writer.commit()
    inventory.adopted(digest, 25)
    stored_bytes = sum(
        path.stat().st_size
        for path in (vault.root / digest.split(":", 1)[1][:2]).glob(digest.split(":", 1)[1] + "*")
    )
    arguments: dict[str, object] = {"vaults": [str(vault.root)]}
    staged = state = temporary = None
    if operation == "retire":
        from dinkster_assets.declared import produced_output_scratch, use_produced_output_job
        from dinkster_assets.scratch import ProducedScratchState, hold_produced_job

        scratch = tmp_path / "scratch"
        with closing(hold_produced_job(scratch, "job")), use_produced_output_job("job", 1):
            temporary = produced_output_scratch(
                {"DINKSTER_PACK_SCRATCH": str(scratch / "packs" / "media")}
            )
            assert temporary is not None
            with temporary.writer(digest) as writer:
                writer.write(b"must survive helper death")
                staged = writer.commit()
            state = ProducedScratchState(temporary.root)
            state.offer([digest])
        arguments.update(scratch=str(scratch), scope="packs", pack="media", job="job", attempt=1)
    else:
        arguments["collect"] = True
    marker = tmp_path / "hashing"
    command = [
        sys.executable,
        "-c",
        f"""
from pathlib import Path
import time
from dinkster_library import produced_collection
from dinkster_library.__main__ import main
def paused(path, *, progress=None):
    Path({str(marker)!r}).write_text("hashing")
    while True:
        time.sleep(0.01)
produced_collection.digest_file = paused
main()
""",
    ]
    with (
        LibraryClient(tmp_path / "library", command=command) as helper,
        LibraryClient(tmp_path / "library") as peer,
    ):
        if operation == "retire":
            helper.call("references.engine.attach", engine="ab" * 16)
            helper.call(
                "references.engine.patch", revision=1, patch={"complete": True, "digests": [digest]}
            )
        held = helper.call("references.acquire")
        from collections.abc import Callable
        from unittest.mock import Mock

        expirations: list[Callable[[], None]] = []
        if termination == "timeout":

            def manual_deadline(interval: float, function: Callable[[], None]) -> Mock:
                expirations.append(function)
                return Mock()

            monkeypatch.setattr("threading.Timer", manual_deadline)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                helper.call,
                "references." + operation,
                lease=held["lease"],
                **arguments,
            )
            try:
                deadline = time.monotonic() + 10
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert marker.exists()
                assert peer.call("projects.register", id="while-hashing")["project"] is not None
            finally:
                if termination == "signal":
                    os.kill(helper.pid, signal.SIGTERM)
                else:
                    expirations[0]()
            with pytest.raises(LibraryError) as stopped:
                pending.result(timeout=10)
            assert stopped.value.code == ("timeout" if termination == "timeout" else "disconnected")
        assert vault.has(digest)
        assert len(inventory.entries()) == 1
        with claim_inactive_produced_vault(vault.root) as inactive:
            assert inactive
        if operation == "retire":
            assert staged is not None and state is not None and temporary is not None
            assert staged.exists()
            assert state.publications() == ((digest, 25, True),)
            expected_bytes = sum(
                p.stat().st_size
                for p in temporary.root.rglob("*")
                if p.is_file() and not p.name.startswith(".produced-scratch.sqlite")
            )
            attached = cast(
                "dict[str, object]",
                peer.call("references.engine.attach", engine="ab" * 16)["manifest"],
            )
            peer.call(
                "references.engine.patch", revision=attached["revision"], patch={"complete": True}
            )
        else:
            expected_bytes = stored_bytes
        new_held = peer.call("references.acquire")
        assert (
            peer.call("references." + operation, lease=new_held["lease"], **arguments)[
                "reclaimedBytes"
            ]
            == expected_bytes
        )
        if operation == "retire":
            assert staged is not None and state is not None
            assert not staged.exists()
            assert state.publications() == ()
            assert vault.has(digest)
            assert len(inventory.entries()) == 1
        else:
            assert not vault.has(digest)
            assert inventory.entries() == ()


def test_cleanup_policy_is_shared_revisioned_and_not_collection_authority(tmp_path: Path) -> None:
    root = tmp_path / "library"
    with LibraryClient(root) as first, LibraryClient(root) as second:
        assert "cleanup.policy" in cast("list[str]", first.hello["capabilities"])
        initial = first.call("cleanup.policy.get")["policy"]
        assert initial == {"revision": 0, "values": {"limitBytes": 10000000000}}
        second.call(
            "cleanup.policy.patch", revision=0, patch={"future": {"keep": None}, "limitBytes": 91}
        )
        with pytest.raises(LibraryError) as stale:
            first.call("cleanup.policy.patch", revision=0, patch={"limitBytes": 37})
        assert stale.value.code == "stale"
        current = cast("dict[str, object]", first.call("cleanup.policy.get")["policy"])
        for invalid in (True, False, 0, -1, 1.5, "37", 2**53):
            with pytest.raises(LibraryError) as refused:
                first.call(
                    "cleanup.policy.patch",
                    revision=current["revision"],
                    patch={"limitBytes": invalid},
                )
            assert refused.value.code == "invalid"
            assert first.call("cleanup.policy.get")["policy"] == current
        with pytest.raises(LibraryError):
            first.call(
                "cleanup.policy.patch", revision=current["revision"], remove=[["limitBytes"]]
            )
        for limit in (None, 37, 2**53 - 1):
            current = cast(
                "dict[str, object]",
                first.call(
                    "cleanup.policy.patch",
                    revision=current["revision"],
                    patch={"limitBytes": limit},
                )["policy"],
            )
            assert current["values"] == {"limitBytes": limit, "future": {"keep": None}}
        first.call("references.engine.attach", engine="a" * 32)
        with pytest.raises(LibraryError) as incomplete:
            first.call("references.acquire")
        assert incomplete.value.code == "references"
    with LibraryClient(root) as reopened, LibraryClient(tmp_path / "other") as other:
        assert reopened.call("cleanup.policy.get")["policy"] == current
        assert other.call("cleanup.policy.get")["policy"] == initial
        legacy = root / "library.sqlite"
        legacy.write_bytes(b"legacy library remains untouched")
        for operation, arguments in (
            ("cleanup.policy.get", {}),
            (
                "cleanup.policy.patch",
                {"revision": current["revision"], "patch": {"limitBytes": 23}},
            ),
        ):
            with pytest.raises(LibraryError) as migration:
                reopened.call(operation, **arguments)
            assert migration.value.code == "migration"
            assert legacy.read_bytes() == b"legacy library remains untouched"


def test_model_preferences_share_account_not_library_and_preserve_peer_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from dinkster_assets import AssetRef, MountsError
    from dinkster_assets.integrity import digest_file_with_record
    from dinkster_assets.mounts import ModelFileSelection

    from dinkster.model_settings import ModelLocation, ModelSettings, ModelSettingsConflict

    home = tmp_path / "account"
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    models = tmp_path / "models"
    models.mkdir()
    path = models / "model.bin"
    path.write_bytes(b"verified model")
    with LibraryClient(tmp_path / "one") as first, LibraryClient(tmp_path / "two") as second:
        assert "folders.models" in cast("list[str]", first.hello["capabilities"])
        initial = ModelSettings.load(first)
        changed = ModelSettings(
            (ModelLocation("studio", models, "read", kind="model/lora"),), None, library=first
        )
        changed.save(initial.revision)
        current = ModelSettings.load(second)
        assert current.locations == changed.locations
        raw = cast("dict[str, object]", second.call("folders.models.get")["folders"])
        second.call(
            "folders.models.patch",
            revision=raw["revision"],
            patch={"future": {"nullable": None}, "locations": {"studio": {"future": "keep"}}},
        )
        with pytest.raises(ModelSettingsConflict):
            replace(changed, locations=()).save(current.revision)
        current = ModelSettings.load(first)
        replace(current, locations=(replace(current.locations[0], visibility="opt-in"),)).save(
            current.revision
        )
        raw = cast("dict[str, object]", second.call("folders.models.get")["folders"])
        values = cast("dict[str, object]", raw["values"])
        assert values["future"] == {"nullable": None}
        assert (
            cast("dict[str, dict[str, object]]", values["locations"])["studio"]["future"] == "keep"
        )
        digest, verification = digest_file_with_record(path)
        assert verification is not None
        selection = ModelFileSelection(
            "studio-lora",
            models,
            "model/lora",
            models,
            "model.bin",
            AssetRef(
                digest,
                "model.bin",
                path.stat().st_size,
                virtual_path="model-files/studio-lora/model.bin",
            ),
            verification,
            ("first.bin",),
        )
        current = ModelSettings.load(first)
        current.remember_file_selection(selection)
        file_record = cast("dict[str, object]", second.call("folders.models.get")["folders"])
        second.call(
            "folders.models.patch",
            revision=file_record["revision"],
            patch={"files": {selection.ref.virtual_path: {"future": {"keep": True}}}},
        )
        current.remember_file_selection(replace(selection, aliases=("second.bin",)))
        file_record = cast("dict[str, object]", second.call("folders.models.get")["folders"])
        files = cast(
            "dict[str, dict[str, object]]",
            cast("dict[str, object]", file_record["values"])["files"],
        )
        assert files[selection.ref.virtual_path]["future"] == {"keep": True}
        assert ModelSettings.load(second).file_selections()[0].aliases == (
            "first.bin",
            "second.bin",
        )
        path.write_bytes(b"changed bytes")
        with pytest.raises(ModelSettingsConflict):
            current.remember_file_selection(selection)
        prior = second.call("folders.models.get")
        with pytest.raises(LibraryError) as stale:
            second.call("folders.models.patch", revision=raw["revision"], patch={"future": False})
        assert stale.value.code == "stale"
        assert second.call("folders.models.get") == prior
        first.close()
        with pytest.raises(MountsError):
            ModelSettings.load(first)
    with LibraryClient(tmp_path / "three") as third:
        assert ModelSettings.load(third).locations[0].visibility == "opt-in"
        assert third.call("folders.models.get") == prior
    assert (home / "model-settings.sqlite").is_file()
    assert not (home / "model-settings.json").exists()
    assert not (home / "model-file-selections.json").exists()
    assert not (tmp_path / "one" / "model-settings.sqlite").exists()
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "other-account"))
    with LibraryClient(tmp_path / "one") as other:
        assert ModelSettings.load(other).locations[0].id == "models"


def test_model_preferences_allow_concurrent_reads_from_distinct_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    with LibraryClient(tmp_path / "first") as first, LibraryClient(tmp_path / "second") as second:
        expected = first.call("folders.models.patch", revision=0, patch={"future": "retained"})
        barrier = Barrier(2)

        def read(helper: LibraryClient) -> None:
            for _ in range(100):
                barrier.wait(timeout=5)
                assert helper.call("folders.models.get") == expected

        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [pool.submit(read, helper) for helper in (first, second)]
            for result in pending:
                result.result()
        with pytest.raises(LibraryError) as stale:
            second.call("folders.models.patch", revision=0, patch={"future": "lost"})
        assert stale.value.code == "stale"
        assert first.call("folders.models.get") == expected


def test_model_preferences_refuse_access_during_account_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from filelock import FileLock

    home = tmp_path / "account"
    home.mkdir()
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    with LibraryClient(tmp_path / "library") as helper:
        before = helper.call("folders.models.patch", revision=0, patch={"future": "retained"})
        with FileLock(home / "model-settings.lock", preserve_lock_file=True):
            for operation, arguments in (
                ("folders.models.get", {}),
                ("folders.models.patch", {"revision": 1, "patch": {"future": "lost"}}),
            ):
                with pytest.raises(LibraryError) as blocked:
                    helper.call(operation, **arguments)
                assert blocked.value.code == "busy"
        assert helper.call("folders.models.get") == before
        assert helper.call("folders.models.patch", revision=1, patch={"other": True}) == {
            "folders": {"revision": 2, "values": {"future": "retained", "other": True}}
        }


@pytest.mark.parametrize("legacy", ["model-settings.json", "model-file-selections.json"])
def test_model_preferences_refuse_unmigrated_account_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: str
) -> None:
    home = tmp_path / "account"
    home.mkdir()
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    original = b"legacy model preferences must not be overwritten"
    (home / legacy).write_bytes(original)
    with LibraryClient(tmp_path / "library") as helper:
        for operation, arguments in (
            ("folders.models.get", {}),
            ("folders.models.patch", {"revision": 0, "patch": {}}),
        ):
            with pytest.raises(LibraryError) as error:
                helper.call(operation, **arguments)
            assert error.value.code == "migration"
    assert (home / legacy).read_bytes() == original
    assert not (home / "model-settings.sqlite").exists()


def test_finished_history_is_shared_immutable_paged_and_does_not_resurrect(tmp_path: Path) -> None:
    def record(identifier: str, finished: float, scope: str = "local") -> dict[str, object]:
        return {
            "jobRef": identifier,
            "runId": identifier,
            "scope": scope,
            "principalId": "local",
            "principalKind": "human",
            "clientId": "editor",
            "jobId": "job-" + identifier,
            "state": "completed",
            "priority": -2,
            "attemptId": 1,
            "submittedAt": 1.0,
            "finishedAt": finished,
            "executed": 2,
            "cached": 1,
            "skipped": 0,
            "nodeReceipts": [],
            "assetDigests": None if identifier == "old" else ["blake3:" + "ab" * 32],
            "futureField": {"keep": True},
        }

    documents = [record("old", 19.0), record("y", 30.0), record("z", 30.0)]
    documents[1]["sourceDocument"] = "blake3:" + "cd" * 32
    thumbnail = {
        "digest": "blake3:" + "ab" * 32,
        "name": "preview.png",
        "size": 12,
        "mediaType": "image/png",
        "virtualPath": "",
    }
    documents[1]["thumbnail"] = thumbnail
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "history" in cast("list[str]", first.hello["capabilities"])
        first.call("projects.register", id="film")
        for patch in (
            {"state": "running"},
            {"assetDigests": ["invalid"]},
            {"attemptId": True},
            {"finishedAt": 10**400},
            {"sourceDocument": "invalid"},
            {"thumbnail": None},
            {"thumbnail": dict(thumbnail, digest="invalid")},
            {"thumbnail": dict(thumbnail, digest="blake3:" + "ef" * 32)},
            {"thumbnail": dict(thumbnail, mediaType="text/plain")},
            {"thumbnail": dict(thumbnail, size=True)},
            {"thumbnail": dict(thumbnail, size=-1)},
            {"thumbnail": dict(thumbnail, name=None)},
            {"thumbnail": dict(thumbnail, virtualPath=1)},
        ):
            with pytest.raises(LibraryError) as invalid:
                first.call(
                    "history.append", scope="local", record=dict(record("invalid", 3.0), **patch)
                )
            assert invalid.value.code == "invalid"
        assert first.call("history.get", scope="local", id="invalid") == {"record": None}
        for document in documents:
            assert first.call("history.append", scope="local", project="film", record=document) == {
                "record": document,
                "project": "film",
                "created": True,
            }
        second.call("history.append", scope="local", record=record("default", 99.0))
        private = dict(record("private", 100.0, "private"), assetDigests=["blake3:" + "ef" * 32])
        second.call("history.append", scope="private", record=private)
        duplicate = dict(documents[-1], finishedAt=200.0, futureField="do not overwrite")
        assert second.call("history.append", scope="local", project="film", record=duplicate) == {
            "record": documents[-1],
            "project": "film",
            "created": False,
        }
        page = second.call("history.list", scope="local", project="film", limit=1)
        assert page["items"] == [documents[-1]]
        assert page["cursor"] is not None
        assert first.call("history.list", scope="local", project="film", after=[30.0, "z"])[
            "items"
        ] == [documents[1], documents[0]]
        for arguments in (
            {"after": [30.0, "z"], "cursor": page["cursor"]},
            {"after": [True, "z"]},
            {"after": [30.0]},
        ):
            with pytest.raises(LibraryError) as invalid:
                first.call("history.list", scope="local", project="film", **arguments)
            assert invalid.value.code == "invalid"
        with pytest.raises(LibraryError) as changed:
            first.call("history.list", scope="private", project="film", cursor=page["cursor"])
        assert changed.value.code == "invalid"
        page = first.call(
            "history.list", scope="local", project="film", cursor=page["cursor"], limit=1
        )
        assert page["items"] == [documents[1]]
        page = second.call(
            "history.list", scope="local", project="film", cursor=page["cursor"], limit=1
        )
        assert page == {"items": [documents[0]], "cursor": None}
        assert first.call("history.get", scope="private", id="z") == {"record": None}
        with pytest.raises(LibraryError):
            second.call(
                "history.append",
                scope="private",
                project="film",
                record=record("z", 9.0, "private"),
            )
        assert second.call("history.delete", scope="private", id="z") == {"deleted": False}
        assert second.call("history.delete", scope="local", id="z") == {"deleted": True}
        assert first.call(
            "history.append", scope="local", project="film", record=documents[-1]
        ) == {
            "record": None,
            "project": "film",
            "created": False,
        }
        assert first.call("history.clear", scope="local", project="film", before=30.0) == {
            "deleted": 1
        }
        assert first.call("history.list", scope="local", project="film") == {
            "items": [documents[1]],
            "cursor": None,
        }
        assert second.call("history.get", scope="private", id="private")["record"] == private
        changes = cast("list[dict[str, object]]", first.call("changes")["items"])
        history_changes = [item for item in changes if item["kind"] == "history"]
        assert len(history_changes) == 7
        with pytest.raises(LibraryError) as reassigned:
            second.call("history.append", scope="local", record=documents[1])
        assert reassigned.value.code == "invalid"
        contenders = [record("concurrent", 40.0), record("concurrent", 50.0)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [
                pool.submit(client.call, "history.append", scope="local", record=document)
                for client, document in zip((first, second), contenders, strict=True)
            ]
            results = [future.result() for future in pending]
        assert [result["created"] for result in results].count(True) == 1
        assert results[0]["record"] == results[1]["record"]
        assert results[0]["record"] in contenders
        assert first.call("history.get", scope="local", id="concurrent") == {
            "record": results[0]["record"],
            "project": "default",
        }
        first.call(
            "history.append", scope="local", record=dict(record("unknown", 60.0), assetDigests=None)
        )
        with pytest.raises(LibraryError) as unknown:
            second.call("references.acquire")
        assert unknown.value.code == "references"
        assert first.call("history.delete", scope="local", id="unknown")["deleted"]
        with pytest.raises(LibraryError):
            first.call("references.acquire", limit=0)
        reserved = first.call("references.acquire", limit=1)
        assert reserved["digests"] == ["blake3:" + "ab" * 32]
        assert reserved["cursor"] == "blake3:" + "ab" * 32
        for client, operation, arguments in (
            (first, "history.clear", {"scope": "local"}),
            (second, "references.acquire", {}),
            (second, "references.release", {"lease": reserved["lease"]}),
        ):
            with pytest.raises(LibraryError):
                client.call(operation, **arguments)
        page = first.call(
            "references.page", lease=reserved["lease"], cursor=reserved["cursor"], limit=1
        )
        assert page["digests"] == ["blake3:" + "cd" * 32]
        assert page["cursor"] == "blake3:" + "cd" * 32
        page = first.call(
            "references.page", lease=reserved["lease"], cursor=page["cursor"], limit=1
        )
        assert page["digests"] == ["blake3:" + "ef" * 32]
        assert page["cursor"] is None
        second.call("projects.register", id="unrelated", startWith={"kind": "empty"})
        for start in (
            {"kind": "project", "project": "film"},
            {"kind": "workflow", "name": "Scene", "content": "{}"},
        ):
            with pytest.raises(LibraryError) as blocked:
                first.call(
                    "projects.register",
                    id="with-contents",
                    filesFolder=str(tmp_path / "with-contents"),
                    startWith=start,
                )
            assert blocked.value.code == "busy"
        assert first.call("projects.get", id="with-contents") == {"project": None}
        assert not (tmp_path / "with-contents").exists()
        with closing(sqlite3.connect(tmp_path / "records.sqlite", timeout=0)) as database:
            database.execute("BEGIN IMMEDIATE")
            database.rollback()
        assert second.call("history.get", scope="local", id="y")["record"] == documents[1]
        assert second.call("history.get", scope="local", id="default")["project"] == "default"
        later = dict(record("later", 88.0), assetDigests=["blake3:" + "12" * 32])
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending_write = pool.submit(second.call, "history.append", scope="local", record=later)
            try:
                with pytest.raises(TimeoutError):
                    pending_write.result(timeout=0.1)
                assert first.call("history.get", scope="local", id="later") == {"record": None}
            finally:
                first.call("references.release", lease=reserved["lease"])
            assert pending_write.result(timeout=5) == {
                "record": later,
                "project": "default",
                "created": True,
            }
        with pytest.raises(LibraryError):
            first.call("references.page", lease=reserved["lease"])
        first.call("references.acquire")
        os.kill(first.pid, signal.SIGTERM)
        first.close()
        reserved = second.call("references.acquire")
        second.call("references.release", lease=reserved["lease"])
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("history.get", scope="local", id="z") == {"record": None}
        assert reopened.call("history.get", scope="local", id="y")["record"] == documents[1]
        assert reopened.call("history.get", scope="local", id="default")["project"] == "default"
        assert reopened.call("history.clear", scope="private", before=100.0) == {"deleted": 0}
        assert reopened.call("history.clear", scope="private") == {"deleted": 1}
    assert not (tmp_path / "library.sqlite").exists()
    assert not (tmp_path / "history.sqlite").exists()


def test_engine_reference_manifests_are_owned_revisioned_and_survive_restart(
    tmp_path: Path,
) -> None:
    first_id, second_id = "ab" * 16, "cd" * 16
    first_digest, second_digest, later_digest = [
        "blake3:" + value * 32 for value in ("12", "34", "56")
    ]
    with (
        LibraryClient(tmp_path) as first,
        LibraryClient(tmp_path) as second,
        LibraryClient(tmp_path) as collector,
    ):
        with pytest.raises(LibraryError):
            first.call("references.engine.attach", engine="../other")
        initial = first.call("references.engine.attach", engine=first_id)["manifest"]
        assert initial == {"engine": first_id, "revision": 1, "digests": [], "complete": False}
        with pytest.raises(LibraryError) as duplicate:
            second.call("references.engine.attach", engine=first_id)
        assert duplicate.value.code == "busy"
        with pytest.raises(LibraryError) as incomplete:
            collector.call("references.acquire")
        assert incomplete.value.code == "references"
        first_manifest = first.call(
            "references.engine.patch",
            revision=1,
            patch={"digests": [first_digest, first_digest], "complete": True},
        )["manifest"]
        assert first_manifest == {
            "engine": first_id,
            "revision": 2,
            "digests": [first_digest],
            "complete": True,
        }
        second.call("references.engine.attach", engine=second_id)
        assert first.call("references.engine.get")["manifest"] == first_manifest
        with pytest.raises(LibraryError):
            collector.call("references.acquire")
        second_manifest = second.call(
            "references.engine.patch",
            revision=1,
            patch={"digests": [second_digest], "complete": True},
        )["manifest"]
        with pytest.raises(LibraryError) as stale:
            first.call("references.engine.patch", revision=1, patch={"digests": []})
        assert stale.value.code == "stale"
        for arguments in (
            {"revision": 2, "engine": second_id, "patch": {"digests": []}},
            {"revision": 2, "patch": {"digests": ["broken"]}},
            {"revision": 2, "patch": {"complete": 1}},
        ):
            with pytest.raises(LibraryError):
                first.call("references.engine.patch", **arguments)
        assert first.call("references.engine.get")["manifest"] == first_manifest
        reserved = collector.call("references.acquire")
        assert reserved["digests"] == [first_digest, second_digest]
        assert first.call("references.engine.get")["manifest"] == first_manifest
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                first.call, "references.engine.patch", revision=2, patch={"digests": [later_digest]}
            )
            try:
                with pytest.raises(TimeoutError):
                    pending.result(timeout=0.1)
                assert second.call("references.engine.get")["manifest"] == second_manifest
            finally:
                collector.call("references.release", lease=reserved["lease"])
            assert pending.result(timeout=5)["manifest"] == {
                "engine": first_id,
                "revision": 3,
                "digests": [later_digest],
                "complete": True,
            }
        os.kill(first.pid, signal.SIGTERM)
        first.close()
        with closing(sqlite3.connect(tmp_path / "records.sqlite")) as database:
            database.execute(
                "UPDATE engine_reference_manifests "
                "SET document=json_set(document,'$.futureField','kept') WHERE engine=?",
                (first_id,),
            )
            database.commit()
        reserved = collector.call("references.acquire")
        assert reserved["digests"] == [second_digest, later_digest]
        collector.call("references.release", lease=reserved["lease"])
        with LibraryClient(tmp_path) as restarted:
            carried = restarted.call("references.engine.attach", engine=first_id)["manifest"]
            assert carried == {
                "engine": first_id,
                "revision": 4,
                "digests": [later_digest],
                "complete": False,
                "futureField": "kept",
            }
            assert second.call("references.engine.get")["manifest"] == second_manifest
            with pytest.raises(LibraryError):
                collector.call("references.acquire")
            restarted.call(
                "references.engine.patch", revision=4, patch={"digests": [], "complete": True}
            )
            reserved = collector.call("references.acquire")
            assert reserved["digests"] == [second_digest]
            collector.call("references.release", lease=reserved["lease"])
            assert restarted.call("references.engine.get")["manifest"] == {
                "engine": first_id,
                "revision": 5,
                "digests": [],
                "complete": True,
                "futureField": "kept",
            }
    assert not (tmp_path / "library.sqlite").exists()
    assert not (tmp_path / "history.sqlite").exists()


def test_content_manifests_are_immutable_and_reserve_only_reachable_dependencies(
    tmp_path: Path,
) -> None:
    parent, child, grandchild, output, orphan, unrelated, key = [
        "blake3:" + value * 32 for value in ("12", "34", "56", "78", "9a", "bc", "de")
    ]
    declared = [{"digest": child, "futureField": {"keep": True}}]
    rendered = {"source": parent, "output": output, "futureField": {"keep": True}}
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert {"dependencies", "derivations"} <= set(
            cast("list[str]", first.hello["capabilities"])
        )
        assert first.call("dependencies.get", digest=parent) == {"dependencies": None}
        assert first.call("derivations.get", digest=key) == {"manifest": None}
        assert first.call("dependencies.put", digest=parent, dependencies=declared) == {
            "created": True
        }
        assert second.call("dependencies.put", digest=parent, dependencies=declared) == {
            "created": False
        }
        assert second.call("dependencies.get", digest=parent) == {"dependencies": declared}
        for digest, documents in (
            (child, [{"digest": grandchild}]),
            (orphan, [{"digest": unrelated}]),
        ):
            first.call("dependencies.put", digest=digest, dependencies=documents)
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = [
                pool.submit(
                    client.call,
                    "dependencies.put",
                    digest=grandchild,
                    dependencies=[{"digest": parent}],
                )
                for client in (first, second)
            ]
            assert sorted(cast(bool, future.result()["created"]) for future in writes) == [
                False,
                True,
            ]
        assert first.call(
            "derivations.put", digest=key, manifest=rendered, digests=[output, parent, output]
        ) == {"created": True}
        assert second.call(
            "derivations.put", digest=key, manifest=rendered, digests=[parent, output]
        ) == {"created": False}
        for operation, arguments in (
            ("dependencies.put", {"digest": parent, "dependencies": []}),
            ("derivations.put", {"digest": key, "manifest": {}, "digests": [parent, output]}),
            (
                "derivations.put",
                {
                    "digest": key,
                    "manifest": dict(rendered, futureField={"keep": 1}),
                    "digests": [parent, output],
                },
            ),
            ("derivations.put", {"digest": key, "manifest": rendered, "digests": [output]}),
        ):
            with pytest.raises(LibraryError) as conflict:
                first.call(operation, **arguments)
            assert conflict.value.code == "conflict"
        for operation, arguments in (
            ("dependencies.put", {"digest": unrelated, "dependencies": [{"digest": "bad"}]}),
            ("dependencies.put", {"digest": unrelated, "dependencies": [None]}),
            ("derivations.put", {"digest": unrelated, "manifest": rendered, "digests": None}),
            ("derivations.put", {"digest": unrelated, "manifest": rendered, "digests": [True]}),
        ):
            with pytest.raises(LibraryError) as invalid:
                first.call(operation, **arguments)
            assert invalid.value.code == "invalid"
        assert first.call("dependencies.get", digest=unrelated) == {"dependencies": None}
        assert first.call("derivations.get", digest=unrelated) == {"manifest": None}
        reserved = first.call("references.acquire")
        assert reserved["digests"] == [parent, child, grandchild, output]
        assert first.call("dependencies.get", digest=parent) == {"dependencies": declared}
        assert first.call("derivations.get", digest=key) == {"manifest": rendered}
        with closing(sqlite3.connect(tmp_path / "records.sqlite", timeout=0)) as database:
            database.execute("BEGIN IMMEDIATE")
            database.rollback()
        with pytest.raises(LibraryError) as held:
            first.call("dependencies.put", digest=output, dependencies=[{"digest": orphan}])
        assert held.value.code == "busy"
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                second.call, "dependencies.put", digest=output, dependencies=[{"digest": orphan}]
            )
            try:
                with pytest.raises(TimeoutError):
                    pending.result(timeout=0.1)
                assert first.call("dependencies.get", digest=output) == {"dependencies": None}
            finally:
                first.call("references.release", lease=reserved["lease"])
            assert pending.result(timeout=5) == {"created": True}
        reserved = first.call("references.acquire")
        assert reserved["digests"] == [parent, child, grandchild, output, orphan, unrelated]
        first.call("references.release", lease=reserved["lease"])
    with closing(sqlite3.connect(tmp_path / "records.sqlite")) as database:
        database.execute(
            "UPDATE derivation_manifests SET asset_digests=NULL WHERE digest=?", (key,)
        )
        database.commit()
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("dependencies.get", digest=parent) == {"dependencies": declared}
        assert reopened.call("derivations.get", digest=key) == {"manifest": rendered}
        with pytest.raises(LibraryError) as unknown:
            reopened.call("references.acquire")
        assert unknown.value.code == "references"
        with pytest.raises(LibraryError):
            reopened.call("derivations.put", digest=key, manifest={}, digests=[])
        with pytest.raises(LibraryError):
            reopened.call("references.acquire")
        assert reopened.call(
            "derivations.put", digest=key, manifest=rendered, digests=[parent, output]
        ) == {"created": False}
        reserved = reopened.call("references.acquire")
        assert reserved["digests"] == [parent, child, grandchild, output, orphan, unrelated]
        reopened.call("references.release", lease=reserved["lease"])
    assert not (tmp_path / "library.sqlite").exists()


def test_library_store_helper_consumer_shares_records_without_opening_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_assets import (
        AssetError,
        AssetRef,
        AssetVault,
        LibraryStore,
        MediaGrant,
        StaleRevision,
    )
    from dinkster_assets.identity import digest_bytes

    root = tmp_path / "library"
    vault = AssetVault(tmp_path / "vault")
    with LibraryClient(root) as first, LibraryClient(root) as second:
        first.call("references.engine.attach", engine="12" * 16)
        second.call("references.engine.attach", engine="34" * 16)

        def forbidden(*args: object, **kwargs: object) -> object:
            raise AssertionError("the engine opened a record database")

        monkeypatch.setattr(sqlite3, "connect", forbidden)
        left, right = LibraryStore(first), LibraryStore(second)
        saved = left.create(
            "private",
            "First",
            digest_bytes(b"saved"),
            "text/plain",
            labels=["one"],
            folder="nested",
        )
        assert right.get("other", saved.id) is None
        assert right.get("private", saved.id) == saved
        changed = right.update("private", saved.id, saved.revision, name="Renamed", labels=[])
        assert changed is not None and changed.labels == () and changed.folder == "nested"
        with pytest.raises(StaleRevision):
            left.update("private", saved.id, saved.revision, name="Lost")
        assert left.query("private", text="renamed") == [changed]
        assert left.query("private", after=(changed.modified, changed.id)) == []
        for index in range(201):
            left.create("pages", f"Saved {index}", saved.digest, "text/plain")
        pages = right.query("pages", limit=201)
        assert len(pages) == 201 and len({record.id for record in pages}) == 201
        assert (
            right.query("pages", limit=2, after=(pages[198].modified, pages[198].id)) == pages[199:]
        )
        first.call(
            "records.patch",
            scope="private",
            id=saved.id,
            revision=changed.revision,
            patch={"name": "Newest"},
        )
        assert left.delete("other", saved.id) is False
        assert right.delete("private", saved.id) is True
        assert left.get("private", saved.id) is None
        assert left.delete("private", saved.id) is False

        payloads = [b"observed", b"not recorded", b"second unknown"] + [
            f"unrecorded {index}".encode() for index in range(201)
        ]
        digests = [digest_bytes(payload) for payload in payloads]
        for digest, payload in zip(digests, payloads, strict=True):
            with vault.writer(digest) as writer:
                writer.write(payload)
                writer.commit()
        ref = AssetRef(digests[0], "original.bin", len(payloads[0]))
        observed = left.record_asset(
            "private",
            ref,
            original_name="original.bin",
            kind="data/file",
            origin={"kind": "upload"},
            created=42,
        )
        assert right.query_assets("other") == []
        assert right.query_assets("private", digest=digests[0]) == [(observed,)]
        assert right.query_assets("private", after=(42, digests[0])) == []
        unknown = sorted(digests[1:], reverse=True)
        assert [asset.digest for asset in left.unrecorded_vault_assets(vault, limit=300)] == unknown
        assert [asset.digest for asset in left.unrecorded_vault_assets(vault, limit=1)] == unknown[
            :1
        ]
        assert [
            asset.digest
            for asset in right.unrecorded_vault_assets(vault, after=unknown[0], limit=300)
        ] == unknown[1:]
        before = first.call("changes")
        left.backfill_asset_observations(vault)
        assert first.call("changes") == before
        grant = MediaGrant(
            "private",
            digests[1],
            "data/latent",
            "application/x-comfy-latent",
            "latent",
            len(payloads[1]),
        )
        assert left.grant_latent_result(grant) == (grant, True)
        assert right.grant_latent_result(grant) == (grant, False)
        assert right.media_grant("private", digests[1], "data/latent") == grant
        assert right.media_grant("other", digests[1], "data/latent") is None
        assert left.put_dependencies(digests[0], [{"digest": digests[1]}]) is True
        assert right.put_dependencies(digests[0], [{"digest": digests[1]}]) is False
        assert right.get_dependencies(digests[0]) == [{"digest": digests[1]}]
        with pytest.raises(AssetError):
            left.put_dependencies(digests[0], [])
        key = digest_bytes(b"derivation")
        assert left.put_derivation(key, {"opaque": True}, references=[digests[0]]) is True
        assert right.get_derivation(key) == {"opaque": True}
        assert right.put_derivation(key, {"opaque": True}, references=[digests[0]]) is False
        with pytest.raises(AssetError):
            right.put_derivation(key, {"opaque": True}, references=[])
        left.set_cleanup_limit(1234567)
        assert right.cleanup_limit() == 1234567
        right.set_cleanup_limit(None)
        assert left.cleanup_limit() is None
        with pytest.raises(AssetError):
            left.set_cleanup_limit(True)
        with pytest.raises(AssetError, match="reserving helper"):
            with left.hold_asset_references():
                pytest.fail("legacy collection admitted a helper-backed store")
        left.close()
        right.close()
        assert first.call("projects.get", id="default")["project"] is not None
    assert not (root / "library.sqlite").exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_recorded_asset_membership_is_global_bounded_and_read_only(
    tmp_path: Path, legacy: bool
) -> None:
    from dinkster_assets import AssetRef, LibraryStore, MediaGrant

    saved, observed, granted, deleted, absent = [
        "blake3:" + value * 32 for value in ("12", "34", "56", "78", "9a")
    ]
    if legacy:
        store = LibraryStore(tmp_path / "library.sqlite")
        try:
            store.create("private", "Saved", saved, "text/plain")
            store.put_dependencies(saved, [{"digest": absent}])
            store.record_asset(
                "other",
                AssetRef(observed, "observed.bin", 5),
                original_name="observed.bin",
                kind="data/file",
                origin={"kind": "upload"},
            )
            store.grant_latent_result(
                MediaGrant(
                    "third", granted, "data/latent", "application/x-comfy-latent", "latent", 9
                )
            )
            removed = store.create("private", "Removed", deleted, "text/plain")
            store.delete("private", removed.id)
        finally:
            store.close()
        _stopped_cutover(tmp_path)
    with LibraryClient(tmp_path) as helper:
        if not legacy:
            helper.call(
                "records.create",
                scope="private",
                record={"name": "Saved", "digest": saved, "mediaType": "text/plain"},
            )
            helper.call(
                "assets.record",
                scope="other",
                observation={
                    "id": "a" * 32,
                    "asset": AssetRef(observed, "observed.bin", 5).to_wire(),
                    "originalName": "observed.bin",
                    "kind": "data/file",
                    "origin": {"kind": "upload"},
                    "created": 1,
                },
            )
            helper.call(
                "grants.put",
                scope="third",
                grant={
                    "digest": granted,
                    "kind": "data/latent",
                    "mediaType": "application/x-comfy-latent",
                    "extension": "latent",
                    "byteSize": 9,
                },
            )
            removed = cast(
                "dict[str, object]",
                helper.call(
                    "records.create",
                    scope="private",
                    record={"name": "Removed", "digest": deleted, "mediaType": "text/plain"},
                )["record"],
            )
            helper.call("records.delete", scope="private", id=removed["id"], revision=1)
            helper.call("dependencies.put", digest=saved, dependencies=[{"digest": absent}])
        assert "assets.recorded" in cast("list[str]", helper.hello["capabilities"])
        path = tmp_path / ("library.sqlite" if legacy else "records.sqlite")
        with closing(sqlite3.connect(path)) as database:
            before = list(database.iterdump())
        assert helper.call(
            "assets.recorded", digests=[absent, granted, saved, observed, saved, deleted]
        ) == {"digests": [saved, observed, granted]}
        assert helper.call("assets.recorded", digests=[]) == {"digests": []}
        assert helper.call("assets.recorded", digests=[saved] * 200) == {"digests": [saved]}
        batch = ["blake3:" + f"{index:064x}" for index in range(197)] + [saved, observed, granted]
        assert helper.call("assets.recorded", digests=batch) == {
            "digests": [saved, observed, granted]
        }
        for arguments in (
            {},
            {"digests": None},
            {"digests": ["bad"]},
            {"digests": [saved] * 201},
            {"digests": [saved], "scope": "private"},
        ):
            with pytest.raises(LibraryError) as invalid:
                helper.call("assets.recorded", **arguments)
            assert invalid.value.code == "invalid"
        with closing(sqlite3.connect(path)) as database:
            assert list(database.iterdump()) == before


@pytest.mark.parametrize("kind", ("workflow", "board"))
def test_document_names_are_unique_per_project_without_renaming_existing_duplicates(
    tmp_path: Path, kind: str
) -> None:
    media_type = f"application/x-dinkster-{kind}+json"
    record = {"name": "Untitled", "digest": "blake3:" + "ab" * 32, "mediaType": media_type}
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        first.call("projects.register", id="other")
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = [
                pool.submit(client.call, "records.create", scope="local", record=record)
                for client in (first, second)
            ]
            accepted: list[dict[str, object]] = []
            refused: list[str] = []
            for write in writes:
                try:
                    accepted.append(cast("dict[str, object]", write.result()["record"]))
                except LibraryError as error:
                    refused.append(str(error))
        assert len(accepted) == 1
        assert refused == [f"A {kind} with this name already exists."]
        for arguments in ({"scope": "private"}, {"scope": "local", "project": "other"}):
            assert first.call("records.create", record=record, **arguments)["record"]
        original = accepted[0]
        another = cast(
            "dict[str, object]",
            first.call("records.create", scope="local", record=record | {"name": "Another"})[
                "record"
            ],
        )
        with pytest.raises(LibraryError, match=f"A {kind} with this name already exists."):
            first.call(
                "records.patch",
                scope="local",
                id=another["id"],
                revision=1,
                patch={"name": "Untitled"},
            )
        assert first.call("records.get", scope="local", id=another["id"])["record"] == another
        with closing(sqlite3.connect(tmp_path / "records.sqlite")) as database:
            database.execute(
                "UPDATE saved_records SET document=json_set(document,'$.name','Untitled') "
                "WHERE id=?",
                (another["id"],),
            )
            database.commit()
        for saved in (original, another):
            updated = cast(
                "dict[str, object]",
                first.call(
                    "records.patch",
                    scope="local",
                    id=saved["id"],
                    revision=1,
                    patch={"digest": "blake3:" + "cd" * 32},
                )["record"],
            )
            assert updated["name"] == "Untitled"
            assert updated["revision"] == 2
            first.call("records.delete", scope="local", id=saved["id"], revision=2)
        assert first.call("records.create", scope="local", record=record)["record"]


def test_saved_records_keep_projects_revisions_unknown_fields_and_reference_barriers(
    tmp_path: Path,
) -> None:
    workflow_type = "application/x-dinkster-workflow+json"
    original, named, private, replacement, dependency = [
        "blake3:" + value * 32 for value in ("12", "34", "56", "78", "9a")
    ]
    facts = {
        "digest": original,
        "packs": [{"pack": "film-pack"}],
        "models": [],
        "machinePaths": False,
    }
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        first.call("projects.register", id="film")
        with pytest.raises(LibraryError) as invalid_create:
            first.call(
                "records.create",
                scope="local",
                record={"name": "Invalid", "digest": "bad", "mediaType": workflow_type},
            )
        assert invalid_create.value.code == "invalid"
        with pytest.raises(LibraryError) as missing_project:
            first.call(
                "records.create",
                scope="local",
                project="absent",
                record={"name": "Invalid", "digest": original, "mediaType": workflow_type},
            )
        assert missing_project.value.code == "missing"
        created = cast(
            "dict[str, object]",
            first.call(
                "records.create",
                scope="local",
                project="film",
                record={
                    "name": " First film ",
                    "digest": original,
                    "mediaType": workflow_type,
                    "labels": [" draft ", "draft"],
                    "folder": "projects/film",
                },
            )["record"],
        )
        identifier = created["id"]
        assert created["name"] == "First film"
        assert created["labels"] == ["draft"]
        assert created["revision"] == 1
        assert created["project"] == "film"
        asset = cast(
            "dict[str, object]",
            second.call(
                "records.create",
                scope="local",
                project="film",
                record={"name": "Named asset", "digest": named, "mediaType": "text/plain"},
            )["record"],
        )
        hidden = cast(
            "dict[str, object]",
            second.call(
                "records.create",
                scope="private",
                record={"name": "Private", "digest": private, "mediaType": "text/plain"},
            )["record"],
        )
        assert first.call("records.get", scope="private", id=identifier) == {"record": None}
        assert first.call(
            "records.patch", scope="private", id=identifier, revision=1, patch={"name": "no"}
        ) == {"record": None}
        assert first.call("records.delete", scope="private", id=identifier, revision=1) == {
            "deleted": False
        }
        page = first.call("records.list", scope="local", project="film", limit=1)
        assert page["records"] == [asset]
        assert page["cursor"] is not None
        assert first.call("records.list", scope="local", project="film", cursor=page["cursor"])[
            "records"
        ] == [created]
        assert first.call(
            "records.list",
            scope="local",
            project="film",
            after=[asset["modified"], asset["id"]],
        )["records"] == [created]
        assert first.call(
            "records.list", scope="local", project="film", after=[asset["modified"], "z"]
        )["records"] == [asset, created]
        assert first.call(
            "records.list",
            scope="local",
            project="film",
            after=[created["modified"], created["id"]],
        ) == {"records": [], "cursor": None}
        for position in (None, [], [True, "id"], [10**400, "id"], [1, ""], [1, 2]):
            with pytest.raises(LibraryError) as invalid_position:
                first.call("records.list", scope="local", after=position)
            assert invalid_position.value.code == "invalid"
        with pytest.raises(LibraryError) as ambiguous_position:
            first.call(
                "records.list",
                scope="local",
                project="film",
                after=[asset["modified"], asset["id"]],
                cursor=page["cursor"],
            )
        assert ambiguous_position.value.code == "invalid"
        assert first.call(
            "records.list",
            scope="local",
            project="film",
            q="FIRST",
            label="draft",
            mediaType=workflow_type,
        )["records"] == [created]
        with pytest.raises(LibraryError):
            first.call("records.list", scope="local", project="default", cursor=page["cursor"])
        assert first.call("projects.needs", id="film", includeWorkflows=True)["workflows"] == [
            {key: created[key] for key in ("scope", "id", "digest", "name")}
        ]
        assert first.call("workflows.get", scope="local", id=identifier)["project"] == "film"
        with pytest.raises(LibraryError):
            first.call(
                "workflows.record", scope="local", id=identifier, revision=0, project="default"
            )
        assert (
            first.call("workflows.record", scope="local", id=identifier, revision=0, facts=facts)[
                "facts"
            ]
            == facts
        )
        assert first.call("projects.needs", id="film")["packs"] == [{"pack": "film-pack"}]
        with closing(sqlite3.connect(tmp_path / "records.sqlite")) as database:
            database.execute(
                "UPDATE saved_records SET document=json_set(document,'$.futureField','kept') "
                "WHERE id=?",
                (identifier,),
            )
            database.commit()
        for patch in (
            {"project": "default"},
            {"id": "other"},
            {"labels": [True]},
            {"name": ""},
            {"name": "   "},
            {"labels": ["   "]},
            {"mediaType": "   "},
            {"folder": "../outside"},
            {"digest": "bad"},
        ):
            with pytest.raises(LibraryError):
                first.call("records.patch", scope="local", id=identifier, revision=1, patch=patch)
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [
                pool.submit(
                    client.call,
                    "records.patch",
                    scope="local",
                    id=identifier,
                    revision=1,
                    patch={"name": name},
                )
                for client, name in ((first, "One"), (second, "Two"))
            ]
            successful: list[dict[str, object]] = []
            failures: list[str] = []
            for future in pending:
                try:
                    successful.append(cast("dict[str, object]", future.result()["record"]))
                except LibraryError as error:
                    failures.append(error.code)
            assert len(successful) == 1
            assert failures == ["stale"]
        updated = successful[0]
        assert updated["revision"] == 2
        assert updated["futureField"] == "kept"
        assert updated["created"] == created["created"]
        assert cast(float, updated["modified"]) > cast(float, created["modified"])
        assert second.call("records.get", scope="local", id=identifier)["record"] == updated
        first.call("dependencies.put", digest=original, dependencies=[{"digest": dependency}])
        reserved = first.call("references.acquire")
        assert reserved["digests"] == [original, named, private, dependency]
        with ThreadPoolExecutor(max_workers=1) as pool:
            write = pool.submit(
                second.call,
                "records.patch",
                scope="local",
                id=identifier,
                revision=2,
                patch={"digest": replacement, "folder": ""},
            )
            try:
                with pytest.raises(TimeoutError):
                    write.result(timeout=0.1)
                assert first.call("records.get", scope="local", id=identifier)["record"] == updated
            finally:
                first.call("references.release", lease=reserved["lease"])
            updated = cast("dict[str, object]", write.result(timeout=5)["record"])
        assert updated["digest"] == replacement
        assert updated["futureField"] == "kept"
        assert "folder" not in updated
        assert first.call("workflows.read", scope="local", id=identifier)["record"] == updated
        assert first.call("workflows.get", scope="local", id=identifier)["facts"] is None
        assert first.call("projects.needs", id="film")["unknown"] == [
            {"scope": "local", "id": identifier}
        ]
        reserved = first.call("references.acquire")
        assert reserved["digests"] == [named, private, replacement]
        first.call("references.release", lease=reserved["lease"])
        with pytest.raises(LibraryError) as stale:
            second.call("records.delete", scope="local", id=identifier, revision=2)
        assert stale.value.code == "stale"
        assert second.call("records.delete", scope="local", id=identifier, revision=3) == {
            "deleted": True
        }
        assert first.call("records.get", scope="local", id=identifier) == {"record": None}
        assert first.call("projects.needs", id="film", includeWorkflows=True)["workflows"] == []
        assert first.call("records.list", scope="local", project="film")["records"] == [asset]
        reserved = first.call("references.acquire")
        assert reserved["digests"] == [named, private]
        first.call("references.release", lease=reserved["lease"])
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("records.get", scope="local", id=identifier) == {"record": None}
        assert reopened.call("records.get", scope="private", id=hidden["id"])["record"] == hidden
    assert not (tmp_path / "library.sqlite").exists()


def test_catalog_ingest_is_immutable_scoped_read_only_and_reserves_references(
    tmp_path: Path,
) -> None:
    older, newer, private, arriving = ["blake3:" + value * 32 for value in ("12", "34", "56", "78")]

    def observation(identifier: str, digest: str, created: float, name: str) -> dict[str, object]:
        return {
            "id": identifier * 32,
            "asset": {
                "digest": digest,
                "name": name,
                "size": 13,
                "mediaType": "image/png",
                "virtualPath": "images/" + name,
                "futureAsset": {"keep": True},
            },
            "originalName": name,
            "kind": "image/raster",
            "origin": {"kind": "upload"},
            "project": "film",
            "created": created,
            "futureField": True,
        }

    first_name = observation("a", older, 10.0, "First.png")
    alias = observation("b", older, 30.0, "Alias.png")
    latest = observation("c", newer, 30.0, "Newest.png")
    downloaded = dict(
        alias, origin={"kind": "download", "url": "https://example.test/picture?discard=1#part"}
    )
    cleaned_alias = dict(
        downloaded, origin={"kind": "download", "url": "https://example.test/picture"}
    )
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "assets.record" in cast("list[str]", first.hello["capabilities"])
        first.call("projects.register", id="film")
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = [
                pool.submit(client.call, "assets.record", scope="local", observation=first_name)
                for client in (first, second)
            ]
            assert sorted(cast(bool, write.result()["created"]) for write in writes) == [
                False,
                True,
            ]
        assert first.call("assets.record", scope="local", observation=downloaded) == {
            "created": True,
            "observation": cleaned_alias,
        }
        first.call("assets.record", scope="local", observation=latest)
        for scope, changed in (
            ("private", first_name),
            ("local", dict(first_name, futureField=1)),
            ("local", dict(first_name, originalName="Changed.png")),
        ):
            with pytest.raises(LibraryError) as conflict:
                second.call("assets.record", scope=scope, observation=changed)
            assert conflict.value.code == "conflict"
        for invalid in (
            dict(first_name, id="bad"),
            dict(first_name, created=True),
            dict(first_name, created=-1),
            dict(first_name, created=10**400),
            dict(first_name, originalName="../outside"),
            dict(first_name, kind="Image"),
            dict(first_name, origin={"kind": "download", "url": "file:///not-allowed"}),
            dict(first_name, origin={"kind": "upload", "url": "https://example.test"}),
            dict(first_name, asset=dict(cast(dict[str, object], first_name["asset"]), size=True)),
            dict(first_name, asset=dict(cast(dict[str, object], first_name["asset"]), size=2**63)),
            dict(
                first_name,
                asset=dict(cast(dict[str, object], first_name["asset"]), virtualPath="../outside"),
            ),
        ):
            with pytest.raises(LibraryError) as error:
                second.call("assets.record", scope="local", observation=invalid)
            assert error.value.code == "invalid"
        with pytest.raises(LibraryError) as missing:
            second.call(
                "assets.record", scope="local", observation=dict(first_name, project="absent")
            )
        assert missing.value.code == "missing"
        second.call(
            "assets.record",
            scope="private",
            observation=observation("d", private, 5.0, "Private.png"),
        )
        second.call(
            "assets.record",
            scope="local",
            observation=dict(first_name, id="e" * 32, project="default"),
        )
        with closing(sqlite3.connect(tmp_path / "records.sqlite")) as database:
            before = list(database.iterdump())
        page = first.call("assets.list", scope="local", project="film", limit=1)
        assert cast(list[dict[str, object]], page["assets"])[0]["observations"] == [latest]
        assert page["cursor"] is not None
        rest = first.call("assets.list", scope="local", project="film", cursor=page["cursor"])
        assert rest["cursor"] is None
        group = cast(list[dict[str, object]], rest["assets"])[0]
        assert group["observations"] == [first_name, cleaned_alias]
        assert group["aliases"] == ["First.png", "Alias.png"]
        assert group["asset"] == cleaned_alias["asset"]
        old_cursor = (
            base64.urlsafe_b64encode(
                json.dumps(
                    {
                        "query": {
                            "source": "assets",
                            "scope": "local",
                            "project": "film",
                            "q": "",
                            "kind": "",
                            "origin": "",
                            "since": None,
                            "until": None,
                        },
                        "after": [30, newer],
                    }
                ).encode()
            )
            .decode()
            .rstrip("=")
        )
        for unchanged in ({}, {"digest": ""}):
            assert (
                first.call(
                    "assets.list", scope="local", project="film", cursor=old_cursor, **unchanged
                )
                == rest
            )
        assert first.call("assets.list", scope="local", project="film", after=[30, newer]) == rest
        assert first.call("assets.list", scope="local", project="film", after=[30, older]) == {
            "assets": [],
            "cursor": None,
        }
        exact = first.call("assets.list", scope="local", project="film", digest=older)
        assert exact == rest
        assert first.call(
            "assets.list", scope="local", project="film", digest=older, q="Newest"
        ) == {"assets": [], "cursor": None}
        assert first.call("assets.list", scope="local", project="film", digest=private) == {
            "assets": [],
            "cursor": None,
        }
        for changed in (
            {"digest": "bad"},
            {"digest": None},
            {"digest": older, "cursor": page["cursor"]},
            {"after": [30, newer], "cursor": page["cursor"]},
            {"after": [True, older]},
            {"after": None},
        ):
            with pytest.raises(LibraryError) as invalid_query:
                first.call("assets.list", scope="local", project="film", **changed)
            assert invalid_query.value.code == "invalid"
        filtered = first.call(
            "assets.list",
            scope="local",
            project="film",
            q="FIRST",
            origin="upload",
            since=10,
            until=10,
        )
        assert cast(list[dict[str, object]], filtered["assets"])[0]["observations"] == [
            first_name,
            cleaned_alias,
        ]
        assert (
            len(
                cast(
                    list[object],
                    first.call("assets.list", scope="private", project="film")["assets"],
                )
            )
            == 1
        )
        assert len(cast(list[object], first.call("assets.list", scope="local")["assets"])) == 1
        with pytest.raises(LibraryError):
            first.call("assets.list", scope="private", project="film", cursor=page["cursor"])
        with closing(sqlite3.connect(tmp_path / "records.sqlite")) as database:
            assert list(database.iterdump()) == before
        held = first.call("references.acquire")
        assert held["digests"] == [older, newer, private]
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                second.call,
                "assets.record",
                scope="private",
                observation=observation("f", arriving, 1.0, "Arriving.png"),
            )
            try:
                with pytest.raises(TimeoutError):
                    pending.result(timeout=0.1)
            finally:
                first.call("references.release", lease=held["lease"])
            assert pending.result(timeout=5)["created"] is True
        held = first.call("references.acquire")
        assert held["digests"] == [older, newer, private, arriving]
        first.call("references.release", lease=held["lease"])
        assert first.call("records.list", scope="local")["records"] == []
    with LibraryClient(tmp_path) as reopened:
        assert cast(
            list[dict[str, object]],
            reopened.call("assets.list", scope="local", project="film", q="First")["assets"],
        )[0]["observations"] == [first_name, cleaned_alias]
    assert not (tmp_path / "library.sqlite").exists()


def test_media_grants_keep_exact_scope_immutable_facts_and_reference_barriers(
    tmp_path: Path,
) -> None:
    image, latent, later = ["blake3:" + value * 32 for value in ("12", "34", "56")]
    grant = {
        "digest": image,
        "kind": "media/image",
        "mediaType": "image/png",
        "extension": "png",
        "byteSize": 73,
        "futureField": {"keep": True},
    }
    stored = dict(grant, scope="local")
    latent_grant = {
        "digest": latent,
        "kind": "data/latent",
        "mediaType": "application/x-comfy-latent",
        "extension": "latent",
        "byteSize": 109,
    }
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "grants" in cast("list[str]", first.hello["capabilities"])
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = [
                pool.submit(client.call, "grants.put", scope="local", grant=grant)
                for client in (first, second)
            ]
            assert sorted(cast(bool, write.result()["created"]) for write in writes) == [
                False,
                True,
            ]
        assert first.call("grants.get", scope="local", digest=image, kind="media/image") == {
            "grant": stored
        }
        assert first.call("grants.get", scope="private", digest=image, kind="media/image") == {
            "grant": None
        }
        assert first.call("grants.get", scope="local", digest=image, kind="media/audio") == {
            "grant": None
        }
        for changes in (
            {"byteSize": 74},
            {"mediaType": "image/jpeg", "extension": "jpg"},
            {"futureField": {"keep": 1}},
        ):
            with pytest.raises(LibraryError) as conflict:
                first.call("grants.put", scope="local", grant=dict(grant, **changes))
            assert conflict.value.code == "conflict"
        for changes in (
            {"digest": "bad"},
            {"kind": "Image"},
            {"scope": "private"},
            {"mediaType": "image/jpeg"},
            {"byteSize": True},
            {"byteSize": 0},
            {"byteSize": 2**63},
        ):
            with pytest.raises(LibraryError) as invalid:
                first.call("grants.put", scope="local", grant=dict(grant, **changes))
            assert invalid.value.code == "invalid"
        assert second.call("grants.put", scope="private", grant=latent_grant)["created"] is True
        assert first.call("assets.list", scope="local")["assets"] == []
        first.call("dependencies.put", digest=latent, dependencies=[{"digest": later}])
        held = first.call("references.acquire")
        assert held["digests"] == [image, latent, later]
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(second.call, "grants.put", scope="private", grant=grant)
            try:
                with pytest.raises(TimeoutError):
                    pending.result(timeout=0.1)
                assert (
                    first.call("grants.get", scope="local", digest=image, kind="media/image")[
                        "grant"
                    ]
                    == stored
                )
            finally:
                first.call("references.release", lease=held["lease"])
            assert pending.result(timeout=5)["created"] is True
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("grants.get", scope="local", digest=image, kind="media/image") == {
            "grant": stored
        }
        assert reopened.call("grants.get", scope="private", digest=latent, kind="data/latent") == {
            "grant": dict(latent_grant, scope="private")
        }
    assert not (tmp_path / "library.sqlite").exists()


def test_result_publications_keep_engine_scope_immutable_retries_and_reference_roots(
    tmp_path: Path,
) -> None:
    first_id, second_id, token = "12" * 16, "34" * 16, "56" * 16
    source, other, derived, child, later, document = [
        "blake3:" + value * 32 for value in ("12", "34", "56", "78", "9a", "bc")
    ]
    offer: dict[str, object] = {
        "token": token,
        "jobRef": "run-first",
        "attemptId": 2,
        "nodeId": "node-first",
        "outputId": "image",
        "publication": 3,
        "digests": [source],
        "complete": True,
        "futureField": {"keep": True},
    }
    rendition = {"documentDigest": document, "digests": [derived], "futureField": {"keep": True}}
    with (
        LibraryClient(tmp_path) as first,
        LibraryClient(tmp_path) as second,
        LibraryClient(tmp_path) as collector,
    ):
        assert {"results.offers", "results.renditions"} <= set(
            cast("list[str]", first.hello["capabilities"])
        )
        with pytest.raises(LibraryError) as unattached:
            first.call("results.offers.put", scope="local", offer=offer)
        assert unattached.value.code == "invalid"
        for client, identifier in ((first, first_id), (second, second_id)):
            client.call("references.engine.attach", engine=identifier)
            client.call("references.engine.patch", revision=1, patch={"complete": True})
        stored = dict(offer, scope="local", engine=first_id)
        assert first.call("results.offers.put", scope="local", offer=offer) == {
            "offer": stored,
            "created": True,
        }
        assert first.call(
            "results.offers.put", scope="local", offer=dict(offer, digests=[source, source])
        ) == {
            "offer": stored,
            "created": False,
        }
        assert second.call("results.offers.get", scope="local", token=token) == {"offer": None}
        assert first.call("results.offers.get", scope="private", token=token) == {"offer": None}
        for fields in ({"digests": [other]}, {"futureField": {"keep": 1}}):
            with pytest.raises(LibraryError) as conflict:
                first.call("results.offers.put", scope="local", offer=dict(offer, **fields))
            assert conflict.value.code == "conflict"
        with pytest.raises(LibraryError) as reassigned:
            first.call("results.offers.put", scope="private", offer=offer)
        assert reassigned.value.code == "conflict"
        for fields in (
            {"engine": second_id},
            {"scope": "private"},
            {"token": "invalid"},
            {"attemptId": True},
            {"publication": 0},
            {"digests": ["bad"]},
            {"complete": 1},
            {"artifact": {}},
            {"outputId": " "},
        ):
            with pytest.raises(LibraryError) as invalid:
                first.call("results.offers.put", scope="local", offer=dict(offer, **fields))
            assert invalid.value.code == "invalid"
        assert first.call("results.offers.get", scope="local", token=token) == {"offer": stored}
        assert second.call(
            "results.renditions.put",
            scope="local",
            token=token,
            cacheKey="view",
            rendition=rendition,
        ) == {"rendition": None, "created": False}
        second_offer = dict(offer, jobRef="run-second", digests=[other])
        del second_offer["outputId"]
        second_offer["artifact"] = {
            "nodeId": "node-first",
            "digest": other,
            "index": 0,
            "futureField": True,
        }
        second.call("results.offers.put", scope="private", offer=second_offer)
        for scope in ("local", "private"):
            assert second.call(
                "results.renditions.get", scope=scope, token=token, cacheKey="view"
            ) == {"rendition": None}
        arguments = {"scope": "local", "token": token, "cacheKey": "view"}
        assert first.call("results.renditions.put", **arguments, rendition=rendition) == {
            "rendition": rendition,
            "created": True,
        }
        assert first.call("results.renditions.put", **arguments, rendition=rendition) == {
            "rendition": rendition,
            "created": False,
        }
        assert second.call("results.renditions.get", **arguments) == {"rendition": None}
        assert first.call("results.renditions.get", **dict(arguments, scope="private")) == {
            "rendition": None
        }
        for fields in ({"digests": [later]}, {"futureField": {"keep": 1}}):
            with pytest.raises(LibraryError) as conflict:
                first.call(
                    "results.renditions.put", **arguments, rendition=dict(rendition, **fields)
                )
            assert conflict.value.code == "conflict"
        first.call("dependencies.put", digest=derived, dependencies=[{"digest": child}])
        reserved = collector.call("references.acquire")
        assert reserved["digests"] == [source, other, derived, child]
        with closing(sqlite3.connect(tmp_path / "records.sqlite", timeout=0)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.rollback()
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = [
                pool.submit(
                    first.call,
                    "results.renditions.put",
                    scope="local",
                    token=token,
                    cacheKey="next",
                    rendition=dict(rendition, digests=[later]),
                ),
                pool.submit(
                    second.call,
                    "results.offers.put",
                    scope="private",
                    offer=dict(second_offer, token="78" * 16, digests=[later]),
                ),
            ]
            try:
                for write in pending:
                    with pytest.raises(TimeoutError):
                        write.result(timeout=0.1)
                assert collector.call("projects.get", id="default")["project"] is not None
            finally:
                collector.call("references.release", lease=reserved["lease"])
            assert all(write.result(timeout=5)["created"] is True for write in pending)
        os.kill(first.pid, signal.SIGTERM)
        first.close()
        with LibraryClient(tmp_path) as restarted:
            manifest = cast(
                "dict[str, object]",
                restarted.call("references.engine.attach", engine=first_id)["manifest"],
            )
            assert restarted.call("results.offers.get", scope="local", token=token) == {
                "offer": stored
            }
            assert restarted.call("results.renditions.get", **arguments) == {"rendition": rendition}
            assert second.call("results.offers.get", scope="private", token=token)["offer"] == dict(
                second_offer, scope="private", engine=second_id
            )
            restarted.call(
                "references.engine.patch", revision=manifest["revision"], patch={"complete": True}
            )
            reserved = collector.call("references.acquire")
            assert reserved["digests"] == [source, other, derived, child, later]
            collector.call("references.release", lease=reserved["lease"])
            incomplete = dict(offer, token="ab" * 16, complete=False)
            restarted.call("results.offers.put", scope="local", offer=incomplete)
            reserved = collector.call("references.acquire")
            assert reserved["digests"] == [source, other, derived, child, later]
            collector.call("references.release", lease=reserved["lease"])
    assert not (tmp_path / "library.sqlite").exists()


@pytest.mark.parametrize("state", ["completed", "failed", "cancelled"])
def test_terminal_results_seal_exact_engine_scoped_publications(tmp_path: Path, state: str) -> None:
    first_id, second_id = "12" * 16, "34" * 16
    tokens = [value * 16 for value in ("12", "34", "56", "78")]
    digest = "blake3:" + "9a" * 32
    output: dict[str, object] = {
        "token": tokens[0],
        "jobRef": "run",
        "attemptId": 2,
        "nodeId": "node",
        "outputId": "image",
        "publication": 3,
        "digests": [digest],
        "complete": True,
        "futureField": {"kept": True},
    }
    artifact = dict(output, token=tokens[1], artifact={"index": 0, "futureField": True})
    del artifact["outputId"]
    identity = {"workflow": "saved", "futureIdentity": {"kept": True}}
    arguments: dict[str, object] = {
        "scope": "private",
        "jobRef": "run",
        "attemptId": 2,
        "tokens": tokens[:2],
        "state": state,
        "identity": identity,
        "artifactsComplete": True,
    }
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "results.terminal" in cast("list[str]", first.hello["capabilities"])
        for helper, engine in ((first, first_id), (second, second_id)):
            helper.call("references.engine.attach", engine=engine)
            helper.call("references.engine.patch", revision=1, patch={"complete": True})
        first.call("results.offers.put", scope="private", offer=output)
        first.call("results.offers.put", scope="private", offer=artifact)
        first.call("results.offers.put", scope="private", offer=dict(output, token=tokens[2]))
        malformed = (
            {"tokens": [tokens[0], tokens[2]]},
            {"tokens": [tokens[0], tokens[0]]},
            {"tokens": [tokens[3]]},
            {"tokens": ["not-a-token"]},
            {"tokens": "not-a-list"},
            {"attemptId": 3},
            {"jobRef": "another-run"},
            {"attemptId": True},
            {"state": "running"},
            {"artifactsComplete": False},
            {"artifactsComplete": 1},
            {"identity": []},
            {"engine": second_id},
            {"scope": "other"},
        )
        for changed in malformed:
            with pytest.raises(LibraryError):
                first.call("results.terminal.put", **dict(arguments, **changed))
            assert first.call("results.terminal.get", scope="private", jobRef="run") == {
                "result": None
            }
        expected = {
            "engine": first_id,
            "scope": "private",
            "jobRef": "run",
            "attemptId": 2,
            "state": state,
            "identity": identity,
            "resultOffers": {"node": {"image": dict(output, engine=first_id, scope="private")}},
            "artifacts": [dict(artifact, engine=first_id, scope="private")],
            "complete": state == "completed",
        }
        assert first.call("results.terminal.put", **arguments) == {
            "result": expected,
            "created": True,
        }
        assert first.call("results.terminal.put", **arguments) == {
            "result": expected,
            "created": False,
        }
        for changed in (
            {"identity": {"workflow": "different"}},
            {"identity": {"workflow": "saved", "futureIdentity": {"kept": 1}}},
            {"tokens": [tokens[0]]},
        ):
            with pytest.raises(LibraryError) as sealed:
                first.call("results.terminal.put", **dict(arguments, **changed))
            assert sealed.value.code == "conflict"
        assert second.call("results.terminal.get", scope="private", jobRef="run") == {
            "result": None
        }
        assert first.call("results.terminal.get", scope="other", jobRef="run") == {"result": None}
        # Publishing a later offer cannot change an already sealed terminal result.
        first.call(
            "results.offers.put",
            scope="private",
            offer=dict(output, token=tokens[3], publication=4),
        )
        assert (
            first.call("results.terminal.get", scope="private", jobRef="run")["result"] == expected
        )
        with pytest.raises(LibraryError):
            second.call("results.terminal.put", **arguments)
        second.call("results.offers.put", scope="private", offer=dict(output, digests=[]))
        other_arguments = dict(arguments, tokens=[tokens[0]], artifactsComplete=False)
        other = cast(
            "dict[str, object]", second.call("results.terminal.put", **other_arguments)["result"]
        )
        assert other["engine"] == second_id and other["complete"] is False
        assert other["artifacts"] is None
        held = first.call("references.acquire")
        assert held["digests"] == [digest]
        with closing(sqlite3.connect(tmp_path / "records.sqlite", timeout=0)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.rollback()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(second.call, "results.terminal.put", **other_arguments)
            try:
                with pytest.raises(TimeoutError):
                    pending.result(timeout=0.1)
                assert (
                    first.call("results.terminal.get", scope="private", jobRef="run")["result"]
                    == expected
                )
            finally:
                first.call("references.release", lease=held["lease"])
            assert pending.result(timeout=5)["created"] is False
        ordered_tokens = [value * 16 for value in ("a0", "a1", "a2", "a3")]
        for token, index in zip(ordered_tokens, (1, True, 0, 1), strict=True):
            first.call(
                "results.offers.put",
                scope="private",
                offer=dict(artifact, token=token, jobRef="ordered", artifact={"index": index}),
            )
        ordered_args = dict(arguments, jobRef="ordered")
        for selection in ([ordered_tokens[0]], [ordered_tokens[1]], ordered_tokens[2:][::-1]):
            with pytest.raises(LibraryError) as ambiguous:
                first.call("results.terminal.put", **dict(ordered_args, tokens=selection))
            assert ambiguous.value.code == "invalid"
        ordered = cast(
            "dict[str, object]",
            first.call("results.terminal.put", **dict(ordered_args, tokens=ordered_tokens[2:]))[
                "result"
            ],
        )
        assert ordered["complete"] is (state == "completed")
        assert [
            item["token"] for item in cast("list[dict[str, object]]", ordered["artifacts"])
        ] == ordered_tokens[2:]
        first.call(
            "results.offers.put",
            scope="private",
            offer=dict(output, token="b0" * 16, jobRef="incomplete", complete=False),
        )
        incomplete = cast(
            "dict[str, object]",
            first.call(
                "results.terminal.put",
                **dict(arguments, jobRef="incomplete", tokens=["b0" * 16]),
            )["result"],
        )
        assert incomplete["complete"] is False
    with LibraryClient(tmp_path) as restarted:
        restarted.call("references.engine.attach", engine=first_id)
        assert (
            restarted.call("results.terminal.get", scope="private", jobRef="run")["result"]
            == expected
        )
    assert not (tmp_path / "library.sqlite").exists()


def test_project_folder_preferences_are_shared_patched_and_preserve_extensions(
    tmp_path: Path,
) -> None:
    from dinkster_assets import MountsError

    from dinkster.project_folders import HiddenModelPreference, ProjectFolders

    available = ("input", "output")
    identity = "blake3:" + "ab" * 32
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "folders.projects" in cast("list[str]", first.hello["capabilities"])
        assert first.call("folders.projects.get") == {"folders": {"revision": 0, "values": {}}}
        start = first.call("changes")["cursor"]
        left = ProjectFolders(first)
        right = ProjectFolders(second)
        left.initialize(available)
        assert right.ordered("alpha", available) == available
        right.update("alpha", ["output", "input"], available=available, output="output")
        assert left.ordered("alpha", available) == ("output", "input")
        assert left.output("alpha", None) == "output"
        left.update("beta", ["input"], available=available, output=None)
        raw = cast("dict[str, object]", second.call("folders.projects.get")["folders"])
        values = cast("dict[str, object]", raw["values"])
        assert values["outputs"] == {"alpha": "output", "beta": None}
        hidden = {
            "name": "old",
            "kind": "model/lora",
            "identities": [identity],
            "extension": {"nullable": None, "keep": [True, 1]},
        }
        duplicate = {**hidden, "extension": {"keep": "second occurrence"}}
        second.call(
            "folders.projects.patch",
            revision=raw["revision"],
            patch={"future": {"keep": True}, "hiddenModels": {"alpha": [hidden, duplicate]}},
        )
        assert left.hidden_models("alpha") == (identity,)
        other = HiddenModelPreference("other", "model/vae", ("blake3:" + "cd" * 32,))
        left.set_model_hidden("alpha", other, True)
        assert right.hidden_models("alpha") == (identity, *other.identities)
        raw = cast("dict[str, object]", first.call("folders.projects.get")["folders"])
        values = cast("dict[str, object]", raw["values"])
        assert values["future"] == {"keep": True}
        assert values["hiddenModels"] == {"alpha": [hidden, duplicate, other.to_wire()]}
        before = first.call("changes")
        with pytest.raises(MountsError):
            right.update("alpha", ["input"], available=available, output="output")
        with pytest.raises(MountsError):
            right.update("alpha", ["input"], available=available, output=None, required=("output",))
        with pytest.raises(MountsError):
            right.update("alpha", ["input"], available=available, output=None, groups=(available,))
        assert first.call("changes") == before
        held = first.call("references.acquire")
        try:
            right.register("output", project="gamma", shared=False)
        finally:
            first.call("references.release", lease=held["lease"])
        assert left.output("alpha", "input") == "input"
        assert left.output_projects("output") == ()
        assert left.ordered("gamma", available) == ("output", "input")
        assert left.ordered("beta", available) == ("input",)
        raw = cast("dict[str, object]", first.call("folders.projects.get")["folders"])
        before = first.call("changes")
        for arguments, code in (
            ({"revision": False, "patch": {"future": False}}, "stale"),
            (
                {
                    "revision": raw["revision"],
                    "patch": {"future": {"lost": True}},
                    "remove": [["future", "keep", "bad"]],
                },
                "invalid",
            ),
        ):
            with pytest.raises(LibraryError) as error:
                second.call("folders.projects.patch", **arguments)
            assert error.value.code == code
            assert second.call("folders.projects.get")["folders"] == raw
            assert first.call("changes") == before
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = [
                pool.submit(
                    client.call,
                    "folders.projects.patch",
                    revision=raw["revision"],
                    patch={"race": value},
                )
                for client, value in ((first, "first"), (second, "second"))
            ]
            successes = 0
            for write in writes:
                try:
                    write.result()
                    successes += 1
                except LibraryError as error:
                    assert error.code == "stale"
            assert successes == 1
        expected = second.call("folders.projects.get")
        events = cast("list[dict[str, object]]", first.call("changes", cursor=start)["items"])
        folder_events = [event for event in events if event["kind"] == "folders"]
        assert len(folder_events) == 7
        assert [event["revision"] for event in folder_events] == list(range(1, 8))
        assert all(
            json.loads(cast(str, event["id"])) == ["folders", "projects"] for event in folder_events
        )
        assert first.call("settings.get", pack="projects")["settings"] == {
            "pack": "projects",
            "revision": 0,
            "values": {},
        }
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("folders.projects.get") == expected
        folders = ProjectFolders(reopened)
        assert folders.hidden_models("alpha") == (identity, *other.identities)
        assert folders.output("beta", "output") is None
        folders.initialize(available)
        assert folders.ordered("alpha", available) == ("input",)
        folders.set_model_hidden(
            "alpha", HiddenModelPreference("old", "model/lora", (identity,)), False
        )
        assert folders.hidden_models("alpha") == other.identities
        raw = cast("dict[str, object]", reopened.call("folders.projects.get")["folders"])
        values = cast("dict[str, object]", raw["values"])
        assert values["hiddenModels"] == {"alpha": [other.to_wire()]}
    with LibraryClient(tmp_path / "other-library") as separate:
        folders = ProjectFolders(separate)
        assert folders.ordered("alpha", available) == ()
        assert folders.output("alpha", "output") == "output"
        assert folders.hidden_models("alpha") == ()
    assert not (tmp_path / "project-folders.json").exists()
    assert not (tmp_path / "library.sqlite").exists()


def test_concurrent_folder_initialization_converges_but_user_edits_remain_strict(
    tmp_path: Path,
) -> None:
    from dinkster_assets import MountsError

    from dinkster.project_folders import ProjectFolders

    class ConcurrentClient(LibraryClient):
        gate: Barrier | None = None

        def call(self, operation: str, **arguments: object) -> dict[str, object]:
            if operation == "folders.projects.patch" and self.gate is not None:
                gate, self.gate = self.gate, None
                gate.wait(timeout=10)
            return super().call(operation, **arguments)

    available = ("input", "output", "extra-left", "extra-right")
    with ConcurrentClient(tmp_path) as first, ConcurrentClient(tmp_path) as second:
        left, right = ProjectFolders(first), ProjectFolders(second)
        first.gate = second.gate = Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(store.initialize, ("input", "output")) for store in (left, right)
            ]
            for future in futures:
                future.result()
        left.update("alpha", ["input"], available=available, output=None)
        first.gate = second.gate = Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(store.initialize, available, shared_defaults=(extra,))
                for store, extra in ((left, "extra-left"), (right, "extra-right"))
            ]
            for future in futures:
                future.result()
        assert set(left.ordered("alpha", available)) == {"input", "extra-left", "extra-right"}
        assert left.output("alpha", "output") is None
        assert set(right.ordered("other", available)) == set(available)
        first.gate = second.gate = Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(store.update, project, ["input"], available=available, output=None)
                for store, project in ((left, "left"), (right, "right"))
            ]
            accepted = refused = 0
            for future in futures:
                try:
                    future.result()
                    accepted += 1
                except MountsError as error:
                    assert isinstance(error.__cause__, LibraryError)
                    assert error.__cause__.code == "stale"
                    refused += 1
            assert (accepted, refused) == (1, 1)
        events = cast("list[dict[str, object]]", first.call("changes")["items"])
        assert [item["revision"] for item in events if item["kind"] == "folders"] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    "kind,legacy",
    [
        ("projects", "library.sqlite"),
        ("projects", "project-folders.json"),
        ("grants", "library.sqlite"),
        ("grants", "mounts.toml"),
    ],
)
def test_folder_helper_refuses_legacy_without_touching_it(
    tmp_path: Path, kind: str, legacy: str
) -> None:
    from dinkster_assets import MountConfiguration, MountsError

    from dinkster.project_folders import ProjectFolders

    original = b"legacy folders must not be overwritten"
    with LibraryClient(tmp_path) as helper:
        path = tmp_path / legacy
        path.write_bytes(original)
        for operation, arguments in (
            (f"folders.{kind}.get", {}),
            (f"folders.{kind}.patch", {"revision": 0, "patch": {}}),
        ):
            with pytest.raises(LibraryError) as error:
                helper.call(operation, **arguments)
            assert error.value.code == "migration"
        with pytest.raises(MountsError):
            if kind == "projects":
                ProjectFolders(helper)
            else:
                MountConfiguration.load(helper)
        assert path.read_bytes() == original


def test_filesystem_grant_configuration_preserves_extensions_and_refuses_stale_edits(
    tmp_path: Path,
) -> None:
    from dinkster_assets import MountConfiguration, MountDef, MountsError, parse_mounts

    first_mount = MountDef("input", tmp_path / "missing", priority=-3, kind="model/lora")
    output = MountDef("output", tmp_path / "output", "readwrite", priority=9)
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "folders.grants" in cast("list[str]", first.hello["capabilities"])
        empty = MountConfiguration.load(first)
        assert (empty.mounts, empty.output_mount, empty.revision) == ((), None, 0)
        saved = empty.save((first_mount, output), output_mount="output")
        assert (saved.mounts, saved.output_mount, saved.revision) == (
            (first_mount, output),
            "output",
            1,
        )
        assert MountConfiguration.load(second) == saved
        second.call(
            "folders.grants.patch",
            revision=1,
            patch={
                "future": {"keep": True},
                "mounts": {"input": {"future": [1, False]}, "output": {"future": "gone"}},
                "settings": {"future": {"nullable": None}},
            },
        )
        baseline = first.call("changes")
        changed = MountDef("input", first_mount.path, "readwrite", priority=0)
        with pytest.raises(MountsError, match="changed"):
            saved.save((changed,))
        assert first.call("changes") == baseline
        current = MountConfiguration.load(first)
        for mounts, selected in (
            ((first_mount,), "input"),
            ((first_mount,), "missing"),
            ((first_mount, first_mount), None),
            ((first_mount, MountDef("alias", first_mount.path)), None),
        ):
            with pytest.raises(MountsError):
                current.save(mounts, output_mount=selected)
            assert first.call("changes") == baseline
        held = first.call("references.acquire")
        try:
            current = MountConfiguration.load(second).save((changed,))
        finally:
            first.call("references.release", lease=held["lease"])
        assert (current.mounts, current.output_mount, current.revision) == ((changed,), None, 3)
        raw = cast("dict[str, object]", first.call("folders.grants.get")["folders"])
        assert raw["values"] == {
            "future": {"keep": True},
            "mounts": {
                "input": {
                    "path": str(first_mount.path),
                    "mode": "readwrite",
                    "priority": 0,
                    "kind": "",
                    "future": [1, False],
                }
            },
            "settings": {"output-mount": None, "future": {"nullable": None}},
        }
        assert first.call("folders.projects.get") == {"folders": {"revision": 0, "values": {}}}
        assert first.call("settings.get", environment="grants")["settings"] == {
            "environment": "grants",
            "revision": 0,
            "values": {},
        }
        with pytest.raises(MountsError, match="unknown keys"):
            parse_mounts('[mounts.input]\npath="folder"\nfuture=true\n')
        latest = MountConfiguration.load(first)
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = [
                pool.submit(config.save, (MountDef("winner", tmp_path / name),))
                for config, name in ((latest, "first"), (MountConfiguration.load(second), "second"))
            ]
            winners: list[MountConfiguration] = []
            for write in writes:
                try:
                    winners.append(write.result())
                except MountsError as error:
                    assert "changed" in str(error)
            assert len(winners) == 1
        expected = MountConfiguration.load(first)
        assert expected == winners[0]
        events = cast("list[dict[str, object]]", first.call("changes")["items"])
        grants = [
            event
            for event in events
            if event["kind"] == "folders"
            and json.loads(cast(str, event["id"])) == ["folders", "grants"]
        ]
        assert [event["revision"] for event in grants] == [1, 2, 3, 4]
    with LibraryClient(tmp_path) as reopened:
        assert MountConfiguration.load(reopened) == expected
        raw = cast("dict[str, object]", reopened.call("folders.grants.get")["folders"])
        values = cast("dict[str, object]", raw["values"])
        assert "input" not in cast("dict[str, object]", values["mounts"])
        assert values["future"] == {"keep": True}
        assert values["settings"] == {"output-mount": None, "future": {"nullable": None}}
    assert not first_mount.path.exists()
    assert not output.path.exists()
    assert not (tmp_path / "mounts.toml").exists()


def test_folder_transactions_publish_both_records_or_neither(tmp_path: Path) -> None:
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "folders.transactions" in cast("list[str]", first.hello["capabilities"])
        assert first.call("folders.get") == {
            "grants": {"revision": 0, "values": {}},
            "projects": {"revision": 0, "values": {}},
        }
        first.call(
            "folders.patch",
            grants={"revision": 0, "patch": {"future": True, "mounts": {"input": {"path": "a"}}}},
            projects={"revision": 0, "patch": {"future": {"keep": 1}, "shared": ["input"]}},
        )
        second.call("folders.projects.patch", revision=1, patch={"outputs": {"film": None}})
        baseline, events = first.call("folders.get"), first.call("changes")
        for changes in (
            {"grants": {"revision": 1, "patch": {"future": False}}, "projects": {"revision": 1}},
            {"grants": {"revision": 0}, "projects": {"revision": 2, "patch": {"future": False}}},
            {"grants": {"revision": 1}, "projects": {"revision": 2, "remove": [["shared", "x"]]}},
            {"grants": {"revision": 1}, "projects": {"revision": 2, "patch": []}},
            {"grants": {"revision": 1}, "projects": {"revision": 2, "pack": "not-allowed"}},
            {"grants": {"revision": 1}, "projects": None},
            {"grants": {"revision": 1}},
            {"grants": {"revision": 1}, "projects": {"revision": 2}, "extra": {}},
        ):
            with pytest.raises(LibraryError) as refused:
                first.call("folders.patch", **changes)
            assert refused.value.code in ("stale", "invalid")
            assert second.call("folders.get") == baseline
            assert second.call("changes") == events
        with pytest.raises(LibraryError):
            first.call("folders.get", projects={})
        held = first.call("references.acquire")
        try:
            updated = second.call(
                "folders.patch",
                grants={
                    "revision": 1,
                    "patch": {"mounts": {"output": {"path": "b", "mode": "readwrite"}}},
                    "remove": [["mounts", "input"]],
                },
                projects={"revision": 2, "patch": {"shared": ["output"]}},
            )
        finally:
            first.call("references.release", lease=held["lease"])
        assert updated == {
            "grants": {
                "revision": 2,
                "values": {
                    "future": True,
                    "mounts": {"output": {"path": "b", "mode": "readwrite"}},
                },
            },
            "projects": {
                "revision": 3,
                "values": {"future": {"keep": 1}, "shared": ["output"], "outputs": {"film": None}},
            },
        }
        for name in ("grants", "projects"):
            assert first.call(f"folders.{name}.get")["folders"] == updated[name]
        assert first.call("settings.get", environment="folders")["settings"] == {
            "environment": "folders",
            "revision": 0,
            "values": {},
        }
        baseline_events = cast("list[dict[str, object]]", first.call("changes")["items"])
        assert [
            (json.loads(cast(str, item["id"])), item["revision"])
            for item in baseline_events
            if item["kind"] == "folders"
        ] == [
            (["folders", "grants"], 1),
            (["folders", "projects"], 1),
            (["folders", "projects"], 2),
            (["folders", "grants"], 2),
            (["folders", "projects"], 3),
        ]
        for legacy in ("library.sqlite", "mounts.toml", "project-folders.json"):
            path = tmp_path / legacy
            original = b"legacy folder records"
            path.write_bytes(original)
            try:
                for operation, arguments in (
                    ("folders.get", {}),
                    ("folders.patch", {"grants": {"revision": 2}, "projects": {"revision": 3}}),
                ):
                    with pytest.raises(LibraryError) as refused:
                        first.call(operation, **arguments)
                    assert refused.value.code == "migration"
                assert path.read_bytes() == original
            finally:
                path.unlink()
            assert second.call("folders.get") == updated
            assert second.call("changes")["items"] == baseline_events

        def publish() -> None:
            for sequence in range(1, 31):
                first.call(
                    "folders.patch",
                    grants={"revision": sequence + 1, "patch": {"pair": sequence}},
                    projects={"revision": sequence + 2, "patch": {"pair": sequence}},
                )

        def observe() -> None:
            for _ in range(60):
                state = second.call("folders.get")
                grants = cast("dict[str, object]", state["grants"])
                projects = cast("dict[str, object]", state["projects"])
                assert cast("dict[str, object]", grants["values"]).get("pair") == cast(
                    "dict[str, object]", projects["values"]
                ).get("pair")
                assert cast(int, projects["revision"]) == cast(int, grants["revision"]) + 1

        with ThreadPoolExecutor(max_workers=2) as pool:
            writer, reader = pool.submit(publish), pool.submit(observe)
            writer.result()
            reader.result()
        expected = second.call("folders.get")
        grants = cast("dict[str, object]", expected["grants"])
        projects = cast("dict[str, object]", expected["projects"])
        assert (grants["revision"], projects["revision"]) == (32, 33)
        assert cast("dict[str, object]", grants["values"])["pair"] == 30
        assert cast("dict[str, object]", projects["values"])["pair"] == 30
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("folders.get") == expected


def test_settings_preserve_unknown_fields_and_reject_concurrent_stale_writes(
    tmp_path: Path,
) -> None:
    key = {"environment": "stable-environment"}
    initial = {
        "logging": {"level": "info", "overrides": {"engine": "warning"}, "future": [1, False]},
        "features": {"future": {"enabled": True}},
        "future": {"nullable": None, "revision": "user value"},
    }
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "settings" in cast("list[str]", first.hello["capabilities"])
        baseline = first.call("changes")
        assert first.call("settings.get", **key) == {
            "settings": {**key, "revision": 0, "values": {}}
        }
        created = first.call("settings.patch", **key, revision=0, patch=initial)
        assert created == {"settings": {**key, "revision": 1, "values": initial}}
        assert second.call("settings.get", **key) == created
        assert second.call("settings.get", environment="other") == {
            "settings": {"environment": "other", "revision": 0, "values": {}}
        }
        assert first.call("settings.get", pack="stable-environment") == {
            "settings": {"pack": "stable-environment", "revision": 0, "values": {}}
        }
        for arguments in (
            {"environment": "stable-environment", "pack": "pack"},
            {},
            {"environment": ""},
            {"pack": None},
        ):
            with pytest.raises(LibraryError) as invalid:
                first.call("settings.get", **arguments)
            assert invalid.value.code == "invalid"
        for arguments in (
            {"revision": True, "patch": {"logging": {"level": "debug"}}},
            {"revision": 0, "patch": {"logging": {"level": "debug"}}},
        ):
            with pytest.raises(LibraryError) as stale:
                second.call("settings.patch", **key, **arguments)
            assert stale.value.code == "stale"
        for arguments in (
            {"patch": {"logging": {"level": "debug"}}, "remove": [["logging", "level", "bad"]]},
            {"remove": [[]]},
            {"remove": [[False]]},
            {"remove": "logging"},
            {"patch": []},
            {"values": {}},
        ):
            with pytest.raises(LibraryError) as invalid:
                first.call("settings.patch", **key, revision=1, **arguments)
            assert invalid.value.code == "invalid"
            assert second.call("settings.get", **key) == created
        held = first.call("references.acquire")
        try:
            modified = second.call(
                "settings.patch",
                **key,
                revision=1,
                patch={"logging": {"level": "debug"}, "future": {"new": 0}},
                remove=[["logging", "overrides", "engine"]],
            )
        finally:
            first.call("references.release", lease=held["lease"])
        expected = {
            "logging": {"level": "debug", "overrides": {}, "future": [1, False]},
            "features": {"future": {"enabled": True}},
            "future": {"nullable": None, "revision": "user value", "new": 0},
        }
        assert modified == {"settings": {**key, "revision": 2, "values": expected}}
        pack = second.call(
            "settings.patch",
            pack="pack-one",
            revision=0,
            patch={"flag": False, "future": {"keep": "yes"}},
        )
        assert pack == {
            "settings": {
                "pack": "pack-one",
                "revision": 1,
                "values": {"flag": False, "future": {"keep": "yes"}},
            }
        }
        pack = first.call("settings.patch", pack="pack-one", revision=1, patch={"flag": True})
        assert cast("dict[str, object]", pack["settings"])["values"] == {
            "flag": True,
            "future": {"keep": "yes"},
        }
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = {
                pool.submit(
                    client.call, "settings.patch", **key, revision=2, patch={"race": value}
                ): value
                for client, value in ((first, "first"), (second, "second"))
            }
            winners: list[str] = []
            for future, value in writes.items():
                try:
                    result = future.result()
                    assert result == {
                        "settings": {**key, "revision": 3, "values": {**expected, "race": value}}
                    }
                    winners.append(value)
                except LibraryError as stale:
                    assert stale.code == "stale"
        assert len(winners) == 1
        expected["race"] = winners[0]
        changes = first.call("changes", cursor=baseline["cursor"])
        events = [
            item
            for item in cast("list[dict[str, object]]", changes["items"])
            if item["kind"] == "settings"
        ]
        assert [(json.loads(cast(str, item["id"])), item["revision"]) for item in events] == [
            (["environment", "stable-environment"], 1),
            (["environment", "stable-environment"], 2),
            (["pack", "pack-one"], 1),
            (["pack", "pack-one"], 2),
            (["environment", "stable-environment"], 3),
        ]
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("settings.get", **key) == {
            "settings": {**key, "revision": 3, "values": expected}
        }
        assert reopened.call("settings.get", pack="pack-one") == pack
        removed = reopened.call("settings.patch", **key, revision=3, remove=[["logging"], ["race"]])
        expected.pop("logging")
        expected.pop("race")
        assert removed == {"settings": {**key, "revision": 4, "values": expected}}
    assert not (tmp_path / "settings.json").exists()
    assert not (tmp_path / "pack-settings").exists()
    assert not (tmp_path / "library.sqlite").exists()


def test_resolver_snapshots_publish_leads_atomically_with_revisioned_chunk_reads(
    tmp_path: Path,
) -> None:
    op = "sources.resolvers."
    identifier = "a" * 32
    digest, other = "blake3:" + "15" * 32, "blake3:" + "26" * 32

    def snapshot(target: str, source: str = "https://example.com/index") -> dict[str, object]:
        return {
            "subscription": {
                "id": identifier,
                "source": source,
                "sourceType": "url",
                "completeSnapshot": True,
                "checkedAt": 2.0,
                "refreshedAt": 1.0,
                "index": {
                    "dinksterResolver": 1,
                    "entries": [
                        {"digest": target, "name": "model", "urls": ["https://example.com/model"]}
                    ],
                },
                "futureSubscription": {"keep": True},
            },
            "records": [
                {"digest": target, "sources": ["https://example.com/model"], "futureLead": True}
            ],
            "futureEnvelope": {"keep": True},
        }

    def upload(client: LibraryClient, expected: int, envelope: dict[str, object]) -> str:
        token = cast(str, client.call(op + "begin", id=identifier, revision=expected)["token"])
        payload = json.dumps(envelope).encode()
        for offset in range(0, len(payload), 1024 * 1024):
            chunk = payload[offset : offset + 1024 * 1024]
            assert client.call(
                op + "append", token=token, offset=offset, data=base64.b64encode(chunk).decode()
            )["offset"] == offset + len(chunk)
        return token

    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "sources.resolvers" in cast("list[str]", first.hello["capabilities"])
        initial = snapshot(digest)
        for invalid_json in (
            json.dumps(initial).replace(
                '{"subscription":', '{"subscription": {}, "subscription":', 1
            ),
            json.dumps(initial).replace('"name": "model"', '"name": "wrong", "name": "model"'),
        ):
            invalid_token = first.call(op + "begin", id=identifier, revision=0)["token"]
            first.call(
                op + "append",
                token=invalid_token,
                offset=0,
                data=base64.b64encode(invalid_json.encode()).decode(),
            )
            feed = second.call("changes", after=0)
            with pytest.raises(LibraryError) as invalid:
                first.call(op + "commit", token=invalid_token)
            assert invalid.value.code == "invalid"
            assert second.call("changes", after=0) == feed
            assert second.call(op + "get", id=identifier) == {"subscription": None}
            assert second.call("sources.provenance.get", digest=digest) == {"record": None}
            first.call(op + "cancel", token=invalid_token)
        token = upload(first, 0, initial)
        assert second.call(op + "get", id=identifier) == {"subscription": None}
        assert second.call("sources.provenance.get", digest=digest) == {"record": None}
        with pytest.raises(LibraryError) as foreign:
            second.call(op + "commit", token=token)
        assert foreign.value.code == "stale"
        result = first.call(op + "commit", token=token)
        assert result["revision"] == 1
        lead = cast(
            "dict[str, object]", second.call("sources.provenance.get", digest=digest)["record"]
        )
        assert lead["futureLead"] is True
        raw = second.call(op + "read", id=identifier, revision=1)
        assert raw["complete"] is True
        assert json.loads(base64.b64decode(cast(str, raw["data"]))) == initial
        assert len(cast("list[object]", first.call(op + "list")["items"])) == 1
        refreshed = snapshot(other)
        refreshed.pop("futureEnvelope")
        cast("dict[str, object]", refreshed["subscription"]).pop("futureSubscription")
        left = upload(first, 1, refreshed)
        right = upload(second, 1, snapshot(digest))
        assert first.call(op + "commit", token=left)["revision"] == 2
        feed = first.call("changes", after=0)
        with pytest.raises(LibraryError) as stale:
            second.call(op + "commit", token=right)
        assert stale.value.code == "stale"
        second.call(op + "cancel", token=right)
        assert first.call("changes", after=0) == feed
        assert first.call("sources.provenance.get", digest=digest) == {"record": None}
        assert first.call("sources.provenance.get", digest=other)["record"] is not None
        with pytest.raises(LibraryError) as old_read:
            second.call(op + "read", id=identifier, revision=1)
        assert old_read.value.code == "stale"
        refreshed_raw = first.call(op + "read", id=identifier, revision=2)
        preserved = json.loads(base64.b64decode(cast(str, refreshed_raw["data"])))
        assert preserved["futureEnvelope"] == {"keep": True}
        assert preserved["subscription"]["futureSubscription"] == {"keep": True}
        duplicate = snapshot(digest)
        cast("dict[str, object]", duplicate["subscription"])["id"] = "b" * 32
        duplicate_token = second.call(op + "begin", id="b" * 32, revision=0)["token"]
        second.call(
            op + "append",
            token=duplicate_token,
            offset=0,
            data=base64.b64encode(json.dumps(duplicate).encode()).decode(),
        )
        with pytest.raises(LibraryError) as duplicate_source:
            second.call(op + "commit", token=duplicate_token)
        assert duplicate_source.value.code == "conflict"
        second.call(op + "cancel", token=duplicate_token)
        assert first.call("sources.provenance.get", digest=digest) == {"record": None}
        assert first.call("sources.provenance.get", digest=other)["record"] is not None
        assert first.call("changes", after=0) == feed
        conflicting = upload(second, 2, snapshot(digest, "https://example.com/changed"))
        with pytest.raises(LibraryError) as conflict:
            second.call(op + "commit", token=conflicting)
        assert conflict.value.code == "conflict"
        second.call(op + "cancel", token=conflicting)
        assert first.call("changes", after=0) == feed
        for action in ("replace", "remove"):
            with pytest.raises(LibraryError) as managed:
                second.call(
                    "sources.provenance." + action,
                    source="resolver-index:" + identifier,
                    **({"records": []} if action == "replace" else {}),
                )
            assert managed.value.code == "invalid"
        held = first.call("references.acquire")
        try:
            assert held["digests"] == []
            assert second.call(op + "remove", id=identifier, revision=2) == {"revision": 3}
            assert second.call("sources.provenance.get", digest=other) == {"record": None}
        finally:
            first.call("references.release", lease=held["lease"])
        header = cast("dict[str, object]", first.call(op + "get", id=identifier)["subscription"])
        assert header["revision"] == 3 and header["deleted"] is True
        assert first.call(op + "list")["items"] == []
        missing = upload(first, 0, initial)
        with pytest.raises(LibraryError) as tombstone:
            first.call(op + "commit", token=missing)
        assert tombstone.value.code == "stale"
        first.call(op + "cancel", token=missing)
        initial["padding"] = "x" * (17 * 1024 * 1024)
        large = upload(first, 3, initial)
        assert first.call(op + "commit", token=large)["revision"] == 4
        chunks = bytearray()
        while True:
            page = second.call(op + "read", id=identifier, revision=4, offset=len(chunks))
            chunks.extend(base64.b64decode(cast(str, page["data"])))
            assert page["offset"] == len(chunks)
            if page["complete"]:
                break
        assert json.loads(chunks) == initial
        lost = upload(second, 4, snapshot(other))
    with LibraryClient(tmp_path) as reopened:
        with pytest.raises(LibraryError) as exited:
            reopened.call(op + "commit", token=lost)
        assert exited.value.code == "stale"
        header = cast("dict[str, object]", reopened.call(op + "get", id=identifier)["subscription"])
        assert header["revision"] == 4 and header["bytes"] == len(chunks)
        assert reopened.call("sources.provenance.get", digest=other) == {"record": None}
        assert reopened.call("sources.provenance.get", digest=digest)["record"] is not None


def test_resolver_envelope_capacity_is_not_the_bounded_index_capacity(tmp_path: Path) -> None:
    op = "sources.resolvers."
    identifier = "c" * 32
    source = "https://example.com/" + "s" * 4000
    digests = ["blake3:" + f"{index:064x}" for index in range(17_000)]
    index = {
        "dinksterResolver": 1,
        "entries": [
            {"digest": digest, "name": "model", "urls": ["https://example.com/model"]}
            for digest in digests
        ],
    }
    assert len(json.dumps(index).encode()) < 16 * 1024 * 1024
    envelope = {
        "subscription": {"id": identifier, "source": source, "sourceType": "url", "index": index},
        "records": [
            {
                "digest": digest,
                "sources": ["https://example.com/model"],
                "metadata": {"name": "model", "resolverIndex": source},
            }
            for digest in digests
        ],
    }
    payload = json.dumps(envelope).encode()
    assert len(payload) > 64 * 1024 * 1024
    with LibraryClient(tmp_path) as helper:
        token = helper.call(op + "begin", id=identifier, revision=0)["token"]
        for offset in range(0, len(payload), 1024 * 1024):
            helper.call(
                op + "append",
                token=token,
                offset=offset,
                data=base64.b64encode(payload[offset : offset + 1024 * 1024]).decode(),
            )
        result = helper.call(op + "commit", token=token)
        assert result["revision"] == 1
        assert result["bytes"] == len(payload)
        tail = helper.call(op + "read", id=identifier, revision=1, offset=64 * 1024 * 1024)
        assert (
            base64.b64decode(cast(str, tail["data"]))
            == payload[64 * 1024 * 1024 : 65 * 1024 * 1024]
        )
        state = helper.call(op + "state")
        items = cast("list[dict[str, object]]", state["items"])
        assert items == [{"id": identifier, "revision": 1, "snapshot": envelope}]
        assert helper.call(op + "patch", updates=items) == {"revisions": {identifier: 2}}
    with LibraryClient(tmp_path) as reopened:
        for digest in (digests[0], digests[-1]):
            record = cast(
                "dict[str, object]",
                reopened.call("sources.provenance.get", digest=digest)["record"],
            )
            assert record["metadata"] == {"name": "model", "resolverIndex": source}
        with pytest.raises(LibraryError) as invalid_offset:
            reopened.call(op + "read", id=identifier, revision=1, offset=2**63)
        assert invalid_offset.value.code == "invalid"


def test_resolver_subscriptions_do_not_share_one_index_entry_budget(tmp_path: Path) -> None:
    op = "sources.resolvers."
    count = 50_001
    with LibraryClient(tmp_path) as writer, LibraryClient(tmp_path) as reader:
        for number, identifier in enumerate(("a" * 32, "b" * 32)):
            digests = ["blake3:" + f"{number * count + index:064x}" for index in range(count)]
            source = f"https://example.com/index-{number}"
            envelope = {
                "subscription": {
                    "id": identifier,
                    "source": source,
                    "sourceType": "url",
                    "index": {
                        "dinksterResolver": 1,
                        "entries": [
                            {
                                "digest": digest,
                                "name": "model",
                                "urls": ["https://example.com/model"],
                            }
                            for digest in digests
                        ],
                    },
                },
                "records": [{"digest": digest, "sources": [source]} for digest in digests],
            }
            subscription = cast("dict[str, object]", envelope["subscription"])
            assert len(json.dumps(subscription["index"]).encode()) < 16 * 1024 * 1024
            payload = json.dumps(envelope).encode()
            token = writer.call(op + "begin", id=identifier, revision=0)["token"]
            for offset in range(0, len(payload), 1024 * 1024):
                writer.call(
                    op + "append",
                    token=token,
                    offset=offset,
                    data=base64.b64encode(payload[offset : offset + 1024 * 1024]).decode(),
                )
            assert writer.call(op + "commit", token=token)["revision"] == 1
            for digest in (digests[0], digests[-1]):
                record = cast(
                    "dict[str, object]",
                    reader.call("sources.provenance.get", digest=digest)["record"],
                )
                assert record["sources"] == [source]
            page = reader.call(
                "sources.provenance.list", source="resolver-index:" + identifier, limit=1
            )
            assert cast("list[dict[str, object]]", page["items"])[0]["digest"] == digests[0]
            assert page["cursor"] is not None
        assert len(cast("list[object]", reader.call(op + "list")["items"])) == 2
        writer.call(op + "remove", id="a" * 32, revision=1)
        assert reader.call("sources.provenance.get", digest="blake3:" + "0" * 64) == {
            "record": None
        }
        surviving = "blake3:" + f"{count:064x}"
        assert reader.call("sources.provenance.get", digest=surviving)["record"] is not None
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("sources.provenance.get", digest=surviving)["record"] is not None


def test_resolver_bootstrap_persists_user_unsubscribe_and_guards_provider_identity(
    tmp_path: Path,
) -> None:
    op = "sources.resolvers."
    identifier = "a" * 32
    source = "https://example.com/official"
    digest = "blake3:" + "37" * 32
    configuration = {
        "source": source,
        "providerId": "official",
        "subscriptionId": identifier,
        "future": {"keep": True, "count": 1},
    }

    def upload(
        client: LibraryClient, revision: int, provider: str, target: str = identifier
    ) -> str:
        envelope = {
            "subscription": {
                "id": target,
                "source": source,
                "sourceType": "url",
                "index": {"dinksterResolver": 1, "name": provider, "entries": [{"digest": digest}]},
            },
            "records": [{"digest": digest, "sources": [source]}],
        }
        token = cast(str, client.call(op + "begin", id=target, revision=revision)["token"])
        client.call(
            op + "append",
            token=token,
            offset=0,
            data=base64.b64encode(json.dumps(envelope).encode()).decode(),
        )
        return token

    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert first.call(op + "bootstrap.get") == {"configuration": None}
        mismatched = upload(first, 0, "impostor")
        before = second.call("changes", after=0)
        with pytest.raises(LibraryError) as identity:
            first.call(op + "commit", token=mismatched, officialBootstrap=configuration)
        assert identity.value.code == "conflict"
        assert second.call(op + "bootstrap.get") == {"configuration": None}
        assert second.call(op + "get", id=identifier) == {"subscription": None}
        assert second.call("sources.provenance.get", digest=digest) == {"record": None}
        assert second.call("changes", after=0) == before
        first.call(op + "cancel", token=mismatched)
        occupied = upload(second, 0, "official", "b" * 32)
        second.call(op + "commit", token=occupied)
        before = first.call("changes", after=0)
        with pytest.raises(LibraryError) as wrong_existing:
            first.call(
                op + "bootstrap.put",
                configuration={
                    **configuration,
                    "subscriptionId": "b" * 32,
                    "providerId": "impostor",
                },
            )
        assert wrong_existing.value.code == "conflict"
        assert first.call(op + "bootstrap.get") == {"configuration": None}
        assert first.call("changes", after=0) == before
        token = upload(first, 0, "official")
        before = second.call("changes", after=0)
        with pytest.raises(LibraryError) as duplicate_source:
            first.call(op + "commit", token=token, officialBootstrap=configuration)
        assert duplicate_source.value.code == "conflict"
        assert second.call(op + "bootstrap.get") == {"configuration": None}
        assert second.call(op + "get", id=identifier) == {"subscription": None}
        assert second.call(
            "sources.provenance.get", digest=digest, source="resolver-index:" + identifier
        ) == {"record": None}
        assert second.call("changes", after=0) == before
        second.call(op + "remove", id="b" * 32, revision=1)
        assert (
            first.call(op + "commit", token=token, officialBootstrap=configuration)["revision"] == 1
        )
        assert second.call(op + "bootstrap.get") == {"configuration": configuration}
        before = second.call("changes", after=0)
        older = {key: value for key, value in configuration.items() if key != "future"}
        assert second.call(op + "bootstrap.put", configuration=older) == {
            "configuration": configuration,
            "created": False,
        }
        assert second.call("changes", after=0) == before
        for extension in ({"keep": 1, "count": 1}, {"keep": True, "count": 1.0}):
            with pytest.raises(LibraryError) as changed_type:
                second.call(op + "bootstrap.put", configuration={**older, "future": extension})
            assert changed_type.value.code == "conflict"
            assert second.call(op + "bootstrap.get") == {"configuration": configuration}
            assert second.call("changes", after=0) == before
        assert second.call(
            op + "bootstrap.put", configuration={**older, "future": {"count": 1, "keep": True}}
        ) == {"configuration": configuration, "created": False}
        with pytest.raises(LibraryError) as changed:
            second.call(op + "bootstrap.put", configuration={**older, "providerId": "different"})
        assert changed.value.code == "conflict"
        refresh = upload(second, 1, "impostor")
        with pytest.raises(LibraryError) as provider:
            second.call(op + "commit", token=refresh)
        assert provider.value.code == "conflict"
        assert first.call("changes", after=0) == before
        second.call(op + "cancel", token=refresh)
        lease = first.call("references.acquire")["lease"]
        try:
            second.call(op + "remove", id=identifier, revision=1)
            assert second.call(op + "bootstrap.get") == {"configuration": configuration}
            assert second.call(op + "list")["items"] == []
        finally:
            first.call("references.release", lease=lease)
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call(op + "bootstrap.get") == {"configuration": configuration}
        assert reopened.call(op + "list")["items"] == []
        assert reopened.call("sources.provenance.get", digest=digest) == {"record": None}
    with (
        LibraryClient(tmp_path / "unsubscribed-import") as imported,
        LibraryClient(tmp_path / "unsubscribed-import") as holder,
    ):
        lease = holder.call("references.acquire")["lease"]
        try:
            # A legacy bootstrap may outlive its subscription, and must not recreate it.
            assert imported.call(op + "bootstrap.put", configuration=configuration) == {
                "configuration": configuration,
                "created": True,
            }
            assert imported.call(op + "list")["items"] == []
        finally:
            holder.call("references.release", lease=lease)


@pytest.mark.parametrize("filename", ["library.sqlite", "provenance.json", "resolver-indexes.json"])
def test_resolvers_refuse_unmigrated_state(tmp_path: Path, filename: str) -> None:
    (tmp_path / filename).write_bytes(b"legacy resolver state")
    _stopped_cutover(tmp_path)
    with LibraryClient(tmp_path) as helper:
        for action in (
            "begin",
            "append",
            "commit",
            "cancel",
            "get",
            "list",
            "read",
            "remove",
            "bootstrap.get",
            "bootstrap.put",
            "state",
            "patch",
        ):
            with pytest.raises(LibraryError) as failure:
                helper.call("sources.resolvers." + action)
            assert failure.value.code == "migration"
    assert (tmp_path / filename).read_bytes() == b"legacy resolver state"


def test_provenance_merges_live_layers_without_losing_other_helpers_or_unknown_fields(
    tmp_path: Path,
) -> None:
    digest = "blake3:" + "31" * 32
    other = "blake3:" + "42" * 32
    op = "sources.provenance."
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "sources.provenance" in cast("list[str]", first.hello["capabilities"])
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = [
                pool.submit(
                    client.call,
                    op + "add",
                    record={
                        "digest": digest,
                        "sources": [url],
                        "metadata": {url: True},
                        "future-" + url: {"keep": True},
                    },
                )
                for client, url in ((first, "a"), (second, "b"))
            ]
            for future in writes:
                future.result()
        base = cast("dict[str, object]", first.call(op + "get", digest=digest)["record"])
        assert set(cast("list[str]", base["sources"])) == {"a", "b"}
        assert base["metadata"] == {"a": True, "b": True}
        assert base["future-a"] == base["future-b"] == {"keep": True}
        # Insertion order, not the lexical source name, determines scalar precedence.
        first.call(
            op + "replace",
            source="z",
            records=[
                {
                    "digest": digest,
                    "sources": ["b", "z"],
                    "license": "first",
                    "note": "z",
                    "metadata": {"shared": "z"},
                    "future-z": 1,
                },
                {"digest": other, "sources": ["other"]},
            ],
        )
        second.call(
            op + "replace",
            source="a",
            records=[
                {
                    "digest": digest,
                    "sources": ["a-layer"],
                    "license": "last",
                    "note": "",
                    "metadata": {"shared": "a"},
                    "future-a-layer": True,
                },
            ],
        )
        merged = cast("dict[str, object]", first.call(op + "get", digest=digest)["record"])
        assert cast("list[str]", merged["sources"])[-2:] == ["z", "a-layer"]
        assert merged["license"] == "last" and merged["note"] == "z"
        assert merged["metadata"] == {"a": True, "b": True, "shared": "a"}
        assert merged["future-z"] == 1 and merged["future-a-layer"] is True
        assert first.call(op + "get", digest=digest, source="")["record"] == base
        first.call(
            op + "replace",
            source="z",
            records=[
                {"digest": digest, "sources": ["replacement"], "license": "replaced"},
                {"digest": digest, "sources": ["duplicate"], "note": "combined"},
            ],
        )
        assert second.call(op + "get", digest=other) == {"record": None}
        current = cast("dict[str, object]", first.call(op + "get", digest=digest)["record"])
        assert current["license"] == "last" and current["note"] == "combined"
        assert current["sources"] == cast("list[str]", base["sources"]) + [
            "replacement",
            "duplicate",
            "a-layer",
        ]
        assert current["future-z"] == 1
        first.call(op + "add", record={"digest": other, "sources": ["independent"]})
        page = first.call(op + "list", limit=1)
        assert cast("list[dict[str, object]]", page["items"])[0]["digest"] == digest
        assert second.call(op + "list", cursor=page["cursor"], limit=1)["items"] == [
            {"digest": other, "sources": ["independent"], "license": "", "note": "", "metadata": {}}
        ]
        layers = first.call(op + "layers", limit=1)
        assert layers["items"] == ["a"]
        assert second.call(op + "layers", cursor=layers["cursor"], limit=1)["items"] == ["z"]
        for call, arguments in (
            ("list", {"source": "z", "cursor": page["cursor"]}),
            ("list", {"cursor": layers["cursor"]}),
            ("list", {"limit": 101}),
            ("remove", {"source": ""}),
            ("replace", {"source": "bad", "records": [{"digest": other}, {"digest": "invalid"}]}),
        ):
            with pytest.raises(LibraryError) as invalid:
                first.call(op + call, **arguments)
            assert invalid.value.code == "invalid"
        assert first.call(op + "layers")["items"] == ["a", "z"]
        held = first.call("references.acquire")
        assert held["digests"] == []
        try:
            assert second.call(op + "remove", source="a") == {"removed": True}
            assert second.call(op + "remove", source="missing") == {"removed": False}
            restored = cast("dict[str, object]", second.call(op + "get", digest=digest)["record"])
            assert restored["license"] == "replaced"
            second.call(op + "replace", source="z", records=[])
            assert second.call(op + "get", digest=digest)["record"] == base
        finally:
            first.call("references.release", lease=held["lease"])
        changes = cast("list[dict[str, object]]", first.call("changes", after=0)["items"])
        assert any(change["kind"] == "provenance" for change in changes)
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call(op + "get", digest=digest)["record"] == base
        assert reopened.call(op + "layers")["items"] == []


def test_provenance_consumer_shares_current_helper_records_and_keeps_extensions(
    tmp_path: Path,
) -> None:
    from dinkster_assets import AssetError, ProvenanceRecord, ProvenanceStore

    digest = "blake3:" + "57" * 32
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        writer, reader = ProvenanceStore(first), ProvenanceStore(second)
        assert reader.get(digest) is None
        first.call("sources.provenance.add", record={"digest": digest, "future": {"keep": True}})
        with ThreadPoolExecutor() as pool:
            pending = [
                pool.submit(store.add, ProvenanceRecord(digest, sources=(url,)))
                for store, url in (
                    (writer, "https://example.com/first"),
                    (reader, "https://example.com/second"),
                )
            ]
            for task in pending:
                task.result()
        assert set(reader.sources(digest)) == {
            "https://example.com/first",
            "https://example.com/second",
        }
        first.call(
            "sources.provenance.replace",
            source="feed",
            records=[{"digest": digest, "license": "old", "future": {"layer": True}}],
        )
        writer.replace_source("feed", (ProvenanceRecord(digest, license="new"),))
        assert reader.get(digest) == ProvenanceRecord(
            digest, sources=reader.sources(digest), license="new"
        )
        raw = cast(
            "dict[str, object]",
            second.call("sources.provenance.get", digest=digest, source="feed")["record"],
        )
        assert raw["future"] == {"layer": True}
        for index in range(101):
            writer.replace_source(
                f"source-{index:03}", (ProvenanceRecord("blake3:" + f"{index:064x}"),)
            )
        assert set(reader.source_names()) == {"feed"} | {f"source-{i:03}" for i in range(101)}
        assert len(reader.records()) == 102
        assert reader.remove_source("feed")
        assert not writer.remove_source("feed")
        assert second.call("sources.provenance.get", digest=digest)["record"] == {
            "digest": digest,
            "sources": list(reader.sources(digest)),
            "license": "",
            "note": "",
            "metadata": {},
            "future": {"keep": True},
        }
        with pytest.raises(AssetError):
            writer.replace_source("resolver-index:managed", (ProvenanceRecord(digest),))
        assert first.call("hello")["apiMin"] == 1
    with LibraryClient(tmp_path) as reopened:
        assert len(ProvenanceStore(reopened).records()) == 102
    assert not (tmp_path / "provenance.json").exists()


@pytest.mark.parametrize("failure", ["disconnected", "migration"])
def test_provenance_leads_remain_advisory_when_metadata_is_unavailable(
    tmp_path: Path, failure: str
) -> None:
    from dinkster_assets import AssetError, ProvenanceRecord, ProvenanceStore

    digest = "blake3:" + "58" * 32
    with LibraryClient(tmp_path) as helper:
        store = ProvenanceStore(helper)
        store.add(ProvenanceRecord(digest, sources=("https://example.com/model",)))
        assert store.sources(digest) == ("https://example.com/model",)
        if failure == "disconnected":
            helper.close()
        else:
            (tmp_path / "provenance.json").write_bytes(b"preserve legacy metadata")
        assert store.sources(digest) == ()
        with pytest.raises(AssetError):
            store.get(digest)
        with pytest.raises(AssetError):
            store.records()
        with pytest.raises(AssetError):
            store.sources("invalid digest")
    if failure == "migration":
        assert (tmp_path / "provenance.json").read_bytes() == b"preserve legacy metadata"


def test_resolver_consumer_shares_atomic_refreshes_sources_and_saved_choices(
    tmp_path: Path,
) -> None:
    from unittest.mock import patch

    from dinkster_assets import (
        ProvenanceStore,
        ResolverSubscriptionError,
        ResolverSubscriptionStore,
    )

    digest, other = "blake3:" + "61" * 32, "blake3:" + "62" * 32

    def document(name: str, value: str) -> dict[str, object]:
        return {
            "dinksterResolver": 1,
            "name": name,
            "entries": [
                {
                    "digest": value,
                    "name": name + ".bin",
                    "size": 7,
                    "urls": ["https://example.com/default"],
                    "regions": {"eu": ["https://example.com/eu"]},
                }
            ],
        }

    first_path, second_path = tmp_path / "first.json", tmp_path / "second.json"
    first_path.write_text(json.dumps(document("first", digest)), "utf-8")
    second_path.write_text(json.dumps(document("second", other)), "utf-8")
    root = tmp_path / "library"
    with LibraryClient(root) as first, LibraryClient(root) as second:
        provenance = ProvenanceStore(second)
        writer = ResolverSubscriptionStore(
            first, ProvenanceStore(first), region="eu", clock=lambda: 20.0
        )
        reader = ResolverSubscriptionStore(second, provenance, region="eu")
        one = writer.subscribe(str(first_path))
        two = writer.subscribe(str(second_path))
        assert [item.id for item in reader.subscriptions()] == [one.id, two.id]
        assert second.call("sources.resolvers.state", revisions={one.id: 1, two.id: 1}) == {
            "items": [{"id": one.id, "revision": 1}, {"id": two.id, "revision": 1}],
            "officialBootstrap": None,
        }
        with pytest.raises(LibraryError) as invalid_revision:
            second.call("sources.resolvers.state", revisions={one.id: True})
        assert invalid_revision.value.code == "invalid"
        assert reader.suggest("dir/first.bin")[0].digest == digest
        assert reader.public_sources(digest)[0].listed_urls == (
            "https://example.com/eu",
            "https://example.com/default",
        )
        assert provenance.sources(digest) == (
            "https://example.com/eu",
            "https://example.com/default",
        )
        state = first.call("sources.resolvers.state")
        items = cast("list[dict[str, object]]", state["items"])
        before_changes = first.call("changes")
        changed = json.loads(json.dumps(items))
        cast("dict[str, object]", changed[0]["snapshot"])["futureEnvelope"] = {"keep": True}
        first_document = cast("dict[str, object]", changed[0]["snapshot"]["subscription"])
        first_document["futureSubscription"] = {"keep": True}
        raw_index = cast("dict[str, object]", first_document["index"])
        raw_index["futureIndex"] = {"keep": True}
        raw_entry = cast("list[dict[str, object]]", raw_index["entries"])[0]
        raw_entry["futureEntry"] = {"keep": True}
        raw_entry["license"] = "known old license"
        changed[1]["revision"] += 1
        with pytest.raises(LibraryError) as stale:
            first.call("sources.resolvers.patch", updates=changed)
        assert stale.value.code == "stale"
        assert second.call("sources.resolvers.state") == state
        assert second.call("changes") == before_changes
        with pytest.raises(LibraryError) as stale_after_remove:
            first.call(
                "sources.resolvers.patch",
                updates=[{**changed[0], "revision": 2}],
                remove=[{"id": two.id, "revision": 1}],
            )
        assert stale_after_remove.value.code == "stale"
        assert second.call("sources.resolvers.state") == state
        assert second.call("changes") == before_changes
        first.call("sources.resolvers.patch", updates=[changed[0]])
        first_path.write_text("{invalid", "utf-8")
        statuses = writer.refresh()
        assert len(statuses) == 2 and "invalid resolver index JSON" in str(statuses[0]["error"])
        stored = cast("list[dict[str, object]]", second.call("sources.resolvers.state")["items"])[0]
        envelope = cast("dict[str, object]", stored["snapshot"])
        subscription = cast("dict[str, object]", envelope["subscription"])
        assert envelope["futureEnvelope"] == {"keep": True}
        assert subscription["futureSubscription"] == {"keep": True}
        assert cast("dict[str, object]", subscription["index"])["futureIndex"] == {"keep": True}
        assert provenance.sources(digest) == (
            "https://example.com/eu",
            "https://example.com/default",
        )
        first_path.write_text(json.dumps(document("retained", digest)), "utf-8")
        writer.refresh(one.id)
        stored = cast("list[dict[str, object]]", second.call("sources.resolvers.state")["items"])[0]
        current_snapshot = cast("dict[str, object]", stored["snapshot"])
        current_subscription = cast("dict[str, object]", current_snapshot["subscription"])
        current_index = cast("dict[str, object]", current_subscription["index"])
        current_entry = cast("list[dict[str, object]]", current_index["entries"])[0]
        assert current_index["futureIndex"] == {"keep": True}
        assert current_entry["futureEntry"] == {"keep": True}
        assert "license" not in current_entry
        first_path.write_text(json.dumps(document("replacement", other)), "utf-8")
        writer.refresh(one.id)
        assert reader.suggest("first.bin") == ()
        assert reader.suggest("replacement.bin")[0].digest == other
        replaced = cast("list[dict[str, object]]", second.call("sources.resolvers.state")["items"])[
            0
        ]
        replaced_snapshot = cast("dict[str, object]", replaced["snapshot"])
        replaced_subscription = cast("dict[str, object]", replaced_snapshot["subscription"])
        replaced_index = cast("dict[str, object]", replaced_subscription["index"])
        assert "futureEntry" not in cast("list[dict[str, object]]", replaced_index["entries"])[0]
        assert provenance.sources(digest) == ()
        assert reader.unsubscribe(one.id)
        assert [item.id for item in writer.subscriptions()] == [two.id]
        assert first.call("sources.resolvers.get", id=one.id)["subscription"] is not None
        with patch(
            "dinkster_assets.resolver_subscription._fetch_url",
            return_value=(json.dumps(document("official", digest)).encode(), "tag"),
        ):
            official = writer.bootstrap_official("https://example.com/index", "official")
        assert official is not None
        assert reader.unsubscribe(official.id)
        assert writer.bootstrap_official("https://example.com/index", "official") is None
        with pytest.raises(ResolverSubscriptionError, match="saved choice preserved"):
            writer.bootstrap_official("https://example.com/changed", "official")
        assert first.call("hello")["apiMin"] == 1
    with LibraryClient(root) as reopened:
        store = ResolverSubscriptionStore(reopened, ProvenanceStore(reopened))
        assert [item.id for item in store.subscriptions()] == [two.id]
        assert store.bootstrap_official("https://example.com/index", "official") is None
    assert not (root / "resolver-indexes.json").exists()
    assert not (root / "provenance.json").exists()


@pytest.mark.parametrize("failure", ["disconnected", "migration", "unreadable"])
def test_resolver_advisory_reads_drop_unavailable_shared_state(
    tmp_path: Path, failure: str
) -> None:
    from dinkster_assets import (
        ProvenanceStore,
        ResolverSubscriptionError,
        ResolverSubscriptionStore,
    )

    digest = "blake3:" + "64" * 32
    source = tmp_path / "index.json"
    source.write_text(
        json.dumps(
            {
                "dinksterResolver": 1,
                "entries": [
                    {
                        "digest": digest,
                        "name": "model.bin",
                        "size": 7,
                        "kind": "community/future-kind",
                        "urls": ["https://example.com/model"],
                    }
                ],
            }
        ),
        "utf-8",
    )
    root = tmp_path / "library"
    with LibraryClient(root) as helper, LibraryClient(root) as other:
        store = ResolverSubscriptionStore(helper, ProvenanceStore(helper))
        subscription = store.subscribe(str(source))
        assert store.suggest("model.bin")[0].digest == digest
        assert store.public_sources(digest)[0].source_id == subscription.id
        legacy = root / "resolver-indexes.json"
        peer_state: tuple[dict[str, object], dict[str, object]] | None = None
        if failure == "unreadable":
            item = cast("list[dict[str, object]]", other.call("sources.resolvers.state")["items"])[
                0
            ]
            snapshot = cast("dict[str, object]", item["snapshot"])
            raw_subscription = cast("dict[str, object]", snapshot["subscription"])
            index = cast("dict[str, object]", raw_subscription["index"])
            entry = cast("list[dict[str, object]]", index["entries"])[0]
            entry["kind"] = "not-a-namespaced-kind"
            other.call("sources.resolvers.patch", updates=[item])
            peer_state = (other.call("sources.resolvers.state"), other.call("changes"))
        else:
            assert ResolverSubscriptionStore(other, ProvenanceStore(other)).unsubscribe(
                subscription.id
            )
            if failure == "disconnected":
                helper.close()
            else:
                legacy.write_bytes(b"preserve legacy subscriptions")
        assert store.public_sources(digest) == ()
        assert store.suggest("model.bin") == ()
        for operation in (
            store.subscriptions,
            lambda: store.unsubscribe(subscription.id),
            lambda: store.subscribe(str(source)),
            store.refresh,
            lambda: store.bootstrap_official("https://example.com/index", "official"),
        ):
            with pytest.raises(ResolverSubscriptionError):
                operation()
        if peer_state is not None:
            assert other.call("sources.resolvers.state") == peer_state[0]
            assert other.call("changes") == peer_state[1]
            other.call("sources.resolvers.remove", id=subscription.id, revision=2)
        elif failure == "migration":
            assert legacy.read_bytes() == b"preserve legacy subscriptions"
            legacy.unlink()
        if failure != "disconnected":
            assert store.subscriptions() == ()
            assert store.suggest("model.bin") == ()
            assert store.public_sources(digest) == ()


def test_resolver_consumer_refuses_a_refresh_after_shared_unsubscribe(tmp_path: Path) -> None:
    from unittest.mock import patch

    from dinkster_assets import (
        ProvenanceStore,
        ResolverSubscriptionError,
        ResolverSubscriptionStore,
    )
    from dinkster_assets import resolver_subscription as transport

    digest = "blake3:" + "63" * 32
    source = tmp_path / "index.json"
    source.write_text(
        json.dumps(
            {
                "dinksterResolver": 1,
                "entries": [
                    {
                        "digest": digest,
                        "name": "model.bin",
                        "urls": ["https://example.com/model"],
                    }
                ],
            }
        ),
        "utf-8",
    )
    with (
        LibraryClient(tmp_path / "library") as first,
        LibraryClient(tmp_path / "library") as second,
    ):
        writer = ResolverSubscriptionStore(first, ProvenanceStore(first))
        other = ResolverSubscriptionStore(second, ProvenanceStore(second))
        subscription = writer.subscribe(str(source))
        read_local = transport._read_local

        def unsubscribe_during_fetch(path: str) -> bytes:
            assert other.unsubscribe(subscription.id)
            return read_local(path)

        with patch.object(transport, "_read_local", side_effect=unsubscribe_during_fetch):
            with pytest.raises(ResolverSubscriptionError, match="changed during refresh"):
                writer.refresh(subscription.id)
        assert writer.subscriptions() == ()
        assert ProvenanceStore(second).sources(digest) == ()
        tombstone = cast(
            "dict[str, object]",
            second.call("sources.resolvers.get", id=subscription.id)["subscription"],
        )
        assert tombstone["deleted"] is True


def test_provenance_preserves_large_records_merges_and_layer_withdrawals(tmp_path: Path) -> None:
    digest = "blake3:" + "55" * 32
    op = "sources.provenance."
    license_text = "L" * (17 * 1024 * 1024)
    expected: dict[str, object] = {
        "digest": digest,
        "sources": [],
        "license": license_text,
        "note": "",
        "metadata": {},
        "future": {"keep": True},
    }
    with LibraryClient(tmp_path) as helper, LibraryClient(tmp_path) as reader:
        assert "transport.chunks" in cast("list[str]", helper.hello["capabilities"])
        assert helper.call(op + "add", record=expected) == {"record": expected}
        assert reader.call(op + "get", digest=digest) == {"record": expected}
        helper.call(op + "replace", source="mask", records=[{"digest": digest, "license": "short"}])
        helper.call(
            op + "replace", source="notes", records=[{"digest": digest, "note": "N" * 70_000}]
        )
        assert (
            cast("dict[str, object]", reader.call(op + "get", digest=digest)["record"])["license"]
            == "short"
        )
        assert helper.call(op + "remove", source="mask") == {"removed": True}
        expected["note"] = "N" * 70_000
        assert reader.call(op + "get", digest=digest) == {"record": expected}
        assert reader.call(op + "list", limit=1) == {"items": [expected], "cursor": None}
        assert reader.call(op + "get", digest=digest, source="")["record"] == {
            **expected,
            "note": "",
        }
        helper.call(op + "replace", source="mask", records=[{"digest": digest, "license": "short"}])
        helper.call(op + "replace", source="mask", records=[])
        assert reader.call(op + "get", digest=digest) == {"record": expected}
        helper.call(op + "remove", source="notes")
        expected["note"] = ""
        assert reader.call(op + "get", digest=digest) == {"record": expected}
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call(op + "get", digest=digest) == {"record": expected}


@pytest.mark.parametrize("filename", ["library.sqlite", "provenance.json", "resolver-indexes.json"])
@pytest.mark.parametrize("dangling", [False, True])
def test_provenance_refuses_legacy_sources_without_hiding_them(
    tmp_path: Path, filename: str, dangling: bool
) -> None:
    original = b"legacy source bytes"
    legacy = tmp_path / filename
    if dangling:
        try:
            legacy.symlink_to(tmp_path / "missing-source")
        except OSError:
            pytest.skip("symlink creation is unavailable")
    else:
        legacy.write_bytes(original)
    _stopped_cutover(tmp_path)
    with LibraryClient(tmp_path) as helper:
        for action in ("add", "replace", "remove", "get", "list", "layers"):
            with pytest.raises(LibraryError) as failure:
                helper.call("sources.provenance." + action)
            assert failure.value.code == "migration"
        for action in ("get", "list", "begin", "remove"):
            with pytest.raises(LibraryError) as failure:
                helper.call("sources.resolvers." + action)
            assert failure.value.code == "migration"
    if dangling:
        assert legacy.is_symlink()
        assert not legacy.exists()
    else:
        assert legacy.read_bytes() == original


def test_acquisition_receipts_are_shared_immutable_and_paged_without_retaining_bytes(
    tmp_path: Path,
) -> None:
    digest, other_digest = "blake3:" + "ab" * 32, "blake3:" + "cd" * 32
    receipt = {
        "version": 1,
        "receiptId": "12" * 16,
        "digest": digest,
        "sizeBytes": 0,
        "sourceType": "declarative-resolver",
        "sourceId": "index-one",
        "sourceRevision": "v1",
        "listedUrl": "https://example.invalid/listed",
        "finalUrl": "https://mirror.invalid/bytes",
        "fetchedAt": 12.0,
        "futureField": {"preserve": True},
    }
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "sources.receipts" in cast("list[str]", first.hello["capabilities"])
        assert first.call("sources.receipts.get", receiptId="12" * 16) == {"receipt": None}
        assert first.call("sources.receipts.list")["items"] == []
        reserved = first.call("references.acquire")
        with ThreadPoolExecutor(max_workers=2) as executor:
            writes = [
                executor.submit(helper.call, "sources.receipts.put", receipt=receipt)
                for helper in (first, second)
            ]
            assert sorted(cast("bool", write.result()["created"]) for write in writes) == [
                False,
                True,
            ]
        first.call("references.release", lease=reserved["lease"])
        assert second.call("sources.receipts.get", receiptId="12" * 16) == {"receipt": receipt}
        changes = first.call("changes")
        for position, change in enumerate(
            (
                {"futureField": {"preserve": 1}},
                {"fetchedAt": 13.0},
                {"digest": other_digest},
                {"version": True},
                {"receiptId": "bad"},
                {"sizeBytes": True},
                {"sizeBytes": -1},
                {"sourceType": "unknown"},
                {"sourceId": " untrimmed"},
                {"sourceRevision": "bad\n"},
                {"listedUrl": "http://example.invalid/bytes"},
                {"finalUrl": "https://example.invalid/bytes?private=value"},
                {"finalUrl": "https://example.invalid/bytes#fragment"},
                {"finalUrl": "https://example.invalid:invalid/bytes"},
                {"fetchedAt": True},
                {"fetchedAt": -1.0},
                {"fetchedAt": 10**400},
                {"futureField": "x" * (128 * 1024)},
            )
        ):
            candidate = {**receipt, **({"receiptId": "56" * 16} if position >= 3 else {}), **change}
            with pytest.raises(LibraryError) as invalid:
                first.call("sources.receipts.put", receipt=candidate)
            assert invalid.value.code == ("conflict" if position < 3 else "invalid")
        assert first.call("sources.receipts.get", receiptId="12" * 16) == {"receipt": receipt}
        assert first.call("changes") == changes
        later = {**receipt, "receiptId": "34" * 16}
        unrelated = {**receipt, "receiptId": "23" * 16, "digest": other_digest}
        for document in (later, unrelated):
            second.call("sources.receipts.put", receipt=document)
        page = first.call("sources.receipts.list", digest=digest, limit=1)
        assert page["items"] == [receipt]
        assert page["cursor"] is not None
        next_page = second.call(
            "sources.receipts.list", digest=digest, limit=1, cursor=page["cursor"]
        )
        assert next_page == {"items": [later], "cursor": None}
        with pytest.raises(LibraryError) as wrong_digest:
            first.call("sources.receipts.list", digest=other_digest, cursor=page["cursor"])
        assert wrong_digest.value.code == "invalid"
        assert first.call("sources.receipts.list", digest=other_digest) == {
            "items": [unrelated],
            "cursor": None,
        }
        assert first.call("sources.receipts.list")["items"] == [receipt, unrelated, later]
        for limit in (True, 0, 101):
            with pytest.raises(LibraryError):
                first.call("sources.receipts.list", limit=limit)
        with pytest.raises(LibraryError):
            first.call("sources.receipts.get", receiptId="12" * 16, scope="private")
        reserved = first.call("references.acquire")
        assert reserved["digests"] == []
        first.call("references.release", lease=reserved["lease"])
        events = [
            item
            for item in cast("list[dict[str, object]]", first.call("changes")["items"])
            if item["kind"] == "acquisition-receipt"
        ]
        assert [(item["id"], item["revision"]) for item in events] == [
            ("12" * 16, 1),
            ("34" * 16, 1),
            ("23" * 16, 1),
        ]
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("sources.receipts.get", receiptId="12" * 16) == {"receipt": receipt}
        assert reopened.call("sources.receipts.list", digest=digest)["items"] == [receipt, later]


def test_permissions_and_revocations_survive_other_helpers_and_restarts(tmp_path: Path) -> None:
    principal = "owner"
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert {"permissions", "delegations"} <= set(cast("list[str]", first.hello["capabilities"]))
        assert first.call("permissions.get", principalId=principal) == {
            "permissions": {"principalId": principal, "revision": 0, "values": {}}
        }
        first.call(
            "permissions.patch",
            principalId=principal,
            revision=0,
            patch={"execute": False, "future-category": True},
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(
                    helper.call,
                    "permissions.patch",
                    principalId=principal,
                    revision=1,
                    patch={category: False},
                )
                for helper, category in [(first, "edit"), (second, "read")]
            ]
            winners = 0
            for future in futures:
                try:
                    future.result()
                    winners += 1
                except LibraryError as error:
                    assert error.code == "stale"
            assert winners == 1
        current = first.call("permissions.get", principalId=principal)
        values = cast("dict[str, object]", current["permissions"])["values"]
        assert cast("dict[str, object]", values)["execute"] is False
        assert cast("dict[str, object]", values)["future-category"] is True
        before = first.call("changes")
        for arguments in (
            {"revision": True, "patch": {"execute": True}},
            {"revision": 2, "patch": {"execute": 1}},
            {"revision": 2, "patch": {"execute": True, "": False}},
        ):
            with pytest.raises(LibraryError):
                first.call("permissions.patch", principalId=principal, **arguments)
        assert first.call("permissions.get", principalId=principal) == current
        assert first.call("changes") == before
        reserved = first.call("references.acquire")
        second.call("permissions.patch", principalId="other", revision=0, patch={"execute": True})
        delegation = {
            "id": "delegation-a",
            "principalId": principal,
            "agentPrincipalId": "agent:a",
            "credentialHash": "ab" * 32,
            "scope": "local",
            "displayName": "Example agent",
            "sessionId": None,
            "createdAt": 12.0,
            "expiresAt": 30.0,
            "futureField": {"preserve": True},
        }
        assert second.call("delegations.create", record=delegation) == {"created": True}
        first.call("references.release", lease=reserved["lease"])
        assert first.call("delegations.create", record=delegation) == {"created": False}
        public = {key: value for key, value in delegation.items() if key != "credentialHash"}
        assert first.call("delegations.lookup", credentialHash="ab" * 32) == {
            "delegation": {**public, "revokedAt": None}
        }
        assert first.call("delegations.get", id="delegation-a") == {
            "delegation": {**public, "revokedAt": None}
        }
        assert first.call("delegations.lookup", credentialHash="cd" * 32) == {"delegation": None}
        before = first.call("changes")
        for change in (
            {"id": "other-id"},
            {"agentPrincipalId": "other-agent"},
            {"credentialHash": "cd" * 32},
            {"revokedAt": None},
            {"token": "not-a-credential"},
            {"credentialHash": "invalid"},
            {"id": "x" * 513, "agentPrincipalId": "agent:c", "credentialHash": "ef" * 32},
            {"createdAt": True},
            {"expiresAt": 11.0},
        ):
            with pytest.raises(LibraryError):
                first.call("delegations.create", record={**delegation, **change})
        assert first.call("changes") == before
        assert first.call("delegations.revoke", principalId="stranger", id="delegation-a") == {
            "revoked": False
        }
        first.call(
            "delegations.create",
            record={
                **delegation,
                "id": "delegation-b",
                "agentPrincipalId": "agent:b",
                "credentialHash": "cd" * 32,
            },
        )
        page = first.call("delegations.list", principalId=principal, limit=1)
        assert page["items"] == [public]
        assert page["cursor"] is not None
        with pytest.raises(LibraryError) as wrong_owner:
            first.call("delegations.list", principalId="stranger", cursor=page["cursor"])
        assert wrong_owner.value.code == "invalid"
        assert (
            cast(
                "list[dict[str, object]]",
                first.call(
                    "delegations.list",
                    principalId=principal,
                    cursor=page["cursor"],
                    limit=1,
                )["items"],
            )[0]["id"]
            == "delegation-b"
        )
        assert first.call("delegations.revoke", principalId=principal, id="delegation-a") == {
            "revoked": True
        }
        revoked = second.call("delegations.get", id="delegation-a")
        assert type(cast("dict[str, object]", revoked["delegation"])["revokedAt"]) is float
        assert first.call("delegations.create", record=delegation) == {"created": False}
        before = first.call("changes")
        assert second.call("delegations.revoke", principalId=principal, id="delegation-a") == {
            "revoked": False
        }
        assert first.call("changes") == before
        assert first.call("delegations.get", id="delegation-a") == revoked
        assert second.call("delegations.lookup", credentialHash="ab" * 32) == revoked
        assert [
            item["id"]
            for item in cast(
                "list[dict[str, object]]",
                second.call(
                    "delegations.list",
                    principalId=principal,
                )["items"],
            )
        ] == ["delegation-b"]
    with LibraryClient(tmp_path) as restarted:
        assert restarted.call("permissions.get", principalId=principal) == current
        assert restarted.call("delegations.lookup", credentialHash="ab" * 32) == revoked
        assert restarted.call("delegations.create", record=delegation) == {"created": False}
    legacy = tmp_path / "principals.sqlite"
    legacy.write_bytes(b"existing permissions and revocations")
    with LibraryClient(tmp_path) as blocked:
        for operation, arguments in (
            ("permissions.get", {"principalId": principal}),
            ("permissions.patch", {"principalId": principal, "revision": 2, "patch": {}}),
            ("delegations.get", {"id": "delegation-a"}),
            ("delegations.lookup", {"credentialHash": "ab" * 32}),
            ("delegations.list", {"principalId": principal}),
            ("delegations.create", {"record": delegation}),
            ("delegations.revoke", {"principalId": principal, "id": "delegation-a"}),
        ):
            with pytest.raises(LibraryError) as refusal:
                blocked.call(operation, **arguments)
            assert refusal.value.code == "migration"
    assert legacy.read_bytes() == b"existing permissions and revocations"


@pytest.mark.parametrize("missing_identity", ["inode", "device"])
def test_engine_vault_aliases_refuse_unavailable_filesystem_identity(
    tmp_path: Path, missing_identity: str
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    assert not first.samefile(second)
    command = [
        sys.executable,
        "-c",
        f"""
import os
from pathlib import Path
from dinkster_library.__main__ import main
original_stat = Path.stat
roots = {{Path({str(first)!r}), Path({str(second)!r})}}
def unavailable_stat(self, *args, **kwargs):
    result = original_stat(self, *args, **kwargs)
    if self in roots:
        fields = list(result)
        fields[1] = {0 if missing_identity == "inode" else 42}
        fields[2] = {0 if missing_identity == "device" else first.stat().st_dev}
        return os.stat_result(fields)
    return result
Path.stat = unavailable_stat
main()
""",
    ]
    with LibraryClient(tmp_path / "library", command=command) as helper:
        initial = helper.call("references.engine.attach", engine="78" * 16)["manifest"]
        with pytest.raises(LibraryError) as refused:
            helper.call(
                "references.engine.patch",
                revision=1,
                patch={"vaults": [str(first), str(second)]},
            )
        assert refused.value.code == "references"
        assert helper.call("references.engine.get")["manifest"] == initial
        assert helper.call("references.engine.patch", revision=1, patch={"complete": True}) == {
            "manifest": {"engine": "78" * 16, "revision": 2, "digests": [], "complete": True}
        }


def test_engine_vault_coverage_survives_restart_and_cannot_be_narrowed(tmp_path: Path) -> None:
    from dinkster_assets import AssetVault, digest_bytes
    from dinkster_assets.produced import ProducedAssetInventory

    root = tmp_path / "library"
    main, previous, current = (AssetVault(tmp_path / name) for name in ("main", "old", "new"))
    vaults = [str(item.root) for item in (main, previous, current)]
    for item in (main, previous, current):
        ProducedAssetInventory.initialize_vault(item.root, existing_empty=True)
    digest = digest_bytes(b"previous preview")
    inventory = ProducedAssetInventory(previous.root)
    inventory.pending(digest, len(b"previous preview"))
    with previous.writer(digest) as writer:
        writer.write(b"previous preview")
        writer.commit()
    inventory.adopted(digest, len(b"previous preview"))
    blob = previous.resolve(digest)
    assert blob is not None
    files = [path for path in blob.parent.iterdir() if path.is_file()]
    size = sum(path.stat().st_size for path in files)
    engine = "78" * 16
    with LibraryClient(root) as helper:
        helper.call("references.engine.attach", engine=engine)
        helper.call("references.engine.patch", revision=1, patch={"vaults": vaults[:2]})
    with LibraryClient(root) as helper:
        attached = cast(
            "dict[str, object]", helper.call("references.engine.attach", engine=engine)["manifest"]
        )
        assert attached["vaults"] == sorted(vaults[:2])
        alias = (
            Path("\\\\?\\" + str(previous.root))
            if os.name == "nt"
            else Path("//" + str(previous.root).lstrip("/"))
        )
        assert alias != previous.root and alias.samefile(previous.root)
        configured = cast(
            "dict[str, object]",
            helper.call(
                "references.engine.patch",
                revision=attached["revision"],
                patch={"vaults": [vaults[0], str(alias), vaults[2]], "complete": True},
            )["manifest"],
        )
        assert configured["vaults"] == sorted(vaults)
        if os.name != "nt":
            link = tmp_path / "linked-vault"
            link.symlink_to(previous.root, target_is_directory=True)
            with pytest.raises(LibraryError) as linked:
                helper.call(
                    "references.engine.patch",
                    revision=configured["revision"],
                    patch={"vaults": [str(link)]},
                )
            assert linked.value.code == "invalid"
        for invalid in (["relative"], [str(tmp_path / ".." / "outside")], "invalid", [True]):
            with pytest.raises(LibraryError) as refused:
                helper.call(
                    "references.engine.patch",
                    revision=configured["revision"],
                    patch={"vaults": invalid},
                )
            assert refused.value.code == "invalid"
        narrowed = cast(
            "dict[str, object]",
            helper.call(
                "references.engine.patch", revision=configured["revision"], patch={"vaults": []}
            )["manifest"],
        )
        assert narrowed["vaults"] == sorted(vaults)
        reservation = helper.call("references.acquire")
        try:
            with pytest.raises(LibraryError) as omitted:
                helper.call(
                    "references.collect",
                    lease=reservation["lease"],
                    vaults=[vaults[0], vaults[2]],
                    collect=True,
                )
            assert omitted.value.code == "references"
            assert previous.has(digest)
            result = helper.call(
                "references.collect", lease=reservation["lease"], vaults=vaults, collect=True
            )
            assert result["reclaimedFiles"] == len(files)
            assert result["reclaimedBytes"] == size
            assert all(not path.exists() for path in files)
        finally:
            helper.call("references.release", lease=reservation["lease"])


@pytest.mark.parametrize("filename", ["history.sqlite", "library.sqlite"])
@pytest.mark.parametrize("dangling", [False, True])
def test_helper_records_refuse_to_hide_unmigrated_data(
    tmp_path: Path, filename: str, dangling: bool
) -> None:
    legacy = tmp_path / filename
    if dangling:
        try:
            legacy.symlink_to(tmp_path / "missing-store")
        except OSError:
            pytest.skip("symlink creation is unavailable")
        before = None
    else:
        with closing(sqlite3.connect(legacy)) as database:
            database.execute("CREATE TABLE history (run_id TEXT PRIMARY KEY)")
            database.execute("INSERT INTO history VALUES ('existing-run')")
            database.commit()
        before = legacy.read_bytes()
    _stopped_cutover(tmp_path)
    with LibraryClient(tmp_path) as helper:
        if filename == "history.sqlite":
            operations = [
                (operation, {"scope": "local", "id": "existing-run"})
                for operation in ("history.list", "history.get", "history.delete", "history.clear")
            ]
        else:
            helper.call("references.engine.attach", engine="12" * 16)
            operations = [
                ("sources.receipts.put", {"receipt": {}}),
                ("sources.receipts.get", {"receiptId": "12" * 16}),
                ("sources.receipts.list", {}),
                ("permissions.get", {"principalId": "local"}),
                ("permissions.patch", {"principalId": "local", "revision": 0, "patch": {}}),
                ("delegations.get", {"id": "existing"}),
                ("delegations.lookup", {"credentialHash": "ab" * 32}),
                ("delegations.list", {"principalId": "local"}),
                ("delegations.create", {"record": {}}),
                ("delegations.revoke", {"principalId": "local", "id": "existing"}),
                ("settings.get", {"environment": "existing"}),
                ("settings.patch", {"environment": "existing", "revision": 0, "patch": {}}),
                ("results.terminal.put", {"scope": "local", "jobRef": "run"}),
                ("results.terminal.get", {"scope": "local", "jobRef": "run"}),
                ("results.offers.put", {"scope": "local", "offer": {}}),
                ("results.offers.get", {"scope": "local", "token": "12" * 16}),
                ("results.renditions.put", {"scope": "local", "token": "12" * 16}),
                ("results.renditions.get", {"scope": "local", "token": "12" * 16}),
                ("grants.put", {"scope": "local", "grant": {}}),
                (
                    "grants.get",
                    {"scope": "local", "digest": "blake3:" + "ab" * 32, "kind": "media/image"},
                ),
                ("assets.record", {"scope": "local", "observation": {}}),
                ("records.create", {"scope": "local", "record": {}}),
                ("records.get", {"scope": "local", "id": "existing-record"}),
                (
                    "records.patch",
                    {"scope": "local", "id": "existing-record", "revision": 1, "patch": {}},
                ),
                ("records.delete", {"scope": "local", "id": "existing-record", "revision": 1}),
                ("dependencies.get", {"digest": "blake3:" + "ab" * 32}),
                ("dependencies.put", {"digest": "blake3:" + "ab" * 32, "dependencies": []}),
                ("derivations.get", {"digest": "blake3:" + "ab" * 32}),
                (
                    "derivations.put",
                    {"digest": "blake3:" + "ab" * 32, "manifest": {}, "digests": []},
                ),
            ]
        operations.append(("references.acquire", {}))
        for operation, arguments in operations:
            with pytest.raises(LibraryError) as refused:
                helper.call(operation, **arguments)
            assert refused.value.code == "migration", operation
        assert helper.call("projects.list")["items"]
    if dangling:
        assert legacy.is_symlink()
        assert not legacy.exists()
    else:
        assert legacy.read_bytes() == before


def test_helper_describes_api_without_opening_a_library(tmp_path: Path) -> None:
    library = tmp_path / "not-created"
    result = subprocess.run(
        [sys.executable, "-m", "dinkster_library", "--describe", "--library", str(library)],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    description = json.loads(result.stdout)
    assert (description["apiMin"], description["apiMax"]) == (1, 1)
    assert {"index.scan", "index.progress", "index.scan.selected"} <= set(
        description["capabilities"]
    )
    assert not library.exists()
    with LibraryClient(library) as helper:
        assert helper.hello["capabilities"] == description["capabilities"]


def test_helper_inherits_import_paths_without_running_startup_hooks(tmp_path: Path) -> None:
    import venv

    library = tmp_path / "library"
    runtime = tmp_path / "runtime"
    venv.EnvBuilder(with_pip=False).create(runtime)
    interpreter = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site = (
        runtime / "Lib/site-packages"
        if os.name == "nt"
        else runtime / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    (site / "parent-paths.pth").write_text(
        "\n".join(str(Path(path).absolute()) for path in sys.path) + "\n", encoding="utf-8"
    )
    markers = (tmp_path / "pth-executed", tmp_path / "sitecustomize-executed")
    for hook, marker in zip(
        (site / "library-startup.pth", site / "sitecustomize.py"), markers, strict=True
    ):
        hook.write_text(
            f"import pathlib; pathlib.Path({str(marker)!r}).write_text('executed')\n",
            encoding="utf-8",
        )
    script = f"""
import sys
sys.path[:] = {sys.path!r}
from pathlib import Path
from dinkster_library import LibraryClient
with LibraryClient(Path({str(library)!r})) as helper:
    helper.call("projects.register", id="startup", name="Startup")
    print(helper.call("projects.get", id="startup")["project"]["name"])
"""
    environment = dict(os.environ)
    environment.pop("DINKSTER_LIBRARY_COMMAND", None)
    result = subprocess.run(
        [str(interpreter), "-I", "-S", "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
        env=environment,
    )
    assert result.stdout.strip() == "Startup"
    assert not any(marker.exists() for marker in markers)


def test_record_browse_keeps_scope_ownership_filters_and_query_bound_pages(tmp_path: Path) -> None:
    from dinkster_assets import LibraryStore, digest_bytes

    library = tmp_path / "library"
    store = LibraryStore(library / "library.sqlite")
    workflow = "application/x-dinkster-workflow+json"
    try:
        first = store.create(
            "local", "First film", digest_bytes(b"first"), workflow, labels=["film"]
        )
        second = store.create(
            "local", "Second film", digest_bytes(b"second"), workflow, labels=["film"]
        )
        legacy = store.create("local", "Legacy", digest_bytes(b"legacy"), workflow)
        generic = store.create("local", "Film note", digest_bytes(b"note"), "text/plain")
        store.create("remote", "Private film", digest_bytes(b"remote"), workflow)
    finally:
        store.close()
    before = (library / "library.sqlite").read_bytes()
    _stopped_cutover(library)
    with LibraryClient(library) as helper:
        helper.call("projects.register", id="film")
        helper.call("workflows.record", scope="local", id=first.id, revision=0, project="film")
        helper.call("workflows.record", scope="local", id=second.id, revision=0, project="film")
        needs = helper.call("projects.needs", id="film", includeWorkflows=True)
        assert sorted(
            cast("list[dict[str, str]]", needs["workflows"]), key=lambda item: item["id"]
        ) == sorted(
            [
                {"scope": "local", "id": item.id, "digest": item.digest, "name": item.name}
                for item in (first, second)
            ],
            key=lambda item: item["id"],
        )
        assert "workflows" not in helper.call("projects.needs", id="film")
        with pytest.raises(LibraryError) as invalid:
            helper.call("projects.needs", id="film", includeWorkflows="true")
        assert invalid.value.code == "invalid"
        page = helper.call("records.list", scope="local", project="film", limit=1)
        page_records = cast("list[dict[str, object]]", page["records"])
        assert [row["id"] for row in page_records] == [second.id]
        assert page_records == [second.to_wire() | {"project": "film"}]
        assert page["cursor"] is not None
        last = helper.call(
            "records.list", scope="local", project="film", cursor=page["cursor"], limit=2
        )
        assert [row["id"] for row in cast("list[dict[str, object]]", last["records"])] == [first.id]
        assert last["cursor"] is None
        assert (
            helper.call(
                "records.list",
                scope="local",
                project="film",
                after=[second.modified, second.id],
                limit=2,
            )
            == last
        )
        defaults = cast(
            "list[dict[str, object]]",
            helper.call("records.list", scope="local", project="default")["records"],
        )
        assert [row["id"] for row in defaults] == [legacy.id]
        assert defaults[0]["project"] == "default"
        assert (
            helper.call("records.list", scope="local", project="film", mediaType="text/plain")[
                "records"
            ]
            == []
        )
        selected = helper.call(
            "records.list", scope="local", q="FIRST", label="film", mediaType=workflow
        )
        selected_records = cast("list[dict[str, object]]", selected["records"])
        assert [row["id"] for row in selected_records] == [first.id]
        assert selected_records[0]["labels"] == ["film"]
        all_rows = cast(
            "list[dict[str, object]]", helper.call("records.list", scope="local")["records"]
        )
        assert [row["id"] for row in all_rows] == [generic.id, legacy.id, second.id, first.id]
        assert "project" not in all_rows[0]
        for arguments in (
            {"scope": "remote", "project": "film", "cursor": page["cursor"]},
            {"scope": "local", "project": "default", "cursor": page["cursor"]},
            {"scope": "local", "project": "film", "q": "first", "cursor": page["cursor"]},
            {"scope": "local", "cursor": "bad"},
            {"scope": "local", "limit": True},
            {"scope": "local", "limit": 0},
            {"scope": "local", "limit": 201},
            {"scope": "local", "q": 1},
            {"scope": "local", "unknown": "ignored"},
        ):
            with pytest.raises(LibraryError) as invalid:
                helper.call("records.list", **arguments)
            assert invalid.value.code == "invalid"
        with pytest.raises(LibraryError) as unmigrated:
            helper.call("projects.delete", id="film", revision=1)
        assert unmigrated.value.code == "migration"
        assert helper.call("records.list", scope="local", project="film", limit=1) == page
        with pytest.raises(LibraryError) as missing:
            helper.call("records.list", scope="local", project="absent")
        assert missing.value.code == "missing"
    assert (library / "library.sqlite").read_bytes() == before
    with LibraryClient(tmp_path / "empty") as helper:
        assert helper.call("records.list", scope="local") == {"records": [], "cursor": None}
    assert not (tmp_path / "empty" / "library.sqlite").exists()


def test_asset_browse_groups_aliases_and_binds_scope_project_and_filters(tmp_path: Path) -> None:
    from dinkster_assets import AssetRef, LibraryStore, digest_bytes

    library = tmp_path / "library"
    store = LibraryStore(library / "library.sqlite")
    first = AssetRef(digest_bytes(b"first"), "stored.bin", 5, "image/png", "output/stored.bin")
    second = AssetRef(digest_bytes(b"second"), "second.bin", 6, "image/png")
    try:
        original = store.record_asset(
            "local",
            first,
            original_name="first.png",
            kind="media/image",
            origin={"kind": "upload"},
            project="film",
            created=10,
        )
        alias = store.record_asset(
            "local",
            first,
            original_name="alias.png",
            kind="media/image",
            origin={"kind": "produced", "job": "scene", "node": "save"},
            project="film",
            created=30,
        )
        store.record_asset(
            "local",
            second,
            original_name="second.png",
            kind="media/image",
            origin={"kind": "upload"},
            project="film",
            created=20,
        )
        store.record_asset(
            "remote",
            second,
            original_name="private.png",
            kind="media/image",
            origin={"kind": "upload"},
            project="film",
            created=90,
        )
        store.record_asset(
            "local",
            second,
            original_name="other.png",
            kind="media/image",
            origin={"kind": "upload"},
            project="default",
            created=100,
        )
    finally:
        store.close()
    before = (library / "library.sqlite").read_bytes()
    _stopped_cutover(library)
    with LibraryClient(library) as helper:
        helper.call("projects.register", id="film")
        page = helper.call("assets.list", scope="local", project="film", limit=1)
        assets = cast("list[dict[str, object]]", page["assets"])
        assert assets == [
            {
                "asset": first.to_wire(),
                "aliases": ["first.png", "stored.bin", "alias.png"],
                "observations": [original.to_wire(), alias.to_wire()],
            }
        ]
        last = helper.call(
            "assets.list", scope="local", project="film", limit=1, cursor=page["cursor"]
        )
        assert [item["asset"] for item in cast("list[dict[str, object]]", last["assets"])] == [
            second.to_wire()
        ]
        assert last["cursor"] is None
        assert (
            helper.call(
                "assets.list", scope="local", project="film", after=[30, first.digest], limit=1
            )
            == last
        )
        assert (
            helper.call("assets.list", scope="local", project="film", digest=second.digest) == last
        )
        assert (
            helper.call(
                "assets.list",
                scope="local",
                project="film",
                digest="",
                cursor=page["cursor"],
                limit=1,
            )
            == last
        )
        assert (
            helper.call(
                "assets.list",
                scope="local",
                project="film",
                q="FIRST",
                kind="media/image",
                origin="upload",
                since=10,
                until=10,
            )["assets"]
            == assets
        )
        assert (
            helper.call("assets.list", scope="local", project="film", since=11, until=19)["assets"]
            == []
        )
        assert (
            helper.call("assets.list", scope="local", project="film", kind="model/custom")["assets"]
            == []
        )
        for changed in (
            {"scope": "remote"},
            {"project": "default"},
            {"q": "first"},
            {"kind": "media/image"},
            {"origin": "upload"},
            {"since": 0},
            {"until": 200},
        ):
            with pytest.raises(LibraryError) as invalid:
                helper.call(
                    "assets.list",
                    **({"scope": "local", "project": "film", "cursor": page["cursor"]} | changed),
                )
            assert invalid.value.code == "invalid"
        for invalid_query in (
            {"kind": "image"},
            {"since": "10"},
            {"since": True},
            {"since": 20, "until": 10},
            {"limit": 0},
            {"limit": 201},
            {"q": []},
            {"cursor": "bad"},
            {"source": "unrecorded"},
        ):
            with pytest.raises(LibraryError) as invalid:
                helper.call("assets.list", scope="local", **invalid_query)
            assert invalid.value.code == "invalid"
        with pytest.raises(LibraryError) as unmigrated:
            helper.call("projects.delete", id="film", revision=1)
        assert unmigrated.value.code == "migration"
        assert helper.call("assets.list", scope="local", project="film", limit=1) == page
        with pytest.raises(LibraryError) as missing:
            helper.call("assets.list", scope="local", project="absent")
        assert missing.value.code == "missing"
        assert len(cast("list[object]", helper.call("assets.list", scope="local")["assets"])) == 1
    assert (library / "library.sqlite").read_bytes() == before
    with LibraryClient(tmp_path / "empty-assets") as helper:
        assert helper.call("assets.list", scope="local") == {"assets": [], "cursor": None}
    assert not (tmp_path / "empty-assets" / "library.sqlite").exists()


def test_folder_removal_requires_provenance_and_no_project_use(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "film"
    project_root.mkdir()
    user_folder = project_root / "output"
    user_folder.mkdir()
    user_file = user_folder / "user.txt"
    user_file.write_bytes(b"user-owned")
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "untouched.txt"
    outside_file.write_bytes(b"keep outside")
    with LibraryClient(tmp_path / "library") as helper:
        film = cast(
            "dict[str, object]",
            helper.call("projects.register", id="film", filesFolder=str(project_root))["project"],
        )
        helper.call("projects.register", id="other", name="Other project")
        own_folder = project_root / "input"
        (own_folder / "inside.txt").write_bytes(b"remove inside")
        (own_folder / "outside-link").symlink_to(outside, target_is_directory=True)
        listing = helper.call("folders.removal.list")
        revision = listing["revision"]
        rows = cast("list[dict[str, object]]", listing["folders"])
        owned = next(row for row in rows if row["id"] == "film-input")
        assert owned["createdByProject"] == film["uid"]
        assert owned["files"] == 2 and owned["bytes"] == len(b"remove inside")
        with pytest.raises(LibraryError) as used:
            helper.call("folders.removal.delete", id="film-input", revision=revision)
        assert used.value.code == "busy"
        assert (own_folder / "inside.txt").read_bytes() == b"remove inside"
        folders = cast("dict[str, object]", helper.call("folders.projects.get")["folders"])
        helper.call(
            "folders.projects.patch",
            revision=folders["revision"],
            patch={"projects": {"film": [], "other": ["film-input"]}},
            remove=[["inputs", "film"], ["outputs", "film"]],
        )
        with pytest.raises(LibraryError) as used_elsewhere:
            helper.call("folders.removal.delete", id="film-input", revision=revision)
        assert used_elsewhere.value.code == "busy"
        folders = cast("dict[str, object]", helper.call("folders.projects.get")["folders"])
        helper.call(
            "folders.projects.patch",
            revision=folders["revision"],
            patch={"projects": {"other": []}},
        )
        with pytest.raises(LibraryError) as not_created:
            helper.call("folders.removal.delete", id="film-output", revision=revision)
        assert not_created.value.code == "denied"
        assert user_file.read_bytes() == b"user-owned"
        grants = cast("dict[str, object]", helper.call("folders.grants.get")["folders"])
        helper.call(
            "folders.grants.patch",
            revision=grants["revision"],
            patch={"mounts": {"film-input": {"path": str(user_folder)}}},
        )
        revision = helper.call("folders.removal.list")["revision"]
        with pytest.raises(LibraryError) as redirected:
            helper.call("folders.removal.delete", id="film-input", revision=revision)
        assert redirected.value.code == "denied"
        assert user_file.read_bytes() == b"user-owned"
        grants = cast("dict[str, object]", helper.call("folders.grants.get")["folders"])
        helper.call(
            "folders.grants.patch",
            revision=grants["revision"],
            patch={"mounts": {"film-input": {"path": str(own_folder)}}},
        )
        with pytest.raises(LibraryError) as stale:
            helper.call("folders.removal.delete", id="film-input", revision=revision)
        assert stale.value.code == "stale"
        revision = helper.call("folders.removal.list")["revision"]
        with pytest.raises(LibraryError) as selected_again:
            helper.call("folders.removal.delete", id="film-input", revision=revision)
        assert selected_again.value.code == "denied"
        assert (own_folder / "inside.txt").read_bytes() == b"remove inside"
        assert helper.call("folders.removal.forget", id="film-input", revision=revision)["removed"]
        assert own_folder.is_dir()
        assert outside_file.read_bytes() == b"keep outside"
        assert user_file.read_bytes() == b"user-owned"
        grants = cast("dict[str, object]", helper.call("folders.grants.get")["folders"])
        helper.call(
            "folders.grants.patch",
            revision=grants["revision"],
            patch={"mounts": {"film-output": {"mode": "read"}}},
        )
        revision = helper.call("folders.removal.list")["revision"]
        with pytest.raises(LibraryError) as readonly:
            helper.call(
                "folders.removal.delete",
                id="film-output",
                revision=revision,
                confirmation="film-output",
            )
        assert readonly.value.code == "denied"
        assert user_file.read_bytes() == b"user-owned"
        helper.call(
            "folders.grants.patch",
            revision=revision,
            patch={"mounts": {"film-output": {"mode": "readwrite"}}},
        )
        revision = helper.call("folders.removal.list")["revision"]
        with pytest.raises(LibraryError) as wrong_name:
            helper.call(
                "folders.removal.delete", id="film-output", revision=revision, confirmation="output"
            )
        assert wrong_name.value.code == "denied"
        assert user_file.read_bytes() == b"user-owned"
        with pytest.raises(LibraryError) as confirmed:
            helper.call(
                "folders.removal.delete",
                id="film-output",
                revision=revision,
                confirmation="film-output",
            )
        assert confirmed.value.code == "denied"
        assert user_file.read_bytes() == b"user-owned"
        assert outside_file.read_bytes() == b"keep outside"
    with LibraryClient(tmp_path / "library") as helper:
        assert "film-input" not in {
            row["id"]
            for row in cast(
                "list[dict[str, object]]", helper.call("folders.removal.list")["folders"]
            )
        }
        assert user_file.read_bytes() == b"user-owned"


@pytest.mark.parametrize("kind", ["", "model/lora"])
@pytest.mark.parametrize("visibility", ["always-on", "default-on", "opt-in"])
@pytest.mark.parametrize("alias", [False, True])
def test_folder_removal_keeps_enabled_model_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, visibility: str, alias: bool
) -> None:
    from dinkster.model_settings import ModelLocation

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "sentinel.bin").write_bytes(b"keep model data")
    (folder / "custom_weights").mkdir()
    location_path = folder
    if alias:
        location_path = tmp_path / "alias"
        location_path.symlink_to(folder, target_is_directory=True)
    location = ModelLocation("studio", location_path, "read", visibility, kind)
    ids = [mount.id for mount in location.mounts(0, include_absent=True)]
    with LibraryClient(tmp_path / "library") as helper:
        helper.call("projects.register", id="model-user", name="Model project")
        helper.call(
            "folders.grants.patch",
            revision=0,
            patch={"mounts": {"ordinary": {"path": str(folder), "mode": "readwrite"}}},
        )
        helper.call(
            "folders.projects.patch",
            revision=0,
            patch={"shared": [], "projects": {"model-user": ids}},
        )
        helper.call(
            "folders.models.patch",
            revision=0,
            patch={
                "locations": {
                    "studio": {
                        "path": str(location_path),
                        "mode": "read",
                        "visibility": visibility,
                        "kind": kind,
                    }
                }
            },
        )
        preview = helper.call("folders.removal.list", id="ordinary")
        row = next(
            row
            for row in cast("list[dict[str, object]]", preview["folders"])
            if row["id"] == "ordinary"
        )
        expected = ([{"id": "default", "name": "Default"}] if visibility != "opt-in" else []) + [
            {"id": "model-user", "name": "Model project"}
        ]
        assert row["usedBy"] == expected
        with pytest.raises(LibraryError) as used:
            helper.call(
                "folders.removal.delete",
                id="ordinary",
                revision=preview["revision"],
                confirmation="ordinary",
            )
        assert used.value.code == "busy"
        with pytest.raises(LibraryError) as tracked_use:
            helper.call(
                "folders.removal.forget",
                id="ordinary",
                location="studio",
                revision=preview["revision"],
            )
        assert tracked_use.value.code == "busy"
        assert (folder / "sentinel.bin").read_bytes() == b"keep model data"
        helper.call(
            "folders.projects.patch",
            revision=1,
            patch={
                "projects": {"model-user": []},
                "excluded": {"model-user": ids, "default": ids},
            },
        )
        if visibility == "always-on":
            assert (
                next(
                    row
                    for row in cast(
                        "list[dict[str, object]]", helper.call("folders.removal.list")["folders"]
                    )
                    if row["id"] == "ordinary"
                )["usedBy"]
                == expected
            )
            helper.call(
                "folders.models.patch",
                revision=1,
                patch={"locations": {"studio": {"visibility": "opt-in"}}},
            )
        preview = helper.call("folders.removal.list", id="ordinary")
        assert (
            next(
                row
                for row in cast("list[dict[str, object]]", preview["folders"])
                if row["id"] == "ordinary"
            )["usedBy"]
            == []
        )
        with pytest.raises(LibraryError) as not_created:
            helper.call(
                "folders.removal.delete",
                id="ordinary",
                revision=preview["revision"],
                confirmation="ordinary",
            )
        assert not_created.value.code == "denied"
        assert (folder / "sentinel.bin").read_bytes() == b"keep model data"
        helper.call(
            "folders.removal.forget", id="ordinary", location="studio", revision=preview["revision"]
        )
        assert (folder / "sentinel.bin").read_bytes() == b"keep model data"
        assert (
            "ordinary"
            not in cast("dict", helper.call("folders.grants.get")["folders"])["values"]["mounts"]
        )
        assert (
            "studio"
            not in cast("dict", helper.call("folders.models.get")["folders"])["values"]["locations"]
        )


@pytest.mark.parametrize(
    "folder_case",
    [
        "default",
        "later",
        "chosen",
        "existing",
        "nonempty",
        "grant",
        "model",
        "other-grant",
        "other-grant-current",
        "other-child",
        "other-files",
        "replaced",
    ],
)
def test_project_folder_cleanup_removes_only_its_empty_default_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder_case: str
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    parent = tmp_path / "projects" / "film"
    if folder_case == "existing":
        parent.mkdir(parents=True)
    with LibraryClient(tmp_path / "library") as helper:
        helper.call(
            "projects.register",
            id="film",
            filesFolder=str(parent),
            defaultFilesFolder=folder_case != "chosen",
        )
        if folder_case == "nonempty":
            (parent / "keep.txt").write_bytes(b"not a project folder")
        if folder_case == "grant":
            grants = cast("dict[str, object]", helper.call("folders.grants.get")["folders"])
            helper.call(
                "folders.grants.patch",
                revision=grants["revision"],
                patch={"mounts": {"chosen": {"path": str(parent), "mode": "readwrite"}}},
            )
            helper.call(
                "folders.grants.patch",
                revision=cast(int, grants["revision"]) + 1,
                remove=[["mounts", "chosen"]],
            )
        if folder_case == "model":
            # A different library can select the same account-wide model folder.
            with LibraryClient(tmp_path / "other-library") as other:
                other.call(
                    "folders.models.patch",
                    revision=0,
                    patch={"locations": {"chosen": {"path": str(parent), "mode": "readwrite"}}},
                )
                other.call("folders.models.patch", revision=1, remove=[["locations", "chosen"]])
        if folder_case == "other-files":
            with LibraryClient(tmp_path / "other-library") as other:
                other.call("projects.register", id="other", filesFolder=str(parent))
                other.call("projects.delete", id="other", revision=1)
        if folder_case in ("other-grant", "other-grant-current", "other-child"):
            selected = parent / "input" if folder_case == "other-child" else parent
            with LibraryClient(tmp_path / "other-library") as other:
                other.call(
                    "folders.grants.patch",
                    revision=0,
                    patch={"mounts": {"chosen": {"path": str(selected), "mode": "readwrite"}}},
                )
                if folder_case in ("other-grant", "other-child"):
                    other.call("folders.grants.patch", revision=1, remove=[["mounts", "chosen"]])
            if folder_case == "other-child":
                (selected / "keep.txt").write_bytes(b"selected folder contents")
    with LibraryClient(tmp_path / "library") as helper:
        preview = helper.call("projects.removal", id="film")
        if folder_case == "other-child":
            folders = cast("list[dict[str, object]]", preview["folders"])
            assert not next(row for row in folders if row["id"] == "film-input")["canDelete"]
        if folder_case in ("later", "replaced"):
            helper.call("projects.delete", id="film", revision=1)
            assert parent.is_dir()
            if folder_case == "replaced":
                original = parent.with_name("original")
                parent.rename(original)
                parent.mkdir()
                for child in original.iterdir():
                    child.rename(parent / child.name)
            for mount in ("film-output", "film-input"):
                listing = helper.call("folders.removal.list")
                assert helper.call(
                    "folders.removal.delete", id=mount, revision=listing["revision"]
                )["removed"]
        else:
            result = helper.call(
                "projects.delete",
                id="film",
                revision=1,
                deleteFolders=True,
                folderRevision=preview["folderRevision"],
                projectFoldersRevision=preview["projectFoldersRevision"],
            )
            assert all(row["removed"] for row in cast("list[dict[str, object]]", result["folders"]))
    assert parent.exists() == (folder_case not in ("default", "later"))
    assert parent.parent.is_dir()
    if folder_case == "nonempty":
        assert (parent / "keep.txt").read_bytes() == b"not a project folder"
    if folder_case == "other-child":
        assert (parent / "input" / "keep.txt").read_bytes() == b"selected folder contents"


@pytest.mark.parametrize("folder_case", ["complete", "partial", "shared", "user-added", "stale"])
def test_project_folder_cleanup_keeps_protected_files_and_reports_failed_removals(
    tmp_path: Path,
    folder_case: str,
) -> None:
    from tests.platform_support import symlink_or_skip

    if folder_case == "partial" and os.name == "nt":
        pytest.skip("POSIX directory write permission exercises partial removal")
    project_root = tmp_path / "film"
    project_root.mkdir()
    input_folder, output_folder = project_root / "input", project_root / "output"
    if folder_case == "user-added":
        input_folder.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "kept.txt"
    outside_file.write_bytes(b"never follow this link")
    with LibraryClient(tmp_path / "library") as helper:
        helper.call("projects.register", id="film", filesFolder=str(project_root))
        helper.call("projects.register", id="other")
        for folder in (input_folder, output_folder):
            (folder / "data.txt").write_bytes(folder.name.encode())
        symlink_or_skip(output_folder / "outside-link", outside, target_is_directory=True)
        if folder_case == "shared":
            membership = cast("dict[str, object]", helper.call("folders.projects.get")["folders"])
            helper.call(
                "folders.projects.patch",
                revision=membership["revision"],
                patch={"projects": {"other": ["film-output"]}},
            )
        preview = helper.call("projects.removal", id="film")
        if folder_case == "stale":
            helper.call(
                "folders.projects.patch",
                revision=preview["projectFoldersRevision"],
                patch={"projects": {"other": ["film-output"]}},
            )
        if folder_case == "partial":
            input_folder.chmod(0o500)
        arguments = {key: preview[key] for key in ("folderRevision", "projectFoldersRevision")}
        try:
            if folder_case == "stale":
                with pytest.raises(LibraryError) as stale:
                    helper.call(
                        "projects.delete", id="film", revision=1, deleteFolders=True, **arguments
                    )
                assert stale.value.code == "stale"
                assert helper.call("projects.get", id="film")["project"] is not None
                assert (input_folder / "data.txt").read_bytes() == b"input"
                assert (output_folder / "data.txt").read_bytes() == b"output"
                return
            result = helper.call(
                "projects.delete", id="film", revision=1, deleteFolders=True, **arguments
            )
            assert result["deleted"] is True
            assert helper.call("projects.get", id="film") == {"project": None}
            assert helper.call("projects.get", id="other")["project"] is not None
            results = {row["id"]: row for row in cast("list[dict[str, object]]", result["folders"])}
            assert input_folder.exists() == (folder_case in ("partial", "user-added"))
            assert output_folder.exists() == (folder_case == "shared")
            if folder_case == "partial":
                assert results["film-input"]["removed"] is False
                assert results["film-input"]["remainingFiles"] == 1
                assert (input_folder / "data.txt").read_bytes() == b"input"
            if folder_case == "user-added":
                assert "film-input" not in results
                assert (input_folder / "data.txt").read_bytes() == b"input"
            if folder_case == "shared":
                assert "film-output" not in results
                assert (output_folder / "data.txt").read_bytes() == b"output"
            grants = cast("list[dict[str, object]]", helper.call("folders.removal.list")["folders"])
            assert {row["id"] for row in grants} == {
                name
                for name, kept in (
                    ("film-input", input_folder.exists()),
                    ("film-output", output_folder.exists()),
                )
                if kept
            }
            assert outside_file.read_bytes() == b"never follow this link"
        finally:
            if input_folder.exists():
                input_folder.chmod(0o700)


def test_project_registration_allocates_known_folders_and_retains_them(
    tmp_path: Path,
) -> None:
    from dinkster_assets import MountConfiguration, MountDef, MountTable, digest_bytes
    from dinkster_server.history import HistoryRecord

    from dinkster.mounts_api import MountService

    old_output = tmp_path / "old-output"
    old_output.mkdir()
    with LibraryClient(tmp_path / "library") as helper:
        MountConfiguration.load(helper).save(
            (
                MountDef("output", old_output, "readwrite"),
                MountDef("film-output", tmp_path / "unrelated"),
                MountDef("film-input", tmp_path / "unrelated-input"),
                MountDef("existing-input", tmp_path / "input-conflict" / "input"),
            ),
            output_mount="output",
        )
        helper.call("folders.grants.patch", revision=1, patch={"future": "keep grants"})
        legacy = helper.call("projects.register", id="legacy")
        created: dict[str, dict[str, object]] = {}
        for identifier in ("film", "portraits"):
            parent = tmp_path / identifier
            document = cast(
                "dict[str, object]",
                helper.call("projects.register", id=identifier, filesFolder=str(parent))["project"],
            )
            created[identifier] = document
            assert document["filesFolder"] == str(parent)
            assert document["folder"] == str(parent / "output")
            assert (parent / "output").is_dir()
            assert (parent / "input").is_dir()
        service = MountService(MountTable(), library=helper)
        for identifier, mount_id in (("film", "film-output-2"), ("portraits", "portraits-output")):
            context = service.project_context(identifier)
            assert context.output_mount == mount_id
            assert service.table.get(mount_id) == MountDef(
                mount_id, tmp_path / identifier / "output", "readwrite"
            )
            assert mount_id not in service.project_context("legacy").mounts
            input_id = "film-input-2" if identifier == "film" else "portraits-input"
            assert service.projects.input(identifier, None) == input_id
            assert service.table.get(input_id) == MountDef(
                input_id, tmp_path / identifier / "input", "readwrite"
            )
            assert input_id in context.mounts
            assert input_id not in service.project_context("legacy").mounts
        grants = cast("dict[str, object]", helper.call("folders.get")["grants"])
        assert cast("dict[str, object]", grants["values"])["future"] == "keep grants"
        baseline, cursor = helper.call("folders.get"), helper.call("changes.head")["cursor"]
        assert helper.call(
            "projects.register", id="film", filesFolder=str(tmp_path / "ignored")
        ) == {"project": created["film"]}
        assert (
            helper.call("projects.register", id="legacy", filesFolder=str(tmp_path / "unused"))
            == legacy
        )
        assert not (tmp_path / "ignored").exists()
        assert not (tmp_path / "unused").exists()
        assert helper.call("folders.get") == baseline
        assert helper.call("changes", cursor=cursor)["items"] == []
        blocked = tmp_path / "blocked"
        blocked.write_bytes(b"not a directory")
        for path in (
            "relative",
            42,
            str(tmp_path / "film"),
            str(tmp_path / "input-conflict"),
            str(blocked),
        ):
            with pytest.raises(LibraryError) as invalid:
                helper.call("projects.register", id="refused", filesFolder=path)
            assert invalid.value.code == "invalid"
            assert helper.call("projects.get", id="refused") == {"project": None}
            assert helper.call("folders.get") == baseline
            assert helper.call("changes", cursor=cursor)["items"] == []
        payload = tmp_path / "film" / "output" / "retained.bin"
        payload.write_bytes(b"keep after deletion")
        input_payload = tmp_path / "film" / "input" / "retained.bin"
        input_payload.write_bytes(b"keep source after deletion")
        digest = digest_bytes(payload.read_bytes())
        observation = {
            "id": "12" * 16,
            "asset": {
                "digest": digest,
                "name": "retained.bin",
                "size": payload.stat().st_size,
                "mediaType": "application/octet-stream",
                "virtualPath": "mounts/film-output-2/retained.bin",
            },
            "originalName": "Kept.bin",
            "kind": "media/binary",
            "origin": {"kind": "produced", "job": "film", "node": "save"},
            "project": "film",
            "created": 10.0,
            "futureField": {"keep": True},
        }
        helper.call("assets.record", scope="local", observation=observation)
        helper.call("assets.record", scope="private", observation=observation | {"id": "34" * 16})
        named = cast(
            "dict[str, object]",
            helper.call(
                "records.create",
                scope="local",
                project="film",
                record={
                    "name": "Retained file",
                    "digest": digest,
                    "mediaType": "application/octet-stream",
                },
            )["record"],
        )
        saved_ids: list[object] = []
        for kind in ("workflow", "board"):
            record = cast(
                "dict[str, object]",
                helper.call(
                    "records.create",
                    scope="local",
                    project="film",
                    record={
                        "name": kind,
                        "digest": "blake3:" + "ab" * 32,
                        "mediaType": f"application/x-dinkster-{kind}+json",
                    },
                )["record"],
            )
            saved_ids.append(record["id"])
        for identifier in ("film", "portraits"):
            helper.call(
                "history.append",
                scope="local",
                project=identifier,
                record=HistoryRecord(
                    run_id=identifier,
                    scope="local",
                    client_id="editor",
                    job_id=identifier,
                    state="completed",
                    priority=0,
                    submitted_at=1,
                    started_at=2,
                    finished_at=3,
                ).to_wire()
                | {"assetDigests": []},
            )
        preview = helper.call("projects.removal", id="film")
        assert (preview["workflows"], preview["boards"], preview["history"]) == (1, 1, 1)
        assert {
            row["id"]
            for row in cast("list[dict[str, object]]", preview["folders"])
            if row["canDelete"]
        } == {"film-input-2", "film-output-2"}
        assert helper.call("projects.delete", id="film", revision=1) == {"deleted": True}
        assert helper.call("projects.get", id="film") == {"project": None}
        assert helper.call("history.get", scope="local", id="film") == {"record": None}
        assert helper.call("history.get", scope="local", id="portraits")["record"] is not None
        for identifier in saved_ids:
            assert helper.call("records.get", scope="local", id=identifier) == {"record": None}
        retained = cast(
            "dict[str, object]", helper.call("records.get", scope="local", id=named["id"])["record"]
        )
        assert retained == named | {"project": "", "revision": 2}
        assert helper.call("records.list", scope="local", project="legacy")["records"] == [retained]
        assert helper.call("assets.list", scope="local", project="legacy")["assets"] == []
        folders = cast("dict[str, object]", helper.call("folders.projects.get")["folders"])
        helper.call(
            "folders.projects.patch",
            revision=folders["revision"],
            patch={"projects": {"legacy": ["film-output-2"]}},
        )
        rows = cast(
            "list[dict[str, object]]",
            helper.call("assets.list", scope="local", project="legacy")["assets"],
        )
        assert len(rows) == 1 and rows[0]["observations"] == [observation | {"project": ""}]
        replacement = cast(
            "dict[str, object]", helper.call("projects.register", id="film")["project"]
        )
        assert replacement["uid"] != created["film"]["uid"]
        assert helper.call("assets.list", scope="local", project="film")["assets"] == []
        assert helper.call("projects.usage", id="film") == {"outputs": 0, "bytes": 0}
        assert helper.call("projects.delete", id="film", revision=1) == {"deleted": True}
        assert payload.read_bytes() == b"keep after deletion"
        assert input_payload.read_bytes() == b"keep source after deletion"
        after = helper.call("folders.get")
        assert after["grants"] == baseline["grants"]
        membership = cast(
            "dict[str, object]", cast("dict[str, object]", after["projects"])["values"]
        )
        for key in ("projects", "inputs", "outputs"):
            assert "film" not in cast("dict[str, object]", membership[key])
        assert helper.call("projects.get", id="legacy") == legacy
    with LibraryClient(tmp_path / "library") as reopened:
        assert reopened.call("projects.get", id="film") == {"project": None}
        assert reopened.call("projects.get", id="portraits") == {"project": created["portraits"]}
        assert reopened.call("folders.get") == after
        assert payload.read_bytes() == b"keep after deletion"
        assert input_payload.read_bytes() == b"keep source after deletion"
    portrait_file = tmp_path / "portraits" / "output" / "retained.bin"
    portrait_file.write_bytes(b"keep after old deletion migrates")
    with closing(sqlite3.connect(tmp_path / "library" / "records.sqlite")) as database, database:
        database.execute(
            "UPDATE projects SET document=json_set(document,'$.deleted',1) WHERE id='portraits'"
        )
    with LibraryClient(tmp_path / "library") as migrated:
        assert migrated.call("projects.get", id="portraits") == {"project": None}
        assert migrated.call("history.get", scope="local", id="portraits") == {"record": None}
        assert cast("dict[str, object]", migrated.call("folders.get")["grants"]) == after["grants"]
        assert portrait_file.read_bytes() == b"keep after old deletion migrates"
        assert migrated.call("projects.get", id="legacy") == legacy


def test_project_id_reuse_after_forgetting_retained_folders(tmp_path: Path) -> None:
    with LibraryClient(tmp_path / "library") as helper:
        old = cast(
            "dict[str, object]",
            helper.call("projects.register", id="film", filesFolder=str(tmp_path / "first"))[
                "project"
            ],
        )
        retained = tmp_path / "first" / "output" / "retained.bin"
        retained.write_bytes(b"keep original bytes")
        helper.call("projects.delete", id="film", revision=1)
        grants = cast("dict[str, object]", helper.call("folders.grants.get")["folders"])
        helper.call(
            "folders.grants.patch",
            revision=grants["revision"],
            patch={},
            remove=[["mounts", "film-input"], ["mounts", "film-output"]],
        )
        new = cast(
            "dict[str, object]",
            helper.call("projects.register", id="film", filesFolder=str(tmp_path / "second"))[
                "project"
            ],
        )
        assert new["uid"] != old["uid"]
        rows = cast(
            "list[dict[str, object]]", helper.call("projects.removal", id="film")["folders"]
        )
        assert {row["path"] for row in rows} == {
            str(tmp_path / "second" / "input"),
            str(tmp_path / "second" / "output"),
        }
        assert all(row["createdByProject"] == new["uid"] and row["canDelete"] for row in rows)
        assert retained.read_bytes() == b"keep original bytes"


def test_project_registration_and_revision_conflicts(tmp_path: Path) -> None:
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        with ThreadPoolExecutor(2) as pool:
            registered = list(
                pool.map(
                    lambda client: client.call("projects.register", id="film", name="Film"),
                    (first, second),
                )
            )
        assert registered[0] == registered[1]
        assert first.call("projects.register", id="film", name="Ignored") == registered[0]
        assert "changes.head" in cast("list[str]", first.hello["capabilities"])
        cursor = first.call("changes.head")["cursor"]
        assert second.call("changes", cursor=cursor) == {"items": [], "cursor": cursor}
        renamed = second.call("projects.patch", id="film", revision=1, patch={"name": "New"})
        delta = cast("list[dict[str, object]]", first.call("changes", cursor=cursor)["items"])
        assert len(delta) == 1
        assert {key: delta[0][key] for key in ("kind", "id", "revision")} == {
            "kind": "project",
            "id": "film",
            "revision": 2,
        }
        assert first.call("changes.head") == {"cursor": delta[0]["cursor"]}
        assert cast("dict[str, object]", renamed["project"])["revision"] == 2
        assert first.call("projects.get", id="film") == renamed
        with pytest.raises(LibraryError) as stale:
            first.call("projects.patch", id="film", revision=1, patch={"name": "Lost"})
        assert stale.value.code == "stale"
        with pytest.raises(LibraryError) as protected:
            first.call("projects.delete", id="default", revision=1)
        assert protected.value.code == "invalid"
        assert first.call("projects.list", limit=1)["cursor"] == "default"
        assert (
            len(
                cast(
                    "list[object]", first.call("projects.list", cursor="default", limit=1)["items"]
                )
            )
            == 1
        )
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("projects.get", id="film") == renamed
    assert not (tmp_path / "library.sqlite").exists()


def test_project_identity_fields_filters_and_permanent_deletion(tmp_path: Path) -> None:
    with LibraryClient(tmp_path / "first") as first, LibraryClient(tmp_path / "second") as second:
        default = cast("dict[str, object]", first.call("projects.get", id="default")["project"])
        other = cast("dict[str, object]", second.call("projects.get", id="default")["project"])
        assert str(uuid.UUID(cast(str, default["uid"]))) == default["uid"]
        assert default["uid"] != other["uid"]
        for identifier in ("a", "0", "a" * 64):
            assert first.call("projects.register", id=identifier)["project"] is not None
        for identifier in ("", "a" * 65, "Film", "-film", "film_name", "film/name"):
            with pytest.raises(LibraryError) as invalid:
                first.call("projects.register", id=identifier)
            assert invalid.value.code == "invalid"
        registered = cast(
            "dict[str, object]", first.call("projects.register", id="film", name="Film")["project"]
        )
        patched = cast(
            "dict[str, object]",
            first.call(
                "projects.patch",
                id="film",
                revision=1,
                patch={
                    "packs": {"extra": ["grain", "color"]},
                    "environment": {"id": "editing", "lastSnapshot": "12", "lastRunAt": "now"},
                    "accountProject": {"issuer": "https://example.test", "id": "shared-film"},
                },
            )["project"],
        )
        assert patched["uid"] == registered["uid"]
        assert patched["created"] == registered["created"]
        assert patched["revision"] == 2
        assert patched["packs"] == {"extra": ["grain", "color"], "allInstalled": True}
        assert patched["accountProject"] == {"issuer": "https://example.test", "id": "shared-film"}
        assert first.call("projects.list", environment="editing")["items"] == [patched]
        assert first.call("projects.list", environment="other")["items"] == []
        updated = cast(
            "dict[str, object]",
            first.call(
                "projects.patch",
                id="film",
                revision=2,
                patch={"environment": {"lastSnapshot": "13"}},
            )["project"],
        )
        assert updated["environment"] == {"id": "editing", "lastSnapshot": "13", "lastRunAt": "now"}
        for patch in ({"uid": other["uid"]}, {"packs": {"extra": [3]}}, {"environment": {"id": 2}}):
            with pytest.raises(LibraryError) as invalid:
                first.call("projects.patch", id="film", revision=3, patch=patch)
            assert invalid.value.code == "invalid"
        assert first.call("projects.get", id="film")["project"] == updated
        assert first.call("projects.delete", id="film", revision=3) == {"deleted": True}
        assert first.call("projects.get", id="film") == {"project": None}
        assert first.call("projects.list", environment="editing")["items"] == []
        assert (
            first.call("projects.list", environment="editing", includeDeleted=True)["items"] == []
        )
        changes = cast("list[dict[str, object]]", first.call("changes")["items"])
        film_changes = [change["revision"] for change in changes if change["id"] == "film"]
        assert film_changes == [1, 2, 3, 4]
    with LibraryClient(tmp_path / "first") as reopened:
        assert reopened.call("projects.get", id="film") == {"project": None}
        with pytest.raises(LibraryError) as retired:
            reopened.call("projects.register", id="film", name="Old film", browserImport=True)
        assert retired.value.code == "retired"
        assert reopened.call("projects.get", id="film") == {"project": None}
        fresh = cast("dict[str, object]", reopened.call("projects.register", id="film")["project"])
        assert fresh["uid"] != registered["uid"]
        assert fresh["revision"] == 1
    with LibraryClient(tmp_path / "first") as reopened:
        with pytest.raises(LibraryError) as retired:
            reopened.call("projects.register", id="film", name="Old film", browserImport=True)
        assert retired.value.code == "retired"
        assert reopened.call("projects.get", id="film")["project"] == fresh
        assert reopened.call("records.list", scope="local", project="film")["records"] == []
        recovered = cast(
            "dict[str, object]",
            reopened.call("projects.register", id="photo", name="Photo", browserImport=True)[
                "project"
            ],
        )
        assert recovered["name"] == "Photo"


def test_project_environment_selection_does_not_copy_another_environments_run(
    tmp_path: Path,
) -> None:
    with LibraryClient(tmp_path) as helper:
        assert "projects.environment-selection" in cast("list[str]", helper.hello["capabilities"])
        helper.call("projects.register", id="film")
        recorded = cast(
            "dict[str, object]",
            helper.call(
                "projects.patch",
                id="film",
                revision=1,
                patch={"environment": {"id": "editing", "lastSnapshot": "12", "lastRunAt": "now"}},
            )["project"],
        )
        selected = cast(
            "dict[str, object]",
            helper.call(
                "projects.patch",
                id="film",
                revision=2,
                patch={"environment": {"id": "fork"}},
            )["project"],
        )
        assert selected["environment"] == {"id": "fork", "lastSnapshot": None, "lastRunAt": None}
        assert helper.call("projects.list", environment="fork")["items"] == [selected]
        assert helper.call("projects.list", environment="editing")["items"] == []
        for environment in (
            {"lastSnapshot": "3"},
            {"lastRunAt": "later"},
            {"id": "other", "lastSnapshot": "3"},
            {"id": "", "lastSnapshot": None, "lastRunAt": None},
        ):
            with pytest.raises(LibraryError) as invalid:
                helper.call(
                    "projects.patch", id="film", revision=3, patch={"environment": environment}
                )
            assert invalid.value.code == "invalid"
            assert helper.call("projects.get", id="film")["project"] == selected
        with pytest.raises(LibraryError) as stale:
            helper.call(
                "projects.patch", id="film", revision=2, patch={"environment": {"id": "editing"}}
            )
        assert stale.value.code == "stale"
        settled = cast(
            "dict[str, object]",
            helper.call(
                "projects.patch",
                id="film",
                revision=3,
                patch={"environment": {"lastSnapshot": "3", "lastRunAt": "later"}},
            )["project"],
        )
        assert settled["environment"] == {"id": "fork", "lastSnapshot": "3", "lastRunAt": "later"}
        same = cast(
            "dict[str, object]",
            helper.call(
                "projects.patch", id="film", revision=4, patch={"environment": {"id": "fork"}}
            )["project"],
        )
        assert same["environment"] == settled["environment"]
        settled = same
        assert recorded["environment"] == {
            "id": "editing",
            "lastSnapshot": "12",
            "lastRunAt": "now",
        }
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("projects.get", id="film")["project"] == settled


def test_api_removal_impact_pages_engines_and_their_projects(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    register = tomllib.loads((root / "docs/library-api.toml").read_text())
    with LibraryClient(tmp_path) as helper:
        version = register["versions"][str(helper.hello["apiMax"])]
        assert set(version["capabilities"]) == set(cast("list[str]", helper.hello["capabilities"]))
        assert (root / version["adapter"]).is_file()
        for environment, api in (("alpha", 1), ("middle", 2), ("omega", 3)):
            helper.call(
                "engines.seen",
                environment=environment,
                snapshot="10",
                engineVersion=f"build-{api}",
                apiVersion=api,
            )
        for identifier, snapshot in (("film", "10"), ("later", "11"), ("deleted", "10")):
            helper.call("projects.register", id=identifier, name=identifier.title())
            helper.call(
                "projects.patch",
                id=identifier,
                revision=1,
                patch={
                    "environment": {"id": "alpha", "lastSnapshot": snapshot, "lastRunAt": "now"}
                },
            )
        helper.call("projects.delete", id="deleted", revision=2)
        cursor: object = None
        items: list[dict[str, object]] = []
        while True:
            page = helper.call("compatibility.affected", apiMin=2, apiMax=2, limit=1, cursor=cursor)
            rows = cast("list[dict[str, object]]", page["items"])
            assert len(rows) == 1
            items.extend(rows)
            cursor = page["cursor"]
            if cursor is None:
                break
        assert [(row["kind"], row.get("id"), row.get("environment")) for row in items] == [
            ("project", "film", "alpha"),
            ("snapshot", None, "alpha"),
            ("snapshot", None, "omega"),
        ]
        assert items[0]["name"] == "Film"
        assert [(row["snapshot"], row["apiVersion"]) for row in items[1:]] == [("10", 1), ("10", 3)]
        assert helper.call("compatibility.affected", apiMin=1, apiMax=3)["items"] == []
        with pytest.raises(LibraryError) as invalid:
            helper.call("compatibility.affected", apiMin=3, apiMax=2)
        assert invalid.value.code == "invalid"


def test_helpers_share_verified_hashes_across_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_assets import digest_bytes

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    path = tmp_path / "model.bin"
    path.write_bytes(b"first model bytes")
    created = path.stat()
    # Keep modification and creation times distinct for Windows stat/fstat.
    os.utime(path, ns=(created.st_atime_ns, created.st_mtime_ns + 2_000_000_000))
    with LibraryClient(tmp_path / "first") as first, LibraryClient(tmp_path / "second") as second:
        with ThreadPoolExecutor(2) as pool:
            results = list(
                pool.map(lambda client: client.call("index.hash", path=str(path)), (first, second))
            )
        assert [result["digest"] for result in results] == [digest_bytes(b"first model bytes")] * 2
        assert sorted(result["hashed"] for result in results) == [False, True]
        assert first.call("index.hash", path=str(path)) == {
            "digest": digest_bytes(b"first model bytes"),
            "hashed": False,
        }
        before = path.stat()
        path.write_bytes(b"other model bytes")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        assert second.call("index.hash", path=str(path)) == {
            "digest": digest_bytes(b"other model bytes"),
            "hashed": True,
        }
        assert first.call("index.hash", path=str(path)) == {
            "digest": digest_bytes(b"other model bytes"),
            "hashed": False,
        }
        for invalid in ("relative.bin", str(tmp_path / "missing.bin"), str(tmp_path)):
            with pytest.raises(LibraryError):
                first.call("index.hash", path=invalid)
        assert first.call("projects.get", id="default")["project"] is not None
    with LibraryClient(tmp_path / "third") as third:
        assert third.call("index.hash", path=str(path)) == {
            "digest": digest_bytes(b"other model bytes"),
            "hashed": False,
        }


def _finished_scan(client: LibraryClient, **arguments: object) -> dict[str, object]:
    result = client.call("index.scan", **arguments)
    deadline = time.monotonic() + 15
    while result["state"] in ("queued", "scanning") and time.monotonic() < deadline:
        assert client.call("projects.get", id="default")["project"] is not None
        time.sleep(0.02)
        result = client.call("index.progress", id=result["id"])
    assert result["state"] == "complete", result
    return result


def test_helper_scans_share_account_hashes_and_publish_unchanged_worker_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_assets import IndexedAssetResolver, digest_bytes

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    root = tmp_path / "models"
    root.mkdir()
    (root / "first.bin").write_bytes(b"first model")
    (root / "second.bin").write_bytes(b"a different second model")
    for ignored in (".hidden.bin", "put_model_here", "pending.partial", "Thumbs.db"):
        (root / ignored).write_bytes(b"not an asset")
    outputs = [tmp_path / name / "worker-state" / "models.json" for name in ("one", "two", "three")]
    with LibraryClient(tmp_path / "one") as first, LibraryClient(tmp_path / "two") as second:
        with ThreadPoolExecutor(2) as pool:
            results = list(
                pool.map(
                    lambda pair: _finished_scan(pair[0], root=str(root), output=str(pair[1])),
                    ((first, outputs[0]), (second, outputs[1])),
                )
            )
        assert sum(cast(int, result["hashed"]) for result in results) == 2
        assert [result["filesDone"] for result in results] == [2, 2]
        for output in outputs[:2]:
            rows = json.loads(output.read_text("utf-8"))
            assert set(rows) == {"first.bin", "second.bin"}
            resolver = IndexedAssetResolver(root, index_path=output)
            for name in ("first.bin", "second.bin"):
                expected = digest_bytes((root / name).read_bytes())
                assert rows[name]["digest"] == expected
                assert resolver.resolve(expected) == root / name
        assert _finished_scan(first, root=str(root), output=str(outputs[2]))["hashed"] == 0
        (root / "second.bin").write_bytes(b"changed second model")
        changed = _finished_scan(second, root=str(root), output=str(outputs[1]))
        assert changed["hashed"] == 1
        rows = json.loads(outputs[1].read_text("utf-8"))
        assert rows["second.bin"]["digest"] == digest_bytes(b"changed second model")
        assert rows["second.bin"]["missingVersions"][0]["digest"] == digest_bytes(
            b"a different second model"
        )
        before_selection = outputs[1].read_bytes()
        (root / "selected.bin").write_bytes(b"only the selected new file")
        (root / "unselected.bin").write_bytes(b"must not be scanned yet")
        selected = _finished_scan(
            second, root=str(root), output=str(outputs[1]), relative="selected.bin"
        )
        assert (selected["filesDone"], selected["hashed"]) == (1, 1)
        rows = json.loads(outputs[1].read_text("utf-8"))
        assert "unselected.bin" not in rows
        for name, row in json.loads(before_selection).items():
            assert rows[name] == row
        assert rows["selected.bin"]["digest"] == digest_bytes(b"only the selected new file")
        assert (
            _finished_scan(first, root=str(root), output=str(outputs[0]), relative="selected.bin")[
                "hashed"
            ]
            == 0
        )
        for excluded in (".hidden.bin", "pending.partial", "missing.bin"):
            result = _finished_scan(
                second, root=str(root), output=str(outputs[1]), relative=excluded
            )
            assert (result["filesDone"], result["hashed"]) == (0, 0)
        for unsafe in ("../outside.bin", "/absolute.bin", "C:/outside.bin", "a/../first.bin"):
            with pytest.raises(LibraryError) as invalid:
                second.call("index.scan", root=str(root), output=str(outputs[1]), relative=unsafe)
            assert invalid.value.code == "invalid"
        (root / "first.bin").unlink()
        assert _finished_scan(first, root=str(root), output=str(outputs[0]))["hashed"] == 1
        assert json.loads(outputs[0].read_text("utf-8"))["first.bin"]["missing"] is True


@pytest.mark.parametrize("override", (False, True))
def test_folder_reading_waits_for_all_local_runs_but_download_hashing_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: bool
) -> None:
    from dataclasses import replace

    from dinkster_assets import digest_bytes
    from dinkster_library.reading import executing_workflow

    from dinkster.model_settings import ModelSettings

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    root = tmp_path / "models"
    root.mkdir()
    content = b"background file that must wait for execution"
    (root / "model.bin").write_bytes(content)
    download = tmp_path / "download.bin"
    download.write_bytes(b"download verification is independent")
    output = tmp_path / "index.json"

    def until(client: LibraryClient, identifier: object, expected: str) -> dict[str, object]:
        deadline = time.monotonic() + 15
        progress: dict[str, object] = {}
        while time.monotonic() < deadline:
            progress = client.call("index.progress", id=identifier)
            if progress["state"] == expected:
                return progress
            assert progress["state"] != "failed", progress
            time.sleep(0.02)
        pytest.fail(f"scan did not reach {expected}: {progress}")

    with (
        LibraryClient(tmp_path / "library") as client,
        LibraryClient(tmp_path / "other-library") as peer,
    ):
        ModelSettings((), None, library=client).save(ModelSettings.load(client).revision)
        with executing_workflow():
            with executing_workflow():
                result = client.call("index.scan", root=str(root), output=str(output))
                waiting = until(client, result["id"], "waiting")
                assert waiting["filesDone"] == waiting["hashed"] == 0
                assert not output.exists()
                with pytest.raises(LibraryError) as busy:
                    client.call("index.scan", root=str(root), output=str(output))
                assert busy.value.code == "busy"
                assert client.call("index.hash", path=str(download))["digest"] == digest_bytes(
                    download.read_bytes()
                )
                assert client.call("projects.register", id="while-waiting")["project"] is not None
            assert client.call("index.progress", id=result["id"])["state"] == "waiting"
            # Use a different root so this observes execution, not the first scan's root lock.
            other_root = tmp_path / "other-models"
            other_root.mkdir()
            (other_root / "second.bin").write_bytes(b"different model")
            independent = peer.call(
                "index.scan", root=str(other_root), output=str(tmp_path / "independent.json")
            )
            assert until(peer, independent["id"], "waiting")["filesDone"] == 0
            if override:
                settings = ModelSettings.load(client)
                replace(settings, read_folders_while_running=True).save(settings.revision)
                assert ModelSettings.load(client).read_folders_while_running
                complete = until(client, result["id"], "complete")
        complete = until(client, result["id"], "complete")
        until(peer, independent["id"], "complete")
        assert complete["filesDone"] == complete["hashed"] == 1
        assert json.loads(output.read_text())["model.bin"]["digest"] == digest_bytes(content)


def test_scan_pauses_between_files_when_execution_starts_mid_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_assets import digest_bytes
    from dinkster_library.reading import executing_workflow
    from filelock import FileLock

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "account"))
    root = tmp_path / "models"
    root.mkdir()
    contents = {"a.bin": b"already admitted file", "b.bin": b"next file waits"}
    for name, data in contents.items():
        (root / name).write_bytes(data)
    first_open, second_open = tmp_path / "first-open", tmp_path / "second-open"
    gate = tmp_path / "read-gate.lock"
    output = tmp_path / "index.json"
    command = f"""
import os, runpy, sys
from pathlib import Path
from filelock import FileLock

def observe(event, arguments):
    if event != "open" or not isinstance(arguments[0], (str, os.PathLike)):
        return
    path = Path(arguments[0])
    if path == Path({str(root / "a.bin")!r}):
        Path({str(first_open)!r}).touch()
        with FileLock({str(gate)!r}, timeout=15):
            pass
    elif path == Path({str(root / "b.bin")!r}):
        Path({str(second_open)!r}).touch()

sys.addaudithook(observe)
runpy.run_module("dinkster_library", run_name="__main__")
"""
    with LibraryClient(tmp_path / "library", command=[sys.executable, "-c", command]) as helper:
        with FileLock(gate) as held:
            result = helper.call("index.scan", root=str(root), output=str(output))
            deadline = time.monotonic() + 15
            while not first_open.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert first_open.exists()
            with executing_workflow():
                held.release()
                while result["state"] != "waiting" and time.monotonic() < deadline:
                    result = helper.call("index.progress", id=result["id"])
                    assert result["state"] not in ("complete", "failed"), result
                    time.sleep(0.01)
                assert result["state"] == "waiting", result
                assert result["filesDone"] == result["hashed"] == 1
                assert not second_open.exists()
        deadline = time.monotonic() + 15
        while result["state"] != "complete" and time.monotonic() < deadline:
            result = helper.call("index.progress", id=result["id"])
            time.sleep(0.01)
        assert result["state"] == "complete", result
        assert result["hashed"] == 2
        assert {name: row["digest"] for name, row in json.loads(output.read_text()).items()} == {
            name: digest_bytes(data) for name, data in contents.items()
        }


def test_helper_scan_wait_keeps_requests_live_and_resumes_committed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from filelock import FileLock

    home = tmp_path / "account"
    monkeypatch.setenv("DINKSTER_HOME", str(home))
    root = tmp_path / "models"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (root / "first.bin").write_bytes(b"committed before shutdown")
    (nested / "second.bin").write_bytes(b"not yet read before shutdown")
    locks = home / "index-locks"
    locks.mkdir(parents=True)
    key = hashlib.sha256(os.path.normcase(str(nested.resolve())).encode("utf-8")).hexdigest()
    output = tmp_path / "worker-state" / "models.json"
    with FileLock(locks / f"{key}.lock"):
        with LibraryClient(tmp_path / "library") as client:
            result = client.call("index.scan", root=str(root), output=str(output))
            deadline = time.monotonic() + 10
            while result["filesDone"] != 1 and time.monotonic() < deadline:
                time.sleep(0.02)
                result = client.call("index.progress", id=result["id"])
            assert result["filesDone"] == 1
            assert result["hashed"] == 1
            assert result["state"] == "scanning"
            with pytest.raises(LibraryError) as busy:
                client.call("index.scan", root=str(root), output=str(output))
            assert busy.value.code == "busy"
            assert client.call("projects.register", id="while-scanning")["project"] is not None
        # EOF must stop a helper even while its scan thread waits for a folder lock.
    with LibraryClient(tmp_path / "library") as restarted:
        result = _finished_scan(restarted, root=str(root), output=str(output))
        assert result["filesDone"] == 2
        assert result["hashed"] == 1
        assert restarted.call("projects.get", id="while-scanning")["project"] is not None


def test_helper_imports_verified_indexes_but_rehashes_stale_or_unverified_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_assets import AssetWriter, LocalAssetLibrary, MountDef, MountTable, digest_bytes

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "fresh-account"))
    root = tmp_path / "models"
    root.mkdir()
    path = root / "model.bin"
    path.write_bytes(b"original model")
    legacy = tmp_path / "library" / "asset-indexes" / "models.json"
    assert LocalAssetLibrary(root, index_path=legacy).scan() == 1
    original = legacy.read_bytes()
    mounts = MountTable()
    mounts.add(MountDef("models", root, mode="readwrite", kind="model/checkpoint"))
    written = AssetWriter(mounts).save_bytes(
        {"mount": "models", "prefix": "new"}, b"written without a scan", suffix=".bin"
    )
    output = tmp_path / "library" / "worker-state" / "models.json"
    with LibraryClient(tmp_path / "library") as client:
        assert (
            _finished_scan(client, root=str(root), output=str(output), legacy=[str(legacy)])[
                "hashed"
            ]
            == 0
        )
        assert legacy.read_bytes() == original
        rows = json.loads(output.read_text("utf-8"))
        assert rows[written.name]["digest"] == written.digest
        assert isinstance(rows[written.name]["publishedAtNs"], int)
        before = path.stat()
        path.write_bytes(b"changed model with a different length")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert (
            _finished_scan(client, root=str(root), output=str(output), legacy=[str(legacy)])[
                "hashed"
            ]
            == 1
        )
        assert json.loads(output.read_text("utf-8"))["model.bin"]["digest"] == digest_bytes(
            path.read_bytes()
        )
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "another-fresh-account"))
    metadata = path.stat()
    legacy.write_text(
        json.dumps(
            {
                "model.bin": {
                    "digest": digest_bytes(b"wrong bytes"),
                    "size": metadata.st_size,
                    "mtimeNs": metadata.st_mtime_ns,
                }
            }
        ),
        "utf-8",
    )
    with LibraryClient(tmp_path / "other-library") as client:
        result = _finished_scan(
            client, root=str(root), output=str(tmp_path / "other-output.json"), legacy=[str(legacy)]
        )
        assert result["hashed"] == 1
        assert json.loads((tmp_path / "other-output.json").read_text("utf-8"))["model.bin"][
            "digest"
        ] == digest_bytes(path.read_bytes())


def test_shipped_list_is_a_copy_safe_hint_not_a_content_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    from dinkster_assets import IndexedAssetResolver, LocalAssetLibrary, digest_bytes
    from dinkster_assets.integrity import AssetIntegrityError, open_verified

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "fresh-account"))
    prepared = tmp_path / "prepared-models"
    prepared.mkdir()
    contents = {
        "valid.bin": b"a prepared model",
        "wrong.bin": b"original bytes",
        "resized.bin": b"old size",
        "retimed.bin": b"same size, new time",
        "invalid.bin": b"bad digest row",
    }
    for name, data in contents.items():
        (prepared / name).write_bytes(data)
    assert LocalAssetLibrary(prepared).scan() == len(contents)
    root = tmp_path / "copied-models"
    shutil.copytree(prepared, root, copy_function=shutil.copy2)
    shipped = root / ".dinkster-asset-index.json"
    original = json.loads(shipped.read_text("utf-8"))
    assert original["valid.bin"]["verification"]["inode"] != (root / "valid.bin").stat().st_ino
    preview = tmp_path / "first-worker-state" / "models.json"
    with LibraryClient(tmp_path / "first-library") as client:
        initial = _finished_scan(client, root=str(root), output=str(preview))
        assert (initial["filesDone"], initial["hashed"]) == (5, 0)
        catalog = LocalAssetLibrary(root, index_path=preview)
        assert catalog.refresh_index() == 5
        assert {entry.digest for entry in catalog.entries()} == {
            digest_bytes(data) for data in contents.values()
        }
    metadata = (root / "wrong.bin").stat()
    (root / "wrong.bin").write_bytes(b"replaced bytes")
    os.utime(root / "wrong.bin", ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    (root / "resized.bin").write_bytes(b"a new and larger model")
    metadata = (root / "retimed.bin").stat()
    os.utime(root / "retimed.bin", ns=(metadata.st_atime_ns, metadata.st_mtime_ns + 2_000_000_000))
    original["invalid.bin"]["digest"] = "not-a-digest"
    shipped.write_text(json.dumps(original), "utf-8")
    shipped_bytes = shipped.read_bytes()
    output = tmp_path / "worker-state" / "models.json"
    with LibraryClient(tmp_path / "library") as client:
        result = _finished_scan(client, root=str(root), output=str(output))
        assert (result["filesDone"], result["hashed"]) == (5, 3)
        rows = json.loads(output.read_text("utf-8"))
        resolver = IndexedAssetResolver(root, index_path=output)
        for name in ("valid.bin", "wrong.bin"):
            digest = digest_bytes(contents[name])
            assert rows[name]["digest"] == digest
            assert "verification" not in rows[name]
            resolution = resolver.resolve_asset(digest)
            assert resolution is not None
            assert resolution.path == root / name
            assert resolution.verification is None
            if name == "wrong.bin":
                with pytest.raises(AssetIntegrityError, match="digest_mismatch"):
                    open_verified(resolution.path, digest, resolution.verification)
            else:
                with open_verified(resolution.path, digest, resolution.verification) as handle:
                    assert handle.read() == contents[name]
        for name in ("resized.bin", "retimed.bin", "invalid.bin"):
            assert rows[name]["digest"] == digest_bytes((root / name).read_bytes())
            assert "verification" in rows[name]
        # Selected resolution must hash a hinted file, not promote its copied metadata.
        selected = _finished_scan(client, root=str(root), output=str(output), relative="wrong.bin")
        assert selected["hashed"] == 1
        rows = json.loads(output.read_text("utf-8"))
        assert rows["wrong.bin"]["digest"] == digest_bytes(b"replaced bytes")
        assert "verification" in rows["wrong.bin"]
        assert client.call("index.hash", path=str(root / "valid.bin")) == {
            "digest": digest_bytes(contents["valid.bin"]),
            "hashed": True,
        }
        assert _finished_scan(client, root=str(root), output=str(output))["hashed"] == 0
        assert shipped.read_bytes() == shipped_bytes
        # A replacement list cannot downgrade a known changed file to a hint.
        (root / "valid.bin").write_bytes(b"changed prepared model")
        metadata = (root / "valid.bin").stat()
        original["valid.bin"].update(size=metadata.st_size, mtimeNs=metadata.st_mtime_ns)
        shipped.write_text(json.dumps(original), "utf-8")
        shipped_bytes = shipped.read_bytes()
        assert _finished_scan(client, root=str(root), output=str(output))["hashed"] == 1
        assert json.loads(output.read_text("utf-8"))["valid.bin"]["digest"] == digest_bytes(
            b"changed prepared model"
        )
        assert shipped.read_bytes() == shipped_bytes


def test_rejected_api_does_not_open_library(tmp_path: Path) -> None:
    with pytest.raises(LibraryError, match="offers 1 to 1") as failure:
        LibraryClient(tmp_path, api=9)
    assert failure.value.code == "api"
    assert not (tmp_path / "records.sqlite").exists()


@pytest.mark.parametrize("exit_kind", ("graceful", "killed"))
def test_helper_reads_keep_permanent_ownership_through_drain_and_crash(
    tmp_path: Path, exit_kind: str
) -> None:
    from dinkster_library._helper_locks import Coordination
    from filelock import FileLock, Timeout

    unrelated = tmp_path / f"helper-{uuid.uuid4()}.lock"
    unrelated.write_bytes(b"not a helper lock")
    idle = tmp_path / f"helper-{uuid.uuid4()}.lock"
    idle.touch()
    legacy = tmp_path / f"helper-{uuid.uuid4()}.lock"
    legacy.touch()
    _stopped_cutover(tmp_path)
    assert not idle.exists() and not legacy.exists()

    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        lifetime = tmp_path / "records-lifetime.lock"
        gate = tmp_path / "records-format.lock"
        identities = [(path.stat().st_dev, path.stat().st_ino) for path in (gate, lifetime)]
        with pytest.raises(Timeout):
            FileLock(lifetime, preserve_lock_file=True).acquire(timeout=0)
        if exit_kind == "killed":
            os.kill(second.pid, signal.SIGTERM)
        second.close()
        with pytest.raises(Timeout):
            FileLock(lifetime, preserve_lock_file=True).acquire(timeout=0)
        for _ in range(5):
            with LibraryClient(tmp_path) as replacement:
                assert replacement.call("projects.get", id="default")["project"] is not None
                assert set(tmp_path.glob("helper-*.lock")) == {unrelated}
            assert first.call("projects.get", id="default")["project"] is not None
            assert identities == [
                (path.stat().st_dev, path.stat().st_ino) for path in (gate, lifetime)
            ]

        if os.name != "nt":
            stopped = False
            try:
                with Coordination(tmp_path).admission() as coordination:
                    # Do not suspend a helper while its background drain holds admission.
                    os.kill(first.pid, signal.SIGSTOP)
                    stopped = True
                    _, status = os.waitpid(first.pid, os.WUNTRACED)
                    assert os.WIFSTOPPED(status)
                    coordination.publish("maintenance", operation="cutover")
            finally:
                if stopped:
                    os.kill(first.pid, signal.SIGCONT)
            with pytest.raises(LibraryError, match="cutover"):
                first.call("projects.register", id="must-not-write")
            _stopped_cutover(tmp_path)
            assert first.call("projects.get", id="must-not-write")["project"] is None

        # The live helper must drain before the new helper can upgrade this fixture.
        with closing(sqlite3.connect(tmp_path / "records.sqlite")) as database, database:
            database.executescript(
                "DROP INDEX projects_uid; DROP INDEX workflow_project;"
                "UPDATE metadata SET minimum_code=1; PRAGMA user_version=1;"
            )
        with LibraryClient(tmp_path) as upgraded:
            assert upgraded.hello["format"] == 2
            assert upgraded.call("projects.get", id="default")["project"] is not None
        assert first.call("projects.get", id="default")["project"] is not None
        assert identities == [(path.stat().st_dev, path.stat().st_ino) for path in (gate, lifetime)]
        if exit_kind == "killed":
            os.kill(first.pid, signal.SIGTERM)
        first.close()

    with FileLock(lifetime, preserve_lock_file=True):
        pass
    assert set(tmp_path.glob("helper-*.lock")) == {unrelated}
    assert unrelated.read_bytes() == b"not a helper lock"

    missing_gate = tmp_path / "missing-gate"
    with LibraryClient(missing_gate) as warm:
        (missing_gate / "records-format.lock").unlink()
        deadline = time.monotonic() + 5.0
        while True:
            try:
                with FileLock(
                    missing_gate / "records-lifetime.lock", preserve_lock_file=True
                ).acquire(timeout=0):
                    break
            except Timeout:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)
        assert not (missing_gate / "records-format.lock").exists()
        (missing_gate / "records-format.lock").write_bytes(b"\x00corrupt\n")
        with pytest.raises(LibraryError) as failed:
            warm.call("projects.get", id="default")
        assert failed.value.code == "recovery"


@pytest.mark.parametrize("hold_backup", [False, True])
def test_format_upgrade_backs_up_committed_records(tmp_path: Path, hold_backup: bool) -> None:
    document = {
        "id": "film",
        "uid": "42145cb2-30fd-43b6-a2bd-9abb20bcae86",
        "name": "Film",
        "revision": 7,
        "deleted": False,
        "packs": {"extra": []},
        "futureField": {"keep": True},
    }
    with closing(sqlite3.connect(tmp_path / "records.sqlite")) as database, database:
        database.executescript(
            "CREATE TABLE metadata (minimum_code INTEGER NOT NULL);"
            "INSERT INTO metadata VALUES (1);"
            "CREATE TABLE projects (id TEXT PRIMARY KEY, document TEXT NOT NULL);"
            "CREATE TABLE changes (sequence INTEGER PRIMARY KEY AUTOINCREMENT, "
            "kind TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL);"
            "CREATE TABLE workflow_facts (scope TEXT NOT NULL,id TEXT NOT NULL,"
            "project TEXT NOT NULL,document TEXT NOT NULL,PRIMARY KEY(scope,id));"
            "CREATE TABLE engines (environment TEXT NOT NULL,snapshot TEXT NOT NULL,"
            "document TEXT NOT NULL,PRIMARY KEY(environment,snapshot));"
            "PRAGMA user_version=1;"
        )
        database.execute("INSERT INTO projects VALUES (?,?)", ("film", json.dumps(document)))
    _stopped_cutover(tmp_path)
    previous_backups = []
    for index in range(3):
        previous = tmp_path / "backups" / f"before-format-1-{index}" / "records.sqlite"
        previous.parent.mkdir(parents=True)
        with (
            closing(sqlite3.connect(tmp_path / "records.sqlite")) as source,
            closing(sqlite3.connect(previous)) as backup,
        ):
            source.backup(backup)
        timestamp = (index + 1) * 1_000_000_000
        os.utime(previous, ns=(timestamp, timestamp))
        previous_backups.append(previous)
    held = sqlite3.connect(previous_backups[0]) if hold_backup else None
    try:
        with LibraryClient(tmp_path) as helper:
            assert helper.hello["format"] == 2
            assert helper.call("projects.get", id="film") == {
                "project": {**document, "lastOpenedAt": None, "folder": None}
            }
            changed = helper.call(
                "projects.patch", id="film", revision=7, patch={"name": "Renamed"}
            )
            assert cast("dict[str, object]", changed["project"])["futureField"] == {"keep": True}
        deferred = hold_backup and os.name == "nt"
        assert len(list((tmp_path / "backups").glob("*/records.sqlite"))) == (4 if deferred else 3)
        assert previous_backups[0].exists() == deferred
    finally:
        if held is not None:
            held.close()
    with LibraryClient(tmp_path) as helper:
        assert (
            cast("dict[str, object]", helper.call("projects.get", id="film")["project"])["name"]
            == "Renamed"
        )
    backups = list((tmp_path / "backups").glob("*/records.sqlite"))
    assert len(backups) == 3
    assert not previous_backups[0].exists()
    assert all(path.exists() for path in previous_backups[1:])
    newest = next(path for path in backups if path not in previous_backups)
    with closing(sqlite3.connect(newest)) as backup:
        assert backup.execute("PRAGMA user_version").fetchone()[0] == 1
        assert backup.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert (
            json.loads(
                backup.execute("SELECT document FROM projects WHERE id='film'").fetchone()[0]
            )
            == document
        )
    with LibraryClient(tmp_path):
        pass
    assert list((tmp_path / "backups").glob("*/records.sqlite")) == backups
    assert not (tmp_path / "library.sqlite").exists()


def test_client_refuses_pipe_reuse_after_a_malformed_framed_reply(tmp_path: Path) -> None:
    program = """import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if request["operation"] == "broken":
        print(json.dumps({"chunk": "eA==", "offset": 1, "complete": False}), flush=True)
    else:
        print(json.dumps({"result": {"capabilities": ["transport.chunks"]}}), flush=True)
"""
    with LibraryClient(tmp_path, command=[sys.executable, "-c", program]) as client:
        with pytest.raises(LibraryError) as broken:
            client.call("broken")
        assert broken.value.code == "disconnected"
        with pytest.raises(LibraryError) as reuse:
            client.call("hello")
        assert reuse.value.code == "disconnected"


def test_client_keeps_ordinary_calls_compatible_with_helpers_without_chunks(tmp_path: Path) -> None:
    program = """import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if request["operation"] == "hello":
        result = {"apiMin": 1, "apiMax": 1, "capabilities": []}
    else:
        assert "progress" not in request
        result = {"arguments": request["arguments"], "transport": request.get("transport")}
    print(json.dumps({"result": result}), flush=True)
"""
    with LibraryClient(tmp_path, command=[sys.executable, "-c", program]) as client:
        assert client.call("echo", text="unchanged") == {
            "arguments": {"text": "unchanged"},
            "transport": None,
        }
        assert client.call("references.collect", vaults=[]) == {
            "arguments": {"vaults": []},
            "transport": None,
        }
        with pytest.raises(LibraryError) as oversized:
            client.call("echo", text="x" * (17 * 1024 * 1024))
        assert oversized.value.code == "message"
        assert client.call("echo", text="still usable")["arguments"] == {"text": "still usable"}


def test_pipe_chunks_are_atomic_ordered_and_disappear_with_their_helper(tmp_path: Path) -> None:
    from threading import Timer

    process = subprocess.Popen(
        [sys.executable, "-m", "dinkster_library", "--library", str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stdout is not None
    request = b'{"api":1,"operation":"projects.register","arguments":{"id":"chunked"}}\n'
    watchdog = Timer(30, process.kill)
    watchdog.start()

    def frame(data: bytes, offset: object, complete: object) -> None:
        assert process.stdin is not None
        process.stdin.write(
            json.dumps(
                {
                    "chunk": base64.b64encode(data).decode(),
                    "offset": offset,
                    "complete": complete,
                }
            ).encode()
            + b"\n"
        )
        process.stdin.flush()

    try:
        with LibraryClient(tmp_path) as reader:
            for wrong_offset, final in ((1, True), (True, True), (1, False)):
                frame(request[:20], 0, False)
                assert reader.call("projects.get", id="chunked") == {"project": None}
                frame(request[20:] if final else request[20:40], wrong_offset, final)
                reply = json.loads(process.stdout.readline())
                assert reply["error"]["code"] == "message"
                if not final:
                    frame(request[40:], 40, True)
                    process.stdin.write(b'{"api":1,"operation":"hello","arguments":{}}\n')
                    process.stdin.flush()
                    assert json.loads(process.stdout.readline())["result"]["apiMin"] == 1
                assert reader.call("projects.get", id="chunked") == {"project": None}
            for invalid in (b"{\n", b"[]\n", b'{"padding":"' + b"x" * (16 * 1024 * 1024) + b'"}\n'):
                frame(request[:20], 0, False)
                frame(request[20:40], 1, False)
                assert json.loads(process.stdout.readline())["error"]["code"] == "message"
                if len(invalid) > 16 * 1024 * 1024:
                    process.stdin.write(invalid[:-3])
                    process.stdin.flush()
                    assert json.loads(process.stdout.readline())["error"]["code"] == "message"
                    process.stdin.write(invalid[-3:])
                else:
                    process.stdin.write(invalid)
                    process.stdin.flush()
                    assert json.loads(process.stdout.readline())["error"]["code"] == "message"
                process.stdin.write(b'{"api":1,"operation":"hello","arguments":{}}\n')
                process.stdin.flush()
                assert json.loads(process.stdout.readline())["result"]["apiMin"] == 1
                assert reader.call("projects.get", id="chunked") == {"project": None}
            frame(request[:20], 0, False)
            frame(request[20:], 20, True)
            assert json.loads(process.stdout.readline())["result"]["project"]["id"] == "chunked"
            # A normal API 1 caller still gets normal JSON lines after a transfer.
            process.stdin.write(b'{"api":1,"operation":"hello","arguments":{}}\n')
            process.stdin.flush()
            assert json.loads(process.stdout.readline())["result"]["apiMin"] == 1
            pending = request.replace(b"chunked", b"unfinished")
            frame(pending[:20], 0, False)
            process.stdin.close()
            assert process.wait(timeout=2) == 0
            assert reader.call("projects.get", id="unfinished") == {"project": None}
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdin.close()
        process.stdout.close()


def test_pipe_eof_stops_helper_while_write_is_blocked(tmp_path: Path) -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "dinkster_library", "--library", str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stdout is not None
    db = None
    try:
        process.stdin.write(b'{"api":1,"operation":"hello","arguments":{}}\n')
        process.stdin.flush()
        assert json.loads(process.stdout.readline())["result"]["apiMin"] == 1
        db = sqlite3.connect(tmp_path / "records.sqlite")
        db.execute("BEGIN IMMEDIATE")
        process.stdin.write(
            b'{"api":1,"operation":"projects.register","arguments":{"id":"blocked"}}\n'
        )
        process.stdin.flush()
        # Let the request reach SQLite's busy wait; the held write lock is
        # the timing control, not a deadline on how quickly the write runs.
        time.sleep(0.2)
        assert process.poll() is None
        process.stdin.close()
        assert process.wait(timeout=2) == 0
        db.rollback()
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("SELECT id FROM projects WHERE id='blocked'").fetchone() is None
    finally:
        if db is not None:
            db.close()
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdin.close()
        process.stdout.close()


def test_settings_patch_preserves_peer_fields_and_refuses_stale_writers(tmp_path: Path) -> None:
    key = {"environment": "engine-one"}
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        first.call(
            "settings.patch",
            **key,
            revision=0,
            patch={"logging": {"level": "info", "future": None}, "other": [1, False]},
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            writes = [
                pool.submit(
                    client.call,
                    "settings.patch",
                    **key,
                    revision=1,
                    patch={"logging": {"level": value}},
                )
                for client, value in ((first, "debug"), (second, "warning"))
            ]
            winners = []
            for future in writes:
                try:
                    winners.append(future.result())
                except LibraryError as exc:
                    assert exc.code == "stale"
        assert len(winners) == 1
        record = cast("dict[str, object]", winners[0]["settings"])
        values = cast("dict[str, object]", record["values"])
        assert values["other"] == [1, False]
        assert cast("dict[str, object]", values["logging"])["future"] is None
        assert second.call("settings.get", **key) == winners[0]
        assert second.call("settings.get", pack="engine-one")["settings"] == {
            "pack": "engine-one",
            "revision": 0,
            "values": {},
        }
        before = first.call("changes")
        with pytest.raises(LibraryError) as invalid:
            first.call(
                "settings.patch",
                **key,
                revision=2,
                patch={"uncommitted": True},
                remove=[["other", "bad"]],
            )
        assert invalid.value.code == "invalid"
        assert second.call("changes") == before
        assert second.call("settings.get", **key) == winners[0]
        first.call("settings.patch", **key, revision=2, remove=[["logging", "level"]])
    with LibraryClient(tmp_path) as restarted:
        assert restarted.call("settings.get", **key)["settings"] == {
            **key,
            "revision": 3,
            "values": {"logging": {"future": None}, "other": [1, False]},
        }


def test_settings_refuse_growth_before_committing_an_unreadable_record(tmp_path: Path) -> None:
    identity = {"environment": 'record"' + "\\" * 100}
    values = {"first": "a" * (600 * 1024), "second": ""}
    result = {"settings": {**identity, "revision": 2, "values": values}}
    overhead = len(json.dumps({"result": result}).encode("utf-8")) + 1
    values["second"] = "b" * (1024 * 1024 - overhead)
    assert len(json.dumps({"result": result}).encode("utf-8")) + 1 == 1024 * 1024
    with LibraryClient(tmp_path) as helper:
        helper.call("settings.patch", **identity, revision=0, patch={"first": values["first"]})
        assert (
            helper.call(
                "settings.patch", **identity, revision=1, patch={"second": values["second"]}
            )
            == result
        )
        before = helper.call("changes")
        with pytest.raises(LibraryError) as oversized:
            helper.call(
                "settings.patch", **identity, revision=2, patch={"second": values["second"] + "b"}
            )
        assert oversized.value.code == "invalid"
        assert helper.call("settings.get", **identity) == result
        assert helper.call("changes") == before
    with LibraryClient(tmp_path) as restarted:
        assert restarted.call("settings.get", **identity) == result
        assert restarted.call("settings.patch", **identity, revision=2, remove=[["second"]]) == {
            "settings": {**identity, "revision": 3, "values": {"first": values["first"]}}
        }


@pytest.mark.parametrize("filename", ["settings.json", "pack-settings/example.json"])
def test_settings_refuse_unmigrated_files_without_hiding_them(
    tmp_path: Path, filename: str
) -> None:
    legacy = tmp_path / filename
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text('{"existing-preference": true}\n')
    before = legacy.read_bytes()
    with LibraryClient(tmp_path) as helper:
        for operation in ("settings.get", "settings.patch"):
            arguments: dict[str, object] = {"environment": "existing"}
            if operation == "settings.patch":
                arguments.update(revision=0, patch={})
            with pytest.raises(LibraryError) as blocked:
                helper.call(operation, **arguments)
            assert blocked.value.code == "migration"
    assert legacy.read_bytes() == before


def test_acquisition_receipts_are_shared_immutable_and_query_bound_paged(
    tmp_path: Path,
) -> None:
    digest, other_digest = "blake3:" + "ab" * 32, "blake3:" + "cd" * 32
    receipt = {
        "version": 1,
        "receiptId": "12" * 16,
        "digest": digest,
        "sizeBytes": 0,
        "sourceType": "declarative-resolver",
        "sourceId": "index-one",
        "sourceRevision": "v1",
        "listedUrl": "https://example.invalid/listed",
        "finalUrl": "https://mirror.invalid/bytes",
        "fetchedAt": 12.0,
        "futureField": {"preserve": True},
    }
    with LibraryClient(tmp_path) as first, LibraryClient(tmp_path) as second:
        assert "sources.receipts" in cast("list[str]", first.hello["capabilities"])
        assert first.call("sources.receipts.get", receiptId="12" * 16) == {"receipt": None}
        assert first.call("sources.receipts.list")["items"] == []
        with ThreadPoolExecutor(max_workers=2) as executor:
            writes = [
                executor.submit(helper.call, "sources.receipts.put", receipt=receipt)
                for helper in (first, second)
            ]
            assert sorted(cast("bool", write.result()["created"]) for write in writes) == [
                False,
                True,
            ]
        assert second.call("sources.receipts.get", receiptId="12" * 16) == {"receipt": receipt}
        changes = first.call("changes")
        for position, change in enumerate(
            (
                {"futureField": {"preserve": 1}},
                {"fetchedAt": 13.0},
                {"digest": other_digest},
                {"version": True},
                {"receiptId": "bad"},
                {"sizeBytes": True},
                {"sizeBytes": -1},
                {"sourceType": "unknown"},
                {"sourceId": " untrimmed"},
                {"sourceRevision": "bad\n"},
                {"listedUrl": "http://example.invalid/bytes"},
                {"finalUrl": "https://example.invalid/bytes?private=value"},
                {"finalUrl": "https://example.invalid/bytes#fragment"},
                {"finalUrl": "https://example.invalid:invalid/bytes"},
                {"fetchedAt": True},
                {"fetchedAt": -1.0},
                {"fetchedAt": 10**400},
                {"futureField": "x" * (128 * 1024)},
            )
        ):
            candidate = {**receipt, **({"receiptId": "56" * 16} if position >= 3 else {}), **change}
            with pytest.raises(LibraryError) as invalid:
                first.call("sources.receipts.put", receipt=candidate)
            assert invalid.value.code == ("conflict" if position < 3 else "invalid")
        assert first.call("sources.receipts.get", receiptId="12" * 16) == {"receipt": receipt}
        assert first.call("changes") == changes
        later = {**receipt, "receiptId": "34" * 16}
        unrelated = {**receipt, "receiptId": "23" * 16, "digest": other_digest}
        for document in (later, unrelated):
            second.call("sources.receipts.put", receipt=document)
        page = first.call("sources.receipts.list", digest=digest, limit=1)
        assert page["items"] == [receipt]
        assert page["cursor"] is not None
        next_page = second.call(
            "sources.receipts.list", digest=digest, limit=1, cursor=page["cursor"]
        )
        assert next_page == {"items": [later], "cursor": None}
        with pytest.raises(LibraryError) as wrong_digest:
            first.call("sources.receipts.list", digest=other_digest, cursor=page["cursor"])
        assert wrong_digest.value.code == "invalid"
        assert first.call("sources.receipts.list", digest=other_digest) == {
            "items": [unrelated],
            "cursor": None,
        }
        assert first.call("sources.receipts.list")["items"] == [receipt, unrelated, later]
        for limit in (True, 0, 101):
            with pytest.raises(LibraryError):
                first.call("sources.receipts.list", limit=limit)
        with pytest.raises(LibraryError):
            first.call("sources.receipts.get", receiptId="12" * 16, scope="private")
        events = [
            item
            for item in cast("list[dict[str, object]]", first.call("changes")["items"])
            if item["kind"] == "acquisition-receipt"
        ]
        assert [(item["id"], item["revision"]) for item in events] == [
            ("12" * 16, 1),
            ("34" * 16, 1),
            ("23" * 16, 1),
        ]
    with LibraryClient(tmp_path) as reopened:
        assert reopened.call("sources.receipts.get", receiptId="12" * 16) == {"receipt": receipt}
        assert reopened.call("sources.receipts.list", digest=digest)["items"] == [receipt, later]


@pytest.mark.parametrize(
    "filename",
    [
        "provenance.json",
        "resolver-indexes.json",
        "public-acquisition-receipts.json",
    ],
)
def test_source_receipts_refuse_to_hide_legacy_sources(tmp_path: Path, filename: str) -> None:
    path = tmp_path / filename
    path.write_text('{"existing": true}\n')
    original = path.read_bytes()
    with LibraryClient(tmp_path) as helper:
        for operation, arguments in (
            ("sources.receipts.put", {"receipt": {}}),
            ("sources.receipts.get", {"receiptId": "12" * 16}),
            ("sources.receipts.list", {}),
        ):
            with pytest.raises(LibraryError) as refusal:
                helper.call(operation, **arguments)
            assert refusal.value.code == "migration"
    assert path.read_bytes() == original
