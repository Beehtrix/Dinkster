"""Exercise the issuer without contacting a remote or creating any tag refs."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from scripts.staging import release_pair as issuer

COMMIT = "a" * 40
ANNOTATION = json.dumps({"seal": {"commit": "b" * 40}}).encode()
PAIR = {"main-example": b'"engine"', "tools-example": b'"tools"'}


@pytest.fixture
def desk(monkeypatch):
    monkeypatch.setattr(issuer, "release_pair", lambda *_: (COMMIT, PAIR))
    remote = {issuer.BRANCH: "c" * 40}
    objects = {}
    pushes = []

    def output(args, *, input=None):
        match args[1]:
            case "ls-remote":
                return "".join(f"{oid}\t{ref}\n" for ref, oid in remote.items()).encode()
            case "cat-file":
                return objects[args[-1]]
            case "var":
                return b"fixture"
            case "mktag":
                oid = str(len(objects) + 1) * 40
                objects[oid] = input
                return oid.encode()
            case _:
                raise AssertionError(args)

    def run(args, **kwargs):
        if args[0] == "gh":
            return subprocess.CompletedProcess(args, 1, b'{"status":"404"}')
        if args[1] in {"fetch", "merge-base"}:
            return
        assert args[:5] == ["git", "push", "--atomic", "--no-follow-tags", issuer.REMOTE]
        updates = {ref: oid for oid, ref in (s.split(":") for s in args[5:])}
        assert not remote.keys() & updates.keys()
        pushes.append(set(updates))
        remote.update(updates)

    monkeypatch.setattr(issuer, "subprocess", Mock(check_output=output, run=run))
    return remote, objects, pushes


def test_issue_only_missing_tags_and_never_trigger_preview(desk):
    remote, _, pushes = desk
    issuer.preflight(ANNOTATION, "", b"", b"", issue=False)
    assert not pushes
    issuer.preflight(ANNOTATION, "", b"", b"", issue=True)
    assert pushes == [{"refs/tags/main-example", "refs/tags/tools-example"}]
    del remote["refs/tags/main-example"]
    issuer.preflight(ANNOTATION, "", b"", b"", issue=True)
    issuer.preflight(ANNOTATION, "", b"", b"", issue=True)
    assert pushes[1:] == [{"refs/tags/main-example"}]


@pytest.mark.parametrize("failure", ["message", "target", "release", "preview"])
def test_stop_on_conflict_or_started_publication(desk, monkeypatch, failure):
    remote, objects, pushes = desk
    issuer.preflight(ANNOTATION, "", b"", b"", issue=True)
    del remote["refs/tags/tools-example"]
    oid = remote["refs/tags/main-example"]
    if failure == "message":
        objects[oid] += b"changed"
    elif failure == "target":
        objects[oid] = objects[oid].replace(COMMIT.encode(), b"d" * 40)
    elif failure == "release":
        monkeypatch.setattr(issuer, "release_exists", lambda tag: tag == "tools-example")
    else:
        tag = "engine-node-declaration-preview-" + COMMIT
        remote["refs/tags/" + tag] = "e" * 40
        objects["e" * 40] = f"object {COMMIT}\ntype commit\ntag {tag}\n\n".encode() + ANNOTATION
    with pytest.raises(ValueError, match="conflicting|original run"):
        issuer.preflight(ANNOTATION, "", b"", b"", issue=True)
    assert len(pushes) == 1
