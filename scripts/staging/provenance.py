"""Check retained publisher proofs against independently reviewed workflow identities."""

import json
import re
from pathlib import Path

from pypi_attestations import Distribution, Provenance
from sigstore.models import Bundle
from sigstore.verify import Verifier, policy

from scripts.build_release import PUBLISHED_PROJECTS, sha256

REF = "refs/heads/feature/node-declaration"
INFERENCE = "dinkster-inference"
FRONTEND = "dinkster-frontend"
COMPILER = "dinkster-workflow"
RUNTIME = "dinkster-workflow-runtime"
ROLES = {
    **dict.fromkeys(PUBLISHED_PROJECTS, "engine"),
    FRONTEND: "editor",
    COMPILER: "editor",
    RUNTIME: "runtime",
    INFERENCE: "inference",
}


def publisher(role: str, expected: dict):
    repo = {"engine": "Dinkster", "selection": "Dinkster", "inference": INFERENCE}.get(
        role, "Dinkster-Frontend"
    )
    source = f"https://github.com/Kosinkadink/{repo}"
    workflow = "release" if role == "inference" else f"stage-{role}"
    commit = expected["commit"]
    ref = REF
    if role == "inference":
        ref = "refs/tags/v" + expected["version"]
    elif role == "editor":
        ref = "refs/tags/node-declaration-preview-" + expected["version"]
    elif role == "engine":
        ref = "refs/tags/engine-node-declaration-artifacts-" + commit
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("producer requires a reviewed full commit")
    return policy.AllOf(
        [
            policy.Identity(
                identity=f"{source}/.github/workflows/{workflow}.yml@{ref}",
                issuer="https://token.actions.githubusercontent.com",
            ),
            policy.OIDCSourceRepositoryURI(source),
            policy.OIDCSourceRepositoryDigest(commit),
            policy.OIDCSourceRepositoryRef(ref),
            policy.OIDCBuildSignerDigest(commit),
            policy.OIDCRunnerEnvironment("github-hosted"),
            policy.OIDCBuildTrigger("push"),
            policy.OIDCRunInvocationURI(
                f"{source}/actions/runs/{expected['run']}/attempts/{expected['attempt']}"
            ),
        ]
    )


def verify(path: Path, role: str, expected: dict, proof: bytes) -> None:
    identity = publisher(role, expected)
    if role == "inference" and expected.get("publisher") == "pypi":
        [bundle] = Provenance.model_validate_json(proof).attestation_bundles
        [attestation] = bundle.attestations
        kind, _ = attestation.verify(identity, Distribution.from_file(path), offline=True)
        if kind != "https://docs.pypi.org/attestations/publish/v1":
            raise ValueError("expected a PyPI publish attestation")
        return
    media, data = Verifier.production(offline=True).verify_dsse(Bundle.from_json(proof), identity)
    statement = json.loads(data)
    if (
        media != "application/vnd.in-toto+json"
        or statement["_type"] != "https://in-toto.io/Statement/v1"
        or statement["predicateType"] != "https://slsa.dev/provenance/v1"
        or statement["predicate"]["buildDefinition"]["buildType"]
        != "https://actions.github.io/buildtypes/workflow/v1"
        or [s["digest"] for s in statement["subject"] if s["name"] == path.name]
        != [{"sha256": sha256(path)}]
    ):
        raise ValueError(f"unverified build subject: {path.name}")
