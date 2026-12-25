# Development release handoff

Nothing here updates a channel or uses release signing keys. The reviewed
`inputs.json` names the editor, private runtime and inference publishers.
The paired engine job consumes the attested editor. Collect the ten wheels
and four publisher bundles (`editor.json`, `runtime.json`, `engine.json`,
and `inference.json`) in `inputs`. The retained inference pin uses its PyPI
publish proof; new dev tags use the release workflow's build attestation.
Use Python 3.12 with
the checkout's supervisor, pypi-attestations 0.0.32, sigstore 4.6.0 and
botocore 1.45.7. Run from the repository root.

1. `python -m scripts.staging.assemble inputs bases cache --engine engine.json`
   checks the independent producer identities, resolves the scoped lock and
   validates all pinned base manifests. Review `cache/selection.json` before
   landing it as `scripts/staging/selection.json` on `feature/node-declaration`.
2. Put the reviewed seal run, attempt and commit in a local JSON object at
   `scripts/staging/seal.json` with keys `run`, `attempt` and `commit`. Place the
   resulting `staging.pub`, `selection.signed.json` and attestation bundle
   `selection.proof.json` in `cache`. Run `python -m scripts.staging.restore
   cache --handoff` offline. Independently confirm the printed SHA256 and
   inspect `python -I scripts/staging/upload.py cache SHA256` before upload.
3. **Stop until live approval.** The prefix is `dev/v1/`, not staging.
   Only the authorized operator runs the same command with `--upload` in a
   trusted local terminal. Supply the account, existing releases bucket and
   R2 pair at the hidden prompts only. The helper derives separate 15-minute
   PutObject sessions locally, creates each exact key conditionally and checks
   its public bytes. A conflict is acceptable only for identical content.
   Stop on any error; never grant wider permissions or overwrite a key.
   `--check-public` needs no credential. Run `python -m unittest
   scripts.staging.test_upload` to exercise the protocol with dummy inputs.
4. `python -m scripts.staging.restore fresh --cold cache/transfer.json SHA256
   --variant linux-cpu --python /absolute/path/to/new/venv/bin/python`
   uses a new cache and disposable Python 3.14 environment. This replaces
   its packages. Repeat with `--offline` instead of `--cold ...` to replay
   retained proofs and verified wheels. Use only the checked `frontend.json`
   with Desktop's `node scripts/prepare-frontend.mjs --dev-pin PATH`.
5. Download `supervisor-tools-release` and the build attestation for its
   `tools-manifest.json` from the same engine run. Run `python -m
   scripts.staging.candidate cache/transfer.json SHA256 tools tools.proof.json
   bases candidate --minimum-desktop-version 0.2.9`. This reads every object
   back into a new cache and validates the native tools and all base pins.
   The local Nightly document is unsigned and cannot activate anything.
6. Prepare the preview annotation as a JSON object with `transfer`
   (the transfer array), `sha256` (its reviewed digest), `tools` (the SHA256
   of tools-manifest.json) and `seal` (the object from step 2). Independently
   review its exact bytes and SHA256. From a full checkout containing the seal,
   the designated desk issuer can check the two release tags with `python -m
   scripts.staging.release_pair annotation.json ANNOTATION_SHA256
   candidate/release/release-manifest.json tools/tools-manifest.json`.
   This reads GitHub and fetches objects, but creates no refs by default.
7. Only with approval for both release tags, the desk can append `--issue-pair`.
   It pushes only missing annotations atomically and verifies remote object IDs,
   source and messages. After interruption, rerun the check before retrying.
   Stop on any disagreement. If a release or preview trigger already exists,
   inspect the original run and resume only its failed jobs after checking
   completed assets. Never replace a tag or start a second preview.
8. The helper cannot trigger a preview. Only after verified pair readback and
   separate trigger clearance, the desk annotates the preview tag at the exact
   landed engine artifacts commit with the reviewed bytes. The tag job
   reads only the selection data from the later landed seal revision. It checks
   the proofs and public bytes before publishing the engine and tools, then
   signs Nightly last. Keep the prior sealed selection. Never tag a branch build.

The tools mirror checks existing files by size and SHA256. Matching files with
missing or generic historical media types stay untouched. New files require
conditional creation and exact media types. The mutable tools index is written
separately after public verification. No historical metadata repair is needed.
