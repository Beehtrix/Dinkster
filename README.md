# Dinkster

Dinkster is a pre-release local engine and browser editor for image, video,
audio, and model-training workflows. Workflows are node graphs executed by
isolated packs, with typed values, content-addressed caching, managed memory,
and optional remote workers. Model execution is supplied by the pinned
`dinkster_inference` package. Dinkster can import existing ComfyUI workflows; an
optional ComfyUI checkout adds compatibility for node packs that have not been
ported.

To run Dinkster from a source checkout, use the launcher. It installs the pinned
frontend and creates a contributor development snapshot with a live engine:

```sh
./run.sh
```

On Windows, use `.\run.ps1`. For setup and tests without opening the editor:

```sh
uv run --no-project python scripts/develop.py setup --yes
python scripts/develop.py run -- python -m pytest
```

The editor opens at `http://127.0.0.1:3639`. See the
[browser editor quickstart](docs/quickstart.md) for model folders, execution
environments, and the first-image walkthrough.
Contributor setup prepares the [verified Windows interpreter](docs/install.md#windows-interpreter)
automatically. On Linux, use `python3` in place of `python` if your shell does
not provide the latter command.

Packs are independently installable Python distributions with a
`dinkster-pack.toml` manifest. A pack declares its schemas, runtime entry
point, dependencies, and optional frontend module; the server composes those
contracts and starts a pack worker only when execution needs it. Start with
the [pack authoring guide](docs/pack-authoring.md) and
[pack template](https://github.com/Kosinkadink/dinkster-pack-template).

- Launch the browser editor: [docs/quickstart.md](docs/quickstart.md)
- End-user backend and Desktop installation: [docs/install.md](docs/install.md)
- What is supported today: [SUPPORTED.md index](SUPPORTED.md)
- Architecture and design rationale: [DESIGN.md](DESIGN.md)
- Load-bearing invariants: [docs/hazards.md](docs/hazards.md)
- Multi-GPU host setup and verification: [docs/multigpu-hosting.md](docs/multigpu-hosting.md)
- Inbound authentication and capability policy: [docs/auth.md](docs/auth.md)
- Pack sandbox platform support and security limits:
  [worker operating guide](docs/worker-operations.md#serving-sandbox)
- Gateway remote nodes: the default-installed `dinkster-nodes-remote` pack
  discovers `dinkster.remote.*` schemas from an explicitly configured
  dinkster-gateway catalog and executes authenticated jobs with verified asset
  downloads; see [remote nodes](docs/supported/remote-nodes.md).
- Writing a pack: [docs/pack-authoring.md](docs/pack-authoring.md), starting
  from [dinkster-pack-template](https://github.com/Kosinkadink/dinkster-pack-template).
  Its own checks build the wheel, test the installed pack and run doctor
  against published Dinkster packages.
- Companion frontend: [Dinkster-Frontend](https://github.com/Kosinkadink/Dinkster-Frontend)

Status: in progress. No stable package or Desktop release exists yet. See
[installation](docs/install.md) for prerequisites and platform limits. Model
workflows and ComfyUI-compatibility workflows run through the same typed graph,
server, and worker boundaries. The exact model, node, dtype, training, and
compatibility coverage is linked from the
[SUPPORTED.md index](SUPPORTED.md). Run
`uv run --no-project python scripts/develop.py setup --yes` to build a
contributor snapshot in the sibling `.<checkout-name>-development` environment.
CPU is the default on Linux/Windows; `--variant linux-nvidia`, `--variant
win-nvidia`, or another host-compatible variant explicitly selects another
torch build. Apple Silicon uses `mac-arm64`; Intel macOS is unsupported.
The snapshot owns its Python, dependencies and tools. Ordinary `uv run` or
`uv sync` in the checkout does not target that runtime. Contributor setup uses
the development release version for the checked-out commit. It needs full Git
history (`git fetch --unshallow` for a shallow clone). Rerun setup after
dependency changes or to pick up a new commit's version; source-only engine
edits need only a stop/start.

Maintainers running the full root suite must first run
`uv run --no-project python scripts/prepare_validation_inputs.py`. This prepares
the exact private evidence revision used by hosted full validation; ordinary
installation and runtime use do not require that checkout. Select its acceptance
library with `--library-source ../.dinkster-evidence-source/packages/dinkster-acceptance`
on the contributor setup command.

- `python scripts/develop.py run -- pytest` - test suite (incl. the one-way dependency rule, hazard H6)
- `python scripts/develop.py run -- pyright` - static type checking (strict for `packages/`, standard
  for `src/` and `tests/`)
- `python scripts/develop.py run -- ruff check .` - lint
- `python -B tools/replay_node_constants.py <ComfyUI checkout> <node test>` -
  replay explicitly annotated ComfyUI node assertions on demand. A supported
  assertion has an immediately preceding `# comfy-replay:` JSON object with
  `class`, `method`, and exact JSON `inputs`; the assertion's right side is
  the committed Python-literal expected value. For example:

  ```python
  # ComfyUI provenance: ExampleNode, F bc5f880dbdd43e426077f42ccec53bb577ffee9f, inputs {"value": 2}.
  # comfy-replay: {"class": "nodes.ExampleNode", "method": "execute", "inputs": {"value": 2}, "result": {"0": "value"}}
  assert result == {"value": 4}
  ```

  The tool parses rather than imports the Dinkster test, runs only annotated
  cases from the supplied checkout, prints matching or mismatching constants,
  disables bytecode writes, and creates no golden files. Unannotated tests and
  pytest fixtures are intentionally unsupported. Omit `result` when the
  source return value already equals the asserted literal. Otherwise `result`
  explicitly maps each decimal source result slot to an asserted output name;
  the tool never guesses output names or projections.
- `python scripts/develop.py run -- dinkster demo` - demo: toy graph through the real engine; shows caching,
  partial re-execution, non-idempotent nodes, and value interrogation
- `dinkster-pack prepare-registry-sources` and `prepare-registry-locks` prepare
  reviewed installation inputs without loading serving composition. Serving specs
  and pack presentation are loaded only when the installer prepares a serving host.
- `python scripts/develop.py run -- dinkster-pack prepare-catalogs --defaults` - prepare installed
  default-pack dependencies and persist their schemas before serving; run it
  after installation and rerun it after checkout or dependency changes
- `python scripts/develop.py run -- dinkster-serve` - native protocol server (binds a zero-node diagnostic
  host, then announces installed catalogs with exact provenance without
  starting pack workers; workers activate on demand. Each repeatable
  `--pack path/to/dinkster-pack.toml` runs isolated
  in its own process and attributes on `/api/nodes`; `--comfy-root <ComfyUI install>`
  adds the translated core surface as the `comfy` pack on that install's
  interpreter, and each `--legacy-pack <custom nodes dir>` loads unmodified
  in the quarantine worker, attributed as `comfy.<pack>` with a shared
  default legacy badge - a `dinkster-pack.toml` carrying just
  `[pack.presentation]` in the pack directory overrides it):
  `GET /api/nodes`, `GET /api/workers`, `POST /api/jobs`,
  `GET/DELETE /api/jobs/{clientId}/{jobId}`,
  `GET/DELETE /api/jobs/by-ref/{jobRef}`,
  `GET /api/jobs/by-ref/{jobRef}/events?after=N` (cursor replay),
  `GET /api/events` (additive WebSocket delivery), `GET /memory/status`

  `--remote-workers remotes.toml` composes `dinkster_workers.service` daemons
  on other machines into the same surface, executing their node types
  remotely; see [docs/remote-workers.md](docs/remote-workers.md).

  Execution results are cached in memory, shed by ComfyUI's available-RAM
  rule. Pass `--execution-cache-mode layered` to add persistent disk caching
  under `<library-root>/execution-cache`, so persistable idempotent nodes can
  hit after a server restart; cache thresholds, budgets and paths are
  documented in [docs/serve-cli.md](docs/serve-cli.md).

  Memory budgets may be declared as repeatable command-line entries
  (`--memory-budget ram=24G --memory-budget vram:cuda:0=20G`) or persisted
  as defaults in `<library-root>/memory.toml`; see
  [docs/serve-cli.md](docs/serve-cli.md) for the full `memory.toml` format
  and a complete reference of every `dinkster-serve` argument. Runtime-editable
  controls and their granular permission gate are documented in
  [docs/settings-api.md](docs/settings-api.md). Native fp8 matrix
  multiplication is an explicit `--fp8-matmul` opt-in (or persisted
  `fp8-matmul` setting); unsupported workers refuse it before model load.

  Mount catalogs support query-first keyset paging with
  `GET /api/mounts/{mountId}/entries`. Its optional query parameters are
  `q` (case-insensitive full virtual-path substring), `path` (folder path
  below the mount root, default `""`), `recursive` (`true` by default,
  or `false` for immediate children only), `kind` (a namespaced semantic
  asset-kind filter), `cursor`, and `limit` (default 100, range 1-500).
  Rows from semantic mounts carry the mount-wide `kind`; recognized image,
  audio, and video rows on ordinary mounts carry their media kind. A cursor
  is opaque and bound to the mount and all normalized filters. A first-page
  immediate-child request such as
  `GET /api/mounts/models/entries?path=checkpoints&recursive=false&limit=2`
  returns the unpaged immediate folder names alongside the paged files:

  ```json
  {
    "entries": [
      {
        "virtualPath": "mounts/models/checkpoints/model.safetensors",
        "name": "model.safetensors",
        "digest": "sha256:<digest>",
        "size": 123,
        "mediaType": "application/octet-stream"
      }
    ],
    "folders": ["archive", "sdxl"],
    "cursor": "<opaque>"
  }
  ```

  Cursor pages omit `folders`. Invalid/traversing paths and malformed or
  filter-mismatched cursors return 400; unknown mounts return 404.
- `python scripts/develop.py run -- dinkster-isolated` - isolation demo: the image pack runs out-of-process
  behind IsolatedWorker; the parent never imports it (schemas arrive over
  the wire), image payloads cross via shared memory, and per-edge boundary
  diagnostics print live (`DINKSTER_SLOW_TESTS=1 python scripts/develop.py run -- pytest` also covers
  provisioning a real per-pack venv with uv)
- `python scripts/develop.py run -- dinkster-port <legacy-pack> --name my-pack` - generate a doctor-clean
  native pack skeleton from a ComfyUI pack (v1 `NODE_CLASS_MAPPINGS`, V3
  `comfy_entrypoint`, or a mixed pack shipping both): real translated schemas
  (source names kept as aliases), loud `execute()` stubs carrying the source
  as reference, tests and README; the pack imports only in a disposable probe
  subprocess under the ComfyUI install's interpreter (`--comfyui-root` or
  `DINKSTER_COMFYUI_ROOT`). See docs/pack-authoring.md.

# Fleet ingress

`dinkster-station` can bind an optional stateless ingress port configured by
`[ingress]` in `installs.toml`. It uses durable SQLite ownership to route job
keys and job references, fans out honest fleet aggregates, and merges event
WebSockets. Slice 2a intentionally executes on the configured primary only;
multi-engine spreading remains gated on fleet homogeneity and shared-library
proofs. See [supervisor operating notes](docs/supervisor-operations.md).
