# Dinkster guidance

## Documentation and style

- Keep docs concise and current: `SUPPORTED.md` is an index only; user-facing capability facts live in `docs/supported/<area>.md`; `DESIGN.md` states architecture rationale without history; `ROADMAP.md` lists only upcoming items. Edit existing facts in place rather than appending ledgers.
- Use plain 7-bit ASCII in code, comments, commits, PRs, and docs. Comments explain non-obvious invariants and constraints without planning codes or review history.

## Where things go

Each entry names the one place for a kind of change and the check that fails when it goes elsewhere. When a seam does not fit, extend the seam in the same pull request instead of going around it.

- **A stored file, SQLite database, or lock:** `dinkster_store.primitives`. `scripts/check_storage_primitives.py` prevents new direct implementations.
- **An HTTP endpoint:** a declaration on its area's `Routes` in `packages/dinkster-server/src/dinkster_server/routes/<area>.py` for the engine or `packages/dinkster-supervisor/src/dinkster_supervisor/routes/<area>.py` for the supervisor (listed in `ENGINE_ROUTES` or `SUPERVISOR_ROUTES`, installed with `install_routes`); collaboration session routes live in `packages/dinkster-collab/src/dinkster_collab/routes.py`, with its audience, capability, and dataclass models for path, query, and body; handlers raise `EndpointError` and never read `match_info`, the query, or the body by hand. A path that only forwards to the engine or refuses, such as a proxy or a reserved namespace, is an `install_fallback`, not a declaration. Regenerate the catalog with `python scripts/develop.py run -- python tools/gen_http_routes.py`. Raw `router.add_*` registrations only go down (`scripts/check_route_registrations.py`); when the seam does not fit a route, extend `dinkster_store/http_endpoints.py` (`packages/dinkster-supervisor/shared/`) in the same pull request instead of registering around it.
- **An HTTP contract shared by the engine and Home:** `packages/dinkster-supervisor/shared/dinkster_shared_routes/`. The host supplies library access and live engine facts; declarations own decoding and helper error mapping. Include shared routes in the root, server and supervisor wheels only, never in library or pack environments. List each route once in the engine catalog; a second host installs the same group. Configure app-wide body policies with `set_body_limits`, independently of `install_routes`.
- **Code two modules need:** one shared home, extended in the same change when it does not fit. `scripts/check_duplicate_code.py` rejects new cross-file copies of 10 logical lines.
- **A built-in value type id:** a constant in `packages/dinkster-values/src/dinkster_values/builtin_types.py`. `scripts/check_builtin_type_spellings.py` rejects the id spelled out anywhere else.
- **Image, mask, latent, audio, and video types:** registered by the engine's helpers: `register_media_types` (`dinkster_inference_wire.media_wire`) for image, mask, and latent, and `register_audio_value_type` and `register_video_value_type` (`dinkster_assets`) for audio and video. Packs call these and never call `TypeRegistry.register` for those ids; dinkster-nodes `tests/test_first_party_bulk_types.py` fails a pack that does.
- **Whether a pack shares the inference process:** `shared_process_refusal` in `src/dinkster/pack_spec.py` is the only statement of the rule. `serve.py` and `generation_packs.py` call it and never restate its conditions. No check enforces this one.

## Core architectural invariants

- **No giant units:** `scripts/check_module_size_ceilings.py` is a backstop against multi-thousand-line modules (over 3,000 lines) and functions (over 500), not a style target. Do not split cohesive code to satisfy it. The recorded large units may not grow past their ceilings; when a unit is right at a larger size, add or raise its entry by hand and say why in the pull request, and run `--write` after a split so the gain is kept.
- **Single sampling engine:** `dinkster_inference` is the sole sampling execution engine. Nodes compose it and never introduce a parallel sampler or model-family execution path.
- **ComfyUI performance floor:** Port upstream ComfyUI optimizations alongside the surface they optimize; being slower than ComfyUI on the same operation is a product defect.
- **Cached mount listings:** Keep project- and operator-scoped revision caching on `handle_mounts_list` (`src/dinkster/mounts_api.py`), preserving watch/scan/settings invalidation and uncached fallback when safe filesystem watching is unavailable.
- **Negotiated HTTP compression:** Use `dinkster_store.http_policy.install_response_compression` in the server and supervisor, preserving size, method, media, range, and streaming exclusions.
- **Supervisor startup and proxy safety:** Follow [packages/dinkster-supervisor/AGENTS.md](packages/dinkster-supervisor/AGENTS.md).

## Numerical parity invariants

- Never widen sampling tolerances to mask unexplained drift. Tolerance overrides are per-case only after proving upstream seams (`sigmas -> initial noise -> per-draw noise -> per-step latents`) bit-exact so residual drift is isolated to float32 denoiser accumulation.
- Distinguish value-close (~1e-6 float64 vs float32) from bit-exact contracts: Brownian-tree SDE noise streams decorrelate on 1-ULP sigma differences and must execute `dinkster_inference` reference kernels.
- Generate goldens only against the generator's pinned `BASELINE` / `REFERENCE_COMMIT` and verify bit-stability across two consecutive runs.

## Local contributor tooling

- Run format, lint, typecheck, and tests through the managed contributor snapshot:
  - `python scripts/develop.py run -- ruff check .`
  - `python scripts/develop.py run -- pyright`
  - `python scripts/develop.py run -- pytest ...`
- After dependency or lockfile changes, rerun `python scripts/develop.py setup --yes` (root `uv sync` does not update the contributor generation).
- Changes to `src/dinkster/default-packs.toml` must cite public registry admission responses for every listed default pack version in the PR body.
