#!/usr/bin/env bash
set -euo pipefail

# Usage: ci-fast.sh [all|checks|tests] [extra pytest arguments]
mode="${1:-all}"
shift || true

if [ "$mode" != tests ]; then
python scripts/develop.py run -- python tools/gen_extension_contribution_kinds.py --check
python scripts/develop.py run -- python tools/gen_http_routes.py --check
python scripts/develop.py run -- python scripts/check_route_registrations.py \
  --baseline-ref "origin/${GITHUB_BASE_REF:-main}"
python scripts/develop.py run -- python scripts/check_extension_factories.py \
  --baseline-ref "origin/${GITHUB_BASE_REF:-main}"
python scripts/develop.py run -- python scripts/check_builtin_type_spellings.py
python scripts/develop.py run -- python scripts/check_ci_sibling_pins.py
python scripts/develop.py run -- python scripts/check_module_size_ceilings.py
python scripts/develop.py run -- python scripts/check_storage_primitives.py \
  --baseline-ref "origin/${GITHUB_BASE_REF:-main}"
python scripts/develop.py run -- python scripts/check_duplicate_code.py \
  --baseline-ref "origin/${GITHUB_BASE_REF:-main}"
python scripts/develop.py run -- ruff format --check .
python scripts/develop.py run -- ruff check .
python scripts/develop.py run -- pyright
python scripts/develop.py run -- pyright --pythonplatform Windows
fi
if [ "$mode" = checks ]; then exit 0; fi

python scripts/develop.py run -- python -m pytest -q "$@"
