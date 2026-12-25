#!/usr/bin/env bash
# .firm pointer/result check + ruff + pytest (all, slow included) + grep guard. Exits
# non-zero on any failure; the .firm check runs first.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
if [[ -f scripts/check_firm.py ]]; then # not in the public copy
  echo "== .firm pointers and the result file"
  "$PY" scripts/check_firm.py .
fi
echo "== ruff"
"$PY" -m ruff check .
"$PY" -m ruff format --check .
if command -v uv >/dev/null; then
  echo "== constraints.txt holds the versions of uv.lock"
  uv export -q --locked --no-default-groups --no-emit-project --no-hashes --no-annotate --no-header |
    diff - constraints.txt
fi
echo "== pytest (all, slow included)"
"$PY" -m pytest -q -m "slow or not slow" --durations=3
echo "== grep guard"
scripts/guard.sh .
echo "VERIFY OK"
