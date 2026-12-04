#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12.10 --seed .venv
fi
[[ "$(.venv/bin/python --version)" == "Python 3.12.10" ]] || { echo "Expected CPython 3.12.10 in .venv" >&2; exit 1; }
uv pip sync --index-strategy unsafe-best-match --python .venv/bin/python requirements.lock
.venv/bin/python -m pip check
