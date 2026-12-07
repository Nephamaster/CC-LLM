#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PYTHON_CMD="${PYTHON_CMD:-$ROOT/.venv/evaluation/bin/python}"
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON_CMD" -B -m experiment.p0_05_cmnli_budget.run "$@"
