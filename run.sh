#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")"
case "${1:-}" in
    smoke) exec "${PYTHON_BIN:-python3}" -B -m scripts.smoke.run ;;
    env)
        bash scripts/environment/train.sh
        bash scripts/environment/evaluation.sh ;;
    build|train|eval|all)
        source scripts/paths.sh
        case "$1" in
            build) bash scripts/model_build/run.sh ;;
            train) bash scripts/train/run.sh ;;
            eval)  bash scripts/evaluation/run.sh ;;
            all)
                CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
                if [[ ! -s "$PGCA_MODEL/reports/pgca_validation_report.json" ]] || ! "${PYTHON_CMD:-$PWD/.venv/train/bin/python}" -B -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$PGCA_MODEL/reports/pgca_validation_report.json"; then
                    bash scripts/model_build/run.sh
                fi
                bash scripts/train/run.sh
                CUDA_VISIBLE_DEVICES="${EVAL_GPU:-${CUDA_VISIBLE_DEVICES%%,*}}" bash scripts/evaluation/run.sh ;;
        esac ;;
    *) echo 'Usage: bash run.sh {env|smoke|build|train|eval|all}' >&2; exit 2 ;;
esac
