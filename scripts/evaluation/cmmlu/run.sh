#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../../.."
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
args=(--stage "${STAGE:-run}" --batch-size "${BATCH_SIZE:-1}" --device "${DEVICE:-cuda:0}"
      --dtype "${DTYPE:-bfloat16}" --max-length "${MAX_LENGTH:-8192}"
      --output-root "${OUT:-$PWD/output/current/evaluation}")
[[ -z "${MODEL:-}" ]] || args+=(--model "$MODEL")
[[ -z "${MODEL_NAME:-}" ]] || args+=(--model-name "$MODEL_NAME")
[[ -z "${RUN_NAME:-}" ]] || args+=(--run-name "$RUN_NAME")
[[ -z "${LIMIT:-}" ]] || args+=(--limit "$LIMIT")
"${PYTHON:-$PWD/.venv/evaluation/bin/python}" -B -m scripts.evaluation.cmmlu.run "${args[@]}"
