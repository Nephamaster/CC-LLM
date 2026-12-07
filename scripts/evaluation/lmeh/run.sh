#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$TASK_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/evaluation/bin/python}"
export PATH="$(dirname -- "$PYTHON"):$PATH"
export PYTHONDONTWRITEBYTECODE=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
CLUE_PROFILE="${CLUE_PROFILE:-legacy}"
default_batch=32
if [[ "$CLUE_PROFILE" == core-v2 || "$CLUE_PROFILE" == full-v2 || "$CLUE_PROFILE" == full-v3 ]]; then default_batch=1; fi
cd "$ROOT"
args=(--benchmark "${BENCHMARK:-all}" --stage "${STAGE:-run}" --mode "${EVAL_MODE:-instruct}"
      --clue-profile "$CLUE_PROFILE" --chat-template-source "${CHAT_TEMPLATE_SOURCE:-training}"
      --output-root "${OUT:-$ROOT/outputs/evaluation}"
      --device "${DEVICE:-cuda:0}" --dtype "${DTYPE:-bfloat16}"
      --batch-size "${BATCH_SIZE:-$default_batch}" --max-length "${MAX_LENGTH:-8192}"
      --backend "${INFERENCE_BACKEND:-hf}" --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-4}")
[[ -z "${MODEL:-}" ]] || args+=(--model "$MODEL")
[[ -z "${MODEL_NAME:-}" ]] || args+=(--model-name "$MODEL_NAME")
[[ -z "${RUN_NAME:-}" ]] || args+=(--run-name "$RUN_NAME")
[[ -z "${LIMIT:-}" ]] || args+=(--limit "$LIMIT")
"$PYTHON" -B -m scripts.evaluation.lmeh.run "${args[@]}"
