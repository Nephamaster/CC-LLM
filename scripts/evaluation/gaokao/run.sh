#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$TASK_DIR/../common.sh"
SPLIT="${SPLIT:-all}"
STAGE="${STAGE:-all}"
configure_evaluation "$TASK_DIR" gaokao "$SPLIT"
printf '[evaluation][gaokao] stage=%s output=%s\n' "$STAGE" "$OUT"

args=(--output "$OUT" --stage "$STAGE" --split "$SPLIT"
      --batch-size "${BATCH_SIZE:-4}" --max-new-tokens "${MAX_NEW_TOKENS:-2048}")
case "$STAGE" in
  all|infer) args+=(--model "${MODEL:?Set MODEL to a merged INS model}") ;;
  judge) args+=(--model "${JUDGE_MODEL:?Set JUDGE_MODEL to a local INS model with Swift args.json}") ;;
esac
[[ -z "${GRADES:-}" ]] || args+=(--grades "$GRADES")
"$PYTHON" -B -m scripts.evaluation.gaokao.run "${args[@]}"
