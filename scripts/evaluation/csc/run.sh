#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$TASK_DIR/../common.sh"
CSC_DATASETS="${CSC_DATASETS:-all}"
protocol=""
[[ "$CSC_DATASETS" == core ]] || protocol="$CSC_DATASETS"
configure_evaluation "$TASK_DIR" csc "$protocol"
STAGE="${STAGE:-all}"
case "$STAGE" in all|prepare|infer|score) ;; *) echo "Invalid STAGE" >&2; exit 2 ;; esac
if [[ "$STAGE" == all || "$STAGE" == infer ]]; then
  : "${LORA:?CSC requires the CSC adapter fitted on this merged INS model}"
  "$PYTHON" -B - "$MODEL" "$LORA" <<'PY2'
import json,sys
from pathlib import Path
model,adapter=map(lambda p: Path(p).resolve(),sys.argv[1:])
base=json.loads((adapter/"adapter_config.json").read_text())["base_model_name_or_path"]
if Path(base).resolve()!=model:
    raise SystemExit("CSC adapter and INS checkpoint do not match")
if json.loads((model/"args.json").read_text())["template"]!="cc_llm_instruction":
    raise SystemExit("Expected a merged INS model")
if json.loads((adapter.parent/"sft_report.json").read_text())["task"]!="csc":
    raise SystemExit("This adapter did not finish CSC training")
PY2
  check_sft_dev csc
fi
printf '[evaluation][csc] stage=%s output=%s\n' "$STAGE" "$OUT"
if [[ "$STAGE" == all || "$STAGE" == prepare ]]; then
  printf '[evaluation][csc] preparing inputs\n'
  "$PYTHON" -B -m scripts.evaluation.csc.prepare --datasets "$CSC_DATASETS" --output "$OUT/input.jsonl"
  printf '[evaluation][csc] inputs ready\n'
fi
if [[ "$STAGE" == all || "$STAGE" == infer ]]; then
  adapter=()
  [[ -z "${LORA:-}" ]] || adapter=(--adapter "$LORA")
  printf '[evaluation][csc] starting inference\n'
  "$PYTHON" -B -m scripts.evaluation.inference --input "$OUT/input.jsonl" --output "$OUT/predictions.jsonl" \
    --model "$MODEL" "${adapter[@]}" --batch-size "${BATCH_SIZE:-1}" --max-new-tokens "${MAX_NEW_TOKENS:-1024}" \
    --backend "${INFERENCE_BACKEND:-hf}"
  printf '[evaluation][csc] inference complete\n'
fi
if [[ "$STAGE" == all || "$STAGE" == score ]]; then
  printf '[evaluation][csc] scoring predictions\n'
  "$PYTHON" -B -m scripts.evaluation.csc.score --input "$OUT/input.jsonl" --predictions "$OUT/predictions.jsonl" --output "$OUT/metrics.json"
  printf '[evaluation][csc] metrics written to %s/metrics.json\n' "$OUT"
fi
