#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."
source scripts/paths.sh

# 修改卡号、单卡微批量及各阶段的目标全局批量。最后一列为训练脚本。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export SHARDING="${SHARDING:-zero2}"
export PYTHON_CMD="${PYTHON_CMD:-$PWD/.venv/train/bin/python}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}" EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
export DATASET_NUM_PROC="${DATASET_NUM_PROC:-4}"
STAGES="${STAGES:-phase1,phase2_a,phase2_b,instruction,csc}"
IFS=, read -ra cards <<<"$CUDA_VISIBLE_DEVICES"
export NPROC_PER_NODE="${#cards[@]}"
[[ -x "$PYTHON_CMD" ]] || { echo 'Run bash run.sh env first' >&2; exit 1; }
[[ "$TRAIN_BATCH_SIZE" =~ ^[1-9][0-9]*$ && "$NPROC_PER_NODE" -gt 0 ]] || exit 2
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" && "$STAGES" == *,* ]]; then
    echo 'When resuming, select exactly one STAGES value.' >&2; exit 2
fi
IFS=, read -ra stages <<<"$STAGES"
for stage in "${stages[@]}"; do
    case "$stage" in
        phase1|phase2_a|phase2_b|instruction|csc) ;;
        *) echo "Unknown stage $stage" >&2; exit 2 ;;
    esac
done

updated=false
train() {
    local stage=$1 name=$2 out=$3 target=$4 entry=$5
    [[ ",$STAGES," == *",$stage,"* ]] || return 0
    local input checkpoint accum micro=$((NPROC_PER_NODE * TRAIN_BATCH_SIZE))
    if [[ "${FORCE:-false}" != true && "$updated" == false && -z "${RESUME_FROM_CHECKPOINT:-}" && -s "$out/next_stage_model.txt" ]]; then
        checkpoint="$(read_pointer "$out")"
        if [[ "$stage" == phase2_b ]]; then read_pointer "$out" budget_endpoint_model.txt >/dev/null; fi
        echo "[skip] $stage $checkpoint"
        return
    fi
    case "$stage" in
        phase1) input="$PGCA_MODEL" ;;
        phase2_a) input="$(read_pointer "$ALIGN_OUT")" ;;
        phase2_b) input="$(read_pointer "$ADAPTATION_OUT")" ;;
        instruction) input="$(read_pointer "$JOINT_OUT" budget_endpoint_model.txt)" ;;
        csc) input="$(read_pointer "$INS_OUT")" ;;
    esac
    if [[ "$stage" == instruction || "$stage" == phase2_b ]]; then
        "$PYTHON_CMD" -B - "$input" "$stage" <<'PY'
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
previous="phase2a" if sys.argv[2]=="phase2_b" else "phase2b"
state=json.loads((d/"cc_llm_state.json").read_text())
if state["stage"]!=previous or not state["stage_complete"] or state["auxiliary_tasks_enabled"]:
    raise SystemExit(f"Expected a completed {previous} CLM checkpoint: {d}")
print("Phase2 targets:",state["cumulative_phase2_targets"])
PY
    fi
    if [[ -n "${GRAD_ACCUMULATION:-}" ]]; then
        accum="$GRAD_ACCUMULATION"
    else
        accum=$(((target + micro - 1) / micro))
    fi
    echo "[train] $stage  input=$input  effective batch=$((micro * accum))  output=$out"
    MODEL="$input" MODEL_NAME="$name" OUT="$out" GRAD_ACCUMULATION="$accum" bash "scripts/train/$entry"
    read_pointer "$out" >/dev/null
    updated=true
}
train phase1      "$PGCA_NAME"  "$ALIGN_OUT"      512 cpt/phase1.sh
train phase2_a    "$ALIGN_NAME" "$ADAPTATION_OUT" 128 cpt/phase2_a.sh
train phase2_b    "$ALIGN_NAME" "$JOINT_OUT"      128 cpt/phase2_b.sh
train instruction "$CPT_NAME"   "$INS_OUT"        128 instruction/run.sh
train csc         "$INS_NAME"   "$CSC_OUT"         64 downstream/csc.sh
