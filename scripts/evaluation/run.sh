#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."
source scripts/paths.sh

# 评估单进程使用一张卡。分项运行时可分别指定不同卡号。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHON="${PYTHON:-$PWD/.venv/evaluation/bin/python}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
BENCHMARKS="${BENCHMARKS:-ppl,cmmlu,gaokao,csc}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || { echo 'Select a single GPU for evaluation.' >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo 'Run bash run.sh env first' >&2; exit 1; }
IFS=, read -ra tasks <<<"$BENCHMARKS"
unset LORA MODEL MODEL_NAME
for task in "${tasks[@]}"; do
    echo "[evaluate] $task"
    if [[ "$task" == ppl ]]; then
        align="$(read_pointer "$ALIGN_OUT")"
        PGCA_ENABLED=false MODEL="$BASE_MODEL" MODEL_NAME="$BASE_MODEL_NAME" bash scripts/evaluation/ppl/run.sh
        PGCA_ENABLED=false MODEL="$PGCA_MODEL" MODEL_NAME="$PGCA_NAME" bash scripts/evaluation/ppl/run.sh
        PGCA_ENABLED=false MODEL="$align" MODEL_NAME="$ALIGN_NAME" bash scripts/evaluation/ppl/run.sh
        continue
    fi
    ins="$(read_pointer "$INS_OUT")"
    export PGCA_ENABLED=true
    case "$task" in
        cmmlu|gaokao)
            MODEL="$ins" MODEL_NAME="$INS_NAME" bash "scripts/evaluation/$task/run.sh" ;;
        csc)
            adapter="$(read_pointer "$CSC_OUT")"
            MODEL="$ins" MODEL_NAME="$INS_NAME-CSC" LORA="$adapter" bash scripts/evaluation/csc/run.sh ;;
        *) echo "Unknown benchmark $task" >&2; exit 2 ;;
    esac
done
