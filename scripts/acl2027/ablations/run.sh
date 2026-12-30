#!/usr/bin/env bash
# From the repository root: bash scripts/acl2027/ablations/run.sh A02
set -euo pipefail
umask 077
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$PWD
variant=${1:?specify the ablation ID}
case "$variant" in A02|A03|M02|M03|L01|L03) ;; *) exit 2;; esac
resume="${RESUME_FROM_CHECKPOINT:-}"
base=Qwen3-1.7B-Base-Char-PGCA-Align
parent="${ALIGN_MODEL:-$root/output/models/train/$base/v0-20261126-185535/checkpoint-1572}"
cache="${FULL_CACHE:-$root/output/current/cache/$base}"
run="${ABLATION_ROOT:-$root/output/models/train/ablations}/$variant/seed-42"
logs="$run/logs"
initial="$run/initial"
mkdir -p "$logs"
exec 9>"$run/train.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=, read -ra cards <<<"$CUDA_VISIBLE_DEVICES"
export NPROC_PER_NODE=${#cards[@]}
case "$NPROC_PER_NODE" in
    2|8) ;;
    *) echo 'Select two or eight GPUs with a matching training cache' >&2; exit 2 ;;
esac
export CC_ROOT="$root"
export PYTHON_CMD="${PYTHON_CMD:-$root/.venv/train/bin/python}"
export PATH="$root/.venv/train/bin:$PATH" PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_ENDPOINT=https://hf-mirror.com
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ENABLE_AUXILIARY_TASKS=false SEED=42 DATA_SEED=42 DATASET_NUM_PROC=1
unset MODEL OUT CACHE_DIR MASTER_PORT RANK WORLD_SIZE LOCAL_RANK RESUME_FROM_CHECKPOINT MAX_STEPS ADAPTATION_TOKENS
unset PGCA_ENABLED CC_LLM_STAGE PGCA_CONTEXT_MODE CC_CSC_INTERVENTION
export MODEL_NAME="$base-$variant"
stage() {
    local key=$1 status=0
    shift
    echo "$(date -Iseconds) start $key" | tee -a "$logs/events.log"
    "$@" >>"$logs/$key.log" 2>&1 || status=$?
    echo "$status" >"$logs/$key.exit"
    echo "$(date -Iseconds) finish $key exit=$status" | tee -a "$logs/events.log"
    return "$status"
}
check_idle() {
    [[ -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)" ]] &&
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits |
        awk -v size="$NPROC_PER_NODE" '$1<150{n++}END{exit n!=size}'
}
until check_idle;do sleep 15;done
if [[ ! -f "$initial/architecture.json" ]];then
    stage build "$PYTHON_CMD" -Bu "$here/prepare.py" "$variant" "$parent" "$initial"
fi
smoke="$run/smoke"
mkdir -p "$smoke"
if [[ ! -s "$smoke/before.json" ]];then
    stage check env CUDA_VISIBLE_DEVICES="${cards[0]}" "$PYTHON_CMD" -Bu "$here/check.py" "$variant" "$initial" "$smoke/before.json" --smoke-source "$cache/phase2_4096.raw"
fi

phase2() {
    local mode=$1 dir=$2 split sub model steps warmup view raw budget=10000000000 batch=1 accum log_every=10 checkpoint stop=0 probe deadline=
    [[ "$mode" == full ]] && stop=1
    for split in a b;do
        if [[ "$split" == a ]]; then
            sub=adaptation; model=$initial; steps=500; warmup=0.03
        else
            sub=joint; steps=1000; warmup=0.01
            if [[ "$stop" == 1 && -s "$dir/adaptation/early_stop_model.txt" ]];then
                model=$(cat "$dir/adaptation/early_stop_model.txt")
            else
                model=$(cat "$dir/adaptation/budget_endpoint_model.txt")
            fi
        fi
        if [[ -s "$dir/$sub/budget_endpoint_model.txt" ]];then continue;fi
        if [[ "$stop" == 1 && -s "$dir/$sub/early_stop_model.txt" ]];then continue;fi
        raw="$cache/phase2_4096.raw"
        view="$cache/phase2_4096_60_40_$sub"
        if [[ -s "$cache/prepared/preparation_report.json" ]];then view="$cache/prepared";fi
        checkpoint=
        if [[ "$mode" == smoke ]];then
            raw="$smoke/raw"; view="$smoke/prepared"; budget=0; accum=1; warmup=0; log_every=1
            if [[ "$split" == a ]];then steps=$((40 / NPROC_PER_NODE));else steps=$((32 / NPROC_PER_NODE));fi
        else
            checkpoint=$resume
            resume=
            "$PYTHON_CMD" -B - "$view" "$NPROC_PER_NODE" <<'PY'
import json,sys
from pathlib import Path
d=json.load(open(Path(sys.argv[1])/'preparation_report.json'))
if (d['world_size'],d['train_targets'])!=(int(sys.argv[2]),10_000_000_000):
    raise ValueError("Use a separate prepared cache; do not modify Full's views")
PY
            if [[ -n "$checkpoint" ]];then
                batch=$("$PYTHON_CMD" -Bc 'import json,sys;print(json.load(open(sys.argv[1]))["runtime_contract"]["batch_size"])' "$checkpoint/cc_llm_state.json")
            else
                probe="$logs/batch-$sub.json"
                stage "batch-$sub" env CUDA_VISIBLE_DEVICES="${cards[0]}" "$PYTHON_CMD" -Bu "$here/batch.py" "$model" "$split" "$NPROC_PER_NODE" "$probe"
                batch=$("$PYTHON_CMD" -Bc 'import json,sys;print(json.load(open(sys.argv[1]))["batch"])' "$probe")
            fi
            ((batch > 0 && 128 % (batch * NPROC_PER_NODE) == 0))
            accum=$((128 / (batch * NPROC_PER_NODE)))
            if [[ -n ${CC_ABLATION_MINUTES:-${CC_ABLATION_HOURS:-}} ]];then
                deadline=$("$PYTHON_CMD" -Bc 'import sys;from scripts.acl2027.ablations.stopping import arm_clock;print(arm_clock(sys.argv[1]))' "$dir/$sub")
            fi
            echo "$variant Phase2-$split batch/GPU=$batch accumulation=$accum effective=128"
        fi
        stage "$mode-$sub" env CC_ABLATION_STOP="$stop" CC_ABLATION_DEADLINE="$deadline" MODEL="$model" CPT_ROOT="$dir" OUT="$dir/$sub" ADAPTATION_OUT="$dir/adaptation" \
            TRAIN_BATCH_SIZE="$batch" EVAL_BATCH_SIZE=1 GRAD_ACCUMULATION="$accum" MAX_LENGTH=4096 \
            PHASE2_TOKENS="$budget" PHASE2_A_LR=5e-5 PHASE2_B_LR=5e-6 WARMUP_RATIO="$warmup" \
            EVAL_STEPS="$steps" SAVE_STEPS="$steps" LOGGING_STEPS="$log_every" RESUME_FROM_CHECKPOINT="$checkpoint" \
            CACHE_DIR="$view" RAW_CACHE="$raw" bash "$here/../../train/cpt/phase2_$split.sh"
    done
}
phase2 smoke "$smoke"
if [[ ! -s "$smoke/after.json" ]];then
    stage reload env CUDA_VISIBLE_DEVICES="${cards[0]}" "$PYTHON_CMD" -Bu "$here/check.py" "$variant" \
        "$(cat "$smoke/joint/budget_endpoint_model.txt")" "$smoke/after.json" --trained
fi
if [[ ${SMOKE_ONLY:-false} == true ]];then exit 0;fi
phase2 full "$run/phase2_60_40"
stage posttrain bash "$here/posttrain.sh" "$variant" "$run"
