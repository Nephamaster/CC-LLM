#!/usr/bin/env bash
set -euo pipefail
# CSC 只在可保存的步数选优。限时消融另有首次及结束前的安全存档。
SAVE_STEPS="${SAVE_STEPS:-1000}"
EVAL_STEPS="${EVAL_STEPS:-$SAVE_STEPS}"
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

# ==================== CSC 参数 ====================
# MODEL 优先；留空时读取 MODEL_NAME 对应训练根目录的完成指针，再尝试 output/models/build/MODEL_NAME。
MODEL="${MODEL:-}"
TRAIN="${TRAIN:-$CC_ROOT/data/downstream/csc/csc_mix_dedup.jsonl}"
DEV="${DEV:-$CC_ROOT/data/downstream/csc/cscd_dev.jsonl}"
OUT="${OUT:-$TRAIN_ROOT/${MODEL_NAME}-CSC}"
MAX_LENGTH="${MAX_LENGTH:-768}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-5}"

run_sft csc
