# 所有入口从仓库根目录调用本文件。同一底座的构建、训练和评测共用名称。
: "${BASE_MODEL:?Set BASE_MODEL to a local dense Qwen3 Base directory}"
BASE_MODEL="$(realpath -e -- "$BASE_MODEL")"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-$(basename -- "$BASE_MODEL")}"
[[ -s "$BASE_MODEL/config.json" && -n "$BASE_MODEL_NAME" && "$BASE_MODEL_NAME" != */* && "$BASE_MODEL_NAME" != . && "$BASE_MODEL_NAME" != .. ]] || {
    echo 'Check BASE_MODEL and BASE_MODEL_NAME.' >&2; exit 2;
}
PGCA_NAME="$BASE_MODEL_NAME-Char-PGCA"
ALIGN_NAME="$PGCA_NAME-Align"
CPT_NAME="$ALIGN_NAME-CPT"
INS_NAME="$CPT_NAME-INS"
MODEL_ROOT="${MODEL_ROOT:-$PWD/output/models/build}"
TRAIN_ROOT="${TRAIN_ROOT:-$PWD/output/models/train}"
PGCA_MODEL="${PGCA_MODEL:-$MODEL_ROOT/$PGCA_NAME}"
ALIGN_OUT="$TRAIN_ROOT/$ALIGN_NAME"
CPT_ROOT="$TRAIN_ROOT/$CPT_NAME"
ADAPTATION_OUT="$CPT_ROOT/phase2_60_40/adaptation"
JOINT_OUT="$CPT_ROOT/phase2_60_40/joint"
INS_OUT="$TRAIN_ROOT/$INS_NAME"
CSC_OUT="$TRAIN_ROOT/$INS_NAME-CSC"
export BASE_MODEL BASE_MODEL_NAME MODEL_ROOT PGCA_MODEL TRAIN_ROOT ALIGN_OUT CPT_ROOT ADAPTATION_OUT INS_OUT
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" PYTHONDONTWRITEBYTECODE=1
read_pointer() {
    local file="$1/${2:-next_stage_model.txt}" selected
    [[ -s "$file" ]] || { echo "Missing stage pointer: $file" >&2; return 1; }
    selected="$(<"$file")"
    [[ -d "$selected" ]] || { echo "Missing checkpoint: $selected" >&2; return 1; }
    printf '%s\n' "$selected"
}
