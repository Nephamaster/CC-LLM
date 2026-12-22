#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_CMD="${PYTHON_CMD:-$ROOT/.venv/train/bin/python}"
MODEL_VARIANT="${MODEL_VARIANT:-pgca}"  # base / char / pgca
case "$MODEL_VARIANT" in
    base) default_stages=instruction,csc,cgec,ancient ;;
    char) default_stages=phase1,cpt,instruction,csc,cgec,ancient ;;
    pgca) default_stages=phase1,phase2_a,phase2_b,instruction,csc,cgec,ancient ;;
    *) echo "MODEL_VARIANT must be base, char or pgca" >&2; exit 2 ;;
esac
STAGES="${STAGES:-$default_stages}"
FORCE="${FORCE:-false}"
TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/output/models/train}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

[[ -x "$PYTHON_CMD" ]] || { echo "Run scripts/environment/train.sh first" >&2; exit 1; }
if [[ -z "${MODEL_NAME:-}" ]]; then
    [[ -s "$ROOT/output/models/build/model_name.txt" ]] || { echo "Set MODEL_NAME or run scripts/model_build/run.sh" >&2; exit 1; }
    IFS= read -r MODEL_NAME < "$ROOT/output/models/build/model_name.txt"
    case "$MODEL_VARIANT" in
        base)
            MODEL_NAME="${MODEL_NAME%-PGCA}"
            MODEL_NAME="${MODEL_NAME%-Char}"
            ;;
        char)
            MODEL_NAME="${MODEL_NAME%-PGCA}"
            [[ "$MODEL_NAME" == *-Char ]] || MODEL_NAME="${MODEL_NAME}-Char"
            ;;
    esac
fi
[[ "$MODEL_NAME" != */* ]] || { echo "MODEL_NAME must be a name, not a path" >&2; exit 1; }
IFS=, read -r -a requested_stages <<< "$STAGES"
for stage in "${requested_stages[@]}"; do
    case "$MODEL_VARIANT:$stage" in
        pgca:phase1|pgca:phase2_a|pgca:phase2_b|char:phase1|char:cpt|*:instruction|*:csc|*:cgec|*:ancient) ;;
        *) echo "Unknown training stage: $stage" >&2; exit 2 ;;
    esac
done

resume_stage=""
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" && -f "$RESUME_FROM_CHECKPOINT/cc_llm_state.json" ]]; then
    resume_stage="$("$PYTHON_CMD" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage"])' "$RESUME_FROM_CHECKPOINT/cc_llm_state.json")"
fi

selected() {
    [[ ",$STAGES," == *",$1,"* ]]
}

run_stage() {
    local name="$1" output="$2" input="$3" refresh="$4" model_name="$5" script="$6"
    local stage_resume="${RESUME_FROM_CHECKPOINT:-}"
    if [[ "$resume_stage" == phase2a || "$resume_stage" == phase2b ]]; then
        [[ "${name//_/}" == "$resume_stage" ]] || stage_resume=""
    fi
    if [[ ${#requested_stages[@]} -eq 1 ]]; then
        output="${OUT:-$output}"
    fi
    stage_pointer="$output/next_stage_model.txt"
    stage_ran=false
    if [[ "$FORCE" != true && "$refresh" != true && -z "$input" && -z "$stage_resume" && -s "$stage_pointer" ]]; then
        local checkpoint="$(<"$stage_pointer")"
        if [[ -d "$checkpoint" ]]; then
            if [[ "$name" == phase2_a || "$name" == phase2_b ]]; then
                "$PYTHON_CMD" -B - "$checkpoint" "${name//_/}" "$output" <<'PY'
import json
import os
import sys
from pathlib import Path
path = Path(sys.argv[1]) / "cc_llm_state.json"
saved = json.loads(path.read_text()) if path.is_file() else {}
pointer = Path(sys.argv[3]) / "budget_endpoint_model.txt"
endpoint = Path(pointer.read_text().strip()) if pointer.is_file() else None
end_state = endpoint / "cc_llm_state.json" if endpoint else None
completed = json.loads(end_state.read_text()) if end_state and end_state.is_file() else {}
plan = completed.get("partition_contract", {})
# A resumed B run can keep the earlier run's best checkpoint. Verify that the
# completed run itself published this exact best/endpoint pair.
if endpoint and endpoint.parent != path.parent.parent:
    selection_path = endpoint.parent / "checkpoint_selection.json"
    selection = json.loads(selection_path.read_text()) if selection_path.is_file() else {}
    if (sys.argv[2] != "phase2b" or selection.get("selection") != "best"
            or selection.get("checkpoint") != str(path.parent)
            or selection.get("budget_endpoint_checkpoint") != str(endpoint)
            or endpoint.parent.parent != path.parent.parent.parent):
        raise SystemExit("Phase2 completion pointers do not match the published checkpoint selection")
if (saved.get("stage") != sys.argv[2] or completed.get("stage") != sys.argv[2]
        or not completed.get("stage_complete")
        or saved.get("partition_contract") != plan
        or saved.get("runtime_contract") != completed.get("runtime_contract")
        or plan.get("partition") != "phase2-60-40-v1"
        or plan.get("requested_total_tokens") != int(os.getenv("PHASE2_TOKENS", "10000000000"))
        or plan.get("seed") != int(os.getenv("DATA_SEED", "42"))
        or plan.get("max_length") != int(os.getenv("MAX_LENGTH", "4096"))):
    raise SystemExit("completed Phase2 pointer belongs to another/partial protocol; use a new OUT/CPT_ROOT or FORCE=true")
PY
            fi
            echo "[train] skip completed stage $name: $checkpoint"
            return
        fi
        echo "[train] stage $name has a stale completion pointer; run it again"
    fi
    echo "[train] start $name input=${input:-previous stage} output=$output"
    local instruction_output="${INS_ROOT:-${INS_OUT:-}}"
    if [[ "$name" == instruction ]]; then instruction_output="$output"; fi
    env MODEL_VARIANT="$MODEL_VARIANT" MODEL_NAME="$model_name" MODEL="$input" PYTHON_CMD="$PYTHON_CMD" \
        RESUME_FROM_CHECKPOINT="$stage_resume" \
        TRAIN_ROOT="$TRAIN_ROOT" CPT_ROOT="$CPT_ROOT" ALIGN_OUT="$ALIGN_ROOT" \
        ADAPTATION_OUT="$ADAPTATION_OUT" INS_OUT="$instruction_output" OUT="$output" bash "$script"
    [[ -s "$stage_pointer" ]] || { echo "Stage $name finished without publishing $stage_pointer" >&2; return 1; }
    stage_ran=true
    echo "[train] complete $name: $(<"$stage_pointer")"
}

ALIGN_NAME="${MODEL_NAME}-Align"
ALIGN_ROOT="${ALIGN_OUT:-$TRAIN_ROOT/$ALIGN_NAME}"
CPT_ROOT="${CPT_ROOT:-$TRAIN_ROOT/${ALIGN_NAME}-CPT}"
ADAPTATION_OUT="${ADAPTATION_OUT:-$CPT_ROOT/phase2_60_40/adaptation}"
SFT_MODEL_NAME="${ALIGN_NAME}-CPT"
BASE_INPUT=""
if [[ "$MODEL_VARIANT" == base ]]; then
    SFT_MODEL_NAME="$MODEL_NAME"
    BASE_INPUT="${BASE_MODEL:-}"
fi
if selected phase1 && ! selected cpt && ! selected phase2_a && ! selected phase2_b; then
    SFT_MODEL_NAME="$ALIGN_NAME"
fi
case "$MODEL_NAME" in
    *-INS) SFT_MODEL_NAME="${MODEL_NAME%-INS}" ;;
    *-Align|*-CPT) SFT_MODEL_NAME="$MODEL_NAME" ;;
esac
align_updated=false
adaptation_updated=false
cpt_updated=false

if selected phase1; then
    run_stage phase1 "$ALIGN_ROOT" "${PHASE1_MODEL:-}" false "$MODEL_NAME" "$ROOT/scripts/train/cpt/phase1.sh"
    align_updated="$stage_ran"
fi
if selected cpt; then
    run_stage cpt "$CPT_ROOT" "${CPT_MODEL:-}" "$align_updated" "$ALIGN_NAME" "$ROOT/scripts/train/cpt/char.sh"
    cpt_updated="$stage_ran"
fi
if selected phase2_a; then
    run_stage phase2_a "$ADAPTATION_OUT" "${PHASE2_A_MODEL:-}" "$align_updated" "$ALIGN_NAME" "$ROOT/scripts/train/cpt/phase2_a.sh"
    adaptation_updated="$stage_ran"
fi
if selected phase2_b; then
    run_stage phase2_b "$CPT_ROOT/phase2_60_40/joint" "${PHASE2_B_MODEL:-}" "$adaptation_updated" "$ALIGN_NAME" "$ROOT/scripts/train/cpt/phase2_b.sh"
    cpt_updated="$stage_ran"
    if [[ "$stage_ran" != true ]]; then
        mkdir -p -- "$CPT_ROOT"
        if [[ ! "$stage_pointer" -ef "$CPT_ROOT/next_stage_model.txt" ]]; then
            cp -- "$stage_pointer" "$CPT_ROOT/next_stage_model.txt"
        fi
        endpoint_pointer="$(dirname -- "$stage_pointer")/budget_endpoint_model.txt"
        if [[ ! "$endpoint_pointer" -ef "$CPT_ROOT/budget_endpoint_model.txt" ]]; then
            cp -- "$endpoint_pointer" "$CPT_ROOT/budget_endpoint_model.txt"
        fi
    fi
fi
INS_ROOT="${INS_OUT:-$TRAIN_ROOT/${SFT_MODEL_NAME}-INS}"
instruction_updated=false
if selected instruction; then
    run_stage instruction "$INS_ROOT" "${INSTRUCTION_MODEL:-$BASE_INPUT}" "$cpt_updated" "$SFT_MODEL_NAME" "$ROOT/scripts/train/instruction/run.sh"
    instruction_updated="$stage_ran"
fi
SFT_MODEL_NAME="${SFT_MODEL_NAME}-INS"
# 专项脚本从 INS_OUT 读取完整权重；只有用户显式传参才覆盖该来源。
if selected csc; then
    run_stage csc "$TRAIN_ROOT/${SFT_MODEL_NAME}-CSC" "${CSC_MODEL:-}" "$instruction_updated" "$SFT_MODEL_NAME" "$ROOT/scripts/train/downstream/csc.sh"
fi
if selected cgec; then
    run_stage cgec "$TRAIN_ROOT/${SFT_MODEL_NAME}-CGEC" "${CGEC_MODEL:-}" "$instruction_updated" "$SFT_MODEL_NAME" "$ROOT/scripts/train/downstream/cgec.sh"
fi
if selected ancient; then
    run_stage ancient "$TRAIN_ROOT/${SFT_MODEL_NAME}-ACT" "${ANCIENT_MODEL:-}" "$instruction_updated" "$SFT_MODEL_NAME" "$ROOT/scripts/train/downstream/ancient.sh"
fi
