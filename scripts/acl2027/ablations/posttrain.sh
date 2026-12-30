#!/usr/bin/env bash
# Follow the actual endpoints, including validated early stops.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONSAFEPATH=1 PYTHONPATH="$here/../../..:$PWD"
export PGCA_ENABLED=true
variant=$1
run=$2
"$PYTHON_CMD" -Bu - "$variant" "$run" <<'PY'
import sys
from pathlib import Path
from scripts.acl2027.ablations.stopping import is_early_endpoint
from scripts.acl2027.train import posttrain, read, weights

variant, directory = sys.argv[1:]
folder = Path(directory).resolve()
previous = folder / "initial"
total = 0
for stage, name, budget in (("phase2a", "adaptation", 6_000_000_000), ("phase2b", "joint", 4_000_000_000)):
    path = folder / "phase2_60_40" / name
    early = path / "early_stop_model.txt"
    pointer = early if early.is_file() else path / "budget_endpoint_model.txt"
    model = Path(pointer.read_text().strip()).resolve()
    state = read(model / "cc_llm_state.json")
    total += state["supervised_targets"]
    valid = (is_early_endpoint(model, state) if pointer == early else
             state["stage_complete"] and state["supervised_targets"] == budget)
    if (not model.is_relative_to(path) or state["stage"] != stage or not valid
            or state["planned_stage_targets"] != budget
            or state["auxiliary_tasks_enabled"] or state["cumulative_phase2_targets"] != total
            or Path(state["parent_model"]).resolve() != previous.resolve()
            or weights(model).get("cc_ablation") != variant):
        raise ValueError(f"Incorrect {variant} training lineage at {model}")
    previous = model
posttrain(model, folder, f"full-abl-{variant}", 42)
PY
if [[ ${CC_ABLATION_TRAIN_ONLY:-0} == 1 ]]; then
    test -s "$run/complete.json"
    test -s "$run/csc/next_stage_model.txt"
    echo "$(date -Is) training completed. Evaluation deferred to school." > "$run/logs/evaluation-deferred.txt"
    exit 0
fi
eval_py=${EVAL_PY:-$PWD/.venv/evaluation/bin/python}
"$eval_py" -Bu -m scripts.acl2027.evaluate \
    --name "trained-${variant,,}" --engine swift \
    --model "$(cat "$run/ins/next_stage_model.txt")" \
    --adapter "$(cat "$run/csc/next_stage_model.txt")" \
    --sets cscd_ns,lemon_v2,sighan,ecspell,faspell_ocr,yacsc \
    --batch 8 --tokens 1024 --resources "$run/complete.json"
