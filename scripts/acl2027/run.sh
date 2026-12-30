#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONDONTWRITEBYTECODE=1
export TRAIN_PY="${TRAIN_PY:-$PWD/.venv/train/bin/python}"
export EVAL_PY="${EVAL_PY:-$PWD/.venv/evaluation/bin/python}"
export ACL_OUT="${ACL_OUT:-$PWD/output/current}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
cmd="${1:-check}"
if (( $# )); then shift; fi
case "$cmd" in
  check|train)
    [[ "$cmd" != check ]] || set -- check "$@"
    exec "$TRAIN_PY" -B -m scripts.acl2027.train "$@" ;;
  selftest) exec "$TRAIN_PY" -B -m scripts.acl2027.check ;;
  ablate)
    export PYTHON_CMD="$TRAIN_PY"
    exec bash scripts/acl2027/ablations/run.sh "$@" ;;
  baai|baai-eval|seed2|smoke|school|external|diagnose|fewshot|layers|c2ec|bench)
    case "$cmd" in
      baai|baai-eval|seed2|smoke) launcher="$TRAIN_PY" ;;
      *) launcher="$EVAL_PY" ;;
    esac
    exec "$launcher" -B -m scripts.acl2027.queue "$cmd" ;;
  evaluate|compare|export|analyze|audit)
    exec "$EVAL_PY" -B -m "scripts.acl2027.$cmd" "$@" ;;
  reuse)
    "$EVAL_PY" -B -m scripts.acl2027.evaluate --name base --archive base
    "$EVAL_PY" -B -m scripts.acl2027.evaluate --name full-10b --archive full
    exec "$EVAL_PY" -B -m scripts.acl2027.analyze ;;
  *) echo "Unknown command $cmd. See scripts/acl2027/README.md" >&2; exit 2 ;;
esac
