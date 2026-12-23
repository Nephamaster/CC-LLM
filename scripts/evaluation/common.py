from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path(__file__).parent / "vendor"
CMMLU_ARCHIVE = ROOT / "data/evaluation/cmmlu/cmmlu_v1_0_1.zip"


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def iter_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{number}: expected JSON object")
                yield value


def write_json(path, value):
    ensure_dir(Path(path).parent)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_line(handle, value):
    handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def read_journal(path):
    """Recover only an interrupted final write in our own append-only journals."""
    with Path(path).open("rb+") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if not line.endswith(b"\n") and not handle.read(1):
                    handle.truncate(offset)
                    break
                raise ValueError(f"malformed journal record before EOF: {path}")
            if not line.endswith(b"\n"):
                handle.write(b"\n")
            yield row


def prediction_health(rows, *, output_key="predict_clean", repetition_key=None):
    from collections import Counter
    from scripts.train.downstream.dev_metrics import repeated_text
    n = len(rows)
    reasons = Counter(r.get("finish_reason") or "unknown" for r in rows)
    stopped = sum(r.get("finish_reason") in {"stop", "eos", "eos_token", "stop_sequence"} for r in rows)
    truncated = sum(r.get("finish_reason") == "length" for r in rows)
    repeated = sum(repeated_text(r[repetition_key] if repetition_key else r.get("predict_raw", r[output_key])) for r in rows)
    report = {"samples": n, "empty_outputs": sum(not r[output_key] for r in rows),
              "empty_output_source": output_key,
              "repetition_source": repetition_key or "predict_raw (fallback to output field)",
              "finish_reasons": dict(reasons), "normal_stop_count": stopped, "truncation_count": truncated,
              "repetition_count": repeated, "normal_stop_rate": stopped/n if n else None,
              "truncation_rate": truncated/n if n else None, "repetition_rate": repeated/n if n else None,
              "denominator": "all samples, including errors/unknown finish reasons",
              "repetition_detector": "raw-text terminal loops; heuristic, not semantic repetition",
              "note": "backend stop is not proof that im_end was emitted; exact EOS IDs are checked in Dev acceptance"}
    tasks = {r.get("task") for r in rows}
    if len(tasks) > 1:
        report["by_task"] = {task: prediction_health([r for r in rows if r.get("task") == task], output_key=output_key,
                                                   repetition_key=repetition_key) for task in sorted(tasks)}
    return report


def scoring_environment():
    return {"implementation": "repository-local scoring code"}


def is_cjk_char(value):
    import regex

    return bool(regex.fullmatch(r"\p{Unified_Ideograph}", value))


def prepare_file(rows, output, sources, protocol):
    output = Path(output)
    if output.exists():
        manifest = json.loads(output.with_suffix(".manifest.json").read_text())
        return manifest
    ensure_dir(output.parent)
    seen = set()
    counts = {}
    with output.open("x", encoding="utf-8") as handle:
        for row in rows:
            if row["id"] in seen:
                raise ValueError(f"duplicate evaluation id: {row['id']}")
            seen.add(row["id"])
            key = f"{row['dataset']}/{row['task']}"
            counts[key] = counts.get(key, 0) + 1
            write_line(handle, row)
    if not seen:
        raise ValueError("empty evaluation dataset")
    report = {"count": len(seen), "counts": counts, "sources": [str(Path(p)) for p in sources],
              "protocol": protocol}
    write_json(output.with_suffix(".manifest.json"), report)
    return report


def aligned_predictions(input_path, prediction_path, *, output_key="predict_clean"):
    originals = list(iter_jsonl(input_path))
    if not originals:
        raise ValueError("cannot score an empty evaluation input")
    predictions = list(iter_jsonl(prediction_path))
    if len(originals) != len(predictions):
        raise ValueError(f"incomplete predictions: {len(predictions)}/{len(originals)}")
    seen = set()
    for expected, actual in zip(originals, predictions):
        if actual.get("id") != expected["id"] or actual["id"] in seen:
            raise ValueError("prediction order/IDs do not match the input")
        seen.add(actual["id"])
        if actual.get("error"):
            raise ValueError(f"inference error in {actual['id']}; retry inference before scoring")
        if not isinstance(actual.get(output_key), str):
            raise ValueError("prediction must be text, including empty text for a genuine empty generation")
    return originals, predictions
