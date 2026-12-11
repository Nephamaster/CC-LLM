"""Export paired, blinded Fuxi judge calibration samples; check human agreement."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random

from ..common import iter_jsonl, write_json, write_line
from ..runs import new_run_directory
from .answers import answer_view
from .judge import validate_judgment


def export(predictions, output, per_task=15, seed=42):
    if not 10 <= per_task <= 20:
        raise ValueError("calibration uses 10–20 paired samples per task per model")
    sources = []
    for path in predictions:
        rows = {r["id"]: answer_view(r) for r in iter_jsonl(path) if r.get("metric") == "judge"}
        if not rows or any(r.get("error") for r in rows.values()):
            raise ValueError("calibration requires successful Fuxi judge-task predictions")
        sources.append(rows)
    first = sources[0]
    if any(set(rows) != set(first) for rows in sources):
        raise ValueError("model calibration inputs must cover the same samples")
    grouped = defaultdict(list)
    for identity, row in first.items():
        for rows in sources[1:]:
            if any(rows[identity][k] != row[k] for k in ("task", "instruction", "src", "gold")):
                raise ValueError("paired models use different task inputs/references")
        grouped[row["task"]].append(identity)
    rng, selected = random.Random(seed), []
    for task, identities in sorted(grouped.items()):
        for identity in rng.sample(sorted(identities), min(per_task, len(identities))):
            selected.extend((i, rows[identity]) for i, rows in enumerate(sources))
    rng.shuffle(selected)
    destination = new_run_directory(output)
    mapping, reviews = {}, []
    with (destination / "judge_inputs.jsonl").open("w", encoding="utf-8") as handle:
        for i, (source, row) in enumerate(selected, 1):
            candidate = f"candidate-{i:04d}"
            mapping[candidate] = {"predictions": str(Path(predictions[source]).resolve()), "original_id": row["id"]}
            record = {**row, "id": candidate}
            write_line(handle, record)
            reviews.append({"id": candidate, "task": row["task"], "instruction": row["instruction"],
                            "input": row["src"], "reference": row["gold"], "prediction": row["predict_answer"],
                            "human_verdict": "", "notes": ""})
    with (destination / "review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reviews[0]))
        writer.writeheader()
        writer.writerows(reviews)
    write_json(destination / "sources.json", {"seed": seed, "per_task_per_model": per_task, "candidates": mapping})
    return destination


def compare(directory, judgments):
    directory = Path(directory)
    rows = {r["id"]: r for r in iter_jsonl(directory / "judge_inputs.jsonl")}
    entries = {}
    for entry in iter_jsonl(judgments):
        if entry["id"] not in rows:
            raise ValueError("calibration judgments do not match review inputs")
        validate_judgment(entry, rows[entry["id"]])
        entries[entry["id"]] = entry
    result = {"reviewed": 0, "compared": 0, "agreed": 0, "pending_human": 0, "pending_judge": 0, "disagreements": []}
    with (directory / "review.csv").open(encoding="utf-8-sig") as handle:
        reviews = list(csv.DictReader(handle))
    if len(reviews) != len(rows) or {r["id"] for r in reviews} != set(rows):
        raise ValueError("review rows were deleted/duplicated; retain every calibration sample")
    for review in reviews:
        original = rows[review["id"]]
        fields = {"task": "task", "instruction": "instruction", "input": "src", "reference": "gold", "prediction": "predict_answer"}
        if any(review[key] != original[value] for key, value in fields.items()):
            raise ValueError("calibration content changed; edit only human_verdict and notes")
        human = review["human_verdict"].strip()
        if not human:
            result["pending_human"] += 1
            continue
        if human not in {"Y", "N"}:
            raise ValueError("human_verdict must be Y or N")
        result["reviewed"] += 1
        judge = entries.get(review["id"], {}).get("score")
        if judge not in (0, 1):
            result["pending_judge"] += 1
            continue
        result["compared"] += 1
        agree = judge == int(human == "Y")
        result["agreed"] += agree
        if not agree:
            result["disagreements"].append({"id": review["id"], "task": review["task"], "human": human, "judge": judge})
    result["agreement"] = result["agreed"] / result["compared"] if result["compared"] else None
    result["complete"] = result["compared"] == len(rows)
    write_json(directory / "agreement.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("export")
    prepare.add_argument("--predictions", type=Path, action="append", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--per-task", type=int, default=15)
    check = sub.add_parser("check")
    check.add_argument("--directory", type=Path, required=True)
    check.add_argument("--judgments", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.predictions, args.output, args.per_task) if args.action == "export" else
          json.dumps(compare(args.directory, args.judgments), ensure_ascii=False))


if __name__ == "__main__":
    main()
