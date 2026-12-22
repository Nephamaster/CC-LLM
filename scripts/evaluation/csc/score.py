"""Score all rows. Normalize only equivalent punctuation, never replace a failed response."""
import argparse
import csv
from pathlib import Path

from ..common import aligned_predictions, prediction_health, write_json, write_line, VENDOR
from .metrics import cherrant_equalize, grouped_metrics


EQUIVALENTS = str.maketrans({
    "，": ",", "。": ".", "．": ".", "：": ":", "；": ";", "！": "!", "？": "?",
    "（": "(", "）": ")", "［": "[", "］": "]", "｛": "{", "｝": "}",
    "“": '"', "”": '"', "＂": '"', "‘": "'", "’": "'", "＇": "'",
})


def score(source, predictions, output):
    inputs, answers = aligned_predictions(source, predictions, output_key="predict_raw")
    rows = []
    for x, y in zip(inputs, answers, strict=True):
        if any(x[k] != y[k] for k in ("dataset", "subset", "src", "tgt", "messages")):
            raise ValueError(f"input or reference changed for {x['id']}")
        rows.append({**x, **{k: y[k].translate(EQUIVALENTS) for k in ("src", "tgt", "predict_raw")}})
    projected, alignment = cherrant_equalize(rows, VENDOR / "cherrant")
    with output.with_name("predictions_character.jsonl").open("w", encoding="utf-8") as file:
        for raw, row, chars in zip(answers, rows, projected, strict=True):
            row["predict_character"] = chars
            write_line(file, {**raw, "scored_src": row["src"], "scored_tgt": row["tgt"],
                              "scored_prediction": row["predict_raw"], "predict_character": chars})
    sentence = grouped_metrics(rows)
    character = grouped_metrics(rows, prediction_key="predict_character", level="character")
    summary = {}
    for dataset in sentence:
        s = sentence[dataset]["mean"]["table"]
        c = character[dataset]["mean"]["table"]
        summary[dataset] = {
            f"{level}_{kind}_{metric}": table[f"{kind}-{metric}"]
            for level, table in (("char", c), ("sentence", s))
            for kind in ("detect", "correct") for metric in ("p", "r", "f1")
        }
        summary[dataset]["FPR"] = s["FPR"]
    years = ["rsighan13", "rsighan14", "rsighan15"]
    if all(year in summary for year in years):
        summary["rsighan"] = {
            key: sum(summary[y][key] for y in years) / 3
            if all(summary[y][key] is not None for y in years) else None
            for key in summary[years[0]]
        }
    write_json(output, {"sample_count": len(rows), "datasets": sentence, "datasets_character": character,
                        "table_metrics": summary, "cherrant_stats": alignment,
                        "inference": prediction_health(answers, output_key="predict_raw"),
                        "equivalent_punctuation": {chr(k): v for k, v in EQUIVALENTS.items()}})
    with output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as file:
        columns = ["dataset", *next(iter(summary.values()))]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for key, values in summary.items():
            writer.writerow({"dataset": key, **values})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score(args.input, args.predictions, args.output)
