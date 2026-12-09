import argparse
from pathlib import Path

from ..common import VENDOR, aligned_predictions, scoring_environment, write_json
from .metrics import evaluate_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    aligned_predictions(args.input, args.predictions, output_key="predict_raw")
    report = evaluate_files([args.predictions], args.output, VENDOR / "cherrant",
                            args.output.with_name("predictions_character.jsonl"))
    report.update(environment=scoring_environment())
    for field, grouped in (("table_metrics", "datasets_character"), ("sentence_table_metrics", "datasets")):
        report[field] = {
            name: {metric: value["mean"]["table"][f"correct-{short}"]
                   for metric, short in (("precision", "p"), ("recall", "r"), ("f1", "f1"))}
            for name, value in report[grouped].items()
        }
    write_json(args.output, report)


if __name__ == "__main__":
    main()
