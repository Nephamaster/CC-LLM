import argparse
from pathlib import Path

from ..common import aligned_predictions, iter_jsonl, prediction_health, scoring_environment, write_json, write_line
from .answers import answer_view, answer_health, answer_summary
from .judge import validate_judgment
from .protocol import validate_prediction_input
from .metrics import c3_metrics, fuxi_metrics


def score(input_path, predictions_path, output_path, judgments_path=None):
    originals, rows = aligned_predictions(input_path, predictions_path, output_key="predict_raw")
    datasets = {r["dataset"] for r in rows}
    if len(datasets) != 1:
        raise ValueError("score C3 and Fuxi separately")
    dataset = next(iter(datasets))
    if dataset == "fuxi":
        for expected, actual in zip(originals, rows):
            validate_prediction_input(expected, actual)
        rows = [answer_view(row) for row in rows]
    judgments = {}
    judge_contracts = []
    if judgments_path:
        by_id = {row["id"]: row for row in rows}
        for item in iter_jsonl(judgments_path):
            if item["id"] not in by_id:
                raise ValueError("judgment cache does not match predictions")
            if dataset == "fuxi":
                validate_judgment(item, by_id[item["id"]])
            judgments[item["id"]] = item
            if item["judge"] not in judge_contracts:
                judge_contracts.append(item["judge"])
        if len(judge_contracts) > 1:
            raise ValueError("do not mix different judge models/configurations in one evaluation")
    if dataset == "c3":
        report = c3_metrics(rows)
    elif dataset == "fuxi":
        report = fuxi_metrics(rows, judgments)
        answer_path = Path(output_path).with_name("predictions_answer.jsonl")
        if answer_path.resolve() == Path(predictions_path).resolve():
            raise ValueError("normalized output would overwrite raw predictions; choose another output directory")
        answer_path.parent.mkdir(parents=True, exist_ok=True)
        with answer_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                write_line(handle, row)
        report.update(normalization=answer_summary(rows), answer_predictions=str(answer_path.resolve()))
    else:
        raise ValueError(dataset)
    report.update(dataset=dataset, count=len(rows),
                  judge=judge_contracts[0] if judge_contracts else None,
                  inference=answer_health(rows) if dataset == "fuxi" else prediction_health(rows),
                  environment=scoring_environment())
    write_json(output_path, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judgments", type=Path)
    args = parser.parse_args()
    print(score(args.input, args.predictions, args.output, args.judgments))


if __name__ == "__main__":
    main()
