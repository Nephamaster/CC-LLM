"""Run the public GAOKAO-Bench test papers using the saved INS template."""

import argparse
import json
from pathlib import Path

from ..common import ROOT, aligned_predictions, prepare_file, write_line
from ..inference import TrainingTemplatePredictor, infer, training_contract
from .score import score

DATA = ROOT / "data/evaluation/gaokao"


def messages(prompt, question):
    return [{"role": "user", "content": prompt + "\n" + question}]


def prepare(output, split):
    sources = []
    rows = []
    section = "objective"
    filename = "Obj_Prompt.json"
    prompts = DATA / "Bench" / filename
    sources.append(prompts)
    for spec in json.loads(prompts.read_text(encoding="utf-8"))["examples"]:
        key = spec["keyword"]
        path = DATA / "Data" / f"{section.title()}_Questions" / f"{key}.json"
        sources.append(path)
        paper = json.loads(path.read_text(encoding="utf-8"))
        if paper.get("keywords", paper.get("keyword")) != key or not paper["example"]:
            raise ValueError(f"invalid GAOKAO-Bench paper: {path}")
        subject = key.split("_")[1]
        if subject == "Political":
            subject = "Politics"
        for example in paper["example"]:
            prompt = spec["prefix_prompt"]
            row = {**example, "id": f"{key}/{example['index']}", "dataset": "gaokao",
                   "split": section, "subject": subject, "subset": key, "task": spec["type"]}
            row["messages"] = messages(prompt, row["question"].strip() + "\n")
            rows.append(row)
    report = prepare_file(rows, output / "input.jsonl", sources, f"gaokao-{split}")
    if report["protocol"] != f"gaokao-{split}":
        raise ValueError("RUN_DIR has a different GAOKAO-Bench split")
    print(f"[gaokao] {report['count']} inputs prepared")


def predictions(folder):
    inputs, results = aligned_predictions(folder / "input.jsonl", folder / "predictions.jsonl",
                                          output_key="predict_raw")
    for row, result in zip(inputs, results):
        if row["messages"] != result["messages"]:
            raise ValueError(f"prediction prompts differ from inputs in {folder}")
        for key in ("predict_raw", "generation_tokens", "finish_reason"):
            row[key] = result.get(key)
    return inputs


def generate(folder, args, predictor):
    path = folder / "predictions.manifest.json"
    if path.exists() and json.loads(path.read_text())["identity"]["model"]["path"] != str(args.model.resolve()):
        raise ValueError(f"different model already used in {folder}")
    result = infer(folder / "input.jsonl", folder / "predictions.jsonl", args.model,
                   batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, predictor=predictor)
    if not result["complete"]:
        raise RuntimeError(f"incomplete predictions in {folder}, rerun this stage with RUN_DIR")


def run(args, predictor=None):
    output = args.output
    if args.stage in ("all", "prepare"):
        prepare(output, args.split)
    if args.stage == "prepare":
        return
    generating = args.stage in ("all", "infer")
    if generating:
        if predictor is None:
            predictor = TrainingTemplatePredictor(args.model, None, training_contract(args.model),
                                                  args.batch_size, args.max_new_tokens,
                                                  generation_log=output / "predictions.generation.jsonl")
        generate(output, args, predictor)
    rows = predictions(output)
    score(rows, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "prepare", "infer", "score"), required=True)
    parser.add_argument("--split", choices=("objective",), default="objective")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()
    if args.stage in ("all", "infer") and not args.model:
        parser.error("--model is required for generation")
    run(args)


if __name__ == "__main__":
    main()
