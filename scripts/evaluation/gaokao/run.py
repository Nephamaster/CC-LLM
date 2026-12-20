"""Run the public GAOKAO-Bench test papers using the saved INS template."""

import argparse
import json
from pathlib import Path

from ..common import ROOT, aligned_predictions, prepare_file, write_line
from ..inference import TrainingTemplatePredictor, infer, training_contract
from .score import judge_score, read_grades, score

DATA = ROOT / "data/evaluation/gaokao"
PROMPTS = {"objective": "Obj_Prompt.json", "subjective": "Sub_Prompt.json"}
RUBRIC = DATA / "Bench/Sub_Grade_Prompt_wo_marking_criterion.json"


def messages(prompt, question):
    return [{"role": "user", "content": prompt + "\n" + question}]


def prepare(output, split):
    sources = []
    rows = []
    for section, filename in PROMPTS.items():
        if split not in ("all", section):
            continue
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
            if section == "subjective" and subject == "Math":
                subject = {"I": "Math_1", "II": "Math_2"}[key.split("_")[2]]
            for example in paper["example"]:
                prompt = spec["prefix_prompt"]
                row = {**example, "id": f"{key}/{example['index']}", "dataset": "gaokao",
                       "split": section, "subject": subject, "subset": key, "task": spec["type"]}
                if row["task"] == "correction":
                    prompt, row["followup"] = prompt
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


def correction_inputs(rows):
    # English error correction first rewrites the article, then describes the edits.
    for row in rows:
        if row["task"] == "correction":
            original = (row["question"].strip() + "\n").split("不计分。")[1]
            revised = row["predict_raw"].partition("【答案】")[2].partition("<eoa>")[0].strip()
            yield {"id": row["id"], "dataset": "gaokao", "task": "correction",
                   "messages": messages(row["followup"], f"Article 1:{original}\nArticle 2:{revised}")}


def judge_inputs(rows):
    prompts = {x["keyword"]: x["prefix_prompt"] for x in json.loads(RUBRIC.read_text(encoding="utf-8"))["examples"]}
    for row in rows:
        content = (f"【题目】{row['question']}\n【分析过程】{row['analysis']}\n【标准答案】{row['answer']}\n"
                   f"【分值】{row['score']}\n【学生分析与答案】{row['predict_raw']}\n")
        yield {"id": row["id"], "dataset": "gaokao", "task": "judge",
               "messages": messages(prompts[row["subset"]], content)}


def generate(folder, args, predictor):
    path = folder / "predictions.manifest.json"
    if path.exists() and json.loads(path.read_text())["identity"]["model"]["path"] != str(args.model.resolve()):
        raise ValueError(f"different model already used in {folder}")
    result = infer(folder / "input.jsonl", folder / "predictions.jsonl", args.model,
                   batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, predictor=predictor)
    if not result["complete"]:
        raise RuntimeError(f"incomplete predictions in {folder}, rerun this stage with RUN_DIR")


def followup(folder, inputs, sources, args, predictor, run):
    if run:
        prepare_file(inputs, folder / "input.jsonl", sources, "gaokao-" + folder.name)
        generate(folder, args, predictor)
    answers = predictions(folder)
    for expected, actual in zip(inputs, answers, strict=True):
        if expected["id"] != actual["id"] or expected["messages"] != actual["messages"]:
            raise ValueError(f"stale follow-up predictions in {folder}")
    return {row["id"]: row for row in answers}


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
    corrections = list(correction_inputs(rows))
    if corrections:
        edits = followup(output / "correction", corrections, [output / "predictions.jsonl"],
                         args, predictor, generating)
        for row in rows:
            if row["id"] in edits:
                for key in ("predict_raw", "generation_tokens", "finish_reason"):
                    row[key] = edits[row["id"]].get(key)
    if args.stage == "infer":
        return

    subjective = [r for r in rows if r["split"] == "subjective"]
    maxima = {r["id"]: r["score"] for r in subjective}
    template = output / "grading_template.jsonl"
    if subjective and not template.exists():
        with template.open("x", encoding="utf-8") as handle:
            for row in subjective:
                item = {k: row[k] for k in ("id", "question", "answer", "analysis", "predict_raw", "score")}
                write_line(handle, {**item, "correction_score": []})
    grades, source = {}, None
    judge = output / "judge"
    if args.stage == "judge" and (not subjective or args.grades):
        raise ValueError("judge requires subjective questions and no GRADES override")
    if args.grades:
        grades = read_grades(args.grades, {r["id"]: r for r in subjective})
        source = str(args.grades.resolve())
    elif args.stage == "judge" or (judge / "predictions.jsonl").exists():
        results = followup(judge, list(judge_inputs(subjective)), [template, RUBRIC],
                           args, predictor, args.stage == "judge")
        grades = {key: judge_score(row["predict_raw"], maxima[key]) for key, row in results.items()}
        source = json.loads((judge / "predictions.manifest.json").read_text())["identity"]["model"]["path"]
    score(rows, output, grades, source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "prepare", "infer", "score", "judge"), required=True)
    parser.add_argument("--split", choices=("objective", "subjective", "all"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--grades", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()
    if args.stage in ("all", "infer", "judge") and not args.model:
        parser.error("--model is required for generation")
    run(args)


if __name__ == "__main__":
    main()
