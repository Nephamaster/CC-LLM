"""GAOKAO-Bench scoring, following OpenLMLab's bench_function and OBJ/SUB_score_evaluation."""

import re
from collections import defaultdict

from ..common import prediction_health, write_json, write_line


def extract(text, kind, count):
    if kind == "single_choice":
        return re.findall("[A-D]", text)[-1:]
    if kind == "multi_question_choice":
        marked = re.findall(r"【答案】\s*[:：]*\s*([A-Z])", text)
        return marked if len(marked) == count else re.findall("[A-Z]", text)[:count]
    if kind == "multi_choice":
        text = re.sub(r"\s+", "", text)
        start = text.find("【答案】")
        letters = re.findall("[A-D]", text[start:] if start > 0 else text[-10:])
        return ["".join(letters)] if letters else []
    if kind == "five_out_of_seven":
        return re.findall("[A-G]", text)[:5]
    raise ValueError(f"unknown objective task: {kind}")


def objective(row):
    gold = row["answer"]
    answers = extract(row["predict_raw"], row["task"], len(gold))
    # The reference evaluator gives no credit for an incomplete group of choices.
    points = 0
    if len(answers) == len(gold):
        for actual, expected in zip(answers, gold):
            if actual == expected:
                points += row["score"]
            elif row["subject"] == "Physics" and set(actual) <= set(expected):
                points += 3
    return {"extracted": answers, "points": points, "questions": len(gold),
            "possible": row["score"] * len(gold)}


def totals(items):
    possible = sum(item["possible"] for item in items)
    pending = sum(item["points"] is None for item in items)
    earned = None if pending else sum(item["points"] for item in items)
    return {"rows": len(items), "question_num": sum(item["questions"] for item in items),
            "pending": pending, "total_score": possible, "correct_score": earned,
            "scoring_rate": None if pending else round(earned / possible, 3)}


def grouped(items, key):
    groups = defaultdict(list)
    for item in items:
        groups[item[key]].append(item)
    return {name: totals(group) for name, group in groups.items()}


def score(rows, output):
    report = {"inference": prediction_health(rows, output_key="predict_raw"),
              "table_metrics": {}}
    sections = defaultdict(list)
    with (output / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            result = objective(row)
            item = {key: row[key] for key in ("id", "split", "subject", "subset", "year")}
            item.update(result)
            sections[row["split"]].append(item)
            write_line(handle, item)
    for split, items in sections.items():
        summary = totals(items)
        summary.update(by_subject=grouped(items, "subject"), by_type=grouped(items, "subset"))
        report[split] = summary
        report["table_metrics"][split] = summary["scoring_rate"]
        print(f"[gaokao] {split} rows={len(items)} pending={summary['pending']} rate={summary['scoring_rate']}")
    write_json(output / "metrics.json", report)
