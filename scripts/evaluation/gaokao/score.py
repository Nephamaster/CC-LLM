"""GAOKAO-Bench scoring, following OpenLMLab's bench_function and OBJ/SUB_score_evaluation."""

import re
from collections import defaultdict
from statistics import mean

from ..common import iter_jsonl, prediction_health, write_json, write_line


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


def read_grades(path, responses):
    grades = {}
    for row in iter_jsonl(path):
        key = row["id"]
        if key not in responses or key in grades:
            raise ValueError(f"unknown or duplicate subjective grade: {key}")
        if "predict_raw" in row and row["predict_raw"] != responses[key]["predict_raw"]:
            raise ValueError(f"grade belongs to a different response: {key}")
        scores = [s for s in row["correction_score"] if s is not None]
        if any(type(s) not in (int, float) or not 0 <= s <= responses[key]["score"] for s in scores):
            raise ValueError(f"invalid grade: {key}")
        grades[key] = round(mean(scores), 2) if scores else None
    return grades


def judge_score(text, maximum):
    totals = re.findall(r"【总分】\s*(?:.*=)?\s*(\d+\.?\d*)\s*分", text)
    if len(totals) == 1 and 0 <= float(totals[0]) <= maximum:
        return round(float(totals[0]), 2)
    return None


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


def exam_scores(objective, subjective):
    # Objective and subjective point allocations from merge_OBJ_SUB_score.py.
    weights = {"Chinese": (45, 105), "English": (105, 45), "Physics": (44, 66),
               "Chemistry": (50, 50), "Biology": (27, 63), "Politics": (50, 50),
               "History": (50, 50), "Geography": (40, 60), "Math_1": (60, 90), "Math_2": (60, 90)}
    math = {"Math_1": "2010-2022_Math_I_MCQs", "Math_2": "2010-2022_Math_II_MCQs"}
    subjects = {}
    for name, (obj, sub) in weights.items():
        group = objective["by_type"][math[name]] if name in math else objective["by_subject"][name]
        subjects[name] = round(round(obj * group["scoring_rate"], 3)
                               + round(sub * subjective["by_subject"][name]["scoring_rate"], 3), 3)
    common = subjects["Chinese"] + subjects["English"]
    return {"by_subject": subjects,
            "science": round(common + sum(subjects[k] for k in ("Math_1", "Physics", "Chemistry", "Biology")), 1),
            "liberal_arts": round(common + sum(subjects[k] for k in ("Math_2", "Politics", "History", "Geography")), 1)}


def score(rows, output, grades, source):
    report = {"inference": prediction_health(rows, output_key="predict_raw"),
              "grading_source": source, "table_metrics": {}}
    sections = defaultdict(list)
    with (output / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            if row["split"] == "objective":
                result = objective(row)
            else:
                result = {"points": grades.get(row["id"]), "possible": row["score"], "questions": 1}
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
    if "objective" in sections and "subjective" in sections and not report["subjective"]["pending"]:
        report["exam_scores"] = exam_scores(report["objective"], report["subjective"])
    write_json(output / "metrics.json", report)
