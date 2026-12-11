"""Fuxi answer protocol: remove one verified leading empty think block only."""
import re
from collections import Counter

from ..common import prediction_health

ANSWER_PROTOCOL = "fuxi-answer-v1"
EMPTY_THINK = re.compile(r"^<think>\s*</think>\s*")


def answer_view(row):
    raw = row["predict_raw"]
    if not isinstance(raw, str):
        raise ValueError("Fuxi predict_raw must be text")
    answer = raw.strip()
    actions = ["strip_outer_whitespace"] if answer != raw else []
    match = EMPTY_THINK.match(answer)
    if match:
        answer = answer[match.end():]
        actions.append("remove_leading_empty_think")
    view = dict(row)
    view.pop("predict_clean", None)
    return {**view, "predict_answer": answer,
            "normalization_actions": {"version": ANSWER_PROTOCOL, "actions": actions}}


def answer_summary(rows):
    actions = Counter(action for row in rows for action in row["normalization_actions"]["actions"])
    return {"version": ANSWER_PROTOCOL, "source": "predict_raw", "scoring_input": "predict_answer",
            "samples": len(rows), "actions": dict(actions),
            "changed": sum(row["predict_raw"] != row["predict_answer"] for row in rows)}


def answer_health(rows):
    health = prediction_health(rows, output_key="predict_answer", repetition_key="predict_answer")
    health["raw"] = prediction_health(rows, output_key="predict_raw")
    health["answer_protocol"] = ANSWER_PROTOCOL
    tokens = [r["generation_tokens"] for r in rows if isinstance(r.get("generation_tokens"), int)]
    health["generation_tokens"] = {"observed": len(tokens), "unknown": len(rows) - len(tokens),
                                   "mean": sum(tokens) / len(tokens) if tokens else None,
                                   "max": max(tokens) if tokens else None}
    health["answer_characters"] = {"mean": sum(len(r["predict_answer"]) for r in rows) / len(rows) if rows else None,
                                   "max": max((len(r["predict_answer"]) for r in rows), default=0)}
    health["generation_budgets"] = dict(Counter(str(r.get("generation_budget", "unknown")) for r in rows))
    health["eos"] = {"emitted": sum(r.get("eos_emitted") is True for r in rows),
                     "not_emitted": sum(r.get("eos_emitted") is False for r in rows),
                     "unknown": sum(r.get("eos_emitted") is None for r in rows)}
    return health


def judgment_input(row):
    return {"task": row["task"], "instruction": row["instruction"], "input": row["src"],
            "reference": row["gold"], "prediction": row["predict_answer"],
            "answer_protocol": ANSWER_PROTOCOL}
