"""Fuxi A/B/C/D conditional likelihood diagnostic, separate from generation accuracy."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from tqdm import tqdm

from ..common import iter_jsonl, write_json, write_line
from ..generation import FUXI_BUDGET
from ..inference import TrainingTemplatePredictor, training_contract
from ..runs import new_run_directory
from .protocol import model_identity

LETTERS = "ABCD"


def select_choice(scores):
    if set(scores) != set(LETTERS) or not all(math.isfinite(value) for value in scores.values()):
        raise ValueError("all four candidate likelihoods must be finite")
    return max(LETTERS, key=lambda letter: scores[letter])


def run(args):
    import torch
    import torch.nn.functional as F

    rows = [row for row in iter_jsonl(args.input) if row.get("metric") == "acc"]
    if args.limit:
        rows = rows[:args.limit]
    if not rows or any(row["dataset"] != "fuxi" or row["gold"].strip() not in LETTERS for row in rows):
        raise ValueError("input must contain Fuxi multiple-choice tasks")
    output = new_run_directory(args.output)
    contract = training_contract(args.model, args.adapter)
    predictor = TrainingTemplatePredictor(args.model, args.adapter, contract, 1, FUXI_BUDGET)
    template, model = predictor.engine.template, predictor.engine.model
    template.set_mode("transformers")
    model.eval()
    candidates = {letter: template.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS}
    if any(not ids for ids in candidates.values()) or len({tuple(ids) for ids in candidates.values()}) != 4:
        raise ValueError("tokenizer must distinguish four nonempty candidate encodings")
    totals, correct = Counter(), Counter()
    write_json(output / "manifest.json", {"protocol": "fuxi-letter-loglikelihood-v1", "complete": False,
               "diagnostic_only": True, "input": str(args.input.resolve()), "model": model_identity(args.model),
               "adapter": model_identity(args.adapter) if args.adapter else None,
               "template": contract, "candidate_token_ids": candidates, "length_normalization": False,
               "eos_scored": False, "ties": "first in ABCD", "samples": len(rows)})
    with torch.inference_mode(), (output / "scores.jsonl").open("w", encoding="utf-8") as handle:
        for row in tqdm(rows, desc="Fuxi choice likelihood", unit="sample"):
            context = template.encode({"messages": row["messages"]})["input_ids"]
            if not context or len(context) + max(map(len, candidates.values())) > model.config.max_position_embeddings:
                raise ValueError(f"choice context exceeds model window: {row['id']}")
            scores = {}
            if all(len(ids) == 1 for ids in candidates.values()):
                ids = torch.tensor([context], device=model.device)
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1].float()
                logprobs = F.log_softmax(logits, dim=-1)
                scores = {letter: logprobs[ids[0]].item() for letter, ids in candidates.items()}
            else:
                for letter, continuation in candidates.items():
                    ids = torch.tensor([context + continuation], device=model.device)
                    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
                    predicted = logits[0, len(context) - 1: -1].float()
                    target = torch.tensor(continuation, device=predicted.device)
                    scores[letter] = -F.cross_entropy(predicted, target, reduction="sum").item()
            prediction = select_choice(scores)
            totals[row["task"]] += 1
            correct[row["task"]] += prediction == row["gold"].strip()
            write_line(handle, {"id": row["id"], "task": row["task"], "gold": row["gold"],
                                "prediction": prediction, "scores": scores, "prompt_token_ids": context,
                                "tie": sum(value == max(scores.values()) for value in scores.values()) > 1})
            handle.flush()
    report = {"diagnostic_only": True, "protocol": "fuxi-letter-loglikelihood-v1",
              "tasks": {task: {"count": n, "correct": correct[task], "accuracy": 100 * correct[task] / n}
                        for task, n in totals.items()}}
    write_json(output / "metrics.json", report)
    manifest = json.loads((output / "manifest.json").read_text())
    write_json(output / "manifest.json", {**manifest, "complete": True})
    print(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
