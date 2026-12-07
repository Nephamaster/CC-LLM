"""Freeze the existing nine questions and a bounded current-protocol CLUE probe."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CLUE_TASKS = ("afqmc", "cmnli", "wsc2020", "tnews", "iflytek", "csl")
BASE = ROOT / "outputs/evaluation/clue/Qwen3-1.7B-Base-INS/checkpoint-1641-vllm/v0/samples"
SHARED = ROOT / "outputs/evaluation/clue/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/checkpoint-1000-hf/v1/samples"


def messages_from_chatml(text):
    """Recover message contents, never wrap old ChatML inside another user turn."""
    header = "<|im_start|>assistant\n"
    if not text.endswith(header):
        raise ValueError("historical prompt lacks the expected empty assistant prefix")
    body = text[:-len(header)]
    pattern = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>\n", re.S)
    matches = list(pattern.finditer(body))
    if not matches or "".join(m.group(0) for m in matches) != body:
        raise ValueError("historical ChatML cannot be recovered without guessing")
    messages = [{"role": m[1], "content": m[2]} for m in matches]
    if messages[-1]["role"] != "user":
        raise ValueError("historical prompt must end with a user question")
    return messages


def rows(path):
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                yield line_number, json.loads(line)


def previous(row):
    scores = [float(value[0]) for value in row["filtered_resps"]]
    return {"choice_index": max(range(len(scores)), key=scores.__getitem__), "scores": scores}


def build():
    result = []
    original = ROOT / "experiment/p0_01_generation/cases.jsonl"
    for line, case in rows(original):
        snapshot = case["historical"]["base"]
        result.append({"id": case["id"], "kind": "generation", "benchmark": case["benchmark"],
            "messages": messages_from_chatml(snapshot["prompt"]), "document": case["document"],
            "reference": case["reference"], "generation": snapshot["generation"],
            "source": str(original.relative_to(ROOT)), "source_line": line,
            "historical_source": snapshot["source"], "historical_prompt": snapshot["prompt"]})
    assert len(result) == 9
    for task in CLUE_TASKS:
        path = BASE / f"clue_{task}.jsonl"
        selected = []
        for line, row in rows(path):
            if row["filter"] == "none":
                selected.append((line, row))
            if len(selected) == 8:
                break
        if len(selected) != 8:
            raise ValueError(f"need eight complete frozen rows: {path}")
        counterpart = SHARED / path.name
        shared = {}
        if counterpart.exists():
            wanted = {row["doc_id"] for _, row in selected}
            for _, row in rows(counterpart):
                if row["doc_id"] in wanted and row["filter"] == "none":
                    shared[row["doc_id"]] = row
                if len(shared) == len(wanted):
                    break
        for line, row in selected:
            prompt = row["arguments"][0][0]
            choices = [arg[1] for arg in row["arguments"]]
            if not all(arg[0] == prompt for arg in row["arguments"]):
                raise ValueError("CLUE candidates have different contexts")
            other = shared.get(row["doc_id"])
            if other is not None and (other["doc"] != row["doc"] or other["target"] != row["target"] or
                                      [arg[1] for arg in other["arguments"]] != choices):
                raise ValueError("Shared CLUE document/label/choices differ")
            result.append({"id": f"clue_{task}/{row['doc_id']}", "kind": "label", "benchmark": f"clue_{task}",
                "messages": messages_from_chatml(prompt), "document": row["doc"], "choices": choices,
                "target": int(row["target"]), "source": str(path.relative_to(ROOT)), "source_line": line,
                "historical_prompt": prompt, "previous_base": previous(row),
                "previous_shared": previous(other) if other is not None else None,
                "shared_source": str(counterpart.relative_to(ROOT)) if other is not None else None})
    assert len(result) == 57 and len({r["id"] for r in result}) == 57
    output = HERE / "cases.jsonl"
    output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result))
    print(f"frozen generation=9 label=48 sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    build()
