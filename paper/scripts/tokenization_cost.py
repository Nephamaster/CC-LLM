"""Reproduce raw document lengths and isolated-character coverage in the paper."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
CHAR = ROOT / "models" / "Qwen3-1.7B-Base-Char"
BASE = ROOT / "outputs/train/Qwen3-1.7B-Base-INS/benchmark-checkpoint-1641"


def token_counts(tokenizer, texts):
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    return [len(encoding.ids) for encoding in encodings]


def document_lengths(path, base, char):
    documents = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            messages = json.loads(line)["messages"]
            if len(messages) != 1 or messages[0]["role"] != "assistant":
                raise ValueError(f"Unexpected pretraining record at {path}:{len(documents) + 1}")
            documents.append(messages[0]["content"])

    for start in range(0, len(documents), 16):
        batch = documents[start : start + 16]
        yield from zip(batch, token_counts(base, batch), token_counts(char, batch), strict=True)


def document_cost(path, target_characters, base, char):
    groups = {key: Counter() for key in ("all", "has_target", "no_target")}
    for text, old, new in document_lengths(path, base, char):
        subset = "no_target" if target_characters.isdisjoint(text) else "has_target"
        for group in (groups["all"], groups[subset]):
            group.update(documents=1, base_tokens=old, char_tokens=new,
                         longer=int(new > old), shorter=int(new < old), equal=int(new == old))
    return groups


def main():
    tokenizer_paths = [model / "tokenizer.json" for model in (BASE, CHAR)]
    base, char = [Tokenizer.from_file(str(path)) for path in tokenizer_paths]
    for tokenizer in (base, char):
        tokenizer.no_padding()
        tokenizer.no_truncation()

    feature_path = CHAR / "features" / "char_features.json"
    targets = set(json.loads(feature_path.read_text(encoding="utf-8")))
    if not targets or any(len(character) != 1 for character in targets):
        raise ValueError("Expected single-character keys in the feature lexicon")
    characters = sorted(targets)
    coverage = {}
    round_trips = {}
    for label, tokenizer in (("base", base), ("char", char)):
        encoded = tokenizer.encode_batch(characters, add_special_tokens=False)
        coverage[label] = Counter(len(row.ids) for row in encoded)
        decoded = tokenizer.decode_batch([row.ids for row in encoded], skip_special_tokens=False)
        round_trips[label] = sum(a == b for a, b in zip(characters, decoded, strict=True))
    validation = {
        phase: ROOT / "data/pretrain" / phase / "validation/validation-00000.jsonl"
        for phase in ("phase1", "phase2")
    }
    report = {
        "tokenizers_version": tokenizers.__version__,
        "sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [*tokenizer_paths, feature_path, *validation.values()]
        },
        "isolated_character_token_counts": coverage,
        "exact_character_round_trips": round_trips,
        "validation": {
            phase: document_cost(path, targets, base, char) for phase, path in validation.items()
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
