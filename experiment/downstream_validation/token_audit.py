"""Read saved generations with the checkpoint's ByteLevel decoder; no weights needed."""

import json

from scripts.evaluation.common import ROOT, iter_jsonl


MODEL_NAME = "Qwen3-1.7B-Base-Char-PGCA-Align-CPT-INS"
MODEL = ROOT / "outputs/train" / MODEL_NAME / "v2/merged"
REPORTS = {
    "csc": ROOT / f"outputs/evaluation/csc/{MODEL_NAME}-CSC/downstream-full/v0/dev_check/v0/report.json",
    "cgec": ROOT / f"outputs/evaluation/fcgec/{MODEL_NAME}-CGEC/valid/downstream-full/v0/dev_check/v0/report.json",
    "ancient": ROOT / f"outputs/evaluation/fuxi/{MODEL_NAME}-ACT/shot0/downstream-full/v0/dev_check/v0/report.json",
}


def byte_alphabet():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = values.copy()
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(values, map(chr, chars)))


def decode_bytes(ids, vocab, special_ids, alphabet):
    inverse = {char: value for value, char in alphabet.items()}
    output, pending, spans, failures = [], bytearray(), [], []

    def flush():
        data = bytes(pending)
        start = 0
        while start < len(data):
            try:
                data[start:].decode("utf-8")
                break
            except UnicodeDecodeError as error:
                left, right = start + error.start, start + error.end
                failures.append({"bytes": list(data[left:right]), "reason": error.reason,
                                 "tokens": [span for span in spans if span["start"] < right and span["end"] > left]})
                start = right
        output.append(data.decode("utf-8", errors="replace"))
        pending.clear()
        spans.clear()

    for index, token_id in enumerate(ids):
        token = vocab[token_id]
        if token_id in special_ids:
            flush()
            output.append(token)
            continue
        raw = bytes(inverse[char] for char in token)
        spans.append({"index": index, "id": token_id, "token": token,
                      "start": len(pending), "end": len(pending) + len(raw)})
        pending.extend(raw)
    flush()
    return "".join(output), failures


def audit_tokenizer(tasks, model=MODEL):
    data = json.loads((model / "tokenizer.json").read_text())
    if data.get("decoder", {}).get("type") != "ByteLevel":
        raise ValueError("this saved-token audit requires the checkpoint's ByteLevel decoder")
    vocab = {value: key for key, value in data["model"]["vocab"].items()}
    vocab.update({row["id"]: row["content"] for row in data.get("added_tokens", [])})
    special = {row["id"] for row in data.get("added_tokens", []) if row.get("special")}
    alphabet = byte_alphabet()
    cases, totals = [], {}
    for task in tasks:
        path = REPORTS[task].with_name("samples.jsonl")
        rows = list(iter_jsonl(path))
        matched = 0
        for row in rows:
            decoded, failures = decode_bytes(row["token_ids"], vocab, special, alphabet)
            matched += decoded == row["raw"]
            if failures or row.get("abnormal"):
                cases.append({"task": task, "index": row["index"], "channel": row["channel"],
                              "decoder_matches_saved_raw": decoded == row["raw"],
                              "input_has_replacement": any("\ufffd" in m["content"] for m in row["messages"][:-1]),
                              "reference_has_replacement": "\ufffd" in row["reference"],
                              "invalid_byte_sequences": failures, "generated_text": row["text"],
                              "reference": row["reference"]})
        totals[task] = {"samples": len(rows), "decoder_matches_saved_raw": matched}
    characters = {}
    ranks = {tuple(pair if isinstance(pair, list) else pair.split(" ")): index
             for index, pair in enumerate(data["model"]["merges"])}
    for char in "歔欷僶俛":
        encoded = "".join(alphabet[value] for value in char.encode("utf-8"))
        token_id = data["model"]["vocab"].get(encoded)
        pieces = list(encoded)
        while len(pieces) > 1:
            rank, index = min((ranks.get((pieces[i], pieces[i + 1]), float("inf")), i)
                              for i in range(len(pieces) - 1))
            if rank == float("inf"):
                break
            pieces[index:index + 2] = [pieces[index] + pieces[index + 1]]
        characters[char] = {"utf8": list(char.encode("utf-8")), "single_token_id": token_id,
                            "standalone_bytelevel_bpe_ids": [data["model"]["vocab"][piece] for piece in pieces]}
    return {"model": str(model), "samples": totals, "characters": characters, "cases": cases,
            "scope": "saved generated IDs and ByteLevel vocabulary; no model forward or training changes"}
