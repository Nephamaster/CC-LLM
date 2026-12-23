"""Canonical CSC IDs, prompt sets and aligned, coverage-checked scoring."""

import json
import os
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from scripts.evaluation.common import ROOT, VENDOR, iter_jsonl, write_json, write_line
from scripts.evaluation.csc.metrics import calculate_metrics, cherrant_equalize
from scripts.evaluation.csc.prepare import rows, select_files

DATA = Path(os.environ.get("DATA_ROOT", ROOT / "data")).resolve()
CURRENT = ROOT / "output/current"
WORK = Path(os.environ.get("ACL_OUT", CURRENT)).resolve()
TRAIN = Path(os.environ.get("TRAIN_ROOT", ROOT / "output/models/train")).resolve()
CONTROL_RUNS = TRAIN / "controls" if WORK == CURRENT else WORK / "training"
REPORTS = WORK / "reports" if WORK == CURRENT else WORK
SETS = "cscd_ns,lemon_v2,sighan,ecspell,faspell_ocr,yacsc"
# The same one-to-one equivalents as the experiment table. Preserve insertions,
# deletions, letters, digits and whitespace; norm() is for overlap checks only.
EQUIVALENTS = str.maketrans({
    "，": ",", "。": ".", "．": ".", "：": ":", "；": ";", "！": "!", "？": "?",
    "（": "(", "）": ")", "［": "[", "］": "]", "｛": "{", "｝": "}",
    "“": '"', "”": '"', "＂": '"', "‘": "'", "’": "'", "＇": "'",
})
PROMPT = (
    "请纠正下列句子中的错别字。只返回纠正后的完整句子，不添加解释，不增删字符。原句没有错别字时原样返回。\n"
)
PROMPT_RUNS = {"full-zero": "zero", "full-five": "five"}
PROMPT_POLICY = "exact-instruction-once-v1"


def dataset(selection=SETS):
    if selection == "dev":
        for i, (s, t) in enumerate(pairs("cscd_dev"), 1):
            yield dict(id=f"dev-{i}", dataset="dev", subset="dev", src=s, tgt=t)
    else:
        yield from rows(select_files(DATA / "evaluation/csc", selection))


def pairs(name):
    for row in iter_jsonl(DATA / "downstream/csc" / f"{name}.jsonl"):
        user, bot = row["messages"]
        yield user["content"], bot["content"]


def norm(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def features():
    path = Path(os.environ.get("FEATURES", ROOT / "output/models/build/Qwen3-1.7B-Base-Char/features/char_features.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def readings(item):
    return {
        p
        for p, ok in zip(item["raw"]["pinyins"], item["pinyin_mask"], strict=True)
        if ok and not p.startswith("<")
    }


def examples():
    """Alternate bare and punctuated endings in both sides of the fixed five demonstrations."""
    blocked = {norm(r[k]) for split in ("dev", SETS) for r in dataset(split) for k in ("src", "tgt")}
    lex = features()
    slots = {}
    for index, (src, tgt) in enumerate(pairs("csc_mix_dedup"), 1):
        if not 12 <= len(src) <= 42 or len(src) != len(tgt) or any(norm(x) in blocked for x in (src, tgt)):
            continue
        errors = [(a, b) for a, b in zip(src, tgt) if a != b]
        if not errors:
            kind = "clean1" if "clean1" not in slots else "clean2"
        elif len(errors) > 1:
            kind = "multiple"
        else:
            a, b = errors[0]
            if a not in lex or b not in lex:
                continue
            x, y = lex[a], lex[b]
            if readings(x) & readings(y):
                kind = "same_reading"
            elif (
                x["radical_stroke_id"] == y["radical_stroke_id"] > 2
                and x["structure_id"] == y["structure_id"] > 2
            ):
                kind = "same_structure"
            else:
                continue
        if kind in slots or not (src.endswith("。") and tgt.endswith("。")):
            continue
        original = (src, tgt)
        if kind in ("clean1", "same_structure", "multiple"):
            # Only change the demonstration, never the evaluation query or prediction.
            src, tgt = src[:-1], tgt[:-1]
            if not (src[-1].isalnum() and tgt[-1].isalnum()):
                continue
            if any(norm(x) in blocked for x in (src, tgt)):
                continue
        slots[kind] = dict(src=src, tgt=tgt, kind=kind, train_line=index)
        blocked.update(norm(x) for x in (*original, src, tgt))
        if len(slots) == 5:
            return [slots[k] for k in ("clean1", "same_reading", "same_structure", "clean2", "multiple")]
    raise ValueError("could not select two clean and three erroneous demonstrations")


def messages(src, protocol, demos):
    if protocol == "bare":
        return [{"role": "user", "content": src}]
    if protocol not in ("zero", "five") or (protocol == "five" and len(demos) != 5):
        raise ValueError("invalid prompt protocol or incomplete demonstrations")
    result = []
    if protocol == "five":
        for ex in demos:
            result.extend(
                [{"role": "user", "content": PROMPT + ex["src"]}, {"role": "assistant", "content": ex["tgt"]}]
            )
    return result + [{"role": "user", "content": PROMPT + src}]


def verify(row, ref):
    if any(row.get(k) != ref[k] for k in ("id", "src", "tgt")):
        raise ValueError(f"prediction ID/source/gold mismatch for {ref['id']}")
    if row.get("error") or not isinstance(row.get("predict_raw"), str):
        raise ValueError(f"inference incomplete at {ref['id']}")


def align(refs, paths, *, allow_extra=False):
    expected = {r["id"]: r for r in refs}
    if len(expected) != len(refs) or not refs:
        raise ValueError("empty input or duplicate reference IDs")
    found = {}
    for p in paths:
        for r in iter_jsonl(p):
            key = r["id"]
            if key not in expected and allow_extra:
                continue
            if key not in expected or key in found:
                raise ValueError(f"unexpected/duplicate prediction ID: {key}")
            ref = expected[key]
            verify(r, ref)
            found[key] = {**r, **{k: ref[k] for k in ("dataset", "subset", "src", "tgt")}}
    if len(found) != len(refs):
        raise ValueError(
            f"incomplete coverage {len(found)}/{len(refs)}, first missing {next(k for k in expected if k not in found)}"
        )
    return [found[r["id"]] for r in refs]


def stats(group):
    raw = calculate_metrics(group)
    chars = calculate_metrics(group, "predict_character", include_characters=True)
    out = {}
    for level, source in [("char", chars), ("sentence", raw)]:
        for metric in ("detection", "correction"):
            for name, v in source[f"{level}_{metric}"].items():
                if name != "accuracy":
                    out[f"{level}_{metric}_{name}"] = v
    out["fpr"] = raw["table"]["FRP"] if raw["raw"]["correct_sentence"] else None
    out["unequal_pct"] = 100 * sum(len(x["src"]) != len(x["predict_raw"]) for x in group) / len(group)
    return out


def grouped(rows):
    groups = defaultdict(list)
    for r in rows:
        name = r["dataset"]
        groups[name, r["subset"]].append(r)
        if name.startswith("rsighan"):
            groups["rsighan", name].append(r)
    result = {}
    for name in sorted({k[0] for k in groups}):
        parts = {s: stats(v) for (d, s), v in groups.items() if d == name}
        if name == "rsighan" and len(parts) != 3:
            continue
        mean = {}
        for k in next(iter(parts.values())):
            values = [m[k] for m in parts.values()]
            mean[k] = sum(values) / len(values) if None not in values else None
        result[name] = dict(
            mean=mean, subsets=parts, n=sum(len(v) for (d, s), v in groups.items() if d == name)
        )
    return result


def prompt_run(metadata):
    name = metadata.get("name")
    if (name in PROMPT_RUNS and metadata.get("engine", "swift") == "swift"
            and metadata.get("prompt", "native") in ("native", PROMPT_RUNS[name])):
        return name
    return None


def result_dir(work, name):
    """Prefer finished postprocessing for jobs started before the protocol change."""
    folder = work / "results" / name
    processed = folder / "postprocessed"
    if name in PROMPT_RUNS and all((processed / f).is_file() for f in ("predictions.jsonl", "metrics.json")):
        return processed
    return folder


def scoring_text(row, name):
    """B14/B15 only. Never remove the source, examples or part of the answer."""
    raw = row["predict_raw"]
    if name not in PROMPT_RUNS or not raw.startswith(PROMPT):
        return raw
    if raw == row["src"]:
        return raw
    if row.get("messages") and row["messages"][-1] != {"role": "user", "content": PROMPT + row["src"]}:
        return raw
    return raw[len(PROMPT):]


def scoring_view(records, name=None):
    """Recompute character alignment after normalization, even for archived predictions."""
    rows = []
    for r in records:
        text = scoring_text(r, name)
        view = dict(r, src=r["src"].translate(EQUIVALENTS), tgt=r["tgt"].translate(EQUIVALENTS),
                    predict_raw=text.translate(EQUIVALENTS))
        if name in PROMPT_RUNS:
            view.update(predict_scored=text, prompt_stripped=text != r["predict_raw"])
        rows.append(view)
    char, projection = cherrant_equalize(rows, VENDOR / "cherrant")
    for row, pred in zip(rows, char, strict=True):
        row["predict_character"] = pred
    return rows, projection


def score(records, folder, metadata):
    name = prompt_run(metadata)
    scored, projection = scoring_view(records, name)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "predictions.tmp").open("w", encoding="utf-8") as f:
        for raw, row in zip(records, scored, strict=True):
            result = dict(raw, predict_character=row["predict_character"])
            if name:
                result.update(predict_scored=row["predict_scored"], prompt_stripped=row["prompt_stripped"])
            write_line(f, result)
    (folder / "predictions.tmp").replace(folder / "predictions.jsonl")
    report = dict(
        metadata=metadata,
        n=len(records),
        datasets=grouped(scored),
        equivalent_punctuation={chr(k): v for k, v in EQUIVALENTS.items()},
        projection=projection,
        finish_reasons=dict(Counter(x.get("finish_reason", "unknown") for x in records)),
        parse_failures=sum(bool(x.get("parse_error")) for x in records),
        empty=sum(not x["predict_raw"] for x in scored),
    )
    if name:
        report["prompt_processing"] = dict(
            policy=PROMPT_POLICY, prefix=PROMPT, stripped=sum(r["prompt_stripped"] for r in scored),
            raw_empty=sum(not r["predict_raw"] for r in records),
            raw_unequal=sum(len(r["src"]) != len(r["predict_raw"]) for r in records),
            scored_unequal=sum(len(r["src"]) != len(r["predict_scored"]) for r in scored),
            scored_empty=report["empty"],
        )
    write_json(folder / "metrics.tmp", report)
    (folder / "metrics.tmp").replace(folder / "metrics.json")
    return report
