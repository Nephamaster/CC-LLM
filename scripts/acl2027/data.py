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
PROMPT = (
    "请纠正下列句子中的错别字。只返回纠正后的完整句子，不添加解释，不增删字符。原句没有错别字时原样返回。\n"
)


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
    """Take the first eligible training pair in each category, with no test/dev text overlap."""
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
        if kind not in slots:
            slots[kind] = dict(src=src, tgt=tgt, kind=kind, train_line=index)
            blocked.update([norm(src), norm(tgt)])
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


def score(records, folder, metadata, *, archived=False):
    if archived:
        if not all(
            len(x["predict_character"]) == len(x["src"])
            and (len(x["predict_raw"]) != len(x["src"]) or x["predict_raw"] == x["predict_character"])
            for x in records
        ):
            raise ValueError("bad archived character projection")
        projection = {"archived": True}
    else:
        char, projection = cherrant_equalize(records, VENDOR / "cherrant")
        for r, pred in zip(records, char, strict=True):
            r["predict_character"] = pred
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "predictions.tmp").open("w", encoding="utf-8") as f:
        for r in records:
            write_line(f, r)
    (folder / "predictions.tmp").replace(folder / "predictions.jsonl")
    report = dict(
        metadata=metadata,
        n=len(records),
        datasets=grouped(records),
        projection=projection,
        finish_reasons=dict(Counter(x.get("finish_reason", "unknown") for x in records)),
        parse_failures=sum(bool(x.get("parse_error")) for x in records),
        empty=sum(not x["predict_raw"] for x in records),
    )
    write_json(folder / "metrics.tmp", report)
    (folder / "metrics.tmp").replace(folder / "metrics.json")
    return report
