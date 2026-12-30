"""Paired sentence bootstrap, error decomposition, and reading/glyph recall."""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.evaluation.common import iter_jsonl, write_json, write_line

from .data import SCORE_POLICY, WORK, features, norm, pairs, prompt_run, readings, result_dir, scoring_view


def raster(family):
    from fontTools.ttLib import TTFont
    from PIL import Image, ImageDraw, ImageFont

    path = Path(os.getenv("NOTO_DIR", "/usr/share/fonts/opentype/noto")) / f"Noto{family}CJK-Regular.ttc"
    font = ImageFont.truetype(str(path), 64, index=2)
    if not font.getname()[0].endswith("SC"):
        raise ValueError(f"expected SC font at index 2 of {path}")
    with TTFont(str(path), fontNumber=2) as t:
        cmap = set(t.getBestCmap())
        version = t["name"].getDebugName(5)

    @lru_cache(None)
    def image(c):
        if ord(c) not in cmap:
            return None
        im = Image.new("L", (80, 96))
        ImageDraw.Draw(im).text((8, 76), c, font=font, fill=255, anchor="ls")
        v = np.asarray(im, dtype=np.float32).ravel()
        return v / np.linalg.norm(v) if v.any() else None

    def similarity(a, b):
        x, y = image(a), image(b)
        return None if x is None or y is None else float(x @ y)

    return similarity, version


def sound(x, y):
    if not x or not y:
        return "U"
    if x & y:
        return "T"
    plain = lambda s: {re.sub("[0-9]$", "", p) for p in s}
    return "S" if plain(x) & plain(y) else "D"


def ci(a):
    if not np.isfinite(a[0]):
        return [None] * 3
    vals = a[1:][np.isfinite(a[1:])]
    return (
        [float(a[0]), *np.quantile(vals, [0.025, 0.975]).tolist()] if len(vals) else [float(a[0]), None, None]
    )


def rate(n, d):
    return np.divide(n * 100.0, d, out=np.full_like(n, np.nan, dtype=float), where=d > 0)


def bootstrap(rows, n, rng):
    freq = Counter(map(tuple, rows))
    weights = np.array(list(freq.values()))
    values = np.array(list(freq), dtype=float)
    return np.vstack([weights, rng.multinomial(len(rows), weights / len(rows), n)]) @ values


def report(parts, lex, fonts, n, rng):
    tags = ["T", "S", "D", "U"] + [f"{name}_{level}" for name in fonts for level in ("high", "low")]
    sums = []
    diffs = []
    bins = defaultdict(list)
    observed = defaultdict(list)
    for part, records in sorted(parts.items()):
        for a, b in records:
            s, t = a["src"], a["tgt"]
            p, q = a["predict_raw"], b["predict_raw"]
            err = s != t
            row = np.zeros(18 + 5 * len(tags), dtype=int)
            same = len(s) == len(p) == len(q)
            repaired = int(q == t) - int(p == t)
            row[:12] = [
                err,
                not err,
                p != s,
                q != s,
                err and p == t,
                err and q == t,
                not err and p != s,
                not err and q != s,
                err and p != s,
                err and q != s,
                len(p) != len(s),
                len(q) != len(s),
            ]
            if err and (p != s or q != s):
                row[12 if p == s or q == s else 14 if same else 13] = repaired
                if same:
                    edits = lambda text: {i for i, c in enumerate(text) if c != s[i]}
                    if edits(p) == edits(q) == edits(t):
                        row[15:17] = [1, repaired]
            for u, v, j, k in zip(s, t, a["predict_character"], b["predict_character"], strict=True):
                if u == v:
                    continue
                label = sound(lex.get(u), lex.get(v))
                gain = int(k == v) - int(j == v)
                both = u != j and u != k
                z = (1, int(j == v), int(k == v), gain * int(not both), gain * int(both))
                start = 18 + tags.index(label) * 5
                row[start : start + 5] += z
                if label == "D":
                    for name, sim in fonts.items():
                        value = sim(u, v)
                        if value is not None:
                            observed[name].append((row, value, z))
            bins[part].append(row)
    cuts = {}
    for name, values in observed.items():
        cut = cuts[name] = float(np.quantile([v for _, v, _ in values], 0.75))
        for row, v, z in values:
            start = 18 + tags.index(name + ("_high" if v >= cut else "_low")) * 5
            row[start : start + 5] += z
    for part, items in sorted(bins.items()):
        mat = bootstrap(items, n, rng).T
        sums.append(mat)
        e, clean, m0, m1, c0, c1, fp0, fp1, h0, h1 = mat[:10]
        da, db = e + m0, e + m1
        diff = rate(2 * c1, db) - rate(2 * c0, da)
        # Symmetric two-factor decomposition: average the two possible orders.
        components = [rate(v, da) + rate(v, db) for v in mat[12:15]]
        denom = rate(c0 + c1, db) - rate(c0 + c1, da)
        if not np.allclose(diff, sum(components) + denom, equal_nan=True):
            raise AssertionError("invalid decomposition")
        diffs.append([diff, rate(2 * h1, db) - rate(2 * h0, da), rate(fp1 - fp0, clean), *components, denom])
    macro = np.mean(diffs, axis=0)
    total = sum(sums)
    results = {
        k: ci(arr)
        for k, arr in zip(
            ("cor_f1", "det_f1", "fpr", "A_points", "B_points", "C_points", "denominator"), macro
        )
    }
    results.update(
        {
            k: ci(total[i])
            for i, k in enumerate(("A", "B", "C", "gold_positions_n", "gold_positions_gain"), 12)
        }
    )
    results["clean_count"] = int(total[1, 0])
    results["overcorrected"] = total[6:8, 0].astype(int).tolist()
    results["thresholds"] = cuts
    results["errors"] = {}
    gains = {}
    for i, k in enumerate(tags):
        count, a, b, one, both = total[18 + 5 * i : 23 + 5 * i]
        gains[k] = rate(b - a, count)
        results["errors"][k] = dict(
            n=int(count[0]),
            left=int(a[0]),
            right=int(b[0]),
            one=int(one[0]),
            both=int(both[0]),
            recall_delta=ci(gains[k]),
        )
    for name in fonts:
        results[name + "_interaction"] = ci(gains[name + "_high"] - gains[name + "_low"])
    results["shared_vs_disjoint"] = ci(gains["T"] - gains["D"])
    return results


def compare(left, right, reps=10000, glyph=True):
    def records(name):
        folder = result_dir(WORK, name)
        rows = list(iter_jsonl(folder / "predictions.jsonl"))
        indexed = {x["id"]: x for x in rows}
        report = json.loads((folder / "metrics.json").read_text())
        if not len(indexed) == len(rows) == report["n"]:
            raise ValueError("duplicate or missing rows")
        return indexed, prompt_run(report.get("metadata", {"name": name}))

    (a, left_protocol), (b, right_protocol) = records(left), records(right)
    if a.keys() != b.keys():
        raise ValueError("paired comparison requires the same ID coverage")
    for uid in a:
        if any(a[uid][k] != b[uid][k] for k in ("dataset", "subset", "src", "tgt")):
            raise ValueError(f"input mismatch {uid}")
    # Compare the same normalized text and substitutions as the benchmark scores.
    left_rows, _ = scoring_view(a.values(), left_protocol)
    right_rows, _ = scoring_view((b[uid] for uid in a), right_protocol)
    groups = defaultdict(lambda: defaultdict(list))
    lex = {k: readings(v) for k, v in features().items()}
    fonts, versions = {}, {}
    if glyph:
        for name in ("Sans", "Serif"):
            fonts[name], versions[name] = raster(name)
    out = WORK / "analysis" / f"{right}-minus-{left}"
    out.mkdir(parents=True, exist_ok=True)
    overlaps = Counter()
    train, dev = [{norm(s) for s, _ in pairs(k)} for k in ("csc_mix_dedup", "cscd_dev")]
    with (out / "overcorrection.jsonl").open("w", encoding="utf8") as f:
        for x, y in zip(left_rows, right_rows, strict=True):
            uid = x["id"]
            name = x["dataset"]
            groups[name][x["subset"]].append((x, y))
            if name.startswith("rsighan"):
                groups["rsighan"][name].append((x, y))
            key = norm(a[uid]["src"])
            overlaps[name + "/train"] += key in train
            overlaps[name + "/dev"] += key in dev
            if x["src"] == x["tgt"] and (x["predict_raw"] != x["src"] or y["predict_raw"] != x["src"]):
                write_line(f, dict(id=uid, src=x["src"], left=x["predict_raw"], right=y["predict_raw"]))
    rng = np.random.default_rng(42)
    result = {
        k: report(v, lex, fonts, reps, rng)
        for k, v in sorted(groups.items())
        if k != "rsighan" or len(v) == 3
    }
    write_json(
        out / "paired.json",
        dict(
            left=left,
            right=right,
            prediction_policy=SCORE_POLICY,
            reps=reps,
            seed=42,
            fonts=versions,
            source_overlap=dict(overlaps),
            datasets=result,
        ),
    )
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--no-glyph", action="store_true")
    a = p.parse_args()
    compare(a.left, a.right, a.reps, not a.no_glyph)
