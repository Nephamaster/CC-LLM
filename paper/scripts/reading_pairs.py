"""Recompute paired reading diagnostics and render the manuscript figure."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "outputs/experiments/rnd2/p0_pgca_probe/probe_samples.jsonl"
LEXICON = ROOT / "models/Qwen3-1.7B-Base-Char/features/char_features.json"
FIGURE = ROOT / "paper/figures/reading_pairs.pdf"


def top_reading(row, layer):
    attention = row["layers"][layer]
    if attention["top1_tie_count"] == 1:
        return attention["ranking"][0][0]
    return None


def count_distinct_entries(lexicon):
    signatures = Counter()
    for entry in lexicon.values():
        candidates = zip(entry["pinyin_ids"], entry["shengmu_ids"], entry["yunmu_ids"],
                         entry["tone_ids"], entry["pinyin_mask"], strict=True)
        readings = tuple(sorted((p, i, f, t) for p, i, f, t, active in candidates
                                if active and p > 2))
        glyph = tuple(entry[key] for key in ("stroke_count_id", "radical_stroke_id", "structure_id"))
        if all(value <= 2 for value in glyph):
            glyph = ()
        signatures[readings, glyph] += 1
    return {"characters": len(lexicon), "distinct_signatures": len(signatures),
            "characters_with_unique_signature": sum(size == 1 for size in signatures.values())}


def analyze():
    with PROBE.open() as stream:
        rows = [row for row in map(json.loads, stream) if row["kind"] == "polyphone"]
    lexicon = json.loads(LEXICON.read_text())
    by_character = defaultdict(list)
    correct_first = 0
    uniform = 0
    for row in rows:
        by_character[row["target"]].append(row)
        candidates = lexicon[row["target"]]["raw"]["pinyins"]
        assert row["reviewed"] and row["pinyin"] in candidates
        for layer in row["layers"].values():
            assert set(candidates) == {reading for reading, _ in layer["ranking"]}
        correct_first += candidates[0] == row["pinyin"]
        uniform += 1 / len(set(candidates))

    pair_expectation = sum(1 / len(lexicon[c]["raw"]["pinyins"]) ** 2 for c in by_character)
    counts = {}
    for layer in rows[0]["layers"]:
        tally = Counter()
        for pair in by_character.values():
            assert len(pair) == 2 and pair[0]["pinyin"] != pair[1]["pinyin"]
            choices = [top_reading(row, layer) for row in pair]
            # The observed sample has a unique top reading at every layer.
            assert None not in choices
            correct = sum(choice == row["pinyin"] for choice, row in zip(choices, pair))
            tally["contexts_correct"] += correct
            tally["both_correct"] += correct == 2
            tally["changed"] += choices[0] != choices[1]
        counts[layer] = dict(tally)
    both_in_any_layer = sum(
        any(pair_outcome(pair, layer) == "both" for layer in counts)
        for pair in by_character.values()
    )
    print(json.dumps({"both_correct_in_any_layer": both_in_any_layer, "contexts": len(rows), "characters": len(by_character),
                      "lexicon_first": correct_first, "uniform_expected": uniform, "uniform_expected_pairs": pair_expectation,
                      "layers": counts, "lexicon": count_distinct_entries(lexicon)}, indent=2))
    return rows, by_character, counts


INK = "#203746"
TEAL = "#157A78"
OCHRE = "#B66234"
MUTED = "#4D6068"
RULE = "#CBD3D3"


def pair_outcome(pair, layer):
    first, second = (top_reading(row, layer) for row in pair)
    if first == second:
        return "same"
    if first == pair[0]["pinyin"] and second == pair[1]["pinyin"]:
        return "both"
    return "changed"


def paint_cell(fig, x, y, width, height, outcome):
    if outcome == "same":
        fill = "#E2E7E7"
    elif outcome == "both":
        fill = TEAL
    else:
        fill = "#F3D2BA"
    fig.rounded_rect(x, y, width, height, r=0, fill=fill)
    if outcome == "changed":
        fig.line(x + 1.5, y + height - 1.5, x + width - 1.5, y + 1.5,
                 lw=0.78, color=OCHRE)


def draw_examples(fig, rows, zh):
    by_id = {row["id"]: row for row in rows}
    groups = [
        (4, 92, 39, [("poly025", "publicize"), ("poly026", "autobiography")],
         ["chuan2", "zhuan4"]),
        (192, 259, 47, [("poly001", "bank"), ("poly002", "operate")],
         ["hang2", "xing2", "heng2", "hang4", "xing4"]),
    ]
    fig.text(4, 1, "A", font="DejaVu Sans Bold 8", color=TEAL)
    fig.text(19, 0, "第16层对各读音的平均注意力（%）" if zh else "Attention to each reading at layer 16 (%)",
             font="Noto Sans CJK SC Bold 7.8", color=INK)
    fig.rounded_rect(346, 5, 11, 9, r=0, stroke=OCHRE, lw=1.25)
    fig.text(361, 9, "标注" if zh else "Gold", font="Noto Sans CJK SC 7.0", color=INK, anchor="w")
    fig.line(407, 12, 419, 12, color=INK, lw=1.8)
    fig.text(423, 9, "首选" if zh else "Top reading", font="Noto Sans CJK SC 7.0", color=INK, anchor="w")

    for x, start, step, cases, readings in groups:
        for col, reading in enumerate(readings):
            fig.text(start + step*(col+.5), 33, reading, font="DejaVu Sans 7.1",
                     color=MUTED, anchor="c")
        for i, (case, gloss) in enumerate(cases):
            row = by_id[case]
            word = row["left_context"][-1] + row["target"]
            y = 44 + 22*i
            fig.text(x, y + 9, word, font="Noto Sans CJK SC Bold 8.2", color=INK, anchor="w")
            if not zh:
                fig.text(x+23, y+9, gloss, font="DejaVu Sans 5.9", color=MUTED, anchor="w")
            weights = dict(row["layers"]["16"]["ranking"])
            assert set(readings) == set(weights)
            for col, reading in enumerate(readings):
                cell_x = start + col*step
                weight = weights[reading]
                # A common 0–100% white-to-teal scale for all four contexts.
                shade = tuple(round(255 + (channel-255)*weight) for channel in (21,122,120))
                color = "#%02x%02x%02x" % shade
                fig.rounded_rect(cell_x + 1, y, step - 2, 18, r=0, fill=color)
                if row["pinyin"] == reading:
                    fig.rounded_rect(cell_x+1, y, step-2, 18, r=0, stroke=OCHRE, lw=1.2)
                fig.text(cell_x+step*.5, y+8, f"{100*weight:.1f}",
                         font="DejaVu Sans 7.1", color=INK, anchor="c")
                if top_reading(row, "16") == reading:
                    fig.line(cell_x+step*.5-10, y+14, cell_x+step*.5+10, y+14, color=INK, lw=1.5)


def draw_pair_grid(fig, pairs, counts, zh):
    fig.text(4, 99, "B", font="DejaVu Sans Bold 8", color=TEAL)
    fig.text(19, 98, "50个多音字在成对语境中的首选读音" if zh else "Top reading across paired contexts for 50 characters",
             font="Noto Sans CJK SC Bold 7.8", color=INK)
    legends = [("same", 5, "两次相同" if zh else "Same reading"),
               ("changed", 131, "改变，但未全部命中" if zh else "Changed, at least one wrong"),
               ("both", 345, "改变，两次均对" if zh else "Changed, both correct")]
    for outcome, x, text in legends:
        paint_cell(fig, x, 121, 11, 9, outcome)
        fig.text(x+15, 125, text, font="Noto Sans CJK SC 6.8", color=INK, anchor="w")
    # The character order follows the probe IDs. Gaps mark groups of five.
    ordered = sorted(pairs, key=lambda character: min(row["id"] for row in pairs[character]))
    step = 8.65
    left = 28
    def column_x(i):
        return left + i*step + 1.05*(i//5)

    fig.text(3, 144, "层" if zh else "Layer", font="Noto Sans CJK SC 6.2", color=MUTED, anchor="w")
    fig.text(486, 144, "双对" if zh else "Both", font="Noto Sans CJK SC 6.2", color=MUTED, anchor="c")
    for i, character in enumerate(ordered):
        fig.text(column_x(i) + step/2, 144, character, font="Noto Sans CJK SC 6.4",
                 color=INK, anchor="c")
    for j, layer in enumerate(sorted(counts, key=int)):
        y = 153 + 11*j
        fig.text(12, y+4.6, layer, font="DejaVu Sans 7.0", color=INK, anchor="c")
        for i, character in enumerate(ordered):
            paint_cell(fig, column_x(i)+.25, y, step-.6, 9, pair_outcome(pairs[character], layer))
        fig.text(486, y+4.6, str(counts[layer]["both_correct"]), font="DejaVu Sans Bold 7.0",
                 color=INK, anchor="c")


def render(rows, by_character, counts):
    from generate_figures import Canvas

    for zh in (False, True):
        path = FIGURE.with_stem(FIGURE.stem + "-zh") if zh else FIGURE
        fig = Canvas(path, 500, 222)
        draw_examples(fig, rows, zh)
        fig.line(4, 92, 494, 92, color=RULE, lw=0.65)
        draw_pair_grid(fig, by_character, counts, zh)
        fig.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts-only", action="store_true", help="print counts without rendering the figure")
    arguments = parser.parse_args()
    analysis = analyze()
    if not arguments.counts_only:
        render(*analysis)
