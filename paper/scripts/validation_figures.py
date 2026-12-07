"""Render the manuscript's document-length and fixed-checkpoint intervention figures."""
import json
from math import ceil

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory
import numpy as np

from tokenization_cost import BASE, CHAR, ROOT, Tokenizer, document_lengths

FIGURES = ROOT / "paper/figures"
PROBES = ROOT / "outputs/experiments/rnd2"
INK, TEAL, RUST, GRID = "#203746", "#157A78", "#B66234", "#D9E2E3"


def read_length_groups():
    tokenizers = [Tokenizer.from_file(str(folder / "tokenizer.json")) for folder in (BASE, CHAR)]
    for tokenizer in tokenizers:
        tokenizer.no_padding()
        tokenizer.no_truncation()
    inventory = set(json.loads((CHAR / "features/char_features.json").read_text()))
    groups = [[] for _ in range(5)]
    validation = ROOT / "data/pretrain/phase2/validation/validation-00000.jsonl"
    for text, old, new in document_lengths(validation, *tokenizers):
        band = ceil(4 * sum(c in inventory for c in text) / len(text))
        groups[band].append(100 * (new / old - 1))
    return groups


def read_probe():
    branch = json.loads((PROBES / "p0_pgca_probe/probe_summary.json").read_text())
    root = PROBES / "p0_uniform_pgca"
    subset = json.loads((root / "uniform_summary.json").read_text())
    with (root / "uniform_samples.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == subset["validation_sequences"] == len({row["row_index"] for row in rows})
    estimates = [(branch["delta_clm_nll"], *branch["delta_clm_nll_ci95"])]
    series = {}
    for key in ("off_minus_normal", "uniform_minus_normal"):
        paired = subset["paired_comparisons"][key]
        estimates.append((paired["delta_nll"], *paired["paired_bootstrap_ci95"]))
        series[key] = np.sort([row[key] for row in rows])
    return estimates, series


def style_axis(ax, direction):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis=direction, color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)


def save(fig, name, zh):
    path = FIGURES / (name + ("-zh" if zh else ""))
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.045,
                metadata={"CreationDate": None})
    plt.close(fig)


def draw_lengths(groups, zh):
    fig, ax = plt.subplots(figsize=(3.08, 1.96))
    fig.subplots_adjust(left=.36, bottom=.24, right=.96, top=.84)
    style_axis(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set(xlim=(-3, 80), ylim=(4.6, -.6), yticks=[])
    ax.set_xticks([0, 20, 40, 60, 80], labels=["0", "20", "40", "60", "80"])
    bands = ["0%", "(0, 25]", "(25, 50]", "(50, 75]", "(75, 100]"]
    row_coordinates = blended_transform_factory(fig.transFigure, ax.transData)
    for i, (band, values) in enumerate(zip(bands, groups)):
        fig.text(.012, i, band, va="center", transform=row_coordinates)
        fig.text(.315, i, f"{len(values):,}", ha="right", va="center", transform=row_coordinates)
    header_coordinates = blended_transform_factory(fig.transFigure, ax.transAxes)
    fig.text(.012, 1.05, "汉字占比" if zh else "Hanzi %", transform=header_coordinates,
             size=7.5, weight="bold")
    fig.text(.315, 1.05, "篇数" if zh else "Docs", transform=header_coordinates,
             ha="right", size=7.5, weight="bold")
    ax.set_xlabel("每篇文档的词元数变化（%）" if zh else "Change in tokens per document (%)")
    for row, values in enumerate(groups):
        low, q1, med, q3, high = np.percentile(values, [10, 25, 50, 75, 90])
        ax.hlines(row, low, high, color=TEAL, linewidth=1)
        ax.vlines([low, high], row-.105, row+.105, color=TEAL, linewidth=.8)
        ax.barh(row, q3-q1, left=q1, height=.4, color="#B6D7D3", edgecolor=TEAL, linewidth=.75)
        ax.scatter(med, row, s=18, facecolor=INK, edgecolor="white", linewidth=.55, zorder=3)
    ax.text(0, 1.05, "四分位区间与中位数" if zh else "Middle 50% and median",
            transform=ax.transAxes, size=7.5, weight="bold")
    save(fig, "token_lengths", zh)


def draw_interventions(estimates, series, zh):
    fig, (forest, tail) = plt.subplots(1, 2, figsize=(6.25, 1.94))
    fig.subplots_adjust(left=.055, bottom=.24, top=.80, right=.975, wspace=.37)
    style_axis(forest, "x")
    forest.spines["left"].set_visible(False)
    forest.set(ylim=(-.12, 3.3), xlim=(-.006, .307), yticks=[])
    forest.set_xticks([0, .1, .2, .3])
    forest.set_title("A   按预测目标加权" if zh else "A   Target-weighted effects", loc="left")
    forest.set_xlabel("每词元 NLL 增量（nat）" if zh else "Increase in NLL (nats per token)")
    names = (["全部序列 · 旁路", "有词典读音 · 旁路", "有词典读音 · 均匀"]
             if zh else ["All sequences · off", "Eligible subset · off", "Eligible subset · uniform"])
    for (est, lo, hi), label, ypos, color, shape in zip(
            estimates, names, [2.55, 1.45, .35], [RUST, RUST, TEAL], ["s", "s", "o"]):
        forest.text(.001, ypos+.25, label, fontsize=7.8)
        forest.hlines(ypos, lo, hi, color=color, linewidth=1.5)
        forest.vlines([lo, hi], ypos-.09, ypos+.09, color=color, linewidth=.9)
        forest.scatter(est, ypos, s=25, marker=shape, color=color, edgecolor="white", linewidth=.65, zorder=3)
    style_axis(tail, "y")
    tail.set_title("B   超过阈值的序列比例" if zh else "B   Sequences above threshold", loc="left")
    tail.set(xlim=(0, .5), ylim=(0, 104), yticks=[0, 25, 50, 75, 100])
    tail.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    tail.set_xlabel("每条序列的 NLL 增量阈值（nat/词元）" if zh else "Threshold for NLL increase (nats per token)")
    labels = ["旁路", "均匀"] if zh else ["Off", "Uniform"]
    for (key, values), label, color, linestyle in zip(series.items(), labels, [RUST, TEAL], ["-", "--"]):
        thresholds = np.unique(np.r_[0, values[(values>0) & (values<.5)], .5])
        above = 100 * (len(values) - np.searchsorted(values, thresholds, side="right")) / len(values)
        tail.step(thresholds, above, where="post", label=label, color=color, lw=1.65, linestyle=linestyle)
    tail.legend(loc="upper right", frameon=False, fontsize=7.4, handlelength=1.7, borderpad=.1)
    save(fig, "branch_interventions", zh)


def main():
    groups = read_length_groups()
    estimates, series = read_probe()
    for zh in (False, True):
        with plt.rc_context({"font.family": ["DejaVu Sans", "AR PL SungtiL GB"] if zh else "DejaVu Sans",
                             "font.size": 7.5, "axes.titlesize": 9, "axes.titleweight": "bold",
                             "axes.labelsize": 8, "text.color": INK, "axes.labelcolor": INK,
                             "axes.edgecolor": "#8A9A9D", "axes.linewidth": .6,
                             "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.5,
                             "pdf.fonttype": 42}):
            draw_lengths(groups, zh)
            draw_interventions(estimates, series, zh)


if __name__ == "__main__":
    main()
