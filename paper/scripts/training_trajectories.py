"""Plot the joint-training validation snapshot used in the bilingual paper."""

import json
from pathlib import Path

from generate_figures import Canvas


ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "paper/figures"
# Each cut-off is the last evaluation included in the manuscript's archived run.
RUNS = (
    ("outputs/experiments/rnd2/training/Qwen3-1.7B-Base-PGCA-CPT/joint/v0-20261023-114945", 12500),
    ("outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT/joint/v0-20261123-155511", 1000),
    ("outputs/train/Qwen3-1.7B-Base-Char-PGCA-Align-CPT/joint/v0-20261127-181722", 16000),
)
INK, TEAL, RUST = "#203746", "#157A78", "#B66234"
MUTED, GRID = "#425966", "#D5DFE2"


def validation_curve(run_dir, cutoff):
    # Later evaluations of a resumed step replace the earlier evaluations.
    by_step = {}
    with (ROOT / run_dir / "logging.jsonl").open() as source:
        for line in source:
            record = json.loads(line)
            if "eval_clm_loss" not in record:
                continue
            step = int(record["global_step/max_steps"].split("/")[0])
            if step <= cutoff:
                if int(record["eval_clm_tokens"]) != 10_020_339:
                    raise ValueError(f"Unexpected validation denominator at {run_dir}, step {step}")
                by_step[step] = record["eval_clm_loss"]
    if sorted(by_step) != list(range(0, cutoff + 1, 500)):
        raise ValueError(f"Incomplete 500-update validation series in {run_dir}")
    return sorted(by_step.items())


def render(curves, chinese=False):
    name = "joint_trajectories-zh" if chinese else "joint_trajectories"
    chart = Canvas(FIGURES / f"{name}.pdf", 475, 184)
    family = "Noto Sans CJK SC" if chinese else "DejaVu Sans"
    normal, bold, small = f"{family} 7.0", f"{family} Bold 7.3", "DejaVu Sans 6.4"
    headings = (["共享编码器 · 6 处注入", "共享编码器 · 9 处注入", "级联编码器 · 9 处注入"] if chinese
                else ["Shared · 6 insertions", "Shared · 9 insertions", "Cascade · 9 insertions"])
    first_title = "验证集负对数似然（nat / 词元）" if chinese else "Validation NLL (nats per token)"
    second_title = "每 500 步的 NLL 降幅" if chinese else "NLL decrease per 500 updates"
    bottom_title = ("联合训练的优化步数（各面板横轴范围不同）" if chinese
                    else "Joint optimizer steps (horizontal range varies by panel)")
    starts = [38, 186, 334]
    width = 130
    top, lower_top, lower_base = 32, 116, 151
    loss_y = lambda value: top + (1.905 - value) / 0.075 * 60

    chart.text(4, 16, first_title, normal, MUTED)
    chart.text(4, 95, second_title, normal, MUTED)
    for loss in (1.90, 1.88, 1.86, 1.84):
        chart.text(starts[0] - 5, loss_y(loss), f"{loss:.2f}", small, MUTED, "e")
    for decline in (0, 0.01, 0.02):
        y = lower_base - (lower_base - lower_top) * decline / 0.02
        chart.text(starts[0] - 5, y, f"{decline:.2f}", small, MUTED, "e")

    for i, (curve, start, title, color) in enumerate(zip(curves, starts, headings, (INK, TEAL, RUST))):
        end_step = curve[-1][0]
        step_x = lambda step: start + width * step / end_step
        chart.text(start + width / 2, 0, title, bold, color, "n")
        for loss in (1.90, 1.88, 1.86, 1.84):
            chart.line(start, loss_y(loss), start + width, loss_y(loss), GRID, 0.55)

        points = [(step_x(step), loss_y(loss)) for step, loss in curve]
        chart.polyline(points, color=color, lw=1.65)
        for x, y in points:
            chart.circle(x, y, 1.45, fill="#FFFFFF", stroke=color, lw=0.9)

        for decline in (0, 0.01, 0.02):
            y = lower_base - (lower_base - lower_top) * decline / 0.02
            chart.line(start, y, start + width, y, GRID if decline else MUTED, 0.6)
        # Each bar spans one recorded validation interval. Both y-scales are
        # shared across panels, while x always shows this run's observed steps.
        for (prev_step, prev_loss), (step, loss) in zip(curve, curve[1:]):
            left, right = step_x(prev_step), step_x(step)
            delta = prev_loss - loss
            if not 0 <= delta <= 0.02:
                raise ValueError(f"Interval change outside display scale at step {step}: {delta}")
            height = (lower_base - lower_top) * delta / 0.02
            inset = min(1, (right - left) * 0.10)
            chart.rounded_rect(left + inset, lower_base - height, right - left - 2 * inset, height,
                               r=0, fill=color)

        midway = (6000, 500, 8000)[i]
        for tick in (0, midway, end_step):
            chart.line(step_x(tick), lower_base, step_x(tick), lower_base + 2.5, MUTED, 0.65)
            label = f"{tick:,}"
            anchor = "nw" if tick == 0 else "ne" if tick == end_step else "n"
            chart.text(step_x(tick), lower_base + 3.5, label, small, INK, anchor)
    chart.text(250, 170, bottom_title, normal, MUTED, "n")
    chart.finish()


if __name__ == "__main__":
    snapshots = [validation_curve(path, cutoff) for path, cutoff in RUNS]
    render(snapshots)
    render(snapshots, chinese=True)
