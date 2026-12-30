"""Generate a separate workbook from coverage-checked runs; never modify the source workbook."""

import json

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

from .data import CONTROL_RUNS, CURRENT, REPORTS, SCORE_POLICY, TRAIN, WORK, result_dir

PRIMARY = ("cscd_ns", "lemon_v2", "rsighan", "ecspell")
CONTROLS = ("base", "char-align", "char-cpt", "full-0", "full-6b", "full-10b")
MAIN = (
    "plome",
    "scope",
    "relm",
    "cllm-4b",
    "cllm-1.7b",
    "csrp",
    "realise",
    "c2ec",
    "ragid",
    "rair",
    "api-zero",
    "api-five",
    "qwen-zero",
    "qwen-five",
    "base",
    "char-cpt",
    "full-10b",
    "full-zero",
    "full-five",
)
KEYS = [
    f"{unit}_{task}_{measure}"
    for unit in ["char", "sentence"]
    for task in ["detection", "correction"]
    for measure in ["precision", "recall", "f1"]
] + ["fpr", "unequal_pct"]


def load(p):
    return json.loads(p.read_text())


def export():
    book = Workbook()
    book.remove(book.active)

    def table(name, head, rows):
        ws = book.create_sheet(name)
        ws.append(head)
        for row in rows:
            ws.append(row)
        for row in ws:
            for c in row:
                c.font = Font(name="Arial", size=10, bold=c.row == 1)
                if c.row == 1:
                    c.border = Border(bottom=Side(style="thin"))
                    c.alignment = Alignment(vertical="center", wrap_text=True)
                if isinstance(c.value, float):
                    c.number_format = "0.0000"
                if isinstance(c.value, str):
                    c.data_type = "s"
        for i, col in enumerate(ws.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = min(
                55, max(12, max(len(str(c.value)) if c.data_type == "s" else 9 for c in col) + 3)
            )
        ws.row_dimensions[1].height = 30
        ws.auto_filter.ref = ws.dimensions
        ws.freeze_panes = "C2"

    runs = {}
    for folder in sorted((WORK / "results").glob("*")):
        path = result_dir(WORK, folder.name) / "metrics.json"
        if path.is_file():
            run = load(path)
            if run.get("prediction_policy") != SCORE_POLICY:
                print(f"Skipping previous scoring protocol at {path}. Rescore from raw predictions first.")
                continue
            if folder.name.startswith("trained-"):
                meta = run["metadata"]
                if (meta.get("trained_variant") != folder.name[8:].upper()
                        or meta.get("intervention") != "full" or meta.get("limit")):
                    raise ValueError(f"Invalid trained ablation result: {folder.name}")
            runs[folder.name] = run

    def rows(names, keys, datasets=PRIMARY):
        for d in datasets:
            for n in names:
                record = runs.get(n, {}).get("datasets", {}).get(d)
                if record:
                    yield [d, n, record["n"], *[record["mean"][k] for k in keys]]

    main = ["Dataset", "System", "N", *KEYS]
    table("1 CSC", main, rows(MAIN, KEYS))
    keys = ["sentence_detection_f1", "sentence_correction_f1", "fpr", "char_correction_f1", "unequal_pct"]
    for title, names in [
        ("2 CPT", CONTROLS),
        ("3 Modules", ["full-10b", "trained-a02", "trained-a03", "char-cpt", "base"]),
        ("4 Modalities", ["full-10b", "trained-m02", "trained-m03"]),
        ("5 Layers", ["trained-l01", "full-10b", "trained-l03"]),
        ("Inference diagnostics", ["full-bare", "no_glyph", "no_phonetic", "static", "off",
                                   "early", "middle", "late", "full-no_glyph", "full-no_phonetic",
                                   "full-static", "full-uniform", "full-off"]),
    ]:
        table(title, ["Dataset", "System", "N", *keys], rows(names, keys))
    errors = []
    pairs = []
    for f in sorted((WORK / "analysis").glob("*/paired.json")):
        obj = load(f)
        if obj.get("prediction_policy") != SCORE_POLICY:
            continue
        for d, r in obj["datasets"].items():
            for key, value in r["errors"].items():
                errors.append(
                    [
                        d,
                        f.parent.name,
                        key,
                        value["n"],
                        value["left"],
                        value["right"],
                        value["one"],
                        value["both"],
                        *value["recall_delta"],
                    ]
                )
            for k, a in r.items():
                if isinstance(a, list) and len(a) == 3:
                    pairs.append([d, f.parent.name, k, *a, obj["reps"]])
    table(
        "6 Error groups",
        [
            "Dataset",
            "Comparison",
            "Group",
            "N",
            "Left",
            "Right",
            "One net",
            "Both net",
            "Δ Recall",
            "CI low",
            "CI high",
        ],
        errors,
    )
    table("Paired", ["Dataset", "Comparison", "Metric", "Difference", "CI low", "CI high", "Draws"], pairs)
    details = []
    for n, r in runs.items():
        for d, m in r["datasets"].items():
            details.append([d, n, "mean", m["n"], *[m["mean"][k] for k in KEYS]])
            if len(m["subsets"]) > 1:
                for s, values in m["subsets"].items():
                    details.append([d, n, s, None, *[values[k] for k in KEYS]])
    table("D Detail", ["Dataset", "System", "Subset", "N", *KEYS], details)
    efficiency = []
    for name, r in runs.items():
        m = r["metadata"]
        peak = max(
            [
                load(p)["peak_allocated_bytes"]
                for p in (WORK / "results" / name).glob("shard-*/resources.json")
            ],
            default=None,
        )
        seconds = m.get("inference_seconds_sum")
        efficiency.append(
            [
                name,
                r["n"],
                m.get("engine"),
                m.get("world"),
                m.get("batch"),
                m.get("session_seconds"),
                seconds,
                r["n"] / seconds if seconds else None,
                peak / 2**30 if peak else None,
                r["parse_failures"],
                m.get("resources"),
                m.get("model"),
                m.get("adapter"),
                m.get("prompt"),
                m.get("intervention"),
                str(result_dir(WORK, name) / "predictions.jsonl"),
            ]
        )
    table(
        "C Inference",
        [
            "System",
            "N",
            "Engine",
            "GPUs",
            "Batch",
            "Session s",
            "Worker s",
            "Rows per worker s",
            "Peak GiB",
            "Parse failures",
            "Resources",
            "Parent",
            "Adapter",
            "Prompt",
            "Intervention",
            "Predictions",
        ],
        efficiency,
    )
    # Recover only recorded costs. A resumed session's runtime covers that session alone.
    train = []
    logs = set(CONTROL_RUNS.glob("*/*/**/logging.jsonl"))
    logs.update(TRAIN.glob("*/**/logging.jsonl"))
    for log in sorted(logs):
        folder = log.parent
        if any(x.endswith(("-ACT", "-CGEC")) for x in folder.parts):
            continue
        if not (folder / "args.json").is_file():
            continue
        args = load(folder / "args.json")
        runtime = None
        steps = None
        for line in log.open():
            row = json.loads(line)
            if row.get("train_runtime") is not None:
                runtime = float(row["train_runtime"])
            if row.get("global_step/max_steps"):
                steps = row["global_step/max_steps"]
        sel = (
            load(folder / "checkpoint_selection.json")
            if (folder / "checkpoint_selection.json").exists()
            else {}
        )
        gpu = args.get("local_world_size")
        stage = (
            load(folder / "phase2_training_report.json")
            if (folder / "phase2_training_report.json").exists()
            else {}
        )
        sft = load(folder / "sft_report.json") if (folder / "sft_report.json").exists() else {}
        train.append(
            [
                str(folder),
                args.get("seed"),
                sft.get("task", stage.get("stage")),
                sft.get("trainable_parameters", stage.get("parameters", {}).get("trainable")),
                gpu,
                steps,
                runtime,
                runtime * gpu / 3600 if gpu and runtime else None,
                stage.get("supervised_targets"),
                sel.get("checkpoint"),
                args.get("model"),
            ]
        )
    table(
        "C Training",
        [
            "Run",
            "Seed",
            "Stage",
            "Trainable",
            "GPUs",
            "Steps",
            "Session s",
            "Session GPU h",
            "CPT targets",
            "Selected",
            "Parent",
        ],
        train,
    )
    curve = {}
    cpt = TRAIN / "Qwen3-1.7B-Base-Char-PGCA-Align-CPT/phase2_60_40"
    for stage, run, start, stop in [
        ("adaptation", "v0-20261211-162718", 0, 30867),
        ("joint", "v0-20261215-005021", 0, 3500),
        ("joint", "v2-20261216-133628", 3500, 5000),
        ("joint", "v3-20261216-213858", 5000, 20578),
    ]:
        path = cpt / stage / run / "logging.jsonl"
        if not path.exists():
            continue
        for line in path.open():
            row = json.loads(line)
            if row.get("eval_clm_tokens") and row.get("global_step/max_steps"):
                step = int(row["global_step/max_steps"].split("/")[0])
                if start <= step <= stop:
                    curve[stage, step] = [
                        stage,
                        step,
                        float(row["eval_clm_loss"]),
                        row["eval_clm_tokens"],
                        run,
                    ]
    table("CPT curve", ["Stage", "Update", "Dev NLL", "Targets", "Run"], curve.values())
    ppl = []
    for p in sorted((CURRENT / "evaluation/ppl").glob("*/**/v*/metrics.json")):
        m = load(p)["table_metrics"]
        model, *stage, version, _ = p.relative_to(CURRENT / "evaluation/ppl").parts
        ppl.append([model, "/".join(stage) or version, m["corpus_token_ppl"], m["bpc"], m["bpb"], str(p)])
    table("A PPL", ["System", "Stage", "Token PPL", "BPC", "BPB", "Source"], ppl)
    general = []
    for n, tag in (("base", "base-ins-full"), ("full-10b", "phase2-60-40")):
        for f in (CURRENT / "evaluation/cmmlu").glob(f"*/{tag}/v0/table_metrics.json"):
            general.append([n, "CMMLU", "acc", load(f)["score"], str(f)])
        for f in (CURRENT / "evaluation/gaokao").glob(f"*/all/{tag}/v0/metrics.json"):
            d = load(f)["objective"]
            general.append([n, "GAOKAO", "objective", d["correct_score"] / d["total_score"], str(f)])
    table("B General", ["System", "Benchmark", "Metric", "Ratio", "Source"], general)
    table(
        "Coverage",
        ["System", "Rows", "Status"],
        (
            [n, runs.get(n, {}).get("n"), "recorded" if n in runs else "pending"]
            for n in dict.fromkeys(
                [
                    *MAIN,
                    *CONTROLS,
                    "trained-a02", "trained-a03", "trained-m02", "trained-m03", "trained-l01", "trained-l03",
                    "full-bare",
                    "static",
                    "off",
                    "early",
                    "middle",
                    "late",
                    "no_phonetic",
                    "no_glyph",
                    *runs,
                ]
            )
        ),
    )
    if curve:
        from openpyxl.chart import Reference, ScatterChart, Series

        ws = book["CPT curve"]
        for index, stage in enumerate(["adaptation", "joint"]):
            positions = [i for i, v in enumerate(curve.values(), 2) if v[0] == stage]
            if not positions:
                continue
            chart = ScatterChart()
            chart.title = stage + " validation loss"
            chart.x_axis.title = "Optimizer step"
            chart.y_axis.title = "NLL"

            def ref(col):
                return Reference(ws, min_col=col, min_row=min(positions), max_row=max(positions))

            chart.series.append(Series(ref(3), ref(2), title=stage))
            chart.legend = None
            ws.add_chart(chart, "G" + str(2 + index * 18))
    REPORTS.mkdir(parents=True, exist_ok=True)
    target = REPORTS / "experiment-table.generated.xlsx"
    book.save(target)
    print(target)


if __name__ == "__main__":
    export()
