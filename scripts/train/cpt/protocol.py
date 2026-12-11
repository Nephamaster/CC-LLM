"""Phase2 supervision ranges and readable cache identities; no content hashing."""
import json
from numbers import Integral
from pathlib import Path

PHASE2_PARTITION = "phase2-60-40-v1"
PREPARATION_SCHEMA = 2


def supervision_ranges(available, requested=0, adaptation=0, partition="single"):
    if any(not isinstance(value, Integral) or isinstance(value, bool) for value in (available, requested, adaptation)):
        raise ValueError("supervision token budgets must be integers")
    if available < 1 or requested < 0 or adaptation < 0:
        raise ValueError("available targets must be positive; token budgets must be non-negative")
    total = min(requested or available, available)
    if partition == PHASE2_PARTITION:
        if adaptation:
            raise ValueError("60:40 uses an automatic boundary; remove ADAPTATION_TOKENS / --adaptation-tokens")
        boundary = total * 3 // 5
        if not 0 < boundary < total:
            raise ValueError("Phase2 budget cannot produce two nonempty 60:40 stages")
    elif partition == "legacy-absolute":
        boundary = adaptation
        if not 0 < boundary < total:
            raise ValueError("legacy adaptation budget must be positive and below the total")
    elif partition == "single":
        if adaptation:
            raise ValueError("absolute adaptation requires --partition legacy-absolute")
        return total, {"train": (0, total)}
    else:
        raise ValueError(f"unknown partition: {partition}")
    return total, {"train_a": (0, boundary), "train_b": (boundary, total)}


def raw_identity(directory):
    directory = Path(directory).resolve()
    files = []
    for split in ("train", "val"):
        folder = directory / split
        state = json.loads((folder / "state.json").read_text())
        paths = [folder / "state.json", folder / "dataset_info.json"]
        paths += [folder / item["filename"] for item in state.get("_data_files", [])]
        for path in sorted(set(paths)):
            if path.is_file():
                stat = path.stat()
                files.append({"file": str(path.relative_to(directory)), "bytes": stat.st_size,
                              "mtime_ns": stat.st_mtime_ns})
    return {"path": str(directory), "files": files}


def tokenizer_snapshot(model_path):
    if model_path is None:
        return None
    model_path = Path(model_path)
    result = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json"):
        path = model_path / name
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8"))
            if name == "tokenizer_config.json":
                value = {k: v for k, v in value.items() if k not in {"name_or_path", "_name_or_path", "tokenizer_file", "_commit_hash"}}
            result[name] = value
    for name in ("merges.txt",):
        path = model_path / name
        if path.is_file():
            result[name] = path.read_text(encoding="utf-8")
    return result


def phase2_plan(report_path, stage):
    if stage not in {"phase2a", "phase2b"}:
        raise ValueError("a Phase2 plan requires stage phase2a or phase2b")
    path = Path(report_path)
    report = json.loads(path.read_text())
    if report.get("schema") != PREPARATION_SCHEMA or report.get("partition") != PHASE2_PARTITION:
        raise ValueError("Phase2 requires a newly prepared 60:40 cache")
    total, ranges = supervision_ranges(report["available_targets"], report["requested_total_tokens"], partition=PHASE2_PARTITION)
    actual = {name: value["range"] for name, value in report["splits"].items()}
    if actual != {name: list(value) for name, value in ranges.items()} or report["train_targets"] != total:
        raise ValueError("prepared Phase2 supervision ranges do not match 60:40")
    split = "train_a" if stage == "phase2a" else "train_b"
    contract = {key: report[key] for key in ("schema", "partition", "raw_identity", "seed", "max_length",
                                             "available_targets", "requested_total_tokens", "train_targets")}
    contract["ranges"] = actual
    return report, contract, report["splits"][split]
