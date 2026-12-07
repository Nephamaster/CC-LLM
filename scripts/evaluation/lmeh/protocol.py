"""Resolve legacy benchmarks and revisioned four/nine-task CLUE profiles."""
from __future__ import annotations

import os
import hashlib
import shutil
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
BENCHMARKS = {
    "mmlu": {"task": "mmlu", "shots": 5, "leaves": 57, "output": "mmlu"},
    "arc_challenge": {"task": "arc_challenge", "shots": 0, "leaves": 1, "output": "arc/challenge"},
    "squadv2": {"task": "squadv2", "shots": 0, "leaves": 1, "output": "squadv2", "max_gen_toks": 256},
    "gsm8k": {"task": "gsm8k", "shots": 5, "leaves": 1, "output": "gsm8k", "max_gen_toks": 512},
    "cmmlu": {"task": "cmmlu", "shots": 5, "leaves": 67, "output": "cmmlu"},
    "clue": {"task": "clue", "shots": 0, "leaves": 9, "output": "clue"},
}

CLUE_CORE_ID = "cc-llm-clue-core-public-dev-v2"
CLUE_CORE_ROWS = {"tnews": 10000, "cmnli": 12241, "csl": 3000, "cmrc2018": 3219}
CLUE_CORE_LABELS = {"tnews": [str(100 + i) for i in range(17) if i not in (5, 11)],
                    "cmnli": ["neutral", "entailment", "contradiction"], "csl": ["0", "1"]}
CLUE_V2_ID = "cc-llm-clue9-public-dev-v2"
CLUE_V3_ID = "cc-llm-clue9-public-dev-v3"
CLUE_FULL_PROFILES = {
    "full-v2": {"task": "clue_v2", "protocol_id": CLUE_V2_ID},
    "full-v3": {"task": "clue_v3", "protocol_id": CLUE_V3_ID},
}
CLUE_DATA_REVISION = "28178267a609dd08bdc703dd6c931dfc2c2f4431"
CLUE_V2_ROWS = {**CLUE_CORE_ROWS, "afqmc": 4316, "iflytek": 2599,
                "cluewsc2020": 304, "chid": 3218, "c3": 3816}
CLUE_V2_LABELS = {**CLUE_CORE_LABELS, "afqmc": ["0", "1"],
                  "iflytek": [str(i) for i in range(119)], "cluewsc2020": ["true", "false"]}
CLUE_V2_BLANKS = 23011
CLUE_V2_C3_COUNTS = {2: 170, 3: 465, 4: 3181}


def benchmark_spec(benchmark, clue_profile="legacy"):
    if clue_profile not in {"legacy", "core-v2", *CLUE_FULL_PROFILES}:
        raise ValueError(f"unknown CLUE profile: {clue_profile}")
    if benchmark == "clue" and clue_profile == "core-v2":
        return {"task": "clue_core_v2", "shots": 0, "leaves": 4, "output": "clue_core_v2",
                "protocol_id": CLUE_CORE_ID, "full_clue9": False}
    if benchmark == "clue" and clue_profile in CLUE_FULL_PROFILES:
        profile = CLUE_FULL_PROFILES[clue_profile]
        return {**profile, "shots": 0, "leaves": 9, "output": profile["task"], "full_clue9": True}
    return BENCHMARKS[benchmark]


def clue_identity(clue_profile):
    if clue_profile in CLUE_FULL_PROFILES:
        folders = ("clue_core", "clue_v2", "clue_v3") if clue_profile == "full-v3" else ("clue_core", "clue_v2")
        identity = {"profile": clue_profile, "protocol_id": CLUE_FULL_PROFILES[clue_profile]["protocol_id"], "full_clue9": True,
                "loader_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "files_sha256": {f'{folder}/{path.name}': hashlib.sha256(path.read_bytes()).hexdigest()
                    for folder in folders
                    for path in sorted((HERE / "tasks" / folder).iterdir()) if path.is_file()},
                "scope": "nine-task public Dev protocol; per-task scores, not an official leaderboard aggregate"}
        if clue_profile == "full-v3":
            identity.update(parent_protocol_id=CLUE_V2_ID,
                            change="CMNLI generation cap 128 -> 512 only; prompts and extractors unchanged")
        return identity
    directory = HERE / "tasks" / ("clue_core" if clue_profile == "core-v2" else "clue")
    return {"profile": clue_profile, "protocol_id": CLUE_CORE_ID if clue_profile == "core-v2" else "legacy-custom-clue9",
            "full_clue9": clue_profile == "legacy", "files_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(directory.iterdir()) if path.is_file()},
            "scope": "four-task staged implementation" if clue_profile == "core-v2" else "legacy reproduction; custom CMRC scoring, not official-equivalent"}


def clue_validation_dataset(revision, data_files, **_metadata):
    """Read the pinned parquet without importing the repo's train/test split info."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    if revision != CLUE_DATA_REVISION or set(data_files) != {"validation"}:
        raise ValueError("full CLUE profiles require the frozen validation snapshot")
    pattern = data_files["validation"]
    task = pattern.split("/")[0] if isinstance(pattern, str) else None
    if task not in CLUE_V2_ROWS or pattern != f"{task}/validation-*.parquet":
        raise ValueError("unexpected full CLUE validation file selection")
    # This fixed snapshot has exactly one validation shard for each of the nine tasks.
    filename = f"{task}/validation-00000-of-00001.parquet"
    options = {"repo_id": "clue/clue", "repo_type": "dataset", "revision": revision}
    cached = try_to_load_from_cache(filename=filename, **options)
    path = cached if isinstance(cached, str) else hf_hub_download(
        filename=filename, endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"), **options)
    return load_dataset("parquet", data_files={"validation": path})


def validate_full_structure(name, docs):
    if name == 'chid':
        from .tasks.clue_v2.chid import blanks
        group_ids, blank_ids = set(), set()
        total = 0
        for doc in docs:
            items = blanks(doc)
            tags = {item['tag'] for item in items}
            if doc['idx'] in group_ids or tags & blank_ids:
                raise ValueError('CHID group/blank IDs must be globally unique')
            group_ids.add(doc['idx'])
            blank_ids.update(tags)
            total += len(items)
        if total != CLUE_V2_BLANKS:
            raise ValueError('frozen CHID blank count mismatch')
        return {'groups': len(group_ids), 'blanks': total, 'candidates_per_group': 10}
    if name == 'c3':
        from .tasks.clue_v2.adapters import c3_choices
        counts = dict(Counter(len(c3_choices(doc)) for doc in docs))
        if counts != CLUE_V2_C3_COUNTS:
            raise ValueError('frozen C3 original option-count histogram mismatch')
        return {'option_count_histogram': counts}
    return {}


def cmmlu_dataset(data_files, usecols, **_metadata):
    """Declare string fields before CSV parsing so Dev/Test cannot infer conflicting types."""
    from datasets import Features, Value, load_dataset

    return load_dataset(
        "csv", data_files=data_files, usecols=usecols,
        features=Features({name: Value("string") for name in usecols}),
    )


def table_metrics(benchmark, results, clue_profile="legacy"):
    """Explicit metrics for the experiment sheet; never mix score scales."""
    def metric(task, name, filter_name="none"):
        return results.get(task, {}).get(f"{name},{filter_name}")

    if benchmark == "clue":
        if clue_profile in CLUE_FULL_PROFILES:
            profile = CLUE_FULL_PROFILES[clue_profile]
            return {"protocol_id": profile["protocol_id"], "full_clue9": True, "scale": "0..1",
                    "scores": {task: metric(f"{profile['task']}_{task}", "exact_match" if task == "cmrc2018" else "acc")
                               for task in CLUE_V2_ROWS},
                    "supplementary": {"cmrc2018_f1": metric(f"{profile['task']}_cmrc2018", "f1")},
                    "note": "Per-task scores; CHID correct blanks/all blanks; no CLUE aggregate"}
        if clue_profile == "core-v2":
            return {"protocol_id": CLUE_CORE_ID, "full_clue9": False, "scale": "0..1",
                    "scores": {task: metric(f"clue_core_v2_{task}", "exact_match" if task == "cmrc2018" else "acc")
                               for task in ("tnews", "cmnli", "csl", "cmrc2018")},
                    "supplementary": {"cmrc2018_f1": metric("clue_core_v2_cmrc2018", "f1")},
                    "note": "Per-task staged results; CMRC official EM primary/F1 supplementary; no CLUE aggregate"}
        members = {
            "semantic_inference": [("clue_afqmc", "acc"), ("clue_cmnli", "acc"), ("clue_wsc2020", "acc")],
            "text_classification": [("clue_tnews", "acc"), ("clue_iflytek", "acc")],
            "semantic_consistency": [("clue_csl", "acc")],
            "word_comprehension": [("clue_chid", "acc")],
            "reading_comprehension": [("clue_c3", "acc"), ("clue_cmrc2018", "f1")],
        }
        scores = {}
        for group, tasks in members.items():
            values = [metric(task, name) for task, name in tasks]
            scores[group] = sum(values) / len(values) if all(v is not None for v in values) else None
        return {"scores": scores, "scale": "0..1", "aggregation": "equal-weight task mean within each group",
                "members": members, "note": "Reading combines C3 accuracy and CMRC2018 F1; not an official CLUE total."}
    task, name, filter_name, scale = {
        "mmlu": ("mmlu", "acc", "none", 1),
        "arc_challenge": ("arc_challenge", "acc_norm", "none", 1),
        "squadv2": ("squadv2", "f1", "none", 100),
        "gsm8k": ("gsm8k", "exact_match", "strict-match", 1),
        "cmmlu": ("cmmlu", "acc", "none", 1),
    }[benchmark]
    value = metric(task, name, filter_name)
    return {"score": value / scale if value is not None else None, "scale": "0..1",
            "task": task, "metric": name, "filter": filter_name}


def select_benchmarks(value):
    selected = []
    for name in value.split(","):
        names = list(BENCHMARKS) if name == "all" else ["arc_challenge"] if name == "arc" else [name]
        for item in names:
            if item not in BENCHMARKS:
                raise ValueError(f"unknown benchmark {item!r}; choose all, arc or {', '.join(BENCHMARKS)}")
            if item not in selected:
                selected.append(item)
    return selected


def build_bundle(destination, benchmark, clue_profile="legacy"):
    """Copy the selected task protocol from the installed lm-eval package."""
    import lm_eval

    source = Path(lm_eval.__file__).resolve().parent / "tasks"
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    if benchmark == "clue":
        benchmark_spec(benchmark, clue_profile)
        folders = ("clue_core", "clue_v2") if clue_profile in CLUE_FULL_PROFILES else (
            "clue_core" if clue_profile == "core-v2" else "clue",)
        if clue_profile == "full-v3":
            folders += ("clue_v3",)
        for folder in folders:
            for path in (HERE / "tasks" / folder).iterdir():
                if path.is_file():
                    shutil.copyfile(path, destination / path.name)
        for name in (("_classification_template_yaml", "_qa_template_yaml") if clue_profile == "legacy" else ()):
            with (destination / name).open("a", encoding="utf-8") as handle:
                handle.write("\nnum_fewshot: 0\n")
        return destination
    if benchmark == "squadv2":
        (destination / "squadv2.yaml").write_text(
            "task: squadv2\nclass: !function scripts.evaluation.lmeh.squad.BudgetedSQuAD2\n",
            encoding="utf-8",
        )
        return destination

    family = "arc" if benchmark.startswith("arc_") else benchmark
    folder = source / ("mmlu/default" if family == "mmlu" else family)
    names = [path.name for path in folder.iterdir()
             if path.suffix == ".yaml" or path.name == "_default_template_yaml"]
    if family == "gsm8k":
        names = ["gsm8k.yaml"]
    if family == "arc":
        names = ["arc_challenge.yaml"]
    if family == "cmmlu":
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download(
            repo_id="haonan-li/cmmlu", filename="cmmlu_v1_0_1.zip", repo_type="dataset",
            endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        )
    for name in sorted(names):
        config = yaml.safe_load((folder / name).read_text(encoding="utf-8"))
        if family == "arc":
            common = yaml.safe_load((folder / "arc_easy.yaml").read_text(encoding="utf-8"))
            config = {**common, **config}
            config.pop("include", None)
        if "dataset_path" in config:
            config.pop("dataset_kwargs", None)
            config["num_fewshot"] = BENCHMARKS[benchmark]["shots"]
        if family == "cmmlu":
            if "dataset_path" in config:
                config["dataset_path"] = "csv"
            if "dataset_name" in config:
                subject = config["dataset_name"]
                config["dataset_name"] = None
                config["dataset_kwargs"] = {
                    "data_files": {split: f"zip://{split}/{subject}.csv::{archive}" for split in ("dev", "test")},
                    "usecols": ["Question", "A", "B", "C", "D", "Answer"],
                }
        if family == "gsm8k":
            config["generation_kwargs"]["max_gen_toks"] = BENCHMARKS[benchmark]["max_gen_toks"]
        text = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
        if family == "cmmlu" and "dataset_name" in config:
            text += "custom_dataset: !function scripts.evaluation.lmeh.protocol.cmmlu_dataset\n"
        (destination / name).write_text(text, encoding="utf-8")
    return destination
