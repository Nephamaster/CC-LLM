"""Read-only source/data checks and executable metric/CHID counterexamples."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
HERE = ROOT / "experiment/p0_04_clue_protocol"
SOURCES = HERE / "sources"
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def literal_assignment(path, variable, class_name=None):
    tree = ast.parse(path.read_text())
    if class_name:
        tree = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == variable for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"literal assignment absent: {variable}")


def main():
    baseline_utils = SOURCES / "current_repo/scripts/evaluation/lmeh/tasks/clue/utils.py"
    utils = SimpleNamespace(**runpy.run_path(str(baseline_utils)))

    manifest = read(SOURCES / "manifest.json")
    source_hashes = {}
    for entry in manifest["sources"]:
        assert entry["ref"] not in {"main", "master"}
        path = ROOT / entry["local_path"]
        source_hashes[entry["local_path"]] = hashlib.sha256(path.read_bytes()).hexdigest()
    card = (SOURCES / "hf_clue/README.md").read_text()
    metadata = yaml.safe_load(card.split("---", 2)[1])
    schemas = {r["config_name"]: r for r in metadata["dataset_info"]}
    counts = {task: next(s["num_examples"] for s in value["splits"] if s["name"] == "validation")
              for task, value in schemas.items() if any(s["name"] == "validation" for s in value["splits"])}
    labels = [json.loads(line) for line in (SOURCES / "official_data/tnews_labels.jsonl").read_text().splitlines()]
    oc = SOURCES / "opencompass/opencompass"
    choices = literal_assignment(oc / "configs/datasets/FewCLUE_tnews/FewCLUE_tnews_gen_b90e4a.py", "tnews_labels")
    mapping = literal_assignment(oc / "datasets/tnews.py", "tnews_targets", "TNewsDatasetV2")
    tnews_map = []
    for index, row in enumerate(labels):
        assert utils.TNEWS_CHOICES[index] == row["label_desc"]
        letter = mapping[row["label_desc"]]
        tnews_map.append({"hf_index": index, "official_id": row["label"], "label_desc": row["label_desc"],
                          "selected_option": letter, "display_name": choices[ord(letter) - ord("A")]})
    assert len(tnews_map) == len(set(mapping.values())) == 15
    iflytek = [json.loads(line) for line in (SOURCES / "official_data/iflytek_labels.jsonl").read_text().splitlines()]
    assert len(iflytek) == 119 and len({r["label_des"] for r in iflytek}) == 119
    assert all(int(r["label"]) == i and utils.IFLYTEK_CHOICES[i] == r["label_des"] for i, r in enumerate(iflytek))
    nli_names = next(f for f in schemas["cmnli"]["features"] if f["name"] == "label")["dtype"]["class_label"]["names"]
    assert list(nli_names.values()) == ["neutral", "entailment", "contradiction"]
    nli_letters = {"entailment": "A", "contradiction": "B", "neutral": "C"}
    nli_map = {k: {"semantic_label": v, "selected_option": nli_letters[v]} for k, v in nli_names.items()}
    wsc_names = next(f for f in schemas["cluewsc2020"]["features"] if f["name"] == "label")["dtype"]["class_label"]["names"]
    assert list(wsc_names.values()) == ["true", "false"]
    official = runpy.run_path(str(SOURCES / "clue/baselines/models_pytorch/mrc_pytorch/preprocess/cmrc2018_evaluate.py"))
    metric_differences = []
    for name, prediction, reference in [
        ("decimal_point", "78.1", "781"), ("internal_space", "北 京", "北京"),
        ("unicode_nfkc", "Ａ", "A"), ("longest_common_substring", "甲丙乙", "甲乙"),
        ("private_cleanup", "答案：北京\n更多", "北京")]:
        current = utils.process_results_qa({"answers": {"text": [reference]}}, [prediction])
        em = official["calc_em_score"]([reference], prediction)
        row = {"case": name, "prediction": prediction, "reference": reference,
               "current_em": current["exact_match"], "official_em": em}
        if name == "longest_common_substring":
            row.update(current_f1=current["f1"], official_f1=official["calc_f1_score"]([reference], prediction))
            assert abs(row["current_f1"] - .8) < 1e-12 and abs(row["official_f1"] - .4) < 1e-12
        else:
            assert current["exact_match"] == 1 and em == 0
        metric_differences.append(row)
    chid_path = SOURCES / "clue/baselines/models_pytorch/mrc_pytorch/preprocess/CHID_preprocess.py"
    tree = ast.parse(chid_path.read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in {"logits_matrix_to_array", "logits_matrix_max_array"}]
    scope = {"np": np}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(chid_path), "exec"), scope)
    matrix = [[10., 9.], [10., 8.]]
    names = {0: "#idiom0#", 1: "#idiom1#"}
    independent = scope["logits_matrix_max_array"](matrix, names)
    official_greedy = scope["logits_matrix_to_array"](matrix, names)
    independent = [[name, int(index)] for name, index in independent]
    official_greedy = [[name, int(index)] for name, index in official_greedy]
    assert [r[1] for r in independent] == [0, 0]
    assert [r[1] for r in official_greedy] == [0, 1]
    structure = read(SOURCES / "official_data/chid_c3_structure.json")
    assert structure["chid"]["rows"] == 3218 and structure["chid"]["blanks"] == 23011
    assert structure["chid"]["candidate_counts"] == [10]
    assert not structure["chid"]["groups_with_repeated_gold_candidate"] and not structure["chid"]["structural_mismatches"]
    assert structure["c3"]["option_count_histogram"] == {"4": 3181, "3": 465, "2": 170}
    equivalence = read(SOURCES / "official_data/cmnli_equivalence.json")
    assert equivalence["official_raw_dev"] - equivalence["invalid_label_dash"] == equivalence["valid_dev"] == counts["cmnli"]
    assert equivalence["all_valid_texts_and_label_semantics_equal"]
    result = {"source_files": len(source_hashes), "source_sha256": source_hashes,
        "current_utils_sha256": hashlib.sha256(baseline_utils.read_bytes()).hexdigest(),
        "comparison_baseline": "frozen local ca0493ee source; future production metric changes do not rewrite these historical comparisons",
        "data_validation_counts": counts, "tnews_mapping": tnews_map, "cmnli_mapping": nli_map,
        "wsc_hf_names": wsc_names, "iflytek_names_equal_official": 119,
        "cmrc_counterexamples": metric_differences,
        "chid_counterexample": {"scores": matrix, "independent": independent, "official_default_greedy": official_greedy,
                                "note": "official baseline greedy is not Hungarian/maximum-sum assignment"},
        "chid_c3_structure": structure, "cmnli_equivalence": equivalence,
        "weighted_metric_counterexample": {"group_counts": [[1, 1], [0, 3]], "mean_group_acc": .5, "official_blank_acc": .25},
        "checks": "passed: pinned source corpus, semantic label mappings, official label table, data structure and executable scoring/decoding differences"}
    (OUT / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("source_files", "iflytek_names_equal_official", "checks")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
