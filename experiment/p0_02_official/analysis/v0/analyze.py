"""Audit downloaded official-reference inputs, raw outputs and candidate records."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "experiment/p0_02_official/runs/v0"
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def rows(path, key):
    data = [json.loads(s) for s in path.read_text().splitlines() if s]
    result = {r[key]: r for r in data}
    assert len(data) == len(result)
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("/tmp/cc-p002-official-tokenizer"))
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from scripts.train.downstream.dev_metrics import repeated_text
    from scripts.evaluation.lmeh.tasks.clue import utils

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    info, model, summary = (read(RUN / p) for p in ("experiment.json", "model.json", "summary.json"))
    assert digest(RUN / "inputs/cases.jsonl") == info["inputs_sha256"]
    assert (RUN / "inputs/cases.jsonl").read_bytes() == (RUN.parent.parent / "cases.jsonl").read_bytes()
    for filename, value in model["metadata_sha256"].items():
        assert digest(args.tokenizer / filename) == value
    for filename, value in info["tool_sha256"].items():
        assert digest(ROOT / filename) == value, filename
    assert hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == model["native_chat_template_sha256"]
    assert summary["all_collected"] and info["seed"] == 42 and info["training_steps"] == 0
    assert model["rendering"] == {"api": "tokenizer.apply_chat_template", "enable_thinking": False,
                                 "add_generation_prompt": True}
    assert not model["cc_llm_training_template_loaded"]
    data, prepared = rows(RUN / "inputs/cases.jsonl", "id"), rows(RUN / "prepared.jsonl", "id")
    assert data.keys() == prepared.keys() and len(data) == 57
    for key, frozen in data.items():
        case = prepared[key]
        assert all(case[k] == value for k, value in frozen.items())
        historical = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in case["messages"])
        assert historical + "<|im_start|>assistant\n" == case["historical_prompt"]
        kwargs = {"enable_thinking": False, "add_generation_prompt": True}
        assert tokenizer.apply_chat_template(case["messages"], tokenize=False, **kwargs) == case["prompt"]
        assert tokenizer.apply_chat_template(case["messages"], tokenize=True, return_dict=False, **kwargs) == case["prompt_ids"]
        assert len(case["prompt_ids"]) + case["budget"] <= model["context_limit"]
    environments = [read(RUN / s / "runtime.json") for s in ("prepare", "A", "B")]
    assert environments[0] == environments[1] == environments[2]
    result = {"scope": "local independent audit of downloaded school v0; no weights or model forward",
              "archive_sha256": digest(RUN.with_suffix(".tar.gz")), "tool_hashes_match": len(info["tool_sha256"]),
              "frozen_cases": 57, "native_prompts_recomputed": 57, "runtime": environments[0],
              "generations": {}, "pairs": [], "clue": {}}
    generated = {}
    ends = set(model["saved_generation_config"]["eos_token_id"])
    expected = [key for key, case in data.items() if case["kind"] == "generation"]
    for stage in ("A", "B"):
        assert read(RUN / stage / "status.json")["state"] == "complete"
        loading = read(RUN / stage / "loading.json")
        assert loading["model_class"] == "Qwen3ForCausalLM" and loading["model_dtype"] == "torch.bfloat16"
        assert loading["attention"] == "sdpa" and not loading["unexpected_checkpoint_keys"]
        actual = generated[stage] = rows(RUN / stage / "generations.jsonl", "case_id")
        assert list(actual) == expected
        for key, row in actual.items():
            case, config = prepared[key], row["effective_generation_config"]
            assert row["completed"] and row["effective_config_observed"] and row["prompt_ids_match"]
            assert row["actual_prompt_ids"] == row["expected_prompt_ids"] == case["prompt_ids"]
            assert row["seed"] == 42 and row["batch_size"] == 1
            assert not config["do_sample"] and config["use_cache"]
            assert config["num_beams"] == config["num_return_sequences"] == 1
            assert set(config["eos_token_id"]) == ends and config["repetition_penalty"] == 1.
            assert config.get("forced_eos_token_id") is None and not config.get("suppress_tokens")
            assert row["requested_stop_strings"] == case["generation"]["until"]
            limits = [s["max_length"] for s in row["effective_stopping_criteria"] if s["class"] == "MaxLengthCriteria"]
            assert limits == [len(case["prompt_ids"]) + case["budget"]]
            ids = row["generated_ids"]
            assert len(ids) == row["generated_length"] <= row["budget"] == case["budget"]
            assert tokenizer.decode(ids, skip_special_tokens=False) == row["raw_text"]
            end_positions = [{"position": i, "id": token} for i, token in enumerate(ids) if token in ends]
            assert end_positions == row["end_token_positions"]
            repetition = repeated_text(row["raw_text"])
            grams = [tuple(ids[i:i + 4]) for i in range(max(0, len(ids) - 3))]
            fraction = 1 - len(set(grams)) / len(grams) if grams else 0
            assert row["repetition"] == (repetition or (len(ids) >= 32 and fraction > .5))
            assert math.isclose(row["repeated_token_4gram_fraction"], fraction)
            assert row["hit_budget"] == (len(ids) >= row["budget"])
        for benchmark in sorted({r["benchmark"] for r in actual.values()}):
            selected = [r for r in actual.values() if r["benchmark"] == benchmark]
            counts = {"cases": len(selected), "completed": len(selected),
                "returned_eos": sum(bool(r["end_token_positions"]) for r in selected),
                "hit_budget": sum(r["hit_budget"] for r in selected),
                "repetition": sum(r["repetition"] for r in selected),
                "generated_tokens": sum(r["generated_length"] for r in selected)}
            assert counts == summary["generations"][f"{stage}/{benchmark}"]
            result["generations"][f"{stage}/{benchmark}"] = counts
    for key in expected:
        a, b = (generated[s][key] for s in ("A", "B"))
        assert a["actual_prompt_ids"] == b["actual_prompt_ids"] and a["generated_ids"] == b["generated_ids"]
        result["pairs"].append({"case_id": key, "same_ids": True, "tokens": len(a["generated_ids"]),
            "same_processed_text": a["processed_text"] == b["processed_text"],
            "A_stop_classes": [r["criterion"] for r in a["stop_events"]],
            "B_stop_classes": [r["criterion"] for r in b["stop_events"]]})
    labels = rows(RUN / "A/labels.jsonl", "case_id")
    assert len(labels) == 48 and list(labels) == [key for key, c in data.items() if c["kind"] == "label"]
    functions = {"afqmc": (utils.afqmc_doc_to_text, utils.afqmc_doc_to_choice),
        "cmnli": (utils.nli_doc_to_text, utils.nli_doc_to_choice),
        "wsc2020": (utils.wsc_doc_to_text, utils.wsc_doc_to_choice),
        "tnews": (utils.tnews_doc_to_text, utils.tnews_doc_to_choice),
        "iflytek": (utils.iflytek_doc_to_text, utils.iflytek_doc_to_choice),
        "csl": (utils.csl_doc_to_text, utils.yes_no_doc_to_choice)}
    candidates = 0
    for key, row in labels.items():
        case = prepared[key]
        text, choices = functions[row["task"].removeprefix("clue_")]
        assert case["messages"] == [{"role": "user", "content": text(case["document"])}]
        assert case["choices"] == choices(case["document"]) == row["choices"]
        assert row["prompt"] == case["prompt"] and row["prompt_ids"] == case["prompt_ids"]
        assert row["target"] == case["target"] == int(case["document"]["label"])
        assert len(row["scores"]) == len(row["candidate_encodings"]) == len(row["choices"])
        assert all(math.isfinite(v) for v in row["scores"])
        ranked = sorted(range(len(row["scores"])), key=row["scores"].__getitem__, reverse=True)
        assert row["prediction"] == ranked[0] and row["predicted_label"] == row["choices"][ranked[0]]
        for choice, encoding in zip(row["choices"], row["candidate_encodings"]):
            ctx = row["encoded_contexts"][encoding["context_index"]]
            ids = ctx + encoding["continuation_ids"]
            assert ids == tokenizer.encode(row["prompt"] + choice, add_special_tokens=False)
            candidates += 1
        assert row["previous_base"] == case["previous_base"] and row["previous_shared"] == case["previous_shared"]
    for task in sorted({r["task"] for r in labels.values()}):
        selected = [r for r in labels.values() if r["task"] == task]
        counts = {"cases": len(selected),
            "official_prediction_counts": dict(Counter(r["predicted_label"] for r in selected)),
            "reference_label_counts": dict(Counter(r["choices"][r["target"]] for r in selected)),
            "previous_base_prediction_counts": dict(Counter(r["choices"][r["previous_base"]["choice_index"]] for r in selected)),
            "previous_shared_prediction_counts": dict(Counter(r["choices"][r["previous_shared"]["choice_index"]]
                for r in selected if r["previous_shared"] is not None)),
            "previous_shared_available": sum(r["previous_shared"] is not None for r in selected)}
        assert counts == summary["clue"][task]
        result["clue"][task] = {**counts, "official_correct": sum(r["prediction"] == r["target"] for r in selected),
            "previous_base_correct": sum(r["previous_base"]["choice_index"] == r["target"] for r in selected),
            "previous_shared_correct": sum(bool(r["previous_shared"] and r["previous_shared"]["choice_index"] == r["target"]) for r in selected)}
        margins = []
        for row in selected:
            ordered = sorted(row["scores"], reverse=True)
            margins.append(ordered[0] - ordered[1])
        result["clue"][task]["winner_loglikelihood_margin_range"] = [min(margins), max(margins)]
    assert candidates == 1144
    reviews = read(OUT / "manual_review.json")
    assert {r["case_id"] for r in reviews} == set(expected) and len(reviews) == 9
    result["manual_review_cases"] = len(reviews)
    result["candidate_encodings_recomputed"] = candidates
    result["checks"] = "passed: source/input hashes, native prompts, raw generations, effective protocol/stops, candidate encodings/argmax, label mapping and counts"
    (OUT / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"checks": result["checks"], "generation_pairs_same_ids": len(result["pairs"]),
                      "candidate_encodings_recomputed": candidates, "clue_correct_on_fixed_eight":
                      {k: r["official_correct"] for k, r in result["clue"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
