from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from ..common import VENDOR, ensure_dir, is_cjk_char, iter_jsonl, prediction_health, write_json


SCORE_POLICY = "native-sentence-cherrant-character-v3"
EQUIVALENTS = str.maketrans({
    "，": ",", "。": ".", "．": ".", "：": ":", "；": ";", "！": "!", "？": "?",
    "（": "(", "）": ")", "［": "[", "］": "]", "｛": "{", "｝": "}",
    "“": '"', "”": '"', "＂": '"', "‘": "'", "’": "'", "＇": "'",
})


def _safe_prf(correct: int, predicted: int, gold: int, digits=None) -> Dict[str, float]:
    precision = correct / predicted * 100 if predicted else 0.0
    recall = correct / gold * 100 if gold else 0.0
    if digits is not None:
        precision, recall = round(precision, digits), round(recall, digits)
    denominator = precision + recall + (1e-10 if digits is not None else 0)
    f1 = 2 * precision * recall / denominator if denominator else 0.0
    return {"precision": precision, "recall": recall, "f1": round(f1, digits) if digits is not None else f1}


def calculate_metrics(rows: Sequence[Dict[str, Any]], prediction_key: str = "predict_raw", *,
                      include_characters: bool = False, character_key: Optional[str] = None) -> Dict[str, Any]:
    sentence_detection = [0, 0, 0]  # correct, predicted, gold
    sentence_correction = [0, 0, 0]  # correct edits, predicted edits, gold edits
    char_detection = [0, 0, 0]
    char_correction = [0, 0, 0]
    raw = Counter()
    errors: List[Dict[str, Any]] = []
    exact_count = 0
    for row in rows:
        source = row["src"]
        target = row["tgt"]
        prediction = row[prediction_key]
        raw["count"] += 1
        if len(source) != len(target):
            raise ValueError(f"CSC source/reference length mismatch: {row['id']}")
        exact_count += target == prediction
        raw["correct_sentence"] += source == target
        gold_error = source != target
        pred_error = source != prediction
        if len(prediction) == len(source):
            raw["equal_length"] += 1
        elif len(prediction) == 0:
            raw["empty"] += 1
        elif len(prediction) > len(source):
            raw["overlong"] += 1
        else:
            raw["short"] += 1
        if gold_error:
            sentence_detection[2] += 1
            sentence_correction[2] += 1
        if pred_error:
            sentence_detection[1] += 1
            sentence_correction[1] += 1
        if gold_error and pred_error:
            sentence_detection[0] += 1
        if gold_error and pred_error and target == prediction:
            sentence_correction[0] += 1
        if gold_error and not pred_error:
            raw["unmodified_error"] += 1
            raw["false_negative"] += 1
        if not gold_error and pred_error:
            raw["over_correction"] += 1
            raw["false_positive"] += 1
        if len(prediction) != len(source):
            errors.append({"id": row["id"], "type": "unequal_prediction_length", "src": source, "tgt": target, "predict": prediction})
        if not include_characters and character_key is None:
            continue
        character_prediction = row[character_key] if character_key else prediction
        if len(character_prediction) != len(source):
            raise ValueError(f"CSCD-NS character scoring requires an equal-length view: {row['id']}")
        gold_changed = {index for index, (src, tgt) in enumerate(zip(source, target)) if src != tgt}
        pred_changed = {index for index, (src, pred) in enumerate(zip(source, character_prediction)) if src != pred}
        char_detection[2] += len(gold_changed)
        char_detection[1] += len(pred_changed)
        char_detection[0] += len(gold_changed & pred_changed)
        char_correction[2] += len(gold_changed)
        char_correction[1] += len(pred_changed)
        char_correction[0] += sum(character_prediction[i] == target[i] for i in gold_changed & pred_changed)

    valid_count = raw["count"]
    correct_sentence_count = raw["correct_sentence"]
    detection = _safe_prf(*sentence_detection)
    detection["accuracy"] = (
        (sentence_detection[0] + correct_sentence_count - raw["false_positive"]) / valid_count * 100.0
        if valid_count else 0.0
    )
    correction = _safe_prf(*sentence_correction)
    correction["accuracy"] = exact_count / valid_count * 100.0 if valid_count else 0.0
    raw["false_positive_rate"] = raw["false_positive"] / correct_sentence_count if correct_sentence_count else 0.0
    result = {
        "raw": {
            **dict(raw),
            "equal_length_ratio": raw["equal_length"] / raw["count"] if raw["count"] else 0.0,
            "empty_ratio": raw["empty"] / raw["count"] if raw["count"] else 0.0,
            "overlong_ratio": raw["overlong"] / raw["count"] if raw["count"] else 0.0,
            "over_correction_ratio": raw["over_correction"] / raw["count"] if raw["count"] else 0.0,
        },
        "sentence_detection": detection,
        "sentence_correction": correction,
        "errors": errors,
    }
    if include_characters or character_key is not None:
        result["char_detection"] = _safe_prf(*char_detection, digits=3)
        result["char_correction"] = _safe_prf(*char_correction, digits=3)
    result["table"] = {
        "detect-acc": detection["accuracy"],
        "detect-p": detection["precision"],
        "detect-r": detection["recall"],
        "detect-f1": detection["f1"],
        "correct-acc": correction["accuracy"],
        "correct-p": correction["precision"],
        "correct-r": correction["recall"],
        "correct-f1": correction["f1"],
        "FRP": raw["false_positive_rate"] * 100.0,
    }
    return result


def grouped_metrics(rows: Sequence[Dict[str, Any]], prediction_key: str = "predict_raw", *,
                    level: str = "sentence") -> Dict[str, Any]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        dataset = row.get("dataset")
        subset = row.get("subset")
        if not isinstance(dataset, str) or not isinstance(subset, str):
            raise ValueError("Every test row must contain dataset and subset metadata")
        grouped.setdefault((dataset, subset), []).append(row)

    by_dataset: Dict[str, Dict[str, Any]] = {}
    table_keys = ("detect-acc", "detect-p", "detect-r", "detect-f1", "correct-acc", "correct-p", "correct-r", "correct-f1", "FRP")
    if level == "character":
        table_keys = ("detect-p", "detect-r", "detect-f1", "correct-p", "correct-r", "correct-f1")
    elif level != "sentence":
        raise ValueError(f"unknown CSC scoring level: {level}")
    for dataset in sorted({dataset for dataset, _subset in grouped}):
        subset_results = {}
        dataset_groups = sorted((subset, subset_rows) for (group_dataset, subset), subset_rows in grouped.items() if group_dataset == dataset)
        for subset, subset_rows in tqdm(dataset_groups, desc=f"metrics {dataset}", unit="subsets", leave=False):
            metrics = calculate_metrics(subset_rows, prediction_key=prediction_key,
                                        include_characters=level == "character")
            table = metrics["table"] if level == "sentence" else {
                f"{prefix}-{short}": metrics[f"char_{kind}"][metric]
                for prefix, kind in (("detect", "detection"), ("correct", "correction"))
                for short, metric in (("p", "precision"), ("r", "recall"), ("f1", "f1"))
            }
            subset_results[subset] = {
                "sample_count": len(subset_rows),
                "table": table,
                "raw": metrics["raw"],
            }
        mean_table = {
            key: sum(result["table"][key] for result in subset_results.values()) / len(subset_results)
            for key in table_keys
        }
        by_dataset[dataset] = {
            "mean": {"subset_count": len(subset_results), "table": mean_table},
            "subsets": {} if dataset == "cscd_ns" else subset_results,
        }
    return by_dataset


def _parse_m2_operations(path: Path) -> List[List[Tuple[int, int, str, List[str]]]]:
    """Read one selected ChERRANT alignment per sentence (first T block).

    The M2 generator can output several candidate alignments as T0-A0,
    T0-A1, ... with edits for each. Applying them together is incorrect.
    """
    groups: List[List[Tuple[int, int, str, List[str]]]] = []
    current: List[Tuple[int, int, str, List[str]]] = []
    in_sentence = False
    has_candidate = False
    accept_edits = True
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\r\n")
            if line.startswith("S "):
                if in_sentence:
                    groups.append(current)
                current = []
                in_sentence = True
                has_candidate = False
                accept_edits = True
                continue
            if not line.strip():
                if in_sentence:
                    groups.append(current)
                    current = []
                    in_sentence = False
                continue
            if line.startswith("T"):
                if not in_sentence:
                    in_sentence = True
                accept_edits = not has_candidate
                has_candidate = True
                continue
            if not line.startswith("A ") or not accept_edits:
                continue
            if not in_sentence:
                in_sentence = True
            fields = line[2:].split("|||")
            if len(fields) < 3:
                continue
            position = fields[0].split()
            try:
                start, end = int(position[0]), int(position[1])
            except (ValueError, IndexError) as exc:
                raise ValueError(f"Invalid ChERRANT operation position: {line}") from exc
            operation = fields[1]
            replacement = fields[2].split() if fields[2] else []
            current.append((start, end, operation, replacement))
    if in_sentence:
        groups.append(current)
    return groups

def cherrant_equalize(rows: Sequence[Dict[str, Any]], cherrant_dir: Path) -> Tuple[List[str], Dict[str, Any]]:
    """Project unequal raw outputs to substitutions, retaining every sample.

    ChERRANT strips all Unicode whitespace before computing M2 positions;
    the mapping back to original source positions must preserve that whitespace.
    """
    predictions = [row["predict_raw"] for row in rows]
    unequal = [i for i, row in enumerate(rows) if len(row["predict_raw"]) != len(row["src"])]
    stats = Counter(samples=len(rows), projected_samples=len(unequal), unchanged_samples=len(rows) - len(unequal))
    if not unequal:
        return predictions, dict(stats)
    if not cherrant_dir.exists():
        raise FileNotFoundError(f"ChERRANT checkout not found: {cherrant_dir}")
    with tempfile.TemporaryDirectory(prefix="cllm-cherrant-") as temp_name:
        temp_dir = Path(temp_name)
        parallel = temp_dir / "parallel.txt"
        m2_path = temp_dir / "output.m2"
        with parallel.open("w", encoding="utf-8", newline="\n") as handle:
            for index in unequal:
                row = rows[index]
                # ChERRANT removes whitespace; flatten fields before writing its line-based input.
                source = "".join(row["src"].split())
                prediction = "".join(row["predict_raw"].split())
                handle.write(f"{index}\t{source}\t{prediction}\n")
        # Never simplify targets: doing so changes correctly predicted variants
        # (e.g. 乾 -> 干) even when src == predict_raw. Only take the first
        # candidate alignment and keep the existing substitution-only policy.
        command = [
            sys.executable, "parallel_to_m2.py", "-f", str(parallel), "-o", str(m2_path),
            "-g", "char", "--multi_cheapest_strategy", "first", "--no_simplified",
        ]
        try:
            subprocess.run(command, cwd=str(cherrant_dir), check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                "ChERRANT scoring failed; inspect the traceback above. "
                "After fixing it, reuse the saved predictions with STAGE=score."
            ) from exc
        groups = _parse_m2_operations(m2_path)
    if len(groups) != len(unequal):
        raise ValueError(f"ChERRANT operation count {len(groups)} != unequal sample count {len(unequal)}")
    for index, operations in zip(unequal, groups):
        row = rows[index]
        chars = list(row["src"])
        # Same normalization as ChERRANT's ''.join(source.strip().split()),
        # but retain original offsets for the character-wise substitutions.
        normalized_indices = [index for index, char in enumerate(chars) if not char.isspace()]
        for start, end, operation, replacement in operations:
            if operation == "S" and end > start and end - start == len(replacement) and all(len(char) == 1 for char in replacement):
                if start < 0 or end > len(normalized_indices):
                    raise ValueError(f"ChERRANT substitution span [{start}:{end}] out of range for source {row['src']!r}")
                for source_index, char in zip(normalized_indices[start:end], replacement):
                    chars[source_index] = char
                stats["substitution_applied"] += 1
            else:
                stats["non_equal_length_or_non_substitution"] += 1
        predictions[index] = "".join(chars)
    return predictions, dict(stats)


def sentence_text(row):
    """Keep each PLOME tag in its own position. Never infer tags from literal text."""
    if "plome_labels" not in row:
        return row["predict_raw"]
    labels = row["plome_labels"]
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels) or (
        "".join(labels) != row["predict_raw"] or len(labels) > len(row["src"])
    ):
        raise ValueError(f"PLOME labels and output disagree for {row['id']}")
    # A missing character is never evidence for the source or reference character.
    unknown = "\ufffd" if "\ufffd" not in row["src"] + row["tgt"] else "\ufdd0"
    return "".join(label if len(label) == 1 else unknown for label in labels)


def project_rows(records, cherrant_dir):
    """Normalize the full sentence and derive a separate character-only projection."""
    rows = [
        dict(r, src=r["src"].translate(EQUIVALENTS), tgt=r["tgt"].translate(EQUIVALENTS),
             predict_raw=sentence_text(r).translate(EQUIVALENTS))
        for r in records
    ]
    predictions, stats = cherrant_equalize(rows, cherrant_dir)
    for row, text in zip(rows, predictions, strict=True):
        if "plome_labels" in row and len(row["predict_raw"]) < len(row["src"]):
            # Tag positions are known, even when ChERRANT groups the final tag
            # and a truncated suffix into one deletion. Never discard that tag.
            prefix = row["predict_raw"]
            text = prefix + text[len(prefix):]
        row["predict_character"] = text
    return rows, stats


def phonetic_stats(rows: Sequence[Dict[str, Any]], prediction_key: str = "predict_raw") -> Dict[str, Any]:
    try:
        from pypinyin import Style, pinyin
    except ImportError:
        return {"available": False}

    def readings(value: str) -> List[str]:
        result = []
        for char in value:
            if not is_cjk_char(char):
                result.append("")
                continue
            result.append(pinyin(char, style=Style.NORMAL, heteronym=False)[0][0])
        return result

    predicted_replacements = 0
    predicted_non_homophone = 0
    error_replacements = 0
    error_non_homophone = 0
    reference_replacements = 0
    reference_non_homophone = 0
    for row in tqdm(rows, desc=f"phonetic {prediction_key}", unit="rows", leave=False):
        source = row["src"]
        target = row["tgt"]
        prediction = row[prediction_key]
        if len(source) != len(target) or len(source) != len(prediction):
            continue
        src_py, tgt_py, pred_py = readings(source), readings(target), readings(prediction)
        for src, tgt, pred, src_p, tgt_p, pred_p in zip(source, target, prediction, src_py, tgt_py, pred_py):
            if src != pred:
                predicted_replacements += 1
                predicted_non_homophone += src_p != pred_p
                if src != tgt:
                    error_replacements += 1
                    error_non_homophone += src_p != pred_p
            if src != tgt:
                reference_replacements += 1
                reference_non_homophone += src_p != tgt_p
    return {
        "available": True,
        "definition": "strict same pinyin without tone; pypinyin context-independent first reading",
        "non_homophone_predictions": predicted_non_homophone / predicted_replacements if predicted_replacements else 0.0,
        "non_homophone_among_errors": error_non_homophone / error_replacements if error_replacements else 0.0,
        "reference_non_homophone": reference_non_homophone / reference_replacements if reference_replacements else 0.0,
    }


def evaluate_files(
    input_paths: Sequence[Path],
    output_path: Path,
    cherrant_dir: Optional[Path] = None,
    predictions_output: Optional[Path] = None,
) -> Dict[str, Any]:
    if not input_paths:
        raise ValueError("At least one prediction JSONL input is required")
    rows: List[Dict[str, Any]] = []
    for input_path in input_paths:
        for row in tqdm(iter_jsonl(input_path), desc=f"load {input_path.name}", unit="rows"):
            row.pop("predict_clean", None)
            rows.append(row)
    adjusted, projection = project_rows(rows, cherrant_dir or VENDOR / "cherrant")
    scores = calculate_metrics(adjusted, character_key="predict_character")
    result = {
        "inputs": [str(path) for path in input_paths],
        "sample_count": len(rows),
        "raw": calculate_metrics(rows),
        "prediction_policy": SCORE_POLICY,
        "equivalent_punctuation": {chr(k): v for k, v in EQUIVALENTS.items()},
        "inference": prediction_health(rows, output_key="predict_raw"),
        "phonetic": phonetic_stats(adjusted, "predict_character"),
        "cherrant_stats": projection,
        "datasets": grouped_metrics(adjusted),
        "datasets_character": grouped_metrics(adjusted, "predict_character", level="character"),
    }
    for level, key in (("sentence", "sentence"), ("character", "char")):
        result[level] = {
            "sample_count": len(rows), "detection": scores[f"{key}_detection"],
            "correction": scores[f"{key}_correction"],
            "prediction_key": "predict_raw" if level == "sentence" else "predict_character",
        }
    if predictions_output is not None:
        ensure_dir(predictions_output.parent)
        with predictions_output.open("w", encoding="utf-8", newline="\n") as handle:
            for raw, row in zip(rows, adjusted, strict=True):
                saved = dict(raw, predict_character=row["predict_character"])
                handle.write(json.dumps(saved, ensure_ascii=False) + "\n")
    write_json(output_path, result)
    return result


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compute LEMON sentence and adapted CSCD-NS character metrics")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cherrant-dir", type=Path)
    parser.add_argument("--predictions-output", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(evaluate_files(args.input, args.output, args.cherrant_dir, args.predictions_output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
