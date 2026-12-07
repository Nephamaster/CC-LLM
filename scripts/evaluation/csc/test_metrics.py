import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.evaluation.common import VENDOR
from . import metrics


class CleanupTests(unittest.TestCase):
    def test_unchanged_sentence_and_source_prefix_are_not_removed(self):
        source = "今天天气很好。"
        self.assertEqual(metrics.clean_prediction(source, source), source)
        self.assertEqual(metrics.clean_prediction(source + "补充文字", source), source + "补充文字")

    def test_response_label_and_line_cleanup_remain_supplementary(self):
        self.assertEqual(metrics.clean_prediction("输出：今天天气很好。\r\n这是解释", "今天天气很号。"), "今天天气很好。")
        self.assertEqual(metrics.clean_prediction("\r\n  \n", "原句"), "")

    def test_literal_response_label_in_source_is_preserved(self):
        self.assertEqual(metrics.clean_prediction("输出：今天很好", "输出：今天很好"), "输出：今天很好")
        self.assertEqual(metrics.clean_prediction("输出：今天很好", "输出：今夭很好"), "输出：今天很好")

    def test_inference_stores_unchanged_source_in_both_prediction_fields(self):
        from scripts.evaluation.inference import infer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            source = root / "input.jsonl"
            source.write_text(json.dumps({"id": "1", "task": "csc", "dataset": "cscd_ns", "src": "今天天气很好",
                "messages": [{"role": "user", "content": "今天天气很好"}]}, ensure_ascii=False) + "\n")
            with patch("scripts.evaluation.inference.training_contract", return_value={"template": "fixture"}):
                infer(source, root / "predictions.jsonl", model,
                      predictor=lambda rows: [{"text": row["src"], "finish_reason": "stop"} for row in rows])
            row = json.loads((root / "predictions.jsonl").read_text())
            self.assertEqual(row["predict_raw"], "今天天气很好")
            self.assertEqual(row["predict_clean"], row["predict_raw"])

    def test_old_predictions_are_rescored_from_raw_without_overwriting_them(self):
        rows = [
            {"id": "1", "dataset": "cscd_ns", "subset": "test", "src": "今天很好", "tgt": "今天很好",
             "predict_raw": "今天很好", "predict_clean": ""},
            {"id": "2", "dataset": "cscd_ns", "subset": "test", "src": "今夭很好", "tgt": "今天很好",
             "predict_raw": "今天很好", "predict_clean": "今天很好"},
        ]
        original = deepcopy(rows)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "predictions.jsonl"
            source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")
            contents = source.read_bytes()

            def equalize(corrected, path):
                self.assertEqual(corrected[0]["predict_clean"], original[0]["predict_raw"])
                self.assertEqual(corrected[1]["predict_raw"], original[1]["predict_raw"])
                return [row["predict_clean"] for row in corrected], {}

            with patch.object(metrics, "cherrant_equalize", side_effect=equalize), \
                 patch.object(metrics, "phonetic_stats", return_value={"available": False}):
                result = metrics.evaluate_files([source], root / "metrics.json", Path("vendor"), root / "adjusted.jsonl")
            self.assertEqual(source.read_bytes(), contents)
            self.assertEqual(result["cleanup"]["changed_rows"], 1)
            self.assertEqual(result["raw"], metrics.calculate_equal_length_metrics(original, "predict_raw"))
            self.assertEqual(result["cleaned"]["sentence_correction"]["accuracy"], 100.)
            adjusted = [json.loads(line) for line in (root / "adjusted.jsonl").read_text().splitlines()]
            self.assertEqual(adjusted[0]["predict_clean"], "今天很好")
            self.assertEqual(adjusted[0]["predict_raw"], original[0]["predict_raw"])

    def test_subprocess_failure_does_not_prescribe_reinstalling_environment(self):
        with patch.object(metrics.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["cherrant"])):
            with self.assertRaisesRegex(RuntimeError, "STAGE=score"):
                metrics.cherrant_equalize([], VENDOR / "cherrant")


class Matrix(list):
    @property
    def shape(self):
        return len(self), len(self[0])


class AlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the exact vendor methods without loading its unrelated tokenizer dependencies.
        path = VENDOR / "cherrant/modules/alignment.py"
        tree = ast.parse(path.read_text())
        original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Alignment")
        methods = [node for node in original.body if isinstance(node, ast.FunctionDef)
                   and node.name in {"_dfs", "get_cheapest_align_seq"}]
        scope = {}
        wrapper = ast.ClassDef(name="Alignment", bases=[], keywords=[], body=methods, decorator_list=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), str(path), "exec"), scope)
        cls.Alignment = scope["Alignment"]

    def test_all_candidates_keep_recursive_depth_first_order(self):
        matrix = Matrix([[[], ["I"], []], [[], ["M", "D"], []], [[], [], ["T2", "S"]]])
        result = self.Alignment().get_cheapest_align_seq(matrix)
        self.assertEqual(result, [
            [("T2", 0, 2, 0, 2)],
            [("M", 0, 1, 0, 1), ("S", 1, 2, 1, 2)],
            [("I", 0, 0, 0, 1), ("D", 0, 1, 1, 1), ("S", 1, 2, 1, 2)],
        ])

    def test_first_candidate_keeps_original_tie_choice(self):
        model = self.Alignment()
        model.align_seqs = []
        model._dfs(1, 1, [], Matrix([[[], ["I"]], [["D"], ["S", "D"]]]), "first")
        self.assertEqual(model.align_seqs, [[("S", 0, 1, 0, 1)]])

    def test_long_insertions_and_deletions_do_not_use_python_recursion(self):
        size = 2048
        insertions = self.Alignment().get_cheapest_align_seq(Matrix([[[]] + [["I"] for _ in range(size)]]))
        deletions = self.Alignment().get_cheapest_align_seq(Matrix([[[]]] + [[["D"]] for _ in range(size)]))
        self.assertEqual(len(insertions[0]), size)
        self.assertEqual(len(deletions[0]), size)
        self.assertEqual(insertions[0][-1], ("I", 0, 0, size - 1, size))
        self.assertEqual(deletions[0][-1], ("D", size - 1, size, 0, 0))

    def test_long_equal_length_path_and_empty_alignment(self):
        size = 1200
        # Only diagonal cells are visited; avoid allocating a quadratic test matrix.
        class Diagonal:
            shape = (size + 1, size + 1)

            def __getitem__(self, index):
                return {index: ["M"]}

        self.assertEqual(len(self.Alignment().get_cheapest_align_seq(Diagonal())[0]), size)
        self.assertEqual(self.Alignment().get_cheapest_align_seq(Matrix([[[]]])), [[]])


CHERRANT_INSTALLED = all(importlib.util.find_spec(name) for name in ("numpy", "torch", "opencc", "pypinyin"))


@unittest.skipUnless(CHERRANT_INSTALLED, "ChERRANT dependencies are unavailable locally")
class CherrantIntegrationTests(unittest.TestCase):
    def test_unchanged_empty_and_long_hypotheses_keep_all_samples(self):
        rows = [
            {"src": "今天天气很好", "predict_clean": "今天天气很好"},
            {"src": "今天很好", "predict_clean": ""},
            {"src": "一周年总结兢兢业业", "predict_clean": "一周年总结" + "兢" * 1024},
        ]
        original = deepcopy(rows)
        predictions, _ = metrics.cherrant_equalize(rows, VENDOR / "cherrant")
        self.assertEqual(len(predictions), len(rows))
        self.assertEqual(predictions[0], rows[0]["src"])
        self.assertTrue(all(len(prediction) == len(row["src"]) for row, prediction in zip(rows, predictions)))
        self.assertEqual(rows, original)


if __name__ == "__main__":
    unittest.main()
