"""Selection, merge ordering and publication without loading model weights."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.train.instruction.finish import finish


class FinishTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.base, self.dev = root / "base", root / "dev.jsonl"
        self.adapter_root, self.output = root / "adapters", root / "output"
        self.adapter_root.mkdir()
        self.output.mkdir()
        self.pointer = self.output / "next_stage_model.txt"
        self.pointer.write_text("previous-model\n")
        for step, loss in [(500, 1.2), (819, 1.1), (900, "nan")]:
            checkpoint = self.adapter_root / "run" / f"checkpoint-{step}"
            checkpoint.mkdir(parents=True)
            (checkpoint / "trainer_state.json").write_text(json.dumps({"log_history": [
                {"step": step, "eval_loss": loss, "train_supervised_tokens": step * 100}
            ]}))
        (self.adapter_root / "next_stage_model.txt").write_text(
            str(self.adapter_root / "run/checkpoint-500")
        )

    def complete(self, passed):
        calls = []

        def merge(base, adapter, destination, dev):
            self.assertEqual(adapter.name, "checkpoint-819")
            (destination / "config.json").write_text("{}")
            calls.append("merge")

        def check(model, adapter, dev, output):
            self.assertEqual(calls, ["merge"])
            self.assertIsNone(adapter)
            self.assertTrue((model / "config.json").is_file())
            calls.append("check")
            return passed, {"checks": {"cache": passed}, "groups": {}}, str(output / "v0/report.json")

        with patch("scripts.train.instruction.finish.merge_model", side_effect=merge), \
             patch("scripts.train.instruction.finish.check", side_effect=check):
            if passed:
                finish(self.base, self.adapter_root, self.output, self.dev)
            else:
                with self.assertRaisesRegex(RuntimeError, "merged model retained"):
                    finish(self.base, self.adapter_root, self.output, self.dev)
        self.assertEqual(calls, ["merge", "check"])
        return json.loads((self.output / "v0/instruction_selection.json").read_text())

    def test_merge_before_check_and_publish_after_success(self):
        report = self.complete(True)
        self.assertTrue(report["complete"])
        self.assertEqual(Path(self.pointer.read_text().strip()), self.output / "v0/merged")
        self.assertFalse((self.output / "v0/candidate_checks").exists())

    def test_failed_acceptance_retains_model_and_previous_pointer(self):
        report = self.complete(False)
        self.assertFalse(report["complete"])
        self.assertTrue((Path(report["merged"]) / "config.json").is_file())
        self.assertFalse(report["checks"]["cache"])
        self.assertEqual(self.pointer.read_text(), "previous-model\n")

    def test_failed_merge_does_not_check_or_publish(self):
        with patch("scripts.train.instruction.finish.merge_model", side_effect=ValueError("merge failed")), \
             patch("scripts.train.instruction.finish.check") as check:
            with self.assertRaisesRegex(ValueError, "merge failed"):
                finish(self.base, self.adapter_root, self.output, self.dev)
        check.assert_not_called()
        self.assertEqual(self.pointer.read_text(), "previous-model\n")

    def test_no_finite_loss_does_not_merge(self):
        for state in self.adapter_root.glob("run/checkpoint-*/trainer_state.json"):
            state.write_text(json.dumps({"log_history": [{"step": 1, "eval_loss": "nan"}]}))
        with patch("scripts.train.instruction.finish.merge_model") as merge:
            with self.assertRaisesRegex(RuntimeError, "no saved checkpoint has finite Dev loss"):
                finish(self.base, self.adapter_root, self.output, self.dev)
        merge.assert_not_called()
        self.assertEqual(self.pointer.read_text(), "previous-model\n")


if __name__ == "__main__":
    unittest.main()
