"""Precision separation and failure handling without model weights or GPU dependencies."""

from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from . import dev_check


class Model:
    def __init__(self, dtype):
        self.dtype = dtype
        self.config = SimpleNamespace(model_type="qwen3_pgca", pgca_enabled=False, max_position_embeddings=4096)

    def eval(self):
        return self

    def parameters(self):
        return [SimpleNamespace(dtype=self.dtype, is_floating_point=lambda: True)]

    def get_input_embeddings(self):
        return SimpleNamespace(weight=SimpleNamespace(dtype=self.dtype))


def module(**attributes):
    result = ModuleType("fixture")
    result.__dict__.update(attributes)
    return result


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.args_file = self.root / "args.json"
        self.args_file.write_text(json.dumps({"max_length": 768, "truncation_strategy": "delete"}))
        self.args = SimpleNamespace(model=self.root / "base", adapter=self.root / "adapter", dev=None,
                                    task="csc", device="cuda:0", mode="required", require_eos_contract=False)
        self.contract = {"model_type": "qwen3", "template": "cc_llm_correction",
                         "external_plugins": [], "args_path": str(self.args_file)}
        self.original = {"completed": True, "full_audit": True, "passed": False,
            "integrity_passed": False, "quality_passed": True,
            "checks": {"cache": False, "im_end_supervision": True, "prompt_alignment": True, "adapter_effect": True},
            "probes": [{"channel": "csc", "cache": {"passed": False, "dtype": "torch.bfloat16", "max_abs_error": 0.375},
                        "cache_generation_health_match": True, "cache_on_off_same_tokens": True}],
            "groups": {"csc": {"stopped_rate": 1., "abnormal_rate": 0., "passed": True}},
            "samples": [{"index": 0, "channel": "csc", "raw": "answer<|im_end|>"}], "notes": []}
        self.references, self.events = [], []
        self.numeric_passed = True
        self.numeric_error = None
        self.loaded_fp32_dtype = "torch.float32"
        self.matmul = SimpleNamespace(allow_tf32=True)
        self.cudnn = SimpleNamespace(allow_tf32=True)
        self.torch = module(float32="torch.float32", inference_mode=nullcontext,
            autocast=lambda *a, **k: nullcontext(), cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=self.matmul), cudnn=self.cudnn))

    def execute(self):
        def load(path, **kwargs):
            dtype = kwargs.get("torch_dtype", "torch.bfloat16")
            if self.references:
                self.assertIsNone(self.references[0](), "deployment weights must be released before FP32 loading")
                self.assertEqual(kwargs["torch_dtype"], self.torch.float32)
                self.assertFalse(self.matmul.allow_tf32)
            model = Model(self.loaded_fp32_dtype if self.references else dtype)
            self.references.append(weakref.ref(model))
            self.events.append(dtype)
            return model, object()

        def numeric(model, prefix, tail, policy):
            self.assertTrue(model.config.pgca_enabled)
            self.assertEqual((prefix, tail), ([10, 11], [12, 13]))
            self.assertEqual(model.dtype, self.torch.float32)
            if self.numeric_error:
                raise ValueError(str(self.numeric_error))
            return {"passed": self.numeric_passed, "dtype": "torch.float32", "max_abs_error": 0.00006}

        inference = module(training_contract=lambda *a: self.contract,
                           training_template=lambda *a: object())
        modules = {"torch": self.torch, "peft": module(PeftModel=SimpleNamespace(from_pretrained=lambda model, *a, **k: model)),
                   "swift": module(), "swift.model": module(get_model_processor=load),
                   "swift.utils": module(import_external_file=lambda path: None),
                   "scripts.evaluation.inference": inference}
        samples = [{"index": 0, "channel": "csc", "messages": []}]
        with patch.dict(sys.modules, modules), \
             patch.object(dev_check, "validation_source", return_value=self.root / "dev.jsonl"), \
             patch.object(dev_check, "fixed_samples", return_value=samples), \
             patch.object(dev_check, "audit", new=lambda *a, **k: deepcopy(self.original)), \
             patch.object(dev_check, "encoded_case", return_value=(None, [10, 11], [12, 13], 1, True, True)), \
             patch.object(dev_check, "cache_probe", new=numeric):
            result = dev_check.run(self.args)
        self.assertEqual(self.events, ["torch.bfloat16", "torch.float32"])
        self.assertTrue(self.matmul.allow_tf32)
        self.assertTrue(self.cudnn.allow_tf32)
        self.assertTrue(all(reference() is None for reference in self.references))
        return result

    def test_fp32_controls_accept_healthy_generation_and_keep_deployment_diagnostics(self):
        report = self.execute()
        self.assertTrue(report["passed"])
        self.assertEqual(report["generation_dtype"], "torch.bfloat16")
        self.assertFalse(report["probes"][0]["cache_deployment"]["passed"])
        self.assertEqual(report["probes"][0]["cache"]["dtype"], "torch.float32")
        self.assertEqual(report["samples"], self.original["samples"])

    def test_fp32_does_not_override_abnormal_output_quality(self):
        self.original["quality_passed"] = False
        self.original["groups"]["csc"].update(abnormal_rate=0.2, passed=False)
        report = self.execute()
        self.assertTrue(report["integrity_passed"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["groups"]["csc"]["abnormal_rate"], 0.2)

    def test_fp32_numeric_failure_remains_blocking(self):
        self.numeric_passed = False
        report = self.execute()
        self.assertFalse(report["checks"]["cache"])
        self.assertFalse(report["passed"])

    def test_generation_health_mismatch_remains_blocking(self):
        self.original["probes"][0]["cache_generation_health_match"] = False
        report = self.execute()
        self.assertFalse(report["checks"]["cache"])
        self.assertFalse(report["passed"])

    def test_numeric_exception_preserves_samples_and_blocks_acceptance(self):
        self.numeric_error = ValueError("cache length mismatch")
        with patch.object(dev_check.traceback, "print_exc") as logged:
            report = self.execute()
        logged.assert_called_once()
        self.assertFalse(report["completed"])
        self.assertFalse(report["passed"])
        self.assertIn("cache length mismatch", report["cache_numeric_error"])
        self.assertEqual(report["samples"], self.original["samples"])
        self.assertFalse(report["probes"][0]["cache_deployment"]["passed"])

    def test_loader_ignoring_fp32_request_is_rejected(self):
        self.loaded_fp32_dtype = "torch.bfloat16"
        with patch.object(dev_check.traceback, "print_exc"):
            report = self.execute()
        self.assertFalse(report["passed"])
        self.assertIn("non-FP32 parameters", report["cache_numeric_error"])

    def test_no_numeric_result_cannot_pass(self):
        report = deepcopy(self.original)
        report["probes"][0]["cache"] = None
        dev_check.update_cache_checks(report)
        self.assertFalse(report["checks"]["cache"])
        report["probes"] = []
        dev_check.update_cache_checks(report)
        self.assertFalse(report["checks"]["cache"])

    def test_training_save_check_does_not_load_another_model(self):
        with patch.object(dev_check, "fixed_samples", return_value=[{}]), \
             patch.object(dev_check, "audit", return_value={"completed": True, "passed": True, "full_audit": False}), \
             patch.object(dev_check, "fp32_cache_probes") as numeric:
            dev_check.saved_checkpoint_check(object(), object(), self.root / "dev.jsonl", "csc", self.root / "check")
        numeric.assert_not_called()


if __name__ == "__main__":
    unittest.main()
