"""General-SFT EOS lifecycle through actual Swift training and native PEFT files."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts.train.instruction.eos import (
    CONTRACT, InstructionLora, check_reloaded, contract, eos_id, read_contract, saved_state_check,
)


class EosTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit

        cls.temp = tempfile.TemporaryDirectory(prefix="cc-instruction-eos-")
        cls.root = Path(cls.temp.name)
        cls.base = cls.root / "base"
        cls.base.mkdir()
        vocab = {token: i for i, token in enumerate([
            "[PAD]", "[UNK]", "<|endoftext|>", "行", "银", "中", "A", "B", "1",
            "<|im_start|>", "<|im_end|>", "system", "user", "assistant"])}
        vocab.update({f"word{i}": i for i in range(14, 32)})
        backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = WhitespaceSplit()
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
            pad_token="[PAD]", eos_token="<|endoftext|>",
            additional_special_tokens=["<|im_start|>", "<|im_end|>"])
        # The source keeps its inherited template; only the published copy changes.
        cls.tokenizer.chat_template = "{% for m in messages %}{{m.content}}{% endfor %}"
        cls.tokenizer.save_pretrained(cls.base)
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=256, tie_word_embeddings=True, eos_token_id=2, pad_token_id=0))
        model.to(torch.bfloat16).save_pretrained(cls.base)
        cls.source_snapshot = {p.name: p.read_bytes() for p in cls.base.iterdir() if p.is_file()}
        cls.dev = cls.root / "dev.jsonl"
        cls.dev.write_text("\n".join(json.dumps({"messages": [
            {"role": "user", "content": "A B"}, {"role": "assistant", "content": "行 银"}]},
            ensure_ascii=False) for _ in range(4)) + "\n")
        cls.training = cls.root / "train"
        cls.train(cls.training, steps=2)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def train(cls, output, *, steps, resume=None, processes=1, task="instruction", base=None):
        tuner = "cc_llm_instruction_lora" if task == "instruction" else "lora"
        template = "cc_llm_instruction" if task == "instruction" else "cc_llm_correction"
        args = ["--model", str(base or cls.base), "--model_type", "qwen3", "--check_model", "false",
            "--external_plugins", str(Path("scripts/train/downstream/plugin.py").resolve()),
            "--template", template, "--enable_thinking", "false",
            "--add_non_thinking_prefix", "false", "--disable_ignore_empty_think", "true",
            "--dataset", str(cls.dev), "--val_dataset", str(cls.dev), "--split_dataset_ratio", "0",
            "--dataset_num_proc", "1", "--tuner_type", tuner, "--tuner_backend", "peft",
            "--target_modules", "all-linear", "--lora_rank", "2", "--lora_alpha", "4", "--lora_dropout", "0",
            "--torch_dtype", "bfloat16", "--bf16", "true", "--use_cpu", "true", "--attn_impl", "sdpa",
            "--max_length", "128", "--max_steps", str(steps), "--learning_rate", "0.01",
            "--per_device_train_batch_size", "1", "--per_device_eval_batch_size", "1",
            "--gradient_accumulation_steps", "1", "--gradient_checkpointing", "false",
            "--callbacks", "cc_llm_correction", "--report_to", "none", "--save_strategy", "steps",
            "--save_steps", "1", "--eval_strategy", "steps", "--eval_steps", "1",
            "--logging_steps", "1", "--add_version", "false", "--load_best_model_at_end", "true",
            "--output_dir", str(output), "--dataloader_num_workers", "0", "--use_logits_to_keep", "false",
            "--ddp_find_unused_parameters", "true", "--seed", "42", "--data_seed", "42"]
        if resume:
            args += ["--resume_from_checkpoint", str(resume)]
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "NPROC_PER_NODE": str(processes), "CC_LLM_SFT_TASK": task,
            "CC_LLM_SFT_DEV": str(cls.dev), "CC_LLM_SFT_OUTPUT_ROOT": str(output),
            "DEV_CHECK_MODE": "report", "DEV_CHECK_SAVE_SAMPLES": "1", "DEV_CHECK_MAX_NEW_TOKENS": "8"}
        log = output.with_suffix(".log")
        command = [sys.executable, "-B", "scripts/train/runtime.py", "instruction", "sft", *args]
        with log.open("w") as handle:
            result = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=180)
        if result.returncode:
            raise AssertionError(f"actual Swift training failed ({result.returncode}); {log}\n{log.read_text()[-8000:]}")

    def load(self, directory=None):
        from swift.model import get_model_processor
        from peft import PeftModel
        base, _ = get_model_processor(str(self.base), model_type="qwen3", download_model=False,
                                      device_map={"": "cpu"}, attn_impl="sdpa")
        path = directory or self.training / "checkpoint-2"
        return PeftModel.from_pretrained(base, str(path), is_trainable=False)

    def test_actual_training_updates_one_shared_row_and_saves_exact_values(self):
        from safetensors.torch import load_file
        first = read_contract(self.training / "checkpoint-1", self.tokenizer)
        last = read_contract(self.training / "checkpoint-2", self.tokenizer)
        self.assertEqual(last["row_parameters"], 16)
        self.assertNotEqual(first["row_sha256"], last["row_sha256"])
        report = json.loads((self.training / "sft_report.json").read_text())
        self.assertEqual(report["eos_training"]["eos_id"], 10)
        self.assertEqual(len(report["eos_training"]["row_parameter_names"]), 1)
        self.assertTrue(last["adapter_state"]["all_values_equal"])
        check_reloaded(self.load(), self.training / "checkpoint-2", self.tokenizer)
        saved = load_file(self.training / "checkpoint-2/adapter_model.safetensors")
        self.assertEqual(sum("trainable_tokens_delta" in name for name in saved), 1)
        self.assertEqual({p.name: p.read_bytes() for p in self.base.iterdir() if p.is_file()}, self.source_snapshot)

    def test_resume_preserves_eos_and_optimizer_layout(self):
        output = self.root / "resume"
        self.train(output, steps=3, resume=self.training / "checkpoint-1")
        current = read_contract(output / "checkpoint-3", self.tokenizer)
        previous = read_contract(self.training / "checkpoint-1", self.tokenizer)
        self.assertNotEqual(current["row_sha256"], previous["row_sha256"])
        state = json.loads((output / "checkpoint-3/trainer_state.json").read_text())
        self.assertEqual(state["global_step"], 3)
        check_reloaded(self.load(output / "checkpoint-3"), output / "checkpoint-3", self.tokenizer)

    def test_merge_disk_reload_and_jinja_export(self):
        from scripts.train.instruction.finish import merge_model
        from scripts.train.downstream import plugin  # noqa: F401 -- template registration
        destination = self.root / "published/merged"
        destination.mkdir(parents=True)
        report = merge_model(self.base, self.training / "checkpoint-2", destination, self.dev)
        self.assertTrue(report["passed"])
        self.assertTrue(all(v["numeric_close"] for v in report["fp32_merge"]))
        self.assertTrue(all(v["exact_logits"] for v in report["disk_reload"]))
        from transformers import AutoTokenizer
        exported = AutoTokenizer.from_pretrained(destination)
        self.assertNotEqual(exported.chat_template, self.tokenizer.chat_template)
        template_check = json.loads((destination.parent / "chat_template_check.json").read_text())
        self.assertTrue(template_check["passed"])
        self.assertTrue(exported.apply_chat_template([{"role": "user", "content": "A"}],
            tokenize=False, add_generation_prompt=True).endswith("<|im_start|>assistant\n"))
        self.assertEqual({p.name: p.read_bytes() for p in self.base.iterdir() if p.is_file()}, self.source_snapshot)

    def test_reject_missing_corrupt_or_untied_eos(self):
        from safetensors.torch import load_file, save_file
        from swift.model import get_model_processor

        legacy = self.root / "legacy"
        legacy.mkdir()
        base, _ = get_model_processor(str(self.base), model_type="qwen3", load_model=True,
                                      download_model=False, device_map={"": "cpu"})
        with self.assertRaisesRegex(ValueError, "legacy"):
            InstructionLora.from_pretrained(base, str(legacy), is_trainable=True)
        no_contract = self.root / "no-contract"
        shutil.copytree(self.training / "checkpoint-2", no_contract)
        (no_contract / CONTRACT).unlink()
        from scripts.train.instruction.finish import check
        with patch.dict(os.environ, {"DEV_CHECK_MODE": "report", "DEV_CHECK_DEVICE": "cpu"}):
            passed, report, _ = check(self.base, no_contract, self.dev, self.root / "missing-contract-check")
        self.assertFalse(passed)
        self.assertFalse(report["integrity_passed"])
        self.assertIn("EOS contract", report["error"])
        broken = self.root / "broken"
        shutil.copytree(self.training / "checkpoint-2", broken)
        state = load_file(broken / "adapter_model.safetensors")
        key, = [name for name in state if "trainable_tokens_delta" in name]
        state[key] = state[key] + 1
        save_file(state, broken / "adapter_model.safetensors")
        with self.assertRaisesRegex(ValueError, "row_sha256"):
            check_reloaded(self.load(broken), broken, self.tokenizer)
        del state[key]
        save_file(state, broken / "adapter_model.safetensors")
        with self.assertRaisesRegex(ValueError, "saved adapter keys"):
            saved_state_check(self.load(), broken)
        model = self.load()
        from scripts.train.instruction.integrity import bare_state
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with self.assertRaisesRegex(ValueError, "without AMP"):
                bare_state(model)
        head = model.get_output_embeddings().token_adapter.base_layer
        head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
        with self.assertRaisesRegex(ValueError, "requires tied"):
            contract(model, eos_id(self.tokenizer))

    def test_failed_merge_does_not_update_publication_pointer(self):
        from scripts.train.instruction.finish import finish

        adapter_root, output = self.root / "adapter-root", self.root / "finish"
        adapter_root.mkdir()
        (adapter_root / "next_stage_model.txt").write_text(str(self.training / "checkpoint-2"))
        output.mkdir()
        pointer = output / "next_stage_model.txt"
        pointer.write_text("prior-successful-model\n")
        with patch("scripts.train.instruction.finish.check", return_value=(True, {}, "mock-quality-only")), \
             patch("scripts.train.instruction.finish.merge_model", side_effect=ValueError("EOS mismatch")):
            with self.assertRaisesRegex(ValueError, "EOS mismatch"):
                finish(self.base, adapter_root, output, self.dev)
        self.assertEqual(pointer.read_text(), "prior-successful-model\n")

    def test_failed_jinja_validation_does_not_update_publication_pointer(self):
        from scripts.train.instruction.finish import finish
        adapter_root, output = self.root / "jinja-adapter-root", self.root / "jinja-finish"
        adapter_root.mkdir()
        (adapter_root / "next_stage_model.txt").write_text(str(self.training / "checkpoint-2"))
        output.mkdir()
        pointer = output / "next_stage_model.txt"
        pointer.write_text("prior-successful-model\n")
        with patch("scripts.train.instruction.finish.check", return_value=(True, {}, "mock-quality-only")), \
             patch("scripts.train.instruction.template_export.build_jinja", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "differs"):
                finish(self.base, adapter_root, output, self.dev)
        self.assertEqual(pointer.read_text(), "prior-successful-model\n")

    def test_two_process_training_saves_shared_row(self):
        output = self.root / "ddp"
        self.train(output, steps=1, processes=2)
        report = read_contract(output / "checkpoint-1", self.tokenizer)
        self.assertTrue(report["row_parameter_shared"])
        self.assertTrue(report["adapter_state"]["all_values_equal"])
        self.assertIn("world_size=2", output.with_suffix(".log").read_text())

    def test_specialized_training_remains_lora_only(self):
        from safetensors.torch import load_file
        output = self.root / "csc"
        self.train(output, steps=1, task="csc")
        saved = load_file(output / "checkpoint-1/adapter_model.safetensors")
        self.assertFalse(any("trainable_tokens_delta" in name for name in saved))
        self.assertFalse((output / f"checkpoint-1/{CONTRACT}").exists())
        report = json.loads((output / "sft_report.json").read_text())
        self.assertNotIn("eos_training", report)

    def test_pgca_hierarchical_training_and_merge(self):
        from src.configuration_qwen3_pgca import Qwen3PGCAConfig
        from src.modeling_qwen3_pgca import Qwen3PGCAForCausalLM
        from src.pgca.build_pgca import AUTO_MAP, copy_runtime_code, save_pretrained_without_auto_copy
        from scripts.train.instruction.finish import merge_model
        from scripts.train.downstream import plugin  # noqa: F401

        base = self.root / "pgca-base"
        base.mkdir()
        keys = ("pinyin", "shengmu", "yunmu", "tone", "stroke_count", "radical_stroke", "structure")
        config = Qwen3PGCAConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=256, pad_token_id=0, eos_token_id=2, tie_word_embeddings=True,
            use_pgca=True, pgca_layers=[0, 1, 2], pgca_feature_vocab_sizes={k: 5 for k in keys},
            pgca_feature_embedding_dim=4, pgca_max_pinyin_per_char=2,
            pgca_context_enabled=True, pgca_context_mode="hierarchical", pgca_context_hidden_size=8,
            pgca_context_num_heads=2, pgca_context_intermediate_size=16, pgca_feature_schema_version=2,
            pgca_aux_enabled=True, pgca_aux_hidden_size=8)
        config.auto_map = dict(AUTO_MAP)
        model = Qwen3PGCAForCausalLM(config)
        builder = model.model.feature_memory_builder
        builder.is_hanzi[3:6] = True
        for key in ("pinyin_ids", "shengmu_ids", "yunmu_ids", "tone_ids"):
            getattr(builder, key)[3:6, 0] = 3
        builder.pinyin_mask[3:6, 0] = True
        for key in ("stroke_count_ids", "radical_stroke_ids", "structure_ids"):
            getattr(builder, key)[3:6] = 3
        builder.token_type_ids[3:6] = 1
        builder.feature_index_ready.fill_(True)
        save_pretrained_without_auto_copy(model.to(torch.bfloat16), base)
        copy_runtime_code(base)
        self.tokenizer.save_pretrained(base)
        output = self.root / "pgca-train"
        self.train(output, steps=1, base=base)
        report = json.loads((output / "sft_report.json").read_text())
        self.assertTrue(report["pgca_enabled"])
        self.assertFalse(any("auxiliary_heads" in name for name in report["trainable_names"]))
        for suffix in (".context_encoder.", ".context_refiners.0.", ".context_refiners.1.", ".pgca_attn."):
            self.assertTrue(any(suffix in name for name in report["trainable_names"]))
        destination = output / "published/merged"
        destination.mkdir(parents=True)
        merged = merge_model(base, output / "checkpoint-1", destination, self.dev)
        self.assertTrue(merged["passed"])
        self.assertTrue(all(row["exact_logits"] for row in merged["disk_reload"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
