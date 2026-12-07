"""Real CPU Harness/native checks; toy-model signature is patched only in tests."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiment.p0_01_generation.records import write_json
from .build_inputs import messages_from_chatml
from .worker import collect, prepare, render


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory(prefix="cc-p002-check-")
        cls.root = Path(cls.temp.name)
        cls.model_path = cls.root / "toy"
        backend = Tokenizer(models.BPE(unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.train_from_iterator(["A B Question answer user assistant Label yes no"], trainers.BpeTrainer(
            vocab_size=320, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"], show_progress=False))
        tok = cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>",
            eos_token="<|im_end|>", pad_token="<|endoftext|>",
            additional_special_tokens=["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
        # Synthetic native-template fixture; no CC-LLM args or Swift dependency.
        tok.chat_template = (
            "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}"
            "{% if enable_thinking is defined and not enable_thinking %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}{% endif %}")
        tok.save_pretrained(cls.model_path)
        config = Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=512,
            tie_word_embeddings=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        model = Qwen3ForCausalLM(config)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.model.embed_tokens.weight.fill_(0.1)
            model.model.norm.weight.fill_(1.)
            model.lm_head.weight[tok.eos_token_id].fill_(1.)
        model.generation_config.do_sample = True
        model.generation_config.temperature = 0.7
        model.generation_config.max_new_tokens = 11
        model.save_pretrained(cls.model_path)
        cls.cases = []
        for index, benchmark in enumerate(("gsm8k", "squadv2")):
            cls.cases.append({"id": f"{benchmark}/{index}", "kind": "generation", "benchmark": benchmark,
                "messages": [{"role": "user", "content": "Question A"}], "document": {}, "reference": "A",
                "generation": {"max_gen_toks": 4, "until": ["\n", "<|im_end|>", "<|endoftext|>"]}})
        cls.cases.append({"id": "clue_fixture/0", "kind": "label", "benchmark": "clue_fixture",
            "messages": [{"role": "user", "content": "Label A"}], "document": {}, "choices": ["A", "B"],
            "target": 0, "previous_base": {"choice_index": 0, "scores": [-1., -2.]}, "previous_shared": None})
        cls.snapshot = {p.name: p.read_bytes() for p in cls.model_path.iterdir() if p.is_file()}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setup_run(self):
        run = Path(tempfile.mkdtemp(dir=self.root))
        (run / "inputs").mkdir()
        (run / "inputs/cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in self.cases))
        args = SimpleNamespace(run=run, model=self.model_path, device="cpu")
        with patch("experiment.p0_02_official.worker.OFFICIAL_SHAPE",
                   {"model_type": "qwen3", "hidden_size": 16, "num_hidden_layers": 1}):
            prepare(args)
        write_json(run / "prepare/status.json", {"state": "complete"})
        return args

    def test_chatml_recovery_preserves_fewshot_and_rejects_guessing(self):
        text = "<|im_start|>user\nA<|im_end|>\n<|im_start|>assistant\nB<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n"
        messages = messages_from_chatml(text)
        self.assertEqual([m["content"] for m in messages], ["A", "B", "Q"])
        prompt, _ = render(self.tokenizer, messages)
        self.assertEqual(prompt.count("<|im_start|>user"), 2)
        self.assertTrue(prompt.endswith("<think>\n\n</think>\n\n"))
        with self.assertRaises(ValueError):
            messages_from_chatml("unstructured text")

    def test_real_harness_native_ids_stops_candidates_and_summary(self):
        from .run import summarize
        args = self.setup_run()
        for stage in ("A", "B"):
            args.stage, args.output = stage, args.run / stage
            args.output.mkdir()
            collect(args)
            write_json(args.output / "status.json", {"state": "complete"})
        result = summarize(args.run)
        self.assertTrue(result["all_collected"])
        self.assertTrue(all(p["same_input_ids"] and p["same_generated_ids"] for p in result["pairs"]))
        for stage in ("A", "B"):
            records = [json.loads(s) for s in (args.run / stage / "generations.jsonl").read_text().splitlines()]
            for record in records:
                self.assertTrue(record["effective_config_observed"])
                self.assertFalse(record["effective_generation_config"]["do_sample"])
                self.assertEqual(record["generated_ids"], [self.tokenizer.eos_token_id])
                self.assertTrue(any(s["criterion"] == "EosTokenCriteria" for s in record["stop_events"]))
        self.assertEqual(result["clue"]["clue_fixture"]["cases"], 1)
        self.assertEqual({p.name: p.read_bytes() for p in self.model_path.iterdir() if p.is_file()}, self.snapshot)

    def test_preflight_rejects_toy_as_official_and_base_eos(self):
        args = self.setup_run()
        with self.assertRaisesRegex(ValueError, "official"):
            prepare(args)
        other = self.root / "base-like-eos"
        shutil.copytree(self.model_path, other)
        config = json.loads((other / "config.json").read_text())
        config["eos_token_id"] = self.tokenizer.pad_token_id
        write_json(other / "config.json", config)
        args.model = other
        with patch("experiment.p0_02_official.worker.OFFICIAL_SHAPE", {"model_type": "qwen3"}):
            with self.assertRaisesRegex(ValueError, "EOS"):
                prepare(args)

    def test_metadata_change_is_rejected_before_forward(self):
        args = self.setup_run()
        metadata = json.loads((args.run / "model.json").read_text())
        metadata["metadata_sha256"]["config.json"] = "wrong"
        write_json(args.run / "model.json", metadata)
        args.stage, args.output = "B", args.run / "B"
        args.output.mkdir()
        with self.assertRaisesRegex(ValueError, "metadata changed"):
            collect(args)

    def test_summary_keeps_latest_failed_cells_and_archives(self):
        from .run import summarize
        args = self.setup_run()
        write_json(args.run / "A/status.json", {"state": "failed", "error": "fixture"})
        write_json(args.run / "B/status.json", {"state": "blocked"})
        result = summarize(args.run)
        self.assertFalse(result["all_collected"])
        self.assertEqual(result["cells"][1]["state"], "failed")
        self.assertTrue(args.run.with_suffix(".tar.gz").exists())

    def test_missing_model_cli_blocks_both_cells_and_archives(self):
        from .run import main
        folder = self.root / "missing-model-experiment"
        folder.mkdir()
        (folder / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in self.cases))
        with patch("experiment.p0_02_official.run.HERE", folder), \
             patch("sys.argv", ["official-reference", "--model", str(self.root / "absent"), "--device", "cpu"]):
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 1)
        run = folder / "runs/v0"
        report = json.loads((run / "summary.json").read_text())
        self.assertEqual([c["state"] for c in report["cells"]], ["failed", "blocked", "blocked"])
        self.assertTrue(run.with_suffix(".tar.gz").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
