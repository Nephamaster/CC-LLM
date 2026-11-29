"""Portable Jinja parity with the resolved Swift template, without model weights."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.train.instruction.template_export import build_jinja, compare_case, export_template, fixed_cases, validate


class TemplateExportTests(unittest.TestCase):
    def setUp(self):
        from transformers import PreTrainedTokenizerFast, Qwen3Config
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from swift.model import get_model_processor
        from swift.template import get_template
        from scripts.train.downstream import plugin  # noqa: F401

        self.temp = tempfile.TemporaryDirectory(prefix="cc-jinja-export-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base, self.adapter = self.root / "base", self.root / "adapter"
        self.base.mkdir()
        self.adapter.mkdir()
        tokens = ["[UNK]", "[PAD]", "<|endoftext|>", "<|im_start|>", "<|im_end|>",
                  "user", "assistant", "system", "A", "B"]
        backend = Tokenizer(WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="[UNK]"))
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
            eos_token="<|endoftext|>", additional_special_tokens=["<|im_start|>", "<|im_end|>"])
        tokenizer.chat_template = "inherited <think>\n\n</think>\n\n"
        tokenizer.save_pretrained(self.base)
        Qwen3Config(vocab_size=len(tokens), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=8).save_pretrained(self.base)
        self.args = {"template": "cc_llm_instruction", "use_chat_template": True,
                     "enable_thinking": False, "add_non_thinking_prefix": False, "template_backend": "swift",
                     "model_type": "qwen3", "max_length": 2048, "loss_scale": "default"}
        self.write_args()
        self.dev = self.root / "dev.jsonl"
        self.messages = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}]
        self.dev.write_text(json.dumps({"messages": self.messages}) + "\n")
        _, self.processor = get_model_processor(str(self.base), model_type="qwen3", load_model=False,
                                                download_model=False)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.template = get_template(self.processor, template_type="cc_llm_instruction", enable_thinking=False,
                                     add_non_thinking_prefix=False, max_length=2048)
        self.source_files = {p.name: p.read_bytes() for p in self.base.iterdir()}

    def write_args(self):
        (self.adapter / "args.json").write_text(json.dumps(self.args))

    def test_save_reload_parity_and_source_unchanged(self):
        from transformers import AutoTokenizer

        destination = self.root / "published/merged"
        report = export_template(self.processor, self.base, self.adapter, self.dev, destination)
        self.assertTrue(report["passed"])
        self.assertTrue((destination / "chat_template.jinja").is_file())
        loaded = AutoTokenizer.from_pretrained(destination)
        for name, messages in fixed_cases():
            with self.subTest(name=name):
                compared = compare_case(loaded, self.template, messages)
                self.assertTrue(compared["full_text_equal"])
                self.assertTrue(all(p["ids_equal"] for p in compared["prompts"]))
        prompt = loaded.apply_chat_template(self.messages[:1], tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        self.assertNotIn("<think>", prompt)
        self.assertEqual({p.name: p.read_bytes() for p in self.base.iterdir()}, self.source_files)
        self.assertEqual(self.tokenizer.chat_template, "inherited <think>\n\n</think>\n\n")

    def test_default_system_is_embedded_and_explicit_empty_suppresses_it(self):
        from transformers import AutoTokenizer

        system_file = self.root / "system.txt"
        system_file.write_text('固定系统 "quotes"\n保留空白。 ')
        self.args["system"] = str(system_file)
        self.write_args()
        destination = self.root / "default/merged"
        export_template(self.processor, self.base, self.adapter, self.dev, destination)
        system_file.unlink()
        loaded = AutoTokenizer.from_pretrained(destination)
        prompt = loaded.apply_chat_template(self.messages[:1], tokenize=False, add_generation_prompt=True)
        self.assertIn('固定系统 "quotes"\n保留空白。 ', prompt)
        empty = [{"role": "system", "content": ""}] + self.messages[:1]
        self.assertNotIn("<|im_start|>system", loaded.apply_chat_template(empty, tokenize=False, add_generation_prompt=True))

    def test_preserve_whitespace_and_literal_think_content(self):
        self.tokenizer.chat_template = build_jinja(self.template)
        messages = [{"role": "user", "content": "\n user \n"},
                    {"role": "assistant", "content": "\n<think>literal</think>\n answer \n"},
                    {"role": "user", "content": " next "}, {"role": "assistant", "content": " end "}]
        compared = compare_case(self.tokenizer, self.template, messages)
        self.assertTrue(compared["full_text_equal"])
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        self.assertIn("\n<think>literal</think>\n answer \n", text)

    def test_reject_changed_training_protocol_and_bad_export(self):
        changed = deepcopy(self.template)
        changed.response_prefix = "new prefix"
        with self.assertRaisesRegex(ValueError, "direct answers"):
            build_jinja(changed)
        self.assertEqual(self.template.response_prefix, None)
        destination = self.root / "broken/merged"
        with patch("scripts.train.instruction.template_export.build_jinja", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "differs"):
                export_template(self.processor, self.base, self.adapter, self.dev, destination)
        report = json.loads((destination.parent / "chat_template_check.json").read_text())
        self.assertFalse(report["passed"])
        self.assertIn("error", report)
        self.assertEqual(self.tokenizer.chat_template, "inherited <think>\n\n</think>\n\n")

    def test_no_silent_tool_or_multimodal_fallback(self):
        self.tokenizer.chat_template = build_jinja(self.template)
        with self.assertRaisesRegex(Exception, "tool schemas"):
            self.tokenizer.apply_chat_template(self.messages[:1], tokenize=False, tools=[{"name": "untrained"}])
        with self.assertRaisesRegex(Exception, "plain text"):
            self.tokenizer.apply_chat_template([{"role": "user", "content": [{"type": "image"}]}], tokenize=False)

    def test_dev_boundary_id_mismatch_is_rejected_without_stripping_text(self):
        from tokenizers import Tokenizer, decoders
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from transformers import PreTrainedTokenizerFast
        from swift.template import get_template

        tokens = ["[UNK]", "<|endoftext|>", "<|im_start|>", "<|im_end|>"] + sorted(ByteLevel.alphabet())
        tokens.append("ĊĊ")  # A real BPE merge for two adjacent newlines.
        backend = Tokenizer(BPE({t: i for i, t in enumerate(tokens)}, merges=[("Ċ", "Ċ")], unk_token="[UNK]"))
        backend.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="<|endoftext|>",
            additional_special_tokens=["<|im_start|>", "<|im_end|>"])
        tokenizer.model_meta, tokenizer.model_info = self.processor.model_meta, self.processor.model_info
        template = get_template(tokenizer, template_type="cc_llm_instruction", enable_thinking=False,
                                add_non_thinking_prefix=False, max_length=2048)
        tokenizer.chat_template = build_jinja(template)
        messages = [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "\n答案"},
                    {"role": "user", "content": "继续"}, {"role": "assistant", "content": "回答"}]
        compared = compare_case(tokenizer, template, messages)
        self.assertTrue(compared["full_text_equal"])
        self.assertFalse(compared["prompts"][1]["ids_equal"])
        self.dev.write_text(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
        with self.assertRaisesRegex(ValueError, "differs"):
            validate(tokenizer, template, self.dev)


if __name__ == "__main__":
    unittest.main(verbosity=2)
