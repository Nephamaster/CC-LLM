"""Export the resolved direct-answer Swift protocol as portable HF Jinja."""
from __future__ import annotations

import json
from pathlib import Path


def build_jinja(template):
    meta = template.template_meta
    expected = {"prefix": [], "prompt": ['<|im_start|>user\n{{QUERY}}<|im_end|>\n<|im_start|>assistant\n'],
                "system_prefix": ['<|im_start|>system\n{{SYSTEM}}<|im_end|>\n'],
                "chat_sep": ['<|im_end|>\n'], "suffix": ['<|im_end|>\n']}
    if meta.template_type != "cc_llm_instruction" or template.template_backend != "swift":
        raise ValueError("Jinja export requires the saved cc_llm_instruction Swift protocol")
    if any(getattr(meta, key) != value for key, value in expected.items()) or meta.auto_add_bos or meta.is_thinking:
        raise ValueError("unsupported changed General-SFT template structure; do not guess a Jinja")
    if template.enable_thinking or template._get_response_prefix() or not template._get_preserve_thinking():
        raise ValueError("Jinja export requires direct answers with preserved message content")
    if meta.default_system is not None and not isinstance(meta.default_system, str):
        raise ValueError("General-SFT default system must resolve to text")
    if not all(isinstance(stop, str) for stop in meta.stop_words):
        raise ValueError("unsupported non-text General-SFT stop words")
    system = "none" if meta.default_system is None else json.dumps(meta.default_system, ensure_ascii=False)
    header = "{%- set training_system = " + system + " -%}\n"
    header += "{%- set training_stops = " + json.dumps(meta.stop_words, ensure_ascii=False) + " -%}\n"
    return header + Path(__file__).with_name("chat_template.jinja").read_text()


def export_template(processor, base, adapter, destination):
    from scripts.evaluation.inference import training_contract, training_template
    from scripts.train.downstream import plugin  # noqa: F401 -- restore the same registered template

    source = training_contract(base, adapter)
    saved = json.loads(Path(source["args_path"]).read_text())
    template = training_template(processor, source, saved.get("max_length") or 4096)
    tokenizer = getattr(processor, "tokenizer", processor)
    original_template = tokenizer.chat_template
    try:
        tokenizer.chat_template = build_jinja(template)
        processor.save_pretrained(destination)
    finally:
        tokenizer.chat_template = original_template
