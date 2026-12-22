"""Export the resolved direct-answer Swift protocol as portable HF Jinja."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from scripts.evaluation.common import write_json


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
    # Swift versions may keep a ChatML boundary between adjacent user turns.
    from swift.template.template_inputs import StdTemplateInputs

    sample = StdTemplateInputs.from_dict({"messages": [{"role": "user", "content": "A"},
                                                       {"role": "user", "content": "B"}]})
    template._swift_prepare_inputs(sample)
    merged = sample.messages[0]["content"]
    if not (len(sample.messages) == 1 and merged.startswith("A") and merged.endswith("B")):
        raise ValueError("Unsupported consecutive user message format")
    header += "{%- set user_separator = " + json.dumps(merged[1:-1], ensure_ascii=False) + " -%}\n"
    return header + Path(__file__).with_name("chat_template.jinja").read_text()


def swift_text(template, messages):
    from swift.template.template_inputs import StdTemplateInputs

    inputs = StdTemplateInputs.from_dict({"messages": deepcopy(messages)})
    template._swift_prepare_inputs(inputs)
    contexts, _, _ = template._swift_encode(inputs)
    # Adjacent assistant messages are represented by a list of text spans.
    return "".join(context if isinstance(context, str) else "".join(context) for context in contexts)


def compare_case(tokenizer, template, messages):
    training, inference = deepcopy(template), deepcopy(template)
    training.set_mode("train")
    inference.set_mode("transformers")
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    native = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=False)
    encoded = training.encode({"messages": deepcopy(messages)})["input_ids"]
    prompts = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or not index or messages[index - 1]["role"] != "user":
            continue
        history = messages[:index]
        actual = tokenizer.apply_chat_template(history, tokenize=True, return_dict=False,
                                               add_generation_prompt=True, enable_thinking=False)
        expected = inference.encode({"messages": deepcopy(history)})["input_ids"]
        text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        prompts.append({"assistant_index": index, "ids_equal": actual == expected,
                        "text_equal": text == swift_text(inference, history), "tokens": len(expected)})
    return {"full_text_equal": full_text == swift_text(training, messages),
            "training_input_ids_equal": native == encoded, "training_tokens": len(encoded), "prompts": prompts}


def fixed_cases():
    def pair(user, assistant):
        return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]

    return [
        ("single", pair("你好", "你好！")),
        ("system", [{"role": "system", "content": " 简洁回答。\n"}] + pair("1+1=?", "2")),
        ("empty_system", [{"role": "system", "content": ""}] + pair("A", "B")),
        ("multiturn", pair("第一问", "  第一答  ") + pair("第二问\n含代码", "第二答\n")),
        ("content", pair("代码\n```x```\n𫟦", "<think>原文</think>\n保留原文")),
        ("merged_users", [{"role": "user", "content": "A"}] + pair("B", "答案")),
        ("merged_assistants", pair("问题", "A") + [{"role": "assistant", "content": "B"}]),
    ]


def validate(tokenizer, template, dev):
    from scripts.train.downstream.dev_check import fixed_samples

    checks = []
    for name, messages in fixed_cases():
        checks.append({"case": name, **compare_case(tokenizer, template, messages)})
    for row in fixed_samples(dev, "instruction", 10):
        checks.append({"case": f"dev/{row['index']}", **compare_case(tokenizer, template, row["messages"])})
    if not all(row["full_text_equal"] and all(p["text_equal"] and p["ids_equal"] for p in row["prompts"])
               for row in checks):
        raise ValueError(f"exported Jinja differs from the saved Swift conversation protocol: {checks}")
    # Whole-string HF tokenization cannot reproduce every Swift loss-boundary
    # split. Keep this known edge visible; never strip the user's whitespace.
    boundary = [{"role": "user", "content": "问题"}, {"role": "assistant", "content": "\n答案"},
                {"role": "user", "content": "继续"}, {"role": "assistant", "content": "回答"}]
    edge = compare_case(tokenizer, template, boundary)
    if not edge["full_text_equal"] or not all(p["text_equal"] for p in edge["prompts"]):
        raise ValueError("Jinja changed whitespace at a known tokenization boundary")
    return {"passed": True, "checks": checks, "tokenization_boundary": edge,
            "gate_scope": "exact rendered text and all checked normal/Dev inference prompt IDs",
            "limitation": "HF whole-string tokenization can differ from Swift at assistant loss boundaries; no whitespace normalization or training change"}


def export_template(processor, base, adapter, dev, destination):
    from transformers import AutoTokenizer
    from scripts.evaluation.inference import training_contract, training_template
    from scripts.train.downstream import plugin  # noqa: F401 -- restore the same registered template

    source = training_contract(base, adapter)
    saved = json.loads(Path(source["args_path"]).read_text())
    template = training_template(processor, source, saved.get("max_length") or 4096)
    tokenizer = getattr(processor, "tokenizer", processor)
    original_template = tokenizer.chat_template
    report_path = Path(destination).parent / "chat_template_check.json"
    report = {"passed": False, "template": source["template"], "training_template_changed": False}
    write_json(report_path, report)
    try:
        tokenizer.chat_template = build_jinja(template)
        validate(tokenizer, template, dev)
        processor.save_pretrained(destination)
        loaded = AutoTokenizer.from_pretrained(destination, trust_remote_code=True, local_files_only=True)
        if loaded.get_vocab() != tokenizer.get_vocab() or loaded.chat_template != tokenizer.chat_template:
            raise ValueError("saved tokenizer vocabulary or Jinja differs after reload")
        report.update(validate(loaded, template, dev),
                      saved_jinja=str(Path(destination) / "chat_template.jinja"))
        write_json(report_path, report)
        return report
    except Exception as error:
        report["passed"] = False
        report["error"] = str(error)
        write_json(report_path, report)
        raise
    finally:
        tokenizer.chat_template = original_template
