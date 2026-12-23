"""External models use their own prompts. Never pass gold targets to model APIs."""

import os
import re
import sys
from pathlib import Path


def final_answer(text):
    """CSRP wraps its explanation in a think block. Keep malformed outputs in the denominator."""
    if "</think>" in text:
        answer = text.rsplit("</think>", 1)[1].strip()
        return answer, not answer or "<think>" in answer
    if "<think>" in text:
        return "", True
    return text, not text.strip()


def predictor(config):
    kind = config["engine"]
    if kind == "relm":
        if config.get("relm_architecture") == "AutoCSCReLM":
            from .relm import autocsc_predictor

            return autocsc_predictor(config)
        return relm(config)
    if kind == "api":
        return api(config)
    if kind == "realise":
        return realise(config)
    if kind == "scope":
        from .scope import predictor as scope_predictor

        return scope_predictor(config)
    if kind == "c2ec":
        import torch
        from lmcsc import LMCorrector

        corrector = LMCorrector(
            model=config["model"],
            prompted_model=config["model"],
            config_path=os.environ["C2EC_CONFIG"],
            torch_dtype=torch.bfloat16,
        )
        return lambda rows: [dict(text=corrector(r["src"])[0][0]) for r in rows]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        AutoModelForCausalLM.from_pretrained(
            config["model"],
            local_files_only=True,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        )
        .to(device)
        .eval()
    )
    if config.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, config["adapter"]).eval()
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos

    def render(row):
        if kind == "cllm":
            return "任务: 纠错文本\n输入: " + row["src"] + "\n输出: "
        if kind == "csrp":
            # twnlp/ChineseErrorCorrector4-4B model card, professional instruction example.
            prompt = (
                "假如你是一名专业的纠错专家，请分析输入句子的语法错误类型和修改原因，"
                "并只输出纠正后的语句，错误类型如下：错别字、词语搭配错误、词性错误、"
                "语序错误、成分残缺、成分赘余、关联词使用错误、指代不明、语义逻辑不通、无误。"
            )
            messages = [dict(role="system", content=prompt), dict(role="user", content=row["src"])]
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    @torch.inference_mode()
    def predict(rows):
        prompts = [render(r) for r in rows]
        x = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        generated = model.generate(
            **x,
            use_cache=True,
            max_new_tokens=config["tokens"],
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos,
            repetition_penalty=1.1 if kind == "csrp" else 1.0,
        )
        results = []
        for prompt, ids in zip(prompts, generated[:, x.input_ids.shape[1] :].tolist()):
            end = next((i for i, v in enumerate(ids) if v in eos), None)
            text = tokenizer.decode(ids[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            answer, err = final_answer(text) if kind == "csrp" else (text, False)
            results.append(
                dict(
                    text=answer,
                    raw_response=text,
                    rendered_prompt=prompt,
                    parse_error=err,
                    generation_tokens=len(ids) if end is None else end + 1,
                    finish_reason="length" if end is None else "stop",
                )
            )
        return results

    return predict


def realise(config):
    """ReaLiSe standard model. Character-aligned adaptation of upstream src/test.py."""
    import torch

    repo = Path(os.environ["REALISE_REPO"]).resolve()
    sys.path[:0] = [str(repo / "src"), str(repo)]
    os.chdir(repo)
    from transformers import BertTokenizer
    from utils import Pinyin2

    from models import SpellBertPho2ResArch3

    tok = BertTokenizer.from_pretrained(config["model"])
    model = SpellBertPho2ResArch3.from_pretrained(config["model"]).cuda().eval()
    convert = Pinyin2()

    @torch.no_grad()
    def predict(rows):
        # Preserve spaces, punctuation and non-Hanzi. Chunk long sentences, never cut off a suffix.
        output = [list(r["src"]) for r in rows]
        chunks = [
            (i, start, list(r["src"][start : start + 126]))
            for i, r in enumerate(rows)
            for start in range(0, len(r["src"]), 126)
        ]
        for start in range(0, len(chunks), config["batch"]):
            group = chunks[start : start + config["batch"]]
            tokens = [
                [tok.cls_token_id] + tok.convert_tokens_to_ids(s) + [tok.sep_token_id] for _, _, s in group
            ]
            ids = torch.tensor([v + [0] * (128 - len(v)) for v in tokens])
            phon, lengths = convert.convert(tok.convert_ids_to_tokens(ids.flatten().tolist()))
            masks = ids.ne(0).long()
            loss = masks.clone()
            loss[:, 0] = 0
            for i, v in enumerate(tokens):
                loss[i, len(v) - 1] = 0
            batch = dict(
                src_idx=ids.cuda(),
                masks=masks.cuda(),
                loss_masks=loss.cuda(),
                pho_idx=phon.cuda(),
                pho_lens=lengths,
            )
            best = model(batch)[0].argmax(-1).tolist()
            for (i, offset, chars), pred in zip(group, best):
                for j, token in enumerate(tok.convert_ids_to_tokens(pred[1 : 1 + len(chars)])):
                    if re.fullmatch("[\u3400-\u9fff]", chars[j]) and re.fullmatch("[\u3400-\u9fff]", token):
                        output[i][offset + j] = token
        return [dict(text="".join(chars)) for chars in output]

    return predict


def api(config):
    import json
    from urllib.request import Request, urlopen

    if os.getenv("ALLOW_PAID_CSC") != "yes" or not config["api_url"].startswith("https://"):
        raise ValueError("explicit approval and HTTPS chat completions endpoint required")
    key = os.environ["CSC_API_KEY"]

    def predict(rows):
        if len(rows) != 1:
            raise ValueError("API requires --batch 1 for per-request recovery")
        request = Request(
            config["api_url"],
            method="POST",
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            data=json.dumps(
                dict(
                    model=config["api_model"],
                    messages=rows[0]["messages"],
                    temperature=0,
                    max_completion_tokens=config["tokens"],
                )
            ).encode(),
        )
        with urlopen(request, timeout=180) as r:
            response = json.load(r)
        item = response["choices"][0]
        return [
            dict(
                text=item["message"]["content"],
                finish_reason=item.get("finish_reason"),
                usage=response.get("usage"),
                resolved_model=response.get("model"),
                created=response.get("created"),
            )
        ]

    return predict


def relm(config):
    """ReLM PTuningWrapper state dict. One mask per character, no reference labels."""
    import torch
    from transformers import AutoTokenizer, BertForMaskedLM

    sys.path.insert(0, os.environ["RELM_REPO"])
    from run_relm import PTuningWrapper

    tok = AutoTokenizer.from_pretrained(config["model"], local_files_only=True)
    n = int(os.getenv("RELM_PROMPT_LENGTH", "3"))
    use_prompt = os.getenv("RELM_APPLY_PROMPT", "false").lower() == "true"
    model = PTuningWrapper(BertForMaskedLM.from_pretrained(config["model"], local_files_only=True), n)
    model.load_state_dict(torch.load(os.environ["RELM_STATE"], map_location="cpu", weights_only=True))
    model.cuda().eval()

    @torch.no_grad()
    def predict(rows):
        output = [list(r["src"]) for r in rows]
        size = (model.model.config.max_position_embeddings - 2) // 2 - n
        chunks = [
            (i, j, list(r["src"][j : j + size]))
            for i, r in enumerate(rows)
            for j in range(0, len(r["src"]), size)
        ]
        for start in range(0, len(chunks), config["batch"]):
            group = chunks[start : start + config["batch"]]
            width = max(len(chars) for _, _, chars in group) * 2 + 2 * n + 2
            ids = []
            flags = []
            for _, _, chars in group:
                seq = (
                    [tok.cls_token_id] * (n + 1)
                    + tok.convert_tokens_to_ids(chars)
                    + [tok.sep_token_id] * n
                    + [tok.mask_token_id] * len(chars)
                    + [tok.sep_token_id]
                )
                ids.append(seq + [tok.pad_token_id] * (width - len(seq)))
                flags.append(
                    [0] + [1] * n + [0] * len(chars) + [1] * n + [0] * (width - 1 - 2 * n - len(chars))
                )
            tokens = torch.tensor(ids, device="cuda")
            output_ids = model(
                input_ids=tokens,
                attention_mask=tokens.ne(tok.pad_token_id).long(),
                prompt_mask=torch.tensor(flags, device="cuda"),
                apply_prompt=use_prompt,
            ).logits.argmax(-1)
            for (i, j, chars), pred in zip(group, output_ids.tolist()):
                k = 1 + 2 * n + len(chars)
                for pos, token in enumerate(tok.convert_ids_to_tokens(pred[k : k + len(chars)])):
                    if len(token) == 1:
                        output[i][j + pos] = token
        return [dict(text="".join(s)) for s in output]

    return predict
