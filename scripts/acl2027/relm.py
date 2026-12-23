"""Source-only adapter for the published AutoCSCReLM masked language model."""

from pathlib import Path


# Local protocol for ClaudeLiu/relm-m0.3-base. [CLS] X [SEP] [MASK]*len(X) [SEP].
# 62 source tokens keep the entire rephrasing input inside 128 positions.
SOURCE_LIMIT = (128 - 3) // 2


def autocsc_predictor(config):
    import torch
    from transformers import BertForMaskedLM, BertTokenizerFast

    path = Path(config["model"])
    tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True)
    model, info = BertForMaskedLM.from_pretrained(path, local_files_only=True, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"AutoCSCReLM loading failed: {info}")
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError("ReLM tokenizer and embedding sizes differ")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    @torch.inference_mode()
    def predict(rows):
        outputs = [list(row["src"]) for row in rows]
        chunks = []
        counts = [0] * len(rows)
        for i, chars in enumerate(outputs):
            if not chars:
                continue
            encoded = tokenizer(chars, is_split_into_words=True, add_special_tokens=False, truncation=False)
            # Follow the author's filtering of token 6. Keep original offsets, including spaces.
            tokens = [(pos, tid) for pos, tid in zip(encoded.word_ids(), encoded.input_ids, strict=True)
                      if pos is not None and tid != 6]
            for start in range(0, len(tokens), SOURCE_LIMIT):
                chunks.append((i, tokens[start:start + SOURCE_LIMIT]))
                counts[i] += 1

        for start in range(0, len(chunks), config["batch"]):
            group = chunks[start:start + config["batch"]]
            sequences = []
            for _, tokens in group:
                sequences.append([tokenizer.cls_token_id] + [tid for _, tid in tokens]
                                 + [tokenizer.sep_token_id] + [tokenizer.mask_token_id] * len(tokens)
                                 + [tokenizer.sep_token_id])
            width = max(map(len, sequences))
            inputs = torch.tensor([s + [tokenizer.pad_token_id] * (width - len(s)) for s in sequences],
                                  device=device)
            logits = model(input_ids=inputs, attention_mask=inputs.ne(tokenizer.pad_token_id).long()).logits
            predictions = logits.argmax(-1).tolist()
            for (i, tokens), ids in zip(group, predictions, strict=True):
                offset = len(tokens) + 2
                for (pos, source_id), tid in zip(tokens, ids[offset:offset + len(tokens)], strict=True):
                    if tid != source_id:
                        text = tokenizer.convert_ids_to_tokens(tid)
                        if len(text) == 1:
                            outputs[i][pos] = text
        return [dict(text="".join(chars), chunk_count=count)
                for chars, count in zip(outputs, counts, strict=True)]

    return predict
