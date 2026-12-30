"""ReLM rephrasing. Mask counts are obtained from the input alone."""

from pathlib import Path


MAX_LENGTH = 128
SOURCE_LIMIT = MAX_LENGTH // 2 - 2


def autocsc_predictor(config):
    import torch
    from transformers import BertForMaskedLM, BertTokenizerFast

    path = Path(config["model"])
    tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), add_prefix_space=True, do_lower_case=False)
    model, info = BertForMaskedLM.from_pretrained(path, local_files_only=True, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"AutoCSCReLM loading failed: {info}")
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError("ReLM tokenizer and embedding sizes differ")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    @torch.inference_mode()
    def predict(rows):
        sequences, masks, lengths = [], [], []
        for row in rows:
            source = tokenizer(list(row["src"]), is_split_into_words=True,
                               add_special_tokens=False, truncation=False).input_ids
            lengths.append(len(source))
            # LEMON DataProcessorForRephrasing truncates before removing token 6.
            tokens = [v for v in source[:SOURCE_LIMIT] if v != 6]
            ids = [tokenizer.cls_token_id, *tokens, tokenizer.sep_token_id]
            ids.extend([tokenizer.mask_token_id] * len(tokens))
            ids.append(tokenizer.sep_token_id)
            pad = MAX_LENGTH - len(ids)
            sequences.append(ids + [tokenizer.pad_token_id] * pad)
            masks.append([1] * len(ids) + [0] * pad)
        inputs = torch.tensor(sequences, device=device)
        logits = model(input_ids=inputs, attention_mask=torch.tensor(masks, device=device)).logits
        result = []
        for x, y, length in zip(inputs, logits.softmax(-1).argmax(-1), lengths, strict=True):
            pred = y[x == tokenizer.mask_token_id].tolist()
            text = "".join(tokenizer.convert_ids_to_tokens(pred, skip_special_tokens=True))
            result.append(dict(text=text, output_ids=pred, truncated_input=length > SOURCE_LIMIT))
        return result

    return predict
