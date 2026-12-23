"""SCOPE two-pass CIC inference with character offsets from the original tokenization."""

from pathlib import Path
import sys


def restore(source, encoded, predicted, tokenizer):
    """Write changes only. WordPiece decoding may lowercase even an unchanged token."""
    text = list(source)
    for (start, end), original, token in zip(encoded.offsets, encoded.ids, predicted, strict=True):
        if start >= end or token == original:
            continue
        # Keep the existing SCOPE rendering for tokens the model actually replaced.
        value = tokenizer.id_to_token(token).removeprefix("##")
        if value == "[UNK]":
            value = "U"
        text[start:end] = value[:end-start].ljust(end-start, "x")
    return "".join(text)


def predictor(config):
    import torch

    root = Path(config["model"]).resolve()
    sys.path.insert(0, str(root))
    from transformers import BertConfig
    from models.modeling_multitask import Dynamic_GlyceBertForMultiTask
    from datasets.chinese_bert_dataset import ChineseBertDataset

    base = str(root / "FPT")
    cfg = BertConfig.from_pretrained(base, local_files_only=True)
    cfg._attn_implementation = "eager"
    cfg.name_or_path = base
    model = Dynamic_GlyceBertForMultiTask(cfg)
    ckpt = torch.load(root / "scope.ckpt", map_location="cpu", weights_only=True)
    state = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if any(not k.endswith((".position_ids", ".token_type_ids")) for k in missing + unexpected):
        raise ValueError(f"SCOPE weight mismatch: {missing}, {unexpected}")
    print("SCOPE epoch", ckpt.get("epoch"), flush=True)
    del state, ckpt
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    converter = ChineseBertDataset(None, base)
    tok = converter.tokenizer

    def encode(text):
        enc = tok.encode(text)
        return enc, converter.convert_sentence_to_pinyin_ids(text, enc)

    def forward(ids, phon):
        logits = model(ids, phon, attention_mask=ids.ne(0).long()).logits
        return logits.softmax(-1).argmax(-1)

    @torch.inference_mode()
    def predict(rows):
        encs, pys = zip(*(encode(r["src"]) for r in rows))
        width = max(len(e.ids) for e in encs)
        if width > cfg.max_position_embeddings:
            raise ValueError("SCOPE input exceeds the position embedding range")
        ids = torch.tensor([e.ids + [0] * (width - len(e.ids)) for e in encs], device=device)
        phon = torch.tensor([v + [[0]*8] * (width - len(v)) for v in pys], device=device)
        valid = ids.ne(0) & ids.ne(101) & ids.ne(102)
        first = torch.where(valid, forward(ids, phon), ids)
        new_phon, aligned = [], []
        for e, values, source_phon in zip(encs, first.tolist(), pys, strict=True):
            tmp = "".join(tok.decode(values[1:len(e.ids)-1]).split())
            _, nxt = encode(tmp)
            aligned.append(len(nxt) == len(e.ids))
            if not aligned[-1]:
                nxt = source_phon
            new_phon.append(nxt + [[0]*8] * (width - len(nxt)))
        second = forward(first, torch.tensor(new_phon, device=device))
        changed = first.ne(ids) & valid
        near = changed.clone()
        near[:, 1:] |= changed[:, :-1]
        near[:, :-1] |= changed[:, 1:]
        revise = near & valid & second.ne(first) & torch.tensor(aligned, device=device)[:, None]
        result = torch.where(revise, torch.where(changed, ids, second), first)
        outputs = []
        for row, enc, padded in zip(rows, encs, result.tolist(), strict=True):
            tokens = padded[:len(enc.ids)]
            answer = dict(text=restore(row["src"], enc, tokens, tok))
            if config.get("audit_offsets"):
                answer.update(input_ids=enc.ids, output_ids=tokens, offsets=enc.offsets,
                              tokens=[tok.id_to_token(x) for x in tokens])
            outputs.append(answer)
        return outputs

    return predict
