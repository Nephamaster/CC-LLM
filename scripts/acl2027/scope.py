"""SCOPE two-pass CIC using the authors' predict_step and WordPiece text rules."""

import sys
from pathlib import Path

from .encoders import wordpiece_text


def predictor(config):
    import torch

    root = Path(config["model"]).resolve()
    sys.path.insert(0, str(root))
    from transformers import BertConfig, BertTokenizer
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

    decoder = BertTokenizer.from_pretrained(base, local_files_only=True)
    de_ids = [tok.token_to_id(t) for t in ("地", "得")]

    def forward(ids, phon, valid):
        logits = model(ids, phon, attention_mask=ids.ne(0).long()).logits
        return logits.softmax(-1).argmax(-1) * valid

    def filter_de(predicted, previous):
        mask = predicted.eq(de_ids[0]) | predicted.eq(de_ids[1])
        return torch.where(mask, previous, predicted)

    def one(row):
        src = row["src"]
        enc = tok.encode(src)
        ids = torch.tensor([enc.ids], device=device)
        phon = torch.tensor([converter.convert_sentence_to_pinyin_ids(src, enc)], device=device)
        valid = ids.ne(0) & ids.ne(101) & ids.ne(102)
        sighan13 = row["subset"] == "rSIGHAN13"
        first = forward(ids, phon, valid)
        if sighan13:
            first = filter_de(first, ids)
        changed = first.ne(ids) & valid
        near = changed.clone()
        near[:, 1:] |= changed[:, :-1]
        near[:, :-1] |= changed[:, 1:]
        # The upstream CIC step re-encodes a single unpadded sentence, and retains
        # pass-one pinyin if retokenization changed the number of positions.
        revised = ids.clone()
        revised[:, 1:-1] = first[:, 1:-1]
        text = tok.decode(revised[0, 1:-1].tolist()).replace(" ", "")
        new_py = converter.convert_sentence_to_pinyin_ids(text, tok.encode(text))
        if len(new_py) == ids.shape[1]:
            phon = torch.tensor([new_py], device=device)
        second = forward(revised, phon, valid)
        result = torch.where(near & valid, second, first)
        # In upstream predict_step the loop exits before its last filter when
        # the last content position did not change.
        if sighan13 and result[0, -2] != revised[0, -2]:
            result = filter_de(result, revised)
        output_ids = result[0].tolist()
        return dict(text=wordpiece_text(decoder, enc.tokens[1:-1], output_ids),
                    input_ids=enc.ids, first_ids=first[0].tolist(), output_ids=output_ids)

    @torch.inference_mode()
    def predict(rows):
        return [one(row) for row in rows]

    return predict
