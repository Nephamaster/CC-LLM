"""Source-only PLOME and ReaLiSe inference. SCOPE shares ReaLiSe's text decoder."""

import os
import sys
from pathlib import Path


def wordpiece_text(tokenizer, source_tokens, predictions):
    """Implement the authors' process_batch_item text output, including UNK and short tokens."""
    tokens = tokenizer.convert_ids_to_tokens(predictions[1:len(source_tokens) + 1])
    parts = []
    for src, pred in zip(source_tokens, tokens, strict=True):
        width = 1 if src == tokenizer.unk_token else len(src.removeprefix("##"))
        value = pred.removeprefix("##")
        if value == tokenizer.unk_token:
            value = "U"
        parts.append(value[:width].ljust(width, "x"))
    return "".join(parts)


def realise(config):
    """Run the ReaLiSe checkpoint distributed with its tokenizer and model class."""
    import torch
    from transformers import BertConfig

    path = Path(config["model"]).resolve()
    sys.path.insert(0, str(path))
    from csc_model import ReaLiseForCSC
    from csc_tokenizer import ReaLiSeTokenizer

    tok = ReaLiSeTokenizer.from_pretrained(path, local_files_only=True)
    cfg = BertConfig.from_pretrained(path, local_files_only=True)
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    model = ReaLiseForCSC(cfg)
    weights = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if any(not k.endswith((".position_ids", ".token_type_ids")) for k in missing + unexpected):
        raise ValueError(f"ReaLiSe weight mismatch: {missing}, {unexpected}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    @torch.inference_mode()
    def predict(rows):
        x = tok([r["src"] for r in rows], padding=True, truncation=False, return_tensors="pt")
        fields = {k: x[k].to(device) for k in ("input_ids", "attention_mask", "pho_idx")}
        logits = model(**fields, pho_lens=x["pho_lens"]).logits
        output = []
        for ids, size, pred in zip(x.input_ids.tolist(), x.attention_mask.sum(1).tolist(),
                                   logits.argmax(-1).tolist(), strict=True):
            src = tok.convert_ids_to_tokens(ids[1:size - 1])
            output.append(dict(text=wordpiece_text(tok, src, pred), input_ids=ids[:size], output_ids=pred[:size]))
        return output

    return predict


def plome(config):
    """Run the TensorFlow tagging checkpoint and decode its joint distribution."""
    import numpy as np
    import tensorflow.compat.v1 as tf

    root = Path(config["model"]).resolve()
    # The upstream feature reader resolves its auxiliary tables relative to the model root.
    os.chdir(root)
    sys.path.insert(0, str(root))
    from bert_tagging import BertTagging, DataProcessor
    from data_processor_tagging import InputExample

    tf.disable_v2_behavior()
    limit = config["max_sequence_length"]
    base = "datas/pretrained_plome"
    processor = DataProcessor(None, limit, base + "/vocab.txt", str(root), is_training=False)
    net = BertTagging(base + "/bert_config.json", len(processor.get_label_list()),
                      processor.PYID2SEQ, processor.SKID2SEQ, 32, limit, "all", keep_prob=0.9,
                      zi_py_matrix=processor.get_zi_py_matrix(), multi_task=True)
    fields = [tf.placeholder(tf.int32, [None, limit]) for _ in range(4)]
    fused = net.create_model(*fields, None, None, None, is_training=False)[-1]
    ids = tf.reshape(tf.argmax(fused, axis=-1), [-1, limit])
    session = tf.Session()
    tf.train.Saver().restore(session, "best.ckpt")

    def predict(rows):
        batch = []
        for row in rows:
            tokens = list(row["src"])
            # The processor requires labels, which are never fed to the inference graph.
            item = processor.convert_single_example(0, InputExample(tokens=tokens, labels=tokens))
            batch.append([item.input_ids, item.input_mask, item.segment_ids, item.stroke_ids])
        feed = dict(zip(fields, np.asarray(batch, dtype="int32").transpose(1, 0, 2), strict=True))
        outputs = []
        for row, values in zip(rows, session.run(ids, feed), strict=True):
            size = min(len(row["src"]), limit - 2)
            tokens = values[1:size + 1].tolist()
            labels = [processor.label_list[i] for i in tokens]
            outputs.append(dict(text="".join(labels), plome_labels=labels, output_ids=tokens,
                                truncated_input=size < len(row["src"])))
        return outputs

    return predict
