"""Readable Fuxi run identity; no model/code hashing or dependency locks."""
import json
from pathlib import Path

from ..generation import FUXI_BUDGET

GENERATION_VERSION = "fuxi-hf-uniform2048-v1"


def model_identity(path):
    if path is None:
        return None
    path = Path(path).resolve()
    files = []
    for item in sorted(path.iterdir()):
        if item.is_file() and item.suffix in {".json", ".safetensors", ".bin", ".model", ".jinja"}:
            stat = item.stat()
            files.append({"name": item.name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    config = {}
    for name in ("config.json", "adapter_config.json", "tokenizer_config.json", "special_tokens_map.json"):
        item = path / name
        if item.is_file():
            config[name] = json.loads(item.read_text())
    return {"path": str(path), "files": files, "config": config}


def generation_identity(model, adapter, contract, batch_size, pgca_enabled):
    return {"version": GENERATION_VERSION, "max_new_tokens": FUXI_BUDGET,
            "model": model_identity(model), "adapter": model_identity(adapter), "template": contract,
            "batch_size": batch_size, "pgca_enabled_env": pgca_enabled}


def validate_prediction_input(expected, actual):
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Fuxi input/prompt/reference changed: {expected['id']}; use a new run")
