"""Read-only artifact resolution for the fixed INS checkpoints."""
import json
from pathlib import Path
import re

from experiment.p0_01_generation.records import append_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODELS = {
    'base': 'outputs/train/Qwen3-1.7B-Base-INS/benchmark-checkpoint-1641',
    'shared': 'outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/benchmark-checkpoint-1000',
}
MARKERS = ('魔龙令牌', '𫟦')


def rows(path):
    with Path(path).open(encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                yield number, json.loads(line)


def relocate(value):
    path = Path(value)
    if path.exists():
        return path.resolve()
    for index, part in enumerate(path.parts):
        if part in ('outputs', 'models', 'data', 'scripts'):
            candidate = ROOT.joinpath(*path.parts[index:])
            if candidate.exists():
                return candidate.resolve()
    return path


def training_args(model, explicit=None):
    if explicit:
        path = relocate(explicit)
        if not path.is_file():
            raise FileNotFoundError(f'explicit training args unavailable: {path}')
        return path, 'explicit'
    number = re.search(r'checkpoint-(\d+)$', Path(model).name)
    if not number:
        raise ValueError('cannot identify the original adapter step; pass --training-args')
    candidates = []
    for checkpoint in (Path(model).parent/'adapters').glob(f'*/checkpoint-{number[1]}'):
        path = checkpoint/'args.json'
        if not path.exists():
            path = checkpoint.parent/'args.json'
        if path.is_file():
            candidates.append(path.resolve())
    if len(candidates) != 1:
        raise ValueError(f'original training args need a unique matching adapter: {candidates}; pass --training-args')
    return candidates[0], 'unique matching adapter step; merge provenance not independently verified'


def selected_args(path):
    value = json.loads(Path(path).read_text())
    keys = ('model', 'model_type', 'template', 'use_chat_template', 'max_length', 'truncation_strategy',
            'dataset', 'val_dataset', 'cached_dataset', 'cached_val_dataset', 'loss_scale',
            'is_binary_loss_scale', 'padding_side', 'enable_thinking', 'add_non_thinking_prefix',
            'disable_ignore_empty_think',
            'packing', 'padding_free', 'per_device_train_batch_size', 'swift_version', 'external_plugins')
    return {key: value.get(key) for key in keys}


def template_from(model, args_path, *, train=False):
    from swift.model import get_model_processor
    from swift.utils import import_external_file
    from scripts.evaluation.inference import training_contract, training_template

    contract = training_contract(Path(args_path).parent)
    for plugin in contract['external_plugins']:
        import_external_file(plugin)
    _, processor = get_model_processor(str(model), model_type=contract['model_type'], load_model=False,
                                       download_model=False)
    saved = selected_args(args_path)
    strategy = saved['truncation_strategy'] or 'raise'
    template = training_template(processor, contract, saved['max_length'] or 4096, strategy)
    template.set_mode('train' if train else 'transformers')
    return template, contract
