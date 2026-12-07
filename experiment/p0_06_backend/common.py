"""Frozen five-case contracts, model identity and next-token distributions."""
import hashlib
import json
from pathlib import Path

from experiment.p0_01_generation.records import append_jsonl, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASE_SHA256 = '2cc4c1ed13760807aff8e4b4353b0f19d06c9ef7a941d4945a48c022b1a747ef'
BASE_SHAPE = {'model_type': 'qwen3', 'hidden_size': 2048, 'num_hidden_layers': 28,
              'vocab_size': 151936, 'eos_token_id': 151643}
CASE_IDS = ('gsm8k/19', 'cmrc2018/1', 'squadv2/0', 'squadv2/3', 'squadv2/6')
MODES = ('full_cache_off', 'full_cache_on', 'incremental_cache')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []


def cases(run):
    path = run / 'inputs/cases.jsonl'
    if digest(path) != CASE_SHA256:
        raise ValueError('frozen P0-06 cases changed; do not silently rebuild them')
    result = rows(path)
    if tuple(c['case_id'] for c in result) != CASE_IDS:
        raise ValueError('exactly the five accepted divergence cases are required')
    for c in result:
        prompt, continuation = c['prompt_ids'], c['common_generated_prefix_ids']
        if not prompt or not continuation or c['divergence_position_zero_based'] != len(continuation):
            raise ValueError('invalid frozen prompt/common-prefix boundary')
        if c['teacher_forced_prefix_ids'] != prompt + continuation or len(prompt + continuation) + 1 > 8192:
            raise ValueError('teacher-forcing context differs or would require truncation')
        for name, key in (('hf', 'hf_generated_ids'), ('vllm', 'vllm_generated_ids')):
            if c[key][:len(continuation)] != continuation or c[key][len(continuation)] != c['next_token_ids'][name]:
                raise ValueError('historical next token does not follow the shared prefix')
    return result


def identity(model):
    from scripts.evaluation.ppl.evaluate import checkpoint_identity
    checkpoint_identity(model)
    config = json.loads((model / 'config.json').read_text())
    if any(config.get(k) != v for k, v in BASE_SHAPE.items()) or config.get('auto_map'):
        raise ValueError('P0-06 first stage requires the full standard Qwen3 Base-INS, not PGCA/cascade/adapter')
    metadata = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                'generation_config.json', 'chat_template.jinja']
    files = [p for p in model.iterdir() if p.is_file() and
             (p.suffix == '.safetensors' or p.name.startswith('pytorch_model') and p.suffix == '.bin')]
    return {'path': str(model.resolve()), 'config': {k: config.get(k) for k in
        (*BASE_SHAPE, 'architectures', 'max_position_embeddings')},
        'metadata_sha256': {name: digest(model / name) for name in metadata if (model / name).is_file()},
        'weights': [{'name': p.name, 'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns,
                     'sha256': digest(p)} for p in sorted(files)],
        'scope': 'current shared files hashed; historical P0-01 weight hashes were not recorded'}


def verify_identity(run, model, *, hash_weights=False):
    saved = json.loads((run / 'identity.json').read_text())
    if saved['path'] != str(model.resolve()):
        raise ValueError('model path changed between workers')
    current = {p.name for p in model.iterdir() if p.is_file() and
               (p.suffix == '.safetensors' or p.name.startswith('pytorch_model') and p.suffix == '.bin')}
    if current != {record['name'] for record in saved['weights']}:
        raise ValueError('model weight file inventory changed between workers')
    for name, expected in saved['metadata_sha256'].items():
        if digest(model / name) != expected:
            raise ValueError(f'model metadata changed: {name}')
    for record in saved['weights']:
        p = model / record['name']
        if (p.stat().st_size, p.stat().st_mtime_ns) != (record['bytes'], record['mtime_ns']):
            raise ValueError(f'weight stat changed: {p.name}')
        if hash_weights and digest(p) != record['sha256']:
            raise ValueError(f'weight bytes changed: {p.name}')
    return saved


def check_prompt(tokenizer, case, vocab_size):
    if tokenizer.encode(case['prompt'], add_special_tokens=False) != case['prompt_ids']:
        raise ValueError('Tokenizer no longer reproduces the frozen Prompt IDs')
    ids = case['teacher_forced_prefix_ids'] + list(case['next_token_ids'].values())
    if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < vocab_size for i in ids):
        raise ValueError('frozen token outside the model output vocabulary')


def save_vectors(path, values, modes):
    import numpy as np
    np.save(path, np.stack([values[name].detach().float().cpu().numpy() for name in modes]), allow_pickle=False)


def load_vectors(path, modes):
    import numpy as np
    import torch
    path = Path(path)
    if path.suffix == '.pt':
        result = torch.load(path, map_location='cpu', weights_only=True)
        if set(result) != set(modes):
            raise ValueError('legacy vector modes differ')
    elif path.suffix == '.npy':
        data = np.load(path, allow_pickle=False)
        if data.ndim != 2 or data.shape[0] != len(modes) or data.dtype != np.float32:
            raise ValueError('unexpected raw vector array shape/dtype')
        result = {mode: torch.from_numpy(data[index].copy()) for index, mode in enumerate(modes)}
    else:
        raise ValueError('unsupported raw vector format')
    if any(not isinstance(v, torch.Tensor) or v.ndim != 1 or v.dtype != torch.float32 for v in result.values()):
        raise ValueError('raw vectors must be one-dimensional FP32 tensors')
    return result


def distribution(values, tokenizer, tracked, top_k=20):
    import torch
    values = values.detach().float().cpu().reshape(-1)
    if torch.isnan(values).any() or torch.isposinf(values).any() or not torch.isfinite(values).any():
        raise ValueError('invalid raw logits')
    logp = values.log_softmax(-1)
    def token(i):
        try:
            text = tokenizer.decode([i], skip_special_tokens=False)
        except (ValueError, IndexError, TypeError, KeyError, OverflowError):
            text = None
        return {'id': i, 'text': text, 'logit': float(values[i]), 'log_probability': float(logp[i]),
                'rank_strict': 1 + int((values > values[i]).sum())}
    a, b = tracked['vllm'], tracked['hf']
    return {'vocab_size': len(values), 'finite_logits': int(torch.isfinite(values).sum()),
            'argmax_id': int(values.argmax()), 'argmax_ties': int((values == values.max()).sum()),
            'top_k': [token(int(i)) for i in values.topk(min(top_k, len(values))).indices],
            'tracked': {name: token(i) for name, i in tracked.items()},
            'pair_logit_gap_vllm_minus_hf': float(values[a] - values[b]),
            'scope': 'full LM-head raw logits; FP32 full-vocabulary log_softmax; rank uses strictly greater scores'}


def differences(a, b):
    import torch
    if a.shape != b.shape:
        raise ValueError('different output vocabulary shapes')
    left, right = a.float().log_softmax(-1), b.float().log_softmax(-1)
    support = torch.isfinite(left) & torch.isfinite(right)
    diff = (left[support].double() - right[support].double()).abs()
    return {'argmax_same': int(a.argmax()) == int(b.argmax()),
            'finite_support_same': bool(torch.equal(torch.isfinite(left), torch.isfinite(right))),
            'max_abs_logprob_error': float(diff.max()) if diff.numel() else None,
            'rms_logprob_error': float(diff.square().mean().sqrt()) if diff.numel() else None,
            'note': 'diagnostic values; no tolerance chosen to declare backends equivalent'}
