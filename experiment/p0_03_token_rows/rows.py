"""Read selected safetensors rows without loading the full model."""
import json
from pathlib import Path


def selected_tensor(path, key, ids):
    from safetensors import safe_open
    import torch

    path = Path(path)
    single = path / 'model.safetensors'
    if single.exists():
        file = single
    else:
        index = path / 'model.safetensors.index.json'
        if not index.exists():
            raise ValueError(f'selected-row audit requires safetensors: {path}')
        mapping = json.loads(index.read_text())['weight_map']
        if key not in mapping:
            return None
        file = path / mapping[key]
    with safe_open(file, framework='pt', device='cpu') as handle:
        if key not in handle.keys():
            if single.exists():
                return None
            raise ValueError(f'index declares missing tensor {key} in {file}')
        view = handle.get_slice(key)
        shape = view.get_shape()
        if not ids or min(ids) < 0 or max(ids) >= shape[0]:
            raise ValueError(f'selected IDs exceed {key} shape {shape}')
        values = torch.cat([view[i:i + 1] for i in ids], dim=0)
    if not torch.isfinite(values).all():
        raise ValueError(f'non-finite selected rows: {key}')
    return {'values': values, 'file': str(file), 'key': key, 'shape': shape, 'dtype': str(values.dtype)}


def weights(path, ids):
    config = json.loads((Path(path) / 'config.json').read_text())
    embedding = selected_tensor(path, 'model.embed_tokens.weight', ids)
    if embedding is None:
        raise ValueError('model.embed_tokens.weight is absent')
    head = selected_tensor(path, 'lm_head.weight', ids)
    omitted = head is None
    if omitted:
        if not config.get('tie_word_embeddings'):
            raise ValueError('lm_head absent without declared embedding tying')
        head = embedding
    bias = selected_tensor(path, 'lm_head.bias', ids)
    return {'embedding': embedding, 'head': head, 'bias': bias,
            'tie_word_embeddings': bool(config.get('tie_word_embeddings')),
            'head_omitted_tied_alias': omitted}


def distance(a, b):
    import torch
    x, y = a.double(), b.double()
    if x.shape != y.shape:
        return {'same_shape': False, 'exact_equal': False}
    norm = float(x.norm() * y.norm())
    return {'same_shape': True, 'exact_equal': bool(torch.equal(a, b)),
            'max_abs_difference': float((x - y).abs().max()), 'l2_difference': float((x - y).norm()),
            'reference_norm': float(x.norm()), 'other_norm': float(y.norm()),
            'cosine': float((x.flatten() * y.flatten()).sum()) / norm if norm else None}


def audit(spec):
    import torch
    from transformers import AutoTokenizer

    ids, eos, start = spec['candidate_ids'], spec['eos_id'], spec['im_start_id']
    tokenizer = AutoTokenizer.from_pretrained(spec['source_model'], trust_remote_code=True, local_files_only=True)
    published_tokenizer = AutoTokenizer.from_pretrained(spec['published_model'], trust_remote_code=True, local_files_only=True)
    if tokenizer.get_vocab() != published_tokenizer.get_vocab():
        raise ValueError('source/published vocabularies differ')
    if tokenizer.encode('<|im_end|>', add_special_tokens=False) != [eos] or tokenizer.encode('<|im_start|>', add_special_tokens=False) != [start]:
        raise ValueError('frozen special-token IDs disagree with source tokenizer')
    artifacts = {name: weights(spec[field], ids) for name, field in
                 (('source', 'source_model'), ('published', 'published_model'))}
    result = {'candidate_ids': ids, 'eos_id': eos, 'im_start_id': start,
              'scope': 'only nominated rows; no full-vocabulary duplicate scan', 'artifacts': {}}
    for name, artifact in artifacts.items():
        head, embedding = artifact['head']['values'], artifact['embedding']['values']
        bias = artifact['bias']['values'] if artifact['bias'] else torch.zeros(len(ids))
        at = ids.index(eos)
        comparisons = []
        for i, token in enumerate(ids):
            comparisons.append({'id': token, 'token': tokenizer.convert_ids_to_tokens(token),
                                'head_vs_eos': distance(head[at], head[i]),
                                'bias_equals_eos': bool(bias[i] == bias[at])})
        exact = [row['id'] for row in comparisons if row['head_vs_eos']['exact_equal'] and row['bias_equals_eos']]
        result['artifacts'][name] = {
            'path': spec['source_model' if name == 'source' else 'published_model'],
            'head_storage': {k: v for k, v in artifact['head'].items() if k != 'values'},
            'tie_word_embeddings': artifact['tie_word_embeddings'],
            'head_omitted_tied_alias': artifact['head_omitted_tied_alias'],
            'selected_head_and_embedding_equal': bool(torch.equal(head, embedding)),
            'bias_present': artifact['bias'] is not None,
            'eos_equal_candidate_ids': exact, 'comparisons': comparisons,
            'raw_argmax_eos_blocked_by_smaller_identical_row': any(i < eos for i in exact)}
    result['source_to_published'] = {
        name: distance(artifacts['source'][name]['values'], artifacts['published'][name]['values'])
        for name in ('embedding', 'head')}
    # Compare Shared special-token semantics against the original Base rows.
    # The current new2old file is a cross-check, not historical build provenance.
    if spec.get('base_source'):
        try:
            base_tokenizer = AutoTokenizer.from_pretrained(spec['base_source'], local_files_only=True)
            base_vocab, mapping = base_tokenizer.get_vocab(), None
            mapping_path = Path(spec['mapping_path']) if spec.get('mapping_path') else None
            if mapping_path and mapping_path.exists():
                mapping = json.loads(mapping_path.read_text())
                if not isinstance(mapping, dict):
                    raise ValueError('current new2old mapping is not an ID dictionary')
            pairs = [(token, base_vocab[text]) for token in spec['peer_ids']
                     if (text := tokenizer.convert_ids_to_tokens(token)) in base_vocab]
            old_ids = sorted({old for _, old in pairs})
            old = weights(spec['base_source'], old_ids)['head']['values']
            source_head = artifacts['source']['head']['values']
            result['base_origin_comparison'] = {
                'state': 'complete', 'base_source': spec['base_source'],
                'mapping_path': str(mapping_path) if mapping_path and mapping_path.exists() else None,
                'mapping_scope': 'current file, historical use not independently proved',
                'pairs': [{'new_id': new, 'base_id': base,
                           'current_mapping_agrees': mapping.get(str(new)) == base if mapping is not None else None,
                           'row_difference': distance(old[old_ids.index(base)], source_head[ids.index(new)])}
                          for new, base in pairs]}
        except (OSError, ValueError) as error:
            result['base_origin_comparison'] = {'state': 'unavailable', 'reason': str(error)}
    return result
