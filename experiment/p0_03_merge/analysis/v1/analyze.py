"""Independently compare returned evaluation/train logits with NumPy on CPU."""
from collections import OrderedDict
import io
import json
import math
from pathlib import Path
import pickle
import zipfile

import numpy as np

from experiment.p0_03_merge.analysis.v0.analyze import audit, read, rows

ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / 'experiment/p0_03_merge/runs'
OUT = Path(__file__).resolve().parent
FORMS = ('source', 'adapter', 'remerged', 'published')


def tensor_descriptor(storage, offset, shape, stride, requires_grad, hooks):
    if requires_grad or hooks:
        raise ValueError('expected detached plain logits')
    if len(shape) != 1 or stride != (1,):
        raise ValueError('only contiguous one-dimensional saved logits supported')
    return storage, offset, shape[0]


class LogitsMetadata(pickle.Unpickler):
    """Read only float-storage descriptors; never import arbitrary pickle globals."""
    def find_class(self, module, name):
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return tensor_descriptor
        if (module, name) == ('torch', 'FloatStorage'):
            return 'float32'
        if (module, name) == ('collections', 'OrderedDict'):
            return OrderedDict
        raise ValueError(f'unsupported logits metadata global: {module}.{name}')

    def persistent_load(self, value):
        kind, dtype, key, location, count = value
        if kind != 'storage' or dtype != 'float32' or location != 'cpu':
            raise ValueError('expected CPU float32 logits storage')
        return key, count


def load_logits(path):
    # The returned files are torch.save dictionaries. Decode the narrowly checked
    # metadata and little-endian floats without requiring a local Torch install.
    with zipfile.ZipFile(path) as archive:
        name, = [name for name in archive.namelist() if name.endswith('/data.pkl')]
        prefix = name.removesuffix('data.pkl')
        assert archive.read(prefix + 'byteorder') == b'little'
        descriptors = LogitsMetadata(io.BytesIO(archive.read(name))).load()
        assert isinstance(descriptors, dict)
        result = {}
        for point, (storage, offset, count) in descriptors.items():
            assert isinstance(point, str)
            key, stored_count = storage
            raw = archive.read(prefix + 'data/' + key)
            assert len(raw) == stored_count * 4
            assert 0 <= offset <= stored_count and 0 < count <= stored_count - offset
            values = np.frombuffer(raw, dtype='<f4', count=count, offset=offset * 4).copy()
            assert np.isfinite(values).all()
            result[point] = values
        return result


def metrics(left, right):
    assert left.shape == right.shape
    a, b = left.astype(np.float64), right.astype(np.float64)
    delta = a - b
    p, q = np.exp(a - a.max()), np.exp(b - b.max())
    p, q = p / p.sum(), q / q.sum()
    return {'exact_logits': bool(np.array_equal(a, b)),
            'numeric_close': bool(np.all(np.abs(delta) <= .1 + .02 * np.abs(b))),
            'max_abs_error': float(np.abs(delta).max()),
            'rms_error': float(np.sqrt(np.mean(delta ** 2))),
            'centered_rms_error': float(np.sqrt(np.mean((delta - delta.mean()) ** 2))),
            'argmax_ids': [int(a.argmax()), int(b.argmax())],
            'argmax_same': bool(a.argmax() == b.argmax()),
            'probability_total_variation': float(np.abs(p - q).sum() / 2)}


def validate_distribution(values, record):
    assert len(values) == record['vocab_size']
    assert int(values.argmax()) == record['argmax_id']
    v = values.astype(np.float64)
    log_z = float(v.max() + np.log(np.exp(v - v.max()).sum()))
    max_logp_error = 0.
    for token in record['top_k'] + list(record['tracked'].values()):
        index = token['id']
        assert float(values[index]) == token['logit']
        assert int(np.count_nonzero(values > values[index])) + 1 == token['rank_strict']
        logp = float(values[index]) - log_z
        error = abs(logp - token['log_probability'])
        assert error < 2e-5
        assert math.isclose(math.exp(logp), token['probability'], rel_tol=2e-5)
        max_logp_error = max(max_logp_error, error)
    return max_logp_error


def main():
    output = {'scope': 'v0 evaluation vs v1 train; saved float32-expanded BF16 logits, fixed complete-prefix probes',
              'local_numpy_version': np.__version__, 'runs': {}, 'cross_environment': [],
              'generation_cross_environment': [], 'configuration_differences': []}
    vectors = {}
    total_elements = 0
    distribution_max_error = 0.
    for version in ('v0', 'v1'):
        run = RUNS / version
        base_audit = audit(run)
        assert not base_audit['missing_logits']
        comparisons = []
        for alias in ('base', 'shared'):
            vectors[version, alias] = {}
            for form in FORMS:
                path = run / alias / form
                values = load_logits(path / 'logits.pt')
                vectors[version, alias][form] = values
                records = rows(path / 'eos.jsonl', 'point')
                assert records.keys() == values.keys()
                for point, array in values.items():
                    distribution_max_error = max(distribution_max_error, validate_distribution(array, records[point]))
            for pair in read(run / 'summary.json')['models'][alias]['comparisons']:
                a, b = pair['forms']
                point = pair['point']
                result = metrics(vectors[version, alias][a][point], vectors[version, alias][b][point])
                for name, value in result.items():
                    if isinstance(value, float):
                        assert math.isclose(value, pair[name], rel_tol=1e-10, abs_tol=1e-12), (version, alias, point, name)
                    else:
                        assert value == pair[name]
                comparisons.append({'model': alias, 'forms': [a, b], 'point': point, **result})
        base_audit['full_logit_statistics_locally_recomputed'] = True
        base_audit['independent_numpy_comparisons'] = comparisons
        output['runs'][version] = base_audit
    for alias in ('base', 'shared'):
        assert read(RUNS / 'v0/inputs' / f'{alias}.json') == read(RUNS / 'v1/inputs' / f'{alias}.json')
        for form in FORMS:
            left, right = (vectors[version, alias][form] for version in ('v0', 'v1'))
            assert left.keys() == right.keys()
            for point in left:
                a, b = left[point], right[point]
                same_bits = bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))
                item = {'model': alias, 'form': form, 'point': point, 'elements': len(a),
                        'bits_equal': same_bits, **metrics(a, b)}
                output['cross_environment'].append(item)
                total_elements += len(a)
                assert same_bits
            m0, m1 = (read(RUNS / version / alias / form / 'model.json') for version in ('v0', 'v1'))
            assert {k: v for k, v in m0.items() if k != 'runtime'} == {k: v for k, v in m1.items() if k != 'runtime'}
        for form in ('adapter', 'published'):
            g0, g1 = (rows(RUNS / version / alias / form / 'generation.jsonl', 'point') for version in ('v0', 'v1'))
            for point in g0:
                a, b = g0[point], g1[point]
                assert a['generated_ids'] == b['generated_ids']
                assert a['actual_prompt_ids'] == b['actual_prompt_ids']
                differing = {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)}
                config_fields = {'generation_config_argument', 'model_generation_config_before', 'effective_generation_config'}
                assert differing <= config_fields
                for field in differing:
                    changes = {key: [a[field].get(key), b[field].get(key)] for key in a[field].keys() | b[field].keys()
                               if a[field].get(key) != b[field].get(key)}
                    output['configuration_differences'].append({'model': alias, 'form': form, 'point': point,
                                                                'field': field, 'changes': changes})
                output['generation_cross_environment'].append({'model': alias, 'form': form, 'point': point,
                                                                'same_ids': True, 'lengths': [64, 64]})
    output['counts'] = {'downloaded_logits_files': 16, 'saved_vectors': 32,
                        'cross_environment_vector_pairs': 16, 'compared_elements_per_environment': total_elements,
                        'within_run_comparisons_recomputed': 32,
                        'cross_environment_generation_pairs': 8, 'generation_tokens_per_environment': 512}
    output['selected_token_max_logprob_error_vs_float64_recompute'] = distribution_max_error
    output['checks'] = 'passed: JSON audits, independent full-vector arithmetic, cross-environment bits and generated IDs'
    (OUT / 'audit.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'checks': output['checks'], 'counts': output['counts'],
                      'max_record_logprob_error': distribution_max_error}, ensure_ascii=False))


if __name__ == '__main__':
    main()
