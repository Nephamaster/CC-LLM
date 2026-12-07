"""Read-only audit of downloaded v3 predictions; no model inference or protocol edits."""
import hashlib
import json
import math
import importlib.metadata
from pathlib import Path

from scripts.evaluation.lmeh.tasks.clue_core import cmrc, utils
from scripts.evaluation.lmeh.tasks.clue_v2 import adapters, chid

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'experiment/p0_05_clue_full/runs/v3'
ROLES = ('official', 'Base-INS', 'Shared-INS')
SCORERS = {'afqmc': adapters.binary_score, 'tnews': utils.tnews_score,
           'iflytek': adapters.iflytek_score, 'cmnli': utils.cmnli_score,
           'cluewsc2020': adapters.binary_score, 'csl': utils.csl_score,
           'cmrc2018': cmrc.score, 'c3': adapters.c3_score, 'chid': chid.score}


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    summary = read(RUN / 'summary.json')
    assert summary['complete'] and all(stage['returncode'] == 0 for stage in summary['stages'])
    results = {role: RUN / 'results/clue_v2' / role / 'v0' for role in ROLES}
    manifests = {role: read(path / 'manifest.json') for role, path in results.items()}
    samples = {role: {task: jsonl(path / f'samples/clue_v2_{task}.jsonl') for task in SCORERS}
               for role, path in results.items()}
    reference = manifests['official']
    source_dir = ROOT / 'scripts/evaluation/lmeh/tasks'
    for role, manifest in manifests.items():
        assert manifest['complete'] and manifest['limit'] == 8 and manifest['backend'] == 'hf'
        assert manifest['batch_size'] == '1' and manifest['dtype'] == 'bfloat16'
        assert manifest['task_protocol'] == reference['task_protocol']
        assert manifest['datasets'] == reference['datasets']
        assert manifest['cmrc_metric_runtime'] == reference['cmrc_metric_runtime']
        assert manifest['chat_protocol']['checked_prompts'] == 121
        assert manifest['generation_trace']['generation_calls'] == manifest['generation_trace']['observed_calls'] == 64
        for relative, expected in manifest['task_protocol']['files_sha256'].items():
            # Documentary files can evolve after the run; execute only matching scorer source.
            if relative.endswith('.py'):
                assert hashlib.sha256((source_dir / relative).read_bytes()).hexdigest() == expected, relative
        for task, rows in samples[role].items():
            assert len(rows) == 8
            assert [(r['doc_id'], r['doc'], r['target']) for r in rows] == [
                (r['doc_id'], r['doc'], r['target']) for r in samples['official'][task]]
    prompts = {role: jsonl(path / 'chat_prompts.jsonl') for role, path in results.items()}
    assert all(len(rows) == 32 for rows in prompts.values())
    assert all([r['messages'] for r in rows] == [r['messages'] for r in prompts['official']] for rows in prompts.values())
    runtime = cmrc.check_resources()
    assert runtime['resource_sha256'] == reference['cmrc_metric_runtime']['resource_sha256']
    audit = {'scope': 'downloaded v3 raw predictions and metrics; no local or remote model execution',
             'analysis_packages': {name: importlib.metadata.version(name) for name in ('nltk', 'datasets', 'lm_eval')},
             'matching': {'task_identity': True, 'dataset_inventory': True, 'sample_documents_and_gold': True,
                          'cmrc_resources': True, 'first_32_user_messages': True}, 'models': {}}
    for role, path in results.items():
        table = read(path / 'table_metrics.json')
        diagnostics = read(path / 'diagnostics.json')
        aggregate = {}
        cmrc_rows = []
        for task, rows in samples[role].items():
            rescored = [SCORERS[task](row['doc'], row['filtered_resps']) for row in rows]
            for row, score in zip(rows, rescored):
                for metric, value in score.items():
                    if task == 'chid':
                        assert tuple(row[metric]) == value
                    else:
                        assert math.isclose(row[metric], value, abs_tol=1e-12), (role, task, metric)
            primary = 'exact_match' if task == 'cmrc2018' else 'acc'
            score = (chid.blank_accuracy([value['acc'] for value in rescored]) if task == 'chid'
                     else sum(value[primary] for value in rescored) / len(rows))
            assert math.isclose(table['scores'][task], score, abs_tol=1e-12)
            aggregate[task] = {'cases': len(rows), 'score': score}
            if task not in ('cmrc2018', 'chid'):
                check = adapters.diagnostics(rows, f'clue_v2_{task}')
                assert check == diagnostics[f'clue_v2_{task}']
                aggregate[task]['invalid'] = check['prediction_counts']['invalid']
                aggregate[task]['predictions'] = {p: count for p, count in check['prediction_counts'].items() if count}
            if task == 'cmrc2018':
                for row in rows:
                    prediction = row['filtered_resps'][0]
                    refs = cmrc.answers(row['doc'])
                    extracted = cmrc.extract(prediction)
                    raw_f1 = max(cmrc.f1(prediction, answer) for answer in refs)
                    raw_tokens = cmrc.mixed_tokens(prediction)
                    cmrc_rows.append({'doc_id': row['doc_id'], 'prefix_occurrences': prediction.count('答案是'),
                                      'raw_chars': len(prediction), 'extracted_chars': len(extracted),
                                      'raw_mixed_tokens': len(raw_tokens),
                                      'longest_raw_token_chars': max(map(len, raw_tokens), default=0),
                                      'f1': row['f1'], 'diagnostic_full_text_f1': raw_f1})
                f1 = sum(row['f1'] for row in rows) / len(rows)
                assert math.isclose(table['supplementary']['cmrc2018_f1'], f1, abs_tol=1e-12)
                aggregate[task]['official_f1'] = f1
        matrices = jsonl(path / 'chid_predictions.jsonl')
        recalculated = [chid.prediction(row['doc'], row['filtered_resps']) for row in samples[role]['chid']]
        assert matrices == recalculated
        assert sum(row['blanks'] for row in matrices) == 57
        assert all(len(set(row['prediction'])) == row['blanks'] for row in matrices)
        assert all(math.isfinite(value) for row in matrices for scores in row['conditional_loglikelihood'] for value in scores)
        aggregate['chid'].update(correct=sum(row['correct'] for row in matrices), blanks=57, likelihoods=570)
        config = jsonl(path / 'generation_config.jsonl')
        effective = [r for r in config if r['phase'] == 'effective']
        assert len(effective) == 64
        for row in effective:
            cfg = row['config']
            assert cfg['do_sample'] is False and cfg['use_cache'] is True
            assert cfg['num_beams'] == cfg['num_return_sequences'] == 1
            assert cfg['forced_eos_token_id'] is None and cfg['repetition_penalty'] == 1.0
            assert row['request']['batch_size'] == 1
        audit['models'][role] = {'model_path': manifests[role]['model']['path'],
                                'actual_model': manifests[role]['actual_model'],
                                'elapsed_seconds': manifests[role]['elapsed_seconds'],
                                'scores': aggregate, 'rescored_cases': 72,
                                'cmrc_extraction_audit': cmrc_rows,
                                'cmrc_diagnostic_full_text_f1_mean': sum(r['diagnostic_full_text_f1'] for r in cmrc_rows) / 8,
                                'c3_choice_counts': [len(row['doc']['choice']) for row in samples[role]['c3']]}
    old = ROOT / 'experiment/p0_05_clue_full/runs/v2/results/clue_v2/official/v0'
    before = {task: jsonl(old / f'samples/clue_v2_{task}.jsonl') for task in SCORERS}
    audit['official_v2_v3'] = {task: {'same_response_cases': sum(a['filtered_resps'] == b['filtered_resps']
        for a, b in zip(before[task], samples['official'][task])), 'cases': 8} for task in SCORERS}
    audit['official_v2_v3']['same_chid_matrices'] = jsonl(old / 'chid_predictions.jsonl') == jsonl(results['official'] / 'chid_predictions.jsonl')
    target = Path(__file__).with_name('audit.json')
    target.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({role: {'scores': record['scores'], 'full_text_f1_diagnostic': record['cmrc_diagnostic_full_text_f1_mean'],
                            'cmrc_extraction_audit': record['cmrc_extraction_audit']} for role, record in audit['models'].items()}, ensure_ascii=False, indent=2))
    print('v2/v3 official:', audit['official_v2_v3'])


if __name__ == '__main__':
    main()
