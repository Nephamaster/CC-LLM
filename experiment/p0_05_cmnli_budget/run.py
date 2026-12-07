"""Run a bounded official CMNLI diagnostic, retaining results without compression."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from experiment.p0_01_generation.records import write_json
from scripts.evaluation.runs import new_run_directory
from scripts.evaluation.lmeh.tasks.clue_core import utils

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def tool_signature():
    paths = [*HERE.glob('*.py'), HERE / 'run.sh',
             ROOT / 'experiment/p0_01_generation/records.py', ROOT / 'experiment/p0_01_generation/worker.py',
             ROOT / 'experiment/p0_02_official/worker.py', ROOT / 'scripts/evaluation/lmeh/backend.py',
             ROOT / 'scripts/evaluation/lmeh/chat.py', ROOT / 'scripts/evaluation/ppl/evaluate.py',
             ROOT / 'scripts/train/downstream/dev_metrics.py']
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def summarize(run):
    cases = rows(run / 'inputs/cases.jsonl')
    expected = [case['id'] for case in cases]
    stages, records = {}, {}
    for budget in (128, 512):
        folder = run / f'budget{budget}'
        status = folder / 'status.json'
        data = rows(folder / 'generations.jsonl')
        records[budget] = {r['case_id']: r for r in data}
        complete = (status.exists() and json.loads(status.read_text())['state'] == 'complete'
                    and [r['case_id'] for r in data] == expected and len(expected) == 8
                    and all(r['completed'] and r.get('stop_events') for r in data))
        choices = [utils.first_capital(r.get('processed_text', '')) for r in data]
        stops = [set(event['criterion'] for event in r.get('stop_events', [])) for r in data]
        stages[str(budget)] = {'complete': complete, 'cases': len(data),
            'valid_choices': sum(c in set('ABC') for c in choices),
            'correct': sum(c == utils.cmnli_target(case['document']) for c, case in zip(choices, cases)),
            'max_length_events': sum('MaxLengthCriteria' in events for events in stops),
            'eos_events': sum('EosTokenCriteria' in events for events in stops),
            'stop_string_events': sum('MultiTokenEOSCriteria' in events for events in stops),
            'budget_only': sum(events == {'MaxLengthCriteria'} for events in stops)}
    pairs = []
    for case in cases:
        a, b = (records[budget].get(case['id']) for budget in (128, 512))
        if not a or not b or not a['completed'] or not b['completed']:
            continue
        short, long = (utils.first_capital(record['processed_text']) for record in (a, b))
        pairs.append({'case_id': case['id'], 'target': utils.cmnli_target(case['document']),
                      'same_prompt_ids': a['actual_prompt_ids'] == b['actual_prompt_ids'],
                      'same_generated_prefix': b['generated_ids'][:len(a['generated_ids'])] == a['generated_ids'],
                      'reproduces_v3_128_text': a['processed_text'] == case['historical_128_text'],
                      'same_nonbudget_effective_config': {
                          k: v for k, v in a['effective_generation_config'].items() if k not in ('max_length', 'max_new_tokens')} == {
                          k: v for k, v in b['effective_generation_config'].items() if k not in ('max_length', 'max_new_tokens')},
                      'lengths': [a['generated_length'], b['generated_length']],
                      'choices': [short, long], 'became_valid': short not in set('ABC') and long in set('ABC')})
    status = run / 'status.json'
    overall = json.loads(status.read_text()) if status.exists() else {'state': 'not_run'}
    summary = {'complete': overall['state'] == 'complete' and all(v['complete'] for v in stages.values()),
               'worker': overall, 'budgets': stages, 'pairs': pairs,
               'baseline_128_text_matches': sum(p['reproduces_v3_128_text'] for p in pairs),
               'became_valid_at_512': sum(p['became_valid'] for p in pairs),
               'all_pairs_controlled': len(pairs) == 8 and all(
                   p['same_prompt_ids'] and p['same_generated_prefix'] and p['same_nonbudget_effective_config'] for p in pairs),
               'notice': 'diagnostic only; stop event counts can overlap; no formal protocol/budget change; no training'}
    write_json(run / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='full official Qwen3-1.7B, not Base/PGCA')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('single process/GPU required')
    run = new_run_directory(HERE / 'runs')
    inputs = run / 'inputs'
    inputs.mkdir()
    result = {'complete': False}
    try:
        for name in ('cases.jsonl', 'inputs.json'):
            shutil.copyfile(HERE / name, inputs / name)
        provenance = json.loads((inputs / 'inputs.json').read_text())
        if hashlib.sha256((inputs / 'cases.jsonl').read_bytes()).hexdigest() != provenance['cases_sha256']:
            raise ValueError('frozen inputs changed')
        if hashlib.sha256(Path(utils.__file__).read_bytes()).hexdigest() != provenance['cmnli_utils_sha256']:
            raise ValueError('CMNLI prompt/mapping/extractor source differs from v3')
        write_json(run / 'experiment.json', {'task': 'P0-05 official CMNLI budget/stop diagnostic',
            'model': str(args.model.resolve()), 'budgets': [128, 512], 'cases': 8, 'seed': 42,
            'training_steps': 0, 'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'inputs': provenance, 'tool_sha256': tool_signature()})
        command = [sys.executable, '-B', '-m', 'experiment.p0_05_cmnli_budget.worker', '--run', str(run),
                   '--model', str(args.model.resolve()), '--device', args.device]
        print(f'[CMNLI] run={run}\n[CMNLI] log={run / "worker.log"}', flush=True)
        with (run / 'worker.log').open('x') as log:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        if process.returncode:
            write_json(run / 'status.json', {'state': 'failed', 'exit_code': process.returncode})
    except Exception as error:
        write_json(run / 'status.json', {'state': 'failed', 'error': f'{type(error).__name__}: {error}'})
        raise
    finally:
        try:
            result = summarize(run)
        except Exception as error:
            result = {'complete': False, 'all_pairs_controlled': False,
                      'summary_error': f'{type(error).__name__}: {error}'}
            write_json(run / 'summary.json', result)
        print(f'[CMNLI] collected={result["complete"]}; controlled={result["all_pairs_controlled"]}; 结果目录：{run}', flush=True)
    return 0 if result['complete'] and result['all_pairs_controlled'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
