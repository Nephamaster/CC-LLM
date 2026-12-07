"""Run the three-model smoke sequentially, retaining uncompressed results."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import platform

from scripts.evaluation.runs import new_run_directory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUNKT_FILES = {
    'abbrev_types.txt': '92a3e070f43d9b4c5534758ca40ad7343b04e7e29bfe0c2eb658a39445a4f779',
    'collocations.tab': '8e2da1225e4dd2cc9dba261ee231ccb134859e21b46006e7f472c5ee269af0cf',
    'ortho_context.tab': '4bbcca25ed3d3f06c02402abf8419b9f033b8adc06e7b482eca4e45f81a5dc4c',
    'sent_starters.txt': 'f3f8535483e1dba487241b764945168123bca3209a9645e59acd1225dc76edac',
}


def prepare_private_nltk(run):
    """Stage only the four frozen plaintext files, with owner-only permissions."""
    run.chmod(0o700)
    root = run / 'nltk_data'
    target = root
    for part in ('', 'tokenizers', 'punkt_tab', 'english'):
        if part:
            target /= part
        target.mkdir(mode=0o700)
        target.chmod(0o700)
    source = HERE / 'resources/nltk_data/tokenizers/punkt_tab/english'
    for name, expected in PUNKT_FILES.items():
        data = (source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'bundled NLTK resource digest mismatch: {name}')
        path = target / name
        with path.open('xb') as handle:
            handle.write(data)
        path.chmod(0o600)
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-model', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--shared-model', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8, help='examples per task; CHID uses whole groups')
    parser.add_argument('--max-length', type=int, default=8192)
    args = parser.parse_args(argv)
    if args.limit < 1 or args.max_length < 2:
        parser.error('limit must be positive and max-length >= 2')
    for model in (args.official_model, args.base_model, args.shared_model):
        if not model.is_dir():
            parser.error(f'model directory does not exist: {model}')
    run = new_run_directory(HERE / 'runs')
    explicit_nltk = os.environ.get('NLTK_DATA')
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1',
           'NLTK_DATA': explicit_nltk or str(run / 'nltk_data'),
           'HF_ENDPOINT': os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com')}
    common = [sys.executable, '-B', '-m', 'scripts.evaluation.lmeh.run', '--benchmark', 'clue',
              '--clue-profile', 'full-v2', '--backend', 'hf', '--batch-size', '1']
    metric_check = ('import json\n'
                    'from scripts.evaluation.lmeh.tasks.clue_core.cmrc import check_resources\n'
                    'print(json.dumps(check_resources(), indent=2))\n')
    commands = [('metric-check', [sys.executable, '-B', '-c', metric_check]),
                ('data-check', common + ['--stage', 'check'])]
    for name, model, template in [('official', args.official_model, 'native'),
                                  ('Base-INS', args.base_model, 'training'),
                                  ('Shared-INS', args.shared_model, 'training')]:
        commands.append((name, common + ['--model', str(model.resolve()), '--model-name', name,
            '--chat-template-source', template, '--limit', str(args.limit), '--max-length', str(args.max_length),
            '--dtype', 'bfloat16', '--output-root', str(run / 'results')]))
    summary = {'complete': False, 'smoke_only': True, 'limit_per_task_or_chid_group': args.limit,
               'protocol_id': 'cc-llm-clue9-public-dev-v2', 'stages': []}
    packages = {}
    for name in ('torch', 'transformers', 'lm_eval', 'datasets', 'nltk', 'ms-swift'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    (run / 'environment.json').write_text(json.dumps({
        'python': platform.python_version(), 'executable': sys.executable, 'packages': packages,
        'CUDA_VISIBLE_DEVICES': env.get('CUDA_VISIBLE_DEVICES'), 'NLTK_DATA': env['NLTK_DATA'],
        'nltk_resource_mode': 'explicit NLTK_DATA' if explicit_nltk else 'private per-run copy of frozen plaintext files',
        'HF_ENDPOINT': env['HF_ENDPOINT']}, indent=2) + '\n')
    code = 1
    try:
        if not explicit_nltk:
            prepare_private_nltk(run)
        for name, command in commands:
            print(f'[P0-05] {name}: {run / (name + ".log")}', flush=True)
            with (run / (name + '.log')).open('x') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            summary['stages'].append({'name': name, 'command': command, 'returncode': result.returncode})
            code = result.returncode
            if code:
                break
        summary['complete'] = not code
    except Exception as error:
        summary['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        (run / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        print(f'[P0-05] complete={summary["complete"]}; 结果目录：{run}', flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
