"""One fixed closeout batch, preserving missing/failed work and one archive."""
import argparse
import json
from pathlib import Path
import sys
import tarfile

from experiment.p0_03_eos.common import ROOT, write_json
from experiment.p0_03_eos.run import launch, source_revision
from experiment.p0_03_merge.run import artifact_path, preflight
from scripts.evaluation.runs import new_run_directory
from .core import STEPS, prepare

HERE = Path(__file__).resolve().parent


def summarize(run, jobs):
    cells = []
    lines = ['# P0-03 收尾批次', '', '| 模型 | 阶段 | 状态 | Train正文/EOS NLL | Dev正文/EOS NLL |',
             '|---|---|---|---|---|']
    for alias, stage in jobs:
        path = run / alias / stage
        state = json.loads((path / 'status.json').read_text()) if (path / 'status.json').exists() else {'state': 'not_run'}
        item = {'model': alias, 'stage': stage, **state}
        for name in ('metrics', 'loss_check', 'precision_comparison', 'published_tensors'):
            file = path / f'{name}.json'
            if file.exists():
                item[name] = json.loads(file.read_text())
        cells.append(item)
        values = []
        for group in ('train', 'dev'):
            metric = item.get('metrics', {}).get(group, {})
            numbers = [metric.get(kind, {}).get('mean_nll') for kind in ('body', 'eos')]
            values.append('/'.join('-' if value is None else f'{value:.5f}' for value in numbers))
        lines.append(f"| {alias} | {stage} | {state['state']} | {values[0]} | {values[1]} |")
    result = {'cells': cells, 'all_collected': bool(cells) and all(cell['state'] == 'complete' for cell in cells),
              'stop_rule': 'One fixed batch. Missing or unexplained evidence stays explicit; no automatic follow-up experiments or retraining.',
              'limits': 'Train view membership does not prove early-checkpoint exposure. Current single-device loss checks do not replay historical backward.'}
    write_json(run / 'summary.json', result)
    lines += ['', result['stop_rule'], '', result['limits'],
              '', '完整验收结论需结合已有标签/Cache/训练/合并报告；收集完成不等于模型验收通过。']
    (run / 'summary.md').write_text('\n'.join(lines) + '\n')
    archive = run.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as handle:
        handle.add(run, arcname=run.name)
    print(f'[closeout] download={archive}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=('base', 'shared'), default=['base', 'shared'])
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run = new_run_directory(HERE / 'runs')
    write_json(run / 'experiment.json', {'task': 'P0-03 bounded closeout', 'python': sys.executable,
        'source_revision': source_revision(), 'models': args.models, 'steps': STEPS,
        'samples_per_split': 10, 'generation_points_per_state': 2, 'generation_budget': 64,
        'precision_points_per_model': 2, 'cache': False, 'seed': 42, 'attention': 'sdpa',
        'note': 'no training, backward, environment changes, checkpoint exports or automatic expansion'})
    print(f'[closeout] run={run}', flush=True)
    jobs = []
    for alias in args.models:
        stages = ['source'] + [f'step-{step}' for step in STEPS[alias]] + ['precision-fp32', 'merge-fp32']
        jobs.extend((alias, stage) for stage in stages)
    try:
        for alias in args.models:
            root = run / alias
            root.mkdir()
            try:
                spec = json.loads((ROOT / 'experiment/p0_03_merge/inputs' / f'{alias}.json').read_text())
                for key in ('source_model', 'published_model', 'adapter', 'training_args'):
                    spec[key] = str(artifact_path(spec[key]))
                spec['final_stage'] = f'step-{STEPS[alias][-1]}'
                write_json(root / 'spec.json', spec)
                write_json(root / 'preflight.json', preflight(spec))
            except Exception as error:
                for model, stage in jobs:
                    if model == alias:
                        write_json(root / stage / 'status.json', {'state': 'blocked', 'reason': str(error)})
                continue
            sample_error = None
            try:
                prepare(spec, root / 'samples.json')
            except Exception as error:
                sample_error = str(error)
                write_json(root / 'sample_status.json', {'state': 'blocked', 'reason': sample_error})
            for model, stage in jobs:
                if model != alias:
                    continue
                out = root / stage
                out.mkdir()
                if sample_error and stage != 'merge-fp32':
                    write_json(out / 'status.json', {'state': 'blocked', 'reason': sample_error})
                    continue
                adapter = None if stage == 'source' else (
                    Path(spec['adapter']).parent / f"checkpoint-{stage.removeprefix('step-')}"
                    if stage.startswith('step-') else Path(spec['adapter']))
                if adapter is not None and not ((adapter / 'adapter_config.json').is_file() and
                    any((adapter / name).is_file() for name in ('adapter_model.safetensors', 'adapter_model.bin'))):
                    write_json(out / 'status.json', {'state': 'blocked', 'reason': f'original adapter unavailable: {adapter}'})
                    continue
                mode = 'precision' if stage == 'precision-fp32' else 'merge' if stage == 'merge-fp32' else 'score'
                command = [sys.executable, '-B', '-m', 'experiment.p0_03_closeout.worker',
                    '--spec', str(root / 'spec.json'), '--samples', str(root / 'samples.json'),
                    '--output', str(out), '--stage', stage, '--mode', mode,
                    '--dtype', 'float32' if mode != 'score' else 'bfloat16', '--device', args.device]
                if adapter:
                    command += ['--adapter', str(adapter)]
                if stage == spec['final_stage']:
                    command.append('--loss-check')
                write_json(out / 'status.json', {'state': 'running'})
                launch(command, out)
    finally:
        result = summarize(run, jobs)
    if not result['all_collected']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
