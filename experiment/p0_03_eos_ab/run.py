"""One bounded Base A/B training batch and independent round-trip checks."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile

from experiment.p0_03_eos.common import ROOT, write_json
from experiment.p0_03_eos.run import launch, source_revision
from experiment.p0_03_merge.compare import metric
from scripts.evaluation.runs import new_run_directory
from .data import DEFAULTS, prepare
from .evaluate import candidate_gates

HERE = Path(__file__).resolve().parent
JOBS = (('A', 'train'), ('B', 'train'), ('A', 'verify'), ('B', 'verify'))


def scratch_requirement(source):
    source = Path(source)
    if (source / 'model.safetensors').exists():
        files = [source / 'model.safetensors']
    elif (source / 'model.safetensors.index.json').exists():
        mapping = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
        files = [source / name for name in set(mapping.values())]
    else:
        files = list(source.glob('pytorch_model*.bin'))
    if not files:
        raise ValueError('source full weights absent')
    return 2 * sum(path.stat().st_size for path in files) + 1024 ** 3


def archive_filter(member):
    if '_scratch' in Path(member.name).parts:
        return None
    if member.isfile() and (member.name.endswith(('.safetensors', '.bin', '.pth')) or
            Path(member.name).name in ('optimizer.pt', 'scheduler.pt')):
        return None
    return member


def summarize(run):
    import torch
    cells, arms = [], {}
    for arm, stage in JOBS:
        folder = run / arm if stage == 'train' else run / arm / 'verify'
        path = folder / 'status.json'
        state = json.loads(path.read_text()) if path.exists() else {'state': 'not_run'}
        cells.append({'arm': arm, 'stage': stage, **state})
    for arm in ('A', 'B'):
        arms[arm] = {}
        for key, rel in (('training', 'training.json'), ('after', 'after/metrics.json'),
                         ('verification', 'verify/verification.json')):
            path = run / arm / rel
            if path.exists():
                arms[arm][key] = json.loads(path.read_text())
    comparison = None
    paths = [run / arm / 'initial_logits.pt' for arm in ('A', 'B')]
    if all(path.exists() for path in paths):
        a, b = (torch.load(path, map_location='cpu', weights_only=True) for path in paths)
        if a.keys() != b.keys():
            raise ValueError('A/B initial point sets differ')
        comparison = {key: metric(a[key], b[key], 'bfloat16') for key in a}
    result = {'cells': cells, 'arms': arms, 'initial_comparison': comparison,
              'all_collected': all(row['state'] == 'complete' for row in cells),
              'semantic_review': 'pending review of paired free answers; numeric gates are not a semantic accuracy score',
              'formal_publication': False, 'weights_in_archive': False}
    if (run / 'data.json').exists() and (run / 'A/before/metrics.json').exists() and all('after' in arm for arm in arms.values()):
        settings = json.loads((run / 'data.json').read_text())['settings']
        before = json.loads((run / 'A/before/metrics.json').read_text())
        a, b = arms['A']['after'], arms['B']['after']
        gates = candidate_gates(settings, before, a, b,
            comparison is not None and all(v['numeric_close'] and v['argmax_same'] for v in comparison.values()),
            all(arm.get('verification', {}).get('numeric_checks_pass', False) and
                arm.get('verification', {}).get('generation_checks_pass', False) for arm in arms.values()))
        result.update(before=before, automated_gates=gates, automated_gates_pass=all(gates.values()))
    write_json(run / 'summary.json', result)
    lines = ['# Base EOS A/B修复验证', '', '| 组 | 阶段 | 状态 |', '|---|---|---|']
    lines += [f"| {row['arm']} | {row['stage']} | {row['state']} |" for row in cells]
    if 'automated_gates' in result:
        lines += ['', '| 自动检查 | 结果 |', '|---|---|']
        lines += [f'| {key} | {value} |' for key, value in result['automated_gates'].items()]
    lines += ['', '自动门槛不是语义正确性或正式发布验收；保留配对原始输出供分析。',
              'adapter权重留在学校，不在压缩包内。临时FP32完整模型结束后清理。无自动调参/加步数/扩展Shared。']
    (run / 'summary.md').write_text('\n'.join(lines) + '\n')
    archive = run.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as handle:
        handle.add(run, arcname=run.name, filter=archive_filter)
    print(f'[EOS A/B] download={archive}', flush=True)
    return result


def worker(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--arm', choices=('A', 'B'), required=True)
    parser.add_argument('--stage', choices=('train', 'verify'), required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    branch = args.run / args.arm
    output = branch if args.stage == 'train' else branch / 'verify'
    output.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads((args.run / 'data.json').read_text())
        if args.stage == 'train':
            from .train import collect
            collect(data, args.arm, output, args.device)
        else:
            from .verify import collect
            collect(data, args.arm, branch, output, args.device)
        write_json(output / 'status.json', {'state': 'complete', 'note': 'execution complete; inspect metrics/gates separately'})
    except Exception as error:
        import traceback
        traceback.print_exc()
        write_json(output / 'status.json', {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mechanism-run', type=Path, default=ROOT / 'experiment/p0_03_token_rows/runs/v0')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('this controlled experiment requires one process/GPU')
    run = new_run_directory(HERE / 'runs')
    settings = dict(DEFAULTS)
    write_json(run / 'experiment.json', {'task': 'Base EOS A/B continuation', 'python': sys.executable,
        'mechanism_run': str(args.mechanism_run), 'source_revision': source_revision(), 'settings': settings,
        'arms': {'A': 'original LoRA', 'B': 'same LoRA plus one tied EOS row'}, 'fresh_optimizers': True})
    print(f'[EOS A/B] run={run}', flush=True)
    try:
        try:
            data = prepare(args.mechanism_run.resolve(), run / 'data.json', settings)
            required = scratch_requirement(data['spec']['source_model'])
            free = shutil.disk_usage(run).free
            write_json(run / 'disk_preflight.json', {'required_scratch_bytes': required, 'free_bytes': free})
            if free < required:
                raise ValueError(f'FP32 serialization check requires {required} free bytes; found {free}; no training started')
        except Exception as error:
            for arm, stage in JOBS:
                folder = run / arm if stage == 'train' else run / arm / 'verify'
                write_json(folder / 'status.json', {'state': 'blocked', 'reason': str(error)})
        else:
            for arm, stage in JOBS:
                folder = run / arm if stage == 'train' else run / arm / 'verify'
                folder.mkdir(parents=True, exist_ok=True)
                if stage == 'verify' and not (run / arm / 'adapter/adapter_model.safetensors').exists():
                    write_json(folder / 'status.json', {'state': 'blocked', 'reason': 'trained adapter absent'})
                    continue
                write_json(folder / 'status.json', {'state': 'running'})
                launch([sys.executable, '-B', '-m', 'experiment.p0_03_eos_ab.run', 'worker', '--run', str(run),
                        '--arm', arm, '--stage', stage, '--device', args.device], folder)
    finally:
        result = summarize(run)
    if not result['all_collected']:
        raise SystemExit(1)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        worker(sys.argv[2:])
    else:
        main()
