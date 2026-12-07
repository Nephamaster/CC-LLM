"""Single entry for two CPU row audits and four non-updating backward probes."""
import argparse
import json
import os
from pathlib import Path
import sys
import tarfile

from experiment.p0_01_generation.worker import runtime
from experiment.p0_03_eos.common import ROOT, write_json, template_from
from experiment.p0_03_eos.run import launch, source_revision
from experiment.p0_03_merge.compare import metric
from experiment.p0_03_merge.run import artifact_path
from scripts.evaluation.runs import new_run_directory
from . import rows
from .gradients import load_probe_model, probe

HERE = Path(__file__).resolve().parent
STAGES = ('rows', 'original', 'eos_row')


def prepare(prior, alias, output):
    import torch
    from transformers import AutoTokenizer

    original = json.loads((prior / alias / 'spec.json').read_text())
    samples = json.loads((prior / alias / 'samples.json').read_text())
    points = [point for point in samples['points'] if point['generate']]
    if {point['id'] for point in points} != {'train/1', 'dev/4'}:
        raise ValueError('expected the two previously frozen diagnosis examples')
    spec = {key: str(artifact_path(original[key])) for key in
            ('source_model', 'published_model', 'adapter', 'training_args')}
    spec['sft_report'] = str(Path(spec['adapter']).parent / 'sft_report.json')
    tokenizer = AutoTokenizer.from_pretrained(spec['source_model'], trust_remote_code=True, local_files_only=True)
    for token, field in (('<|im_start|>', 'im_start_id'), ('<|im_end|>', 'eos_id'), ('<|endoftext|>', 'endoftext_id')):
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f'{token} must be one token')
        spec[field] = encoded[0]
    values = torch.load(prior / alias / 'precision-fp32/logits.pt', map_location='cpu', weights_only=True)
    if values.keys() != {point['id'] for point in points}:
        raise ValueError('prior FP32 vector points differ from frozen examples')
    peers = None
    for value in values.values():
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError('expected finite FP32 prior vectors')
        group = set(value.eq(value[spec['eos_id']]).nonzero().flatten().tolist())
        peers = group if peers is None else peers & group
    records = [json.loads(line) for line in (prior / alias / 'precision-fp32/scores.jsonl').read_text().splitlines()]
    markers = {value['id'] for record in records for name, value in record['endpoint']['tracked'].items()
               if 'first token' in name}
    spec.update(peer_ids=sorted(peers), candidate_ids=sorted(peers | markers | {
        spec['eos_id'], spec['im_start_id'], spec['endoftext_id']}),
        prior_run=str(prior), prior_fp32_peer_count=len(peers))
    if alias == 'shared':
        base = json.loads((prior / 'base/spec.json').read_text())
        spec['base_source'] = str(artifact_path(base['source_model']))
        spec['mapping_path'] = str(ROOT / 'models/Qwen3-1.7B-Base-PGCA-Shared/new2old_token_id.json')
    for point in points:
        if point['input_ids'][point['eos_position']] != spec['eos_id']:
            raise ValueError('frozen EOS position disagrees with tokenizer')
    write_json(output / 'spec.json', spec)
    write_json(output / 'samples.json', {'points': points, 'saved_loss_settings': samples['saved_loss_settings'],
                                        'source': str(prior / alias / 'samples.json')})
    return spec


def worker(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    output = args.root / args.stage
    output.mkdir(exist_ok=True)
    try:
        spec = json.loads((args.root / 'spec.json').read_text())
        if args.stage == 'rows':
            write_json(output / 'rows.json', rows.audit(spec))
        else:
            import torch
            from importlib.metadata import version
            torch.manual_seed(42)
            model, tokenizer, metadata = load_probe_model(spec, args.stage, args.device)
            template, _ = template_from(Path(spec['source_model']), Path(spec['training_args']), train=True)
            if template.tokenizer.get_vocab() != tokenizer.get_vocab():
                raise ValueError('runtime tokenizer and reconstructed template differ')
            metadata.update(runtime={**runtime(), 'peft': version('peft')}, variant=args.stage,
                model_class=type(model).__name__, dtype=str(model.dtype), device=args.device,
                base_input_requires_grad=raw_requires_grad(model.get_input_embeddings()),
                base_output_requires_grad=raw_requires_grad(model.get_output_embeddings()),
                grad_checkpointing={'enabled': True, 'use_reentrant': False})
            write_json(output / 'model.json', metadata)
            frozen = json.loads((args.root / 'samples.json').read_text())
            write_json(output / 'gradients.json', probe(model, template, frozen['points'], spec,
                output, args.device, frozen['saved_loss_settings']))
        write_json(output / 'status.json', {'state': 'complete', 'note': 'collection, not a training-repair acceptance'})
    except Exception as error:
        import traceback
        traceback.print_exc()
        write_json(output / 'status.json', {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise SystemExit(1)


def raw_requires_grad(module):
    from .gradients import raw_layer
    return raw_layer(module).weight.requires_grad


def summarize(run, aliases):
    import torch
    cells, diagnoses = [], {}
    for alias in aliases:
        root = run / alias
        for stage in STAGES:
            path = root / stage / 'status.json'
            state = json.loads(path.read_text()) if path.exists() else {'state': 'not_run'}
            cells.append({'model': alias, 'stage': stage, **state})
        diagnosis = {}
        path = root / 'rows/rows.json'
        if path.exists():
            data = json.loads(path.read_text())
            diagnosis['row_comparisons'] = {
                key: {'eos_equal_candidates': value['eos_equal_candidate_ids'],
                      'raw_argmax_eos_blocked': value['raw_argmax_eos_blocked_by_smaller_identical_row']}
                for key, value in data['artifacts'].items()}
            diagnosis['source_to_published'] = data['source_to_published']
        for stage in ('original', 'eos_row'):
            path = root / stage / 'gradients.json'
            if path.exists():
                diagnosis[stage] = json.loads(path.read_text())
        a, b = root / 'original/initial_logits.pt', root / 'eos_row/initial_logits.pt'
        if a.exists() and b.exists():
            left, right = (torch.load(path, map_location='cpu', weights_only=True) for path in (a, b))
            if left.keys() != right.keys():
                raise ValueError('initial intervention vector points differ')
            diagnosis['initial_logits_comparison'] = {point: metric(left[point], right[point], 'bfloat16') for point in left}
        diagnoses[alias] = diagnosis
    result = {'cells': cells, 'all_collected': all(cell['state'] == 'complete' for cell in cells),
              'diagnoses': diagnoses, 'optimizer_steps': 0, 'model_exports': 0,
              'scope': 'weight-row identity and one-Train-example gradient feasibility; no A/B training or repair claim'}
    write_json(run / 'summary.json', result)
    lines = ['# EOS输出行与梯度专项', '', '| 模型 | 阶段 | 状态 |', '|---|---|---|']
    lines += [f"| {cell['model']} | {cell['stage']} | {cell['state']} |" for cell in cells]
    lines += ['', '核对rows/rows.json及original/eos_row的gradients.json；行相同、梯度可达与训练修复成功分别解释。',
              '无优化器更新、模型导出或自动A/B训练。初始logits对照检查新参数是否从同一函数起步。']
    (run / 'summary.md').write_text('\n'.join(lines) + '\n')
    archive = run.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as handle:
        handle.add(run, arcname=run.name)
    print(f'[token-rows] download={archive}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--closeout-run', type=Path, default=ROOT / 'experiment/p0_03_closeout/runs/v0')
    parser.add_argument('--models', nargs='+', choices=('base', 'shared'), default=['base', 'shared'])
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run = new_run_directory(HERE / 'runs')
    write_json(run / 'experiment.json', {'task': 'EOS row/gradient mechanism', 'python': sys.executable,
        'prior_closeout_run': str(args.closeout_run), 'models': args.models, 'source_revision': source_revision(),
        'cpu_row_audits': len(args.models), 'gradient_variants': ['original', 'eos_row'],
        'losses_per_variant': ['full_sft', 'eos_only'], 'train_examples_per_backward': 1,
        'optimizer_steps': 0, 'model_exports': 0, 'seed': 42})
    print(f'[token-rows] run={run}', flush=True)
    try:
        for alias in args.models:
            root = run / alias
            root.mkdir()
            try:
                prepare(args.closeout_run.resolve(), alias, root)
            except Exception as error:
                for stage in STAGES:
                    write_json(root / stage / 'status.json', {'state': 'blocked', 'reason': str(error)})
                continue
            for stage in STAGES:
                output = root / stage
                output.mkdir()
                write_json(output / 'status.json', {'state': 'running'})
                command = [sys.executable, '-B', '-m', 'experiment.p0_03_token_rows.run', 'worker',
                           '--root', str(root), '--stage', stage, '--device', args.device]
                visible = os.environ.get('CUDA_VISIBLE_DEVICES')
                try:
                    if stage == 'rows':
                        os.environ['CUDA_VISIBLE_DEVICES'] = ''
                    launch(command, output)
                finally:
                    if visible is None:
                        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
                    else:
                        os.environ['CUDA_VISIBLE_DEVICES'] = visible
    finally:
        result = summarize(run, args.models)
    if not result['all_collected']:
        raise SystemExit(1)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        worker(sys.argv[2:])
    else:
        main()
