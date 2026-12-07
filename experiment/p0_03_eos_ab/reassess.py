"""Read-only, precision-aligned reevaluation of an existing completed A/B run."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tarfile

from experiment.p0_01_generation.worker import runtime
from experiment.p0_03_eos.common import ROOT, template_from, write_json
from experiment.p0_03_eos.run import launch, source_revision
from experiment.p0_03_merge.run import artifact_path
from experiment.p0_03_token_rows.gradients import load_probe_model
from scripts.evaluation.ppl.evaluate import load_model
from scripts.evaluation.runs import new_run_directory
from .evaluate import anchor_generations, anchors, bare_eval, candidate_gates, evaluate, precision_state
from .run import archive_filter
from .train import check_saved_state
from .verify import compare, compare_generation

HERE = Path(__file__).resolve().parent
GROUPS = ('before', 'A', 'B')


def all_close(values):
    return bool(values) and all(value['numeric_close'] and value['argmax_same'] for value in values.values())


def collect(run, group, device):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    source = Path(json.loads((run / 'experiment.json').read_text())['source_run'])
    data = json.loads((run / 'data.json').read_text())
    set_seed(data['settings']['seed'])
    spec, output = data['spec'], run / group
    if group == 'before':
        model, tokenizer, _ = load_probe_model(spec, 'original', device)
    else:
        base, tokenizer, _ = load_model(spec['source_model'], 'bfloat16', device, 'sdpa')
        model = PeftModel.from_pretrained(base, str(source / group / 'adapter'),
                                         is_trainable=False, local_files_only=True)
    model.requires_grad_(False)
    model = bare_eval(model)
    template, _ = template_from(Path(spec['source_model']), Path(spec['training_args']), train=True)
    if tokenizer.get_vocab() != template.tokenizer.get_vocab():
        raise ValueError('saved template and current source tokenizer differ')
    write_json(output / 'model.json', {'group': group, 'source_run': str(source),
        'adapter': spec['adapter'] if group == 'before' else str(source / group / 'adapter'),
        'runtime': {**runtime(), **{name: version(name) for name in ('accelerate', 'peft')}},
        'precision_context': precision_state(model), 'optimizer_steps': 0,
        'seed': data['settings']['seed'],
        'trainable_elements': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'float32_matmul_precision': torch.get_float32_matmul_precision()})
    values = anchors(model, data['anchors'])
    torch.save(values, output / 'bare_logits.pt')
    checks = {'current_precision_context': precision_state(model)}
    if group == 'before':
        reference = torch.load(source / 'A/initial_logits.pt', map_location='cpu', weights_only=True)
        checks['prior_initial_bare'] = compare(reference, values, 'bfloat16')
        checks['identity_checks_pass'] = all_close(checks['prior_initial_bare'])
    else:
        saved = check_saved_state(model, source / group / 'adapter')
        if saved != json.loads((source / group / 'saved_state.json').read_text()):
            raise ValueError('adapter state layout differs from original run')
        checks['saved_state'] = saved
        old_trained = torch.load(source / group / 'final_logits.pt', map_location='cpu', weights_only=True)
        old_reload = torch.load(source / group / 'verify/reload_logits.pt', map_location='cpu', weights_only=True)
        checks['old_trained_vs_current_bare'] = compare(old_trained, values, 'bfloat16')
        checks['old_bare_reload_vs_current_bare'] = compare(old_reload, values, 'bfloat16')
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            amp = anchors(model, data['anchors'])
        torch.save(amp, output / 'explicit_amp_logits.pt')
        checks['old_trained_vs_explicit_amp'] = compare(old_trained, amp, 'bfloat16')
        metadata = source / group / 'eval_precision.json'
        if metadata.exists():
            original_context = json.loads(metadata.read_text())
            if original_context.get('reference_context') != 'bare_hf':
                raise ValueError('unknown declared reference context; do not infer a passing path')
            checks['reference_context'] = 'declared_bare_hf'
            aligned = checks['old_trained_vs_current_bare']
        else:
            checks['reference_context'] = 'legacy_post_training_amp_expected; both candidate comparisons retained'
            aligned = checks['old_trained_vs_explicit_amp']
        checks['aligned_original_reference_pass'] = all_close(aligned)
        current_generation = anchor_generations(model, tokenizer, data)
        original_generation = json.loads((source / group / 'anchor_generation.json').read_text())
        checks['native_anchor_generation'] = compare_generation(original_generation, current_generation)
        write_json(output / 'anchor_generation.json', current_generation)
        prior = json.loads((source / group / 'verify/verification.json').read_text())
        fp32_pass = all(all_close(prior[key]) for key in ('fp32_merge', 'fp32_disk_reload'))
        fp32_pass = fp32_pass and prior['native_tied'] and prior['native_eos_row_matches_saved_adapter']
        checks['prior_fp32_verification'] = {'reused_from': str(source / group / 'verify/verification.json'),
            'numeric_pass': fp32_pass, 'generation_pass': prior['generation_checks_pass'],
            'rerun_this_time': False}
        checks['identity_checks_pass'] = (checks['aligned_original_reference_pass'] and
            all_close(checks['old_bare_reload_vs_current_bare']) and
            all(value['same_ids'] for value in checks['native_anchor_generation'].values()))
        checks['roundtrip_pass'] = checks['identity_checks_pass'] and fp32_pass and prior['generation_checks_pass']
    # Explicit autocast was confined to the two diagnostic anchors. All primary
    # scores and all fresh free generations below use the same bare HF route.
    bare_eval(model)
    write_json(output / 'precision_checks.json', checks)
    evaluate(model, tokenizer, template, data, output / 'evaluation')


def summarize(run):
    info = json.loads((run / 'experiment.json').read_text())
    cells, evaluations, checks = [], {}, {}
    for group in GROUPS:
        root = run / group
        path = root / 'status.json'
        state = json.loads(path.read_text()) if path.exists() else {'state': 'not_run'}
        cells.append({'group': group, **state})
        if (root / 'evaluation/metrics.json').exists():
            evaluations[group] = json.loads((root / 'evaluation/metrics.json').read_text())
        if (root / 'precision_checks.json').exists():
            checks[group] = json.loads((root / 'precision_checks.json').read_text())
    result = {'task': 'read-only precision-aligned reassessment', 'source_run': info['source_run'],
        'cells': cells, 'all_collected': all(cell['state'] == 'complete' for cell in cells),
        'optimizer_steps': 0, 'new_adapters': 0, 'full_model_exports': 0,
        'evaluations': evaluations, 'precision_checks': checks,
        'generation_reuse': False, 'semantic_review': 'fresh paired answers require review; no automatic publication',
        'formal_publication': False}
    if len(evaluations) == len(checks) == 3:
        settings = json.loads((run / 'data.json').read_text())['settings']
        source_summary = json.loads((Path(info['source_run']) / 'summary.json').read_text())
        initial = source_summary['initial_comparison']
        gates = candidate_gates(settings, evaluations['before'], evaluations['A'], evaluations['B'],
            all_close(initial) and checks['before']['identity_checks_pass'],
            all(checks[arm]['roundtrip_pass'] for arm in ('A', 'B')))
        result.update(automated_gates=gates, automated_gates_pass=all(gates.values()))
    write_json(run / 'summary.json', result)
    lines = ['# A/B只读复评（0训练更新）', '', f"原训练结果：{info['source_run']}",
             '', '| 组 | 状态 |', '|---|---|']
    lines += [f"| {cell['group']} | {cell['state']} |" for cell in cells]
    if 'automated_gates' in result:
        lines += ['', '| 原门槛 | 结果 |', '|---|---|']
        lines += [f'| {key} | {value} |' for key, value in result['automated_gates'].items()]
    lines += ['', '原训练目录和门槛不变；仅统一推理上下文后重新评价。自由生成是本轮新执行，FP32导出检查明确复用。',
              '本轮未训练、未保存adapter、未导出整模型；不自动加步数或发布。']
    (run / 'summary.md').write_text('\n'.join(lines) + '\n')
    archive = run.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as handle:
        handle.add(run, arcname=run.name, filter=archive_filter)
    print(f'[EOS reassess] download={archive}', flush=True)
    return result


def worker(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--group', choices=GROUPS, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    output = args.run / args.group
    try:
        collect(args.run, args.group, args.device)
        write_json(output / 'status.json', {'state': 'complete', 'optimizer_steps': 0})
    except Exception as error:
        import traceback
        traceback.print_exc()
        write_json(output / 'status.json', {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=HERE / 'runs/v0')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('read-only reassessment requires one process/GPU')
    source = args.source_run.resolve()
    run = new_run_directory(HERE / 'runs')
    write_json(run / 'experiment.json', {'task': 'read-only precision-aligned reassessment',
        'source_run': str(source), 'python': sys.executable, 'source_revision': source_revision(),
        'optimizer_steps': 0, 'new_adapters': 0, 'full_model_exports': 0,
        'primary_precision': 'bare HF; explicit bf16 autocast only reconstructs legacy anchor reference'})
    print(f'[EOS reassess] source={source} output={run}', flush=True)
    try:
        try:
            original = json.loads((source / 'data.json').read_text())
            if 'train' not in original or 'schedule' not in original:
                raise ValueError('source must be the original trained A/B run, not a previous reassessment')
            if not json.loads((source / 'summary.json').read_text())['all_collected']:
                raise ValueError('source A/B execution is incomplete')
            spec = dict(original['spec'])
            for key in ('source_model', 'published_model', 'adapter', 'training_args', 'sft_report'):
                spec[key] = str(artifact_path(spec[key]))
            frozen = {key: original[key] for key in ('settings', 'dev', 'generation_ids', 'anchors')}
            frozen['spec'] = spec
            write_json(run / 'data.json', frozen)
        except Exception as error:
            for group in GROUPS:
                write_json(run / group / 'status.json', {'state': 'blocked', 'reason': str(error), 'optimizer_steps': 0})
        else:
            for group in GROUPS:
                output = run / group
                output.mkdir()
                if group != 'before' and not (source / group / 'adapter/adapter_model.safetensors').exists():
                    write_json(output / 'status.json', {'state': 'blocked', 'reason': 'source trained adapter absent', 'optimizer_steps': 0})
                    continue
                write_json(output / 'status.json', {'state': 'running', 'optimizer_steps': 0})
                launch([sys.executable, '-B', '-m', 'experiment.p0_03_eos_ab.reassess', 'worker',
                        '--run', str(run), '--group', group, '--device', args.device], output)
    finally:
        result = summarize(run)
    if not result['all_collected']:
        raise SystemExit(1)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        worker(sys.argv[2:])
    else:
        main()
