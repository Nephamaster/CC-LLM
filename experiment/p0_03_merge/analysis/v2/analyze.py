"""Reconcile downloaded original training, selection and lightweight Dev records."""
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
SPECS = {
    'base': ('Qwen3-1.7B-Base-INS', 'v0-20261125-151151', 1641, 'v0', 'instruction-od0n9552.log'),
    'shared': ('Qwen3-1.7B-Base-PGCA-Shared-CPT-INS', 'v1-20261124-195245', 1000, 'v1', 'instruction-dhupc0tn.log'),
}


def read(path):
    return json.loads(path.read_text())


def relative(path):
    return str(path.relative_to(ROOT))


def log_events(path):
    # Preserve physical line numbers: read_text universal-newline conversion
    # would expand carriage-return progress updates and disagree with rg lines.
    events = []
    for number, line in enumerate(path.read_bytes().decode().split('\n'), 1):
        match = re.search(r'\[dev-check\] passed=(\w+) full=(\w+) report=(\S+)', line)
        if match:
            step = int(re.search(r'checkpoint-(\d+)', match[3])[1])
            events.append({'kind': 'save_dev_check', 'line': number, 'step': step,
                           'passed': match[1] == 'True', 'full_audit': match[2] == 'True', 'report': match[3]})
        for marker in ('[checkpoint] best:', 'Received 2 death signal', 'KeyboardInterrupt',
                       'torch.OutOfMemoryError:', '[instruction] exit_code='):
            if marker in line:
                start = line.index(marker)
                events.append({'kind': marker, 'line': number, 'text': line[start:start + 300]})
    return events


def main():
    result = {'scope': 'downloaded historical training/selection/Dev records; no new GPU or training execution',
              'models': {}, 'checks': 'passed: all implemented reconciliation assertions'}
    for alias, (name, version, step, view, log_name) in SPECS.items():
        root = ROOT / 'outputs/train' / name
        run = root / 'adapters' / version
        checkpoint = run / f'checkpoint-{step}'
        args = read(run / 'args.json')
        checkpoint_args = read(checkpoint / 'args.json')
        for key in ('model', 'template', 'num_train_epochs', 'learning_rate', 'loss_scale',
                    'per_device_train_batch_size', 'gradient_accumulation_steps', 'dataset', 'val_dataset'):
            assert args[key] == checkpoint_args[key]
        state = read(checkpoint / 'trainer_state.json')
        assert state['global_step'] == state['best_global_step'] == step
        assert Path(state['best_model_checkpoint']).name == checkpoint.name
        logs = [json.loads(line) for line in (run / 'logging.jsonl').read_text().splitlines() if line]
        evaluations = [row for row in state['log_history'] if 'eval_loss' in row]
        all_logged_evals = [row for row in logs if 'eval_loss' in row]
        assert len(all_logged_evals) == len(evaluations)
        assert all(math.isfinite(row['eval_loss']) for row in evaluations)
        best = min(evaluations, key=lambda row: row['eval_loss'])
        assert best['step'] == step
        assert math.isclose(best['eval_loss'], state['best_metric'], abs_tol=1e-7)
        train = read(root / 'inputs' / view / 'train.report.json')
        dev = read(root / 'inputs' / view / 'dev.report.json')
        assert math.ceil(train['rows'] / 64) == state['max_steps']
        for row, logged in zip(evaluations, all_logged_evals):
            assert int(logged['global_step/max_steps'].split('/')[0]) == row['step']
            assert row['eval_supervised_tokens'] == logged['eval_supervised_tokens'] == dev['supervised_tokens']
            assert math.isclose(row['eval_loss'], logged['eval_loss'], abs_tol=1e-7)
        state_tokens = [(row['step'], row['train_supervised_tokens']) for row in state['log_history']
                        if 'train_supervised_tokens' in row]
        assert all(a[1] <= b[1] for a, b in zip(state_tokens, state_tokens[1:]))
        check_root = checkpoint / 'dev_check/v0'
        report = read(check_root / 'report.json')
        samples = [json.loads(line) for line in (check_root / 'samples.jsonl').read_text().splitlines() if line]
        assert len(samples) == report['groups']['instruction']['count'] == report['settings']['save_samples'] == 1
        assert report['completed'] and report['integrity_passed']
        assert not report['full_audit'] and not report['passed'] and not report['quality_passed']
        assert report['checks']['cache'] is None and report['checks']['adapter_effect'] is None
        sample = samples[0]
        assert sample['generated_tokens'] == len(sample['token_ids']) == sample['budget'] == 512
        assert not sample['stopped'] and not sample['im_end'] and sample['hit_limit'] and sample['repetition']
        assert sample['im_end_supervised'] and sample['prompt_matches_training']
        assert sample['reference_tokens'] > sample['budget'] and not sample['budget_covers_reference']
        tokenizer = read(root / f'benchmark-checkpoint-{step}' / 'tokenizer.json')
        special = {item['content']: item['id'] for item in tokenizer['added_tokens']}
        end_ids = [special[token] for token in ('<|im_end|>', '<|endoftext|>')]
        assert sample['im_end_id'] == end_ids[0]
        assert not set(sample['token_ids']) & set(end_ids)
        generation_config = read(root / f'benchmark-checkpoint-{step}' / 'generation_config.json')
        assert generation_config['eos_token_id'] == end_ids
        terminal = logs[-1]
        assert Path(terminal['best_model_checkpoint']).name == checkpoint.name
        assert Path(terminal['last_model_checkpoint']).name == checkpoint.name
        assert math.isclose(terminal['best_metric'], state['best_metric'], abs_tol=1e-7)
        events = log_events(root / 'adapters' / log_name)
        dev_events = [event for event in events if event['kind'] == 'save_dev_check']
        assert [event['step'] for event in dev_events] == ([500, 1000, 1500, 1641] if alias == 'base' else [500, 1000])
        assert all(not event['passed'] and not event['full_audit'] for event in dev_events)
        selection = read(run / 'checkpoint_selection.json') if (run / 'checkpoint_selection.json').exists() else None
        if alias == 'base':
            assert terminal['global_step'] == state['global_step'] == state['max_steps'] == 1641
            assert state['epoch'] == 1.
            train_end, = [row for row in logs if 'train_loss' in row]
            assert train_end['train_supervised_tokens'] == train['supervised_tokens'] == 55598759
            assert selection['reason'] == 'finite best metric' and selection['selection'] == 'best'
            assert selection['evaluations'] == selection['valid_evaluations'] == len(evaluations)
            assert Path(selection['checkpoint']).name == checkpoint.name
            assert Path((run / 'next_stage_model.txt').read_text().strip()).name == checkpoint.name
            assert any(event['kind'] == '[instruction] exit_code=' and 'exit_code=0' in event['text'] for event in events)
        else:
            assert terminal['global_step'] == 1295 > state['global_step']
            assert not any('train_loss' in row for row in logs)
            assert any(event['kind'] == 'KeyboardInterrupt' for event in events)
            assert any(event['kind'] == 'Received 2 death signal' for event in events)
            assert state_tokens[-1] == (1000, 41849159)
            assert selection is None and not (run / 'next_stage_model.txt').exists()
        late_counter = max((int(row['global_step/max_steps'].split('/')[0]), row['train_supervised_tokens'])
                           for row in logs if 'train_supervised_tokens' in row)
        earlier_missing = []
        for event in dev_events:
            folder = run / f"checkpoint-{event['step']}" / 'dev_check/v0'
            if not (folder / 'report.json').exists():
                earlier_missing.append(relative(folder / 'report.json'))
        result['models'][alias] = {
            'run': relative(run), 'selected_checkpoint_step': step,
            'checkpoint_epoch': state['epoch'], 'planned_max_steps': state['max_steps'],
            'runtime_last_global_step': terminal['global_step'],
            'prepared_train_targets_per_epoch': train['supervised_tokens'],
            'checkpoint_last_logged_target_count': {'step': state_tokens[-1][0], 'tokens': state_tokens[-1][1]},
            'checkpoint_target_count_exact_at_checkpoint_step': state_tokens[-1][0] == step,
            'last_run_counter': {'step': late_counter[0], 'tokens': late_counter[1]},
            'selected_train_targets_from_run_completion': train['supervised_tokens'] if alias == 'base' else None,
            'selected_target_fraction_of_prepared_epoch': 1. if alias == 'base' else state_tokens[-1][1] / train['supervised_tokens'],
            'evaluations': [{key: row[key] for key in ('step', 'epoch', 'eval_loss', 'eval_token_acc', 'eval_supervised_tokens')}
                            for row in evaluations],
            'selection_record': selection,
            'original_log': relative(root / 'adapters' / log_name), 'log_events': events,
            'dev_sample': {key: sample[key] for key in ('index', 'generated_tokens', 'reference_tokens', 'budget',
                            'budget_covers_reference', 'stopped', 'im_end', 'hit_limit', 'repetition',
                            'repeated_4gram_fraction', 'im_end_supervised', 'prompt_matches_training')},
            'missing_earlier_dev_reports': earlier_missing,
            'formal_instruction_selection_files': [relative(path) for path in root.rglob('instruction_selection.json')],
        }
    prior_oom = ROOT / 'outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/instruction-5tpqczsz.log'
    events = log_events(prior_oom)
    assert any(event['kind'] == 'torch.OutOfMemoryError:' for event in events)
    result['separate_prior_shared_attempt'] = {'log': relative(prior_oom), 'events': events,
                                              'note': 'v0 attempt with batch/GPU=4; not the v1 run whose checkpoint is evaluated'}
    (OUT / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'checks': result['checks'], 'models': {
        alias: {'checkpoint': value['selected_checkpoint_step'], 'runtime_last_step': value['runtime_last_global_step'],
                'save_dev_failures': len([e for e in value['log_events'] if e['kind'] == 'save_dev_check'])}
        for alias, value in result['models'].items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
