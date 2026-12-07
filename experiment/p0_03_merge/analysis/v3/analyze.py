"""Audit early/final saved Dev examples without extrapolating EOS learning."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
SPECS = {
    'base': ('Qwen3-1.7B-Base-INS', 'v0-20261125-151151', 1641),
    'shared': ('Qwen3-1.7B-Base-PGCA-Shared-CPT-INS', 'v1-20261124-195245', 1000),
}


def read(path):
    return json.loads(path.read_text())


def main():
    output = {'scope': 'four historical saved-checkpoint generations of one common long Dev example',
              'models': {}, 'checks': 'passed: identity, EOS IDs, 4gram counts, budget and report reconciliation'}
    common_messages = common_reference = None
    for alias, (name, run_name, final) in SPECS.items():
        root = ROOT / 'outputs/train' / name
        run = root / 'adapters' / run_name
        state = read(run / f'checkpoint-{final}/trainer_state.json')
        evaluations = {row['step']: row for row in state['log_history'] if 'eval_loss' in row}
        added = read(root / f'benchmark-checkpoint-{final}/tokenizer.json')['added_tokens']
        special = {row['content']: row['id'] for row in added}
        end_ids = {special[name] for name in ('<|im_end|>', '<|endoftext|>')}
        stages = []
        for step in (500, final):
            folder = run / f'checkpoint-{step}/dev_check/v0'
            report = read(folder / 'report.json')
            samples = [json.loads(line) for line in (folder / 'samples.jsonl').read_text().splitlines() if line]
            assert len(samples) == report['settings']['save_samples'] == 1
            sample = samples[0]
            if common_messages is None:
                common_messages, common_reference = sample['messages'], sample['reference']
            assert sample['messages'] == common_messages and sample['reference'] == common_reference
            assert sample['messages'][-1]['content'] == sample['reference']
            assert sample['index'] == 0 and sample['channel'] == 'instruction'
            ids = sample['token_ids']
            assert len(ids) == sample['generated_tokens'] == sample['budget'] == 512
            assert sample['last_token_id'] == ids[-1]
            assert not end_ids & set(ids)
            assert sample['im_end_id'] == special['<|im_end|>']
            assert not sample['stopped'] and not sample['im_end'] and sample['hit_limit']
            assert sample['reference_tokens'] == (1481 if alias == 'base' else 2190)
            assert not sample['budget_covers_reference'] and sample['reference_tokens'] > sample['budget']
            assert sample['im_end_supervised'] and sample['prompt_matches_training']
            grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
            duplicates = len(grams) - len(set(grams))
            fraction = duplicates / len(grams)
            assert math.isclose(fraction, sample['repeated_4gram_fraction'], abs_tol=1e-15)
            assert sample['repetition'] == (fraction > .5)
            assert sample['repetition'] == (alias != 'base' or step != 500)
            assert not sample['abnormal']
            markers = {marker: sample['raw'].count(marker) for marker in ('魔龙令牌', '𫟦')}
            assert not any(markers.values())
            assert report['completed'] and report['integrity_passed'] and not report['full_audit']
            assert not report['passed'] and not report['quality_passed']
            group = report['groups']['instruction']
            assert group['count'] == 1
            for key in ('stopped', 'im_end', 'hit_limit', 'repetition', 'abnormal'):
                assert group[key + '_rate'] == float(sample[key])
            assert report['checks'] == {'im_end_supervision': True, 'prompt_alignment': True,
                                        'cache': None, 'adapter_effect': None}
            failed = [key for key in ('stopped_rate', 'im_end_rate')
                      if group[key] < report['settings']['min_stop_rate']]
            failed += [key for key in ('hit_limit_rate', 'repetition_rate', 'abnormal_rate')
                       if group[key] > report['settings']['max_bad_rate']]
            stages.append({'step': step, 'epoch': evaluations[step]['epoch'],
                           'eval_loss': evaluations[step]['eval_loss'],
                           'report': str((folder / 'report.json').relative_to(ROOT)),
                           'samples': str((folder / 'samples.jsonl').relative_to(ROOT)),
                           'generated_tokens': len(ids), 'reference_tokens': sample['reference_tokens'],
                           'repetition_flag': sample['repetition'], 'fourgram_total': len(grams),
                           'fourgram_unique': len(set(grams)), 'fourgram_duplicates_after_first': duplicates,
                           'fourgram_duplicate_fraction': fraction, 'failed_policy_items': failed,
                           'markers': markers, 'eos_count': 0, 'use_cache': sample['use_cache']})
        assert stages[1]['fourgram_duplicate_fraction'] > stages[0]['fourgram_duplicate_fraction']
        assert stages[1]['eval_loss'] < stages[0]['eval_loss']
        output['models'][alias] = {'same_messages_and_reference': True, 'stages': stages,
                                  'interpretation_limit': 'one long example, clipped below reference length; no early EOS distribution or marker-onset evidence'}
    output['common_example'] = {'index': 0, 'same_messages_across_all_four': True,
                                'reference_characters': len(common_reference), 'distinct_dev_examples': 1,
                                'saved_generations': 4}
    (OUT / 'audit.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'checks': output['checks'], 'examples': output['common_example'],
                      'duplicate_counts': {alias: [stage['fourgram_duplicates_after_first'] for stage in model['stages']]
                                           for alias, model in output['models'].items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
