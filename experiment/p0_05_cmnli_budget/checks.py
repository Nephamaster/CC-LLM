"""Real tiny-model EOS/length traces; production's official-size guard stays strict."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment.p0_01_generation.records import write_json
from experiment.p0_02_official import checks as fixture
from experiment.p0_02_official.worker import render
from scripts.evaluation.lmeh.tasks.clue_core import utils
from . import run, worker


class BudgetChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Checks.setUpClass.__func__(cls)
        config = json.loads((cls.model_path / 'config.json').read_text())
        config['max_position_embeddings'] = 2048
        write_json(cls.model_path / 'config.json', config)
        cls.snapshot = {p.name: p.read_bytes() for p in cls.model_path.iterdir() if p.is_file()}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setup_run(self, name, baseline=''):
        target = self.root / name
        (target / 'inputs').mkdir(parents=True)
        cases = []
        for index in range(8):
            doc = {'sentence1': f'甲{index}', 'sentence2': '乙', 'label': index % 3}
            messages = [{'role': 'user', 'content': utils.cmnli_prompt(doc)}]
            prompt, ids = render(self.tokenizer, messages)
            cases.append({'id': f'cmnli/{index}', 'kind': 'generation', 'benchmark': 'clue_v2_cmnli',
                'messages': messages, 'document': doc, 'reference': utils.cmnli_target(doc),
                'historical_prompt': prompt, 'historical_prompt_ids': ids, 'historical_128_text': baseline,
                'generation': {'max_gen_toks': 512, 'until': [], 'do_sample': False, 'temperature': 0.}})
        (target / 'inputs/cases.jsonl').write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in cases))
        write_json(target / 'inputs/inputs.json', {
            'native_template_sha256': hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest()})
        return target

    def collect_fixture(self, target, **kwargs):
        with patch('experiment.p0_02_official.worker.OFFICIAL_SHAPE',
                   {'model_type': 'qwen3', 'hidden_size': 16, 'num_hidden_layers': 1}):
            worker.collect(target, self.model_path, 'cpu', **kwargs)
        write_json(target / 'status.json', {'state': 'complete'})

    def test_frozen_real_eight_cases_and_extractor_remain_exact(self):
        cases = run.rows(run.HERE / 'cases.jsonl')
        info = json.loads((run.HERE / 'inputs.json').read_text())
        self.assertEqual([c['id'] for c in cases], [f'cmnli/{i}' for i in range(8)])
        self.assertEqual(hashlib.sha256((run.HERE / 'cases.jsonl').read_bytes()).hexdigest(), info['cases_sha256'])
        for case in cases:
            self.assertEqual(case['messages'], [{'role': 'user', 'content': utils.cmnli_prompt(case['document'])}])
            self.assertEqual(case['reference'], utils.cmnli_target(case['document']))
            self.assertIn('<think>\n\n</think>', case['historical_prompt'])
        self.assertEqual(utils.first_capital('The answer is B'), 'T')

    def test_real_harness_both_budgets_capture_eos_and_leave_model_unchanged(self):
        from transformers.generation.stopping_criteria import EosTokenCriteria
        previous = EosTokenCriteria.__call__
        target = self.setup_run('eos')
        self.collect_fixture(target)
        summary = run.summarize(target)
        self.assertTrue(summary['complete'])
        self.assertTrue(summary['all_pairs_controlled'])
        self.assertEqual(summary['baseline_128_text_matches'], 8)
        self.assertTrue(all(p['same_prompt_ids'] and p['same_generated_prefix'] and p['reproduces_v3_128_text'] for p in summary['pairs']))
        for budget in (128, 512):
            self.assertEqual(summary['budgets'][str(budget)]['eos_events'], 8)
            for record in run.rows(target / f'budget{budget}/generations.jsonl'):
                self.assertEqual(record['generated_ids'], [self.tokenizer.eos_token_id])
                self.assertEqual(record['generated_length'], 1)
                self.assertTrue(record['effective_config_observed'])
                self.assertEqual(record['effective_generation_config']['do_sample'], False)
        self.assertIs(EosTokenCriteria.__call__, previous)
        self.assertEqual({p.name: p.read_bytes() for p in self.model_path.iterdir() if p.is_file()}, self.snapshot)
        data = run.rows(target / 'budget512/generations.jsonl')
        data[0]['generated_ids'] = [self.tokenizer.pad_token_id]
        (target / 'budget512/generations.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in data))
        changed = run.summarize(target)
        self.assertTrue(changed['complete'])  # Collection status is separate from a controlled comparison.
        self.assertFalse(changed['all_pairs_controlled'])

    def test_real_harness_length_stops_and_128_512_raw_prefixes(self):
        import torch
        from scripts.evaluation.ppl.evaluate import load_model
        model, tokenizer, loading = load_model(str(self.model_path), 'bfloat16', 'cpu', 'sdpa')
        with torch.no_grad():
            model.lm_head.weight.zero_()
            model.lm_head.weight[tokenizer.encode('A', add_special_tokens=False)[0]].fill_(1.)
        target = self.setup_run('length', baseline='A' * 128)
        with patch('scripts.evaluation.ppl.evaluate.load_model', return_value=(model, tokenizer, loading)):
            self.collect_fixture(target)
        summary = run.summarize(target)
        self.assertTrue(summary['complete'])
        self.assertTrue(summary['all_pairs_controlled'])
        self.assertEqual([summary['budgets'][str(b)]['budget_only'] for b in (128, 512)], [8, 8])
        self.assertTrue(all(pair['lengths'] == [128, 512] and pair['same_generated_prefix'] for pair in summary['pairs']))
        self.assertEqual([summary['budgets'][str(b)]['valid_choices'] for b in (128, 512)], [8, 8])

    def test_prompt_id_mismatch_rejected_before_model_load(self):
        target = self.setup_run('wrong-ids')
        cases = run.rows(target / 'inputs/cases.jsonl')
        cases[0]['historical_prompt_ids'].append(999)
        (target / 'inputs/cases.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in cases))
        with patch('scripts.evaluation.ppl.evaluate.load_model', side_effect=AssertionError('must not load weights')):
            with self.assertRaisesRegex(ValueError, 'prompt text/IDs differ'):
                self.collect_fixture(target)

    def test_real_size_guard_rejects_fixture_without_test_patch(self):
        target = self.setup_run('wrong-model')
        with self.assertRaisesRegex(ValueError, 'official'):
            worker.collect(target, self.model_path, 'cpu')

    def test_failed_worker_keeps_results_without_creating_archive(self):
        here = self.root / 'launcher'
        here.mkdir()
        for name in ('cases.jsonl', 'inputs.json'):
            (here / name).write_bytes((run.HERE / name).read_bytes())
        with patch.object(run, 'HERE', here), patch.object(run, 'tool_signature', return_value={}), \
             patch.object(run.subprocess, 'run', return_value=SimpleNamespace(returncode=9)):
            self.assertEqual(run.main(['--model', str(self.model_path), '--device', 'cpu']), 1)
        summary = json.loads((here / 'runs/v0/summary.json').read_text())
        self.assertFalse(summary['complete'])
        self.assertEqual(summary['worker']['exit_code'], 9)
        self.assertTrue((here / 'runs/v0/worker.log').is_file())
        self.assertFalse((here / 'runs/v0.tar.gz').exists())

    def test_corrupt_frozen_json_keeps_error_summary_without_archive(self):
        here = self.root / 'corrupt-input'
        here.mkdir()
        (here / 'cases.jsonl').write_text('{incomplete')
        (here / 'inputs.json').write_bytes((run.HERE / 'inputs.json').read_bytes())
        with patch.object(run, 'HERE', here), self.assertRaisesRegex(ValueError, 'frozen inputs changed'):
            run.main(['--model', str(self.model_path), '--device', 'cpu'])
        summary = json.loads((here / 'runs/v0/summary.json').read_text())
        self.assertFalse(summary['complete'])
        self.assertIn('summary_error', summary)
        self.assertTrue((here / 'runs/v0/status.json').is_file())
        self.assertFalse((here / 'runs/v0.tar.gz').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
