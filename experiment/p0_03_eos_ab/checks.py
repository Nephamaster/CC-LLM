"""Actual tiny-model A/B optimizer updates and serialized merge round trip."""
import json
from pathlib import Path
import tarfile
import unittest


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from experiment.p0_03_token_rows.checks import Checks as Fixture
        from experiment.p0_03_token_rows.gradients import load_probe_model
        from .evaluate import anchors
        Fixture.setUpClass()
        cls.fixture, cls.root = Fixture, Fixture.root
        fx = Fixture.fixture
        for source in (fx.source, fx.published):
            path = source / 'generation_config.json'
            config = json.loads(path.read_text())
            config.pop('forced_eos_token_id', None)
            path.write_text(json.dumps(config))
        dev = [{'messages': [{'role': 'user', 'content': f'heldout question {i}'},
                            {'role': 'assistant', 'content': f'Answer {i}.'}]} for i in range(30)]
        fx.paths['dev'].write_text(''.join(json.dumps(row) + '\n' for row in dev))
        cls.mechanism = cls.root / 'mechanism'
        (cls.mechanism / 'base/original').mkdir(parents=True)
        (cls.mechanism / 'base/spec.json').write_text(json.dumps(Fixture.spec))
        points = [point for point in fx.samples['points'] if point['generate']]
        (cls.mechanism / 'base/samples.json').write_text(json.dumps({'points': points}))
        model, _, _ = load_probe_model(Fixture.spec, 'original', 'cpu')
        model.eval()
        torch.save(anchors(model, points), cls.mechanism / 'base/original/initial_logits.pt')
        from .data import DEFAULTS
        cls.settings = {**DEFAULTS, 'train_size': 4, 'dev_size': 3, 'generation_cases': 2,
                        'max_length': 256, 'generation_budget': 32, 'max_reference_tokens': 16,
                        'steps': 2, 'accumulation': 2, 'learning_rate': 1e-3, 'warmup_steps': 1}

    @classmethod
    def tearDownClass(cls):
        cls.fixture.tearDownClass()

    def test_data_split_order_and_original_decoding_guard(self):
        from .data import prepare
        path = self.root / 'prepared.json'
        data = prepare(self.mechanism, path, self.settings)
        self.assertEqual(len(data['schedule']), 4)
        self.assertEqual(len(data['dev']), 3)
        self.assertTrue(all(point['line'] > 11 for point in data['dev']))
        self.assertFalse({tuple(point['input_ids']) for point in data['train']} &
                         {tuple(point['input_ids']) for point in data['dev']})
        repeat = prepare(self.mechanism, self.root / 'prepared2.json', self.settings)
        self.assertEqual(data, repeat)
        self.assertEqual(len(data['generation_ids']), 2)
        config_path = self.fixture.fixture.published / 'generation_config.json'
        original = config_path.read_text()
        try:
            config = json.loads(original)
            config['forced_eos_token_id'] = 0
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'decoding'):
                prepare(self.mechanism, self.root / 'invalid.json', self.settings)
        finally:
            config_path.write_text(original)

    def test_full_entry_updates_both_arms_and_roundtrips_without_source_changes(self):
        from unittest.mock import patch
        from .run import main
        source = self.fixture.fixture.source / 'model.safetensors'
        adapter = self.fixture.fixture.adapter / 'adapter_model.safetensors'
        source_before, adapter_before = source.read_bytes(), adapter.read_bytes()
        folder = self.root / 'experiment'
        with patch('experiment.p0_03_eos_ab.run.HERE', folder), \
             patch('experiment.p0_03_eos_ab.run.DEFAULTS', self.settings), \
             patch('sys.argv', ['eos-ab', '--mechanism-run', str(self.mechanism), '--device', 'cpu']):
            main()
        run = folder / 'runs/v0'
        result = json.loads((run / 'summary.json').read_text())
        self.assertTrue(result['all_collected'])
        self.assertTrue(all(row['exact_logits'] for row in result['initial_comparison'].values()))
        self.assertEqual(source.read_bytes(), source_before)
        self.assertEqual(adapter.read_bytes(), adapter_before)
        self.assertTrue(result['arms']['A']['training']['final_geometry']['effective_eos_equals_im_start'])
        self.assertFalse(result['arms']['B']['training']['final_geometry']['effective_eos_equals_im_start'])
        for arm in ('A', 'B'):
            info = result['arms'][arm]
            self.assertEqual(info['training']['optimizer_steps'], 2)
            self.assertEqual(info['training']['microbatches'], 4)
            self.assertTrue(info['verification']['numeric_checks_pass'])
            self.assertTrue(info['verification']['generation_checks_pass'])
            self.assertTrue(all(row['exact_logits'] for row in info['verification']['adapter_reload'].values()))
            precision = json.loads((run / arm / 'eval_precision.json').read_text())
            self.assertTrue(precision['before_cleanup']['outer_amp_wrapper'])
            self.assertFalse(precision['after_cleanup']['outer_amp_wrapper'])
            self.assertFalse(precision['after_cleanup']['base_amp_wrapper'])
            self.assertEqual(len(info['verification']['adapter_state']['token_row_keys']), int(arm == 'B'))
            self.assertTrue((run / arm / 'adapter/adapter_model.safetensors').exists())
            self.assertEqual(len((run / arm / 'after/generation.jsonl').read_text().splitlines()), 2)
        a = (run / 'A/exposure.jsonl').read_text()
        self.assertEqual(a, (run / 'B/exposure.jsonl').read_text())
        self.assertFalse(any(path.is_file() for path in (run / '_scratch').rglob('*')))
        with tarfile.open(folder / 'runs/v0.tar.gz') as archive:
            names = archive.getnames()
            self.assertFalse(any(name.endswith('.safetensors') for name in names))
            self.assertFalse(any('_scratch' in name for name in names))
            self.assertIn('v0/B/verify/fp32_reloaded.pt', names)
        # Simulate the old reference layout without changing the saved adapters:
        # missing precision metadata and post-training anchors measured under AMP.
        import torch
        from peft import PeftModel
        from scripts.evaluation.ppl.evaluate import load_model
        from .evaluate import anchors
        data = json.loads((run / 'data.json').read_text())
        for arm in ('A', 'B'):
            base, _, _ = load_model(data['spec']['source_model'], 'bfloat16', 'cpu', 'sdpa')
            model = PeftModel.from_pretrained(base, str(run / arm / 'adapter')).eval()
            with torch.autocast('cpu', dtype=torch.bfloat16):
                amp = anchors(model, data['anchors'])
            torch.save(amp, run / arm / 'final_logits.pt')
            (run / arm / 'eval_precision.json').unlink()
        snapshot = {str(p.relative_to(run)): p.read_bytes() for p in run.rglob('*') if p.is_file()}
        from .reassess import main as reassess_main
        with patch('experiment.p0_03_eos_ab.reassess.HERE', folder), \
             patch('sys.argv', ['reassess', '--source-run', str(run), '--device', 'cpu']):
            reassess_main()
        fresh = folder / 'runs/v1'
        result = json.loads((fresh / 'summary.json').read_text())
        self.assertTrue(result['all_collected'])
        self.assertEqual(result['optimizer_steps'], 0)
        self.assertEqual(result['new_adapters'], 0)
        for group in ('before', 'A', 'B'):
            context = result['evaluations'][group]['precision_context']
            self.assertFalse(any(context[key] for key in ('outer_amp_wrapper', 'base_amp_wrapper', 'autocast_cpu', 'autocast_cuda')))
            self.assertEqual(result['evaluations'][group]['rows'], 3)
            self.assertEqual(result['evaluations'][group]['generation_cases'], 2)
        for arm in ('A', 'B'):
            checks = result['precision_checks'][arm]
            self.assertTrue(checks['identity_checks_pass'])
            self.assertTrue(all(row['exact_logits'] for row in checks['old_trained_vs_explicit_amp'].values()))
            self.assertFalse((fresh / arm / 'adapter').exists())
        self.assertEqual(snapshot, {str(p.relative_to(run)): p.read_bytes() for p in run.rglob('*') if p.is_file()})
        self.assertFalse((fresh / '_scratch').exists())

    def test_precision_guard_rejects_amp_and_unwrap_removes_it(self):
        import torch
        from accelerate import Accelerator
        from experiment.p0_03_token_rows.gradients import load_probe_model
        from .evaluate import bare_eval, precision_state
        model, _, _ = load_probe_model(self.fixture.spec, 'original', 'cpu')
        accelerator = Accelerator(cpu=True, mixed_precision='bf16')
        model = accelerator.prepare_model(model)
        with self.assertRaisesRegex(ValueError, 'without AMP'):
            bare_eval(model)
        model = bare_eval(model, accelerator)
        self.assertFalse(precision_state(model)['outer_amp_wrapper'])
        with torch.autocast('cpu', dtype=torch.bfloat16):
            with self.assertRaisesRegex(ValueError, 'without AMP'):
                bare_eval(model)

    def test_missing_input_stays_blocked_and_archived(self):
        from unittest.mock import patch
        from .run import main
        folder = self.root / 'blocked'
        with patch('experiment.p0_03_eos_ab.run.HERE', folder), \
             patch('sys.argv', ['eos-ab', '--mechanism-run', str(self.root / 'missing')]):
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 1)
        data = json.loads((folder / 'runs/v0/summary.json').read_text())
        self.assertTrue(all(row['state'] == 'blocked' for row in data['cells']))
        self.assertTrue((folder / 'runs/v0.tar.gz').exists())

    def test_insufficient_scratch_blocks_before_training(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from .run import main
        folder = self.root / 'no-disk'
        with patch('experiment.p0_03_eos_ab.run.HERE', folder), \
             patch('experiment.p0_03_eos_ab.run.DEFAULTS', self.settings), \
             patch('experiment.p0_03_eos_ab.run.shutil.disk_usage', return_value=SimpleNamespace(free=0)), \
             patch('experiment.p0_03_eos_ab.run.launch', side_effect=AssertionError('must not launch training')), \
             patch('sys.argv', ['eos-ab', '--mechanism-run', str(self.mechanism), '--device', 'cpu']):
            with self.assertRaises(SystemExit):
                main()
        result = json.loads((folder / 'runs/v0/summary.json').read_text())
        self.assertTrue(all(row['state'] == 'blocked' for row in result['cells']))

    def test_always_eos_does_not_pass_automated_gates(self):
        import torch
        from .run import summarize
        folder = self.root / 'always-eos'
        (folder / 'A/before').mkdir(parents=True)
        (folder / 'B').mkdir()
        (folder / 'data.json').write_text(json.dumps({'settings': self.settings}))
        metric = {'row_geometry': {'effective_eos_equals_im_start': False}, 'endpoint_im_end_rate': 1.,
                  'negative_eos_rate': 1., 'im_end_rate': 1., 'empty_eos_rate': 1.,
                  'hit_limit_rate': 0., 'repetition_rate': 0., 'abnormal_rate': 0.,
                  'loss': {'body': {'mean_nll': 1.}}}
        (folder / 'A/before/metrics.json').write_text(json.dumps(metric))
        for arm in ('A', 'B'):
            (folder / arm / 'after').mkdir()
            (folder / arm / 'after/metrics.json').write_text(json.dumps(metric))
            torch.save({'fixture': torch.tensor([1., 2.])}, folder / arm / 'initial_logits.pt')
        result = summarize(folder)
        self.assertFalse(result['automated_gates']['no_empty_eos'])
        self.assertFalse(result['automated_gates']['negative_prefix_eos'])
        self.assertFalse(result['automated_gates_pass'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
