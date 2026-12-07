"""HF primary defaults, explicit supplements and backend-safe prediction reuse."""
import argparse
import inspect
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.evaluation import inference
from scripts.evaluation.generation_config import GENERATION_PROTOCOL
from scripts.evaluation.lmeh import run as lmeh


class Parsed(Exception):
    def __init__(self, namespace):
        self.namespace = namespace


class BackendPolicyChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cc-backend-policy-')
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_auto_is_hf_without_model_config_lookup_and_vllm_is_explicit(self):
        with patch.object(Path, 'read_text', side_effect=AssertionError('routing must not depend on model config')):
            for model in (None, self.root / 'Base', self.root / 'Char', self.root / 'PGCA', self.root / 'Cascade'):
                for requested in ('auto', 'hf'):
                    self.assertEqual(inference.resolve_backend(model, requested), 'hf')
                    self.assertEqual(lmeh.resolve_backend(SimpleNamespace(model=model, backend=requested)), 'hf')
                self.assertEqual(inference.resolve_backend(model, 'vllm'), 'vllm')
                self.assertEqual(lmeh.resolve_backend(SimpleNamespace(model=model, backend='vllm')), 'vllm')
        with self.assertRaises(ValueError):
            inference.resolve_backend(None, 'unknown')

    def test_all_python_entry_defaults_are_hf(self):
        from scripts.smoke import run as smoke
        original = argparse.ArgumentParser.parse_args
        def capture(parser, *args, **kwargs):
            raise Parsed(original(parser, *args, **kwargs))
        examples = [(lmeh.main, ['--stage', 'inspect', '--benchmark', 'gsm8k']),
                    (inference.main, ['--input', 'i', '--output', 'o', '--model', 'm']),
                    (smoke.main, ['--base-model', 'm', '--train-python', 'p', '--eval-python', 'p'])]
        for main, argv in examples:
            with self.subTest(entry=main.__module__), patch.object(sys, 'argv', ['check', *argv]), \
                 patch.object(argparse.ArgumentParser, 'parse_args', capture):
                with self.assertRaises(Parsed) as saved:
                    main()
                self.assertEqual(saved.exception.namespace.backend, 'hf')
        for function in (inference.infer, inference.TrainingTemplatePredictor.__init__):
            self.assertEqual(inspect.signature(function).parameters['backend'].default, 'hf')

    def test_lmeh_supplementary_output_is_separate_and_clue_guard_remains(self):
        primary = lmeh.output_directory(self.root, 'gsm8k', 'M')
        self.assertEqual(primary, self.root / 'gsm8k/M')
        self.assertEqual(primary, lmeh.output_directory(self.root, 'gsm8k', 'M', backend='auto'))
        self.assertEqual(lmeh.output_directory(self.root, 'gsm8k', 'M', backend='vllm'),
                         self.root / 'supplementary/vllm/gsm8k/M')
        for profile in ('core-v2', 'full-v2', 'full-v3'):
            with self.assertRaises(ValueError):
                lmeh.resolve_backend(SimpleNamespace(model=None, backend='vllm', clue_profile=profile))

    def test_explicit_lmeh_vllm_run_records_supplementary_identity(self):
        model = self.root / 'model'
        model.mkdir()
        (model / 'config.json').write_text('{"model_type":"qwen3"}')
        (model / 'model.safetensors').write_bytes(b'fixture')
        args = SimpleNamespace(model=model, model_name='fixture', run_name=None, output_root=self.root / 'results',
            backend='vllm', clue_profile='legacy', mode='base', max_length=64, batch_size='1',
            dtype='bfloat16', device='cpu', limit=1, tensor_parallel_size=1)
        backend = SimpleNamespace(model_args={'seed': 42}, tokenizer=object(), _model_generate=lambda *a, **k: None)
        result = {'results': {'gsm8k': {'exact_match,strict-match': 1.}}, 'samples': {'gsm8k': []}}
        with patch.object(lmeh, 'build_bundle'), \
             patch.object(lmeh, 'load_tasks', return_value=(object(), {'tasks': {'gsm8k': object()}}, {})), \
             patch('lm_eval.evaluator.simple_evaluate', return_value=result):
            _, saved = lmeh.evaluate_one(args, 'gsm8k', backend)
        output = Path(saved['output'])
        manifest = json.loads((output / 'manifest.json').read_text())
        self.assertTrue(manifest['complete'])
        self.assertEqual(manifest['backend'], 'vllm')
        self.assertEqual(manifest['result_role'], 'supplementary')
        self.assertEqual(manifest['backend_policy'], inference.BACKEND_POLICY)
        self.assertTrue(output.is_relative_to(self.root / 'results/supplementary/vllm'))

    def fake_python(self):
        path = self.root / 'capture-python'
        path.write_text('#!/usr/bin/env bash\n'
                        'if [[ "$3" == scripts.evaluation.runs ]]; then\n'
                        '  printf "%s/v0\\n" "$4"\n'
                        'else\n'
                        '  printf "%s\\n" "$@" >> "$BACKEND_CAPTURE"\n'
                        'fi\n')
        path.chmod(0o700)
        return path

    def test_shell_callers_default_hf_and_explicit_vllm_uses_supplement_root(self):
        python = self.fake_python()
        project = Path(inference.ROOT)
        for task in ('lmeh', 'csc', 'cgec', 'ancient'):
            for requested in (None, 'auto', 'vllm'):
                capture = self.root / f'{task}-{requested}.txt'
                env = {k: v for k, v in os.environ.items() if k not in
                       ('OUT', 'RUN_DIR', 'INFERENCE_BACKEND', 'CLUE_PROFILE', 'LORA', 'REFERENCE_FILE')}
                env.update(PYTHON=str(python), BACKEND_CAPTURE=str(capture), MODEL='fixture-model', MODEL_NAME='fixture',
                           BENCHMARK='gsm8k', DATASET='nacgec' if task == 'cgec' else 'c3',
                           STAGE='inspect' if task == 'lmeh' else 'infer')
                if requested:
                    env['INFERENCE_BACKEND'] = requested
                result = subprocess.run(['bash', str(project / f'scripts/evaluation/{task}/run.sh')],
                                        env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                arguments = capture.read_text().splitlines()
                self.assertEqual(arguments[arguments.index('--backend') + 1], requested or 'hf')
                if task != 'lmeh':
                    prediction_path = next(value for value in arguments if value.endswith('/predictions.jsonl'))
                    self.assertEqual('/supplementary/vllm/' in prediction_path, requested == 'vllm')

    def setup_cached_prediction(self, backend, *, complete=True):
        source, output = self.root / 'input.jsonl', self.root / 'predictions.jsonl'
        source.write_text(json.dumps({'id': 'fixture', 'task': 'csc', 'dataset': 'csc',
                                     'messages': [{'role': 'user', 'content': '原文'}]}) + '\n')
        output.write_text(json.dumps({'id': 'fixture', 'predict_raw': 'old', 'error': None if complete else 'retry'}) + '\n')
        output.with_suffix('.manifest.json').write_text(json.dumps({
            'identity': {'generation_protocol': GENERATION_PROTOCOL, 'backend': backend}, 'complete': complete}))
        return source, output

    def test_old_vllm_or_unknown_backend_is_rejected_even_for_complete_cache(self):
        for backend in ('vllm', None):
            for complete in (True, False):
                source, output = self.setup_cached_prediction(backend, complete=complete)
                original = output.read_bytes()
                with patch.object(inference, 'training_contract', return_value={}):
                    with self.assertRaisesRegex(ValueError, 'prediction backend differs'):
                        inference.infer(source, output, self.root, predictor=lambda rows: [])
                self.assertEqual(output.read_bytes(), original)

    def test_existing_hf_cache_is_preserved_under_auto_alias(self):
        source, output = self.setup_cached_prediction('hf')
        original = output.read_bytes()
        with patch.object(inference, 'training_contract', return_value={}):
            result = inference.infer(source, output, self.root, backend='auto', predictor=lambda rows: self.fail('must reuse'))
        self.assertTrue(result['complete'])
        self.assertEqual(result['reused'], 1)
        self.assertEqual(output.read_bytes(), original)

    def test_new_explicit_vllm_prediction_is_marked_supplementary(self):
        source = self.root / 'new.jsonl'
        source.write_text(json.dumps({'id': 'fixture', 'task': 'csc', 'dataset': 'csc',
                                     'messages': [{'role': 'user', 'content': '原文'}]}) + '\n')
        output = self.root / 'supplement.jsonl'
        with patch.object(inference, 'training_contract', return_value={}):
            result = inference.infer(source, output, self.root, backend='vllm',
                predictor=lambda rows: [{'text': '原文', 'finish_reason': 'stop'}])
        self.assertTrue(result['complete'])
        self.assertEqual(result['identity']['backend'], 'vllm')
        self.assertEqual(result['result_role'], 'supplementary')
        self.assertEqual(result['backend_policy'], inference.BACKEND_POLICY)

    def test_smoke_collects_the_matching_backend_result_directory_without_training(self):
        from scripts.smoke.run import Smoke
        for backend in ('hf', 'vllm'):
            instance = object.__new__(Smoke)
            instance.output = self.root / f'smoke-{backend}'
            instance.args = SimpleNamespace(backend=backend, eval_python=Path(sys.executable), eval_samples=1, max_new_tokens=8)
            instance.devices = queue.Queue()
            instance.devices.put('0')
            instance.models = {'base': self.root / 'Base'}
            instance.ppl = lambda *a: None
            instance.train = lambda variant, gpu, stage, model, ready: model
            instance.local_evaluation = lambda *a: None
            checked = []
            def step(name, command, env, needs, check):
                benchmark = env['BENCHMARK']
                family = 'arc_challenge' if benchmark == 'arc' else benchmark
                directory = lmeh.output_directory(instance.output / 'evaluation/lmeh', family,
                                                  env['MODEL_NAME'], backend=backend) / 'v0'
                directory.mkdir(parents=True)
                (directory / 'manifest.json').write_text('{"complete":true}')
                (directory / 'table_metrics.json').write_text('{}')
                check()
                checked.append(benchmark)
                return True
            instance.step = step
            instance.route('base', True, {'ppl': True, 'instruction_sft': True, 'csc_sft': True,
                                         'cgec_sft': True, 'ancient_sft': True, 'csc': True,
                                         'fcgec_valid': True, 'fcgec_test': True, 'nacgec': True,
                                         'nacgec_test': True, 'c3': True, 'fuxi': True}, True, True)
            self.assertEqual(len(checked), 6)
            self.assertEqual(instance.devices.qsize(), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
