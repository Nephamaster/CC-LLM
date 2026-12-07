"""Real CPU HF cache probes and explicitly simulated vLLM adapter/lifecycle checks."""
import json
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiment.p0_02_official import checks as fixture
from . import common, run, worker


class BackendChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Checks.setUpClass.__func__(cls)
        config = json.loads((cls.model_path / 'config.json').read_text())
        cls.fixture_shape = {key: config[key] for key in common.BASE_SHAPE}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def folder(self, name):
        root = self.root / name
        root.mkdir()
        return root

    def prepare_fixture(self, name):
        root = self.folder(name)
        with patch.dict(common.BASE_SHAPE, self.fixture_shape):
            common.write_json(root / 'identity.json', common.identity(self.model_path))
        for stage in run.STAGES:
            common.write_json(root / stage / 'status.json', {'state': 'complete'})
            common.write_json(root / stage / 'runtime.json', {'CUDA_VISIBLE_DEVICES': 'fixture', 'gpu': 'CPU fixture', 'gpu_uuid': None,
                'packages': {name: version(name) for name in ('torch', 'transformers', 'tokenizers')}})
        selected = []
        for index, key in enumerate(common.CASE_IDS):
            prompt = f'Question A {index}'
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            continuation = self.tokenizer.encode(' A B', add_special_tokens=False)
            selected.append({'case_id': key, 'prompt': prompt, 'prompt_ids': ids,
                'common_generated_prefix_ids': continuation, 'teacher_forced_prefix_ids': ids + continuation,
                'next_token_ids': {'vllm': self.tokenizer.encode('A', add_special_tokens=False)[0],
                                   'hf': self.tokenizer.encode('B', add_special_tokens=False)[0]}})
        return root, selected

    def fake_vllm(self, selected, *, omit_tracked=False, incomplete_vocab=False):
        tokenizer = self.tokenizer
        by_prompt = {tuple(c['prompt_ids']): (index, c) for index, c in enumerate(selected)}
        model_config = json.loads((self.model_path / 'config.json').read_text())
        vocab = model_config['vocab_size']
        test = self

        class SamplingParams:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class Engine:
            def __init__(self, **kwargs):
                test.assertEqual(kwargs['logprobs_mode'], 'raw_logits')
                test.assertEqual(kwargs['generation_config'], 'vllm')
                test.assertFalse(kwargs['enable_prefix_caching'])
                test.assertEqual(kwargs['tensor_parallel_size'], 1)
                self.llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(
                    model_config=SimpleNamespace(logprobs_mode='raw_logits'),
                    cache_config=SimpleNamespace(enable_prefix_caching=False),
                    scheduler_config=SimpleNamespace(), compilation_config=SimpleNamespace()))

            def get_tokenizer(self):
                return tokenizer

            def generate(self, prompts, sampling_params, use_tqdm):
                test.assertEqual(len(prompts), 1)
                test.assertEqual(sampling_params.temperature, 0.)
                test.assertEqual(sampling_params.seed, 42)
                test.assertTrue(sampling_params.ignore_eos)
                ids = prompts[0]['prompt_token_ids']
                if hasattr(sampling_params, 'logprob_token_ids'):
                    index, case = by_prompt[tuple(ids)]
                    expected = list(case['common_generated_prefix_ids'])
                    if index == 0:
                        expected[0] = case['next_token_ids']['hf']
                    chosen = case['next_token_ids']['vllm']
                    output_ids = expected + [chosen]
                    lp = {chosen: SimpleNamespace(logprob=2., rank=1)}
                    if not omit_tracked:
                        lp[case['next_token_ids']['hf']] = SimpleNamespace(logprob=0., rank=2)
                    output = SimpleNamespace(token_ids=output_ids, logprobs=[lp] * len(output_ids))
                else:
                    test.assertEqual(sampling_params.logprobs, -1)
                    case = next(c for c in selected if c['teacher_forced_prefix_ids'] == ids)
                    chosen = case['next_token_ids']['vllm']
                    lp = {i: SimpleNamespace(logprob=2. if i == chosen else 0., rank=None)
                          for i in range(vocab - int(incomplete_vocab))}
                    output = SimpleNamespace(token_ids=[chosen], logprobs=[lp])
                return [SimpleNamespace(prompt_token_ids=ids, outputs=[output])]
        return SimpleNamespace(LLM=Engine, SamplingParams=SamplingParams)

    def test_frozen_contract_and_corrupt_cases_are_rejected(self):
        root = self.folder('frozen')
        (root / 'inputs').mkdir()
        shutil.copyfile(common.HERE / 'cases.jsonl', root / 'inputs/cases.jsonl')
        selected = common.cases(root)
        self.assertEqual(len(selected), 5)
        self.assertEqual([c['divergence_position_zero_based'] for c in selected], [44, 29, 2, 97, 158])
        with (root / 'inputs/cases.jsonl').open('a') as handle:
            handle.write('\n')
        with self.assertRaisesRegex(ValueError, 'frozen P0-06 cases changed'):
            common.cases(root)

    def test_current_weight_hash_detects_same_stat_byte_changes(self):
        root = self.folder('identity')
        model = root / 'model'
        shutil.copytree(self.model_path, model)
        with patch.dict(common.BASE_SHAPE, self.fixture_shape):
            saved = common.identity(model)
        common.write_json(root / 'identity.json', saved)
        common.verify_identity(root, model, hash_weights=True)
        item = saved['weights'][0]
        p = model / item['name']
        stat = p.stat()
        data = p.read_bytes()
        p.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        os.utime(p, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, 'weight bytes changed'):
            common.verify_identity(root, model, hash_weights=True)
        (model / 'extra.safetensors').write_bytes(b'extra')
        with self.assertRaisesRegex(ValueError, 'inventory changed'):
            common.verify_identity(root, model)

    def test_shape_and_tokenizer_guards_do_not_accept_other_models(self):
        with self.assertRaisesRegex(ValueError, 'standard Qwen3'):
            common.identity(self.model_path)
        root, selected = self.prepare_fixture('bad-tokenizer')
        selected[0]['prompt_ids'].append(99)
        with self.assertRaisesRegex(ValueError, 'Tokenizer no longer reproduces'):
            common.check_prompt(self.tokenizer, selected[0], len(self.tokenizer))

    def test_prepare_requires_recorded_vllm_version_and_hashes_the_model(self):
        root, selected = self.prepare_fixture('prepare')
        with patch.object(worker, 'version', return_value='0.33.0'), patch.object(worker, 'cases', return_value=selected), \
             patch.dict(common.BASE_SHAPE, self.fixture_shape):
            worker.prepare(root, self.model_path)
        common.verify_identity(root, self.model_path, hash_weights=True)
        with patch.object(worker, 'version', return_value='0.32.0'):
            with self.assertRaisesRegex(ValueError, 'recorded vLLM 0.33.0'):
                worker.prepare(root, self.model_path)

    def test_real_hf_three_cache_paths_and_vllm_api_simulation_summary(self):
        import torch
        root, selected = self.prepare_fixture('paired')
        with patch.object(worker, 'cases', return_value=selected):
            worker.collect_hf(root, self.model_path, 'cpu')
            with patch.dict(sys.modules, {'vllm': self.fake_vllm(selected)}):
                worker.collect_vllm(root, self.model_path)
        hf = common.rows(root / 'hf/scores.jsonl')
        self.assertEqual(len(hf), 5)
        for record, case in zip(hf, selected):
            vectors = common.load_vectors(root / 'hf' / record['vectors'], common.MODES)
            self.assertEqual(record['cache_lengths'][-1], len(case['teacher_forced_prefix_ids']))
            self.assertTrue(torch.equal(vectors[common.MODES[0]], vectors[common.MODES[1]]))
            self.assertTrue(torch.allclose(vectors[common.MODES[0]], vectors[common.MODES[2]], atol=1e-5, rtol=1e-5))
        with patch.object(run, 'cases', return_value=selected):
            result = run.summarize(root)
        self.assertTrue(result['complete'])
        self.assertIsNone(result['cases'][0]['decode_pair_gap_difference'])
        self.assertFalse(result['cases'][0]['vllm_bounded_decode']['shared_prefix_matches'])
        self.assertIsNotNone(result['cases'][1]['decode_pair_gap_difference'])
        tracked = result['cases'][0]['vllm_full_prefill']['tracked']['vllm']
        self.assertEqual(tracked['logit'], 2.)
        self.assertLess(tracked['log_probability'], 0.)
        common.verify_identity(root, self.model_path, hash_weights=True)
        self.assertEqual({p.name: p.read_bytes() for p in self.model_path.iterdir() if p.is_file()}, self.snapshot)

    def test_vllm_missing_candidate_or_partial_vocab_is_not_imputed(self):
        for mode in ('candidate', 'vocab'):
            root, selected = self.prepare_fixture('missing-' + mode)
            fake = self.fake_vllm(selected, omit_tracked=mode == 'candidate', incomplete_vocab=mode == 'vocab')
            with patch.object(worker, 'cases', return_value=selected), patch.dict(sys.modules, {'vllm': fake}):
                with self.assertRaisesRegex(ValueError, 'omitted|entire raw output vocabulary'):
                    worker.collect_vllm(root, self.model_path)

    def test_failed_environment_stops_workers_and_preserves_directory_without_archive(self):
        root = self.folder('failed-launch')
        with patch.object(run, 'new_run_directory', return_value=root), \
             patch.object(run.subprocess, 'run', return_value=SimpleNamespace(returncode=19)) as execute:
            self.assertEqual(run.main(['--model', str(self.model_path)]), 1)
        self.assertEqual(execute.call_count, 1)
        result = json.loads((root / 'summary.json').read_text())
        self.assertFalse(result['complete'])
        self.assertEqual(result['stages']['environment']['exit_code'], 19)
        self.assertEqual(result['stages']['hf']['state'], 'not_run')
        self.assertTrue((root / 'environment/worker.log').exists())
        self.assertFalse(root.with_suffix('.tar.gz').exists())

    def test_ninja_and_sampling_build_fail_before_any_model_work(self):
        root = self.folder('environment-failure')
        with patch.object(worker, 'version', return_value='0.33.0'), patch.object(worker.shutil, 'which', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'ninja executable is not on PATH'):
                worker.environment(root)
        data = json.loads((root / 'environment/report.json').read_text())
        self.assertFalse(data['flashinfer_sampling_module_ready'])
        called = []
        fake = SimpleNamespace(__version__='fixture')
        sampling = SimpleNamespace(get_sampling_module=lambda: called.append('compiled'))
        with patch.object(worker, 'version', return_value='0.33.0'), \
             patch.object(worker.shutil, 'which', return_value='/fixture/ninja'), \
             patch.object(worker.subprocess, 'run', return_value=SimpleNamespace(stdout='1.13\n')), \
             patch.dict(sys.modules, {'flashinfer': fake, 'flashinfer.sampling': sampling}):
            worker.environment(root)
        self.assertEqual(called, ['compiled'])
        self.assertTrue(json.loads((root / 'environment/report.json').read_text())['flashinfer_sampling_module_ready'])

    def test_resume_reuses_legacy_hf_vectors_losslessly_and_preserves_source(self):
        import torch
        source, selected = self.prepare_fixture('resume-source')
        (source / 'inputs').mkdir()
        for name in ('cases.jsonl', 'provenance.json'):
            shutil.copyfile(common.HERE / name, source / 'inputs' / name)
        with patch.object(worker, 'cases', return_value=selected):
            worker.collect_hf(source, self.model_path, 'cpu')
        scores = common.rows(source / 'hf/scores.jsonl')
        for index, row in enumerate(scores):
            values = common.load_vectors(source / 'hf' / row['vectors'], common.MODES)
            torch.save(values, source / 'hf' / f'{index}.pt')
            (source / 'hf' / row['vectors']).unlink()
            row['vectors'] = f'{index}.pt'
        (source / 'hf/scores.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in scores))
        helper_paths = ('scripts/evaluation/ppl/evaluate.py', 'scripts/train/downstream/dev_check.py')
        common.write_json(source / 'experiment.json', {'tools_sha256': {name: common.digest(common.ROOT / name) for name in helper_paths}})
        original_scores = common.digest(source / 'hf/scores.jsonl')
        target = self.folder('resume-new')
        shutil.copytree(source / 'inputs', target / 'inputs')
        with patch.object(run, 'cases', return_value=selected), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'fixture'}):
            run.reuse_hf(source, target, self.model_path)
        self.assertEqual(common.digest(source / 'hf/scores.jsonl'), original_scores)
        for index in range(5):
            old = common.load_vectors(source / 'hf' / f'{index}.pt', common.MODES)
            new = common.load_vectors(target / 'hf' / f'{index}.npy', common.MODES)
            self.assertTrue(all(torch.equal(old[name], new[name]) for name in common.MODES))
            self.assertFalse((target / 'hf' / f'{index}.pt').exists())
        self.assertTrue((target / 'reused_hf.json').exists())
        self.assertEqual(json.loads((target / 'hf/status.json').read_text())['reused_from'], str(source / 'hf'))
        missing = self.folder('resume-missing')
        shutil.copytree(source / 'inputs', missing / 'inputs')
        (source / 'hf/0.pt').unlink()
        with patch.object(run, 'cases', return_value=selected), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'fixture'}):
            with self.assertRaisesRegex(FileNotFoundError, 'source HF vectors required'):
                run.reuse_hf(source, missing, self.model_path)

    def test_resume_cli_executes_only_environment_vllm_verify_with_venv_path(self):
        source, _ = self.prepare_fixture('resume-cli-source')
        target = self.folder('resume-cli-target')
        executed = []
        def execute(command, **kwargs):
            stage = command[command.index('--stage') + 1]
            executed.append(stage)
            self.assertTrue(kwargs['env']['PATH'].startswith(str(Path(sys.executable).parent) + os.pathsep))
            common.write_json(target / stage / 'status.json', {'state': 'complete'})
            return SimpleNamespace(returncode=0)
        def reused(old, new, model):
            self.assertEqual(old, source.resolve())
            self.assertEqual(model, self.model_path.resolve())
        with patch.object(run, 'new_run_directory', return_value=target), \
             patch.object(run.subprocess, 'run', side_effect=execute), \
             patch.object(run, 'reuse_hf', side_effect=reused) as reuse, \
             patch.object(run, 'summarize', return_value={'complete': True}):
            self.assertEqual(run.main(['--resume-from', str(source)]), 0)
        self.assertEqual(executed, ['environment', 'vllm', 'verify'])
        self.assertEqual(reuse.call_count, 1)
        self.assertFalse(target.with_suffix('.tar.gz').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
