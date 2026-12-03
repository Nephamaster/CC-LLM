"""Versioned CMNLI budget: unchanged semantics and actual Harness dispatch."""
import inspect
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.evaluation.lmeh import test_clue_full as fixtures
from scripts.evaluation.lmeh.protocol import (CLUE_V2_ROWS, CLUE_V2_ID, CLUE_V3_ID,
    benchmark_spec, build_bundle, clue_identity)
from scripts.evaluation.lmeh.tasks.clue_core.utils import cmnli_prompt, first_capital


def stable_config(value):
    # FewshotConfig retains nested callables from separate copied task modules.
    if callable(value):
        return inspect.getsource(value)
    if isinstance(value, dict):
        return {key: stable_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [stable_config(item) for item in value]
    return value


class ClueV3Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.FullClueChecks.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    fixture_dataset = fixtures.FullClueChecks.fixture_dataset

    def test_extraction_boundaries_preserve_the_selected_upstream_protocol(self):
        path = Path(__file__).with_name('fixtures') / 'clue_extraction_reference.json'
        reference = json.loads(path.read_text())
        self.assertEqual(reference['extractor'], 'first_capital_postprocess')
        for case in reference['cases']:
            with self.subTest(text=case['text']):
                value = first_capital(case['text'])
                self.assertEqual(value, case['extracted'])
                self.assertEqual(value in set(case['alphabet']), case['valid'])

    def load_profile(self, profile, name):
        from scripts.evaluation.lmeh.run import load_tasks
        folder = self.root / name
        build_bundle(folder, 'clue', profile)
        with patch('huggingface_hub.try_to_load_from_cache', return_value=None), \
             patch('huggingface_hub.hf_hub_download', side_effect=lambda **k: '/fixture/' + k['filename']), \
             patch('lm_eval.api.task.datasets.load_dataset', side_effect=self.fixture_dataset), \
             patch('scripts.evaluation.lmeh.run.CLUE_V2_ROWS', {task: 1 for task in CLUE_V2_ROWS}), \
             patch('scripts.evaluation.lmeh.protocol.CLUE_V2_BLANKS', 3), \
             patch('scripts.evaluation.lmeh.protocol.CLUE_V2_C3_COUNTS', {4: 1}):
            return load_tasks(folder, 'clue', profile)

    def test_resolved_nine_task_configs_change_only_cmnli_cap_and_identity(self):
        _, old, _ = self.load_profile('full-v2', 'before')
        _, new, inventory = self.load_profile('full-v3', 'after')
        self.assertEqual(len(old['tasks']), 9)
        self.assertEqual(len(new['tasks']), 9)
        for name in CLUE_V2_ROWS:
            a, b = old['tasks'][f'clue_v2_{name}'], new['tasks'][f'clue_v3_{name}']
            original, revised = stable_config(a.config.to_dict()), stable_config(b.config.to_dict())
            self.assertEqual(original.pop('task'), f'clue_v2_{name}')
            self.assertEqual(revised.pop('task'), f'clue_v3_{name}')
            self.assertEqual(original.pop('metadata')['protocol_id'], CLUE_V2_ID)
            self.assertEqual(revised.pop('metadata')['protocol_id'], CLUE_V3_ID)
            if name == 'cmnli':
                self.assertEqual(original['generation_kwargs']['max_gen_toks'], 128)
                self.assertEqual(revised['generation_kwargs']['max_gen_toks'], 512)
                revised['generation_kwargs']['max_gen_toks'] = 128
            self.assertEqual(original, revised, name)
            doc = a.eval_docs[0]
            self.assertEqual(a.doc_to_text(doc), b.doc_to_text(doc))
            self.assertEqual(a.doc_to_target(doc), b.doc_to_target(doc))
        self.assertEqual(inventory['clue_v3_cmnli']['generation_kwargs']['max_gen_toks'], 512)
        self.assertEqual(first_capital('Satyajit Ray\n正确答案：C'), 'S')

    def test_real_nine_task_pipeline_dispatches_512_only_for_cmnli(self):
        from scripts.evaluation.lmeh.backend import StrictHFLM
        from scripts.evaluation.lmeh.run import main
        output = self.root / 'v3-results'
        captured = []
        original = StrictHFLM._model_generate

        def dispatch(backend, context, max_length, stop, **kwargs):
            captured.append({'ids': context[0].tolist(), 'max_length': max_length,
                             'budget': max_length - context.shape[1]})
            return original(backend, context, max_length, stop, **kwargs)

        with patch('huggingface_hub.try_to_load_from_cache', return_value=None), \
             patch('huggingface_hub.hf_hub_download', side_effect=lambda **k: '/fixture/' + k['filename']), \
             patch('lm_eval.api.task.datasets.load_dataset', side_effect=self.fixture_dataset), \
             patch('scripts.evaluation.lmeh.run.CLUE_V2_ROWS', {task: 1 for task in CLUE_V2_ROWS}), \
             patch('scripts.evaluation.lmeh.protocol.CLUE_V2_BLANKS', 3), \
             patch('scripts.evaluation.lmeh.protocol.CLUE_V2_C3_COUNTS', {4: 1}), \
             patch.object(StrictHFLM, '_model_generate', dispatch):
            main(['--benchmark', 'clue', '--clue-profile', 'full-v3', '--chat-template-source', 'native',
                  '--model', str(self.model_path), '--model-name', 'tiny-v3', '--output-root', str(output),
                  '--device', 'cpu', '--dtype', 'bfloat16', '--max-length', '2048', '--limit', '1'])
        text = cmnli_prompt(self.reference['prompts']['cmnli']['document'])
        ids = self.tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
            tokenize=True, return_dict=False, enable_thinking=False, add_generation_prompt=True)
        self.assertEqual(len(captured), 8)
        self.assertEqual(sum(call['budget'] == 512 for call in captured), 1)
        self.assertEqual(sum(call['budget'] == 128 for call in captured), 7)
        cmnli = next(call for call in captured if call['ids'] == ids)
        self.assertEqual(cmnli['budget'], 512)
        folder = output / 'clue_v3/tiny-v3/v0'
        manifest = json.loads((folder / 'manifest.json').read_text())
        self.assertTrue(manifest['complete'])
        self.assertEqual(manifest['protocol']['protocol_id'], CLUE_V3_ID)
        self.assertEqual(manifest['task_protocol']['parent_protocol_id'], CLUE_V2_ID)
        self.assertEqual(manifest['datasets']['clue_v3_cmnli']['generation_kwargs']['max_gen_toks'], 512)
        self.assertTrue(manifest['generation_trace']['all_calls_observed'])
        configs = [json.loads(line) for line in (folder / 'generation_config.jsonl').read_text().splitlines()]
        self.assertTrue(any(row['phase'] == 'effective' and row['config']['max_length'] == cmnli['max_length'] for row in configs))
        table = json.loads((folder / 'table_metrics.json').read_text())
        self.assertEqual(table['protocol_id'], CLUE_V3_ID)
        self.assertTrue(all(score is not None for score in table['scores'].values()))
        self.assertEqual(len(json.loads((folder / 'diagnostics.json').read_text())), 7)
        self.assertEqual(len((folder / 'chid_predictions.jsonl').read_text().splitlines()), 1)
        self.assertEqual(len(list((folder / 'samples').glob('clue_v3_*.jsonl'))), 9)
        self.assertFalse((output / 'clue_v2').exists())
        self.assertEqual({p.name: p.read_bytes() for p in self.model_path.iterdir() if p.is_file()}, self.snapshot)

    def test_versions_remain_isolated_and_v3_uses_the_same_guards(self):
        from scripts.evaluation.lmeh.run import main, output_directory
        self.assertEqual(benchmark_spec('clue', 'full-v2')['protocol_id'], CLUE_V2_ID)
        self.assertEqual(benchmark_spec('clue', 'full-v3')['protocol_id'], CLUE_V3_ID)
        self.assertEqual(clue_identity('full-v3')['parent_protocol_id'], CLUE_V2_ID)
        paths = {output_directory(self.root, 'clue', 'M', clue_profile=p)
                 for p in ('legacy', 'core-v2', 'full-v2', 'full-v3')}
        self.assertEqual(len(paths), 4)
        self.assertEqual(benchmark_spec('gsm8k'), benchmark_spec('gsm8k', 'full-v3'))
        for extra in (['--benchmark', 'all'], ['--mode', 'base'], ['--backend', 'vllm'], ['--batch-size', '2']):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                main(['--benchmark', 'clue', '--clue-profile', 'full-v3', '--stage', 'inspect', *extra])


if __name__ == '__main__':
    unittest.main(verbosity=2)
