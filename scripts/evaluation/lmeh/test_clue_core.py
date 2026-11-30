"""Fixed-source CLUE regressions and real Harness/HF execution on tiny fixtures."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.evaluation.lmeh.tasks.clue_core import cmrc, utils

REFERENCE = Path(__file__).with_name('fixtures') / 'clue_core_reference.json'


class ClueCoreChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        cls.reference = json.loads(REFERENCE.read_text())
        cls.temp = tempfile.TemporaryDirectory(prefix='cc-clue-core-')
        cls.root = Path(cls.temp.name)
        cls.model_path = cls.root / 'model'
        backend = Tokenizer(models.BPE(unk_token='<unk>'))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.train_from_iterator(['Question user assistant A B C China'], trainers.BpeTrainer(
            vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=['<unk>', '<|im_start|>', '<|im_end|>', '<|endoftext|>'], show_progress=False))
        tokenizer = cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='<unk>',
            pad_token='<|endoftext|>', eos_token='<|im_end|>',
            additional_special_tokens=['<|im_start|>', '<|im_end|>', '<|endoftext|>'])
        tokenizer.chat_template = ("{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}"
            "{% if enable_thinking is defined and not enable_thinking %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}{% endif %}")
        tokenizer.save_pretrained(cls.model_path)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=2048, tie_word_embeddings=False,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.model.embed_tokens.weight.fill_(.1)
            model.model.norm.weight.fill_(1.)
            model.lm_head.weight[tokenizer.eos_token_id].fill_(1.)
        model.save_pretrained(cls.model_path)
        cls.snapshot = {p.name: p.read_bytes() for p in cls.model_path.iterdir() if p.is_file()}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_exact_upstream_prompt_digests_and_semantic_mappings(self):
        functions = {'tnews': utils.tnews_prompt, 'cmnli': utils.cmnli_prompt,
                     'csl': utils.csl_prompt, 'cmrc2018': utils.cmrc_prompt}
        for task, record in self.reference['prompts'].items():
            with self.subTest(task=task):
                self.assertEqual(hashlib.sha256(functions[task](record['document']).encode()).hexdigest(), record['prompt_sha256'])
        self.assertEqual([utils.cmnli_target({'label': n}) for n in range(3)], ['C', 'A', 'B'])
        self.assertEqual([utils.csl_target({'label': n}) for n in range(2)], ['A', 'B'])
        self.assertEqual([utils.tnews_target({'label': n}) for n in range(15)], 'N M G E H K J F D I B L O A C'.split())
        for bad in (-1, 15, '102', True):
            with self.assertRaises(ValueError):
                utils.tnews_target({'label': bad})

    def test_official_cmrc_multilingual_counterexamples_and_all_references(self):
        cmrc.check_resources()
        for case in self.reference['cmrc_scores']:
            with self.subTest(prediction=case['prediction'], answers=case['answers']):
                doc = {'answers': {'text': case['answers']}}
                result = cmrc.score(doc, [case['prediction']])
                self.assertEqual(result['exact_match'], case['exact_match'])
                self.assertAlmostEqual(result['f1'], case['f1'], places=12)
        with self.assertRaises(ValueError):
            cmrc.score({'answers': {'text': []}}, ['anything'])

    def test_missing_nltk_resources_fails_without_fallback(self):
        with patch('nltk.word_tokenize', side_effect=LookupError('missing fixture data')):
            with self.assertRaisesRegex(RuntimeError, 'no fallback'):
                cmrc.check_resources()
        from scripts.evaluation.lmeh.run import main
        output = self.root / 'missing-resource'
        with patch('scripts.evaluation.lmeh.tasks.clue_core.cmrc.check_resources', side_effect=RuntimeError('missing metric data')), \
             patch('scripts.evaluation.ppl.evaluate.load_model', side_effect=AssertionError('must not load a model')):
            with self.assertRaisesRegex(RuntimeError, 'missing metric data'):
                main(['--benchmark', 'clue', '--clue-profile', 'core-v2', '--model', str(self.model_path),
                      '--model-name', 'fixture', '--output-root', str(output)])
        manifest = json.loads((output / 'clue_core_v2/fixture/v0/manifest.json').read_text())
        self.assertFalse(manifest['complete'])
        self.assertEqual(manifest['error'], 'missing metric data')

    def test_invalid_predictions_and_diagnostics_keep_the_full_denominator(self):
        self.assertEqual(utils.cmnli_score({'label': 1}, ['A']), {'acc': 1., 'invalid': 0.})
        self.assertEqual(utils.cmnli_score({'label': 1}, ['The answer is A']), {'acc': 0., 'invalid': 1.})
        self.assertEqual(utils.cmnli_score({'label': 1}, ['']), {'acc': 0., 'invalid': 1.})
        samples = [{'doc': {'label': 1}, 'filtered_resps': ['A']},
                   {'doc': {'label': 0}, 'filtered_resps': ['']},
                   {'doc': {'label': 2}, 'filtered_resps': ['B']}]
        result = utils.diagnostics(samples, 'clue_core_v2_cmnli')
        self.assertEqual(result['cases'], 3)
        self.assertEqual(result['prediction_counts']['invalid'], 1)
        self.assertEqual(result['confusion_matrix']['C']['invalid'], 1)
        self.assertAlmostEqual(result['macro_f1'], 2 / 3)

    def fixture_dataset(self, path, name, **kwargs):
        from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value
        from scripts.evaluation.lmeh.protocol import CLUE_CORE_LABELS

        self.assertEqual(path, 'clue/clue')
        self.assertEqual(kwargs['revision'], '28178267a609dd08bdc703dd6c931dfc2c2f4431')
        if name == 'cmrc2018':
            data = {'id': ['fixed'], 'context': ['北京是首都。'], 'question': ['哪里？'],
                    'answers': [{'text': ['北京'], 'answer_start': [0]}]}
            features = Features({'id': Value('string'), 'context': Value('string'), 'question': Value('string'),
                'answers': {'text': Sequence(Value('string')), 'answer_start': Sequence(Value('int32'))}})
        else:
            doc = self.reference['prompts'][name]['document']
            data = {k: [v] for k, v in doc.items()}
            features = Features({k: (ClassLabel(names=CLUE_CORE_LABELS[name]) if k == 'label' else
                                    Sequence(Value('string')) if isinstance(v, list) else Value('string'))
                                 for k, v in doc.items()})
        dataset = Dataset.from_dict(data, features=features)
        return DatasetDict({'train': dataset, 'validation': dataset})

    def test_real_four_task_harness_hf_native_chat_and_separate_outputs(self):
        from scripts.evaluation.lmeh.run import main
        output = self.root / 'results'
        args = ['--benchmark', 'clue', '--clue-profile', 'core-v2', '--chat-template-source', 'native',
                '--model', str(self.model_path), '--model-name', 'tiny-official-route', '--output-root', str(output),
                '--device', 'cpu', '--dtype', 'bfloat16', '--max-length', '2048', '--limit', '1']
        with patch('lm_eval.api.task.datasets.load_dataset', side_effect=self.fixture_dataset), \
             patch('scripts.evaluation.lmeh.run.CLUE_CORE_ROWS', {k: 1 for k in self.reference['prompts']}):
            main(args)
        folder = output / 'clue_core_v2/tiny-official-route/v0'
        manifest = json.loads((folder / 'manifest.json').read_text())
        self.assertTrue(manifest['complete'])
        self.assertEqual(manifest['backend'], 'hf')
        self.assertEqual(manifest['actual_model']['dtype'], 'torch.bfloat16')
        self.assertEqual(manifest['batch_size'], '1')
        self.assertFalse(manifest['task_protocol']['full_clue9'])
        self.assertEqual(manifest['chat_protocol']['formatter'], 'native HF chat template')
        self.assertEqual(manifest['chat_protocol']['checked_prompts'], 4)
        self.assertEqual(len(manifest['chat_protocol']['template_sha256']), 64)
        self.assertIn('resource_sha256', manifest['cmrc_metric_runtime'])
        self.assertTrue(manifest['generation_trace']['all_calls_observed'])
        metrics = json.loads((folder / 'table_metrics.json').read_text())
        self.assertEqual(set(metrics['scores']), {'tnews', 'cmnli', 'csl', 'cmrc2018'})
        self.assertFalse(metrics['full_clue9'])
        self.assertTrue(all(value is not None for value in metrics['scores'].values()))
        self.assertIsNotNone(metrics['supplementary']['cmrc2018_f1'])
        results = json.loads((folder / 'results.json').read_text())['results']
        for task in ('tnews', 'cmnli', 'csl'):
            self.assertEqual(results[f'clue_core_v2_{task}']['invalid,none'], 1.)
        diagnostics = json.loads((folder / 'diagnostics.json').read_text())
        self.assertEqual(len(diagnostics), 3)
        self.assertTrue(all(d['cases'] == 1 for d in diagnostics.values()))
        self.assertFalse((output / 'clue').exists())
        self.assertEqual({p.name: p.read_bytes() for p in self.model_path.iterdir() if p.is_file()}, self.snapshot)

    def test_frozen_count_and_label_order_guards(self):
        from scripts.evaluation.lmeh.protocol import build_bundle
        from scripts.evaluation.lmeh.run import load_tasks
        folder = self.root / 'guard-bundle'
        build_bundle(folder, 'clue', 'core-v2')
        with patch('lm_eval.api.task.datasets.load_dataset', side_effect=self.fixture_dataset):
            with self.assertRaisesRegex(ValueError, 'count mismatch'):
                load_tasks(folder, 'clue', 'core-v2')

        def shifted_schema(path, name, **kwargs):
            value = self.fixture_dataset(path, name, **kwargs)
            if name == 'cmnli':
                from datasets import ClassLabel
                value['validation'] = value['validation'].cast_column('label', ClassLabel(names=['entailment', 'neutral', 'contradiction']))
            return value

        with patch('lm_eval.api.task.datasets.load_dataset', side_effect=shifted_schema), \
             patch('scripts.evaluation.lmeh.run.CLUE_CORE_ROWS', {k: 1 for k in self.reference['prompts']}):
            with self.assertRaisesRegex(ValueError, 'label semantics/order mismatch'):
                load_tasks(folder, 'clue', 'core-v2')

    def test_missing_effective_observation_cannot_complete_a_core_run(self):
        from scripts.evaluation.lmeh.run import main
        output = self.root / 'unobserved'
        args = ['--benchmark', 'clue', '--clue-profile', 'core-v2', '--chat-template-source', 'native',
                '--model', str(self.model_path), '--model-name', 'fixture', '--output-root', str(output),
                '--device', 'cpu', '--dtype', 'float32', '--max-length', '2048', '--limit', '1']
        with patch('lm_eval.api.task.datasets.load_dataset', side_effect=self.fixture_dataset), \
             patch('scripts.evaluation.lmeh.run.CLUE_CORE_ROWS', {k: 1 for k in self.reference['prompts']}), \
             patch('lm_eval.evaluator.simple_evaluate', return_value={'results': {}, 'samples': {}}):
            with self.assertRaisesRegex(RuntimeError, 'not fully observed'):
                main(args)
        manifest = json.loads((output / 'clue_core_v2/fixture/v0/manifest.json').read_text())
        self.assertFalse(manifest['complete'])
        self.assertEqual(manifest['generation_trace']['generation_calls'], 0)

    def test_legacy_bundle_and_other_benchmarks_are_not_redefined(self):
        from scripts.evaluation.lmeh.protocol import benchmark_spec, build_bundle
        from scripts.evaluation.lmeh.run import main, output_directory
        root = self.root / 'legacy-bundle'
        build_bundle(root, 'clue')
        self.assertTrue((root / 'clue_chid.yaml').exists())
        self.assertFalse((root / 'clue_core_v2_tnews.yaml').exists())
        self.assertEqual(benchmark_spec('clue')['leaves'], 9)
        self.assertEqual(benchmark_spec('gsm8k', 'core-v2'), benchmark_spec('gsm8k'))
        self.assertNotEqual(output_directory(self.root, 'clue', 'M'), output_directory(self.root, 'clue', 'M', clue_profile='core-v2'))
        for extra in (['--benchmark', 'all'], ['--mode', 'base'], ['--backend', 'vllm'], ['--batch-size', '2']):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                main(['--benchmark', 'clue', '--clue-profile', 'core-v2', '--stage', 'inspect', *extra])


if __name__ == '__main__':
    unittest.main(verbosity=2)
