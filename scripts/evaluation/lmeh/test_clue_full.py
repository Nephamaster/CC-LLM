"""Nine-task regression: grouped CHID, variable C3, and actual tiny HF scoring."""
import copy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.evaluation.lmeh.tasks.clue_v2 import adapters, chid
from scripts.evaluation.lmeh.test_clue_core import ClueCoreChecks


class FullClueChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ClueCoreChecks.setUpClass.__func__(cls)
        cls.full_reference = json.loads(Path(__file__).with_name('fixtures').joinpath('clue_full_reference.json').read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_frozen_source_prompts_dictionary_and_all_gold_mappings(self):
        functions = {'afqmc': adapters.afqmc_prompt, 'cluewsc2020': adapters.wsc_prompt,
                     'iflytek': adapters.iflytek_prompt, 'c3': adapters.c3_prompt,
                     'chid': chid.first_prompt}
        for name, record in self.full_reference['prompts'].items():
            with self.subTest(task=name):
                doc = record['document']
                before = copy.deepcopy(doc)
                self.assertEqual(hashlib.sha256(functions[name](doc).encode()).hexdigest(), record['prompt_sha256'])
                self.assertEqual(doc, before)
        dictionary = Path(adapters.__file__).with_name('iflytek_labels.jsonl')
        self.assertEqual(hashlib.sha256(dictionary.read_bytes()).hexdigest(), self.full_reference['iflytek_dictionary_sha256'])
        self.assertEqual([adapters.iflytek_target({'label': n}) for n in range(119)], list(adapters.IFLYTEK_NAMES))
        self.assertEqual([adapters.binary_target({'label': n}) for n in range(2)], ['A', 'B'])
        self.assertEqual(adapters.iflytek_score({'label': 0}, [' 打车\n']), {'acc': 1., 'invalid': 0.})
        for answer in ('答案：打车', '打车服务', ''):
            self.assertEqual(adapters.iflytek_score({'label': 0}, [answer]), {'acc': 0., 'invalid': 1.})

    def test_c3_two_three_four_options_keep_order_and_dynamic_validity(self):
        original = self.full_reference['prompts']['c3']['document']
        for count in (2, 3, 4):
            doc = {**original, 'choice': original['choice'][:count], 'answer': original['choice'][count - 1]}
            text = adapters.c3_prompt(doc)
            self.assertNotIn('[NULL]', text)
            for index, choice in enumerate(doc['choice']):
                self.assertIn(f'{chr(65 + index)}. {choice}', text)
            if count < 4:
                self.assertNotIn(f'{chr(65 + count)}.', text)
            self.assertEqual(adapters.c3_target(doc), chr(64 + count))
        short = {**original, 'choice': original['choice'][:2]}
        self.assertEqual(adapters.c3_score(short, ['C']), {'acc': 0., 'invalid': 1.})
        diag = adapters.diagnostics([{'doc': short, 'filtered_resps': ['C']}], 'clue_v2_c3')
        self.assertEqual(diag['prediction_counts']['invalid'], 1)
        self.assertEqual(diag['confusion_matrix']['B']['C'], 0)

    def test_chid_group_identity_target_masking_and_invalid_annotations(self):
        doc = self.full_reference['prompts']['chid']['document']
        items = chid.blanks(doc)
        self.assertEqual([item['tag'] for item in items], ['#idiom001#', '#idiom002#', '#idiom003#'])
        self.assertEqual(items[0]['masked'], '甲______乙#idiom002#。')
        changed = copy.deepcopy(doc)
        changed['answers'] = {'candidate_id': [3, 4, 5], 'text': ['候选3', '候选4', '候选5']}
        self.assertEqual(chid.first_prompt(changed), chid.first_prompt(doc))
        for change in ('duplicate_gold', 'missing_answer', 'bad_text', 'duplicate_tag', 'short_pool'):
            bad = copy.deepcopy(doc)
            if change == 'duplicate_gold':
                bad['answers'] = {'candidate_id': [0, 0, 2], 'text': ['候选0', '候选0', '候选2']}
            elif change == 'missing_answer':
                bad['answers']['candidate_id'].pop()
            elif change == 'bad_text':
                bad['answers']['text'][0] = '错误'
            elif change == 'duplicate_tag':
                bad['content'][1] = '#idiom001#'
            else:
                bad['candidates'].pop()
            with self.subTest(change=change), self.assertRaises(ValueError):
                chid.blanks(bad)
        with self.assertRaises(ValueError):
            chid.prediction(doc, [(0., False)] * 29)

    def test_official_chid_greedy_ties_and_blank_weighted_denominator(self):
        for case in self.full_reference['official_chid_decoder']:
            self.assertEqual(chid.greedy(case['scores']), case['prediction'])
        self.assertEqual(chid.greedy([[10., 9.], [10., 8.]]), [0, 1])
        self.assertEqual(chid.blank_accuracy([(1, 1), (0, 3)]), .25)
        with self.assertRaises(ValueError):
            chid.greedy([[float('nan'), 0.]])

    def fixture_dataset(self, path, **kwargs):
        self.assertEqual(path, 'parquet')
        name = Path(kwargs['data_files']['validation']).parent.name
        revision = '28178267a609dd08bdc703dd6c931dfc2c2f4431'
        if name in self.reference['prompts']:
            value = ClueCoreChecks.fixture_dataset(self, 'clue/clue', name, revision=revision)
            del value['train']
            return value
        from datasets import ClassLabel, Dataset, DatasetDict, Features, Value
        from scripts.evaluation.lmeh.protocol import CLUE_V2_LABELS
        doc = self.full_reference['prompts'][name]['document']
        dataset = Dataset.from_list([doc])
        if name in CLUE_V2_LABELS:
            features = Features({**dataset.features, 'label': ClassLabel(names=CLUE_V2_LABELS[name])})
            dataset = dataset.cast(features)
        return DatasetDict({'validation': dataset})

    def test_validation_parquet_loader_preserves_features_and_never_disables_checks(self):
        from datasets import ClassLabel, Dataset, Features, Value
        from scripts.evaluation.lmeh.protocol import CLUE_DATA_REVISION, clue_validation_dataset
        path = self.root / 'afqmc.parquet'
        Dataset.from_dict({'sentence1': ['甲'], 'sentence2': ['乙'], 'label': [1]},
                          features=Features({'sentence1': Value('string'), 'sentence2': Value('string'),
                                             'label': ClassLabel(names=['0', '1'])})).to_parquet(path)
        with patch('huggingface_hub.try_to_load_from_cache', return_value=str(path)), \
             patch('huggingface_hub.hf_hub_download', side_effect=AssertionError('cached revision must not access network')):
            data = clue_validation_dataset(CLUE_DATA_REVISION, {'validation': 'afqmc/validation-*.parquet'})
        self.assertEqual(set(data), {'validation'})
        self.assertEqual(data['validation'].features['label'].names, ['0', '1'])
        self.assertEqual(data['validation'][0]['label'], 1)
        for revision, files in [('main', {'validation': 'afqmc/validation-*.parquet'}),
                                (CLUE_DATA_REVISION, {'test': 'afqmc/test-*.parquet'})]:
            with self.assertRaises(ValueError):
                clue_validation_dataset(revision, files)

    def test_real_nine_task_harness_hf_bf16_generation_and_group_likelihood(self):
        from scripts.evaluation.lmeh.run import main
        from scripts.evaluation.lmeh.protocol import CLUE_V2_ROWS
        output = self.root / 'full-results'
        def downloaded_file(**kwargs):
            self.assertEqual(kwargs['repo_id'], 'clue/clue')
            self.assertEqual(kwargs['revision'], '28178267a609dd08bdc703dd6c931dfc2c2f4431')
            return '/fixture/' + kwargs['filename']
        with patch('huggingface_hub.try_to_load_from_cache', return_value=None), \
             patch('huggingface_hub.hf_hub_download', side_effect=downloaded_file), \
             patch('lm_eval.api.task.datasets.load_dataset', side_effect=self.fixture_dataset), \
             patch('scripts.evaluation.lmeh.run.CLUE_V2_ROWS', {name: 1 for name in CLUE_V2_ROWS}), \
             patch('scripts.evaluation.lmeh.protocol.CLUE_V2_BLANKS', 3), \
             patch('scripts.evaluation.lmeh.protocol.CLUE_V2_C3_COUNTS', {4: 1}):
            main(['--benchmark', 'clue', '--clue-profile', 'full-v2', '--chat-template-source', 'native',
                  '--model', str(self.model_path), '--model-name', 'tiny-nine', '--output-root', str(output),
                  '--device', 'cpu', '--dtype', 'bfloat16', '--max-length', '2048', '--limit', '1'])
        folder = output / 'clue_v2/tiny-nine/v0'
        manifest = json.loads((folder / 'manifest.json').read_text())
        self.assertTrue(manifest['complete'])
        self.assertEqual(manifest['actual_model']['dtype'], 'torch.bfloat16')
        self.assertTrue(manifest['generation_trace']['all_calls_observed'])
        self.assertEqual(len(manifest['datasets']), 9)
        self.assertEqual(manifest['datasets']['clue_v2_chid']['structure']['blanks'], 3)
        self.assertEqual(manifest['chat_protocol']['checked_prompts'], 11)
        table = json.loads((folder / 'table_metrics.json').read_text())
        self.assertTrue(table['full_clue9'])
        self.assertEqual(set(table['scores']), set(CLUE_V2_ROWS))
        self.assertTrue(all(value is not None for value in table['scores'].values()))
        self.assertEqual(len(json.loads((folder / 'diagnostics.json').read_text())), 7)
        predictions = [json.loads(line) for line in (folder / 'chid_predictions.jsonl').read_text().splitlines()]
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]['blanks'], 3)
        self.assertEqual([len(row) for row in predictions[0]['conditional_loglikelihood']], [10, 10, 10])
        self.assertEqual(len(set(predictions[0]['prediction'])), 3)
        self.assertEqual(table['scores']['chid'], predictions[0]['correct'] / 3)
        sample = json.loads((folder / 'samples/clue_v2_chid.jsonl').read_text())
        self.assertEqual(len(sample['arguments']), 30)
        self.assertEqual([arg[1] for arg in sample['arguments'][:10]], list('ABCDEFGHIJ'))
        self.assertEqual({p.name: p.read_bytes() for p in self.model_path.iterdir() if p.is_file()}, self.snapshot)

    def test_full_profile_isolation_and_no_backend_or_mode_fallback(self):
        from scripts.evaluation.lmeh.protocol import benchmark_spec
        from scripts.evaluation.lmeh.run import main, output_directory
        self.assertEqual(benchmark_spec('clue', 'full-v2')['leaves'], 9)
        paths = {output_directory(self.root, 'clue', 'M', clue_profile=p) for p in ('legacy', 'core-v2', 'full-v2')}
        self.assertEqual(len(paths), 3)
        for extra in (['--benchmark', 'all'], ['--mode', 'base'], ['--backend', 'vllm'], ['--batch-size', '2']):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                main(['--benchmark', 'clue', '--clue-profile', 'full-v2', '--stage', 'inspect', *extra])

if __name__ == '__main__':
    unittest.main(verbosity=2)
