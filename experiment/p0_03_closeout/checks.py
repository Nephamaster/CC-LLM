"""Focused CPU validation with real Qwen3, nonzero LoRA and Swift Trainer loss."""
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest

from .core import aggregate, causal_ce, prepare, swift_loss_check
from .run import summarize
from .worker import collect


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from peft import get_peft_model, LoraConfig
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
        from scripts.evaluation.ppl.evaluate import load_model
        from experiment.p0_03_eos.common import template_from

        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.tmp = tempfile.TemporaryDirectory(prefix='cc-closeout-checks-')
        cls.root = Path(cls.tmp.name)
        cls.source = cls.root / 'source'
        cls.adapter_run = cls.root / 'adapters/run'
        cls.adapter = cls.adapter_run / 'checkpoint-1641'
        cls.published = cls.root / 'published'
        cls.source.mkdir()
        tok = Tokenizer(models.BPE(unk_token='<unk>'))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(['question Answer user assistant'], trainers.BpeTrainer(vocab_size=280,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
            special_tokens=['<unk>', '<|im_start|>', '<|im_end|>', '<|endoftext|>']))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token='<unk>',
            eos_token='<|endoftext|>', pad_token='<|endoftext|>',
            additional_special_tokens=['<|im_start|>', '<|im_end|>'])
        tokenizer.save_pretrained(cls.source)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tokenizer), hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, max_position_embeddings=512, tie_word_embeddings=True,
            eos_token_id=[2, 3], pad_token_id=3)).to(torch.bfloat16).eval()
        model.generation_config.forced_eos_token_id = 2
        model.save_pretrained(cls.source)
        model, _, _ = load_model(str(cls.source), 'float32', 'cpu', 'sdpa')
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if 'lora_B' in name:
                    parameter.normal_(std=.03)
        model.save_pretrained(cls.adapter)
        model.merge_and_unload(safe_merge=True).to(torch.bfloat16).save_pretrained(cls.published)
        tokenizer.save_pretrained(cls.published)
        cls.paths = {}
        for group in ('train', 'dev'):
            path = cls.root / f'{group}.jsonl'
            examples = [{'messages': [{'role': 'user', 'content': f'question {i}'},
                                     {'role': 'assistant', 'content': f'Answer {i}.'}]} for i in range(12)]
            if group == 'dev':
                examples[3]['messages'][-1]['content'] += ' Longer fixture.'
            path.write_text(''.join(json.dumps(row) + '\n' for row in examples))
            cls.paths[group] = path
        cls.args_path = cls.adapter_run / 'args.json'
        saved = {'model': str(cls.source), 'model_type': 'qwen3', 'template': 'cc_llm_instruction',
            'external_plugins': [str(Path(__file__).resolve().parents[2] / 'scripts/train/downstream/plugin.py')],
            'max_length': 512, 'truncation_strategy': 'delete', 'dataset': [str(cls.paths['train'])],
            'val_dataset': [str(cls.paths['dev'])], 'loss_scale': 'default', 'padding_side': 'right',
            'enable_thinking': False, 'add_non_thinking_prefix': False, 'disable_ignore_empty_think': True,
            'use_chat_template': True, 'packing': False, 'padding_free': False,
            'bf16': True, 'fp16': False, 'use_logits_to_keep': False}
        cls.args_path.write_text(json.dumps(saved))
        template, _ = template_from(cls.source, cls.args_path, train=True)
        dev4 = json.loads(cls.paths['dev'].read_text().splitlines()[3])
        encoded = template.encode(dev4)
        end = max(i for i, token in enumerate(encoded['input_ids']) if token == 2)
        cls.spec = {'source_model': str(cls.source), 'adapter': str(cls.adapter),
            'published_model': str(cls.published), 'training_args': str(cls.args_path),
            'final_stage': 'step-1641', 'points': [{'id': 'dev-0/4', 'input_ids': encoded['input_ids'][:end]}]}
        cls.spec_path = cls.root / 'spec.json'
        cls.spec_path.write_text(json.dumps(cls.spec))
        cls.samples_path = cls.root / 'samples.json'
        cls.samples = prepare(cls.spec, cls.samples_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_frozen_selection_and_invalid_contract(self):
        points = self.samples['points']
        self.assertEqual([sum(p['group'] == group for p in points) for group in ('train', 'dev')], [10, 10])
        self.assertEqual([p['id'] for p in points if p['generate']], ['train/1', 'dev/4'])
        self.assertNotIn('dev/3', [p['id'] for p in points])
        for p in points:
            self.assertEqual(p['input_ids'][p['eos_position']], p['im_end_id'])
            self.assertEqual(p['historically_consumed_before_checkpoint'].split(';')[0], 'unknown')
        original = json.loads(self.args_path.read_text())
        try:
            self.args_path.write_text(json.dumps(dict(original, packing=True)))
            with self.assertRaisesRegex(ValueError, 'unpacked'):
                prepare(self.spec, self.root / 'invalid.json')
        finally:
            self.args_path.write_text(json.dumps(original))
        bad = dict(self.spec, points=[{'id': 'dev-0/4', 'input_ids': [1]}])
        with self.assertRaisesRegex(ValueError, 'Dev/4 differs'):
            prepare(bad, self.root / 'mismatched.json')

    def test_causal_shift_ignore_and_weighted_aggregate(self):
        import torch
        from torch.nn import functional as F
        x = torch.tensor([[[1., 2., 3.], [3., 2., 1.], [2., 1., 3.], [0., 0., 0.]]])
        labels = torch.tensor([[-100, 2, -100, 1]])
        actual = causal_ce(x, labels, 2, chunk=1)
        self.assertAlmostEqual(actual['eos']['mean_nll'], float(F.cross_entropy(x[0, :1], torch.tensor([2]))))
        self.assertAlmostEqual(actual['body']['mean_nll'], float(F.cross_entropy(x[0, 2:3], torch.tensor([1]))))
        values = aggregate([{'group': 'train', 'loss': actual, 'endpoint': {'argmax_id': 2}, 'im_end_id': 2}])
        self.assertEqual(values['train']['eos']['tokens'], 1)
        self.assertIsNone(values['dev']['eos']['mean_nll'])
        with self.assertRaises(ValueError):
            causal_ce(x[:, :2], labels, 2)

    def test_real_score_loss_precision_and_cpu_merge(self):
        import torch
        parent = self.root / 'result'
        for stage, mode, adapter, dtype in [('source', 'score', None, 'bfloat16'),
                ('step-1641', 'score', self.adapter, 'bfloat16'),
                ('precision-fp32', 'precision', self.adapter, 'float32'),
                ('merge-fp32', 'merge', self.adapter, 'float32')]:
            path = parent / stage
            path.mkdir(parents=True)
            collect(SimpleNamespace(spec=self.spec_path,
                samples=self.root / 'unneeded-samples.json' if mode == 'merge' else self.samples_path, output=path, stage=stage,
                mode=mode, adapter=adapter, dtype=dtype, device='cpu', loss_check=stage == 'step-1641'))
            self.assertEqual(json.loads((path / 'status.json').read_text())['state'], 'complete')
        loss = json.loads((parent / 'step-1641/loss_check.json').read_text())
        self.assertGreater(loss['eos_targets_in_original_batch'], 0)
        self.assertTrue(loss['full']['matches_manual'])
        self.assertTrue(loss['eos_masked']['matches_manual'])
        self.assertEqual(loss['eos_masked']['manual']['eos']['tokens'], 0)
        vectors = torch.load(parent / 'step-1641/logits.pt', weights_only=True)
        self.assertEqual(len(vectors), 2)
        scores = {row['id']: row for row in map(json.loads, (parent / 'step-1641/scores.jsonl').read_text().splitlines())}
        for row in map(json.loads, (parent / 'step-1641/generation.jsonl').read_text().splitlines()):
            self.assertEqual(row['generated_ids'][0], int(vectors[row['point']].argmax()))
            self.assertEqual(scores[row['point']]['prefix_endpoint']['argmax_id'], row['generated_ids'][0])
        self.assertEqual(len(json.loads((parent / 'precision-fp32/precision_comparison.json').read_text())), 2)
        self.assertTrue(json.loads((parent / 'merge-fp32/published_tensors.json').read_text())['all_equal_after_storage_cast'])

    def test_failed_job_kept_in_archive(self):
        run = self.root / 'archive-test'
        (run / 'base/source').mkdir(parents=True)
        (run / 'base/source/status.json').write_text(json.dumps({'state': 'failed', 'reason': 'fixture'}))
        (run / 'base/source/logits.pt').write_bytes(b'fixture')
        result = summarize(run, [('base', 'source'), ('base', 'step-500')])
        self.assertFalse(result['all_collected'])
        self.assertEqual(result['cells'][1]['state'], 'not_run')
        with tarfile.open(run.with_suffix('.tar.gz')) as handle:
            self.assertIn('archive-test/base/source/logits.pt', handle.getnames())

    def test_real_pgca_swift_loss_includes_eos(self):
        import torch
        from peft import get_peft_model, LoraConfig
        from src.configuration_qwen3_pgca import Qwen3PGCAConfig
        from src.modeling_qwen3_pgca import Qwen3PGCAForCausalLM
        from experiment.p0_03_eos.common import template_from
        template, _ = template_from(self.source, self.args_path, train=True)
        config = Qwen3PGCAConfig(vocab_size=len(template.tokenizer), hidden_size=16, intermediate_size=32,
            num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=512, eos_token_id=[2, 3], pad_token_id=3,
            use_pgca=True, pgca_layers=[1, 2], pgca_context_enabled=True, pgca_context_mode='shared',
            pgca_context_hidden_size=8, pgca_context_num_heads=2, pgca_context_intermediate_size=16,
            pgca_max_pinyin_per_char=2, pgca_feature_embedding_dim=4,
            pgca_feature_vocab_sizes={key: 5 for key in ('pinyin', 'shengmu', 'yunmu', 'tone', 'stroke_count', 'radical_stroke', 'structure')})
        model = Qwen3PGCAForCausalLM(config).eval()
        builder = model.model.feature_memory_builder
        token = self.samples['points'][0]['input_ids'][4]
        with torch.no_grad():
            builder.is_hanzi[token] = True
            builder.pinyin_mask[token, 0] = True
            builder.token_type_ids[token] = 1
            builder.feature_index_ready.fill_(True)
            for key in ('pinyin_ids', 'shengmu_ids', 'yunmu_ids', 'tone_ids'):
                getattr(builder, key)[token, 0] = 3
            for key in ('stroke_count_ids', 'radical_stroke_ids', 'structure_ids'):
                getattr(builder, key)[token] = 3
            for name, parameter in model.named_parameters():
                if '.pgca_attn.o_proj.weight' in name:
                    parameter.normal_(std=.02)
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if 'lora_B' in name:
                    parameter.normal_(std=.02)
        result = swift_loss_check(model, template, [p for p in self.samples['points'] if p['generate']],
            self.samples['saved_loss_settings'], self.root / 'pgca-loss', 'cpu')
        self.assertEqual(result['state'], 'complete')
        self.assertTrue(result['full']['matches_manual'])
        self.assertTrue(result['eos_masked']['matches_manual'])
        self.assertEqual(result['full']['manual']['eos']['tokens'], 2)

    def test_preflight_failure_still_packages_all_jobs(self):
        from unittest.mock import patch
        from .run import main
        folder = self.root / 'blocked-run'
        with patch('experiment.p0_03_closeout.run.HERE', folder), \
             patch('experiment.p0_03_closeout.run.preflight', side_effect=FileNotFoundError('fixture missing source')), \
             patch('sys.argv', ['closeout', '--models', 'base']):
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 1)
        report = json.loads((folder / 'runs/v0/summary.json').read_text())
        self.assertEqual(len(report['cells']), 7)
        self.assertTrue(all(row['state'] == 'blocked' for row in report['cells']))
        self.assertTrue((folder / 'runs/v0.tar.gz').exists())

    def test_wrong_adapter_source_rejected(self):
        config_path = self.adapter / 'adapter_config.json'
        original = config_path.read_text()
        config = json.loads(original)
        config['base_model_name_or_path'] = str(self.root / 'foreign-source')
        try:
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'fixed original source'):
                collect(SimpleNamespace(spec=self.spec_path, adapter=self.adapter))
        finally:
            config_path.write_text(original)


if __name__ == '__main__':
    unittest.main(verbosity=2)
