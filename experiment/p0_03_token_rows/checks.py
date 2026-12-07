"""CPU tests of exact row identity, real tied-token adapters and backward."""
import json
from pathlib import Path
import tarfile
import unittest

from .gradients import load_probe_model, probe, raw_layer
from .rows import audit, distance, selected_tensor


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from peft import PeftModel
        from experiment.p0_03_closeout.checks import Checks as Fixture
        from scripts.evaluation.ppl.evaluate import load_model
        Fixture.setUpClass()
        cls.fixture = Fixture
        cls.root = Fixture.root
        model, _, _ = load_model(str(Fixture.source), 'float32', 'cpu', 'sdpa')
        with torch.no_grad():
            model.get_input_embeddings().weight[2].copy_(model.get_input_embeddings().weight[1])
        model.to(torch.bfloat16).save_pretrained(Fixture.source)
        model, _, _ = load_model(str(Fixture.source), 'float32', 'cpu', 'sdpa')
        model = PeftModel.from_pretrained(model, str(Fixture.adapter), is_trainable=True)
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        cls.sft_report = Fixture.adapter_run / 'sft_report.json'
        cls.sft_report.write_text(json.dumps({'trainable_names': trainable}))
        model.merge_and_unload(safe_merge=True).to(torch.bfloat16).save_pretrained(Fixture.published)
        cls.spec = {**Fixture.spec, 'eos_id': 2, 'im_start_id': 1, 'endoftext_id': 3,
                    'sft_report': str(cls.sft_report), 'candidate_ids': [1, 2, 3, 4], 'peer_ids': [1, 2]}

    @classmethod
    def tearDownClass(cls):
        cls.fixture.tearDownClass()

    def test_exact_row_audit_and_small_difference(self):
        import torch
        result = audit(self.spec)
        for artifact in result['artifacts'].values():
            self.assertIn(1, artifact['eos_equal_candidate_ids'])
            self.assertTrue(artifact['head_omitted_tied_alias'])
            self.assertTrue(artifact['raw_argmax_eos_blocked_by_smaller_identical_row'])
        self.assertTrue(result['source_to_published']['head']['exact_equal'])
        self.assertFalse(distance(torch.ones(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64) + 1e-8)['exact_equal'])

    def test_shards_missing_bias_and_single_file_precedence(self):
        import torch
        from safetensors.torch import save_file
        folder = self.root / 'shard-check'
        folder.mkdir()
        save_file({'weight': torch.arange(12).reshape(3, 4)}, folder / 'shard.safetensors')
        (folder / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'weight': 'shard.safetensors'}}))
        selected = selected_tensor(folder, 'weight', [2, 0])
        self.assertEqual(selected['values'].tolist(), [[8, 9, 10, 11], [0, 1, 2, 3]])
        self.assertIsNone(selected_tensor(folder, 'lm_head.bias', [0]))
        (folder / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'weight': 'missing.safetensors'}}))
        with self.assertRaises(FileNotFoundError):
            selected_tensor(folder, 'weight', [0])
        save_file({'weight': torch.ones(3, 4)}, folder / 'model.safetensors')
        self.assertEqual(selected_tensor(folder, 'weight', [0])['values'].tolist(), [[1, 1, 1, 1]])

    def test_original_and_shared_eos_row_backward_without_updates(self):
        import torch
        from experiment.p0_03_eos.common import template_from
        points = [point for point in self.fixture.samples['points'] if point['generate']]
        results, vectors = {}, {}
        for variant in ('original', 'eos_row'):
            folder = self.root / variant
            folder.mkdir()
            model, _, info = load_probe_model(self.spec, variant, 'cpu')
            self.assertTrue(info['base_weights_tied'])
            self.assertEqual(len(info['row_parameter_names']), int(variant == 'eos_row'))
            if variant == 'eos_row':
                self.assertTrue(info['row_parameter_shared'])
            template, _ = template_from(self.fixture.source, self.fixture.args_path, train=True)
            result = probe(model, template, points, self.spec, folder, 'cpu', self.fixture.samples['saved_loss_settings'])
            self.assertTrue(result['trainable_parameters_unchanged'])
            self.assertTrue(result['selected_base_rows_unchanged'])
            self.assertTrue(result['trainable_mask_preserved'])
            self.assertEqual(result['optimizer_steps'], 0)
            eos = next(row for row in result['backward_passes'] if row['mode'] == 'eos_only')
            self.assertTrue(all(row['gradients_finite'] for row in result['backward_passes']))
            self.assertGreater(sum(group['l2_norm'] for name, group in eos['gradients'].items() if name.startswith('lora')), 0)
            self.assertTrue(eos['frozen_base_head_grad_is_none'])
            self.assertGreater(eos['eos_target_output_branch']['row_gradient_difference_l2'], 0)
            if variant == 'eos_row':
                self.assertGreater(eos['gradients']['eos_row']['l2_norm'], 0)
            results[variant] = result
            vectors[variant] = torch.load(folder / 'initial_logits.pt', weights_only=True)
        for point in vectors['original']:
            self.assertTrue(torch.equal(vectors['original'][point], vectors['eos_row'][point]))

    def test_pgca_tied_row_has_real_eos_gradient(self):
        import torch
        from peft import get_peft_model, LoraConfig
        from src.configuration_qwen3_pgca import Qwen3PGCAConfig
        from src.modeling_qwen3_pgca import Qwen3PGCAForCausalLM
        from experiment.p0_03_eos.common import template_from
        template, _ = template_from(self.fixture.source, self.fixture.args_path, train=True)
        config = Qwen3PGCAConfig(vocab_size=len(template.tokenizer), hidden_size=16, intermediate_size=32,
            num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=512, eos_token_id=[2, 3], pad_token_id=3, tie_word_embeddings=True,
            use_pgca=True, pgca_layers=[1, 2], pgca_context_enabled=True, pgca_context_mode='shared',
            pgca_context_hidden_size=8, pgca_context_num_heads=2, pgca_context_intermediate_size=16,
            pgca_max_pinyin_per_char=2, pgca_feature_embedding_dim=4,
            pgca_feature_vocab_sizes={key: 5 for key in ('pinyin', 'shengmu', 'yunmu', 'tone', 'stroke_count', 'radical_stroke', 'structure')})
        model = Qwen3PGCAForCausalLM(config)
        builder = model.model.feature_memory_builder
        token = self.fixture.samples['points'][0]['input_ids'][4]
        with torch.no_grad():
            builder.feature_index_ready.fill_(True)
            builder.is_hanzi[token] = True
            builder.pinyin_mask[token, 0] = True
            builder.token_type_ids[token] = 1
            for key in ('pinyin_ids', 'shengmu_ids', 'yunmu_ids', 'tone_ids'):
                getattr(builder, key)[token, 0] = 3
            for key in ('stroke_count_ids', 'radical_stroke_ids', 'structure_ids'):
                getattr(builder, key)[token] = 3
            for name, parameter in model.named_parameters():
                if '.pgca_attn.o_proj.weight' in name:
                    parameter.normal_(std=.02)
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'],
            trainable_token_indices=[2], ensure_weight_tying=True, task_type='CAUSAL_LM'))
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if 'lora_B' in name:
                    parameter.normal_(std=.02)
        self.assertTrue(raw_layer(model.get_input_embeddings()).weight is raw_layer(model.get_output_embeddings()).weight)
        points = [point for point in self.fixture.samples['points'] if point['generate']]
        folder = self.root / 'pgca-gradient'
        folder.mkdir()
        result = probe(model, template, points, self.spec, folder, 'cpu', self.fixture.samples['saved_loss_settings'])
        self.assertGreater(result['backward_passes'][1]['gradients']['eos_row']['l2_norm'], 0)
        self.assertTrue(result['trainable_parameters_unchanged'])

    def test_missing_prior_produces_archive_without_running_models(self):
        from unittest.mock import patch
        from .run import main
        folder = self.root / 'blocked'
        with patch('experiment.p0_03_token_rows.run.HERE', folder), \
             patch('sys.argv', ['token-rows', '--models', 'base', '--closeout-run', str(self.root / 'missing')]):
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertEqual(result.exception.code, 1)
        data = json.loads((folder / 'runs/v0/summary.json').read_text())
        self.assertTrue(all(row['state'] == 'blocked' for row in data['cells']))
        with tarfile.open(folder / 'runs/v0.tar.gz') as archive:
            self.assertIn('v0/base/original/status.json', archive.getnames())

    def test_runner_all_stages_on_tiny_checkpoint(self):
        import torch
        from peft import PeftModel
        from unittest.mock import patch
        from scripts.evaluation.ppl.evaluate import load_model
        from scripts.train.downstream.dev_check import forward
        from .run import main
        prior = self.root / 'prior/base'
        (prior / 'precision-fp32').mkdir(parents=True)
        (prior / 'spec.json').write_text(json.dumps(self.fixture.spec))
        (prior / 'samples.json').write_text(json.dumps(self.fixture.samples))
        model, _, _ = load_model(str(self.fixture.source), 'float32', 'cpu', 'sdpa')
        model = PeftModel.from_pretrained(model, str(self.fixture.adapter)).eval()
        vectors = {}
        with torch.inference_mode():
            for point in self.fixture.samples['points']:
                if point['generate']:
                    vectors[point['id']] = forward(model, point['input_ids'][:point['eos_position']]).logits[0, -1].float().cpu()
        torch.save(vectors, prior / 'precision-fp32/logits.pt')
        (prior / 'precision-fp32/scores.jsonl').write_text(json.dumps(
            {'endpoint': {'tracked': {'fixture first token': {'id': 4}}}}) + '\n')
        folder = self.root / 'full-run'
        with patch('experiment.p0_03_token_rows.run.HERE', folder), \
             patch('sys.argv', ['token-rows', '--models', 'base', '--closeout-run', str(prior.parent), '--device', 'cpu']):
            main()
        result = json.loads((folder / 'runs/v0/summary.json').read_text())
        self.assertTrue(result['all_collected'])
        self.assertTrue(all(row['exact_logits'] for row in result['diagnoses']['base']['initial_logits_comparison'].values()))
        with tarfile.open(folder / 'runs/v0.tar.gz') as archive:
            self.assertIn('v0/base/eos_row/initial_logits.pt', archive.getnames())
            self.assertFalse(any(name.endswith('.safetensors') for name in archive.getnames()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
