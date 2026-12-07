"""Disposable CPU reproduction of trained-object AMP vs bare HF reload."""
import json
from importlib.metadata import version
from pathlib import Path
import sys
import tempfile


def main():
    import torch
    from peft import PeftModel
    from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments
    from experiment.p0_03_eos_ab.checks import Checks as Fixture
    from experiment.p0_03_eos_ab.evaluate import anchors
    from experiment.p0_03_eos.common import template_from
    from experiment.p0_03_token_rows.gradients import load_probe_model
    from scripts.evaluation.ppl.evaluate import load_model

    Fixture.setUpClass()
    try:
        spec = Fixture.fixture.spec
        points = [p for p in Fixture.fixture.fixture.samples['points'] if p['generate']]
        model, _, _ = load_probe_model(spec, 'original', 'cpu')
        template, _ = template_from(Path(spec['source_model']), Path(spec['training_args']), train=True)
        for target in (model, model.get_base_model()):
            target.model_meta, target.model_info = template.model_meta, template.model_info
        with tempfile.TemporaryDirectory(prefix='cc-amp-repro-') as temporary:
            args = Seq2SeqTrainingArguments(output_dir=temporary, use_cpu=True, bf16=True,
                report_to=[], callbacks=[], check_model=False, use_logits_to_keep=False,
                per_device_train_batch_size=1, gradient_accumulation_steps=1, max_steps=2,
                learning_rate=1e-3, train_dataloader_shuffle=False, dataloader_num_workers=0,
                save_strategy='no', eval_strategy='no', remove_unused_columns=False, disable_tqdm=True)
            trainer = Seq2SeqTrainer(model=model, args=args, template=template,
                train_dataset=[points[0]['encoded'], points[1]['encoded']])
            trainer.train()
            model.eval()
            wrapped = anchors(model, points)
            was_wrapped = hasattr(model, '_original_forward')
            path = Path(temporary) / 'adapter'
            model.save_pretrained(path, save_embedding_layers=False)
            base, _, _ = load_model(spec['source_model'], 'bfloat16', 'cpu', 'sdpa')
            bare = PeftModel.from_pretrained(base, str(path)).eval()
            reloaded = anchors(bare, points)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                explicit_amp = anchors(bare, points)
            clean = trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
            clean.eval()
            unwrapped = anchors(clean, points)
            result = {'scope': 'local synthetic CPU reproduction; not rerun of school checkpoint',
                'torch': torch.__version__, 'native_amp': trainer.accelerator.native_amp,
                'environment': {'python': sys.version.split()[0], **{name: version(name) for name in
                                 ('accelerate', 'transformers', 'ms-swift', 'peft')}},
                'trained_object_had_original_forward': was_wrapped,
                'trained_object_still_has_original_forward_after_unwrap': hasattr(clean, '_original_forward'),
                'points': {key: {
                    'wrapped_vs_bare_max_abs': float((wrapped[key] - reloaded[key]).abs().max()),
                    'wrapped_equals_explicit_amp': bool(torch.equal(wrapped[key], explicit_amp[key])),
                    'unwrapped_equals_bare_reload': bool(torch.equal(unwrapped[key], reloaded[key]))}
                    for key in wrapped}}
            assert was_wrapped and result['native_amp']
            assert any(point['wrapped_vs_bare_max_abs'] > 0 for point in result['points'].values())
            assert all(point['wrapped_equals_explicit_amp'] and point['unwrapped_equals_bare_reload']
                       for point in result['points'].values())
            output = Path(__file__).with_name('amp_reproduction.json')
            output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps(result, ensure_ascii=False))
    finally:
        Fixture.tearDownClass()


if __name__ == '__main__':
    main()
