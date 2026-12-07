"""One official model, identical frozen inputs, two generation budgets, raw HF stops."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import traceback

from experiment.p0_01_generation.records import write_json
from experiment.p0_01_generation.worker import read_cases, runtime
from experiment.p0_02_official.worker import prepare, generate_cases


def collect(run, model_path, device):
    import torch
    from transformers import set_seed
    from scripts.evaluation.lmeh.backend import StrictHFLM
    from scripts.evaluation.ppl.evaluate import load_model, runtime_info

    args = SimpleNamespace(run=run, model=model_path, device=device)
    prepare(args)  # Existing official-shape/EOS/native-template/weights guards; no weights loaded yet.
    cases = read_cases(run / 'prepared.jsonl')
    provenance = json.loads((run / 'inputs/inputs.json').read_text())
    if len(cases) != 8 or [case['id'] for case in cases] != [f'cmnli/{i}' for i in range(8)]:
        raise ValueError('exactly the eight frozen CMNLI cases are required')
    identity = json.loads((run / 'model.json').read_text())
    if identity['native_chat_template_sha256'] != provenance['native_template_sha256']:
        raise ValueError('official template differs from v3')
    for case in cases:
        if case['prompt'] != case['historical_prompt'] or case['prompt_ids'] != case['historical_prompt_ids']:
            raise ValueError('native prompt text/IDs differ from v3; refusing an unmatched budget comparison')
    model, tokenizer, loading = load_model(str(model_path), 'bfloat16', device, 'sdpa')
    model.config.use_cache = model.generation_config.use_cache = True
    write_json(run / 'loading.json', runtime_info(model, tokenizer, loading))
    backend = StrictHFLM(pretrained=model, tokenizer=tokenizer, backend='causal', batch_size=1,
                        max_length=identity['context_limit'], device=device, add_bos_token=False, softmax_dtype='float32')
    backend.instruct_protocol = {'formatter': 'v3 frozen official native non-thinking prompts'}
    for budget in (128, 512):
        output = run / f'budget{budget}'
        output.mkdir()
        args.stage, args.output = f'budget{budget}', output
        try:
            for case in cases:
                # Only the generation budget changes; each independent call gets the same RNG seed.
                selected = deepcopy(case)
                selected['budget'] = selected['generation']['max_gen_toks'] = budget
                set_seed(42)
                generate_cases(args, model, tokenizer, [selected], backend)
            write_json(output / 'status.json', {'state': 'complete', 'cases': 8, 'budget': budget})
        except Exception as error:
            write_json(output / 'status.json', {'state': 'failed', 'error': f'{type(error).__name__}: {error}'})
            raise
    # File metadata/weight stats establish stability during the probe, not a full weight-content hash.
    for name, expected in identity['metadata_sha256'].items():
        if hashlib.sha256((model_path / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'model metadata changed during comparison: {name}')
    for weight in identity['weights']:
        stat = (model_path / weight['name']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (weight['bytes'], weight['mtime_ns']):
            raise ValueError('model weights changed during comparison')


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    write_json(args.run / 'runtime.json', runtime())
    try:
        collect(args.run, args.model.resolve(), args.device)
        write_json(args.run / 'status.json', {'state': 'complete'})
    except Exception as error:
        traceback.print_exc()
        write_json(args.run / 'status.json', {'state': 'failed', 'error': f'{type(error).__name__}: {error}'})
        raise


if __name__ == '__main__':
    main()
