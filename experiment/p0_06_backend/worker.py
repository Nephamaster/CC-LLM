"""Isolated preparation, HF cache paths, vLLM queries and final file verification."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from experiment.p0_01_generation.worker import runtime
from .common import (MODES, append_jsonl, cases, check_prompt, distribution, identity,
                     save_vectors, verify_identity, write_json)


def environment(run):
    if version('vllm').split('+')[0] != '0.33.0':
        raise ValueError('this probe targets the recorded vLLM 0.33.0')
    path = run / 'environment/report.json'
    report = {'python': sys.executable, 'ninja': shutil.which('ninja'), 'nvcc_on_path': shutil.which('nvcc'),
              'flashinfer_sampling_module_ready': False}
    write_json(path, report)
    try:
        if not report['ninja']:
            raise RuntimeError('ninja executable is not on PATH after adding the evaluation environment bin; '
                               'install ninja in that environment if absent; no automatic dependency changes were made')
        command = subprocess.run([report['ninja'], '--version'], capture_output=True, text=True, check=True)
        report['ninja_version'] = command.stdout.strip()
        import flashinfer
        from flashinfer.sampling import get_sampling_module
        report['flashinfer_version'] = getattr(flashinfer, '__version__', None)
        # Build/load the exact sampling module named in v0's failed warm-up, before any model allocation.
        get_sampling_module()
        report['flashinfer_sampling_module_ready'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        write_json(path, report)


def prepare(run, model_path):
    from transformers import AutoTokenizer
    if version('vllm').split('+')[0] != '0.33.0':
        raise ValueError('this probe targets the recorded vLLM 0.33.0; preserve failure rather than upgrade automatically')
    saved = identity(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    for case in cases(run):
        check_prompt(tokenizer, case, saved['config']['vocab_size'])
        if len(case['teacher_forced_prefix_ids']) + 1 > min(8192, saved['config']['max_position_embeddings']):
            raise ValueError('model context window cannot hold the fixed endpoint; refusing truncation')
    write_json(run / 'identity.json', saved)


def hf_vectors(model, case):
    import torch
    from scripts.train.downstream.dev_check import forward
    prompt, continuation = case['prompt_ids'], case['common_generated_prefix_ids']
    with torch.inference_mode():
        full = forward(model, prompt + continuation, cache=False).logits[0, -1].detach().float().cpu()
        output = forward(model, prompt + continuation, cache=True)
        on = output.logits[0, -1].detach().float().cpu()
        del output
        output = forward(model, prompt, cache=True)
        lengths = [output.past_key_values.get_seq_length()]
        if lengths[-1] != len(prompt):
            raise ValueError('HF initial cache length differs')
        for index, token in enumerate(continuation, 1):
            output = forward(model, [token], cache=True, past=output.past_key_values)
            lengths.append(output.past_key_values.get_seq_length())
            if lengths[-1] != len(prompt) + index:
                raise ValueError('HF incremental cache length differs')
        incremental = output.logits[0, -1].detach().float().cpu()
    return dict(zip(MODES, (full, on, incremental))), lengths


def collect_hf(run, model_path, device='cuda:0'):
    from scripts.evaluation.ppl.evaluate import load_model, runtime_info
    saved = verify_identity(run, model_path)
    model, tokenizer, loading = load_model(str(model_path), 'bfloat16', device, 'sdpa')
    folder = run / 'hf'
    write_json(folder / 'loading.json', runtime_info(model, tokenizer, loading))
    for index, case in enumerate(cases(run)):
        check_prompt(tokenizer, case, saved['config']['vocab_size'])
        print(f'[P0-06 HF] {case["case_id"]}', flush=True)
        values, lengths = hf_vectors(model, case)
        if any(vector.numel() != saved['config']['vocab_size'] for vector in values.values()):
            raise ValueError('HF output vocabulary differs from the hashed model config')
        save_vectors(folder / f'{index}.npy', values, MODES)
        append_jsonl(folder / 'scores.jsonl', {'case_id': case['case_id'], 'input_ids': case['teacher_forced_prefix_ids'],
            'vectors': f'{index}.npy', 'vector_modes': list(MODES), 'cache_lengths': lengths,
            'modes': {mode: distribution(vector, tokenizer, case['next_token_ids']) for mode, vector in values.items()}})
    verify_identity(run, model_path)


def full_output_scores(output, vocab_size):
    """The vLLM field is named logprob, but this engine explicitly returns raw_logits."""
    import torch
    if output.logprobs is None or len(output.logprobs) != 1:
        raise ValueError('vLLM full-prefix probe needs exactly one complete score row')
    data = output.logprobs[0]
    if set(data) != set(range(vocab_size)):
        raise ValueError('vLLM did not return the entire raw output vocabulary')
    return torch.tensor([float(data[i].logprob) for i in range(vocab_size)], dtype=torch.float32)


def one_output(engine, prompt_ids, parameters):
    result = engine.generate([{'prompt_token_ids': list(prompt_ids)}], sampling_params=parameters, use_tqdm=False)
    if len(result) != 1 or list(result[0].prompt_token_ids) != list(prompt_ids) or len(result[0].outputs) != 1:
        raise ValueError('vLLM changed prompt IDs or returned unexpected sequence count')
    return result[0].outputs[0]


def collect_vllm(run, model_path, gpu_memory_utilization=None):
    from vllm import LLM, SamplingParams
    saved = verify_identity(run, model_path)
    parameters = {'model': str(model_path), 'trust_remote_code': False, 'dtype': 'bfloat16',
        'tensor_parallel_size': 1, 'seed': 42, 'max_model_len': 8192,
        'generation_config': 'vllm', 'logprobs_mode': 'raw_logits', 'max_logprobs': -1,
        'enable_prefix_caching': False}
    if gpu_memory_utilization is not None:
        parameters['gpu_memory_utilization'] = gpu_memory_utilization
    engine = LLM(**parameters)
    config = engine.llm_engine.vllm_config
    if config.model_config.logprobs_mode != 'raw_logits' or config.cache_config.enable_prefix_caching:
        raise ValueError('requested raw_logits/no cross-request prefix-cache controls were not applied')
    folder = run / 'vllm'
    def fields(value, names):
        return {name: getattr(value, name, None) for name in names}
    write_json(folder / 'engine.json', {'constructor': parameters,
        'model_config': fields(config.model_config, ('model', 'model_impl', 'dtype', 'runner_type', 'logprobs_mode', 'max_model_len', 'quantization')),
        'cache_config': fields(config.cache_config, ('block_size', 'cache_dtype', 'gpu_memory_utilization', 'num_gpu_blocks', 'enable_prefix_caching')),
        'scheduler_config': fields(config.scheduler_config, ('max_num_seqs', 'max_num_batched_tokens', 'enable_chunked_prefill')),
        'compilation_config': fields(config.compilation_config, ('mode', 'backend', 'cudagraph_mode', 'cudagraph_capture_sizes')),
        'notice': 'cross-request prefix caching is off; within-sequence KV decode cache remains enabled; other engine optimizations keep installed defaults'})
    tokenizer = engine.get_tokenizer()
    base = {'temperature': 0., 'top_p': 1., 'top_k': -1, 'min_p': 0., 'n': 1, 'seed': 42,
            'repetition_penalty': 1., 'presence_penalty': 0., 'frequency_penalty': 0.,
            'ignore_eos': True, 'min_tokens': 0, 'stop': [], 'stop_token_ids': [], 'detokenize': False}
    for index, case in enumerate(cases(run)):
        print(f'[P0-06 vLLM] {case["case_id"]}', flush=True)
        check_prompt(tokenizer, case, saved['config']['vocab_size'])
        # These bounded greedy decodes are not teacher forced; compare only if the shared context reproduces.
        tracked_ids = list(case['next_token_ids'].values())
        count = len(case['common_generated_prefix_ids']) + 1
        replay_params = {**base, 'max_tokens': count, 'logprob_token_ids': tracked_ids}
        replay = one_output(engine, case['prompt_ids'], SamplingParams(**replay_params))
        if len(replay.token_ids) != count or replay.logprobs is None or len(replay.logprobs) != count:
            raise ValueError('bounded vLLM decode did not return every requested score row')
        prefix_matches = list(replay.token_ids[:-1]) == case['common_generated_prefix_ids']
        endpoint = replay.logprobs[-1]
        if not all(token in endpoint for token in tracked_ids):
            raise ValueError('vLLM omitted a tracked divergence candidate')
        raw = {name: {'id': token, 'logit': float(endpoint[token].logprob), 'rank_engine': endpoint[token].rank}
               for name, token in case['next_token_ids'].items()}
        if not all(math.isfinite(value['logit']) for value in raw.values()):
            raise ValueError('non-finite tracked vLLM endpoint logits')
        full_params = {**base, 'max_tokens': 1, 'logprobs': -1}
        full = one_output(engine, case['teacher_forced_prefix_ids'], SamplingParams(**full_params))
        if len(full.token_ids) != 1:
            raise ValueError('vLLM full-prefix numerical probe needs exactly one output token')
        values = full_output_scores(full, saved['config']['vocab_size'])
        info = distribution(values, tokenizer, case['next_token_ids'])
        chosen = int(full.token_ids[0])
        if values[chosen] != values.max():
            raise ValueError('vLLM greedy token is not a raw-logit maximum under the neutral sampling controls')
        save_vectors(folder / f'{index}.npy', {'full_prefill': values}, ('full_prefill',))
        append_jsonl(folder / 'scores.jsonl', {'case_id': case['case_id'],
            'input_ids': case['teacher_forced_prefix_ids'], 'vectors': f'{index}.npy', 'vector_modes': ['full_prefill'],
            'full_prefill': {**info, 'engine_selected_id': chosen},
            'bounded_decode': {'actual_generated_ids': list(replay.token_ids), 'expected_length': count,
                'shared_prefix_matches': prefix_matches, 'comparable_to_fixed_endpoint': prefix_matches,
                'engine_selected_id': int(replay.token_ids[-1]), 'tracked_raw_logits': raw,
                'pair_logit_gap_vllm_minus_hf': raw['vllm']['logit'] - raw['hf']['logit'],
                'notice': 'tracked scores are raw logits, not normalized logprobs; exclude endpoint comparison when prefix differs'},
            'sampling': {'full_prefill': full_params, 'bounded_decode': replay_params}})
    verify_identity(run, model_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--stage', choices=('environment', 'prepare', 'hf', 'vllm', 'verify'), required=True)
    parser.add_argument('--gpu-memory-utilization', type=float)
    args = parser.parse_args()
    output = args.run / args.stage
    info = runtime()
    import torch
    uuid = getattr(torch.cuda.get_device_properties(0), 'uuid', None) if torch.cuda.is_available() else None
    info['gpu_uuid'] = str(uuid) if uuid else None
    info['autocast_cuda'] = torch.is_autocast_enabled('cuda')
    info['float32_matmul_precision'] = torch.get_float32_matmul_precision()
    write_json(output / 'runtime.json', info)
    try:
        if args.stage == 'environment':
            environment(args.run)
        elif args.stage == 'prepare':
            prepare(args.run, args.model.resolve())
        elif args.stage == 'hf':
            collect_hf(args.run, args.model.resolve())
        elif args.stage == 'vllm':
            collect_vllm(args.run, args.model.resolve(), args.gpu_memory_utilization)
        else:
            verify_identity(args.run, args.model.resolve(), hash_weights=True)
        write_json(output / 'status.json', {'state': 'complete'})
    except Exception as error:
        traceback.print_exc()
        write_json(output / 'status.json', {'state': 'failed', 'error': f'{type(error).__name__}: {error}'})
        raise


if __name__ == '__main__':
    main()
