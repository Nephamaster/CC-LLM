"""Run five fixed Base backend probes sequentially; keep directories, never auto-pack."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.evaluation.runs import new_run_directory
from .common import (HERE, ROOT, MODES, cases, differences, digest, load_vectors, rows,
                     save_vectors, verify_identity, write_json)

STAGES = ('environment', 'prepare', 'hf', 'vllm', 'verify')


def reuse_hf(source, run, model):
    """Copy verified successful results into a new run; keep all source attempts intact."""
    for stage in ('prepare', 'hf'):
        if json.loads((source / stage / 'status.json').read_text())['state'] != 'complete':
            raise ValueError(f'cannot reuse incomplete {stage} stage')
    if digest(source / 'inputs/cases.jsonl') != digest(run / 'inputs/cases.jsonl'):
        raise ValueError('resume inputs differ')
    shutil.copyfile(source / 'identity.json', run / 'identity.json')
    identity = verify_identity(run, model, hash_weights=True)
    runtime = json.loads((source / 'hf/runtime.json').read_text())
    if runtime['CUDA_VISIBLE_DEVICES'] != os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('resume must select the same GPU as the successful HF stage')
    for name in ('torch', 'transformers', 'tokenizers'):
        if runtime['packages'][name] != version(name):
            raise ValueError(f'cannot reuse HF after changing {name}')
    previous = json.loads((source / 'experiment.json').read_text())
    for relative in ('scripts/evaluation/ppl/evaluate.py', 'scripts/train/downstream/dev_check.py'):
        if previous['tools_sha256'][relative] != digest(ROOT / relative):
            raise ValueError(f'cannot reuse HF after changing {relative}')
    selected, scores = cases(run), rows(source / 'hf/scores.jsonl')
    if [r['case_id'] for r in scores] != [c['case_id'] for c in selected]:
        raise ValueError('resume HF coverage differs')
    vectors, proof = [], []
    for index, (row, case) in enumerate(zip(scores, selected)):
        if row['input_ids'] != case['teacher_forced_prefix_ids'] or row['vectors'] not in (f'{index}.pt', f'{index}.npy'):
            raise ValueError('resume HF endpoint or vector filename differs')
        path = source / 'hf' / row['vectors']
        if not path.is_file():
            raise FileNotFoundError(f'source HF vectors required on the server for resume: {path}')
        data = load_vectors(path, MODES)
        for mode, value in data.items():
            if value.numel() != identity['config']['vocab_size'] or int(value.argmax()) != row['modes'][mode]['argmax_id']:
                raise ValueError('resume raw vector shape/choice disagrees with saved HF record')
            for name, token in case['next_token_ids'].items():
                if float(value[token]) != row['modes'][mode]['tracked'][name]['logit']:
                    raise ValueError('resume raw candidate score differs')
        vectors.append(data)
        proof.append({'source': str(path), 'sha256': digest(path)})
    for stage in ('prepare', 'hf'):
        shutil.copytree(source / stage, run / stage, ignore=shutil.ignore_patterns('*.pt', '*.npy'))
    for index, (row, data) in enumerate(zip(scores, vectors)):
        save_vectors(run / 'hf' / f'{index}.npy', data, MODES)
        row.update(vectors=f'{index}.npy', vector_modes=list(MODES))
    (run / 'hf/scores.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in scores))
    for stage in ('prepare', 'hf'):
        write_json(run / stage / 'status.json', {'state': 'complete', 'reused_from': str(source / stage)})
    write_json(run / 'reused_hf.json', {'source_run': str(source), 'source_vectors': proof,
        'notice': 'no new HF inference; verified original raw FP32 values exported losslessly to non-pickle npy'})


def summarize(run):
    statuses = {name: json.loads((run / name / 'status.json').read_text())
                if (run / name / 'status.json').exists() else {'state': 'not_run'} for name in STAGES}
    result = {'complete': False, 'stages': statuses, 'cases': [],
              'scope': 'five fixed numerical endpoints; not full backend equivalence, task accuracy or training acceptance'}
    if statuses['prepare']['state'] == 'complete':
        selected = cases(run)
        hf, vl = rows(run / 'hf/scores.jsonl'), rows(run / 'vllm/scores.jsonl')
        ids = [c['case_id'] for c in selected]
        full_coverage = [r['case_id'] for r in hf] == ids and [r['case_id'] for r in vl] == ids
        if full_coverage:
            for case, h, v in zip(selected, hf, vl):
                if h['input_ids'] != v['input_ids'] or h['input_ids'] != case['teacher_forced_prefix_ids']:
                    raise ValueError('HF/vLLM did not score the identical frozen endpoint')
                a = load_vectors(run / 'hf' / h['vectors'], MODES)
                b = load_vectors(run / 'vllm' / v['vectors'], ('full_prefill',))['full_prefill']
                item = {'case_id': case['case_id'], 'historical_next_tokens': case['next_token_ids'],
                    'hf': h['modes'], 'vllm_full_prefill': v['full_prefill'], 'vllm_bounded_decode': v['bounded_decode'],
                    'differences': {'hf_off_vs_full_on': differences(a[MODES[0]], a[MODES[1]]),
                        'hf_off_vs_incremental': differences(a[MODES[0]], a[MODES[2]]),
                        'hf_off_vs_vllm_prefill': differences(a[MODES[0]], b),
                        'hf_incremental_vs_vllm_prefill': differences(a[MODES[2]], b)}}
                if v['bounded_decode']['shared_prefix_matches']:
                    item['decode_pair_gap_difference'] = v['bounded_decode']['pair_logit_gap_vllm_minus_hf'] - h['modes'][MODES[2]]['pair_logit_gap_vllm_minus_hf']
                else:
                    item['decode_pair_gap_difference'] = None
                result['cases'].append(item)
        result['complete'] = full_coverage and all(s['state'] == 'complete' for s in statuses.values())
        if full_coverage:
            hr = json.loads((run / 'hf/runtime.json').read_text())
            vr = json.loads((run / 'vllm/runtime.json').read_text())
            result['gpu'] = {'same_visible_selection': hr['CUDA_VISIBLE_DEVICES'] == vr['CUDA_VISIBLE_DEVICES'],
                             'same_name': hr['gpu'] == vr['gpu'], 'uuids': [hr.get('gpu_uuid'), vr.get('gpu_uuid')],
                             'same_uuid': hr.get('gpu_uuid') == vr.get('gpu_uuid') if hr.get('gpu_uuid') and vr.get('gpu_uuid') else None}
            if not result['gpu']['same_visible_selection'] or not result['gpu']['same_name'] or result['gpu']['same_uuid'] is False:
                result['complete'] = False
                result['error'] = 'GPU identity differs between backend workers'
    write_json(run / 'summary.json', result)
    lines = ['# P0-06 五例数值对照', '', '| 阶段 | 状态 |', '|---|---|']
    lines += [f'| {name} | {status["state"]} |' for name, status in statuses.items()]
    lines += ['', '| 样本 | HF Cache Off | HF Full Cache On | HF逐Token Cache | vLLM Prefill | vLLM逐Token（前缀对齐才比较） |', '|---|---:|---:|---:|---:|---|']
    for item in result['cases']:
        modes = [item['hf'][mode]['argmax_id'] for mode in MODES]
        dec = item['vllm_bounded_decode']
        next_id = str(dec['engine_selected_id']) if dec['shared_prefix_matches'] else '前缀已不同，不比较'
        lines.append(f'| {item["case_id"]} | {modes[0]} | {modes[1]} | {modes[2]} | {item["vllm_full_prefill"]["engine_selected_id"]} | {next_id} |')
    lines += ['', 'complete只表示收集及身份检查完成，不表示后端数值相同。原始向量、tracked分数、误差与前缀见summary.json及hf/vllm目录。']
    (run / 'summary.md').write_text('\n'.join(lines) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='full Base-INS checkpoint; defaults to source identity when resuming')
    parser.add_argument('--resume-from', type=Path, help='reuse a completed prepare/HF pair in a new run; only execute environment/vLLM/verify')
    parser.add_argument('--gpu-memory-utilization', type=float, help='optional explicit vLLM memory fraction; no automatic retry or override')
    args = parser.parse_args(argv)
    if args.model is None:
        if args.resume_from is None:
            parser.error('--model is required unless --resume-from supplies the identity')
        args.model = Path(json.loads((args.resume_from / 'identity.json').read_text())['path'])
    if args.gpu_memory_utilization is not None and not 0 < args.gpu_memory_utilization <= 1:
        parser.error('gpu-memory-utilization must be in (0,1]')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('run one process/GPU, without torchrun')
    run = new_run_directory(HERE / 'runs')
    result = {'complete': False}
    try:
        (run / 'inputs').mkdir()
        for name in ('cases.jsonl', 'provenance.json'):
            shutil.copyfile(HERE / name, run / 'inputs' / name)
        cases(run)
        paths = [HERE / name for name in ('run.py', 'common.py', 'worker.py', 'run.sh')]
        paths += [ROOT / 'scripts/evaluation/ppl/evaluate.py', ROOT / 'scripts/train/downstream/dev_check.py']
        paths += [ROOT / 'experiment/p0_01_generation/records.py', ROOT / 'experiment/p0_01_generation/worker.py',
                  ROOT / 'scripts/train/downstream/dev_metrics.py']
        write_json(run / 'experiment.json', {'task': 'P0-06 five-case backend numerical probe', 'model': str(args.model.resolve()),
            'cases': 5, 'stages': list(STAGES), 'resume_from': str(args.resume_from.resolve()) if args.resume_from else None,
            'seed': 42, 'dtype': 'bfloat16', 'batch_size': 1, 'tensor_parallel_size': 1,
            'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'), 'training_steps': 0,
            'frozen_inputs_sha256': digest(run / 'inputs/cases.jsonl'),
            'tools_sha256': {str(path.relative_to(ROOT)): digest(path) for path in paths},
            'scope': 'current weights SHA256 before/after; fixed endpoints plus bounded vLLM prefix replay; no full generation benchmark'})
        active = ('environment', 'vllm', 'verify') if args.resume_from else STAGES
        for stage in active:
            output = run / stage
            output.mkdir()
            command = [sys.executable, '-B', '-m', 'experiment.p0_06_backend.worker', '--run', str(run),
                       '--model', str(args.model.resolve()), '--stage', stage]
            if stage == 'vllm' and args.gpu_memory_utilization is not None:
                command += ['--gpu-memory-utilization', str(args.gpu_memory_utilization)]
            print(f'[P0-06] {stage}: {output / "worker.log"}', flush=True)
            environment = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
            environment['PATH'] = str(Path(sys.executable).parent) + os.pathsep + environment.get('PATH', '')
            with (output / 'worker.log').open('x') as log:
                process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         env=environment)
            if process.returncode:
                status = output / 'status.json'
                if not status.exists():
                    write_json(status, {'state': 'failed', 'exit_code': process.returncode})
                break
            if stage == 'environment' and args.resume_from:
                reuse_hf(args.resume_from.resolve(), run, args.model.resolve())
    except Exception as error:
        write_json(run / 'error.json', {'error': f'{type(error).__name__}: {error}'})
        raise
    finally:
        try:
            result = summarize(run)
        except Exception as error:
            result = {'complete': False, 'summary_error': f'{type(error).__name__}: {error}'}
            write_json(run / 'summary.json', result)
        print(f'[P0-06] complete={result["complete"]}; 结果目录：{run}', flush=True)
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
