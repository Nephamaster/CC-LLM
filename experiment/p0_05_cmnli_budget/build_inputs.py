"""Freeze exactly the official CMNLI eight-case slice already evaluated in v3."""
import hashlib
import json
from pathlib import Path

from scripts.evaluation.lmeh.tasks.clue_core.utils import cmnli_prompt, cmnli_target

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    source = ROOT / 'experiment/p0_05_clue_full/runs/v3/results/clue_v2/official/v0'
    samples = rows(source / 'samples/clue_v2_cmnli.jsonl')
    prompts = {row['prompt']: row for row in rows(source / 'chat_prompts.jsonl')}
    manifest = json.loads((source / 'manifest.json').read_text())
    if len(samples) != 8 or not manifest['complete'] or manifest['limit'] != 8:
        raise ValueError('need the complete v3 official eight-case reference')
    frozen = []
    for index, row in enumerate(samples):
        prompt, options = row['arguments'][0]
        record = prompts[prompt]
        if row['doc_id'] != index or options['max_gen_toks'] != 128:
            raise ValueError('unexpected v3 sample ordering or budget')
        if record['messages'] != [{'role': 'user', 'content': cmnli_prompt(row['doc'])}]:
            raise ValueError('CMNLI source prompt differs from v3')
        if row['target'] != cmnli_target(row['doc']):
            raise ValueError('v3 semantic gold mapping differs')
        frozen.append({'id': f'cmnli/{index}', 'kind': 'generation', 'benchmark': 'clue_v2_cmnli',
            'messages': record['messages'], 'document': row['doc'], 'reference': row['target'],
            'generation': {**options, 'max_gen_toks': 512},
            'historical_prompt': prompt, 'historical_prompt_ids': record['prompt_token_ids'],
            'historical_128_text': row['filtered_resps'][0], 'source_doc_id': row['doc_id']})
    output = HERE / 'cases.jsonl'
    output.write_text(''.join(json.dumps(case, ensure_ascii=False) + '\n' for case in frozen))
    paths = ['manifest.json', 'samples/clue_v2_cmnli.jsonl', 'chat_prompts.jsonl']
    provenance = {'source': str(source.relative_to(ROOT)), 'source_files_sha256': {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in paths},
        'cases_sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'cases': 8, 'budgets': [128, 512],
        'native_template_sha256': manifest['chat_protocol']['template_sha256'],
        'protocol_id': manifest['task_protocol']['protocol_id'],
        'cmnli_utils_sha256': manifest['task_protocol']['files_sha256']['clue_core/utils.py'],
        'notice': 'fixed diagnostic slice; no prompt, seed, gold or extractor changes; no formal budget change'}
    (HERE / 'inputs.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n')
    print(f'frozen 8 v3 CMNLI prompts and IDs: {provenance["cases_sha256"]}')


if __name__ == '__main__':
    main()
