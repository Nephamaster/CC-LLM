"""Freeze independent selected-source prompts and official CHID decoder results."""
import ast
import hashlib
import json
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'experiment/p0_04_clue_protocol'


def main():
    specification = json.loads((SOURCE / 'prompt_specification.json').read_text())
    documents = {
        'afqmc': {'sentence1': '花呗可以分期吗？', 'sentence2': '花呗能分期吗？', 'label': 1},
        'cluewsc2020': {'text': '小王告诉小李，他会读书。', 'label': 0,
                       'target': {'span1_text': '小王', 'span1_index': 0, 'span2_text': '他', 'span2_index': 8}},
        'iflytek': {'sentence': '用于打车的应用。', 'label': 0},
        'c3': {'context': ['甲：你好。', '乙：再见。'], 'question': '谁说再见？',
               'choice': ['甲', '乙', '丙', '丁'], 'answer': '乙'}}
    prompts = {}
    for task, doc in documents.items():
        values = {**doc, **doc.get('target', {}), 'span1': doc.get('target', {}).get('span1_text'),
                  'span2': doc.get('target', {}).get('span2_text')}
        key = task
        if task == 'c3':
            key = 'c3_four_choices'
            values.update(content=''.join(doc['context']), **{f'choice{i}': c for i, c in enumerate(doc['choice'])})
        text = specification[key]['prompt'].format(**values)
        prompts[task] = {'document': doc, 'prompt_sha256': hashlib.sha256(text.encode()).hexdigest()}
    doc = {'idx': 7, 'content': ['甲#idiom001#乙#idiom002#。', '丙#idiom003#丁。'],
           'candidates': [f'候选{i}' for i in range(10)],
           'answers': {'candidate_id': [0, 1, 2], 'text': ['候选0', '候选1', '候选2']}}
    values = {'content_with_only_target_replaced_by______': '甲______乙#idiom002#。',
              **{f'candidate_{i}': c for i, c in enumerate(doc['candidates'])}}
    text = specification['chid_target']['prompt'].format(**values)
    prompts['chid'] = {'document': doc, 'prompt_sha256': hashlib.sha256(text.encode()).hexdigest()}
    decoder = SOURCE / 'sources/clue/baselines/models_pytorch/mrc_pytorch/preprocess/CHID_preprocess.py'
    tree = ast.parse(decoder.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'logits_matrix_to_array')
    namespace = {'np': np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(decoder), 'exec'), namespace)
    rng = random.Random(42)
    matrices = [[[10., 9.], [10., 8.]], [[0.] * 10 for _ in range(3)]]
    matrices += [[[float(rng.randrange(-3, 1)) for _ in range(10)] for _ in range(size)] for size in range(1, 11)]
    matrices += [[[rng.uniform(-10, -1) for _ in range(10)] for _ in range(size)] for size in range(1, 11)]
    cases = [{'scores': matrix, 'prediction': [pair[1] for pair in namespace['logits_matrix_to_array'](
        matrix, {i: f'blank{i}' for i in range(len(matrix))})]} for matrix in matrices]
    output = {'seed': 42, 'prompts': prompts, 'decoder_source_sha256': hashlib.sha256(decoder.read_bytes()).hexdigest(),
              'iflytek_dictionary_sha256': hashlib.sha256((SOURCE / 'sources/official_data/iflytek_labels.jsonl').read_bytes()).hexdigest(),
              'official_chid_decoder': cases}
    (ROOT / 'scripts/evaluation/lmeh/fixtures/clue_full_reference.json').write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(f'froze {len(prompts)} prompts and {len(cases)} official decoder matrices')


if __name__ == '__main__':
    main()
