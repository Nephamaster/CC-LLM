"""Full-CLUE adapters selected in P0-04; never substitute FewCLUE data."""
import json
from pathlib import Path

from scripts.evaluation.lmeh.tasks.clue_core.utils import first_capital, label, letter_score

_records = [json.loads(line) for line in Path(__file__).with_name('iflytek_labels.jsonl').read_text().splitlines()]
if [r['label'] for r in _records] != [str(i) for i in range(119)]:
    raise ValueError('IFLYTEK official dictionary must retain IDs 0..118 in order')
IFLYTEK_NAMES = tuple(r['label_des'] for r in _records)
if len(set(IFLYTEK_NAMES)) != 119:
    raise ValueError('IFLYTEK official names must be unique')


def binary_target(doc):
    return label(doc, ('A', 'B'))


def afqmc_prompt(doc):
    return (f"语句一：“{doc['sentence1']}”\n语句二：“{doc['sentence2']}”\n"
            '语句一与语句二是关于蚂蚁金融产品的疑问，两者所询问的内容是否完全一致？\n'
            'A. 不完全一致\nB. 完全一致\n请从“A”，“B”中进行选择。\n答：')


def wsc_prompt(doc):
    target = doc['target']
    return (f"{doc['text']}\n此处，“{target['span2_text']}”是否指代“{target['span1_text']}“？\n"
            'A. 是\nB. 否\n请从”A“，”B“中进行选择。\n答：')


def binary_score(doc, results):
    return letter_score(doc, results, binary_target, 'AB')


def iflytek_target(doc):
    return label(doc, IFLYTEK_NAMES)


def iflytek_prompt(doc):
    return ('哪个类别最好的描述了下面这段应用描述？\n'
            f"{doc['sentence']}\n选项：{'，'.join(IFLYTEK_NAMES)}\n"
            '请只输出一个选项的完整类别名称。\n答案：')


def iflytek_score(doc, results):
    prediction = results[0].strip()
    return {'acc': float(prediction == iflytek_target(doc)),
            'invalid': float(prediction not in IFLYTEK_NAMES)}


def c3_choices(doc):
    choices = doc['choice']
    if not 2 <= len(choices) <= 4 or doc['answer'] not in choices:
        raise ValueError('C3 needs 2..4 original options and an answer in those options')
    return choices


def c3_target(doc):
    return chr(65 + c3_choices(doc).index(doc['answer']))


def c3_prompt(doc):
    choices = c3_choices(doc)
    options = '\n'.join(f'{chr(65 + i)}. {value}' for i, value in enumerate(choices))
    letters = '，'.join(f'“{chr(65 + i)}”' for i in range(len(choices)))
    return f"{''.join(doc['context'])}\n问：{doc['question']}\n{options}\n请从{letters}中进行选择。\n答："


def c3_score(doc, results):
    return letter_score(doc, results, c3_target, 'ABCD'[:len(c3_choices(doc))])


def diagnostics(samples, name):
    task = name.removeprefix('clue_v2_')
    from scripts.evaluation.lmeh.tasks.clue_core import utils
    if task in ('tnews', 'cmnli', 'csl'):
        return utils.diagnostics(samples, 'clue_core_v2_' + task)
    labels, target, extract = {
        'afqmc': (tuple('AB'), binary_target, first_capital),
        'cluewsc2020': (tuple('AB'), binary_target, first_capital),
        'iflytek': (IFLYTEK_NAMES, iflytek_target, str.strip),
        'c3': (tuple('ABCD'), c3_target, first_capital),
    }[task]
    matrix = {gold: {p: 0 for p in (*labels, 'invalid')} for gold in labels}
    for sample in samples:
        doc = sample['doc']
        response = sample['filtered_resps'][0]
        prediction = extract(response)
        valid = labels[:len(c3_choices(doc))] if task == 'c3' else labels
        matrix[target(doc)][prediction if prediction in valid else 'invalid'] += 1
    scores = []
    for value in labels:
        tp = matrix[value][value]
        fp = sum(matrix[g][value] for g in labels if g != value)
        fn = sum(matrix[value][p] for p in (*labels, 'invalid') if p != value)
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.)
    return {'cases': len(samples), 'labels': list(labels), 'confusion_matrix': matrix,
            'prediction_counts': {p: sum(matrix[g][p] for g in labels) for p in (*labels, 'invalid')},
            'gold_counts': {g: sum(matrix[g].values()) for g in labels},
            'macro_f1': sum(scores) / len(scores),
            'note': 'diagnostic only; fixed label space, zero-division F1=0; C3 validity follows actual options'}
