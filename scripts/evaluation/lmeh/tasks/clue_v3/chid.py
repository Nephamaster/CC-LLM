"""Original ten-choice grouped CHID via candidate-letter conditional LL."""
import math
import re

from lm_eval.api.instance import Instance
from lm_eval.api.task import ConfigurableTask

PATTERN = re.compile(r'#idiom\d+#')
LETTERS = 'ABCDEFGHIJ'


def blanks(doc):
    candidates = doc['candidates']
    answer = doc['answers']
    ids = list(answer['candidate_id']) if isinstance(answer, dict) else [a['candidate_id'] for a in answer]
    texts = list(answer['text']) if isinstance(answer, dict) else [a['text'] for a in answer]
    found = [(paragraph, match) for paragraph in doc['content'] for match in PATTERN.finditer(paragraph)]
    tags = [match.group() for _, match in found]
    if len(candidates) != 10 or len(set(candidates)) != 10:
        raise ValueError('original CLUE CHID requires ten distinct shared candidates')
    if not 1 <= len(found) <= 10 or len(found) != len(ids) or len(texts) != len(ids) or len(set(tags)) != len(tags):
        raise ValueError('CHID blank identities/answer counts must align within a group')
    if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < 10 for i in ids):
        raise ValueError('invalid CHID candidate ID')
    if len(set(ids)) != len(ids) or any(candidates[i] != text for i, text in zip(ids, texts)):
        raise ValueError('CHID gold IDs/texts must agree without candidate reuse')
    return [{'tag': tag, 'gold': gold, 'paragraph': paragraph,
             'masked': paragraph[:match.start()] + '______' + paragraph[match.end():]}
            for (paragraph, match), tag, gold in zip(found, tags, ids)]


def prompt(doc, blank):
    options = '\n'.join(f'{letter}. {candidate}' for letter, candidate in zip(LETTERS, doc['candidates']))
    letters = '，'.join(f'”{letter}“' for letter in LETTERS)
    return f"{blank['masked']}\n请选择______处所填的词\n{options}\n请从{letters}中进行选择。答："


def target(doc):
    return [LETTERS[item['gold']] for item in blanks(doc)]


def first_prompt(doc):
    return prompt(doc, blanks(doc)[0])


def greedy(matrix):
    """Official candidate-major stable sort, including its tie behavior."""
    if not matrix or not matrix[0] or len(matrix) > len(matrix[0]):
        raise ValueError('CHID needs a nonempty matrix with at least as many choices as blanks')
    columns = len(matrix[0])
    if any(len(row) != columns or any(not math.isfinite(v) for v in row) for row in matrix):
        raise ValueError('CHID score matrix must be rectangular and finite')
    pairs = [(candidate, blank, matrix[blank][candidate])
             for candidate in range(columns) for blank in range(len(matrix))]
    pairs.sort(key=lambda item: item[2], reverse=True)
    predictions = [None] * len(matrix)
    used = set()
    for candidate, blank, _ in pairs:
        if predictions[blank] is None and candidate not in used:
            predictions[blank] = candidate
            used.add(candidate)
    return predictions


def prediction(doc, results):
    items = blanks(doc)
    if len(results) != len(items) * 10:
        raise ValueError('CHID must retain every blank/candidate conditional likelihood')
    scores = [[float(result[0]) for result in results[offset:offset + 10]]
              for offset in range(0, len(results), 10)]
    predicted = greedy(scores)
    return {'group_id': doc['idx'], 'candidates': list(doc['candidates']),
            'source_content': list(doc['content']), 'blank_tags': [item['tag'] for item in items],
            'gold': [item['gold'] for item in items], 'prediction': predicted,
            'candidate_letters': LETTERS, 'conditional_loglikelihood': scores,
            'correct': sum(p == item['gold'] for p, item in zip(predicted, items)), 'blanks': len(items)}


def score(doc, results):
    record = prediction(doc, results)
    return {'acc': (record['correct'], record['blanks'])}


def blank_accuracy(items):
    correct = sum(item[0] for item in items)
    total = sum(item[1] for item in items)
    if not total:
        raise ValueError('CHID accuracy needs at least one blank')
    return correct / total


class GroupedCHID(ConfigurableTask):
    def __init__(self, config=None):
        super().__init__(config={key: value for key, value in config.items() if key != 'class'})

    def fewshot_context(self, doc, num_fewshot, *, apply_chat_template=False,
                        chat_template=None, system_instruction=None, **kwargs):
        if num_fewshot or system_instruction:
            raise ValueError('the frozen CHID protocol is zero-shot with no extra system instruction')
        contexts = [prompt(doc, item) for item in blanks(doc)]
        if apply_chat_template:
            if chat_template is None:
                raise ValueError('CHID instruct requests require an actual chat formatter')
            contexts = [chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True)
                        for text in contexts]
        return contexts

    def construct_requests(self, doc, ctx, **kwargs):
        if len(ctx) != len(blanks(doc)):
            raise ValueError('CHID requires one context per original blank')
        return [Instance(request_type='loglikelihood', doc=doc, arguments=(context, letter),
                         idx=blank * 10 + candidate, metadata=kwargs['metadata'])
                for blank, context in enumerate(ctx) for candidate, letter in enumerate(LETTERS)]
