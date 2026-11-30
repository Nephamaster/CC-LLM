"""CMRC2018 v5-special scoring semantics, in Harness's 0..1 scale.

Reference: CLUEbenchmark/CLUE@9e61ddd, preprocess/cmrc2018_evaluate.py.
Keep selected punctuation, internal whitespace and contiguous-match F1 exact.
"""
import re
import hashlib

SPECIAL = ('-', ':', '_', '*', '^', '/', '\\', '~', '`', '+', '=',
           '，', '。', '：', '？', '！', '“', '”', '；', '’', '《', '》', '……', '·', '、',
           '「', '」', '（', '）', '－', '～', '『', '』')


def check_resources():
    import nltk
    word_tokens("CMRC preflight.")
    modern = hasattr(nltk.tokenize, '_get_punkt_tokenizer')
    files = ([f'tokenizers/punkt_tab/english/{name}' for name in
              ('collocations.tab', 'sent_starters.txt', 'abbrev_types.txt', 'ortho_context.tab')]
             if modern else ['tokenizers/punkt/english.pickle'])
    hashes = {}
    for name in files:
        with nltk.data.find(name).open() as handle:
            data = handle.read()
            hashes[name] = hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()
    return {'nltk_version': nltk.__version__, 'segmenter': 'nltk.word_tokenize default English',
            'resource_sha256': hashes}


def word_tokens(text):
    import nltk
    try:
        return nltk.word_tokenize(text)
    except LookupError as error:
        raise RuntimeError("CMRC official mixed segmentation needs NLTK tokenizer data; "
                           "install punkt_tab (or punkt for older NLTK) in NLTK_DATA; no fallback scorer is used") from error


def normalize(text):
    return ''.join(c for c in str(text).lower().strip() if c not in SPECIAL)


def mixed_tokens(text):
    result, buffer = [], ''
    for char in str(text).lower().strip():
        if char in SPECIAL:
            continue
        if re.search(r'[\u4e00-\u9fa5]', char):
            if buffer:
                result.extend(word_tokens(buffer))
                buffer = ''
            result.append(char)
        else:
            buffer += char
    if buffer:
        result.extend(word_tokens(buffer))
    return result


def contiguous_match(left, right):
    previous = [0] * (len(right) + 1)
    best = 0
    for a in left:
        current = [0] * (len(right) + 1)
        for index, b in enumerate(right, 1):
            if a == b:
                current[index] = previous[index - 1] + 1
                best = max(best, current[index])
        previous = current
    return best


def f1(prediction, reference):
    a, b = mixed_tokens(prediction), mixed_tokens(reference)
    overlap = contiguous_match(a, b)
    return 2 * overlap / (len(a) + len(b)) if overlap else 0.


def answers(doc):
    value = doc['answers']
    result = list(value['text']) if isinstance(value, dict) else [r['text'] for r in value]
    if not result:
        raise ValueError("CMRC public validation requires nonempty gold references")
    return result


def target(doc):
    return answers(doc)[0]


def extract(text):
    # OpenCompass cmrc_postprocess at 4f3812d, matching its requested prefix.
    return text.split('答案是')[1] if '答案是' in text else text


def score(doc, results):
    prediction = extract(results[0])
    references = answers(doc)
    return {'exact_match': max(float(normalize(prediction) == normalize(r)) for r in references),
            'f1': max(f1(prediction, r) for r in references)}
