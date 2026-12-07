"""Four-task staged CLUE profile, with fixed OpenCompass prompts and mappings.

Prompt/extractor reference: open-compass/opencompass@4f3812d4a1fb7ab80ab1f91e04494881400a165b.
Dataset remains original CLUE validation, not the FewCLUE data used by two configs.
"""
TNEWS_NAMES = [
    '农业新闻', '旅游新闻', '游戏新闻', '科技类别公司新闻', '体育类别新闻', '初升高教育新闻',
    '娱乐圈新闻', '投资资讯', '军事类别常识', '车辆新闻', '楼市新闻', '环球不含中国类别新闻',
    '书籍文化历史类别新闻', '故事类别新闻', '股票市场类别新闻']
# HF ClassLabel names are 100,101,102,103,104,106,...,116, not A..O.
TNEWS_GOLD = 'N M G E H K J F D I B L O A C'.split()
NLI_GOLD = ('C', 'A', 'B')  # neutral, entailment, contradiction


def label(doc, choices):
    value = doc['label']
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < len(choices):
        raise ValueError(f"unlabelled or unsupported frozen HF label: {value!r}")
    return choices[value]


def tnews_target(doc):
    return label(doc, TNEWS_GOLD)


def cmnli_target(doc):
    return label(doc, NLI_GOLD)


def csl_target(doc):
    return label(doc, ('A', 'B'))


def tnews_prompt(doc):
    options = '\n'.join(f'{chr(65 + i)}. {name}' for i, name in enumerate(TNEWS_NAMES))
    letters = '，'.join(f'“{chr(65 + i)}”' for i in range(len(TNEWS_NAMES)))
    return f"{doc['sentence']}\n请判断上述内容属于什么新闻？\n{options}\n请从{letters}中进行选择。\n答："


def cmnli_prompt(doc):
    return (f"语句一：“{doc['sentence1']}”\n语句二：“{doc['sentence2']}”\n请问这两句话是什么关系？\n"
            'A. 蕴含\nB. 矛盾\nC. 无关\n请从“A”，“B”，“C”中进行选择。\n答：')


def csl_prompt(doc):
    keywords = '，'.join(doc['keyword'])
    return ('摘要是对论文内容不加注释和评论的简短陈述，要求扼要地说明研究工作的目的、研究方法和最终结论等。\n'
            '关键词是一篇学术论文的核心词汇，一般由一系列名词组成。关键词在全文中应有较高出现频率，且能起到帮助文献检索的作用。\n'
            f"摘要：{doc['abst']}\n关键词：{keywords}\n请问上述关键词是否匹配摘要且符合要求？\n"
            'A. 否\nB. 是\n请从”A“，”B“中进行选择。\n答：')


def cmrc_prompt(doc):
    return ('根据文章回答问题。你的答案应该尽可能简练，请以 ‘答案是’ 开头的句式作答。\n'
            f"文章：{doc['context']}\n问：{doc['question']}\n答：")


def first_capital(text):
    # Exactly the selected source behavior, not a more permissive regex fallback.
    for char in text:
        if char.isupper():
            return char
    return ''


def letter_score(doc, results, target, alphabet):
    prediction = first_capital(results[0])
    return {'acc': float(prediction == target(doc)), 'invalid': float(prediction not in set(alphabet))}


def tnews_score(doc, results):
    return letter_score(doc, results, tnews_target, 'ABCDEFGHIJKLMNO')


def cmnli_score(doc, results):
    return letter_score(doc, results, cmnli_target, 'ABC')


def csl_score(doc, results):
    return letter_score(doc, results, csl_target, 'AB')


def diagnostics(samples, task):
    name = task.removeprefix('clue_core_v2_')
    alphabet, target = {'tnews': ('ABCDEFGHIJKLMNO', tnews_target),
                        'cmnli': ('ABC', cmnli_target), 'csl': ('AB', csl_target)}[name]
    matrix = {gold: {p: 0 for p in [*alphabet, 'invalid']} for gold in alphabet}
    for sample in samples:
        response = sample['filtered_resps']
        response = response[0] if isinstance(response, list) else response
        predicted = first_capital(response)
        matrix[target(sample['doc'])][predicted if predicted in set(alphabet) else 'invalid'] += 1
    f1s = []
    for value in alphabet:
        tp = matrix[value][value]
        fp = sum(matrix[g][value] for g in alphabet if g != value)
        fn = sum(matrix[value][p] for p in [*alphabet, 'invalid'] if p != value)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.)
    return {'cases': len(samples), 'labels': list(alphabet), 'confusion_matrix': matrix,
            'prediction_counts': {p: sum(matrix[g][p] for g in alphabet) for p in [*alphabet, 'invalid']},
            'gold_counts': {g: sum(matrix[g].values()) for g in alphabet},
            'macro_f1': sum(f1s) / len(f1s),
            'note': 'diagnostic only; fixed full label space, zero-division F1=0, invalid predictions count as errors'}
