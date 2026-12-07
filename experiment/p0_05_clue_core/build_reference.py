"""Generate tracked regression expectations from the pinned P0-04 sources."""
import hashlib
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'experiment/p0_04_clue_protocol'


def main():
    prompts = json.loads((SOURCE / 'prompt_specification.json').read_text())
    documents = {
        'tnews': {'sentence': '示例新闻标题，保留引号“甲”与换行\n下一行', 'label': 2},
        'cmnli': {'sentence1': '有人正在读书。', 'sentence2': '有人阅读。', 'label': 1},
        'csl': {'abst': '讨论水声学与FFT。', 'keyword': ['水声学', 'FFT'], 'label': 1},
        'cmrc2018': {'id': 'fixture', 'context': '北京是中国的首都。', 'question': '中国的首都是什么？',
                     'answers': {'text': ['北京']}}}
    reference = {}
    for task, doc in documents.items():
        values = {**doc, 'keywords': '，'.join(doc.get('keyword', []))}
        text = prompts[task]['prompt'].format(**values)
        reference[task] = {'document': doc, 'prompt_sha256': hashlib.sha256(text.encode()).hexdigest(),
                           'source': prompts[task]['source'].split('sources/opencompass/')[-1]}
    source = SOURCE / 'sources/clue/baselines/models_pytorch/mrc_pytorch/preprocess/cmrc2018_evaluate.py'
    official = runpy.run_path(str(source))
    cases = []
    for prediction, answers in [
        ('78.1', ['781']), ('北 京', ['北京']), ('Ａ', ['A']), ('甲丙乙', ['甲乙']), ('a-b', ['ab']),
        ('Hello, world!', ['Hello world']), ('U.S.A.', ['USA']), ("can't", ['cannot']), ('', ['北京']),
        ('甲乙', ['甲乙', '另一个答案']), ('北京', ['上海', '北京']), ('答案是北京', ['北京']),
        ('答案：北京\n更多', ['北京']), ('答案是北京\n更多', ['北京']), ('……', ['']), ('', [''])]:
        extracted = prediction.split('答案是')[1] if '答案是' in prediction else prediction
        cases.append({'prediction': prediction, 'answers': answers,
                      'exact_match': float(official['calc_em_score'](answers, extracted)),
                      'f1': official['calc_f1_score'](answers, extracted)})
    result = {'opencompass_ref': '4f3812d4a1fb7ab80ab1f91e04494881400a165b',
              'cmrc_reference': 'CLUEbenchmark/CLUE@9e61ddd3659ddb57ed82b4d0ba0a8613dfb55a2e',
              'cmrc_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'prompts': reference, 'cmrc_scores': cases}
    output = ROOT / 'scripts/evaluation/lmeh/fixtures/clue_core_reference.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(f'generated four prompt digests and {len(cases)} independent official scorer expectations')


if __name__ == '__main__':
    main()
