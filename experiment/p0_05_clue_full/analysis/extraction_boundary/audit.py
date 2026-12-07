"""Check the selected extractor against its frozen source, without model calls."""
import ast
import hashlib
import json
from pathlib import Path

from scripts.evaluation.lmeh.tasks.clue_core.utils import first_capital

ROOT = Path(__file__).resolve().parents[4]


def main():
    source = ROOT / 'experiment/p0_04_clue_protocol/sources/opencompass/opencompass/utils/text_postprocessors.py'
    text = source.read_text()
    start = text.index('def first_capital_postprocess(')
    end = text.index('\n\n@', start)
    # Parse only the selected pure function, without registry imports or unrelated regex strings.
    fn = ast.parse(text[start:end]).body[0]
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), namespace)
    selected = namespace['first_capital_postprocess']
    cases = [
        ('A', 'ABC'), ('**B. 矛盾**', 'ABC'), ('答案：C', 'ABC'), ('', 'ABC'),
        ('answer: b', 'ABC'), ('The answer is B', 'ABC'),
        ('Satyajit Ray\n正确答案：C', 'ABC'), ('Mrinal Sen\n答案：A', 'ABC'),
        ('A or B', 'ABC'), ('Ω，最后答案A', 'ABC'), ('Ａ', 'ABC'),
        ('分析中提及GPU，最终答案A', 'ABC'), ('C', 'AB'), ('O. 股票市场类别新闻', 'ABCDEFGHIJKLMNO')]
    expected = [{'text': text, 'alphabet': alphabet, 'extracted': selected(text),
                 'valid': selected(text) in set(alphabet)} for text, alphabet in cases]
    for case in expected:
        assert first_capital(case['text']) == case['extracted']
    matched = 0
    run = ROOT / 'experiment/p0_05_clue_full/runs/v3/results/clue_v2'
    for role in ('official', 'Base-INS', 'Shared-INS'):
        for task in ('afqmc', 'tnews', 'cmnli', 'cluewsc2020', 'csl', 'c3'):
            for line in (run / role / 'v0/samples' / f'clue_v2_{task}.jsonl').read_text().splitlines():
                text = json.loads(line)['filtered_resps'][0]
                assert first_capital(text) == selected(text)
                matched += 1
    path = ROOT / 'experiment/p0_05_cmnli_budget/runs/v0/budget512/generations.jsonl'
    for line in path.read_text().splitlines():
        text = json.loads(line)['processed_text']
        assert first_capital(text) == selected(text)
        matched += 1
    reference = {'source_commit': '4f3812d4a1fb7ab80ab1f91e04494881400a165b',
                 'source_file_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                 'extractor': 'first_capital_postprocess', 'cases': expected,
                 'notice': 'frozen source semantics, including known limitations; no new extraction fallback'}
    target = ROOT / 'scripts/evaluation/lmeh/fixtures/clue_extraction_reference.json'
    target.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + '\n')
    result = {'source_equivalent_uploaded_responses': matched, 'fixed_boundary_cases': len(expected),
              'decision': 'retain selected-source extractor; known natural-language ambiguities remain explicit',
              'scope': 'local text-only source audit; no GPU, protocol, prompt, model or score changes'}
    Path(__file__).with_name('audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
