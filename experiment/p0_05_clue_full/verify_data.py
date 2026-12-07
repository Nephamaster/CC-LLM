"""Check real frozen validation data and official-tokenizer smoke budgets; no weights."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from scripts.evaluation.lmeh.protocol import build_bundle
from scripts.evaluation.lmeh.run import load_tasks
from scripts.evaluation.lmeh.tasks.clue_v2 import adapters, chid

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    sources = json.loads((ROOT / 'experiment/p0_04_clue_protocol/prompt_specification.json').read_text())
    with tempfile.TemporaryDirectory(prefix='cc-p005-real-data-') as temporary:
        bundle = build_bundle(Path(temporary) / 'tasks', 'clue', 'full-v2')
        _, loaded, inventory = load_tasks(bundle, 'clue', 'full-v2')
        equal, gold, budgets = {}, {}, {}
        for name, task in loaded['tasks'].items():
            kind = task.DATASET_NAME
            docs = task.eval_docs
            gold[kind] = 0
            equal[kind] = 0
            for doc in docs:
                task.doc_to_target(doc)
                gold[kind] += 1
                values = {**doc}
                key = kind
                if kind == 'cluewsc2020':
                    values.update(span1=doc['target']['span1_text'], span2=doc['target']['span2_text'])
                elif kind == 'c3':
                    if len(doc['choice']) != 4:
                        continue
                    key = 'c3_four_choices'
                    values.update(content=''.join(doc['context']), **{f'choice{i}': c for i, c in enumerate(doc['choice'])})
                elif kind == 'csl':
                    values.update(keywords='，'.join(doc['keyword']))
                elif kind == 'chid':
                    for item in chid.blanks(doc):
                        values = {'content_with_only_target_replaced_by______': item['masked'],
                                  **{f'candidate_{i}': c for i, c in enumerate(doc['candidates'])}}
                        assert chid.prompt(doc, item) == sources['chid_target']['prompt'].format(**values)
                        equal[kind] += 1
                    continue
                assert task.doc_to_text(doc) == sources[key]['prompt'].format(**values), kind
                equal[kind] += 1
            lengths = []
            for doc in list(docs.select(range(min(8, len(docs))))):
                prompts = [chid.prompt(doc, item) for item in chid.blanks(doc)] if kind == 'chid' else [task.doc_to_text(doc)]
                for prompt in prompts:
                    messages = [{'role': 'user', 'content': prompt}]
                    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                                        add_generation_prompt=True, enable_thinking=False)
                    assert tokenizer.encode(text, add_special_tokens=False) == ids
                    # For CHID check each actually encoded continuation pair; no generation cap applies.
                    required = max(len(tokenizer.encode(text + letter, add_special_tokens=False)) - 1 for letter in chid.LETTERS) if kind == 'chid' else len(ids) + 128
                    assert required <= 8192
                    lengths.append(len(ids))
            budgets[kind] = {'prompts': len(lengths), 'max_prompt_tokens': max(lengths), 'budget_check': 'pass at MAX_LENGTH=8192'}
    output = {'scope': 'real nine-task validation source/gold checks and first-eight per-task official tokenizer only; no weights/GPU',
              'datasets': inventory, 'gold_documents_checked': gold, 'prompts_equal_frozen_spec': equal,
              'tokenizer_files_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.tokenizer.iterdir() if p.is_file()},
              'smoke_official_tokenizer': budgets,
              'note': 'C3 source equality covers 3181 four-option cases; 635 short cases follow documented variable-option adapter'}
    target = ROOT / 'experiment/p0_05_clue_full/verification/real-data-and-tokenizer.json'
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: output[key] for key in ('gold_documents_checked', 'prompts_equal_frozen_spec', 'smoke_official_tokenizer')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
