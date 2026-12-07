"""Stream original SFT inputs through the saved template and real collator."""
import argparse
from collections import Counter
from copy import copy, deepcopy
import json
from pathlib import Path

from .common import append_jsonl, relocate, rows, selected_args, template_from, training_args, write_json
from experiment.p0_01_generation.worker import runtime


def role_eos(ids, tokenizer):
    """Locate assistant endings from tokenized ChatML roles, not labels[-1]."""
    start = tokenizer.encode('<|im_start|>', add_special_tokens=False)
    end = tokenizer.encode('<|im_end|>', add_special_tokens=False)
    header = tokenizer.encode('assistant\n', add_special_tokens=False)
    if len(start) != 1 or len(end) != 1:
        raise ValueError('this fixed INS audit requires single-token ChatML boundaries')
    assistant, headers, positions, other = False, 0, [], []
    for i, token in enumerate(ids):
        if token == start[0]:
            assistant = ids[i+1:i+1+len(header)] == header
            headers += assistant
        elif token == end[0]:
            (positions if assistant else other).append(i)
            assistant = False
    return end[0], headers, positions, other


def label_stats(ids, labels, tokenizer, expected_assistants=None, loss_scale=None):
    if len(ids) != len(labels):
        raise ValueError('input_ids/labels length mismatch')
    eos, headers, positions, other = role_eos(ids, tokenizer)
    expected = headers if expected_assistants is None else expected_assistants
    active = lambda i: i > 0 and (loss_scale is None or loss_scale[i] > 0)
    supervised = sum(active(i) and labels[i] == eos for i in positions)
    illegal = sum(active(i) and labels[i] != -100 for i in other)
    start=tokenizer.encode('<|im_start|>',add_special_tokens=False)[0]
    header=tokenizer.encode('assistant\n',add_special_tokens=False)
    newline=tokenizer.encode('\n',add_special_tokens=False)
    allowed=set();body_start=None
    for i,value in enumerate(ids):
        if value==start:
            body_start=i+1+len(header) if ids[i+1:i+1+len(header)]==header else None
        if body_start is not None and i>=body_start:
            allowed.add(i)
            if value==eos:
                if ids[i+1:i+1+len(newline)]==newline:allowed.update(range(i+1,i+1+len(newline)))
                body_start=None
    wrong=sum(active(i) and label!=-100 and label!=ids[i] for i,label in enumerate(labels))
    outside=sum(active(i) and label!=-100 and i not in allowed for i,label in enumerate(labels))
    return {'expected_assistant_messages': expected, 'assistant_headers': headers,
            'assistant_eos_found': len(positions), 'supervised_assistant_eos': supervised,
            'nonassistant_eos_supervised': illegal, 'eos_positions': positions,
            'wrong_active_label_values':wrong,'nonassistant_supervised_tokens':outside,
            'eos_labels': [labels[i] for i in positions],
            'eos_loss_scales': [loss_scale[i] for i in positions] if loss_scale is not None else None,
            'valid_targets': sum(v != -100 for v in labels[1:]),
            'passed': expected > 0 and expected == headers == len(positions) == supervised and illegal == wrong == outside == 0}


def encoded_rows(path):
    if path.is_dir():
        from datasets import Dataset, load_from_disk
        data = load_from_disk(str(path))
        if not isinstance(data,Dataset):
            raise ValueError('encoded input must name one Dataset split, not a DatasetDict root')
    elif path.suffix == '.arrow':
        from datasets import Dataset
        data = Dataset.from_file(str(path))
    else:
        yield from rows(path)
        return
    for i, row in enumerate(data, 1):
        yield i, row


def audit_file(path, template, output, name, *, encoded=False, limit=0, batch_size=2):
    from swift.dataset import EncodePreprocessor
    from swift.template import MaxLengthError

    encoder = EncodePreprocessor(template)
    inference = copy(template)
    inference.set_mode('transformers')
    counts, pending = Counter(), []
    samples = output/f'{name}.samples.jsonl'

    def flush():
        if not pending:
            return
        batch = template.data_collator([deepcopy(item[1]) for item in pending])
        for index, (line, data, expected, aligned, prompt) in enumerate(pending):
            mask = batch['attention_mask'][index].bool()
            ids = batch['input_ids'][index][mask].tolist()
            labels = batch['labels'][index][mask].tolist()
            weights = batch['loss_scale'][index][mask].tolist() if batch.get('loss_scale') is not None else None
            stats = label_stats(ids, labels, template.tokenizer, expected, weights)
            counts['usable_rows'] += 1
            for key in ('expected_assistant_messages', 'assistant_eos_found', 'supervised_assistant_eos',
                        'nonassistant_eos_supervised', 'wrong_active_label_values', 'nonassistant_supervised_tokens', 'valid_targets'):
                counts[key] += stats[key]
            counts['label_bad_rows'] += not stats['passed']
            counts['collator_changed_labels'] += labels != list(data['labels'])
            counts['prompt_alignment_checked_rows'] += aligned is not None
            counts['prompt_alignment_bad_rows'] += aligned is False
            bad = not stats['passed'] or aligned is False or labels != list(data['labels'])
            counts['bad_rows'] += bad
            if name.startswith('dev-') and counts['usable_rows'] <= 10 and prompt and stats['eos_positions']:
                end = stats['eos_positions'][-1]
                append_jsonl(output/f'{name}.endpoints.jsonl', {'id':f'{name}/{line}',
                    'prefix_ids':prompt if aligned else ids[:end],
                    'continuation_ids':ids[len(prompt):end] if aligned else [],
                    'kind':'saved-Dev reference before final assistant im_end' if aligned else
                           'training full prefix before im_end; inference prefix mismatched, no incremental replay claimed',
                    'im_end_id':ids[end], 'eos_label':labels[end], 'label_check_passed':stats['passed'],
                    'prompt_aligned':aligned, 'source':str(path), 'line':line})
            if counts['usable_rows'] <= 10 or (bad and counts['saved_failures'] < 20):
                append_jsonl(samples, {'source':str(path), 'line':line, **stats, 'prompt_aligned':aligned,
                                      'tail_input_ids':ids[-40:], 'tail_labels':labels[-40:]})
                counts['saved_failures'] += bad
        pending.clear()

    for line, row in (encoded_rows(path) if encoded else rows(path)):
        if limit and counts['source_rows'] >= limit:
            break
        counts['source_rows'] += 1
        messages = row.get('messages')
        expected = sum(m['role']=='assistant' for m in messages) if messages else None
        if messages:
            counts['source_assistant_messages'] += expected
        try:
            data = row if encoded else encoder.preprocess(deepcopy(row))
            if not data:
                counts['dropped_rows'] += 1
                continue
            if isinstance(data, list) or data.get('labels') is None:
                raise ValueError('split/label-free records are not valid instruction-label evidence')
            aligned, prefix = None, None
            if messages:
                prefix = inference.encode({'messages':deepcopy(messages[:-1])})['input_ids']
                aligned = list(data['input_ids'])[:len(prefix)] == prefix
            pending.append((line, data, expected, aligned, prefix))
            if len(pending) >= batch_size:
                flush()
        except MaxLengthError:
            counts['dropped_rows'] += 1
        if counts['source_rows'] % 1000 == 0:
            print(f'[P0-03 labels] {name} rows={counts["source_rows"]} usable={counts["usable_rows"]}', flush=True)
    flush()
    denominator = counts['expected_assistant_messages']
    return {'source':str(path), 'scope':'historical encoded records' if encoded else 're-encoded original input using saved args and current installed runtime',
            'full_scan':not bool(limit), 'limit':limit or None, **dict(counts),
            'assistant_eos_supervision_coverage':counts['supervised_assistant_eos']/denominator if denominator else None,
            'passed_observed_rows':bool(counts['usable_rows']) and counts['bad_rows']==0,
            'historical_labels_directly_read':encoded,
            'encoded_input_provenance':'user-supplied; use in historical training not independently established' if encoded else None,
            'denominator': 'assistant messages of usable rows; raw messages when available, otherwise tokenized ChatML assistant headers',
            'prompt_alignment_limit':'encoded caches without messages cannot independently check train/inference prefix alignment'}


def audit(model, output, args_file=None, encoded_train=None, limit=0):
    path, resolution = training_args(model, args_file)
    saved = selected_args(path)
    if saved['packing'] or saved['padding_free']:
        raise ValueError('saved packed/padding-free SFT requires a matching audit, not this unpacked pipeline')
    training_model = relocate(saved['model'])
    if not (training_model/'config.json').exists():
        raise FileNotFoundError(f'original training tokenizer/model metadata missing: {training_model}')
    template, contract = template_from(training_model, path, train=True)
    merged_template, _ = template_from(model, model/'args.json')
    vocab_equal = template.tokenizer.get_vocab() == merged_template.tokenizer.get_vocab()
    if not vocab_equal:
        raise ValueError('training and evaluated-model tokenizer vocabularies differ; do not reuse numeric IDs')
    result = {'task':'P0-03 labels', 'args_path':str(path), 'args_resolution':resolution,
              'model_for_tokenizer':str(training_model), 'saved_training_args':saved, 'contract':contract,
              'runtime':runtime(), 'tokenizer_vocab_matches_merged':vocab_equal, 'files':[],
              'historical_source_code_identity':'not established by version number'}
    batch_size = min(8, saved['per_device_train_batch_size'] or 2)
    for field, name in (('dataset','train'), ('val_dataset','dev')):
        values = saved[field] or []
        values = [values] if isinstance(values, str) else values
        if name=='train' and encoded_train:
            values = [str(encoded_train)]
        if not values:
            result['files'].append({'name':name, 'state':'blocked', 'reason':f'{field} unavailable in actual training args'})
        for i, value in enumerate(values):
            source = relocate(value)
            if not source.exists():
                result['files'].append({'name':name, 'state':'blocked', 'source':str(source), 'reason':'original training input unavailable; no replacement by the pooled instruction data'})
                continue
            report = audit_file(source, template, output, f'{name}-{i}', encoded=name=='train' and bool(encoded_train),
                                limit=limit, batch_size=batch_size)
            result['files'].append({'name':name, 'state':'complete', **report})
    result['saved_swift_version_matches_runtime'] = saved['swift_version']==result['runtime']['packages']['ms-swift']
    result['complete'] = bool(result['files']) and all(r['state']=='complete' for r in result['files'])
    result['scope_note'] = 'Re-encoding plus the real current collator tests the reconstructed pipeline; only supplied encoded records directly observe historical labels. Versions/source drift remain explicit.'
    write_json(output/'labels.json', result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--training-args',type=Path)
    p.add_argument('--encoded-train',type=Path)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    if a.limit<0:p.error('--limit must be nonnegative')
    a.output.mkdir(parents=True,exist_ok=True)
    try:
        report=audit(a.model,a.output,a.training_args,a.encoded_train,a.limit)
        write_json(a.output/'status.json', {'state':'complete' if report['complete'] else 'blocked'})
    except Exception as error:
        import traceback
        traceback.print_exc()
        write_json(a.output/'status.json', {'state':'blocked','reason':str(error),'error_type':type(error).__name__})
        raise SystemExit(1)
    if not report['complete']:raise SystemExit(1)


if __name__=='__main__':main()
