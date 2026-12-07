"""Local structural evidence only; never label a raw messages scan as encoded-label proof."""
from collections import Counter
import json
from pathlib import Path

from .common import HERE, MARKERS, ROOT, rows, selected_args, write_json


def inspect_data(path):
    counts=Counter()
    for _,row in rows(path):
        counts['rows']+=1
        messages=row.get('messages',[])
        counts['assistant_messages']+=sum(m.get('role')=='assistant' for m in messages)
        counts['not_assistant_ended']+=not messages or messages[-1].get('role')!='assistant'
        counts['supplied_encoded_labels']+='labels' in row
        for message in messages:
            text=message.get('content')
            counts['non_string_content']+=not isinstance(text,str)
            if isinstance(text,str):
                counts['messages_with_control_boundaries']+=any(s in text for s in ('<|im_start|>','<|im_end|>','<|endoftext|>'))
                counts['messages_with_markers']+=any(s in text for s in MARKERS)
    return dict(counts)


def main():
    report={'baseline':'1aefefe6ec77cd7f19a332674fd2f3c42e9c1d05','scope':'local files; no real checkpoint weights/encoded cache',
            'pooled_instruction_data':{}, 'training_artifacts':[]}
    for name in ('train','dev'):
        path=ROOT/f'data/instruction/{name}.jsonl'
        report['pooled_instruction_data'][name]={'path':str(path),**inspect_data(path)}
    for path in sorted((ROOT/'outputs/train').glob('*-INS/adapters/*/args.json')):
        args=selected_args(path)
        entry={'args_path':str(path),'settings':args,'saved_dev_reports':[]}
        for dev in path.parent.glob('checkpoint-*/dev_check/v*/report.json'):
            value=json.loads(dev.read_text())
            entry['saved_dev_reports'].append({'path':str(dev),'completed':value.get('completed'),
                'full_audit':value.get('full_audit'),'quality_passed':value.get('quality_passed'),
                'checks':value.get('checks'),'groups':value.get('groups')})
        report['training_artifacts'].append(entry)
    report['limits']=['pooled files are not proof of the exact per-model filtered training views',
                      'original Base-INS training args and both real model weights are absent locally',
                      'Shared saved swift_version=4.6.0; recorded P0-01 evaluation ms-swift=4.6.1',
                      'no reconstructed label audit or model probabilities are represented as executed here']
    write_json(HERE/'local_inventory.json',report)
    print(json.dumps(report['pooled_instruction_data'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
