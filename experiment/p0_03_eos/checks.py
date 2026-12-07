"""Small real CPU models and saved-contract label checks; no server acceptance claims."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from .common import rows, training_args, write_json
from .labels import audit, audit_file, label_stats
from .probe import distribution, endpoint_probe, generate_pair
from .run import launch, summarize


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
        from swift.template import get_template
        torch.set_num_threads(1);torch.manual_seed(42)
        cls.temp=tempfile.TemporaryDirectory(prefix='cc-p003-checks-')
        cls.root=Path(cls.temp.name)
        t=Tokenizer(models.BPE(unk_token='<unk>'))
        t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);t.decoder=decoders.ByteLevel()
        t.train_from_iterator(['user assistant fixture Answer Question'],trainers.BpeTrainer(vocab_size=280,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False,
            special_tokens=['<unk>','<|im_start|>','<|im_end|>','<|endoftext|>']))
        cls.tokenizer=PreTrainedTokenizerFast(tokenizer_object=t,unk_token='<unk>',eos_token='<|endoftext|>',
            pad_token='<|endoftext|>',additional_special_tokens=['<|im_start|>','<|im_end|>'])
        cls.model=Qwen3ForCausalLM(Qwen3Config(vocab_size=len(cls.tokenizer),hidden_size=16,intermediate_size=32,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=8,
            max_position_embeddings=256,eos_token_id=[2,3],pad_token_id=3)).eval()
        cls.model.generation_config.forced_eos_token_id=2
        cls.model.save_pretrained(cls.root/'tiny');cls.tokenizer.save_pretrained(cls.root/'tiny')
        from swift.model import get_model_processor
        _,processor=get_model_processor(str(cls.root/'tiny'),model_type='qwen3',load_model=False,download_model=False)
        cls.tokenizer=getattr(processor,'tokenizer',processor)
        cls.template=get_template(processor,template_type='qwen3_nothinking',default_system=None,
            max_length=256,loss_scale='default',enable_thinking=False,add_non_thinking_prefix=False)
        cls.template.set_mode('train')

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def folder(self):return Path(tempfile.mkdtemp(dir=self.root))

    def test_rank_and_probability_over_full_vocabulary(self):
        import torch
        tok=SimpleNamespace(decode=lambda ids,**kwargs:str(ids[0]))
        result=distribution(torch.tensor([0.,1.,3.,2.]),tok,{'eos':1},20)
        self.assertEqual(result['tracked']['eos']['rank_strict'],3)
        self.assertAlmostEqual(sum(t['probability'] for t in result['top_k']),1.,places=6)
        self.assertEqual(result['argmax_id'],2)

    def test_padded_head_token_decode_does_not_hide_numeric_evidence(self):
        import torch
        def decode(ids,**kwargs):
            if ids[0]==3:raise ValueError('unassigned tokenizer row')
            return str(ids[0])
        result=distribution(torch.tensor([0.,1.,2.,3.]),SimpleNamespace(decode=decode),{'eos':1})
        self.assertEqual(result['argmax_id'],3)
        self.assertEqual(result['top_k'][0]['decode_error'],'ValueError')
        self.assertEqual(result['tracked']['eos']['rank_strict'],3)

    def test_real_hf_cache_reaches_end_of_teacher_forced_answer(self):
        result=endpoint_probe(self.model,self.tokenizer,[4,5,6],[7,8,9,10],{'eos':2})
        self.assertEqual(result['teacher_forced_tokens'],4)
        self.assertEqual(result['cache_comparison']['cache_lengths'][-1]['backbone'],7)
        self.assertTrue(result['cache_comparison']['numeric_close'])
        self.assertTrue(result['cache_comparison']['argmax_same'])

    def test_real_pgca_feature_caches_with_nonzero_projections(self):
        import torch
        from src.configuration_qwen3_pgca import Qwen3PGCAConfig
        from src.modeling_qwen3_pgca import Qwen3PGCAForCausalLM
        for mode in ('shared','hierarchical'):
            config=Qwen3PGCAConfig(vocab_size=len(self.tokenizer),hidden_size=16,intermediate_size=32,
                num_hidden_layers=6,num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=128,
                pad_token_id=3,eos_token_id=2,use_pgca=True,pgca_layers=[1,2,3,4],
                pgca_feature_vocab_sizes={key:5 for key in ('pinyin','shengmu','yunmu','tone','stroke_count','radical_stroke','structure')},
                pgca_feature_embedding_dim=4,pgca_max_pinyin_per_char=2,pgca_context_enabled=True,
                pgca_context_mode=mode,pgca_context_hidden_size=8,pgca_context_num_heads=2,
                pgca_context_intermediate_size=16)
            model=Qwen3PGCAForCausalLM(config).eval()
            builder=model.model.feature_memory_builder
            with torch.no_grad():
                builder.is_hanzi[4:6]=True
                for key in ('pinyin_ids','shengmu_ids','yunmu_ids','tone_ids'):
                    getattr(builder,key)[4:6,0]=3
                builder.pinyin_mask[4:6,0]=True
                for key in ('stroke_count_ids','radical_stroke_ids','structure_ids'):
                    getattr(builder,key)[4:6]=3
                builder.token_type_ids[4:6]=1;builder.feature_index_ready.fill_(True)
            with torch.inference_mode():
                result=endpoint_probe(model,self.tokenizer,[4,5,6],[4,5],{'eos':2})
            self.assertTrue(result['cache_comparison']['numeric_close'],result['cache_comparison'])
            self.assertEqual(result['cache_comparison']['cache_lengths'][-1]['feature_stages'],[5]*(3 if mode=='hierarchical' else 1))
            self.assertTrue(any(bool(p.ne(0).any()) for n,p in model.named_parameters() if '.pgca_attn.o_proj.' in n))

    def test_assistant_eos_not_last_label_and_zero_weight_is_detected(self):
        row={'messages':[{'role':'user','content':'Question'},{'role':'assistant','content':'Answer'}]}
        encoded=self.template.encode(deepcopy(row))
        good=label_stats(encoded['input_ids'],encoded['labels'],self.tokenizer,1)
        self.assertTrue(good['passed'])
        self.assertLess(good['eos_positions'][-1],len(encoded['labels'])-1)
        broken=list(encoded['labels']);broken[good['eos_positions'][-1]]=-100
        self.assertFalse(label_stats(encoded['input_ids'],broken,self.tokenizer,1)['passed'])
        weights=[1.]*len(broken);weights[good['eos_positions'][-1]]=0
        self.assertFalse(label_stats(encoded['input_ids'],encoded['labels'],self.tokenizer,1,weights)['passed'])

    def test_multiturn_real_collator_and_prefix_alignment(self):
        out=self.folder();source=out/'source.jsonl'
        samples=[{'messages':[{'role':'user','content':'fixture'},{'role':'assistant','content':'Answer'},
                              {'role':'user','content':'Question'},{'role':'assistant','content':'Answer longer'}]},
                 {'messages':[{'role':'user','content':'fixture'},{'role':'assistant','content':'Answer'}]}]
        source.write_text(''.join(json.dumps(r)+'\n' for r in samples))
        result=audit_file(source,self.template,out,'dev-0',batch_size=2)
        self.assertTrue(result['passed_observed_rows'],result)
        self.assertEqual(result['expected_assistant_messages'],3)
        self.assertEqual(result['supervised_assistant_eos'],3)
        self.assertEqual(result['collator_changed_labels'],0)
        self.assertEqual(result['prompt_alignment_checked_rows'],2)
        self.assertEqual(len(list(rows(out/'dev-0.endpoints.jsonl'))),2)
        self.assertFalse(result['historical_labels_directly_read'])

    def test_encoded_evidence_without_messages_does_not_claim_prompt_alignment(self):
        out=self.folder();source=out/'encoded.jsonl'
        encoded=self.template.encode({'messages':[{'role':'user','content':'fixture'},{'role':'assistant','content':'Answer'}]})
        source.write_text(json.dumps({k:encoded[k] for k in ('input_ids','labels')})+'\n')
        result=audit_file(source,self.template,out,'train-0',encoded=True)
        self.assertTrue(result['passed_observed_rows'])
        self.assertEqual(result.get('prompt_alignment_checked_rows',0),0)
        self.assertTrue(result['historical_labels_directly_read'])

    def test_nonassistant_eos_supervision_is_detected(self):
        encoded=self.template.encode({'messages':[{'role':'user','content':'fixture'},{'role':'assistant','content':'Answer'}]})
        index=encoded['input_ids'].index(2)
        labels=list(encoded['labels']);labels[index]=2
        self.assertFalse(label_stats(encoded['input_ids'],labels,self.tokenizer,1)['passed'])

    def test_wrong_assistant_targets_are_detected_with_eos_still_supervised(self):
        encoded=self.template.encode({'messages':[{'role':'user','content':'fixture'},{'role':'assistant','content':'Answer'}]})
        labels=list(encoded['labels'])
        i=next(i for i,v in enumerate(labels) if v>=0 and v!=2)
        labels[i]=(labels[i]+1)%len(self.tokenizer)
        stats=label_stats(encoded['input_ids'],labels,self.tokenizer,1)
        self.assertEqual(stats['supervised_assistant_eos'],1)
        self.assertEqual(stats['wrong_active_label_values'],1)
        self.assertFalse(stats['passed'])

    def test_user_content_supervision_is_detected(self):
        encoded=self.template.encode({'messages':[{'role':'user','content':'fixture'},{'role':'assistant','content':'Answer'}]})
        labels=list(encoded['labels'])
        i=encoded['input_ids'].index(2)-1
        labels[i]=encoded['input_ids'][i]
        stats=label_stats(encoded['input_ids'],labels,self.tokenizer,1)
        self.assertGreater(stats['nonassistant_supervised_tokens'],0)
        self.assertFalse(stats['passed'])

    def test_cache_on_off_generation_uses_same_budget(self):
        case={'prompt_ids':self.tokenizer.encode('fixture',add_special_tokens=False),'budget':4,
              'reference':'Answer','generation':{'until':['\n','<|im_end|>']}}
        import torch
        with torch.inference_mode():result=generate_pair(self.model,self.tokenizer,case)
        self.assertTrue(result['same_generated_ids'])
        self.assertEqual(result['cache_on']['generated_length'],4)
        self.assertEqual(result['cache_off']['generated_length'],4)
        self.assertTrue(result['cache_on']['end_token_positions'])

    def test_training_args_ambiguity_and_unstarted_stages_stay_visible(self):
        out=self.folder();model=out/'INS/benchmark-checkpoint-12'
        for name in ('one','two'):
            p=out/f'INS/adapters/{name}/checkpoint-12/args.json';p.parent.mkdir(parents=True);p.write_text('{}')
        with self.assertRaisesRegex(ValueError,'unique'):training_args(model)
        run=self.folder();write_json(run/'experiment.json',{'models':{'base':'fixture'},'stages':['labels','probe']})
        write_json(run/'base/labels/status.json',{'state':'complete'})
        summary=summarize(run)
        self.assertFalse(summary['all_requested_stages_complete'])
        self.assertEqual(summary['cells'][1]['state'],'not_run')

    def test_full_saved_contract_label_audit_and_tokenizer_identity(self):
        from importlib.metadata import version
        out=self.folder();model=out/'model';model.mkdir()
        self.model.save_pretrained(model);self.tokenizer.save_pretrained(model)
        data=out/'data.jsonl';data.write_text(json.dumps({'messages':[{'role':'user','content':'fixture'},{'role':'assistant','content':'Answer'}]})+'\n')
        args=model/'args.json';args.write_text(json.dumps({'model':str(model),'template':'qwen3_nothinking',
            'model_type':'qwen3','use_chat_template':True,'enable_thinking':False,'add_non_thinking_prefix':False,
            'dataset':[str(data)],'val_dataset':[str(data)],'max_length':256,'truncation_strategy':'raise',
            'loss_scale':'default','packing':False,'padding_free':False,'swift_version':version('ms-swift')}))
        result=audit(model,out,args)
        self.assertTrue(result['complete'])
        self.assertTrue(result['tokenizer_vocab_matches_merged'])
        self.assertTrue(all(r['passed_observed_rows'] for r in result['files']))

    def test_real_model_probe_worker_writes_eos_and_generation_records(self):
        from .probe import probe
        out=self.folder();model=out/'model';model.mkdir();destination=out/'probe';destination.mkdir()
        self.model.save_pretrained(model);self.tokenizer.save_pretrained(model)
        text='Answer.魔龙令牌\n'
        case={'id':'cmrc2018/0','prompt':'fixture','prompt_ids':self.tokenizer.encode('fixture',add_special_tokens=False),
              'reference':'Answer','trajectory_text':text,'trajectory_ids':self.tokenizer.encode(text,add_special_tokens=False),
              'budget':4,'generation':{'until':['\n','<|im_end|>','<|endoftext|>']}}
        cases=out/'cases.jsonl';cases.write_text(json.dumps(case,ensure_ascii=False)+'\n')
        args=SimpleNamespace(model=model,output=destination,cases=cases,labels_dir=None,mapping=None,
                             dtype='float32',device='cpu',top_k=5,skip_generation=False)
        self.assertEqual(probe(args),0)
        self.assertEqual(len(list(rows(destination/'eos.jsonl'))),2)
        self.assertEqual(len(list(rows(destination/'generation.jsonl'))),1)
        self.assertEqual(json.loads((destination/'status.json').read_text())['state'],'complete')

    def test_expected_blocked_exit_is_preserved(self):
        import sys
        out=self.folder()
        code='from pathlib import Path; import sys; Path(sys.argv[1]).write_text(\'{"state":"blocked","reason":"fixture"}\'); sys.exit(3)'
        self.assertEqual(launch([sys.executable,'-B','-c',code,str(out/'status.json')],out),3)
        self.assertEqual(json.loads((out/'status.json').read_text())['state'],'blocked')


if __name__=='__main__':unittest.main(verbosity=2)
