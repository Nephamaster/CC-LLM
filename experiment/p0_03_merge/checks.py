"""Real CPU LoRA round-trip and negative identity checks, not server acceptance."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from experiment.p0_03_eos.common import rows,write_json
from .compare import metric,summarize
from .run import preflight
from .tensors import compare_weights
from .worker import run,verify_adapter


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer,models,decoders,pre_tokenizers,trainers
        from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast,Qwen3Config,Qwen3ForCausalLM
        from peft import LoraConfig,get_peft_model
        torch.set_num_threads(1);torch.manual_seed(42)
        cls.temp=tempfile.TemporaryDirectory(prefix='cc-merge-checks-');cls.root=Path(cls.temp.name)
        cls.source,cls.adapter,cls.published=[cls.root/name for name in ('source','adapter','published')]
        cls.source.mkdir()
        t=Tokenizer(models.BPE(unk_token='<unk>'));t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        t.decoder=decoders.ByteLevel();t.train_from_iterator(['fixture user assistant Answer'],trainers.BpeTrainer(
            vocab_size=280,show_progress=False,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=['<unk>','<|im_start|>','<|im_end|>','<|endoftext|>']))
        cls.tokenizer=PreTrainedTokenizerFast(tokenizer_object=t,unk_token='<unk>',eos_token='<|endoftext|>',
            pad_token='<|endoftext|>',additional_special_tokens=['<|im_start|>','<|im_end|>'])
        cls.tokenizer.save_pretrained(cls.source)
        model=Qwen3ForCausalLM(Qwen3Config(vocab_size=len(cls.tokenizer),hidden_size=16,intermediate_size=32,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=128,
            eos_token_id=[2,3],pad_token_id=3)).eval()
        model.generation_config.forced_eos_token_id=2;model.save_pretrained(cls.source)
        model=AutoModelForCausalLM.from_pretrained(cls.source,local_files_only=True)
        model=get_peft_model(model,LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
        with torch.no_grad():
            for name,param in model.named_parameters():
                if 'lora_B' in name:param.normal_(std=.03)
        model.save_pretrained(cls.adapter)
        model=model.merge_and_unload(safe_merge=True);model.save_pretrained(cls.published)
        cls.tokenizer.save_pretrained(cls.published)
        cls.spec={'source_model':str(cls.source),'adapter':str(cls.adapter),'published_model':str(cls.published),
            'training_args':str(cls.root/'unavailable-original-args.json'),'lineage_scope':'synthetic CPU fixture',
            'special_token_ids':{'<|im_end|>':[2],'<|endoftext|>':[3]},
            'points':[{'id':'fixture/0','input_ids':[4,5,6],'stop_strings':['\n','<|im_end|>','<|endoftext|>']},
                      {'id':'fixture/1','input_ids':[7,8,9,10],'stop_strings':['\n','<|im_end|>','<|endoftext|>']}]}

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def folder(self):return Path(tempfile.mkdtemp(dir=self.root))

    def _four_form_pipeline(self,dtype):
        run_dir=self.folder();write_json(run_dir/'experiment.json',{'models':['base'],'dtype':dtype})
        spec_path=run_dir/'input.json';write_json(spec_path,self.spec)
        self.assertTrue(preflight(self.spec)['tokenizer_vocab_equal'])
        for variant in ('source','adapter','remerged','published'):
            output=run_dir/'base'/variant;output.mkdir(parents=True)
            args=SimpleNamespace(spec=spec_path,output=output,variant=variant,dtype=dtype,merge_dtype='auto',
                device='cpu',cache=False,generation_tokens=4,top_k=5,skip_generation=False)
            run(args)
            self.assertEqual(json.loads((output/'status.json').read_text())['state'],'complete')
        summary=summarize(run_dir)
        self.assertTrue(summary['all_forms_collected'])
        tensor=summary['models']['base']['published_tensor_comparison']
        self.assertTrue(tensor['values_and_dtypes_equal'],tensor)
        pairs=summary['models']['base']['comparisons']
        self.assertTrue(all(p['numeric_close'] for p in pairs if p['forms']==['adapter','published']))
        self.assertTrue(any(p['max_abs_error']>0 for p in pairs if p['forms']==['source','adapter']))
        self.assertTrue(all(p['exact_logits'] for p in pairs if p['forms']==['remerged','published']))
        for variant in ('adapter','published'):
            for _,row in rows(run_dir/'base'/variant/'generation.jsonl'):
                self.assertTrue(row['effective_config_observed'])
                self.assertFalse(row['effective_generation_config']['use_cache'])
                self.assertFalse(row['effective_generation_config']['do_sample'])
                self.assertEqual(row['effective_generation_config']['eos_token_id'],[2,3])

    def test_real_four_form_pipeline_and_tensor_equality(self):
        for dtype in ('float32','bfloat16'):
            with self.subTest(dtype=dtype):self._four_form_pipeline(dtype)

    def test_nonzero_adapter_load_and_missing_key_rejection(self):
        import shutil
        from safetensors.torch import load_file,save_file
        from peft import PeftModel
        from scripts.evaluation.ppl.evaluate import load_model
        model,_,_=load_model(str(self.source),'float32','cpu','sdpa')
        attached=PeftModel.from_pretrained(model,self.adapter,is_trainable=False,local_files_only=True)
        stats=verify_adapter(attached,self.adapter)
        self.assertGreater(stats['nonzero_lora_B_tensors'],0)
        bad=self.folder();shutil.copyfile(self.adapter/'adapter_config.json',bad/'adapter_config.json')
        weights=load_file(self.adapter/'adapter_model.safetensors');weights.pop(next(iter(weights)))
        save_file(weights,bad/'adapter_model.safetensors')
        with self.assertRaisesRegex(ValueError,'missing='):verify_adapter(attached,bad)

    def test_loaded_adapter_values_are_verified(self):
        import torch
        from peft import PeftModel
        from scripts.evaluation.ppl.evaluate import load_model
        model,_,_=load_model(str(self.source),'float32','cpu','sdpa')
        model=PeftModel.from_pretrained(model,self.adapter,is_trainable=False,local_files_only=True)
        with torch.no_grad():
            next(p for n,p in model.named_parameters() if 'lora_B' in n).add_(.5)
        with self.assertRaisesRegex(ValueError,'wrong='):verify_adapter(model,self.adapter)

    def test_tensor_alias_storage_dtype_and_corruption(self):
        import torch
        from safetensors.torch import save_file
        a=torch.arange(6,dtype=torch.float32).reshape(2,3)
        model=SimpleNamespace(state_dict=lambda:{'a':a,'tied':a})
        root=self.folder();save_file({'a':a.bfloat16()},root/'model.safetensors')
        report=compare_weights(model,root,chunk=2)
        self.assertTrue(report['all_equal_after_storage_cast'])
        self.assertFalse(report['values_and_dtypes_equal'])
        self.assertEqual(report['omitted_tied_aliases'],{'tied':'a'})
        save_file({'a':(a+1).bfloat16()},root/'model.safetensors')
        report=compare_weights(model,root,chunk=2)
        self.assertFalse(report['all_equal_after_storage_cast'])
        self.assertEqual(report['different_tensors'][0]['different_elements'],6)

    def test_tensor_index_and_missing_keys(self):
        import torch
        from safetensors.torch import save_file
        root=self.folder();a=torch.ones(2)
        save_file({'a':a},root/'part.safetensors');write_json(root/'model.safetensors.index.json',{'weight_map':{'a':'part.safetensors'}})
        report=compare_weights(SimpleNamespace(state_dict=lambda:{'a':a,'b':torch.zeros(3)}),root)
        self.assertEqual(report['missing_keys'],['b'])
        self.assertFalse(report['all_equal_after_storage_cast'])
        save_file({'a':a,'b':torch.zeros(3)},root/'model.safetensors')
        report=compare_weights(SimpleNamespace(state_dict=lambda:{'a':a,'b':torch.zeros(3)}),root)
        self.assertTrue(report['all_equal_after_storage_cast'])

    def test_corrupt_tensor_index_is_not_treated_as_an_unsupported_format(self):
        import torch
        root=self.folder()
        write_json(root/'model.safetensors.index.json',{'weight_map':{'a':'missing.safetensors'}})
        with self.assertRaises(FileNotFoundError):
            compare_weights(SimpleNamespace(state_dict=lambda:{'a':torch.ones(2)}),root)

    def test_constant_logit_shift_is_not_distribution_shift(self):
        import torch
        result=metric(torch.tensor([1.,2.,3.]),torch.tensor([8.,9.,10.]),'float32')
        self.assertEqual(result['max_abs_error'],7)
        self.assertEqual(result['centered_rms_error'],0)
        self.assertLess(result['probability_total_variation'],1e-12)

    def test_missing_artifacts_and_unstarted_forms_remain_incomplete(self):
        bad=dict(self.spec);bad['adapter']=str(self.root/'no-adapter')
        with self.assertRaises(FileNotFoundError):preflight(bad)
        root=self.folder();write_json(root/'experiment.json',{'models':['base'],'dtype':'float32'})
        report=summarize(root)
        self.assertFalse(report['all_forms_collected'])
        self.assertEqual(report['models']['base']['states']['adapter']['state'],'not_run')
        from unittest.mock import patch
        from .run import artifact_path
        fake=self.folder();(fake/'data/models/source').mkdir(parents=True)
        with patch('experiment.p0_03_merge.run.ROOT',fake):
            self.assertEqual(artifact_path('/old/CC-LLM/data/models/source'),fake/'data/models/source')
            self.assertEqual(artifact_path('/external/data/models/source'),Path('/external/data/models/source'))

    def test_pgca_lora_raw_logits_and_generation_trace(self):
        import torch
        from peft import LoraConfig,get_peft_model
        from src.configuration_qwen3_pgca import Qwen3PGCAConfig
        from src.modeling_qwen3_pgca import Qwen3PGCAForCausalLM
        from scripts.train.downstream.dev_check import forward
        from .worker import generation,load_fresh_for_inference
        cfg=Qwen3PGCAConfig(vocab_size=len(self.tokenizer),hidden_size=16,intermediate_size=32,num_hidden_layers=4,
            num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=128,eos_token_id=[2,3],pad_token_id=3,
            use_pgca=True,pgca_layers=[1,2],pgca_context_enabled=True,pgca_context_mode='shared',
            pgca_context_hidden_size=8,pgca_context_num_heads=2,pgca_context_intermediate_size=16,
            pgca_max_pinyin_per_char=2,pgca_feature_embedding_dim=4,
            pgca_feature_vocab_sizes={k:5 for k in ('pinyin','shengmu','yunmu','tone','stroke_count','radical_stroke','structure')})
        model=Qwen3PGCAForCausalLM(cfg).eval();builder=model.model.feature_memory_builder
        with torch.no_grad():
            builder.is_hanzi[4]=True;builder.pinyin_mask[4,0]=True;builder.token_type_ids[4]=1;builder.feature_index_ready.fill_(True)
            for name in ('pinyin_ids','shengmu_ids','yunmu_ids','tone_ids'):getattr(builder,name)[4,0]=3
            for name in ('stroke_count_ids','radical_stroke_ids','structure_ids'):getattr(builder,name)[4]=3
        model=get_peft_model(model,LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM')).eval()
        with torch.no_grad():
            for n,p in model.named_parameters():
                if 'lora_B' in n:p.normal_(std=.02)
        with torch.inference_mode():
            before=forward(model,[4,5,4],cache=False).logits.detach().clone()
            record=generation(model,self.tokenizer,self.spec['points'][0],
                {'eos_token_id':[2,3],'pad_token_id':3,'forced_eos_token_id':2},False,3)
            self.assertTrue(record['effective_config_observed'])
            native=model.merge_and_unload(safe_merge=True)
            after=forward(native,[4,5,4],cache=False).logits
        self.assertTrue(torch.allclose(before,after,atol=1e-4,rtol=1e-4))
        loaded,info=load_fresh_for_inference(native,'bfloat16','cpu')
        self.assertFalse(info.get('missing_keys'))
        self.assertEqual(loaded.model.rotary_emb.inv_freq.dtype,torch.float32)
        with torch.inference_mode():self.assertTrue(torch.isfinite(forward(loaded,[4,5,4],cache=False).logits).all())


if __name__=='__main__':unittest.main(verbosity=2)
