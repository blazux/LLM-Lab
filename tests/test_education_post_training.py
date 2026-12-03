"""Numerical post-training, assistant masks and standalone adapter reloads."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import torch
from torch import nn
from education.adapters import LoRALinear, Packed4BitLinear, apply_adapters, adapter_configuration, merge_adapters
from education.engine import EducationError
from education.language_model import LanguageGraph
from education.language_training import load_checkpoint
from education.post_data import (conversation_tokens, supervised_examples, response_tokens, prepare_post_data,
    arithmetic_answer, arithmetic_reward)
from education.post_training import (dpo_loss, distillation_loss, group_advantages, grpo_loss,
    load_adapted_model, model_fingerprint, preview_post_training, run_post_training)
from education.tokenizer import fit_tokenizer, encode, EOS_ID


def graph(vocab, hidden=8, context=24):
    return {'nodes': [dict(id='tokens',kind='tokens',params=dict(context_length=context)),
        dict(id='embedding',kind='embedding',params=dict(vocab_size=vocab,embedding_dim=4)),
        dict(id='flat',kind='flatten',params={}),dict(id='hidden',kind='linear',params=dict(in_features=context*4,out_features=hidden)),
        dict(id='relu',kind='activation',params=dict(name='relu')),
        dict(id='head',kind='linear',params=dict(in_features=hidden,out_features=vocab))],
        'edges':[dict(source=a,target=b) for a,b in [('tokens','embedding'),('embedding','flat'),('flat','hidden'),('hidden','relu'),('relu','head')]]}


class PostTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(4)
        self.temp=tempfile.TemporaryDirectory(prefix='education-post-');self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.tokenizer=fit_tokenizer(['system:\nuser:\nassistant:\nReply with the answer.0123456789+-*=abcdefghijklmnopqrstuvwxyz secret'],{'type':'character'})
        self.graph=graph(self.tokenizer['vocab_size'])
        self.base=self.save_base('base',self.graph,self.tokenizer)

    def save_base(self,name,architecture,tokenizer):
        model=LanguageGraph(architecture)
        path=self.folder/(name+'.pt')
        torch.save(dict(schema_version=2,family='language',graph=architecture,tokenizer=tokenizer,
                        model_state=model.state_dict(),training={},task={},step=0),path)
        return path

    def request(self,stage='sft'):
        return dict(graph=copy.deepcopy(self.graph),task=dict(dataset='preferences' if stage=='dpo' else 'arithmetic' if stage=='grpo' else 'conversations',train_fraction=.7,validation_fraction=.15),
            training=dict(stage=stage,base_run_id='base',epochs=2,batch_size=8,learning_rate=.03,optimizer='sgd',seed=42,weight_decay=0,device='cpu',
                lora_rank=2,lora_alpha=4,lora_dropout=0,lora_targets=['hidden','head'],dpo_beta=.1,
                grpo_group_size=4,grpo_max_new_tokens=2,grpo_temperature=1,grpo_kl_beta=.1,
                distillation_temperature=2,distillation_alpha=.8),_post_checkpoints=dict(base=str(self.base)))

    def run_stage(self,value,name='run',stop=lambda:False):
        events=[];result=run_post_training(value,self.folder/name,events.append,stop)
        return result,events,load_checkpoint(self.folder/name/'checkpoint.pt')

    def test_assistant_mask_excludes_system_user_headers_and_keeps_assistant_eos(self):
        messages=[dict(role='system',content='secret'),dict(role='user',content='2+3='),dict(role='assistant',content='5'),
                  dict(role='user',content='1+1='),dict(role='assistant',content='2')]
        ids,mask=conversation_tokens(messages,self.tokenizer)
        targets=[value for value,active in zip(ids,mask) if active]
        self.assertEqual(targets,encode('5',self.tokenizer)+[EOS_ID]+encode('2',self.tokenizer)+[EOS_ID])
        examples=supervised_examples(ids,mask,24)
        self.assertEqual([row['target'] for row in examples],targets)
        self.assertTrue(all(len(row['input_ids'])==24 for row in examples))
        prefix,response=response_tokens('2+3=','5',self.tokenizer)
        without_system,_=conversation_tokens(messages[1:3],self.tokenizer)
        self.assertEqual(prefix+response,without_system[:-len(encode('\n',self.tokenizer))])

    def test_lora_changes_only_real_A_B_and_merge_preserves_outputs(self):
        model=LanguageGraph(self.graph);config=adapter_configuration(model,self.request('lora')['training'])
        original={key:value.clone() for key,value in model.state_dict().items()}
        apply_adapters(model,config)
        frozen=model_fingerprint(model,True)
        a_before=model.module_for('head').A.detach().clone()
        self.assertTrue(all(name.endswith(('.A','.B')) for name,p in model.named_parameters() if p.requires_grad))
        inputs=torch.randint(self.tokenizer['vocab_size'],(3,24));targets=torch.tensor([1,2,3])
        optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.1)
        for _ in range(2):
            optimizer.zero_grad();nn.functional.cross_entropy(model(inputs),targets).backward();optimizer.step()
        self.assertEqual(frozen,model_fingerprint(model,True))
        self.assertGreater(float(model.module_for('head').B.detach().abs().sum()),0)
        self.assertFalse(torch.equal(a_before,model.module_for('head').A.detach()))
        model.eval();before=model(inputs).detach();merge_adapters(model)
        torch.testing.assert_close(before,model(inputs),rtol=1e-5,atol=1e-6)
        self.assertIsNone(model.adapter_config)
        self.assertFalse(any(isinstance(module,LoRALinear) for module in model.modules()))
        self.assertEqual(original['learned.0.weight'].shape,model.learned[0].weight.shape)

    def test_four_bit_weights_are_packed_bounded_error_and_differentiable_for_A_B(self):
        source=nn.Linear(5,3);source.weight.data.copy_(torch.linspace(-1,1,15).reshape(3,5))
        quantized=Packed4BitLinear(source)
        self.assertEqual(quantized.packed_weight.dtype,torch.uint8)
        self.assertEqual(quantized.packed_weight.numel(),8)
        self.assertLessEqual(float((source.weight.detach()-quantized.weight).abs().max()),1/14+1e-6)
        adapter=LoRALinear(quantized,2,4,0)
        optimizer=torch.optim.SGD(adapter.parameters(),lr=.1)
        before=quantized.packed_weight.clone()
        optimizer.zero_grad();adapter(torch.ones(2,5)).square().mean().backward();optimizer.step()
        torch.testing.assert_close(before,quantized.packed_weight,rtol=0,atol=0)
        self.assertGreater(float(adapter.B.detach().abs().sum()),0)

    def test_dpo_matches_logistic_objective_and_prefers_improved_chosen_margin(self):
        chosen=torch.tensor([-2.],requires_grad=True);rejected=torch.tensor([-3.],requires_grad=True)
        reference_chosen=torch.tensor([-2.]);reference_rejected=torch.tensor([-3.])
        equal=dpo_loss(chosen,rejected,reference_chosen,reference_rejected,.5)
        self.assertAlmostEqual(float(equal.detach()),math.log(2),places=6)
        equal.backward();self.assertLess(float(chosen.grad),0);self.assertGreater(float(rejected.grad),0)
        better=dpo_loss(chosen.detach()+1,rejected.detach(),reference_chosen,reference_rejected,.5)
        self.assertLess(float(better.detach()),float(equal.detach()))

    def test_grpo_group_advantages_zero_case_real_policy_gradient_and_kl(self):
        torch.testing.assert_close(group_advantages(torch.tensor([0.,1.])),torch.tensor([-1.,1.]))
        torch.testing.assert_close(group_advantages(torch.zeros(4)),torch.zeros(4))
        logits=torch.tensor([[-.7,-.7],[-.7,-.7]],requires_grad=True)
        previous=logits.detach().clone();reference=previous.clone()
        loss=grpo_loss(logits,previous,reference,torch.tensor([-1.,1.]),.1)
        loss.backward()
        self.assertGreater(float(logits.grad[0].sum()),0);self.assertLess(float(logits.grad[1].sum()),0)
        changed=logits.detach()+.3
        self.assertGreater(float(grpo_loss(changed,previous,reference,torch.zeros(2),.1)),0)
        self.assertEqual(arithmetic_answer(' 7-4= '),'3')
        self.assertEqual(arithmetic_reward('3','3'),1)
        self.assertEqual(arithmetic_reward('answer 3','3'),0)
        with self.assertRaises(EducationError):arithmetic_answer('__import__("os")')

    def test_distillation_matches_temperature_kl_teacher_has_no_gradient(self):
        student=torch.tensor([[.2,-.4]],requires_grad=True);teacher=torch.tensor([[1.,-1.]],requires_grad=True)
        targets=torch.tensor([0]);temperature=2
        total,hard,soft=distillation_loss(student,teacher,targets,temperature,.75)
        expected=nn.functional.kl_div(nn.functional.log_softmax(student/temperature,-1),nn.functional.softmax(teacher.detach()/temperature,-1),reduction='batchmean')*temperature**2
        torch.testing.assert_close(soft,expected);torch.testing.assert_close(total,.25*hard+.75*expected)
        total.backward();self.assertIsNotNone(student.grad);self.assertIsNone(teacher.grad)

    def test_all_stages_train_evaluate_and_keep_reference_teacher_and_base_frozen_as_declared(self):
        for stage in ['sft','lora','qlora','dpo','grpo','distillation']:
            with self.subTest(stage=stage):
                value=self.request(stage)
                if stage=='distillation':
                    teacher=self.save_base('teacher',graph(self.tokenizer['vocab_size'],hidden=12),self.tokenizer)
                    value['_post_checkpoints']['teacher']=str(teacher);value['training']['teacher_run_id']='teacher'
                result,events,saved=self.run_stage(value,stage)
                self.assertGreater(result['step'],0);self.assertTrue(result['frozen_state_unchanged'])
                self.assertEqual(result['teacher_state_unchanged'],True if stage=='distillation' else None)
                self.assertEqual(result['reference_state_unchanged'],True if stage in ['dpo','grpo'] else None)
                self.assertTrue(any(event['type']=='observation' for event in events))
                self.assertNotIn('conversations',saved['task']);self.assertNotIn('preferences',saved['task']);self.assertNotIn('arithmetic',saved['task'])
                if stage in ['dpo','grpo']:
                    self.assertNotIn('perplexity',result['evaluation']['train'])
                else:
                    self.assertIn('perplexity',result['evaluation']['train'])
                if stage=='qlora':
                    self.assertGreater(result['packed_four_bit_weight_bytes'],0)
                    self.assertEqual(saved['adapter_config']['quantization']['method'],'uniform_symmetric_int4')
                restored=load_adapted_model(saved).eval()
                self.assertEqual(restored(torch.zeros(1,24,dtype=torch.long)).shape,(1,self.tokenizer['vocab_size']))

    def test_checkpoint_reload_in_an_independent_process_uses_saved_adapters_without_base_files(self):
        _,_,saved=self.run_stage(self.request('qlora'),'portable')
        model=load_adapted_model(saved).eval();expected=model(torch.zeros(1,24,dtype=torch.long)).detach().tolist()
        self.base.unlink()
        script='import json,torch;from education.post_training import load_adapted_model; s=torch.load(__import__("sys").argv[1],map_location="cpu",weights_only=True);m=load_adapted_model(s).eval();print(json.dumps(m(torch.zeros(1,24,dtype=torch.long)).detach().tolist()))'
        import os
        environment=dict(os.environ,PYTHONPATH=str(ROOT/'src'))
        actual=json.loads(subprocess.check_output([sys.executable,'-c',script,str(self.folder/'portable'/'checkpoint.pt')],env=environment,text=True))
        torch.testing.assert_close(torch.tensor(actual),torch.tensor(expected),rtol=0,atol=0)

    def test_real_grpo_sampling_has_a_nontrivial_reward_group_and_a_zero_signal_case(self):
        vocab=self.tokenizer['vocab_size']
        architecture={'nodes':[dict(id='tokens',kind='tokens',params=dict(context_length=24)),
            dict(id='onehot',kind='one_hot',params=dict(vocab_size=vocab)),dict(id='last',kind='last_token',params={}),
            dict(id='head',kind='linear',params=dict(in_features=vocab,out_features=vocab))],
            'edges':[dict(source=a,target=b) for a,b in [('tokens','onehot'),('onehot','last'),('last','head')]]}
        path=self.save_base('arithmetic-sampler',architecture,self.tokenizer)
        saved=load_checkpoint(path);model=load_adapted_model(saved)
        five,six,newline=(encode(value,self.tokenizer)[0] for value in ('5','6','\n'))
        # A controlled categorical policy: two equiprobable answers, then EOS.
        # Rewards still come from the independent exact arithmetic verifier.
        with torch.no_grad():
            head=model.module_for('head');head.weight.fill_(-20);head.bias.zero_()
            head.weight[five,newline]=0;head.weight[six,newline]=0
            head.weight[EOS_ID,five]=0;head.weight[EOS_ID,six]=0
        saved['model_state']=model.state_dict();torch.save(saved,path)
        before=model_fingerprint(model)
        for expected,nontrivial in [('5',True),('7',False)]:
            value=self.request('grpo');value['graph']=architecture;value['_post_checkpoints']['base']=str(path)
            value['training'].update(epochs=1,batch_size=1,grpo_group_size=16,learning_rate=.03)
            value['task']['arithmetic']=[dict(prompt='2+3=' if expected=='5' else '3+4=',answer=expected,split='train')]
            result,events,checkpoint=self.run_stage(value,'group-'+expected)
            capture_event=next(event for event in events if event['type']=='observation')
            captured=json.loads((self.folder/('group-'+expected)/capture_event['artifact']).read_text())
            measured=captured['post_training'];samples=measured['groups'][0]['samples']
            self.assertEqual(measured['policy_advantage_nonzero'],nontrivial)
            self.assertEqual({row['reward'] for row in samples},{0.,1.} if nontrivial else {0.})
            after=model_fingerprint(load_adapted_model(checkpoint))
            if nontrivial:
                self.assertNotEqual(before,after)
                self.assertAlmostEqual(sum(row['advantage'] for row in samples),0,places=5)
            else:
                self.assertEqual(before,after)
                self.assertEqual(measured['zero_advantage_groups'],1)
                self.assertTrue(all(row['advantage']==0 and row['kl_estimate']==0 for row in samples))
            self.assertTrue(result['reference_state_unchanged'])

    def test_resume_matches_uninterrupted_optimizer_and_rng_state(self):
        value=self.request('lora');value['training'].update(epochs=2,lora_dropout=.3)
        full,_,full_saved=self.run_stage(value,'full')
        first=copy.deepcopy(value);first['training']['epochs']=1
        self.run_stage(first,'first')
        resumed=copy.deepcopy(value);resumed['resume_from']=str(self.folder/'first'/'checkpoint.pt')
        resumed_result,_,resumed_saved=self.run_stage(resumed,'resumed')
        self.assertEqual(full['step'],resumed_result['step'])
        for key in full_saved['model_state']:
            torch.testing.assert_close(full_saved['model_state'][key],resumed_saved['model_state'][key],rtol=0,atol=0)

    def test_target_budget_stops_before_update_and_rolls_back_rng_for_exact_extension(self):
        value=self.request('lora');value['training']['lora_dropout']=.3
        full,_,full_saved=self.run_stage(value,'budget-full')
        limited=copy.deepcopy(value);limited['training']['max_tokens']=8
        first,events,_=self.run_stage(limited,'budget-limited')
        self.assertEqual(first['tokens'],8);self.assertEqual(first['step'],1)
        self.assertEqual(first['budget_reason'],'max_tokens')
        self.assertTrue(any(event['type']=='budget_stop' and event['evaluated_but_not_updated_targets']==8 for event in events))
        resumed=copy.deepcopy(value);resumed['training']['max_tokens']=100
        resumed['resume_from']=str(self.folder/'budget-limited'/'checkpoint.pt')
        result,saved_events,saved=self.run_stage(resumed,'budget-extended')
        self.assertEqual(result['tokens'],full['tokens']);self.assertEqual(result['step'],full['step'])
        for key in full_saved['model_state']:
            torch.testing.assert_close(full_saved['model_state'][key],saved['model_state'][key],rtol=0,atol=0)

    def test_unsupported_optimizer_and_sgd_betas_fail_as_configuration_errors(self):
        for optimizer,extras in [('muon',{}),('sgd',{'betas':[.9,.99]})]:
            value=self.request();value['training'].update(optimizer=optimizer,**extras)
            with self.assertRaises(EducationError):self.run_stage(value,'invalid-'+optimizer)

    def test_adapter_loading_preserves_layout_changing_latent_projections(self):
        vocab=self.tokenizer['vocab_size']
        architecture={'nodes':[],'edges':[]}
        def add(identifier,kind,sources=None,**params):
            architecture['nodes'].append(dict(id=identifier,kind=kind,params=params))
            for port,source in (sources or {}).items():architecture['edges'].append(dict(source=source,target=identifier,targetHandle=port))
            return identifier
        tokens=add('tokens','tokens',context_length=24)
        embedded=add('embed','embedding',{'input':tokens},vocab_size=vocab,embedding_dim=16)
        latent=add('latent','linear',{'input':embedded},in_features=16,out_features=8)
        query=add('q','linear',{'input':embedded},in_features=16,out_features=16)
        query=add('q-heads','split_heads',{'input':query},heads=4)
        key=add('k-expand','latent_expand',{'input':latent},in_features=8,out_features=16,heads=4)
        value=add('v-expand','latent_expand',{'input':latent},in_features=8,out_features=16,heads=4)
        scores=add('scores','attention_scores',{'q':query,'k':key})
        mask=add('mask','causal_mask',{'input':scores})
        weights=add('weights','softmax',{'input':mask})
        mixed=add('mix','attention_mix',{'weights':weights,'v':value})
        merged=add('merged','merge_heads',{'input':mixed})
        add('head','linear',{'input':merged},in_features=16,out_features=vocab)
        source=self.save_base('latent-base',architecture,self.tokenizer)
        ordinary=load_adapted_model(load_checkpoint(source))
        invalid=self.request('lora')['training'];invalid['lora_targets']=['k-expand']
        with self.assertRaisesRegex(EducationError,'explicit Linear'):
            adapter_configuration(ordinary,invalid)
        for stage in ['lora','qlora']:
            value=self.request(stage);value['graph']=architecture;value['_post_checkpoints']['base']=str(source)
            value['training'].update(epochs=1,lora_targets=['q','head'])
            _,_,saved=self.run_stage(value,'latent-'+stage)
            restored=load_adapted_model(saved).eval()
            self.assertEqual(type(restored.module_for('k-expand')).__name__,'LatentExpand')
            self.assertEqual(type(restored.module_for('v-expand')).__name__,'LatentExpand')
            inputs=torch.zeros(1,24,dtype=torch.long)
            expected=restored(inputs)
            self.assertEqual(tuple(expected.shape),(1,24,vocab))
            torch.testing.assert_close(expected,load_adapted_model(saved).eval()(inputs),rtol=0,atol=0)
            if stage=='qlora':self.assertIn('layout-changing',saved['adapter_config']['quantization']['scope'])

    def test_preview_freezes_tokenizer_reports_unknowns_and_rejects_graph_or_teacher_mismatch(self):
        value=self.request();value['task']['conversations']=[dict(messages=[dict(role='user',content='2+3='),dict(role='assistant',content='☃')],split='train')]
        preview=preview_post_training(value['task'],self.base,42)
        self.assertGreater(preview['unknown_assistant_targets'],0)
        self.assertEqual(preview['tokenizer_state'],self.tokenizer)
        value['graph']={'nodes':[],'edges':[]}
        with self.assertRaisesRegex(EducationError,'Load the base checkpoint construction'):
            self.run_stage(value,'empty')
        value=self.request('distillation')
        other=fit_tokenizer(['different'],{'type':'character'});value['_post_checkpoints']['teacher']=str(self.save_base('bad-teacher',graph(other['vocab_size']),other))
        with self.assertRaisesRegex(EducationError,'same tokenizer IDs'):
            self.run_stage(value,'bad-teacher-run')


if __name__=='__main__':unittest.main()
