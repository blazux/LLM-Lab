"""Real logits, exact nucleus boundaries, private RNGs and persistent observations."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'gui/backend')]
from inference.sampling import distributions, candidate_view


class DistributionTests(unittest.TestCase):
    def test_temperature_top_k_then_smallest_nucleus_includes_crossing_token(self):
        logits = torch.tensor([.5,.3,.2],dtype=torch.float64).log()
        exact = distributions(logits,1,0,.5)
        self.assertEqual(int((exact['final']>0).sum()),1)
        crossing = distributions(logits,1,0,.6)
        self.assertEqual(int((crossing['final']>0).sum()),2)
        torch.testing.assert_close(crossing['final'],torch.tensor([.625,.375,0.],dtype=torch.float64))
        narrowed = distributions(logits,1,2,.6)
        self.assertEqual(int((narrowed['final']>0).sum()),1)
        unfiltered = distributions(logits,1,0,1)
        torch.testing.assert_close(unfiltered['base'],unfiltered['final'])
        warm = distributions(logits,2,0,1)
        expected = torch.softmax(logits/2,-1)
        torch.testing.assert_close(warm['final'],expected)
        greedy = distributions(logits,0,0,1)
        self.assertEqual(greedy['final'].tolist(),[1.,0.,0.])
        tiny = distributions(torch.tensor([2.,1.,-1.]),1e-310,0,1)
        self.assertTrue(torch.isfinite(tiny['final']).all())
        self.assertEqual(tiny['final'].tolist(),[1.,0.,0.])

    def test_nonfinite_or_empty_logits_are_rejected(self):
        for logits in [[],[float('nan'),1.],[float('inf'),0.],[-float('inf'),-float('inf')]]:
            with self.subTest(logits=logits),self.assertRaises(ValueError):
                distributions(torch.tensor(logits),1,0,1)

    def test_bounded_view_keeps_chosen_token_and_reports_hidden_probability_mass(self):
        class Tokens:
            def decode(self,ids,**kwargs):return str(ids[0])
            def convert_ids_to_tokens(self,id):return str(id)
        measured = distributions(torch.zeros(60),1,0,1)
        result = candidate_view(measured,Tokens(),dict(temperature=1,top_k=0,top_p=1),chosen=59)
        self.assertEqual(result['shown_candidates'],51)
        self.assertIn(59,[row['token_id'] for row in result['candidates']])
        self.assertAlmostEqual(result['remaining_probability_mass']['final'],9/60)


class SamplingApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from tokenizers import Tokenizer,models,pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from config import ModelConfig
        from model.factory import build_model
        from run_store import RunStore
        from api import sampling,training,inference
        from main import app
        self.sampling,self.training,self.inference = sampling,training,inference
        self.temp = tempfile.TemporaryDirectory(prefix='llmlab-sampling-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = RunStore(self.root/'registry')
        for module in [sampling,training,inference]:
            self.enterContext(patch.object(module,'get_run_store',lambda:self.store))
        self.enterContext(patch.object(training,'training_state',training.PersistentState(training.idle_state())))
        self.enterContext(patch.object(inference,'_model_cache',dict(model=None,tokenizer=None,signature=None,device=None,is_chat_model=False)))
        tokens = ['[UNK]','[EOS]','[PAD]','Ada','finds','a','red','apple']
        backend = Tokenizer(models.WordLevel(dict(zip(tokens,range(len(tokens)))),unk_token='[UNK]'))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend,eos_token='[EOS]',pad_token='[PAD]',unk_token='[UNK]')
        self.tokenizer = self.root/'tokenizer'
        tokenizer.save_pretrained(self.tokenizer)
        config = ModelConfig(tokenizer_name=str(self.tokenizer),vocab_size=8,d_model=16,n_layers=1,
            n_heads=2,n_kv_heads=1,d_ff=32,max_seq_len=16)
        torch.manual_seed(4)
        model = build_model(config)
        self.record = self.store.create(dict(status='completed',is_training=False,current_step=0))
        self.path = Path(self.record['output_dir'])/'final_model.pt'
        torch.save(dict(model_config=config,model_state_dict=model.state_dict(),step=0),self.path)
        self.client = self.enterContext(TestClient(app))
        self.checkpoint = self.client.get('/api/sampling/checkpoints').json()['checkpoints'][0]['id']

    def create(self,**changes):
        response = self.client.post('/api/sampling/sessions',json={**dict(checkpoint_id=self.checkpoint,prompt='Ada finds',
            seed=42,max_new_tokens=4,device='cpu'),**changes})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()

    def test_real_preview_does_not_change_rng_or_session_and_step_replays_after_reload(self):
        global_rng = torch.random.get_rng_state().clone()
        a = self.create()
        torch.testing.assert_close(global_rng,torch.random.get_rng_state(),rtol=0,atol=0)
        b = self.create()
        settings = dict(temperature=.8,top_k=0,top_p=.9)
        preview = self.client.post(f'/api/sampling/sessions/{a["session_id"]}/preview',json=settings)
        self.assertEqual(preview.status_code,200,preview.text)
        result = preview.json()
        self.assertAlmostEqual(sum(row['base_probability'] for row in result['candidates']),1)
        self.assertAlmostEqual(sum(row['probability'] for row in result['candidates']),1)
        self.assertEqual(self.client.get(f'/api/sampling/sessions/{a["session_id"]}').json()['steps'],[])
        torch.testing.assert_close(global_rng,torch.random.get_rng_state(),rtol=0,atol=0)
        for session in [a,b]:
            response = self.client.post(f'/api/sampling/sessions/{session["session_id"]}/step',json=settings)
            self.assertEqual(response.status_code,200,response.text)
            session.update(response.json())
        self.assertEqual(a['generated_token_ids'],b['generated_token_ids'])
        saved = self.client.get(f'/api/sampling/sessions/{a["session_id"]}').json()
        self.assertEqual(saved,a)
        self.assertNotIn('_rng_state',saved)
        self.assertEqual(len(saved['steps']),1)
        self.assertEqual(saved['steps'][0]['settings'],settings)
        self.assertEqual(saved['steps'][0]['chosen']['token_id'],saved['generated_token_ids'][0])
        self.assertEqual(self.client.get('/api/sampling/sessions').status_code,200)
        self.assertEqual(len(self.store.list()),1)  # Sampling never creates training records.
        self.assertEqual(saved['checkpoint']['step'],0)
        torch.testing.assert_close(global_rng,torch.random.get_rng_state(),rtol=0,atol=0)

    def test_offline_tokenizer_and_runtime_comparison_metadata(self):
        from transformers import AutoTokenizer
        with patch.object(AutoTokenizer,'from_pretrained',wraps=AutoTokenizer.from_pretrained) as load:
            a=self.create()
        self.assertTrue(load.call_args.kwargs['local_files_only'])
        self.assertTrue(a['checkpoint']['transformers_version'])
        self.assertTrue(a['checkpoint']['device_name'])
        b=self.create()
        private=self.sampling.load_session(b['session_id'])
        private['checkpoint']['transformers_version']='different-version'
        self.sampling.save_session(private)
        response=self.client.post(f'/api/sampling/sessions/{b["session_id"]}/preview',json={})
        self.assertEqual(response.status_code,409)
        comparison=self.client.get('/api/sampling/comparisons',params=dict(session_a=a['session_id'],session_b=b['session_id'])).json()
        row=next(row for row in comparison['comparability']['checks'] if row['id']=='transformers_version')
        self.assertFalse(row['match'])
        self.assertIn('different-version',row['detail'])

    def test_unload_then_preview_reloads_the_shared_model(self):
        session=self.create()
        response=self.client.post('/api/inference/unload')
        self.assertEqual(response.status_code,200,response.text)
        self.assertIsNone(self.inference._model_cache['signature'])
        self.assertIsNone(self.inference._model_cache['step'])
        response=self.client.post(f'/api/sampling/sessions/{session["session_id"]}/preview',json={})
        self.assertEqual(response.status_code,200,response.text)
        self.assertIsNotNone(self.inference._model_cache['model'])

    def test_sampling_admission_blocks_training_and_probe_without_running_training(self):
        from api.assembly import probe_lock
        from api import learning
        self.enterContext(patch.object(learning,'get_run_store',lambda:self.store))
        probe_lock.acquire()
        try:
            for endpoint,payload in [('/api/learning/experiments/small-model-learning/runs',{}),
                    ('/api/training/start',{'model_cfg':{},'training_cfg':{}})]:
                response=self.client.post(endpoint,json=payload)
                self.assertEqual(response.status_code,409,response.text)
        finally:
            probe_lock.release()
        with self.sampling.computation():
            response=self.client.post('/api/learning/experiments/small-model-learning/runs',json={})
            self.assertEqual(response.status_code,409,response.text)

    def test_bounded_generation_and_comparison_use_same_model_prompt_and_seed(self):
        a,b = self.create(),self.create()
        for session,temperature in [(a,.5),(b,1.5)]:
            response = self.client.post(f'/api/sampling/sessions/{session["session_id"]}/generate',
                json=dict(temperature=temperature,top_k=0,top_p=.9,max_new_tokens=4))
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()['status'],'completed')
            self.assertLessEqual(len(response.json()['generated_token_ids']),4)
            self.assertIn(response.json()['stop_reason'],['eos','token_budget'])
        result = self.client.get('/api/sampling/comparisons',params=dict(session_a=a['session_id'],session_b=b['session_id'])).json()
        self.assertTrue(result['comparability']['comparable'])
        self.assertTrue(result['settings_differences'])
        self.assertTrue(all('field' in row for row in result['settings_differences']))

    def test_checkpoint_replacement_busy_training_and_invalid_input_are_explicit(self):
        self.training.training_state['is_training']=True
        blocked = self.client.post('/api/sampling/sessions',json=dict(checkpoint_id=self.checkpoint,prompt='Ada'))
        self.assertEqual(blocked.status_code,409)
        self.training.training_state['is_training']=False
        a=self.create()
        for payload in [dict(temperature=-1),dict(top_k=513),dict(top_p=0),dict(temperature=float('inf'))]:
            if math.isinf(payload.get('temperature',0)):continue
            self.assertEqual(self.client.post(f'/api/sampling/sessions/{a["session_id"]}/preview',json=payload).status_code,422)
        self.assertEqual(self.client.post('/api/sampling/sessions',json=dict(checkpoint_path='/tmp/foreign',prompt='Ada')).status_code,422)
        self.assertEqual(self.client.get('/api/sampling/sessions/../foreign').status_code,404)
        self.path.write_bytes(self.path.read_bytes()+b'changed')
        response=self.client.post(f'/api/sampling/sessions/{a["session_id"]}/preview',json={})
        self.assertEqual(response.status_code,409)

    def test_eos_and_context_termination_are_saved_without_sliding(self):
        a=self.create()
        eos_logits=torch.full((8,),-100.)
        eos_logits[1]=100
        with patch.object(self.sampling,'inspect',return_value=(distributions(eos_logits,0,0,1),.001)):
            response=self.client.post(f'/api/sampling/sessions/{a["session_id"]}/step',json=dict(temperature=0,top_k=0,top_p=1))
        self.assertEqual(response.json()['stop_reason'],'eos')
        b=self.create()
        private=self.sampling.load_session(b['session_id'])
        private['prompt_token_ids']=[3]*15
        self.sampling.save_session(private)
        token_logits=torch.full((8,),-100.)
        token_logits[7]=100
        with patch.object(self.sampling,'inspect',return_value=(distributions(token_logits,0,0,1),.001)):
            response=self.client.post(f'/api/sampling/sessions/{b["session_id"]}/step',json=dict(temperature=0,top_k=0,top_p=1))
        self.assertEqual(response.json()['stop_reason'],'context_limit')
        self.assertEqual(len(response.json()['prompt_token_ids']),15)


if __name__=='__main__':unittest.main()
