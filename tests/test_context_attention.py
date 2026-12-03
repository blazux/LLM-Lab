"""Real causal attention, unchanged default execution and durable observations."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'gui/backend')]

from config import ModelConfig
from model.factory import build_model
from model.bricks import MultiHeadAttention, MultiQueryAttention, GroupedQueryAttention, RoPE, ALiBi
from model.assembly_runtime import AssemblyAttention
from model.attention_observer import observe_attention, observing_attention


class AttentionObserverTests(unittest.TestCase):
    def test_default_model_remains_compilable_without_observer_graph_breaks(self):
        config = ModelConfig(vocab_size=12,d_model=16,n_layers=1,n_heads=2,n_kv_heads=1,d_ff=32,max_seq_len=16)
        model = build_model(config).eval()
        ids = torch.tensor([[3,4,5]])
        expected = model(ids)[0]
        compiled = torch.compile(model,backend='eager',fullgraph=True)
        torch.testing.assert_close(compiled(ids)[0],expected,rtol=0,atol=0)

    def test_native_attention_math_matches_default_outputs_and_gradients_with_real_masks(self):
        for kind, cls in [('mha', MultiHeadAttention), ('mqa', MultiQueryAttention), ('gqa', GroupedQueryAttention)]:
            for position in ['rope', 'alibi']:
                with self.subTest(kind=kind, position=position):
                    config = ModelConfig(vocab_size=12, d_model=16, n_layers=1, n_heads=2,
                        n_kv_heads=1, d_ff=32, max_seq_len=16, attention_type=kind, sliding_window=2)
                    torch.manual_seed(12)
                    default = cls(config).eval()
                    default.pos_encoding = RoPE(config.d_k,16) if position == 'rope' else ALiBi(2,16)
                    inspected = copy.deepcopy(default)
                    x = torch.randn(1,5,16,requires_grad=True)
                    y = x.detach().clone().requires_grad_()
                    docs = torch.tensor([[0,0,0,1,1]])
                    expected = default(x,doc_ids=docs)[0]
                    with observe_attention(inspected,1) as captured:
                        actual = inspected(y,doc_ids=docs)[0]
                    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
                    expected.square().sum().backward()
                    actual.square().sum().backward()
                    torch.testing.assert_close(x.grad,y.grad,rtol=3e-5,atol=3e-6)
                    for a,b in zip(default.parameters(),inspected.parameters()):
                        if a.grad is not None:
                            torch.testing.assert_close(a.grad,b.grad,rtol=3e-5,atol=3e-6)
                    torch.testing.assert_close(captured.matrix.sum(-1),torch.ones(5))
                    self.assertTrue((captured.matrix[~captured.allowed] == 0).all())
                    self.assertFalse(captured.allowed.triu(1).any())
                    self.assertFalse(captured.allowed[4,0])  # actual window/document mask
                    # Inspection changes neither ordinary outputs nor parameters.
                    torch.testing.assert_close(inspected(x.detach(),doc_ids=docs)[0], expected.detach(),rtol=0,atol=0)
                    self.assertFalse(observing_attention())

    def test_assembly_attention_and_exception_teardown(self):
        for position in ['rope','alibi']:
            module = AssemblyAttention(16,2,1,16,.5,dict(position=position,window=2)).eval()
            x = torch.randn(1,5,16,requires_grad=True)
            y = x.detach().clone().requires_grad_()
            expected = module(x)
            with observe_attention(module,0) as captured:
                actual = module(y)
            torch.testing.assert_close(expected,actual,rtol=2e-5,atol=2e-6)
            expected.square().sum().backward()
            expected_gradient = x.grad.clone()
            expected_parameter_gradients = [p.grad.clone() if p.grad is not None else None for p in module.parameters()]
            module.zero_grad()
            actual.square().sum().backward()
            torch.testing.assert_close(expected_gradient,y.grad,rtol=3e-5,atol=3e-6)
            for expected_gradient, parameter in zip(expected_parameter_gradients,module.parameters()):
                if expected_gradient is not None:
                    torch.testing.assert_close(expected_gradient,parameter.grad,rtol=3e-5,atol=3e-6)
            torch.testing.assert_close(captured.matrix.sum(-1),torch.ones(5))
            self.assertFalse(captured.allowed[4,0])
        with self.assertRaises(RuntimeError):
            with observe_attention(module):
                raise RuntimeError('fixture')
        self.assertFalse(observing_attention())


class ContextAttentionApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from tokenizers import Tokenizer,models,pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from run_store import RunStore
        from api import context_attention,sampling,training,inference
        from main import app
        self.api,self.sampling,self.training,self.inference = context_attention,sampling,training,inference
        self.temp = tempfile.TemporaryDirectory(prefix='llmlab-context-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = RunStore(self.root/'registry')
        for module in [context_attention,sampling,training,inference]:
            self.enterContext(patch.object(module,'get_run_store',lambda:self.store))
        self.enterContext(patch.object(training,'training_state',training.PersistentState(training.idle_state())))
        self.enterContext(patch.object(inference,'_model_cache',dict(model=None,tokenizer=None,signature=None,device=None,is_chat_model=False)))
        tokens = ['[UNK]','[EOS]','[PAD]','Ada','finds','a','red','apple','Ben','carries','blue','book']
        backend = Tokenizer(models.WordLevel(dict(zip(tokens,range(len(tokens)))),unk_token='[UNK]'))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend,eos_token='[EOS]',pad_token='[PAD]',unk_token='[UNK]')
        self.tokenizer = self.root/'tokenizer'
        tokenizer.save_pretrained(self.tokenizer)
        self.client = self.enterContext(TestClient(app))
        self.checkpoint = self.make_checkpoint()

    def make_checkpoint(self,assembly=False,**kwargs):
        from model.assembly_templates import transformer_assembly
        config = ModelConfig(tokenizer_name=str(self.tokenizer),vocab_size=12,d_model=16,n_layers=2,
            n_heads=2,n_kv_heads=1,d_ff=32,max_seq_len=256,
            **({'assembly':transformer_assembly(16,2,1,32,2)} if assembly else {}), **kwargs)
        torch.manual_seed(4)
        model = build_model(config)
        record = self.store.create(dict(status='completed',is_training=False,current_step=7))
        path = Path(record['output_dir'])/'final_model.pt'
        torch.save(dict(model_config=config,model_state_dict=model.state_dict(),step=7),path)
        return next(row['id'] for row in self.client.get('/api/sampling/checkpoints').json()['checkpoints']
                    if row['run_id'] == record['run_id'])

    def create(self,**changes):
        response = self.client.post('/api/context-attention/observations',json={**dict(checkpoint_id=self.checkpoint,
            prompt_a='Ada finds a',prompt_b='Ada finds a red',layer=0,head=0,device='cpu'),**changes})
        self.assertEqual(response.status_code,200,response.text)
        return response.json()

    def test_real_context_predictions_attention_and_persistence_without_generation_or_rng_consumption(self):
        global_rng = torch.random.get_rng_state().clone()
        metadata = self.client.get('/api/context-attention/checkpoints/'+self.checkpoint,params=dict(device='cpu'))
        self.assertEqual(metadata.status_code,200,metadata.text)
        self.assertTrue(metadata.json()['supported'])
        self.assertEqual(len(metadata.json()['layers']),2)
        self.assertEqual(metadata.json()['checkpoint']['context_length'],256)
        cached = self.inference._model_cache['model']
        with patch.object(cached,'forward',side_effect=AssertionError('metadata must not run a forward')):
            self.assertEqual(self.client.get('/api/context-attention/checkpoints/'+self.checkpoint,params=dict(device='cpu')).status_code,200)
        saved = self.create()
        self.assertEqual(saved['checkpoint']['step'],7)
        self.assertEqual(saved['protocol']['attention_path'],'explicit_math')
        self.assertEqual(saved['comparison']['shared_prefix_tokens'],3)
        self.assertGreater(saved['comparison']['next_token_total_variation'],0)
        for context in saved['contexts'].values():
            matrix = torch.tensor(context['attention']['matrix'])
            allowed = torch.tensor(context['attention']['allowed'])
            torch.testing.assert_close(matrix.sum(-1),torch.ones(len(matrix)))
            self.assertTrue((matrix[~allowed] == 0).all())
            self.assertEqual(len(context['predictions_by_position']),len(context['tokens']))
            for position,prediction in enumerate(context['predictions_by_position']):
                self.assertEqual(prediction['position'],position)
                self.assertAlmostEqual(sum(x['probability'] for x in prediction['candidates'])+
                                       prediction['remaining_probability_mass']['final'],1)
            self.assertEqual(context['embeddings']['dimension'],16)
            self.assertEqual(len(context['embeddings']['positions']),len(context['tokens']))
        path='/api/context-attention/observations/'+saved['observation_id']
        with patch.object(cached,'forward',side_effect=AssertionError('reopening must not compute')):
            self.assertEqual(self.client.get(path).json(),saved)
            summaries=self.client.get('/api/context-attention/observations').json()['observations']
            self.assertEqual(summaries[0]['observation_id'],saved['observation_id'])
        self.assertEqual(len(self.store.list()),1)
        self.assertFalse(observing_attention())
        self.assertFalse(cached.token_embedding._forward_hooks)
        torch.testing.assert_close(global_rng,torch.random.get_rng_state(),rtol=0,atol=0)
        self.assertTrue(self.client.delete(path).json()['deleted'])
        self.assertEqual(self.client.get(path).status_code,404)

    def test_future_fragments_cannot_change_earlier_predictions_or_attention_in_native_or_assembly(self):
        for checkpoint in [self.checkpoint,self.make_checkpoint(assembly=True)]:
            result=self.create(checkpoint_id=checkpoint,prompt_a='Ada finds a red apple',
                               prompt_b='Ada finds a blue book',layer=1,head=1)
            a,b=result['contexts']['a'],result['contexts']['b']
            for position in range(3):
                torch.testing.assert_close(torch.tensor(a['attention']['matrix'][position]),
                                           torch.tensor(b['attention']['matrix'][position]),rtol=0,atol=0)
                self.assertEqual(a['predictions_by_position'][position],b['predictions_by_position'][position])
            self.assertNotEqual(a['predictions_by_position'][-1],b['predictions_by_position'][-1])

    def test_validation_limits_busy_admission_and_unsupported_architecture_are_explicit(self):
        payload=dict(checkpoint_id=self.checkpoint,prompt_a='Ada',prompt_b='Ben',device='cpu')
        for change in [dict(layer=99),dict(head=2),dict(layer=True),dict(prompt_a=' '),
                       dict(prompt_a=' '.join(['Ada']*129)),dict(checkpoint_path='/tmp/foreign')]:
            response=self.client.post('/api/context-attention/observations',json={**payload,**change})
            self.assertEqual(response.status_code,422,response.text)
        self.training.training_state['is_training']=True
        self.assertEqual(self.client.post('/api/context-attention/observations',json=payload).status_code,409)
        self.training.training_state['is_training']=False
        with self.sampling.computation():
            self.assertEqual(self.client.post('/api/context-attention/observations',json=payload).status_code,409)
        sparse=self.make_checkpoint(use_sparse_attention=True,sparse_top_k=2)
        response=self.client.get('/api/context-attention/checkpoints/'+sparse,params=dict(device='cpu'))
        self.assertFalse(response.json()['supported'])
        self.assertTrue(response.json()['unsupported_reason'])
        self.assertEqual(self.client.post('/api/context-attention/observations',json={**payload,'checkpoint_id':sparse}).status_code,422)
        self.assertEqual(self.client.get('/api/context-attention/observations/not-an-id').status_code,404)

    def test_failure_removes_temporary_observers_and_hooks(self):
        self.client.get('/api/context-attention/checkpoints/'+self.checkpoint,params=dict(device='cpu'))
        model=self.inference._model_cache['model']
        with patch.object(model,'forward',side_effect=RuntimeError('fixture failure')):
            response=self.client.post('/api/context-attention/observations',json=dict(checkpoint_id=self.checkpoint,
                prompt_a='Ada',prompt_b='Ben',device='cpu'))
            self.assertEqual(response.status_code,422,response.text)
        self.assertFalse(observing_attention())
        self.assertFalse(model.token_embedding._forward_hooks)
        self.assertFalse(list(self.api.directory().glob('*.json')))
        self.create()


if __name__ == '__main__':
    unittest.main()
