"""Numerical graph references, causal visibility and independent language checkpoints."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from torch.nn import functional as F

from education.engine import EducationError
from education.language_model import LanguageGraph, graph_spec
from education.language_training import run_training, predict, load_checkpoint, language_loss
from education.language_data import prepare_language_data


def mlp_graph(context=4, vocab=6, embedding=True, width=16, dropout=False):
    nodes = [dict(id='tokens', kind='tokens', params=dict(context_length=context)),
             dict(id='represent', kind='embedding' if embedding else 'one_hot', params=dict(vocab_size=vocab, **(dict(embedding_dim=8) if embedding else {}))),
             dict(id='flatten', kind='flatten', params={}),
             dict(id='hidden', kind='linear', params=dict(in_features=context * (8 if embedding else vocab), out_features=width)),
             dict(id='activation', kind='activation', params=dict(name='tanh'))]
    if dropout:
        nodes.append(dict(id='dropout', kind='dropout', params=dict(p=.25)))
    nodes.append(dict(id='output', kind='linear', params=dict(in_features=width, out_features=vocab)))
    return dict(nodes=nodes, edges=[dict(source=a['id'], target=b['id']) for a,b in zip(nodes,nodes[1:])])


def transformer_graph(context=4, vocab=6, width=8, heads=2, depth=1, positions=True):
    nodes, edges = [], []
    def node(id, kind, **params):
        nodes.append(dict(id=id, kind=kind, params=params))
        return id
    def connect(source, target, port=None):
        edges.append(dict(source=source, target=target, **(dict(targetHandle=port) if port else {})))
    tokens = node('tokens','tokens',context_length=context)
    word = node('word','embedding',vocab_size=vocab,embedding_dim=width)
    connect(tokens,word)
    stream = word
    if positions:
        pos = node('positions','positions')
        table = node('position-table','embedding',vocab_size=context,embedding_dim=width)
        stream = node('word-position','add')
        connect(tokens,pos); connect(pos,table); connect(word,stream,'a'); connect(table,stream,'b')
    for block in range(depth):
        prefix = f'b{block}-'
        norm = node(prefix+'norm','layer_norm',features=width)
        connect(stream,norm)
        branches = {}
        for letter in ('q','k','v'):
            projection = node(prefix+letter,'linear',in_features=width,out_features=width,bias=False)
            connect(norm,projection)
            branches[letter] = projection
            if heads > 1:
                split = node(prefix+letter+'-heads','split_heads',heads=heads)
                connect(projection,split)
                branches[letter] = split
        scores = node(prefix+'scores','attention_scores')
        masked = node(prefix+'mask','causal_mask')
        softmax = node(prefix+'weights','softmax')
        mix = node(prefix+'mix','attention_mix')
        connect(branches['q'],scores,'q'); connect(branches['k'],scores,'k')
        connect(scores,masked); connect(masked,softmax); connect(softmax,mix,'weights'); connect(branches['v'],mix,'v')
        value = mix
        if heads > 1:
            value = node(prefix+'merged','merge_heads'); connect(mix,value)
        projected = node(prefix+'project','linear',in_features=width,out_features=width)
        residual = node(prefix+'residual','add')
        connect(value,projected); connect(stream,residual,'a'); connect(projected,residual,'b')
        ffnorm = node(prefix+'ffnorm','layer_norm',features=width)
        ff = node(prefix+'ff','linear',in_features=width,out_features=width*2)
        act = node(prefix+'activation','activation',name='gelu')
        back = node(prefix+'back','linear',in_features=width*2,out_features=width)
        updated = node(prefix+'updated','add')
        connect(residual,ffnorm); connect(ffnorm,ff); connect(ff,act); connect(act,back)
        connect(residual,updated,'a'); connect(back,updated,'b')
        stream = updated
    final = node('final-norm','layer_norm',features=width)
    output = node('output','linear',in_features=width,out_features=vocab)
    connect(stream,final); connect(final,output)
    return dict(nodes=nodes,edges=edges)


def request(graph=None, epochs=3, tokenizer_type='character'):
    config = dict(type=tokenizer_type)
    if tokenizer_type == 'bpe':
        config.update(vocab_size=266,min_frequency=2)
    return dict(graph=graph or mlp_graph(),
        task=dict(dataset='custom_text',context_length=4,train_fraction=.7,validation_fraction=.15,
                  tokenizer=config,documents=[dict(text='abababababa',split='train'),dict(text='bababababa',split='train'),
                                             dict(text='ababab',split='validation'),dict(text='babababab',split='test')]),
        training=dict(epochs=epochs,batch_size=16,learning_rate=.03,optimizer='adam',seed=42,weight_decay=0,device='cpu'))


class EducationLanguageTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(prefix='education-language-')
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def train(self, value, name='run', stop=lambda:False):
        events = []
        result = run_training(value,self.directory/name,events.append,stop)
        return result,events,self.directory/name

    def test_explicit_dag_shapes_ports_and_large_models_without_allocation(self):
        value = transformer_graph(heads=2,depth=2)
        spec = graph_spec(value)
        self.assertEqual(spec['output_shape'],[None,4,6])
        self.assertEqual(next(row['shape'] for row in spec['operations'] if row['id']=='b0-scores'),[None,2,4,4])
        self.assertGreater(graph_spec(mlp_graph(width=1024))['parameter_count'],20_000)
        for broken in [dict(nodes=[],edges=[]),copy.deepcopy(value),copy.deepcopy(value)]:
            if broken['nodes']:
                if len(broken['edges']) == len(value['edges']):
                    broken['edges'].pop()
            with self.assertRaises(EducationError):
                graph_spec(broken)
        mismatch = copy.deepcopy(value)
        next(node for node in mismatch['nodes'] if node['id']=='b0-q')['params']['in_features']=9
        with self.assertRaises(EducationError) as error:
            graph_spec(mismatch)
        self.assertEqual(error.exception.node_id,'b0-q')

    def test_single_and_multihead_causality_and_real_attention_maps(self):
        for heads in (1,2):
            torch.manual_seed(7)
            model = LanguageGraph(transformer_graph(heads=heads))
            model.eval()
            inputs = torch.tensor([[2,4,5,4]])
            changed = torch.tensor([[2,4,5,5]])
            logits,captures = model(inputs,capture=True)
            torch.testing.assert_close(logits[:,:3],model(changed)[:,:3])
            values = {row['id']:value for row,value in captures}
            q,k,v = (values['b0-'+letter+('-heads' if heads>1 else '')] for letter in ('q','k','v'))
            expected_scores=q@k.transpose(-1,-2)/(q.shape[-1]**.5)
            expected_weights=expected_scores.masked_fill(torch.ones(4,4,dtype=torch.bool).triu(1),float('-inf')).softmax(-1)
            torch.testing.assert_close(values['b0-weights'],expected_weights)
            torch.testing.assert_close(values['b0-mix'],expected_weights@v)
            self.assertTrue(torch.equal(torch.triu(values['b0-weights'],diagonal=1),torch.zeros_like(values['b0-weights'])))

    def test_captured_embedding_gradients_match_exact_pytorch_update(self):
        value = request(epochs=1)
        value['training'].update(optimizer='sgd',learning_rate=.05,batch_size=512)
        torch.manual_seed(42)
        reference = LanguageGraph(value['graph'])
        data = prepare_language_data(value['task'],42)
        indexes=data['indices']['train']
        order=torch.randperm(len(indexes),generator=torch.Generator().manual_seed(43))
        batch=indexes[order]
        logits=reference(data['inputs'][batch])
        language_loss(logits,data['targets'][batch]).backward()
        module=reference.module_for('represent')
        before=module.weight.detach().clone()
        gradient=module.weight.grad.clone()
        result,events,folder=self.train(value)
        event=next(row for row in events if row['type']=='observation')
        observation=json.loads((folder/event['artifact']).read_text())
        layer=next(row for row in observation['layers'] if row['node_id']=='represent')
        torch.testing.assert_close(torch.tensor(layer['weights_before']),before)
        torch.testing.assert_close(torch.tensor(layer['weight_gradients']),gradient)
        torch.testing.assert_close(torch.tensor(layer['weights_after']),before-.05*gradient)
        self.assertEqual(observation['output_mode'],'last_target')
        self.assertEqual(result['evaluation']['test']['count'],len(data['indices']['test']))

    def test_decomposed_transformer_matches_pytorch_sdpa_forward_and_backward(self):
        torch.manual_seed(123)
        model=LanguageGraph(transformer_graph(positions=False))
        parameters={}
        for operation in model.spec['operations']:
            module=model.module_for(operation['id'])
            if module is not None:
                parameters[operation['id']]={name:value.detach().clone().requires_grad_() for name,value in module.named_parameters()}
        def linear(id,x):
            values=parameters[id]
            return F.linear(x,values['weight'],values.get('bias'))
        def norm(id,x):
            values=parameters[id]
            return F.layer_norm(x,(8,),values['weight'],values['bias'],1e-5)
        inputs=torch.tensor([[2,4,5,4],[0,2,5,4]])
        targets=torch.tensor([[4,5,4,5],[-100,5,4,3]])
        stream=F.embedding(inputs,parameters['word']['weight'])
        normalized=norm('b0-norm',stream)
        q,k,v=[linear('b0-'+letter,normalized).reshape(2,4,2,4).transpose(1,2) for letter in ('q','k','v')]
        mixed=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0).transpose(1,2).reshape(2,4,8)
        residual=stream+linear('b0-project',mixed)
        feed_forward=linear('b0-back',F.gelu(linear('b0-ff',norm('b0-ffnorm',residual))))
        expected=linear('output',norm('final-norm',residual+feed_forward))
        actual=model(inputs)
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        language_loss(actual,targets).backward()
        F.cross_entropy(expected.reshape(-1,6),targets.reshape(-1),ignore_index=-100).backward()
        for id,values in parameters.items():
            module=model.module_for(id)
            for name,value in module.named_parameters():
                torch.testing.assert_close(value.grad,values[name].grad,rtol=2e-4,atol=1e-6)

    def test_fixed_context_and_transformer_learn_and_generate_from_reloaded_checkpoint(self):
        for name,value in [('onehot',request(mlp_graph(embedding=False),epochs=12)),
                           ('embedding',request(epochs=12)),
                           ('transformer',request(transformer_graph(heads=2),epochs=12))]:
            result,events,folder=self.train(value,name)
            metrics=[row for row in events if row['type']=='metric']
            self.assertLess(metrics[-1]['train_loss'],metrics[0]['train_loss'])
            self.assertLess(result['evaluation']['test']['loss'],1.2)
            output=predict(folder/'checkpoint.pt',dict(prompt='a',max_new_tokens=8,temperature=0,seed=1))
            self.assertGreater(len(output['steps']),0)
            self.assertEqual(len(output['next_token_probabilities']),6)
            self.assertAlmostEqual(sum(output['next_token_probabilities']),1,places=5)
            self.assertTrue(output['observation']['layers'])
            self.assertEqual(output['observation']['phase'],'evaluation')

    def test_exact_resume_with_dropout_visual_reordering_and_private_checkpoint(self):
        value=request(mlp_graph(dropout=True),epochs=4)
        full,_,full_path=self.train(value,'full')
        calls=0
        def stop():
            nonlocal calls
            calls+=1
            return calls>=3
        partial,_,partial_path=self.train(value,'partial',stop)
        self.assertEqual(partial['status'],'stopped')
        resumed=copy.deepcopy(value)
        resumed['graph']['nodes'].reverse()
        resumed['graph']['nodes'][0]['position']=dict(x=123,y=456)
        resumed['resume_from']=str(partial_path/'checkpoint.pt')
        result,events,resume_path=self.train(resumed,'resume')
        a,b=load_checkpoint(full_path/'checkpoint.pt'),load_checkpoint(resume_path/'checkpoint.pt')
        for key in a['model_state']:
            torch.testing.assert_close(a['model_state'][key],b['model_state'][key],rtol=0,atol=0)
        self.assertEqual(result['step'],full['step'])
        self.assertTrue(any(event['type']=='resumed' for event in events))
        self.assertNotIn('documents',b['task'])
        self.assertNotIn('inputs',b)
        mismatch=copy.deepcopy(value)
        mismatch['task']['documents'][0]['text']='bababababab'
        mismatch['resume_from']=str(partial_path/'checkpoint.pt')
        with self.assertRaises(EducationError) as error:
            self.train(mismatch,'mismatch')
        self.assertEqual(error.exception.code,'resume_mismatch')

    def test_byte_bpe_checkpoint_prediction_reuses_saved_vocabulary(self):
        value=request(epochs=2,tokenizer_type='bpe')
        data=prepare_language_data(value['task'],42)
        value['graph']=mlp_graph(vocab=data['vocab_size'])
        _,_,folder=self.train(value)
        saved=load_checkpoint(folder/'checkpoint.pt')
        self.assertEqual(saved['tokenizer'],data['tokenizer'])
        output=predict(folder/'checkpoint.pt',dict(prompt='ab',max_new_tokens=2,temperature=.8,seed=5,top_k=4))
        self.assertEqual(output,predict(folder/'checkpoint.pt',dict(prompt='ab',max_new_tokens=2,temperature=.8,seed=5,top_k=4)))
        for step in output['steps']:
            self.assertEqual(sum(value>0 for value in step['sampling_distribution']),4)

    def test_sequence_loss_masks_padding_and_inspection_selects_real_head_and_query(self):
        logits=torch.randn(2,4,6,requires_grad=True)
        targets=torch.tensor([[-100,-100,4,5],[-100,4,5,3]])
        expected=F.cross_entropy(logits.reshape(-1,6),targets.reshape(-1),ignore_index=-100)
        torch.testing.assert_close(language_loss(logits,targets),expected)
        value=request(transformer_graph(),epochs=1)
        _,_,folder=self.train(value)
        output=predict(folder/'checkpoint.pt',dict(prompt='ab',max_new_tokens=0,head=1,query_position=2))
        weight=next(row for row in output['observation']['attention'] if row['kind']=='softmax')
        self.assertEqual(weight['head'],1)
        self.assertEqual(weight['query_position'],2)
        self.assertAlmostEqual(sum(weight['values']),1,places=5)
        self.assertEqual(weight['values'][3],0)

    def test_cpu_never_initializes_cuda_rng_and_nonfinite_keeps_checkpoint(self):
        value=request(epochs=1)
        with patch('torch.cuda.get_rng_state_all',side_effect=AssertionError('CPU initialized CUDA')):
            self.train(value,'cpu')
        bad=request(epochs=2)
        bad['training'].update(optimizer='sgd',learning_rate=1e308)
        events=[]
        with self.assertRaises((EducationError,RuntimeError)):
            run_training(bad,self.directory/'overflow',events.append,lambda:False)
        self.assertTrue((self.directory/'overflow'/'checkpoint.pt').exists())
        self.assertTrue(any(row['type']=='nonfinite' for row in events))

    def test_float32_norm_overflow_does_not_silently_zero_finite_gradients(self):
        value=request(epochs=1)
        value['training']['gradient_clip']=1.0
        class LargeFiniteGradients(LanguageGraph):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                for parameter in self.parameters():
                    parameter.register_hook(lambda gradient:torch.full_like(gradient,1e20))
        events=[]
        folder=self.directory/'norm-overflow'
        with patch('education.language_training.LanguageGraph',LargeFiniteGradients):
            with self.assertRaises(EducationError) as error:
                run_training(value,folder,events.append,lambda:False)
        self.assertEqual(error.exception.code,'nonfinite')
        self.assertTrue((folder/'checkpoint.pt').exists())
        self.assertTrue(any(event.get('stage')=='gradient_norm' for event in events))
        capture=next(event for event in events if event['type']=='observation')
        observation=json.loads((folder/capture['artifact']).read_text())
        self.assertFalse(observation['update_applied'])
        self.assertGreater(next(layer['gradient_norm'] for layer in observation['layers'] if layer['kind']=='linear'),1e20)


if __name__=='__main__':
    unittest.main()
