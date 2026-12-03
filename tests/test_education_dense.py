"""Independent numerical references and actual inference execution for dense graph primitives."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from torch.nn import functional as F

from education.engine import EducationError
from education.language_model import LanguageGraph, RMSNorm, graph_spec, rotary_positions, attention_allowed
from education.language_inference import predict, profile_checkpoint
from education.tokenizer import fit_tokenizer


def dense_graph(context=8, vocab=7, heads=4, kv_heads=2, positions='rope', mask=None, depth=2):
    nodes, edges = [], []
    def node(id, kind, **params):
        nodes.append(dict(id=id, kind=kind, params=params))
        return id
    def connect(source, target, port=None):
        edges.append(dict(source=source, target=target, **({'targetHandle': port} if port else {})))
    node('tokens', 'tokens', context_length=context)
    stream = node('word', 'embedding', vocab_size=vocab, embedding_dim=8)
    connect('tokens', stream)
    if positions == 'learned':
        node('positions', 'positions'); node('position-table', 'embedding', vocab_size=context, embedding_dim=8)
        node('sum', 'add'); connect('tokens', 'positions'); connect('positions', 'position-table')
        connect('word', 'sum', 'a'); connect('position-table', 'sum', 'b'); stream = 'sum'
    for layer in range(depth):
        prefix = str(layer) + '-'
        norm = node(prefix+'norm', 'rms_norm', features=8); connect(stream, norm)
        branches = {}
        for letter in ('q', 'k', 'v'):
            h = heads if letter == 'q' else kv_heads
            linear = node(prefix+letter, 'linear', in_features=8, out_features=h*2, bias=False)
            split = node(prefix+letter+'-heads', 'split_heads', heads=h)
            connect(norm, linear); connect(linear, split)
            source = split
            if positions == 'rope' and letter in {'q', 'k'}:
                source = node(prefix+letter+'-rope', 'rope', rotary_dim=2)
                connect(split, source)
            if letter in {'k', 'v'} and heads != kv_heads:
                repeated = node(prefix+letter+'-repeat', 'repeat_kv', repeats=heads//kv_heads)
                connect(source, repeated); source = repeated
            branches[letter] = source
        scores = node(prefix+'scores', 'attention_scores'); mask_id = node(prefix+'mask', 'causal_mask', **(mask or {}))
        weights = node(prefix+'weights', 'softmax'); mix = node(prefix+'mix', 'attention_mix')
        connect(branches['q'], scores, 'q'); connect(branches['k'], scores, 'k')
        connect(scores, mask_id); connect(mask_id, weights); connect(weights, mix, 'weights'); connect(branches['v'], mix, 'v')
        merged = node(prefix+'merge', 'merge_heads'); projected = node(prefix+'project', 'linear', in_features=heads*2, out_features=8)
        residual = node(prefix+'residual', 'add')
        connect(mix, merged); connect(merged, projected); connect(stream, residual, 'a'); connect(projected, residual, 'b')
        ff_norm = node(prefix+'ffnorm', 'rms_norm', features=8); connect(residual, ff_norm)
        gate = node(prefix+'gate', 'linear', in_features=8, out_features=12)
        up = node(prefix+'up', 'linear', in_features=8, out_features=12)
        act = node(prefix+'silu', 'activation', name='silu'); product = node(prefix+'product', 'multiply')
        down = node(prefix+'down', 'linear', in_features=12, out_features=8)
        stream = node(prefix+'updated', 'add')
        connect(ff_norm, gate); connect(ff_norm, up); connect(gate, act)
        connect(act, product, 'a'); connect(up, product, 'b'); connect(product, down)
        connect(residual, stream, 'a'); connect(down, stream, 'b')
    output = node('output', 'linear', in_features=8, out_features=vocab)
    connect(stream, output)
    return dict(nodes=nodes, edges=edges)


def checkpoint(path, graph=None):
    tokenizer = fit_tokenizer(['abcabcabc'], {'type': 'character'})
    graph = graph or dense_graph(vocab=tokenizer['vocab_size'], depth=1)
    torch.manual_seed(33)
    model = LanguageGraph(graph)
    # Keep generation long enough to exercise appending and overflow.
    with torch.no_grad():
        model.module_for('output').bias[3] = -20
    saved = dict(schema_version=2, family='language', graph=graph, tokenizer=tokenizer, model_state=model.state_dict())
    torch.save(saved, path)
    return saved


class EducationDenseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_rms_norm_matches_independent_formula_and_gradients(self):
        module = RMSNorm(5, 1e-6).double()
        x = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
        module.weight.data.copy_(torch.randn(5, dtype=torch.float64))
        reference_x = x.detach().clone().requires_grad_()
        scale = module.weight.detach().clone().requires_grad_()
        # The contract explicitly accumulates RMS in float32 even for wider input.
        expected = (reference_x.float() / (reference_x.float().square().mean(-1, keepdim=True)+1e-6).sqrt()).double()*scale
        actual = module(x)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
        actual.square().sum().backward(); expected.square().sum().backward()
        torch.testing.assert_close(x.grad, reference_x.grad, rtol=3e-6, atol=3e-6)
        torch.testing.assert_close(module.weight.grad, scale.grad, rtol=3e-6, atol=3e-6)

    def test_swiglu_is_explicit_product_and_has_exact_gradients(self):
        graph = dense_graph(depth=1)
        model = LanguageGraph(graph)
        _, captures = model(torch.randint(0, 7, (2, 8)), capture=True)
        values = {op['id']: value for op, value in captures}
        expected = F.silu(values['0-gate']) * values['0-up']
        torch.testing.assert_close(values['0-product'], expected)
        model.zero_grad(); values['0-product'].sum().backward(retain_graph=True)
        observed = values['0-gate'].grad.clone()
        gate = values['0-gate'].detach().requires_grad_()
        (F.silu(gate)*values['0-up'].detach()).sum().backward()
        torch.testing.assert_close(observed, gate.grad)
        model.zero_grad()
        values['output'].sum().backward()
        self.assertIsNotNone(values['0-k-rope'].grad)
        self.assertIsNotNone(values['0-k-repeat'].grad)
        self.assertIsNotNone(values['0-v-repeat'].grad)

    def test_rope_pair_reference_partial_width_rank3_rank4_offsets_and_gradients(self):
        for shape in ((2, 5, 6), (2, 3, 5, 6)):
            x = torch.randn(shape, requires_grad=True)
            other = x.detach().clone().requires_grad_()
            expected = other.clone()
            for position in range(shape[-2]):
                for pair in range(2):
                    angle = torch.tensor((position+3) * 10000**(-2*pair/4))
                    a, b = other[..., position, 2*pair], other[..., position, 2*pair+1]
                    expected[..., position, 2*pair] = a*angle.cos()-b*angle.sin()
                    expected[..., position, 2*pair+1] = a*angle.sin()+b*angle.cos()
            actual = rotary_positions(x, 4, offset=3)
            torch.testing.assert_close(actual, expected)
            actual.square().sum().backward(); expected.square().sum().backward()
            torch.testing.assert_close(x.grad, other.grad)

    def test_masks_have_exact_causal_window_and_block_boundaries(self):
        actual = attention_allowed(7, 7, window_size=3, block_size=4)
        expected = torch.tensor([[k<=q and k>q-3 and k//4==q//4 for k in range(7)] for q in range(7)])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(attention_allowed(2, 7, query_offset=5, window_size=3),
                                   attention_allowed(7, 7, window_size=3)[5:])
        self.assertEqual(actual[4].nonzero().flatten().tolist(), [4])
        model = LanguageGraph(dense_graph(mask=dict(window_size=3,block_size=4),depth=1))
        _, captures = model(torch.randint(0, 7, (1, 8)), capture=True)
        mask = next(v for op,v in captures if op['id']=='0-mask')
        self.assertTrue(torch.isneginf(mask[0,0,4,:4]).all())

    def test_shapes_parameters_empty_required_params_and_no_allocation(self):
        graph = dense_graph(depth=1)
        spec = graph_spec(graph)
        model = LanguageGraph(graph)
        self.assertEqual(spec['parameter_count'], sum(p.numel() for p in model.parameters()))
        self.assertEqual(next(op for op in spec['operations'] if op['id']=='0-k-heads')['shape'], [None,2,8,2])
        self.assertEqual(next(op for op in spec['operations'] if op['id']=='0-k-repeat')['shape'], [None,4,8,2])
        invalid = copy.deepcopy(graph)
        next(n for n in invalid['nodes'] if n['kind']=='rms_norm')['params'] = {}
        with self.assertRaises(EducationError): graph_spec(invalid)
        invalid = copy.deepcopy(graph)
        next(n for n in invalid['nodes'] if n['kind']=='rope')['params']['rotary_dim'] = 1
        with self.assertRaises(EducationError): graph_spec(invalid)
        huge = copy.deepcopy(graph)
        next(n for n in huge['nodes'] if n['id']=='word')['params']['vocab_size'] = 10**12
        self.assertGreater(graph_spec(huge)['parameter_count'], 10**12)

    def test_real_incremental_cache_matches_every_prefix_and_keeps_raw_kv_heads(self):
        for positions in ('rope', 'learned', None):
            for mask in ({}, {'window_size':3}, {'block_size':3}, {'window_size':2,'block_size':4}):
                with self.subTest(positions=positions,mask=mask):
                    model = LanguageGraph(dense_graph(positions=positions, mask=mask)).eval()
                    ids = torch.randint(0,7,(2,8))
                    cache = None
                    with torch.no_grad():
                        for end in range(2,9):
                            chunk = ids[:,:2] if end==2 else ids[:,end-1:end]
                            actual, captures, cache = model.forward_cached(chunk, cache, capture=True)
                            expected = model.forward_sequence(ids[:,:end])[:,-1]
                            torch.testing.assert_close(actual[:,-1], expected, atol=3e-6, rtol=3e-6)
                            # Decode tensor operations process a single new position, never the full prefix.
                            if end>2:
                                self.assertEqual(next(v for op,v in captures if op['id']=='word').shape[1],1)
                        metadata=model.cache_metadata(cache)
                        self.assertEqual(metadata['prefill_calls'],1); self.assertEqual(metadata['decode_calls'],6)
                        self.assertTrue(all(t['shape'][1]==2 for t in metadata['tensors']))
                        expected_bytes=2*2*2*8*2*4*2 # layers, K/V, batch, T, headwidth, bytes, Hkv
                        self.assertEqual(metadata['actual_bytes'],expected_bytes)
                        with self.assertRaisesRegex(EducationError,'Rebuild'):
                            model.forward_cached(ids[:,:1],cache)

    def test_sdpa_matches_manual_forward_gradients_and_incremental_cache(self):
        graph=dense_graph(mask={'window_size':3,'block_size':4})
        manual=LanguageGraph(graph); sdpa=copy.deepcopy(manual)
        ids=torch.randint(0,7,(2,8))
        a=manual(ids); b=sdpa(ids,attention_backend='sdpa')
        torch.testing.assert_close(a,b,rtol=3e-6,atol=3e-6)
        a.square().sum().backward(); b.square().sum().backward()
        for left,right in zip(manual.parameters(),sdpa.parameters()):
            torch.testing.assert_close(left.grad,right.grad,rtol=2e-4,atol=2e-5)
        sdpa.eval(); cache=None
        with torch.no_grad():
            for end in range(2,9):
                actual,cache=sdpa.forward_cached(ids[:,:2] if end==2 else ids[:,end-1:end],cache,attention_backend='sdpa')
                torch.testing.assert_close(actual[:,-1],manual.eval().forward_sequence(ids[:,:end])[:,-1],rtol=4e-6,atol=4e-6)

    def test_generation_overflow_matches_compact_reference_and_reports_rebuilds(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'; checkpoint(path)
            options=dict(prompt='a',max_new_tokens=10,temperature=0,seed=3,padding_protocol='compact_causal')
            reference=predict(path,options)
            cached=predict(path,{**options,'use_cache':True})
            self.assertEqual(cached['generated_ids'],reference['generated_ids'])
            for a,b in zip(cached['steps'],reference['steps']):
                torch.testing.assert_close(torch.tensor(a['distribution']),torch.tensor(b['distribution']),rtol=3e-6,atol=3e-6)
            self.assertGreater(cached['runtime']['cache']['decode_calls'],0)
            self.assertGreater(cached['runtime']['cache']['rebuilds'],0)
            self.assertEqual(cached['runtime']['padding_protocol'],'compact_causal')
            self.assertEqual(cached['observation']['sample']['input_ids'],[2,4])
            rope=next(row for row in cached['observation']['layers'] if row['kind']=='rope')
            self.assertEqual(rope['positions'],[0,1])
            with self.assertRaisesRegex(EducationError,'compact_causal'):
                predict(path,{**options,'padding_protocol':'fixed_left_padding','use_cache':True})

    def test_dynamic_int8_is_real_smaller_and_changes_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'; checkpoint(path)
            options=dict(prompt='a',max_new_tokens=1,temperature=0,padding_protocol='compact_causal')
            reference=predict(path,options)
            quantized=predict(path,{**options,'quantization':'dynamic_int8'})
            runtime=quantized['runtime']
            self.assertGreater(runtime['quantized_linear_count'],0)
            self.assertIn('torch.qint8',runtime['parameter_dtypes'])
            self.assertLess(runtime['parameter_bytes'],reference['runtime']['parameter_bytes'])
            self.assertNotEqual(reference['next_token_probabilities'],quantized['next_token_probabilities'])
            self.assertTrue(all(torch.isfinite(torch.tensor(quantized['next_token_probabilities']))))
            with self.assertRaisesRegex(EducationError,'float32'):
                predict(path,{**options,'quantization':'dynamic_int8','precision':'bfloat16'})

    def test_profile_has_measured_timings_same_context_differences_and_cpu_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'; checkpoint(path)
            result=profile_checkpoint(path,dict(prompt='a',max_new_tokens=3,seed=2,padding_protocol='compact_causal',
                repetitions=2,scenarios=[dict(name='cache',options=dict(use_cache=True)),dict(name='int8',options=dict(quantization='dynamic_int8'))]))
            self.assertEqual(result['environment']['device'],'cpu')
            self.assertEqual(result['temperature'],0)
            self.assertLess(result['scenarios'][0]['logit_max_abs_difference'],1e-5)
            self.assertTrue(result['scenarios'][0]['decoded_token_match'])
            self.assertGreater(result['scenarios'][1]['logit_max_abs_difference'],0)
            for row in [result['baseline']]+result['scenarios']:
                runtime=row['runtime']
                self.assertGreater(runtime['timings']['total_seconds'],0)
                self.assertGreater(runtime['timings']['prefill_seconds'],0)
                self.assertGreater(runtime['memory']['peak_bytes'],0)
                self.assertIn('lifetime',runtime['memory']['scope'])
                self.assertTrue(all(op['seconds']>=0 for op in runtime['operations']))
            self.assertEqual(len(result['scenarios'][0]['runs']),2)
            self.assertFalse(result['measurement_protocol']['timed_runs_instrumented'])
            self.assertEqual(result['baseline']['repetitions'],2)
            events=result['baseline']['runtime']['operator_profiler']['events']
            self.assertTrue(any(event['name'].startswith('aten::') for event in events))
            self.assertTrue(any(event['cpu_self_memory_bytes']>0 for event in events))
            self.assertTrue(all('operator_profiler' not in run for run in result['baseline']['runs']))
            json.dumps(result,allow_nan=False)

    def test_profile_preserves_supported_measurements_when_other_scenario_is_unsupported(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'; checkpoint(path)
            result=profile_checkpoint(path,dict(prompt='a',max_new_tokens=2,padding_protocol='compact_causal',
                scenarios=[dict(name='unsupported',options=dict(precision='bfloat16',quantization='dynamic_int8')),
                           dict(name='works',options=dict(attention_backend='sdpa'))]))
            self.assertEqual(result['scenarios'][0]['error']['code'],'unsupported_precision')
            self.assertIn('runtime',result['scenarios'][1])
            self.assertIn('runtime',result['baseline'])

    def test_precision_is_real_and_quantization_with_cache_sdpa_remains_finite(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'; checkpoint(path)
            options=dict(prompt='a',max_new_tokens=3,temperature=0,padding_protocol='compact_causal',use_cache=True,attention_backend='sdpa')
            for precision in ('float16','bfloat16'):
                result=predict(path,{**options,'precision':precision})
                self.assertIn('torch.'+precision,result['runtime']['parameter_dtypes'])
                layer=next(layer for layer in result['observation']['layers'] if layer['kind']=='linear')
                self.assertEqual(layer['dtype'],'torch.'+precision)
                self.assertGreater(result['runtime']['cache']['decode_calls'],0)
            quantized=predict(path,{**options,'quantization':'dynamic_int8'})
            self.assertGreater(quantized['runtime']['quantized_weight_bytes'],0)
            self.assertTrue(torch.isfinite(torch.tensor(quantized['next_token_probabilities'])).all())

    def test_cache_and_sdpa_reject_unsupported_graphs_and_mismatched_caches(self):
        from test_education_language import mlp_graph, transformer_graph
        model=LanguageGraph(mlp_graph()).eval()
        with self.assertRaisesRegex(EducationError,'Flatten'):
            model.forward_sequence(torch.ones((1,2),dtype=torch.long))
        with self.assertRaisesRegex(EducationError,'no recognizable'):
            model(torch.ones((1,4),dtype=torch.long),attention_backend='sdpa')
        graph=transformer_graph(heads=1,positions=False)
        model=LanguageGraph(graph).eval()
        ids=torch.tensor([[2,4,5,4]])
        with torch.no_grad():
            result,cache=model.forward_cached(ids[:,:2])
            result,cache=model.forward_cached(ids[:,2:3],cache)
            torch.testing.assert_close(result[:,-1],model.forward_sequence(ids[:,:3])[:,-1])
            self.assertTrue(all(len(item['shape'])==3 for item in model.cache_metadata(cache)['tensors']))
            with self.assertRaisesRegex(EducationError,'another model'):
                LanguageGraph(graph).eval().forward_cached(ids[:,:1],cache)
        malformed=copy.deepcopy(graph)
        mask=next(n for n in malformed['nodes'] if n['kind']=='causal_mask')
        weights=next(n for n in malformed['nodes'] if n['kind']=='softmax')
        source=next(e['source'] for e in malformed['edges'] if e['target']==mask['id'])
        malformed['nodes'].remove(mask)
        malformed['edges']=[e for e in malformed['edges'] if e['source']!=mask['id'] and e['target']!=mask['id']]
        malformed['edges'].append(dict(source=source,target=weights['id']))
        unmasked=LanguageGraph(malformed).eval()
        # Manual fixed-context computation stays available for unusual experiments.
        self.assertEqual(tuple(unmasked(ids).shape),(1,4,6))
        with self.assertRaises(EducationError): unmasked.forward_sequence(ids[:,:2])
        with self.assertRaises(EducationError): unmasked(ids,attention_backend='sdpa')


if __name__=='__main__': unittest.main()
