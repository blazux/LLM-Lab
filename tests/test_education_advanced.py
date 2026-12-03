"""Independent numerical references for the advanced educational graph operations."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from torch import nn
from torch.nn import functional as F

from education.advanced_ops import (TopKRouting, ExpertBank, CausalConv, NGramLookup,
    BlockIndexer, SelectedAttention, MultiTokenPrediction, delta_recurrence)
from education.engine import EducationError
from education.language_model import LanguageGraph, graph_spec
from education.language_inference import _load_model, predict
from education.optimizers import Muon, make_optimizer, orthogonalize
from education.speculation import greedy_speculate, speculate
from education.tokenizer import fit_tokenizer
from test_education_language import request


def graph(kind='moe', context=6, vocab=7):
    nodes = [dict(id='tokens', kind='tokens', params=dict(context_length=context)),
             dict(id='embedding', kind='embedding', params=dict(vocab_size=vocab, embedding_dim=4))]
    edges = [dict(source='tokens', target='embedding')]
    def add(id, kind, sources, **params):
        nodes.append(dict(id=id, kind=kind, params=params))
        for port, source in sources.items():
            edges.append(dict(source=source, target=id, targetHandle=port))
        return id
    stream = 'embedding'
    if kind == 'moe':
        add('router', 'router', dict(input=stream), in_features=4, experts=3)
        add('routing', 'top_k', dict(input='router'), top_k=2, aux_weight=.02, z_weight=.001)
        add('experts', 'expert_bank', dict(input=stream, routing='routing'), in_features=4, hidden_features=6, out_features=4, experts=3)
        stream = add('mixture', 'expert_mix', dict(experts='experts', weights='routing'))
    elif kind == 'conv':
        stream = add('conv', 'causal_conv', dict(input=stream), features=4, kernel_size=3)
    elif kind == 'ngram':
        ngram = add('lookup', 'ngram_lookup', dict(input='tokens'), vocab_size=vocab, embedding_dim=4, order=3, buckets=13)
        stream = add('ngram_sum', 'add', dict(a=stream, b=ngram))
    elif kind in {'delta', 'latent', 'selected'}:
        branches = {}
        if kind == 'latent':
            latent = add('latent', 'linear', dict(input=stream), in_features=4, out_features=2, bias=False)
        for role in ('q', 'k', 'v', 'beta', 'decay') if kind == 'delta' else ('q', 'k', 'v'):
            width = 2 if role in {'beta', 'decay'} else 4
            if kind == 'latent' and role in {'k', 'v'}:
                branches[role] = add(role+'-heads', 'latent_expand', dict(input=latent), in_features=2, out_features=4, heads=2)
            else:
                projection = add(role, 'linear', dict(input=stream), in_features=4, out_features=width, bias=False)
                branches[role] = add(role+'-heads', 'split_heads', dict(input=projection), heads=2)
        if kind == 'delta':
            mixed = add('delta', 'delta_rule', branches)
        elif kind == 'selected':
            branches['index'] = add('index', 'block_indexer', dict(input=stream), features=4, index_dim=2, block_size=2)
            mixed = add('selection', 'selected_attention', branches, block_size=2, top_k=1, index_loss_weight=.03)
        else:
            scores = add('scores', 'attention_scores', dict(q=branches['q'], k=branches['k']))
            mask = add('mask', 'causal_mask', dict(input=scores))
            weights = add('weights', 'softmax', dict(input=mask))
            mixed = add('attention', 'attention_mix', dict(weights=weights, v=branches['v']))
        stream = add('merged', 'merge_heads', dict(input=mixed))
    elif kind == 'mtp':
        stream = add('future', 'mtp', dict(input=stream), features=4, vocab_size=vocab, horizons=3, loss_weight=.2)
    add('logits', 'linear', dict(input=stream), in_features=4, out_features=vocab)
    return dict(nodes=nodes, edges=edges)


def composed_graph(chapter, context=6, vocab=7):
    """Synthetic, manually assembled graphs, also reusable by private API QA."""
    kind = {21: 'moe', 22: 'moe', 23: 'delta', 24: 'delta', 25: 'latent', 26: 'latent',
            29: 'ngram', 30: 'selected', 31: 'latent', 32: 'mtp', 33: 'latent'}.get(chapter, 'plain')
    value = graph(kind, context, vocab)
    edges, nodes = value['edges'], value['nodes']
    previous = next(e['source'] for e in edges if e['target'] == 'logits')
    def add(id, kind, sources, **params):
        nodes.append(dict(id=id, kind=kind, params=params))
        for port, source in sources.items():
            edges.append(dict(source=source, target=id, targetHandle=port))
        return id
    stream = previous
    if chapter == 22:
        shared = add('shared-up', 'linear', dict(input='embedding'), in_features=4, out_features=6)
        shared = add('shared-act', 'activation', dict(input=shared), name='silu')
        shared = add('shared-down', 'linear', dict(input=shared), in_features=6, out_features=4)
        stream = add('shared-add', 'add', dict(a=stream, b=shared))
    if chapter in {23, 24}:
        convolution = add('causal-conv', 'causal_conv', dict(input='embedding'), features=4, kernel_size=3)
        for edge in edges:
            if edge['source'] == 'embedding' and edge['target'] in {'q', 'k', 'v', 'beta', 'decay'}:
                edge['source'] = convolution
    if chapter in {24, 26}:
        q = add('second-q', 'linear', dict(input=stream), in_features=4, out_features=4)
        q = add('second-q-heads', 'split_heads', dict(input=q), heads=2)
        if chapter == 26:
            k, v = 'k-heads', 'v-heads'
        else:
            k = add('second-k', 'linear', dict(input=stream), in_features=4, out_features=4)
            k = add('second-k-heads', 'split_heads', dict(input=k), heads=2)
            v = add('second-v', 'linear', dict(input=stream), in_features=4, out_features=4)
            v = add('second-v-heads', 'split_heads', dict(input=v), heads=2)
        scores = add('second-scores', 'attention_scores', dict(q=q, k=k))
        mask = add('second-mask', 'causal_mask', dict(input=scores))
        weights = add('second-weights', 'softmax', dict(input=mask))
        mixture = add('second-mix', 'attention_mix', dict(weights=weights, v=v))
        mixture = add('second-merged', 'merge_heads', dict(input=mixture))
        stream = add('second-residual', 'add', dict(a=stream, b=mixture))
    if chapter == 27:
        for layer in range(2):
            identity = add(f'identity-{layer}', 'embedding', dict(input='tokens'), vocab_size=vocab, embedding_dim=4)
            gate = add(f'identity-gate-{layer}', 'linear', dict(input=stream), in_features=4, out_features=4)
            gate = add(f'identity-sigmoid-{layer}', 'activation', dict(input=gate), name='sigmoid')
            identity = add(f'identity-product-{layer}', 'multiply', dict(a=identity, b=gate))
            identity = add(f'identity-projection-{layer}', 'linear', dict(input=identity), in_features=4, out_features=4)
            stream = add(f'identity-injection-{layer}', 'add', dict(a=stream, b=identity))
    if chapter == 28:
        other = add('stream-two', 'linear', dict(input=stream), in_features=4, out_features=4)
        gate = add('read-gate', 'linear', dict(input=other), in_features=4, out_features=4)
        gate = add('read-sigmoid', 'activation', dict(input=gate), name='sigmoid')
        read = add('read', 'multiply', dict(a=stream, b=gate))
        updated = add('stream-two-write', 'add', dict(a=other, b=read))
        gate_back = add('write-gate', 'linear', dict(input=stream), in_features=4, out_features=4)
        gate_back = add('write-sigmoid', 'activation', dict(input=gate_back), name='sigmoid')
        feedback = add('feedback', 'multiply', dict(a=updated, b=gate_back))
        stream = add('stream-one-write', 'add', dict(a=stream, b=feedback))
        stream = add('collapse-streams', 'add', dict(a=stream, b=updated))
    for edge in edges:
        if edge['target'] == 'logits':
            edge['source'] = stream
    return value


class AdvancedNumericalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_selected_experts_match_independent_dense_reference_and_receive_gradients(self):
        x = torch.randn(2, 4, 3, dtype=torch.double, requires_grad=True)
        scores = torch.randn(2, 4, 3, dtype=torch.double, requires_grad=True)
        routing = TopKRouting(2, .1, .01)
        weights = routing(scores)
        bank = ExpertBank(3, 5, 2, 3).double()
        output = (bank(x, weights) * weights[..., None]).sum(-2)
        probabilities = scores.softmax(-1)
        selected = probabilities.argsort(-1, descending=True)[..., :2]
        reference = torch.zeros_like(output)
        for b in range(2):
            for t in range(4):
                denominator = probabilities[b, t, selected[b, t]].sum()
                for e in selected[b, t]:
                    reference[b, t] += bank.experts[e](x[b, t]) * probabilities[b, t, e] / denominator
        torch.testing.assert_close(output, reference, rtol=1e-12, atol=1e-12)
        penalty = routing.auxiliary_loss(torch.zeros(2, 4, dtype=torch.long))
        (output.square().mean() + penalty).backward()
        self.assertGreater(float(scores.grad.norm()), 0)
        self.assertGreater(float(x.grad.norm()), 0)
        self.assertEqual(bank.observations['executed_assignments'], 16)
        self.assertEqual(sum(routing.observations['selected_counts']), 16)

    def test_causal_convolution_matches_scalar_reference_and_incremental_state(self):
        module = CausalConv(2, 3, 2, True).double()
        x = torch.randn(1, 5, 2, dtype=torch.double, requires_grad=True)
        actual = module(x)
        expected = torch.zeros_like(actual)
        for t in range(5):
            for feature in range(2):
                expected[0, t, feature] = module.conv.bias[feature]
                for tap in range(3):
                    source = t - 2 + tap
                    if source >= 0:
                        expected[0, t, feature] += x[0, source, feature] * module.conv.weight[feature, 0, tap]
        torch.testing.assert_close(actual, expected)
        first, state = module.forward_chunk(x[:, :2])
        rest, state = module.forward_chunk(x[:, 2:], state)
        torch.testing.assert_close(torch.cat((first, rest), 1), expected)
        actual[:, 1].sum().backward()
        self.assertEqual(float(x.grad[:, 2:].abs().sum()), 0)
        self.assertEqual(list(state.shape), [1, 2, 2])

    def test_delta_rule_matches_scalar_matrix_updates_and_chunking(self):
        q, k, v = (torch.randn(1, 2, 4, 3, dtype=torch.double, requires_grad=True) for _ in range(3))
        beta, decay = (torch.randn(1, 2, 4, 1, dtype=torch.double, requires_grad=True) for _ in range(2))
        actual, state = delta_recurrence(q, k, v, beta, decay)
        expected = torch.zeros_like(actual)
        for h in range(2):
            memory = torch.zeros(3, 3, dtype=torch.double)
            for t in range(4):
                query = q[0, h, t] / q[0, h, t].norm().clamp_min(1e-6)
                key = k[0, h, t] / k[0, h, t].norm().clamp_min(1e-6)
                memory = memory * decay[0, h, t].sigmoid()
                error = (v[0, h, t] - key @ memory) * beta[0, h, t].sigmoid()
                memory = memory + torch.outer(key, error)
                expected[0, h, t] = query @ memory
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        left, carried = delta_recurrence(q[:, :, :2], k[:, :, :2], v[:, :, :2], beta[:, :, :2], decay[:, :, :2])
        right, carried = delta_recurrence(q[:, :, 2:], k[:, :, 2:], v[:, :, 2:], beta[:, :, 2:], decay[:, :, 2:], carried)
        torch.testing.assert_close(torch.cat((left, right), -2), actual, rtol=0, atol=0)
        torch.testing.assert_close(carried, state, rtol=0, atol=0)
        actual[:, :, :2].square().sum().backward()
        for tensor in (q, k, v, beta, decay):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertEqual(float(tensor.grad[:, :, 2:].abs().sum()), 0)

    def test_ngram_buckets_are_causal_and_chunk_equivalent(self):
        module = NGramLookup(9, 3, 3, 19)
        ids = torch.tensor([[2, 4, 5, 4, 6]])
        output = module(ids)
        expected = []
        padded = [-1, -1] + ids[0].tolist()
        for t in range(5):
            value = 0
            for token in padded[t:t+3]:
                value = (value * 10 + token + 1) % 19
            expected.append(value)
        torch.testing.assert_close(output, module.table(torch.tensor([expected])))
        a, history = module.forward_chunk(ids[:, :2])
        b, _ = module.forward_chunk(ids[:, 2:], history)
        torch.testing.assert_close(torch.cat((a, b), 1), output, rtol=0, atol=0)
        self.assertEqual(float(module.table.weight.grad.norm()) if module.table.weight.grad is not None else 0, 0)
        output.sum().backward()
        self.assertGreater(float(module.table.weight.grad.abs().sum()), 0)

    def test_indexer_and_selected_keys_match_reference_without_future_leak(self):
        x = torch.randn(1, 6, 4, requires_grad=True)
        indexer = BlockIndexer(4, 3, 2)
        index = indexer(x)
        q, k, v = (torch.randn(1, 2, 6, 3, requires_grad=True) for _ in range(3))
        module = SelectedAttention(2, 1, .1)
        actual = module(q, k, v, index)
        rows = []
        for t in range(6):
            chosen = {int(index[0, t, :t//2+1].argmax()), t//2}
            keys = [j for j in range(t+1) if j//2 in chosen]
            score = q[0, :, t:t+1] @ k[0, :, keys].transpose(-1, -2) / 3**.5
            rows.append((score.softmax(-1) @ v[0, :, keys]).squeeze(1))
        torch.testing.assert_close(actual[0], torch.stack(rows, 1))
        changed = x.detach().clone(); changed[:, 3:] += 100
        torch.testing.assert_close(index[:, :3], indexer(changed)[:, :3])
        penalty = module.auxiliary_loss(torch.zeros(1, 6, dtype=torch.long))
        (actual.square().mean()+penalty).backward()
        self.assertGreater(float(indexer.q.weight.grad.norm()), 0)
        self.assertTrue(torch.isfinite(indexer.k.weight.grad).all())
        self.assertLessEqual(module.observations['executed_query_key_pairs'], 42)

    def test_mtp_auxiliary_targets_shift_and_main_stream_unchanged(self):
        module = MultiTokenPrediction(4, 7, 3, .25)
        x = torch.randn(2, 5, 4, requires_grad=True)
        targets = torch.tensor([[1, 2, 3, 4, -100], [2, 3, 4, 5, 6]])
        self.assertIs(module(x), x)
        expected = .25 * torch.stack([F.cross_entropy(module.logits[0][:, :-1].reshape(-1, 7), targets[:, 1:].reshape(-1)),
                                     F.cross_entropy(module.logits[1][:, :-2].reshape(-1, 7), targets[:, 2:].reshape(-1))]).mean()
        actual = module.auxiliary_loss(targets)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        for head in module.heads:
            self.assertGreater(float(head.weight.grad.norm()), 0)
        self.assertEqual(module.observations['losses'][0]['horizon'], 2)

    def test_graphs_causality_gradients_parameter_counts_and_persistence(self):
        for kind in ('moe', 'conv', 'delta', 'latent', 'ngram', 'selected', 'mtp'):
            with self.subTest(kind=kind):
                model = LanguageGraph(graph(kind))
                ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
                logits, captures = model(ids, capture=True)
                self.assertEqual(list(logits.shape), [1, 6, 7])
                self.assertEqual(sum(p.numel() for p in model.parameters()), model.spec['parameter_count'])
                objective = logits.square().mean() + model.auxiliary_loss(ids)
                objective.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                self.assertTrue(all(p.grad is not None for p in model.parameters()))
                model.eval()
                before = model(ids)
                changed = ids.clone(); changed[:, 3:] = 0
                torch.testing.assert_close(before[:, :3], model(changed)[:, :3])
                rebuilt = _load_model(dict(graph=graph(kind), model_state=model.state_dict()))
                rebuilt.eval()
                torch.testing.assert_close(before, rebuilt(ids), rtol=0, atol=0)
                self.assertEqual(len(captures), len(model.spec['operations']))

    def test_incremental_caches_equal_full_sequence_and_latent_is_stored_once(self):
        for kind in ('moe', 'conv', 'delta', 'latent', 'ngram', 'mtp'):
            with self.subTest(kind=kind):
                model = LanguageGraph(graph(kind)).eval()
                ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
                with torch.inference_mode():
                    expected = model(ids)
                    first, cache = model.forward_cached(ids[:, :2])
                    outputs = [first]
                    for t in range(2, 6):
                        value, cache = model.forward_cached(ids[:, t:t+1], cache)
                        outputs.append(value)
                    torch.testing.assert_close(torch.cat(outputs, 1), expected, atol=2e-6, rtol=2e-6)
                if kind == 'latent':
                    self.assertEqual(set(cache['tensors']), {'latent:latent'})
                    self.assertEqual(list(cache['tensors']['latent:latent'].shape), [1, 6, 2])
                    self.assertEqual(model.cache_metadata(cache)['actual_bytes'], 1*6*2*4)
        with self.assertRaisesRegex(EducationError, 'Disable caching'):
            LanguageGraph(graph('selected')).eval().forward_cached(torch.tensor([[1]]))

    def test_composed_hybrid_shared_kv_identity_and_residual_streams(self):
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        for chapter in (22, 23, 24, 26, 27, 28):
            with self.subTest(chapter=chapter):
                model = LanguageGraph(composed_graph(chapter)).eval()
                output = model(ids)
                changed = ids.clone(); changed[:, 3:] = 0
                torch.testing.assert_close(output[:, :3], model(changed)[:, :3])
                output.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                with torch.inference_mode():
                    initial, cache = model.forward_cached(ids[:, :3])
                    final, cache = model.forward_cached(ids[:, 3:], cache)
                    torch.testing.assert_close(torch.cat((initial, final), 1), output, atol=2e-6, rtol=2e-6)
                if chapter == 26:
                    # Two attention layers reuse the same producer; no per-consumer copies.
                    self.assertEqual(set(cache['tensors']), {'latent:latent'})
                    self.assertEqual(model.cache_metadata(cache)['actual_bytes'], 48)
                if chapter == 27:
                    self.assertNotEqual(model.module_for('identity-0').weight.data_ptr(), model.module_for('identity-1').weight.data_ptr())

    def test_shape_errors_precede_parameter_allocations(self):
        value = graph('moe')
        next(n for n in value['nodes'] if n['id'] == 'routing')['params']['top_k'] = 4
        with self.assertRaises(EducationError):
            graph_spec(value)
        value = graph('delta')
        next(n for n in value['nodes'] if n['id'] == 'beta')['params']['out_features'] = 4
        with self.assertRaises(EducationError):
            graph_spec(value)

    def test_real_training_updates_auxiliary_heads_routing_and_indexer(self):
        from education.language_training import run_training, load_checkpoint
        for kind in ('moe', 'conv', 'delta', 'latent', 'ngram', 'selected', 'mtp'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                value = request(graph=graph(kind, context=4, vocab=6), epochs=1)
                value['training'].update(batch_size=4, max_steps=2, learning_rate=.01,
                                         optimizer='muon' if kind == 'conv' else 'adamw')
                torch.manual_seed(42)
                initial = LanguageGraph(value['graph']).state_dict()
                events = []
                result = run_training(value, Path(folder), events.append, lambda: False)
                saved = load_checkpoint(Path(folder)/'checkpoint.pt')
                self.assertEqual(result['step'], 2)
                self.assertTrue(any(not torch.equal(tensor, saved['model_state'][name]) for name, tensor in initial.items()))
                if kind in {'moe', 'selected', 'mtp'}:
                    curves = [e for e in events if e['type'] == 'metric' and e.get('phase') == 'training']
                    self.assertTrue(any(e.get('auxiliary_loss', 0) > 0 for e in curves))
                predictions = predict(Path(folder)/'checkpoint.pt', dict(prompt='a', max_new_tokens=3,
                    temperature=0, padding_protocol='compact_causal', use_cache=kind != 'selected'))
                self.assertTrue(predictions['generated_ids'])


class MuonAndSpeculationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_muon_matrix_reference_vector_adamw_and_exact_resume(self):
        matrix = nn.Parameter(torch.randn(3, 2, dtype=torch.double))
        bias = nn.Parameter(torch.randn(3, dtype=torch.double))
        optimizer = Muon([matrix, bias], lr=.01, weight_decay=.1, momentum=.8, ns_steps=3, betas=(.7, .9))
        old_matrix, old_bias = matrix.detach().clone(), bias.detach().clone()
        matrix.grad, bias.grad = torch.randn_like(matrix), torch.randn_like(bias)
        direction = matrix.grad * 1.8
        # Independent implementation of the stated polynomial and aspect scale.
        work = direction.T / (direction.norm()+1e-7)
        for _ in range(3):
            gram = work @ work.T
            work = 3.4445*work - 4.7750*gram@work + 2.0315*gram@gram@work
        expected_matrix = old_matrix*.999 - .01*(3/2)**.5*work.T
        expected_bias = old_bias*.999 - .01*bias.grad/(bias.grad.abs()+1e-8)
        optimizer.step()
        torch.testing.assert_close(matrix, expected_matrix, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(bias, expected_bias, rtol=1e-12, atol=1e-12)
        clone_matrix, clone_bias = nn.Parameter(matrix.detach().clone()), nn.Parameter(bias.detach().clone())
        clone = Muon([clone_matrix, clone_bias])
        clone.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        for original, duplicate in ((matrix, clone_matrix), (bias, clone_bias)):
            original.grad = torch.randn_like(original)
            duplicate.grad = original.grad.clone()
        optimizer.step(); clone.step()
        torch.testing.assert_close(matrix, clone_matrix, rtol=0, atol=0)
        torch.testing.assert_close(bias, clone_bias, rtol=0, atol=0)
        model = nn.Linear(3, 3)
        selected = make_optimizer(model, dict(optimizer='muon', learning_rate=.02, weight_decay=0,
            muon_momentum=.6, muon_nesterov=False, muon_ns_steps=2))
        self.assertEqual(selected.param_groups[0]['momentum'], .6)
        self.assertFalse(selected.param_groups[0]['nesterov'])

    def test_speculation_accept_reject_and_context_overflow_exactly_match_target(self):
        target = LanguageGraph(graph('latent', context=12)).eval()
        draft = copy.deepcopy(target).eval()
        for different in (False, True):
            if different:
                with torch.no_grad():
                    draft.module_for('logits').weight.zero_()
                    draft.module_for('logits').bias.fill_(-20)
                    draft.module_for('logits').bias[0] = 20
            counters = {}
            result = greedy_speculate(target, draft, [2, 4], 18, draft_tokens=3, eos_id=-1)
            ids, expected = [2, 4], []
            with torch.inference_mode():
                for _ in range(18):
                    logits = target.forward_sequence(torch.tensor([ids[-12:]]))
                    token = int(logits[0, -1].argmax())
                    ids.append(token); expected.append(token)
            self.assertEqual(result['generated_ids'], expected)
            self.assertGreater(result['batched_verification_rounds'], 0)
            self.assertGreater(result['sequential_verification_rounds'], 0)
            self.assertEqual(result['proposed'], result['accepted']+result['rejected']+result['discarded'])
            self.assertGreater(result['rejected'] if different else result['accepted'], 0)

    def test_speculation_checkpoint_loader_and_tokenizer_mismatch(self):
        tokenizer = fit_tokenizer(['abc'], dict(type='character'))
        model = LanguageGraph(graph('mtp', context=6, vocab=tokenizer['vocab_size'])).eval()
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder)/'a.pt', Path(folder)/'b.pt']
            saved = dict(schema_version=2, family='language', graph=model.graph, tokenizer=tokenizer, model_state=model.state_dict())
            for path in paths:
                torch.save(saved, path)
            result = speculate(*paths, dict(prompt='a', max_new_tokens=8, draft_tokens=3))
            self.assertTrue(result['exactness']['passed'])
            self.assertGreater(result['target_forward_calls'], 0)
            self.assertEqual(result['reference']['reference_forward_calls'], len(result['generated_ids']))
            changed = copy.deepcopy(saved); changed['tokenizer']['vocab'][4:6] = changed['tokenizer']['vocab'][4:6][::-1]
            torch.save(changed, paths[1])
            with self.assertRaisesRegex(EducationError, 'same tokenizer'):
                speculate(*paths, dict(prompt='a', max_new_tokens=1))

    def test_inference_observations_keep_initial_prompt_routing_metadata(self):
        tokenizer = fit_tokenizer(['abc'], dict(type='character'))
        model = LanguageGraph(graph('moe', context=6, vocab=tokenizer['vocab_size'])).eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'model.pt'
            torch.save(dict(schema_version=2, family='language', graph=model.graph,
                            tokenizer=tokenizer, model_state=model.state_dict()), path)
            result = predict(path, dict(prompt='a', max_new_tokens=5, temperature=0,
                                        padding_protocol='compact_causal', use_cache=True))
        layer = next(row for row in result['observation']['layers'] if row['node_id'] == 'routing')
        self.assertEqual(layer['activation_shape'][1], 2)
        self.assertEqual(layer['advanced']['routed_tokens'], 2)
        self.assertEqual(sum(layer['advanced']['selected_counts']), 4)


if __name__ == '__main__':
    unittest.main()
