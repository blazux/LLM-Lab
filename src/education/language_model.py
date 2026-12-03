"""A tensor graph whose attention, residual and normalization operations stay explicit."""
from __future__ import annotations

import copy
import math
import time
import torch
from torch import nn
from torch.nn import functional as F

from .engine import EducationError, _int, _float, _required
from .advanced_ops import (TopKRouting, ExpertBank, CausalConv, DeltaRule, LatentExpand,
                           NGramLookup, BlockIndexer, SelectedAttention, MultiTokenPrediction)


PORTS = {'add': ('a', 'b'), 'multiply': ('a', 'b'), 'attention_scores': ('q', 'k'), 'attention_mix': ('weights', 'v')}
PORTS.update(expert_bank=('input', 'routing'), expert_mix=('experts', 'weights'),
             delta_rule=('q', 'k', 'v', 'beta', 'decay'), selected_attention=('q', 'k', 'v', 'index'))
KINDS = {'tokens', 'one_hot', 'embedding', 'positions', 'flatten', 'last_token',
         'linear', 'activation', 'dropout', 'layer_norm', 'add', 'split_heads',
         'merge_heads', 'attention_scores', 'causal_mask', 'softmax', 'attention_mix',
         'rms_norm', 'multiply', 'rope', 'repeat_kv'}
KINDS.update({'router', 'top_k', 'expert_bank', 'expert_mix', 'causal_conv', 'delta_rule',
              'latent_expand', 'ngram_lookup', 'block_indexer', 'selected_attention', 'mtp'})


class RMSNorm(nn.Module):
    """Learned scale and a float32 reduction, without centering or a bias."""
    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.eps = eps

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight


def rotary_positions(x, rotary_dim=None, base=10000., offset=0):
    """Rotate adjacent feature pairs; positions are always the penultimate axis."""
    width = x.shape[-1] if rotary_dim is None else rotary_dim
    frequencies = base ** (-torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width)
    angles = torch.arange(offset, offset + x.shape[-2], device=x.device, dtype=torch.float32)[:, None] * frequencies
    cosine, sine = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    first, second = x[..., :width:2], x[..., 1:width:2]
    rotated = torch.stack((first * cosine - second * sine, first * sine + second * cosine), -1).flatten(-2)
    return torch.cat((rotated, x[..., width:]), -1)


def attention_allowed(query_length, key_length, *, device=None, query_offset=0,
                      key_offset=0, window_size=None, block_size=None):
    """A block is floor(position / block_size); only keys in the query's block are accessible."""
    query = torch.arange(query_offset, query_offset + query_length, device=device)[:, None]
    key = torch.arange(key_offset, key_offset + key_length, device=device)[None, :]
    allowed = key <= query
    if window_size is not None:
        allowed = allowed & (key > query - window_size)
    if block_size is not None:
        allowed = allowed & (key.div(block_size, rounding_mode='floor') == query.div(block_size, rounding_mode='floor'))
    return allowed


def _fail(message, node, code='dimension_mismatch'):
    raise EducationError(message, code, node['id'])


def graph_spec(graph):
    """Infer shapes without allocating parameters. None denotes the batch dimension."""
    nodes, edges = graph.get('nodes', []), graph.get('edges', [])
    if not nodes:
        raise EducationError('The graph is empty. Add a token input and connect your operations.', 'empty_graph')
    by_id = {}
    for node in nodes:
        id = node.get('id')
        if not isinstance(id, str) or not id or id in by_id:
            raise EducationError('Each node needs a distinct nonempty id.', 'graph_error', id)
        if node.get('kind') not in KINDS:
            _fail(f'Unknown language operation: {node.get("kind")}.', node, 'graph_error')
        by_id[id] = node
    inputs = [node for node in nodes if node['kind'] == 'tokens']
    if len(inputs) != 1:
        raise EducationError('Use exactly one token input.', 'graph_error')
    incoming, outgoing = {id: {} for id in by_id}, {id: [] for id in by_id}
    for edge in edges:
        source, target = edge.get('source'), edge.get('target')
        if source not in by_id or target not in by_id:
            raise EducationError('A connection references a missing node.', 'graph_error', target)
        node = by_id[target]
        ports = PORTS.get(node['kind'], ('input',))
        handle = edge.get('targetHandle') or (ports[0] if len(ports) == 1 else None)
        if handle in {'in', 'x'} and len(ports) == 1:
            handle = 'input'
        if handle not in ports or handle in incoming[target]:
            _fail(f'Connect each input port once: {", ".join(ports)}.', node, 'graph_error')
        incoming[target][handle] = source
        outgoing[source].append(target)
    root = inputs[0]
    if incoming[root['id']]:
        _fail('A token input cannot receive connections.', root, 'graph_error')
    for node in nodes:
        if node is not root and set(incoming[node['id']]) != set(PORTS.get(node['kind'], ('input',))):
            _fail('Every required input port must be connected.', node, 'graph_error')
    # Sorting ready nodes gives stable parameter order independently of visual placement.
    degree = {id: len(value) for id, value in incoming.items()}
    ready = sorted(id for id, count in degree.items() if not count)
    ordered = []
    while ready:
        id = ready.pop(0)
        ordered.append(by_id[id])
        for target in outgoing[id]:
            degree[target] -= 1
            if degree[target] == 0:
                ready.append(target)
                ready.sort()
    if len(ordered) != len(nodes):
        raise EducationError('The graph contains a cycle.', 'graph_error')
    terminals = [id for id, targets in outgoing.items() if not targets]
    if len(terminals) != 1 or terminals[0] == root['id']:
        raise EducationError('Connect all branches to one final logits output.', 'graph_error')
    context = _int(_required(root.get('params', {}), 'context_length'), 'context_length', node_id=root['id'])
    shapes, dtypes, operations, total = {}, {}, [], 0
    for node in ordered:
        id, kind, params = node['id'], node['kind'], node.get('params', {})
        ports = incoming[id]
        values = {key: shapes[source] for key, source in ports.items()}
        types = {key: dtypes[source] for key, source in ports.items()}
        x = values.get('input')
        parameters = 0
        resolved = {}
        dtype = 'float'
        if kind == 'tokens':
            shape, dtype = (None, context), 'int'
            resolved['context_length'] = context
        elif kind == 'positions':
            if types['input'] != 'int' or len(x) != 2:
                _fail('Position IDs require a batch of token IDs.', node)
            shape, dtype = x, 'int'
        elif kind in {'embedding', 'one_hot'}:
            if types['input'] != 'int':
                _fail('Embedding and one-hot operations receive integer IDs.', node)
            vocab = _int(_required(params, 'vocab_size'), 'vocab_size', node_id=id)
            resolved['vocab_size'] = vocab
            width = vocab
            if kind == 'embedding':
                width = _int(_required(params, 'embedding_dim'), 'embedding_dim', node_id=id)
                resolved['embedding_dim'] = width
                parameters = vocab * width
            shape = (*x, width)
        elif kind in {'router', 'latent_expand'}:
            before = _int(_required(params, 'in_features'), 'in_features', node_id=id)
            after_name = 'experts' if kind == 'router' else 'out_features'
            after = _int(_required(params, after_name), after_name, node_id=id)
            bias = params.get('bias', False)
            if types['input'] != 'float' or len(x) != 3 or x[-1] != before or not isinstance(bias, bool):
                _fail('Projection needs [batch, positions, in_features] and a boolean bias.', node)
            resolved.update(in_features=before, **{after_name: after}, bias=bias)
            shape = (*x[:-1], after)
            if kind == 'latent_expand':
                heads = _int(_required(params, 'heads'), 'heads', node_id=id)
                if after % heads:
                    _fail('Latent expansion output features must be divisible by heads.', node)
                resolved['heads'] = heads
                shape = (None, heads, x[1], after // heads)
            parameters = before * after + (after if bias else 0)
        elif kind == 'top_k':
            top_k = _int(_required(params, 'top_k'), 'top_k', node_id=id)
            if types['input'] != 'float' or len(x) != 3 or top_k > x[-1]:
                _fail('Top-k routing needs [batch, positions, experts] and top_k <= experts.', node)
            resolved.update(top_k=top_k, aux_weight=_float(params.get('aux_weight', 0), 'aux_weight', 0),
                            z_weight=_float(params.get('z_weight', 0), 'z_weight', 0))
            shape = x
        elif kind == 'expert_bank':
            before = _int(_required(params, 'in_features'), 'in_features', node_id=id)
            hidden = _int(_required(params, 'hidden_features'), 'hidden_features', node_id=id)
            after = _int(_required(params, 'out_features'), 'out_features', node_id=id)
            experts = _int(_required(params, 'experts'), 'experts', node_id=id)
            activation = params.get('activation', 'silu')
            routing = values['routing']
            if types['input'] != 'float' or types['routing'] != 'float' or len(x) != 3 or x[-1] != before or routing != (*x[:-1], experts):
                _fail('Expert bank needs representations [B,T,in_features] and routing [B,T,experts].', node)
            if activation not in {'silu', 'gelu', 'relu'}:
                _fail('Expert activation must be silu, gelu or relu.', node, 'configuration_error')
            resolved.update(in_features=before, hidden_features=hidden, out_features=after, experts=experts, activation=activation)
            shape, parameters = (*x[:-1], experts, after), experts * (before*hidden + hidden + hidden*after + after)
        elif kind == 'expert_mix':
            bank, weights = values['experts'], values['weights']
            if len(bank) != 4 or weights != bank[:-1] or any(t != 'float' for t in types.values()):
                _fail('Expert mixture needs [B,T,E,D] expert outputs and [B,T,E] weights.', node)
            shape = (*bank[:-2], bank[-1])
        elif kind == 'causal_conv':
            features = _int(_required(params, 'features'), 'features', node_id=id)
            kernel = _int(_required(params, 'kernel_size'), 'kernel_size', node_id=id)
            groups = _int(params.get('groups', features), 'groups', node_id=id)
            bias = params.get('bias', True)
            if types['input'] != 'float' or len(x) != 3 or x[-1] != features or features % groups or not isinstance(bias, bool):
                _fail('Causal convolution needs [B,T,features], groups dividing features, and a boolean bias.', node)
            resolved.update(features=features, kernel_size=kernel, groups=groups, bias=bias)
            shape, parameters = x, features * (features // groups) * kernel + (features if bias else 0)
        elif kind == 'delta_rule':
            q, k, v = values['q'], values['k'], values['v']
            if len(q) != 4 or k != q or len(v) != 4 or v[:-1] != q[:-1] or values['beta'] != (*q[:-1], 1) or values['decay'] != (*q[:-1], 1) or any(t != 'float' for t in types.values()):
                _fail('Delta rule needs Q/K [B,H,T,K], V [B,H,T,V], and beta/decay logits [B,H,T,1].', node)
            shape = v
        elif kind == 'ngram_lookup':
            vocab = _int(_required(params, 'vocab_size'), 'vocab_size', node_id=id)
            width = _int(_required(params, 'embedding_dim'), 'embedding_dim', node_id=id)
            order = _int(_required(params, 'order'), 'order', node_id=id)
            buckets = _int(_required(params, 'buckets'), 'buckets', node_id=id)
            if types['input'] != 'int' or len(x) != 2:
                _fail('N-gram lookup needs token IDs [B,T].', node)
            resolved.update(vocab_size=vocab, embedding_dim=width, order=order, buckets=buckets)
            shape, parameters = (*x, width), buckets * width
        elif kind == 'block_indexer':
            features = _int(_required(params, 'features'), 'features', node_id=id)
            dim = _int(_required(params, 'index_dim'), 'index_dim', node_id=id)
            block = _int(_required(params, 'block_size'), 'block_size', node_id=id)
            if types['input'] != 'float' or len(x) != 3 or x[-1] != features:
                _fail('Block indexer needs [B,T,features].', node)
            resolved.update(features=features, index_dim=dim, block_size=block)
            shape, parameters = (*x[:-1], math.ceil(x[1] / block)), 2 * features * dim
        elif kind == 'selected_attention':
            q, k, v, index = (values[name] for name in ('q', 'k', 'v', 'index'))
            block = _int(_required(params, 'block_size'), 'block_size', node_id=id)
            top_k = _int(_required(params, 'top_k'), 'top_k', node_id=id)
            if len(q) != 4 or k != q or len(v) != 4 or v[:-1] != q[:-1] or index != (q[0], q[2], math.ceil(q[2] / block)) or any(t != 'float' for t in types.values()):
                _fail('Selected attention needs Q/K/V [B,H,T,D] and block-index scores [B,T,ceil(T/block_size)].', node)
            resolved.update(block_size=block, top_k=top_k, index_loss_weight=_float(params.get('index_loss_weight', 0), 'index_loss_weight', 0))
            shape = v
        elif kind == 'mtp':
            features = _int(_required(params, 'features'), 'features', node_id=id)
            vocab = _int(_required(params, 'vocab_size'), 'vocab_size', node_id=id)
            horizons = _int(_required(params, 'horizons'), 'horizons', 2, node_id=id)
            weight = _float(_required(params, 'loss_weight'), 'loss_weight', 0)
            if types['input'] != 'float' or len(x) != 3 or x[-1] != features:
                _fail('MTP needs sequential hidden representations [B,T,features].', node)
            resolved.update(features=features, vocab_size=vocab, horizons=horizons, loss_weight=weight)
            shape, parameters = x, (horizons-1) * (features*vocab + vocab)
        elif kind == 'flatten':
            if types['input'] != 'float' or len(x) < 3:
                _fail('Flatten requires token representations with a feature dimension.', node)
            shape = (None, math.prod(x[1:]))
        elif kind == 'last_token':
            if len(x) != 3 or types['input'] != 'float':
                _fail('Last-token selection requires [batch, positions, features].', node)
            shape = (None, x[-1])
        elif kind == 'linear':
            before = _int(_required(params, 'in_features'), 'in_features', node_id=id)
            after = _int(_required(params, 'out_features'), 'out_features', node_id=id)
            bias = params.get('bias', True)
            if types['input'] != 'float' or x[-1] != before:
                _fail(f'Linear expects {before} input features; it receives {x[-1]}.', node)
            if not isinstance(bias, bool):
                _fail('Bias must be true or false.', node, 'configuration_error')
            shape, parameters = (*x[:-1], after), before * after + (after if bias else 0)
            resolved.update(in_features=before, out_features=after, bias=bias)
        elif kind in {'activation', 'dropout', 'layer_norm', 'rms_norm'}:
            if types['input'] != 'float':
                _fail('This operation requires floating-point representations.', node)
            shape = x
            if kind == 'activation':
                name = _required(params, 'name')
                if name not in {'relu', 'gelu', 'tanh', 'sigmoid', 'silu'}:
                    _fail('Choose relu, gelu, tanh, sigmoid or silu.', node, 'configuration_error')
                resolved['name'] = name
            elif kind == 'dropout':
                resolved['p'] = _float(_required(params, 'p'), 'dropout p', 0, 1)
            else:
                features = _int(_required(params, 'features'), 'features', node_id=id)
                eps = _float(params.get('eps', 1e-6 if kind == 'rms_norm' else 1e-5), 'normalization epsilon', 0)
                if features != x[-1] or eps <= 0:
                    _fail('Normalization features must match the final dimension and epsilon must be positive.', node)
                resolved.update(features=features, eps=eps)
                parameters = features if kind == 'rms_norm' else 2 * features
        elif kind in {'add', 'multiply'}:
            if values['a'] != values['b'] or types['a'] != 'float' or types['b'] != 'float':
                _fail('Add and multiply require two equal floating-point shapes.', node)
            shape = values['a']
        elif kind == 'rope':
            if types['input'] != 'float' or len(x) not in {3, 4}:
                _fail('RoPE needs [batch, positions, features] or [batch, heads, positions, head_features].', node)
            width = _int(params.get('rotary_dim', x[-1]), 'rotary_dim', node_id=id)
            base = _float(params.get('base', 10000), 'RoPE base', 0)
            if width > x[-1] or width % 2 or base <= 0:
                _fail('RoPE rotary_dim must be even and at most the head width; base must be positive.', node)
            resolved.update(rotary_dim=width, base=base)
            shape = x
        elif kind == 'repeat_kv':
            if types['input'] != 'float' or len(x) != 4:
                _fail('Repeat KV needs [batch, kv_heads, positions, head_features].', node)
            repeats = _int(_required(params, 'repeats'), 'repeats', node_id=id)
            resolved['repeats'] = repeats
            shape = (x[0], x[1] * repeats, x[2], x[3])
        elif kind == 'split_heads':
            heads = _int(_required(params, 'heads'), 'heads', node_id=id)
            if types['input'] != 'float' or len(x) != 3 or x[-1] % heads:
                _fail('Split-heads needs [batch, positions, features] with features divisible by heads.', node)
            shape = (None, heads, x[1], x[2] // heads)
            resolved['heads'] = heads
        elif kind == 'merge_heads':
            if types['input'] != 'float' or len(x) != 4:
                _fail('Merge-heads requires [batch, heads, positions, head_features].', node)
            shape = (None, x[2], x[1] * x[3])
        elif kind == 'attention_scores':
            q, k = values['q'], values['k']
            if len(q) not in {3, 4} or len(q) != len(k) or q[:-2] != k[:-2] or q[-1] != k[-1] or any(value != 'float' for value in types.values()):
                _fail('Q and K need matching batch/head dimensions and head feature width.', node)
            shape = (*q[:-1], k[-2])
        elif kind == 'causal_mask':
            if types['input'] != 'float' or len(x) not in {3, 4} or x[-1] != x[-2]:
                _fail('A causal mask requires square attention scores.', node)
            shape = x
            for name in ('window_size', 'block_size'):
                if params.get(name) is not None:
                    resolved[name] = _int(params[name], name, node_id=id)
        elif kind == 'softmax':
            if types['input'] != 'float':
                _fail('Softmax requires floating-point scores.', node)
            shape = x
        elif kind == 'attention_mix':
            weights, v = values['weights'], values['v']
            if len(weights) not in {3, 4} or len(weights) != len(v) or weights[:-2] != v[:-2] or weights[-1] != v[-2] or any(value != 'float' for value in types.values()):
                _fail('Attention weights and V must agree on batch, heads and key positions.', node)
            shape = (*weights[:-1], v[-1])
        shapes[id], dtypes[id] = shape, dtype
        operations.append(dict(id=id, kind=kind, params=resolved, inputs=ports,
                               shape=list(shape), dtype=dtype, parameter_count=parameters))
        total += parameters
    output = terminals[0]
    if len(shapes[output]) not in {2, 3} or dtypes[output] != 'float':
        raise EducationError('The final node must output [batch, vocabulary] or [batch, positions, vocabulary] logits.', 'dimension_mismatch', output)
    for operation in operations:
        if operation['kind'] == 'mtp' and (len(shapes[output]) != 3 or operation['params']['vocab_size'] != shapes[output][-1]):
            raise EducationError('MTP requires sequence logits and the same vocabulary size as the primary output.', 'dimension_mismatch', operation['id'])
    warnings = []
    for operation in operations:
        if operation['kind'] == 'attention_mix':
            weights = by_id[incoming[operation['id']]['weights']]
            source = incoming[weights['id']].get('input')
            if weights['kind'] != 'softmax' or source is None or by_id[source]['kind'] != 'causal_mask':
                warnings.append(dict(code='unmasked_attention', node_id=operation['id'],
                    message='This attention mixture does not use a direct causal-mask → softmax path. Sequence targets may be visible through later positions.'))
    return dict(input_id=root['id'], output_id=output, context_length=context,
                output_shape=list(shapes[output]), vocab_size=shapes[output][-1],
                parameter_count=total, estimated_training_bytes=total * 16, operations=operations, warnings=warnings)


class LanguageGraph(nn.Module):
    def __init__(self, graph, initialization='default'):
        super().__init__()
        self.graph = copy.deepcopy(graph)
        self.spec = graph_spec(graph)
        self.learned = nn.ModuleList()
        self.module_indexes = {}
        for operation in self.spec['operations']:
            kind, p = operation['kind'], operation['params']
            module = None
            if kind == 'embedding':
                module = nn.Embedding(p['vocab_size'], p['embedding_dim'])
            elif kind == 'linear':
                module = nn.Linear(p['in_features'], p['out_features'], bias=p['bias'])
            elif kind == 'layer_norm':
                module = nn.LayerNorm(p['features'], eps=p['eps'])
            elif kind == 'rms_norm':
                module = RMSNorm(p['features'], eps=p['eps'])
            elif kind == 'router':
                module = nn.Linear(p['in_features'], p['experts'], bias=p['bias'])
            elif kind == 'top_k':
                module = TopKRouting(**p)
            elif kind == 'expert_bank':
                module = ExpertBank(**p)
            elif kind == 'causal_conv':
                module = CausalConv(**p)
            elif kind == 'delta_rule':
                module = DeltaRule()
            elif kind == 'latent_expand':
                module = LatentExpand(**p)
            elif kind == 'ngram_lookup':
                module = NGramLookup(**p)
            elif kind == 'block_indexer':
                module = BlockIndexer(**p)
            elif kind == 'selected_attention':
                module = SelectedAttention(**p)
            elif kind == 'mtp':
                module = MultiTokenPrediction(**p)
            if module is not None:
                self.module_indexes[operation['id']] = len(self.learned)
                self.learned.append(module)
        if initialization not in {'default', 'xavier', 'kaiming'}:
            raise EducationError('Choose default, xavier or kaiming initialization.', 'configuration_error')
        if initialization != 'default':
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
                    if initialization == 'xavier':
                        nn.init.xavier_uniform_(module.weight)
                    else:
                        nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                    if isinstance(module, (nn.Linear, nn.Conv1d)) and module.bias is not None:
                        nn.init.zeros_(module.bias)

    def module_for(self, id):
        index = self.module_indexes.get(id)
        return self.learned[index] if index is not None else None

    def capture_metadata(self, id):
        """JSON observations from the latest actual execution, without tensor references."""
        return copy.deepcopy(getattr(self.module_for(id), 'observations', {}))

    def auxiliary_loss(self, targets):
        """Mean MTP, routing and indexer penalties from the preceding forward.

        Targets use the same [B,T], ignore_index=-100 protocol as primary CE.
        The trainer adds this mean to primary mean CE before its usual token
        weighting/gradient accumulation; auxiliary heads do not replace logits.
        """
        losses = [module.auxiliary_loss(targets) for module in self.learned if hasattr(module, 'auxiliary_loss')]
        losses = [loss for loss in losses if loss is not None]
        if losses:
            return torch.stack(losses).sum()
        parameter = next(self.parameters(), None)
        return torch.zeros((), device=targets.device if parameter is None else parameter.device)

    def _attention_plan(self, backend):
        if backend not in {'manual', 'sdpa'}:
            raise EducationError('Choose manual or sdpa attention.', 'configuration_error')
        operations = {op['id']: op for op in self.spec['operations']}
        consumers = {id: [] for id in operations}
        for op in operations.values():
            for source in op['inputs'].values():
                consumers[source].append(op['id'])
        plans = {}
        for mix in operations.values():
            if mix['kind'] != 'attention_mix':
                continue
            weights = operations[mix['inputs']['weights']]
            mask = operations.get(weights['inputs'].get('input')) if weights['kind'] == 'softmax' else None
            scores = operations.get(mask['inputs'].get('input')) if mask and mask['kind'] == 'causal_mask' else None
            recognized = scores is not None and scores['kind'] == 'attention_scores'
            exclusive = recognized and consumers[scores['id']] == [mask['id']] and consumers[mask['id']] == [weights['id']] and consumers[weights['id']] == [mix['id']]
            if backend == 'sdpa' and not exclusive:
                raise EducationError('SDPA needs an exclusive attention_scores → causal_mask → softmax → attention_mix path. Use manual attention for this graph.', 'unsupported_backend', mix['id'])
            if recognized:
                plans[mix['id']] = dict(scores=scores, mask=mask, weights=weights)
        if backend == 'sdpa' and not plans:
            raise EducationError('This graph has no recognizable causal attention path for SDPA. Use manual attention.', 'unsupported_backend')
        return plans

    def _validate_sequence(self):
        for op in self.spec['operations']:
            if op['kind'] == 'flatten':
                raise EducationError('Flatten depends on the full fixed context. Use fixed_left_padding without a cache, or connect a sequence output.', 'unsupported_cache', op['id'])
        if self.spec['warnings']:
            raise EducationError('Compact causal inference needs every attention mixture to follow attention_scores → causal_mask → softmax. Use fixed_left_padding without a cache for unmasked attention.', 'unsupported_cache', self.spec['warnings'][0]['node_id'])
        # A mask over unrelated activations would couple positions outside a real attention path.
        operations = {op['id']: op for op in self.spec['operations']}
        consumers = {id: [] for id in operations}
        for operation in operations.values():
            for port, source in operation['inputs'].items():
                consumers[source].append((operation, port))
        for op in operations.values():
            if op['kind'] == 'causal_mask' and operations[op['inputs']['input']]['kind'] != 'attention_scores':
                raise EducationError('Cached causal masks must receive explicit attention scores.', 'unsupported_cache', op['id'])
            expected = {'attention_scores': 'causal_mask', 'causal_mask': 'softmax'}.get(op['kind'])
            if op['kind'] == 'softmax' and operations[op['inputs']['input']]['kind'] == 'causal_mask':
                expected = 'attention_mix'
            if expected and (not consumers[op['id']] or any(target['kind'] != expected or (expected == 'attention_mix' and port != 'weights') for target, port in consumers[op['id']])):
                raise EducationError('Compact inference needs attention score matrices to flow only through causal_mask → softmax → attention_mix. Use fixed_left_padding for other score transformations.', 'unsupported_cache', op['id'])

    def forward(self, token_ids, capture=False, attention_backend='manual', profile=None):
        if token_ids.ndim != 2 or token_ids.shape[1] != self.spec['context_length']:
            raise EducationError(f'Provide exactly {self.spec["context_length"]} token positions per example.', 'dimension_mismatch', self.spec['input_id'])
        return self._execute(token_ids, capture=capture, attention_backend=attention_backend, profile=profile)

    def forward_sequence(self, token_ids, capture=False, attention_backend='manual', profile=None):
        """An explicit compact prefix; unlike fixed_left_padding, PAD tokens are not inserted."""
        self._validate_sequence()
        if token_ids.ndim != 2 or not 1 <= token_ids.shape[1] <= self.spec['context_length']:
            raise EducationError('Provide a nonempty prefix no longer than context_length.', 'dimension_mismatch')
        return self._execute(token_ids, capture=capture, attention_backend=attention_backend, profile=profile)

    def forward_cached(self, token_ids, cache=None, capture=False, attention_backend='manual', profile=None):
        """Prefill or append new positions only; callers rebuild explicitly at context overflow.

        The cache holds K/V before repeat_kv, with positions local to the current context.
        Returns (logits, cache), or (logits, captures, cache) when capture=True.
        """
        if self.training:
            raise EducationError('KV caching requires model.eval() inference mode.', 'unsupported_cache')
        self._validate_sequence()
        for op in self.spec['operations']:
            if op['kind'] in {'block_indexer', 'selected_attention'}:
                raise EducationError('Selected-block attention currently uses complete compact prefixes. Disable caching for this graph.', 'unsupported_cache', op['id'])
        if token_ids.ndim != 2 or token_ids.shape[1] < 1:
            raise EducationError('Cached input needs [batch, new_positions] with at least one position.', 'dimension_mismatch')
        if cache is None:
            cache = dict(positions=0, batch_size=token_ids.shape[0], device=str(token_ids.device),
                         model_identity=id(self), tensors={}, prefill_calls=0, decode_calls=0, appended_tokens=0)
        if cache.get('model_identity') != id(self):
            raise EducationError('The cache belongs to another model instance. Prefill a new cache.', 'cache_mismatch')
        if cache.get('batch_size') != token_ids.shape[0] or cache.get('device') != str(token_ids.device):
            raise EducationError('The cache batch size and device must match the new input.', 'cache_mismatch')
        if cache['positions'] + token_ids.shape[1] > self.spec['context_length']:
            raise EducationError('The cache exceeds context_length. Rebuild it on the truncated window with positions reset to zero.', 'cache_overflow')
        first = cache['positions'] == 0
        result = self._execute(token_ids, capture=capture, attention_backend=attention_backend, cache=cache, profile=profile)
        cache['positions'] += token_ids.shape[1]
        cache['prefill_calls' if first else 'decode_calls'] += 1
        cache['appended_tokens'] += token_ids.shape[1]
        return (*result, cache) if capture else (result, cache)

    @staticmethod
    def cache_metadata(cache):
        if cache is None:
            return dict(enabled=False, actual_bytes=0, positions=0, prefill_calls=0, decode_calls=0, tensors=[])
        tensors = [dict(key=key, shape=list(value.shape), dtype=str(value.dtype),
                        bytes=value.numel() * value.element_size()) for key, value in cache['tensors'].items()]
        storages = {(str(value.device), value.untyped_storage().data_ptr()): value.untyped_storage().nbytes()
                    for value in cache['tensors'].values()}
        return dict(enabled=True, actual_bytes=sum(storages.values()), logical_bytes=sum(t['bytes'] for t in tensors), positions=cache['positions'],
                    prefill_calls=cache['prefill_calls'], decode_calls=cache['decode_calls'],
                    appended_tokens=cache['appended_tokens'], tensors=tensors)

    def _execute(self, token_ids, capture=False, attention_backend='manual', cache=None, profile=None):
        plans = self._attention_plan(attention_backend)
        operations = {op['id']: op for op in self.spec['operations']}
        skipped = {plan[name]['id'] for plan in plans.values() for name in ('scores', 'mask', 'weights')} if attention_backend == 'sdpa' and not capture else set()
        offset = 0 if cache is None else cache['positions']
        values, captures, attention_inputs, appended = {}, [], {}, {}

        def full_kv(source, role):
            if cache is None:
                # Training and ordinary evaluation follow the explicit DAG exactly,
                # including gradients retained on RoPE and repeat_kv outputs.
                return values[source]
            transformations = []
            raw = source
            while operations[raw]['kind'] in {'repeat_kv', 'rope', 'latent_expand'}:
                transformations.append(operations[raw])
                raw = operations[raw]['inputs']['input']
            value = values[raw]
            if cache is not None:
                # Both K and V expansions, including consumers in later layers,
                # reference one latent storage when they share this DAG source.
                latent = any(op['kind'] == 'latent_expand' for op in transformations)
                key = ('latent' if latent else role) + ':' + raw
                if key not in appended:
                    old = cache['tensors'].get(key)
                    if old is not None and (old.shape[:-2] != value.shape[:-2] or old.shape[-1] != value.shape[-1] or old.dtype != value.dtype):
                        raise EducationError('Cached K/V shapes or dtypes differ from the new chunk.', 'cache_mismatch', source)
                    appended[key] = value.detach() if old is None else torch.cat((old, value.detach()), -2)
                    cache['tensors'][key] = appended[key]
                value = appended[key]
            for transformation in reversed(transformations):
                if transformation['kind'] == 'repeat_kv':
                    value = value.repeat_interleave(transformation['params']['repeats'], dim=1)
                elif transformation['kind'] == 'rope':
                    value = rotary_positions(value, **transformation['params'])
                else:
                    value = self.module_for(transformation['id'])(value)
            return value

        def sync():
            if token_ids.is_cuda:
                torch.cuda.synchronize(token_ids.device)

        for op in self.spec['operations']:
            id, kind, p = op['id'], op['kind'], op['params']
            if profile is not None:
                sync()
                started = time.perf_counter()
            args = {port: values[source] for port, source in op['inputs'].items()}
            x = args.get('input')
            module = self.module_for(id)
            if kind == 'tokens':
                value = token_ids
            elif kind == 'expert_bank':
                value = module(x, args['routing'])
            elif kind == 'delta_rule':
                previous = None if cache is None else cache['tensors'].get('state:' + id)
                value, state = module(**args, initial_state=previous)
                if cache is not None:
                    cache['tensors']['state:' + id] = state.detach()
            elif kind in {'causal_conv', 'ngram_lookup'}:
                if kind == 'ngram_lookup' and x.numel() and (int(x.min()) < 0 or int(x.max()) >= p['vocab_size']):
                    _fail('A token ID is outside the n-gram vocabulary.', op)
                if cache is None:
                    value = module(x)
                else:
                    value, state = module.forward_chunk(x, cache['tensors'].get('history:' + id))
                    cache['tensors']['history:' + id] = state
            elif kind == 'selected_attention':
                value = module(**args)
            elif module is not None:
                if kind == 'embedding' and (x.numel() and (int(x.min()) < 0 or int(x.max()) >= p['vocab_size'])):
                    _fail(f'Token ID is outside this embedding table of {p["vocab_size"]} entries.', op)
                value = module(x)
            elif kind == 'positions':
                value = torch.arange(offset, offset + x.shape[1], device=x.device).expand(x.shape[0], -1)
            elif kind == 'one_hot':
                if x.numel() and (int(x.min()) < 0 or int(x.max()) >= p['vocab_size']):
                    _fail(f'Token ID is outside the one-hot vocabulary of {p["vocab_size"]}.', op)
                dtype = next(self.parameters(), torch.empty((), dtype=torch.float32)).dtype
                value = F.one_hot(x, num_classes=p['vocab_size']).to(dtype)
            elif kind == 'flatten':
                value = x.flatten(1)
            elif kind == 'last_token':
                value = x[:, -1]
            elif kind == 'activation':
                value = {'relu': F.relu, 'gelu': F.gelu, 'tanh': torch.tanh, 'sigmoid': torch.sigmoid, 'silu': F.silu}[p['name']](x)
            elif kind == 'dropout':
                value = F.dropout(x, p['p'], self.training)
            elif kind in {'add', 'multiply'}:
                value = args['a'] + args['b'] if kind == 'add' else args['a'] * args['b']
            elif kind == 'expert_mix':
                value = (args['experts'] * args['weights'].unsqueeze(-1)).sum(-2)
            elif kind == 'rope':
                value = rotary_positions(x, p['rotary_dim'], p['base'], offset)
            elif kind == 'repeat_kv':
                value = x.repeat_interleave(p['repeats'], dim=1)
            elif kind == 'split_heads':
                value = x.reshape(x.shape[0], x.shape[1], p['heads'], x.shape[2] // p['heads']).transpose(1, 2)
            elif kind == 'merge_heads':
                value = x.transpose(1, 2).contiguous().flatten(2)
            elif kind == 'attention_scores':
                q = args['q']
                k = full_kv(op['inputs']['k'], 'k')
                attention_inputs[id] = (q, k)
                value = None if id in skipped else q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
            elif kind == 'causal_mask':
                value = None if id in skipped else x.masked_fill(~attention_allowed(x.shape[-2], x.shape[-1], device=x.device, query_offset=offset, **p), float('-inf'))
            elif kind == 'softmax':
                value = None if id in skipped else x.softmax(-1)
            elif kind == 'attention_mix':
                v = full_kv(op['inputs']['v'], 'v')
                if attention_backend == 'sdpa':
                    plan = plans[id]
                    q, k = attention_inputs[plan['scores']['id']]
                    allowed = attention_allowed(q.shape[-2], k.shape[-2], device=q.device, query_offset=offset, **plan['mask']['params'])
                    value = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.)
                else:
                    value = args['weights'] @ v
            else:
                raise EducationError(f'Operation is not executable: {kind}.', 'graph_error', id)
            values[id] = value
            if profile is not None:
                sync()
                stats = profile.setdefault(id, dict(node_id=id, kind=kind, calls=0, seconds=0., output_bytes=0, max_output_bytes=0, skipped_calls=0))
                stats['calls'] += 1
                stats['seconds'] += time.perf_counter() - started
                byte_count = value.numel() * value.element_size() if value is not None else 0
                stats['output_bytes'] += byte_count
                stats['max_output_bytes'] = max(stats['max_output_bytes'], byte_count)
                stats['skipped_calls'] += int(value is None)
            if capture:
                if value.requires_grad:
                    value.retain_grad()
                captures.append((op, value))
        result = values[self.spec['output_id']]
        return (result, captures) if capture else result


inspect_graph = graph_spec
