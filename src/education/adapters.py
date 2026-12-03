"""Reloadable LoRA and explicitly uniform, packed four-bit Linear bases.

The four-bit path stores two signed, uniformly quantized weights per byte and
dequantizes a Linear weight for ordinary floating-point matmul. It is not NF4,
double quantization, a four-bit compute kernel or a promise of peak-memory gains.
"""
from __future__ import annotations

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

from .engine import EducationError, _int, _float


class Packed4BitLinear(nn.Module):
    def __init__(self, source: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = source.in_features, source.out_features
        weight = source.weight.detach().float()
        scale = weight.abs().amax(dim=1, keepdim=True) / 7
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        codes = (weight / scale).round().clamp(-7, 7).to(torch.int16).flatten() + 8
        if codes.numel() % 2:
            codes = F.pad(codes, (0, 1))
        packed = (codes[0::2] | (codes[1::2] << 4)).to(torch.uint8)
        self.register_buffer('packed_weight', packed)
        self.register_buffer('scale', scale)
        self.register_buffer('bias', source.bias.detach().clone() if source.bias is not None else None)

    @property
    def weight(self):
        codes = torch.stack((self.packed_weight & 15, self.packed_weight >> 4), dim=-1).flatten()
        codes = codes[:self.out_features * self.in_features].to(self.scale.dtype) - 8
        return codes.reshape(self.out_features, self.in_features) * self.scale

    def forward(self, inputs):
        return F.linear(inputs, self.weight.to(inputs.dtype), self.bias.to(inputs.dtype) if self.bias is not None else None)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.rank, self.alpha, self.scaling = rank, alpha, alpha / rank
        self.dropout = nn.Dropout(dropout)
        weight = base.weight
        self.A = nn.Parameter(torch.empty(rank, self.in_features, device=weight.device, dtype=weight.dtype))
        self.B = nn.Parameter(torch.zeros(self.out_features, rank, device=weight.device, dtype=weight.dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        for parameter in base.parameters():
            parameter.requires_grad_(False)

    @property
    def weight(self):
        return self.base.weight + self.scaling * (self.B @ self.A)

    @property
    def bias(self):
        return self.base.bias

    def forward(self, inputs):
        return self.base(inputs) + F.linear(F.linear(self.dropout(inputs), self.A), self.B) * self.scaling


def adapter_configuration(model, training, quantized=False):
    rank = _int(training.get('lora_rank'), 'lora_rank', 1)
    alpha = _float(training.get('lora_alpha'), 'lora_alpha', 0)
    dropout = _float(training.get('lora_dropout', 0), 'lora_dropout', 0, 1)
    if dropout == 1:
        raise EducationError('lora_dropout must be smaller than one.', 'configuration_error')
    targets = training.get('lora_targets')
    if not isinstance(targets, list) or not targets or any(not isinstance(value, str) for value in targets) or len(set(targets)) != len(targets):
        raise EducationError('Choose distinct linear node IDs in lora_targets.', 'configuration_error')
    for node_id in targets:
        if type(model.module_for(node_id)) is not nn.Linear:
            raise EducationError('LoRA targets must identify explicit Linear operations.', 'configuration_error', node_id)
    config = dict(schema_version=1, type='qlora' if quantized else 'lora', rank=rank, alpha=alpha,
                  dropout=dropout, target_node_ids=list(targets))
    if quantized:
        config['quantization'] = dict(method='uniform_symmetric_int4', bits=4, packing='low_nibble_first',
            module_paths=[name for name, module in model.named_modules() if type(module) is nn.Linear],
            scope='Exact nn.Linear weights only; layout-changing projections such as latent_expand, embeddings, normalization and biases retain floating-point storage.',
            computation='Weights are dequantized before floating-point matmul; not NF4 or four-bit compute kernels.')
    return config


def _replace(model, path, value):
    parent, _, name = path.rpartition('.')
    setattr(model.get_submodule(parent) if parent else model, name, value)


def apply_adapters(model, config):
    """Apply before load_state_dict. None is a no-op; equal config is idempotent."""
    if not config:
        return model
    if getattr(model, 'adapter_config', None):
        if model.adapter_config != config:
            raise EducationError('This model already has a different adapter configuration.', 'adapter_error')
        return model
    if config.get('schema_version') != 1 or config.get('type') not in {'lora', 'qlora'}:
        raise EducationError('Unsupported adapter configuration.', 'checkpoint_error')
    rank = _int(config.get('rank'), 'adapter rank', 1)
    alpha = _float(config.get('alpha'), 'adapter alpha', 0)
    dropout = _float(config.get('dropout'), 'adapter dropout', 0, 1)
    if dropout >= 1:
        raise EducationError('Adapter dropout must be smaller than one.', 'checkpoint_error')
    targets = config.get('target_node_ids')
    if not isinstance(targets, list) or not targets:
        raise EducationError('The adapter checkpoint has no target nodes.', 'checkpoint_error')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if config['type'] == 'qlora':
        quantization = config.get('quantization', {})
        if quantization.get('method') != 'uniform_symmetric_int4':
            raise EducationError('Unsupported four-bit quantization method.', 'checkpoint_error')
        for path in quantization.get('module_paths', []):
            source = model.get_submodule(path)
            if type(source) is not nn.Linear:
                raise EducationError('A quantized checkpoint path is not a Linear module.', 'checkpoint_error')
            _replace(model, path, Packed4BitLinear(source))
    for node_id in targets:
        source = model.module_for(node_id)
        if type(source) not in {nn.Linear, Packed4BitLinear}:
            raise EducationError('Adapter target is not a Linear operation.', 'checkpoint_error', node_id)
        model.learned[model.module_indexes[node_id]] = LoRALinear(source, rank, alpha, dropout)
    model.adapter_config = copy.deepcopy(config)
    previous_metadata = getattr(model, 'capture_metadata', None)

    def capture_metadata(node_id):
        result = dict(previous_metadata(node_id) or {}) if previous_metadata else {}
        module = model.module_for(node_id)
        if isinstance(module, LoRALinear):
            from .engine import _view
            result.update(adapter_type=config['type'], adapter_rank=rank, adapter_scaling=module.scaling,
                          adapter_A=_view(module.A), adapter_B=_view(module.B),
                          adapter_A_gradients=_view(module.A.grad), adapter_B_gradients=_view(module.B.grad),
                          base_frozen=True, adapter_quantization=copy.deepcopy(config.get('quantization')))
        return result

    model.capture_metadata = capture_metadata
    return model


def merge_adapters(model):
    """Materialize effective float weights for an explicitly merged, full-size model."""
    modules = list(model.named_modules())
    for path, module in modules:
        if not isinstance(module, (LoRALinear, Packed4BitLinear)):
            continue
        if any(isinstance(parent, LoRALinear) and path.startswith(parent_path + '.') for parent_path, parent in modules):
            continue
        weight = module.weight.detach()
        merged = nn.Linear(module.in_features, module.out_features, bias=module.bias is not None,
                           device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            merged.weight.copy_(weight)
            if module.bias is not None:
                merged.bias.copy_(module.bias)
        _replace(model, path, merged)
    model.adapter_config = None
    return model
