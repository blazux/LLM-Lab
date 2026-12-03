"""Scoped inspection of the attention weights used in a real forward pass.

The ordinary path delegates unchanged to PyTorch SDPA. During inspection every
instrumented attention uses the same explicit math path; only the selected
module/head is copied to the observation. No parameters or global hooks change.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass
class AttentionObservation:
    module: torch.nn.Module
    head: int
    matrix: torch.Tensor | None = None
    allowed: torch.Tensor | None = None


_observation = ContextVar('llmlab_attention_observation', default=None)


def observing_attention():
    if torch.compiler.is_compiling():
        return False
    return _observation.get() is not None


@contextmanager
def observe_attention(module, head=0):
    observation = AttentionObservation(module, head)
    token = _observation.set(observation)
    try:
        yield observation
    finally:
        _observation.reset(token)


def attention(module, query, key, value, *, attn_mask=None, is_causal=False, dropout_p=0.):
    # The API inspects the ordinary, uncompiled checkpoint model. Leave compiled
    # training/inference graphs free of ContextVar access and graph breaks.
    if torch.compiler.is_compiling():
        return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask,
                                             is_causal=is_causal, dropout_p=dropout_p)
    observation = _observation.get()
    if observation is None:
        return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask,
                                             is_causal=is_causal, dropout_p=dropout_p)

    # Use the actual projected/normalized/rotated Q/K and the caller's complete
    # mask (causal, window, documents or additive positional bias). Accumulate in
    # float32 for reduced-precision inputs, as the SDPA math backend does.
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=query.device.type, enabled=False):
        scores = (query.to(dtype) @ key.to(dtype).transpose(-2, -1)) / math.sqrt(query.shape[-1])
        if is_causal:
            causal = torch.ones(query.shape[-2], key.shape[-2], dtype=torch.bool,
                                device=query.device).tril()
            scores = scores.masked_fill(~causal, float('-inf'))
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float('-inf')) if attn_mask.dtype == torch.bool else scores + attn_mask.to(dtype)
        weights = torch.softmax(scores, dim=-1)
        # SDPA returns zero for a completely masked query.
        weights = weights.masked_fill(torch.isneginf(scores).all(dim=-1, keepdim=True), 0.)
        if dropout_p:
            weights = torch.dropout(weights, dropout_p, train=True)
        output = weights @ value.to(dtype)
    if module is observation.module:
        observation.matrix = weights[0, observation.head].detach().to(device='cpu', dtype=torch.float32)
        allowed = torch.ones_like(scores, dtype=torch.bool)
        if is_causal:
            allowed &= causal
        if attn_mask is not None:
            allowed &= attn_mask if attn_mask.dtype == torch.bool else ~torch.isneginf(attn_mask)
        observation.allowed = allowed[0, observation.head].detach().cpu()
    return output.to(query.dtype)
