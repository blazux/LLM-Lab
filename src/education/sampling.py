"""Inspectable full-vocabulary sampling, independent of model/tokenizer libraries."""
from __future__ import annotations

import hashlib
import math
import torch

from .engine import EducationError
from .tokenizer import decode, token_pieces


def distributions(logits, temperature=1., top_k=None, top_p=1.):
    values = logits.detach().float().flatten()
    if not values.numel() or not torch.isfinite(values).all():
        raise EducationError('The model must produce finite next-token logits.', 'nonfinite')
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
        raise EducationError('Temperature must be a finite nonnegative number.', 'input_error')
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
        raise EducationError('Top-k must be a nonnegative integer.', 'input_error')
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise EducationError('Top-p must be greater than zero and at most one.', 'input_error')
    base = values.softmax(-1)
    # Subtracting the maximum retains a finite zero at an argmax. Float64
    # prevents a positive Python temperature underflowing to float32 zero.
    calculation = values.double() if temperature and temperature < torch.finfo(values.dtype).tiny else values
    sampling_logits = (calculation-calculation.max()) / temperature if temperature else values
    tempered = sampling_logits.softmax(-1) if temperature else torch.zeros_like(base).scatter(0, values.argmax().reshape(1), 1.)
    keep_k = torch.ones_like(base, dtype=torch.bool)
    if top_k:
        keep_k[:] = False
        keep_k[torch.argsort(values, descending=True, stable=True)[:min(top_k, values.numel())]] = True
    after_k = tempered.masked_fill(~keep_k, 0)
    after_k = after_k / after_k.sum()
    keep_p = torch.ones_like(keep_k)
    if top_p < 1:
        order = torch.argsort(after_k, descending=True, stable=True)
        remove = after_k[order].cumsum(-1) >= top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        keep_p[order[remove]] = False
    final = after_k.masked_fill(~keep_p, 0)
    final = final / final.sum()
    return dict(logits=values, base=base, temperature=tempered, top_k=after_k,
                final=final, keep_k=keep_k, keep_p=keep_p)


def candidate_view(distribution, tokenizer, settings, chosen=None, limit=20):
    ids = distribution['base'].argsort(descending=True, stable=True)[:limit].tolist()
    if chosen is not None and chosen not in ids:
        ids.append(chosen)
    candidates = []
    for identifier in ids:
        removed = ('temperature' if settings['temperature'] == 0 and not distribution['temperature'][identifier]
                   else 'top_k' if not distribution['keep_k'][identifier]
                   else 'top_p' if not distribution['keep_p'][identifier] else None)
        candidates.append(dict(token_id=identifier, text=decode([identifier], tokenizer),
            piece=token_pieces([identifier], tokenizer)[0], logit=float(distribution['logits'][identifier]),
            base_probability=float(distribution['base'][identifier]), temperature_probability=float(distribution['temperature'][identifier]),
            top_k_probability=float(distribution['top_k'][identifier]), probability=float(distribution['final'][identifier]),
            retained=bool(distribution['final'][identifier] > 0), removed_by=removed))
    return dict(settings=dict(temperature=settings['temperature'], top_k=settings.get('top_k'), top_p=settings.get('top_p', 1)),
        candidates=candidates, vocabulary_size=distribution['base'].numel(), shown_candidates=len(ids),
        retained_count=int((distribution['final'] > 0).sum()), removed_top_k_count=int((~distribution['keep_k']).sum()),
        removed_top_p_count=int((distribution['keep_k'] & ~distribution['keep_p']).sum()),
        remaining_probability_mass={label:max(0., 1-float(distribution[key][ids].sum()))
            for label,key in [('base','base'), ('temperature','temperature'), ('final','final')]},
        protocol='Full vocabulary: temperature, then top-k, then top-p with renormalization. Ties use ascending token ID. The threshold-crossing token is retained. The candidate display is bounded; remaining mass is reported.')


def checkpoint_source(saved, options=None):
    digest = hashlib.sha256()
    for name,value in saved['model_state'].items():
        digest.update(name.encode()); digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    initial = saved.get('checkpoint_role') == 'initial'
    return dict(selection='initial' if initial else 'final', artifact='checkpoints/initial.pt' if initial else 'checkpoint.pt',
                step=saved.get('step'), epoch=saved.get('epoch'), weights_fingerprint=digest.hexdigest())
