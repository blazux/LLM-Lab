"""Inspectable temperature → top-k → nucleus filtering over the full vocabulary."""
import torch


def distributions(logits, temperature=0.8, top_k=0, top_p=0.9):
    values = logits.detach().to(device='cpu', dtype=torch.float64).flatten()
    if not values.numel() or not torch.isfinite(values).all():
        raise ValueError('The model did not produce a finite next-token distribution.')
    if not 0 <= temperature <= 3 or not 0 <= top_k <= 512 or not .01 <= top_p <= 1:
        raise ValueError('Sampling settings are outside the supported range.')
    base = torch.softmax(values, -1)
    if temperature == 0:
        tempered = torch.zeros_like(base)
        tempered[values.argmax()] = 1
    else:
        tempered = torch.softmax((values-values.max()) / temperature, -1)
    order = torch.argsort(tempered, descending=True, stable=True)
    keep_k = torch.ones_like(base, dtype=torch.bool)
    if top_k:
        keep_k[:] = False
        keep_k[order[:min(top_k, len(values))]] = True
    after_k = tempered.masked_fill(~keep_k, 0)
    after_k /= after_k.sum()
    order = torch.argsort(after_k, descending=True, stable=True)
    remove_sorted = after_k[order].cumsum(-1) >= top_p
    if top_p == 1:
        remove_sorted[:] = False
    # Retain the first token crossing the threshold, including when it alone
    # exceeds p. Filtering happens after temperature and top-k normalization.
    remove_sorted[1:] = remove_sorted[:-1].clone()
    remove_sorted[0] = False
    keep_p = torch.ones_like(keep_k)
    keep_p[order[remove_sorted]] = False
    final = after_k.masked_fill(~keep_p, 0)
    final /= final.sum()
    return dict(logits=values, base=base, temperature=tempered, top_k=after_k,
                final=final, keep_k=keep_k, keep_p=keep_p)


def candidate_view(distribution, tokenizer, settings, chosen=None, limit=50):
    size = len(distribution['base'])
    # A bounded view retains both likely and filtered candidates. The chosen
    # token is always present even if its original rank was outside this view.
    ids = torch.argsort(distribution['base'], descending=True, stable=True)[:limit].tolist()
    if chosen is not None and chosen not in ids:
        ids.append(chosen)
    candidates = []
    for id in ids:
        removed = None
        if settings['temperature'] == 0 and not distribution['temperature'][id]:
            removed = 'temperature'
        elif not distribution['keep_k'][id]:
            removed = 'top_k'
        elif not distribution['keep_p'][id]:
            removed = 'top_p'
        candidates.append(dict(token_id=id, text=tokenizer.decode([id], skip_special_tokens=False),
            piece=tokenizer.convert_ids_to_tokens(id), logit=float(distribution['logits'][id]),
            base_probability=float(distribution['base'][id]),
            temperature_probability=float(distribution['temperature'][id]),
            top_k_probability=float(distribution['top_k'][id]), probability=float(distribution['final'][id]),
            retained=bool(distribution['final'][id] > 0), removed_by=removed))
    return dict(candidates=candidates, vocabulary_size=size, shown_candidates=len(ids),
        retained_count=int((distribution['final'] > 0).sum()),
        removed_top_k_count=int((~distribution['keep_k']).sum()),
        removed_top_p_count=int((distribution['keep_k'] & ~distribution['keep_p']).sum()),
        remaining_probability_mass={key:max(0., 1-float(distribution[name][ids].sum()))
                                    for key,name in [('base','base'),('temperature','temperature'),('final','final')]})
