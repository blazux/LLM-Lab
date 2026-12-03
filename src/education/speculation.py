"""Measured greedy speculative decoding of two independently saved models."""
from __future__ import annotations

import time
import torch

from .engine import EducationError, _int
from .language_inference import _load, _options, _synchronize
from .tokenizer import encode, decode, BOS_ID, EOS_ID


def _forward(model, ids, device, counters, role):
    context = ids[-model.spec['context_length']:]
    inputs = torch.tensor([context], dtype=torch.long, device=device)
    result = model.forward_sequence(inputs)
    counters[role + '_forward_calls'] += 1
    counters[role + '_input_tokens'] += len(context)
    return result


def _next(model, ids, device, counters, role):
    logits = _forward(model, ids, device, counters, role)
    last = logits[0, -1] if logits.ndim == 3 else logits[0]
    if not torch.isfinite(last).all():
        raise EducationError('Speculative decoding produced non-finite logits.', 'nonfinite')
    return int(last.argmax())


def greedy_speculate(target, draft, prompt_ids, max_new_tokens, draft_tokens=4, device='cpu', eos_id=EOS_ID):
    """Verify a causal draft block in one target forward when it fits the window.

    At window overflow, positional resets require sequential verification. The
    counters expose this fallback; correctness does not assume a speed gain.
    """
    if target.training or draft.training:
        raise EducationError('Speculation requires both models in evaluation mode.', 'input_error')
    target._validate_sequence()
    draft._validate_sequence()
    ids, generated, rounds = list(prompt_ids), [], []
    counts = dict(target_forward_calls=0, draft_forward_calls=0, target_input_tokens=0,
                  draft_input_tokens=0, proposed=0, accepted=0, rejected=0, discarded=0,
                  batched_verification_rounds=0, sequential_verification_rounds=0)
    _synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        while len(generated) < max_new_tokens:
            proposal, working = [], list(ids)
            for _ in range(min(draft_tokens, max_new_tokens-len(generated))):
                token = _next(draft, working, device, counts, 'draft')
                proposal.append(token)
                working.append(token)
                if token == eos_id:
                    break
            counts['proposed'] += len(proposal)
            context = ids[-target.spec['context_length']:]
            batched = len(target.spec['output_shape']) == 3 and len(context) + len(proposal) <= target.spec['context_length']
            predictions = []
            if batched:
                logits = _forward(target, context + proposal, device, counts, 'target')[0]
                verification = logits[len(context)-1:len(context)+len(proposal)]
                if not torch.isfinite(verification).all():
                    raise EducationError('Target verification produced non-finite logits.', 'nonfinite')
                predictions = verification.argmax(-1).tolist()
            counts['batched_verification_rounds' if batched else 'sequential_verification_rounds'] += 1
            accepted, rejected, emitted, stop = 0, False, [], False
            for i, proposed in enumerate(proposal):
                actual = predictions[i] if batched else _next(target, ids, device, counts, 'target')
                matched = actual == proposed
                accepted += int(matched)
                ids.append(actual)
                generated.append(actual)
                emitted.append(actual)
                if actual == eos_id or len(generated) == max_new_tokens:
                    stop = True
                if not matched:
                    rejected = True
                    break
                if stop:
                    break
            counts['accepted'] += accepted
            counts['rejected'] += int(rejected)
            counts['discarded'] += len(proposal) - accepted - int(rejected)
            # One additional target token follows a fully accepted block.
            if not rejected and not stop and accepted == len(proposal):
                bonus = predictions[-1] if batched else _next(target, ids, device, counts, 'target')
                generated.append(bonus)
                ids.append(bonus)
                emitted.append(bonus)
                stop = bonus == eos_id or len(generated) == max_new_tokens
            rounds.append(dict(proposed_ids=proposal, target_predictions=predictions,
                               accepted=accepted, rejected=rejected, emitted_ids=emitted,
                               verification='batched_causal_prefix' if batched else 'sequential_window_rebuild'))
            if stop:
                break
    _synchronize(device)
    duration = time.perf_counter()-started
    return dict(generated_ids=generated, rounds=rounds, **counts,
                acceptance_rate=counts['accepted']/counts['proposed'] if counts['proposed'] else None,
                seconds=duration, tokens_per_second=len(generated)/duration if duration else None,
                scope='Greedy proposals and actual target verification. Timings include proposal/verification and Python result construction; no cache or fused speculative kernel.')


def speculate(target_checkpoint, draft_checkpoint, options):
    """Worker entry point. Checkpoints are resolved by the server, never by a client path."""
    torch.set_num_threads(1)
    if options.get('temperature', 0) != 0:
        raise EducationError('This speculative decoder supports greedy temperature=0 only.', 'input_error')
    if options.get('use_cache', False):
        raise EducationError('This speculative reference uses complete compact prefixes. Disable caching.', 'unsupported_cache')
    normalized = _options({**options, 'temperature': 0, 'use_cache': False, 'padding_protocol': 'compact_causal'})
    count = _int(options.get('draft_tokens', 4), 'draft_tokens', 1)
    target_saved, target = _load(target_checkpoint, normalized)
    draft_saved, draft = _load(draft_checkpoint, normalized)
    # Training provenance is irrelevant to encoding; every encoding component
    # that can change IDs or tokenization must agree exactly.
    keys = ('type', 'vocab', 'merges', 'token_bytes', 'special_tokens')
    if any(target_saved['tokenizer'].get(k) != draft_saved['tokenizer'].get(k) for k in keys):
        raise EducationError('Target and draft must use exactly the same tokenizer mapping and merge protocol.', 'tokenizer_mismatch')
    if target.spec['vocab_size'] != draft.spec['vocab_size']:
        raise EducationError('Target and draft vocabularies differ.', 'tokenizer_mismatch')
    ids = [BOS_ID] + encode(normalized['prompt'], target_saved['tokenizer'])
    result = greedy_speculate(target, draft, ids, normalized['max_new_tokens'], count, normalized['device'])
    # Independently execute the same target's ordinary greedy trajectory. This
    # certifies this request only, including numerical effects of batch shapes.
    reference, reference_ids = [], list(ids)
    counters = dict(reference_forward_calls=0, reference_input_tokens=0)
    _synchronize(normalized['device'])
    started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(normalized['max_new_tokens']):
            token = _next(target, reference_ids, normalized['device'], counters, 'reference')
            reference.append(token)
            reference_ids.append(token)
            if token == EOS_ID:
                break
    _synchronize(normalized['device'])
    reference_seconds = time.perf_counter()-started
    continuation = decode(result['generated_ids'], target_saved['tokenizer'])
    result.update(prompt=normalized['prompt'], continuation=continuation, text=normalized['prompt']+continuation,
                  seed=normalized['seed'], temperature=0, device=normalized['device'],
                  requested_new_tokens=normalized['max_new_tokens'], draft_tokens=count,
                  stopped_on_eos=bool(result['generated_ids'] and result['generated_ids'][-1] == EOS_ID),
                  exactness=dict(passed=result['generated_ids'] == reference, reference_generated_ids=reference,
                                 scope='Token-for-token comparison against a separately executed greedy target on this prompt and budget.'),
                  reference=dict(**counters, seconds=reference_seconds),
                  timing_scope='Speculative loop and independent exactness reference measured separately; model loading excluded. Single observations do not establish a speedup.')
    return result
