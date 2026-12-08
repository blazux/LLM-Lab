"""Compare persisted experiment records without importing an ML runtime."""
from __future__ import annotations

import json
import math


def _result(record):
    value = record.get('result')
    return value if isinstance(value, dict) else record if 'evaluation' in record else {}


def _request(record):
    value = record.get('request')
    return value if isinstance(value, dict) else {}


def _training(record):
    return _result(record).get('training') or _request(record).get('training') or {}


def _config(record):
    request = _request(record)
    graph = request.get('graph', {})
    # Canvas position and list ordering do not change the calculation.
    nodes = sorted(({key: value for key, value in row.items() if key != 'position'} for row in graph.get('nodes', [])), key=lambda row: row.get('id', ''))
    edges = sorted(graph.get('edges', []), key=lambda row: json.dumps(row, sort_keys=True))
    task = {key: value for key, value in request.get('task', {}).items()
            if key not in {'documents', 'text', 'conversations', 'preferences', 'arithmetic'}}
    return dict(graph=dict(nodes=nodes, edges=edges), task=task, training=_training(record))


def _differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        rows = []
        for key in sorted(set(a) | set(b)):
            rows.extend(_differences(a.get(key), b.get(key), f'{path}.{key}' if path else key))
        return rows
    if a == b:
        return []
    return [dict(path=path, a=a, b=b)]


def compare_runs(a, b):
    """Unknown provenance is unknown, never evidence that two runs match."""
    ra, rb = _result(a), _result(b)
    ta, tb = _training(a), _training(b)
    family_a, family_b = a.get('family', ra.get('family')), b.get('family', rb.get('family'))
    # Classification may use training-only image variations. Their full data
    # identities remain distinct, but clean evaluation can still use identical
    # images and splits. Old records must retain the full-identity requirement.
    evaluation_identity = (family_a == family_b == 'classification'
                           and ra.get('evaluation_fingerprint') is not None
                           and rb.get('evaluation_fingerprint') is not None)
    checks = {}

    def check(name, av, bv, required=False):
        status = 'unknown' if av is None or bv is None else 'equal' if av == bv else 'different'
        checks[name] = dict(status=status, a=av, b=bv, required_for_perplexity=required)

    def field(record, result, name):
        value = result.get(name)
        if value is not None:
            return value
        if name == 'metric_definition':
            return record.get(name)
        if record.get('family') == 'classification':
            if name == 'tokenizer_fingerprint':
                return 'not_applicable:classification'
            if name == 'source_fingerprint':
                return result.get('evaluation_fingerprint' if evaluation_identity else 'dataset_fingerprint')
            if name == 'output_mode':
                return 'classification'
            if name == 'protocol':
                return record.get('metric_definition')
        return None

    check('family', family_a, family_b, True)
    if evaluation_identity:
        check('evaluation_fingerprint', ra.get('evaluation_fingerprint'), rb.get('evaluation_fingerprint'), True)
    for name in ('dataset_fingerprint', 'tokenizer_fingerprint', 'source_fingerprint', 'output_mode', 'protocol', 'metric_definition'):
        check(name, field(a, ra, name), field(b, rb, name), name != 'dataset_fingerprint' or not evaluation_identity)
    # Preference losses depend on beta; sampled rewards also depend on the
    # generation policy and random stream used by evaluation.
    definition = field(a, ra, 'metric_definition')
    if definition == field(b, rb, 'metric_definition') and definition in {'preference_dpo_v1', 'arithmetic_grpo_v1'}:
        keys = ('dpo_beta',) if definition == 'preference_dpo_v1' else ('seed', 'grpo_group_size', 'grpo_max_new_tokens', 'grpo_temperature', 'grpo_kl_beta')
        check('objective_configuration', {key: ta[key] for key in keys} if all(key in ta for key in keys) else None,
              {key: tb[key] for key in keys} if all(key in tb for key in keys) else None, True)
    check('seed', ta.get('seed'), tb.get('seed'))
    check('precision', ra.get('precision', ta.get('precision', 'float32') if ta else None), rb.get('precision', tb.get('precision', 'float32') if tb else None))
    check('hardware', ra.get('hardware'), rb.get('hardware'))
    check('initial_weights_fingerprint', ra.get('initial_weights_fingerprint'), rb.get('initial_weights_fingerprint'))
    check('requested_budget', {key: ta.get(key) for key in ('epochs', 'max_steps', 'max_tokens')} if ta else None,
          {key: tb.get(key) for key in ('epochs', 'max_steps', 'max_tokens')} if tb else None)
    check('consumed_budget', {key: ra.get(key) for key in ('step', 'tokens', 'microbatches')} if all(key in ra for key in ('step', 'tokens', 'microbatches')) else None,
          {key: rb.get(key) for key in ('step', 'tokens', 'microbatches')} if all(key in rb for key in ('step', 'tokens', 'microbatches')) else None)
    comparable = all(row['status'] == 'equal' for row in checks.values() if row['required_for_perplexity'])
    warnings = []
    for name, row in checks.items():
        if row['status'] == 'unknown':
            warnings.append(f'{name}: metadata is missing; equality cannot be established.')
        elif row['status'] == 'different':
            warnings.append(f'{name}: runs differ.')
    if checks['initial_weights_fingerprint']['status'] == 'different':
        warnings.append('Different model graphs or initial weights are valid experiments; loss changes cannot be attributed to one setting alone without controlling the other differences.')
    metrics = {}
    for split in sorted(set(ra.get('evaluation', {})) | set(rb.get('evaluation', {}))):
        ea, eb = ra.get('evaluation', {}).get(split, {}), rb.get('evaluation', {}).get(split, {})
        split_comparable = comparable and ea.get('count') is not None and ea.get('count') == eb.get('count')
        rows = {}
        for field in ('loss', 'cross_entropy', 'perplexity', 'accuracy', 'preference_accuracy', 'verified_reward_mean', 'teacher_kl', 'kl_estimate'):
            av, bv = ea.get(field), eb.get(field)
            finite = all(isinstance(value, (int, float)) and math.isfinite(value) for value in (av, bv))
            same_teacher_protocol = field != 'teacher_kl' or (ta.get('teacher_run_id') is not None and ta.get('teacher_run_id') == tb.get('teacher_run_id') and ta.get('distillation_temperature') == tb.get('distillation_temperature'))
            rows[field] = dict(a=av, b=bv, delta=bv-av if split_comparable and finite and same_teacher_protocol else None)
        metrics[split] = dict(comparable=split_comparable, count_a=ea.get('count'), count_b=eb.get('count'), values=rows)
    has_perplexity = any(isinstance(row.get('perplexity'), (int, float)) for row in ra.get('evaluation', {}).values()) and any(isinstance(row.get('perplexity'), (int, float)) for row in rb.get('evaluation', {}).values())
    return dict(run_a=a.get('id', a.get('run_id')), run_b=b.get('id', b.get('run_id')),
                checks=checks, config_differences=_differences(_config(a), _config(b)),
                metrics_comparable=comparable,
                perplexity_comparable=comparable and family_a != 'classification' and has_perplexity, metrics=metrics, warnings=warnings,
                difference_definition='Metric delta is run B minus run A. Deltas require matching evaluation data, tokenizer, provenance and output protocol; training data, budgets and hardware remain explicit experimental differences.')
