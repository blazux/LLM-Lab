"""Explicit, isolated comparison of final checkpoints from a continuous and resumed run.

This module loads saved states only. It never trains, generates text, infers an
unrecorded resume, or treats missing metadata as evidence of equivalence.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import torch


_MISSING = object()
_LIMIT = 128
_CONTROL_SETTINGS = {'epochs', 'max_steps', 'max_tokens', 'checkpoint_interval', 'evaluation_interval'}
_BASE_SETTINGS = {'batch_size', 'learning_rate', 'optimizer', 'seed', 'weight_decay', 'device'}


def _graph(value):
    if not isinstance(value, dict) or not isinstance(value.get('nodes'), list) or not isinstance(value.get('edges'), list):
        return _MISSING
    nodes = [{key: item for key, item in node.items() if key != 'position'} for node in value['nodes'] if isinstance(node, dict)]
    if not nodes or len(nodes) != len(value['nodes']):
        return _MISSING
    nodes.sort(key=lambda node: str(node.get('id', '')))
    edges = []
    for edge in value['edges']:
        if not isinstance(edge, dict) or not edge.get('source') or not edge.get('target'):
            return _MISSING
        # A missing input handle and the explicit ordinary input are identical.
        edges.append(dict(source=edge['source'], target=edge['target'], targetHandle=edge.get('targetHandle') or 'input'))
    edges.sort(key=lambda edge: json.dumps(edge, sort_keys=True))
    return dict(nodes=nodes, edges=edges)


def _fingerprint(value):
    if value is _MISSING or value is None:
        return _MISSING
    try:
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    except (TypeError, ValueError):
        return _MISSING


def _settings(value):
    if not isinstance(value, dict) or not _BASE_SETTINGS.issubset(value):
        return _MISSING
    result = {key: item for key, item in value.items() if key not in _CONTROL_SETTINGS}
    # These are effective defaults of the checkpoint-producing training code,
    # rather than guesses based on equal missing metadata.
    for key, default in dict(precision='float32', initialization='default', accumulation_steps=1,
                             lr_schedule='constant', warmup_steps=0, min_lr_ratio=0).items():
        result.setdefault(key, default)
    return result


def _integer(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _lineage(record):
    request = record.get('request', {})
    expected = request.get('resume_run_id') if isinstance(request, dict) else None
    lineage = record.get('_verification_lineage')
    if not expected or not isinstance(lineage, list) or not lineage:
        return 'unknown'
    seen = {record.get('id')}
    for ancestor in lineage:
        if not isinstance(ancestor, dict) or not ancestor.get('id') or not ancestor.get('project_id'):
            return 'unknown'
        if ancestor['id'] != expected or ancestor['id'] in seen or ancestor['project_id'] != record.get('project_id'):
            return 'different'
        seen.add(ancestor['id'])
        previous = ancestor.get('request')
        if not isinstance(previous, dict):
            return 'unknown'
        expected = previous.get('resume_run_id')
    return 'equal' if expected is None else 'unknown'


def verify_resume_equivalence(checkpoint_a: Path, checkpoint_b: Path, record_a: dict, record_b: dict) -> dict:
    """Check exact final states; A is continuous, B is resumed with traced ancestry.

    ``record_b['_verification_lineage']`` contains registry-resolved ancestors in
    direct-parent-to-root order. HTTP callers must resolve both checkpoint paths
    within the registered attempts before invoking this isolated function.
    """
    torch.set_num_threads(1)
    checks, differences = {}, []
    counts = dict(tensors_compared=0, tensor_elements_compared=0)

    def status(name, result, detail=None):
        checks[name] = dict(status=result, **({'detail': detail} if detail else {}))
        if result == 'different' and len(differences) < _LIMIT:
            differences.append(name)

    def check(name, a, b):
        if a is _MISSING or b is _MISSING or a is None or b is None:
            status(name, 'unknown', 'required_metadata_missing')
        else:
            status(name, 'equal' if a == b else 'different')

    def condition(name, value, known=True):
        status(name, ('equal' if value else 'different') if known else 'unknown')

    def compare_tree(a, b, path):
        """Compare tensors by storage bits and structured optimizer/RNG values."""
        if a is _MISSING or b is _MISSING:
            return 'unknown'
        if a is None or b is None:
            if a is b:
                return 'equal'
            if len(differences) < _LIMIT:
                differences.append(path)
            return 'different'
        if type(a) is not type(b):
            if len(differences) < _LIMIT:
                differences.append(path + '.type')
            return 'different'
        if isinstance(a, torch.Tensor):
            counts['tensors_compared'] += 1
            counts['tensor_elements_compared'] += a.numel()
            equal = a.dtype == b.dtype and a.shape == b.shape and a.layout == b.layout == torch.strided
            if equal:
                equal = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            if equal:
                equal = torch.equal(a.detach().reshape(-1).contiguous().view(torch.uint8),
                                    b.detach().reshape(-1).contiguous().view(torch.uint8))
            if not equal and len(differences) < _LIMIT:
                differences.append(path)
            return 'equal' if equal else 'different'
        if isinstance(a, dict):
            if a.keys() != b.keys():
                if len(differences) < _LIMIT:
                    differences.append(path + '.keys')
                return 'different'
            statuses = [compare_tree(a[key], b[key], path + '.' + str(key)) for key in sorted(a, key=str)]
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                if len(differences) < _LIMIT:
                    differences.append(path + '.length')
                return 'different'
            statuses = [compare_tree(aa, bb, f'{path}.{index}') for index, (aa, bb) in enumerate(zip(a, b))]
        else:
            equal = a == b
            if isinstance(a, float):
                equal = equal and math.isfinite(a) and math.isfinite(b)
            if not equal and len(differences) < _LIMIT:
                differences.append(path)
            return 'equal' if equal else 'different'
        return 'different' if 'different' in statuses else 'unknown' if 'unknown' in statuses else 'equal'

    result = dict(kind='resume_equivalence', rule_version='1', passed=False,
                  run_a=record_a.get('id'), run_b=record_b.get('id'), checks=checks,
                  differences=differences,
                  scope='Exact saved final model, optimizer and RNG states for these two recorded attempts. No training or generation is executed; this does not certify other runs or devices.')
    condition('distinct_attempts', record_a.get('id') != record_b.get('id'), bool(record_a.get('id') and record_b.get('id')))
    check('project', record_a.get('project_id'), record_b.get('project_id'))
    condition('completed_attempts', record_a.get('status') == record_b.get('status') == 'completed',
              'status' in record_a and 'status' in record_b)
    requests = [record.get('request') if isinstance(record.get('request'), dict) else {} for record in (record_a, record_b)]
    events_a = record_a.get('events')
    events_b = record_b.get('events')
    condition('continuous_reference', not requests[0].get('resume_run_id') and not any(event.get('type') == 'resumed' for event in events_a or []),
              isinstance(events_a, list) and bool(requests[0]))
    condition('resumed_attempt', bool(requests[1].get('resume_run_id')) and any(event.get('type') == 'resumed' for event in events_b or []),
              isinstance(events_b, list) and bool(requests[1]))
    status('resume_lineage', _lineage(record_b))
    saved = []
    for label, path in (('a', checkpoint_a), ('b', checkpoint_b)):
        try:
            value = torch.load(Path(path), map_location='cpu', weights_only=True)
        except Exception as error:
            status('checkpoint_' + label, 'unknown', 'checkpoint_load_failed:' + type(error).__name__)
            result.update(**counts)
            return result
        if not isinstance(value, dict) or value.get('schema_version') not in {1, 2}:
            status('checkpoint_' + label, 'unknown', 'unsupported_checkpoint_schema')
            result.update(**counts)
            return result
        saved.append(value)
        status('checkpoint_' + label, 'equal')
    a, b = saved
    family_a = 'language' if a.get('schema_version') == 2 and a.get('family') == 'language' else 'classification' if a.get('schema_version') == 1 else _MISSING
    family_b = 'language' if b.get('schema_version') == 2 and b.get('family') == 'language' else 'classification' if b.get('schema_version') == 1 else _MISSING
    check('family', family_a, family_b)
    for label, record, value, family, request in zip(('a', 'b'), (record_a, record_b), saved,
                                                   (family_a, family_b), requests):
        check('registered_family_' + label, record.get('family'), family)
        check('registered_graph_' + label, _fingerprint(_graph(request.get('graph'))), _fingerprint(_graph(value.get('graph'))))
        check('registered_training_' + label, _fingerprint(request.get('training')), _fingerprint(value.get('training')))
        observed = record.get('result') if isinstance(record.get('result'), dict) else {}
        check('registered_dataset_' + label, observed.get('dataset_fingerprint'), value.get('dataset_fingerprint'))
        for field in ('step', 'epoch', 'next_batch'):
            check(f'registered_{field}_{label}', observed.get(field), value.get(field))
    check('graph', _fingerprint(_graph(a.get('graph'))), _fingerprint(_graph(b.get('graph'))))
    check('dataset_fingerprint', a.get('dataset_fingerprint'), b.get('dataset_fingerprint'))
    check('training_settings', _fingerprint(_settings(a.get('training'))), _fingerprint(_settings(b.get('training'))))
    check('metric_definition', record_a.get('metric_definition'), record_b.get('metric_definition'))
    for field in ('step', 'epoch', 'next_batch'):
        aa, bb = a.get(field), b.get(field)
        check(field, aa if _integer(aa) else _MISSING, bb if _integer(bb) else _MISSING)
    condition('positive_updates', _integer(a.get('step'), 1) and _integer(b.get('step'), 1),
              'step' in a and 'step' in b)
    resumed_steps = [event.get('step') for event in events_b or [] if event.get('type') == 'resumed' and _integer(event.get('step'))]
    condition('progress_after_resume', bool(resumed_steps) and _integer(b.get('step')) and b['step'] > max(resumed_steps), bool(resumed_steps))
    if family_a == family_b == 'language':
        for field in ('protocol', 'source_fingerprint'):
            check(field, a.get(field), b.get(field))
        check('tokenizer', _fingerprint(a.get('tokenizer')), _fingerprint(b.get('tokenizer')))
        runtime_a = a.get('runtime') if isinstance(a.get('runtime'), dict) else {}
        runtime_b = b.get('runtime') if isinstance(b.get('runtime'), dict) else {}
        for field in ('tokens', 'microbatches', 'scheduler_horizon'):
            check(field, runtime_a.get(field), runtime_b.get(field))
        check('initial_weights_fingerprint', runtime_a.get('initial_weights_fingerprint'), runtime_b.get('initial_weights_fingerprint'))
        check('hardware', _fingerprint(runtime_a.get('hardware')), _fingerprint(runtime_b.get('hardware')))
        for label, value in (('a', runtime_a), ('b', runtime_b)):
            condition('accumulation_boundary_' + label, value.get('accumulation_boundary') is True and value.get('pending_microbatches') == 0,
                      'accumulation_boundary' in value and 'pending_microbatches' in value)
        status('scaler_state', compare_tree(runtime_a.get('scaler_state', _MISSING), runtime_b.get('scaler_state', _MISSING), 'scaler_state'))
        for field in ('source_counts', 'source_target_counts'):
            # Source target counters were added after the initial dense runtime;
            # source counts are required, target counters checked when present.
            if field == 'source_counts' or field in runtime_a or field in runtime_b:
                status(field, compare_tree(runtime_a.get(field, _MISSING), runtime_b.get(field, _MISSING), field))
    for field in ('model_state', 'optimizer_state', 'rng_state', 'cuda_rng_state'):
        status(field, compare_tree(a.get(field, _MISSING), b.get(field, _MISSING), field))
    condition('model_has_parameters', all(isinstance(value.get('model_state'), dict)
              and any(isinstance(tensor, torch.Tensor) and tensor.numel() > 0 for tensor in value['model_state'].values())
              for value in (a, b)))
    result['passed'] = all(check['status'] == 'equal' for check in checks.values())
    result.update(**counts)
    return result
