"""Train and inspect the student's explicit language graph in a disposable worker."""
from __future__ import annotations

import copy
from contextlib import nullcontext
import hashlib
import math
from pathlib import Path
import platform
import time
import torch
from torch import nn
from torch.nn import functional as F

from .engine import EducationError, _atomic_json, _view, _training_config, _int, _float, _hash
from .language_model import LanguageGraph, graph_spec, attention_allowed
from .language_data import prepare_language_data
from .tokenizer import encode, decode, token_pieces, PAD_ID, BOS_ID, EOS_ID

SCHEMA_VERSION = 2
METRIC_DEFINITION = 'language_cross_entropy_v1'


def _safe(value):
    if isinstance(value, torch.Tensor):
        value = value.detach()
    value = float(value)
    return value if math.isfinite(value) else None


def _observation_json(value):
    if isinstance(value, torch.Tensor):
        return _view(value)
    if isinstance(value, dict):
        return {key: _observation_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_observation_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _parameter_gradient(value):
    # Adapted weights may be computed from trainable A/B rather than leaf tensors.
    return value.grad if isinstance(value, torch.Tensor) and (value.is_leaf or value.retains_grad) else None


def _training(value):
    base = copy.deepcopy(value)
    if base.get('optimizer') in {'adamw', 'muon'}:
        base['optimizer'] = 'adam'
    result = _training_config(base)
    result['optimizer'] = value['optimizer']
    initialization = value.get('initialization', 'default')
    if initialization not in {'default', 'xavier', 'kaiming'}:
        raise EducationError('Choose default, xavier or kaiming initialization.', 'configuration_error')
    if 'gradient_clip' in value:
        _float(value['gradient_clip'], 'gradient_clip', 0)
    for key in ('accumulation_steps', 'max_steps', 'max_tokens', 'checkpoint_interval', 'evaluation_interval'):
        if key in value:
            _int(value[key], key, 1)
    if 'warmup_steps' in value:
        _int(value['warmup_steps'], 'warmup_steps', 0)
    if 'min_lr_ratio' in value:
        _float(value['min_lr_ratio'], 'min_lr_ratio', 0, 1)
    if value.get('lr_schedule', 'constant') not in {'constant', 'linear', 'cosine'}:
        raise EducationError('Choose constant, linear or cosine lr_schedule.', 'configuration_error')
    if value.get('precision', 'float32') not in {'float32', 'bfloat16', 'float16'}:
        raise EducationError('Choose float32, bfloat16 or float16 precision.', 'configuration_error')
    if 'betas' in value:
        betas = value['betas']
        if not isinstance(betas, (list, tuple)) or len(betas) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v < 1 for v in betas):
            raise EducationError('betas must contain two finite numbers in [0, 1).', 'configuration_error')
        if value['optimizer'] == 'sgd':
            raise EducationError('betas is available for Adam and AdamW.', 'configuration_error')
    return result


def _autocast(device, precision):
    return nullcontext() if precision == 'float32' else torch.autocast(device_type=device.type, dtype=getattr(torch, precision))


def _check_precision(device, precision):
    if precision == 'float32':
        return
    if device.type == 'cpu' and precision == 'float16':
        raise EducationError('CPU float16 training is unsupported; explicitly select float32 or bfloat16.', 'precision_error')
    if device.type == 'cuda' and precision == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise EducationError('The selected CUDA device does not support bfloat16.', 'precision_error')
    try:
        # Exercise a real autocast forward/backward without consuming model RNG.
        with torch.enable_grad(), _autocast(device, precision):
            sample = torch.ones((2, 4), device=device, requires_grad=True)
            weight = torch.ones((4, 4), device=device, requires_grad=True)
            output = F.layer_norm(sample @ weight, (4,))
            F.cross_entropy(output.float(), torch.tensor([0, 1], device=device)).backward()
        if not torch.isfinite(weight.grad).all():
            raise RuntimeError('precision probe produced non-finite gradients')
    except (RuntimeError, TypeError) as error:
        raise EducationError(f'{precision} training is unavailable on {device}: {type(error).__name__}: {error}', 'precision_error') from error


def learning_rate_at(training, update, horizon):
    """Rate of the one-based optimizer update, not of a microbatch."""
    warmup = training.get('warmup_steps', 0)
    if warmup and update <= warmup:
        ratio = update / warmup
    else:
        schedule = training.get('lr_schedule', 'constant')
        progress = min(1.0, max(0.0, (update-warmup-1) / max(1, horizon-warmup-1)))
        floor = training.get('min_lr_ratio', 0)
        ratio = 1 if schedule == 'constant' else floor + (1-floor) * (1-progress if schedule == 'linear' else (1+math.cos(math.pi*progress))/2)
    return training['learning_rate'] * ratio


def _weights_fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _hardware(device):
    processor = platform.processor()
    if device.type == 'cpu' and not processor:
        try:
            processor = next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
        except (OSError, StopIteration):
            processor = None
    result = dict(device=device.type, name=torch.cuda.get_device_name(device) if device.type == 'cuda' else processor,
                  machine=platform.machine(), operating_system=platform.system(),
                  torch_version=str(torch.__version__), threads=torch.get_num_threads())
    if device.type == 'cuda':
        result.update(device_index=torch.cuda.current_device(), capability=list(torch.cuda.get_device_capability(device)))
    return result


def language_loss(logits, targets, reduction='mean'):
    """A flattened MLP predicts one target; a sequence graph predicts each real position."""
    actual = targets[:, -1] if logits.ndim == 2 else targets
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), actual.reshape(-1), ignore_index=-100, reduction=reduction)


def _evaluate(model, data, device, include_test=True, precision='float32'):
    model.eval()
    result = {}
    with torch.no_grad():
        for split, indexes in data['indices'].items():
            if split == 'test' and not include_test:
                continue
            total_loss, correct, count = 0.0, 0, 0
            for batch in indexes.split(128):
                with _autocast(device, precision):
                    logits = model(data['inputs'][batch].to(device))
                if not torch.isfinite(logits).all():
                    raise EducationError('Evaluation produced non-finite logits.', 'nonfinite')
                targets = data['targets'][batch].to(device)
                actual = targets[:, -1] if logits.ndim == 2 else targets
                mask = actual != -100
                total_loss += float(language_loss(logits.float(), targets, 'sum'))
                correct += int(((logits.argmax(-1) == actual) & mask).sum())
                count += int(mask.sum())
            mean = total_loss / count if count else None
            result[split] = dict(examples=len(indexes), count=count, loss=mean,
                                 cross_entropy=mean, accuracy=correct / count if count else None,
                                 perplexity=math.exp(mean) if mean is not None and mean < 709 else None,
                                 metric_definition=METRIC_DEFINITION)
    return result


def _parameters_before(model):
    result = {}
    for op in model.spec['operations']:
        module = model.module_for(op['id'])
        if module is not None:
            result[op['id']] = {name: _view(getattr(module, name, None)) for name in ('weight', 'bias')}
            result[op['id']]['parameters'] = {name: _view(parameter) for name, parameter in list(module.named_parameters())[:16]
                                              if name not in {'weight', 'bias'}}
    return result


def _gradients_before_clip(model):
    result = {}
    for op in model.spec['operations']:
        module = model.module_for(op['id'])
        if module is not None:
            values = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
            result[op['id']] = dict(
                weight=_view(_parameter_gradient(getattr(module, 'weight', None))),
                bias=_view(_parameter_gradient(getattr(module, 'bias', None))),
                norm=_safe(torch.stack([torch.linalg.vector_norm(value, dtype=torch.float64) for value in values]).norm()) if values else None)
            result[op['id']]['parameters'] = {name: _view(parameter.grad) for name, parameter in list(module.named_parameters())[:16]
                                              if name not in {'weight', 'bias'}}
    return result


def _layer_snapshots(model, captures, before=None, gradients=None):
    layers = []
    values = {op['id']: value for op, value in captures}
    for op, value in captures:
        first = value[0] if value.ndim else value
        finite = first.detach()[torch.isfinite(first.detach())] if first.is_floating_point() else first.detach().float().reshape(-1)
        row = dict(node_id=op['id'], kind=op['kind'], inputs=op['inputs'], params=op['params'], dtype=str(value.dtype).replace('torch.', ''), planned_dtype=op['dtype'],
                   activations=_view(first), activation_shape=list(value.shape),
                   gradients=_view(value.grad[0]) if value.requires_grad and value.grad is not None else None,
                   gradient_shape=list(value.grad.shape) if value.requires_grad and value.grad is not None else None,
                   activation_mean=_safe(finite.float().mean()) if finite.numel() else None,
                   activation_std=_safe(finite.float().std(unbiased=False)) if finite.numel() else None,
                   nonfinite_count=int((~torch.isfinite(first)).sum()) if first.is_floating_point() else 0,
                   display_limit_per_axis=64)
        if op['kind'] == 'causal_mask':
            allowed = attention_allowed(first.shape[-2], first.shape[-1], device=first.device, **op['params'])
            row['allowed'] = allowed[:64, :64].detach().cpu().tolist()
            row['masked_values_representation'] = 'null represents negative infinity in masked scores; allowed records the actual mask.'
        elif op['kind'] == 'rms_norm':
            source = values[op['inputs']['input']][0].detach().float()
            inverse = torch.rsqrt(source.square().mean(-1, keepdim=True) + op['params']['eps'])
            row['input_rms'] = _view(source.square().mean(-1).sqrt())
            row['inverse_rms'] = _view(inverse.squeeze(-1))
            row['normalized_rms'] = _view((source * inverse).square().mean(-1).sqrt())
        elif op['kind'] in {'multiply', 'add'}:
            row['input_a'] = _view(values[op['inputs']['a']][0])
            row['input_b'] = _view(values[op['inputs']['b']][0])
            row['input_a_rms'] = _view(values[op['inputs']['a']][0].float().square().mean(-1).sqrt())
            row['input_b_rms'] = _view(values[op['inputs']['b']][0].float().square().mean(-1).sqrt())
        elif op['kind'] == 'rope':
            frequencies = op['params']['base'] ** (-torch.arange(0, op['params']['rotary_dim'], 2).float() / op['params']['rotary_dim'])
            row.update(positions=list(range(value.shape[-2])), frequencies=frequencies.tolist(),
                       angles=_view(torch.arange(value.shape[-2])[:, None] * frequencies[None, :]),
                       input_values=_view(values[op['inputs']['input']][0]), pairing='adjacent_even_odd_features')
        elif op['kind'] == 'repeat_kv':
            source = values[op['inputs']['input']]
            row.update(kv_heads=source.shape[1], query_heads=value.shape[1], repeats=op['params']['repeats'],
                       kv_bytes=source.numel() * source.element_size(), unreplicated_bytes=source.numel() * source.element_size(),
                       repeated_bytes=value.numel() * value.element_size())
        module = model.module_for(op['id'])
        metadata = op.get('_execution_metadata')
        if metadata is None and hasattr(model, 'capture_metadata'):
            metadata = model.capture_metadata(op['id'])
        for key, item in (metadata or {}).items():
            if key not in row:
                row[key] = _observation_json(item)
        if module is not None:
            weight, bias = getattr(module, 'weight', None), getattr(module, 'bias', None)
            row.update(weights_before=(before or {}).get(op['id'], {}).get('weight'),
                       weights_after=_view(weight), weight_shape=list(weight.shape) if weight is not None else None,
                       weight_gradients=(gradients or {}).get(op['id'], {}).get('weight'),
                       optimizer_weight_gradients=_view(_parameter_gradient(weight)),
                       gradient_norm=(gradients or {}).get(op['id'], {}).get('norm'),
                       bias_before=(before or {}).get(op['id'], {}).get('bias'), bias_after=_view(bias),
                       bias_gradients=(gradients or {}).get(op['id'], {}).get('bias'))
            parameters = list(module.named_parameters())
            nested = [(name, parameter) for name, parameter in parameters if name not in {'weight', 'bias'}]
            if nested:
                prior = (before or {}).get(op['id'], {}).get('parameters', {})
                grads = (gradients or {}).get(op['id'], {}).get('parameters', {})
                row['parameters'] = [dict(name=name, shape=list(parameter.shape), trainable=parameter.requires_grad,
                    before=prior.get(name), after=_view(parameter), gradient=grads.get(name),
                    optimizer_gradient=_view(parameter.grad)) for name, parameter in nested[:16]]
                row['parameter_tensor_count'] = len(nested)
                row['parameter_tensor_preview_limit'] = 16
            row['stored_parameter_count'] = sum(parameter.numel() for _, parameter in parameters)
            row['trainable_parameter_count'] = sum(parameter.numel() for _, parameter in parameters if parameter.requires_grad)
        layers.append(row)
    return layers


def _snapshot(model, captures, inputs, targets, indexes, tokenizer, loss, epoch, step,
              before=None, gradients=None, update_applied=False, phase='training', gradient_clip=None):
    logits = captures[-1][1] if captures[-1][0]['id'] == model.spec['output_id'] else next(value for op, value in captures if op['id'] == model.spec['output_id'])
    first_logits = logits[0].detach()
    selected_targets = targets[:1, -1] if logits.ndim == 2 else targets[:1]
    token_losses = language_loss(logits[:1].detach(), targets[:1], 'none').reshape(selected_targets.shape)
    input_ids = inputs[0].detach().cpu().tolist()
    target_ids = targets[0].detach().cpu().tolist()
    if logits.ndim == 2:
        loss_mask = [False] * (len(target_ids)-1) + [target_ids[-1] != -100]
        displayed_losses = [None] * (len(target_ids)-1) + [_safe(token_losses[0])]
    else:
        loss_mask = (selected_targets[0] != -100).detach().cpu().tolist()
        displayed_losses = _view(token_losses[0])
    sample = dict(index=int(indexes[0]), input_ids=input_ids, inputs=input_ids,
                  input_tokens=token_pieces(input_ids, tokenizer), pieces=token_pieces(input_ids, tokenizer),
                  target_ids=target_ids, target_tokens=[tokenizer['vocab'][value] if value >= 0 else '—' for value in target_ids],
                  loss_mask=loss_mask,
                  logits=_view(first_logits), probabilities=_view(first_logits.softmax(-1)),
                  probability_shape=list(first_logits.shape), token_losses=displayed_losses,
                  active_targets=int((selected_targets != -100).sum()),
                  predicted_ids=_view(first_logits.argmax(-1)),
                  display_limit_per_axis=64)
    return dict(phase=phase, epoch=epoch, step=step, gradient_scope='batch', batch_size=len(inputs),
                update_applied=update_applied, loss_reduction='mean over non-padding targets',
                output_mode='last_target' if logits.ndim == 2 else 'all_real_positions',
                gradient_clip=gradient_clip, batch_loss=_safe(loss), sample=sample,
                layers=_layer_snapshots(model, captures, before, gradients),
                note='Captures contain actual values for the first example. Weight gradients aggregate all active targets in the batch; optimizer gradients may be clipped. Values are bounded to 64 per axis. Masked scores are null and their mask is stored separately.')


def _save_checkpoint(path, model, optimizer, request, data, epoch, next_batch, step, runtime=None):
    safe_task = {key: copy.deepcopy(value) for key, value in request['task'].items()
                 if key not in {'documents', 'text', 'conversations', 'preferences', 'arithmetic'}}
    checkpoint = dict(schema_version=SCHEMA_VERSION, family='language', metric_definition=METRIC_DEFINITION,
                      graph=model.graph, task=safe_task, tokenizer=copy.deepcopy(data['tokenizer']),
                      training=copy.deepcopy(request['training']), dataset_fingerprint=data['fingerprint'],
                      model_state={key: value.detach().cpu() for key, value in model.state_dict().items()},
                      optimizer_state=optimizer.state_dict(), epoch=epoch, next_batch=next_batch, step=step,
                      rng_state=torch.get_rng_state(),
                      cuda_rng_state=torch.cuda.get_rng_state_all() if request['training']['device'] == 'cuda' else [])
    checkpoint['runtime'] = copy.deepcopy(runtime or {})
    checkpoint['source_manifest'] = copy.deepcopy(data['preview'].get('source_manifest', []))
    checkpoint['preparation_report'] = copy.deepcopy(data['preview'].get('preparation_report', {}))
    checkpoint['source_fingerprint'] = data.get('source_fingerprint')
    checkpoint['protocol'] = data['preview']['protocol']
    if path.name == 'initial.pt' and step == 0 and not request.get('resume_from'):
        checkpoint['checkpoint_role'] = 'initial'
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('schema_version') != SCHEMA_VERSION or saved.get('family') != 'language':
        raise EducationError('This is not a supported language-graph checkpoint.', 'checkpoint_error')
    return saved


def run_training(request, output_dir, emit, should_stop):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training = _training(request.get('training', {}))
    seed = training['seed']
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if training['device'] == 'cuda' and not torch.cuda.is_available():
        raise EducationError('CUDA was requested but is unavailable. Select CPU or configure CUDA.', 'device_error')
    device = torch.device(training['device'])
    precision = training.get('precision', 'float32')
    _check_precision(device, precision)
    graph, task = request['graph'], request['task']
    spec = graph_spec(graph)
    emit(dict(type='graph', **spec))
    data = prepare_language_data(task, seed)
    preview = data['preview']
    _atomic_json(output_dir / 'dataset.json', preview)
    emit(dict(type='dataset', artifact='dataset.json', **{key: value for key, value in preview.items() if key not in {'examples', 'documents', 'tokenizer_state'}}))
    if spec['context_length'] != task['context_length']:
        raise EducationError('The token input context length differs from the dataset context length.', 'dimension_mismatch', spec['input_id'])
    if spec['vocab_size'] != data['tokenizer']['vocab_size']:
        raise EducationError(f'The tokenizer has {data["tokenizer"]["vocab_size"]} tokens; the final layer outputs {spec["vocab_size"]} logits.', 'dimension_mismatch', spec['output_id'])
    sequence = len(spec['output_shape']) == 3
    if sequence and spec['output_shape'][1] != task['context_length']:
        raise EducationError('Sequence logits must retain every input position.', 'dimension_mismatch', spec['output_id'])
    if not sequence and task.get('example_mode') == 'blocks':
        raise EducationError('Document blocks require sequence logits [batch, context, vocabulary]. Select prefix examples for a last-target MLP.', 'dimension_mismatch', spec['output_id'])
    model = LanguageGraph(graph, training.get('initialization', 'default')).to(device)
    if not any(True for _ in model.parameters()):
        raise EducationError('Add learned parameters before training this model.', 'graph_error')
    from .optimizers import make_optimizer
    optimizer = make_optimizer(model, training)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and precision == 'float16')
    accumulation = training.get('accumulation_steps', 1)
    train_indexes = data['indices']['train']
    batches_per_epoch = math.ceil(len(train_indexes) / training['batch_size'])
    horizon = training.get('max_steps', training['epochs'] * math.ceil(batches_per_epoch / accumulation))
    hardware = _hardware(device)
    runtime = dict(tokens=0, microbatches=0, elapsed_seconds=0.0, scheduler_horizon=horizon,
                   initial_weights_fingerprint=_weights_fingerprint(model), hardware=hardware,
                   precision=precision, scaler_state=scaler.state_dict(), source_counts={}, source_target_counts={}, checkpoint_timeline=[],
                   accumulation_boundary=True, pending_microbatches=0)
    epoch, next_batch, step = 0, 0, 0
    if request.get('resume_from'):
        saved = load_checkpoint(request['resume_from'])
        budget_keys = {'epochs', 'max_steps', 'max_tokens'}
        current_config = {key: value for key, value in training.items() if key not in budget_keys}
        saved_config = {key: value for key, value in saved['training'].items() if key not in budget_keys}
        if graph_spec(saved['graph']) != spec or saved['dataset_fingerprint'] != data['fingerprint'] or current_config != saved_config or saved['tokenizer'] != data['tokenizer']:
            raise EducationError('Resume requires the same graph, documents, tokenizer, splits and optimizer settings. Total epochs, max_steps and max_tokens may change, but cannot precede work already saved.', 'resume_mismatch')
        previous_runtime = saved.get('runtime', {})
        if training.get('lr_schedule', 'constant') != 'constant':
            # Extending a run never rewrites its past learning-rate curve.
            # The original horizon is retained; later updates stay at its floor.
            horizon = previous_runtime.get('scheduler_horizon', saved['training'].get('max_steps', saved['training']['epochs'] * math.ceil(batches_per_epoch / accumulation)))
        if previous_runtime.get('pending_microbatches', 0) or not previous_runtime.get('accumulation_boundary', True):
            raise EducationError('This checkpoint is not at an optimizer accumulation boundary.', 'checkpoint_error')
        model.load_state_dict(saved['model_state'])
        optimizer.load_state_dict(saved['optimizer_state'])
        runtime.update(previous_runtime)
        runtime['scheduler_horizon'] = horizon
        if runtime.get('scaler_state'):
            scaler.load_state_dict(runtime['scaler_state'])
        epoch, next_batch, step = saved['epoch'], saved['next_batch'], saved['step']
        if training['epochs'] < epoch:
            raise EducationError('The requested epoch count precedes this checkpoint.', 'resume_mismatch')
        if not previous_runtime:
            # Lot-B checkpoints predate counters. Their original protocol was
            # an unweighted epoch permutation with one update per batch.
            from collections import Counter
            for previous_epoch in range(epoch+1):
                previous_generator = torch.Generator().manual_seed(seed+previous_epoch+1)
                previous_order = train_indexes[torch.randperm(len(train_indexes), generator=previous_generator)]
                previous_batches = list(previous_order.split(training['batch_size']))
                visited = previous_batches if previous_epoch < epoch else previous_batches[:next_batch]
                for indexes in visited:
                    runtime['tokens'] += int((data['targets'][indexes] != -100).sum()) if sequence else int((data['targets'][indexes, -1] != -100).sum())
                    runtime['microbatches'] += 1
                    for source, count in Counter(data['example_sources'][int(index)] for index in indexes).items():
                        runtime['source_counts'][source] = runtime['source_counts'].get(source, 0)+count
                    for index in indexes:
                        source = data['example_sources'][int(index)]
                        count = int((data['targets'][index] != -100).sum()) if sequence else int(data['targets'][index, -1] != -100)
                        runtime['source_target_counts'][source] = runtime['source_target_counts'].get(source, 0)+count
            runtime['legacy_checkpoint_timing_unknown'] = True
        if training.get('max_steps') is not None and training['max_steps'] < step:
            raise EducationError(f'max_steps ({training["max_steps"]}) precedes the {step} optimizer updates in this checkpoint.', 'resume_mismatch')
        if training.get('max_tokens') is not None and training['max_tokens'] < runtime['tokens']:
            raise EducationError(f'max_tokens ({training["max_tokens"]}) precedes the {runtime["tokens"]} active targets in this checkpoint.', 'resume_mismatch')
        torch.set_rng_state(saved['rng_state'])
        if device.type == 'cuda' and saved.get('cuda_rng_state'):
            torch.cuda.set_rng_state_all(saved['cuda_rng_state'])
        emit(dict(type='resumed', epoch=epoch, next_batch=next_batch, step=step,
                  tokens=runtime['tokens'], microbatches=runtime['microbatches']))
    started = time.perf_counter()
    elapsed_before = runtime['elapsed_seconds']
    tokens_before = runtime['tokens']
    norm, last_lr = None, optimizer.param_groups[0]['lr']
    checkpoint = output_dir / 'checkpoint.pt'

    def counters():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        segment_elapsed = time.perf_counter()-started
        elapsed = elapsed_before + segment_elapsed
        return dict(tokens=runtime['tokens'], microbatches=runtime['microbatches'], optimizer_updates=step,
                    learning_rate=last_lr, elapsed_seconds=elapsed,
                    session_tokens=runtime['tokens']-tokens_before, session_elapsed_seconds=segment_elapsed,
                    tokens_per_second=(runtime['tokens']-tokens_before)/segment_elapsed if segment_elapsed > 0 else None,
                    precision=precision, hardware=hardware)

    def save_checkpoint(periodic=False):
        runtime.update(elapsed_seconds=counters()['elapsed_seconds'], scaler_state=scaler.state_dict())
        artifact = f'checkpoints/step-{step}.pt' if periodic else 'checkpoint.pt'
        event = dict(type='checkpoint', artifact=artifact, epoch=epoch, next_batch=next_batch, step=step,
                     tokens=runtime['tokens'], microbatches=runtime['microbatches'], accumulation_boundary=True)
        runtime['checkpoint_timeline'].append({key: value for key, value in event.items() if key != 'type'})
        _save_checkpoint(output_dir / artifact, model, optimizer, request, data, epoch, next_batch, step, runtime)
        if periodic:
            _save_checkpoint(checkpoint, model, optimizer, request, data, epoch, next_batch, step, runtime)
        emit(event)

    def evaluate_progress():
        try:
            evaluation = _evaluate(model, data, device, include_test=False, precision=precision)
        except EducationError as error:
            if error.code == 'nonfinite':
                emit(dict(type='nonfinite', step=step, epoch=epoch, stage='evaluation', message=str(error)))
            raise
        emit(dict(type='metric', step=step, epoch=epoch, phase='evaluation',
                  train_loss=evaluation['train']['loss'], validation_loss=evaluation['validation']['loss'],
                  train_accuracy=evaluation['train']['accuracy'], validation_accuracy=evaluation['validation']['accuracy'],
                  train_perplexity=evaluation['train']['perplexity'], validation_perplexity=evaluation['validation']['perplexity'],
                  metric_definition=METRIC_DEFINITION, gradient_norm_before_clip=_safe(norm) if norm is not None else None,
                  **counters()))
        model.train()

    if not request.get('resume_from'):
        initial = output_dir / 'checkpoints' / 'initial.pt'
        if initial.exists():
            from .sampling import checkpoint_source
            previous = load_checkpoint(initial)
            if (previous.get('checkpoint_role') != 'initial' or previous.get('step') != 0
                    or previous.get('dataset_fingerprint') != data['fingerprint']
                    or previous.get('graph') != request['graph']
                    or checkpoint_source(previous)['weights_fingerprint'] != runtime['initial_weights_fingerprint']):
                raise EducationError('A different initial checkpoint already exists; start a new attempt.', 'checkpoint_error')
        else:
            _save_checkpoint(initial, model, optimizer, request, data, epoch, next_batch, step, runtime)
        emit(dict(type='checkpoint', role='initial', artifact='checkpoints/initial.pt', epoch=0,
                  next_batch=0, step=0, tokens=0, microbatches=0, accumulation_boundary=True,
                  weights_fingerprint=runtime['initial_weights_fingerprint']))
    save_checkpoint()
    stopped, budget_reason = False, None
    try:
        while epoch < training['epochs']:
            generator = torch.Generator().manual_seed(seed + epoch + 1)
            if data.get('sampling_weights') is not None:
                positions = torch.multinomial(data['sampling_weights'], len(train_indexes), replacement=True, generator=generator)
                permutation = train_indexes[positions]
            else:
                permutation = train_indexes[torch.randperm(len(train_indexes), generator=generator)]
            batches = list(permutation.split(training['batch_size']))
            capture_batch = next_batch
            model.train()
            while next_batch < len(batches):
                if should_stop():
                    stopped = True
                    break
                if training.get('max_steps') is not None and step >= training['max_steps']:
                    budget_reason = 'max_steps'
                    break
                window = batches[next_batch:next_batch+accumulation]
                counts = [int((data['targets'][indexes] != -100).sum()) if sequence else int((data['targets'][indexes, -1] != -100).sum()) for indexes in window]
                active_targets = sum(counts)
                if training.get('max_tokens') is not None and runtime['tokens'] + active_targets > training['max_tokens']:
                    budget_reason = 'max_tokens'
                    break
                optimizer.zero_grad(set_to_none=True)
                capture = next_batch == capture_batch
                before = _parameters_before(model) if capture else None
                captured = None
                window_loss = 0.0
                window_primary_loss = 0.0
                window_auxiliary_loss = 0.0
                last_lr = learning_rate_at(training, step+1, horizon)
                for group in optimizer.param_groups:
                    group['lr'] = last_lr
                for offset, (indexes, count) in enumerate(zip(window, counts)):
                    inputs, targets = data['inputs'][indexes].to(device), data['targets'][indexes].to(device)
                    with _autocast(device, precision):
                        logits, captures = model(inputs, capture=True) if capture and offset == 0 else (model(inputs), None)
                        primary_loss = language_loss(logits, targets)
                        auxiliary_loss = model.auxiliary_loss(targets) if hasattr(model, 'auxiliary_loss') else primary_loss.new_zeros(())
                        loss = primary_loss + auxiliary_loss
                    if captures is not None and hasattr(model, 'capture_metadata'):
                        captures = [({**op, '_execution_metadata': _observation_json(model.capture_metadata(op['id']))}, value) for op, value in captures]
                    if not torch.isfinite(loss):
                        emit(dict(type='nonfinite', step=step, epoch=epoch+1, stage='loss', loss=None, microbatch=next_batch+offset))
                        raise EducationError('Language loss is non-finite. Inspect the graph, inputs and learning rate.', 'nonfinite')
                    scale = count/active_targets if len(window) > 1 else 1
                    scaler.scale(loss * scale).backward()
                    window_loss += float(loss.detach())*count/active_targets
                    window_primary_loss += float(primary_loss.detach())*count/active_targets
                    window_auxiliary_loss += float(auxiliary_loss.detach())*count/active_targets
                    if captures is not None:
                        captured = (captures, inputs, targets, indexes, primary_loss.detach(), auxiliary_loss.detach())
                scaler.unscale_(optimizer)
                gradients = _gradients_before_clip(model) if capture else None

                def failed_observation(label):
                    if captured is not None:
                        captures, inputs, targets, indexes, captured_loss, captured_auxiliary = captured
                        artifact = f'observations/nonfinite-{label}-{step}.json'
                        observation = _snapshot(model, captures, inputs, targets, indexes, data['tokenizer'], captured_loss, epoch+1, step,
                                                before, gradients, update_applied=False, gradient_clip=training.get('gradient_clip'))
                        observation.update(primary_loss=_safe(captured_loss), auxiliary_loss=_safe(captured_auxiliary),
                                           training_objective=_safe(captured_loss + captured_auxiliary))
                        _atomic_json(output_dir / artifact, observation)
                        emit(dict(type='observation', artifact=artifact, step=step, epoch=epoch+1, nonfinite=True))

                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
                    failed_observation('gradients')
                    emit(dict(type='nonfinite', step=step, epoch=epoch+1, stage='gradients'))
                    raise EducationError('Language gradients are non-finite. The optimizer update was not applied.', 'nonfinite')
                parameter_gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
                norm = torch.stack([torch.linalg.vector_norm(gradient, dtype=torch.float64) for gradient in parameter_gradients]).norm() if parameter_gradients else None
                if 'gradient_clip' in training:
                    try:
                        nn.utils.clip_grad_norm_(model.parameters(), training['gradient_clip'], error_if_nonfinite=True)
                    except RuntimeError as error:
                        if 'non-finite' not in str(error).lower() and 'nonfinite' not in str(error).lower():
                            raise
                        failed_observation('norm')
                        emit(dict(type='nonfinite', step=step, epoch=epoch+1, stage='gradient_norm',
                                  measured_float64_norm=_safe(norm) if norm is not None else None, message=str(error)))
                        raise EducationError(f'Gradient clipping failed ({type(error).__name__}): {error}', 'nonfinite') from error
                try:
                    scaler.step(optimizer)
                    scaler.update()
                except (OverflowError, RuntimeError) as error:
                    if 'overflow' not in str(error).lower():
                        raise
                    emit(dict(type='nonfinite', step=step, epoch=epoch+1, stage='optimizer', message=f'{type(error).__name__}: {error}'))
                    raise EducationError(f'Optimizer update overflowed: {error}', 'nonfinite') from error
                step += 1
                if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                    emit(dict(type='nonfinite', step=step, epoch=epoch+1, stage='weights'))
                    raise EducationError('The optimizer produced non-finite weights. The previous checkpoint is retained.', 'nonfinite')
                runtime['tokens'] += active_targets
                runtime['microbatches'] += len(window)
                from collections import Counter
                for source, count in Counter(data['example_sources'][int(index)] for indexes in window for index in indexes).items():
                    runtime['source_counts'][source] = runtime['source_counts'].get(source, 0) + count
                for indexes in window:
                    for index in indexes:
                        source = data['example_sources'][int(index)]
                        count = int((data['targets'][index] != -100).sum()) if sequence else int(data['targets'][index, -1] != -100)
                        runtime['source_target_counts'][source] = runtime['source_target_counts'].get(source, 0)+count
                if captured is not None:
                    captures, inputs, targets, indexes, captured_loss, captured_auxiliary = captured
                    artifact = f'observations/epoch-{epoch+1}-step-{step}.json'
                    observation = _snapshot(model, captures, inputs, targets, indexes, data['tokenizer'], captured_loss, epoch+1, step,
                                            before, gradients, update_applied=True, gradient_clip=training.get('gradient_clip'))
                    observation.update(accumulation_steps=len(window), accumulated_active_targets=active_targets,
                                       accumulated_examples=sum(len(batch) for batch in window),
                                       accumulated_loss=window_primary_loss, accumulated_objective=window_loss,
                                       primary_loss=_safe(captured_loss), auxiliary_loss=_safe(captured_auxiliary),
                                       training_objective=_safe(captured_loss + captured_auxiliary),
                                       gradient_scope='batch' if len(window) == 1 else 'accumulation_window')
                    if len(window) > 1:
                        observation['note'] = 'Activations are from the first example of the first microbatch. Activation gradients include that microbatch weight in the mean over the accumulation window. Weight gradients aggregate all active targets in the window; optimizer gradients may be clipped. Values are bounded to 64 per axis.'
                    _atomic_json(output_dir / artifact, observation)
                    emit(dict(type='observation', artifact=artifact, step=step, epoch=epoch+1, gradient_scope=observation['gradient_scope']))
                next_batch += len(window)
                emit(dict(type='metric', phase='training', step=step, epoch=epoch+1, loss=window_primary_loss, train_loss=window_primary_loss,
                          objective=window_loss, primary_loss=window_primary_loss, auxiliary_loss=window_auxiliary_loss,
                          active_targets=active_targets, accumulation_steps=len(window), gradient_norm_before_clip=_safe(norm) if norm is not None else None,
                          source_counts=dict(runtime['source_counts']), source_target_counts=dict(runtime['source_target_counts']), metric_definition=METRIC_DEFINITION, **counters()))
                if training.get('checkpoint_interval') and step % training['checkpoint_interval'] == 0:
                    save_checkpoint(periodic=True)
                if training.get('evaluation_interval') and step % training['evaluation_interval'] == 0:
                    evaluate_progress()
                if should_stop():
                    stopped = True
                    break
            if stopped or budget_reason:
                save_checkpoint()
                break
            epoch += 1
            next_batch = 0
            evaluate_progress()
            save_checkpoint()
    except (RuntimeError, MemoryError) as error:
        if isinstance(error, MemoryError) or 'out of memory' in str(error).lower():
            emit(dict(type='oom', step=step, epoch=epoch, message=f'{type(error).__name__}: {error}', checkpoint='checkpoint.pt', **counters()))
        raise
    # Validation is used throughout; test is read only after a completed run.
    try:
        evaluation = _evaluate(model, data, device, include_test=not stopped, precision=precision)
    except EducationError as error:
        if error.code == 'nonfinite':
            emit(dict(type='nonfinite', step=step, epoch=epoch, stage='final_evaluation', message=str(error)))
        raise
    except (RuntimeError, MemoryError) as error:
        if isinstance(error, MemoryError) or 'out of memory' in str(error).lower():
            emit(dict(type='oom', step=step, epoch=epoch, stage='final_evaluation',
                      message=f'{type(error).__name__}: {error}', checkpoint='checkpoint.pt', **counters()))
        raise
    result = dict(status='stopped' if stopped else 'completed', checkpoint='checkpoint.pt', family='language',
                  epoch=epoch, next_batch=next_batch, step=step, parameter_count=spec['parameter_count'],
                  metric_definition=METRIC_DEFINITION, dataset_fingerprint=data['fingerprint'],
                  source_fingerprint=data['source_fingerprint'], source_manifest=preview['source_manifest'],
                  preparation_report=preview['preparation_report'],
                  tokenizer_fingerprint=_hash(data['tokenizer']), initial_weights_fingerprint=runtime['initial_weights_fingerprint'],
                  vocab_size=data['tokenizer']['vocab_size'], tokenizer=data['tokenizer'], evaluation=evaluation,
                  output_mode='all_real_positions' if sequence else 'last_target', protocol=preview['protocol'],
                  warnings=spec['warnings'], training=training, budget_reason=budget_reason,
                  max_tokens_policy='Stop before an optimizer accumulation window would exceed active next-token target budget; no partial hidden batch.',
                  scheduler_horizon=horizon,
                  scheduler_resume_policy='The original schedule horizon is retained on resume; extensions beyond it keep the configured minimum learning-rate ratio.',
                  timing_complete=not runtime.get('legacy_checkpoint_timing_unknown', False),
                  source_counts=runtime['source_counts'], source_target_counts=runtime['source_target_counts'],
                  source_counts_definition='source_counts counts sampled training examples; source_target_counts counts their active next-token targets. Desired source weights describe example probabilities.',
                  mixture=preview['mixture'], checkpoint_timeline=runtime['checkpoint_timeline'],
                  metric_definitions=dict(loss='Mean cross-entropy over active next-token targets.',
                      accuracy='Fraction of active targets whose next token is predicted correctly.',
                      perplexity='exp(cross-entropy); compare only matching tokenizer, data and output protocol.'), **counters())
    _atomic_json(output_dir / 'evaluation.json', result)
    emit(dict(type='evaluation', artifact='evaluation.json'))
    return result


def _attention_views(captures, query=None, head=0):
    result = []
    for op, tensor in captures:
        if op['kind'] not in {'attention_scores', 'causal_mask', 'softmax'} or tensor.ndim not in {3, 4} or tensor.shape[-2] != tensor.shape[-1]:
            continue
        matrix = tensor[0]
        actual_head = 0
        if tensor.ndim == 4:
            actual_head = _int(head, 'head', 0)
            if actual_head >= matrix.shape[0]:
                raise EducationError('The selected attention head is outside this layer.', 'input_error', op['id'])
            matrix = matrix[actual_head]
        position = matrix.shape[-2] - 1 if query is None else _int(query, 'query_position', 0)
        if position >= matrix.shape[-2]:
            raise EducationError('The selected query position is outside this context.', 'input_error', op['id'])
        result.append(dict(node_id=op['id'], kind=op['kind'], head=actual_head, query_position=position,
                           values=_view(matrix[position]), key_count=matrix.shape[-1],
                           allowed=attention_allowed(matrix.shape[-2], matrix.shape[-1], **op['params'])[position, :64].tolist() if op['kind'] == 'causal_mask' else None,
                           display_limit_per_axis=64))
    return result


def _legacy_predict(checkpoint, options):
    """Generate explicitly requested tokens and inspect the initial prompt's real forward pass."""
    torch.set_num_threads(1)
    saved = load_checkpoint(checkpoint)
    model = LanguageGraph(saved['graph'])
    if saved.get('adapter_config'):
        from .adapters import apply_adapters
        model = apply_adapters(model, saved['adapter_config'])
    model.load_state_dict(saved['model_state'])
    model.eval()
    prompt = options.get('prompt', '')
    if not isinstance(prompt, str):
        raise EducationError('Enter a text prompt.', 'input_error')
    count = _int(options.get('max_new_tokens', 0), 'max_new_tokens', 0)
    temperature = _float(options.get('temperature', 1), 'temperature', 0)
    seed = _int(options.get('seed', 42), 'seed', 0)
    top_k = options.get('top_k')
    if top_k is not None:
        _int(top_k, 'top_k', 0)
    tokenizer, context_length = saved['tokenizer'], model.spec['context_length']
    ids = [BOS_ID] + encode(prompt, tokenizer)
    generated, steps, initial_captures, initial_inputs = [], [], None, None
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for number in range(max(1, count)):
            context = ids[-context_length:]
            context = [PAD_ID] * (context_length - len(context)) + context
            inputs = torch.tensor([context], dtype=torch.long)
            logits, captures = model(inputs, capture=True)
            next_logits = logits[0] if logits.ndim == 2 else logits[0, -1]
            if not torch.isfinite(next_logits).all():
                raise EducationError('Generation produced non-finite logits.', 'nonfinite')
            raw_probabilities = next_logits.softmax(-1)
            if initial_captures is None:
                initial_captures, initial_inputs = captures, inputs
                initial_logits = logits
            if count == 0:
                break
            sampling_logits = next_logits / temperature if temperature > 0 else next_logits
            effective_k = min(top_k, len(sampling_logits)) if top_k else None
            if effective_k:
                selected = sampling_logits.topk(effective_k).indices
                filtered = torch.full_like(sampling_logits, float('-inf'))
                filtered[selected] = sampling_logits[selected]
                sampling_logits = filtered
            distribution = sampling_logits.softmax(-1)
            next_id = int(next_logits.argmax()) if temperature == 0 else int(torch.multinomial(distribution, 1, generator=generator))
            if temperature == 0:
                distribution = torch.zeros_like(raw_probabilities)
                distribution[next_id] = 1
            ids.append(next_id)
            generated.append(next_id)
            values, indexes = raw_probabilities.topk(min(20, len(raw_probabilities)))
            steps.append(dict(index=number, token_id=next_id, token=tokenizer['vocab'][next_id],
                              text=decode(generated, tokenizer), probability=float(raw_probabilities[next_id]),
                              sampling_probability=float(distribution[next_id]), distribution=raw_probabilities.tolist(),
                              sampling_distribution=distribution.tolist(), effective_top_k=effective_k,
                              candidates=[dict(id=int(id), token=tokenizer['vocab'][int(id)], probability=float(value)) for id, value in zip(indexes, values)],
                              context_ids=context, context_tokens=token_pieces(context, tokenizer)))
            if next_id == EOS_ID:
                break
    initial = initial_logits[0] if initial_logits.ndim == 2 else initial_logits[0, -1]
    next_values, next_indexes = initial.softmax(-1).topk(min(20, initial.shape[-1]))
    observation = dict(phase='evaluation', update_applied=False,
                       output_mode='last_target' if initial_logits.ndim == 2 else 'all_real_positions',
                       sample=dict(input_ids=initial_inputs[0].tolist(), inputs=initial_inputs[0].tolist(),
                                   input_tokens=token_pieces(initial_inputs[0].tolist(), tokenizer), target_ids=[],
                                   probabilities=_view(initial_logits[0].softmax(-1)), logits=_view(initial_logits[0]),
                                   probability_shape=list(initial_logits[0].shape)),
                       layers=_layer_snapshots(model, initial_captures),
                       attention=_attention_views(initial_captures, options.get('query_position'), options.get('head', 0)),
                       note='This is a new evaluation forward pass on the checkpoint. No gradient or optimizer update is performed.')
    continuation = decode(generated, tokenizer)
    return dict(prompt=prompt, text=prompt + continuation, continuation=continuation,
                generated_ids=generated, steps=steps, observation=observation,
                next_token_candidates=[dict(id=int(id), token=tokenizer['vocab'][int(id)], probability=float(value)) for id, value in zip(next_indexes, next_values)],
                next_token_probabilities=initial.softmax(-1).tolist(), tokenizer=tokenizer,
                seed=seed, temperature=temperature, requested_new_tokens=count,
                stopped_on_eos=bool(generated and generated[-1] == EOS_ID), warnings=model.spec['warnings'])


def predict(checkpoint, options):
    if any(key in options for key in ('checkpoint', 'top_p', 'prompt_mode', 'use_cache', 'precision', 'quantization', 'attention_backend', 'padding_protocol', 'device')):
        from .language_inference import predict as advanced_predict
        return advanced_predict(checkpoint, options)
    return _legacy_predict(checkpoint, options)


def inspect_checkpoint(checkpoint, options):
    return predict(checkpoint, {**options, 'max_new_tokens': 0})
