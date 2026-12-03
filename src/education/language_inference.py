"""Measured inference for explicit language graphs, including incremental raw-head KV caches."""
from __future__ import annotations

import copy
import platform
import resource
import time
import warnings

import torch
from torch import nn

from .engine import EducationError, _int, _float, _view
from .language_model import LanguageGraph, attention_allowed
from .tokenizer import encode, decode, token_pieces, PAD_ID, BOS_ID, EOS_ID
from .sampling import distributions, candidate_view, checkpoint_source


DTYPES = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}


def _options(options):
    options = dict(options)
    prompt = options.get('prompt', '')
    if not isinstance(prompt, str):
        raise EducationError('Enter a text prompt.', 'input_error')
    options.update(prompt=prompt,
                   prompt_mode=options.get('prompt_mode', 'raw'),
                   max_new_tokens=_int(options.get('max_new_tokens', 0), 'max_new_tokens', 0),
                   temperature=_float(options.get('temperature', 1), 'temperature', 0),
                   top_p=_float(options.get('top_p', 1), 'top_p', 0, 1),
                   checkpoint=options.get('checkpoint', 'final'),
                   seed=_int(options.get('seed', 42), 'seed', 0),
                   precision=options.get('precision', 'float32'),
                   quantization=options.get('quantization', 'none'),
                   attention_backend=options.get('attention_backend', 'manual'),
                   padding_protocol=options.get('padding_protocol', 'fixed_left_padding'),
                   use_cache=options.get('use_cache', False), device=options.get('device', 'cpu'))
    if options.get('top_k') is not None:
        _int(options['top_k'], 'top_k', 0)
    if options['top_p'] == 0:
        raise EducationError('Top-p must be greater than zero and at most one.', 'input_error')
    if options['checkpoint'] not in {'initial', 'final'}:
        raise EducationError('Select the saved initial or final checkpoint.', 'input_error')
    if options['prompt_mode'] not in {'raw', 'assistant'}:
        raise EducationError('Choose raw or assistant prompt format.', 'input_error')
    if options['precision'] not in DTYPES:
        raise EducationError('Choose float32, bfloat16 or float16 precision.', 'configuration_error')
    if options['quantization'] not in {'none', 'dynamic_int8'}:
        raise EducationError('Choose none or dynamic_int8 quantization.', 'configuration_error')
    if options['attention_backend'] not in {'manual', 'sdpa'}:
        raise EducationError('Choose manual or sdpa attention.', 'configuration_error')
    if options['padding_protocol'] not in {'fixed_left_padding', 'compact_causal'}:
        raise EducationError('Choose fixed_left_padding or compact_causal.', 'configuration_error')
    if not isinstance(options['use_cache'], bool):
        raise EducationError('use_cache must be true or false.', 'configuration_error')
    if options['use_cache'] and options['padding_protocol'] != 'compact_causal':
        raise EducationError('KV caching requires padding_protocol="compact_causal". Fixed left padding shifts every position; select compact_causal explicitly or disable caching.', 'unsupported_cache')
    if options['device'] not in {'cpu', 'cuda'}:
        raise EducationError('Choose cpu or cuda.', 'configuration_error')
    if options['device'] == 'cuda' and not torch.cuda.is_available():
        raise EducationError('CUDA is unavailable in this worker. Select cpu.', 'device_unavailable')
    if options['quantization'] == 'dynamic_int8' and (options['precision'] != 'float32' or options['device'] != 'cpu'):
        raise EducationError('Dynamic int8 Linear quantization requires float32 activations on CPU.', 'unsupported_precision')
    return options


def _storage(model):
    # Composite expert/conv/MTP modules also own parameters. Packed dynamic
    # Linear weights are absent from parameters(), so include them separately.
    tensors, quantized = list(model.parameters()) + list(model.buffers()), []
    packed_low_bit = [value for name, value in model.named_buffers() if name.endswith('packed_weight')]
    for module in model.modules():
        if hasattr(module, '_packed_params') and callable(getattr(module, 'weight', None)):
            value = module.weight()
            if isinstance(value, torch.Tensor) and value.is_quantized:
                tensors.append(value)
                quantized.append(value)
            bias = module.bias() if callable(getattr(module, 'bias', None)) else None
            if isinstance(bias, torch.Tensor) and not any(bias is t for t in tensors):
                tensors.append(bias)
    return dict(parameter_bytes=sum(t.numel() * t.element_size() for t in tensors),
                quantized_weight_bytes=sum(t.numel() * t.element_size() for t in quantized),
                packed_low_bit_weight_bytes=sum(t.numel() * t.element_size() for t in packed_low_bit),
                quantized_linear_count=len(quantized),
                parameter_dtypes=sorted(set(str(t.dtype) for t in tensors)),
                parameter_bytes_scope='Logical parameter tensor storage, including int8 weights and float biases; excludes allocator and packed-kernel metadata.')


def _load_model(saved):
    """Reconstruct all checkpoint modules, including adapters, before loading weights."""
    from .adapters import apply_adapters
    model = LanguageGraph(saved['graph'])
    apply_adapters(model, saved.get('adapter_config'))
    model.load_state_dict(saved['model_state'])
    return model


def _load(checkpoint, options):
    from .language_training import load_checkpoint
    prepared = time.perf_counter()
    saved = load_checkpoint(checkpoint)
    read_finished = time.perf_counter()
    model = _load_model(saved)
    model.eval()
    constructed = time.perf_counter()
    model.to(device=options['device'], dtype=DTYPES[options['precision']])
    _synchronize(options['device'])
    cast_finished = time.perf_counter()
    if options['quantization'] == 'dynamic_int8':
        if not any(isinstance(module, nn.Linear) for module in model.learned):
            raise EducationError('Dynamic int8 quantization needs at least one Linear operation.', 'unsupported_quantization')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8, inplace=False)
    model._attention_plan(options['attention_backend'])
    if options['padding_protocol'] == 'compact_causal':
        model._validate_sequence()
    model.inference_preparation = dict(checkpoint_read_seconds=read_finished-prepared,
                                       model_construct_and_state_load_seconds=constructed-read_finished,
                                       model_cast_and_device_transfer_seconds=cast_finished-constructed,
                                       quantization_and_validation_seconds=time.perf_counter()-cast_finished,
                                       total_seconds=time.perf_counter()-prepared,
                                       scope='Actual checkpoint loading, CPU model construction, dtype/device conversion and quantization; excluded from generation timing. Device conversion combines casting and any transfer.')
    return saved, model


def _synchronize(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def _memory(device):
    if device == 'cuda':
        return dict(peak_bytes=int(torch.cuda.max_memory_allocated()), scope='CUDA tensor allocator since this inference-loop reset, including process tensors already alive at reset', device='cuda')
    # ru_maxrss measures native tensors too, unlike tracemalloc. It cannot reset between scenarios.
    return dict(peak_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                scope='Worker process lifetime peak RSS; includes model loading and all preceding scenarios', device='cpu')


def _layers(model, captures):
    values = {op['id']: value for op, value in captures}
    result = []
    for op, value in captures:
        first = value[0] if value.ndim else value
        finite = first.detach()[torch.isfinite(first)] if first.is_floating_point() else first.float().reshape(-1)
        row = dict(node_id=op['id'], kind=op['kind'], inputs=op['inputs'], params=op['params'],
                   dtype=str(value.dtype), activations=_view(first), activation_shape=list(value.shape),
                   gradients=None, gradient_shape=None, nonfinite_count=int((~torch.isfinite(first)).sum()),
                   activation_mean=float(finite.float().mean()) if finite.numel() else None,
                   activation_std=float(finite.float().std(unbiased=False)) if finite.numel() else None,
                   display_limit_per_axis=64)
        row['advanced'] = copy.deepcopy(op.get('_execution_metadata', model.capture_metadata(op['id'])))
        module = model.module_for(op['id'])
        if module is not None:
            weight = getattr(module, 'weight', None)
            weight = weight() if callable(weight) else weight
            bias = getattr(module, 'bias', None)
            bias = bias() if callable(bias) else bias
            row.update(weights_before=None, weights_after=_view(weight.dequantize() if weight is not None and weight.is_quantized else weight),
                       weight_shape=list(weight.shape) if weight is not None else None,
                       weight_dtype=str(weight.dtype) if weight is not None else None,
                       weight_gradients=None, optimizer_weight_gradients=None, bias_after=_view(bias))
        if op['kind'] == 'causal_mask':
            row['allowed'] = attention_allowed(first.shape[-2], first.shape[-1], **op['params'])[:64, :64].tolist()
            row['masked_values_representation'] = 'null represents negative infinity; allowed records the actual mask.'
        if op['kind'] == 'rms_norm':
            source = values[op['inputs']['input']][0].float()
            row['input_rms'] = row['rms_before_epsilon'] = _view(source.square().mean(-1).sqrt())
            row['inverse_rms'] = _view(torch.rsqrt(source.square().mean(-1) + op['params']['eps']))
            normalized = source * torch.rsqrt(source.square().mean(-1, keepdim=True) + op['params']['eps'])
            row['normalized_rms'] = _view(normalized.square().mean(-1).sqrt())
        elif op['kind'] in {'multiply', 'add'}:
            row['input_a'] = _view(values[op['inputs']['a']][0])
            row['input_b'] = _view(values[op['inputs']['b']][0])
            row['input_a_rms'] = _view(values[op['inputs']['a']][0].float().square().mean(-1).sqrt())
            row['input_b_rms'] = _view(values[op['inputs']['b']][0].float().square().mean(-1).sqrt())
        elif op['kind'] == 'rope':
            row['positions'] = list(range(value.shape[-2]))
            row['frequencies'] = (op['params']['base'] ** (-torch.arange(0, op['params']['rotary_dim'], 2).float() / op['params']['rotary_dim'])).tolist()
            row['angles'] = _view(torch.arange(value.shape[-2])[:, None] * torch.tensor(row['frequencies'])[None, :])
            row['input_values'] = _view(values[op['inputs']['input']][0])
            row['pairing'] = 'adjacent_even_odd_features'
        elif op['kind'] == 'repeat_kv':
            source = values[op['inputs']['input']]
            row.update(kv_heads=source.shape[1], query_heads=value.shape[1], repeats=op['params']['repeats'],
                       kv_bytes=source.numel() * source.element_size(),
                       unreplicated_bytes=source.numel() * source.element_size(), repeated_bytes=value.numel() * value.element_size())
        result.append(row)
    return result


def _attention(captures, query=None, head=0):
    rows = []
    for op, tensor in captures:
        if op['kind'] not in {'attention_scores', 'causal_mask', 'softmax'} or tensor.ndim not in {3, 4}:
            continue
        actual_head = _int(head, 'head', 0) if tensor.ndim == 4 else 0
        if tensor.ndim == 4 and actual_head >= tensor.shape[1]:
            raise EducationError('The selected attention head is outside this layer.', 'input_error', op['id'])
        matrix = tensor[0, actual_head] if tensor.ndim == 4 else tensor[0]
        position = matrix.shape[-2] - 1 if query is None else _int(query, 'query_position', 0)
        if position >= matrix.shape[-2]:
            raise EducationError('The selected query is outside this prefix.', 'input_error', op['id'])
        rows.append(dict(node_id=op['id'], kind=op['kind'], head=actual_head, query_position=position,
                         values=_view(matrix[position]), key_count=matrix.shape[-1],
                         allowed=attention_allowed(matrix.shape[-2], matrix.shape[-1], **op['params'])[position, :64].tolist() if op['kind'] == 'causal_mask' else None,
                         display_limit_per_axis=64))
    return rows


def _run(saved, model, options, *, observation=True, instrument=False, forced_ids=None):
    tokenizer, width = saved['tokenizer'], model.spec['context_length']
    if options['prompt_mode'] == 'assistant':
        # Match the segment boundaries used by SFT, including BPE merges.
        ids = ([BOS_ID] + encode('user:\n', tokenizer) + encode(options['prompt'], tokenizer)
               + encode('\n', tokenizer) + encode('assistant:\n', tokenizer))
    else:
        ids = [BOS_ID] + encode(options['prompt'], tokenizer)
    generated, steps, logits_trace = [], [], []
    first_sampling = None
    cache, first_inputs, first_logits, first_captures = None, None, None, None
    totals = dict(prefill_calls=0, decode_calls=0, rebuilds=0, maximum_bytes=0)
    timings = dict(prefill_seconds=0., decode_seconds=0., rebuild_seconds=0., input_prepare_seconds=0., total_seconds=0.)
    operations = {} if instrument else None
    generator = torch.Generator(device=options['device']).manual_seed(options['seed'])
    if options['device'] == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    _synchronize(options['device'])
    started = time.perf_counter()
    with torch.inference_mode():
        for number in range(max(1, options['max_new_tokens'])):
            context = ids[-width:]
            if options['padding_protocol'] == 'fixed_left_padding':
                context = [PAD_ID] * (width - len(context)) + context
            input_started = time.perf_counter()
            inputs = torch.tensor([context], dtype=torch.long, device=options['device'])
            _synchronize(options['device'])
            timings['input_prepare_seconds'] += time.perf_counter()-input_started
            capture = observation and number == 0
            captures = None
            _synchronize(options['device'])
            forward_start = time.perf_counter()
            was_decode, rebuilt = False, False
            if options['use_cache']:
                if cache is not None and cache['positions'] < width:
                    inputs = inputs[:, -1:]
                    was_decode = True
                elif cache is not None:
                    cache = None
                    totals['rebuilds'] += 1
                    rebuilt = True
                returned = model.forward_cached(inputs, cache=cache, capture=capture,
                                                attention_backend=options['attention_backend'], profile=operations)
                if capture:
                    logits, captures, cache = returned
                else:
                    logits, cache = returned
                totals['decode_calls' if was_decode else 'prefill_calls'] += 1
                totals['maximum_bytes'] = max(totals['maximum_bytes'], model.cache_metadata(cache)['actual_bytes'])
            else:
                fn = model.forward_sequence if options['padding_protocol'] == 'compact_causal' else model
                returned = fn(inputs, capture=capture, attention_backend=options['attention_backend'], profile=operations)
                logits, captures = returned if capture else (returned, None)
                totals['prefill_calls'] += 1
            _synchronize(options['device'])
            duration = time.perf_counter() - forward_start
            timings['rebuild_seconds' if rebuilt else 'decode_seconds' if was_decode or number > 0 else 'prefill_seconds'] += duration
            next_logits = (logits[0] if logits.ndim == 2 else logits[0, -1]).float()
            if not torch.isfinite(next_logits).all():
                raise EducationError('Generation produced non-finite logits.', 'nonfinite')
            logits_trace.append(next_logits.detach().cpu())
            if first_logits is None:
                first_logits = logits.detach()
                first_inputs = inputs
                first_captures = [({**op, '_execution_metadata': model.capture_metadata(op['id'])}, value)
                                  for op, value in captures] if captures is not None else None
            filtered_distributions = distributions(next_logits, options['temperature'], options.get('top_k'), options['top_p'])
            raw = filtered_distributions['base']
            if first_sampling is None and observation:
                first_sampling = candidate_view(filtered_distributions, tokenizer, options)
            if options['max_new_tokens'] == 0:
                break
            temperature, top_k = options['temperature'], options.get('top_k')
            effective_k = min(top_k, next_logits.numel()) if top_k else None
            distribution = filtered_distributions['final']
            next_id = int(next_logits.argmax()) if temperature == 0 else int(torch.multinomial(distribution, 1, generator=generator))
            if forced_ids is not None and number < len(forced_ids):
                next_id = forced_ids[number]
            if temperature == 0:
                distribution = torch.zeros_like(raw)
                distribution[next_id] = 1
            generated.append(next_id)
            ids.append(next_id)
            values, indexes = raw.topk(min(20, raw.numel()))
            steps.append(dict(index=number, token_id=next_id, token=tokenizer['vocab'][next_id], text=decode(generated, tokenizer),
                              probability=float(raw[next_id]), sampling_probability=float(distribution[next_id]),
                              distribution=raw.cpu().tolist(), sampling_distribution=distribution.cpu().tolist(), effective_top_k=effective_k,
                              candidates=[dict(id=int(i), token=tokenizer['vocab'][int(i)], probability=float(v)) for i, v in zip(indexes, values)],
                              context_ids=context, context_tokens=token_pieces(context, tokenizer),
                              sampling=candidate_view(filtered_distributions, tokenizer, options, chosen=next_id) if observation else None))
            if next_id == EOS_ID:
                break
    _synchronize(options['device'])
    timings['total_seconds'] = time.perf_counter() - started
    timings['tokens_per_second'] = len(generated) / timings['total_seconds'] if timings['total_seconds'] else None
    timings['timing_scope'] = 'Inference loop including token sampling, result construction and optional capture; excludes loading and observation formatting.'
    timings['input_prepare_scope'] = 'Construct token tensor from Python IDs on the selected device, including allocation and any host-to-device copy; no standalone transfer estimate.'
    cache_info = model.cache_metadata(cache)
    cache_info.update(totals)
    cache_info['padding_protocol'] = options['padding_protocol']
    cache_info['storage'] = 'Unreplicated K/V tensors or a shared latent source before latent_expand; rotary/repetition/latent expansion are applied on reading. Causal convolutions and DeltaNet retain their recurrent state.'
    cache_info['context_overflow'] = 'Rebuild on the last context_length tokens, with positions reset to zero.'
    cache_info['attention_cache_positions'] = list(range(cache_info['positions'])) if options['use_cache'] else []
    runtime = dict(device=options['device'], precision=options['precision'], quantization=options['quantization'],
                   attention_backend=options['attention_backend'], padding_protocol=options['padding_protocol'],
                   torch_version=str(torch.__version__), cache=cache_info, timings=timings,
                   memory=_memory(options['device']), operations=list((operations or {}).values()),
                   preparation=getattr(model, 'inference_preparation', None),
                   operation_instrumentation=instrument, observation_capture=observation, **_storage(model))
    initial = (first_logits[0] if first_logits.ndim == 2 else first_logits[0, -1]).float()
    initial_probs = initial.softmax(-1)
    values, indexes = initial_probs.topk(min(20, initial_probs.numel()))
    observed = None
    if observation:
        observed = dict(phase='evaluation', update_applied=False,
                        output_mode='last_target' if first_logits.ndim == 2 else 'all_real_positions',
                        sample=dict(input_ids=first_inputs[0].tolist(), inputs=first_inputs[0].tolist(),
                                    input_tokens=token_pieces(first_inputs[0].tolist(), tokenizer), target_ids=[],
                                    probabilities=_view(first_logits[0].float().softmax(-1)), logits=_view(first_logits[0]), probability_shape=list(first_logits[0].shape)),
                        layers=_layers(model, first_captures), attention=_attention(first_captures, options.get('query_position'), options.get('head', 0)),
                        runtime=runtime,
                        note='Actual evaluation tensors from the initial prompt. No gradient or optimizer update is performed.')
    continuation = decode(generated, tokenizer)
    result = dict(prompt=options['prompt'], prompt_mode=options['prompt_mode'], text=options['prompt'] + continuation, continuation=continuation,
                  sampling=first_sampling, top_p=options['top_p'],
                  generated_ids=generated, steps=steps, observation=observed, tokenizer=tokenizer,
                  next_token_candidates=[dict(id=int(i), token=tokenizer['vocab'][int(i)], probability=float(v)) for i, v in zip(indexes, values)],
                  next_token_probabilities=initial_probs.cpu().tolist(), seed=options['seed'], temperature=options['temperature'],
                  requested_new_tokens=options['max_new_tokens'], stopped_on_eos=bool(generated and generated[-1] == EOS_ID),
                  warnings=model.spec['warnings'], runtime=runtime)
    return result, logits_trace


def predict(checkpoint, options):
    torch.set_num_threads(1)
    options = _options(options)
    saved, model = _load(checkpoint, options)
    try:
        result = _run(saved, model, options)[0]
        result['checkpoint_source'] = checkpoint_source(saved)
        return result
    except (RuntimeError, NotImplementedError) as error:
        raise EducationError(f'Inference failed for {options["device"]}/{options["precision"]}/{options["quantization"]}: {error}', 'inference_error') from error


def inspect_checkpoint(checkpoint, options):
    return predict(checkpoint, {**options, 'max_new_tokens': 0})


def _operator_profile(saved, model, options):
    """PyTorch operator events, allocations and copies, measured separately from timing runs."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if options['device'] == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities, profile_memory=True, record_shapes=True) as profiler:
        _run(saved, model, options, observation=False)
        _synchronize(options['device'])
    events = []
    for event in profiler.key_averages(group_by_input_shape=True):
        key = event.key
        lower = key.lower()
        transfer = 'memcpy' in lower or 'htod' in lower or 'dtoh' in lower
        copy = transfer or key in {'aten::to', 'aten::_to_copy', 'aten::copy_'}
        events.append(dict(name=key, calls=event.count, input_shapes=event.input_shapes,
                           cpu_total_microseconds=float(event.cpu_time_total),
                           cpu_self_microseconds=float(event.self_cpu_time_total),
                           device_total_microseconds=float(getattr(event, 'device_time_total', 0.)),
                           cpu_memory_bytes=int(event.cpu_memory_usage),
                           cpu_self_memory_bytes=int(event.self_cpu_memory_usage),
                           device_memory_bytes=int(getattr(event, 'device_memory_usage', 0)),
                           device_self_memory_bytes=int(getattr(event, 'self_device_memory_usage', 0)),
                           category='device_transfer' if transfer else 'tensor_copy_or_cast' if copy else 'operator'))
    events.sort(key=lambda event: event['cpu_total_microseconds'], reverse=True)
    return dict(tool='torch.profiler', activities=[str(activity) for activity in activities],
                events=events, copies_and_transfers=[event for event in events if event['category'] != 'operator'],
                scope='Separate untimed generation pass. Operator memory is net attributed allocation, not peak resident memory; nested operator times overlap and must not be summed.')


def _profile_runs(saved, model, options, repetitions):
    # Timed runs contain neither node-by-node synchronization nor profiler instrumentation.
    runs = [_run(saved, model, options, observation=False) for _ in range(repetitions)]
    result, logits = runs[-1]
    dag_result, _ = _run(saved, model, options, observation=False, instrument=True)
    timed_runs = [copy.deepcopy(row['runtime']) for row, _ in runs]
    runtime = result['runtime']
    runtime['operations'] = dag_result['runtime']['operations']
    runtime['dag_profile_scope'] = 'Separate instrumented pass; node timings are excluded from timed repetitions.'
    runtime['operator_profiler'] = _operator_profile(saved, model, options)
    return result, logits, timed_runs


def profile_checkpoint(checkpoint, options):
    """Compare declared runs and their logits on an identical baseline token trajectory."""
    torch.set_num_threads(1)
    repetitions = _int(options.get('repetitions', 1), 'repetitions')
    common = _options({**options, 'temperature': 0, 'use_cache': False, 'precision': 'float32',
                       'quantization': 'none', 'attention_backend': 'manual'})
    declared = options.get('scenarios')
    if declared is None:
        declared = [dict(name='dynamic_int8', options=dict(quantization='dynamic_int8'))]
        if common['padding_protocol'] == 'compact_causal':
            declared += [dict(name='kv_cache', options=dict(use_cache=True)), dict(name='sdpa', options=dict(attention_backend='sdpa'))]
    if not isinstance(declared, list):
        raise EducationError('scenarios must be a list of {name, options}.', 'input_error')
    saved, baseline_model = _load(checkpoint, common)
    baseline_result, baseline_logits, baseline_runs = _profile_runs(saved, baseline_model, common, repetitions)
    option_keys = ('precision', 'quantization', 'attention_backend', 'use_cache', 'padding_protocol', 'device', 'prompt_mode', 'checkpoint')
    baseline = dict(name='float32_manual_reference', options={key: common[key] for key in option_keys},
                    checkpoint_source=checkpoint_source(saved),
                    runtime=baseline_result['runtime'], runs=baseline_runs,
                    generated_ids=baseline_result['generated_ids'], continuation=baseline_result['continuation'],
                    repetitions=repetitions)
    del baseline_model
    scenarios = []
    for index, declaration in enumerate(declared):
        if not isinstance(declaration, dict) or not isinstance(declaration.get('options', {}), dict):
            scenarios.append(dict(name=f'scenario_{index + 1}', options={}, error=dict(code='input_error', message='Each scenario needs a name and an options object.')))
            continue
        name = declaration.get('name', f'scenario_{index + 1}')
        requested = {**common, **declaration.get('options', {}), 'prompt': common['prompt'],
                     'max_new_tokens': common['max_new_tokens'], 'seed': common['seed'], 'temperature': 0}
        try:
            scenario_options = _options(requested)
            if scenario_options['checkpoint'] != common['checkpoint']:
                raise EducationError('Profiling scenarios must use the same checkpoint as the reference.', 'input_error')
            if scenario_options['prompt_mode'] != common['prompt_mode']:
                raise EducationError('Profiling scenarios must use the reference prompt format.', 'input_error')
            if scenario_options['padding_protocol'] != common['padding_protocol']:
                raise EducationError('All profile scenarios must use the same padding_protocol so their inputs match.', 'input_error')
            _, model = _load(checkpoint, scenario_options)
            result, _, runs = _profile_runs(saved, model, scenario_options, repetitions)
            # Teacher forcing avoids attributing downstream context changes to numerical error.
            _, logits = _run(saved, model, scenario_options, observation=False, forced_ids=baseline_result['generated_ids'])
            differences = [(a - b).abs() for a, b in zip(baseline_logits, logits)]
            same = sum(a == b for a, b in zip(result['generated_ids'], baseline_result['generated_ids']))
            scenarios.append(dict(name=name, options={key: scenario_options[key] for key in option_keys},
                                  checkpoint_source=checkpoint_source(saved),
                                  runtime=result['runtime'], runs=runs, repetitions=repetitions,
                                  generated_ids=result['generated_ids'], continuation=result['continuation'],
                                  logit_max_abs_difference=max((float(d.max()) for d in differences), default=0.),
                                  logit_mean_abs_difference=float(torch.cat(differences).mean()) if differences else 0.,
                                  compared_logit_steps=len(differences), comparison_context='Teacher-forced baseline greedy tokens, identical prompt and padding protocol',
                                  token_matches=same, compared_tokens=max(len(result['generated_ids']), len(baseline_result['generated_ids'])),
                                  decoded_token_match=result['generated_ids'] == baseline_result['generated_ids'],
                                  decoded_text_match=result['continuation'] == baseline_result['continuation']))
        except (EducationError, RuntimeError, NotImplementedError) as error:
            scenarios.append(dict(name=name, options={key: requested.get(key) for key in option_keys},
                                  error=dict(code=getattr(error, 'code', 'inference_error'), message=str(error), node_id=getattr(error, 'node_id', None))))
    return dict(prompt=common['prompt'], requested_new_tokens=common['max_new_tokens'], seed=common['seed'], temperature=0,
                checkpoint_source=checkpoint_source(saved),
                padding_protocol=common['padding_protocol'], baseline=baseline, scenarios=scenarios,
                environment=dict(torch_version=str(torch.__version__), device=common['device'], python=platform.python_version(),
                                 cpu_threads=torch.get_num_threads(), cuda_available=torch.cuda.is_available()),
                measurement_protocol=dict(timed_repetitions=repetitions, timed_runs_instrumented=False,
                                          extra_passes=['DAG node instrumentation', 'torch.profiler operators', 'teacher-forced comparison for each variant'],
                                          sampling='greedy', warmup_before_timed_runs=False),
                notes=['Timed repetitions exclude node instrumentation, operator profiling and model loading; separate passes provide those measurements.',
                       'CPU peak RSS is a process lifetime measurement and cannot be isolated per scenario.',
                       'Float16 and bfloat16 are floating-point precision choices. Dynamic int8 quantizes Linear weights and uses float32 activations.',
                       'The first timed repetition includes kernel startup overhead; compare all repetitions on the same device.'])
