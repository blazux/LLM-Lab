"""Real, offline post-training objectives for the student's language graph.

Run IDs are resolved to trusted checkpoint paths by the server, not this module.
Assistant supervision is implemented as causal fixed-context next-token examples;
this also works for an existing fixed-context MLP without leaking future tokens.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .adapters import adapter_configuration, apply_adapters, Packed4BitLinear
from .engine import EducationError, _atomic_json, _hash, _int, _float
from .language_model import LanguageGraph, graph_spec
from .post_data import prepare_post_data, fixed_context, arithmetic_reward, DATA_PROTOCOL
from .tokenizer import decode, EOS_ID


STAGES = {'sft', 'lora', 'qlora', 'dpo', 'grpo', 'distillation'}
METRIC_DEFINITIONS = {stage: 'assistant_cross_entropy_v1' for stage in ('sft', 'lora', 'qlora', 'distillation')}
METRIC_DEFINITIONS.update(dpo='preference_dpo_v1', grpo='arithmetic_grpo_v1')
RAW_TASK_FIELDS = {'documents', 'text', 'conversations', 'preferences', 'arithmetic'}


def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta):
    margin = (policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)
    return -F.logsigmoid(beta * margin).mean()


def group_advantages(rewards):
    rewards = rewards.detach()
    deviation = rewards.std(unbiased=False)
    return (rewards - rewards.mean()) / deviation if deviation > 1e-8 else torch.zeros_like(rewards)


def sampled_kl(policy_logps, reference_logps):
    difference = reference_logps - policy_logps
    return difference.exp() - difference - 1


def grpo_loss(policy_logps, old_logps, reference_logps, advantages, beta, clip=0.2):
    ratio = (policy_logps - old_logps.detach()).exp()
    if advantages.ndim < policy_logps.ndim:
        advantages = advantages.unsqueeze(-1)
    surrogate = torch.minimum(ratio * advantages.detach(), ratio.clamp(1-clip, 1+clip) * advantages.detach())
    return (-surrogate + beta * sampled_kl(policy_logps, reference_logps)).mean()


def distillation_loss(student, teacher, targets, temperature, alpha):
    hard = F.cross_entropy(student.float(), targets)
    soft = F.kl_div(F.log_softmax(student.float()/temperature, dim=-1),
                    F.softmax(teacher.detach().float()/temperature, dim=-1), reduction='batchmean') * temperature**2
    return (1-alpha) * hard + alpha * soft, hard, soft


def graph_identity(graph):
    return _hash(dict(nodes=sorted(({key: value for key, value in node.items() if key != 'position'} for node in graph.get('nodes', [])), key=lambda node: node['id']),
                      edges=sorted((dict(edge, targetHandle=edge.get('targetHandle') or 'input') for edge in graph.get('edges', [])), key=lambda edge: (edge['source'], edge['target'], edge['targetHandle']))))


def tokenizer_identity(tokenizer):
    return _hash({key: tokenizer.get(key) for key in ('type', 'vocab', 'token_bytes', 'merges', 'special_tokens')})


def model_fingerprint(model, frozen_only=False):
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return _state_fingerprint({name:value for name,value in model.state_dict().items() if not frozen_only or name not in trainable})


def _state_fingerprint(state):
    digest = hashlib.sha256()
    for name, value in state.items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(tuple(tensor.shape)).encode()); digest.update(str(tensor.dtype).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_adapted_model(saved):
    model = LanguageGraph(saved['graph'])
    apply_adapters(model, saved.get('adapter_config'))
    model.load_state_dict(saved['model_state'])
    return model


def _read(path):
    from .language_training import load_checkpoint
    return load_checkpoint(Path(path))


def preview_post_training(task, base_checkpoint, seed):
    saved = _read(base_checkpoint)
    context = graph_spec(saved['graph'])['context_length']
    return prepare_post_data(task, saved['tokenizer'], context, seed)['preview']


def _next_logits(model, inputs, capture=False):
    result = model(inputs, capture=capture)
    logits, captures = result if capture else (result, None)
    return (logits[:, -1] if logits.ndim == 3 else logits).float(), captures


def response_log_probs(model, prefix, response, context, device, capture=False, temperature=1):
    histories = [fixed_context(prefix + response[:index], context) for index in range(len(response))]
    inputs = torch.tensor(histories, dtype=torch.long, device=device)
    targets = torch.tensor(response, dtype=torch.long, device=device)
    logits, captures = _next_logits(model, inputs, capture)
    values = F.log_softmax(logits/temperature, dim=-1).gather(1, targets[:, None]).squeeze(1)
    matrix_targets = torch.full_like(inputs, -100); matrix_targets[:, -1] = targets
    return values, (inputs, matrix_targets, captures)


def _sample(model, prefix, context, options, generator, device):
    response, old_logps = [], []
    with torch.no_grad():
        for _ in range(options['grpo_max_new_tokens']):
            inputs = torch.tensor([fixed_context(prefix + response, context)], dtype=torch.long, device=device)
            logits, _ = _next_logits(model, inputs)
            logps = F.log_softmax(logits[0]/options['grpo_temperature'], -1)
            if not torch.isfinite(logps).all():
                raise EducationError('GRPO sampling produced non-finite log probabilities.', 'nonfinite')
            token = int(torch.multinomial(logps.exp(), 1, generator=generator))
            response.append(token); old_logps.append(logps[token])
            if token == EOS_ID:
                break
    return response, torch.stack(old_logps)


def _objective(model, records, data, training, device, reference=None, teacher=None, generator=None, capture=False):
    stage, context = training['stage'], data['context_length']
    if stage in {'sft', 'lora', 'qlora', 'distillation'}:
        inputs = torch.tensor([record['input_ids'] for record in records], dtype=torch.long, device=device)
        targets = torch.tensor([record['target'] for record in records], dtype=torch.long, device=device)
        logits, captures = _next_logits(model, inputs, capture)
        hard = F.cross_entropy(logits, targets)
        soft = torch.zeros((), device=device)
        loss = hard
        if stage == 'distillation':
            with torch.no_grad():
                teacher_logits, _ = _next_logits(teacher, inputs)
            loss, hard, soft = distillation_loss(logits, teacher_logits, targets, training['distillation_temperature'], training['distillation_alpha'])
        matrix_targets = torch.full_like(inputs, -100); matrix_targets[:, -1] = targets
        return loss, dict(hard_ce=float(hard.detach()), teacher_kl=float(soft.detach()),
            correct=int((logits.argmax(-1) == targets).sum()), count=len(records), tokens=len(records)), (inputs, matrix_targets, captures)
    if stage == 'dpo':
        chosen, rejected, ref_chosen, ref_rejected, details, bundle = [], [], [], [], [], None
        for index, record in enumerate(records):
            a, captured = response_log_probs(model, record['chosen_prefix'], record['chosen_ids'], context, device, capture and index == 0)
            b, _ = response_log_probs(model, record['rejected_prefix'], record['rejected_ids'], context, device)
            with torch.no_grad():
                ra, _ = response_log_probs(reference, record['chosen_prefix'], record['chosen_ids'], context, device)
                rb, _ = response_log_probs(reference, record['rejected_prefix'], record['rejected_ids'], context, device)
            chosen.append(a.sum()); rejected.append(b.sum()); ref_chosen.append(ra.sum()); ref_rejected.append(rb.sum())
            if index == 0:
                bundle = captured
            details.append(dict(chosen_log_probability=float(a.sum().detach()), rejected_log_probability=float(b.sum().detach()),
                                reference_chosen_log_probability=float(ra.sum()), reference_rejected_log_probability=float(rb.sum()),
                                chosen_tokens=len(a), rejected_tokens=len(b)))
        pc, pr, rc, rr = map(torch.stack, (chosen, rejected, ref_chosen, ref_rejected))
        loss = dpo_loss(pc, pr, rc, rr, training['dpo_beta'])
        margins = (pc-pr) - (rc-rr)
        return loss, dict(correct=int((margins > 0).sum()), count=len(records), tokens=sum(len(row['chosen_ids']) + len(row['rejected_ids']) for row in records),
                          preference_margin=float(margins.detach().mean()), pairs=details[:64]), bundle
    losses, rewards_all, groups, kl_values, bundle, token_count = [], [], [], [], None, 0
    for record in records:
        samples = [_sample(model, record['prefix_ids'], context, training, generator, device) for _ in range(training['grpo_group_size'])]
        texts = [decode(ids, data['tokenizer']) for ids, _ in samples]
        rewards = torch.tensor([arithmetic_reward(text, record['answer']) for text in texts], dtype=torch.float32, device=device)
        advantages = group_advantages(rewards)
        group = dict(prompt=record['prompt'], expected_answer=record['answer'], reward_mean=float(rewards.mean()),
                     reward_std=float(rewards.std(unbiased=False)), samples=[])
        for index, ((ids, old), text) in enumerate(zip(samples, texts)):
            current, captured = response_log_probs(model, record['prefix_ids'], ids, context, device, capture and bundle is None, training['grpo_temperature'])
            with torch.no_grad():
                frozen, _ = response_log_probs(reference, record['prefix_ids'], ids, context, device, temperature=training['grpo_temperature'])
            losses.append(grpo_loss(current, old, frozen, advantages[index], training['grpo_kl_beta'], training['grpo_clip']))
            kl = sampled_kl(current, frozen).mean()
            kl_values.append(float(kl.detach())); rewards_all.append(float(rewards[index])); token_count += len(ids)
            if bundle is None:
                bundle = captured
            if index < 64:
                group['samples'].append(dict(response_ids=ids[:64], token_count=len(ids), response=text, reward=float(rewards[index]),
                    advantage=float(advantages[index]), old_log_probability=float(old.sum()), policy_log_probability=float(current.sum().detach()),
                    reference_log_probability=float(frozen.sum()), kl_estimate=float(kl.detach())))
        groups.append(group)
    loss = torch.stack(losses).mean()
    return loss, dict(count=len(rewards_all), correct=sum(rewards_all), tokens=token_count,
        reward_mean=sum(rewards_all)/len(rewards_all), kl_estimate=sum(kl_values)/len(kl_values), groups=groups[:64],
        zero_advantage_groups=sum(group['reward_std'] == 0 for group in groups),
        policy_advantage_nonzero=any(group['reward_std'] > 0 for group in groups),
        kl_definition='Sampled exp(log_ref-log_policy) - (log_ref-log_policy) - 1 estimator on generated tokens.',
        sampling_protocol='Full-vocabulary categorical sampling at the stated temperature; EOS stops a response. No answer constraints or external reward model.'), bundle


def _evaluate(model, data, training, device, reference=None, teacher=None, include_test=True):
    model.eval()
    result = {}
    for number, (split, indexes) in enumerate(data['indices'].items()):
        if split == 'test' and not include_test:
            continue
        rows = [row for row in data['examples'] if row['split'] == split] if data['examples'] else [data['records'][index] for index in indexes]
        totals = dict(loss=0., correct=0., count=0, teacher_kl=0., reward_mean=0., kl_estimate=0.)
        generator = torch.Generator(device=device).manual_seed(training['seed'] + 100_000 + number)
        with torch.no_grad():
            for start in range(0, len(rows), training['batch_size']):
                loss, measured, _ = _objective(model, rows[start:start+training['batch_size']], data, training, device, reference, teacher, generator)
                if not torch.isfinite(loss):
                    raise EducationError('Post-training evaluation produced a non-finite objective.', 'nonfinite')
                count = measured['count']; totals['count'] += count; totals['correct'] += measured['correct']
                totals['loss'] += (measured.get('hard_ce', float(loss))) * count
                for key in ('teacher_kl', 'reward_mean', 'kl_estimate'):
                    totals[key] += measured.get(key, 0) * count
        count = totals['count']
        row = dict(count=count, loss=totals['loss']/count if count else None)
        if training['stage'] in {'dpo', 'grpo'}:
            row['preference_accuracy' if training['stage'] == 'dpo' else 'verified_reward_mean'] = totals['correct']/count if count else None
            if training['stage'] == 'grpo':
                row.update(kl_estimate=totals['kl_estimate']/count if count else None, evaluation_sampling_seed=training['seed']+100_000+number,
                    loss_definition='On-policy reevaluation has zero mean centered surrogate; this loss measures the sampled reference-KL penalty. Verified reward is the task outcome.')
        else:
            row.update(cross_entropy=row['loss'], accuracy=totals['correct']/count if count else None,
                       perplexity=math.exp(row['loss']) if count and row['loss'] < 700 else None)
            if training['stage'] == 'distillation':
                row['teacher_kl'] = totals['teacher_kl']/count if count else None
        result[split] = row
    return result


def _configuration(value):
    from .language_training import _training
    training = _training(value)
    if training['optimizer'] not in {'sgd', 'adam', 'adamw'}:
        raise EducationError('Post-training supports sgd, adam or adamw optimizers.', 'configuration_error')
    if 'betas' in training and training['optimizer'] not in {'adam', 'adamw'}:
        raise EducationError('betas is available only for Adam and AdamW post-training.', 'configuration_error')
    stage = training.get('stage')
    if stage not in STAGES:
        raise EducationError('Choose sft, lora, qlora, dpo, grpo or distillation.', 'configuration_error')
    if training.get('accumulation_steps', 1) != 1:
        raise EducationError('Post-training currently uses one batch per update; set accumulation_steps to 1.', 'configuration_error')
    if training.get('precision', 'float32') != 'float32':
        raise EducationError('This post-training path currently requires float32 compute, including the explicit four-bit dequantization path.', 'precision_error')
    if stage == 'dpo':
        training['dpo_beta'] = _float(training.get('dpo_beta'), 'dpo_beta', 0)
    if stage == 'grpo':
        training['grpo_group_size'] = _int(training.get('grpo_group_size'), 'grpo_group_size', 2)
        training['grpo_max_new_tokens'] = _int(training.get('grpo_max_new_tokens'), 'grpo_max_new_tokens', 1)
        training['grpo_temperature'] = _float(training.get('grpo_temperature'), 'grpo_temperature', 0)
        if training['grpo_temperature'] == 0:
            raise EducationError('GRPO requires a positive sampling temperature.', 'configuration_error')
        training['grpo_kl_beta'] = _float(training.get('grpo_kl_beta'), 'grpo_kl_beta', 0)
        training['grpo_clip'] = _float(training.get('grpo_clip', 0.2), 'grpo_clip', 0, 1)
    if stage == 'distillation':
        training['distillation_temperature'] = _float(training.get('distillation_temperature'), 'distillation_temperature', 0)
        if training['distillation_temperature'] == 0:
            raise EducationError('Distillation temperature must be positive.', 'configuration_error')
        training['distillation_alpha'] = _float(training.get('distillation_alpha'), 'distillation_alpha', 0, 1)
    return training


def run_post_training(request, output_dir, emit, should_stop):
    from .language_training import SCHEMA_VERSION, _parameters_before, _gradients_before_clip, _snapshot, learning_rate_at, _hardware
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    training = _configuration(request.get('training', {})); stage = training['stage']
    paths = request.get('_post_checkpoints', {})
    if not paths.get('base'):
        raise EducationError('Choose a base_run_id with a saved language model.', 'checkpoint_error')
    saved_base = _read(paths['base'])
    if not request.get('graph', {}).get('nodes') or graph_identity(request['graph']) != graph_identity(saved_base['graph']):
        raise EducationError('Load the base checkpoint construction explicitly before post-training; the project graph must match its saved architecture.', 'graph_error')
    if training['device'] == 'cuda' and not torch.cuda.is_available():
        raise EducationError('CUDA is unavailable in this worker.', 'device_error')
    torch.set_num_threads(1); torch.manual_seed(training['seed'])
    device = torch.device(training['device']); tokenizer = saved_base['tokenizer']
    context = graph_spec(saved_base['graph'])['context_length']
    required_dataset = 'preferences' if stage == 'dpo' else 'arithmetic' if stage == 'grpo' else 'conversations'
    if request['task'].get('dataset') != required_dataset:
        raise EducationError(f'{stage} requires the {required_dataset} dataset.', 'dataset_error')
    data = prepare_post_data(request['task'], tokenizer, context, training['seed'])
    resumed = _read(request['resume_from']) if request.get('resume_from') else None
    source = resumed or saved_base
    model = load_adapted_model(source)
    if stage in {'lora', 'qlora'} and not resumed:
        if saved_base.get('adapter_config'):
            raise EducationError('A new adapter stage needs a base without an existing adapter; explicitly merge or choose its original base.', 'adapter_error')
        apply_adapters(model, adapter_configuration(model, training, quantized=stage == 'qlora'))
    model.to(device)
    reference = teacher = None
    for role in ('reference', 'teacher'):
        if role == 'reference' and stage not in {'dpo', 'grpo'} or role == 'teacher' and stage != 'distillation':
            continue
        if role == 'teacher' and not paths.get(role):
            raise EducationError('Choose a teacher_run_id for distillation.', 'checkpoint_error')
        other = _read(paths.get(role, paths['base']))
        if tokenizer_identity(other['tokenizer']) != tokenizer_identity(tokenizer) or graph_spec(other['graph'])['context_length'] != context:
            raise EducationError(f'The {role} must use the same tokenizer IDs, encoding and context length.', 'checkpoint_error')
        frozen = load_adapted_model(other).to(device).eval()
        for parameter in frozen.parameters():
            parameter.requires_grad_(False)
        if role == 'reference': reference = frozen
        else: teacher = frozen
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise EducationError('The selected post-training model has no trainable parameters.', 'configuration_error')
    optimizer_type = {'sgd': torch.optim.SGD, 'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[training['optimizer']]
    options = dict(lr=training['learning_rate'], weight_decay=training['weight_decay'])
    if 'betas' in training and training['optimizer'] in {'adam','adamw'}: options['betas'] = tuple(training['betas'])
    optimizer = optimizer_type(trainable, **options)
    generator = torch.Generator(device=device).manual_seed(training['seed'])
    epoch = next_batch = step = tokens = 0
    training_rows = [row for row in data['examples'] if row['split'] == 'train'] if data['examples'] else [data['records'][index] for index in data['indices']['train']]
    horizon = training.get('max_steps', training['epochs'] * math.ceil(len(training_rows)/training['batch_size']))
    if resumed:
        excluded = {'epochs', 'max_steps', 'max_tokens'}
        if resumed.get('metric_definition') != METRIC_DEFINITIONS[stage] or resumed.get('dataset_fingerprint') != data['fingerprint'] or {key:value for key,value in resumed['training'].items() if key not in excluded} != {key:value for key,value in training.items() if key not in excluded}:
            raise EducationError('Resume needs the same post-training objective, data, base and settings; only total budgets may change.', 'resume_mismatch')
        optimizer.load_state_dict(resumed['optimizer_state']); epoch, next_batch, step = resumed['epoch'], resumed['next_batch'], resumed['step']
        tokens = resumed.get('runtime', {}).get('tokens', 0); horizon = resumed.get('runtime', {}).get('scheduler_horizon', horizon)
        if training['epochs'] < epoch or training.get('max_steps', step) < step or training.get('max_tokens', tokens) < tokens:
            raise EducationError('The requested total budget precedes the saved work.', 'resume_mismatch')
        torch.set_rng_state(resumed['rng_state']); generator.set_state(resumed['sampling_rng_state'])
        if device.type == 'cuda' and resumed.get('cuda_rng_state'): torch.cuda.set_rng_state_all(resumed['cuda_rng_state'])
        emit(dict(type='resumed', epoch=epoch, next_batch=next_batch, step=step, tokens=tokens))
    provenance = dict(base_run_id=training.get('base_run_id'), teacher_run_id=training.get('teacher_run_id'), reference_run_id=training.get('reference_run_id'),
        base_weights_fingerprint=_state_fingerprint(saved_base['model_state']), reference_weights_fingerprint=model_fingerprint(reference) if reference is not None else None,
        teacher_weights_fingerprint=model_fingerprint(teacher) if teacher is not None else None)
    initial_weights_fingerprint = (resumed or {}).get('runtime', {}).get('initial_weights_fingerprint', model_fingerprint(model))
    output_mode = 'assistant_response_log_probability_sum' if stage == 'dpo' else 'sampled_arithmetic_response' if stage == 'grpo' else 'assistant_last_target'
    hardware = _hardware(device)
    frozen_before = model_fingerprint(model, frozen_only=True)
    started = time.perf_counter(); stopped = False; budget_reason = None
    checkpoint = output_dir/'checkpoint.pt'
    emit(dict(type='graph', **model.spec)); _atomic_json(output_dir/'dataset.json', data['preview'])
    emit(dict(type='dataset', artifact='dataset.json', vocab_size=tokenizer['vocab_size'], context_length=context, dataset=request['task']['dataset'], protocol=DATA_PROTOCOL))
    if data['preview']['unknown_assistant_targets']:
        emit(dict(type='warning', code='unknown_assistant_targets', count=data['preview']['unknown_assistant_targets'], total=data['preview']['assistant_targets'], message='Some supervised answer tokens are UNK in the frozen base tokenizer. The vocabulary was not extended.'))

    def save_checkpoint(periodic=False):
        value = dict(schema_version=SCHEMA_VERSION, family='language', metric_definition=METRIC_DEFINITIONS[stage], graph=model.graph,
            tokenizer=copy.deepcopy(tokenizer), task={key:copy.deepcopy(value) for key,value in request['task'].items() if key not in RAW_TASK_FIELDS}, training=copy.deepcopy(training),
            model_state={key:value.detach().cpu() for key,value in model.state_dict().items()}, optimizer_state=optimizer.state_dict(),
            adapter_config=copy.deepcopy(getattr(model, 'adapter_config', None)), epoch=epoch, next_batch=next_batch, step=step,
            rng_state=torch.get_rng_state(), sampling_rng_state=generator.get_state(), cuda_rng_state=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
            runtime=dict(tokens=tokens, optimizer_updates=step, microbatches=step, scheduler_horizon=horizon, accumulation_boundary=True, pending_microbatches=0,
                         initial_weights_fingerprint=initial_weights_fingerprint), output_mode=output_mode,
            post_training=copy.deepcopy(provenance), dataset_fingerprint=data['fingerprint'], source_fingerprint=data['source_fingerprint'], source_manifest=data['source_manifest'], protocol=DATA_PROTOCOL)
        temporary=checkpoint.with_suffix('.tmp'); torch.save(value,temporary); temporary.replace(checkpoint)
        if periodic:
            path=output_dir/'checkpoints'/f'step-{step}.pt';path.parent.mkdir(exist_ok=True);torch.save(value,path)
        emit(dict(type='checkpoint', artifact='checkpoint.pt', epoch=epoch, next_batch=next_batch, step=step, tokens=tokens))
    save_checkpoint()
    while epoch < training['epochs']:
        order=torch.randperm(len(training_rows),generator=torch.Generator().manual_seed(training['seed']+epoch+1)).tolist()
        batches=[order[start:start+training['batch_size']] for start in range(0,len(order),training['batch_size'])]
        while next_batch < len(batches):
            if should_stop(): stopped=True;break
            if training.get('max_steps') is not None and step >= training['max_steps']: budget_reason='max_steps';break
            model.train(stage in {'sft','lora','qlora','distillation'})
            records=[training_rows[index] for index in batches[next_batch]]
            optimizer.zero_grad(set_to_none=True); before=_parameters_before(model)
            rng_before=torch.get_rng_state();sampling_before=generator.get_state()
            cuda_before=torch.cuda.get_rng_state_all() if device.type=='cuda' else []
            objective, measured, bundle=_objective(model,records,data,training,device,reference,teacher,generator,capture=True)
            if training.get('max_tokens') is not None and tokens+measured['tokens'] > training['max_tokens']:
                torch.set_rng_state(rng_before);generator.set_state(sampling_before)
                if cuda_before:torch.cuda.set_rng_state_all(cuda_before)
                budget_reason='max_tokens';emit(dict(type='budget_stop',evaluated_but_not_updated_targets=measured['tokens'],step=step));break
            if not torch.isfinite(objective):
                save_checkpoint();raise EducationError('The post-training objective is non-finite; no update was applied.', 'nonfinite')
            objective.backward(); gradients=_gradients_before_clip(model)
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in trainable):
                optimizer.zero_grad(set_to_none=True);save_checkpoint();raise EducationError('Post-training gradients are non-finite; no update was applied.', 'nonfinite')
            if 'gradient_clip' in training: torch.nn.utils.clip_grad_norm_(trainable,training['gradient_clip'])
            rate=learning_rate_at(training,step+1,horizon)
            for group in optimizer.param_groups: group['lr']=rate
            optimizer.step();step+=1;tokens+=measured['tokens'];next_batch+=1
            if next_batch == 1:
                inputs,targets,captures=bundle
                snapshot=_snapshot(model,captures,inputs,targets,torch.arange(len(inputs)),tokenizer,objective.detach(),epoch+1,step,before,gradients,update_applied=True,gradient_clip=training.get('gradient_clip'))
                snapshot.update(stage=stage,metric_definition=METRIC_DEFINITIONS[stage],post_training=measured,training_objective=float(objective.detach()),
                    primary_loss=measured.get('hard_ce'),gradient_scope='assistant_targets' if stage not in {'dpo','grpo'} else 'preference_batch' if stage=='dpo' else 'sampled_response_group',
                    loss_reduction='mean over assistant targets' if stage not in {'dpo','grpo'} else 'mean over preference pairs' if stage=='dpo' else 'mean over sampled response token means')
                snapshot['note']='Recorded activations precede this update; parameter gradients come from the stated post-training objective. Token CE is a diagnostic for the displayed token, not a DPO or GRPO objective.'
                artifact=f'observations/epoch-{epoch+1}-step-{step}.json';_atomic_json(output_dir/artifact,snapshot);emit(dict(type='observation',artifact=artifact,step=step,epoch=epoch+1,stage=stage))
            emit(dict(type='post_training_metric',step=step,epoch=epoch+1,objective=float(objective.detach()),learning_rate=rate,tokens=tokens,
                      measured={key:value for key,value in measured.items() if key not in {'groups','pairs'}}))
            if training.get('checkpoint_interval') and step%training['checkpoint_interval']==0:save_checkpoint(periodic=True)
        if stopped or budget_reason:break
        epoch+=1;next_batch=0;save_checkpoint()
        evaluation=_evaluate(model,data,training,device,reference,teacher,include_test=False)
        emit(dict(type='metric',step=step,epoch=epoch,train_loss=evaluation['train']['loss'],validation_loss=evaluation.get('validation',{}).get('loss'),metric_definition=METRIC_DEFINITIONS[stage],tokens=tokens))
    save_checkpoint()
    evaluation=_evaluate(model,data,training,device,reference,teacher)
    frozen_after=model_fingerprint(model,frozen_only=True)
    if frozen_after != frozen_before:
        raise EducationError('A frozen base parameter changed during post-training.', 'post_training_error')
    reference_after=model_fingerprint(reference) if reference is not None else None
    teacher_after=model_fingerprint(teacher) if teacher is not None else None
    if reference_after != provenance['reference_weights_fingerprint'] or teacher_after != provenance['teacher_weights_fingerprint']:
        raise EducationError('A frozen reference or teacher changed.', 'post_training_error')
    quantized = [module for module in model.modules() if isinstance(module, Packed4BitLinear)]
    floating_parameters = sum(parameter.numel() for parameter in model.parameters())
    logical_parameters = floating_parameters + sum(module.in_features*module.out_features + (module.bias.numel() if module.bias is not None else 0) for module in quantized)
    result=dict(family='language',stage=stage,metric_definition=METRIC_DEFINITIONS[stage],checkpoint='checkpoint.pt',evaluation=evaluation,
        tokenizer=copy.deepcopy(tokenizer),tokenizer_fingerprint=tokenizer_identity(tokenizer),dataset_fingerprint=data['fingerprint'],source_fingerprint=data['source_fingerprint'],protocol=DATA_PROTOCOL,
        training=training,step=step,tokens=tokens,optimizer_updates=step,microbatches=step,stopped=stopped,budget_reason=budget_reason,elapsed_seconds=time.perf_counter()-started,
        output_mode=output_mode,initial_weights_fingerprint=initial_weights_fingerprint,hardware=hardware,
        microbatch_definition='One supervised-target, preference-pair or prompt-group batch per optimizer update; not a count of individual model forwards.',
        adapter_config=copy.deepcopy(getattr(model,'adapter_config',None)),trainable_parameters=sum(parameter.numel() for parameter in trainable),
        total_parameter_count=logical_parameters, floating_parameter_count=floating_parameters,
        model_state_bytes=sum(value.numel()*value.element_size() for value in model.state_dict().values()),
        packed_four_bit_weight_bytes=sum(module.packed_weight.numel() for module in quantized), quantized_linear_count=len(quantized),
        storage_scope='Serialized model tensors only, including packed weights, scales and floating tensors; excludes optimizer, activations and allocator overhead.',frozen_state_unchanged=True,
        reference_state_unchanged=reference_after==provenance['reference_weights_fingerprint'] if reference is not None else None,
        teacher_state_unchanged=teacher_after==provenance['teacher_weights_fingerprint'] if teacher is not None else None,post_training=provenance,
        metric_definitions=dict(loss='Assistant target cross-entropy.' if stage not in {'dpo','grpo'} else 'Preference DPO logistic loss.' if stage=='dpo' else 'Sampled clipped GRPO surrogate plus sampled KL penalty.',
            perplexity='exp(assistant cross-entropy), available only for assistant-supervised objectives.'))
    _atomic_json(output_dir/'evaluation.json',result);emit(dict(type='evaluation',artifact='evaluation.json'))
    return result
