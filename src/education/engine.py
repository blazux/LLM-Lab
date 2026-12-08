"""CPU/GPU classification experiments built from an explicit student graph.

This module has no HTTP dependency. Checkpoints contain model/optimizer state and
preprocessing metadata; personal examples stay in the local run request.
"""
from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

SCHEMA_VERSION = 1
DIGITS_FILE = Path(__file__).parent / 'data' / 'digits.csv.gz'


class EducationError(ValueError):
    def __init__(self, message, code='configuration_error', node_id=None):
        super().__init__(message)
        self.code = code
        self.node_id = node_id


def _int(value, name, minimum=1, node_id=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise EducationError(f'{name} must be an integer >= {minimum}.', node_id=node_id)
    return value


def _float(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise EducationError(f'{name} must be a finite number.')
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise EducationError(f'{name} must be between {minimum} and {maximum}.')
    return float(value)


def _required(mapping, key):
    if key not in mapping:
        raise EducationError(f'Choose {key} before starting.')
    return mapping[key]


def ordered_nodes(graph):
    """Compile topology without filling nodes, edges or dimensions for the learner."""
    nodes, edges = graph.get('nodes', []), graph.get('edges', [])
    if not nodes:
        raise EducationError('The graph is empty. Add an input and connect your layers.', 'empty_graph')
    by_id = {}
    for node in nodes:
        id = node.get('id')
        if not isinstance(id, str) or not id or id in by_id:
            raise EducationError('Each node needs a distinct nonempty id.', 'graph_error', id)
        by_id[id] = node
    inputs = [node for node in nodes if node.get('kind') == 'input']
    if len(inputs) != 1:
        raise EducationError('Connect exactly one numeric input.', 'graph_error')
    incoming, outgoing = {id: [] for id in by_id}, {id: [] for id in by_id}
    for edge in edges:
        source, target = edge.get('source'), edge.get('target')
        if source not in by_id or target not in by_id:
            raise EducationError('An edge references a missing node.', 'graph_error', target)
        outgoing[source].append(target)
        incoming[target].append(source)
    start = inputs[0]['id']
    if incoming[start]:
        raise EducationError('The input cannot receive an edge.', 'graph_error', start)
    result, current, seen = [], start, set()
    while True:
        if current in seen:
            raise EducationError('This MLP chain contains a cycle.', 'graph_error', current)
        seen.add(current)
        result.append(by_id[current])
        if len(outgoing[current]) > 1 or current != start and len(incoming[current]) != 1:
            raise EducationError('Connect the MLP as one chain, with one input per layer.', 'graph_error', current)
        if not outgoing[current]:
            break
        current = outgoing[current][0]
    if len(seen) != len(nodes):
        missing = next(id for id in by_id if id not in seen)
        raise EducationError('Every node must be connected to the input.', 'graph_error', missing)
    if len(result) == 1:
        raise EducationError('Add at least one linear layer after the input.', 'graph_error', start)
    return result


def graph_spec(graph):
    """Validate dimensions without allocating tensors, so large graphs stay editable."""
    nodes = ordered_nodes(graph)
    features = _int(_required(nodes[0].get('params', {}), 'features'), 'features', node_id=nodes[0]['id'])
    current, parameters, spec = features, 0, []
    for node in nodes[1:]:
        kind, params, id = node.get('kind'), node.get('params', {}), node['id']
        if kind == 'linear':
            before = _int(_required(params, 'in_features'), 'in_features', node_id=id)
            after = _int(_required(params, 'out_features'), 'out_features', node_id=id)
            if before != current:
                raise EducationError(f'Layer expects {before} inputs; its predecessor outputs {current}.', 'dimension_mismatch', id)
            bias = params.get('bias', True)
            if not isinstance(bias, bool):
                raise EducationError('bias must be true or false.', node_id=id)
            parameters += before * after + (after if bias else 0)
            current = after
            spec.append(dict(id=id, kind=kind, in_features=before, out_features=after, bias=bias))
        elif kind == 'activation':
            name = _required(params, 'name')
            if name not in {'relu', 'tanh', 'sigmoid', 'gelu'}:
                raise EducationError('Choose relu, tanh, sigmoid or gelu.', 'configuration_error', id)
            spec.append(dict(id=id, kind=kind, name=name))
        elif kind == 'dropout':
            p = _float(_required(params, 'p'), 'dropout p', 0, 1)
            spec.append(dict(id=id, kind=kind, p=p))
        else:
            raise EducationError(f'Unsupported numeric layer: {kind}.', 'graph_error', id)
    if not any(node['kind'] == 'linear' for node in spec):
        raise EducationError('A classifier needs a linear layer producing class logits.', 'graph_error')
    return dict(input_features=features, output_features=current, parameter_count=parameters, layers=spec,
                estimated_training_bytes=parameters * 16)


class VisualMLP(nn.Module):
    def __init__(self, graph):
        super().__init__()
        self.graph = copy.deepcopy(graph)
        self.spec = graph_spec(graph)
        modules = []
        for layer in self.spec['layers']:
            if layer['kind'] == 'linear':
                module = nn.Linear(layer['in_features'], layer['out_features'], bias=layer['bias'])
            elif layer['kind'] == 'activation':
                module = {'relu': nn.ReLU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid, 'gelu': nn.GELU}[layer['name']]()
            else:
                module = nn.Dropout(layer['p'])
            modules.append(module)
        self.layers = nn.ModuleList(modules)

    def forward(self, inputs, capture=False):
        values = []
        result = inputs
        for layer, module in zip(self.spec['layers'], self.layers):
            result = module(result)
            if capture:
                if result.requires_grad:
                    result.retain_grad()
                values.append((layer, result))
        return (result, values) if capture else result


def inspect_graph(graph):
    return graph_spec(graph)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def prepare_dataset(task, seed):
    """Build deterministic stratified splits; normalize after recording raw examples."""
    dataset = _required(task, 'dataset')
    if dataset in {'mnist', 'fashion_mnist'}:
        from .image_data import prepare_image_dataset
        return prepare_image_dataset(task, seed)
    if 'augmentation' in task:
        from .image_data import augmentation_config
        if augmentation_config(task.get('augmentation')) is not None:
            raise EducationError('Affine training augmentation is available for MNIST and Fashion-MNIST 28x28 images only.', 'dataset_error')
        task = {key: value for key, value in task.items() if key != 'augmentation'}
    if dataset not in {'digits', 'circles'}:
        raise EducationError('Choose digits or circles.', 'dataset_error')
    normalization = _required(task, 'normalization')
    if normalization not in {'unit', 'none'}:
        raise EducationError('Choose unit or none for normalization.', 'dataset_error')
    train_fraction = _float(_required(task, 'train_fraction'), 'train_fraction', 0, 1)
    val_fraction = _float(_required(task, 'validation_fraction'), 'validation_fraction', 0, 1)
    if train_fraction <= 0 or train_fraction + val_fraction >= 1:
        raise EducationError('Use a positive training fraction and leave some data for test.', 'dataset_error')
    noise = _float(_required(task, 'noise'), 'noise', 0)
    _int(seed, 'seed', 0)
    classes, features = (10, 64) if dataset == 'digits' else (2, 2)
    generator = torch.Generator().manual_seed(seed)
    raw, labels = [], []
    if not task.get('only_personal', False):
        if dataset == 'digits':
            with gzip.open(DIGITS_FILE, 'rt') as source:
                for row in csv.reader(source):
                    raw.append([float(value) for value in row[:64]])
                    labels.append(int(float(row[64])))
        else:
            # Balanced concentric rings; no network or optional package required.
            for label, radius in ((0, 0.45), (1, 1.0)):
                angles = torch.rand(256, generator=generator) * (2 * math.pi)
                points = torch.stack([angles.cos(), angles.sin()], dim=1) * radius
                raw.extend(points.tolist())
                labels.extend([label] * len(points))
    assignments = [None] * len(raw)
    for item in task.get('personal_samples', []):
        values, label = item.get('inputs'), item.get('label')
        if not isinstance(values, list) or len(values) != features:
            raise EducationError(f'Each example needs {features} numeric inputs.', 'dataset_error')
        values = [_float(value, 'input') for value in values]
        if dataset == 'digits' and any(value < 0 or value > 16 for value in values):
            raise EducationError('Digit pixels must be between 0 and 16 before normalization.', 'dataset_error')
        label = _int(label, 'label', 0)
        if label >= classes:
            raise EducationError(f'The label must be between 0 and {classes-1}.', 'dataset_error')
        split = item.get('split')
        if split not in {None, 'train', 'validation', 'test'}:
            raise EducationError('Choose train, validation or test for this example.', 'dataset_error')
        raw.append(values)
        labels.append(label)
        assignments.append(split)
    if not raw:
        raise EducationError('Add labeled examples before starting.', 'dataset_error')
    inputs = torch.tensor(raw, dtype=torch.float32)
    targets = torch.tensor(labels, dtype=torch.long)
    # Split each class independently to preserve the learner's observed imbalance.
    for label in range(classes):
        indexes = [i for i, value in enumerate(labels) if value == label and assignments[i] is None]
        order = torch.randperm(len(indexes), generator=generator).tolist()
        count_train = max(1, int(len(indexes) * train_fraction)) if indexes else 0
        count_val = int(len(indexes) * val_fraction)
        for offset, position in enumerate(order):
            assignments[indexes[position]] = 'train' if offset < count_train else 'validation' if offset < count_train + count_val else 'test'
    # Noise is feature noise in raw input units, applied only to training data.
    # Validation/test stay unchanged so noisy training is evaluated independently.
    if noise:
        mask = torch.tensor([split == 'train' for split in assignments])
        perturbation = torch.randn(inputs.shape, generator=generator) * noise
        inputs[mask] += perturbation[mask]
        if dataset == 'digits':
            inputs.clamp_(0, 16)
    raw = inputs.clone()
    if dataset == 'digits' and normalization == 'unit':
        inputs = inputs / 16.0
    indices = {split: torch.tensor([i for i, value in enumerate(assignments) if value == split], dtype=torch.long)
               for split in ('train', 'validation', 'test')}
    if not len(indices['train']):
        raise EducationError('The training split is empty. Assign training examples.', 'dataset_error')
    counts = {split: {str(label): int((targets[index] == label).sum()) for label in range(classes)}
              for split, index in indices.items()}
    fingerprint = _hash(dict(task=task, seed=seed, assignments=assignments, raw_inputs=raw.tolist(), targets=labels, data_version='uci-digits-1797-v1' if dataset == 'digits' else 'concentric-circles-512-v1'))
    return dict(inputs=inputs, raw=raw, targets=targets, indices=indices, assignments=assignments,
                classes=classes, features=features, class_counts=counts, fingerprint=fingerprint,
                source='UCI Optical Recognition of Handwritten Digits · scikit-learn 8×8 subset' if dataset == 'digits' else 'Synthetic concentric circles')


def _dataset_summary(task, data):
    image = data.get('image', dict(width=8, height=8, pixel_max=16) if task['dataset'] == 'digits' else None)
    return dict(dataset=task['dataset'], source=data['source'], input_features=data['features'],
                classes=data['classes'], normalization=task['normalization'], noise=task['noise'],
                noise_scope='train', fingerprint=data['fingerprint'],
                splits={name: len(index) for name, index in data['indices'].items()},
                class_counts=data['class_counts'], total_examples=len(data['targets']), examples=[], image=image,
                class_labels=data.get('class_labels', [str(value) for value in range(data['classes'])]),
                protocol=data.get('protocol', 'stratified_three_way_split_v1'),
                official_splits=data.get('official_splits'), split_scope=data.get('split_scope'),
                augmentation=data.get('augmentation'))


def _image_metadata(task):
    if task['dataset'] in {'mnist', 'fashion_mnist'}:
        from .image_data import RESOURCES
        return dict(image=dict(width=28, height=28, pixel_max=255),
                    class_labels=copy.deepcopy(RESOURCES[task['dataset']]['class_labels']))
    return dict(image=dict(width=8, height=8, pixel_max=16) if task['dataset'] == 'digits' else None,
                class_labels=[str(value) for value in range(10 if task['dataset'] == 'digits' else 2)])


def preview_dataset(task, seed):
    """Return metadata only; image examples are fetched through a bounded page."""
    return _dataset_summary(task, prepare_dataset(task, seed))


def dataset_examples(task, seed, offset=0, limit=12, split=None, label=None):
    offset, limit = _int(offset, 'offset', 0), _int(limit, 'limit', 1)
    if limit > 64:
        raise EducationError('Request at most 64 examples per page.', 'input_error')
    if split not in {None, 'train', 'validation', 'test'}:
        raise EducationError('Choose train, validation or test.', 'input_error')
    data = prepare_dataset(task, seed)
    if label is not None:
        _int(label, 'label', 0)
        if label >= data['classes']:
            raise EducationError('The selected label does not belong to this dataset.', 'input_error')
    indexes = data['indices'][split] if split else torch.arange(len(data['targets']))
    if label is not None:
        indexes = indexes[data['targets'][indexes] == label]
    total = len(indexes)
    selected = indexes[offset:offset+limit]
    # Float preprocessing is performed only for this requested page.
    raw, normalized = data['raw'][selected], data['inputs'][selected]
    examples = [dict(index=int(index), inputs=raw[position].tolist(), normalized_inputs=normalized[position].tolist(),
                     label=int(data['targets'][index]), split=data['assignments'][index])
                for position, index in enumerate(selected)]
    metadata = _dataset_summary(task, data)
    return dict(examples=examples, offset=offset, limit=limit, total=total,
                next_offset=offset+len(examples) if offset+len(examples) < total else None,
                fingerprint=data['fingerprint'], image=metadata['image'], class_labels=metadata['class_labels'])


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    os.replace(temporary, path)


def _save_checkpoint(path, model, optimizer, request, fingerprint, epoch, batch, step, augmentation=None):
    safe_task = {key: copy.deepcopy(value) for key, value in request['task'].items() if key != 'personal_samples'}
    value = dict(schema_version=SCHEMA_VERSION, graph=model.graph, task=safe_task,
                 **_image_metadata(request['task']),
                 training=copy.deepcopy(request['training']), dataset_fingerprint=fingerprint,
                 model_state={key: item.detach().cpu() for key, item in model.state_dict().items()},
                 optimizer_state=optimizer.state_dict(), epoch=epoch, next_batch=batch, step=step,
                 rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state_all() if request['training']['device'] == 'cuda' and torch.cuda.is_available() else [])
    if augmentation is not None:
        value['augmentation'] = copy.deepcopy(augmentation)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def _load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('schema_version') != SCHEMA_VERSION:
        raise EducationError('Unsupported checkpoint format.', 'checkpoint_error')
    return checkpoint


def _normalization(task, inputs):
    divisor = 16.0 if task['dataset'] == 'digits' else 255.0 if task['dataset'] in {'mnist', 'fashion_mnist'} else None
    return inputs / divisor if divisor is not None and task['normalization'] == 'unit' else inputs


def _evaluate(model, data, device, splits=None):
    was_training = model.training
    model.eval()
    result = {}
    try:
        with torch.no_grad():
            for name in data['indices'] if splits is None else splits:
                indices = data['indices'][name]
                count = len(indices)
                confusion = torch.zeros(data['classes'], data['classes'], dtype=torch.long)
                total_loss, correct = 0.0, 0
                # Batch evaluation is independent of the student training batch size.
                for batch in indices.split(256):
                    logits = model(data['inputs'][batch].to(device))
                    if not torch.isfinite(logits).all():
                        raise EducationError('Evaluation produced non-finite logits.', 'nonfinite')
                    targets = data['targets'][batch].to(device)
                    total_loss += float(F.cross_entropy(logits, targets, reduction='sum'))
                    predictions = logits.argmax(-1)
                    correct += int((predictions == targets).sum())
                    pairs = targets.cpu()*data['classes'] + predictions.cpu()
                    confusion += torch.bincount(pairs, minlength=data['classes']**2).reshape(data['classes'], data['classes'])
                result[name] = dict(count=count, loss=total_loss / count if count else None,
                                    accuracy=correct / count if count else None,
                                    confusion_matrix=confusion.tolist(), confusion_axes=dict(rows='actual', columns='predicted'))
        return result
    finally:
        model.train(was_training)


def _view(tensor, limit=64):
    if tensor is None:
        return None
    value = tensor.detach().cpu()
    if value.ndim == 0:
        return float(value) if torch.isfinite(value) else None
    for dimension in range(value.ndim):
        value = value.narrow(dimension, 0, min(value.shape[dimension], limit))
    # Failed calculations remain JSON serializable, with nonfinite values explicit.
    return _json_tensor(value)


def _json_tensor(tensor):
    if tensor.ndim == 0:
        value = float(tensor)
        return value if math.isfinite(value) else None
    return [_json_tensor(item) for item in tensor]


def _snapshot(model, captures, before, batch_inputs, batch_raw, batch_targets, batch_indices, epoch, step, gradient_scope='batch', update_applied=True, original_inputs=None, augmentation=None):
    layers = []
    for offset, ((spec, output), module) in enumerate(zip(captures, model.layers)):
        layer = dict(node_id=spec['id'], kind=spec['kind'], activations=_view(output[0]),
                     activation_shape=list(output.shape), gradients=_view(output.grad[0] if output.grad is not None else None),
                     gradient_shape=list(output.grad.shape) if output.grad is not None else None)
        if isinstance(module, nn.Linear):
            prior = before[offset]
            layer.update(weights_before=_view(prior['weight']), weights_after=_view(module.weight),
                         weight_gradients=_view(module.weight.grad), weight_shape=list(module.weight.shape),
                         bias_before=_view(prior['bias']), bias_after=_view(module.bias),
                         bias_gradients=_view(module.bias.grad if module.bias is not None else None))
        layer['display_limit_per_axis'] = 64
        layers.append(layer)
    result = dict(epoch=epoch, step=step, phase='training', gradient_scope=gradient_scope,
                loss_reduction='mean', batch_size=len(batch_inputs), update_applied=update_applied,
                batch_loss=float(F.cross_entropy(captures[-1][1].detach(), batch_targets)),
                batch_indices=batch_indices.tolist(), batch_labels=batch_targets.detach().cpu().tolist(),
                sample=dict(index=int(batch_indices[0]), inputs=batch_raw[0].tolist(),
                            normalized_inputs=batch_inputs[0].detach().cpu().tolist(), label=int(batch_targets[0]),
                            logits=captures[-1][1][0].detach().cpu().tolist(),
                            probabilities=captures[-1][1][0].detach().softmax(-1).cpu().tolist(),
                            predicted_label=int(captures[-1][1][0].detach().argmax()),
                            loss=float(F.cross_entropy(captures[-1][1][0].detach().unsqueeze(0), batch_targets[:1]))),
                layers=layers, note=('Activations and gradients describe the forward/backward pass before this optimizer update. Weights show this update before and after. ' if update_applied else 'Activations and gradients describe the failed backward pass. The optimizer update was not applied. ') + 'Tensor views show at most 64 entries per axis; complete model weights are in the checkpoint.')
    if original_inputs is not None:
        result['sample']['original_inputs'] = original_inputs[0].tolist()
    if augmentation is not None:
        metadata = {key: copy.deepcopy(value) for key, value in augmentation.items() if key not in {'applied', 'sample_parameters'}}
        result['augmentation'] = metadata
        result['sample']['augmentation'] = dict(applied=augmentation['applied'][0], parameters=augmentation['sample_parameters'][0],
                                              parameter_order=augmentation['parameter_order'], epoch=augmentation['epoch'],
                                              protocol=augmentation['protocol'])
    return result


def _decision_boundary(model, task, device):
    if task['dataset'] != 'circles':
        return None
    axis = torch.linspace(-1.5, 1.5, 41)
    points = torch.cartesian_prod(axis, axis)
    model.eval()
    with torch.no_grad():
        probabilities = torch.cat([model(batch.to(device)).softmax(-1).cpu() for batch in points.split(256)])
    return dict(points=points.tolist(), predictions=probabilities.argmax(-1).tolist(), probabilities=probabilities.tolist(), resolution=41,
                axes=dict(x=[-1.5, 1.5], y=[-1.5, 1.5]))


def _training_config(value):
    result = copy.deepcopy(value)
    for key in ('epochs', 'batch_size'):
        _int(_required(value, key), key)
    _int(_required(value, 'seed'), 'seed', 0)
    _float(_required(value, 'learning_rate'), 'learning_rate', 0)
    _float(_required(value, 'weight_decay'), 'weight_decay', 0)
    if _required(value, 'optimizer') not in {'sgd', 'adam'}:
        raise EducationError('Choose sgd or adam.')
    if _required(value, 'device') not in {'cpu', 'cuda'}:
        raise EducationError('Choose cpu or cuda.')
    return result


def run_training(request: dict, output_dir: Path, emit: Callable, should_stop: Callable) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training = _training_config(_required(request, 'training'))
    seed = training['seed']
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if training['device'] == 'cuda' and not torch.cuda.is_available():
        raise EducationError('CUDA was requested but is unavailable. Select CPU or configure CUDA.', 'device_error')
    device = torch.device(training['device'])
    task, graph = _required(request, 'task'), _required(request, 'graph')
    spec = graph_spec(graph)
    emit(dict(type='graph', **spec))
    data = prepare_dataset(task, seed)
    preview = _dataset_summary(task, data)
    _atomic_json(output_dir / 'dataset.json', preview)
    emit(dict(type='dataset', artifact='dataset.json', **{key: value for key, value in preview.items() if key != 'examples'}))
    if spec['input_features'] != data['features']:
        raise EducationError(f'The dataset has {data["features"]} inputs; the graph expects {spec["input_features"]}.', 'dimension_mismatch', ordered_nodes(graph)[0]['id'])
    if spec['output_features'] != data['classes']:
        raise EducationError(f'The dataset has {data["classes"]} classes; the graph outputs {spec["output_features"]} logits.', 'dimension_mismatch', spec['layers'][-1]['id'])
    model = VisualMLP(graph).to(device)
    optimizer_type = torch.optim.Adam if training['optimizer'] == 'adam' else torch.optim.SGD
    optimizer = optimizer_type(model.parameters(), lr=training['learning_rate'], weight_decay=training['weight_decay'])
    epoch, next_batch, step = 0, 0, 0
    if request.get('resume_from'):
        saved = _load_checkpoint(Path(request['resume_from']))
        current_config = {key: value for key, value in training.items() if key != 'epochs'}
        saved_config = {key: value for key, value in saved['training'].items() if key != 'epochs'}
        if graph_spec(saved['graph']) != graph_spec(graph) or saved['dataset_fingerprint'] != data['fingerprint'] or current_config != saved_config:
            raise EducationError('Resume requires the same graph, data, split, optimizer and settings; only the total number of epochs may change.', 'resume_mismatch')
        model.load_state_dict(saved['model_state'])
        optimizer.load_state_dict(saved['optimizer_state'])
        epoch, next_batch, step = saved['epoch'], saved['next_batch'], saved['step']
        if training['epochs'] < epoch:
            raise EducationError('The requested epoch count precedes this checkpoint.', 'resume_mismatch')
        torch.set_rng_state(saved['rng_state'])
        if device.type == 'cuda' and saved.get('cuda_rng_state'):
            torch.cuda.set_rng_state_all(saved['cuda_rng_state'])
        emit(dict(type='resumed', epoch=epoch, next_batch=next_batch, step=step))
    checkpoint_path = output_dir / 'checkpoint.pt'
    _save_checkpoint(checkpoint_path, model, optimizer, request, data['fingerprint'], epoch, next_batch, step, data.get('augmentation'))
    emit(dict(type='checkpoint', artifact='checkpoint.pt', epoch=epoch, step=step))

    def emit_evaluation_metrics(stage):
        values = _evaluate(model, data, device, splits=('train', 'validation'))
        emit(dict(type='metric', step=step, epoch=epoch, phase='evaluation', evaluation_stage=stage,
                  train_loss=values['train']['loss'], validation_loss=values['validation']['loss'],
                  train_accuracy=values['train']['accuracy'], validation_accuracy=values['validation']['accuracy'],
                  train_count=values['train']['count'], validation_count=values['validation']['count']))
        return values

    # Measure these exact weights before any update. A resumed checkpoint keeps
    # its actual step and epoch; it is never presented as a fresh initialization.
    emit_evaluation_metrics('resumed_checkpoint' if request.get('resume_from') else 'initial')
    stopped = False
    last_evaluation = None
    train_indices = data['indices']['train']
    while epoch < training['epochs']:
        generator = torch.Generator().manual_seed(seed + epoch + 1)
        permutation = train_indices[torch.randperm(len(train_indices), generator=generator)]
        batches = list(permutation.split(training['batch_size']))
        model.train()
        observation_batch = next_batch
        for batch_number in range(next_batch, len(batches)):
            if should_stop():
                stopped = True
                break
            indexes = batches[batch_number]
            augmented = data['inputs'].training_batch(indexes, epoch, device=device) if data.get('augmentation') is not None else None
            batch_inputs = augmented['inputs'] if augmented is not None else data['inputs'][indexes].to(device)
            batch_targets = data['targets'][indexes].to(device)
            optimizer.zero_grad(set_to_none=True)
            capture = batch_number == observation_batch
            before = [{name: parameter.detach().clone() if parameter is not None else None for name, parameter in
                       [('weight', getattr(module, 'weight', None)), ('bias', getattr(module, 'bias', None))]}
                      for module in model.layers] if capture else None
            logits, captures = model(batch_inputs, capture=True) if capture else (model(batch_inputs), None)
            loss = F.cross_entropy(logits, batch_targets)
            if not torch.isfinite(loss):
                emit(dict(type='nonfinite', step=step, epoch=epoch+1, stage='loss', loss=None))
                raise EducationError('The loss is non-finite. Inspect the learning rate, data and preceding observations.', 'nonfinite')
            loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
                if capture:
                    artifact = f'observations/nonfinite-{step}.json'
                    observation = _snapshot(model, captures, before, batch_inputs, augmented['raw_inputs'] if augmented is not None else data['raw'][indexes], batch_targets, indexes, epoch+1, step, update_applied=False,
                                            original_inputs=augmented['original_inputs'] if augmented is not None else None,
                                            augmentation=augmented['augmentation'] if augmented is not None else None)
                    _atomic_json(output_dir / artifact, observation)
                    emit(dict(type='observation', artifact=artifact, epoch=epoch+1, step=step, nonfinite=True))
                emit(dict(type='nonfinite', step=step, epoch=epoch+1, stage='gradients'))
                raise EducationError('The gradients are non-finite. The optimizer update was not applied.', 'nonfinite')
            try:
                optimizer.step()
            except (RuntimeError, OverflowError) as error:
                if 'overflow' not in str(error).lower():
                    raise
                emit(dict(type='nonfinite', step=step, epoch=epoch+1, stage='optimizer', message=f'{type(error).__name__}: {error}'))
                raise EducationError(f'Optimizer update failed ({type(error).__name__}): {error}', 'nonfinite') from error
            step += 1
            if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                emit(dict(type='nonfinite', step=step, epoch=epoch+1, stage='weights'))
                raise EducationError('The optimizer produced non-finite weights. The previous checkpoint remains available.', 'nonfinite')
            if capture:
                artifact = f'observations/epoch-{epoch+1}-step-{step}.json'
                observation = _snapshot(model, captures, before, batch_inputs, augmented['raw_inputs'] if augmented is not None else data['raw'][indexes], batch_targets, indexes, epoch+1, step,
                                        original_inputs=augmented['original_inputs'] if augmented is not None else None,
                                        augmentation=augmented['augmentation'] if augmented is not None else None)
                _atomic_json(output_dir / artifact, observation)
                emit(dict(type='observation', artifact=artifact, epoch=epoch+1, step=step, gradient_scope='batch', batch_size=len(indexes)))
            # Keep the latest successful update, including optimizer and RNG state.
            next_batch = batch_number + 1
            if should_stop():
                stopped = True
                break
        if stopped:
            _save_checkpoint(checkpoint_path, model, optimizer, request, data['fingerprint'], epoch, next_batch, step, data.get('augmentation'))
            emit(dict(type='checkpoint', artifact='checkpoint.pt', epoch=epoch, step=step))
            break
        epoch += 1
        next_batch = 0
        last_evaluation = emit_evaluation_metrics('epoch_end')
        _save_checkpoint(checkpoint_path, model, optimizer, request, data['fingerprint'], epoch, next_batch, step, data.get('augmentation'))
        emit(dict(type='checkpoint', artifact='checkpoint.pt', epoch=epoch, step=step))
    evaluation = _evaluate(model, data, device)
    boundary = _decision_boundary(model, task, device)
    result = dict(status='stopped' if stopped else 'completed', checkpoint='checkpoint.pt',
                  **_image_metadata(task),
                  epoch=epoch, next_batch=next_batch, step=step, parameter_count=spec['parameter_count'],
                  dataset_fingerprint=data['fingerprint'], evaluation=evaluation, decision_boundary=boundary,
                  augmentation=data.get('augmentation'),
                  metric_definitions=dict(loss='Mean cross-entropy over examples in this split.', accuracy='Fraction of correctly classified examples.',
                                          confusion_matrix='Rows are actual labels; columns are predicted labels.'))
    if data.get('evaluation_fingerprint') is not None:
        result['evaluation_fingerprint'] = data['evaluation_fingerprint']
    _atomic_json(output_dir / 'evaluation.json', result)
    emit(dict(type='evaluation', artifact='evaluation.json'))
    return result


def predict(checkpoint: Path, inputs: list[list[float]]) -> dict:
    torch.set_num_threads(1)
    saved = _load_checkpoint(checkpoint)
    model = VisualMLP(saved['graph'])
    model.load_state_dict(saved['model_state'])
    model.eval()
    if not isinstance(inputs, list) or not inputs:
        raise EducationError('Supply at least one example.', 'input_error')
    count = model.spec['input_features']
    for item in inputs:
        if not isinstance(item, list) or len(item) != count:
            raise EducationError(f'Each prediction needs {count} inputs.', 'dimension_mismatch')
        for value in item:
            _float(value, 'input')
    raw = torch.tensor(inputs, dtype=torch.float32)
    pixel_max = 16 if saved['task']['dataset'] == 'digits' else 255 if saved['task']['dataset'] in {'mnist', 'fashion_mnist'} else None
    if pixel_max is not None and (raw.min() < 0 or raw.max() > pixel_max):
        raise EducationError(f'Image pixels must be between 0 and {pixel_max} before normalization.', 'input_error')
    normalized = _normalization(saved['task'], raw)
    with torch.no_grad():
        logits, captures = model(normalized, capture=True)
        if not torch.isfinite(logits).all():
            raise EducationError('Prediction produced non-finite logits.', 'nonfinite')
        probabilities = logits.softmax(-1)
    parameter_views = {
        spec['id']: dict(weights=_view(module.weight), bias=_view(module.bias),
                         weight_shape=list(module.weight.shape), display_limit_per_axis=64)
        for spec, module in zip(model.spec['layers'], model.layers)
        if spec['kind'] == 'linear' and isinstance(module, nn.Linear)
    }
    predictions = [dict(label=int(probabilities[index].argmax()), probabilities=probabilities[index].tolist(), logits=logits[index].tolist(),
                        inputs=raw[index].tolist(), normalized_inputs=normalized[index].tolist(),
                        layers=[dict(node_id=spec['id'], kind=spec['kind'], activations=_view(output[index]),
                                     **parameter_views.get(spec['id'], {})) for spec, output in captures])
                   for index in range(len(inputs))]
    return dict(predictions=predictions, phase='evaluation', normalization=saved['task']['normalization'],
                **{key: saved.get(key, value) for key, value in _image_metadata(saved['task']).items()})


def inspect_neuron(checkpoint: Path, options: dict) -> dict:
    """Explicit evaluation of one neuron from the saved checkpoint, never a replay.

    The full selected row participates in the forward pass and weighted sum.
    The requested window is serialized for every input dimension. A separate
    connection view includes the selected row when it has at most 4096 inputs,
    allowing an image-shaped view without an unbounded JSON response.
    """
    torch.set_num_threads(1)
    if not isinstance(options, dict):
        raise EducationError('Supply neuron inspection options.', 'input_error')
    node_id = _required(options, 'node_id')
    if not isinstance(node_id, str) or not node_id:
        raise EducationError('Select a graph operation.', 'input_error')
    neuron = _int(_required(options, 'neuron_index'), 'neuron_index', 0, node_id)
    start = _int(options.get('input_start', 0), 'input_start', 0, node_id)
    count = _int(options.get('input_count', 16), 'input_count', 1, node_id)
    if count > 64:
        raise EducationError('Inspect at most 64 input values per window; use input_start to inspect the rest.', 'input_error', node_id)
    values = _required(options, 'inputs')
    saved = _load_checkpoint(checkpoint)
    model = VisualMLP(saved['graph'])
    model.load_state_dict(saved['model_state'])
    model.eval()
    if not isinstance(values, list) or len(values) != model.spec['input_features']:
        raise EducationError(f'Provide one example with {model.spec["input_features"]} raw input values.', 'dimension_mismatch', node_id)
    for value in values:
        _float(value, 'input')
    raw = torch.tensor([values], dtype=torch.float32)
    if not torch.isfinite(raw).all():
        raise EducationError('The raw input cannot be represented as finite float32 values.', 'nonfinite', node_id)
    task = saved['task']
    pixel_max = 16 if task['dataset'] == 'digits' else 255 if task['dataset'] in {'mnist', 'fashion_mnist'} else None
    if pixel_max is not None and (raw.min() < 0 or raw.max() > pixel_max):
        raise EducationError(f'Image pixels must be between 0 and {pixel_max} before normalization.', 'input_error', node_id)
    normalized = _normalization(task, raw)
    input_id = next(node['id'] for node in saved['graph']['nodes'] if node['kind'] == 'input')
    selected, before, module, source_id = None, None, None, None
    if node_id == input_id:
        selected = dict(id=input_id, kind='input')
        output = normalized
    else:
        with torch.inference_mode():
            logits, captures = model(normalized, capture=True)
        if not torch.isfinite(logits).all():
            raise EducationError('Inspection produced non-finite classifier logits.', 'nonfinite', node_id)
        previous, previous_id = normalized, input_id
        for index, (operation, activation) in enumerate(captures):
            if operation['id'] == node_id:
                selected, output, before = operation, activation, previous
                module, source_id = model.layers[index], previous_id
                break
            previous, previous_id = activation, operation['id']
    if selected is None:
        raise EducationError('The selected operation does not belong to this saved model.', 'input_error', node_id)
    width = int(output.shape[-1])
    if neuron >= width:
        raise EducationError(f'This operation has {width} values; choose neuron_index between 0 and {width-1}.', 'input_error', node_id)

    def finite_scalar(value):
        result = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
        if not math.isfinite(result):
            raise EducationError('The selected neuron calculation contains a non-finite value.', 'nonfinite', node_id)
        return result

    def finite_values(value):
        if not torch.isfinite(value).all():
            raise EducationError('The selected neuron calculation contains non-finite values.', 'nonfinite', node_id)
        return value.detach().tolist()

    result = dict(node_id=node_id, kind=selected['kind'], neuron_index=neuron,
                  total_neurons=width, phase='evaluation', source='checkpoint', device='cpu',
                  step=saved.get('step'), epoch=saved.get('epoch'), update_applied=False,
                  normalization=task['normalization'], dataset=task['dataset'],
                  input_source_id=source_id, output=finite_scalar(output[0, neuron]),
                  weights=None, products=None, bias=None, weighted_sum=None,
                  preactivation=None, gradients=None, activation=None,
                  parameter_source='checkpoint', input_window_limit=64)
    if selected['kind'] == 'linear':
        total_inputs = int(before.shape[-1])
        if start >= total_inputs:
            raise EducationError(f'This neuron receives {total_inputs} inputs; choose input_start between 0 and {total_inputs-1}.', 'input_error', node_id)
        end = min(total_inputs, start+count)
        weights = module.weight[neuron].detach()
        products = before[0] * weights
        result.update(total_inputs=total_inputs, input_start=start, input_count=end-start,
                      input_indices=list(range(start, end)), inputs=finite_values(before[0, start:end]),
                      weights=finite_values(weights[start:end]), products=finite_values(products[start:end]),
                      bias=finite_scalar(module.bias[neuron]) if module.bias is not None else None,
                      weighted_sum=finite_scalar(products.sum()),
                      preactivation=result['output'], weighted_sum_scope='all_inputs',
                      bias_applied=module.bias is not None)
        if total_inputs <= 4096:
            connection_view = dict(inputs=finite_values(before[0]), weights=finite_values(weights),
                                   products=finite_values(products), total_inputs=total_inputs)
            image = _image_metadata(task)['image'] if source_id == input_id else None
            if image and image['width'] * image['height'] == total_inputs:
                connection_view['image'] = dict(width=image['width'], height=image['height'])
            result['connection_view'] = connection_view
    else:
        # A nonlinearity operates elementwise; its one scalar input is the
        # selected coordinate, not every feature of the preceding layer.
        if start != 0:
            raise EducationError('An input value or elementwise operation has one scalar input; use input_start 0.', 'input_error', node_id)
        value = normalized[0, neuron] if selected['kind'] == 'input' else before[0, neuron]
        result.update(total_inputs=1, input_start=0, input_count=1, input_indices=[neuron],
                      inputs=[finite_scalar(value)], preactivation=finite_scalar(value))
        if selected['kind'] == 'input':
            result.update(raw_input=finite_scalar(raw[0, neuron]), normalized_input=result['output'])
        elif selected['kind'] == 'activation':
            result['activation'] = selected['name']
        elif selected['kind'] == 'dropout':
            result.update(dropout_probability=selected['p'], dropout_applied=False)
    return result
