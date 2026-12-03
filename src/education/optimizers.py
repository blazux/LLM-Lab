"""Checkpointable Muon with an explicit AdamW path for non-matrix parameters."""
from __future__ import annotations

import math
import torch
from .engine import EducationError


def orthogonalize(matrix, steps=5):
    """Newton–Schulz polynomial, performed in float32 (float64 for double inputs)."""
    if matrix.ndim != 2:
        raise ValueError('Muon orthogonalization needs a matrix.')
    work = matrix.to(torch.float64 if matrix.dtype == torch.float64 else torch.float32)
    transposed = work.shape[0] > work.shape[1]
    if transposed:
        work = work.T
    work = work / (work.norm() + 1e-7)
    for _ in range(steps):
        gram = work @ work.T
        work = 3.4445 * work + (-4.7750 * gram + 2.0315 * gram @ gram) @ work
    return (work.T if transposed else work).to(matrix.dtype)


class Muon(torch.optim.Optimizer):
    """Muon for ndim=2; AdamW for vectors, scalars and convolution kernels.

    Momentum/Nesterov apply to matrices. Betas/epsilon apply only to the
    fallback parameters. Both paths use decoupled weight decay.
    """
    def __init__(self, params, lr=0.02, weight_decay=0., momentum=0.95,
                 nesterov=True, ns_steps=5, betas=(0.9, 0.999), eps=1e-8):
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(weight_decay) or weight_decay < 0:
            raise EducationError('Muon learning rate and weight decay must be finite and nonnegative.', 'configuration_error')
        if not 0 <= momentum < 1 or type(nesterov) is not bool or type(ns_steps) is not int or ns_steps < 1:
            raise EducationError('Muon needs momentum in [0,1), boolean nesterov and positive integer ns_steps.', 'configuration_error')
        if len(betas) != 2 or any(not 0 <= b < 1 for b in betas) or not math.isfinite(eps) or eps <= 0:
            raise EducationError('AdamW fallback needs two betas in [0,1) and positive epsilon.', 'configuration_error')
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
            nesterov=nesterov, ns_steps=ns_steps, betas=tuple(betas), eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise EducationError('Muon does not accept sparse gradients.', 'configuration_error')
                state = self.state[parameter]
                parameter.mul_(1 - group['lr'] * group['weight_decay'])
                if parameter.ndim == 2:
                    if not state:
                        state['momentum_buffer'] = torch.zeros_like(parameter)
                    buffer = state['momentum_buffer']
                    buffer.mul_(group['momentum']).add_(gradient)
                    direction = gradient.add(buffer, alpha=group['momentum']) if group['nesterov'] else buffer
                    update = orthogonalize(direction, group['ns_steps'])
                    scale = math.sqrt(max(1, parameter.shape[0] / parameter.shape[1]))
                    parameter.add_(update, alpha=-group['lr'] * scale)
                else:
                    if not state:
                        state.update(step=0, exp_avg=torch.zeros_like(parameter), exp_avg_sq=torch.zeros_like(parameter))
                    state['step'] += 1
                    beta1, beta2 = group['betas']
                    state['exp_avg'].lerp_(gradient, 1-beta1)
                    state['exp_avg_sq'].mul_(beta2).addcmul_(gradient, gradient, value=1-beta2)
                    mean = state['exp_avg'] / (1-beta1**state['step'])
                    variance = state['exp_avg_sq'] / (1-beta2**state['step'])
                    parameter.addcdiv_(mean, variance.sqrt().add_(group['eps']), value=-group['lr'])
        return loss


def make_optimizer(model, training):
    name = training['optimizer']
    options = dict(lr=training['learning_rate'], weight_decay=training['weight_decay'])
    if name == 'muon':
        return Muon(model.parameters(), **options, momentum=training.get('muon_momentum', 0.95),
                    nesterov=training.get('muon_nesterov', True), ns_steps=training.get('muon_ns_steps', 5),
                    betas=tuple(training.get('betas', (0.9, 0.999))), eps=training.get('eps', 1e-8))
    if name not in {'sgd', 'adam', 'adamw'}:
        raise EducationError('Choose sgd, adam, adamw or muon.', 'configuration_error')
    if name != 'sgd' and 'betas' in training:
        options['betas'] = tuple(training['betas'])
    return {'sgd': torch.optim.SGD, 'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[name](model.parameters(), **options)
