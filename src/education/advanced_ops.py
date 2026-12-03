"""Small, inspectable reference operations for advanced language graphs.

These are ordinary PyTorch calculations. Sparse dispatch and selected-key
attention execute the selected work; no fused-kernel or speedup is implied.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class TopKRouting(nn.Module):
    def __init__(self, top_k, aux_weight=0., z_weight=0.):
        super().__init__()
        self.top_k, self.aux_weight, self.z_weight = top_k, aux_weight, z_weight
        self.logits = self.weights = None
        self.observations = {}

    def forward(self, logits):
        self.logits = logits
        probabilities = logits.softmax(-1)
        selected = probabilities.topk(self.top_k, dim=-1).indices
        weights = torch.zeros_like(probabilities).scatter(-1, selected, probabilities.gather(-1, selected))
        self.weights = weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        counts = torch.bincount(selected.detach().flatten(), minlength=logits.shape[-1])
        self.observations = dict(selected_counts=counts.cpu().tolist(), top_k=self.top_k,
                                 routed_tokens=logits.numel() // logits.shape[-1],
                                 auxiliary_weight=self.aux_weight, z_weight=self.z_weight)
        return self.weights

    def auxiliary_loss(self, targets):
        if self.logits is None:
            return None
        valid = targets.ne(-100)
        if valid.shape != self.logits.shape[:-1]:
            return self.logits.sum() * 0
        logits, weights = self.logits[valid], self.weights[valid]
        if not logits.numel():
            return self.logits.sum() * 0
        probabilities = logits.float().softmax(-1)
        # Fraction of token/expert assignments, detached because selection is discrete.
        usage = weights.detach().ne(0).float().mean(0) / self.top_k
        balance = logits.shape[-1] * (usage * probabilities.mean(0)).sum()
        z_loss = logits.float().logsumexp(-1).square().mean()
        self.observations.update(balance_loss=float(balance.detach()), z_loss=float(z_loss.detach()))
        return self.aux_weight * balance + self.z_weight * z_loss


class ExpertBank(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, experts, activation='silu'):
        super().__init__()
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(in_features, hidden_features),
            {'silu': nn.SiLU, 'gelu': nn.GELU, 'relu': nn.ReLU}[activation](),
            nn.Linear(hidden_features, out_features)) for _ in range(experts))
        self.out_features = out_features
        self.observations = {}

    def forward(self, x, routing):
        flat = x.reshape(-1, x.shape[-1])
        route = routing.reshape(-1, routing.shape[-1])
        outputs, counts = [], []
        for index, expert in enumerate(self.experts):
            selected = route[:, index].ne(0).nonzero().flatten()
            result = x.new_zeros(flat.shape[0], self.out_features)
            if selected.numel():
                result = result.index_copy(0, selected, expert(flat.index_select(0, selected)))
            outputs.append(result)
            counts.append(selected.numel())
        self.observations = dict(executed_tokens_per_expert=counts, executed_assignments=sum(counts),
                                 possible_assignments=flat.shape[0] * len(self.experts),
                                 parameters_per_expert=sum(p.numel() for p in self.experts[0].parameters()),
                                 stored_expert_parameters=sum(p.numel() for p in self.parameters()),
                                 mean_active_expert_parameters_per_token=(sum(counts) / flat.shape[0]) * sum(p.numel() for p in self.experts[0].parameters()))
        return torch.stack(outputs, -2).reshape(*x.shape[:-1], len(self.experts), self.out_features)


class CausalConv(nn.Module):
    def __init__(self, features, kernel_size, groups, bias=True):
        super().__init__()
        self.conv = nn.Conv1d(features, features, kernel_size, groups=groups, bias=bias)
        self.kernel_size = kernel_size

    def forward(self, x):
        return self.conv(F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))).transpose(1, 2)

    def forward_chunk(self, x, previous=None):
        tail = x.new_zeros(x.shape[0], self.kernel_size - 1, x.shape[-1]) if previous is None else previous
        joined = torch.cat((tail, x), 1)
        result = self.conv(joined.transpose(1, 2)).transpose(1, 2)
        return result, joined[:, -(self.kernel_size - 1):].detach() if self.kernel_size > 1 else joined[:, :0].detach()


def delta_recurrence(q, k, v, beta, decay, initial_state=None):
    """Normalized gated delta rule; gates receive logits, not pre-sigmoid values.

    Layout is [B,H,T,K/V], state [B,H,K,V]. At each step decay the
    memory, erase its prediction at k, write beta*(v-prediction), then read q.
    """
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    qn, kn = (F.normalize(t.to(dtype), dim=-1, eps=1e-6) for t in (q, k))
    vv, bb, dd = v.to(dtype), beta.to(dtype).sigmoid(), decay.to(dtype).sigmoid()
    state = torch.zeros(*q.shape[:2], q.shape[-1], v.shape[-1], device=q.device, dtype=dtype) if initial_state is None else initial_state.to(dtype)
    outputs = []
    for t in range(q.shape[-2]):
        state = state * dd[:, :, t, :, None]
        key = kn[:, :, t]
        prediction = torch.einsum('bhk,bhkv->bhv', key, state)
        error = (vv[:, :, t] - prediction) * bb[:, :, t]
        state = state + key.unsqueeze(-1) * error.unsqueeze(-2)
        outputs.append(torch.einsum('bhk,bhkv->bhv', qn[:, :, t], state))
    return torch.stack(outputs, -2).to(v.dtype), state


class DeltaRule(nn.Module):
    def __init__(self):
        super().__init__()
        self.observations = {}

    def forward(self, q, k, v, beta, decay, initial_state=None):
        result, state = delta_recurrence(q, k, v, beta, decay, initial_state)
        self.observations = dict(state_shape=list(state.shape), state_bytes=state.numel() * state.element_size(),
                                 state_norm=float(state.detach().norm()), rule='normalized_gated_delta',
                                 mean_write_gate=float(beta.detach().sigmoid().mean()), mean_decay=float(decay.detach().sigmoid().mean()))
        return result, state


class LatentExpand(nn.Linear):
    def __init__(self, in_features, out_features, heads, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.heads = heads

    def forward(self, x):
        projected = F.linear(x, self.weight, self.bias)
        return projected.reshape(x.shape[0], x.shape[1], self.heads, self.out_features // self.heads).transpose(1, 2)


class NGramLookup(nn.Module):
    def __init__(self, vocab_size, embedding_dim, order, buckets):
        super().__init__()
        self.table = nn.Embedding(buckets, embedding_dim)
        self.vocab_size, self.order, self.buckets = vocab_size, order, buckets
        self.observations = {}

    def forward(self, ids):
        return self.forward_chunk(ids)[0]

    def forward_chunk(self, ids, previous=None):
        tail = ids.new_full((ids.shape[0], self.order - 1), -1) if previous is None else previous
        joined = torch.cat((tail, ids), 1)
        hashes = torch.zeros_like(ids)
        # Sentinel -1 contributes zero; real token id i contributes i+1.
        for i in range(self.order):
            hashes = (hashes * (self.vocab_size + 1) + joined[:, i:i+ids.shape[1]] + 1).remainder(self.buckets)
        self.observations = dict(order=self.order, buckets=self.buckets, bucket_ids=hashes.detach().cpu().tolist(),
                                 scope='Causal rolling polynomial hash; distinct n-grams may share a bucket.')
        result = self.table(hashes)
        new_tail = joined[:, -(self.order - 1):] if self.order > 1 else joined[:, :0]
        return result, new_tail.detach()


class BlockIndexer(nn.Module):
    def __init__(self, features, index_dim, block_size):
        super().__init__()
        self.q = nn.Linear(features, index_dim, bias=False)
        self.k = nn.Linear(features, index_dim, bias=False)
        self.block_size, self.index_dim = block_size, index_dim
        self.observations = {}

    def forward(self, x):
        q, k = self.q(x), self.k(x)
        length = x.shape[1]
        scores = []
        positions = torch.arange(length, device=x.device)
        for start in range(0, length, self.block_size):
            stop = min(start + self.block_size, length)
            # At queries in this block, the key summary includes only its visible prefix.
            cumulative = k[:, start:stop].cumsum(1)
            count = (positions - start + 1).clamp(1, stop-start)
            index = (positions - start).clamp(0, stop-start-1)
            pooled = cumulative[:, index] / count[None, :, None]
            score = (q * pooled).sum(-1) / math.sqrt(self.index_dim)
            scores.append(score.masked_fill(positions[None, :] < start, float('-inf')))
        self.observations = dict(block_size=self.block_size, blocks=len(scores), index_dim=self.index_dim,
                                 scope='Past blocks and the visible prefix of the current block only.')
        return torch.stack(scores, -1)


class SelectedAttention(nn.Module):
    def __init__(self, block_size, top_k, index_loss_weight=0.):
        super().__init__()
        self.block_size, self.top_k, self.index_loss_weight = block_size, top_k, index_loss_weight
        self.index_scores = self.teacher = None
        self.observations = {}

    def forward(self, q, k, v, index):
        B, H, T, D = q.shape
        outputs, teachers, counts, selected_blocks = [], [], [], []
        for batch in range(B):
            rows, teacher_rows, block_rows = [], [], []
            for t in range(T):
                available = t // self.block_size + 1
                chosen = index[batch, t, :available].topk(min(self.top_k, available)).indices
                chosen = torch.unique(torch.cat((chosen, chosen.new_tensor([t // self.block_size]))), sorted=True)
                keys = torch.arange(t + 1, device=q.device)
                keys = keys[torch.isin(keys // self.block_size, chosen)]
                scores = torch.einsum('hd,hkd->hk', q[batch, :, t], k[batch, :, keys]) / math.sqrt(D)
                rows.append(torch.einsum('hk,hkv->hv', scores.softmax(-1), v[batch, :, keys]))
                counts.append(keys.numel())
                block_rows.append(chosen.detach().cpu().tolist())
                if self.training and self.index_loss_weight:
                    with torch.no_grad():
                        dense = torch.einsum('hd,hkd->hk', q[batch, :, t], k[batch, :, :t+1]) / math.sqrt(D)
                        token_probability = dense.float().softmax(-1).mean(0)
                        teacher = torch.zeros(index.shape[-1], device=q.device)
                        teacher.scatter_add_(0, torch.arange(t+1, device=q.device) // self.block_size, token_probability)
                    teacher_rows.append(teacher)
            outputs.append(torch.stack(rows, 1))
            selected_blocks.append(block_rows)
            if teacher_rows:
                teachers.append(torch.stack(teacher_rows))
        self.index_scores = index
        self.teacher = torch.stack(teachers) if teachers else None
        self.observations = dict(selected_blocks=selected_blocks, selected_key_counts=counts,
                                 executed_query_key_pairs=sum(counts) * H,
                                 dense_causal_query_key_pairs=B * H * T * (T+1) // 2,
                                 index_loss_weight=self.index_loss_weight,
                                 scope='Reference selected-key attention; index computation is additional work. Training may compute a detached dense teacher.')
        return torch.stack(outputs)

    def auxiliary_loss(self, targets):
        if self.teacher is None:
            return None
        valid = targets.ne(-100)
        scores, teacher = self.index_scores[valid].float(), self.teacher[valid]
        if not scores.numel():
            return self.index_scores.masked_fill(~torch.isfinite(self.index_scores), 0).sum() * 0
        # Zero teacher mass in future blocks must not multiply log(0).
        log_prob = scores.log_softmax(-1)
        loss = -(teacher * log_prob.masked_fill(~torch.isfinite(log_prob), 0)).sum(-1).mean()
        self.observations['index_cross_entropy'] = float(loss.detach())
        return loss * self.index_loss_weight


class MultiTokenPrediction(nn.Module):
    def __init__(self, features, vocab_size, horizons, loss_weight):
        super().__init__()
        self.heads = nn.ModuleList(nn.Linear(features, vocab_size) for _ in range(horizons-1))
        self.horizons, self.loss_weight = horizons, loss_weight
        self.logits = []
        self.observations = {}

    def forward(self, x):
        self.logits = [head(x) for head in self.heads]
        self.observations = dict(horizons=list(range(2, self.horizons+1)), loss_weight=self.loss_weight,
                                 auxiliary_shapes=[list(y.shape) for y in self.logits],
                                 scope='Auxiliary future-token heads; primary next-token logits are unchanged.')
        return x

    def auxiliary_loss(self, targets):
        losses, values = [], []
        for shift, logits in enumerate(self.logits, 1):
            if shift >= targets.shape[1]:
                continue
            shifted = targets[:, shift:]
            active = shifted.ne(-100)
            if active.any():
                loss = F.cross_entropy(logits[:, :-shift].float().reshape(-1, logits.shape[-1]), shifted.reshape(-1), ignore_index=-100)
                losses.append(loss)
                values.append(dict(horizon=shift+1, active_targets=int(active.sum()), loss=float(loss.detach())))
        self.observations['losses'] = values
        return self.loss_weight * torch.stack(losses).mean() if losses else None
