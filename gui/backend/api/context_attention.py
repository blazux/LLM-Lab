"""Durable, explicit comparisons of context and real dense attention."""
from datetime import datetime, timezone
import json
import re
import threading
import time
from typing import Literal
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field
import torch

from run_store import get_run_store, clean
from . import sampling
from inference.sampling import distributions, candidate_view
from model.attention_observer import observe_attention
from model.bricks import MultiHeadAttention, MultiQueryAttention, GroupedQueryAttention
from model.assembly_runtime import AssemblyAttention, AssemblyRuntime
from model.assembly_schema import MODERN_BRICKS
from model.model import TransformerLLM
from model.assembly_model import AssemblyLLM


router = APIRouter()
observation_lock = threading.RLock()
MAX_OBSERVATION_TOKENS = 128
MAX_OBSERVATIONS = 256
SETTINGS = dict(temperature=1., top_k=0, top_p=1.)
PROTOCOL = dict(
    attention_path='explicit_math',
    scope='Both full prompts use explicit dense attention in every supported layer, with the model in evaluation mode. No tokens are generated.',
    arithmetic='Attention scores, softmax and weighted values accumulate in float32 (float64 for float64 inputs). Outputs return to the input dtype. Fused SDPA can differ numerically.',
    attention='Saved weights are the weights used to combine the actual values, after Q/K normalization, rotary positions and all masks or positional biases.',
    prediction='At query position q, attention reads permitted keys up to q. The final model logits at q predict token q+1; they are not a prediction made by the selected head alone.',
    interpretation='Attention weights describe this computation; they do not establish semantic importance or a causal explanation.',
    measurement_scope='Per-context time includes the forward, attention transfer and probability views. Checkpoint loading, identity hashing and persistence are excluded.',
    candidate_limit=50,
    max_observation_tokens=MAX_OBSERVATION_TOKENS,
)


class NewObservation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    checkpoint_id: str = Field(min_length=24, max_length=24, pattern=r'^[0-9a-f]{24}$')
    prompt_a: str = Field(min_length=1, max_length=2000)
    prompt_b: str = Field(min_length=1, max_length=2000)
    layer: int = Field(0, ge=0, strict=True)
    head: int = Field(0, ge=0, strict=True)
    device: Literal['cpu', 'cuda'] | None = None


def directory():
    root = get_run_store().directory / 'context-attention'
    root.mkdir(exist_ok=True)
    return root


def observation_path(id):
    if not re.fullmatch(r'[0-9a-f]{32}', id):
        raise HTTPException(404, 'Context observation not found')
    return directory() / (id + '.json')


def load_observation(id):
    try:
        return json.loads(observation_path(id).read_text())
    except FileNotFoundError:
        raise HTTPException(404, 'Context observation not found')
    except json.JSONDecodeError:
        raise HTTPException(409, 'This saved context observation is unreadable.')


def save_observation(observation):
    path = observation_path(observation['observation_id'])
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(clean(observation), ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def capabilities(model):
    """Enumerate executed modules, without a forward or synthetic attention map."""
    reason = 'This observation supports native dense MHA, MQA and GQA, and dense visual assemblies. This checkpoint uses an unsupported architecture.'
    if type(model) is TransformerLLM:
        if any(block.is_linear or block.is_moe or type(block.attention) not in
               (MultiHeadAttention, MultiQueryAttention, GroupedQueryAttention) or
               getattr(block.attention, 'indexer', None) is not None for block in model.transformer_blocks):
            return [], None, reason
        embedding = model.token_embedding
        entries = [(f'transformer_blocks.{i}.attention', block.attention, model.config.attention_type)
                   for i, block in enumerate(model.transformer_blocks)]
    elif type(model) is AssemblyLLM:
        # Reference modern modules and MLA have separate attention protocols.
        # Reject the whole graph rather than presenting a partial dense map.
        for module in model.modules():
            if isinstance(module, AssemblyRuntime) and any(node['kind'] in MODERN_BRICKS for node in module.spec['nodes']):
                return [], None, reason
            if isinstance(module, AssemblyAttention) and module.latent:
                return [], None, reason
        embedding = next((model.graph.bricks[node['id']] for node in model.graph.spec['nodes']
                          if node['kind'] == 'embedding'), None)
        entries = []

        def visit(runtime, prefix):
            # Module registration follows the editable node list. Observation
            # layer indices follow the graph's actual execution order instead.
            nodes = {node['id']:node for node in runtime.spec['nodes']}
            for id in runtime.plan['order']:
                node = nodes[id]
                name = prefix + '.bricks.' + id
                if node['kind'] == 'attention':
                    entries.append((name, runtime.bricks[id], node.get('params', {}).get('mechanism', 'gqa')))
                elif node['kind'] == 'repeat':
                    for i, child in enumerate(runtime.bricks[id]):
                        visit(child, name + '.' + str(i))

        visit(model.graph, 'graph')
    else:
        return [], None, reason
    layers = []
    for name, module, mechanism in entries:
        heads = module.heads if isinstance(module, AssemblyAttention) else module.n_heads
        kv = module.kv_heads if isinstance(module, AssemblyAttention) else (
            1 if isinstance(module, MultiQueryAttention) else getattr(module, 'n_kv_heads', heads))
        layers.append(dict(index=len(layers), name=name, heads=heads, kv_heads=kv,
                           mechanism=mechanism, _module=module))
    return layers, embedding, None if layers and embedding is not None else reason


def selected_device(value):
    device = value or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        raise HTTPException(422, 'CUDA is unavailable in this runtime. Select CPU explicitly.')
    return device


@router.get('/descriptor')
def descriptor():
    return dict(id='context-attention', default_prompt_a='Ada finds a', default_prompt_b='Ada finds a red',
                max_observation_tokens=MAX_OBSERVATION_TOKENS, max_observations=MAX_OBSERVATIONS,
                protocol=PROTOCOL)


@router.get('/checkpoints/{checkpoint_id}')
def checkpoint_metadata(checkpoint_id: str, device: Literal['cpu', 'cuda'] | None = None):
    with sampling.computation():
        row = sampling.checkpoint(checkpoint_id)
        model, tokenizer, loaded_device = sampling.model_for(row, selected_device(device))
        layers, _, reason = capabilities(model)
        identity = sampling.identities(row, model, tokenizer, loaded_device)
        sampling.checkpoint(checkpoint_id)
        return dict(checkpoint=identity, supported=reason is None, unsupported_reason=reason,
                    layers=[sampling.public(layer) for layer in layers],
                    max_observation_tokens=MAX_OBSERVATION_TOKENS)


def inspect_context(prompt, ids, layer, head, embedding, model, tokenizer, device):
    started = time.perf_counter()
    embedded = {}

    def embedding_hook(module, inputs, output):
        # This is the actual raw lookup, before embedding scaling and positions.
        values = output.detach()[0].float()
        embedded.update(dimension=values.shape[-1],
                        norms=values.norm(dim=-1).cpu().tolist(),
                        components=values[:, :8].cpu().tolist())

    handle = embedding.register_forward_hook(embedding_hook)
    try:
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices), torch.no_grad(), observe_attention(layer['_module'], head) as observation:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported()):
                logits = model(torch.tensor([ids], device=device))[0][0]
        if observation.matrix is None or not torch.isfinite(observation.matrix).all():
            raise HTTPException(422, 'The selected layer did not produce a finite attention observation.')
        predictions, final_probability = [], None
        for position, values in enumerate(logits):
            try:
                measured = distributions(values, **SETTINGS)
            except ValueError as error:
                raise HTTPException(422, str(error))
            predictions.append(dict(position=position,
                decoded_prefix=tokenizer.decode(ids[:position+1], skip_special_tokens=False),
                **candidate_view(measured, tokenizer, SETTINGS)))
            final_probability = measured['base']
        tokens = [dict(position=position, token_id=id,
                       text=tokenizer.decode([id], skip_special_tokens=False),
                       piece=tokenizer.convert_ids_to_tokens(id)) for position, id in enumerate(ids)]
        result = dict(prompt=prompt, tokens=tokens, predictions_by_position=predictions,
            next_token={key:value for key,value in predictions[-1].items() if key not in ('position','decoded_prefix')},
            attention=dict(layer=layer['index'], head=head, matrix=observation.matrix.tolist(),
                           allowed=observation.allowed.tolist(),
                           query_positions=list(range(len(ids))), key_positions=list(range(len(ids)))),
            embeddings=dict(dimension=embedded['dimension'],
                scope='Raw token-embedding lookup before scaling or positional encoding. Components are model coordinates, without semantic labels.',
                positions=[dict(position=position, token_id=id, l2_norm=embedded['norms'][position],
                                first_components=embedded['components'][position]) for position,id in enumerate(ids)]),
            elapsed_seconds=time.perf_counter()-started)
        return result, final_probability
    except (RuntimeError, ValueError, IndexError) as error:
        raise HTTPException(422, 'The model could not complete this context observation. ' + str(error))
    finally:
        handle.remove()


@router.post('/observations')
def create_observation(request: NewObservation):
    if not request.prompt_a.strip() or not request.prompt_b.strip():
        raise HTTPException(422, 'Enter two nonempty prompts.')
    with observation_lock, sampling.computation():
        if len(list(directory().glob('*.json'))) >= MAX_OBSERVATIONS:
            raise HTTPException(409, 'The saved-observation limit has been reached. Remove old observations before creating another.')
        row = sampling.checkpoint(request.checkpoint_id)
        model, tokenizer, device = sampling.model_for(row, selected_device(request.device))
        layers, embedding, reason = capabilities(model)
        if reason:
            raise HTTPException(422, reason)
        if request.layer >= len(layers) or request.head >= layers[request.layer]['heads']:
            raise HTTPException(422, 'Select an available layer and query head.')
        identity = sampling.identities(row, model, tokenizer, device)
        ids_a, ids_b = tokenizer.encode(request.prompt_a), tokenizer.encode(request.prompt_b)
        for ids in (ids_a, ids_b):
            if not ids or len(ids) > identity['context_length']:
                raise HTTPException(422, 'Each prompt must fit within the model context.')
            if len(ids) > MAX_OBSERVATION_TOKENS:
                raise HTTPException(422, f'Each prompt must fit the {MAX_OBSERVATION_TOKENS}-token observation budget. This budget does not change the model context window.')
        a, probs_a = inspect_context(request.prompt_a, ids_a, layers[request.layer], request.head,
                                     embedding, model, tokenizer, device)
        b, probs_b = inspect_context(request.prompt_b, ids_b, layers[request.layer], request.head,
                                     embedding, model, tokenizer, device)
        sampling.checkpoint(request.checkpoint_id)  # Detect a replacement during the observation.
        shared = 0
        for x, y in zip(ids_a, ids_b):
            if x != y:
                break
            shared += 1
        observation = dict(observation_id=uuid.uuid4().hex, checkpoint=identity,
            device=device.type, layer=request.layer, head=request.head, protocol=PROTOCOL,
            created_at=datetime.now(timezone.utc).isoformat(), contexts=dict(a=a,b=b),
            comparison=dict(same_checkpoint=True, shared_prefix_tokens=shared,
                prompt_tokens_a=len(ids_a), prompt_tokens_b=len(ids_b),
                next_token_total_variation=float((probs_a-probs_b).abs().sum()/2)))
        save_observation(observation)
        return observation


@router.get('/observations')
def observations():
    result = []
    for path in directory().glob('*.json'):
        saved = load_observation(path.stem)
        result.append(dict(observation_id=saved['observation_id'], created_at=saved['created_at'],
                           prompt_a=saved['contexts']['a']['prompt'], prompt_b=saved['contexts']['b']['prompt'],
                           checkpoint=saved['checkpoint'], layer=saved['layer'], head=saved['head']))
    return {'observations':sorted(result, key=lambda row:row['created_at'], reverse=True)}


@router.get('/observations/{observation_id}')
def get_observation(observation_id: str):
    return load_observation(observation_id)


@router.delete('/observations/{observation_id}')
def delete_observation(observation_id: str):
    with observation_lock:
        load_observation(observation_id)
        observation_path(observation_id).unlink()
    return {'deleted':True}
