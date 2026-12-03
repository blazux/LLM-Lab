"""Persistent token-by-token observations from registered local checkpoints."""
import base64
from datetime import datetime, timezone
import importlib.metadata
import json
import platform
from pathlib import Path
import re
import threading
import time
from typing import Literal
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field
import torch

from run_store import get_run_store, clean
from . import training, inference
from experiments.runner import fingerprint_json, initial_weights_fingerprint
from experiments.data import digest
from inference.sampling import distributions, candidate_view

router = APIRouter()
session_lock = threading.RLock()
MAX_TOKENS = 64
MAX_SESSIONS = 256


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    temperature: float = Field(.8, ge=0, le=3, allow_inf_nan=False)
    top_k: int = Field(0, ge=0, le=512, strict=True)
    top_p: float = Field(.9, ge=.01, le=1, allow_inf_nan=False)


class NewSession(BaseModel):
    model_config = ConfigDict(extra='forbid')
    checkpoint_id: str = Field(min_length=24, max_length=24, pattern=r'^[0-9a-f]{24}$')
    prompt: str = Field(min_length=1, max_length=2000)
    seed: int = Field(42, ge=0, le=2147483647, strict=True)
    max_new_tokens: int = Field(32, ge=1, le=MAX_TOKENS, strict=True)
    device: Literal['cpu', 'cuda'] | None = None


class Generate(Settings):
    max_new_tokens: int = Field(32, ge=1, le=MAX_TOKENS, strict=True)


def directory():
    root = get_run_store().directory / 'sampling'
    root.mkdir(exist_ok=True)
    return root


def registered_checkpoints():
    rows = {}
    for record in get_run_store().list():
        for path in get_run_store().checkpoint_files(record['run_id']):
            stat = path.stat()
            id = fingerprint_json([str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])[:24]
            title = record.get('experiment_id') or record.get('training_type') or 'run'
            rows.setdefault(id, dict(id=id, run_id=record['run_id'], name=f'{title} · {record["run_id"][:8]} / {path.name}',
                size_mb=round(stat.st_size/1024**2, 2), modified=stat.st_mtime,
                _path=str(path)))
    return rows


def checkpoint(id):
    row = registered_checkpoints().get(id)
    if row is None:
        raise HTTPException(409, 'The registered checkpoint is missing or was replaced. Select a checkpoint again.')
    return row


def public(value):
    return {key:item for key,item in clean(value).items() if not key.startswith('_')}


def session_path(id):
    if not re.fullmatch(r'[0-9a-f]{32}', id):
        raise HTTPException(404, 'Sampling session not found')
    return directory()/(id+'.json')


def load_session(id):
    try:
        return json.loads(session_path(id).read_text())
    except FileNotFoundError:
        raise HTTPException(404, 'Sampling session not found')
    except json.JSONDecodeError:
        raise HTTPException(409, 'This saved sampling session is unreadable.')


def save_session(session):
    session['updated_at'] = datetime.now(timezone.utc).isoformat()
    path = session_path(session['session_id'])
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(clean(session), ensure_ascii=False)+'\n')
    temporary.replace(path)


# Share admission and model lifetime rules with the existing inference tools.
computation = inference.model_computation


def model_for(row, device):
    try:
        # Building a model before restoring its trained weights consumes random
        # numbers. Preserve process RNGs as well as the session's private RNG.
        devices = [torch.cuda.current_device()] if device == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            return inference.cached_model(row['_path'], device=device, local_files_only=True)[:3]
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        raise HTTPException(422, 'Could not load the registered model and tokenizer offline. '
            'Keep its local tokenizer files or populate the local cache first. '+str(error))


def identities(row, model, tokenizer, device):
    config = {key:value for key,value in vars(model.config).items() if key != 'tokenizer_name'}
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    tokenization = dict(vocabulary=tokenizer.get_vocab(), special_tokens=tokenizer.special_tokens_map,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        backend=json.loads(backend.to_str()) if backend is not None else None)
    device_name = platform.processor() or platform.machine()
    if device.type == 'cuda':
        device_name = torch.cuda.get_device_name(device)
    else:
        try:
            device_name = next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                               if line.startswith('model name'))
        except (OSError, StopIteration):
            pass
    return dict(**public(row), sha256=digest(row['_path']), weights_sha256=initial_weights_fingerprint(model),
        tokenizer_sha256=fingerprint_json(tokenization), config_sha256=fingerprint_json(config),
        step=inference._model_cache.get('step'),
        context_length=int(model.config.max_seq_len), vocabulary_size=len(tokenizer),
        device=str(device), device_name=device_name, torch_version=torch.__version__,
        transformers_version=importlib.metadata.version('transformers'),
        cuda_version=torch.version.cuda if device.type=='cuda' else None,
        dtype='float32 weights / bfloat16 autocast' if device.type == 'cuda' and torch.cuda.is_bf16_supported() else 'float32')


def ensure_model(session):
    row = checkpoint(session['checkpoint']['id'])
    model, tokenizer, device = model_for(row, session['device'])
    identity = identities(row, model, tokenizer, device)
    for key in ['sha256','weights_sha256','tokenizer_sha256','config_sha256','dtype','torch_version',
                'transformers_version','device_name','cuda_version']:
        if key not in session['checkpoint'] or identity[key] != session['checkpoint'][key]:
            raise HTTPException(409, 'The checkpoint, tokenizer or runtime changed. Start a new sampling session.')
    return model, tokenizer, device


def inspect(session, settings, model, tokenizer, device):
    if session['status'] == 'completed':
        raise HTTPException(409, 'This session reached its stop condition. Start a new session to continue.')
    ids = session['prompt_token_ids']+session['generated_token_ids']
    if len(ids) >= session['checkpoint']['context_length']:
        raise HTTPException(409, 'The model context is full.')
    started = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16,
            enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported()):
        logits = model(torch.tensor([ids], device=device))[0][0, -1]
    try:
        measured = distributions(logits, **settings)
    except ValueError as error:
        raise HTTPException(422, str(error))
    return measured, time.perf_counter()-started


def draw(session, settings, model, tokenizer, device):
    measured, elapsed = inspect(session, settings, model, tokenizer, device)
    generator = torch.Generator(device='cpu')
    generator.set_state(torch.tensor(list(base64.b64decode(session['_rng_state'])), dtype=torch.uint8))
    id = int(measured['final'].argmax()) if settings['temperature'] == 0 else int(
        torch.multinomial(measured['final'], 1, generator=generator))
    view = candidate_view(measured, tokenizer, settings, chosen=id)
    chosen = next(row for row in view['candidates'] if row['token_id'] == id)
    session['steps'].append(dict(**view, position=len(session['steps']), settings=settings,
        prefix_text=tokenizer.decode(session['prompt_token_ids']+session['generated_token_ids'], skip_special_tokens=False),
        chosen=chosen, elapsed_seconds=elapsed))
    session['generated_token_ids'].append(id)
    session['continuation'] = tokenizer.decode(session['generated_token_ids'], skip_special_tokens=True)
    session['_rng_state'] = base64.b64encode(generator.get_state().numpy().tobytes()).decode()
    count = len(session['generated_token_ids'])
    if id == tokenizer.eos_token_id:
        reason = 'eos'
    elif len(session['prompt_token_ids'])+count >= session['checkpoint']['context_length']:
        reason = 'context_limit'
    elif count >= session['max_new_tokens']:
        reason = 'token_budget'
    else:
        reason = None
    session.update(stop_reason=reason, status='completed' if reason else 'ready')
    save_session(session)


@router.get('/descriptor')
def descriptor():
    return dict(id='sampling', default_settings=Settings().model_dump(), max_new_tokens=MAX_TOKENS,
                max_sessions=MAX_SESSIONS,
                preview_consumes_rng=False, raw_prompt=True,
                measurement_scope='Step time includes forward computation, logits transfer and filtering; checkpoint loading and persistence are excluded.')


@router.get('/checkpoints')
def checkpoints():
    return dict(checkpoints=[public(row) for row in registered_checkpoints().values()],
        available_devices=['cpu','cuda'] if torch.cuda.is_available() else ['cpu'],
        default_device='cuda' if torch.cuda.is_available() else 'cpu')


@router.post('/sessions')
def create_session(request: NewSession):
    if not request.prompt.strip():
        raise HTTPException(422, 'Enter a nonempty prompt.')
    with session_lock, computation():
        if len(list(directory().glob('*.json'))) >= MAX_SESSIONS:
            raise HTTPException(409, 'The saved-session limit has been reached. Remove old sessions before creating another.')
        row = checkpoint(request.checkpoint_id)
        device = request.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        if device == 'cuda' and not torch.cuda.is_available():
            raise HTTPException(422, 'CUDA is unavailable in this runtime. Select CPU explicitly.')
        model, tokenizer, loaded_device = model_for(row, device)
        identity = identities(row, model, tokenizer, loaded_device)
        checkpoint(row['id'])  # Detect replacement while loading the model.
        ids = tokenizer.encode(request.prompt)
        if not ids or len(ids) >= identity['context_length']:
            raise HTTPException(422, 'The prompt must leave room for a new token within the model context.')
        generator = torch.Generator(device='cpu').manual_seed(request.seed)
        now = datetime.now(timezone.utc).isoformat()
        session = dict(session_id=uuid.uuid4().hex, checkpoint=identity, prompt=request.prompt,
            prompt_token_ids=ids, generated_token_ids=[], continuation='', seed=request.seed,
            max_new_tokens=request.max_new_tokens, effective_max_new_tokens=min(request.max_new_tokens, identity['context_length']-len(ids)),
            device=device, status='ready', stop_reason=None, steps=[], created_at=now, updated_at=now,
            _rng_state=base64.b64encode(generator.get_state().numpy().tobytes()).decode())
        save_session(session)
        return public(session)


@router.get('/sessions')
def sessions():
    result = []
    for path in directory().glob('*.json'):
        session = load_session(path.stem)
        result.append({key:session[key] for key in ['session_id','checkpoint','prompt','seed','status','stop_reason','created_at','updated_at']})
    return {'sessions':sorted(result, key=lambda row:row['created_at'], reverse=True)}


@router.get('/sessions/{session_id}')
def get_session(session_id: str):
    return public(load_session(session_id))


@router.delete('/sessions/{session_id}')
def delete_session(session_id: str):
    with session_lock:
        load_session(session_id)
        session_path(session_id).unlink()
    return {'deleted':True}


@router.post('/sessions/{session_id}/preview')
def preview(session_id: str, request: Settings):
    with session_lock, computation():
        session = load_session(session_id)
        model, tokenizer, device = ensure_model(session)
        settings = request.model_dump()
        measured, elapsed = inspect(session, settings, model, tokenizer, device)
        return dict(**candidate_view(measured, tokenizer, settings), position=len(session['steps']),
                    settings=settings, elapsed_seconds=elapsed,
                    prefix_text=tokenizer.decode(session['prompt_token_ids']+session['generated_token_ids'], skip_special_tokens=False))


@router.post('/sessions/{session_id}/step')
def step(session_id: str, request: Settings):
    with session_lock, computation():
        session = load_session(session_id)
        draw(session, request.model_dump(), *ensure_model(session))
        return public(session)


@router.post('/sessions/{session_id}/generate')
def generate(session_id: str, request: Generate):
    with session_lock, computation():
        session = load_session(session_id)
        if session['status'] == 'completed':
            raise HTTPException(409, 'This session already reached its stop condition.')
        model, tokenizer, device = ensure_model(session)
        settings = request.model_dump(exclude={'max_new_tokens'})
        for _ in range(request.max_new_tokens):
            draw(session, settings, model, tokenizer, device)
            if session['status'] == 'completed':
                break
        return public(session)


@router.get('/comparisons')
def compare(session_a: str, session_b: str):
    if session_a == session_b:
        raise HTTPException(422, 'Choose two different sessions.')
    a, b = load_session(session_a), load_session(session_b)
    checks = []
    for key,label in [('weights_sha256','Model weights'),('tokenizer_sha256','Tokenizer'),
                      ('config_sha256','Model configuration'),('device','Device'),('device_name','Hardware'),
                      ('dtype','Precision'),('torch_version','PyTorch version'),
                      ('transformers_version','Transformers version'),('cuda_version','CUDA version')]:
        known = key in a['checkpoint'] and key in b['checkpoint']
        av,bv = a['checkpoint'].get(key),b['checkpoint'].get(key)
        checks.append(dict(id=key,label=label,match=av==bv if known else None,
            detail=(f'A: {str(av)[:80]}; B: {str(bv)[:80]}' if known else 'Not recorded in one or both sessions.')))
    for key,label in [('prompt_token_ids','Prompt tokens'),('seed','Random seed'),('max_new_tokens','Token budget')]:
        checks.append(dict(id=key,label=label,match=a[key]==b[key],detail=f'A: {str(a[key])[:80]}; B: {str(b[key])[:80]}'))
    differences = []
    for index in range(max(len(a['steps']),len(b['steps']))):
        av = a['steps'][index]['settings'] if index<len(a['steps']) else None
        bv = b['steps'][index]['settings'] if index<len(b['steps']) else None
        if av != bv:
            for key in ['temperature','top_k','top_p']:
                aa,bb = av.get(key) if av else None,bv.get(key) if bv else None
                if aa != bb:differences.append(dict(field=f'step[{index}].{key}',position=index,a=aa,b=bb))
    checks.append(dict(id='completed',label='Both continuations finished',
                       match=a['status']=='completed' and b['status']=='completed',
                       detail=f'A: {a["status"]}; B: {b["status"]}'))
    warnings = []
    for row in checks:
        if row['match'] is True:
            continue
        if row['id']=='completed':
            warnings.append('Finish both continuations before interpreting the comparison.')
        elif row['match'] is None:
            warnings.append(row['label']+' was not recorded in one or both sessions.')
        else:
            warnings.append(row['label']+' differs.')
    return dict(session_a=public(a),session_b=public(b),settings_differences=differences,
                comparability=dict(comparable=not warnings,checks=checks,warnings=warnings))
