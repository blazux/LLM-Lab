import sys
import time
from pathlib import Path
from contextlib import contextmanager
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import torch
import os
import threading

# Import from existing LLM-Lab source
project_root = str(Path(__file__).parent.parent.parent.parent)
sys.path.insert(0, project_root)
sys.path.insert(0, str(Path(project_root) / 'src'))

from inference.inference import load_model_for_inference, generate_text

from run_store import get_run_store

router = APIRouter()

# Global model cache (avoid reloading for consecutive requests)
_model_cache = {
    "checkpoint_path": None,
    "signature": None,
    "model": None,
    "tokenizer": None,
    "device": None,
    "is_chat_model": False
}


model_lock = threading.RLock()


@contextmanager
def model_computation():
    from .training import training_state
    from .assembly import probe_lock
    if training_state.get('is_training') or not probe_lock.acquire(blocking=False):
        raise HTTPException(409, 'A model computation or training run is active. Wait for it to finish.')
    try:
        if not model_lock.acquire(blocking=False):
            raise HTTPException(409, 'A model is generating a response. Try again when it finishes.')
        try:
            if training_state.get('is_training'):
                raise HTTPException(409, 'Training is active. Wait for it to finish.')
            yield
        finally:
            model_lock.release()
    finally:
        probe_lock.release()


def cached_model(checkpoint_path, device=None, local_files_only=False):
    """Share one replaceable model cache across inference surfaces."""
    selected_device = str(torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu')))
    path = Path(checkpoint_path).resolve()
    stat = path.stat()
    signature = (str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, selected_device)
    with model_lock:
        if _model_cache.get('model') is None or _model_cache.get('signature') != signature:
            _model_cache.update(checkpoint_path=None, signature=None, model=None, tokenizer=None, device=None)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if device is None and not local_files_only:
                model, tokenizer, loaded_device = load_model_for_inference(str(path))
            else:
                model, tokenizer, loaded_device = load_model_for_inference(str(path), device=selected_device,
                    local_files_only=local_files_only)
            _model_cache.update(signature=signature, checkpoint_path=str(path), model=model,
                tokenizer=tokenizer, device=loaded_device,
                is_chat_model=False)
            # Saved training-stage markers determine the legacy chat template.
            checkpoint = torch.load(str(path), map_location='cpu', weights_only=False)
            _model_cache['is_chat_model'] = 'sft_config' in checkpoint or 'rlhf_config' in checkpoint
            _model_cache['step'] = checkpoint.get('step')
        return (_model_cache['model'], _model_cache['tokenizer'], _model_cache['device'],
                _model_cache['is_chat_model'])


class GenerateRequest(BaseModel):
    checkpoint_path: str
    prompt: str
    max_tokens: int = 100
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    strategy: str = "top_p"


class GenerateResponse(BaseModel):
    generated_text: str
    tokens_generated: int
    tokens_per_second: float
    prompt_tokens: int


@router.get("/checkpoints")
def list_checkpoints(run_id: Optional[str] = None, load_metadata: bool = True):
    """List checkpoint files; skip loading weights when only file availability is needed."""
    checkpoints = []
    try:
        files = get_run_store().checkpoint_files(run_id)
    except KeyError:
        raise HTTPException(404, 'Run not found')
    for ckpt_file in files:
        try:
            stat = ckpt_file.stat()
        except FileNotFoundError:
            # A run can replace or remove a checkpoint after discovery.
            continue
        entry = {
            "name": f"{ckpt_file.parent.parent.name if ckpt_file.parent.name == 'checkpoints' else ckpt_file.parent.name} / {ckpt_file.name}",
            "path": str(ckpt_file),
            "step": "Unknown",
            "type": "Unknown",
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "modified": stat.st_mtime,
        }
        if not load_metadata:
            checkpoints.append(entry)
            continue

        # Try to load checkpoint metadata
        try:
            checkpoint = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
            step = checkpoint.get('step', 'N/A')
            is_rlhf = 'rlhf_config' in checkpoint
            is_sft = 'sft_config' in checkpoint

            if is_rlhf:
                model_type = "RLHF"
            elif is_sft:
                model_type = "SFT"
            else:
                model_type = "Base"

            entry.update(step=step, type=model_type)
        except Exception as e:
            entry["error"] = str(e)
        checkpoints.append(entry)

    # Sort by modified time (newest first)
    checkpoints.sort(key=lambda x: x['modified'], reverse=True)

    return {"checkpoints": checkpoints}


@router.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    """Generate text from a checkpoint"""
    global _model_cache

    # Validate checkpoint exists
    if not os.path.exists(request.checkpoint_path):
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {request.checkpoint_path}")

    try:
        with model_computation():
            model, tokenizer, device, is_chat_model = cached_model(request.checkpoint_path)

            # Apply chat template if this is a chat model
            if is_chat_model:
                # Use text markers matching SFT training format
                formatted_prompt = f"User: {request.prompt}\n\nAssistant:"
                print(f"Applied chat template: {repr(formatted_prompt[:100])}...")
                # Debug: verify tokenization
                token_ids = tokenizer.encode(formatted_prompt)
                print(f"Token IDs (first 15): {token_ids[:15]}")
                print(f"Decoded tokens: {[tokenizer.decode([t]) for t in token_ids[:10]]}")
            else:
                formatted_prompt = request.prompt

            # Count prompt tokens
            prompt_tokens = len(tokenizer.encode(formatted_prompt))

            # Generate text
            start_time = time.time()
            generated_text = generate_text(
                model=model,
                tokenizer=tokenizer,
                device=device,
                prompt=formatted_prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                strategy=request.strategy
            )
            end_time = time.time()

            # Calculate stats (generated_text now only contains new tokens, not the prompt)
            tokens_generated = len(tokenizer.encode(generated_text))
            generation_time = end_time - start_time
            tokens_per_second = tokens_generated / generation_time if generation_time > 0 else 0

            return GenerateResponse(
                generated_text=generated_text,
                tokens_generated=tokens_generated,
                tokens_per_second=round(tokens_per_second, 2),
                prompt_tokens=prompt_tokens
            )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@router.post("/unload")
def unload_model():
    """Unload the shared cache without racing a forward pass."""
    with model_lock:
        loaded = _model_cache.get('model') is not None
        _model_cache.update(checkpoint_path=None, signature=None, model=None, tokenizer=None,
                            device=None, step=None, is_chat_model=False)
        if loaded and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"success": loaded, "message": "Model unloaded" if loaded else "No model loaded"}
