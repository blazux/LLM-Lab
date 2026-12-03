"""Optional installation-local Hugging Face connection; no application account."""
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from profile_store import ProfileError, get_profile_store


def allowed_profile_origin(origin, request):
    try:
        candidate = urlsplit(origin)
        if (candidate.scheme not in {'http', 'https'} or not candidate.hostname
                or candidate.username is not None or candidate.password is not None
                or candidate.path or candidate.query or candidate.fragment):
            return False
        candidate_port = candidate.port or (443 if candidate.scheme == 'https' else 80)
        if candidate.hostname.lower() in {'localhost', '127.0.0.1', '::1'}:
            return True
        current = urlsplit(str(request.url))
        current_port = current.port or (443 if current.scheme == 'https' else 80)
        return (candidate.scheme, candidate.hostname.lower(), candidate_port) == (current.scheme, current.hostname.lower(), current_port)
    except ValueError:
        return False


class PrivateValidationRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def without_request_values(request):
            origin = request.headers.get('origin')
            if request.method in {'POST', 'DELETE'} and origin is not None and not allowed_profile_origin(origin, request):
                raise HTTPException(403, detail=dict(code='hf_origin_rejected', message='Open the profile from this installation before changing its connection.'))
            try:
                return await handle(request)
            except RequestValidationError:
                # FastAPI's default validation response includes submitted values.
                raise HTTPException(422, detail=dict(code='hf_request_invalid', message='Provide only a valid Hugging Face access token.')) from None
        return without_request_values


router = APIRouter(route_class=PrivateValidationRoute)


class ConnectionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    token: SecretStr = Field(min_length=1, max_length=8192)


class ConnectionState(BaseModel):
    connected: bool
    source: Literal['profile', 'environment', 'cache'] | None
    verified: bool
    username: str | None = None
    display_name: str | None = None


def perform(action, *args):
    try:
        return action(*args)
    except ProfileError as error:
        raise HTTPException(error.status, detail=dict(code=error.code, message=str(error))) from None


@router.get('/huggingface', response_model=ConnectionState, response_model_exclude_unset=True)
def huggingface_status():
    return perform(get_profile_store().status)


@router.post('/huggingface', response_model=ConnectionState, response_model_exclude_unset=True)
def connect_huggingface(request: ConnectionRequest):
    return perform(get_profile_store().connect, request.token.get_secret_value())


@router.post('/huggingface/check', response_model=ConnectionState, response_model_exclude_unset=True)
def check_huggingface():
    return perform(get_profile_store().check)


@router.delete('/huggingface', response_model=ConnectionState, response_model_exclude_unset=True)
def disconnect_huggingface():
    return perform(get_profile_store().disconnect)
