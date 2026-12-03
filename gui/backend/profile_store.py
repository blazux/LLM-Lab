"""Installation-local Hub credentials, separate from models and training history."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading

from run_store import data_directory


class ProfileError(Exception):
    def __init__(self, code, message, status=500):
        super().__init__(message)
        self.code, self.status = code, status


def _token(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def _fingerprint(token):
    return hashlib.sha256(token.encode()).hexdigest()


def _public_identity(username, display_name, token):
    if (not isinstance(username, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,255}', username)
            or token in username or isinstance(display_name, str) and token in display_name):
        return None
    result = dict(username=username)
    if isinstance(display_name, str) and display_name.strip():
        result['display_name'] = display_name.strip()[:256]
    return result


def cached_hf_token():
    """Read the standard local token file without refresh, login or OIDC calls."""
    from huggingface_hub.constants import HF_TOKEN_PATH
    try:
        return _token(Path(HF_TOKEN_PATH).read_text())
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError):
        raise ProfileError('hf_cache_unavailable', 'The local Hugging Face credential cache cannot be read.') from None


def verified_identity(token):
    """Contact the Hub only in response to an explicit connection/check action."""
    from huggingface_hub import HfApi
    try:
        identity = HfApi(token=token).whoami()
    except Exception as error:
        status = getattr(getattr(error, 'response', None), 'status_code', None)
        if status in {401, 403}:
            raise ProfileError('hf_auth_invalid', 'Hugging Face rejected this connection. Check the token and its permissions.', 401) from None
        raise ProfileError('hf_unavailable', 'The Hugging Face connection could not be verified. Try again later.', 502) from None
    username = identity.get('name') if isinstance(identity, dict) else None
    display_name = identity.get('fullname') if isinstance(identity, dict) else None
    result = _public_identity(username, display_name, token)
    if result is None:
        raise ProfileError('hf_identity_invalid', 'Hugging Face returned an unsupported account response.', 502)
    return result


class ProfileStore:
    def __init__(self, directory):
        self.directory = Path(directory) / 'private'
        self.path = self.directory / 'profile-huggingface.json'
        self.lock = threading.RLock()

    def _read(self):
        try:
            if self.directory.is_symlink() or self.path.is_symlink():
                raise ValueError('Credential paths must be local files.')
            value = json.loads(self.path.read_text())
            if not isinstance(value, dict):
                raise ValueError('Invalid credential envelope.')
            return value
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, UnicodeError):
            raise ProfileError('hf_profile_unavailable', 'The saved Hugging Face connection cannot be read. Remove or replace it in the profile.') from None

    def _write(self, value):
        temporary = None
        try:
            if self.directory.is_symlink():
                raise ValueError('Credential directory must not be a symlink.')
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.directory.chmod(0o700)
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.directory,
                                             prefix='.profile-huggingface-', delete=False) as output:
                temporary = Path(output.name)
                os.fchmod(output.fileno(), 0o600)
                json.dump(value, output, ensure_ascii=False, allow_nan=False)
                output.flush()
                os.fsync(output.fileno())
            temporary.replace(self.path)
        except (OSError, ValueError):
            raise ProfileError('hf_profile_write_failed', 'The Hugging Face connection could not be saved in this installation.', 500) from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @staticmethod
    def _resolve(value):
        profile = _token(value.get('token'))
        if profile:
            return profile, 'profile'
        environment = _token(os.environ.get('HF_TOKEN')) or _token(os.environ.get('HUGGING_FACE_HUB_TOKEN'))
        if environment:
            return environment, 'environment'
        cached = cached_hf_token()
        return (cached, 'cache') if cached else (None, None)

    @staticmethod
    def _state(value, token, source):
        state = dict(connected=token is not None, source=source, verified=False)
        verification = value.get('verification', {})
        if (token and isinstance(verification, dict) and verification.get('source') == source
                and verification.get('fingerprint') == _fingerprint(token)):
            identity = _public_identity(verification.get('username'), verification.get('display_name'), token)
            if verification.get('verified') is True and identity is not None:
                state.update(verified=True, **identity)
        return state

    def status(self):
        with self.lock:
            value = self._read()
            return self._state(value, *self._resolve(value))

    def resolve(self):
        with self.lock:
            return self._resolve(self._read())[0]

    def connect(self, token):
        token = _token(token)
        if not token or len(token) > 8192 or any(character.isspace() for character in token):
            raise ProfileError('hf_token_invalid', 'Provide a Hugging Face access token.', 422)
        identity = verified_identity(token)
        value = dict(token=token, verification=dict(source='profile', fingerprint=_fingerprint(token),
                                                  verified=True, **identity))
        with self.lock:
            self._write(value)
        return self._state(value, token, 'profile')

    def check(self):
        with self.lock:
            value = self._read()
            token, source = self._resolve(value)
        if not token:
            raise ProfileError('hf_not_connected', 'No Hugging Face connection is configured.', 409)
        try:
            identity = verified_identity(token)
        except ProfileError:
            with self.lock:
                current = self._read()
                if self._resolve(current) == (token, source):
                    current['verification'] = dict(source=source, fingerprint=_fingerprint(token), verified=False)
                    self._write(current)
            raise
        with self.lock:
            current = self._read()
            if self._resolve(current) != (token, source):
                raise ProfileError('hf_connection_changed', 'The Hugging Face connection changed during verification. Check it again.', 409)
            current['verification'] = dict(source=source, fingerprint=_fingerprint(token), verified=True, **identity)
            self._write(current)
        return self._state(current, token, source)

    def disconnect(self):
        with self.lock:
            try:
                if self.directory.is_symlink():
                    raise ValueError('Credential directory must not be a symlink.')
                self.path.unlink(missing_ok=True)
            except (OSError, ValueError):
                raise ProfileError('hf_profile_remove_failed', 'The saved Hugging Face connection could not be removed.', 500) from None
            return self._state({}, *self._resolve({}))


_default = None
_default_lock = threading.Lock()


def get_profile_store():
    global _default
    with _default_lock:
        if _default is None:
            _default = ProfileStore(data_directory())
        return _default


def resolve_hf_token(explicit=None):
    """Keep a request token authoritative; otherwise use this installation's connection."""
    return _token(explicit) or get_profile_store().resolve()
