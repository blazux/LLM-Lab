"""Profile routes never return credentials, including malformed request values."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gui/backend'), str(ROOT / 'src')]
from profile_store import ProfileStore


class ProfileApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import profile
        self.directory = self.enterContext(tempfile.TemporaryDirectory(prefix='profile-api-'))
        self.store = ProfileStore(self.directory)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch('profile_store.cached_hf_token', return_value=None))
        self.enterContext(patch.object(profile, 'get_profile_store', return_value=self.store))
        self.hub = self.enterContext(patch('huggingface_hub.HfApi'))
        self.hub.return_value.whoami.return_value = dict(name='fixture-user', fullname='Fixture User')
        app = FastAPI()
        app.include_router(profile.router, prefix='/api/profile')
        self.client = self.enterContext(TestClient(app))

    def test_read_connect_check_and_disconnect_use_only_public_connection_metadata(self):
        url = '/api/profile/huggingface'
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), dict(connected=False, source=None, verified=False))
        self.hub.assert_not_called()
        connected = self.client.post(url, json=dict(token='hf_fixture_private'))
        self.assertEqual(connected.status_code, 200, connected.text)
        self.assertEqual(connected.json()['username'], 'fixture-user')
        self.assertNotIn('hf_fixture_private', connected.text)
        self.hub.reset_mock()
        self.assertEqual(self.client.get(url).json(), connected.json())
        self.hub.assert_not_called()
        checked = self.client.post(url + '/check')
        self.assertEqual(checked.status_code, 200, checked.text)
        self.assertTrue(checked.json()['verified'])
        self.hub.assert_called_once_with(token='hf_fixture_private')
        disconnected = self.client.delete(url)
        self.assertEqual(disconnected.json(), dict(connected=False, source=None, verified=False))

    def test_bad_requests_never_echo_secrets_through_pydantic_validation(self):
        for value in (dict(token='hf_fixture_private', extra='hf_fixture_private'),
                      dict(token=['hf_fixture_private']), dict(token='hf_fixture_private' * 1000),
                      dict(token=''), dict(token='hf_fixture_private with spaces')):
            response = self.client.post('/api/profile/huggingface', json=value)
            self.assertEqual(response.status_code, 422, response.text)
            self.assertNotIn('hf_fixture_private', response.text)
            self.assertNotIn('input', response.json()['detail'])
        self.hub.assert_not_called()

    def test_hub_failure_is_sanitized_and_a_missing_connection_is_explicit(self):
        response = self.client.post('/api/profile/huggingface/check')
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()['detail']['code'], 'hf_not_connected')
        error = RuntimeError('request failed with Bearer hf_fixture_private')
        error.response = SimpleNamespace(status_code=403)
        self.hub.return_value.whoami.side_effect = error
        response = self.client.post('/api/profile/huggingface', json=dict(token='hf_fixture_private'))
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()['detail']['code'], 'hf_auth_invalid')
        self.assertNotIn('hf_fixture_private', response.text)
        self.assertFalse(self.store.path.exists())

    def test_delete_retains_an_environment_connection_without_hub_calls(self):
        self.client.post('/api/profile/huggingface', json=dict(token='hf_fixture_private'))
        os.environ['HF_TOKEN'] = 'hf_fixture_environment'
        self.hub.reset_mock()
        response = self.client.delete('/api/profile/huggingface')
        self.assertEqual(response.json(), dict(connected=True, source='environment', verified=False))
        self.assertNotIn('hf_fixture_environment', response.text)
        self.hub.assert_not_called()

    def test_export_resolves_the_profile_connection_and_redacts_a_failed_upload(self):
        from api import export as export_api
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        self.store.connect('hf_fixture_profile')
        app = FastAPI()
        app.include_router(export_api.router, prefix='/api/export')
        checkpoint = Path(self.directory) / 'fixture.pt'
        checkpoint.write_bytes(b'Not model weights: boundary fixture only')
        info = SimpleNamespace(format=SimpleNamespace(value='custom'), vllm_compatible=False)
        with TestClient(app) as client, patch('profile_store.get_profile_store', return_value=self.store), \
             patch.object(export_api.torch, 'load', return_value=dict(model_config={})), \
             patch('export.detect_export_format', return_value=info), \
             patch('export.export_to_hub', return_value='https://huggingface.co/fixture/model') as upload:
            request = dict(checkpoint_path=str(checkpoint), repo_id='fixture/model', private=True)
            response = client.post('/api/export/hub', json=request)
            self.assertTrue(response.json()['success'], response.text)
            self.assertEqual(upload.call_args.kwargs['token'], 'hf_fixture_profile')
            self.assertNotIn('hf_fixture_profile', response.text)
            client.post('/api/export/hub', json=dict(request, hf_token='hf_fixture_explicit'))
            self.assertEqual(upload.call_args.kwargs['token'], 'hf_fixture_explicit')
            upload.side_effect = RuntimeError('Upload failed: hf_fixture_profile')
            response = client.post('/api/export/hub', json=request)
            self.assertFalse(response.json()['success'])
            self.assertNotIn('hf_fixture_profile', response.text)
