"""Cross-site browser requests cannot mutate or verify the stored Hub connection."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gui/backend'), str(ROOT / 'src')]
from profile_store import ProfileStore


class ProfileOriginTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.testclient import TestClient
        from api import profile
        from main import app as application
        self.directory = self.enterContext(tempfile.TemporaryDirectory(prefix='profile-origin-'))
        self.store = ProfileStore(self.directory)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch('profile_store.cached_hf_token', return_value=None))
        self.enterContext(patch.object(profile, 'get_profile_store', return_value=self.store))
        self.hub = self.enterContext(patch('huggingface_hub.HfApi'))
        self.hub.return_value.whoami.return_value = dict(name='fixture-user')
        app = FastAPI()
        middleware = next(item for item in application.user_middleware if item.cls is CORSMiddleware)
        app.add_middleware(middleware.cls, **middleware.kwargs)
        app.include_router(profile.router, prefix='/api/profile')
        # Use the actual CORS configuration without starting the real app's lifespan.
        self.client = self.enterContext(TestClient(app, base_url='https://lab.example'))

    def test_third_party_simple_check_is_rejected_before_hub_execution(self):
        self.store.connect('hf_fixture_profile')
        self.hub.reset_mock()
        response = self.client.post('/api/profile/huggingface/check', headers={'Origin': 'https://other.example'})
        self.assertEqual(response.status_code, 403, response.text)
        self.assertEqual(response.json()['detail']['code'], 'hf_origin_rejected')
        self.hub.assert_not_called()
        self.assertNotIn('hf_fixture_profile', response.text)

    def test_third_party_cannot_replace_or_delete_the_connection(self):
        self.store.connect('hf_fixture_profile')
        before = self.store.path.read_bytes()
        self.hub.reset_mock()
        for origin in ('https://other.example', 'null', 'https://localhost.other.example',
                       'https://localhost@other.example', 'https://lab.example:444'):
            with self.subTest(origin=origin):
                response = self.client.post('/api/profile/huggingface', json={'token': 'hf_fixture_replacement'}, headers={'Origin': origin})
                self.assertEqual(response.status_code, 403, response.text)
                response = self.client.delete('/api/profile/huggingface', headers={'Origin': origin})
                self.assertEqual(response.status_code, 403, response.text)
                self.assertEqual(self.store.path.read_bytes(), before)
        self.hub.assert_not_called()

    def test_same_origin_remote_interface_and_no_origin_cli_remain_usable(self):
        self.store.connect('hf_fixture_profile')
        for origin in (None, 'https://lab.example', 'https://lab.example:443'):
            with self.subTest(origin=origin):
                response = self.client.post('/api/profile/huggingface/check', headers={'Origin': origin} if origin else {})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertTrue(response.json()['verified'])

    def test_loopback_development_origins_can_verify_and_pass_preflight(self):
        self.store.connect('hf_fixture_profile')
        self.hub.reset_mock()
        for origin in ('http://localhost:5173', 'http://127.0.0.1:5173', 'http://[::1]:5173', 'https://localhost'):
            with self.subTest(origin=origin):
                response = self.client.options('/api/profile/huggingface', headers={
                    'Origin': origin, 'Access-Control-Request-Method': 'POST',
                    'Access-Control-Request-Headers': 'content-type'})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.headers['access-control-allow-origin'], origin)
                response = self.client.post('/api/profile/huggingface/check', headers={'Origin': origin})
                self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.hub.call_count, 4)

    def test_third_party_get_has_no_cors_access_and_preflight_does_not_execute(self):
        origin = 'https://other.example'
        response = self.client.get('/api/profile/huggingface', headers={'Origin': origin})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotIn('access-control-allow-origin', response.headers)
        response = self.client.options('/api/profile/huggingface', headers={
            'Origin': origin, 'Access-Control-Request-Method': 'POST',
            'Access-Control-Request-Headers': 'content-type'})
        self.assertEqual(response.status_code, 400, response.text)
        self.assertNotIn('access-control-allow-origin', response.headers)
        self.hub.assert_not_called()
