"""Private credential persistence and explicit, offline-testable Hub verification."""
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gui/backend'), str(ROOT / 'src')]
import profile_store
from profile_store import ProfileError, ProfileStore, resolve_hf_token


class ProfileStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory(prefix='profile-store-'))
        self.store = ProfileStore(self.directory)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.cache = self.enterContext(patch('profile_store.cached_hf_token', return_value=None))
        self.hub = self.enterContext(patch('huggingface_hub.HfApi'))
        self.hub.return_value.whoami.return_value = dict(name='fixture-user', fullname='Fixture User', auth=dict(accessToken='not-for-storage'))

    def test_connection_is_verified_then_written_privately_and_never_returned(self):
        token = 'hf_fixture_profile_secret'
        result = self.store.connect(token)
        self.assertEqual(result, dict(connected=True, source='profile', verified=True,
                                      username='fixture-user', display_name='Fixture User'))
        self.hub.assert_called_once_with(token=token)
        self.assertEqual(stat.S_IMODE(self.store.directory.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(self.store.path.stat().st_mode), 0o600)
        saved = json.loads(self.store.path.read_text())
        self.assertEqual(saved['token'], token)
        self.assertNotIn('auth', saved['verification'])
        self.assertNotIn(token, json.dumps(result))
        self.assertNotIn('not-for-storage', self.store.path.read_text())
        self.assertEqual(ProfileStore(self.directory).status(), result)
        self.assertEqual(list(self.store.directory.iterdir()), [self.store.path])

    def test_status_uses_only_local_state_and_no_library_token_refresh(self):
        self.hub.side_effect = AssertionError('GET must not contact the Hub')
        with patch('huggingface_hub.get_token', side_effect=AssertionError('GET must not refresh credentials')):
            self.assertEqual(self.store.status(), dict(connected=False, source=None, verified=False))
            os.environ['HF_TOKEN'] = 'hf_fixture_environment'
            self.assertEqual(self.store.status(), dict(connected=True, source='environment', verified=False))
        self.hub.assert_not_called()
        self.assertFalse(self.store.directory.exists())

    def test_request_profile_environment_and_cache_precedence(self):
        self.cache.return_value = 'hf_fixture_cache'
        with patch('profile_store.get_profile_store', return_value=self.store):
            self.assertEqual(resolve_hf_token(), 'hf_fixture_cache')
            os.environ['HUGGING_FACE_HUB_TOKEN'] = 'hf_fixture_legacy_environment'
            self.assertEqual(resolve_hf_token(), 'hf_fixture_legacy_environment')
            os.environ['HF_TOKEN'] = 'hf_fixture_environment'
            self.assertEqual(resolve_hf_token(), 'hf_fixture_environment')
            self.store.connect('hf_fixture_profile')
            self.assertEqual(resolve_hf_token(''), 'hf_fixture_profile')
            self.assertEqual(resolve_hf_token(' hf_fixture_request '), 'hf_fixture_request')
        self.assertEqual(self.store.status()['source'], 'profile')

    def test_failed_connection_preserves_previous_credentials_and_redacts_hub_errors(self):
        self.store.connect('hf_fixture_previous')
        before = self.store.path.read_bytes()
        error = RuntimeError('Authorization Bearer hf_fixture_rejected')
        error.response = SimpleNamespace(status_code=401)
        self.hub.return_value.whoami.side_effect = error
        with self.assertRaises(ProfileError) as caught:
            self.store.connect('hf_fixture_rejected')
        self.assertEqual(caught.exception.code, 'hf_auth_invalid')
        self.assertEqual(caught.exception.status, 401)
        self.assertNotIn('hf_fixture_rejected', str(caught.exception))
        self.assertEqual(self.store.path.read_bytes(), before)

    def test_interrupted_atomic_replace_keeps_previous_saved_connection(self):
        self.store.connect('hf_fixture_previous')
        before = self.store.path.read_bytes()
        with patch.object(Path, 'replace', side_effect=OSError('fixture write interrupted')):
            with self.assertRaises(ProfileError) as caught:
                self.store.connect('hf_fixture_replacement')
        self.assertEqual(caught.exception.code, 'hf_profile_write_failed')
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertEqual(list(self.store.directory.iterdir()), [self.store.path])

    def test_environment_check_remembers_only_identity_and_invalidates_changed_credentials(self):
        os.environ['HF_TOKEN'] = 'hf_fixture_environment'
        self.assertTrue(self.store.check()['verified'])
        self.assertNotIn('hf_fixture_environment', self.store.path.read_text())
        self.assertEqual(self.store.status()['username'], 'fixture-user')
        os.environ['HF_TOKEN'] = 'hf_fixture_other_environment'
        self.assertEqual(self.store.status(), dict(connected=True, source='environment', verified=False))

    def test_failed_check_forgets_verified_identity_without_removing_token(self):
        self.store.connect('hf_fixture_profile')
        self.hub.return_value.whoami.side_effect = RuntimeError('Server echoed hf_fixture_profile')
        with self.assertRaises(ProfileError) as caught:
            self.store.check()
        self.assertEqual(caught.exception.code, 'hf_unavailable')
        self.assertNotIn('hf_fixture_profile', str(caught.exception))
        self.assertEqual(self.store.status(), dict(connected=True, source='profile', verified=False))
        self.assertEqual(self.store.resolve(), 'hf_fixture_profile')

    def test_disconnect_removes_only_profile_credentials_and_preserves_external_sources(self):
        os.environ['HF_TOKEN'] = 'hf_fixture_environment'
        self.store.connect('hf_fixture_profile')
        self.assertEqual(self.store.disconnect(), dict(connected=True, source='environment', verified=False))
        self.assertFalse(self.store.path.exists())
        self.assertEqual(os.environ['HF_TOKEN'], 'hf_fixture_environment')
        os.environ.pop('HF_TOKEN')
        self.cache.return_value = 'hf_fixture_cache'
        self.assertEqual(self.store.disconnect(), dict(connected=True, source='cache', verified=False))
        self.assertEqual(self.store.resolve(), 'hf_fixture_cache')

    def test_standard_cache_is_read_without_authentication_or_refresh(self):
        path = Path(self.directory) / 'standard-hf-token'
        path.write_text('hf_fixture_cached_secret\n')
        with patch('huggingface_hub.constants.HF_TOKEN_PATH', str(path)), patch('huggingface_hub.get_token', side_effect=AssertionError('No refresh')):
            self.assertEqual(_real_cached_hf_token(), 'hf_fixture_cached_secret')
        self.hub.assert_not_called()

    def test_identity_response_cannot_echo_a_token_into_public_metadata(self):
        self.hub.return_value.whoami.return_value = dict(name='fixture-user', fullname='hf_fixture_secret')
        with self.assertRaises(ProfileError) as caught:
            self.store.connect('hf_fixture_secret')
        self.assertEqual(caught.exception.code, 'hf_identity_invalid')
        self.assertFalse(self.store.path.exists())

    def test_corrupt_cached_identity_never_returns_a_credential(self):
        token = 'hf_fixture_private'
        self.store.connect(token)
        saved = json.loads(self.store.path.read_text())
        for field in ('username', 'display_name'):
            corrupt = json.loads(json.dumps(saved))
            corrupt['verification'][field] = token
            self.store.path.write_text(json.dumps(corrupt))
            state = self.store.status()
            self.assertEqual(state, dict(connected=True, source='profile', verified=False))
            self.assertNotIn(token, json.dumps(state))


_real_cached_hf_token = profile_store.cached_hf_token
