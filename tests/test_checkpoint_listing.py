"""Checkpoint availability must not load model weights or start computation."""
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'gui/backend')]


class CheckpointListingTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import inference
        from run_store import RunStore

        self.api = inference
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.store = RunStore(self.tmp)
        self.run = self.store.create({'status': 'stopped', 'is_training': False}, 'project-a')
        self.enterContext(patch.object(inference, 'get_run_store', return_value=self.store))
        app = FastAPI()
        app.include_router(inference.router, prefix='/api/inference')
        self.client = self.enterContext(TestClient(app))

    def checkpoint(self, run, name='final_model.pt'):
        path = Path(run['output_dir']) / 'checkpoints' / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'file presence is not checkpoint validity')
        return path

    def test_file_listing_is_run_scoped_and_never_loads_weights(self):
        path = self.checkpoint(self.run)
        other = self.store.create({'status': 'completed'}, 'project-b')
        self.checkpoint(other)
        with patch.object(self.api.torch, 'load', side_effect=AssertionError('Weights must stay unloaded')) as load:
            response = self.client.get('/api/inference/checkpoints', params={
                'run_id': self.run['run_id'], 'load_metadata': 'false',
            })
        self.assertEqual(response.status_code, 200)
        items = response.json()['checkpoints']
        self.assertEqual([item['path'] for item in items], [str(path)])
        self.assertEqual(items[0]['step'], 'Unknown')
        self.assertNotIn('error', items[0])
        load.assert_not_called()

    def test_empty_run_and_missing_run_have_distinct_results(self):
        empty = self.client.get('/api/inference/checkpoints', params={
            'run_id': self.run['run_id'], 'load_metadata': 'false',
        })
        self.assertEqual(empty.status_code, 200)
        self.assertEqual(empty.json(), {'checkpoints': []})
        missing = self.client.get('/api/inference/checkpoints', params={
            'run_id': 'missing', 'load_metadata': 'false',
        })
        self.assertEqual(missing.status_code, 404)

    def test_full_listing_keeps_metadata_and_reports_unreadable_files(self):
        self.checkpoint(self.run)
        url = '/api/inference/checkpoints'
        params = {'run_id': self.run['run_id']}
        with patch.object(self.api.torch, 'load', return_value={'step': 42, 'sft_config': {}}):
            item = self.client.get(url, params=params).json()['checkpoints'][0]
        self.assertEqual((item['step'], item['type']), (42, 'SFT'))
        with patch.object(self.api.torch, 'load', side_effect=ValueError('Invalid checkpoint')):
            response = self.client.get(url, params=params)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['checkpoints'][0]['error'], 'Invalid checkpoint')

    def test_corrupt_or_incompatible_resume_returns_a_read_error_without_starting_work(self):
        from api import training
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        self.store.update(self.run['run_id'], {'training_type': 'pretraining'})
        self.checkpoint(self.run)
        app = FastAPI()
        app.include_router(training.router, prefix='/api/training')
        with TestClient(app) as client, \
             patch.object(training, 'get_run_store', return_value=self.store), \
             patch.object(training, 'start_training', new_callable=AsyncMock) as start:
            for error in (EOFError('Truncated file'), pickle.UnpicklingError('Invalid checkpoint'),
                          ModuleNotFoundError('Unavailable checkpoint class')):
                with self.subTest(error=type(error).__name__), \
                     patch.object(self.api.torch, 'load', side_effect=error):
                    response = client.post(f"/api/training/runs/{self.run['run_id']}/resume",
                                           json={'additional_steps': 0})
                self.assertEqual(response.status_code, 422)
                self.assertIn('Could not read the checkpoint configuration', response.json()['detail'])
            start.assert_not_awaited()
        self.assertEqual(len(self.store.list()), 1)


if __name__ == '__main__':
    unittest.main()
