"""Resume admission only: checkpoint reads and training starts are mocked."""
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'gui/backend')]


class ResumeCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from api import training
        from config.config import ModelConfig, TrainingConfig
        from run_store import RunStore

        self.api = training
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.store = RunStore(temporary)
        self.run = self.store.create({'status': 'stopped', 'is_training': False,
                                      'training_type': 'pretraining'}, 'project-a')
        path = Path(self.run['output_dir']) / 'final_model.pt'
        path.write_bytes(b'synthetic presence only: never unpickled')
        self.saved = {'checkpoint_version': 2, 'step': 3,
                      'model_config': ModelConfig(),
                      'train_config': TrainingConfig(max_steps=10)}
        self.enterContext(patch.object(training, 'get_run_store', return_value=self.store))
        self.load = self.enterContext(patch('torch.load', return_value=self.saved))
        self.start = self.enterContext(patch.object(training, 'start_training', new_callable=AsyncMock))
        self.start.return_value = {'run_id': 'synthetic-new-run'}

    async def resume(self, additional_steps=0):
        from fastapi import HTTPException
        try:
            result = await self.api.resume_run(self.run['run_id'],
                self.api.ResumeRunRequest(additional_steps=additional_steps))
            return 200, result
        except HTTPException as error:
            return error.status_code, {'detail': error.detail}

    def assert_no_work_started(self):
        self.start.assert_not_awaited()
        self.assertEqual([run['run_id'] for run in self.store.list()], [self.run['run_id']])

    async def test_dictionary_configurations_report_unsupported_resume_without_creating_a_run(self):
        for field in ('model_config', 'train_config'):
            saved = {**self.saved, field: asdict(self.saved[field])}
            with self.subTest(field=field), patch('torch.load', return_value=saved):
                status, body = await self.resume()
                self.assertEqual(status, 422)
                self.assertIn('configuration format that does not support resume', body['detail'])
                self.assertIn('recorded history', body['detail'])
                self.assert_no_work_started()

    async def test_legacy_versions_are_rejected_before_creating_a_run(self):
        for version in (None, 1):
            saved = {**self.saved, 'checkpoint_version': version}
            with self.subTest(version=version), patch('torch.load', return_value=saved):
                status, body = await self.resume()
                self.assertEqual(status, 422)
                self.assertIn('legacy format that does not support exact resume', body['detail'])
                self.assert_no_work_started()

    async def test_completed_budget_still_requires_an_explicit_extension(self):
        self.saved['step'] = 10
        status, body = await self.resume()
        self.assertEqual(status, 409)
        self.assertIn('additional optimizer steps', body['detail'])
        self.assert_no_work_started()

    async def test_native_checkpoint_delegates_its_saved_configuration_and_project(self):
        status, _ = await self.resume(additional_steps=4)
        self.assertEqual(status, 200)
        self.start.assert_awaited_once()
        request = self.start.await_args.args[0]
        self.assertEqual(request.model_cfg, asdict(self.saved['model_config']))
        self.assertEqual(request.training_cfg, asdict(self.saved['train_config']))
        self.assertEqual(request.additional_steps, 4)
        self.assertEqual(request.project_id, 'project-a')
        self.assertEqual(len(self.store.list()), 1)


if __name__ == '__main__':
    unittest.main()
