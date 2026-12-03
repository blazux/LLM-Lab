"""The dense curriculum uses durable attempts and isolated real calculation workers."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gui/backend'), str(ROOT / 'src')]
from education_process import EducationProcesses
from education_store import EducationStore
from test_education_dense import dense_graph


class EducationDenseAPITests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import education
        self.temp = self.enterContext(tempfile.TemporaryDirectory(prefix='dense-api-'))
        self.store = EducationStore(self.temp)
        self.processes = EducationProcesses(self.store)
        self.addCleanup(self.processes.shutdown)
        self.enterContext(patch.object(education, 'get_education_store', lambda: self.store))
        self.enterContext(patch.object(education, 'get_education_processes', lambda: self.processes))
        app = FastAPI()
        app.include_router(education.router, prefix='/api/education')
        self.client = self.enterContext(TestClient(app))

    def post(self, url, value):
        response = self.client.post('/api/education' + url, json=value)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def terminal(self, id):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            run = self.client.get('/api/education/runs/' + id).json()
            if run['status'] in {'error', 'completed', 'stopped', 'interrupted'}:
                return run
            time.sleep(.05)
        self.fail('Dense calculation worker did not finish in time.')

    def test_new_chapters_are_empty_and_invalid_attempts_remain_language_attempts(self):
        for number in range(12, 21):
            project = self.post('/projects', dict(chapter_id=f'{number:02}'))
            self.assertEqual(project['curriculum_version'], '4')
            self.assertEqual(project['graph'], dict(nodes=[], edges=[]))
            self.assertEqual((project['task'], project['training']), ({}, {}))
        self.assertEqual(self.client.post('/api/education/projects', json=dict(chapter_id='45')).status_code, 422)
        run = self.post('/runs', dict(project_id=project['id'], graph=project['graph'], task={}, training={}))
        failed = self.terminal(run['id'])
        self.assertEqual(failed['family'], 'language')
        self.assertEqual(failed['status'], 'error')
        self.assertTrue(failed['error']['message'])
        self.assertEqual(failed['request']['graph'], project['graph'])

    def test_pretraining_cache_profile_resume_comparison_and_independent_export(self):
        project = self.post('/projects', dict(chapter_id='20'))
        task = dict(dataset='custom_text', context_length=8, example_mode='blocks',
                    train_fraction=.7, validation_fraction=.15, tokenizer=dict(type='character'),
                    documents=[dict(text='abc abc abc abc', split='train', source='synthetic', language='en', license='CC0'),
                               dict(text='bca bca bca bca', split='train', source='synthetic'),
                               dict(text='abc bca', split='validation'), dict(text='bca abc', split='test')])
        preview = self.post('/dataset-preview', dict(task=task, seed=42, family='language'))
        self.assertEqual(preview['tokenizer_fit_split'], 'train')
        self.assertEqual(preview['corpus_analysis']['document_count'], 4)
        request = dict(project_id=project['id'], task=task,
                       graph=dense_graph(context=8, vocab=preview['vocab_size'], depth=1),
                       training=dict(epochs=5, batch_size=2, learning_rate=.01, optimizer='adamw',
                                     seed=42, weight_decay=.01, device='cpu', accumulation_steps=2,
                                     max_steps=3, checkpoint_interval=2))
        id = self.post('/runs', request)['id']
        run = self.terminal(id)
        self.assertEqual(run['status'], 'completed', run)
        self.assertEqual(run['result']['step'], 3)
        self.assertNotEqual(run['worker_pid'], os.getpid())
        checkpoint = next(e['artifact'] for e in run['events'] if e['type'] == 'checkpoint' and e['artifact'].startswith('checkpoints/'))
        options = dict(prompt='ab', max_new_tokens=3, temperature=0, seed=42, padding_protocol='compact_causal')
        plain = self.post(f'/runs/{id}/generate', options)
        cached = self.post(f'/runs/{id}/generate', {**options, 'use_cache': True})
        self.assertEqual(plain['generated_ids'], cached['generated_ids'])
        self.assertGreater(cached['runtime']['cache']['actual_bytes'], 0)
        inspected = self.post(f'/runs/{id}/inspect', dict(prompt='ab', device='cpu',
            padding_protocol='compact_causal', precision='bfloat16', use_cache=True))
        self.assertEqual(inspected['generated_ids'], [])
        self.assertEqual(inspected['runtime']['precision'], 'bfloat16')
        self.assertEqual(inspected['runtime']['padding_protocol'], 'compact_causal')
        self.assertEqual(inspected['runtime']['device'], 'cpu')
        self.assertEqual(self.client.post(f'/api/education/runs/{id}/generate', json={**options, 'padding_protocol':'fixed_left_padding', 'use_cache':True}).status_code, 422)
        profile = self.post(f'/runs/{id}/profile', dict(prompt='ab', max_new_tokens=3, seed=42,
            padding_protocol='compact_causal', repetitions=1, scenarios=[
                dict(name='cache', options=dict(use_cache=True)),
                dict(name='sdpa', options=dict(attention_backend='sdpa')),
                dict(name='int8', options=dict(quantization='dynamic_int8')),
                dict(name='unsupported', options=dict(quantization='dynamic_int8', precision='bfloat16'))]))
        self.assertEqual(len(profile['scenarios']), 4)
        self.assertTrue(profile['scenarios'][3]['error']['message'])
        self.assertLess(profile['scenarios'][0]['logit_max_abs_difference'], 1e-5)
        self.assertGreater(profile['scenarios'][2]['runtime']['quantized_linear_count'], 0)
        self.assertGreater(profile['baseline']['runtime']['timings']['total_seconds'], 0)
        replay = self.client.get(f'/api/education/runs/{id}/artifacts/' + profile['saved_artifact']).json()
        self.assertEqual(replay, profile)
        persisted = self.client.get(f'/api/education/runs/{id}').json()
        self.assertEqual(len([e for e in persisted['events'] if e['type'] == 'profile']), 1)
        resumed_id = self.post('/runs', {**request, 'training':{**request['training'], 'max_steps':4},
            'resume_run_id':id, 'resume_checkpoint':checkpoint})['id']
        resumed = self.terminal(resumed_id)
        self.assertEqual(resumed['status'], 'completed', resumed)
        self.assertEqual(resumed['result']['step'], 4)
        comparison = self.client.get('/api/education/comparisons', params=dict(run_a=id,run_b=resumed_id)).json()
        self.assertTrue(comparison['perplexity_comparable'], comparison)
        self.assertEqual(comparison['checks']['consumed_budget']['status'], 'different')
        self.assertTrue(comparison['config_differences'])
        archive = self.client.get(f'/api/education/runs/{id}/export')
        folder = Path(self.temp)/'export'
        with zipfile.ZipFile(io.BytesIO(archive.content)) as zipped:
            self.assertIn('education/language_inference.py', zipped.namelist())
            self.assertNotIn('documents', json.loads(zipped.read('manifest.json'))['task'])
            zipped.extractall(folder)
        (folder/'options.json').write_text(json.dumps({**options, 'use_cache':True}))
        generated = subprocess.run([sys.executable, str(folder/'generate.py'), str(folder/'options.json')],
            cwd=folder, env={**os.environ, 'PYTHONPATH':str(folder)}, capture_output=True, text=True, timeout=30)
        self.assertEqual(generated.returncode, 0, generated.stderr)
        self.assertEqual(json.loads(generated.stdout)['generated_ids'], cached['generated_ids'])
        missing = self.post('/runs', {**request, 'resume_run_id':id, 'resume_checkpoint':'../checkpoint.pt'})
        self.assertEqual(missing['status'], 'error')
        self.assertEqual(missing['error']['code'], 'launch_error')

    def test_missing_comparison_metadata_is_unknown_and_checkpoint_cannot_cross_projects(self):
        project = self.post('/projects', dict(chapter_id='14'))
        request = dict(project_id=project['id'], graph=dict(nodes=[],edges=[]), task={},training={})
        run = self.terminal(self.post('/runs', request)['id'])
        comparison = self.client.get('/api/education/comparisons', params=dict(run_a=run['id'],run_b=run['id'])).json()
        self.assertFalse(comparison['perplexity_comparable'])
        self.assertEqual(comparison['checks']['tokenizer_fingerprint']['status'], 'unknown')
        other = self.post('/projects', dict(chapter_id='14'))
        attempt = self.post('/runs', {**request, 'project_id':other['id'], 'resume_run_id':run['id']})
        self.assertEqual(attempt['status'], 'error')
        self.assertIn('this project', attempt['error']['message'])


if __name__ == '__main__':
    unittest.main()
