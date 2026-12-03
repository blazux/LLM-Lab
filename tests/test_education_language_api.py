"""Language tasks use the same durable API with disposable computation and standalone exports."""
import io
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gui/backend'), str(ROOT / 'src')]
from education_store import EducationStore
from education_process import EducationProcesses


def small_task():
    return dict(dataset='custom_text', context_length=4, tokenizer=dict(type='character'),
                train_fraction=.7, validation_fraction=.15, documents=[
                    dict(text='ada abe ada abe', split='train'),
                    dict(text='abe ada abe ada', split='train'),
                    dict(text='ada abe', split='validation'), dict(text='abe ada', split='test')])


def mlp_graph(vocab):
    nodes = [dict(id='tokens', kind='tokens', params=dict(context_length=4)),
             dict(id='embedding', kind='embedding', params=dict(vocab_size=vocab, embedding_dim=8)),
             dict(id='flat', kind='flatten', params={}),
             dict(id='hidden', kind='linear', params=dict(in_features=32, out_features=16)),
             dict(id='relu', kind='activation', params=dict(name='relu')),
             dict(id='logits', kind='linear', params=dict(in_features=16, out_features=vocab))]
    return dict(nodes=nodes, edges=[dict(source=a['id'], target=b['id']) for a,b in zip(nodes,nodes[1:])])


class EducationLanguageApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import education
        self.temp = tempfile.TemporaryDirectory(prefix='education-language-api-')
        self.addCleanup(self.temp.cleanup)
        self.store = EducationStore(self.temp.name)
        self.processes = EducationProcesses(self.store)
        self.addCleanup(self.processes.shutdown)
        self.enterContext(patch.object(education, 'get_education_store', lambda: self.store))
        self.enterContext(patch.object(education, 'get_education_processes', lambda: self.processes))
        app = FastAPI()
        app.include_router(education.router, prefix='/api/education')
        self.client = self.enterContext(TestClient(app))

    def project(self, chapter='05'):
        response = self.client.post('/api/education/projects', json=dict(chapter_id=chapter, name='Language draft'))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def preview(self, task):
        response = self.client.post('/api/education/dataset-preview', json=dict(task=task, seed=42))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def configuration(self, project, task=None, epochs=2):
        task = task or small_task()
        preview = self.preview(task)
        return dict(project_id=project['id'], graph=mlp_graph(preview['vocab_size']), task=task,
            training=dict(epochs=epochs,batch_size=8,learning_rate=.01,optimizer='adam',seed=42,weight_decay=0,device='cpu'))

    def start(self, request):
        response = self.client.post('/api/education/runs', json=request)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()['id']

    def terminal(self, id):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            response = self.client.get('/api/education/runs/' + id)
            self.assertEqual(response.status_code, 200, response.text)
            run = response.json()
            if run['status'] in {'error','completed','stopped','interrupted'}:
                return run
            time.sleep(.05)
        self.fail('Language worker did not finish in time.')

    def test_all_seven_chapters_create_empty_drafts_without_prerequisite_locks(self):
        for number in range(5,12):
            project = self.project(f'{number:02}')
            self.assertEqual(project['graph'], dict(nodes=[],edges=[]))
            self.assertEqual(project['task'], {})
            self.assertEqual(project['training'], {})
            self.assertEqual(project['curriculum_version'], '4')
        self.assertEqual(self.client.post('/api/education/projects', json=dict(chapter_id='45')).status_code,422)
        self.assertEqual(self.client.get('/api/education/runs').json()['runs'], [])

    def test_language_preview_is_train_only_and_never_starts_an_attempt(self):
        task = small_task()
        task['documents'][-1]['text'] += 'Ω'
        preview = self.preview(task)
        self.assertEqual(preview['tokenizer_fit_split'], 'train')
        self.assertNotIn('Ω',preview['vocabulary'])
        self.assertTrue(any(-100 in item['target_ids'] for item in preview['examples']))
        self.assertEqual(self.client.get('/api/education/runs').json()['runs'], [])
        bpe = {**task,'tokenizer':dict(type='bpe',vocab_size=280,min_frequency=2)}
        preview_bpe = self.preview(bpe)
        self.assertGreaterEqual(preview_bpe['vocab_size'],260)
        self.assertTrue(preview_bpe['tokenizer']['merges'])

    def test_generation_inspection_export_and_resume_use_the_saved_language_checkpoint(self):
        project = self.project('06')
        request = self.configuration(project)
        id = self.start(request)
        run = self.terminal(id)
        self.assertEqual(run['status'],'completed',run)
        self.assertEqual(run['family'],'language')
        self.assertEqual(run['metric_definition'],'language_cross_entropy_v1')
        self.assertEqual(run['chapter_id'],'06')
        self.assertNotEqual(run['worker_pid'],os.getpid())
        options = dict(prompt='ad',max_new_tokens=5,temperature=0,seed=42)
        generated = self.client.post(f'/api/education/runs/{id}/generate',json=options)
        self.assertEqual(generated.status_code,200,generated.text)
        value = generated.json()
        self.assertLessEqual(len(value['steps']),5)
        self.assertAlmostEqual(sum(value['next_token_probabilities']),1,places=5)
        inspected = self.client.post(f'/api/education/runs/{id}/inspect',json=dict(prompt='ad'))
        self.assertEqual(inspected.status_code,200,inspected.text)
        self.assertEqual(inspected.json()['generated_ids'],[])
        self.assertEqual(inspected.json()['next_token_probabilities'],value['next_token_probabilities'])
        saved = self.client.get(f'/api/education/runs/{id}/artifacts/'+generated.json()['saved_artifact'])
        self.assertEqual(saved.status_code,200,saved.text)
        self.assertEqual(saved.json()['generated_ids'],value['generated_ids'])
        history = self.client.get(f'/api/education/runs/{id}').json()['events']
        self.assertEqual([e['mode'] for e in history if e['type']=='inference'],['generate','inspect'])
        event = next(e for e in run['events'] if e['type']=='observation')
        capture = self.client.get(f'/api/education/runs/{id}/artifacts/'+event['artifact'])
        self.assertEqual(capture.status_code,200,capture.text)
        self.assertTrue(capture.json()['sample']['input_ids'])
        self.assertEqual(self.client.post(f'/api/education/runs/{id}/predict',json=dict(inputs=[[1,2]])).status_code,422)
        archive_response = self.client.get(f'/api/education/runs/{id}/export')
        self.assertEqual(archive_response.status_code,200,archive_response.text)
        folder = Path(self.temp.name)/'independent'
        with zipfile.ZipFile(io.BytesIO(archive_response.content)) as archive:
            self.assertIn('generate.py',archive.namelist())
            manifest = json.loads(archive.read('manifest.json'))
            self.assertNotIn('documents',manifest['task'])
            archive.extractall(folder)
        (folder/'options.json').write_text(json.dumps(options))
        standalone = subprocess.run([sys.executable,str(folder/'generate.py'),str(folder/'options.json')],
            cwd=folder,env={**os.environ,'PYTHONPATH':str(folder)},capture_output=True,text=True,timeout=30)
        self.assertEqual(standalone.returncode,0,standalone.stderr)
        self.assertEqual(json.loads(standalone.stdout)['generated_ids'],value['generated_ids'])
        request['training']['epochs']=3
        request['resume_run_id']=id
        resumed = self.terminal(self.start(request))
        self.assertEqual(resumed['status'],'completed',resumed)
        self.assertTrue(any(e['type']=='resumed' for e in resumed['events']))

    def test_shape_failure_is_recorded_and_numeric_predictions_remain_separate(self):
        project=self.project('08')
        request=self.configuration(project)
        request['graph']['nodes'][-1]['params']['in_features']=99
        run=self.terminal(self.start(request))
        self.assertEqual(run['status'],'error')
        self.assertEqual(run['error']['node_id'],'logits')
        self.assertEqual(run['request'],request)
        self.assertEqual(self.client.get('/api/education/projects').status_code,200)
        self.assertEqual(self.client.post('/api/education/runs/'+run['id']+'/generate',json=dict(prompt='a',max_new_tokens=4,temperature=1,seed=42)).status_code,409)

    def test_incomplete_language_attempt_retains_family_without_filling_student_settings(self):
        project=self.project('05')
        request=dict(project_id=project['id'],graph=dict(nodes=[],edges=[]),task={},training={})
        run=self.terminal(self.start(request))
        self.assertEqual(run['status'],'error')
        self.assertEqual(run['family'],'language')
        self.assertEqual(run['metric_definition'],'language_cross_entropy_v1')
        self.assertEqual(run['request'],request)
        preview=self.client.post('/api/education/dataset-preview',json=dict(task={},seed=42,family='language'))
        self.assertEqual(preview.status_code,422)
        self.assertIn('context_length',preview.json()['detail'])
        self.assertNotIn('normalization',preview.json()['detail'])


if __name__=='__main__':
    unittest.main()
