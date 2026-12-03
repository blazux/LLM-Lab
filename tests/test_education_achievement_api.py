"""Durable, evidence-backed achievements through actual disposable workers."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'gui/backend'),str(ROOT/'src')]
from education_store import EducationStore
from education_process import EducationProcesses
from test_education_language import request as language_request


class EducationAchievementAPITests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import education
        self.directory = self.enterContext(tempfile.TemporaryDirectory(prefix='achievement-api-'))
        self.store = EducationStore(self.directory)
        self.processes = EducationProcesses(self.store)
        self.addCleanup(self.processes.shutdown)
        self.enterContext(patch.object(education,'get_education_store',lambda:self.store))
        self.enterContext(patch.object(education,'get_education_processes',lambda:self.processes))
        app = FastAPI()
        app.include_router(education.router,prefix='/api/education')
        self.client = self.enterContext(TestClient(app))

    def post(self,path,value):
        response = self.client.post('/api/education'+path,json=value)
        self.assertEqual(response.status_code,200,response.text)
        return response.json()

    def catalog(self):
        response = self.client.get('/api/education/achievements')
        self.assertEqual(response.status_code,200,response.text)
        value = response.json()
        return value,{item['id']:item for item in value['achievements']}

    def train(self,value):
        id = self.post('/runs',value)['id']
        deadline = time.monotonic()+30
        while time.monotonic()<deadline:
            run = self.client.get('/api/education/runs/'+id).json()
            if run['status'] in {'error','completed','stopped','interrupted'}:
                self.assertEqual(run['status'],'completed',run.get('error'))
                return run
            time.sleep(.05)
        self.fail('Achievement reference worker did not finish in time.')

    def test_locked_secrets_do_not_leak_and_drafts_do_not_unlock_achievements(self):
        initial,items = self.catalog()
        self.assertEqual(initial['totals'],dict(total=22,unlocked=0,secret=3))
        secrets = [item for item in items.values() if item['secret']]
        self.assertTrue(all(set(item)=={'id','secret','unlocked'} for item in secrets))
        self.assertNotIn('CUDA OOM',json.dumps(initial))
        self.assertNotIn('million',json.dumps(initial))
        self.post('/projects',dict(chapter_id='01',graph=dict(nodes=[],edges=[])))
        self.assertEqual(self.catalog()[0]['totals']['unlocked'],0)
        response = self.client.post('/api/education/achievements',json=dict(achievement_id='first-training'))
        self.assertEqual(response.status_code,405)
        response = self.client.post('/api/education/achievements/acknowledge',json=dict(award_ids=['unknown']))
        self.assertEqual(response.status_code,404)

    def test_real_training_generation_comparison_and_exact_resume_have_durable_receipts(self):
        project = self.post('/projects',dict(chapter_id='13',name='Reproducible reference'))
        original = {**language_request(epochs=2),'project_id':project['id']}
        baseline = self.train(original)
        first_request = copy.deepcopy(original)
        first_request['training']['epochs'] = 1
        first = self.train(first_request)
        resumed = self.train({**original,'resume_run_id':first['id']})
        self.post(f'/runs/{baseline["id"]}/generate',dict(prompt='a',max_new_tokens=3,temperature=0,seed=42))
        comparison = self.post('/comparisons',dict(run_a=baseline['id'],run_b=resumed['id']))
        self.assertTrue(comparison['perplexity_comparable'])
        _,before = self.catalog()
        for id in ('first-training','used-language-model','resumed-run','compared-runs'):
            self.assertTrue(before[id]['unlocked'],id)
        self.assertFalse(before['resume-exact']['unlocked'])
        failed = self.post('/verifications',dict(kind='resume_equivalence',run_a=first['id'],run_b=resumed['id']))
        self.assertFalse(failed['passed'])
        self.assertFalse(self.catalog()[1]['resume-exact']['unlocked'])
        verified = self.post('/verifications',dict(kind='resume_equivalence',run_a=baseline['id'],run_b=resumed['id']))
        self.assertTrue(verified['passed'],verified)
        self.assertTrue(verified['tensor_comparisons'] if 'tensor_comparisons' in verified else verified['checks'])
        catalog,items = self.catalog()
        award = items['resume-exact']['award']
        self.assertTrue(award['notification_pending'])
        self.assertEqual(set(award['run_ids']),{baseline['id'],resumed['id']})
        self.assertTrue(award['artifact_refs'])
        self.assertNotIn('checkpoint_a',json.dumps(award))
        self.assertNotIn('documents',json.dumps(award))
        self.post('/achievements/acknowledge',dict(award_ids=[award['id']]))
        again = EducationStore(self.directory).achievement_catalog()
        again_items = {item['id']:item for item in again['achievements']}
        self.assertEqual(again_items['resume-exact']['award']['id'],award['id'])
        self.assertFalse(again_items['resume-exact']['award']['notification_pending'])
        self.assertEqual(again['totals'],catalog['totals'])
        read_project = self.client.get('/api/education/projects/'+project['id'])
        self.assertEqual(read_project.json()['id'],project['id'])
        stored = self.client.get('/api/education/runs/'+resumed['id']).json()
        self.assertEqual(len([event for event in stored['events'] if event['type']=='verification']),2)

    def test_receipt_is_not_duplicated_and_secret_reveal_survives_restart(self):
        project = self.post('/projects',dict(chapter_id='01'))
        # Synthetic failure records exercise attribution, never GPU execution.
        record = self.store.create_run(dict(project_id=project['id'],graph=dict(nodes=[],edges=[]),task={},training={}))
        self.store.update_run(record['id'],status='error',error=dict(code='nonfinite',message='Non-finite loss.'))
        self.store.append(record['id'],dict(type='nonfinite',stage='loss',step=0))
        _,items = self.catalog()
        revealed = [item for item in items.values() if item['secret'] and item['unlocked']]
        self.assertEqual(len(revealed),1)
        award = revealed[0]['award']
        self.assertTrue(revealed[0]['title']['fr'])
        self.assertTrue(revealed[0]['condition']['en'])
        original_id = award['id']
        second = EducationStore(self.directory).achievement_catalog()
        self.assertEqual(next(item['award']['id'] for item in second['achievements'] if item['id']==revealed[0]['id']),original_id)
        with self.store.connection() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM achievement_awards WHERE achievement_id=?',(revealed[0]['id'],)).fetchone()[0],1)


if __name__=='__main__':
    unittest.main()
