"""Explicit neuron inspection runs outside HTTP and remains replayable afterwards."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'gui/backend'),str(ROOT/'src')]
import torch
from education_store import EducationStore
from education_process import EducationProcesses
from test_education_neuron import saved_model


class EducationNeuronAPITests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import education
        self.directory = self.enterContext(tempfile.TemporaryDirectory(prefix='neuron-api-'))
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

    def train(self):
        model = saved_model(Path(self.directory)/'seed.pt')
        project = self.post('/projects',dict(chapter_id='01',graph=model.graph))
        task = dict(dataset='digits',normalization='unit',noise=0,train_fraction=.7,validation_fraction=.15,
                    only_personal=True,personal_samples=[dict(inputs=[value]*64,label=label,split=split)
                        for value,label,split in [(0,0,'train'),(16,1,'train'),(8,0,'validation'),(4,1,'test')]])
        request = dict(project_id=project['id'],graph=model.graph,task=task,
            training=dict(epochs=2,batch_size=2,learning_rate=.01,optimizer='adam',seed=42,weight_decay=0,device='cpu'))
        run = self.post('/runs',request)
        deadline = time.monotonic()+30
        while run['status'] in {'starting','running','stopping'} and time.monotonic()<deadline:
            time.sleep(.05)
            run = self.client.get('/api/education/runs/'+run['id']).json()
        self.assertEqual(run['status'],'completed',run.get('error'))
        return run

    def test_targeted_checkpoint_evaluation_is_saved_and_replay_never_runs_model(self):
        run = self.train()
        id = run['id']
        self.assertEqual(run['result']['step'],2)
        event = next(event for event in run['events'] if event['type']=='observation')
        old = self.client.get(f'/api/education/runs/{id}/artifacts/'+event['artifact']).json()
        before_count = len(run['events'])
        value = self.post(f'/runs/{id}/inspect-neuron',dict(inputs=[16]*64,node_id='output',neuron_index=7,input_start=128,input_count=64))
        self.assertEqual((value['total_inputs'],value['input_count'],value['input_start']),(130,2,128))
        self.assertEqual((value['source'],value['phase'],value['device'],value['inference_mode']),('checkpoint','evaluation','cpu','inspect-neuron'))
        self.assertEqual(value['step'],2)
        self.assertEqual(old['step'],1)
        self.assertNotEqual(value['step'],old['step'])
        self.assertIsNone(value['gradients'])
        self.assertFalse(value['update_applied'])
        # A saved inspection is distinct from a saved prediction and cannot
        # satisfy the first-model-used rule by itself.
        achievements = self.client.get('/api/education/achievements').json()['achievements']
        self.assertFalse(next(item['unlocked'] for item in achievements if item['id']=='used-model'))
        current = self.client.get('/api/education/runs/'+id).json()
        inferences = [event for event in current['events'] if event['type']=='inference']
        self.assertEqual(len(current['events']),before_count+1)
        self.assertEqual([event['mode'] for event in inferences],['inspect-neuron'])
        with patch.object(self.processes,'inspect_neuron',side_effect=AssertionError('Replay executed model')):
            replay = self.client.get(f'/api/education/runs/{id}/artifacts/'+value['saved_artifact'])
        self.assertEqual(replay.status_code,200,replay.text)
        self.assertEqual(replay.json(),value)
        self.assertEqual(len(self.store.run(id)['events']),len(current['events']))
        self.assertEqual(self.store.run(id)['status'],'completed')

    def test_api_checks_strict_indices_and_scalar_inputs_before_launch(self):
        run = self.train()
        value = dict(inputs=[0]*64,node_id='hidden',neuron_index=0)
        with patch.object(self.processes,'inspect_neuron',side_effect=AssertionError('Invalid request launched worker')):
            for extra in [dict(neuron_index=True),dict(neuron_index=-1),dict(neuron_index=1.5),
                          dict(input_start=True),dict(input_count=True),dict(input_count=65),dict(input_count=0),
                          dict(inputs=[True]*64),dict(inputs=['0']*64),dict(node_id=7),dict(node_id=''),dict(unexpected=True)]:
                response = self.client.post(f'/api/education/runs/{run["id"]}/inspect-neuron',json={**value,**extra})
                self.assertEqual(response.status_code,422,response.text)
        for extra in [dict(neuron_index=130),dict(input_start=64),dict(node_id='missing'),dict(inputs=[0]*63)]:
            response = self.client.post(f'/api/education/runs/{run["id"]}/inspect-neuron',json={**value,**extra})
            self.assertEqual(response.status_code,422,response.text)
        self.assertEqual(self.store.run(run['id'])['status'],'completed')

    def test_only_saved_nonactive_classification_checkpoints_are_inspectable(self):
        project = self.post('/projects',dict(chapter_id='01'))
        run = self.store.create_run(dict(project_id=project['id'],graph=dict(nodes=[],edges=[]),task={},training={}))
        request = dict(inputs=[0]*64,node_id='input',neuron_index=0)
        self.assertEqual(self.client.post(f'/api/education/runs/{run["id"]}/inspect-neuron',json=request).status_code,409)
        language_project = self.post('/projects',dict(chapter_id='05'))
        language = self.store.create_run(dict(project_id=language_project['id'],graph=dict(nodes=[],edges=[]),task={},training={}))
        self.store.update_run(language['id'],status='completed')
        self.assertEqual(self.client.post(f'/api/education/runs/{language["id"]}/inspect-neuron',json=request).status_code,422)
        self.assertEqual(self.client.post('/api/education/runs/'+'f'*32+'/inspect-neuron',json=request).status_code,404)


if __name__=='__main__':
    unittest.main()
