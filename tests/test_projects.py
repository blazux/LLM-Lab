"""Durable projects, create-only migration and revisions across independent clients."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'gui/backend'),str(ROOT/'src')]

from project_store import ProjectStore,ProjectConflict


def project(id='project-a',**changes):
    return dict(id=id,name='A model',type='pretrain',createdAt='2026-11-20T10:00:00Z',
        updatedAt='2026-11-20T10:00:00Z',modelConfig=dict(d_model=64),
        trainingConfig=dict(max_steps=200),currentStep=0,**changes)


class ProjectStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='llmlab-project-store-')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.store=ProjectStore(self.root)

    def test_restart_keeps_revisions_and_deletion_markers_without_removing_runs(self):
        from run_store import RunStore
        saved=self.store.create(project())
        self.assertEqual(saved['revision'],1)
        updated=self.store.update('project-a',dict(name='Saved change'),1)
        restarted=ProjectStore(self.root)
        self.assertEqual(restarted.get('project-a'),updated)
        runs=RunStore(self.root)
        run=runs.create(dict(status='completed'),project_id='project-a')
        checkpoint=Path(run['output_dir'])/'final_model.pt'
        checkpoint.write_bytes(b'keep this checkpoint')
        self.assertEqual(restarted.delete('project-a',2)['revision'],3)
        restarted=ProjectStore(self.root)
        self.assertEqual(restarted.list(),[])
        self.assertEqual(restarted.migrate([project()])['deleted_ids'],['project-a'])
        with self.assertRaises(ProjectConflict) as conflict:
            restarted.create(project())
        self.assertTrue(conflict.exception.deleted)
        self.assertEqual(runs.get(run['run_id'])['project_id'],'project-a')
        self.assertEqual(checkpoint.read_bytes(),b'keep this checkpoint')

    def test_two_store_instances_commit_only_one_edit_from_the_same_revision(self):
        self.store.create(project())
        other=ProjectStore(self.root)
        barrier=threading.Barrier(2)

        def edit(store,name):
            barrier.wait(timeout=5)
            try:
                return store.update('project-a',dict(name=name),1)
            except ProjectConflict as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as executor:
            pending=[executor.submit(edit,self.store,'Client A'),executor.submit(edit,other,'Client B')]
            results=[future.result(timeout=10) for future in pending]
        self.assertEqual(sum(isinstance(result,dict) for result in results),1)
        self.assertEqual(sum(isinstance(result,ProjectConflict) for result in results),1)
        current=self.store.get('project-a')
        self.assertEqual(current['revision'],2)
        conflict=next(result for result in results if isinstance(result,ProjectConflict))
        self.assertEqual(conflict.current,current)

    def test_migration_never_overwrites_and_rolls_back_the_whole_transaction_on_error(self):
        self.store.create(project())
        self.store.update('project-a',dict(name='Current server copy'),1)
        self.store.create(project('deleted'))
        self.store.delete('deleted',1)
        migrated=self.store.migrate([project(),project('deleted'),project('new')])
        self.assertEqual(migrated['existing_ids'],['project-a'])
        self.assertEqual(migrated['deleted_ids'],['deleted'])
        self.assertEqual(migrated['created_ids'],['new'])
        self.assertEqual(self.store.get('project-a')['name'],'Current server copy')
        bad=project('invalid')
        bad['modelConfig']={'nonfinite':float('nan')}
        with self.assertRaises(ValueError):
            self.store.migrate([project('rollback'),bad])
        with self.assertRaises(KeyError):
            self.store.get('rollback')


class ProjectApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import projects
        self.api=projects
        self.temp=tempfile.TemporaryDirectory(prefix='llmlab-project-api-')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.store=ProjectStore(self.root)
        self.enterContext(patch.object(projects,'get_project_store',lambda:self.store))
        app=FastAPI()
        app.include_router(projects.router,prefix='/api/projects')
        self.client=self.enterContext(TestClient(app))
        self.other=self.enterContext(TestClient(app))

    def create(self,**changes):
        value=project()
        value.update(changes)
        response=self.client.post('/api/projects',json=value)
        self.assertEqual(response.status_code,200,response.text)
        return response.json()

    def test_shared_list_patch_conflict_and_restart_keep_the_current_server_version(self):
        saved=self.create()
        self.assertEqual(self.other.get('/api/projects').json()['projects'],[saved])
        result=self.client.patch('/api/projects/project-a',json=dict(changes=dict(name='Edited'),expected_revision=1))
        self.assertEqual(result.status_code,200,result.text)
        updated=result.json()
        self.assertEqual(updated['revision'],2)
        self.assertNotEqual(updated['updatedAt'],saved['updatedAt'])
        conflict=self.other.patch('/api/projects/project-a',json=dict(changes=dict(name='Stale'),expected_revision=1))
        self.assertEqual(conflict.status_code,409)
        self.assertEqual(conflict.json()['detail']['current'],updated)
        self.assertFalse(conflict.json()['detail']['deleted'])
        self.store=ProjectStore(self.root)
        self.assertEqual(self.other.get('/api/projects').json()['projects'],[updated])

    def test_deleted_projects_are_not_resurrected_by_legacy_clients_or_create(self):
        self.create(lastRunId='run-a')
        clear=self.client.patch('/api/projects/project-a',json=dict(changes=dict(lastRunId=None),expected_revision=1))
        self.assertNotIn('lastRunId',clear.json())
        conflict=self.client.delete('/api/projects/project-a',params=dict(expected_revision=1))
        self.assertEqual(conflict.status_code,409)
        self.assertEqual(self.client.delete('/api/projects/project-a',params=dict(expected_revision=2)).status_code,200)
        migrated=self.other.post('/api/projects/migrate',json=dict(projects=[project()]))
        self.assertEqual(migrated.status_code,200,migrated.text)
        self.assertEqual(migrated.json()['projects'],[])
        self.assertEqual(migrated.json()['deleted_ids'],['project-a'])
        for response in [self.other.post('/api/projects',json=project()),
                         self.other.patch('/api/projects/project-a',json=dict(changes=dict(name='Stale'),expected_revision=2))]:
            self.assertEqual(response.status_code,409,response.text)
            self.assertTrue(response.json()['detail']['deleted'])
            self.assertIsNone(response.json()['detail']['current'])

    def test_migration_validation_is_atomic_and_does_not_replace_a_server_edit(self):
        self.create(name='Server copy')
        bad=project('invalid')
        bad['currentStep']=True
        failed=self.client.post('/api/projects/migrate',json=dict(projects=[project('new'),bad]))
        self.assertEqual(failed.status_code,422)
        self.assertEqual(len(self.store.list()),1)
        valid=self.client.post('/api/projects/migrate',json=dict(projects=[project(),project('new')]))
        self.assertEqual(valid.status_code,200,valid.text)
        self.assertEqual(valid.json()['created_ids'],['new'])
        self.assertEqual(self.store.get('project-a')['name'],'Server copy')
        duplicate=self.client.post('/api/projects/migrate',json=dict(projects=[project('dup'),project('dup')]))
        self.assertEqual(duplicate.status_code,422)

    def test_envelope_validation_keeps_unfinished_configs_without_building_models(self):
        self.create(modelConfig={'d_model':'unfinished','assembly':{'nodes':[]}})
        for changes in [dict(currentStep=-1),dict(currentStep=4),dict(currentStep=True),dict(modelConfig=[]),
                        dict(trainingConfig=None),dict(id='changed'),dict(createdAt='changed'),dict(name='   '),{}]:
            response=self.client.patch('/api/projects/project-a',json=dict(changes=changes,expected_revision=1))
            self.assertEqual(response.status_code,422,response.text)
        for changes in [dict(id='../outside'),dict(type='unknown'),dict(createdAt='not-a-date')]:
            payload=project('different')
            payload.update(changes)
            response=self.client.post('/api/projects',json=payload)
            self.assertEqual(response.status_code,422,response.text)
        self.assertEqual(self.client.delete('/api/projects/project-a').status_code,422)
        self.assertEqual(self.client.patch('/api/projects/unknown',json=dict(changes=dict(name='Unknown'),expected_revision=1)).status_code,404)
        nonfinite=self.client.patch('/api/projects/project-a',content=json.dumps(dict(changes=dict(modelConfig={'value':float('nan')}),expected_revision=1)),headers={'content-type':'application/json'})
        self.assertEqual(nonfinite.status_code,422,nonfinite.text)
        self.assertEqual(self.store.get('project-a')['revision'],1)


if __name__=='__main__':
    unittest.main()
