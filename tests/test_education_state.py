"""Curriculum UI state survives restart without replacing recorded model work."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gui/backend'), str(ROOT / 'src')]
from education_store import EducationStore, StateConflict


class CurriculumStateTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory(prefix='education-state-'))
        self.store = EducationStore(self.directory)

    def project(self, chapter='01'):
        return self.store.save_project(dict(chapter_id=chapter, graph=dict(nodes=[], edges=[]), task={}, training={}))

    def test_selected_project_and_results_survive_a_new_store(self):
        project = self.project()
        run = self.store.create_run(dict(project_id=project['id'], graph=project['graph'], task={}, training={}))
        saved = self.store.save_curriculum_state({
            'chapter:01': dict(visited=True, project_id=project['id'], run_id=run['id']),
            'drawings:04': [dict(label=0, inputs=[0] * 784)],
        }, 0)
        reopened = EducationStore(self.directory)
        reopened.recover()
        self.assertEqual(reopened.curriculum_state(), saved)
        self.assertEqual(reopened.project(project['id']), project)
        self.assertEqual(reopened.run(run['id'])['status'], 'interrupted')
        self.assertEqual([item['id'] for item in reopened.runs()], [run['id']])

    def test_a_stale_client_cannot_replace_newer_progress(self):
        other = EducationStore(self.directory)
        self.assertEqual(other.curriculum_state()['revision'], 0)
        first = self.store.save_curriculum_state({'chapter:01': dict(visited=True)}, 0)
        with self.assertRaises(StateConflict) as conflict:
            other.save_curriculum_state({'chapter:02': dict(visited=True)}, 0)
        self.assertEqual(conflict.exception.current, first)
        merged = other.save_curriculum_state({'chapter:02': dict(visited=True)}, first['revision'])
        self.assertEqual(set(merged['data']), {'chapter:01', 'chapter:02'})
        unchanged = self.store.save_curriculum_state({'chapter:01': dict(visited=True)}, merged['revision'])
        self.assertEqual(unchanged, merged)

    def test_chapter_and_project_provenance_are_required_atomically(self):
        chapter_one, chapter_two = self.project(), self.project('02')
        another_one = self.project()
        run = self.store.create_run(dict(project_id=chapter_one['id'], graph={}, task={}, training={}))
        for value in (
            dict(project_id='missing'),
            dict(project_id=chapter_two['id']),
            dict(run_id='missing'),
            dict(project_id=another_one['id'], run_id=run['id']),
            dict(visited='yes'),
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.store.save_curriculum_state({'last_chapter': '01', 'chapter:01': value}, 0)
            self.assertEqual(self.store.curriculum_state(), dict(schema_version=1, revision=0, data={}))
        with self.assertRaises(ValueError):
            self.store.save_curriculum_state({'chapter:02': dict(run_id=run['id'])}, 0)

    def test_removing_an_entry_retains_revision_conflict_protection(self):
        saved = self.store.save_curriculum_state({'chapter:01': dict(visited=True), 'last_chapter': '01'}, 0)
        cleared = self.store.save_curriculum_state({'chapter:01': None}, saved['revision'])
        self.assertEqual(cleared['data'], dict(last_chapter='01'))
        with self.assertRaises(StateConflict):
            self.store.save_curriculum_state({'chapter:01': dict(visited=True)}, saved['revision'])

    def test_chapter_history_includes_distinct_projects_without_other_chapters(self):
        first, second, other = self.project(), self.project(), self.project('02')
        runs = [self.store.create_run(dict(project_id=project['id'], graph={}, task={}, training={}))
                for project in (first, second, other)]
        self.assertEqual([run['id'] for run in self.store.runs(chapter_id='01')], [runs[1]['id'], runs[0]['id']])
        self.assertEqual([run['id'] for run in self.store.runs(first['id'], '01')], [runs[0]['id']])
        self.assertEqual(self.store.runs(first['id'], '02'), [])
        self.assertEqual(len(self.store.runs()), 3)


class CurriculumStateAPITests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import education
        directory = self.enterContext(tempfile.TemporaryDirectory(prefix='education-state-api-'))
        self.store = EducationStore(directory)
        self.enterContext(patch.object(education, 'get_education_store', lambda: self.store))
        app = FastAPI()
        app.include_router(education.router, prefix='/api/education')
        self.client = self.enterContext(TestClient(app))

    def test_state_api_reports_versions_conflicts_and_invalid_references(self):
        self.assertEqual(self.client.get('/api/education/state').json(), dict(schema_version=1, revision=0, data={}))
        first = self.client.patch('/api/education/state', json=dict(expected_revision=0, changes={'chapter:01': dict(visited=True)}))
        self.assertEqual(first.status_code, 200, first.text)
        conflict = self.client.patch('/api/education/state', json=dict(expected_revision=0, changes={'last_chapter': '02'}))
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.json()['detail']['current'], first.json())
        invalid = self.client.patch('/api/education/state', json=dict(expected_revision=first.json()['revision'], changes={'chapter:01': dict(project_id='missing')}))
        self.assertEqual(invalid.status_code, 422, invalid.text)
        self.assertEqual(self.client.get('/api/education/state').json(), first.json())

    def test_history_can_be_loaded_by_chapter_or_project(self):
        project = self.store.save_project(dict(chapter_id='01'))
        run = self.store.create_run(dict(project_id=project['id'], graph={}, task={}, training={}))
        response = self.client.get('/api/education/runs', params=dict(chapter_id='01'))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([item['id'] for item in response.json()['runs']], [run['id']])
        self.assertEqual(self.client.get('/api/education/runs', params=dict(project_id=project['id'])).json(), response.json())
        self.assertEqual(self.client.get('/api/education/runs', params=dict(chapter_id='02')).json()['runs'], [])
        self.assertEqual(self.client.get('/api/education/runs', params=dict(chapter_id='45')).status_code, 422)


if __name__ == '__main__':
    unittest.main()
