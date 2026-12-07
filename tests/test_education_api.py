"""Classroom persistence and real disposable-process failure/reload paths."""
import io
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'gui/backend'), str(ROOT / 'src')]

from education_store import DraftConflict, EducationStore
from education_process import EducationProcesses, worker_environment


def graph(features=2, classes=2):
    return dict(nodes=[dict(id='input', kind='input', params=dict(features=features)),
                       dict(id='linear', kind='linear', params=dict(in_features=features, out_features=classes, bias=True))],
                edges=[dict(source='input', target='linear')])


def configuration(project_id, epochs=2):
    return dict(project_id=project_id, graph=graph(),
                task=dict(dataset='circles', normalization='unit', noise=0, train_fraction=.7, validation_fraction=.15, personal_samples=[]),
                training=dict(epochs=epochs, batch_size=32, learning_rate=.01, optimizer='adam', seed=42, weight_decay=0, device='cpu'))


class EducationStoreTests(unittest.TestCase):
    def test_incomplete_draft_and_revision_survive_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EducationStore(directory)
            saved = store.save_project(dict(chapter_id='01', name='Draft', graph=dict(nodes=[], edges=[]), task={}, training={}))
            other = EducationStore(directory)
            self.assertEqual(other.project(saved['id'])['graph'], dict(nodes=[], edges=[]))
            updated = other.save_project(dict(name='Updated'), saved['id'], 1)
            with self.assertRaises(DraftConflict) as error:
                store.save_project(dict(name='Stale'), saved['id'], 1)
            self.assertEqual(error.exception.current, updated)
            self.assertEqual(updated['task'], {})
            self.assertEqual(updated['training'], {})

    def test_api_restart_records_interruption_without_erasing_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EducationStore(directory)
            project = store.save_project(dict(chapter_id='01'))
            request = configuration(project['id'])
            record = store.create_run(request)
            store.append(record['id'], dict(type='metric', loss=1.2))
            restarted = EducationStore(directory)
            restarted.recover()
            recovered = restarted.run(record['id'])
            self.assertEqual(recovered['status'], 'interrupted')
            self.assertEqual(recovered['request'], request)
            self.assertEqual(recovered['events'][0]['loss'], 1.2)

    def test_stop_after_finalization_cannot_overwrite_terminal_status(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EducationStore(directory)
            project = store.save_project(dict(chapter_id='01'))
            record = store.create_run(configuration(project['id']))
            processes = EducationProcesses(store)
            processes.active[record['id']] = {'thread': None, 'process': None}
            processes._finish(record['id'], dict(status='completed'))
            self.assertFalse(processes.stop(record['id']))
            self.assertEqual(store.run(record['id'])['status'], 'completed')
            self.assertNotIn(record['id'], processes.active)

    def test_terminal_status_and_event_commit_together(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EducationStore(directory)
            project = store.save_project(dict(chapter_id='01'))
            record = store.create_run(configuration(project['id']))
            processes = EducationProcesses(store)
            processes.active[record['id']] = {'thread': None, 'process': None}
            terminal = dict(status='completed', result=dict(step=2))
            with store.connection() as db:
                db.execute("""CREATE TRIGGER reject_terminal_event BEFORE INSERT ON events
                              BEGIN SELECT RAISE(FAIL, 'Terminal event unavailable'); END""")
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'Terminal event unavailable'):
                processes._finish(record['id'], terminal, worker_exit_code=0)
            # A different reader must never see a terminal record whose event
            # failed to persist. The failed finalization remains retryable.
            pending = EducationStore(directory).run(record['id'])
            self.assertEqual(pending['status'], 'starting')
            self.assertNotIn('finished_at', pending)
            self.assertNotIn('worker_exit_code', pending)
            self.assertEqual(pending['events'], [])
            self.assertIn(record['id'], processes.active)
            with store.connection() as db:
                db.execute('DROP TRIGGER reject_terminal_event')
            processes._finish(record['id'], terminal, worker_exit_code=0)
            finished = EducationStore(directory).run(record['id'])
            self.assertEqual(finished['status'], 'completed')
            self.assertEqual(finished['result'], terminal['result'])
            self.assertEqual(finished['worker_exit_code'], 0)
            self.assertIn('finished_at', finished)
            self.assertEqual(len(finished['events']), 1)
            self.assertEqual(finished['events'][0]['type'], 'status')
            self.assertEqual(finished['events'][0]['status'], 'completed')
            self.assertEqual(finished['events'][0]['result'], terminal['result'])
            self.assertNotIn(record['id'], processes.active)


@unittest.skipUnless(sys.platform == 'linux', 'Parent-death signals use Linux prctl.')
class EducationParentDeathTests(unittest.TestCase):
    def test_worker_stops_when_its_api_parent_dies(self):
        child = 'from education.worker import terminate_with_parent; import time; terminate_with_parent(); print("ready", flush=True); time.sleep(30)'
        parent = '''import os, subprocess, sys
environment = {**os.environ, 'LLMLAB_API_PID': str(os.getpid())}
worker = subprocess.Popen([sys.executable, '-c', sys.argv[1]], env=environment)
print(worker.pid, flush=True)
worker.wait()
'''
        process = subprocess.Popen([sys.executable, '-c', parent, child], env=worker_environment(),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        worker_pid = None
        try:
            first = process.stdout.readline().strip()
            second = process.stdout.readline().strip()
            self.assertIn('ready', (first, second))
            worker_pid = int(first if first != 'ready' else second)
            process.kill()
            # The pipe also belongs to the worker; EOF proves it stopped too.
            process.communicate(timeout=10)
        finally:
            if process.poll() is None:
                process.kill()
            if worker_pid is not None:
                try:
                    os.kill(worker_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.communicate(timeout=10)

    def test_worker_detects_parent_exit_before_signal_registration(self):
        environment = {**worker_environment(), 'LLMLAB_API_PID': '-1'}
        result = subprocess.run([sys.executable, '-c', 'from education.worker import terminate_with_parent; terminate_with_parent()'],
                                env=environment, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, -signal.SIGTERM)


class EducationApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from api import education
        self.api = education
        self.temp = tempfile.TemporaryDirectory(prefix='education-api-')
        self.addCleanup(self.temp.cleanup)
        self.store = EducationStore(self.temp.name)
        self.processes = EducationProcesses(self.store)
        self.addCleanup(self.processes.shutdown)
        self.enterContext(patch.object(education, 'get_education_store', lambda: self.store))
        self.enterContext(patch.object(education, 'get_education_processes', lambda: self.processes))
        app = FastAPI()
        app.include_router(education.router, prefix='/api/education')
        self.client = self.enterContext(TestClient(app))
        response = self.client.post('/api/education/projects', json=dict(chapter_id='01', name='First'))
        self.assertEqual(response.status_code, 200, response.text)
        self.project = response.json()

    def wait_terminal(self, id, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            response = self.client.get('/api/education/runs/' + id)
            self.assertEqual(response.status_code, 200, response.text)
            value = response.json()
            if value['status'] in {'error', 'completed', 'stopped', 'interrupted'}:
                return value
            time.sleep(.05)
        self.fail('Worker did not finish in time.')

    def start(self, request):
        response = self.client.post('/api/education/runs', json=request)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()['id']

    def test_empty_graph_failure_is_a_durable_attempt_and_api_still_works(self):
        request = configuration(self.project['id'])
        request['graph'] = dict(nodes=[], edges=[])
        id = self.start(request)
        run = self.wait_terminal(id)
        self.assertEqual(run['status'], 'error')
        self.assertTrue(run['error']['message'])
        self.assertEqual(run['request'], request)
        self.assertNotEqual(run['worker_pid'], os.getpid())
        self.assertEqual(self.client.get('/api/education/projects').status_code, 200)
        self.assertEqual(EducationStore(self.temp.name).run(id)['status'], 'error')

    def test_killed_worker_is_recorded_and_saved_history_remains_accessible(self):
        id = self.start(configuration(self.project['id'], epochs=1000000))
        deadline = time.monotonic() + 10
        pid = None
        while time.monotonic() < deadline:
            run = self.store.run(id)
            pid = run.get('worker_pid')
            if pid:
                break
            time.sleep(.02)
        self.assertIsNotNone(pid)
        os.kill(pid, signal.SIGKILL)
        run = self.wait_terminal(id)
        self.assertEqual(run['status'], 'error')
        self.assertEqual(run['error']['code'], 'worker_exit')
        self.assertEqual(run['worker_exit_code'], -signal.SIGKILL)
        self.assertEqual(self.client.get('/api/education/runs', params=dict(project_id=self.project['id'])).json()['runs'][0]['id'], id)
        self.assertEqual(self.client.get('/api/education/projects').status_code, 200)

    def test_finished_model_predicts_exports_reloads_and_resumes(self):
        id = self.start(configuration(self.project['id']))
        run = self.wait_terminal(id)
        self.assertEqual(run['status'], 'completed', run)
        self.assertTrue(any(event['type'] == 'metric' for event in run['events']))
        inputs = [[.2, .5], [-.3, .1]]
        response = self.client.post(f'/api/education/runs/{id}/predict', json=dict(inputs=inputs))
        self.assertEqual(response.status_code, 200, response.text)
        probabilities = [item['probabilities'] for item in response.json()['predictions']]
        self.assertEqual(len(probabilities), 2)
        self.assertAlmostEqual(sum(probabilities[0]), 1, places=5)
        response = self.client.get(f'/api/education/runs/{id}/export')
        self.assertEqual(response.status_code, 200, response.text)
        exported = Path(self.temp.name) / 'exported'
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            archive.extractall(exported)
        (exported / 'inputs.json').write_text(json.dumps(inputs))
        env = {**os.environ, 'PYTHONPATH': str(exported)}
        result = subprocess.run([sys.executable, str(exported / 'predict.py'), str(exported / 'inputs.json')],
                                cwd=exported, env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([item['probabilities'] for item in json.loads(result.stdout)['predictions']], probabilities)
        request = configuration(self.project['id'], epochs=3)
        request['resume_run_id'] = id
        resumed = self.wait_terminal(self.start(request))
        self.assertEqual(resumed['status'], 'completed', resumed)
        self.assertEqual(resumed['request']['resume_run_id'], id)

    def test_conflict_returns_current_draft_and_allows_incomplete_save(self):
        body = {**self.project, 'expected_revision': 1, 'graph': dict(nodes=[dict(id='unfinished', kind='linear', params={})], edges=[])}
        response = self.client.put('/api/education/projects/' + self.project['id'], json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['revision'], 2)
        conflict = self.client.put('/api/education/projects/' + self.project['id'], json=body)
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.json()['detail']['current']['revision'], 2)
        self.assertEqual(response.json()['training'], {})

    def test_process_log_is_bounded_plain_text_and_requires_a_known_attempt(self):
        record = self.store.create_run(configuration(self.project['id']))
        path = self.store.output(record['id']) / 'process.log'
        path.write_text('SECRET_START' + 'x' * (64 * 1024) + '<script>tail</script>')
        response = self.client.get(f"/api/education/runs/{record['id']}/log")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers['content-type'].startswith('text/plain'))
        self.assertEqual(response.headers['x-content-type-options'], 'nosniff')
        self.assertIn('Log truncated', response.text)
        self.assertNotIn('SECRET_START', response.text)
        self.assertTrue(response.text.endswith('<script>tail</script>'))
        self.assertLess(len(response.content), 64 * 1024 + 128)
        self.assertEqual(self.client.get('/api/education/runs/unknown/log').status_code, 404)

    def test_oom_exception_keeps_raw_error_and_prior_observations(self):
        output = Path(self.temp.name) / 'simulated-oom'
        output.mkdir()
        (output / 'request.json').write_text('{}')
        code = '''import sys, types
from education.worker import train
def oom(request, output, emit, should_stop):
    emit(dict(type='metric', step=1, loss=2.0))
    raise RuntimeError('CUDA out of memory: synthetic failure fixture')
sys.modules['education.engine'] = types.SimpleNamespace(run_training=oom)
train(sys.argv[1])
'''
        result = subprocess.run([sys.executable, '-c', code, str(output)], env=worker_environment(), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        terminal = json.loads((output / 'terminal.json').read_text())
        self.assertEqual(terminal['status'], 'error')
        self.assertIn('CUDA out of memory', terminal['error']['message'])
        events = [json.loads(line) for line in (output / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events[0]['loss'], 2.0)
        self.assertEqual(events[-1]['type'], 'error')


if __name__ == '__main__':
    unittest.main()
