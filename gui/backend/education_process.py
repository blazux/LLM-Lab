"""Supervise disposable calculation processes; the API never executes student models."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from education_store import now

ROOT = Path(__file__).resolve().parents[2]


def worker_environment():
    return {**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'PYTHONUNBUFFERED': '1',
            'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'LLMLAB_API_PID': str(os.getpid())}


class EducationProcesses:
    def __init__(self, store):
        self.store = store
        self.active = {}
        self.lock = threading.RLock()

    def _finish(self, id, terminal, **metadata):
        # stop() must not overwrite a terminal record while the supervisor exits.
        with self.lock:
            self.store.update_run(id, **terminal, finished_at=now(), **metadata,
                                  event=dict(type='status', **terminal))
            self.active.pop(id, None)

    def language_checkpoint(self, id, selection='final'):
        try:
            record = self.store.run(id)
        except KeyError as error:
            raise ValueError('The selected source attempt does not exist.') from error
        if record.get('family') != 'language':
            raise ValueError('Select a saved language model.')
        if record['status'] in {'starting', 'running', 'stopping', 'queued'}:
            raise ValueError('Stop the source attempt before using its saved model.')
        if selection not in {'initial', 'final'}:
            raise ValueError('Select the saved initial or final checkpoint.')
        relative = 'checkpoint.pt'
        if selection == 'initial':
            if not any(event.get('type') == 'checkpoint' and event.get('role') == 'initial'
                       and event.get('artifact') == 'checkpoints/initial.pt' and event.get('step') == 0
                       for event in record.get('events', [])):
                raise ValueError('This attempt has no recorded initial checkpoint. Train a new model to preserve its initial weights.')
            relative = 'checkpoints/initial.pt'
        directory = self.store.output(id).resolve()
        checkpoint = (directory / relative).resolve()
        if not checkpoint.is_relative_to(directory):
            raise ValueError('The selected checkpoint must belong to this attempt.')
        if not checkpoint.is_file():
            raise ValueError('This attempt has no saved language model.')
        return str(checkpoint.resolve())

    def start(self, record):
        id = record['id']
        output = self.store.output(id)
        request = dict(record['request'])
        request['_family'] = record.get('family', 'classification')
        stage = request.get('training', {}).get('stage', 'pretrain')
        if stage not in {'pretrain', '', None, 'sft', 'lora', 'qlora', 'dpo', 'grpo', 'distillation'}:
            raise ValueError('Choose a supported training stage.')
        if stage in {'sft', 'lora', 'qlora', 'dpo', 'grpo', 'distillation'}:
            sources = {}
            for role in ('base', 'teacher', 'reference'):
                source_id = request['training'].get(role + '_run_id')
                if source_id:
                    sources[role] = self.language_checkpoint(source_id)
            if 'base' not in sources:
                raise ValueError('Select a saved base language model before post-training.')
            if stage == 'distillation' and 'teacher' not in sources:
                raise ValueError('Select a saved teacher for distillation.')
            request['_post_checkpoints'] = sources
        resumed = request.pop('resume_run_id', None)
        selected_checkpoint = request.pop('resume_checkpoint', None)
        if selected_checkpoint is not None and not resumed:
            raise ValueError('A saved checkpoint must be selected together with its source attempt.')
        if resumed:
            previous = self.store.run(resumed)
            if previous['project_id'] != record['project_id']:
                raise ValueError('Resume requires an attempt from this project.')
            if previous['status'] in {'starting', 'running', 'stopping'}:
                raise ValueError('Stop the source attempt before resuming its checkpoint.')
            directory = self.store.output(resumed).resolve()
            checkpoint_name = selected_checkpoint or 'checkpoint.pt'
            if selected_checkpoint and selected_checkpoint != 'checkpoint.pt':
                known = {event.get('artifact') for event in previous.get('events', []) if event.get('type') == 'checkpoint'}
                if selected_checkpoint not in known:
                    raise ValueError('Select a checkpoint recorded by this attempt.')
            checkpoint = (directory / checkpoint_name).resolve()
            if not checkpoint.is_relative_to(directory) or checkpoint.suffix != '.pt':
                raise ValueError('The selected checkpoint must belong to its source attempt.')
            if not checkpoint.is_file():
                raise ValueError('This attempt has no checkpoint to resume.')
            request['resume_from'] = str(checkpoint)
        (output / 'request.json').write_text(json.dumps(request, allow_nan=False))
        with self.lock:
            thread = threading.Thread(target=self._supervise, args=(id,), daemon=True)
            self.active[id] = {'thread': thread, 'process': None}
            try:
                thread.start()
            except Exception:
                self.active.pop(id, None)
                raise

    def _supervise(self, id):
        output = self.store.output(id)
        process, offset, pending = None, 0, b''
        def mirror():
            nonlocal offset, pending
            path = output / 'events.jsonl'
            if path.exists():
                with path.open('rb') as handle:
                    handle.seek(offset)
                    data = handle.read()
                offset += len(data)
                lines = (pending + data).split(b'\n')
                pending = lines.pop()
                for line in lines:
                    if line:
                        self.store.append(id, json.loads(line))
        try:
            with (output / 'process.log').open('w') as log:
                process = subprocess.Popen([sys.executable, '-m', 'education.worker', 'train', str(output)],
                                           cwd=ROOT, env=worker_environment(), stdout=log, stderr=subprocess.STDOUT)
                with self.lock:
                    self.active[id]['process'] = process
                self.store.update_run(id, status='running', worker_pid=process.pid, started_at=now())
                stopping_since = None
                while process.poll() is None:
                    mirror()
                    if (output / 'STOP').exists():
                        stopping_since = stopping_since or time.monotonic()
                        if time.monotonic() - stopping_since > 5:
                            process.terminate()
                            try:
                                process.wait(timeout=2)
                            except subprocess.TimeoutExpired:
                                process.kill()
                    time.sleep(.1)
                mirror()
            terminal_file = output / 'terminal.json'
            if terminal_file.exists():
                terminal = json.loads(terminal_file.read_text())
            else:
                stopped = (output / 'STOP').exists()
                terminal = dict(status='stopped' if stopped else 'error', error=dict(
                    code='worker_exit', exit_code=process.returncode,
                    message=f'Calculation process exited with status {process.returncode}.'))
            if process.returncode != 0 and terminal.get('status') == 'completed':
                terminal = dict(status='error', error=dict(code='worker_exit', message=f'Calculation process exited with status {process.returncode}.'))
            self._finish(id, terminal, worker_exit_code=process.returncode)
        except Exception as error:
            details = dict(code='supervisor_error', message=f'{type(error).__name__}: {error}')
            self._finish(id, dict(status='error', error=details))
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            with self.lock:
                self.active.pop(id, None)

    def stop(self, id):
        with self.lock:
            if id not in self.active:
                return False
            if self.store.run(id, events=False)['status'] not in {'starting', 'running', 'stopping'}:
                return False
            (self.store.output(id) / 'STOP').touch()
            self.store.update_run(id, status='stopping')
            return True

    def predict(self, id, inputs):
        return self._inference(id, inputs, 'predict')

    def inspect_neuron(self, id, options):
        return self._inference(id, options, 'inspect-neuron')

    def generate(self, id, options, inspect=False):
        return self._inference(id, options, 'inspect' if inspect else 'generate')

    def profile(self, id, options):
        return self._inference(id, options, 'profile')

    def speculate(self, id, draft_id, options):
        checkpoint = self.language_checkpoint(draft_id)
        return self._inference(id, {**options, '_draft_checkpoint': checkpoint}, 'speculate')

    def verify(self, record_a, record_b):
        output = self.store.output(record_b['id'])
        request_path = output / ('verification-' + uuid.uuid4().hex + '.json')
        request_path.write_text(json.dumps(dict(
            checkpoint_a=str(self.store.output(record_a['id']) / 'checkpoint.pt'),
            checkpoint_b=str(output / 'checkpoint.pt'), record_a=record_a, record_b=record_b), allow_nan=False))
        try:
            process = subprocess.run([sys.executable, '-m', 'education.worker', 'verify', str(request_path)],
                                     cwd=ROOT, env=worker_environment(), capture_output=True, text=True, timeout=120)
            if process.returncode:
                raise ValueError(process.stderr.strip() or process.stdout.strip() or f'Verification process exited with status {process.returncode}.')
            return json.loads(process.stdout)
        finally:
            request_path.unlink(missing_ok=True)

    def _inference(self, id, inputs, mode):
        output = self.store.output(id)
        checkpoint = output / 'checkpoint.pt'
        if mode in {'generate', 'inspect', 'profile'}:
            inputs = dict(inputs)
            inputs['checkpoint'] = inputs.get('checkpoint', 'final')
            checkpoint = Path(self.language_checkpoint(id, inputs['checkpoint']))
        request_path = output / ('prediction-' + uuid.uuid4().hex + '.json')
        request_path.write_text(json.dumps(inputs, allow_nan=False))
        try:
            process = subprocess.run([sys.executable, '-m', 'education.worker', mode,
                                      str(checkpoint), str(request_path)],
                                     cwd=ROOT, env=worker_environment(), capture_output=True, text=True, timeout=120)
            if process.returncode:
                raise ValueError(process.stderr.strip() or process.stdout.strip() or f'Prediction process exited with status {process.returncode}.')
            return json.loads(process.stdout)
        finally:
            request_path.unlink(missing_ok=True)

    def examples(self, task, seed, **page):
        return self.preview(task, seed, page=page)

    def preview(self, task, seed, family=None, post_checkpoint=None, page=None):
        with tempfile.TemporaryDirectory(prefix='preview-', dir=self.store.directory) as directory:
            path = Path(directory) / 'request.json'
            path.write_text(json.dumps(dict(task=task, seed=seed, family=family, post_checkpoint=post_checkpoint, page=page), allow_nan=False))
            process = subprocess.run([sys.executable, '-m', 'education.worker', 'preview', str(path)],
                                     cwd=ROOT, env=worker_environment(), capture_output=True, text=True, timeout=120)
            if process.returncode:
                raise ValueError(process.stderr.strip() or process.stdout.strip() or f'Data preparation exited with status {process.returncode}.')
            return json.loads(process.stdout)

    def shutdown(self):
        with self.lock:
            ids = list(self.active)
        for id in ids:
            self.stop(id)
        with self.lock:
            threads = [row['thread'] for row in self.active.values()]
        for thread in threads:
            thread.join(timeout=8)


_processes = None
_lock = threading.Lock()


def get_education_processes():
    global _processes
    from education_store import get_education_store
    with _lock:
        if _processes is None:
            _processes = EducationProcesses(get_education_store())
        return _processes


def shutdown():
    if _processes is not None:
        _processes.shutdown()


atexit.register(shutdown)
