"""Versioned classroom drafts and durable attempts, independent of legacy LLM projects."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import threading
import uuid

from run_store import clean, data_directory


def now():
    return datetime.now(timezone.utc).isoformat()


class DraftConflict(Exception):
    def __init__(self, current):
        self.current = current


class StateConflict(Exception):
    def __init__(self, current):
        self.current = current


class EducationStore:
    def __init__(self, directory):
        self.directory = Path(directory) / 'education'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'education.sqlite3'
        self.lock = threading.RLock()
        with self.connection() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, data TEXT NOT NULL, revision INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS attempts(id TEXT PRIMARY KEY, project_id TEXT NOT NULL, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, data TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS attempt_events ON events(run_id,id);
                CREATE TABLE IF NOT EXISTS curriculum_state(
                    id INTEGER PRIMARY KEY CHECK(id=1), data TEXT NOT NULL,
                    revision INTEGER NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS achievement_awards(
                    id TEXT PRIMARY KEY, achievement_id TEXT NOT NULL, rule_version TEXT NOT NULL,
                    data TEXT NOT NULL, UNIQUE(achievement_id,rule_version));
            ''')

    @contextmanager
    def connection(self):
        with self.lock:
            db = sqlite3.connect(self.path, timeout=30)
            db.row_factory = sqlite3.Row
            try:
                with db:
                    db.execute('BEGIN IMMEDIATE')
                    yield db
            finally:
                db.close()

    @staticmethod
    def encode(value):
        return json.dumps(clean(value), ensure_ascii=False, allow_nan=False)

    @staticmethod
    def draft(row):
        return {**json.loads(row['data']), 'revision': row['revision']}

    def projects(self):
        with self.connection() as db:
            return [self.draft(row) for row in db.execute('SELECT * FROM projects ORDER BY rowid DESC')]

    def project(self, id):
        with self.connection() as db:
            row = db.execute('SELECT * FROM projects WHERE id=?', (id,)).fetchone()
            if row is None:
                raise KeyError(id)
            return self.draft(row)

    def save_project(self, value, id=None, expected_revision=None):
        with self.connection() as db:
            stamp = now()
            if id is None:
                id = uuid.uuid4().hex
                data = {**value, 'id': id, 'created_at': stamp, 'updated_at': stamp, 'schema_version': 1}
                revision = 1
                db.execute('INSERT INTO projects VALUES(?,?,?)', (id, self.encode(data), revision))
            else:
                row = db.execute('SELECT * FROM projects WHERE id=?', (id,)).fetchone()
                if row is None:
                    raise KeyError(id)
                current = self.draft(row)
                if expected_revision != row['revision']:
                    raise DraftConflict(current)
                revision = row['revision'] + 1
                data = {**current, **value, 'id': id, 'created_at': current['created_at'], 'updated_at': stamp}
                data.pop('revision', None)
                db.execute('UPDATE projects SET data=?,revision=? WHERE id=?', (self.encode(data), revision, id))
            return {**data, 'revision': revision}

    @staticmethod
    def _curriculum_state(row):
        return dict(schema_version=1, revision=row['revision'], data=json.loads(row['data']),
                    updated_at=row['updated_at']) if row is not None else dict(schema_version=1, revision=0, data={})

    def curriculum_state(self):
        with self.connection() as db:
            return self._curriculum_state(db.execute('SELECT * FROM curriculum_state WHERE id=1').fetchone())

    @staticmethod
    def _validate_state_entry(db, key, value):
        if not isinstance(key, str) or not re.fullmatch(r'[a-z][a-z0-9_:-]{0,127}', key):
            raise ValueError('Use a short named key for saved curriculum progress.')
        if not key.startswith('chapter:'):
            return
        chapter = key.removeprefix('chapter:')
        if chapter not in {f'{number:02}' for number in range(1, 45)}:
            raise ValueError('Choose an existing curriculum chapter.')
        if value is None:
            return
        if not isinstance(value, dict):
            raise ValueError('Saved chapter progress must be an object.')
        if 'visited' in value and not isinstance(value['visited'], bool):
            raise ValueError('The visited indicator must be true or false.')
        project_id, run_id = value.get('project_id'), value.get('run_id')
        if project_id is not None:
            if not isinstance(project_id, str):
                raise ValueError('Choose a saved chapter project.')
            row = db.execute('SELECT data FROM projects WHERE id=?', (project_id,)).fetchone()
            if row is None or json.loads(row['data']).get('chapter_id') != chapter:
                raise ValueError('The saved project must belong to this chapter.')
        if run_id is not None:
            if not isinstance(run_id, str):
                raise ValueError('Choose a saved chapter training run.')
            row = db.execute('SELECT data FROM attempts WHERE id=?', (run_id,)).fetchone()
            run = json.loads(row['data']) if row is not None else None
            if run is None or run.get('chapter_id') != chapter:
                raise ValueError('The saved training run must belong to this chapter.')
            if project_id is not None and run.get('project_id') != project_id:
                raise ValueError('The saved training run must belong to the selected project.')

    def save_curriculum_state(self, changes, expected_revision):
        """Merge UI state atomically; model records and achievement evidence stay separate."""
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError('Provide the saved progress revision.')
        if not isinstance(changes, dict) or len(changes) > 128:
            raise ValueError('Provide a named set of curriculum progress changes.')
        with self.connection() as db:
            current = self._curriculum_state(db.execute('SELECT * FROM curriculum_state WHERE id=1').fetchone())
            if current['revision'] != expected_revision:
                raise StateConflict(current)
            data = dict(current['data'])
            for key, value in changes.items():
                self._validate_state_entry(db, key, value)
                if value is None:
                    data.pop(key, None)
                else:
                    data[key] = value
            encoded = self.encode(data)
            if len(encoded.encode('utf-8')) > 2 * 1024 * 1024:
                raise ValueError('Saved curriculum progress is too large. Keep model weights and datasets in their projects.')
            if data == current['data']:
                return current
            revision, stamp = current['revision'] + 1, now()
            db.execute('INSERT INTO curriculum_state(id,data,revision,updated_at) VALUES(1,?,?,?) '
                       'ON CONFLICT(id) DO UPDATE SET data=excluded.data, revision=excluded.revision, updated_at=excluded.updated_at',
                       (encoded, revision, stamp))
            return dict(schema_version=1, revision=revision, data=json.loads(encoded), updated_at=stamp)

    def create_run(self, request):
        project = self.project(request['project_id'])
        dataset = request.get('task', {}).get('dataset')
        dataset = dataset if isinstance(dataset, str) else None
        nodes = request.get('graph', {}).get('nodes', [])
        nodes = nodes if isinstance(nodes, list) else []
        language = dataset in {'names', 'sentences', 'custom_text', 'conversations', 'preferences', 'arithmetic'}
        if dataset not in {'digits', 'circles', 'names', 'sentences', 'custom_text', 'conversations', 'preferences', 'arithmetic'}:
            language_chapter = project.get('chapter_id') in {f'{number:02}' for number in range(5, 45)}
            token_input = any(isinstance(node, dict) and node.get('kind') == 'tokens' for node in nodes)
            language = language_chapter or token_input
        id = uuid.uuid4().hex
        stage = request.get('training', {}).get('stage')
        post_metrics = {'sft': 'assistant_cross_entropy_v1', 'lora': 'assistant_cross_entropy_v1',
                        'qlora': 'assistant_cross_entropy_v1', 'distillation': 'assistant_cross_entropy_v1',
                        'dpo': 'preference_dpo_v1', 'grpo': 'arithmetic_grpo_v1'}
        metric = post_metrics.get(stage, 'language_cross_entropy_v1') if language else 'classification_cross_entropy_accuracy_v1'
        record = dict(id=id, project_id=request['project_id'], status='starting', request=request,
                      schema_version=1, curriculum_version=project.get('curriculum_version', '1'),
                      chapter_id=project['chapter_id'], family='language' if language else 'classification',
                      metric_definition=metric, created_at=now())
        with self.connection() as db:
            db.execute('INSERT INTO attempts VALUES(?,?,?)', (id, record['project_id'], self.encode(record)))
        self.output(id).mkdir(parents=True)
        return record

    def output(self, id):
        # All callers first resolve an ID in the registry.
        if len(id) != 32 or any(c not in '0123456789abcdef' for c in id):
            raise KeyError(id)
        return self.directory / 'runs' / id

    def run(self, id, events=True):
        with self.connection() as db:
            row = db.execute('SELECT data FROM attempts WHERE id=?', (id,)).fetchone()
            if row is None:
                raise KeyError(id)
            value = json.loads(row['data'])
            if events:
                value['events'] = [{**json.loads(e['data']), 'event_id': e['id']} for e in
                                   db.execute('SELECT * FROM events WHERE run_id=? ORDER BY id', (id,))]
            return value

    def runs(self, project_id=None, chapter_id=None):
        with self.connection() as db:
            rows = db.execute('SELECT data FROM attempts ORDER BY rowid DESC').fetchall()
            values = [json.loads(row['data']) for row in rows]
            return [value for value in values
                    if (project_id is None or value['project_id'] == project_id)
                    and (chapter_id is None or value.get('chapter_id') == chapter_id)]

    def update_run(self, id, *, event=None, **changes):
        with self.connection() as db:
            row = db.execute('SELECT data FROM attempts WHERE id=?', (id,)).fetchone()
            if row is None:
                raise KeyError(id)
            value = {**json.loads(row['data']), **changes}
            db.execute('UPDATE attempts SET data=? WHERE id=?', (self.encode(value), id))
            if event is not None:
                db.execute('INSERT INTO events(run_id,data) VALUES(?,?)',
                           (id, self.encode({'recorded_at': now(), **event})))

    def append(self, id, event):
        with self.connection() as db:
            db.execute('INSERT INTO events(run_id,data) VALUES(?,?)', (id, self.encode({'recorded_at': now(), **event})))

    def recover(self):
        for run in self.runs():
            if run['status'] in {'starting', 'running', 'stopping'}:
                self.update_run(run['id'], status='interrupted', finished_at=now(),
                                error=dict(code='api_restart', message='The API stopped before this attempt finished.'))
                self.append(run['id'], dict(type='status', status='interrupted'))

    def achievement_catalog(self):
        """Evaluate recorded work without executing models; preserve each earned receipt."""
        from education_achievements import CATALOG_VERSION, evaluate_achievements, public_achievements
        with self.connection() as db:
            records = [json.loads(row['data']) for row in db.execute('SELECT data FROM attempts ORDER BY rowid')]
            by_id = {record['id']: record for record in records}
            for record in records:
                record['events'] = []
            for event in db.execute('SELECT id,run_id,data FROM events ORDER BY id'):
                if event['run_id'] in by_id:
                    by_id[event['run_id']]['events'].append({**json.loads(event['data']), 'event_id': event['id']})

        artifacts = {}
        def artifact_loader(run_id, name):
            key = (run_id, name)
            if key not in artifacts:
                value = None
                if run_id in by_id and isinstance(name, str):
                    output = self.output(run_id).resolve()
                    path = (output / name).resolve()
                    if path.is_relative_to(output) and path.suffix == '.json' and path.is_file():
                        try:
                            value = json.loads(path.read_text(encoding='utf-8'))
                        except (OSError, ValueError):
                            pass
                artifacts[key] = value
            return artifacts[key]

        evaluation = evaluate_achievements(records, artifact_loader)
        with self.connection() as db:
            for candidate in evaluation['candidates']:
                receipt = dict(candidate, id=uuid.uuid4().hex, awarded_at=now())
                receipt['sources'] = [dict(run_id=id, chapter_id=by_id[id].get('chapter_id'),
                                           project_id=by_id[id].get('project_id'))
                                      for id in candidate.get('run_ids', []) if id in by_id]
                db.execute('INSERT OR IGNORE INTO achievement_awards(id,achievement_id,rule_version,data) VALUES(?,?,?,?)',
                           (receipt['id'], receipt['achievement_id'], str(receipt['rule_version']), self.encode(receipt)))
            receipts = [json.loads(row['data']) for row in db.execute('SELECT data FROM achievement_awards ORDER BY rowid')]
        items = public_achievements(evaluation, receipts)
        return dict(catalog_version=CATALOG_VERSION, achievements=items,
                    totals=dict(total=len(items), unlocked=sum(item['unlocked'] for item in items),
                                secret=sum(item['secret'] for item in items)))

    def acknowledge_achievements(self, ids):
        ids = list(dict.fromkeys(ids))
        with self.connection() as db:
            rows = {row['id']: row for row in db.execute('SELECT id,data FROM achievement_awards')}
            if any(id not in rows for id in ids):
                raise KeyError('Achievement award not found.')
            for id in ids:
                value = json.loads(rows[id]['data'])
                value.setdefault('acknowledged_at', now())
                db.execute('UPDATE achievement_awards SET data=? WHERE id=?', (self.encode(value), id))
        return dict(acknowledged=ids)


_store = None
_lock = threading.Lock()


def get_education_store():
    global _store
    with _lock:
        if _store is None:
            _store = EducationStore(data_directory())
            _store.recover()
        return _store
