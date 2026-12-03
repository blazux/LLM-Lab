"""Installation-local projects with transactional revisions and deletion markers."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading

from run_store import data_directory


class ProjectConflict(Exception):
    def __init__(self, current=None, deleted=False):
        super().__init__('The project changed in another client. Reload its saved version before editing again.')
        self.current = current
        self.deleted = deleted


class ProjectStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'projects.sqlite3'
        self.lock = threading.RLock()
        with self.connection() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    data TEXT,
                    revision INTEGER NOT NULL CHECK(revision >= 1),
                    deleted INTEGER NOT NULL DEFAULT 0 CHECK(deleted IN (0,1))
                );
            ''')

    @contextmanager
    def connection(self, write=False):
        with self.lock:
            db = sqlite3.connect(self.path, timeout=30)
            db.row_factory = sqlite3.Row
            try:
                with db:
                    if write:
                        # The revision read and conditional write share one lock
                        # across threads, store instances and API processes.
                        db.execute('BEGIN IMMEDIATE')
                    yield db
            finally:
                db.close()

    @staticmethod
    def encode(project):
        return json.dumps(project, ensure_ascii=False, allow_nan=False)

    @staticmethod
    def decode(row):
        return {**json.loads(row['data']), 'revision': row['revision']}

    def _list(self, db):
        rows = db.execute('SELECT data, revision FROM projects WHERE deleted=0').fetchall()
        return sorted((self.decode(row) for row in rows), key=lambda project:(project['updatedAt'],project['id']), reverse=True)

    def list(self):
        with self.connection() as db:
            return self._list(db)

    def get(self, id):
        with self.connection() as db:
            row = db.execute('SELECT * FROM projects WHERE id=?', (id,)).fetchone()
            if row is None or row['deleted']:
                raise KeyError(id)
            return self.decode(row)

    def create(self, project):
        data = self.encode(project)
        with self.connection(write=True) as db:
            existing = db.execute('SELECT * FROM projects WHERE id=?', (project['id'],)).fetchone()
            if existing is not None:
                raise ProjectConflict(None if existing['deleted'] else self.decode(existing), bool(existing['deleted']))
            db.execute('INSERT INTO projects(id,data,revision,deleted) VALUES (?,?,1,0)', (project['id'],data))
            return {**project, 'revision':1}

    def _current(self, db, id, expected_revision):
        row = db.execute('SELECT * FROM projects WHERE id=?', (id,)).fetchone()
        if row is None:
            raise KeyError(id)
        if row['deleted']:
            raise ProjectConflict(deleted=True)
        current = self.decode(row)
        if row['revision'] != expected_revision:
            raise ProjectConflict(current=current)
        return current

    def update(self, id, changes, expected_revision):
        if set(changes) - {'name','type','modelConfig','trainingConfig','currentStep','lastRunId'}:
            raise ValueError('This project field is immutable.')
        with self.connection(write=True) as db:
            current = self._current(db,id,expected_revision)
            data = {key:value for key,value in current.items() if key != 'revision'}
            data.update(changes)
            if data.get('lastRunId') is None:
                data.pop('lastRunId',None)
            data['updatedAt'] = datetime.now(timezone.utc).isoformat()
            revision = current['revision']+1
            db.execute('UPDATE projects SET data=?,revision=? WHERE id=?', (self.encode(data),revision,id))
            return {**data, 'revision':revision}

    def delete(self, id, expected_revision):
        with self.connection(write=True) as db:
            current = self._current(db,id,expected_revision)
            revision = current['revision']+1
            # Keep the ID permanently to reject stale browser migration. This
            # database never owns or removes training records or checkpoints.
            db.execute('UPDATE projects SET data=NULL,revision=?,deleted=1 WHERE id=?', (revision,id))
            return dict(deleted=True,id=id,revision=revision)

    def migrate(self, projects):
        created, existing, deleted = [], [], []
        with self.connection(write=True) as db:
            for project in projects:
                row = db.execute('SELECT deleted FROM projects WHERE id=?', (project['id'],)).fetchone()
                if row is None:
                    db.execute('INSERT INTO projects(id,data,revision,deleted) VALUES (?,?,1,0)',
                               (project['id'],self.encode(project)))
                    created.append(project['id'])
                elif row['deleted']:
                    deleted.append(project['id'])
                else:
                    existing.append(project['id'])
            return dict(projects=self._list(db),created_ids=created,existing_ids=existing,deleted_ids=deleted)


_default = None
_default_lock = threading.Lock()


def get_project_store():
    global _default
    with _default_lock:
        if _default is None:
            _default = ProjectStore(data_directory())
        return _default
