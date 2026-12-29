"""Request-local SQL/image staging; publish the journal under the model gate."""
from contextlib import contextmanager
from contextvars import ContextVar
from io import BytesIO
from pathlib import Path
import sqlite3
from threading import RLock
import time
import uuid

CURRENT = ContextVar('model_request_transaction', default=None)


class StaleTransaction(ValueError):
    pass


class SnapshotLimitError(ValueError):
    pass


class CommitOutcomeUnknown(RuntimeError):
    pass


class BufferedCursor:
    def __init__(self, rows, cursor):
        self.rows, self.index = rows, 0
        self.rowcount, self.lastrowid = cursor.rowcount, cursor.lastrowid
    def fetchone(self):
        if self.index >= len(self.rows):return None
        row=self.rows[self.index];self.index+=1;return row
    def fetchall(self):
        rows=self.rows[self.index:];self.index=len(self.rows);return rows


class StagedDatabase:
    MAX_SNAPSHOT_BYTES=32*1024*1024
    MAX_IMAGE_BYTES=16*1024*1024
    def __init__(self, store):
        self.store, self.lock = store, RLock()
        self.db=sqlite3.connect(':memory:',check_same_thread=False)
        self.db.row_factory=sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        try:
            with store.connection() as source:
                page_size=source.execute('PRAGMA page_size').fetchone()[0]
                if source.execute('PRAGMA page_count').fetchone()[0]*page_size>self.MAX_SNAPSHOT_BYTES:
                    raise SnapshotLimitError('Database exceeds bounded staging; no model request was run')
                deadline=time.monotonic()+2
                def progress(_status,_remaining,total):
                    if total*page_size>self.MAX_SNAPSHOT_BYTES or time.monotonic()>deadline:
                        raise SnapshotLimitError('Database snapshot exceeded staging budget')
                source.backup(self.db,pages=128,progress=progress)
        except BaseException:
            self.db.close();raise
        self.journal=[];self.images={};self.effects=[];self.closed=False
        self.committed=False;self.finalization_errors=[];self.publish_id=uuid.uuid4().hex
        self.durable_effects={};self.durable_finalization_errors=[]

    def defer_durable(self,key,callback):
        with self.lock:self.durable_effects[key]=callback

    def execute(self, sql, parameters=()):
        with self.lock:
            cursor=self.db.execute(sql,parameters)
            rows=cursor.fetchall() if cursor.description else []
            expected=[tuple(row) for row in rows] if cursor.description else None
            self.journal.append((sql,tuple(parameters),expected,cursor.rowcount))
            return BufferedCursor(rows,cursor)

    def executemany(self, sql, parameters):
        result=None
        for values in parameters:result=self.execute(sql,values)
        return result

    @contextmanager
    def connection(self):
        with self.lock:yield self

    def stage_image(self,path,content):
        path=Path(path)
        if path.exists() or path in self.images:raise FileExistsError(path)
        if len(content)+sum(map(len,self.images.values()))>self.MAX_IMAGE_BYTES:
            raise SnapshotLimitError('Staged images exceed bounded request')
        self.images[path]=bytes(content)
        return BytesIO(content)

    def _commit(self,db):
        db.commit()

    def publish(self):
        with self.lock:return self._publish()

    def _publish(self):
        """One SQLite transaction; compare reads in exact order before commit."""
        if self.committed:return self
        created=[]
        with self.store.lock:
            db=sqlite3.connect(self.store.path,timeout=20)
            db.execute('PRAGMA foreign_keys=ON')
            try:
                db.execute('BEGIN IMMEDIATE')
                db.execute('CREATE TABLE IF NOT EXISTS verified_request_commits (id TEXT PRIMARY KEY)')
                for sql,parameters,expected,expected_count in self.journal:
                    cursor=db.execute(sql,parameters)
                    if expected is not None and [tuple(row) for row in cursor.fetchall()]!=expected:
                        raise StaleTransaction('Record changed before the model result committed')
                    if expected is None and cursor.rowcount!=expected_count:
                        raise StaleTransaction('Write target changed before commit')
                for path,content in self.images.items():
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.open('xb') as stream:
                        created.append(path);stream.write(content)
                db.execute('INSERT INTO verified_request_commits VALUES(?)',(self.publish_id,))
                self._commit(db)
                self.committed=True
            except BaseException as exc:
                # The same atomic receipt distinguishes a failed COMMIT from a
                # successful COMMIT whose acknowledgement/finalizer failed.
                try:
                    if db.in_transaction:db.rollback()
                    self.committed=bool(db.execute('SELECT id FROM verified_request_commits WHERE id=?',
                                                  (self.publish_id,)).fetchone())
                except sqlite3.OperationalError as probe_error:
                    if 'no such table' in str(probe_error):self.committed=False
                    else:raise CommitOutcomeUnknown('SQL outcome unknown; preserve staged photos and inspect record') from exc
                except sqlite3.Error:
                    raise CommitOutcomeUnknown('SQL outcome unknown; preserve staged photos and inspect record') from exc
                if not self.committed:
                    for path in created:path.unlink(missing_ok=True)
                    raise
                self.finalization_errors.append(('commit_acknowledgement',type(exc).__name__))
            finally:db.close()
        # Collection predictions/recovery run only after SQL commit, under the
        # caller's existing model commit gate. Failure is recoverable, never a
        # reason to delete a committed photograph or pretend SQL rolled back.
        for callback in self.durable_effects.values():
            try:callback()
            except Exception as exc:self.durable_finalization_errors.append(type(exc).__name__)
        # Effects are explicitly non-transactional, unverified in-memory
        # feedback. Never compensate committed SQL/photos or retry callbacks
        # that may have performed their effect before throwing.
        for callback in self.effects:
            try:callback()
            except Exception as exc:self.finalization_errors.append(('feedback',type(exc).__name__))
        try:
            with self.store.connection() as db:
                db.execute('DELETE FROM verified_request_commits WHERE id=?',(self.publish_id,))
        except Exception as exc:self.finalization_errors.append(('receipt_cleanup',type(exc).__name__))
        return self

    def close(self):
        with self.lock:
            if not self.closed:
                self.db.close();self.images.clear();self.effects.clear();self.durable_effects.clear();self.closed=True

    @contextmanager
    def context(self):
        token=CURRENT.set(self)
        try:yield self
        finally:CURRENT.reset(token)


def for_store(path):
    current=CURRENT.get()
    return current if current is not None and Path(path)==current.store.path else None


def image_input(path,content):
    current=CURRENT.get()
    if current is not None:return current.stage_image(path,content)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(content)
    return path
