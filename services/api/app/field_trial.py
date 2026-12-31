"""Explicit team-trial policy and a private append-only collection database.

This is independent from owner-local-trial. It never changes package metadata,
opens registration, grants administrator rights or promotes collected data.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import time
from urllib.parse import urlsplit

from fastapi import HTTPException

ACTIVE = ContextVar("agrivision_field_trial", default=None)
CONSENT_VERSION = "field-trial-retention-v1"
NOTICE = "内部实地测试参考，非确诊。原图、预测及独立纠错仅限授权人员留存复核，不自动入训。"
_HASH = re.compile(r"pbkdf2_sha256:600000:[0-9a-f]{32}:[0-9a-f]{64}")
_ID = re.compile(r"[a-zA-Z0-9_-]{3,80}")


def no_links(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("Field trial paths must be absolute")
    for value in (path, *path.parents):
        if value.exists() or value.is_symlink():
            info = value.lstat()
            if value.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError("Field trial paths cannot contain links or reparse points")
    return path


def active(settings=None):
    value = ACTIVE.get()
    return value if value and (settings is None or value.settings is settings
                              or getattr(value, 'source_settings', None) is settings
                              or any(settings is item for item in getattr(value,'bound_settings',lambda:())())) else None


class FieldTrial:
    def __init__(self, settings):
        self.settings = settings
        self.enabled = settings.field_trial_enabled is True
        self.database = None
        if not self.enabled:
            return
        if settings.allow_owner_local_trial or settings.allow_experimental_leaf_gate:
            raise ValueError("Team trial is separate from legacy loopback trial and selective-leaf opt-in")
        root = no_links(settings.runtime)
        models = no_links(settings.models)
        web = (settings.root / "apps/client/dist").resolve()
        if root.resolve().is_relative_to(web) or root == models or root.is_relative_to(models) or models.is_relative_to(root):
            raise ValueError("Team trial runtime must be private and separate from models/static resources")
        if not settings.field_trial_hosts:
            raise ValueError("Explicit team-trial host allowlist required")
        for host in settings.field_trial_hosts:
            if not re.fullmatch(r"[a-z0-9.-]+|::1", host) or host.startswith('.'):
                raise ValueError("Team-trial hosts must be exact hostnames, without scheme or port")
        self.accounts()  # Validate supplied authority before creating a collection database.
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.database = root / "field-trial.sqlite3"
        no_links(self.database)
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS trial_sessions (
                    digest TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                    authority TEXT NOT NULL, expires REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trial_originals (
                    owner TEXT NOT NULL, case_id TEXT NOT NULL, image_id TEXT NOT NULL,
                    relative_path TEXT NOT NULL, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL,
                    consent_version TEXT NOT NULL, consented_at TEXT NOT NULL,
                    PRIMARY KEY(owner,case_id,image_id)
                );
                CREATE TABLE IF NOT EXISTS trial_feedback (
                    owner TEXT NOT NULL, case_id TEXT NOT NULL, image_id TEXT NOT NULL,
                    revision INTEGER NOT NULL, submission_id TEXT NOT NULL,
                    prediction_request_id TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(owner,case_id,image_id,revision),
                    UNIQUE(owner,submission_id)
                );
                CREATE TABLE IF NOT EXISTS trial_predictions (
                    owner TEXT NOT NULL, case_id TEXT NOT NULL, image_id TEXT NOT NULL,
                    request_id TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(owner,case_id,image_id,request_id)
                );
                CREATE TABLE IF NOT EXISTS trial_retention_journal (
                    owner TEXT NOT NULL, case_id TEXT NOT NULL, image_id TEXT NOT NULL,
                    relative_path TEXT NOT NULL, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL,
                    state TEXT NOT NULL, updated_at TEXT NOT NULL, error TEXT,
                    PRIMARY KEY(owner,case_id,image_id)
                );
            """)
        if os.name != 'nt':
            self.database.chmod(stat.S_IRUSR | stat.S_IWUSR)

    @contextmanager
    def connection(self):
        no_links(self.database)
        db = sqlite3.connect(self.database, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def accounts(self):
        path = self.settings.field_trial_accounts_file
        if path is None:
            return []
        path = no_links(path)
        if not path.is_file() or not 0 < path.stat().st_size <= 65536:
            raise ValueError("Invalid private tester-account authority")
        values = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(values, dict) or set(values) != {'schema_version', 'accounts'}
                or type(values.get('schema_version')) is not int or values['schema_version'] != 1
                or not isinstance(values.get('accounts'), list) or len(values['accounts']) > 100):
            raise ValueError("Invalid private tester-account schema")
        accounts = values['accounts']
        ids, names = set(), set()
        for item in accounts:
            if (not isinstance(item, dict) or set(item) != {'id','username','name','password_hash','enabled'}
                    or not isinstance(item['id'],str) or not _ID.fullmatch(item['id'])
                    or not isinstance(item['username'],str) or not re.fullmatch(r'[a-z][a-z0-9_-]{2,23}',item['username'])
                    or item['username']=='admin' or item['id']=='dev-admin'
                    or item['id'] in ids or item['username'] in names
                    or not isinstance(item['name'],str) or not 1 <= len(item['name']) <= 40
                    or not isinstance(item['password_hash'],str) or not _HASH.fullmatch(item['password_hash'])
                    or type(item['enabled']) is not bool):
                raise ValueError("Invalid or duplicated private tester account")
            ids.add(item['id']); names.add(item['username'])
        return accounts

    def authorized_id(self, user_id):
        if not self.enabled:
            return False
        try:
            return (user_id in self.settings.field_trial_tester_ids
                    or any(a['id']==user_id and a['enabled'] for a in self.accounts()))
        except (OSError, ValueError, TypeError):
            return False

    def authorized(self, user):
        return bool(user and self.authorized_id(user.get('id')))

    def login(self, username, password, remember, verifier):
        try:
            account = next((a for a in self.accounts() if a['username']==username.strip().lower()),None)
        except (OSError, ValueError, TypeError):
            raise RuntimeError("测试员登录配置暂不可用") from None
        if account is None:
            return None
        if not account['enabled'] or not verifier(account['password_hash'], password):
            raise ValueError("账号或密码不正确，请重新输入")
        token = secrets.token_urlsafe(40)
        expiry = time.time() + (7*86400 if remember else 8*3600)
        authority = hashlib.sha256(json.dumps(account,sort_keys=True).encode()).hexdigest()
        with self.connection() as db:
            db.execute("DELETE FROM trial_sessions WHERE expires<=?",(time.time(),))
            db.execute("INSERT INTO trial_sessions VALUES(?,?,?,?)",(hashlib.sha256(token.encode()).hexdigest(),account['id'],authority,expiry))
        return {'user':self.public(account),'access_token':token,'expires_at':expiry,'account_provider':'field-trial'}

    @staticmethod
    def public(account):
        return {k:account[k] for k in ['id','username','name']} | {'role':'tester'}

    def verify(self, digest):
        if not self.enabled:
            return None
        try:
            with self.connection() as db:
                row=db.execute("SELECT * FROM trial_sessions WHERE digest=? AND expires>?",(digest,time.time())).fetchone()
            if row:
                for account in self.accounts():
                    signature=hashlib.sha256(json.dumps(account,sort_keys=True).encode()).hexdigest()
                    if account['id']==row['user_id'] and account['enabled'] and signature==row['authority']:
                        return self.public(account)
        except (OSError, ValueError, TypeError, sqlite3.Error):
            return None
        return None

    def logout(self, digest):
        with self.connection() as db:
            db.execute("DELETE FROM trial_sessions WHERE digest=?",(digest,))

    def host_allowed(self, request):
        hosts=request.headers.getlist('host')
        if len(hosts)!=1:
            return False
        try:
            host=urlsplit('//'+hosts[0])
            if (host.hostname not in self.settings.field_trial_hosts or host.username or host.password
                    or host.path or host.query or host.fragment):
                return False
        except (ValueError, AttributeError):
            return False
        try:
            peer=ipaddress.ip_address(request.client.host).is_loopback
        except (ValueError, AttributeError):
            peer=False
        forwarded=any(k=='forwarded' or k.startswith('x-forwarded-') for k in request.headers)
        if forwarded:
            return (self.settings.field_trial_trust_loopback_proxy is True and peer
                    and request.headers.getlist('x-forwarded-proto')==['https']
                    and 'forwarded' not in request.headers)
        return request.url.scheme=='https' or (peer and host.hostname in {'127.0.0.1','localhost','::1'})

    @contextmanager
    def context(self):
        token=ACTIVE.set(self)
        try:
            yield
        finally:
            ACTIVE.reset(token)

    def require(self, request):
        if not self.authorized(getattr(request.state, 'viewer', None)):
            raise HTTPException(403,"此功能仅限获准实地测试员")

    def retain_original(self, owner, case_id, image_id, content):
        if not re.fullmatch(r'[0-9a-f]{32}',case_id) or not re.fullmatch(r'[0-9a-f]{32}',image_id):
            raise ValueError("Invalid original image identity")
        relative=f'originals/{case_id}/{image_id}.bin'
        path=no_links(self.settings.runtime/relative)
        timestamp=datetime.now(UTC).isoformat()
        digest=hashlib.sha256(content).hexdigest()
        # Reserve a durable, private recovery index BEFORE a filesystem side effect.
        # Failed/cancelled uploads keep their original bytes in managed quarantine.
        with self.connection() as db:
            db.execute('INSERT INTO trial_retention_journal VALUES(?,?,?,?,?,?,?,?,?)',
                (owner,case_id,image_id,relative,digest,len(content),'reserved',timestamp,None))
        path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        try:
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
            with os.fdopen(fd,'wb') as f:
                f.write(content);f.flush();os.fsync(f.fileno())
            with self.connection() as db:
                db.execute("INSERT INTO trial_originals VALUES(?,?,?,?,?,?,?,?)",(owner,case_id,image_id,relative,digest,len(content),CONSENT_VERSION,timestamp))
                db.execute("UPDATE trial_retention_journal SET state='indexed' WHERE owner=? AND case_id=? AND image_id=?",(owner,case_id,image_id))
        except BaseException:
            # The reserved row remains even if this status update is unavailable.
            # Never mask the original failure or delete a retained user original.
            try:
                with self.connection() as db:
                    db.execute("UPDATE trial_retention_journal SET state='quarantined',error='retention_failed' WHERE owner=? AND case_id=? AND image_id=?",(owner,case_id,image_id))
            except Exception:
                pass
            raise
        return {'version':CONSENT_VERSION,'consented_at':timestamp,'retained':True}

    def reconcile_retention(self, store, *, owner=None, include_quarantined=False):
        """Recover indexed originals after a failed request/startup, without deleting bytes."""
        if not self.enabled:
            return
        from .request_transaction import CURRENT as transaction_current
        staged=transaction_current.get()
        if staged is not None and not staged.committed:
            def reconcile_committed():
                with self.context():self.reconcile_retention(store,owner=owner,include_quarantined=include_quarantined)
            staged.defer_durable(('retention',str(self.database),owner),reconcile_committed)
            return
        with self.connection() as db:
            query="SELECT * FROM trial_retention_journal WHERE state IN ('reserved','indexed'"+(",'quarantined')" if include_quarantined else ')')
            rows=db.execute(query+(' AND owner=?' if owner else ''),
                            (owner,) if owner else ()).fetchall()
        for row in rows:
            durable=getattr(store,'persistent',store)
            case=durable.get(row['owner'],row['case_id'])
            linked=bool(case and any(i.get('id')==row['image_id'] for i in case.get('images',[])))
            original=self.original(row['owner'],row['case_id'],row['image_id'])
            path=no_links(self.settings.runtime/row['relative_path'])
            valid=False
            if linked and original and path.is_file() and path.stat().st_size==row['bytes']:
                with path.open('rb') as stream:
                    valid=hashlib.file_digest(stream,'sha256').hexdigest()==row['sha256']
            if linked and original and valid:
                with self.context():
                    self.save_predictions(row['owner'],case)
                state,error='linked',None
            else:
                state,error='quarantined',('case_not_committed' if not linked else 'retention_index_or_bytes_unavailable')
            with self.connection() as db:
                db.execute('UPDATE trial_retention_journal SET state=?,error=?,updated_at=? WHERE owner=? AND case_id=? AND image_id=?',
                    (state,error,datetime.now(UTC).isoformat(),row['owner'],row['case_id'],row['image_id']))

    def save_predictions(self, owner, case):
        if not self.enabled or active(self.settings) is not self:
            return
        from .request_transaction import CURRENT as transaction_current
        staged=transaction_current.get()
        if staged is not None and not staged.committed:
            from copy import deepcopy
            snapshot=deepcopy(case)
            def save_committed():
                with self.context():self.save_predictions(owner,snapshot)
            staged.defer_durable(('predictions',str(self.database),owner,case['id']),save_committed)
            return
        with self.connection() as db:
            for version in case.get('versions', []):
                image_id, request_id = version.get('image_id'), version.get('request_id')
                if not request_id or not db.execute(
                    'SELECT 1 FROM trial_originals WHERE owner=? AND case_id=? AND image_id=?',
                    (owner, case['id'], image_id),
                ).fetchone():
                    continue
                # The model result remains immutable. Corrections live in their
                # own revisions and are never written back into a prediction.
                payload = dict(version, experimental=True, field_verified=False)
                db.execute('INSERT OR IGNORE INTO trial_predictions VALUES(?,?,?,?,?)',
                           (owner, case['id'], image_id, request_id,
                            json.dumps(payload, ensure_ascii=False, allow_nan=False)))

    def original_is_retained(self, owner, case_id, image_id):
        """Report durable indexed retention, never infer consent from a thumbnail."""
        if not self.enabled:
            return False
        row = self.original(owner, case_id, image_id)
        if not row:
            return False
        try:
            path = no_links(self.settings.runtime / row['relative_path'])
            if not path.is_file() or path.stat().st_size != row['bytes']:
                return False
            with path.open('rb') as stream:
                return hashlib.file_digest(stream, 'sha256').hexdigest() == row['sha256']
        except (OSError, ValueError):
            return False

    def result_original_is_retained(self, owner, case):
        version = next((item for item in reversed(case.get('versions', []))
                        if item.get('request_id') == case.get('request_id')), None)
        return bool(version and self.original_is_retained(owner, case['id'], version['image_id']))

    def original(self, owner, case_id, image_id):
        with self.connection() as db:
            row = db.execute('SELECT * FROM trial_originals WHERE owner=? AND case_id=? AND image_id=?',
                             (owner, case_id, image_id)).fetchone()
        return dict(row) if row else None

    def feedback(self, owner, case_id, image_id):
        with self.connection() as db:
            row = db.execute('SELECT payload FROM trial_feedback WHERE owner=? AND case_id=? AND image_id=? '
                             'ORDER BY revision DESC LIMIT 1', (owner, case_id, image_id)).fetchone()
        return json.loads(row['payload']) if row else None

    def save_feedback(self, owner, case_id, image_id, body, prediction):
        values = body.model_dump()
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            previous = db.execute('SELECT payload FROM trial_feedback WHERE owner=? AND submission_id=?',
                                  (owner, body.submission_id)).fetchone()
            if previous:
                result = json.loads(previous['payload'])
                if result['case_id'] != case_id or result['image_id'] != image_id or result['input'] != values:
                    raise HTTPException(409, '重复提交标识与原内容不一致')
                return result
            row = db.execute('SELECT MAX(revision) AS revision FROM trial_feedback '
                             'WHERE owner=? AND case_id=? AND image_id=?', (owner, case_id, image_id)).fetchone()
            revision = row['revision'] or 0
            if body.expected_revision != revision:
                raise HTTPException(409, '纠错已更新，请重新读取后再修改')
            result = {'case_id': case_id, 'image_id': image_id, 'revision': revision + 1,
                      'input': values, 'prediction': prediction,
                      'experimental': True, 'field_verified': False,
                      'training_allowed': False, 'saved_at': datetime.now(UTC).isoformat()}
            db.execute('INSERT INTO trial_feedback VALUES(?,?,?,?,?,?,?)',
                       (owner, case_id, image_id, revision + 1, body.submission_id,
                        body.expected_request_id, json.dumps(result, ensure_ascii=False, allow_nan=False)))
        return result

    def export(self, owner, case_id):
        # Private owner-only route; originals are not served or linked by this
        # response. The relative identifiers support an operator's offline export.
        with self.connection() as db:
            originals = [dict(row) for row in db.execute(
                'SELECT * FROM trial_originals WHERE owner=? AND case_id=?', (owner, case_id))]
            predictions = [json.loads(row['payload']) for row in db.execute(
                'SELECT payload FROM trial_predictions WHERE owner=? AND case_id=?', (owner, case_id))]
            corrections = [json.loads(row['payload']) for row in db.execute(
                'SELECT payload FROM trial_feedback WHERE owner=? AND case_id=? ORDER BY revision', (owner, case_id))]
        for original in originals:
            original.pop('owner', None)
        return {'originals': originals, 'predictions': predictions, 'corrections': corrections,
                'experimental': True, 'field_verified': False, 'training_allowed': False}

    def erase_image(self, owner, case_id, image_id):
        original = self.original(owner, case_id, image_id)
        if not original:
            return
        with self.connection() as db:
            for table in ('trial_originals', 'trial_predictions', 'trial_feedback'):
                db.execute(f'DELETE FROM {table} WHERE owner=? AND case_id=? AND image_id=?',
                           (owner, case_id, image_id))
        no_links(self.settings.runtime / original['relative_path']).unlink(missing_ok=True)
