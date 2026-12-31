"""Gateway-only metadata adapters and remote request publication fence."""
import asyncio
from contextlib import nullcontext
import hashlib
import json
import re
import sqlite3
from threading import RLock

from starlette.responses import JSONResponse, Response

from .crops import CROP_NAMES
from .inference_contract import InferenceUnavailable
from .request_transaction import StagedDatabase, StaleTransaction, SnapshotLimitError, CommitOutcomeUnknown


class RemoteModelRegistry:
    def __init__(self, client):
        self.client = client

    def status(self):
        try:
            value = self.client.health()
        except InferenceUnavailable:
            value = {'models': []}
        rows = {row['crop']: row for row in value['models']}
        return [{key: row.get(key) for key in ('crop', 'name', 'ready', 'classes', 'labels',
                                               'label_names', 'version', 'experimental')}
                if (row := rows.get(crop)) else {'crop': crop, 'name': name, 'ready': False,
                    'classes': 0, 'labels': [], 'label_names': {}, 'version': None, 'experimental': False}
                for crop, name in CROP_NAMES.items()]

    def metadata(self, crop):
        caps = self.client.capabilities or {}
        row = next((m for m in caps.get('models', []) if m['crop'] == crop and m.get('ready')), None)
        return row.get('metadata') if row else None

    def unavailable_reason(self, crop):
        return 'expert_not_found' if self.metadata(crop) is None else 'expert_disabled'


class RemoteCropRecognizer:
    def __init__(self, client):
        self.client = client

    def status(self):
        return (self.client.capabilities or {}).get('crop_recognition',
            {'ready': False, 'labels': [], 'label_names': {}, 'version': None, 'experimental': False})

    def metadata(self):
        value = self.status()
        return value if value.get('ready') else None


class RemoteRequestBoundary:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        from .request_transaction import CURRENT
        token = CURRENT.set(None)
        try:
            await self.app(scope, receive, send)
        finally:
            CURRENT.reset(token)


class RemoteGatewayRuntime:
    """No model proof/weights here: fence authorization and SQL publication."""
    linux, enabled, reuse_observations = True, True, False

    def __init__(self, app, settings, client):
        self.app, self.settings, self.client = app, settings, client
        self.lock = RLock()
        self.gate = asyncio.Lock()
        self.closed = False
        self.initial_authority = client.authority_identity()
        with app.state.store.persistent.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS inference_submissions ('
                       'binding TEXT PRIMARY KEY, state TEXT NOT NULL, case_id TEXT)')
        original_logout = app.state.auth.logout
        def ordered_logout(token):
            with self.lock:
                return original_logout(token)
        app.state.auth.logout = ordered_logout
        app.add_middleware(RemoteRequestBoundary)

    def observation_scope(self, *_):
        return nullcontext()

    def _session(self, request):
        bearer = request.headers.get('authorization', '')
        token = bearer[7:] if bearer.startswith('Bearer ') else ''
        viewer = self.app.state.auth.verify(token) if token else None
        if viewer is None:
            return None
        policy = self.app.state.field_trial
        if policy.enabled and not policy.authorized(viewer):
            return None
        return viewer, hashlib.sha256(token.encode()).hexdigest()

    async def dispatch(self, request, call_next):
        inference = request.method == 'POST' and (request.url.path == '/api/crop-recognition'
            or re.fullmatch(r'/api/cases(?:/[^/]+/(?:images(?:/[^/]+/(?:crop|retry))?|retry))?', request.url.path))
        if not inference:
            return await call_next(request)
        if self.gate.locked():
            return JSONResponse({'detail': {'code': 'inference_busy', 'retryable': True}}, status_code=429)
        async with self.gate:
            session = self._session(request)
            if session is None:
                return JSONResponse({'detail': '登录已过期，请重新登录'}, status_code=401)
            key = request.headers.get('idempotency-key', '')
            if re.fullmatch(r'[A-Za-z0-9_-]{16,80}', key) is None:
                return JSONResponse({'detail': {'code': 'inference_request_id_required',
                    'message': '请为本次识别提供独立请求标识后重试'}}, status_code=400)
            binding = hashlib.sha256(json.dumps([session[0]['id'], request.method, request.url.path, key]).encode()).hexdigest()
            with self.app.state.store.persistent.connection() as db:
                previous = db.execute('SELECT state,case_id FROM inference_submissions WHERE binding=?', (binding,)).fetchone()
                if previous is not None:
                    return JSONResponse({'detail': {'code': 'inference_request_consumed',
                        'message': '该识别请求已处理或结果待核，请查看原记录，不要重复上传',
                        'case_id': previous[1], 'retryable': False}}, status_code=409)
                db.execute('INSERT INTO inference_submissions VALUES(?,?,NULL)', (binding, 'started'))
            transaction = None
            try:
                if self.closed or self.client.authority_identity() != self.initial_authority:
                    raise InferenceUnavailable('authority_changed')
                # Capability discovery transfers no picture and grants no user role.
                await asyncio.to_thread(self.client.health)
                transaction = StagedDatabase(self.app.state.store.persistent)
                with transaction.context():
                    response = await call_next(request)
                    chunks, length = [], 0
                    async for chunk in response.body_iterator:
                        length += len(chunk)
                        if length > 8 * 1024 * 1024:
                            raise InferenceUnavailable('invalid_response')
                        chunks.append(chunk)
                    content = b''.join(chunks)
                    payload = json.loads(content) if response.status_code < 400 else None
                    if payload is not None:
                        transaction.execute('UPDATE inference_submissions SET state=?,case_id=? WHERE binding=?',
                                            ('completed', payload.get('id'), binding))
                if response.status_code < 400:
                    with self.lock:
                        current = self._session(request)
                        if current is None:
                            return JSONResponse({'detail': '登录已失效，本次结果未提交'}, status_code=401)
                        if current != session:
                            return JSONResponse({'detail': '授权已变化，本次结果未提交'}, status_code=409)
                        if self.closed or self.client.authority_identity() != self.initial_authority:
                            raise InferenceUnavailable('authority_changed')
                        transaction.publish()
                        if transaction.durable_finalization_errors:
                            return JSONResponse({'detail': {'code': 'inference_archive_pending',
                                'case_id': payload.get('id'), 'case_persisted': True,
                                'message': '病例已保存，留存归档待核对，请勿重复上传'}}, status_code=503)
                        failure = payload.get('inference_error')
                        if failure is not None:
                            # A retained original exists only with explicit consent
                            # and a successfully finalized collection reservation.
                            failure['image_persisted'] = self.app.state.field_trial.result_original_is_retained(
                                'u_' + session[0]['id'], payload)
                            failure['case_persisted'] = True
                            payload['title'] = ('推理服务暂不可用，原图已保留，请稍后重试'
                                if failure['image_persisted'] else '推理服务暂不可用，记录已保存，请稍后重试')
                            content = json.dumps(payload, ensure_ascii=False).encode()
                headers = {k: v for k, v in response.headers.items() if k.lower() not in {'content-length', 'content-type'}}
                return Response(content, status_code=response.status_code, headers=headers, media_type='application/json')
            except InferenceUnavailable as error:
                return JSONResponse({'detail': error.detail(image_persisted=False)}, status_code=503)
            except (SnapshotLimitError, StaleTransaction, CommitOutcomeUnknown, sqlite3.Error, OSError, ValueError):
                return JSONResponse({'detail': {'code': 'inference_commit_unconfirmed', 'retryable': False,
                    'image_persisted': False, 'message': '本次提交未能确认，请先查看记录后重试'}}, status_code=503)
            finally:
                if transaction is not None:
                    transaction.close()
                policy = self.app.state.field_trial
                try:
                    with policy.context():
                        policy.reconcile_retention(self.app.state.store, owner='u_' + session[0]['id'])
                except (OSError, ValueError, sqlite3.Error):
                    # Durable retention reservations remain recoverable. Cleanup
                    # must not turn a committed response into a blind retry.
                    pass

    def close(self):
        with self.lock:
            self.closed = True
        self.client.close()
