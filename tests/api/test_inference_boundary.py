"""Synthetic contract tests: no production endpoint, model, identity or photo."""
from dataclasses import replace
from io import BytesIO
import hashlib
import json
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.inference_client import RemoteInferenceClient, LocalInferenceClient, request_for
from app.inference_contract import InferenceRequest, InferenceResponse, InferenceUnavailable, score_rows
from app.inference_node import create_inference_app


REVISION = 'a' * 64
MODEL_SHA = 'b' * 64


def picture():
    stream = BytesIO()
    Image.fromarray(np.random.default_rng(9).integers(30, 220, (360, 440, 3), dtype=np.uint8)).save(stream, 'JPEG')
    return stream.getvalue()


def settings(tmp_path):
    token = tmp_path / 'service-token'
    token.write_text('synthetic-' + 'x' * 48)
    token.chmod(0o600)
    return Settings(root=tmp_path, runtime=tmp_path / 'runtime', models=tmp_path / 'models',
        inference_mode='remote', inference_remote_enabled=True,
        inference_endpoint='https://inference.test', inference_allowed_hosts=('inference.test',),
        inference_revision=REVISION, inference_token_file=token)


def capabilities():
    model = {'crop': 'wheat', 'name': '小麦', 'ready': True, 'classes': 2,
        'labels': ['healthy', 'wheat_rust'], 'label_names': {'healthy': '健康参考', 'wheat_rust': '锈病参考'},
        'version': 'synthetic-v1', 'sha256': MODEL_SHA, 'experimental': True,
        'metadata': {'task': 'disease_classification', 'organ': 'leaf', 'version': 'synthetic-v1'}}
    return {'schema_version': '1', 'node_revision': REVISION, 'models': [model], 'leaf_declaration_allowed': True,
        'crop_recognition': {'ready': True, 'version': 'crop-v1', 'sha256': 'c' * 64}}


def prediction():
    return {'status': 'identified', 'title': '仅供参考', 'disease_id': 'wheat_rust',
        'candidates': [{'id': 'wheat_rust', 'name': '锈病参考', 'score': .8}],
        'model_version': 'synthetic-v1', 'expert_called': True,
        'routing': {'crop_id': 'wheat', 'crop_name': '小麦', 'crop_source': 'user_confirmed',
            'organ': 'leaf', 'organ_source': 'model', 'organ_status': 'recognized',
            'decision': 'route_ready', 'stop_reason': None}, 'experimental': True, 'field_verified': False}


def response_for(body, **updates):
    result = prediction()
    return InferenceResponse(request_id=body.request_id, image_sha256=body.image_sha256,
        request_binding=body.binding(), node_revision=REVISION, prediction=result,
        top3=score_rows(result), accepted=True, model_version='synthetic-v1',
        model_sha256=MODEL_SHA, node_latency_ms=1).model_copy(update=updates).model_dump()


def test_request_has_no_user_case_notes_or_vlm_fields():
    body = request_for(picture(), crop_hint='wheat')
    assert body.image_bytes() == picture()
    with pytest.raises(ValueError):
        InferenceRequest.model_validate({**body.model_dump(), 'case_id': 'not-transferred'})
    with pytest.raises(ValueError):
        body.model_copy(update={'image_sha256': '0' * 64}).image_bytes()
    assert body.binding() != body.model_copy(update={'leaf_confirmed': True}).binding()
    assert LocalInferenceClient(type('Engine', (), {'predict': lambda _, item: item.binding()})()).predict(body) == body.binding()


def test_remote_exact_binding_and_honest_nullable_scores(tmp_path):
    seen = []
    def transport(request):
        seen.append(request)
        if request.method == 'GET':
            return httpx.Response(200, json=capabilities())
        body = InferenceRequest.model_validate(json.loads(request.content))
        assert set(json.loads(request.content)) == set(InferenceRequest.model_fields)
        return httpx.Response(200, json=response_for(body))
    client = RemoteInferenceClient(settings(tmp_path), transport=httpx.MockTransport(transport))
    body = request_for(picture())
    assert client.predict(body)['candidates'] == prediction()['candidates']
    assert all(v.url.host == 'inference.test' for v in seen)
    wire = response_for(body)
    assert wire['top3'][0]['raw_score'] is None and wire['top3'][0]['calibrated_score'] is None
    assert wire['top3'][0]['score_semantics'] == 'model_score_not_diagnosis_probability'
    assert set(seen[-1].headers) >= {'authorization'}
    client.close()


@pytest.mark.parametrize('fault', ['request_id', 'image_sha256', 'model_sha256', 'request_binding', 'accepted', 'late', 'private_fields'])
def test_remote_bad_or_late_result_rejected_without_fallback(tmp_path, fault):
    wall = [time.time()]
    count = []
    def transport(request):
        count.append(request.method)
        if request.method == 'GET':
            return httpx.Response(200, json=capabilities())
        body = InferenceRequest.model_validate(json.loads(request.content))
        result = response_for(body)
        if fault == 'accepted': result['accepted'] = False
        elif fault == 'late': wall[0] += 120
        elif fault == 'private_fields': result['prediction']['images'] = []
        else: result[fault] = '0' * (32 if fault == 'request_id' else 64)
        return httpx.Response(200, json=result)
    client = RemoteInferenceClient(settings(tmp_path), transport=httpx.MockTransport(transport), wall=lambda: wall[0])
    with pytest.raises(InferenceUnavailable): client.predict(request_for(picture()))
    with pytest.raises(InferenceUnavailable, match='unavailable'): client.health()
    assert count == ['GET', 'POST']


@pytest.mark.parametrize('fault', ['timeout', '503', 'redirect', 'invalid_json', 'oversize'])
def test_transport_circuit_no_retry_or_other_provider(tmp_path, fault):
    calls = []
    def transport(request):
        calls.append(request.url)
        if fault == 'timeout': raise httpx.ReadTimeout('synthetic', request=request)
        if fault == '503': return httpx.Response(503, text='do not expose internal details')
        if fault == 'redirect': return httpx.Response(302, headers={'location': 'https://other.test'})
        return httpx.Response(200, content=b'x' * (1024 * 1024 + 1) if fault == 'oversize' else b'not json')
    client = RemoteInferenceClient(settings(tmp_path), transport=httpx.MockTransport(transport))
    for _ in range(2):
        with pytest.raises(InferenceUnavailable): client.health()
    assert len(calls) == 1


@pytest.mark.parametrize('change', [{'inference_remote_enabled': False}, {'inference_endpoint': 'http://inference.test'},
    {'inference_allowed_hosts': ()}, {'inference_endpoint': 'https://inference.test/path'}, {'inference_revision': ''}])
def test_remote_requires_explicit_secure_target(tmp_path, change):
    with pytest.raises(ValueError): RemoteInferenceClient(replace(settings(tmp_path), **change))


def test_token_rotation_revokes_node_and_client(tmp_path):
    config = settings(tmp_path)
    client = RemoteInferenceClient(config, transport=httpx.MockTransport(lambda _: httpx.Response(200, json=capabilities())))
    config.inference_token_file.write_text('changed-' + 'y' * 48)
    with pytest.raises(InferenceUnavailable): client.health()


class Engine:
    def __init__(self): self.calls = 0
    def health(self): return capabilities()
    def predict(self, body):
        self.calls += 1
        return prediction()


def test_node_tls_authority_duplicate_and_no_retention(tmp_path):
    config, engine = settings(tmp_path), Engine()
    app = create_inference_app(config, engine=engine)
    token = config.inference_token_file.read_text()
    body = request_for(picture(), expected_node_revision=REVISION)
    with TestClient(app, base_url='https://node.test') as client:
        assert client.get('/v1/inference/health').status_code == 401
        headers = {'Authorization': 'Bearer ' + token}
        assert client.get('/v1/inference/health', headers=headers).status_code == 200
        result = client.post('/v1/inference/predict', headers=headers, json=body.model_dump())
        assert result.status_code == 200, result.text
        assert result.json()['top3'][0]['calibrated_score'] is None
        assert client.post('/v1/inference/predict', headers=headers, json=body.model_dump()).status_code == 409
        assert engine.calls == 1
        assert not config.runtime.exists()
    with TestClient(app, base_url='http://node.test') as client:
        assert client.get('/v1/inference/health', headers=headers).status_code == 403


@pytest.mark.parametrize('fault,status', [('leaf', 403), ('image', 422), ('deadline', 504), ('revision', 409)])
def test_node_denies_before_forward(tmp_path, fault, status):
    config, engine = settings(tmp_path), Engine()
    body = request_for(picture(), expected_node_revision=REVISION)
    updates = {'leaf': {'leaf_confirmed': True}, 'image': {'image_sha256': '0' * 64},
        'deadline': {'deadline_unix_ms': 1}, 'revision': {'expected_node_revision': '0' * 64}}[fault]
    with TestClient(create_inference_app(config, engine=engine), base_url='https://node.test') as client:
        result = client.post('/v1/inference/predict', json=body.model_copy(update=updates).model_dump(),
            headers={'Authorization': 'Bearer ' + config.inference_token_file.read_text()})
        assert result.status_code == status, result.text
        assert engine.calls == 0


def test_node_deployment_change_is_permanently_invalid_and_loaded_bytes_are_bound(tmp_path):
    from types import SimpleNamespace
    from app.inference_package_guard import NodePackagePins
    root = tmp_path / 'models'
    folder = root / 'wheat'
    folder.mkdir(parents=True)
    metadata, weights = b'{"version":"one"}', b'synthetic weights'
    (folder / 'metadata.json').write_bytes(metadata)
    (folder / 'weights.pt').write_bytes(weights)
    pins = NodePackagePins(root)
    valid = SimpleNamespace(directory=folder, identity=('legacy-full-sha',
        hashlib.sha256(metadata).hexdigest(), hashlib.sha256(weights).hexdigest()))
    pins.verify_read(valid)
    with pytest.raises(ValueError):
        pins.verify_read(SimpleNamespace(directory=folder, identity=('legacy-full-sha', '0' * 64, '1' * 64)))
    with pytest.raises(ValueError): pins.check()
    fresh = NodePackagePins(root)
    (folder / 'weights.pt').write_bytes(b'changed')
    with pytest.raises(ValueError): fresh.check()
    (folder / 'weights.pt').write_bytes(weights)
    with pytest.raises(ValueError): fresh.check()


def gateway(tmp_path, admin_hash, *, fail_prediction=False, before_prediction=None, **overrides):
    from app.application import create_app
    config = replace(settings(tmp_path), root=Path(__file__).resolve().parents[2], admin_password_hash=admin_hash, **overrides)
    seen = []
    def transport(request):
        seen.append(request)
        if request.method == 'GET': return httpx.Response(200, json=capabilities())
        if before_prediction: before_prediction()
        if fail_prediction: raise httpx.ReadTimeout('synthetic', request=request)
        body = InferenceRequest.model_validate(json.loads(request.content))
        return httpx.Response(200, json=response_for(body))
    rpc = RemoteInferenceClient(config, transport=httpx.MockTransport(transport))
    return create_app(config, inference_client=rpc), seen


def test_gateway_remote_auth_minimal_transfer_persist_reopen_and_duplicate(tmp_path, admin_hash, account_headers):
    app, seen = gateway(tmp_path, admin_hash)
    with TestClient(app) as client:
        assert client.post('/api/cases', files={'file': ('test.jpg', picture(), 'image/jpeg')}).status_code == 401
        assert seen == []
        owner = account_headers(client)
        headers = {**owner, 'Idempotency-Key': 'synthetic_intent_0001'}
        response = client.post('/api/cases', headers=headers, data={'crop': 'wheat'},
            files={'file': ('test.jpg', picture(), 'image/jpeg')})
        assert response.status_code == 201, response.text
        record = response.json()
        assert record['status'] == 'identified'
        loaded = client.get('/api/cases/' + record['id'], headers=owner).json()
        assert loaded['versions'] == record['versions']
        wire = json.loads(next(v.content for v in seen if v.method == 'POST'))
        assert not {'owner', 'case_id', 'token', 'notes', 'knowledge', 'vlm'} & set(wire)
        before = len(seen)
        duplicate = client.post('/api/cases', headers=headers, data={'crop': 'wheat'},
            files={'file': ('test.jpg', picture(), 'image/jpeg')})
        assert duplicate.status_code == 409 and len(seen) == before
        assert len(client.get('/api/cases', headers=owner).json()['items']) == 1


def test_gateway_logout_during_remote_request_does_not_commit(tmp_path, admin_hash, account_headers):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    started, release = Event(), Event()
    def hold():
        started.set()
        assert release.wait(5)
    app, _ = gateway(tmp_path, admin_hash, before_prediction=hold)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        owner = account_headers(client)
        work = pool.submit(client.post, '/api/cases', headers={**owner, 'Idempotency-Key': 'synthetic_late_0001'},
            data={'crop': 'wheat'}, files={'file': ('test.jpg', picture(), 'image/jpeg')})
        assert started.wait(5)
        assert client.post('/api/auth/logout', headers=owner).status_code == 204
        release.set()
        assert work.result(timeout=5).status_code == 401
        fresh = account_headers(client)
        assert client.get('/api/cases', headers=fresh).json()['items'] == []


def test_remote_admin_consent_and_feedback_preserve_original_prediction(tmp_path, admin_hash, account_headers):
    import uuid
    from app.field_trial import CONSENT_VERSION
    app, seen = gateway(tmp_path, admin_hash, admin_field_trial_enabled=True,
        admin_field_trial_admin_ids=('dev-admin',), admin_field_trial_hosts=('admin.test',), recognition_concurrency=1)
    with TestClient(app, base_url='https://admin.test') as client:
        owner = account_headers(client)
        headers = {**owner, 'Idempotency-Key': 'synthetic_admin_0001'}
        denied = client.post('/api/cases', headers=headers, files={'file': ('test.jpg', picture(), 'image/jpeg')})
        assert denied.status_code == 422
        assert not any(v.method == 'POST' for v in seen)
        response = client.post('/api/cases', headers={**owner, 'Idempotency-Key': 'synthetic_admin_0002'},
            files={'file': ('test.jpg', picture(), 'image/jpeg')}, data={'retention_consent': CONSENT_VERSION})
        assert response.status_code == 201, response.text
        record = response.json()
        image = record['images'][0]
        assert app.state.field_trial.original_is_retained('u_dev-admin', record['id'], image['id'])
        versions = record['versions']
        route = '/api/cases/' + record['id'] + '/images/' + image['id'] + '/feedback'
        body = {'submission_id': uuid.uuid4().hex, 'expected_revision': 0,
            'expected_request_id': versions[-1]['request_id'], 'retain_consent': True,
            'crop': 'wheat', 'diagnosis': 'uncertain', 'disease_id': None,
            'note': 'synthetic correction', 'withdrawn': False}
        saved = client.post(route, headers=owner, json=body)
        assert saved.status_code == 200, saved.text
        assert client.get(route, headers=owner).json()['feedback']['revision'] == 1
        withdrawal = {**body, 'submission_id': uuid.uuid4().hex, 'expected_revision': 1,
            'withdrawn': True, 'retain_consent': False, 'crop': None, 'note': ''}
        assert client.post(route, headers=owner, json=withdrawal).status_code == 200
        assert client.get('/api/cases/' + record['id'], headers=owner).json()['versions'] == versions
        assert app.state.field_trial.original_is_retained('u_dev-admin', record['id'], image['id'])
        assert client.get('/api/meta').json()['admin_field_trial']['authorized'] is False


def test_gateway_failure_keeps_record_without_claiming_original_consent(tmp_path, admin_hash, account_headers):
    app, _ = gateway(tmp_path, admin_hash, fail_prediction=True)
    with TestClient(app) as client:
        owner = account_headers(client)
        response = client.post('/api/cases', headers={**owner, 'Idempotency-Key': 'synthetic_intent_0002'},
            data={'crop': 'wheat'}, files={'file': ('test.jpg', picture(), 'image/jpeg')})
        assert response.status_code == 201, response.text
        record = response.json()
        assert record['status'] == 'model_error'
        assert record['inference_error']['image_persisted'] is False
        assert record['inference_error']['case_persisted'] is True
        assert '原图已保留' not in record['title']
        loaded = client.get('/api/cases/' + record['id'], headers=owner).json()
        assert loaded['inference_error']['image_persisted'] is False
        assert loaded['versions'] == record['versions']
