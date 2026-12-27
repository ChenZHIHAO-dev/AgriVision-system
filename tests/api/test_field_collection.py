"""Synthetic, CPU-light checks of the separate team collection boundary."""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import uuid

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app.application import create_app
from app.auth import hash_admin_password
from app.config import Settings
from app.field_trial import CONSENT_VERSION

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def trial(tmp_path, admin_hash):
    authority = tmp_path / 'accounts.json'
    accounts = [{'id': 'tester-one', 'username': 'tester1', 'name': '合成测试员',
                 'enabled': True, 'password_hash': hash_admin_password('synthetic-password')}]
    authority.write_text(json.dumps({'schema_version': 1, 'accounts': accounts}), encoding='utf-8')
    settings = Settings(root=ROOT, runtime=tmp_path / 'runtime', models=tmp_path / 'models',
                        serve_web=False, admin_password_hash=admin_hash,
                        field_trial_enabled=True, field_trial_accounts_file=authority,
                        field_trial_hosts=('trial.test',))
    app = create_app(settings)
    # No weights, inference, external requests, real photos or services.
    app.state.crop_recognizer.predict = lambda _: {'status': 'model_unavailable', 'candidates': [],
                                                  'model_version': None}
    with TestClient(app, base_url='https://trial.test') as client:
        response = client.post('/api/auth/login', json={'username': 'tester1', 'password': 'synthetic-password'})
        assert response.status_code == 200
        assert response.json()['user']['role'] == 'tester'
        headers = {'Authorization': 'Bearer ' + response.json()['access_token']}
        yield app, client, headers, settings, accounts


def picture():
    stream = BytesIO()
    Image.fromarray(np.random.default_rng(4).integers(30, 220, (260, 300, 3), dtype=np.uint8)).save(stream, 'PNG')
    return ('synthetic.png', stream.getvalue(), 'image/png')


def upload(client, headers):
    response = client.post('/api/cases', headers=headers, files={'file': picture()},
                           data={'retention_consent': CONSENT_VERSION})
    assert response.status_code == 201, response.text
    return response.json()


def payload(record):
    return {'submission_id': uuid.uuid4().hex, 'expected_request_id': record['versions'][-1]['request_id'],
            'expected_revision': 0, 'retain_consent': True,
            'crop': 'wheat', 'diagnosis': 'healthy', 'note': '合成意见'}


def test_authentication_and_qualification_precede_upload_parsing(trial, account_headers):
    app, client, headers, settings, _ = trial
    bad = {'Content-Type': 'multipart/form-data; boundary=bad'}
    assert client.post('/api/cases', headers=bad, content=b'invalid').status_code == 401
    admin = account_headers(client)
    assert client.post('/api/cases', headers={**admin, **bad}, content=b'invalid').status_code == 403
    assert client.get('/api/admin/status', headers=headers).status_code == 403
    assert client.get('/api/cases', headers={**headers, 'X-Client-ID': 'u_someone_else'}).json() == {'items': []}
    assert client.post('/api/crop-recognition', headers=headers, content=b'invalid').status_code == 409
    assert client.post('/api/cases', headers=headers, files={'file': picture()}).status_code == 422
    assert not (settings.runtime / 'originals').exists()


@pytest.mark.parametrize('extra', [{'Host': 'untrusted.test'}, {'X-Forwarded-Proto': 'https'}, {'Forwarded': 'for=127.0.0.1'}])
def test_untrusted_host_and_proxy_fail_closed(trial, extra):
    _, client, headers, _, _ = trial
    assert client.get('/api/cases', headers={**headers, **extra}).status_code == 403


def test_originals_and_feedback_survive_restart_without_overwriting_prediction(trial):
    app, client, headers, settings, _ = trial
    record = upload(client, headers)
    image_id = record['images'][0]['id']
    route = f"/api/cases/{record['id']}/images/{image_id}/feedback"
    assert record['experimental'] is True and record['field_verified'] is False
    assert 'relative_path' not in json.dumps(record)
    raw = app.state.field_trial.original('u_tester-one', record['id'], image_id)
    assert (settings.runtime / raw['relative_path']).read_bytes() == picture()[1]
    assert raw['consent_version'] == CONSENT_VERSION
    original_prediction = record['versions'][-1]
    body = payload(record)
    response = client.post(route, headers=headers, json=body)
    assert response.status_code == 200, response.text
    assert response.json()['revision'] == 1
    assert response.json()['training_allowed'] is False
    assert client.post(route, headers=headers, json=body).json() == response.json()
    changed = dict(body, note='different')
    assert client.post(route, headers=headers, json=changed).status_code == 409
    revised = dict(body, submission_id=uuid.uuid4().hex, expected_revision=1,
                   diagnosis='uncertain', note='revised')
    assert client.post(route, headers=headers, json=revised).json()['revision'] == 2
    withdrawn = dict(revised, submission_id=uuid.uuid4().hex, expected_revision=2, withdrawn=True,
                     retain_consent=False, crop=None, diagnosis='uncertain', disease_id=None, note='')
    assert client.post(route, headers=headers, json=withdrawn).json()['input']['withdrawn'] is True
    assert client.get(f"/api/cases/{record['id']}", headers=headers).json()['versions'][-1] == original_prediction
    restarted = create_app(settings)
    with TestClient(restarted, base_url='https://trial.test') as second:
        result = second.get(route, headers=headers)
        assert result.status_code == 200 and result.json()['feedback']['revision'] == 3
        export = second.get(f"/api/cases/{record['id']}/feedback-export", headers=headers).json()
        assert len(export['predictions']) == 1 and len(export['corrections']) == 3
    # An old API ignores the added private database and can still read cases;
    # rollback must retain the new database/originals, never restore an old DB.
    old_api = create_app(replace(settings, field_trial_enabled=False))
    with TestClient(old_api) as old_client:
        assert old_client.get('/api/health').status_code == 200
        saved = old_api.state.store.get('u_tester-one', record['id'])
        assert saved['versions'][-1] == original_prediction
        with sqlite3.connect(settings.runtime / 'agrivision.sqlite3') as db:
            assert not db.execute("SELECT name FROM sqlite_master WHERE name LIKE 'trial_%'").fetchall()


def test_stale_cross_photo_and_cross_owner_corrections_are_rejected(trial, account_headers):
    app, client, headers, _, _ = trial
    record = upload(client, headers)
    first = record['images'][0]['id']
    route = f"/api/cases/{record['id']}/images/{first}/feedback"
    body = payload(record)
    second = client.post(f"/api/cases/{record['id']}/images", headers=headers,
                         files={'file': picture()}, data={'retention_consent': CONSENT_VERSION}).json()
    wrong_version = second['versions'][-1]['request_id']
    assert client.post(route, headers=headers, json=dict(body, expected_request_id=wrong_version)).status_code == 409
    admin = account_headers(client)
    assert client.get(route, headers=admin).status_code == 403
    # Even an independently authorized account cannot read another owner's data.
    member = app.state.auth.members.create('synthetic-app', 'synthetic-openid', '00', '00000000000')
    other = app.state.auth.member_login(member)
    other_headers = {'Authorization': 'Bearer ' + other['access_token']}
    object.__setattr__(app.state.field_trial.settings, 'field_trial_tester_ids', (member['id'],))
    assert client.get(route, headers=other_headers).status_code == 404
    assert client.post(route, headers=headers, json=dict(body, retain_consent=False)).status_code == 422
    assert client.post(route, headers=headers, json=dict(body, diagnosis='disease', disease_id='tomato_early_blight')).status_code == 422
    assert client.post(route, headers=headers, json=dict(body, field_verified=True)).status_code == 422


def test_revoking_account_revokes_session_and_signed_image_grant(trial):
    _, client, headers, settings, accounts = trial
    record = upload(client, headers)
    image_url = record['images'][0]['url']
    assert client.get(image_url).status_code == 200
    accounts[0]['enabled'] = False
    settings.field_trial_accounts_file.write_text(json.dumps({'schema_version': 1, 'accounts': accounts}), encoding='utf-8')
    assert client.get('/api/cases', headers=headers).status_code == 401
    assert client.get(image_url).status_code == 401


def test_deleting_case_erases_owned_private_collection(trial):
    app, client, headers, settings, _ = trial
    record = upload(client, headers)
    original = app.state.field_trial.original('u_tester-one', record['id'], record['images'][0]['id'])
    assert client.delete(f"/api/cases/{record['id']}", headers=headers).status_code == 204
    assert not (settings.runtime / original['relative_path']).exists()
    assert app.state.field_trial.export('u_tester-one', record['id'])['originals'] == []
