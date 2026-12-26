"""Synthetic safety checks only. Live evidence is recorded separately."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import json
import asyncio

import httpx
from PIL import Image
import pytest

from app.chat import Chat
from app.config import Settings
from app.knowledge import Knowledge
from app.application import create_app
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]


def test_vision_needs_both_server_and_request_permission(tmp_path):
    for enabled, consent in [(False, True), (True, False)]:
        chat = Chat(Settings(root=ROOT, runtime=tmp_path, models=tmp_path, allow_external_vision=enabled), Knowledge(ROOT))
        with pytest.raises(ValueError, match="consent"):
            asyncio.run(chat.answer_image({}, b"must not decode", allow_external=consent))


def test_vision_sends_one_metadata_free_image_and_keeps_auxiliary_result(tmp_path, monkeypatch):
    calls = []
    class Provider:
        def __init__(self, **_): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def post(self, url, *, headers, json):
            calls.append((url, json))
            return httpx.Response(200, request=httpx.Request('POST', url), json={
                'id': 'synthetic-response', 'choices': [{'message': {'content': '可见叶片，证据不足以确定病原。'}}], 'usage': {'total_tokens': 12}})
    monkeypatch.setattr(httpx, 'AsyncClient', Provider)
    settings = Settings(root=ROOT, runtime=tmp_path, models=tmp_path, allow_external_vision=True, deepseek_key='synthetic-key')
    image = Image.new('RGB', (1200, 800), 'green')
    exif = Image.Exif(); exif[270] = 'private-location-marker'
    stream = BytesIO(); image.save(stream, 'JPEG', exif=exif)
    answer = asyncio.run(Chat(settings, Knowledge(ROOT)).answer_image(
        {'crop': 'radish', 'location': 'private-location-marker', 'note': 'private-notes-marker'}, stream.getvalue(), allow_external=True))
    assert len(calls) == 1 and 'private-location-marker' not in json.dumps(calls)
    assert 'private-notes-marker' not in json.dumps(calls)
    assert answer['vision_auxiliary'] and answer['is_diagnosis'] is False
    assert '非确诊' in answer['text'] and 'disease_id' not in answer
    assert answer['vision_input']['metadata_removed'] is True
    import base64
    encoded = calls[0][1]['messages'][1]['content'][1]['image_url']['url'].split(',', 1)[1]
    with Image.open(BytesIO(base64.b64decode(encoded))) as sent:
        assert max(sent.size) <= 1024 and not sent.getexif()


def test_vision_route_auth_and_opt_in_precede_image_access(tmp_path, account_headers, admin_hash):
    app = create_app(Settings(root=ROOT, runtime=tmp_path/'runtime', models=tmp_path/'models', admin_password_hash=admin_hash))
    with TestClient(app) as client:
        assert client.post('/api/cases/not-owned/vision', json={'image_id': 'x', 'allow_external': True}).status_code == 401
        headers = account_headers(client)
        assert client.post('/api/cases/not-owned/vision', headers=headers, json={'image_id': 'x'}).status_code == 403


@pytest.mark.parametrize('provider_status', [402, 429])
def test_provider_failure_is_not_retried_or_saved_as_a_visual_result(tmp_path, account_headers, admin_hash, monkeypatch, provider_status):
    app = create_app(trial_settings(tmp_path, admin_hash))
    app.state.crop_recognizer.predict = lambda _: {'status': 'uncertain', 'crop_id': None, 'candidates': []}
    calls = []

    async def failed(*args, **kwargs):
        calls.append(True)
        response = httpx.Response(provider_status, request=httpx.Request('POST', 'https://example.invalid'))
        response.raise_for_status()

    monkeypatch.setattr(Chat, 'answer_image', failed)
    stream = BytesIO()
    Image.effect_noise((400, 300), 80).convert('RGB').save(stream, 'PNG')
    with local_client(app) as client:
        headers = account_headers(client)
        created = client.post('/api/cases', headers=headers, files={'file': ('synthetic.png', stream.getvalue(), 'image/png')})
        assert created.status_code == 201
        record = created.json()
        path = '/api/cases/' + record['id']
        body = {'image_id': record['images'][0]['id'], 'allow_external': True}
        assert client.post(path+'/vision', headers=headers, json={**body, 'image_id': 'another-photo'}).status_code == 404
        assert calls == []
        result = client.post(path+'/vision', headers=headers, json=body)
        assert result.status_code == 502 and str(provider_status) in result.json()['detail']
        assert calls == [True]
        after = client.get(path, headers=headers).json()
        assert after['status'] == record['status'] and after['disease_id'] == record['disease_id']
        assert after['messages'] == record['messages']


def trial_settings(tmp_path, admin_hash, **overrides):
    (tmp_path / "knowledge").mkdir(exist_ok=True)
    (tmp_path / "knowledge/cards.json").write_text("[]", encoding="utf8")
    values = dict(root=tmp_path, runtime=tmp_path/"docs/local/trial/runtime",
                  models=tmp_path/"docs/local/trial/models", serve_web=False,
                  admin_password_hash=admin_hash, allow_owner_local_trial=True,
                  allow_external_vision=True, deepseek_key="synthetic-key")
    return Settings(**{**values, **overrides})


def local_client(app):
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))


def upload_case(client, headers):
    stream = BytesIO()
    Image.effect_noise((400, 300), 80).convert("RGB").save(stream, "PNG")
    result = client.post("/api/cases", headers=headers,
                         files={"file": ("synthetic.png", stream.getvalue(), "image/png")})
    assert result.status_code == 201
    record = result.json()
    return record, "/api/cases/" + record["id"], {"image_id": record["images"][0]["id"], "allow_external": True}


@pytest.mark.parametrize('crop', [None, ''])
def test_empty_crop_and_provider_trailing_slash_use_only_general_knowledge(tmp_path, monkeypatch, crop):
    calls = []

    class Cards:
        def search(self, text, selected, count):
            assert selected is None
            return [{'crop': c, 'title': c, 'summary': c, 'sources': []} for c in ['general', 'wheat']]

    class Provider:
        def __init__(self, **_): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def post(self, url, **kwargs):
            calls.append((url, kwargs['json']))
            return httpx.Response(200, request=httpx.Request('POST', url), json={
                'id': 'opaque-id', 'usage': {'total_tokens': 9, 'private': 'must-not-persist'},
                'choices': [{'message': {'content': '证据不足。'}}]})

    monkeypatch.setattr(httpx, 'AsyncClient', Provider)
    settings = Settings(root=ROOT, runtime=tmp_path, models=tmp_path,
                        deepseek_key='synthetic-key', deepseek_url='https://example.invalid/v1/',
                        allow_external_vision=True)
    stream = BytesIO(); Image.new('RGB', (32, 32)).save(stream, 'PNG')
    result = asyncio.run(Chat(settings, Cards()).answer_image({'crop': crop}, stream.getvalue(), allow_external=True))
    assert calls[0][0] == 'https://example.invalid/v1/chat/completions'
    prompt = calls[0][1]['messages'][1]['content'][0]['text']
    assert 'general' in prompt and 'wheat' not in prompt
    assert result['usage'] == {'total_tokens': 9}


def test_local_trial_owner_only_before_any_photo_or_provider_access(tmp_path, admin_hash, account_headers, monkeypatch):
    settings = trial_settings(tmp_path, admin_hash)
    app = create_app(settings)
    calls = []
    monkeypatch.setattr(Chat, 'answer_image', lambda *_args, **_kwargs: calls.append('unexpected'))
    verify = app.state.auth.verify
    monkeypatch.setattr(app.state.auth, 'verify', lambda token: (
        {'id': 'ordinary', 'role': 'member'} if token == 'member' else
        {'id': 'other-admin', 'role': 'admin'} if token == 'other-admin' else verify(token)))
    body = {'image_id': 'not-read', 'allow_external': True}
    with local_client(app) as client:
        assert client.post('/api/cases/not-read/vision', json=body).status_code == 401
        for token in ['member', 'other-admin']:
            assert client.post('/api/cases/not-read/vision', json=body,
                               headers={'Authorization': 'Bearer '+token}).status_code == 403
        headers = account_headers(client)
        for supplied in [False, None, 'true']:
            assert client.post('/api/cases/not-read/vision', headers=headers,
                               json={**body, 'allow_external': supplied}).status_code in {403, 422}
        assert client.post('/api/cases/not-read/vision', headers={**headers, 'X-Forwarded-For': '127.0.0.1'},
                           json=body).status_code == 403
        assert client.post('/api/auth/logout', headers=headers).status_code == 204
        assert client.post('/api/cases/not-read/vision', headers=headers, json=body).status_code == 401
    assert calls == []
    # Even a valid administrator outside the isolated trial cannot spend.
    disabled = create_app(replace(settings, allow_external_vision=False))
    with local_client(disabled) as client:
        headers = account_headers(client)
        assert client.post('/api/cases/not-read/vision', headers=headers, json=body).status_code == 403
    normal = create_app(replace(settings, allow_owner_local_trial=False))
    with TestClient(normal) as client:
        headers = account_headers(client)
        assert not client.get('/api/meta', headers=headers).json()['vision']['enabled']
        assert client.post('/api/cases/not-read/vision', headers=headers, json=body).status_code == 403
    assert calls == []


def test_failed_call_consumes_quota_once_and_audit_drops_personal_payload(tmp_path, account_headers, admin_hash, monkeypatch, caplog):
    app = create_app(trial_settings(tmp_path, admin_hash, chat_per_hour=1))
    app.state.crop_recognizer.predict = lambda _: {'status': 'uncertain', 'crop_id': None, 'candidates': []}
    calls = []

    async def failed(*args, **kwargs):
        calls.append(True)
        response = httpx.Response(402, request=httpx.Request('POST', 'https://example.invalid'),
                                  text='private-raw-response')
        response.raise_for_status()

    monkeypatch.setattr(Chat, 'answer_image', failed)
    caplog.set_level('INFO', logger='app.application')
    with local_client(app) as client:
        headers = account_headers(client)
        before, path, body = upload_case(client, headers)
        body['text'] = 'private-prompt-marker'
        assert client.post(path+'/vision', headers=headers, json=body).status_code == 502
        assert client.post(path+'/vision', headers=headers, json=body).status_code == 429
        after = client.get(path, headers=headers).json()
    assert calls == [True] and after['messages'] == before['messages']
    audits = [record.vision_audit for record in caplog.records if hasattr(record, 'vision_audit')]
    assert [row['status'] for row in audits] == ['failed', 'rejected']
    encoded = json.dumps(audits)
    assert all(marker not in encoded for marker in [body['text'], before['id'], body['image_id'],
                                                   'private-raw-response', 'synthetic-key'])


def test_success_saves_auxiliary_exchange_and_only_allowlisted_audit_usage(tmp_path, account_headers, admin_hash, monkeypatch, caplog):
    app = create_app(trial_settings(tmp_path, admin_hash))
    app.state.crop_recognizer.predict = lambda _: {'status': 'uncertain', 'crop_id': None, 'candidates': []}
    calls = []

    class Provider:
        def __init__(self, **_): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *_): pass
        async def post(self, url, **kwargs):
            calls.append(kwargs['json'])
            return httpx.Response(200, request=httpx.Request('POST', url), json={
                'id': 'provider-correlation',
                'usage': {'total_tokens': 19, 'prompt_tokens': 10, 'completion_tokens': 9,
                          'private': 'private-raw-marker', 'other': {'account': 'secret'}},
                'choices': [{'message': {'content': '可见叶片，不能确定病原。'}}]})

    monkeypatch.setattr(httpx, 'AsyncClient', Provider)
    caplog.set_level('INFO', logger='app.application')
    with local_client(app) as client:
        headers = account_headers(client)
        before, path, body = upload_case(client, headers)
        result = client.post(path+'/vision', headers=headers, json={**body, 'text': 'private-prompt'})
        assert result.status_code == 201
        answer = result.json()
        after = client.get(path, headers=headers).json()
    assert len(calls) == 1
    assert all(after[key] == before[key] for key in ['crop', 'status', 'disease_id', 'versions', 'recognition'])
    assert after['messages'][-1]['vision_auxiliary'] is True
    audits = [record.vision_audit for record in caplog.records if hasattr(record, 'vision_audit')]
    assert audits == [{'event_id': answer['vision_request_id'], 'status': 'completed',
                       'provider_response_id': 'provider-correlation',
                       'usage': {'total_tokens': 19, 'prompt_tokens': 10, 'completion_tokens': 9}}]
    assert set(answer['usage']) == {'total_tokens', 'prompt_tokens', 'completion_tokens'}
    assert all(marker not in json.dumps(audits) for marker in ['private-prompt', 'private-raw-marker',
                                                              before['id'], body['image_id'], 'synthetic-key'])
