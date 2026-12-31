"""Review negatives: successful output needs identity; scan failures latch."""
import json

import httpx
import pytest

from app.inference_client import RemoteInferenceClient, request_for
from app.inference_contract import InferenceRequest, InferenceUnavailable
from app.inference_package_guard import NodePackagePins
from test_inference_boundary import settings, picture, capabilities, response_for


@pytest.mark.parametrize('fault', ['null_version', 'empty_version', 'null_package', 'capability_not_ready', 'uncertain_candidates_no_identity'])
def test_model_output_cannot_omit_verified_identity(tmp_path, fault):
    def transport(request):
        if request.method == 'GET':
            value = capabilities()
            if fault == 'capability_not_ready': value['models'][0]['ready'] = False
            return httpx.Response(200, json=value)
        body = InferenceRequest.model_validate(json.loads(request.content))
        result = response_for(body)
        if fault in {'null_version', 'empty_version', 'uncertain_candidates_no_identity'}:
            result['model_version'] = result['prediction']['model_version'] = '' if fault == 'empty_version' else None
        if fault == 'null_package': result['model_sha256'] = None
        if fault == 'uncertain_candidates_no_identity':
            result['prediction']['status'] = 'uncertain'
            result['accepted'] = False
            result['prediction']['disease_id'] = None
            result['model_sha256'] = None
        return httpx.Response(200, json=result)
    client = RemoteInferenceClient(settings(tmp_path), transport=httpx.MockTransport(transport))
    with pytest.raises(InferenceUnavailable): client.predict(request_for(picture()))


def test_pre_model_refusal_may_have_explicit_empty_identity(tmp_path):
    def transport(request):
        if request.method == 'GET': return httpx.Response(200, json=capabilities())
        body = InferenceRequest.model_validate(json.loads(request.content))
        result = response_for(body)
        result.update(accepted=False, top3=[], model_version=None, model_sha256=None, reject_reason='expert_not_found')
        result['prediction'].update(status='needs_model', candidates=[], disease_id=None,
            model_version=None, expert_called=False, rejection_reason='expert_not_found')
        return httpx.Response(200, json=result)
    client = RemoteInferenceClient(settings(tmp_path), transport=httpx.MockTransport(transport))
    assert client.predict(request_for(picture()))['rejection_reason'] == 'expert_not_found'


@pytest.mark.parametrize('error', [ValueError('synthetic linked member'), OSError('synthetic read failure')])
def test_scan_error_cannot_recover_by_restoring_original_bytes(tmp_path, monkeypatch, error):
    root = tmp_path / 'models'
    root.mkdir()
    (root / 'synthetic').write_bytes(b'original')
    pins = NodePackagePins(root)
    original_scan = pins.scan
    def fail(): raise error
    monkeypatch.setattr(pins, 'scan', fail)
    with pytest.raises(type(error)): pins.check()
    monkeypatch.setattr(pins, 'scan', original_scan)
    with pytest.raises(ValueError): pins.check()
