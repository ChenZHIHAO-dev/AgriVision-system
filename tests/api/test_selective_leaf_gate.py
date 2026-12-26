"""Local opt-in isolation and selective routing on synthetic API evidence only."""
from pathlib import Path
import hashlib
import json
from types import SimpleNamespace
from io import BytesIO

from fastapi.testclient import TestClient
import pytest

from app.application import create_app
from app.auto_routing import routing_decision
from app.config import Settings
from app.crop_recognition import CropRecognizer


ROOT = Path(__file__).resolve().parents[2]


def settings(tmp_path, admin_hash, **overrides):
    return Settings(root=ROOT, runtime=tmp_path/'runtime', models=tmp_path/'models',
                    admin_password_hash=admin_hash, **overrides)


def test_settings_default_disabled_and_leaf_optin_requires_experimental_models(tmp_path, admin_hash):
    assert settings(tmp_path, admin_hash).allow_experimental_leaf_gate is False
    with pytest.raises(ValueError, match='explicit experimental-model opt-in'):
        create_app(settings(tmp_path, admin_hash, allow_experimental_leaf_gate=True))


@pytest.mark.parametrize('server,client,headers,expected', [
    ('127.0.0.1', '127.0.0.1', {}, 200),
    ('127.0.0.1', '192.0.2.2', {}, 403),
    ('0.0.0.0', '127.0.0.1', {}, 403),
    ('127.0.0.1', '127.0.0.1', {'X-Forwarded-For': '192.0.2.2'}, 403),
])
def test_optin_service_requires_direct_loopback_and_retains_auth(tmp_path, admin_hash, server, client, headers, expected):
    app = create_app(settings(tmp_path, admin_hash, allow_experimental_models=True, allow_experimental_leaf_gate=True))
    with TestClient(app, base_url='http://'+server, client=(client, 50000)) as browser:
        assert browser.get('/api/health', headers=headers).status_code == expected
        if expected == 200:
            assert browser.post('/api/cases').status_code == 401


def test_ineligible_manual_override_cannot_reuse_selective_leaf_or_open_expert():
    recognition = {'status': 'recognized', 'crop_id': 'maize', 'organ': 'leaf', 'organ_status': 'recognized',
        'organ_source': 'model', 'organ_score': .99, 'candidates': [{'id': 'maize', 'name': 'Maize', 'score': .99}]}
    registry = SimpleNamespace(metadata=lambda _: {})
    legacy = routing_decision(recognition, registry, override='radish')
    assert legacy['status'] == 'route_ready'  # Legacy manual behavior is unchanged.
    restricted = routing_decision(recognition, registry, override='radish', selective_leaf_labels=('maize',))
    assert restricted['status'] == 'needs_leaf_photo'
    assert restricted['organ'] == 'unknown' and restricted['routing']['organ_status'] == 'unvalidated'
    allowed = routing_decision(recognition, registry, selective_leaf_labels=('maize',))
    assert allowed['status'] == 'route_ready'
    unavailable = SimpleNamespace(metadata=lambda _: None)
    assert routing_decision(recognition, unavailable, selective_leaf_labels=('maize',))['status'] == 'unsupported_crop_disease'


def test_explicit_api_setting_forwards_optin_and_only_exposes_loaded_eligible_labels(tmp_path, admin_hash, monkeypatch):
    from ml.agrivision_ml import inference
    recognizer = CropRecognizer(settings(tmp_path, admin_hash, allow_experimental_models=True, allow_experimental_leaf_gate=True))
    recognizer.bundle.mkdir(parents=True)
    recognizer.weights.write_bytes(b'synthetic-never-loaded')
    metadata = {'labels': ['maize', 'radish'], 'label_names': {'maize': 'Maize', 'radish': 'Radish'},
                'version': 'synthetic', 'validated': False, 'threshold': .8, 'margin': .2,
                'task': 'crop_identification', 'architecture': 'mobilenet_v3_small', 'input_size': 224,
                'development_ready': True, 'development_only': False,
                'weights_sha256': hashlib.sha256(recognizer.weights.read_bytes()).hexdigest()}
    recognizer.metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
    calls = []
    class FakePredictor:
        def __init__(self, bundle, device, *, allow_experimental_leaf_gate):
            assert allow_experimental_leaf_gate is True
            assert bundle == recognizer.bundle
            calls.append({'allow_experimental_leaf_gate': allow_experimental_leaf_gate})
            self.metadata = json.loads((bundle / 'metadata.json').read_text(encoding='utf-8'))
            self._leaf_gate_runtime = SimpleNamespace(eligible_crop_labels=('maize',))
        def predict_context(self, _image):
            return {'candidates': [{'id': 'maize', 'score': .99}, {'id': 'radish', 'score': .01}],
                    'organ': 'leaf', 'organ_source': 'model', 'organ_status': 'recognized',
                    'organ_score': .99, 'organ_candidates': [{'id': 'leaf', 'score': .99}]}
    monkeypatch.setattr(inference, 'Predictor', FakePredictor)
    assert recognizer.selective_leaf_labels() is None
    result = recognizer.predict(BytesIO(b'no-image-read'))
    assert result.status == 'recognized' and result.organ == 'leaf'
    assert calls == [{'allow_experimental_leaf_gate': True}]
    assert recognizer.selective_leaf_labels() == ('maize',)
