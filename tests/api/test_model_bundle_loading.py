"""Metadata readiness and failure fallback with synthetic bytes, no real model load."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.crop_recognition import CropRecognizer
from app.models import ModelRegistry
from ml.agrivision_ml.model_bundle import ModelBundle, read_bundle_metadata


def save(directory, metadata, legacy=False):
    directory.mkdir(parents=True, exist_ok=True)
    payload = b'not-a-real-checkpoint'
    (directory/'weights.pt').write_bytes(payload)
    value = metadata if legacy else ModelBundle(metadata, hashlib.sha256(payload).hexdigest()).to_dict()
    (directory/('metadata.json' if legacy else 'bundle.json')).write_text(json.dumps(value), encoding='utf8')


def metadata(crop='wheat'):
    labels = ['wheat', 'maize'] if crop is None else ['healthy', 'wheat_rust']
    return {'task': 'crop_identification' if crop is None else 'disease_classification',
            'crop': crop, 'labels': labels, 'label_names': {label: label for label in labels},
            'architecture': 'mobilenet_v3_small', 'version': 'synthetic', 'input_size': 64,
            'validated': True, 'development_only': False, 'threshold': .6, 'margin': .1}


@pytest.mark.parametrize('legacy', [True, False])
def test_registry_and_crop_recognizer_use_the_same_legacy_or_v2_metadata(tmp_path, monkeypatch, legacy):
    from ml.agrivision_ml import inference
    settings = Settings(root=tmp_path, runtime=tmp_path/'runtime', models=tmp_path/'models', device='cpu')
    disease, crop = metadata(), metadata(None)
    save(settings.models/'wheat', disease, legacy)
    save(settings.models/'crop-identification', crop, legacy)
    registry = ModelRegistry(settings, SimpleNamespace(get=lambda _: None))
    recognizer = CropRecognizer(settings)
    assert registry.metadata('wheat') == disease
    assert recognizer.metadata() == crop
    constructed = []

    class Predictor:
        def __init__(self, bundle, *_args, **_kwargs):
            constructed.append(Path(bundle).name)
            self.metadata = read_bundle_metadata(bundle)
        def predict(self, _):
            labels = self.metadata['labels']
            return [{'id': labels[0], 'name': labels[0], 'score': .9},
                    {'id': labels[1], 'name': labels[1], 'score': .1}]

    monkeypatch.setattr(inference, 'Predictor', Predictor)
    assert registry.predict('wheat', BytesIO(b'not-decoded'))['status'] == 'identified'
    assert recognizer.predict(BytesIO(b'not-decoded')).status == 'recognized'
    assert constructed == ['wheat', 'crop-identification']
    # A previously cached valid v2 predictor cannot hide a later hash failure.
    if not legacy:
        for directory in ['wheat', 'crop-identification']:
            (settings.models/directory/'weights.pt').write_bytes(b'changed')
        assert registry.predict('wheat', BytesIO(b'not-decoded'))['status'] == 'needs_model'
        assert recognizer.predict(BytesIO(b'not-decoded')).status == 'model_unavailable'
        assert constructed == ['wheat', 'crop-identification']


def test_outer_descriptor_cannot_promote_disabled_or_development_packages(tmp_path):
    settings = Settings(root=tmp_path, runtime=tmp_path/'runtime', models=tmp_path/'models')
    for directory, raw in [('wheat', metadata()), ('crop-identification', metadata(None))]:
        raw.update(validated=False, development_ready=False, development_only=True, quality_gate_passed=False)
        path = settings.models/directory
        save(path, raw)
        envelope = json.loads((path/'bundle.json').read_text())
        envelope.update(validated=True, development_ready=True, development_only=False, quality_gate_passed=True)
        (path/'bundle.json').write_text(json.dumps(envelope))
    registry = ModelRegistry(settings, SimpleNamespace(get=lambda _: None))
    recognizer = CropRecognizer(settings)
    assert registry.metadata('wheat') is None
    assert not recognizer.status()['ready']
    assert registry.predict('wheat', BytesIO(b'must-not-decode'))['status'] == 'needs_model'
    assert recognizer.predict(BytesIO(b'must-not-decode')).status == 'model_unavailable'


def test_invalid_v2_or_legacy_metadata_never_silently_uses_a_second_format(tmp_path):
    settings = Settings(root=tmp_path, runtime=tmp_path/'runtime', models=tmp_path/'models')
    path = settings.models/'wheat'
    save(path, metadata())
    (path/'metadata.json').write_text('not-json')
    registry = ModelRegistry(settings, SimpleNamespace(get=lambda _: None))
    assert registry.metadata('wheat') is None
    assert registry.unavailable_reason('wheat') == 'expert_unreadable'

    (path/'metadata.json').unlink()
    envelope = json.loads((path/'bundle.json').read_text())
    envelope['artifacts']['weights']['file'] = '../weights.pt'
    (path/'bundle.json').write_text(json.dumps(envelope))
    assert registry.metadata('wheat') is None
    assert registry.unavailable_reason('wheat') == 'expert_unreadable'


@pytest.mark.parametrize('channel', ['disease', 'crop'])
@pytest.mark.parametrize('change', ['metadata', 'weights_and_pin', 'bad_weight', 'bad_descriptor', 'legacy'])
def test_content_identity_reloads_same_timestamp_packages_or_fails_closed(tmp_path, monkeypatch, channel, change):
    import os
    import torch
    from ml.agrivision_ml import inference
    from ml.agrivision_ml.organ import unavailable_organ
    torch.set_num_threads(1)
    settings = Settings(root=tmp_path, runtime=tmp_path/'runtime', models=tmp_path/'models', device='cpu')
    crop = 'wheat' if channel == 'disease' else 'crop-identification'
    directory = settings.models/crop
    raw = metadata('wheat' if channel == 'disease' else None)
    save(directory, raw)
    service = ModelRegistry(settings, SimpleNamespace(get=lambda _:None)) if channel == 'disease' else CropRecognizer(settings)
    reads, models, predictions = [], [], []
    real_read, real_digest = Path.read_bytes, hashlib.file_digest

    def read_bytes(path):
        result = real_read(path)
        if path == directory/'weights.pt':
            reads.append(len(result))
        return result

    def digest(stream, algorithm):
        result = real_digest(stream, algorithm)
        if Path(stream.name) == directory/'weights.pt':
            reads.append((directory/'weights.pt').stat().st_size)
        return result

    def initialize(self, current, device, load_state, *, allow_experimental_leaf_gate):
        self.metadata = current
        self.generation = hashlib.sha256(load_state()).hexdigest()
        models.append(self)

    def predict(self, _):
        predictions.append(self.generation)
        return [{'id':label, 'name':label, 'score':score}
                for label, score in zip(self.metadata['labels'], [.9, .1])]

    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    monkeypatch.setattr(hashlib, 'file_digest', digest)
    monkeypatch.setattr(torch, 'load', lambda source, **_: source.getvalue() if isinstance(source, BytesIO) else source.read_bytes())
    monkeypatch.setattr(inference.Predictor, '_initialize', initialize)
    monkeypatch.setattr(inference.Predictor, 'predict', predict)
    monkeypatch.setattr(inference.Predictor, 'predict_context', lambda self, image: {'candidates':predict(self,image), **unavailable_organ()})

    def infer():
        result = service.predict('wheat', BytesIO(b'no-image')) if channel == 'disease' else service.predict(BytesIO(b'no-image'))
        return result if isinstance(result, dict) else result.model_dump()

    def status():
        result = service.status()
        return next(r for r in result if r['crop']=='wheat') if channel == 'disease' else result

    assert infer()['status'] in {'identified','recognized'}
    assert len(reads) == len(models) == 1  # Verified bytes are shared with the actual constructor.
    for _ in range(3):
        reads.clear()
        assert status()['ready']
        assert len(reads) == 1  # No stat-only integrity shortcut, even with an existing model.
    reads.clear()
    assert infer()['status'] in {'identified','recognized'}
    assert len(reads) == len(models) == 1
    weights = directory/'weights.pt'; descriptor = directory/'bundle.json'
    weight_stat, descriptor_stat = weights.stat(), descriptor.stat()
    envelope = json.loads(descriptor.read_text())
    if change == 'metadata':
        envelope['metadata']['version'] = 'changed!!'  # Same byte length as "synthetic".
    elif change == 'legacy':
        legacy = directory/'metadata.json'
        legacy.write_text(json.dumps(raw))
        os.utime(legacy, ns=(descriptor_stat.st_atime_ns,descriptor_stat.st_mtime_ns))
    elif change in {'weights_and_pin','bad_weight'}:
        replacement = b'X'*weight_stat.st_size
        weights.write_bytes(replacement)
        os.utime(weights, ns=(weight_stat.st_atime_ns,weight_stat.st_mtime_ns))
        if change == 'weights_and_pin':
            envelope['artifacts']['weights']['sha256'] = hashlib.sha256(replacement).hexdigest()
    else:
        envelope['schema_version'] = 2.0
    descriptor.write_text(json.dumps(envelope))
    os.utime(descriptor, ns=(descriptor_stat.st_atime_ns,descriptor_stat.st_mtime_ns))
    assert weights.stat().st_mtime_ns == weight_stat.st_mtime_ns
    assert descriptor.stat().st_mtime_ns == descriptor_stat.st_mtime_ns
    before_calls = len(predictions)
    reads.clear()
    if change.startswith('bad_'):
        assert not status()['ready']
        assert infer()['status'] in {'needs_model','model_unavailable'}
        assert len(models) == 1 and len(predictions) == before_calls
    else:
        assert status()['ready']
        reads.clear()
        result = infer()
        assert result['status'] in {'identified','recognized'}
        assert len(models) == 2 and len(reads) == 1
        assert predictions[-1] == hashlib.sha256(real_read(weights)).hexdigest()
        if change == 'metadata':
            assert result['model_version'] == 'changed!!'
