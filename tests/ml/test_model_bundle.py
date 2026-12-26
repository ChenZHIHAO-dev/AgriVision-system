"""Only synthetic byte packages and tiny stubs; no real checkpoint or large network."""
from io import BytesIO
import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from ml.agrivision_ml.model_bundle import ModelBundle, read_bundle_metadata


def package(path, metadata=None, legacy=False):
    path.mkdir(parents=True, exist_ok=True)
    metadata = metadata or {'labels': ['a', 'b'], 'architecture': 'stub', 'input_size': 64,
                            'label_names': {'a': 'A', 'b': 'B'}, 'validated': False,
                            'development_only': True, 'quality_gate_passed': False}
    content = b'synthetic-not-a-checkpoint'
    (path/'weights.pt').write_bytes(content)
    envelope = ModelBundle(metadata, hashlib.sha256(content).hexdigest()).to_dict()
    (path/('metadata.json' if legacy else 'bundle.json')).write_text(
        json.dumps(metadata if legacy else envelope), encoding='utf8')
    return metadata, envelope


def test_legacy_priority_and_roundtrip_without_flag_promotion(tmp_path):
    metadata, envelope = package(tmp_path)
    envelope.update(validated=True, quality_gate_passed=True, development_only=False,
                    labels=['promoted'], threshold=0.)
    (tmp_path/'bundle.json').write_text(json.dumps(envelope))
    assert read_bundle_metadata(tmp_path) == metadata
    assert ModelBundle.from_directory(tmp_path).to_dict()['metadata'] == metadata
    old = {**metadata, 'version': 'legacy'}
    (tmp_path/'metadata.json').write_text(json.dumps(old))
    (tmp_path/'bundle.json').write_text('not-json')
    assert read_bundle_metadata(tmp_path) == old
    (tmp_path/'metadata.json').write_text('broken-legacy')
    with pytest.raises(ValueError):
        read_bundle_metadata(tmp_path)  # A malformed legacy package does not switch formats.


@pytest.mark.parametrize('name', ['../outside.pt', '/outside.pt', 'C:/outside.pt',
                                 'sub/weights.pt', 'sub\\weights.pt', 'weights.pt/../outside.pt'])
def test_descriptor_rejects_any_nonlocal_artifact_before_weight_read(tmp_path, monkeypatch, name):
    _, envelope = package(tmp_path)
    envelope['artifacts']['weights']['file'] = name
    (tmp_path/'bundle.json').write_text(json.dumps(envelope))
    monkeypatch.setattr(hashlib, 'file_digest', lambda *_: pytest.fail('must reject before hashing'))
    with pytest.raises(ValueError, match='local weights.pt'):
        read_bundle_metadata(tmp_path)


@pytest.mark.parametrize('field', ['weights.pt', 'metadata.json', 'bundle.json'])
def test_linked_package_files_are_rejected_even_when_legacy_is_present(tmp_path, monkeypatch, field):
    package(tmp_path, legacy=field == 'metadata.json')
    actual = Path.is_symlink
    monkeypatch.setattr(Path, 'is_symlink', lambda p: p == tmp_path/field or actual(p))
    with pytest.raises(ValueError, match='linked'):
        read_bundle_metadata(tmp_path)


def test_linked_ancestor_and_resolved_escape_are_rejected(tmp_path, monkeypatch):
    package(tmp_path)
    actual = Path.is_symlink
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'is_symlink', lambda p: p == tmp_path.parent or actual(p))
        with pytest.raises(ValueError, match='directories'):
            read_bundle_metadata(tmp_path)
    resolve = Path.resolve
    monkeypatch.setattr(Path, 'resolve', lambda p, *a, **k:
                        tmp_path.parent/'escaped.pt' if p == tmp_path/'weights.pt' else resolve(p, *a, **k))
    with pytest.raises(ValueError, match='escapes'):
        read_bundle_metadata(tmp_path)


@pytest.mark.parametrize('mutation', ['hash', 'schema', 'metadata', 'missing'])
def test_invalid_descriptor_and_changed_bytes_fail_closed(tmp_path, mutation):
    _, envelope = package(tmp_path)
    if mutation == 'hash':
        (tmp_path/'weights.pt').write_bytes(b'changed')
    elif mutation == 'schema':
        envelope['schema_version'] = 2.0
    elif mutation == 'metadata':
        envelope['metadata'] = []
    else:
        (tmp_path/'weights.pt').unlink()
    (tmp_path/'bundle.json').write_text(json.dumps(envelope))
    with pytest.raises((OSError, ValueError)):
        read_bundle_metadata(tmp_path)


def test_classification_snapshot_and_image_path_bytes_inputs_stay_compatible(tmp_path, monkeypatch):
    import torch
    from ml.agrivision_ml import inference
    torch.set_num_threads(1)
    metadata, _ = package(tmp_path)
    loads = []

    def load(source, **kwargs):
        assert kwargs == {'map_location': 'cpu', 'weights_only': True}
        loads.append(source.getvalue() if isinstance(source, BytesIO) else Path(source).read_bytes())
        return {'synthetic': True}

    def initialize(self, metadata, device, load_state, *, allow_experimental_leaf_gate):
        self.metadata, self.labels = metadata, metadata['labels']
        self.device = torch.device('cpu')
        self.transform = lambda image: torch.zeros((3, 2, 2))
        self.model = lambda tensor: torch.tensor([[1., 2.]])
        assert load_state() == {'synthetic': True}

    monkeypatch.setattr(torch, 'load', load)
    monkeypatch.setattr(inference.Predictor, '_initialize', initialize)
    predictor = inference.Predictor(tmp_path, 'cpu')
    stream = BytesIO(); image = Image.new('RGB', (4, 4), 'green'); image.save(stream, 'PNG')
    file = tmp_path/'synthetic.png'; file.write_bytes(stream.getvalue())
    expected = predictor.probabilities(image)
    assert predictor.probabilities(file) == predictor.probabilities(stream) == expected
    assert len(expected) == 2 and sum(expected) == pytest.approx(1.)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'read_bytes', lambda *_: pytest.fail('snapshot may not reopen files'))
        snapshot = inference.Predictor.from_package_bytes(json.dumps(metadata).encode(), b'immutable-synthetic')
        assert snapshot.bundle is None
        assert snapshot.probabilities(image) == expected
    assert loads == [b'synthetic-not-a-checkpoint', b'immutable-synthetic']
    with pytest.raises(ValueError, match='immutable bytes'):
        inference.Predictor.from_package_bytes(bytearray(b'{}'), b'x')
    with pytest.raises(ValueError, match='external OOD'):
        inference.Predictor.from_package_bytes(json.dumps({**metadata, 'ood': {}}).encode(), b'x')


def test_detector_v2_reading_only_uses_a_synthetic_state(tmp_path, monkeypatch):
    import torch
    from ml.agrivision_ml import detection
    metadata = {'task': 'disease_detection', 'crop': 'carrot',
                'architecture': 'fasterrcnn_mobilenet_v3_large_320_fpn',
                'labels': ['carrot_spot'], 'label_names': {'carrot_spot': 'spot'},
                'input_size': 64, 'version': 'synthetic', 'threshold': .8,
                'detector': {'min_size': 64, 'max_size': 128, 'nms_iou_threshold': .5,
                             'max_detections': 10, 'box_format': 'normalized_xyxy',
                             'normalization': 'frozen_batch_norm'}}
    package(tmp_path, metadata)

    class Model:
        def load_state_dict(self, state): assert state == {}
        def to(self, device): return self
        def eval(self): return self

    monkeypatch.setattr(detection, 'build_detector', lambda _: Model())
    monkeypatch.setattr(torch, 'load', lambda *_a, **_k: {})
    assert detection.DetectorPredictor(tmp_path, 'cpu').metadata == metadata
