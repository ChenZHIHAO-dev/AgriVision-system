from io import BytesIO
import hashlib
import json
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ml.agrivision_ml import inference, linear_probe as module, model


def fixture(tmp_path, monkeypatch):
    bundle = tmp_path / 'parent'
    bundle.mkdir()
    (bundle / 'weights.pt').write_bytes(b'synthetic parent bytes, no real model')
    metadata = {'labels': ['a', 'b'], 'architecture': 'synthetic', 'input_size': 16, 'resize': 'letterbox',
                'weights_sha256': hashlib.sha256((bundle / 'weights.pt').read_bytes()).hexdigest(),
                'organ_head': {'quality_gate_passed': False, 'validated': False}}
    (bundle / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    def png(color):
        stream = BytesIO()
        Image.new('RGB', (7, 6), color).save(stream, 'PNG')
        return stream.getvalue()
    first, second = png((11, 37, 89)), png((59, 7, 31))
    with zipfile.ZipFile(tmp_path / 'images.zip', 'w') as archive:
        archive.writestr('leaf.png', first)
    (tmp_path / 'flat.png').write_bytes(second)
    rows = [
        {'path': 'images.zip!/leaf.png', 'archive': 'images.zip', 'member': 'leaf.png',
         'crop_box': '[1,1,4,5]', 'label': 'd', 'split': 'train', 'group': 'train-1', 'sha256': hashlib.sha256(first).hexdigest()},
        {'path': 'flat.png', 'label': 'b', 'split': 'val', 'group': 'val-1', 'sha256': hashlib.sha256(second).hexdigest()},
    ]
    observed = {'forwards': 0, 'sizes': [], 'constructions': 0}
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 2))
        def forward(self, value):
            observed['forwards'] += 1
            value = torch.cat((value, value.sum(1, keepdim=True)), 1)
            return self.head(value)
    class FakePredictor:
        def __init__(self, path, device):
            assert path == bundle and device == 'cpu'
            observed['constructions'] += 1
            self.metadata, self.device = metadata, torch.device('cpu')
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(17)
                self.model = Network().eval()
        def transform(self, image):
            observed['sizes'].append(image.size)
            return torch.tensor(list(image.getpixel((0, 0))), dtype=torch.float32)
    monkeypatch.setattr(inference, 'Predictor', FakePredictor)
    monkeypatch.setattr(model, 'classification_head', lambda network, _architecture: network.head)
    monkeypatch.setattr(torch.cuda, '_lazy_init', lambda: pytest.fail('Synthetic parent extraction must not initialize CUDA'))
    return bundle, metadata, rows, observed


def test_parent_raw_affine_features_keep_parent2_logits_and_target4_coordinates(tmp_path, monkeypatch):
    bundle, metadata, rows, observed = fixture(tmp_path, monkeypatch)
    original_metadata = (bundle / 'metadata.json').read_bytes()
    result = module.encode_parent_bundle(bundle, tmp_path, rows, ['a', 'b', 'c', 'd'], batch_size=8)
    assert observed['constructions'] == observed['forwards'] == 1
    assert observed['sizes'] == [(3, 4), (7, 6)]  # archive ROI, then ordinary file
    assert result['x'].shape == (2, 4)
    assert result['parent_logits'].shape == (2, 2)
    np.testing.assert_array_equal(result['y'], [3, 1])
    np.testing.assert_allclose(result['x'] @ result['parent_weight'].T + result['parent_bias'], result['parent_logits'], atol=1e-5)
    # A raw LayerNorm vector has norm sqrt(4); it was not silently unit-normalized.
    np.testing.assert_allclose(np.linalg.norm(result['x'], axis=1), 2., atol=1e-5)
    assert result['identity']['target_labels'] == ['a', 'b', 'c', 'd']
    assert result['identity']['parent_logit_labels'] == metadata['labels']
    assert result['identity']['feature_layer'] == 'head.1'
    assert result['identity']['parent_tensors_unchanged'] is True
    assert result['identity']['organ_flags_promoted'] is False
    assert (bundle / 'metadata.json').read_bytes() == original_metadata


@pytest.mark.parametrize('failure', ['sealed_test', 'label_order', 'checkpoint', 'duplicate_parent'])
def test_parent_preflight_rejects_unsafe_coordinates_before_constructing_model(tmp_path, monkeypatch, failure):
    bundle, _metadata, rows, observed = fixture(tmp_path, monkeypatch)
    labels = ['a', 'b', 'c', 'd']
    if failure == 'sealed_test':
        rows[0]['split'] = 'test'
    elif failure == 'label_order':
        labels = ['b', 'a', 'c', 'd']
    elif failure == 'checkpoint':
        (bundle / 'weights.pt').write_bytes(b'changed bytes')
    else:
        rows[1]['sha256'] = rows[0]['sha256']
    with pytest.raises(ValueError):
        module.encode_parent_bundle(bundle, tmp_path, rows, labels)
    assert observed['constructions'] == 0


def test_parent_export_detects_mutated_tensor_and_restores_backend_settings(tmp_path, monkeypatch):
    bundle, _metadata, rows, _observed = fixture(tmp_path, monkeypatch)
    actual = module.backbone_digest
    calls = []
    def mismatch(network):
        calls.append(1)
        return actual(network) if len(calls) == 1 else 'changed'
    monkeypatch.setattr(module, 'backbone_digest', mismatch)
    before = module.backend_precision()
    with pytest.raises(ValueError, match='tensor changed'):
        module.encode_parent_bundle(bundle, tmp_path, rows, ['a', 'b', 'c', 'd'])
    assert module.backend_precision() == before
