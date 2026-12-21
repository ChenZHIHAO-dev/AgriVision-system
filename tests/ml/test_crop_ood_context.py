"""Real shared-forward crop/organ/OOD on synthetic tensors, without fitting a crop model."""
from dataclasses import replace
import hashlib
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ml.agrivision_ml import inference
from ml.agrivision_ml.ood import KNNIndex, ViMScorer


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 2)
        self.calls = 0

    def forward(self, pixels):
        self.calls += 1
        return self.head(pixels.mean((-1, -2)))


def fixture(tmp_path, monkeypatch, method, with_organ=True):
    metadata = {"task": "crop_identification", "labels": ["maize", "radish"],
                "label_names": {"maize": "Maize", "radish": "Radish"},
                "architecture": "dinov2_vitb14_reg4", "input_size": 64}
    model = TinyVision()
    state = model.state_dict()
    state['head.weight'] = torch.tensor([[4., 0., 0.], [-4., 0., 0.]])
    state['head.bias'] = torch.zeros(2)
    if with_organ:
        metadata['organ_head'] = {"labels": ["leaf", "edible_organ", "whole_plant"],
            "feature_layer": "head", "in_features": 3, "threshold": .8, "margin": .2,
            "temperature": 1., "validated": True, "development_only": False,
            "training_manifest_sha256": "a" * 64, "validation_manifest_sha256": "b" * 64,
            "calibration_split": "val"}
        state['organ_head.weight'], state['organ_head.bias'] = torch.eye(3) * 10, torch.zeros(3)
    weights = tmp_path / 'weights.pt'
    torch.save(state, weights)
    ood = {'method': method, 'threshold': .1, 'calibration_split': 'val', 'temperature': 1.}
    if method in {'knn', 'vim'}:
        path = tmp_path / 'index.npz'
        if method == 'knn':
            KNNIndex(1).fit([[0., 1., 0.], [0., 2., 0.]]).save(path)
        else:
            train = np.array([[10., 1., 0.], [-10., -1., 0.], [9., .2, .1], [-9., -.2, -.1]])
            ViMScorer(1).fit(train, state['head.weight'].numpy(), state['head.bias'].numpy()).save(path)
        ood.update(feature_layer='head', index_file=path.name,
                   index_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   model_weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    metadata['ood'] = ood
    (tmp_path / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    monkeypatch.setattr(inference, 'build_model', lambda *_args, **_kwargs: TinyVision())
    stream = BytesIO()
    Image.new('RGB', (80, 64), 'red').save(stream, 'PNG')
    return inference.Predictor(tmp_path, 'cpu'), stream


@pytest.mark.parametrize('method', ['msp', 'energy', 'knn', 'vim'])
@pytest.mark.parametrize('with_organ', [True, False])
def test_crop_context_executes_one_backbone_and_returns_real_ood(tmp_path, monkeypatch, method, with_organ):
    predictor, stream = fixture(tmp_path, monkeypatch, method, with_organ)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    result = predictor.predict_context(stream)
    assert predictor.model.calls == 1
    assert not predictor.model.head._forward_pre_hooks
    assert result['ood']['method'] == method and result['ood']['status'] == 'calibrated'
    assert result['ood']['rejected'] is (result['ood']['score'] > .1)
    if with_organ:
        assert result['organ'] == 'leaf' and result['organ_status'] == 'recognized'
    else:
        assert result['organ'] == 'unknown' and result['organ_status'] == 'unavailable'
    if method == 'knn':
        assert result['candidates'][0]['score'] > .99 and result['ood']['rejected']
    direct = predictor.predict_with_ood(stream)
    assert predictor.model.calls == 2 and direct['candidates'] == result['candidates']
    assert direct['ood'] == result['ood']
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_crop_context_rejects_different_organ_and_ood_feature_layers(tmp_path, monkeypatch):
    predictor, stream = fixture(tmp_path, monkeypatch, 'knn')
    predictor._organ_runtime = replace(predictor._organ_runtime, feature_layer=nn.Linear(3, 2))
    with pytest.raises(ValueError, match='must share'):
        predictor.predict_context(stream)
    assert predictor.model.calls == 0


def test_crop_context_cannot_silently_ignore_a_corrupt_ood_index(tmp_path, monkeypatch):
    predictor, stream = fixture(tmp_path, monkeypatch, 'knn')
    (tmp_path / 'index.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='index_sha256 mismatch'):
        predictor.predict_context(stream)
    assert predictor.model.calls == 0
    assert predictor.predict(stream)
    assert predictor.model.calls == 1


def test_disabled_leaf_gate_preserves_legacy_context_even_with_invalid_optional_metadata(tmp_path, monkeypatch):
    from ml.agrivision_ml import leaf_gate
    baseline, stream = fixture(tmp_path, monkeypatch, 'energy')
    expected = baseline.predict_context(stream)
    metadata = dict(baseline.metadata, leaf_gate='invalid-and-never-read-when-disabled')
    (tmp_path/'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    monkeypatch.setattr(leaf_gate, 'load_leaf_gate', lambda *_args, **_kwargs: pytest.fail('Disabled path read new evidence'))
    predictor = inference.Predictor(tmp_path, 'cpu')
    assert predictor.predict_context(stream) == expected
    assert predictor.model.calls == 1


def test_selective_leaf_context_shares_one_backbone_and_unrounded_organ_head(tmp_path, monkeypatch):
    from ml.agrivision_ml.leaf_gate import LeafGateRuntime
    predictor, stream = fixture(tmp_path, monkeypatch, 'energy')
    predictor._organ_runtime = replace(predictor._organ_runtime, validated=False, development_only=True)
    predictor._leaf_gate_runtime = LeafGateRuntime(tuple(predictor.labels), ('leaf', 'edible_organ', 'whole_plant'),
        ('maize',), {'temperature': 1., 'threshold': .8, 'margin': .2, 'rejection_labels': []},
        {'method': 'energy', 'threshold': .1}, {})
    organ_calls = []
    handle = predictor.model.organ_head.register_forward_hook(lambda *_: organ_calls.append(1))
    try:
        result = predictor.predict_context(stream)
        assert predictor.model.calls == 1 and len(organ_calls) == 1
        assert result['organ'] == 'leaf' and result['organ_status'] == 'recognized'
        assert predictor._organ_runtime.validated is False
        assert predictor._organ_runtime.development_only is True
        monkeypatch.setattr(predictor, '_ood_evidence', lambda *_: {'status': 'calibrated', 'method': 'energy',
            'score': .2, 'threshold': .1, 'rejected': True, 'score_direction': 'higher_is_unknown'})
        rejected = predictor.predict_context(stream)
        assert predictor.model.calls == 2 and len(organ_calls) == 2
        assert rejected['organ'] == 'unknown' and rejected['organ_status'] == 'unvalidated'
    finally:
        handle.remove()


def test_explicit_predictor_optin_calls_the_bound_evidence_loader(tmp_path, monkeypatch):
    from ml.agrivision_ml import leaf_gate
    _baseline, stream = fixture(tmp_path, monkeypatch, 'energy')
    calls = []
    def load(bundle, metadata, state, *, allow_experimental_leaf_gate):
        calls.append((bundle, allow_experimental_leaf_gate))
        assert metadata['task'] == 'crop_identification' and 'organ_head.weight' in state
        return None  # No optional declaration keeps the original path.
    monkeypatch.setattr(leaf_gate, 'load_leaf_gate', load)
    predictor = inference.Predictor(tmp_path, 'cpu', allow_experimental_leaf_gate=True)
    assert calls == [(tmp_path.resolve(), True)]
    assert predictor.predict_context(stream)['organ_status'] == 'recognized'
