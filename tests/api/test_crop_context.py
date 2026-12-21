"""Shared crop/organ inference is optional and never inferred from crop ID."""
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.crop_recognition import CropRecognizer
from app.schemas import CropConfirmation
from ml.agrivision_ml import inference


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def recognizer(tmp_path):
    runtime = CropRecognizer(SimpleNamespace(root=ROOT, models=tmp_path / "models", device="cpu",
                                             allow_experimental_models=False))
    runtime.bundle.mkdir(parents=True)
    metadata = {"task": "crop_identification", "architecture": "mobilenet_v3_small",
                "labels": ["radish", "maize"], "label_names": {"radish": "Radish", "maize": "Maize"},
                "version": "synthetic", "input_size": 64, "threshold": .8, "margin": .2,
                "validated": True}
    runtime.metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    runtime.weights.write_bytes(b"synthetic stub; never loaded")
    return runtime, metadata


def test_legacy_adapter_explicitly_reports_organ_unavailable(recognizer, monkeypatch):
    runtime, metadata = recognizer

    class Legacy:
        def __init__(self, *_):
            self.metadata = metadata

        def predict(self, _):
            return [{"id": "radish", "score": .99}, {"id": "maize", "score": .01}]

    monkeypatch.setattr(inference, "Predictor", Legacy)
    result = runtime.predict(BytesIO(b"stub"))
    assert result.status == "recognized" and result.crop_id == "radish"
    assert result.organ == "unknown" and result.organ_source == "unavailable"
    assert result.organ_status == "unavailable" and result.organ_score is None and result.organ_candidates == []
    assert 'ood' not in result.model_dump() and 'rejection_reason' not in result.model_dump()


@pytest.mark.parametrize("organ,status", [("leaf", "recognized"), ("edible_organ", "recognized"),
                                           ("unknown", "uncertain"), ("unknown", "unvalidated")])
def test_new_adapter_returns_one_crop_and_organ_context_without_second_predict(recognizer, monkeypatch, organ, status):
    runtime, metadata = recognizer
    calls = []

    class Joint:
        def __init__(self, *_):
            self.metadata = metadata

        def predict(self, _):
            pytest.fail("joint prediction must not call the backbone again")

        def predict_context(self, image):
            calls.append(image)
            return {"candidates": [{"id": "radish", "score": .99}, {"id": "maize", "score": .01}],
                    "organ": organ, "organ_source": "model", "organ_status": status,
                    "organ_score": .95, "organ_candidates": [{"id": "leaf", "score": .95},
                                                               {"id": "edible_organ", "score": .03},
                                                               {"id": "whole_plant", "score": .02}]}

    monkeypatch.setattr(inference, "Predictor", Joint)
    stream = BytesIO(b"stub")
    result = runtime.predict(stream)
    assert calls == [stream] and result.crop_id == "radish"
    assert result.organ == organ and result.organ_status == status and result.organ_source == "model"
    assert result.organ_candidates[0].id == "leaf" and result.organ_score == .95


@pytest.mark.parametrize('status,score,threshold,rejected,expected,reason', [
    ('calibrated', .1, .2, False, 'recognized', None),
    ('calibrated', .3, .2, True, 'uncertain', 'ood'),
    ('uncalibrated', .3, None, None, 'uncertain', 'ood_uncalibrated'),
])
def test_joint_crop_ood_is_exposed_and_controls_crop_acceptance(
    recognizer, monkeypatch, status, score, threshold, rejected, expected, reason,
):
    runtime, metadata = recognizer
    metadata['ood'] = dict(method='knn', threshold=threshold)
    runtime.metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
    evidence = dict(method='knn', score=score, threshold=threshold, rejected=rejected,
                    status=status, score_direction='higher_is_unknown')
    calls = []

    class Joint:
        def __init__(self, *_):
            self.metadata = metadata

        def predict_context(self, image):
            calls.append(image)
            return {'candidates': [{'id': 'radish', 'score': .99}, {'id': 'maize', 'score': .01}],
                    'organ': 'leaf', 'organ_source': 'model', 'organ_status': 'recognized',
                    'organ_score': .99, 'organ_candidates': [], 'ood': evidence}

    monkeypatch.setattr(inference, 'Predictor', Joint)
    stream = BytesIO(b'stub')
    result = runtime.predict(stream)
    assert calls == [stream] and result.status == expected
    assert result.crop_id == ('radish' if expected == 'recognized' else None)
    assert result.ood.model_dump() == evidence
    assert result.rejection_reason == reason
    assert result.model_dump()['ood'] == evidence


@pytest.mark.parametrize('problem', ['missing', 'wrong_method', 'inconsistent_rejection'])
def test_configured_crop_ood_cannot_be_missing_or_fabricated(recognizer, monkeypatch, problem):
    runtime, metadata = recognizer
    metadata['ood'] = dict(method='knn', threshold=.2)
    runtime.metadata_path.write_text(json.dumps(metadata), encoding='utf-8')

    class Joint:
        def __init__(self, *_):
            self.metadata = metadata

        def predict_context(self, _):
            result = {'candidates': [{'id': 'radish', 'score': .99}, {'id': 'maize', 'score': .01}],
                      'organ': 'leaf', 'organ_source': 'model', 'organ_status': 'recognized',
                      'organ_score': .99, 'organ_candidates': []}
            if problem != 'missing':
                result['ood'] = dict(method='vim' if problem == 'wrong_method' else 'knn',
                    status='calibrated', score=.9, threshold=.2, rejected=False,
                    score_direction='higher_is_unknown')
            return result

    monkeypatch.setattr(inference, 'Predictor', Joint)
    result = runtime.predict(BytesIO(b'stub'))
    assert result.status == 'service_error' and result.crop_id is None


@pytest.mark.parametrize("crop", ["radish", "maize", "sweet_potato"])
def test_post_upload_crop_confirmation_preserves_canonical_id(crop):
    assert CropConfirmation(crop=crop).crop == crop


@pytest.mark.parametrize("crop", ["a", "Radish", "radish leaf", "../radish", "1radish", "a" * 41])
def test_post_upload_crop_confirmation_rejects_noncanonical_id(crop):
    with pytest.raises(ValueError):
        CropConfirmation(crop=crop)
