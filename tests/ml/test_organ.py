"""Synthetic tensors only; no new organ truth labels or real model fitting."""
import copy
from io import BytesIO
import json

from PIL import Image
import pytest
import torch
from torch import nn

from ml.agrivision_ml.organ import load_organ_head, unavailable_organ
from ml.agrivision_ml import inference


class TinyCrop(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 2)

    def forward(self, features):
        return self.head(features)


def fixture(validated=True, development_only=False):
    model = TinyCrop()
    config = {
        "labels": ["leaf", "edible_organ", "whole_plant"], "feature_layer": "head", "in_features": 3,
        "threshold": .8, "margin": .2, "temperature": 1.,
        "validated": validated, "development_only": development_only,
        "training_manifest_sha256": "a" * 64,
        "validation_manifest_sha256": "b" * 64, "calibration_split": "val",
    }
    metadata = {"task": "crop_identification", "labels": ["radish", "maize"], "organ_head": config}
    state = {**model.state_dict(), "organ_head.weight": torch.eye(3) * 10, "organ_head.bias": torch.zeros(3)}
    return model, metadata, state


def test_legacy_bundle_has_no_invented_organ():
    model = TinyCrop()
    assert load_organ_head(model, {"labels": ["radish", "maize"]}, model.state_dict()) is None
    assert not hasattr(model, "organ_head")
    assert unavailable_organ() == {"organ": "unknown", "organ_source": "unavailable",
                                    "organ_status": "unavailable", "organ_score": None, "organ_candidates": []}


def test_saved_head_loads_without_random_initialization_and_preserves_crop_output():
    model, metadata, state = fixture()
    features = torch.tensor([[1., 0., 0.]])
    crop_before = model(features)
    rng_before = torch.get_rng_state().clone()
    metadata_before = copy.deepcopy(metadata)
    runtime = load_organ_head(model, metadata, state)
    assert torch.equal(torch.get_rng_state(), rng_before)
    model.load_state_dict(state, strict=True)
    torch.testing.assert_close(model(features), crop_before)
    result = runtime.predict(features)
    assert result["organ"] == "leaf" and result["organ_source"] == "model"
    assert result["organ_status"] == "recognized" and result["organ_score"] > .99
    assert metadata == metadata_before
    assert set(model.state_dict()) == set(state)


@pytest.mark.parametrize("features,organ", [([0., 1., 0.], "edible_organ"), ([0., 0., 1.], "whole_plant")])
def test_organ_comes_from_shared_features_not_crop_identity(features, organ):
    model, metadata, state = fixture()
    runtime = load_organ_head(model, metadata, state)
    assert runtime.predict([features])["organ"] == organ


@pytest.mark.parametrize("validated,development_only", [(False, False), (True, True), (False, True)])
def test_unvalidated_or_development_head_cannot_claim_a_specific_organ(validated, development_only):
    model, metadata, state = fixture(validated, development_only)
    result = load_organ_head(model, metadata, state).predict([[1., 0., 0.]])
    assert result["organ"] == "unknown" and result["organ_status"] == "unvalidated"
    assert result["organ_source"] == "model" and result["organ_candidates"]


def test_weak_organ_evidence_is_unknown():
    model, metadata, state = fixture()
    result = load_organ_head(model, metadata, state).predict([[0., 0., 0.]])
    assert result["organ"] == "unknown" and result["organ_status"] == "uncertain"


def test_unrepresentable_temperature_scaling_fails_instead_of_returning_nan_scores():
    model, metadata, state = fixture()
    metadata["organ_head"]["temperature"] = 1e-300
    runtime = load_organ_head(model, metadata, state)
    with pytest.raises(ValueError, match="probabilities"):
        runtime.predict([[1., 0., 0.]])


@pytest.mark.parametrize("key,value", [
    ("labels", ["leaf", "leaf", "whole_plant"]), ("labels", ["leaf", "root", "whole_plant"]),
    ("feature_layer", "../head"), ("feature_layer", "head/missing"), ("feature_layer", "missing"),
    ("in_features", 4), ("in_features", True), ("threshold", float("nan")), ("threshold", 1.),
    ("margin", -.1), ("temperature", 0), ("validated", "true"), ("development_only", 1),
    ("training_manifest_sha256", None), ("validation_manifest_sha256", "unknown"),
    ("calibration_split", "test"),
])
def test_organ_metadata_must_be_explicit_and_dimensionally_valid(key, value):
    model, metadata, state = fixture()
    metadata["organ_head"][key] = value
    with pytest.raises(ValueError):
        load_organ_head(model, metadata, state)
    assert not hasattr(model, "organ_head")


@pytest.mark.parametrize("change", ["missing", "extra", "shape", "nan", "dtype", "unannounced"])
def test_bad_or_missing_trained_weights_never_fall_back_to_random_head(change):
    model, metadata, state = fixture()
    if change == "missing":
        state.pop("organ_head.bias")
    elif change == "extra":
        state["organ_head.other"] = torch.zeros(1)
    elif change == "shape":
        state["organ_head.weight"] = torch.zeros(3, 4)
    elif change == "nan":
        state["organ_head.bias"][0] = float("nan")
    elif change == "dtype":
        state["organ_head.weight"] = state["organ_head.weight"].double()
    else:
        metadata.pop("organ_head")
    with pytest.raises(ValueError):
        load_organ_head(model, metadata, state)
    assert not hasattr(model, "organ_head")


@pytest.mark.parametrize("features", [[[float("nan"), 0., 0.]], [[1., 2.]], [[1., 0., 0.], [0., 1., 0.]]])
def test_organ_runtime_rejects_nonfinite_or_non_single_image_features(features):
    model, metadata, state = fixture()
    runtime = load_organ_head(model, metadata, state)
    with pytest.raises(ValueError, match="Organ features"):
        runtime.predict(features)


class TinyVision(TinyCrop):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        return self.head(inputs.mean((-1, -2)))


@pytest.mark.parametrize("with_head", [True, False])
def test_predict_context_uses_one_backbone_and_legacy_predict_contract(tmp_path, monkeypatch, with_head):
    model, metadata, state = fixture()
    metadata.update(architecture="convnext_tiny", input_size=64,
                    label_names={"radish": "Radish", "maize": "Maize"})
    if not with_head:
        metadata.pop("organ_head")
        state = model.state_dict()
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    torch.save(state, tmp_path / "weights.pt")
    monkeypatch.setattr(inference, "build_model", lambda *args, **kwargs: TinyVision())
    predictor = inference.Predictor(tmp_path, "cpu")
    photo = BytesIO()
    Image.new("RGB", (40, 60), "red").save(photo, format="PNG")
    photo.seek(5)
    result = predictor.predict_context(photo)
    assert predictor.model.calls == 1 and photo.tell() == 5
    assert not predictor.model.head._forward_pre_hooks
    if with_head:
        assert result["organ"] == "leaf" and result["organ_source"] == "model"
        assert result["organ_status"] == "recognized"
    else:
        assert {key: result[key] for key in unavailable_organ()} == unavailable_organ()
    assert predictor.predict(photo) == result["candidates"]
    assert predictor.model.calls == 2
    assert json.loads((tmp_path / "metadata.json").read_text()) == metadata
