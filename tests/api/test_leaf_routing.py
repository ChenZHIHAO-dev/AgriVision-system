"""Photo routing and optional OOD evidence through the existing authenticated API."""

from io import BytesIO
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app.application import create_app
from app.config import Settings
from app.knowledge import Knowledge
from app.models import ModelRegistry

ROOT = Path(__file__).resolve().parents[2]


def photo():
    output = BytesIO()
    Image.fromarray(np.random.default_rng(7).integers(25, 220, (300, 400, 3), dtype=np.uint8)).save(output, "PNG")
    return ("photo.png", output.getvalue(), "image/png")


@pytest.mark.parametrize("organ", ["edible_organ", "whole_plant"])
def test_declared_nonleaf_photo_and_retry_never_reach_leaf_classifier(tmp_path, admin_hash, account_headers, organ):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models", admin_password_hash=admin_hash))

    def forbidden(*_):
        pytest.fail("Nonleaf photo reached the leaf classifier")

    app.state.registry.predict = forbidden
    with TestClient(app) as client:
        assert client.post("/api/cases", data={"crop": "radish", "organ": organ}, files={"file": photo()}).status_code == 401
        headers = account_headers(client)
        response = client.post("/api/cases", headers=headers, data={"crop": "radish", "organ": organ}, files={"file": photo()})
        assert response.status_code == 201
        record = response.json()
        assert record["status"] == "uncertain" and record["disease_id"] is None
        evidence = record["recognition"]["image_results"][0]
        assert evidence["organ"] == organ and evidence["organ_source"] == "user_confirmed"
        assert evidence["rejection_reason"] == "organ_mismatch"
        assert evidence["candidates"] == []
        assert "未调用叶片" in record["recognition"]["summary"]
        retry = client.post(f"/api/cases/{record['id']}/retry", headers=headers)
        assert retry.status_code == 200 and retry.json()["status"] == "uncertain"


def test_legacy_upload_keeps_unspecified_organ_and_missing_model_state(tmp_path, admin_hash, account_headers):
    with TestClient(create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models", admin_password_hash=admin_hash))) as client:
        response = client.post("/api/cases", headers=account_headers(client), data={"crop": "carrot"}, files={"file": photo()})
        # The named crop does not replace the crop model's leaf check; without that model the photo stops there.
        assert response.status_code == 201 and response.json()["status"] == "needs_model"
        assert response.json()["recognition"]["image_results"][0]["routing"]["stop_reason"] == "crop_model_unavailable"
        evidence = response.json()["recognition"]["image_results"][0]
        # The caller declared no organ and no model verified one: the photo is not a verified leaf.
        assert evidence["organ"] == "unknown" and evidence["organ_source"] == "unavailable"


@pytest.mark.parametrize("ood,rejected,expected_reason", [
    ({"status": "calibrated", "method": "energy", "score": 2.0, "threshold": 1.0, "rejected": True}, True, "ood"),
    ({"status": "uncalibrated", "method": "energy", "score": 2.0, "threshold": None, "rejected": None}, True, "ood_uncalibrated"),
    ({"status": "calibrated", "method": "energy", "score": 0.0, "threshold": 1.0, "rejected": False}, False, None),
])
def test_ood_gate_prevents_high_softmax_from_overriding_rejection(tmp_path, monkeypatch, ood, rejected, expected_reason):
    bundle = tmp_path / "radish"
    bundle.mkdir()
    (bundle / "weights.pt").write_bytes(b"unit-test-predictor-stub")
    metadata = {"crop": "radish", "labels": ["healthy", "radish_downy_mildew"], "label_names": {"healthy": "健康", "radish_downy_mildew": "霜霉病"}, "architecture": "convnext_tiny", "input_size": 224, "validated": True, "threshold": .8, "margin": .2, "version": "test-only", "ood": {"method": "energy"}}
    (bundle / "metadata.json").write_text(json.dumps(metadata), encoding="utf8")
    candidates = [{"id": "radish_downy_mildew", "name": "霜霉病", "score": .999}, {"id": "healthy", "name": "健康", "score": .001}]

    class StubPredictor:
        def __init__(self, *_):
            pass

        def predict(self, _):
            pytest.fail("Configured OOD bundle used legacy predict")

        def predict_with_ood(self, _):
            return {"candidates": candidates, "ood": ood}

    monkeypatch.setattr("ml.agrivision_ml.inference.Predictor", StubPredictor)
    registry = ModelRegistry(Settings(root=ROOT, runtime=tmp_path, models=tmp_path), Knowledge(ROOT))
    result = registry.predict("radish", tmp_path / "unused.png")
    assert result["status"] == ("uncertain" if rejected else "identified")
    assert result["disease_id"] == (None if rejected else "radish_downy_mildew")
    assert result.get("rejection_reason") == expected_reason
    assert result["ood"] == ood


def test_generic_rejection_label_reaches_question_followup_without_diagnosis(tmp_path, monkeypatch):
    from app.evidence import aggregate_images

    bundle = tmp_path / "radish"
    bundle.mkdir()
    (bundle / "weights.pt").write_bytes(b"unit-test-predictor-stub")
    metadata = {"crop": "radish", "labels": ["healthy", "radish_unknown"], "label_names": {"healthy": "健康", "radish_unknown": "未知"}, "architecture": "convnext_tiny", "input_size": 224, "validated": True, "threshold": .8, "margin": .2, "version": "test-only"}
    (bundle / "metadata.json").write_text(json.dumps(metadata), encoding="utf8")

    class StubPredictor:
        def __init__(self, *_):
            pass

        def predict(self, _):
            return [{"id": "radish_unknown", "name": "未知", "score": .999}, {"id": "healthy", "name": "健康", "score": .001}]

    monkeypatch.setattr("ml.agrivision_ml.inference.Predictor", StubPredictor)
    result = ModelRegistry(Settings(root=ROOT, runtime=tmp_path, models=tmp_path), Knowledge(ROOT)).predict("radish", tmp_path / "unused.png")
    assert result["status"] == "uncertain" and result["disease_id"] is None
    assert result["rejection_reason"] == "rejection_label"
    case = {"crop": "radish", "images": [{"id": "one"}], "versions": [{**result, "image_id": "one"}]}
    receipt = aggregate_images(case)["evidence"]
    assert receipt["outcome"] == "outside_supported_scope" and receipt["next_steps"]


@pytest.mark.parametrize("policy,status", [(None, "uncertain"), ("ood_and_confidence", "uncertain"), ("ood_only", "identified"), ("typo", "model_error")])
def test_ood_policy_is_explicit_and_does_not_misreport_joint_coverage(tmp_path, monkeypatch, policy, status):
    bundle = tmp_path / "radish"
    bundle.mkdir()
    (bundle / "weights.pt").write_bytes(b"unit-test-stub")
    metadata = {"crop": "radish", "labels": ["healthy", "radish_downy_mildew"], "label_names": {"healthy": "健康", "radish_downy_mildew": "霜霉病"}, "architecture": "convnext_tiny", "input_size": 224, "validated": True, "threshold": .8, "margin": .2, "version": "test-only", "ood": {"method": "energy"}}
    if policy is not None:
        metadata["decision_policy"] = policy
    (bundle / "metadata.json").write_text(json.dumps(metadata), encoding="utf8")

    class StubPredictor:
        def __init__(self, *_):
            pass

        def predict_with_ood(self, _):
            return {"candidates": [{"id": "radish_downy_mildew", "name": "霜霉病", "score": .6}, {"id": "healthy", "name": "健康", "score": .4}], "ood": {"status": "calibrated", "method": "energy", "score": 0.0, "threshold": 1.0, "rejected": False}}

    monkeypatch.setattr("ml.agrivision_ml.inference.Predictor", StubPredictor)
    result = ModelRegistry(Settings(root=ROOT, runtime=tmp_path, models=tmp_path), Knowledge(ROOT)).predict("radish", tmp_path / "unused.png")
    assert result["status"] == status
    if status != "model_error":
        assert result["confidence_passed"] is False
        assert result["decision_policy"] == (policy or "ood_and_confidence")
