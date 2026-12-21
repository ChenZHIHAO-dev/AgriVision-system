"""Authenticated zero-choice intake, strict crop/organ routing and correction."""
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app.application import create_app
from app.config import Settings

ROOT = Path(__file__).resolve().parents[2]


def photo(clear=True):
    output = BytesIO()
    pixels = np.random.default_rng(8).integers(30, 210, (300, 400, 3), dtype=np.uint8) if clear else np.full((300, 400, 3), 127, dtype=np.uint8)
    Image.fromarray(pixels).save(output, "PNG")
    return "photo.png", output.getvalue(), "image/png"


def crop_evidence(status="recognized", crop="maize", organ="leaf", organ_status="recognized"):
    return {"status": status, "crop_id": crop if status == "recognized" else None,
            "model_version": "crop-test", "organ": organ, "organ_status": organ_status,
            "organ_source": "model" if organ_status != "unavailable" else "unavailable",
            "organ_score": .99 if organ_status == "recognized" else None,
            "candidates": [{"id": "maize", "name": "玉米", "score": .51 if status == "uncertain" else .99},
                           {"id": "radish", "name": "萝卜", "score": .48 if status == "uncertain" else .005}]}


@pytest.fixture
def system(tmp_path, admin_hash):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models", admin_password_hash=admin_hash))
    with TestClient(app) as client:
        yield app, client


@pytest.mark.parametrize("evidence,ready,expected", [
    (crop_evidence(status="uncertain"), True, "needs_crop_confirmation"),
    (crop_evidence(organ="unknown", organ_status="unavailable"), True, "needs_leaf_photo"),
    (crop_evidence(organ="leaf", organ_status="unvalidated"), True, "needs_leaf_photo"),
    (crop_evidence(organ="edible_organ"), True, "needs_leaf_photo"),
    (crop_evidence(crop="radish"), False, "unsupported_crop_disease"),
    (crop_evidence(status="service_error"), True, "model_error"),
])
def test_unknown_or_unsupported_routes_never_call_a_disease_expert(system, account_headers, evidence, ready, expected):
    app, client = system
    app.state.crop_recognizer.predict = lambda _: evidence
    app.state.registry.metadata = lambda _: {} if ready else None
    app.state.registry.predict = lambda *_: pytest.fail("An uncertain crop/organ reached disease inference")
    headers = account_headers(client)
    response = client.post("/api/cases", headers=headers, files={"file": photo()})
    assert response.status_code == 201
    record = response.json()
    assert record["status"] == expected and record["disease_id"] is None
    receipt = record["recognition"]["image_results"][0]
    assert receipt["routing"]["crop_model_version"] == "crop-test"
    if expected == "needs_crop_confirmation":
        assert len(receipt["routing"]["crop_candidates"]) == 2
        assert record["crop"] is None
    if evidence["organ_status"] != "recognized":
        assert receipt["organ"] == "unknown"
        assert "识别到果实" not in record["title"]


def test_one_photo_is_automatically_routed_only_after_both_heads_match(system, account_headers):
    app, client = system
    calls = []

    def identify(_):
        calls.append("M2")
        return crop_evidence()

    def disease(crop, _):
        calls.append(crop)
        return {"status": "identified", "title": "疑似玉米大斑病", "candidates": [{"id": "maize_northern_leaf_blight", "name": "大斑病", "score": .99}], "disease_id": "maize_northern_leaf_blight", "model_version": "disease-test"}

    app.state.crop_recognizer.predict = identify
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    response = client.post("/api/cases", headers=account_headers(client), files={"file": photo()})
    assert response.status_code == 201
    record = response.json()
    assert calls == ["M2", "maize"] and record["crop"] == "maize"
    assert record["status"] == "identified"
    route = record["recognition"]["image_results"][0]["routing"]
    assert route["disease_crop_id"] == "maize" and route["organ"] == "leaf"


def test_quality_check_and_authentication_precede_crop_inference(system, account_headers):
    app, client = system
    app.state.crop_recognizer.predict = lambda *_: pytest.fail("Quality/authentication gate was bypassed")
    assert client.post("/api/cases", files={"file": photo()}).status_code == 401
    response = client.post("/api/cases", headers=account_headers(client), files={"file": photo(False)})
    assert response.status_code == 201 and response.json()["status"] == "needs_retake"
    assert response.json()["crop"] is None


def test_crop_confirmation_reuses_owned_photo_without_a_second_upload(system, account_headers):
    app, client = system
    calls = []
    app.state.crop_recognizer.predict = lambda _: crop_evidence(status="uncertain")
    app.state.registry.metadata = lambda _: {}

    def disease(crop, _):
        calls.append(crop)
        return {"status": "uncertain", "title": "需要核对症状", "candidates": [], "disease_id": None, "model_version": "disease-test"}

    app.state.registry.predict = disease
    headers = account_headers(client)
    record = client.post("/api/cases", headers=headers, files={"file": photo()}).json()
    image = record["images"][0]
    path = f"/api/cases/{record['id']}/images/{image['id']}/crop"
    assert calls == []
    assert client.post(path, json={"crop": "maize"}).status_code == 401
    assert client.post(path, headers=headers, json={"crop": "../../other"}).status_code == 422
    result = client.post(path, headers=headers, json={"crop": "maize"})
    assert result.status_code == 200 and calls == ["maize"]
    corrected = result.json()
    assert len(corrected["images"]) == 1 and corrected["images"][0]["id"] == image["id"]
    assert corrected["crop"] == "maize"
    assert corrected["recognition"]["image_results"][0]["routing"]["crop_source"] == "user_confirmed"


@pytest.mark.parametrize('ood,rejection', [
    ({'status': 'calibrated', 'method': 'knn', 'score': .7, 'threshold': .2,
      'rejected': True, 'score_direction': 'higher_is_unknown'}, 'crop_ood'),
    ({'status': 'uncalibrated', 'method': 'knn', 'score': .7, 'threshold': None,
      'rejected': None, 'score_direction': 'higher_is_unknown'}, 'crop_ood_uncalibrated'),
])
def test_crop_ood_blocks_expert_even_after_manual_crop_confirmation(system, account_headers, ood, rejection):
    app, client = system
    app.state.crop_recognizer.predict = lambda _: {**crop_evidence(), 'ood': ood}
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = lambda *_: pytest.fail('Crop OOD rejection reached a disease expert')
    headers = account_headers(client)
    record = client.post('/api/cases', headers=headers, files={'file': photo()}).json()
    assert record['status'] == 'uncertain' and record['disease_id'] is None
    receipt = record['recognition']['image_results'][0]
    assert receipt['routing']['crop_ood'] == ood
    assert receipt['rejection_reason'] == rejection
    image = record['images'][0]
    path = f"/api/cases/{record['id']}/images/{image['id']}/crop"
    response = client.post(path, headers=headers, json={'crop': 'maize'})
    assert response.status_code == 200
    corrected = response.json()
    assert corrected['status'] == 'uncertain' and corrected['disease_id'] is None
    receipt = corrected['recognition']['image_results'][0]
    assert receipt['routing']['crop_source'] == 'user_confirmed'
    assert receipt['rejection_reason'] == rejection
