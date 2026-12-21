"""Authenticated zero-choice intake, strict crop/organ routing and correction."""
import json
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


def test_confident_crop_waits_for_the_user_by_default_and_never_submits_the_top_crop(system, account_headers):
    app, client = system
    calls = []

    def identify(_):
        calls.append("M2")
        return crop_evidence()

    app.state.crop_recognizer.predict = identify
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = lambda *_: pytest.fail("Automatic routing is off by default")
    assert client.get("/api/meta").json()["auto_routing"] is False
    record = client.post("/api/cases", headers=account_headers(client), files={"file": photo()}).json()
    assert calls == ["M2"]
    assert record["status"] == "awaiting_crop_confirmation" and record["disease_id"] is None
    assert record["candidates"] == [] and record["crop"] == "maize"
    route = record["recognition"]["image_results"][0]["routing"]
    assert route["crop_source"] == "model" and route["decision"] == "auto_routing_disabled"
    assert route["stop_reason"] == "awaiting_user_confirmation" and route["expert_ready"] is True
    assert route["crop_score"] == .99 and route["crop_candidates"][0]["id"] == "maize"
    assert route["organ"] == "leaf" and route["organ_verified"] is True and route["organ_score"] == .99
    assert "disease_crop_id" not in route and record["model_version"] is None


def test_one_photo_is_automatically_routed_only_after_both_heads_match(tmp_path, admin_hash, account_headers):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
        admin_password_hash=admin_hash, auto_routing=True))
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
    with TestClient(app) as client:
        response = client.post("/api/cases", headers=account_headers(client), files={"file": photo()})
    assert response.status_code == 201
    record = response.json()
    assert calls == ["M2", "maize"] and record["crop"] == "maize"
    assert client_meta(app)["auto_routing"] is True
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


def client_meta(app):
    with TestClient(app) as client:
        return client.get("/api/meta").json()


@pytest.mark.parametrize('ood,rejection', [
    ({'status': 'calibrated', 'method': 'knn', 'score': .7, 'threshold': .2,
      'rejected': True, 'score_direction': 'higher_is_unknown'}, 'crop_ood'),
    ({'status': 'uncalibrated', 'method': 'knn', 'score': .7, 'threshold': None,
      'rejected': None, 'score_direction': 'higher_is_unknown'}, 'crop_ood_uncalibrated'),
])
def test_crop_ood_blocks_automatic_delivery_but_a_manual_crop_choice_replaces_it(system, account_headers, ood, rejection):
    app, client = system
    app.state.crop_recognizer.predict = lambda _: {**crop_evidence(), 'ood': ood}
    app.state.registry.metadata = lambda _: {}
    calls = []

    def disease(crop, _):
        calls.append(crop)
        return {"status": "identified", "title": "疑似玉米大斑病", "candidates": [{"id": "maize_northern_leaf_blight", "name": "大斑病", "score": .99}], "disease_id": "maize_northern_leaf_blight", "model_version": "disease-test"}

    app.state.registry.predict = disease
    headers = account_headers(client)
    record = client.post('/api/cases', headers=headers, files={'file': photo()}).json()
    assert record['status'] == 'uncertain' and record['disease_id'] is None
    receipt = record['recognition']['image_results'][0]
    assert receipt['routing']['crop_ood'] == ood
    assert receipt['rejection_reason'] == rejection
    if rejection == 'crop_ood':
        # A photo the crop model cannot place is named as such, with a retake or crop hint.
        assert record['recognition']['outcome'] == 'crop_out_of_scope'
        assert '不是植物' in record['title'] and '裁剪' in record['title']
        assert record['recognition']['next_steps'] == ['重新拍摄单一的作物叶片，或裁剪出叶片部分后上传；也可以手动选择作物']
    image = record['images'][0]
    path = f"/api/cases/{record['id']}/images/{image['id']}/crop"
    response = client.post(path, headers=headers, json={'crop': 'maize'})
    assert response.status_code == 200
    corrected = response.json()
    assert corrected['status'] == 'identified' and corrected['disease_id'] == 'maize_northern_leaf_blight'
    assert calls == ['maize']
    receipt = corrected['recognition']['image_results'][0]
    assert receipt['routing']['crop_source'] == 'user_confirmed'
    # The choice replaces the crop check; the model's own evidence stays traceable.
    assert receipt['routing']['crop_ood_skipped'] is True and receipt['routing']['crop_ood'] == ood
    assert receipt['rejection_reason'] is None and 'crop_ood' not in corrected


def expert(accepted=True, maize_only=None):
    calls = []

    def disease(crop, _):
        calls.append(crop)
        if not accepted:
            return {"status": "uncertain", "title": "可能属于本版未覆盖的症状，请补充资料复核", "candidates": [],
                    "disease_id": None, "model_version": "disease-test", "rejection_reason": "ood",
                    "ood": {"status": "calibrated", "method": "msp", "score": .9, "threshold": .3, "rejected": True}}
        return {"status": "identified", "title": "疑似玉米大斑病", "candidates": [{"id": "maize_northern_leaf_blight", "name": "大斑病", "score": .99}],
                "disease_id": "maize_northern_leaf_blight", "model_version": "disease-test",
                **(maize_only if crop == "maize" and maize_only else {})}

    return calls, disease


def uploaded(app, client, account_headers, evidence=None):
    """Upload a clear photo; the crop model answers `evidence` and only maize has an expert."""
    app.state.crop_recognizer.predict = lambda _: evidence or crop_evidence(status="uncertain")
    app.state.registry.metadata = lambda crop: {} if crop == "maize" else None
    record = client.post("/api/cases", headers=account_headers(client), files={"file": photo()}).json()
    return record, f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"


def test_uncertain_crop_offers_a_choice_and_only_the_chosen_crop_reaches_the_expert(system, account_headers):
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers)
    assert record["status"] == "needs_crop_confirmation" and record["crop"] is None
    route = record["recognition"]["image_results"][0]["routing"]
    assert [item["id"] for item in route["crop_candidates"]] == ["maize", "radish"] and calls == []
    chosen = client.post(path, headers=account_headers(client), json={"crop": "radish"}).json()
    # radish is offered by the crop model but has no expert: the choice is kept, nothing is invented.
    assert chosen["status"] == "unsupported_crop_disease" and chosen["crop"] == "radish"
    assert chosen["title"] == "暂不支持萝卜的病害识别，可继续描述症状" and calls == []
    chosen = client.post(path, headers=account_headers(client), json={"crop": "maize"}).json()
    assert chosen["status"] == "identified" and chosen["crop"] == "maize" and calls == ["maize"]


def test_unsure_choice_is_recorded_without_assuming_a_crop_or_running_a_model(system, account_headers):
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers)
    declined = client.post(path, headers=account_headers(client), json={"crop": "other"})
    assert declined.status_code == 200
    assert declined.json()["status"] == "needs_crop_confirmation" and declined.json()["crop"] is None
    assert calls == []
    event = app.state.crop_feedback.pending()[-1]
    assert event["kind"] == "declined" and event["new_selection"] == {"crop_id": None}
    assert event["inference"]["expert_called"] is False and event["review"] == "unverified"
    assert client.post(path, headers=account_headers(client), json={"crop": "../../other"}).status_code == 422


@pytest.mark.parametrize("evidence,status,reason", [
    (crop_evidence(organ="edible_organ"), "needs_leaf_photo", "organ_mismatch"),
    (crop_evidence(organ="unknown", organ_status="unavailable"), "needs_leaf_photo", "organ_unavailable"),
    (crop_evidence(organ="leaf", organ_status="unvalidated"), "needs_leaf_photo", "organ_uncertain"),
])
def test_a_manual_crop_choice_does_not_bypass_the_organ_check(system, account_headers, evidence, status, reason):
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers, evidence)
    result = client.post(path, headers=account_headers(client), json={"crop": "maize"}).json()
    assert result["status"] == status and calls == []
    route = result["recognition"]["image_results"][0]["routing"]
    assert route["crop_source"] == "user_confirmed" and route["decision"] == reason
    assert route["organ_source"] != "user_confirmed" and route["organ_verified"] is (reason == "organ_mismatch")
    if reason == "organ_mismatch":
        assert "识别到果实或根" in result["title"] and route["stop_reason"] == "organ_not_leaf"
    else:
        # The organ head is unvalidated: this is reported as unavailable verification, not as a retake request.
        assert result["title"] == "已确认玉米，当前暂无法验证叶片，病害识别暂不可用"
        assert route["stop_reason"] == "organ_not_model_certified"
        receipt = result["recognition"]
        assert receipt["outcome"] == "organ_not_verified" and "补拍" not in "".join(receipt["next_steps"])


def test_expert_rejection_of_an_unknown_disorder_still_applies_after_a_manual_choice(system, account_headers):
    app, client = system
    calls, disease = expert(accepted=False)
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers)
    result = client.post(path, headers=account_headers(client), json={"crop": "maize"}).json()
    assert calls == ["maize"] and result["status"] == "uncertain" and result["disease_id"] is None
    assert result["recognition"]["outcome"] == "outside_supported_scope"


def test_a_correction_clears_the_earlier_disease_result_and_keeps_an_unverified_feedback_event(
    tmp_path, admin_hash, account_headers
):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                              admin_password_hash=admin_hash, auto_routing=True))
    calls, disease = expert(maize_only={"decision_policy": "ood_and_confidence", "confidence_passed": True,
                            "ood": {"status": "calibrated", "method": "msp", "score": .1, "threshold": .3, "rejected": False}})
    app.state.registry.predict = disease
    with TestClient(app) as client:
        headers = account_headers(client)
        record, path = uploaded(app, client, account_headers, crop_evidence())
        first = record["versions"][-1]["request_id"]
        assert record["status"] == "identified" and record["disease_id"] and "ood" in record
        app.state.registry.metadata = lambda _: {"version": "expert-2", "threshold": .7, "margin": .12}
        result = client.post(path, headers=headers, json={"crop": "wheat"})
    assert result.status_code == 200
    corrected = result.json()
    # Only the newly chosen expert ran; no field of the earlier disease answer survives on the record.
    assert calls == ["maize", "wheat"] and corrected["crop"] == "wheat"
    for key in ("ood", "decision_policy", "confidence_passed"):
        assert key not in corrected
    assert corrected["disease_id"] == "maize_northern_leaf_blight" and corrected["model_version"] == "disease-test"
    event, = app.state.crop_feedback.pending()
    assert event["kind"] == "corrected" and event["review"] == "unverified"
    assert event["original_request_id"] == first and event["new_request_id"] == corrected["versions"][-1]["request_id"]
    assert event["original_prediction"] == {
        "crop_id": "maize", "crop_name": "玉米", "score": .99,
        "candidates": [{"id": "maize", "name": "玉米", "score": .99}, {"id": "radish", "name": "萝卜", "score": .005}],
        "model_version": "crop-test"}
    assert event["previous_selection"] == {"crop_id": "maize", "source": "model"}
    assert event["new_selection"] == {"crop_id": "wheat"}
    assert event["routing_reason"] == {"decision": "routed", "stop_reason": None}
    assert event["model_thresholds"]["expert"] == {"version": "expert-2", "threshold": .7, "margin": .12, "decision_policy": None}
    assert event["inference"] == {"status": "identified", "rejection_reason": None, "expert_called": True,
                                  "crop_ood_skipped": False, "expert_version": "disease-test"}
    stored = json.dumps(event)
    for identifier in (record["id"], record["images"][0]["id"], "u_dev-admin", headers["Authorization"]):
        assert identifier not in stored


def test_correction_requires_the_original_photo_to_still_be_available(system, account_headers):
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers)
    stored = app.state.store.get("u_dev-admin", record["id"])
    (app.state.store.path.parent / "images" / record["id"] / (stored["images"][0]["id"] + ".jpg")).unlink()
    response = client.post(path, headers=account_headers(client), json={"crop": "maize"})
    assert response.status_code == 410 and response.json()["detail"] == "原始照片已不可用，请重新上传"
    assert calls == [] and app.state.crop_feedback.pending() == []


def test_repeating_the_same_crop_choice_runs_nothing_and_a_stale_correction_cannot_overwrite(system, account_headers):
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers, crop_evidence(organ="unknown", organ_status="unavailable"))
    headers = account_headers(client)
    first = client.post(path, headers=headers, json={"crop": "maize"}).json()
    assert calls == [] and len(first["versions"]) == 2
    again = client.post(path, headers=headers, json={"crop": "maize"})
    assert again.status_code == 200 and again.json()["updated_at"] == first["updated_at"]
    assert len(again.json()["versions"]) == 2 and len(app.state.crop_feedback.pending()) == 1
    # A request based on a result that was already replaced is refused, not applied.
    stale = client.post(path, headers=headers, json={"crop": "wheat", "expected_request_id": record["versions"][-1]["request_id"]})
    assert stale.status_code == 409 and stale.json()["detail"] == "这张照片的结果已更新，请查看最新结果后再操作"
    current = client.post(path, headers=headers, json={"crop": "wheat", "expected_request_id": first["versions"][-1]["request_id"]})
    assert current.status_code == 200 and current.json()["crop"] == "wheat" and calls == []
    assert "暂不支持小麦" in current.json()["title"]
    assert client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": "not-a-request"}).status_code == 422


def test_missing_disabled_and_forbidden_experts_are_different_states(tmp_path, admin_hash, account_headers):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models", admin_password_hash=admin_hash))
    models = tmp_path / "models"
    for crop, metadata in (("wheat", json.dumps({"validated": False, "development_ready": True})),
                           ("peanut", "{not json"), ("maize", "[]"),
                           ("cucumber", json.dumps({"release_stage": "owner_local_trial"}))):
        (models / crop).mkdir(parents=True)
        (models / crop / "metadata.json").write_text(metadata, encoding="utf-8")
    app.state.crop_recognizer.predict = lambda _: crop_evidence(status="uncertain")
    with TestClient(app) as client:
        headers = account_headers(client)
        record = client.post("/api/cases", headers=headers, files={"file": photo()}).json()
    path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
    # A trial bundle is present but may not be loaded by an ordinary server.
    for crop, reason in (("radish", "expert_not_found"), ("wheat", "expert_disabled"), ("peanut", "expert_unreadable"),
                         ("maize", "expert_unreadable"), ("cucumber", "expert_not_permitted")):
        result = client.post(path, headers=headers, json={"crop": crop})
        assert result.status_code == 200, result.text
        route = result.json()["recognition"]["image_results"][0]["routing"]
        assert result.json()["status"] == "unsupported_crop_disease" and route["stop_reason"] == reason
        assert result.json()["disease_id"] is None


def test_the_unverified_leaf_message_is_one_replaceable_constant(system, account_headers, monkeypatch):
    from app import auto_routing
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers, crop_evidence(organ="unknown", organ_status="unavailable"))
    assert auto_routing.UNVERIFIED_LEAF_CONFIRMED == "已确认{crop}，当前暂无法验证叶片，病害识别暂不可用"
    monkeypatch.setattr(auto_routing, "UNVERIFIED_LEAF_CONFIRMED", "已确认作物：{crop}。系统目前暂不能验证是否为叶片。")
    result = client.post(path, headers=account_headers(client), json={"crop": "maize"}).json()
    assert result["title"] == "已确认作物：玉米。系统目前暂不能验证是否为叶片。"
    assert calls == []
