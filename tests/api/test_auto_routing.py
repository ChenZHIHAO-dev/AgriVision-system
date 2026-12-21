"""Authenticated zero-choice intake, strict crop/organ routing and correction."""
import json
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from conftest import certified_leaf, latest

from app.application import create_app
from app.config import Settings
from app.evidence import aggregate_images
from app.recognition import recognition_state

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
    result = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(record)})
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
    response = client.post(path, headers=headers, json={'crop': 'maize', 'expected_request_id': latest(record)})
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
    """A disease expert that answers with the chosen crop's own disorder, so a leftover result is visible."""
    calls = []
    disorders = {"maize": ("maize_northern_leaf_blight", "大斑病"), "wheat": ("wheat_powdery_mildew", "白粉病"),
                 "tomato": ("tomato_early_blight", "早疫病")}

    def disease(crop, _):
        calls.append(crop)
        disease_id, name = disorders.get(crop, ("maize_northern_leaf_blight", "大斑病"))
        if not accepted:
            return {"status": "uncertain", "title": "可能属于本版未覆盖的症状，请补充资料复核", "candidates": [],
                    "disease_id": None, "model_version": "disease-test", "rejection_reason": "ood",
                    "ood": {"status": "calibrated", "method": "msp", "score": .9, "threshold": .3, "rejected": True}}
        return {"status": "identified", "title": "疑似" + name, "candidates": [{"id": disease_id, "name": name, "score": .99}],
                "disease_id": disease_id, "model_version": "disease-test",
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
    chosen = client.post(path, headers=account_headers(client), json={"crop": "radish", "expected_request_id": latest(record)}).json()
    # radish is offered by the crop model but has no expert: the choice is kept, nothing is invented.
    assert chosen["status"] == "unsupported_crop_disease" and chosen["crop"] == "radish"
    assert chosen["title"] == "暂不支持萝卜的病害识别，可继续描述症状" and calls == []
    chosen = client.post(path, headers=account_headers(client), json={"crop": "maize", "expected_request_id": latest(chosen)}).json()
    assert chosen["status"] == "identified" and chosen["crop"] == "maize" and calls == ["maize"]


def test_unsure_choice_is_recorded_without_assuming_a_crop_or_running_a_model(system, account_headers):
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers)
    declined = client.post(path, headers=account_headers(client), json={"crop": "other", "expected_request_id": latest(record)})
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
    result = client.post(path, headers=account_headers(client), json={"crop": "maize", "expected_request_id": latest(record)}).json()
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
    result = client.post(path, headers=account_headers(client), json={"crop": "maize", "expected_request_id": latest(record)}).json()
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
        result = client.post(path, headers=headers, json={"crop": "wheat", "expected_request_id": first})
    assert result.status_code == 200
    corrected = result.json()
    # Only the newly chosen expert ran; no field of the earlier disease answer survives on the record.
    assert calls == ["maize", "wheat"] and corrected["crop"] == "wheat"
    for key in ("ood", "decision_policy", "confidence_passed"):
        assert key not in corrected
    # The wheat expert answered with a wheat disorder: nothing of the maize answer survives on the record.
    assert corrected["disease_id"] == "wheat_powdery_mildew" and corrected["title"] == "疑似白粉病"
    assert corrected["model_version"] == "disease-test"
    current = {key: value for key, value in corrected.items() if key not in ("versions", "messages")}
    assert "maize_northern_leaf_blight" not in json.dumps(current, ensure_ascii=False)
    assert corrected["versions"][-1]["disease_id"] == "wheat_powdery_mildew"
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
                                  "crop_ood_skipped": False, "expert_version": "disease-test",
                                  "experimental": False, "organ_source": "model", "organ_verified": True,
                                  "validation_scope": None}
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
    response = client.post(path, headers=account_headers(client), json={"crop": "maize", "expected_request_id": latest(record)})
    assert response.status_code == 410 and response.json()["detail"] == "原始照片已不可用，请重新上传"
    assert calls == [] and app.state.crop_feedback.pending() == []


def test_repeating_the_same_crop_choice_runs_nothing_and_a_stale_correction_cannot_overwrite(system, account_headers):
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers, crop_evidence(organ="unknown", organ_status="unavailable"))
    headers = account_headers(client)
    first = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(record)}).json()
    assert calls == [] and len(first["versions"]) == 2
    again = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(first)})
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
    current = record
    for crop, reason in (("radish", "expert_not_found"), ("wheat", "expert_disabled"), ("peanut", "expert_unreadable"),
                         ("maize", "expert_unreadable"), ("cucumber", "expert_not_permitted")):
        result = client.post(path, headers=headers, json={"crop": crop, "expected_request_id": latest(current)})
        assert result.status_code == 200, result.text
        current = result.json()
        route = current["recognition"]["image_results"][0]["routing"]
        assert current["status"] == "unsupported_crop_disease" and route["stop_reason"] == reason
        assert current["disease_id"] is None


def test_the_unverified_leaf_message_is_one_replaceable_constant(system, account_headers, monkeypatch):
    from app import auto_routing
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers, crop_evidence(organ="unknown", organ_status="unavailable"))
    assert auto_routing.UNVERIFIED_LEAF_CONFIRMED == "已确认{crop}，当前暂无法验证叶片，病害识别暂不可用"
    monkeypatch.setattr(auto_routing, "UNVERIFIED_LEAF_CONFIRMED", "已确认作物：{crop}。系统目前暂不能验证是否为叶片。")
    result = client.post(path, headers=account_headers(client), json={"crop": "maize", "expected_request_id": latest(record)}).json()
    assert result["title"] == "已确认作物：玉米。系统目前暂不能验证是否为叶片。"
    assert calls == []


# ---------------------------------------------------------------- review fixes

def current_fields(record):
    """The record as a page shows it: without the version history and the transcript."""
    return {key: value for key, value in record.items() if key not in ("versions", "messages")}


@pytest.mark.parametrize("legacy", ["no_routing", "organ_unavailable", "organ_uncertain"])
def test_old_records_without_a_stop_reason_still_open_correct_and_retry(tmp_path, admin_hash, account_headers, legacy):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models", admin_password_hash=admin_hash))
    calls, disease = expert()
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    app.state.crop_recognizer.predict = lambda _: crop_evidence(organ="edible_organ")
    with TestClient(app) as client:
        headers = account_headers(client)
        record = client.post("/api/cases", headers=headers, files={"file": photo()}).json()
        # Rewrite the record as one saved before stop reasons existed; such a
        # record names no inference request either, so no result id can be checked against it.
        old = app.state.store.get("u_dev-admin", record["id"])
        old.pop("routing", None)
        old.pop("request_id", None)
        for version in old["versions"]:
            version.pop("request_id", None)
            if legacy == "no_routing":
                version.pop("routing", None)
            else:
                version["routing"].pop("stop_reason")
                version["routing"]["decision"] = legacy
                version["rejection_reason"] = legacy
        old["title"] = "请补充清晰的症状叶片近照"
        app.state.store.save("u_dev-admin", old)
        detail = client.get(f"/api/cases/{record['id']}", headers=headers)
        assert detail.status_code == 200, detail.text
        image = detail.json()["recognition"]["image_results"][0]
        assert image["stop_reason"] == (None if legacy == "no_routing" else "organ_not_model_certified")
        # Only a record whose decision was the unverified organ check is excused from a retake.
        assert detail.json()["recognition"]["outcome"] == ("leaf_photo_needed" if legacy == "no_routing" else "organ_not_verified")
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        corrected = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(record)})
        assert corrected.status_code == 200 and corrected.json()["status"] == "needs_leaf_photo"
        retried = client.post(f"/api/cases/{record['id']}/retry", headers=headers)
        assert retried.status_code == 200 and retried.json()["status"] == "needs_leaf_photo"
        assert retried.json()["recognition"]["image_results"][0]["stop_reason"] == "organ_not_leaf"
        assert calls == []


@pytest.mark.parametrize("organ_evidence", [
    None, crop_evidence(), crop_evidence(organ="edible_organ"),
    crop_evidence(organ="unknown", organ_status="unvalidated"),
])
def test_a_photo_saved_the_old_way_without_any_routing_can_be_withdrawn_directly(
    tmp_path, admin_hash, account_headers, organ_evidence
):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                              admin_password_hash=admin_hash, auto_routing=True))
    calls, disease = expert()
    app.state.crop_recognizer.predict = certified_leaf
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    with TestClient(app) as client:
        headers = account_headers(client)
        # The old upload path named the crop. Such a photo has a crop but no routing,
        # no request id and no leaf declaration.
        record = client.post("/api/cases", headers=headers, data={"crop": "maize"}, files={"file": photo()}).json()
        assert record["crop"] == "maize"
        assert record["status"] == "identified" and record["disease_id"]
        old = app.state.store.get("u_dev-admin", record["id"])
        del old["images"][0]["routing"]
        old.pop("request_id", None)
        for version in old["versions"]:
            version.pop("request_id", None)
        assert "leaf_confirmation" not in old["images"][0] and "model_routing" not in old["images"][0]
        if organ_evidence is not None:
            # A legacy photo may still retain model evidence and a stale trial declaration.
            old["images"][0]["model_routing"] = organ_evidence.copy()
            old["images"][0]["leaf_confirmation"] = {"crop": "maize"}
            old["images"][0]["manual_trial"] = {"experimental": True}
        app.state.store.save("u_dev-admin", old)
        calls.clear()
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        declined = client.post(path, headers=headers, json={"crop": "other"})
        assert declined.status_code == 200, declined.text
    declined = declined.json()
    assert_cleared(declined, record["disease_id"])
    expected = {"organ": "unknown", "organ_name": "部位待判断", "organ_source": "unavailable", "organ_status": "unavailable",
                "organ_score": None, "organ_verified": False}
    if organ_evidence is not None:
        expected.update({key: organ_evidence[key] for key in ("organ", "organ_source", "organ_status", "organ_score")})
        expected["organ_name"] = {"leaf": "叶片", "edible_organ": "果实或根", "unknown": "部位待判断"}[expected["organ"]]
        expected["organ_verified"] = expected["organ_status"] == "recognized"
    for routing in (declined["images"][0]["routing"], declined["recognition"]["image_results"][0]["routing"],
                    declined["versions"][-1]["routing"]):
        assert {key: routing[key] for key in expected} == expected
    for scope in (declined["images"][0], declined):
        assert scope["organ"] == expected["organ"] and scope["organ_source"] == expected["organ_source"]
    assert "leaf_confirmation" not in declined["images"][0] and "manual_trial" not in declined["images"][0]
    if organ_evidence is not None:
        assert declined["images"][0]["model_routing"] == organ_evidence
    assert declined["versions"][-1]["trigger"] == "crop_declined"
    event = app.state.crop_feedback.pending()[-1]
    assert event["kind"] == "declined" and event["new_selection"] == {"crop_id": None}
    assert event["inference"]["organ_source"] == expected["organ_source"]
    assert event["inference"]["organ_verified"] is expected["organ_verified"]
    assert calls == []


def test_a_named_crop_never_skips_the_organ_check_on_upload_supplement_or_retry(tmp_path, admin_hash, account_headers):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models", admin_password_hash=admin_hash))
    calls, disease = expert()
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    app.state.crop_recognizer.predict = lambda _: crop_evidence(organ="leaf", organ_status="unvalidated")
    with TestClient(app) as client:
        headers = account_headers(client)
        # The crop and even a "leaf" declared by the caller do not verify the organ.
        record = client.post("/api/cases", headers=headers, data={"crop": "maize", "organ": "leaf"}, files={"file": photo()}).json()
        assert record["status"] == "needs_leaf_photo" and record["crop"] == "maize" and record["disease_id"] is None
        route = record["recognition"]["image_results"][0]["routing"]
        assert route["crop_source"] == "user_confirmed" and route["organ_source"] == "model"
        assert route["stop_reason"] == "organ_not_model_certified"
        assert record["title"] == "已确认玉米，当前暂无法验证叶片，病害识别暂不可用"
        added = client.post(f"/api/cases/{record['id']}/images", headers=headers, data={"crop": "maize", "organ": "leaf"},
                            files={"file": photo()}).json()
        assert added["status"] == "needs_leaf_photo"
        assert [item["expert_called"] for item in added["recognition"]["image_results"]] == [False, False]
        retried = client.post(f"/api/cases/{record['id']}/retry", headers=headers).json()
        assert retried["status"] == "needs_leaf_photo" and calls == []
        # The same named crop reaches the expert once the organ check has certified a leaf.
        app.state.crop_recognizer.predict = certified_leaf
        certified = client.post("/api/cases", headers=headers, data={"crop": "maize"}, files={"file": photo()}).json()
        assert certified["status"] == "identified" and calls == ["maize"]
        assert certified["recognition"]["image_results"][0]["routing"]["organ_verified"] is True


@pytest.mark.parametrize("crop,status,disease_id", [
    ("wheat", "identified", "wheat_powdery_mildew"),
    ("tomato", "unsupported_crop_disease", None),
])
def test_a_correction_replaces_the_current_result_and_marks_the_old_receipts_as_superseded(
    tmp_path, admin_hash, account_headers, crop, status, disease_id
):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                              admin_password_hash=admin_hash, auto_routing=True))
    calls, disease = expert()
    app.state.registry.predict = disease
    with TestClient(app) as client:
        headers = account_headers(client)
        record, path = uploaded(app, client, account_headers, crop_evidence())
        app.state.registry.metadata = lambda crop: {} if crop in {"maize", "wheat", disease_id and "tomato"} else None
        assert record["status"] == "identified" and record["disease_id"] == "maize_northern_leaf_blight"
        case = app.state.store.get("u_dev-admin", record["id"])
        case.update(aggregate_images(case))
        # A later chat answer carried the same receipt; an unrelated answer carried none.
        app.state.store.add_message(record["id"], {"role": "assistant", "provider": "deepseek", "text": "按玉米的回答",
                                                   "recognition": recognition_state(case)})
        app.state.store.add_message(record["id"], {"role": "assistant", "provider": "deepseek", "text": "一般种植建议"})
        before = client.get(f"/api/cases/{record['id']}", headers=headers).json()["messages"]
        corrected = client.post(path, headers=headers, json={"crop": crop, "expected_request_id": latest(record)})
        assert corrected.status_code == 200, corrected.text
        corrected = corrected.json()
        # The new result or stop reason is the current one; nothing of the maize answer stays on the record.
        assert corrected["status"] == status and corrected["crop"] == crop and corrected["disease_id"] == disease_id
        assert corrected["title"] == ("疑似白粉病" if disease_id else "暂不支持番茄的病害识别，可继续描述症状")
        assert "maize_northern_leaf_blight" not in json.dumps(current_fields(corrected), ensure_ascii=False)
        saved = app.state.store.get("u_dev-admin", record["id"])
        assert "maize_northern_leaf_blight" not in json.dumps({key: value for key, value in saved.items() if key != "versions"})
        # The transcript is kept as history; the receipts about this photo are marked as replaced.
        messages = corrected["messages"]
        assert [message["text"] for message in messages] == [message["text"] for message in before]
        marked = [message for message in messages if message.get("superseded")]
        assert {message["text"] for message in marked} == {"按玉米的回答", before[1]["text"]}
        for message in marked:
            assert message["superseded"]["image_ids"] == [record["images"][0]["id"]]
            assert message["superseded"]["request_id"] == corrected["versions"][-1]["request_id"]
        assert "superseded" in app.state.store.messages(record["id"])[1]
        assert calls == ["maize"] + ([crop] if disease_id else [])


def test_a_failed_correction_leaves_the_record_unchanged_until_the_user_tries_again(tmp_path, admin_hash, account_headers):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                              admin_password_hash=admin_hash, auto_routing=True))
    calls, disease = expert()
    app.state.registry.predict = disease
    with TestClient(app, raise_server_exceptions=False) as client:
        headers = account_headers(client)
        record, path = uploaded(app, client, account_headers, crop_evidence())
        app.state.registry.metadata = lambda _: {}

        def broken(*_):
            raise RuntimeError("the expert crashed")

        app.state.registry.predict = broken
        failed = client.post(path, headers=headers, json={"crop": "wheat", "expected_request_id": latest(record)})
        assert failed.status_code == 500
        unchanged = client.get(f"/api/cases/{record['id']}", headers=headers).json()
        assert unchanged["status"] == "identified" and unchanged["disease_id"] == "maize_northern_leaf_blight"
        assert len(unchanged["versions"]) == 1 and unchanged["crop"] == "maize"
        assert not any(message.get("superseded") for message in unchanged["messages"])
        assert app.state.crop_feedback.pending() == []
        # Nothing was applied, so the same request can be tried again by the user.
        app.state.registry.predict = disease
        retried = client.post(path, headers=headers, json={"crop": "wheat", "expected_request_id": latest(record)})
        assert retried.status_code == 200 and retried.json()["disease_id"] == "wheat_powdery_mildew"
        assert len(retried.json()["versions"]) == 2


def test_a_lost_response_is_not_replayed_and_the_next_choice_is_based_on_the_latest_result(system, account_headers):
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers, crop_evidence(organ="unknown", organ_status="unavailable"))
    headers = account_headers(client)
    seen = latest(record)
    # A photo that already has a result may only be changed against a named result.
    unnamed = client.post(path, headers=headers, json={"crop": "maize"})
    assert unnamed.status_code == 409 and unnamed.json()["detail"] == "这张照片已有识别结果，请基于最新结果再次确认"
    # The first request reached the server, but its response was lost.
    applied = client.post(path, headers=headers, json={"crop": "wheat", "expected_request_id": seen})
    assert applied.status_code == 200
    # Sending the same request again from the stale page is refused; nothing is applied twice.
    replay = client.post(path, headers=headers, json={"crop": "wheat", "expected_request_id": seen})
    assert replay.status_code == 409 and len(app.state.crop_feedback.pending()) == 1
    # The page reads the latest record and the user confirms again against it.
    current = client.get(f"/api/cases/{record['id']}", headers=headers).json()
    assert current["crop"] == "wheat" and latest(current) != seen
    again = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(current)})
    assert again.status_code == 200 and again.json()["crop"] == "maize" and len(again.json()["versions"]) == 3
    assert calls == []


def test_requests_sent_one_after_another_with_the_same_seen_result_apply_only_the_first(system, account_headers):
    # The requests arrive in sequence, not at the same time: what is checked is the result id
    # they name, so a request based on a result that has been replaced is refused.
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers, crop_evidence())
    headers = account_headers(client)
    seen = latest(record)
    first_page = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": seen})
    second_page = client.post(path, headers=headers, json={"crop": "wheat", "expected_request_id": seen})
    assert first_page.status_code == 200 and second_page.status_code == 409
    assert first_page.json()["crop"] == "maize" and calls == ["maize"]
    assert len(app.state.store.get("u_dev-admin", record["id"])["versions"]) == 2


def test_three_successive_corrections_each_apply_once_and_keep_the_models_first_prediction(tmp_path, admin_hash, account_headers):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                              admin_password_hash=admin_hash, auto_routing=True))
    calls, disease = expert()
    app.state.registry.predict = disease
    with TestClient(app) as client:
        headers = account_headers(client)
        record, path = uploaded(app, client, account_headers, crop_evidence())
        app.state.registry.metadata = lambda _: {}
        current, seen = record, [latest(record)]
        for crop in ("wheat", "tomato", "maize"):
            result = client.post(path, headers=headers, json={"crop": crop, "expected_request_id": latest(current)})
            assert result.status_code == 200, result.text
            current = result.json()
            seen.append(latest(current))
        assert calls == ["maize", "wheat", "tomato", "maize"]
        assert [version.get("trigger") for version in current["versions"]] == [None] + ["crop_confirmation"] * 3
        assert current["disease_id"] == "maize_northern_leaf_blight" and current["crop"] == "maize"
        # A page that still shows any earlier result is refused.
        for stale in seen[:-1]:
            late = client.post(path, headers=headers, json={"crop": "radish", "expected_request_id": stale})
            assert late.status_code == 409
        assert len(current["versions"]) == 4
    events = app.state.crop_feedback.pending()
    assert [event["kind"] for event in events] == ["corrected"] * 3
    # The model's first prediction stays the reference; a manual choice never replaces it.
    assert all(event["original_prediction"]["crop_id"] == "maize" and event["original_prediction"]["score"] == .99
               for event in events)
    assert [event["previous_selection"]["crop_id"] for event in events] == ["maize", "wheat", "tomato"]


def test_mixed_photos_are_shown_by_each_stop_reason_and_only_the_non_leaf_photo_asks_for_a_retake(system, account_headers):
    app, client = system
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = lambda *_: pytest.fail("No leaf was verified for any photo")
    # The upload, the crop confirmation and the added photo each consult the crop model once.
    answers = iter([crop_evidence(organ="unknown", organ_status="unavailable")] * 2 + [crop_evidence(organ="edible_organ")])
    app.state.crop_recognizer.predict = lambda _: next(answers)
    headers = account_headers(client)
    record = client.post("/api/cases", headers=headers, files={"file": photo()}).json()
    path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
    confirmed = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(record)}).json()
    assert confirmed["recognition"]["outcome"] == "organ_not_verified"
    second = client.post(f"/api/cases/{record['id']}/images", headers=headers, data={"crop": "maize"},
                         files={"file": photo()}).json()
    receipt = second["recognition"]
    assert receipt["outcome"] == "leaf_photo_needed"
    assert [item["stop_reason"] for item in receipt["image_results"]] == ["organ_not_model_certified", "organ_not_leaf"]
    assert second["title"] == "部分照片暂无法验证叶片，其余照片需要清晰的症状叶片近照"
    first, retake = receipt["next_steps"][:2]
    assert first.startswith("第1张") and "不需要因此补拍" in first
    assert retake.startswith("第2张") and "裁剪" in retake


def test_a_crop_without_any_expert_is_reported_as_not_found_rather_than_disabled(system, account_headers):
    app, client = system
    app.state.crop_recognizer.predict = lambda _: crop_evidence(status="uncertain")
    app.state.crop_recognizer.status = lambda: {"labels": ["rice", "soybean"], "label_names": {"rice": "水稻", "soybean": "大豆"}}
    record, path = uploaded(app, client, account_headers)
    result = client.post(path, headers=account_headers(client), json={"crop": "rice", "expected_request_id": latest(record)}).json()
    assert result["status"] == "unsupported_crop_disease" and result["disease_id"] is None
    assert result["title"] == "暂不支持水稻的病害识别，可继续描述症状"
    assert result["recognition"]["image_results"][0]["routing"]["stop_reason"] == "expert_not_found"


def test_choosing_unsure_clears_the_earlier_disease_result_on_the_record_and_its_receipts(tmp_path, admin_hash, account_headers):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                              admin_password_hash=admin_hash, auto_routing=True))
    calls, disease = expert(maize_only={"decision_policy": "ood_and_confidence", "confidence_passed": True,
                            "validation_scope": "scope-of-the-maize-expert",
                            "ood": {"status": "calibrated", "method": "msp", "score": .1, "threshold": .3, "rejected": False}})
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    with TestClient(app) as client:
        headers = account_headers(client)
        record, path = uploaded(app, client, account_headers, crop_evidence())
        assert record["status"] == "identified" and record["disease_id"] and record["ood"]["rejected"] is False
        declined = client.post(path, headers=headers, json={"crop": "other", "expected_request_id": latest(record)})
        assert declined.status_code == 200, declined.text
        declined = declined.json()
        # Choosing again later is based on the cleared result.
        again = client.post(path, headers=headers, json={"crop": "other", "expected_request_id": latest(declined)})
        assert again.status_code == 200 and len(again.json()["versions"]) == 3
    current = current_fields(declined)
    assert declined["status"] == "needs_crop_confirmation" and declined["crop"] is None and declined["crop_name"] == "作物待补充"
    assert declined["versions"][-1]["title"] == "暂不能确认作物，请从列表中选择照片中的作物"
    assert "maize_northern_leaf_blight" not in json.dumps(current, ensure_ascii=False)
    for key in ("ood", "decision_policy", "confidence_passed", "validation_scope", "quality_gate_passed"):
        assert key not in current
    assert declined["disease_id"] is None and declined["candidates"] == []
    image = declined["images"][0]
    assert image["crop"] is None and "leaf_confirmation" not in image and "manual_trial" not in image
    assert image["routing"]["crop_source"] == "user_declined" and image["routing"]["stop_reason"] == "crop_not_confirmed"
    assert len(declined["versions"]) == 2 and declined["versions"][-1]["trigger"] == "crop_declined"
    assert declined["recognition"]["outcome"] == "crop_confirmation_needed"
    assert all(message["superseded"] for message in declined["messages"] if message.get("recognition"))
    assert app.state.crop_feedback.pending()[-1]["kind"] == "declined"
    assert calls == ["maize"]


def test_leaf_confirmation_is_refused_before_the_unsure_or_repeated_choice_branches(system, account_headers, monkeypatch):
    app, client = system
    calls, disease = expert()
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers)
    old_verify = app.state.auth.verify
    monkeypatch.setattr(app.state.auth, "verify", lambda token: (
        {"id": "member", "role": "member"} if token == "member" else old_verify(token)))
    member = {"Authorization": "Bearer member"}
    unsure = client.post(path, headers=member, json={"crop": "other", "leaf_confirmed": True, "expected_request_id": latest(record)})
    repeated = client.post(path, headers=member, json={"crop": "maize", "leaf_confirmed": True, "expected_request_id": latest(record)})
    assert unsure.status_code == 403 and repeated.status_code == 403
    assert unsure.json()["detail"] == "叶片确认仅供本机管理员试用"
    unchanged = client.get(f"/api/cases/{record['id']}", headers=account_headers(client)).json()
    assert len(unchanged["versions"]) == 1 and unchanged["crop"] is None
    assert app.state.crop_feedback.pending() == [] and calls == []


def test_a_retry_replaces_the_whole_result_instead_of_leaving_the_earlier_fields(tmp_path, admin_hash, account_headers):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                              admin_password_hash=admin_hash, auto_routing=True))
    extra = {"decision_policy": "ood_and_confidence", "confidence_passed": True, "quality_gate_passed": True,
             "validation_scope": "scope-of-the-first-expert",
             "ood": {"status": "calibrated", "method": "msp", "score": .1, "threshold": .3, "rejected": False},
             "prediction_type": "lesion_detection", "detections": [{"id": "lesion", "name": "病斑", "score": .9, "box": [0.1, 0.1, 0.5, 0.5]}],
             "box_format": "normalized_xyxy", "image_width": 300, "image_height": 400}
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = expert(maize_only=extra)[1]
    with TestClient(app) as client:
        headers = account_headers(client)
        record, path = uploaded(app, client, account_headers, crop_evidence())
        assert record["status"] == "identified" and record["detections"] and record["ood"]["rejected"] is False
        assert record["decision_policy"] == "ood_and_confidence" and record["image_width"] == 300
        app.state.registry.predict = expert(accepted=False)[1]
        retried = client.post(f"/api/cases/{record['id']}/retry", headers=headers)
        assert retried.status_code == 200, retried.text
        retried = retried.json()
    current = current_fields(retried)
    assert retried["status"] == "uncertain" and retried["disease_id"] is None
    # The new expert's own evidence replaces the old one; nothing of the first answer survives.
    assert retried["ood"]["rejected"] is True
    for key in ("decision_policy", "confidence_passed", "quality_gate_passed", "validation_scope", "prediction_type",
                "detections", "box_format", "image_width", "image_height"):
        assert key not in current, key


def test_a_photo_that_failed_the_quality_check_cannot_be_given_a_crop(system, account_headers):
    app, client = system
    calls, disease = expert()
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    app.state.crop_recognizer.predict = lambda *_: pytest.fail("A blurry photo reached the crop model")
    headers = account_headers(client)
    record = client.post("/api/cases", headers=headers, files={"file": photo(False)}).json()
    assert record["status"] == "needs_retake"
    path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
    refused = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(record)})
    assert refused.status_code == 422 and refused.json()["detail"] == "请先补拍清晰照片，再核对作物"
    assert len(app.state.store.get("u_dev-admin", record["id"])["versions"]) == 1 and calls == []


@pytest.mark.parametrize("status,expected,reason", [
    ("service_error", "model_error", "crop_service_error"),
    ("model_unavailable", "needs_model", "crop_model_unavailable"),
])
@pytest.mark.parametrize("named_by", ["upload", "confirmation"])
def test_a_named_crop_does_not_turn_a_crop_model_failure_into_an_unverified_leaf_stop(
    system, account_headers, status, expected, reason, named_by
):
    app, client = system
    calls, disease = expert()
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    headers = account_headers(client)
    if named_by == "upload":
        app.state.crop_recognizer.predict = lambda _: crop_evidence(status=status)
        record = client.post("/api/cases", headers=headers, data={"crop": "maize"}, files={"file": photo()}).json()
    else:
        record, path = uploaded(app, client, account_headers)
        assert record["status"] == "needs_crop_confirmation"
        app.state.crop_recognizer.predict = lambda _: crop_evidence(status=status)
        record = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(record)}).json()
    # The crop is kept, and the stop names the failed crop model rather than the leaf check.
    assert record["status"] == expected and record["crop"] == "maize" and record["disease_id"] is None
    route = record["recognition"]["image_results"][0]["routing"]
    assert route["crop_source"] == "user_confirmed" and route["stop_reason"] == reason
    assert "暂无法验证叶片" not in record["title"] and calls == []


def test_an_added_photo_replaces_the_earlier_result_fields_on_the_record(tmp_path, admin_hash, account_headers):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                              admin_password_hash=admin_hash, auto_routing=True))
    calls, disease = expert()
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    app.state.crop_recognizer.predict = lambda _: crop_evidence()
    with TestClient(app) as client:
        headers = account_headers(client)
        record = client.post("/api/cases", headers=headers, files={"file": photo()}).json()
        assert record["status"] == "identified" and record["expert_called"] is True and record["routing"]["decision"] == "routed"
        added = client.post(f"/api/cases/{record['id']}/images", headers=headers, files={"file": photo(False)}).json()
    # The record shows the added photo's state; the first photo's routing, expert call and request stay with that photo.
    current = current_fields(added)
    for key in ("routing", "expert_called", "decision_policy"):
        assert key not in current, key
    assert added.get("request_id") != record["request_id"] and calls == ["maize"]
    first, second = added["recognition"]["image_results"]
    assert first["routing"]["decision"] == "routed" and first["expert_called"] is True and first["stop_reason"] is None
    assert second["status"] == "needs_retake" and second["image_index"] == 2


@pytest.mark.parametrize("evidence,separate", [
    (crop_evidence(organ="unknown", organ_status="unavailable"), True),
    (crop_evidence(organ="edible_organ"), False),
])
def test_a_photo_stopped_by_the_unverified_leaf_check_is_not_described_as_needing_a_retake(
    system, account_headers, evidence, separate
):
    app, client = system
    calls, disease = expert()
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    app.state.crop_recognizer.predict = lambda _: crop_evidence()
    headers = account_headers(client)
    record = client.post("/api/cases", headers=headers, files={"file": photo()}).json()
    path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
    assert client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(record)}).json()["status"] == "identified"
    app.state.crop_recognizer.predict = lambda _: evidence
    added = client.post(f"/api/cases/{record['id']}/images", headers=headers, files={"file": photo()}).json()
    assert added["status"] == "identified" and calls == ["maize"]
    summary = added["recognition"]["summary"]
    if separate:
        # The unverified leaf check is not a missing or unclear photo: no retake is asked for.
        assert "另有 1 张暂无法验证叶片，未进入病害识别，不需要因此补拍。" in summary
        assert "未判明或需要补拍" not in summary
    else:
        assert "仍有 1 张未判明或需要补拍，不能代表整组均已确认。" in summary
        assert "暂无法验证叶片" not in summary


# ---------------------------------------------------------------- second content review

def test_a_confirmed_crop_can_be_withdrawn_at_once_or_after_another_crop_and_the_old_disease_and_advice_go(
    tmp_path, admin_hash, account_headers
):
    app = create_app(Settings(root=ROOT, runtime=tmp_path / "runtime", models=tmp_path / "models",
                              admin_password_hash=admin_hash, auto_routing=True))
    calls, _ = expert()
    # Disorders that have a knowledge card, so the advice shown with them is visible in the record.
    cards = {"maize": ("maize_southern_rust", "南方锈病"), "wheat": ("wheat_stripe_rust", "条锈病")}

    def disease(crop, _):
        calls.append(crop)
        disease_id, name = cards[crop]
        return {"status": "identified", "title": "疑似" + name, "candidates": [{"id": disease_id, "name": name, "score": .99}],
                "disease_id": disease_id, "model_version": "disease-test"}
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    with TestClient(app) as client:
        headers = account_headers(client)
        record, path = uploaded(app, client, account_headers)
        # Both crops have an expert here; `uploaded` gives one only to maize.
        app.state.registry.metadata = lambda _: {}
        confirmed = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(record)}).json()
        assert confirmed["status"] == "identified" and confirmed["disease_id"] == "maize_southern_rust"
        assert "南方锈病" in json.dumps(confirmed["advice"], ensure_ascii=False) and confirmed["advice"]["sources"]
        # Withdrawing directly after a successful confirmation is accepted against the result the user saw.
        declined = client.post(path, headers=headers, json={"crop": "other", "expected_request_id": latest(confirmed)})
        assert declined.status_code == 200, declined.text
        assert_cleared(declined.json(), "maize_southern_rust", "南方锈病")
        # The same after the crop was changed: the choice still leaves the source as user_confirmed.
        again = client.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(declined.json())}).json()
        assert again["status"] == "identified" and again["routing"]["crop_source"] == "user_confirmed"
        changed = client.post(path, headers=headers, json={"crop": "wheat", "expected_request_id": latest(again)}).json()
        assert changed["status"] == "identified" and changed["disease_id"] == "wheat_stripe_rust"
        assert "条锈病" in json.dumps(changed["advice"], ensure_ascii=False) and changed["routing"]["crop_source"] == "user_confirmed"
        declined = client.post(path, headers=headers, json={"crop": "other", "expected_request_id": latest(changed)})
        assert declined.status_code == 200, declined.text
        assert_cleared(declined.json(), "maize_southern_rust", "wheat_stripe_rust", "南方锈病", "条锈病")
        assert [version.get("trigger") for version in declined.json()["versions"]] == [None, "crop_confirmation", "crop_declined",
                                                                                 "crop_confirmation", "crop_confirmation", "crop_declined"]
    # Nothing was replayed: each withdrawal ran no model.
    assert calls == ["maize", "maize", "wheat"]


def assert_cleared(record, *earlier):
    """No earlier disease name or its advice stays current after "unsure/other" was chosen."""
    current = current_fields(record)
    for name in earlier:
        assert name not in json.dumps(current, ensure_ascii=False), name
    assert record["status"] == "needs_crop_confirmation" and record["crop"] is None
    assert record["disease_id"] is None and record["candidates"] == []
    assert record["advice"]["products"] == [] and record["advice"]["sources"] == []
    assert record["advice"]["summary"] == record["recognition"]["summary"]
    assert record["advice"]["actions"] == record["recognition"]["next_steps"]
    image = record["images"][0]
    assert image["routing"]["crop_source"] == "user_declined" and image["crop"] is None


def test_withdrawing_keeps_a_leaf_the_organ_check_certified(system, account_headers):
    app, client = system
    calls, disease = expert()
    app.state.registry.metadata = lambda _: {}
    app.state.registry.predict = disease
    record, path = uploaded(app, client, account_headers, crop_evidence())
    route = record["recognition"]["image_results"][0]["routing"]
    assert route["organ"] == "leaf" and route["organ_source"] == "model" and route["organ_verified"] is True
    declined = client.post(path, headers=account_headers(client), json={"crop": "other", "expected_request_id": latest(record)})
    assert declined.status_code == 200, declined.text
    # The model's own certification is not a manual declaration and survives the withdrawal.
    for routing in (declined.json()["images"][0]["routing"], declined.json()["recognition"]["image_results"][0]["routing"]):
        for key in ("organ", "organ_name", "organ_source", "organ_status", "organ_score", "organ_verified"):
            assert routing[key] == route[key], key
    assert declined.json()["images"][0]["organ_source"] == "model"
    assert calls == []
