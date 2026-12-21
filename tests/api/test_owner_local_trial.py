"""Owner-only trial isolation and byte-bound loadability, using synthetic models."""
import asyncio
from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from conftest import latest

from app.application import create_app
from app.config import Settings
from app.crop_recognition import CropRecognizer
from app.knowledge import Knowledge
from app.models import ModelRegistry
from app import owner_trial as trial


ROOT = Path(__file__).resolve().parents[2]


def digest(content):
    return hashlib.sha256(content).hexdigest()


def save(path, value):
    content = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    path.write_bytes(content)
    return {"file": path.name, "sha256": digest(content)}


@pytest.fixture
def configured(tmp_path, admin_hash):
    (tmp_path / "knowledge").mkdir()
    (tmp_path / "knowledge/cards.json").write_bytes((ROOT / "knowledge/cards.json").read_bytes())
    return Settings(root=tmp_path, runtime=tmp_path / "docs/local/trial/runtime",
        models=tmp_path / "docs/local/trial/models", device="cpu", serve_web=False,
        admin_password_hash=admin_hash, allow_owner_local_trial=True, allow_experimental_models=True)


def bundle(settings, bundle_id="maize", *, method="msp", reviewer="independent_gpt_6_1_sol"):
    path = settings.models / bundle_id
    path.mkdir(parents=True)
    weights = b"synthetic weights; no network is constructed"
    (path / "weights.pt").write_bytes(weights)
    crop_task = bundle_id == "crop-identification"
    labels = ["maize", "tomato"] if crop_task else ["maize_common_rust", "healthy"]
    ood = {"schema_version": 1, "method": method, "threshold": .3,
        "score_direction": "higher_is_unknown", "calibrated": True, "calibration_split": "val",
        "temperature": 1., "model_weights_sha256": digest(weights), "feature_layer": "classifier.3"}
    if method == "knn":
        index = b"synthetic index; shape validation remains Predictor responsibility"
        (path / "ood_index.npz").write_bytes(index)
        ood.update(index_file="ood_index.npz", index_sha256=digest(index), k=5)
    failed = {"method": method, "method_count": 1, "locked_threshold": .3,
        "selection_lock_sha256": "f" * 64, "final_used_for_selection": False,
        "unknown_final": {"far": {"false_acceptance": {"accepted": 9, "total": 10, "rate": .9}}}}
    failed_spec = save(path / "ood-final-report.json", failed)
    source = {"task": "crop_identification" if crop_task else "disease_classification",
        "crop": "crop" if crop_task else "maize", "architecture": "mobilenet_v3_small",
        "labels": labels, "label_names": dict(zip(labels, ["Maize" if crop_task else "Rust", "Tomato" if crop_task else "Healthy"])),
        "version": "synthetic-source", "weights_sha256": digest(weights), "input_size": 224,
        "resize": "letterbox", "normalization": {"mean": [.485, .456, .406], "std": [.229, .224, .225]},
        "threshold": .7, "margin": .12, "temperature": 1., "validated": False,
        "field_verified": False, "development_only": True, "ood": ood,
        "ood_attachment": {"final_report_sha256": failed_spec["sha256"], "selection_lock_sha256": "f" * 64}}
    source_spec = save(path / "source-metadata.json", source)
    metadata = {**source, "version": "synthetic-owner-trial", "release_stage": trial.STAGE,
        "development_only": False, "development_ready": True, "experimental": True,
        "quality_gate_passed": False, "internal_acceptance_passed": False}
    report = {"schema_version": 1, "scope": "owner_local_trial_loadability_only",
        "bundle_id": bundle_id, "trial_version": metadata["version"], "source_metadata": source_spec,
        "source_weights_sha256": digest(weights), "runtime_sha256": trial.runtime_sha256(metadata),
        "ood_final_report": failed_spec, "quality_gate_passed": False,
        "internal_acceptance_passed": False, "scientific_acceptance_passed": False,
        "purpose": "owner_local_manual_functional_validation"}
    report_spec = save(path / "owner-trial-report.json", report)
    review = {"reviewer": reviewer, "decision": "approved", "conditions_satisfied": True,
        "identity": {"scope": "owner_local_trial_export", "trial_bindings": {bundle_id: {
            "report_sha256": report_spec["sha256"], "runtime_sha256": report["runtime_sha256"],
            "weights_sha256": digest(weights)}}}}
    review_spec = save(path / "owner-trial-approval.json", review)
    metadata["owner_local_trial"] = {"schema_version": 1, "scope": "loopback_admin_functional_trial",
        "report": report_spec, "review": review_spec}
    save(path / "metadata.json", metadata)
    return path, metadata


def test_default_off_and_ordinary_experimental_flag_cannot_read_trial_evidence(configured, monkeypatch):
    path, metadata = bundle(configured)
    def unexpected(*_args):
        pytest.fail("A disabled/unauthorized context must not inspect sidecars")
    monkeypatch.setattr(trial, "validate_trial_bundle", unexpected)
    for settings in (configured, replace(configured, allow_owner_local_trial=False)):
        assert trial.deployment_eligible(settings, path, metadata, "maize") is False
        assert ModelRegistry(settings, Knowledge(settings.root)).metadata("maize") is None
    assert Settings(root=ROOT, runtime=ROOT / "runtime", models=ROOT / "artifacts/models").allow_owner_local_trial is False


def test_context_is_per_instance_and_resets_on_exception_and_async_task(configured):
    other = replace(configured, models=configured.models.parent / "other-models")
    async def run():
        entered, released = asyncio.Event(), asyncio.Event()
        async def trusted():
            with trial.owner_trial_context(configured, purpose="joint-evaluation"):
                assert trial.trial_context_active(configured)
                assert not trial.trial_context_active(other)
                entered.set()
                await released.wait()
            assert not trial.trial_context_active(configured)
        async def untrusted():
            await entered.wait()
            assert not trial.trial_context_active(configured)
            released.set()
        await asyncio.gather(trusted(), untrusted())
    asyncio.run(run())
    with pytest.raises(RuntimeError):
        with trial.owner_trial_context(configured):
            raise RuntimeError("exercise finally reset")
    assert not trial.trial_context_active(configured)


def test_nontrial_release_behavior_is_unchanged(configured):
    path, _metadata = bundle(configured)
    source = json.loads((path / "source-metadata.json").read_text())
    disabled = replace(configured, allow_owner_local_trial=False)
    assert not trial.deployment_eligible(disabled, path, source, "maize")
    ordinary = {**source, "validated": True, "development_only": False}
    assert trial.deployment_eligible(disabled, path, ordinary, "maize")
    experimental = {**source, "development_ready": True, "development_only": False}
    assert trial.deployment_eligible(disabled, path, experimental, "maize")
    assert not trial.deployment_eligible(replace(disabled, allow_experimental_models=False), path, experimental, "maize")


@pytest.mark.parametrize("override", [
    {"validated": True}, {"field_verified": True}, {"quality_gate_passed": True},
    {"internal_acceptance_passed": True}, {"development_only": True},
    {"experimental": False}, {"release_stage": "internal-preview"},
    {"labels": ["healthy", "maize_common_rust"]}, {"resize": "stretch"},
    {"input_size": 336}, {"normalization": {"mean": [0, 0, 0]}},
    {"future_preprocessing_field": "must also be bound"},
])
def test_flags_and_all_runtime_fields_are_bound(configured, override):
    path, metadata = bundle(configured)
    assert trial.validate_trial_bundle(path, metadata, "maize")
    with trial.owner_trial_context(configured):
        assert not trial.deployment_eligible(configured, path, {**metadata, **override}, "maize")


@pytest.mark.parametrize("filename", ["weights.pt", "source-metadata.json", "owner-trial-report.json", "owner-trial-approval.json", "ood-final-report.json", "ood_index.npz"])
def test_every_checkpoint_index_and_evidence_file_is_actually_hashed(configured, filename):
    path, metadata = bundle(configured, method="knn")
    assert trial.validate_trial_bundle(path, metadata, "maize")
    with (path / filename).open("ab") as stream:
        stream.write(b"changed")
    with trial.owner_trial_context(configured):
        assert not trial.deployment_eligible(configured, path, metadata, "maize")


def test_sidecar_path_escape_and_independent_binding_mismatch_fail_closed(configured):
    path, metadata = bundle(configured)
    escaped = json.loads(json.dumps(metadata))
    escaped["owner_local_trial"]["report"]["file"] = "../owner-trial-report.json"
    with pytest.raises((ValueError, FileNotFoundError)):
        trial.validate_trial_bundle(path, escaped, "maize")
    review = json.loads((path / "owner-trial-approval.json").read_text())
    review["identity"]["trial_bindings"]["maize"]["weights_sha256"] = "a" * 64
    metadata["owner_local_trial"]["review"] = save(path / "owner-trial-approval.json", review)
    with pytest.raises(ValueError, match="independent approval"):
        trial.validate_trial_bundle(path, metadata, "maize")


@pytest.mark.parametrize("reviewer, accepted", [
    ("independent_gpt_6_1_sol", True), ("independent_gpt_6_3astra", False), ("gemini-neon", False),
])
def test_default_configuration_accepts_only_the_original_reviewer(configured, monkeypatch, reviewer, accepted):
    monkeypatch.delenv("AGRIVISION_REVIEWER_IDS", raising=False)
    path, metadata = bundle(configured, reviewer=reviewer)
    if accepted:
        assert trial.validate_trial_bundle(path, metadata, "maize")
    else:
        with pytest.raises(ValueError, match="independent approval"):
            trial.validate_trial_bundle(path, metadata, "maize")


@pytest.mark.parametrize("configured_ids, accepted", [
    ("independent_gpt_6_3astra", True), (" independent_gpt_6_1_sol,independent_gpt_6_3astra ,", True),
    ("independent_gemini_neon", False), ("independent_gpt_6_1_sol", False),
])
def test_configured_reviewers_decide_which_trial_bundles_load(configured, monkeypatch, configured_ids, accepted):
    path, metadata = bundle(configured, reviewer="independent_gpt_6_3astra")
    monkeypatch.setenv("AGRIVISION_REVIEWER_IDS", configured_ids)
    if accepted:
        assert trial.validate_trial_bundle(path, metadata, "maize")
    else:
        with pytest.raises(ValueError, match="independent approval"):
            trial.validate_trial_bundle(path, metadata, "maize")


def test_reviewer_list_in_the_env_file_reaches_the_trial_bundle_check(configured, tmp_path, monkeypatch):
    from app import config

    # delenv also restores whatever this machine has configured once the test ends.
    monkeypatch.delenv("AGRIVISION_REVIEWER_IDS", raising=False)
    (tmp_path / ".env").write_text("AGRIVISION_REVIEWER_IDS=independent_gpt_6_3astra\n", encoding="utf-8")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    config.Settings.from_env()
    path, metadata = bundle(configured, reviewer="independent_gpt_6_3astra")
    with trial.owner_trial_context(configured):
        assert trial.deployment_eligible(configured, path, metadata, "maize")
    # The same list applies: the original reviewer is not in it, so its bundle no longer loads.
    path, legacy = bundle(configured, "tomato", reviewer="independent_gpt_6_1_sol")
    with pytest.raises(ValueError, match="independent approval"):
        trial.validate_trial_bundle(path, legacy, "tomato")


def test_process_environment_takes_precedence_over_the_env_file(configured, tmp_path, monkeypatch):
    from app import config

    monkeypatch.delenv("AGRIVISION_REVIEWER_IDS", raising=False)
    monkeypatch.setenv("AGRIVISION_REVIEWER_IDS", "independent_gemini_neon")
    (tmp_path / ".env").write_text("AGRIVISION_REVIEWER_IDS=independent_gpt_6_3astra\n", encoding="utf-8")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    config.Settings.from_env()
    path, metadata = bundle(configured, reviewer="independent_gemini_neon")
    assert trial.validate_trial_bundle(path, metadata, "maize")
    path, other = bundle(configured, "tomato", reviewer="independent_gpt_6_3astra")
    with pytest.raises(ValueError, match="independent approval"):
        trial.validate_trial_bundle(path, other, "tomato")


@pytest.mark.parametrize("changed", ["runtime", "models", "overlap", "wechat"])
def test_isolation_checked_before_database_creation(configured, changed):
    if changed == "wechat":
        settings = replace(configured, wechat_login_enabled=True)
    elif changed == "overlap":
        settings = replace(configured, models=configured.runtime / "models")
    else:
        settings = replace(configured, **{changed: configured.root / changed})
    with pytest.raises(ValueError):
        create_app(settings)
    assert not (settings.runtime / "agrivision.sqlite3").exists()


def fake_predictor(monkeypatch, *, rejected=False):
    calls = []
    class Predictor:
        def __init__(self, path, _device, **_options):
            self.metadata = json.loads((path / "metadata.json").read_text())
        def predict_with_ood(self, _image):
            calls.append("expert")
            return {"candidates": [{"id": "maize_common_rust", "name": "Rust", "score": .99},
                {"id": "healthy", "name": "Healthy", "score": .01}],
                "ood": {"method": "msp", "status": "calibrated", "score": .4 if rejected else .1,
                        "threshold": .3, "rejected": rejected, "score_direction": "higher_is_unknown"}}
        def predict_context(self, _image):
            calls.append("crop")
            return {"candidates": [{"id": "maize", "score": .99}, {"id": "tomato", "score": .01}],
                "organ": "unknown", "organ_source": "model", "organ_status": "unvalidated", "organ_score": .99,
                "organ_candidates": [], "ood": {"method": "msp", "status": "calibrated", "score": .1,
                    "threshold": .3, "rejected": False, "score_direction": "higher_is_unknown"}}
    from ml.agrivision_ml import inference
    monkeypatch.setattr(inference, "Predictor", Predictor)
    return calls


def test_warm_predictor_caches_do_not_escape_permission_context(configured, monkeypatch):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    registry = ModelRegistry(configured, Knowledge(configured.root))
    crop = CropRecognizer(configured)
    with trial.owner_trial_context(configured):
        assert registry.predict("maize", BytesIO(b"not decoded"))["status"] == "identified"
        assert crop.predict(BytesIO(b"not decoded")).status == "recognized"
    assert registry.cache and crop._cache
    assert registry.metadata("maize") is None
    assert registry.predict("maize", BytesIO(b"not decoded"))["status"] == "needs_model"
    assert crop.predict(BytesIO(b"not decoded")).status == "model_unavailable"
    assert calls == ["expert", "crop"]
    for name in ("maize", "crop-identification"):
        path = configured.models / name / "metadata.json"
        altered = json.loads(path.read_text())
        altered["threshold"] = .01
        save(path, altered)
    with trial.owner_trial_context(configured):
        assert registry.predict("maize", BytesIO(b"not decoded"))["status"] == "needs_model"
        assert crop.predict(BytesIO(b"not decoded")).status == "model_unavailable"
    assert calls == ["expert", "crop"]


def test_loaded_predictor_metadata_must_match_actively_verified_metadata(configured):
    _path, metadata = bundle(configured)
    _path, crop_metadata = bundle(configured, "crop-identification")
    registry = ModelRegistry(configured, Knowledge(configured.root))
    crop = CropRecognizer(configured)
    def unexpected(_image):
        pytest.fail("A predictor with mismatched loaded metadata cannot perform a forward")
    for name, raw, target in (("maize", metadata, registry), ("crop-identification", crop_metadata, crop)):
        path = configured.models / name
        stamp = ((path / "weights.pt").stat().st_mtime_ns, (path / "metadata.json").stat().st_mtime_ns)
        cached = (stamp, SimpleNamespace(metadata={**raw, "labels": list(reversed(raw["labels"]))},
                                       predict_with_ood=unexpected, predict_context=unexpected))
        if target is registry:
            registry.cache[name] = cached
        else:
            crop._cache = cached
    with trial.owner_trial_context(configured):
        assert registry.predict("maize", BytesIO(b"not decoded"))["status"] == "model_error"
        assert crop.predict(BytesIO(b"not decoded")).status == "service_error"


def test_cached_selective_leaf_labels_cannot_escape_owner_context(configured):
    _path, metadata = bundle(configured, "crop-identification")
    crop = CropRecognizer(replace(configured, allow_experimental_leaf_gate=True))
    crop._cache = (None, SimpleNamespace(metadata=metadata,
        _leaf_gate_runtime=SimpleNamespace(eligible_crop_labels=("maize",))))
    assert crop.selective_leaf_labels() is None
    with trial.owner_trial_context(crop.settings):
        assert crop.selective_leaf_labels() == ("maize",)
    assert crop.selective_leaf_labels() is None


@pytest.mark.parametrize("server,client,headers", [
    ("0.0.0.0", "127.0.0.1", {}), ("127.0.0.1", "192.0.2.2", {}),
    ("127.0.0.1", "127.0.0.1", {"Forwarded": "for=127.0.0.1"}),
    ("127.0.0.1", "127.0.0.1", {"X-Forwarded-Host": "127.0.0.1"}),
    ("127.0.0.1", "127.0.0.1", {"Host": "attacker.example"}),
    ("127.0.0.1", "127.0.0.1", {"Host": "127.0.0.1:9999"}),
])
def test_loopback_and_host_verified_even_on_public_endpoints(configured, server, client, headers):
    with TestClient(create_app(configured), base_url="http://" + server, client=(client, 50000)) as api:
        assert api.get("/api/health", headers=headers).status_code == 403


def image():
    pixels = np.random.default_rng(42).integers(25, 230, (360, 480, 3), dtype=np.uint8)
    output = BytesIO()
    Image.fromarray(pixels).save(output, "JPEG")
    return {"file": ("synthetic.jpg", output.getvalue(), "image/jpeg")}


@pytest.mark.parametrize("rejected", [False, True])
def test_existing_authenticated_manual_upload_uses_real_path_and_preserves_ood(configured, monkeypatch, account_headers, rejected):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch, rejected=rejected)
    app = create_app(configured)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api:
        public = api.get("/api/meta").json()
        assert not public["crop_recognition"]["ready"]
        assert not next(item for item in public["models"] if item["crop"] == "maize")["ready"]
        assert api.post("/api/cases").status_code == 401
        assert calls == []
        headers = account_headers(api)
        admin_meta = api.get("/api/meta", headers=headers)
        assert admin_meta.headers["cache-control"] == "private, no-store"
        assert admin_meta.json()["crop_recognition"]["release_stage"] == trial.STAGE
        expert = next(item for item in admin_meta.json()["models"] if item["crop"] == "maize")
        assert expert["ready"] and expert["experimental"] and expert["quality_gate_passed"] is False
        # The crop model's organ head certified this upload; a named crop still passes the organ check.
        recognize = app.state.crop_recognizer.predict
        monkeypatch.setattr(app.state.crop_recognizer, "predict", lambda source: recognize(source).model_copy(
            update={"organ": "leaf", "organ_status": "recognized", "organ_score": .95}))
        response = api.post("/api/cases", headers=headers, data={"crop": "maize"}, files=image())
        monkeypatch.setattr(app.state.crop_recognizer, "predict", recognize)
        assert response.status_code == 201, response.text
        result = response.json()
        assert result["status"] == ("uncertain" if rejected else "identified")
        assert result["versions"][-1]["validation_scope"] == "owner-local-functional-trial"
        assert result["versions"][-1]["ood"]["rejected"] is rejected
        image_url = result["images"][0]["url"]
        assert api.get(image_url).status_code == 200
        assert calls == ["crop", "expert"]
        # The owner opt-in cannot invent a validated organ or open automatic routing.
        response = api.post("/api/cases", headers=headers, files=image())
        assert response.status_code == 201, response.text
        assert response.json()["status"] == "needs_leaf_photo"
        assert calls == ["crop", "expert", "crop"]
        assert not api.get("/api/meta").json()["crop_recognition"]["ready"]
        assert api.post("/api/crop-recognition", files=image()).status_code == 401
        old_verify = app.state.auth.verify
        def verify(token):
            if token == "member":
                return {"id": "member", "role": "member"}
            if token == "other-admin":
                return {"id": "not-the-existing-owner", "role": "admin"}
            return old_verify(token)
        monkeypatch.setattr(app.state.auth, "verify", verify)
        assert api.post("/api/crop-recognition", headers={"Authorization": "Bearer member"}).status_code == 403
        assert api.post("/api/crop-recognition", headers={"Authorization": "Bearer other-admin"}).status_code == 403
        assert calls == ["crop", "expert", "crop"]
        assert api.post("/api/auth/logout", headers=headers).status_code == 204
        assert api.get(image_url).status_code == 401
        assert api.post("/api/crop-recognition", headers=headers, files=image()).status_code == 401
        assert calls == ["crop", "expert", "crop"]


@pytest.mark.parametrize("rejected", [False, True])
def test_postphoto_trial_preserves_unvalidated_organ_history_and_expert_ood(configured, monkeypatch, account_headers, rejected):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch, rejected=rejected)
    app = create_app(configured)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api:
        assert "owner_local_trial" not in api.get("/api/meta").json()
        headers = account_headers(api)
        controls = api.get("/api/meta", headers=headers).json()["owner_local_trial"]
        assert controls == {"manual_leaf_trial": True, "crops": [{"crop": "maize", "name": "玉米", "version": "synthetic-owner-trial"}]}
        original = api.post("/api/cases", headers=headers, files=image()).json()
        path = f"/api/cases/{original['id']}/images/{original['images'][0]['id']}/crop"
        assert original["status"] == "needs_leaf_photo"
        regular = api.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(original)}).json()
        assert regular["status"] == "needs_leaf_photo"
        assert calls == ["crop", "crop"]
        result = api.post(path, headers=headers, json={"crop": "maize", "manual_trial": True, "leaf_confirmed": True,
                                                       "expected_request_id": latest(regular)})
        assert result.status_code == 200, result.text
        record = result.json()
        assert record["status"] == ("uncertain" if rejected else "identified")
        assert record["model_version"] == "synthetic-owner-trial"
        photo = record["images"][0]
        assert photo["organ"] == "unknown" and photo["routing"]["organ_status"] == "unvalidated"
        assert photo["automatic_routing"] is True
        assert photo["manual_trial"]["source"] == "user_manual_trial"
        assert photo["manual_trial"]["leaf_confirmed"] is True
        assert photo["manual_trial"]["model_version"] == record["model_version"]
        assert photo["manual_trial"]["m1_quality"]["issues"] == []
        evidence = record["recognition"]["image_results"][0]
        assert evidence["manual_trial"] == photo["manual_trial"]
        assert record["evidence"]["image_results"][0]["manual_trial"] == photo["manual_trial"]
        assert evidence["ood"]["rejected"] is rejected
        assert evidence["routing"]["crop_source"] == "user_manual_trial"
        assert record["versions"][0]["status"] == "needs_leaf_photo"
        assert record["versions"][-1]["trigger"] == "owner_manual_trial"
        assert record["versions"][-1]["manual_trial"] == photo["manual_trial"]
        # The trial takes the same routing decision as a confirmation: the crop model is consulted once more.
        assert calls == ["crop", "crop", "crop", "expert"]
        retried = api.post(f"/api/cases/{record['id']}/retry", headers=headers).json()
        assert retried["status"] == "needs_leaf_photo"
        assert "manual_trial" not in retried["recognition"]["image_results"][0]
        assert calls == ["crop", "crop", "crop", "expert", "crop"]


@pytest.mark.parametrize("field,value", [
    ("manual_trial", 1), ("manual_trial", 0), ("manual_trial", "true"),
    ("manual_trial", "false"), ("manual_trial", None), ("leaf_confirmed", 1),
    ("leaf_confirmed", "true"), ("leaf_confirmed", None),
])
def test_manual_trial_switches_are_strict_json_booleans(configured, account_headers, field, value):
    with TestClient(create_app(configured), base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api:
        headers = account_headers(api)
        payload = {"crop": "maize", "manual_trial": True, "leaf_confirmed": True, field: value}
        assert api.post("/api/cases/missing/images/missing/crop", headers=headers, json=payload).status_code == 422


def test_ordinary_server_never_accepts_manual_trial_even_with_experimental_optin(configured, account_headers):
    app = create_app(replace(configured, allow_owner_local_trial=False))
    with TestClient(app) as api:
        headers = account_headers(api)
        assert "owner_local_trial" not in api.get("/api/meta", headers=headers).json()
        response = api.post("/api/cases/missing/images/missing/crop", headers=headers,
                            json={"crop": "maize", "manual_trial": True, "leaf_confirmed": True})
        assert response.status_code == 403


def test_postphoto_trial_requires_leaf_ack_ready_allowed_expert_and_shared_upload_quota(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    app = create_app(replace(configured, recognition_per_minute=1))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        seen = latest(record)
        assert api.post(path, headers=headers, json={"crop": "maize", "manual_trial": True, "expected_request_id": seen}).status_code == 422
        for crop_id in ("radish", "okra", "carrot", "wheat"):
            assert api.post(path, headers=headers, json={"crop": crop_id, "manual_trial": True, "leaf_confirmed": True,
                                                         "expected_request_id": seen}).status_code == 422
        exhausted = api.post(path, headers=headers, json={"crop": "maize", "manual_trial": True, "leaf_confirmed": True,
                                                          "expected_request_id": seen})
        assert exhausted.status_code == 429
        assert exhausted.headers["retry-after"]
        assert calls == ["crop"]


def test_manual_trial_rechecks_stored_image_M1_and_still_enforces_case_ownership(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    app = create_app(configured)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        photo_id = record["images"][0]["id"]
        path = f"/api/cases/{record['id']}/images/{photo_id}/crop"
        payload = {"crop": "maize", "manual_trial": True, "leaf_confirmed": True, "expected_request_id": latest(record)}
        foreign = {**app.state.store.get("u_dev-admin", record["id"]), "id": "foreign-case"}
        app.state.store.save("u_another-owner", foreign)
        assert api.post(f"/api/cases/foreign-case/images/{photo_id}/crop", headers=headers, json=payload).status_code == 404
        assert api.post(path, json=payload).status_code == 401
        raw = configured.runtime / "images" / record["id"] / (photo_id + ".jpg")
        raw.write_bytes(b"invalid despite an older saved M1 pass")
        assert api.post(path, headers=headers, json=payload).status_code == 422
        assert calls == ["crop"]
        saved = app.state.store.get("u_dev-admin", record["id"])
        assert len(saved["versions"]) == 1 and "manual_trial" not in saved["images"][0]


@pytest.mark.parametrize("rejected", [False, True])
def test_confirmed_crop_with_an_admin_leaf_confirmation_reaches_the_trial_expert(configured, monkeypatch, account_headers, rejected):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch, rejected=rejected)
    app = create_app(configured)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api:
        headers = account_headers(api)
        original = api.post("/api/cases", headers=headers, files=image()).json()
        photo_id = original["images"][0]["id"]
        path = f"/api/cases/{original['id']}/images/{photo_id}/crop"
        assert original["status"] == "needs_leaf_photo"
        # Without the confirmation the chosen crop is kept and the stop names the unverified organ check.
        plain = api.post(path, headers=headers, json={"crop": "maize", "expected_request_id": latest(original)}).json()
        assert plain["status"] == "needs_leaf_photo" and plain["crop"] == "maize"
        assert plain["recognition"]["image_results"][0]["expert_called"] is False
        assert plain["title"].endswith("，当前暂无法验证叶片，病害识别暂不可用")
        route = plain["recognition"]["image_results"][0]["routing"]
        assert route["crop_source"] == "user_confirmed" and route["stop_reason"] == "organ_not_model_certified"
        assert route["organ_source"] == "model" and "leaf_confirmation" not in plain["images"][0]
        assert calls == ["crop", "crop"]
        result = api.post(path, headers=headers, json={"crop": "maize", "leaf_confirmed": True, "expected_request_id": latest(plain)})
        assert result.status_code == 200, result.text
        record = result.json()
        assert record["status"] == ("uncertain" if rejected else "identified")
        assert record["disease_id"] == (None if rejected else "maize_common_rust")
        assert record["experimental"] is True and record["validation_scope"] == "owner-local-manual-leaf-trial"
        assert "manual_trial" not in record and "manual_trial" not in record["images"][0]
        route = record["recognition"]["image_results"][0]["routing"]
        # The confirmation is labelled as a user statement, never as a verified organ.
        assert route["organ"] == "leaf" and route["organ_name"] == "叶片"
        assert route["organ_source"] == "user_confirmed" and route["organ_status"] == "user_confirmed"
        assert route["organ_verified"] is False and route["model_organ_status"] == "unvalidated"
        assert route["decision"] == "routed" and route["stop_reason"] is None
        assert record["images"][0]["organ_source"] == "user_confirmed"
        assert record["images"][0]["leaf_confirmation"]["crop"] == "maize"
        assert record["versions"][-1]["trigger"] == "crop_confirmation"
        assert record["recognition"]["image_results"][0]["expert_called"] is True
        assert record["recognition"]["image_results"][0]["ood"]["rejected"] is rejected
        assert calls == ["crop", "crop", "crop", "expert"]


def test_leaf_confirmation_is_bound_to_one_photo_and_one_crop(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    app = create_app(configured)
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        case_path = f"/api/cases/{record['id']}"
        path = f"{case_path}/images/{record['images'][0]['id']}/crop"
        confirmed = {"crop": "maize", "leaf_confirmed": True}
        first = api.post(path, headers=headers, json={**confirmed, "expected_request_id": latest(record)}).json()
        assert first["status"] == "identified"
        assert calls == ["crop", "crop", "expert"]
        # Correcting the photo to another crop ends its confirmation.
        corrected = api.post(path, headers=headers, json={"crop": "tomato", "expected_request_id": latest(first)}).json()
        assert corrected["status"] == "unsupported_crop_disease" and corrected["crop"] == "tomato"
        assert "leaf_confirmation" not in corrected["images"][0]
        retried = api.post(f"{case_path}/retry", headers=headers).json()
        assert retried["status"] == "unsupported_crop_disease"
        # Only a crop with a ready leaf expert can carry the confirmation.
        for crop_id in ("tomato", "radish"):
            refused = api.post(path, headers=headers, json={"crop": crop_id, "leaf_confirmed": True,
                                                            "expected_request_id": latest(retried)})
            assert refused.status_code == 422, refused.text
        assert calls == ["crop", "crop", "expert", "crop", "crop"]
        assert api.post(path, headers=headers, json={**confirmed, "expected_request_id": latest(retried)}).json()["status"] == "identified"
        # The same photo and crop keep their confirmation.
        retried = api.post(f"{case_path}/retry", headers=headers).json()
        assert retried["status"] == "identified" and retried["experimental"] is True
        assert retried["recognition"]["image_results"][0]["routing"]["organ_source"] == "user_confirmed"
        assert calls == ["crop", "crop", "expert", "crop", "crop", "crop", "expert", "crop", "expert"]
        # Another photo does not inherit it.
        second = api.post(f"{case_path}/images", headers=headers, files=image()).json()
        second_path = f"{case_path}/images/{second['images'][1]['id']}/crop"
        added = api.post(second_path, headers=headers, json={"crop": "maize", "expected_request_id": latest(second)}).json()
        second_result = added["recognition"]["image_results"][1]
        assert second_result["status"] == "needs_leaf_photo" and second_result["expert_called"] is False
        assert "leaf_confirmation" not in added["images"][1]
        assert added["recognition"]["image_results"][0]["routing"]["organ_source"] == "user_confirmed"
        assert calls == ["crop", "crop", "expert", "crop", "crop", "crop", "expert", "crop", "expert", "crop", "crop"]


def test_a_photo_judged_not_to_be_a_leaf_is_not_overridden_by_the_confirmation(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    app = create_app(configured)
    app.state.crop_recognizer.predict = lambda _: {
        "status": "recognized", "crop_id": "maize", "model_version": "crop-test",
        "candidates": [{"id": "maize", "name": "玉米", "score": .99}],
        "organ": "edible_organ", "organ_source": "model", "organ_status": "recognized", "organ_score": .95}
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        assert record["status"] == "needs_leaf_photo" and "裁剪" in record["title"]
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        result = api.post(path, headers=headers, json={"crop": "maize", "leaf_confirmed": True, "expected_request_id": latest(record)}).json()
        route = result["recognition"]["image_results"][0]["routing"]
        assert result["status"] == "needs_leaf_photo" and result["disease_id"] is None
        assert route["decision"] == "organ_mismatch" and route["stop_reason"] == "organ_not_leaf"
        assert route["organ"] == "edible_organ" and route["organ_verified"] is True
        assert route["organ_source"] == "model" and "leaf_confirmation" not in result["images"][0]
        assert calls == []


def test_leaf_confirmation_is_refused_outside_the_local_administrator_trial(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    payload = {"crop": "maize", "leaf_confirmed": True}
    # An ordinary server keeps the organ check even with every experimental opt-in.
    ordinary = create_app(replace(configured, allow_owner_local_trial=False))
    with TestClient(ordinary) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        response = api.post(f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop", headers=headers, json=payload)
        assert response.status_code == 403 and response.json()["detail"] == "叶片确认仅供本机管理员试用"
        unchanged = api.get(f"/api/cases/{record['id']}", headers=headers).json()
        assert len(unchanged["versions"]) == 1 and "leaf_confirmation" not in unchanged["images"][0]
        assert api.post("/api/cases/missing/images/missing/crop", json=payload).status_code == 401
        assert calls == []
    app = create_app(configured)
    old_verify = app.state.auth.verify
    monkeypatch.setattr(app.state.auth, "verify", lambda token: (
        {"id": "member", "role": "member"} if token == "member" else old_verify(token)))
    with TestClient(app) as api:
        response = api.post("/api/cases/missing/images/missing/crop",
                            headers={"Authorization": "Bearer member"}, json=payload)
        assert response.status_code == 403
    assert calls == []


# ---------------------------------------------------------------- review fixes

def trial_client(app):
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))


def test_choosing_unsure_with_a_manual_trial_mark_is_refused(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    with trial_client(create_app(configured)) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        refused = api.post(path, headers=headers, json={"crop": "other", "manual_trial": True, "leaf_confirmed": True,
                                                        "expected_request_id": latest(record)})
        assert refused.status_code == 422 and refused.json()["detail"] == "不确定/其他不能用于手动试用，请先选择作物"
        saved = app_record(api, record)
        assert len(saved["versions"]) == 1 and calls == ["crop"]


def app_record(api, record):
    return api.app.state.store.get("u_dev-admin", record["id"])


def test_a_leaf_confirmation_never_downgrades_a_leaf_the_organ_check_already_certified(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    app = create_app(configured)
    recognize = app.state.crop_recognizer.predict
    monkeypatch.setattr(app.state.crop_recognizer, "predict", lambda source: recognize(source).model_copy(
        update={"organ": "leaf", "organ_status": "recognized", "organ_score": .95}))
    with trial_client(app) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        assert record["status"] == "awaiting_crop_confirmation"
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        result = api.post(path, headers=headers, json={"crop": "maize", "leaf_confirmed": True, "expected_request_id": latest(record)})
        assert result.status_code == 200, result.text
        result = result.json()
        assert result["status"] == "identified" and calls == ["crop", "crop", "expert"]
        route = result["recognition"]["image_results"][0]["routing"]
        # The organ stays what the model certified; no trial marks are added.
        assert route["organ"] == "leaf" and route["organ_source"] == "model" and route["organ_status"] == "recognized"
        assert route["organ_verified"] is True and route["organ_score"] == .95 and "model_organ" not in route
        assert "leaf_confirmation" not in result["images"][0]
        assert result["validation_scope"] != "owner-local-manual-leaf-trial"


def test_a_retry_drops_a_leaf_confirmation_once_the_trial_or_the_expert_is_no_longer_available(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    app = create_app(configured)
    with trial_client(app) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        case_path = f"/api/cases/{record['id']}"
        path = f"{case_path}/images/{record['images'][0]['id']}/crop"
        confirmed = {"crop": "maize", "leaf_confirmed": True}
        first = api.post(path, headers=headers, json={**confirmed, "expected_request_id": latest(record)}).json()
        assert first["status"] == "identified" and "leaf_confirmation" in first["images"][0]
        # The expert is no longer ready: the retry keeps the crop, but may not reuse the confirmation.
        monkeypatch.setattr(app.state.registry, "metadata", lambda _: None)
        retried = api.post(f"{case_path}/retry", headers=headers).json()
        assert retried["status"] == "unsupported_crop_disease" and "leaf_confirmation" not in retried["images"][0]
        assert retried["recognition"]["image_results"][0]["expert_called"] is False
        assert calls == ["crop", "crop", "expert", "crop"]
        # Repeating the earlier leaf-confirmed choice is refused now that the expert is gone.
        refused = api.post(path, headers=headers, json={**confirmed, "expected_request_id": latest(retried)})
        assert refused.status_code == 422
    # With the trial switched off, the same record no longer carries a usable confirmation.
    monkeypatch.undo()
    calls = fake_predictor(monkeypatch)
    with TestClient(create_app(replace(configured, allow_owner_local_trial=False))) as api:
        headers = account_headers(api)
        saved = api.app.state.store.get("u_dev-admin", record["id"])
        saved["images"][0]["leaf_confirmation"] = {"crop": "maize", "image_id": record["images"][0]["id"]}
        api.app.state.store.save("u_dev-admin", saved)
        retried = api.post(f"{case_path}/retry", headers=headers).json()
        # Without the trial the crop model is not loaded either; the named crop does not replace its leaf check.
        assert retried["status"] == "needs_model" and "leaf_confirmation" not in retried["images"][0]
        assert calls == []
        repeated = api.post(path, headers=headers, json={**confirmed, "expected_request_id": latest(retried)})
        assert repeated.status_code == 403 and repeated.json()["detail"] == "叶片确认仅供本机管理员试用"


def test_switching_between_a_manual_trial_and_an_ordinary_confirmation_leaves_no_field_behind(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    app = create_app(configured)
    original = app.state.registry.predict
    boxes = {"prediction_type": "lesion_detection", "detections": [{"id": "lesion", "name": "病斑", "score": .9, "box": [.1, .1, .5, .5]}],
             "box_format": "normalized_xyxy", "image_width": 300, "image_height": 400}
    # Only the manual trial's expert answers with detection boxes.
    detections = iter([True, False, True])
    monkeypatch.setattr(app.state.registry, "predict", lambda crop, source: (
        {**original(crop, source), **boxes} if next(detections) else original(crop, source)))
    with trial_client(app) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        trial = {"crop": "maize", "manual_trial": True, "leaf_confirmed": True}
        first = api.post(path, headers=headers, json={**trial, "expected_request_id": latest(record)}).json()
        assert first["detections"] == boxes["detections"] and first["images"][0]["manual_trial"]["source"] == "user_manual_trial"
        assert "leaf_confirmation" not in first["images"][0]
        # An ordinary confirmation with a leaf mark replaces the trial result whole.
        confirmed = api.post(path, headers=headers, json={"crop": "maize", "leaf_confirmed": True, "expected_request_id": latest(first)}).json()
        assert confirmed["status"] == "identified" and confirmed["images"][0]["leaf_confirmation"]["crop"] == "maize"
        assert "manual_trial" not in confirmed["images"][0] and "manual_trial" not in confirmed["recognition"]["image_results"][0]
        current = {key: value for key, value in confirmed.items() if key not in ("versions", "messages", "recognition", "images", "evidence")}
        for key in boxes:
            assert key not in current, key
        assert confirmed["validation_scope"] == "owner-local-manual-leaf-trial"
        # Back to a manual trial: the confirmation mark is gone and the trial's own marks are back.
        again = api.post(path, headers=headers, json={**trial, "expected_request_id": latest(confirmed)}).json()
        assert again["images"][0]["manual_trial"]["source"] == "user_manual_trial" and "leaf_confirmation" not in again["images"][0]
        assert again["detections"] == boxes["detections"] and again["validation_scope"] == "owner-local-manual-leaf-trial"
        assert again["recognition"]["image_results"][0]["manual_trial"] == again["images"][0]["manual_trial"]
        assert calls == ["crop", "crop", "expert", "crop", "expert", "crop", "expert"]


def test_a_manual_trial_stops_when_the_model_judges_the_photo_not_to_be_a_leaf(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    app = create_app(configured)
    app.state.crop_recognizer.predict = lambda _: {
        "status": "recognized", "crop_id": "maize", "model_version": "crop-test",
        "candidates": [{"id": "maize", "name": "玉米", "score": .99}],
        "organ": "edible_organ", "organ_source": "model", "organ_status": "recognized", "organ_score": .95}
    with trial_client(app) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        assert record["status"] == "needs_leaf_photo"
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        refused = api.post(path, headers=headers, json={"crop": "maize", "manual_trial": True, "leaf_confirmed": True,
                                                        "expected_request_id": latest(record)})
        # The trial takes the same routing decision as a leaf confirmation: the model's verdict stands.
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"] == "模型判断这张照片的主体不是叶片，不能用于手动试用，请换用清晰的叶片照片"
        saved = app_record(api, record)
        assert len(saved["versions"]) == 1 and saved["status"] == "needs_leaf_photo"
        assert "manual_trial" not in saved["images"][0] and calls == []


def test_a_leaf_confirmation_goes_on_when_the_crop_model_fails(configured, monkeypatch, account_headers):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    app = create_app(configured)
    with trial_client(app) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        # The crop is confirmed by the administrator together with the leaf, so the failed crop model is not a stop.
        app.state.crop_recognizer.predict = lambda _: {"status": "service_error", "crop_id": None, "candidates": []}
        result = api.post(path, headers=headers, json={"crop": "maize", "leaf_confirmed": True,
                                                       "expected_request_id": latest(record)})
        assert result.status_code == 200, result.text
        assert result.json()["status"] == "identified" and calls == ["crop", "expert"]


# ---------------------------------------------------------------- second content review

def test_withdrawing_a_confirmed_leaf_clears_the_declaration_and_restores_the_models_organ_evidence(
    configured, monkeypatch, account_headers
):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    with trial_client(create_app(configured)) as api:
        headers = account_headers(api)
        record = api.post("/api/cases", headers=headers, files=image()).json()
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        model = record["recognition"]["image_results"][0]["routing"]
        confirmed = api.post(path, headers=headers, json={"crop": "maize", "leaf_confirmed": True,
                                                          "expected_request_id": latest(record)})
        assert confirmed.status_code == 200, confirmed.text
        confirmed = confirmed.json()
        assert confirmed["status"] == "identified" and confirmed["images"][0]["leaf_confirmation"]["crop"] == "maize"
        assert confirmed["images"][0]["organ"] == "leaf" and confirmed["images"][0]["organ_source"] == "user_confirmed"
        declined = api.post(path, headers=headers, json={"crop": "other", "expected_request_id": latest(confirmed)})
        assert declined.status_code == 200, declined.text
        declined = declined.json()
        saved = app_record(api, record)
    # The photo: the declaration is gone and the organ is the model's own answer again.
    photo = declined["images"][0]
    assert "leaf_confirmation" not in photo and "manual_trial" not in photo
    assert photo["crop"] is None and photo["organ"] == "unknown" and photo["organ_source"] == "model"
    assert photo["model_routing"] == record["images"][0]["model_routing"]
    assert saved["images"][0] == {key: value for key, value in photo.items() if key != "url"}
    # The routing: every organ field is the model's, none carries the user's confirmation.
    route = photo["routing"]
    for key in ("organ", "organ_name", "organ_source", "organ_status", "organ_score", "organ_verified"):
        assert route[key] == model[key], key
    assert route["organ"] == "unknown" and route["organ_verified"] is False
    assert "model_organ" not in route and "model_organ_status" not in route
    assert route["crop_source"] == "user_declined" and route["stop_reason"] == "crop_not_confirmed"
    for key in ("expert_ready", "disease_crop_id", "crop_ood_skipped"):
        assert key not in route, key
    # The receipt the page reads, and the record's own fields.
    receipt = declined["recognition"]["image_results"][0]
    assert receipt["organ"] == "unknown" and receipt["organ_source"] == "model"
    assert receipt["routing"] == route and receipt["disease_id"] is None
    assert declined["organ"] == "unknown" and declined["organ_source"] == "model" and declined["routing"] == route
    assert declined["status"] == "needs_crop_confirmation" and declined["disease_id"] is None
    assert declined["experimental"] is False and declined["model_version"] is None
    assert declined["expert_called"] is False
    for key in ("validation_scope", "quality_gate_passed", "decision_policy", "ood"):
        assert key not in declined, key
    assert "maize_common_rust" not in json.dumps({key: value for key, value in declined.items()
                                                  if key not in ("versions", "messages")}, ensure_ascii=False)
    # The version history keeps both the confirmation and the withdrawal.
    assert [(version.get("trigger"), version["routing"]["organ_source"]) for version in declined["versions"]] == [
        (None, "model"), ("crop_confirmation", "user_confirmed"), ("crop_declined", "model")]
    assert declined["versions"][1]["routing"]["organ"] == "leaf" and declined["versions"][1]["disease_id"] == "maize_common_rust"
    assert calls == ["crop", "crop", "expert"]


@pytest.mark.parametrize("named_by", ["upload", "confirmation"])
def test_withdrawing_after_another_crop_or_without_model_evidence_leaves_no_confirmed_organ(
    configured, monkeypatch, account_headers, named_by
):
    bundle(configured)
    bundle(configured, "crop-identification")
    calls = fake_predictor(monkeypatch)
    with trial_client(create_app(configured)) as api:
        headers = account_headers(api)
        if named_by == "upload":
            # A named upload never records the model's own routing; there is no organ evidence to restore.
            record = api.post("/api/cases", headers=headers, files=image(), data={"crop": "maize"}).json()
            source, status = "unavailable", "unvalidated"
        else:
            record = api.post("/api/cases", headers=headers, files=image()).json()
            source, status = "model", "unvalidated"
        path = f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop"
        confirmed = api.post(path, headers=headers, json={"crop": "maize", "leaf_confirmed": True,
                                                          "expected_request_id": latest(record)}).json()
        assert confirmed["status"] == "identified" and confirmed["images"][0]["organ"] == "leaf"
        if named_by == "confirmation":
            # Another crop ends the confirmation by the ordinary path first.
            confirmed = api.post(path, headers=headers, json={"crop": "tomato", "expected_request_id": latest(confirmed)}).json()
            assert confirmed["status"] == "unsupported_crop_disease" and confirmed["routing"]["crop_source"] == "user_confirmed"
        declined = api.post(path, headers=headers, json={"crop": "other", "expected_request_id": latest(confirmed)})
        assert declined.status_code == 200, declined.text
        declined = declined.json()
    photo = declined["images"][0]
    assert "leaf_confirmation" not in photo and photo["organ"] == "unknown"
    assert photo["organ_source"] == source and photo["routing"]["organ_source"] == source
    assert photo["routing"]["organ_status"] == status and photo["routing"]["organ_verified"] is False
    assert "model_organ" not in photo["routing"]
    assert declined["organ"] == "unknown" and declined["disease_id"] is None
    assert declined["versions"][-1]["trigger"] == "crop_declined" and len(declined["versions"]) == (4 if named_by == "confirmation" else 3)
    assert calls.count("expert") == 1
