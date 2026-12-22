"""The proxy baseline keeps the API rule, drops exposed images and refuses sealed pools."""
import importlib.util
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import pytest

import ml.agrivision_ml.inference as inference
from ml.agrivision_ml.inference import Predictor

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/production_baseline.py"
spec = importlib.util.spec_from_file_location("production_baseline", SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


@pytest.fixture(autouse=True)
def synthetic_open_input_boundary(tmp_path, monkeypatch):
    """Legacy rule/lifecycle tests isolate the new access gate; full gate tests are separate.

    Only this test's temp tree is readable. This is an explicit mock, not a custodian receipt.
    """
    from types import SimpleNamespace

    def content(config, name, role):
        path = (config["assets_root"] / name).resolve()
        assert path.is_relative_to(tmp_path.resolve()), "legacy fixture must never read real inputs"
        return path.read_bytes()

    monkeypatch.setattr(baseline, "input_content", content)
    monkeypatch.setattr(baseline, "approved_input_bytes", content)
    monkeypatch.setattr(baseline, "input_entry", lambda *args: {})
    monkeypatch.setattr(baseline, "preflight_inputs", lambda *args: None)
    monkeypatch.setattr(baseline, "approval", lambda *args: SimpleNamespace(sha256="synthetic"))
    monkeypatch.setattr(baseline, "measured_models", lambda config: set(config.get("exposure_manifests", {})))


def disease_metadata():
    return {"labels": ["crop_spot", "healthy"], "threshold": .6, "margin": .2, "temperature": 1.}


def record(truth, predicted, accepted):
    return {"truth": truth, "predicted": predicted, "accepted": accepted, "group": "g",
            "correct": predicted == truth}


def test_decision_follows_threshold_margin_and_rejection_labels():
    labels = ["crop_spot", "healthy"]
    metadata = disease_metadata()
    assert baseline.decide([.7, .3], labels, metadata)["accepted"] is True
    assert baseline.decide([.55, .45], labels, metadata)["rejection_reason"] == "confidence"
    assert baseline.decide([.7, .55], labels, metadata)["rejection_reason"] == "confidence"
    # A label reserved for rejection is refused even with a confident score.
    sentinel = ["crop_spot", "crop_other"]
    rejected = baseline.decide([.1, .9], sentinel, {**metadata, "labels": sentinel, "crop": "crop"})
    assert rejected["accepted"] is False and rejected["rejection_reason"] == "rejection_label"
    with pytest.raises(ValueError):
        baseline.decide([.9, .1], labels, {**metadata, "ood": {"method": "msp"}})


def test_disease_score_reports_healthy_confusions_and_absent_classes():
    labels = ["crop_spot", "crop_rust", "healthy"]
    # A diseased image is accepted as healthy and a healthy image is accepted as diseased.
    records = [record("crop_spot", "healthy", True), record("crop_spot", "crop_rust", False),
               record("healthy", "crop_spot", True), record("healthy", "healthy", True),
               record("crop_spot", "crop_spot", False), record("crop_spot", "crop_spot", True)]
    result = baseline.score(records, labels, "known")
    assert result["images"] == 6 and result["classes_without_truth"] == ["crop_rust"]
    # F1 is 4/7 for crop_spot (two right of three predicted) and 1/2 for healthy; rust has no truth image.
    assert result["macro_f1_classes_with_truth"] == pytest.approx(15 / 28)
    assert result["coverage"] == pytest.approx(4 / 6)
    assert result["diseased_accepted_healthy"] == 1 and result["healthy_accepted_diseased"] == 1
    assert result["diseased_accepted_healthy_rate"] == pytest.approx(1 / 4)
    assert result["healthy_accepted_diseased_rate"] == pytest.approx(1 / 2)
    assert [row["recall"] for row in result["per_class"]] == [pytest.approx(2 / 4), None, pytest.approx(1 / 2)]


def test_unknown_input_is_correct_only_when_rejected():
    unknown = baseline.score([record("unknown", "crop_spot", True), record("unknown", "crop_spot", False)],
                             ["crop_spot", "healthy"], "unknown")
    assert unknown["accepted_as_known"] == 1 and unknown["false_accept_rate"] == pytest.approx(.5)
    known = baseline.score([record("crop_spot", "crop_spot", True), record("crop_spot", "healthy", False)],
                           ["crop_spot", "healthy"], "known")
    assert known["rejected"] == 1 and known["rejected_rate"] == pytest.approx(.5)


def test_rows_are_selected_by_split_stratum_and_hash_order(tmp_path):
    fields = ["path", "label", "group", "sha256", "split"]
    rows = [["a.jpg", "crop", "g1", "3", "val"], ["b.jpg", "crop", "g2", "1", "val"],
            ["c.jpg", "crop", "g3", "2", "train"], ["d.jpg", "crop", "g4", "4", "val"]]
    (tmp_path / "manifest.csv").write_text(",".join(fields) + "\n" + "\n".join(",".join(r) for r in rows))
    (tmp_path / "sources.csv").write_text("path,part\na.jpg,leaf\nb.jpg,spike\nc.jpg,leaf\nd.jpg,leaf\n")
    config = {"assets_root": tmp_path, "exposure_manifests": {}}
    run = {"pool": "A", "manifest": "manifest.csv", "split": "val", "strata": ["part"], "strata_from": "sources.csv"}
    _, selected = baseline.select_rows(config, run)
    assert [row["path"] for row in selected] == ["a.jpg", "b.jpg", "d.jpg"]
    assert selected[0]["strata"] == {"part": "leaf"}
    # A limit is deterministic and a stratum filter keeps only recorded matching values.
    _, limited = baseline.select_rows(config, {**run, "limit": 2})
    assert [row["path"] for row in limited] == ["b.jpg", "a.jpg"]
    _, leaves = baseline.select_rows(config, {**run, "where": {"part": "leaf"}})
    assert [row["path"] for row in leaves] == ["a.jpg", "d.jpg"]


def test_train_exposure_lists_every_model_that_saw_the_image(tmp_path):
    fields = ["path", "label", "group", "sha256", "split"]
    (tmp_path / "a.csv").write_text(",".join(fields) + "\na.jpg,c,g,1,train\n")
    (tmp_path / "b.csv").write_text(",".join(fields) + "\nb.jpg,c,g,2,train\n")
    config = {"assets_root": tmp_path, "exposure_manifests": {"a": "a.csv", "b": "b.csv"}}
    assert dict(baseline.train_exposure(config)) == {"1": {"a"}, "2": {"b"}}


def test_measured_pool_refuses_a_sealed_run():
    with pytest.raises(ValueError):
        baseline.measure_run({"runs": [{"id": "t", "pool": "T"}]}, {}, "t", Path("unused"))
    with pytest.raises(ValueError):
        baseline.measure_run({"runs": [{"id": "c", "pool": "C"}]}, {}, "c", Path("unused"))


def test_crop_truth_validation_refuses_disease_labels_before_measurement():
    with pytest.raises(ValueError, match="Task labels"):
        baseline.validate_truth({"id": "crop"}, [{"label": "wheat_stripe_rust"}], ["wheat", "maize"])
    baseline.validate_truth({"id": "unknown", "truth": "unknown"}, [{"label": "potato"}], ["wheat", "maize"])


def test_input_identity_includes_rights_and_exposure_source_tables(tmp_path, monkeypatch):
    (tmp_path / "manifest.csv").write_text("path,label,group,sha256,split\n")
    (tmp_path / "sources.csv").write_text("path,license\na.jpg,CC BY 4.0\n")
    config = {"assets_root": tmp_path, "exposure_manifests": {"x": "manifest.csv"}, "packages": {},
              "runs": [{"id": "a", "pool": "A", "model": "x", "manifest": "manifest.csv", "rights_from": "sources.csv"}]}
    monkeypatch.setattr(baseline, "measured_models", lambda config: set())  # Isolate table/evidence hashes.
    before = baseline.input_hashes(config)
    assert "rights:sources.csv" in before
    (tmp_path / "sources.csv").write_text("path,license\na.jpg,pending\n")
    assert baseline.input_hashes(config) != before


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def authorization_fixture(tmp_path, status="evaluation_allowed"):
    row = {"path": "never-open.jpg", "label": "crop_spot", "group": "g", "sha256": "a"*64,
           "split": "val", "license": "CC BY 4.0", "rights_status": "allowed"}
    rights = {**row, "source": "synthetic-v1", "source_version": "1"}
    if status is None:
        rights.pop("rights_status")
    else:
        rights["rights_status"] = status
    write_table(tmp_path/"manifest.csv", [row])
    write_table(tmp_path/"rights.csv", [rights])
    (tmp_path/"source.json").write_text(json.dumps({"version": 1}))
    (tmp_path/"evidence.txt").write_text("Synthetic fixture only: evaluation allowed for v1")
    bound = lambda name: {"path": name, "sha256": baseline.digest(tmp_path/name)}
    run = {"id": "a", "pool": "A", "model": "x", "manifest": "manifest.csv", "split": "val",
           "data_root": "images", "rights_from": "rights.csv"}
    binding = {"id": "synthetic", "decision": "allowed", "purpose": "evaluation",
               "source": {"id": "synthetic-v1", "version": "1", "version_field": "version", "record": bound("source.json"),
                          "identity": {"version": 1}}, "evidence": [bound("evidence.txt")],
               "scope": {"run_ids": ["a"], "model": "x", "pool": "A", "split": "val", "truth": "known",
                         "labels": ["crop_spot"], "data_root": "images", "manifest": bound("manifest.csv"),
                         "rights_table": bound("rights.csv")}}
    return {"assets_root": tmp_path, "evaluation_authorizations": [binding]}, run


@pytest.mark.parametrize("status", [None, "", " ", "not_allowed", "research_only_dataset_and_upstream_pending",
                                    "pending_review", "unknown", "denied", "training_allowed"])
def test_evaluation_status_requires_affirmative_allow_even_with_cc_and_bound_evidence(tmp_path, status):
    config, run = authorization_fixture(tmp_path, status)
    selected = baseline.select_rows(config, run)[1]
    assert selected[0]["evaluation_authorization"] == "rights_status_not_allowed"
    assert not baseline.evaluation_authorized(config, selected[0])


@pytest.mark.parametrize("status", ["allowed", "evaluation_allowed"])
def test_explicit_source_decision_and_matching_scope_allow_without_opening_image(tmp_path, status):
    config, run = authorization_fixture(tmp_path, status)
    selected = baseline.select_rows(config, run)[1]
    assert baseline.evaluation_authorized(config, selected[0])
    assert not (tmp_path/"images/never-open.jpg").exists()


def test_missing_and_ambiguous_association_never_fall_back_to_licensed_manifest_row(tmp_path):
    config, run = authorization_fixture(tmp_path)
    (tmp_path/"rights.csv").unlink()
    with pytest.raises(FileNotFoundError):
        baseline.select_rows(config, run)
    rights = {"path": "never-open.jpg", "source": "synthetic-v1", "rights_status": "allowed"}
    write_table(tmp_path/"rights.csv", [rights, rights])
    assert baseline.select_rows(config, run)[1][0]["evaluation_authorization"] == "ambiguous_rights_association"
    del run["rights_from"]
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


@pytest.mark.parametrize("key", ["label", "sha256", "group", "split"])
def test_association_conflict_rejected_even_when_source_table_hash_is_bound(tmp_path, key):
    config, run = authorization_fixture(tmp_path)
    rights = baseline.read_rows(tmp_path/"rights.csv")
    rights[0][key] = "different"
    write_table(tmp_path/"rights.csv", rights)
    config["evaluation_authorizations"][0]["scope"]["rights_table"]["sha256"] = baseline.digest(tmp_path/"rights.csv")
    assert baseline.select_rows(config, run)[1][0]["evaluation_authorization"] == "conflicting_rights_association"


@pytest.mark.parametrize("file", ["evidence.txt", "source.json", "manifest.csv", "rights.csv"])
def test_bound_evidence_source_and_scope_hash_changes_deny(tmp_path, file):
    config, run = authorization_fixture(tmp_path)
    with (tmp_path/file).open("a") as stream:
        stream.write("\n")
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


def test_source_version_and_conflicting_or_denied_decisions_reject(tmp_path):
    config, run = authorization_fixture(tmp_path)
    binding = config["evaluation_authorizations"][0]
    binding["source"]["identity"]["version"] = 2
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


    binding["source"]["identity"]["version"] = 1
    other = deepcopy(binding)
    other.update(id="denied", decision="not_allowed")
    config["evaluation_authorizations"].append(other)
    assert baseline.select_rows(config, run)[1][0]["evaluation_authorization"] == "missing_or_conflicting_source_decision"
    config["evaluation_authorizations"] = [other]
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


def test_licence_and_affirmative_status_do_not_substitute_for_source_evidence(tmp_path):
    config, run = authorization_fixture(tmp_path)
    config["evaluation_authorizations"] = []
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


def test_incomplete_denial_for_same_source_is_not_ignored_beside_an_allow(tmp_path):
    config, run = authorization_fixture(tmp_path)
    denied = deepcopy(config["evaluation_authorizations"][0])
    denied.update(id="incomplete-denial", decision="not_allowed")
    del denied["scope"]["run_ids"]
    config["evaluation_authorizations"].append(denied)
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


@pytest.mark.parametrize("key", ["purpose", "evidence", "decision"])
def test_missing_affirmative_source_decision_fields_reject(tmp_path, key):
    config, run = authorization_fixture(tmp_path)
    del config["evaluation_authorizations"][0][key]
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


def test_row_version_conflict_rejects(tmp_path):
    config, run = authorization_fixture(tmp_path)
    rights = baseline.read_rows(tmp_path/"rights.csv")
    rights[0]["source_version"] = "2"
    write_table(tmp_path/"rights.csv", rights)
    config["evaluation_authorizations"][0]["scope"]["rights_table"]["sha256"] = baseline.digest(tmp_path/"rights.csv")
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


@pytest.mark.parametrize("key,value", [("source", "another-source"), ("rights_status", "not_allowed"),
                                      ("auto_screened_pending_human", "true")])
def test_manifest_side_conflicts_cannot_be_overridden_by_an_allowed_source_row(tmp_path, key, value):
    config, run = authorization_fixture(tmp_path)
    manifest = baseline.read_rows(tmp_path/"manifest.csv")
    manifest[0][key] = value
    write_table(tmp_path/"manifest.csv", manifest)
    config["evaluation_authorizations"][0]["scope"]["manifest"]["sha256"] = baseline.digest(tmp_path/"manifest.csv")
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


def test_missing_evidence_file_rejects(tmp_path):
    config, run = authorization_fixture(tmp_path)
    assert baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])
    (tmp_path/"evidence.txt").unlink()
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


@pytest.mark.parametrize("key,value", [("pool", "B"), ("model", "other"), ("split", None),
                                      ("truth", "unknown"), ("data_root", "other"), ("labels", ["other"])])
def test_source_decision_does_not_extend_beyond_its_scope(tmp_path, key, value):
    config, run = authorization_fixture(tmp_path)
    config["evaluation_authorizations"][0]["scope"][key] = value
    assert not baseline.evaluation_authorized(config, baseline.select_rows(config, run)[1][0])


def test_verified_snapshot_is_reused_when_file_changes_after_validation_and_during_warmup(tmp_path, monkeypatch):
    source = tmp_path/"synthetic-bytes"
    raw = b"first-version"
    source.write_bytes(raw)
    original_read = Path.read_bytes
    reads, calls = [], []

    def changing_read(path):
        value = original_read(path)
        reads.append(path)
        source.write_bytes(b"replaced-after-read")
        return value

    monkeypatch.setattr(Path, "read_bytes", changing_read)
    snapshot = baseline.read_verified_image(source, tmp_path, hashlib.sha256(raw).hexdigest(), {"assets_root": tmp_path})
    prepared = b"prepared:" + snapshot

    def synthetic_callback(buffer):
        calls.append(buffer.getvalue())
        source.write_bytes(b"replaced-during-warmup")
        buffer.write(b"local-buffer-change")
        return [.9, .1]

    scores, _ = baseline.probabilities_from_content(prepared, synthetic_callback, 5)
    assert reads == [source] and calls == [prepared]*6
    assert scores == [.9, .1]


def test_changed_image_identity_rejects_before_any_processing(tmp_path):
    source = tmp_path/"synthetic-bytes"
    source.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="manifest SHA256"):
        baseline.read_verified_image(source, tmp_path, hashlib.sha256(b"original").hexdigest(), {"assets_root": tmp_path})


def test_count_only_rows_stop_before_model_loading_or_output_creation(tmp_path, monkeypatch):
    config, run = authorization_fixture(tmp_path, None)
    monkeypatch.setattr(inference, "Predictor", lambda *args: pytest.fail("must not construct a model"))
    with pytest.raises(ValueError, match="count-only"):
        baseline.measure_run({"runs": [run]}, config, "a", tmp_path/"output")
    assert not (tmp_path/"output").exists()


@pytest.mark.parametrize("dependency", ["torchvision", "timm"])
def test_dependency_identity_change_refuses_protocol_without_loading_models(tmp_path, monkeypatch, dependency):
    versions = {"torchvision": "synthetic-vision-1", "timm": "synthetic-timm-1"}
    monkeypatch.setattr(baseline, "version", lambda name: versions[name])
    environment = baseline.environment_identity()
    assert environment[dependency] == versions[dependency]
    protocol = {"schema_version": 5, "assets_root": str(tmp_path), "config": "synthetic", "access_receipt_sha256": "synthetic",
                "scoring_files_sha256": {"synthetic": "synthetic"}, "packages": {}, "runs": [], "input_files_sha256": {},
                "environment": environment}
    path = tmp_path/"protocol.json"
    path.write_text(json.dumps(protocol))
    monkeypatch.setattr(baseline, "load_config", lambda *args: {"runs": [], "config_sha256": "synthetic"})
    monkeypatch.setattr(baseline, "read_access_reference", lambda *args: {
        "output_root": str(tmp_path), "protocol_access": {"purpose": "current_baseline_protocol",
        "new_directory": str(tmp_path), "read_path": str(path)}})
    monkeypatch.setattr(baseline, "SCORING_FILES", [])
    monkeypatch.setattr(baseline, "digest", lambda *args: "synthetic")
    monkeypatch.setattr(baseline, "check_packages", lambda *args: {})
    monkeypatch.setattr(baseline, "input_hashes", lambda *args: {})
    versions[dependency] = "synthetic-new-version"
    with pytest.raises(ValueError, match="environment changed"):
        baseline.load_protocol(path, (tmp_path/"synthetic-receipt", "not-read-mocked-load-config"))


@pytest.mark.parametrize("scores,threshold,margin,expected", [
    ([.6499998, .2], .65, .25, True),
    ([.75, .5000002], .65, .25, True),
    ([.6500004, .2], .6500002, .25, False),
])
def test_acceptance_uses_api_rounded_candidate_scores(scores, threshold, margin, expected):
    raw = list(scores)
    result = baseline.decide(scores, ["crop_spot", "healthy"],
                             {**disease_metadata(), "threshold": threshold, "margin": margin})
    assert result["accepted"] is expected
    assert scores == raw  # The retained complete raw vector is never rounded in place.
    assert result["top"] == round(scores[0], 6)


def test_api_candidate_refactor_keeps_precision_order_and_top_three_without_a_model():
    from types import SimpleNamespace

    scores = [.5000001, .5000002, .03, .02]
    labels = ["first", "second", "third", "fourth"]
    names = {label: label.upper() for label in labels}

    class SyntheticLogits:
        def __truediv__(self, value):
            return self

        def softmax(self, value):
            return self

        def __getitem__(self, index):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return scores

    legacy = sorted([{"id": label, "name": names[label], "score": round(scores[i], 6)}
                     for i, label in enumerate(labels)], key=lambda row: row["score"], reverse=True)[:3]
    instance = SimpleNamespace(labels=labels, metadata={"label_names": names})
    assert Predictor._candidates(instance, SyntheticLogits()) == legacy
    result = baseline.decide(scores, labels, {"labels": labels, "threshold": .4, "margin": 0})
    assert result["predicted"] == "first" and result["accepted"]


def test_empty_scored_set_has_no_accuracy_or_complete_class_f1():
    result = baseline.score([], ["crop_spot", "healthy"], "known")
    assert result["images"] == 0 and result["top1_accuracy"] is None
    assert result["macro_f1_all_model_classes"] is None and result["coverage"] is None


def test_report_does_not_guess_execution_state_from_empty_or_absent_directories(tmp_path, monkeypatch):
    runs = [{"id": name, "model": "x", "pool": "A", "images": 2, "rights_eligible_images": 2}
            for name in ("empty", "absent")]
    protocol = {"runs": runs, "scoring_commit": "synthetic"}
    monkeypatch.setattr(baseline, "load_protocol", lambda path, *args, **kwargs: (protocol, {}))
    (tmp_path/"empty").mkdir()
    result = baseline.report(tmp_path/"protocol.json")
    assert result.count("状态未知（无运行记录") == 2


def synthetic_batch(tmp_path, monkeypatch, order):
    cases = {
        "a-zero": {"pool": "A", "rights_eligible_images": 0,
                   "authorization_reasons": {"missing_source_decision": 2}},
        "b-zero": {"pool": "B", "rights_eligible_images": 0,
                   "authorization_reasons": {"rights_status_not_allowed": 2}},
        "b-ready": {"pool": "B", "rights_eligible_images": 2},
        "a-ready": {"pool": "A", "rights_eligible_images": 1},
        "sealed": {"pool": "T", "rights_eligible_images": 0},
    }
    runs = [{"id": name, "model": "synthetic", "images": 2, "manifest": "synthetic.csv", "classes": [],
             **cases[name]} for name in order]
    protocol = {"scoring_commit": "synthetic", "runs": runs}
    path = tmp_path/"protocol.json"
    path.write_text(json.dumps(protocol))
    monkeypatch.setattr(baseline, "load_protocol", lambda path, *args, **kwargs: (protocol, {}))
    return path, protocol


@pytest.mark.parametrize("order,expected", [
    (["a-zero", "b-ready", "sealed"], ["b-ready"]),
    (["b-ready", "a-zero", "sealed"], ["b-ready"]),
    (["a-zero", "b-ready", "a-ready", "sealed"], ["b-ready", "a-ready"]),
    (["b-zero", "a-ready", "sealed"], ["a-ready"]),
])
def test_mixed_batch_skips_zero_authorization_and_preserves_eligible_order(tmp_path, monkeypatch, order, expected):
    path, _ = synthetic_batch(tmp_path, monkeypatch, order)
    calls = []

    def record_dispatch(command, **kwargs):
        assert kwargs == {"check": True}
        calls.append(command[-1])

    monkeypatch.setattr(baseline.subprocess, "run", record_dispatch)
    monkeypatch.setattr(baseline, "measure_run", lambda *args: pytest.fail("no model measurement in dispatcher test"))
    result = baseline.measure(path, None)
    assert calls == expected and result["scheduled_runs"] == expected
    assert result["status"] == "completed"
    assert {item["run"] for item in result["count_only_runs"]} == set(order) - set(expected)
    states = json.loads((tmp_path/"execution-state.json").read_text(encoding="utf-8"))["runs"]
    assert all(states[name]["status"] == "count_only" for name in set(order) - set(expected))


def test_all_zero_batch_is_explicitly_count_only_and_never_starts_a_process(tmp_path, monkeypatch, capsys):
    path, _ = synthetic_batch(tmp_path, monkeypatch, ["a-zero", "b-zero", "sealed"])
    monkeypatch.setattr(baseline.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not spawn a model process"))
    result = baseline.measure(path, None)
    assert result["status"] == "count_only" and result["scheduled_runs"] == []
    assert json.loads(capsys.readouterr().out)["status"] == "count_only"
    assert not (tmp_path/"a-zero").exists()
    assert not (tmp_path/"execution-state.json").exists()


@pytest.mark.parametrize("run_id", ["a-zero", "b-zero"])
def test_explicit_zero_run_refuses_before_dispatch_or_model_loading(tmp_path, monkeypatch, run_id):
    path, _ = synthetic_batch(tmp_path, monkeypatch, ["a-zero", "b-zero", "b-ready", "sealed"])
    monkeypatch.setattr(baseline.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not spawn"))
    monkeypatch.setattr(baseline, "measure_run", lambda *args: pytest.fail("must not reach a model loader"))
    with pytest.raises(ValueError, match="Frozen protocol.*count-only"):
        baseline.measure(path, run_id)
    with pytest.raises(ValueError, match="No measured run"):
        baseline.measure(path, "sealed")
    assert not (tmp_path/"execution-state.json").exists()


def test_existing_batch_state_is_not_overwritten_or_dispatched_again(tmp_path, monkeypatch):
    path, _ = synthetic_batch(tmp_path, monkeypatch, ["b-ready"])
    calls = []
    monkeypatch.setattr(baseline.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    baseline.measure(path, None)
    before = (tmp_path/"execution-state.json").read_bytes()
    calls.clear()
    with pytest.raises(FileExistsError):
        baseline.measure(path, None)
    assert not calls and (tmp_path/"execution-state.json").read_bytes() == before


@pytest.mark.parametrize("count", [None, -1, True, 3])
def test_invalid_frozen_count_refuses_entire_dispatch_before_any_process(tmp_path, monkeypatch, count):
    path, protocol = synthetic_batch(tmp_path, monkeypatch, ["b-ready", "a-zero"])
    protocol["runs"][1]["rights_eligible_images"] = count
    monkeypatch.setattr(baseline.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not spawn"))
    with pytest.raises(ValueError, match="Invalid frozen authorization count"):
        baseline.measure(path, None)


def test_zero_authorization_report_is_count_only_with_frozen_reason_even_with_empty_directory(tmp_path, monkeypatch):
    path, _ = synthetic_batch(tmp_path, monkeypatch, ["a-zero", "b-ready", "sealed"])
    (tmp_path/"a-zero").mkdir()
    result = baseline.report(path)
    zero_line = next(line for line in result.splitlines() if "a-zero" in line)
    assert "只计数" in zero_line and "missing_source_decision" in zero_line
    assert "状态未知" not in zero_line and "未启动" not in zero_line
    assert "状态未知（无运行记录" in result


@pytest.mark.parametrize("error,status,display", [
    (baseline.subprocess.CalledProcessError(2, "synthetic"), "failed", "失败（执行记录）"),
    (KeyboardInterrupt(), "interrupted", "中断（执行记录）"),
])
def test_report_uses_bound_execution_record_for_failure_and_interruption(tmp_path, monkeypatch, error, status, display):
    path, _ = synthetic_batch(tmp_path, monkeypatch, ["a-zero", "b-ready", "a-ready", "sealed"])

    def fail_dispatch(*args, **kwargs):
        raise error

    monkeypatch.setattr(baseline.subprocess, "run", fail_dispatch)
    with pytest.raises(type(error)):
        baseline.measure(path, None)
    state = json.loads((tmp_path/"execution-state.json").read_text(encoding="utf-8"))
    assert state["runs"]["b-ready"]["status"] == status
    result = baseline.report(path)
    assert display in result and "未启动（执行记录）" in result
    state["protocol_fingerprint"] = "unrelated-protocol"
    (tmp_path/"execution-state.json").write_text(json.dumps(state), encoding="utf-8")
    assert display not in baseline.report(path)


def completed_output_fixture(tmp_path, monkeypatch, positive_pool="A", count_only_neighbors=False):
    config, run = authorization_fixture(tmp_path)
    run["pool"] = positive_pool
    config["evaluation_authorizations"][0]["scope"]["pool"] = positive_pool
    config.update(exposure_manifests={}, packages={"x": {"bundle": "."}})
    metadata = {**disease_metadata(), "version": "synthetic"}
    (tmp_path/"metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    package = {"version": "synthetic", "weights_sha256": "synthetic-weights", "labels": metadata["labels"],
               "metadata_sha256": baseline.digest(tmp_path/"metadata.json")}
    _, rows = baseline.select_rows(config, run)
    population = baseline.population_identity(config, rows, {})
    run.update(images=1, rights_eligible_images=1, classes=baseline.class_counts(rows),
               manifest_sha256=baseline.digest(tmp_path/"manifest.csv"), **population)
    runs = [run]
    if count_only_neighbors:
        runs = [{"id": "zero", "model": "x", "pool": "A", "manifest": "manifest.csv", "images": 1,
                 "rights_eligible_images": 0, "authorization_reasons": {"missing_source_decision": 1}, "classes": []},
                run, {"id": "sealed", "model": "x", "pool": "T", "manifest": "manifest.csv", "images": 0,
                      "rights_eligible_images": 0, "classes": []}]
    protocol = {"schema_version": 4, "scoring_commit": "synthetic-commit", "runs": runs, "packages": {"x": package},
                "threads": 2, "environment": {"torch": "synthetic-torch", "torch_interop_threads": 1}}
    path = tmp_path/"protocol.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    monkeypatch.setattr(baseline, "load_protocol", lambda path, *args, **kwargs: (protocol, config))
    context = {"run": "a", "model": "x", "scoring_commit": protocol["scoring_commit"],
               "protocol_fingerprint": baseline.protocol_fingerprint(protocol)}
    decision = baseline.decide([.9, .1], package["labels"], metadata)
    prediction = {**context, "path": rows[0]["path"], "identity": rows[0]["sha256"],
                  "group": rows[0]["group"], "label": rows[0]["label"], "truth": rows[0]["label"],
                  "strata": {}, "exposed_to": [], "status": "scored", "scores": [.9, .1], "correct": True,
                  "entry_ms": 1.0, "model_ms": 2.0, "total_ms": 3.0, **decision}
    summary = {**context, **population, "output_schema_version": 1, "package": package,
               "pool": run["pool"], "truth": "known", "manifest": "manifest.csv", "manifest_sha256": run["manifest_sha256"],
               "threads": 2, "torch_interop_threads": 1, "device": "cpu", "torch": "synthetic-torch",
               "listed_images": 1, "measured_images": 1, "excluded_in_train_split": 0,
               "needs_retake": 0, "failed_requests": 0, "statuses": {"scored": 1},
               "all_measured": baseline.slice_summary([prediction]),
               "score": baseline.score([prediction], package["labels"], "known"),
               "slices": {"all": baseline.slice_summary([prediction])},
               "latency_ms": {name: {"p50": prediction[name], "p95": prediction[name]}
                              for name in ("entry_ms", "model_ms", "total_ms")}}
    folder = tmp_path/"a"
    folder.mkdir()
    execution = {"protocol_fingerprint": baseline.protocol_fingerprint(protocol),
                 "runs": {"a": {"status": "completed"}}}

    def save(summary_value=summary, predictions=None, update_hashes=True, write_execution=True):
        records = [prediction] if predictions is None else predictions
        (folder/"summary.json").write_text(json.dumps(summary_value), encoding="utf-8")
        (folder/"predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in records), encoding="utf-8")
        if update_hashes:
            execution["runs"]["a"]["outputs"] = {name: baseline.digest(folder/name)
                                                    for name in ("summary.json", "predictions.jsonl")}
        if write_execution:
            (tmp_path/"execution-state.json").write_text(json.dumps(execution), encoding="utf-8")

    save()
    return path, protocol, config, summary, prediction, execution, save


def test_only_valid_complete_bound_outputs_are_completed(tmp_path, monkeypatch):
    path, *_ = completed_output_fixture(tmp_path, monkeypatch)
    result = baseline.report(path)
    assert "| 完成 |" in result and "| 1 | 1 | 完成 |" in result


@pytest.mark.parametrize("status,display", [("failed", "失败（执行记录）"),
                                         ("interrupted", "中断（执行记录）"),
                                         ("running", "已调度，完成状态未知"),
                                         ("not_started", "未启动（执行记录）")])
@pytest.mark.parametrize("placeholders", [False, True])
def test_two_outputs_never_override_matching_noncompleted_execution(tmp_path, monkeypatch, status, display, placeholders):
    path, _, _, _, _, execution, save = completed_output_fixture(tmp_path, monkeypatch)
    execution["runs"]["a"]["status"] = status
    # Even malformed placeholders must not displace a known failure/interruption/running state.
    if placeholders:
        save({}, predictions=[{}])
    else:
        save()
    result = baseline.report(path)
    assert display in result and "| 完成 |" not in result


def test_two_outputs_without_matching_execution_remain_audit_only(tmp_path, monkeypatch):
    path, _, _, _, _, execution, save = completed_output_fixture(tmp_path, monkeypatch)
    execution["protocol_fingerprint"] = "unrelated"
    save()
    assert "输出存在，执行状态未知（仅审计）" in baseline.report(path)
    (tmp_path/"execution-state.json").unlink()
    assert "| 完成 |" not in baseline.report(path)


@pytest.mark.parametrize("field,value", [
    ("run", "foreign"), ("scoring_commit", "foreign"), ("model", "foreign"), ("pool", "B"),
    ("manifest", "foreign.csv"), ("manifest_sha256", "foreign"), ("protocol_fingerprint", "foreign"),
    ("package", {}), ("selection_sha256", "foreign"), ("development_denominators", {}),
    ("listed_images", 2), ("measured_images", 2),
])
def test_foreign_summary_identity_or_denominator_is_not_completed(tmp_path, monkeypatch, field, value):
    path, _, _, summary, _, _, save = completed_output_fixture(tmp_path, monkeypatch)
    summary[field] = value
    save()
    result = baseline.report(path)
    assert "输出校验未通过（仅审计）" in result and "| 完成 |" not in result


@pytest.mark.parametrize("field", ["run", "scoring_commit", "manifest_sha256", "package", "development_denominators"])
def test_missing_legacy_identity_is_audit_only_without_backfill(tmp_path, monkeypatch, field):
    path, _, _, summary, _, _, save = completed_output_fixture(tmp_path, monkeypatch)
    del summary[field]
    save()
    before = (tmp_path/"a/summary.json").read_bytes()
    assert "| 完成 |" not in baseline.report(path)
    assert (tmp_path/"a/summary.json").read_bytes() == before


@pytest.mark.parametrize("case", ["missing_row", "duplicate_row", "foreign_sample", "foreign_context",
                                 "short_vector", "wrong_decision", "wrong_score_denominator", "wrong_status_counts",
                                 "wrong_slice_denominator", "wrong_total_timing", "wrong_decision_type"])
def test_prediction_quantity_population_and_scored_denominators_are_checked(tmp_path, monkeypatch, case):
    path, _, _, summary, prediction, _, save = completed_output_fixture(tmp_path, monkeypatch)
    predictions = [prediction]
    if case == "missing_row":
        predictions = []
    elif case == "duplicate_row":
        predictions *= 2
    elif case == "foreign_sample":
        prediction["identity"] = "b"*64
    elif case == "foreign_context":
        prediction["run"] = "foreign"
    elif case == "short_vector":
        prediction["scores"] = [.9]
    elif case == "wrong_decision":
        prediction["accepted"] = False
    elif case == "wrong_decision_type":
        prediction["accepted"] = 1
    elif case == "wrong_score_denominator":
        summary["score"]["images"] = 2
    elif case == "wrong_status_counts":
        summary["statuses"] = {"scored": 2}
    elif case == "wrong_slice_denominator":
        summary["slices"]["all"]["images"] = 2
    else:
        prediction["total_ms"] = 4.0
    save(predictions=predictions)
    assert "| 完成 |" not in baseline.report(path)


def test_output_bytes_must_match_completed_execution_hashes(tmp_path, monkeypatch):
    path, _, _, summary, _, _, save = completed_output_fixture(tmp_path, monkeypatch)
    summary["measured_images"] = 10
    save(update_hashes=False)
    result = baseline.report(path)
    assert "Output hashes" in result and "| 完成 |" not in result


def test_frozen_population_must_match_current_input_rows_without_reading_images(tmp_path, monkeypatch):
    path, _, _, _, _, _, _ = completed_output_fixture(tmp_path, monkeypatch)
    with (tmp_path/"manifest.csv").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    assert "| 完成 |" not in baseline.report(path)


def public_cli_fixture(tmp_path, monkeypatch, outcome=None, positive_pool="A", count_only_neighbors=False):
    path, protocol, config, summary, _, _, save = completed_output_fixture(
        tmp_path, monkeypatch, positive_pool, count_only_neighbors)
    (tmp_path/"execution-state.json").unlink()
    for name in ("summary.json", "predictions.jsonl"):
        (tmp_path/"a"/name).unlink()
    (tmp_path/"a").rmdir()
    calls = []

    def synthetic_measure(actual_protocol, actual_config, run_id, output):
        assert actual_protocol is protocol and actual_config is config and run_id == "a" and output == tmp_path
        calls.append(run_id)
        (tmp_path/"a").mkdir(exist_ok=False)
        save(update_hashes=False, write_execution=False)
        if outcome is not None:
            raise outcome
        return summary

    monkeypatch.setattr(baseline, "measure_run", synthetic_measure)
    return path, protocol, config, calls


def test_public_cli_standalone_success_creates_owned_exit_record_and_report_completes(tmp_path, monkeypatch, capsys):
    path, _, _, calls = public_cli_fixture(tmp_path, monkeypatch)
    baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    assert json.loads(capsys.readouterr().out)["measured_images"] == 1 and calls == ["a"]
    state = baseline.load_json(baseline.standalone_record_path(tmp_path, "a"))
    assert state["owner"]["mode"] == "standalone" and state["runs"]["a"]["status"] == "completed"
    assert state["runs"]["a"]["owner_id"] == state["owner"]["id"]
    assert state["runs"]["a"]["outputs"] == {name: baseline.digest(tmp_path/"a"/name)
                                              for name in ("summary.json", "predictions.jsonl")}
    baseline.main(["report", "--protocol", str(path)])
    assert "| 完成 |" in capsys.readouterr().out


@pytest.mark.parametrize("outcome,status,display", [
    (RuntimeError("synthetic-failure"), "failed", "失败（执行记录）"),
    (KeyboardInterrupt(), "interrupted", "中断（执行记录）"),
])
def test_public_cli_standalone_failure_or_interruption_wins_over_both_outputs(tmp_path, monkeypatch, capsys,
                                                                            outcome, status, display):
    path, _, _, calls = public_cli_fixture(tmp_path, monkeypatch, outcome)
    with pytest.raises(type(outcome)):
        baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    assert calls == ["a"] and (tmp_path/"a/summary.json").is_file() and (tmp_path/"a/predictions.jsonl").is_file()
    state = baseline.load_json(baseline.standalone_record_path(tmp_path, "a"))
    assert state["owner"]["mode"] == "standalone" and state["runs"]["a"]["status"] == status
    baseline.main(["report", "--protocol", str(path)])
    result = capsys.readouterr().out
    assert display in result and "| 完成 |" not in result


@pytest.mark.parametrize("outcome,status", [(None, "completed"), (RuntimeError("synthetic"), "failed"),
                                          (KeyboardInterrupt(), "interrupted")])
def test_public_cli_batch_child_is_parent_managed_without_state_double_write(tmp_path, monkeypatch, capsys,
                                                                           outcome, status):
    path, _, _, calls = public_cli_fixture(tmp_path, monkeypatch, outcome, "B", True)
    original_open = Path.open
    child_active = False
    dispatches = []

    def guard_open(file, mode="r", *args, **kwargs):
        if child_active and file == tmp_path/"execution-state.json" and any(flag in mode for flag in "xwa+"):
            pytest.fail("child must not write the parent execution record")
        return original_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard_open)

    def dispatch(command, **kwargs):
        nonlocal child_active
        assert kwargs == {"check": True} and "--parent-token" in command
        dispatches.append(command)
        before = (tmp_path/"execution-state.json").read_bytes()
        child_active = True
        try:
            baseline.main(command[2:])
        finally:
            child_active = False
            assert (tmp_path/"execution-state.json").read_bytes() == before

    monkeypatch.setattr(baseline.subprocess, "run", dispatch)
    if outcome is None:
        baseline.main(["measure", "--protocol", str(path)])
    else:
        with pytest.raises(type(outcome)):
            baseline.main(["measure", "--protocol", str(path)])
    assert len(dispatches) == 1 and calls == ["a"]
    state = baseline.load_json(tmp_path/"execution-state.json")
    assert state["owner"]["mode"] == "batch" and state["runs"]["a"]["status"] == status
    assert state["runs"]["zero"]["status"] == "count_only" and state["runs"]["sealed"]["status"] == "count_only"
    assert len(list(tmp_path.glob("parent-claim-*.json"))) == 1
    capsys.readouterr()
    baseline.main(["report", "--protocol", str(path)])
    result = capsys.readouterr().out
    assert ("| 完成 |" in result) is (outcome is None)


@pytest.mark.parametrize("run_id", [None, "a-zero", "b-zero"])
def test_public_cli_zero_authorization_never_creates_execution_or_outputs(tmp_path, monkeypatch, run_id):
    path, _ = synthetic_batch(tmp_path, monkeypatch, ["a-zero", "b-zero", "sealed"])
    monkeypatch.setattr(baseline, "measure_run", lambda *args: pytest.fail("must not load a model"))
    monkeypatch.setattr(baseline.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not spawn a model"))
    arguments = ["measure", "--protocol", str(path)] + (["--run", run_id] if run_id else [])
    if run_id:
        with pytest.raises(ValueError, match="count-only"):
            baseline.main(arguments)
    else:
        baseline.main(arguments)
    assert {entry.name for entry in tmp_path.iterdir()} == {"protocol.json"}


def test_public_cli_live_zero_authorization_refuses_before_claiming_record(tmp_path, monkeypatch):
    path, _, _, calls = public_cli_fixture(tmp_path, monkeypatch)
    rights = baseline.read_rows(tmp_path/"rights.csv")
    rights[0]["rights_status"] = "not_allowed"
    write_table(tmp_path/"rights.csv", rights)
    with pytest.raises(ValueError, match="count-only"):
        baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    assert not calls and not (tmp_path/"execution-state.json").exists() and not (tmp_path/"a").exists()
    assert not baseline.standalone_record_path(tmp_path, "a").exists()


@pytest.mark.parametrize("existing_parent", [False, True])
def test_public_cli_parent_managed_frozen_zero_creates_no_claim_or_output(tmp_path, monkeypatch, existing_parent):
    path, _ = synthetic_batch(tmp_path, monkeypatch, ["a-zero"])
    if existing_parent:
        (tmp_path/"execution-state.json").write_text("existing-parent-evidence", encoding="utf-8")
    monkeypatch.setattr(baseline, "measure_run", lambda *args: pytest.fail("must not load a model"))
    with pytest.raises(ValueError, match="count-only"):
        baseline.main(["measure", "--protocol", str(path), "--run", "a-zero", "--parent-token", "a"*32])
    expected = {"protocol.json", "execution-state.json"} if existing_parent else {"protocol.json"}
    assert {entry.name for entry in tmp_path.iterdir()} == expected
    if existing_parent:
        assert (tmp_path/"execution-state.json").read_text(encoding="utf-8") == "existing-parent-evidence"


@pytest.mark.parametrize("matching", [False, True])
def test_public_cli_standalone_never_takes_over_existing_record(tmp_path, monkeypatch, matching):
    path, protocol, _, calls = public_cli_fixture(tmp_path, monkeypatch)
    original = json.dumps({"protocol_fingerprint": baseline.protocol_fingerprint(protocol) if matching else "foreign"})
    (tmp_path/"execution-state.json").write_text(original, encoding="utf-8")
    with pytest.raises(FileExistsError):
        baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    assert not calls and (tmp_path/"execution-state.json").read_text(encoding="utf-8") == original


def test_public_cli_orphan_outputs_are_not_given_new_execution_identity(tmp_path, monkeypatch):
    path, _, _, calls = public_cli_fixture(tmp_path, monkeypatch)
    (tmp_path/"a").mkdir()
    with pytest.raises(FileExistsError):
        baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    assert not calls and not (tmp_path/"execution-state.json").exists()


def synthetic_parent_state(path, protocol, token):
    return {"protocol_fingerprint": baseline.protocol_fingerprint(protocol),
            "owner": {"mode": "batch", "id": "synthetic-parent", "protocol_path": str(path.resolve())},
            "runs": {"a": {"run": "a", "owner_id": "synthetic-parent", "status": "running", "parent_token": token}}}


@pytest.mark.parametrize("mismatch", ["protocol", "run", "owner", "mode", "path", "status", "token"])
def test_public_cli_child_requires_same_active_parent_protocol_and_run(tmp_path, monkeypatch, mismatch):
    path, protocol, _, calls = public_cli_fixture(tmp_path, monkeypatch)
    token = "a"*32
    state = synthetic_parent_state(path, protocol, token)
    if mismatch == "protocol":
        state["protocol_fingerprint"] = "foreign"
    elif mismatch == "run":
        state["runs"]["a"]["run"] = "other"
    elif mismatch == "owner":
        state["runs"]["a"]["owner_id"] = "other"
    elif mismatch == "mode":
        state["owner"]["mode"] = "standalone"
    elif mismatch == "path":
        state["owner"]["protocol_path"] = str(tmp_path/"other-protocol.json")
    elif mismatch == "status":
        state["runs"]["a"]["status"] = "completed"
    else:
        token = "b"*32
    before = json.dumps(state)
    (tmp_path/"execution-state.json").write_text(before, encoding="utf-8")
    with pytest.raises(ValueError, match="ownership"):
        baseline.main(["measure", "--protocol", str(path), "--run", "a", "--parent-token", token])
    assert not calls and not list(tmp_path.glob("parent-claim-*.json"))
    assert (tmp_path/"execution-state.json").read_text(encoding="utf-8") == before


def test_public_cli_parent_child_claim_is_one_use_and_never_writes_parent_state(tmp_path, monkeypatch, capsys):
    path, protocol, _, calls = public_cli_fixture(tmp_path, monkeypatch)
    token = "a"*32
    before = json.dumps(synthetic_parent_state(path, protocol, token))
    (tmp_path/"execution-state.json").write_text(before, encoding="utf-8")
    arguments = ["measure", "--protocol", str(path), "--run", "a", "--parent-token", token]
    baseline.main(arguments)
    assert calls == ["a"] and (tmp_path/"execution-state.json").read_text(encoding="utf-8") == before
    capsys.readouterr()
    baseline.main(["report", "--protocol", str(path)])
    result = capsys.readouterr().out
    assert "已调度，完成状态未知" in result and "| 完成 |" not in result
    with pytest.raises(FileExistsError):
        baseline.main(arguments)
    assert calls == ["a"]


def test_public_cli_never_implicitly_becomes_a_child_of_existing_batch(tmp_path, monkeypatch):
    path, protocol, _, calls = public_cli_fixture(tmp_path, monkeypatch)
    before = json.dumps(synthetic_parent_state(path, protocol, "a"*32))
    (tmp_path/"execution-state.json").write_text(before, encoding="utf-8")
    with pytest.raises(FileExistsError):
        baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    assert not calls and (tmp_path/"execution-state.json").read_text(encoding="utf-8") == before


def test_public_cli_child_live_zero_refuses_without_claiming_or_updating_parent(tmp_path, monkeypatch):
    path, protocol, _, calls = public_cli_fixture(tmp_path, monkeypatch)
    before = json.dumps(synthetic_parent_state(path, protocol, "a"*32))
    (tmp_path/"execution-state.json").write_text(before, encoding="utf-8")
    rights = baseline.read_rows(tmp_path/"rights.csv")
    rights[0]["rights_status"] = "not_allowed"
    write_table(tmp_path/"rights.csv", rights)
    with pytest.raises(ValueError, match="count-only"):
        baseline.main(["measure", "--protocol", str(path), "--run", "a", "--parent-token", "a"*32])
    assert not calls and not list(tmp_path.glob("parent-claim-*.json"))
    assert (tmp_path/"execution-state.json").read_text(encoding="utf-8") == before


def test_public_cli_standalone_keeps_strict_output_integrity_validation(tmp_path, monkeypatch, capsys):
    path, _, _, _ = public_cli_fixture(tmp_path, monkeypatch)
    original = baseline.measure_run

    def invalid_summary(*arguments):
        summary = original(*arguments)
        summary["measured_images"] = 2
        (tmp_path/"a/summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return summary

    monkeypatch.setattr(baseline, "measure_run", invalid_summary)
    baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    capsys.readouterr()
    baseline.main(["report", "--protocol", str(path)])
    result = capsys.readouterr().out
    assert "输出校验未通过（仅审计）" in result and "| 完成 |" not in result


@pytest.mark.parametrize("arguments", [["measure"], ["report", "--run", "a"]])
def test_public_cli_parent_mode_cannot_be_implicit_or_used_on_other_stages(tmp_path, monkeypatch, arguments):
    path, _, _, calls = public_cli_fixture(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as error:
        baseline.main([*arguments, "--protocol", str(path), "--parent-token", "a"*32])
    assert error.value.code == 2 and not calls and not (tmp_path/"execution-state.json").exists()


def two_standalone_cli_fixture(tmp_path, monkeypatch, second_outcome=None, first_outcome=None):
    path, protocol, config, summary, prediction, _, _ = completed_output_fixture(tmp_path, monkeypatch)
    (tmp_path/"execution-state.json").unlink()
    for name in ("summary.json", "predictions.jsonl"):
        (tmp_path/"a"/name).unlink()
    (tmp_path/"a").rmdir()
    second = deepcopy(protocol["runs"][0])
    second.update(id="b", pool="B")
    protocol["runs"].append(second)
    binding = deepcopy(config["evaluation_authorizations"][0])
    binding.update(id="synthetic-b")
    binding["scope"].update(run_ids=["b"], pool="B")
    config["evaluation_authorizations"].append(binding)
    fingerprint = baseline.protocol_fingerprint(protocol)
    summary["protocol_fingerprint"] = prediction["protocol_fingerprint"] = fingerprint
    second_summary, second_prediction = deepcopy(summary), deepcopy(prediction)
    second_summary.update(run="b", pool="B")
    second_prediction["run"] = "b"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    calls = []

    def synthetic_measure(actual_protocol, actual_config, run_id, output):
        assert actual_protocol is protocol and actual_config is config and output == tmp_path
        calls.append(run_id)
        result, record = (summary, prediction) if run_id == "a" else (second_summary, second_prediction)
        folder = tmp_path/run_id
        folder.mkdir(exist_ok=False)
        (folder/"summary.json").write_text(json.dumps(result), encoding="utf-8")
        (folder/"predictions.jsonl").write_text(json.dumps(record)+"\n", encoding="utf-8")
        if run_id == "b" and second_outcome is not None:
            raise second_outcome
        if run_id == "a" and first_outcome is not None:
            raise first_outcome
        return result

    monkeypatch.setattr(baseline, "measure_run", synthetic_measure)
    return path, protocol, calls


def standalone_a_bytes(tmp_path):
    return {name: path.read_bytes() for name, path in {
        "record": baseline.standalone_record_path(tmp_path, "a"),
        "summary": tmp_path/"a/summary.json", "predictions": tmp_path/"a/predictions.jsonl"}.items()}


def standalone_run_bytes(tmp_path, run_id):
    return {name: path.read_bytes() for name, path in {
        "record": baseline.standalone_record_path(tmp_path, run_id),
        "summary": tmp_path/run_id/"summary.json", "predictions": tmp_path/run_id/"predictions.jsonl"}.items()}


def test_public_cli_same_valid_protocol_a_then_b_needs_no_refreeze_and_preserves_a(tmp_path, monkeypatch, capsys):
    path, protocol, calls = two_standalone_cli_fixture(tmp_path, monkeypatch)
    frozen = path.read_bytes()
    baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    before = standalone_a_bytes(tmp_path)
    baseline.main(["measure", "--protocol", str(path), "--run", "b"])
    assert calls == ["a", "b"] and standalone_a_bytes(tmp_path) == before and path.read_bytes() == frozen
    for run_id in ("a", "b"):
        state = baseline.load_json(baseline.standalone_record_path(tmp_path, run_id))
        assert set(state["runs"]) == {run_id} and state["protocol_fingerprint"] == baseline.protocol_fingerprint(protocol)
    assert not (tmp_path/"execution-state.json").exists()
    capsys.readouterr()
    baseline.main(["report", "--protocol", str(path)])
    assert capsys.readouterr().out.count("| 完成 |") == 2
    assert standalone_a_bytes(tmp_path) == before
    with pytest.raises(FileExistsError):
        baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    assert calls == ["a", "b"] and standalone_a_bytes(tmp_path) == before


@pytest.mark.parametrize("outcome,status,display", [
    (RuntimeError("synthetic-b-failure"), "failed", "失败（执行记录）"),
    (KeyboardInterrupt(), "interrupted", "中断（执行记录）"),
])
def test_public_cli_b_failure_or_interruption_preserves_completed_a(tmp_path, monkeypatch, capsys,
                                                                  outcome, status, display):
    path, _, calls = two_standalone_cli_fixture(tmp_path, monkeypatch, outcome)
    baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    before = standalone_a_bytes(tmp_path)
    with pytest.raises(type(outcome)):
        baseline.main(["measure", "--protocol", str(path), "--run", "b"])
    assert calls == ["a", "b"] and standalone_a_bytes(tmp_path) == before
    assert baseline.load_json(baseline.standalone_record_path(tmp_path, "b"))["runs"]["b"]["status"] == status
    capsys.readouterr()
    baseline.main(["report", "--protocol", str(path)])
    result = capsys.readouterr().out
    assert result.count("| 完成 |") == 1 and display in result
    assert standalone_a_bytes(tmp_path) == before


@pytest.mark.parametrize("a_status", ["completed", "failed", "interrupted"])
def test_public_cli_b_can_follow_legacy_global_standalone_a_without_rewriting_it(tmp_path, monkeypatch, capsys, a_status):
    path, _, calls = two_standalone_cli_fixture(tmp_path, monkeypatch)
    baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    a_path = baseline.standalone_record_path(tmp_path, "a")
    legacy = baseline.load_json(a_path)
    legacy["runs"]["a"]["status"] = a_status
    legacy["runs"]["b"] = {"status": "not_started"}
    # Synthetic representation of the already-supported old global standalone layout, before B starts.
    (tmp_path/"execution-state.json").write_text(json.dumps(legacy), encoding="utf-8")
    a_path.unlink()
    before = (tmp_path/"execution-state.json").read_bytes()
    a_outputs = [(tmp_path/"a"/name).read_bytes() for name in ("summary.json", "predictions.jsonl")]
    baseline.main(["measure", "--protocol", str(path), "--run", "b"])
    assert calls == ["a", "b"] and (tmp_path/"execution-state.json").read_bytes() == before
    assert [(tmp_path/"a"/name).read_bytes() for name in ("summary.json", "predictions.jsonl")] == a_outputs
    assert not a_path.exists()
    capsys.readouterr()
    baseline.main(["report", "--protocol", str(path)])
    assert capsys.readouterr().out.count("| 完成 |") == (2 if a_status == "completed" else 1)
    assert (tmp_path/"execution-state.json").read_bytes() == before


def test_public_cli_active_batch_reservation_blocks_unstarted_b_without_mutation(tmp_path, monkeypatch):
    path, protocol, calls = two_standalone_cli_fixture(tmp_path, monkeypatch)
    state = synthetic_parent_state(path, protocol, "a"*32)
    state["runs"]["b"] = {"status": "not_started", "run": "b", "owner_id": "synthetic-parent"}
    before = json.dumps(state)
    (tmp_path/"execution-state.json").write_text(before, encoding="utf-8")
    with pytest.raises(FileExistsError):
        baseline.main(["measure", "--protocol", str(path), "--run", "b"])
    assert not calls and not baseline.standalone_record_path(tmp_path, "b").exists() and not (tmp_path/"b").exists()
    assert (tmp_path/"execution-state.json").read_text(encoding="utf-8") == before
    assert not (tmp_path/"execution-registration.lock").exists()


def test_public_cli_batch_cannot_race_or_take_over_existing_standalone_run(tmp_path, monkeypatch):
    path, _, calls = two_standalone_cli_fixture(tmp_path, monkeypatch)
    baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    before = standalone_a_bytes(tmp_path)
    monkeypatch.setattr(baseline.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not start batch over A"))
    with pytest.raises(FileExistsError):
        baseline.main(["measure", "--protocol", str(path)])
    assert calls == ["a"] and standalone_a_bytes(tmp_path) == before and not (tmp_path/"execution-state.json").exists()


def test_public_cli_registration_mutex_prevents_competing_admission_then_allows_b(tmp_path, monkeypatch):
    path, _, calls = two_standalone_cli_fixture(tmp_path, monkeypatch)
    baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    before = standalone_a_bytes(tmp_path)
    with baseline.execution_registration(tmp_path):
        with pytest.raises(FileExistsError):
            baseline.main(["measure", "--protocol", str(path), "--run", "b"])
    assert calls == ["a"] and not baseline.standalone_record_path(tmp_path, "b").exists()
    baseline.main(["measure", "--protocol", str(path), "--run", "b"])
    assert calls == ["a", "b"] and standalone_a_bytes(tmp_path) == before


def test_public_cli_same_protocol_b_then_a_preserves_b_without_refreeze(tmp_path, monkeypatch, capsys):
    path, _, calls = two_standalone_cli_fixture(tmp_path, monkeypatch)
    frozen = path.read_bytes()
    baseline.main(["measure", "--protocol", str(path), "--run", "b"])
    before = standalone_run_bytes(tmp_path, "b")
    baseline.main(["measure", "--protocol", str(path), "--run", "a"])
    assert calls == ["b", "a"] and standalone_run_bytes(tmp_path, "b") == before and path.read_bytes() == frozen
    capsys.readouterr()
    baseline.main(["report", "--protocol", str(path)])
    assert capsys.readouterr().out.count("| 完成 |") == 2


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
@pytest.mark.parametrize("outcome", [RuntimeError("synthetic-first-failure"), KeyboardInterrupt()])
def test_public_cli_first_failed_or_interrupted_run_does_not_own_other_run(tmp_path, monkeypatch, capsys, order, outcome):
    first, second = order
    path, _, calls = two_standalone_cli_fixture(tmp_path, monkeypatch,
        second_outcome=outcome if first == "b" else None, first_outcome=outcome if first == "a" else None)
    frozen = path.read_bytes()
    with pytest.raises(type(outcome)):
        baseline.main(["measure", "--protocol", str(path), "--run", first])
    before = standalone_run_bytes(tmp_path, first)
    baseline.main(["measure", "--protocol", str(path), "--run", second])
    assert calls == [first, second] and standalone_run_bytes(tmp_path, first) == before and path.read_bytes() == frozen
    capsys.readouterr()
    baseline.main(["report", "--protocol", str(path)])
    result = capsys.readouterr().out
    assert result.count("| 完成 |") == 1
    assert ("中断（执行记录）" if isinstance(outcome, KeyboardInterrupt) else "失败（执行记录）") in result
    with pytest.raises(FileExistsError):
        baseline.main(["measure", "--protocol", str(path), "--run", first])
    assert calls == [first, second] and standalone_run_bytes(tmp_path, first) == before


def test_integrated_image_object_forward_keeps_upstream_input_support_without_decoding_or_model(monkeypatch):
    from types import SimpleNamespace

    class SyntheticImage:
        pass

    class SyntheticTensor:
        def unsqueeze(self, dimension):
            assert dimension == 0
            return self

        def to(self, device):
            assert device == "cpu"
            return self

    image, tensor, logits, seen = SyntheticImage(), SyntheticTensor(), object(), []
    monkeypatch.setattr(inference.Image, "Image", SyntheticImage)
    monkeypatch.setattr(inference, "decode_rgb", lambda *args: pytest.fail("image object must not be decoded again"))

    def transform(actual):
        assert actual is image
        seen.append("transform")
        return tensor

    def model_stub(actual):
        assert actual is tensor
        seen.append("model-stub")
        return logits

    instance = SimpleNamespace(transform=transform, device="cpu", model=model_stub)
    assert Predictor._forward(instance, image) == (logits, None)
    assert seen == ["transform", "model-stub"]


def test_integrated_full_vector_and_api_candidates_share_synthetic_logits_without_a_model():
    from types import SimpleNamespace

    scores = [.4000001, .4000002, .15, .0499997]
    labels = ["first", "second", "third", "fourth"]
    calls = []

    class SyntheticLogits:
        def __truediv__(self, value):
            calls.append(("temperature", value))
            return self

        def softmax(self, dimension):
            assert dimension == 1
            return self

        def __getitem__(self, index):
            assert index == 0
            return self

        def cpu(self):
            return self

        def tolist(self):
            return list(scores)

    token, logits = object(), SyntheticLogits()

    def forward(actual):
        assert actual is token
        calls.append("forward-stub")
        return logits, None

    instance = SimpleNamespace(_forward=forward, labels=labels,
                               metadata={"temperature": .9, "label_names": {label: label for label in labels}})
    raw = Predictor.probabilities(instance, token)
    candidates = Predictor._candidates(instance, logits)
    assert raw == scores and len(raw) == 4 and raw[0] != raw[1]
    assert [row["id"] for row in candidates] == labels[:3]
    assert [row["score"] for row in candidates] == [.4, .4, .15]
    assert calls == ["forward-stub", ("temperature", .9), ("temperature", .9)]


def test_probabilities_returns_every_class_in_label_order_and_matches_candidates(tmp_path, monkeypatch):
    import torch
    from torch import nn

    class TinyClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(3, 3)

        def forward(self, inputs):
            return self.head(inputs.mean((-1, -2)))

    metadata = {"architecture": "convnext_tiny", "input_size": 64, "crop": "radish",
                "labels": ["healthy", "radish_spot", "radish_mosaic"],
                "label_names": {"healthy": "Healthy", "radish_spot": "Spot", "radish_mosaic": "Mosaic"},
                "threshold": .5, "margin": .1, "temperature": .9, "development_only": True}
    monkeypatch.setattr(inference, "build_model", lambda *args, **kwargs: TinyClassifier())
    torch.manual_seed(0)
    torch.save(TinyClassifier().state_dict(), tmp_path / "weights.pt")
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    predictor = Predictor(tmp_path, "cpu")
    photo = tmp_path / "input.png"
    from PIL import Image
    Image.new("RGB", (32, 64), (80, 190, 60)).save(photo)
    scores = predictor.probabilities(photo)
    assert len(scores) == 3 and sum(scores) == pytest.approx(1, abs=1e-5)
    assert max(scores) == pytest.approx(predictor.predict(photo)[0]["score"], abs=1e-5)
