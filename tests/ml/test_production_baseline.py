"""The proxy baseline keeps the API rule, drops exposed images and refuses sealed pools."""
import importlib.util
import json
from pathlib import Path

import pytest

import ml.agrivision_ml.inference as inference
from ml.agrivision_ml.inference import Predictor

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/production_baseline.py"
spec = importlib.util.spec_from_file_location("production_baseline", SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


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
            ["c.jpg", "crop", "g3", "2", "test"], ["d.jpg", "crop", "g4", "4", "val"]]
    (tmp_path / "manifest.csv").write_text(",".join(fields) + "\n" + "\n".join(",".join(r) for r in rows))
    (tmp_path / "sources.csv").write_text("path,part\na.jpg,leaf\nb.jpg,spike\nc.jpg,leaf\nd.jpg,leaf\n")
    config = {"assets_root": tmp_path, "exposure_manifests": {}}
    run = {"manifest": "manifest.csv", "split": "val", "strata": ["part"], "strata_from": "sources.csv"}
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
    (tmp_path / "a.csv").write_text(",".join(fields) + "\na.jpg,c,g,1,train\nb.jpg,c,g,2,val\n")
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


def test_input_identity_includes_rights_and_exposure_source_tables(tmp_path):
    (tmp_path / "manifest.csv").write_text("path,label,group,sha256,split\n")
    (tmp_path / "sources.csv").write_text("path,license\na.jpg,CC BY 4.0\n")
    config = {"assets_root": tmp_path, "exposure_manifests": {"x": "manifest.csv"},
              "runs": [{"manifest": "manifest.csv", "rights_from": "sources.csv"}]}
    before = baseline.input_hashes(config)
    assert "sources.csv" in before
    (tmp_path / "sources.csv").write_text("path,license\na.jpg,pending\n")
    assert baseline.input_hashes(config) != before


def test_warmup_keeps_all_scores_and_pending_rights_never_open_images(tmp_path, monkeypatch):
    from app import imaging

    calls = []

    class FakePredictor:
        labels = ["crop_spot", "healthy"]
        metadata = disease_metadata()

        def __init__(self, *args):
            pass

        def probabilities(self, image):
            calls.append(image.getvalue())
            return [.9, .1]

    monkeypatch.setattr(inference, "Predictor", FakePredictor)
    monkeypatch.setattr(imaging, "prepare_image", lambda raw: (raw, {"issues": []}))
    fields = "path,label,group,sha256,split,license\n"
    rows = []
    for name in ("first", "second"):
        image = tmp_path / name
        image.write_bytes(name.encode())
        rows.append(f"{name},crop_spot,g,{baseline.digest(image)},val,CC BY 4.0\n")
    # The pending row points outside the root and cannot be opened even as warmup.
    rows.append("../never-open,crop_spot,g,unavailable,val,pending\n")
    (tmp_path / "manifest.csv").write_text(fields + "".join(rows))
    run = {"id": "a", "pool": "A", "model": "x", "manifest": "manifest.csv", "data_root": ".",
           "manifest_sha256": baseline.digest(tmp_path / "manifest.csv")}
    config = {"assets_root": tmp_path, "threads": 2, "warmup": 5, "exposure_manifests": {},
              "packages": {"x": {"bundle": "."}}, "evaluation_licenses": ["CC BY 4.0"]}
    package = {"version": "test", "weights_sha256": "test", "labels": FakePredictor.labels}
    result = baseline.measure_run({"runs": [run], "packages": {"x": package}, "scoring_commit": "test"},
                                  config, "a", tmp_path / "output")
    saved = [json.loads(line) for line in (tmp_path / "output/a/predictions.jsonl").read_text().splitlines()]
    assert len(calls) == 7 and len(saved) == 3
    assert result["measured_images"] == 2 and result["statuses"]["rights_not_authorized"] == 1
    assert all(len(row["scores"]) == 2 for row in saved[:2])
    assert result["score"]["groups"] is None
    assert "total_ms" in result["latency_ms"]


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
