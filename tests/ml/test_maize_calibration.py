import copy
import json
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from scripts import maize_calibration as calibration


@pytest.fixture
def coordinates():
    return {"architecture": "convnext_tiny", "labels": ["a", "b", "c", "d"],
            "input_size": 224, "resize": "letterbox", "normalization": "imagenet"}


def test_projection_preserves_zero_sum_when_box_is_active():
    projected = calibration.projected_zero_sum_box([100.0, -1.0, -1.0, -1.0])
    assert float(projected.sum()) == pytest.approx(0, abs=1e-12)
    assert float(projected.abs().max()) <= 2
    assert projected.tolist() == pytest.approx([2, -2 / 3, -2 / 3, -2 / 3])


@pytest.mark.parametrize("value", [[float("nan"), 0, 0, 0], [[1, 2]], [1]])
def test_projection_rejects_invalid_coordinates(value):
    with pytest.raises(ValueError):
        calibration.projected_zero_sum_box(value)


def test_fixed_bias_fit_uses_equal_class_mass_and_keeps_constraints():
    y = torch.tensor([0, 1, 2, 3])
    z = torch.eye(4, dtype=torch.float64) * 2 + torch.tensor([2, -1, 1, -2])
    bias, report = calibration.fit_class_balanced_bias(z, y)
    imbalanced_y = y.repeat_interleave(torch.tensor([1, 4, 9, 2]))
    imbalanced_z = z.repeat_interleave(torch.tensor([1, 4, 9, 2]), dim=0)
    imbalanced, _ = calibration.fit_class_balanced_bias(imbalanced_z, imbalanced_y)
    assert report["steps"] == 200 and report["class_mass"] == [0.25] * 4
    assert report["objective_after"] < report["objective_before"]
    assert report["training_prior_claim"] is False
    assert abs(float(bias.sum())) < 1e-10 and float(bias.abs().max()) <= 2
    assert torch.allclose(bias, imbalanced, atol=1e-12, rtol=0)


@pytest.mark.parametrize("change", ["missing_class", "nonfinite", "float_targets", "extra_step"])
def test_bias_fit_rejects_invalid_or_unreviewed_recipe(change):
    z, y, kwargs = torch.zeros((4, 4)), torch.arange(4), {}
    if change == "missing_class": y[3] = 2
    if change == "nonfinite": z[0, 0] = float("nan")
    if change == "float_targets": y = y.float()
    if change == "extra_step": kwargs["steps"] = 201
    with pytest.raises(ValueError):
        calibration.fit_class_balanced_bias(z, y, **kwargs)


def test_true_interpolation_endpoints_and_nonlinear_network_differ_from_logit_average(coordinates):
    old = {"first": torch.tensor([[1.0]]), "last": torch.tensor([[1.0]]), "counter": torch.tensor(3)}
    new = {"first": torch.tensor([[-1.0]]), "last": torch.tensor([[-1.0]]), "counter": torch.tensor(3)}
    before_old = {k: v.clone() for k, v in old.items()}
    for alpha, source in [(0.0, old), (1.0, new)]:
        fused = calibration.interpolate_states(old, new, coordinates, coordinates, alpha)
        assert all(torch.equal(fused[k], source[k]) for k in source)
    half = calibration.interpolate_states(old, new, coordinates, coordinates, 0.5)
    forward = lambda state: F.relu(torch.ones((1, 1)) @ state["first"]) @ state["last"]
    assert not torch.equal(forward(half), (forward(old) + forward(new)) / 2)
    assert all(torch.equal(before_old[k], old[k]) for k in old)


@pytest.mark.parametrize("change", ["label_order", "resize", "dtype", "integer_buffer", "alpha"])
def test_fusion_refuses_wrong_coordinates_or_checkpoint_buffers(coordinates, change):
    a = {"weight": torch.zeros((2, 2)), "counter": torch.tensor(1)}
    b, metadata, alpha = {k: v.clone() for k, v in a.items()}, copy.deepcopy(coordinates), 0.5
    if change == "label_order": metadata["labels"] = list(reversed(metadata["labels"]))
    if change == "resize": metadata["resize"] = "stretch"
    if change == "dtype": b["weight"] = b["weight"].double()
    if change == "integer_buffer": b["counter"] += 1
    if change == "alpha": alpha = 0.2
    with pytest.raises(ValueError):
        calibration.interpolate_states(a, b, coordinates, metadata, alpha)


def test_folded_bias_survives_standard_state_serialization_and_preserves_other_tensors(tmp_path):
    torch.manual_seed(42)
    state = {"classifier.2.weight": torch.randn((4, 768)), "classifier.2.bias": torch.randn(4),
             "backbone.weight": torch.randn((3, 2))}
    original = {k: v.clone() for k, v in state.items()}
    x, bias = torch.randn((7, 768)), torch.tensor([0.2, -0.4, 0.1, 0.1], dtype=torch.float64)
    folded = calibration.fold_linear_bias(state, bias)
    path = tmp_path / "weights.pt"
    torch.save(folded, path)
    loaded = torch.load(path, weights_only=True)
    actual = F.linear(x, loaded["classifier.2.weight"], loaded["classifier.2.bias"])
    expected = F.linear(x, state["classifier.2.weight"], state["classifier.2.bias"]) + bias.float()
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
    assert all(torch.equal(state[k], original[k]) for k in state)
    assert all(torch.equal(folded[k], state[k]) for k in state if k != "classifier.2.bias")


def test_fold_refuses_nonzero_sum_or_out_of_bounds_bias():
    with pytest.raises(ValueError):
        calibration.fold_linear_bias({"classifier.2.bias": torch.zeros(4)}, [1, 0, 0, 0])
    with pytest.raises(ValueError):
        calibration.fold_linear_bias({"classifier.2.bias": torch.zeros(4)}, [3, -1, -1, -1])


def test_standard_bundle_loads_registered_architecture_and_drops_stale_sidecars(tmp_path, monkeypatch, coordinates):
    from ml.agrivision_ml.model import build_model
    monkeypatch.setattr(calibration, "ROOT", tmp_path)
    model = build_model("convnext_tiny", 4, pretrained=False, input_size=224)
    state = calibration.fold_linear_bias(model.state_dict(), [0.1, -0.1, 0.2, -0.2])
    parent = {**coordinates, "weights_sha256": "b" * 64, "manifest_sha256": "c" * 64,
              "crop": "maize", "label_names": {label: label for label in coordinates["labels"]},
              "training_config": {"old": True}, "ood": {"stale": True}, "leaf_gate": {"stale": True}}
    method = {"method": "synthetic-fold", "manifest_sha256": "d" * 64}
    result = calibration.export_bundle(tmp_path, state, parent, {"synthetic": True}, method)
    restored = torch.load(tmp_path / "bundle/weights.pt", weights_only=True)
    model.load_state_dict(restored, strict=True)
    metadata = json.loads((tmp_path / "bundle/metadata.json").read_text("utf-8"))
    assert result["weights_sha256"] == calibration.digest(tmp_path / "bundle/weights.pt")
    assert torch.equal(restored["classifier.2.bias"], state["classifier.2.bias"])
    assert not {"ood", "leaf_gate", "training_config"}.intersection(metadata)
    assert metadata["parent_manifest_sha256"] == "c" * 64
    assert metadata["manifest_sha256"] == "d" * 64
    assert metadata["development_only"] and not metadata["field_verified"]


def test_practical_gain_never_bypasses_pv_pretoria_or_rust_floor():
    labels = ["maize_northern_blight", "maize_common_rust", "healthy", "maize_gray_leaf_spot"]
    old = {"per_role": {"field": {"macro_f1": 0.7}}}
    metrics = {"per_role": {"field": {"macro_f1": 0.72}}, "per_source": {
        "pv": {"macro_f1": 0.98}, "pretoria": {"macro_f1": 0.74, "recall": [0.9, 0.5, 0.9, 0.9]}}}
    policy = {"pv_source": "pv", "pretoria_source": "pretoria", "pv_floor": 0.9749093,
              "pretoria_floor": 0.73464713, "pretoria_rust_recall_floor": 15 / 31, "minimum_field_gain": 0.01}
    assert calibration.qualifies(metrics, old, policy, labels)
    for field in ("pv", "pretoria", "rust", "gain"):
        changed = copy.deepcopy(metrics)
        if field == "pv": changed["per_source"]["pv"]["macro_f1"] = 0.97
        if field == "pretoria": changed["per_source"]["pretoria"]["macro_f1"] = 0.73
        if field == "rust": changed["per_source"]["pretoria"]["recall"][1] = 14 / 31
        if field == "gain": changed["per_role"]["field"]["macro_f1"] = 0.705
        assert not calibration.qualifies(changed, old, policy, labels)


@pytest.fixture
def val_evidence():
    labels = ["a", "b", "c", "d"]
    rows = [{"label": name, "sha256": str(i) * 64, "split": "val"} for i, name in enumerate(labels)]
    arrays = {"val_x": np.zeros((4, 768)), "val_logits": np.eye(4), "val_y": np.arange(4),
              "val_sha256": np.array([r["sha256"] for r in rows])}
    return arrays, rows, labels


@pytest.mark.parametrize("change", ["train_role", "hash_order", "class_order", "nonfinite", "dimension"])
def test_cache_alignment_never_substitutes_old_or_reordered_rows(val_evidence, change):
    arrays, rows, labels = copy.deepcopy(val_evidence)
    if change == "train_role": rows[0]["split"] = "train"
    if change == "hash_order": arrays["val_sha256"] = arrays["val_sha256"][::-1]
    if change == "class_order": labels.reverse()
    if change == "nonfinite": arrays["val_logits"][0, 0] = float("nan")
    if change == "dimension": arrays["val_x"] = np.zeros((4, 3))
    with pytest.raises(ValueError):
        calibration.validate_val_evidence(arrays, rows, labels)


def test_full_argmax_keeps_errors_in_all_four_outputs():
    rows = [{"label": "a", "sha256": "a" * 64, "split": "val", "source": "field", "role": "field"}]
    metrics = calibration.report_logits(rows, np.array([0]), [[0, 0, 0, 10]], ["a", "b", "c", "d"])
    assert metrics["confusion_matrix"][0][3] == 1
    assert metrics["accuracy"] == 0


def test_no_real_execution_without_exact_approval(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, "ROOT", tmp_path)
    # The execution identity also hashes the shared reviewer check in the repository root.
    source = tmp_path / "ml/agrivision_ml/review.py"
    source.parent.mkdir(parents=True)
    source.write_text("# synthetic shared reviewer check", encoding="utf-8")
    config = {"pins": {}, "image_cache": {"data": "pixels.npy"}, "labels": ["a", "b", "c", "d"],
              "resources": {"bias": {}}, "policy": {}, "output": "output", "environment": {}}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "approval.json").write_text(json.dumps({"decision": "approved"}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["maize_calibration", "--config", "config.json", "--phase", "bias",
                                     "--execute", "--approval", "approval.json"])
    with pytest.raises(ValueError, match="Exact independent"):
        calibration.main()
    assert not (tmp_path / "output").exists()
