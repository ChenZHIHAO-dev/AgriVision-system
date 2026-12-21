"""OOD math, fitting boundaries, portable state, and real Predictor opt-in."""
import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ml.agrivision_ml import inference
from ml.agrivision_ml.ood import (
    KNNIndex, ViMScorer, calibrate_threshold, energy_score, evaluate_ood,
    logit_norm_loss, msp_score,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_msp_loses_logit_offset_but_energy_preserves_it():
    logits = np.array([[2., -1.], [0., 0.]])
    assert msp_score(logits) == pytest.approx([1 / (1 + np.exp(3)), .5])
    np.testing.assert_allclose(msp_score(logits + 1000), msp_score(logits), atol=1e-14)
    np.testing.assert_allclose(energy_score(logits + 1000), energy_score(logits) - 1000)
    np.testing.assert_allclose(energy_score(logits, temperature=2),
                               -2 * torch.logsumexp(torch.tensor(logits) / 2, dim=1).numpy())


def test_scores_remain_finite_for_extreme_finite_logits():
    logits = np.array([[1e308, -1e308], [-1e308, -1e308]])
    assert msp_score(logits, temperature=.01) == pytest.approx([0., .5])
    assert np.isfinite(energy_score(logits, temperature=.01)).all()


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf"), True])
def test_scores_and_loss_reject_invalid_temperature(temperature):
    for function in (msp_score, energy_score):
        with pytest.raises(ValueError, match="temperature"):
            function([[1., 2.]], temperature=temperature)
    with pytest.raises(ValueError, match="temperature"):
        logit_norm_loss(torch.ones(1, 2), torch.tensor([0]), temperature=temperature)


@pytest.mark.parametrize("logits", [[], [[1.]], [[1., float("nan")]], [1., 2.]])
def test_scores_reject_nonfinite_or_invalid_logit_shape(logits):
    for function in (msp_score, energy_score):
        with pytest.raises(ValueError):
            function(logits)


def test_logit_norm_loss_has_finite_gradients_and_ignores_positive_scale():
    logits = torch.tensor([[2., -1., .1], [-.2, 3., .5]], requires_grad=True)
    target = torch.tensor([0, 1])
    loss = logit_norm_loss(logits, target, temperature=.3)
    scaled = logit_norm_loss(logits * 10, target, temperature=.3)
    torch.testing.assert_close(loss, scaled, rtol=1e-6, atol=1e-6)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    # Zero logits and FP16 still have a finite training objective.
    zero = torch.zeros(1, 3, dtype=torch.float16, requires_grad=True)
    assert torch.isfinite(logit_norm_loss(zero, torch.tensor([0])))


def test_knn_uses_kth_unit_distance_and_roundtrips_without_pickle(tmp_path):
    bank = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    query = np.array([[4., 0.], [1., 1.]])
    index = KNNIndex(k=2).fit(bank)
    expected = [2., 2 - np.sqrt(2)]
    assert index.score(query, chunk_size=1) == pytest.approx(expected)
    assert index.score(query * 10) == pytest.approx(expected)
    path = tmp_path / "knn.npz"
    index.save(path)
    assert KNNIndex.load(path).score(query) == pytest.approx(expected)
    with pytest.raises(FileExistsError):
        index.save(path)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_knn_requires_valid_k(k):
    with pytest.raises(ValueError, match="k"):
        KNNIndex(k)


def test_knn_rejects_test_fit_zero_features_and_wrong_dimensions():
    with pytest.raises(ValueError, match="not fitted"):
        KNNIndex(1).score([[1., 0.]])
    with pytest.raises(ValueError, match="train only"):
        KNNIndex(1).fit([[1., 0.]], split="val")
    with pytest.raises(ValueError, match="exceeds"):
        KNNIndex(2).fit([[1., 0.]])
    with pytest.raises(ValueError, match="nonzero"):
        KNNIndex(1).fit([[0., 0.]])
    index = KNNIndex(1).fit([[1., 0.]])
    with pytest.raises(ValueError, match="dimension"):
        index.score([[1., 0., 0.]])
    with pytest.raises(ValueError, match="finite"):
        index.score([[float("nan"), 0.]])


def vim_inputs():
    train = np.array([[3., .1, 0.], [2., -.1, 0.], [3., 0., .1], [2., 0., -.1],
                      [-3., .1, 0.], [-2., -.1, 0.], [-3., 0., .1], [-2., 0., -.1]])
    weight = np.array([[1., 0., 0.], [-1., 0., 0.]])
    return train, weight, np.zeros(2)


def test_vim_separates_residual_anomaly_at_identical_class_logits(tmp_path):
    train, weight, bias = vim_inputs()
    scorer = ViMScorer(1).fit(train, weight, bias)
    query = np.array([[3., 0., 0.], [3., 2., 0.]])
    logits = query @ weight.T + bias
    assert np.array_equal(logits[0], logits[1])
    score = scorer.score(query, logits)
    assert score[1] > score[0] + 40
    path = tmp_path / "vim.npz"
    scorer.save(path)
    assert ViMScorer.load(path).score(query, logits) == pytest.approx(score)
    assert len(scorer.origin) == 3 and scorer.residual_basis.shape == (3, 2)


def test_vim_rejects_invalid_fit_roles_degeneracy_and_logit_dimensions():
    train, weight, bias = vim_inputs()
    with pytest.raises(ValueError, match="train only"):
        ViMScorer(1).fit(train, weight, bias, split="test")
    with pytest.raises(ValueError, match="residual space"):
        ViMScorer(3).fit(train, weight, bias)
    with pytest.raises(ValueError, match="Degenerate"):
        ViMScorer(1).fit(np.array([[1., 0., 0.], [2., 0., 0.]]), weight, bias)
    scorer = ViMScorer(1).fit(train, weight, bias)
    with pytest.raises(ValueError, match="class count"):
        scorer.score(train[:1], np.ones((1, 3)))


def test_vim_load_rejects_corrupted_basis(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, method="vim", version=1, fit_split="train", principal_dim=1,
             origin=np.zeros(3), residual_basis=np.ones((3, 2)), alpha=1., num_classes=2)
    with pytest.raises(ValueError, match="basis"):
        ViMScorer.load(path)


def test_ood_auc_matches_known_extremes_and_tie_definition():
    perfect = evaluate_ood([0., 1.], [2., 3.], threshold=1.)
    assert perfect["auroc"] == 1 and perfect["fpr_at_target_tpr"] == 0
    assert perfect["unknown_false_accept_rate"] == 0 and perfect["known_coverage"] == 1
    assert perfect["positive_class"] == "in_distribution" and perfect["low_sample_warning"]
    assert evaluate_ood([2., 3.], [0., 1.])["auroc"] == 0
    ties = evaluate_ood([1., 1.], [1., 1.])
    assert ties["auroc"] == .5 and ties["fpr_at_target_tpr"] == 1
    assert ties["unknown_false_accept_rate"] is None


def test_ood_auc_matches_sklearn_with_many_ties():
    from sklearn.metrics import roc_auc_score
    known = [0., 2., 1., 1., 2., 4.]
    unknown = [1., 2., 3., 3., 5.]
    labels = [1] * len(known) + [0] * len(unknown)
    expected = roc_auc_score(labels, -np.array(known + unknown))
    assert evaluate_ood(known, unknown)["auroc"] == pytest.approx(expected)


def test_ood_fpr95_is_unknown_acceptance_at_95_percent_id_acceptance():
    report = evaluate_ood(np.arange(20), [0., 5., 18., 19., 20.], threshold=5.)
    assert report["evaluation_threshold"] == 18
    assert report["achieved_id_tpr"] == .95
    assert report["fpr_at_target_tpr"] == .6
    assert report["unknown_false_accept_rate"] == .4 and report["known_coverage"] == .3
    assert calibrate_threshold([1., 1., 1.], coverage=.5) == 1
    with pytest.raises(ValueError, match="val only"):
        calibrate_threshold([1., 2.], split="test")
    for values in ([], [float("nan")], [[1., 2.]]):
        with pytest.raises(ValueError):
            evaluate_ood(values, [1.])


@pytest.mark.parametrize("metadata,expected", [
    ({"labels": ["healthy", "wheat_other"]}, [1]),
    ({"crop": "radish", "labels": ["healthy", "radish_other", "radish_unknown"]}, [1, 2]),
    ({"task": "crop_identification", "labels": ["radish", "other", "unknown"]}, [1, 2]),
    ({"crop": "radish", "labels": ["healthy", "radish_other"], "rejection_labels": []}, []),
    ({"labels": ["healthy", "radish_spot"], "rejection_labels": ["radish_spot"]}, [1]),
])
def test_rejection_labels_are_task_specific_and_explicitly_overridable(metadata, expected):
    assert inference.rejection_indices(metadata) == expected


@pytest.mark.parametrize("labels", [["missing"], ["healthy", "healthy"], "healthy", [None]])
def test_rejection_labels_fail_if_not_a_valid_bundle_subset(labels):
    with pytest.raises(ValueError, match="rejection_labels"):
        inference.rejection_indices({"labels": ["healthy", "radish_spot"], "rejection_labels": labels})


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 2)
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        return self.head(inputs.mean((-1, -2)))


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "build_model", lambda *args, **kwargs: TinyClassifier())
    torch.save(TinyClassifier().state_dict(), tmp_path / "weights.pt")
    metadata = {
        "architecture": "convnext_tiny", "input_size": 64, "crop": "radish",
        "labels": ["healthy", "radish_spot"],
        "label_names": {"healthy": "Healthy", "radish_spot": "Spot"},
        "development_only": True, "validated": False,
    }
    photo = tmp_path / "input.png"
    Image.new("RGB", (32, 64), (80, 190, 60)).save(photo)

    def make(ood=None):
        if ood is not None:
            metadata["ood"] = ood
        (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return inference.Predictor(tmp_path, "cpu"), photo

    return make, tmp_path


def test_old_bundle_predict_is_unchanged_and_ood_is_explicitly_unavailable(bundle):
    make, root = bundle
    predictor, photo = make()
    legacy = predictor.predict(photo)
    result = predictor.predict_with_ood(photo)
    assert result["candidates"] == legacy and len(legacy) == 2
    assert result["ood"] == {"status": "unavailable", "method": None, "score": None,
                              "threshold": None, "rejected": None}
    assert json.loads((root / "metadata.json").read_text())["development_only"] is True


@pytest.mark.parametrize("method", ["msp", "energy"])
def test_logit_ood_is_opt_in_calibrated_and_uses_one_forward(bundle, method):
    make, _ = bundle
    predictor, photo = make({"method": method})
    legacy = predictor.predict(photo)
    result = predictor.predict_with_ood(photo)
    assert predictor.model.calls == 2  # one legacy call, then one OOD call
    assert result["candidates"] == legacy and result["ood"]["status"] == "uncalibrated"
    assert result["ood"]["rejected"] is None
    threshold = result["ood"]["score"]
    predictor, photo = make({"method": method, "threshold": threshold, "calibration_split": "val"})
    assert predictor.predict_with_ood(photo)["ood"]["rejected"] is False  # ties accepted
    predictor, photo = make({"method": method, "threshold": threshold - .01, "calibration_split": "val"})
    assert predictor.predict_with_ood(photo)["ood"]["rejected"] is True


def feature_config(root, path, method):
    return {"method": method, "feature_layer": "head", "index_file": path.name,
            "index_sha256": digest(path), "model_weights_sha256": digest(root / "weights.pt"),
            "threshold": .3, "calibration_split": "val"}


def test_knn_predictor_captures_exact_final_features_and_verifies_bundle_identity(bundle):
    make, root = bundle
    path = root / "ood_index.npz"
    KNNIndex(1).fit(np.eye(3)).save(path)
    config = feature_config(root, path, "knn")
    predictor, photo = make(config)
    candidates = predictor.predict(photo)
    result = predictor.predict_with_ood(photo)
    assert result["candidates"] == candidates and predictor.model.calls == 2
    assert result["ood"]["method"] == "knn" and np.isfinite(result["ood"]["score"])
    assert not predictor.model.head._forward_pre_hooks
    config["index_sha256"] = "0" * 64
    predictor, photo = make(config)
    with pytest.raises(ValueError, match="index_sha256 mismatch"):
        predictor.predict_with_ood(photo)


def test_vim_predictor_uses_raw_linear_coordinates(bundle):
    make, root = bundle
    predictor, photo = make()
    # Synthetic, positive-scale classifier with a nondegenerate synthetic bank.
    train, weight, bias = vim_inputs()
    predictor.model.head.weight.data.copy_(torch.tensor(weight))
    predictor.model.head.bias.data.copy_(torch.tensor(bias))
    torch.save(predictor.model.state_dict(), root / "weights.pt")
    path = root / "ood_index.npz"
    ViMScorer(1).fit(train, weight, bias).save(path)
    predictor, photo = make(feature_config(root, path, "vim"))
    result = predictor.predict_with_ood(photo)
    assert result["ood"]["method"] == "vim" and np.isfinite(result["ood"]["score"])
    assert predictor.model.calls == 1


@pytest.mark.parametrize("config,message", [
    ({"method": "invented"}, "Unsupported"),
    ({"method": "energy", "threshold": 0}, "calibrated on val"),
    ({"method": "energy", "threshold": float("nan"), "calibration_split": "val"}, "finite"),
    ({"method": "energy", "temperature": 0}, "temperature"),
    ({"method": "energy", "score_direction": "higher_is_known"}, "direction"),
    ({"method": "knn", "temperature": 2}, "raw logits"),
    ({"method": "knn", "index_file": "../escape.npz"}, "escapes"),
])
def test_malformed_ood_fails_explicitly_without_changing_legacy_predict(bundle, config, message):
    make, _ = bundle
    predictor, photo = make(config)
    assert len(predictor.predict(photo)) == 2
    with pytest.raises(ValueError, match=message):
        predictor.predict_with_ood(photo)


def test_feature_index_must_match_classifier_dimensions_and_weight_hash(bundle):
    make, root = bundle
    path = root / "ood_index.npz"
    KNNIndex(1).fit(np.eye(2)).save(path)
    config = feature_config(root, path, "knn")
    predictor, photo = make(config)
    with pytest.raises(ValueError, match="dimensions differ"):
        predictor.predict_with_ood(photo)
    config["model_weights_sha256"] = "0" * 64
    predictor, photo = make(config)
    with pytest.raises(ValueError, match="model_weights_sha256 mismatch"):
        predictor.predict_with_ood(photo)
