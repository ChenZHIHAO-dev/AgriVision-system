import json

import pytest

from scripts.radish_seen_case_evaluation import calibrate_validation, check_closure, path_in_source, validate_cohorts


def rows(n, split, prefix):
    return [{"path": "data/radish/source/" + str(i) + ".jpg", "label": "healthy",
             "sha256": prefix + str(i), "split": split, "group": prefix} for i in range(n)]


def test_unknown_truth_cannot_be_mapped_to_supported_for_metrics():
    supported = rows(601, "val", "v") + rows(678, "test", "t")
    unknown = [{**r, "label": "radish_mosaic"} for r in rows(548, "test", "u")]
    assert len(validate_cohorts(supported, unknown)["unsupported_mosaic"]) == 548
    unknown[0]["label"] = "healthy"
    with pytest.raises(ValueError, match="unsupported"):
        validate_cohorts(supported, unknown)


def test_diagnostic_cohort_photo_overlap_is_rejected():
    supported = rows(601, "val", "v") + rows(678, "test", "t")
    unknown = [{**r, "label": "radish_mosaic"} for r in rows(548, "test", "u")]
    unknown[0]["sha256"] = supported[0]["sha256"]
    with pytest.raises(ValueError, match="repeated"):
        validate_cohorts(supported, unknown)


def test_source_escape_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="source root"):
        path_in_source("data/radish/../../../README.md", tmp_path)


def test_execution_cannot_reuse_a_closure_after_code_changes(tmp_path):
    identity = {"proposal_sha256": "p", "code_sha256": "new", "inputs": {},
                "output": "x", "budget_seconds": 600}
    closure = {**identity, "execution_allowed": True, "code_sha256": "old"}
    p = tmp_path / "closure.json"
    p.write_text(json.dumps(closure), encoding="utf8")
    with pytest.raises(ValueError, match="code_sha256"):
        check_closure(p, identity)


def test_calibration_is_val_only_and_preserves_historical_ties_and_fallback():
    import numpy as np
    import torch

    torch.set_num_threads(4)
    labels = ["healthy", "spot", "downy", "flea"]
    validation = [{**r, "label": labels[i % 4]} for i, r in enumerate(rows(601, "val", "v"))]
    truth = np.arange(601) % 4
    logits = np.eye(4)[truth] * 20
    good = calibrate_validation(logits, validation, labels)
    assert good["temperature"] == .5
    assert (good["threshold"], good["margin"]) == (.98, .25)
    assert good["feasible_grid_found"] is True
    assert good["accepted_supported"] == 601
    bad = calibrate_validation(np.roll(logits, 1, axis=1), validation, labels)
    assert bad["feasible_grid_found"] is False
    assert bad["historical_returned_accepted_supported"] == 0
    assert bad["accepted_supported"] == 601 and bad["accepted_accuracy"] == 0
    with pytest.raises(ValueError, match="only complete601"):
        calibrate_validation(logits, [{**r, "split": "test"} for r in validation], labels)
