"""Synthetic class-support checks; no images, weights, devices or training."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ml.agrivision_ml.training_support import (
    TrainingSupportError, require_class_counts, require_index_support,
    require_training_support,
)


def rows(*labels):
    return [{"split": "train", "label": label} for label in labels]


@pytest.mark.parametrize("items,missing,unexpected", [
    ([], ["a", "b"], []),
    (rows("a"), ["b"], []),
    (rows("a", "c"), ["b"], ["c"]),
    (rows("a") + [{"split": "val", "label": "b"}], ["b"], []),
])
def test_reject_support(items, missing, unexpected):
    with pytest.raises(TrainingSupportError) as caught:
        require_training_support(items, ["a", "b"])
    report = caught.value.report
    assert report["expected"] == ["a", "b"]
    assert report["missing"] == missing
    assert report["unexpected"] == unexpected
    assert report["counts"]["b"] == 0


def test_zero_count_and_positive_support():
    with pytest.raises(TrainingSupportError) as caught:
        require_class_counts(["a", "b"], {"a": 2, "b": 0})
    assert caught.value.report["missing"] == ["b"]
    report = require_training_support(rows("a", "b", "b") +
        [{"split": "val", "label": "c"}], ["a", "b"])
    assert report["counts"] == {"a": 1, "b": 2}
    assert report["actual"] == ["a", "b"]


def test_training_only_rejects_validation_rows():
    with pytest.raises(TrainingSupportError):
        require_training_support(rows("a", "b") +
            [{"split": "val", "label": "a"}], ["a", "b"], train_only=True)


def forbidden(*args, **kwargs):
    raise AssertionError("Expensive work reached before class-support gate")


def test_linear_entry_before_model(tmp_path, monkeypatch):
    from ml.agrivision_ml import linear_probe
    config = tmp_path / "labels.json"
    config.write_text(json.dumps({"crop": "wheat", "labels": {"a": "A", "b": "B"}}))
    monkeypatch.setattr(linear_probe, "read_manifest", lambda path: rows("a"))
    monkeypatch.setattr(linear_probe, "build_model", forbidden)
    monkeypatch.setattr(linear_probe.torch, "manual_seed", forbidden)
    with pytest.raises(TrainingSupportError):
        linear_probe.run(SimpleNamespace(labels=config, manifest=tmp_path / "unused"))


@pytest.mark.parametrize("targets", [[], [0, 0], [0, 2]])
def test_cached_targets_cannot_bypass(targets):
    with pytest.raises(TrainingSupportError):
        require_index_support(np.asarray(targets, dtype=np.int64), 2)


def test_cached_head_before_fitting(monkeypatch):
    from ml.agrivision_ml import cached_probe_cv
    monkeypatch.setattr(cached_probe_cv, "LogisticRegression", forbidden)
    with pytest.raises(TrainingSupportError):
        cached_probe_cv.select_head((np.zeros((2, 2)), np.array([0, 0]), None),
            (np.zeros((1, 2)), np.array([1]), None), [1.0], 2)


@pytest.mark.parametrize("filtered", [False, True])
def test_train_checks_final_filtered_rows_before_device(tmp_path, monkeypatch, filtered):
    from ml.agrivision_ml import train
    config = tmp_path / "labels.json"
    config.write_text(json.dumps({"crop": "wheat", "labels": {"a": "A", "b": "B"}}))
    original = rows("a", "b") if filtered else rows("a")
    original += [{"split": "val", "label": label} for label in ("a", "b")]
    monkeypatch.setattr(train, "read_manifest", lambda path: original)
    monkeypatch.setattr(train, "select_device", forbidden)
    monkeypatch.setattr(train.torch, "manual_seed", forbidden)
    monkeypatch.setattr(train, "build_model", forbidden)
    monkeypatch.setattr(train, "distillation_inputs", (
        lambda *args: (rows("a"), None, None, None)) if filtered else forbidden)
    args = SimpleNamespace(output=tmp_path / "out", labels=config,
        manifest=tmp_path / "unused.csv", development_only=True)
    with pytest.raises(TrainingSupportError) as caught:
        train.train(args)
    assert caught.value.report["missing"] == ["b"]
    assert "source/KD" in caught.value.report["context"] if filtered else "split" in caught.value.report["context"]


def test_teacher_filter_before_torch_or_encoder(tmp_path, monkeypatch):
    from ml.agrivision_ml import teacher_features
    monkeypatch.setattr(teacher_features, "rows_for_plan", lambda *args: rows("a"))
    monkeypatch.setattr(teacher_features, "build_teacher", forbidden)
    with pytest.raises(TrainingSupportError):
        teacher_features.extract(tmp_path, {"labels": ["a", "b"]}, "extract", tmp_path, None)


def test_optimized_python_still_rejects():
    root = Path(__file__).resolve().parents[2]
    code = """from ml.agrivision_ml.training_support import *
try:
 require_training_support([{'split':'train','label':'a'}], ['a','b'])
except TrainingSupportError as exc:
 print(exc)
 raise SystemExit(0 if exc.report['missing']==['b'] else 3)
raise SystemExit(4)
"""
    env = dict(os.environ, PYTHONPATH=str(root / "ml"))
    result = subprocess.run([sys.executable, "-B", "-O", "-c", code],
        cwd=root, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert '"missing": ["b"]' in result.stdout


def test_teacher_fit_before_cache_access(tmp_path, monkeypatch):
    from ml.agrivision_ml import teacher_features
    monkeypatch.setattr(teacher_features, "rows_for_plan", lambda *args: rows("a"))
    monkeypatch.setattr(teacher_features, "feature_inputs", forbidden)
    with pytest.raises(TrainingSupportError):
        teacher_features.fit(tmp_path, {"labels": ["a", "b"]}, tmp_path, None)


def test_dino_fold_before_encoder(tmp_path, monkeypatch):
    from ml.agrivision_ml import self_supervised_probe as probe
    config = tmp_path / "labels.json"
    config.write_text(json.dumps({"crop": "wheat", "labels": {"a": "A", "b": "B"}}))
    selected = rows("a") + [{"split": "val", "label": "b"}]
    monkeypatch.setattr(probe, "load_plan", lambda *args:
        ([], [], [(1, selected)], {"folds": [{"fold": 1, "manifest": "fold.csv"}]}))
    monkeypatch.setattr(probe, "build_encoder", forbidden)
    args = SimpleNamespace(labels=config, manifest=tmp_path / "unused", cv_root=tmp_path,
        input_size=224, views=0, batch_size=1, threads=1, c_values=[1.0], fold=1)
    with pytest.raises(TrainingSupportError):
        probe.run(args)


def test_cached_fold_entry_before_backbone(tmp_path, monkeypatch):
    from ml.agrivision_ml import cached_probe_cv as probe
    config = tmp_path / "labels.json"
    config.write_text(json.dumps({"crop": "wheat", "labels": {"a": "A", "b": "B"}}))
    monkeypatch.setattr(probe, "validate_acceptance_thresholds", lambda args: None)
    monkeypatch.setattr(probe, "load_plan", lambda *args: ([], [], [(1, rows("a"))], {}))
    monkeypatch.setattr(probe, "identity", forbidden)
    with pytest.raises(TrainingSupportError):
        probe.run(SimpleNamespace(labels=config, threads=1))


@pytest.mark.parametrize("expected,counts", [([], {}), (["a", "a"], {"a": 1}),
    ([[]], {}), (["a"], {"a": "bad"}), (["a"], {"a": -1})])
def test_invalid_frozen_coordinates_are_explicit(expected, counts):
    with pytest.raises(TrainingSupportError):
        require_class_counts(expected, counts)
