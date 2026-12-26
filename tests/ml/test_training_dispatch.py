"""Only synthetic metadata/features; no GPU, process dispatch or real training input."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ml.agrivision_ml.training_support import TrainingSupportError, require_training_support


def rows(*labels):
    return [{"split": "train", "label": label} for label in labels]


def forbidden(*args, **kwargs):
    raise AssertionError("Side effect reached before support rejection")


@pytest.mark.parametrize("phase", ["extract", "profile", "fit"])
@pytest.mark.parametrize("worker", [False, True])
def test_teacher_dispatch_rejects_before_output_lock_or_process(tmp_path, monkeypatch, phase, worker):
    from ml.agrivision_ml import teacher_features as teacher, gpu_queue
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"labels": ["a", "b"], "output": "artifacts/experiments/unit"}))
    approval = tmp_path / "approval.json"
    approval.write_text('{}')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(teacher, "identity", lambda *args: {})
    checked = []
    monkeypatch.setattr(teacher, "require_approval", lambda *args: checked.append("approved"))
    def final_rows(*args):
        assert checked == ["approved"]
        return rows("a") + [{"split": "val", "label": "b"}]
    monkeypatch.setattr(teacher, "rows_for_plan", final_rows)
    monkeypatch.setattr(gpu_queue, "gpu_lease", forbidden)
    monkeypatch.setattr(teacher.subprocess, "run", forbidden)
    monkeypatch.setattr(teacher, "write", forbidden)
    monkeypatch.setattr(sys, "argv", ["teacher", "--config", str(config), "--phase", phase,
        "--execute", "--approval", str(approval)] + (["--worker"] if worker else []))
    with pytest.raises(TrainingSupportError):
        teacher.main()
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("phase", ["extract", "profile", "fit"])
def test_teacher_valid_worker_runs_only_after_approval(tmp_path, monkeypatch, phase):
    from ml.agrivision_ml import teacher_features as teacher, gpu_queue
    from contextlib import nullcontext
    config, approval = tmp_path / "config.json", tmp_path / "approval.json"
    config.write_text(json.dumps({"labels": ["a", "b"], "output": "artifacts/experiments/unit", "teacher": "fixture"}))
    approval.write_text('{}')
    monkeypatch.chdir(tmp_path)
    events = []
    monkeypatch.setattr(teacher, "identity", lambda *args: {})
    monkeypatch.setattr(teacher, "require_approval", lambda *args: events.append("approval"))
    monkeypatch.setattr(teacher, "rows_for_plan", lambda *args: rows("a", "b"))
    monkeypatch.setattr(gpu_queue, "gpu_lease", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(teacher, "fit", lambda *args: events.append("fit"))
    monkeypatch.setattr(teacher, "extract", lambda *args: events.append("extract"))
    monkeypatch.setattr(sys, "argv", ["teacher", "--config", str(config), "--phase", phase,
        "--execute", "--approval", str(approval), "--worker"])
    teacher.main()
    assert events == ["approval", "fit" if phase == "fit" else "extract"]


def test_support_reporting_does_not_pollute_json_stdout(capsys):
    require_training_support(rows("a", "b"), ["a", "b"])
    print(json.dumps({"identity": "fixture"}))
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"identity": "fixture"}
    assert json.loads(captured.err)["training_support"]["counts"] == {"a": 1, "b": 1}


def test_cv_cannot_shrink_after_protected_group_exclusion(monkeypatch):
    from ml.agrivision_ml import cross_validation as cv
    values = [{"path": str(i), "sha256": str(i), "group": group, "label": label, "split": split}
        for i, (group, label, split) in enumerate([("a", "a", "train"),
            ("b", "b", "train"), ("b", "b", "test")])]
    monkeypatch.setattr(cv, "grouped_indices", forbidden)
    with pytest.raises(TrainingSupportError) as caught:
        cv.make_folds(values, expected_labels=["a", "b"])
    assert caught.value.report["expected"] == ["a", "b"]
    assert caught.value.report["missing"] == ["b"]


def test_cv_prepare_requires_frozen_config_before_output(tmp_path):
    from ml.agrivision_ml import cross_validation as cv
    with pytest.raises(ValueError, match="Frozen labels_file"):
        cv.prepare(tmp_path / "unused", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cv_replay_checks_actual_train_before_folders_or_process(tmp_path, monkeypatch):
    from ml.agrivision_ml import cross_validation as cv
    config = tmp_path / "labels.json"
    config.write_text(json.dumps({"labels": {"a": "A", "b": "B"}}))
    manifest = tmp_path / "fold.csv"
    values = rows("a") + [{"split": "val", "label": "b"}]
    with manifest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['label', 'split', 'group', 'sha256'])
        writer.writeheader()
        writer.writerows({**row, 'group': str(i), 'sha256': str(i)} for i, row in enumerate(values))
    plan = {"identity": {"labels": ["a", "b"], "labels_sha256": cv.digest(config)},
        "folds": [{"fold": 1, "manifest": manifest.name, "sha256": cv.digest(manifest)}]}
    monkeypatch.setattr(cv.subprocess, "run", forbidden)
    with pytest.raises(TrainingSupportError):
        cv.run(SimpleNamespace(output=tmp_path, architectures=["swin_t"], labels=config), plan)
    assert not (tmp_path / "swin_t").exists()


def test_organ_preflight_counts_train_only(tmp_path):
    from scripts import train_organ_head as organ
    manifest = tmp_path / "organ.csv"
    with manifest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['label', 'split'])
        writer.writeheader()
        writer.writerows(rows("leaf") + [{"label": label, "split": "val"} for label in organ.LABELS[1:]])
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"inputs": {}, "manifest": manifest.name,
        "manifest_sha256": organ.digest(manifest), "expected_counts": {"train": 1, "val": 2}, "labels": organ.LABELS}))
    with pytest.raises(TrainingSupportError):
        organ.preflight(tmp_path, config)


def test_organ_fit_rejects_before_scaler_fit(monkeypatch):
    from scripts import train_organ_head as organ
    from sklearn.preprocessing import StandardScaler
    monkeypatch.setattr(StandardScaler, 'fit', forbidden)
    with pytest.raises(TrainingSupportError):
        organ.fit_linear(np.zeros((3, 2)), rows('leaf') +
            [{"label": label, "split": "val"} for label in organ.LABELS[1:]], [1.0])


def test_raw_source_rejects_before_source_or_cache_read(tmp_path, monkeypatch):
    from scripts import fit_raw_backbone_head as raw, cache_public_backbone as producer
    monkeypatch.setattr(raw, 'load', lambda *args: {"labels": ["a", "b"], "sources": "absent.csv"})
    monkeypatch.setattr(producer, 'rows_for_config', lambda *args: rows('a'))
    with pytest.raises(TrainingSupportError):
        raw.source_rows(tmp_path, {"producer_config": "fixture.json", "source_plan": {"labels": ["a", "b"]}})


def test_raw_cached_fit_rejects_before_any_fit(monkeypatch):
    from scripts import fit_raw_backbone_head as raw
    from sklearn.linear_model import LogisticRegression
    monkeypatch.setattr(LogisticRegression, 'fit', forbidden)
    with pytest.raises(TrainingSupportError):
        raw.fit_candidates({"labels": ["a", "b"]}, rows('a', 'b'),
            {'train_y': np.array([0, 0])}, c_values=[1], max_iter=2, tol=.01, seed=1, deadline=1)


def test_direct_support_dependency_is_snapshotted(tmp_path):
    from ml.agrivision_ml import controlled_experiment as controlled
    from scripts import fit_raw_backbone_head as raw
    root = Path(__file__).resolve().parents[2]
    dependency = 'ml/agrivision_ml/training_support.py'
    assert dependency in controlled.CODE and dependency in raw.CODE
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in controlled.CODE}
    archive = tmp_path / 'source.zip'
    controlled.write_source_snapshot(archive, root, hashes)
    controlled.verify_source_snapshot(archive, hashes)
    wrong = dict(hashes, **{dependency: '0' * 64})
    with pytest.raises(controlled.ExperimentRejected):
        controlled.verify_source_snapshot(archive, wrong)


def test_cv_in_memory_caller_must_supply_frozen_coordinates():
    from ml.agrivision_ml import cross_validation as cv
    with pytest.raises(ValueError, match="Frozen expected_labels"):
        cv.make_folds(rows("a"))


def test_teacher_approval_is_not_bypassed_by_support_check(tmp_path, monkeypatch):
    from ml.agrivision_ml import teacher_features as teacher
    config, approval = tmp_path / 'config.json', tmp_path / 'approval.json'
    config.write_text('{}'); approval.write_text('{}')
    monkeypatch.setattr(teacher, 'identity', lambda *args: {})
    def reject(*args):
        raise ValueError('approval rejected')
    monkeypatch.setattr(teacher, 'require_approval', reject)
    monkeypatch.setattr(teacher, 'rows_for_plan', forbidden)
    monkeypatch.setattr(sys, 'argv', ['teacher', '--config', str(config), '--phase', 'extract',
        '--execute', '--approval', str(approval)])
    with pytest.raises(ValueError, match='approval rejected'):
        teacher.main()
