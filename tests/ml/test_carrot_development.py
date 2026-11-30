"""Protect final-source isolation, experiment identity and diagnostic metric meaning."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts.carrot_disease import develop_optima as development


@pytest.fixture
def workspace(tmp_path):
    recipe = json.loads((development.ROOT / "configs/experiments/carrot-lr-earlystop.json").read_text(encoding="utf-8"))
    rows = [
        {"id": 1, "path": "train.jpg", "sha256": "train-bytes", "split": "train", "date": recipe["split_dates"]["train"], "group_id": "train-leaf"},
        {"id": 2, "path": "val.jpg", "sha256": "val-bytes", "split": "val", "date": recipe["split_dates"]["val"], "group_id": "val-leaf"},
        {"id": 3, "path": "never-created-final-image.jpg", "sha256": "final-bytes", "split": "test", "date": "2021-09-02", "group_id": "final-leaf"},
    ]
    values = {"manifest": rows, "validation_coco": {"images": [{"id": 2}], "annotations": []}, "pretrained": "fake cached weight identity"}
    for key, value in values.items():
        path = tmp_path / recipe[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        recipe[key + "_sha256"] = development.sha(path)
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe), encoding="utf-8")
    return tmp_path, path, recipe, rows


def save_recipe(path, recipe):
    path.write_text(json.dumps(recipe), encoding="utf-8")


def test_plan_reads_only_manifests_and_does_not_require_final_or_development_images(workspace):
    root, path, recipe, _ = workspace
    before = set(root.rglob("*"))
    plan, rows = development.load_plan(path, root=root)
    assert plan["frames"] == {"train": 1, "val": 1}
    assert plan["final_frames_excluded"] == 1
    assert set(rows) == {"train", "val"}
    assert plan["final_evaluation_available"] is False
    assert set(root.rglob("*")) == before
    assert not (root / "data/never-created-final-image.jpg").exists()


def test_input_hash_drift_is_rejected_before_training(workspace):
    root, path, recipe, _ = workspace
    (root / recipe["manifest"]).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Input SHA changed: manifest"):
        development.load_plan(path, root=root)


@pytest.mark.parametrize("identity", ["group_id", "sha256", "path"])
def test_same_leaf_or_bytes_or_path_cannot_cross_train_validation(workspace, identity):
    root, path, recipe, rows = workspace
    rows[1][identity] = rows[0][identity]
    manifest = root / recipe["manifest"]
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    recipe["manifest_sha256"] = development.sha(manifest)
    save_recipe(path, recipe)
    with pytest.raises(ValueError, match="cross-split identity"):
        development.load_plan(path, root=root)


def test_recipe_must_allow_scheduled_lr_to_be_used_before_early_stopping(workspace):
    root, path, recipe, _ = workspace
    recipe["min_epochs"] = recipe["lr_steps"][-1]
    save_recipe(path, recipe)
    with pytest.raises(ValueError, match="LR drops must precede"):
        development.load_plan(path, root=root)


@pytest.mark.parametrize("identity", ["id", "group_id", "sha256", "path"])
def test_final_metadata_identity_cannot_leak_into_the_development_pool(workspace, identity):
    root, path, recipe, rows = workspace
    rows[2][identity] = rows[0][identity]
    manifest = root / recipe["manifest"]
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    recipe["manifest_sha256"] = development.sha(manifest)
    save_recipe(path, recipe)
    with pytest.raises(ValueError, match="Final-source identity overlaps"):
        development.load_plan(path, root=root)


def test_development_source_paths_cannot_escape_the_declared_data_root(workspace):
    root, path, recipe, rows = workspace
    rows[0]["path"] = "../outside.jpg"
    manifest = root / recipe["manifest"]
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    recipe["manifest_sha256"] = development.sha(manifest)
    save_recipe(path, recipe)
    with pytest.raises(ValueError, match="escapes data_root"):
        development.load_plan(path, root=root)


def test_only_the_same_verified_probe_can_be_locked_and_a_started_run_cannot_restart(workspace):
    root, path, _, _ = workspace
    plan, _ = development.load_plan(path, root=root)
    output = development.output_path("artifacts/experiments/carrot-disease/unit-development", root=root)
    digest = development.prepare_stage(output, plan, "preflight", root=root)
    output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        development.prepare_stage(output, plan, "preflight", root=root)
    probe = output / "preflight.json"
    development.write(probe, {"passed": True, "plan_sha256": digest})
    assert development.prepare_stage(output, plan, "lock", root=root) == digest
    development.write(output / "lock.json", {"plan_sha256": digest, "preflight_sha256": development.sha(probe)})
    assert development.prepare_stage(output, plan, "train", root=root) == digest
    development.write(output / "training-started.json", {"plan_sha256": digest})
    with pytest.raises(FileExistsError):
        development.prepare_stage(output, plan, "train", root=root)


def test_changed_recipe_cannot_reuse_an_existing_probe(workspace):
    root, path, _, _ = workspace
    plan, _ = development.load_plan(path, root=root)
    output = development.output_path("artifacts/experiments/carrot-disease/unit-development", root=root)
    output.mkdir(parents=True)
    development.write(output / "preflight.json", {"passed": True, "plan_sha256": development.fingerprint(plan)})
    changed = deepcopy(plan)
    changed["recipe"]["seed"] += 1
    with pytest.raises(ValueError, match="Preflight identity changed"):
        development.prepare_stage(output, changed, "lock", root=root)


def test_early_stop_waits_for_minimum_budget_and_all_loss_stages_must_be_finite():
    recipe = {"min_epochs": 12, "patience": 5}
    assert not development.should_stop(11, 10, recipe)
    assert development.should_stop(12, 5, recipe)
    assert not development.should_stop(12, 4, recipe)
    stages = {key: .25 for key in development.LOSSES}
    assert sum(development.loss_values(stages).values()) == 1.
    stages["loss_objectness"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        development.loss_values(stages)


def test_final_is_not_an_available_cli_stage():
    with pytest.raises(SystemExit) as error:
        development.main(["--stage", "final", "--output", "anything"])
    assert error.value.code == 2


def test_coco_size_metrics_measure_original_box_areas_and_leave_empty_bins_undefined(tmp_path):
    pytest.importorskip("pycocotools")
    gt = {"info": {}, "images": [{"id": 1, "width": 200, "height": 200}],
          "categories": [{"id": 1, "name": "carrot_alternaria_leaf_blight"}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}]}
    path = tmp_path / "validation.json"
    path.write_text(json.dumps(gt), encoding="utf-8")
    predictions = [{"image_id": 1, "boxes": [[10, 10, 30, 30]], "scores": [.9]}]
    values = development.validation_metrics(path, predictions)
    assert values["AP50"] == pytest.approx(1.)
    assert values["AP_small"] == pytest.approx(1.)
    assert values["AP_medium"] is values["AP_large"] is None
    assert values["area_ground_truth_counts"] == {"small": 1, "medium": 0, "large": 0}
    with pytest.raises(ValueError, match="full validation date"):
        development.validation_metrics(path, [])
    empty = development.validation_metrics(path, [{"image_id": 1, "boxes": [], "scores": []}])
    assert empty["AP_small"] == 0.
