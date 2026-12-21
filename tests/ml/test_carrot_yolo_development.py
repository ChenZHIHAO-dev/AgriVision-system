import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.carrot_disease import yolo_development as y


def rows():
    return [{"id": i, "path": f"images/{split}.png", "split": split,
             "sha256": str(i), "group_id": split, "width": 1280, "height": 960,
             "label": "carrot_alternaria_leaf_blight", "boxes_xyxy": [[100, 200, 300, 400]]}
            for i, split in enumerate(("train", "val", "test"), 1)]


def test_metadata_never_reads_pixels_and_final_path_rejected(tmp_path):
    assert y.validate_rows(rows(), tmp_path)["image_files_opened"] == 0
    with pytest.raises(ValueError, match="Final"):
        y.image_path(rows()[2], tmp_path)


@pytest.mark.parametrize("change", [
    {"path": "../outside.png"}, {"boxes_xyxy": [[-1, 0, 2, 3]]},
    {"boxes_xyxy": [[0, 0, float('nan'), 3]]}, {"boxes_xyxy": [[1, 1, 1, 2]]},
    {"boxes_xyxy": [[0, 0, 1281, 960]]}, {"label": "healthy"},
    {"width": 0}, {"split": "author-train"},
])
def test_manifest_rejects_bad_metadata_before_image_io(tmp_path, change):
    data = rows()
    data[0].update(change)
    with pytest.raises(ValueError):
        y.validate_rows(data, tmp_path)


@pytest.mark.parametrize("field", ["sha256", "group_id", "path", "id"])
def test_cross_split_duplicate_is_rejected(tmp_path, field):
    data = rows()
    data[2][field] = data[0][field]
    with pytest.raises(ValueError):
        y.validate_rows(data, tmp_path)


def test_exact_xyxy_to_normalized_xywh_roundtrip():
    row = rows()[0]
    cx, cy, w, h = y.normalized_xywh(row)[0]
    assert [(cx-w/2)*1280, (cy-h/2)*960, (cx+w/2)*1280, (cy+h/2)*960] == pytest.approx(row["boxes_xyxy"][0])


def test_dataset_adapter_does_not_infer_author_label_paths(tmp_path):
    class FakeBase:
        def __init__(self, img_path, **kwargs):
            self.im_files = self.get_img_files(img_path)
            self.labels = self.get_labels()

    data = rows()
    dataset_type = y.make_manifest_dataset(FakeBase, data, tmp_path, np)
    filelist = tmp_path / "train.txt"
    original = str(y.image_path(data[0], tmp_path))
    filelist.write_text(original + "\n", encoding="utf-8")
    dataset = dataset_type(filelist, manifest_split="train", cache=False)
    assert dataset.labels[0]["im_file"] == original
    assert dataset.labels[0]["shape"] == (960, 1280)
    assert dataset.labels[0]["cls"].tolist() == [[0.0]]
    assert dataset.labels[0]["bboxes"].shape == (1, 4)
    assert not Path(original).exists()  # adapter never opens original image
    filelist.write_text(str(y.image_path(data[1], tmp_path)), encoding="utf-8")
    with pytest.raises(ValueError, match="exact manifest"):
        dataset_type(filelist, manifest_split="train")


def test_selection_earliest_tie_and_minimum_budget_independent():
    selection = y.Selection()
    assert selection.update(1, .2)["save_best"]
    for epoch in range(2, 12):
        assert selection.update(epoch, .2) == {"save_best": False, "stop": False}
    assert selection.update(12, .2) == {"save_best": False, "stop": True}
    assert selection.best_epoch == 1
    with pytest.raises(ValueError):
        selection.update(14, .3)


def test_validation_exact_coverage_empty_prediction_and_cap():
    predictions = [{"image_id": 2, "boxes": [], "scores": []}]
    assert y.assert_prediction_coverage(rows(), predictions) == predictions
    for bad in ([], predictions * 2, [{"image_id": 3, "boxes": [], "scores": []}]):
        with pytest.raises(ValueError):
            y.assert_prediction_coverage(rows(), bad)
    bad = copy.deepcopy(predictions)
    bad[0].update(boxes=[[1, 1, 2, 2]] * 101, scores=[.5] * 101)
    with pytest.raises(ValueError, match="cap"):
        y.assert_prediction_coverage(rows(), bad)


def test_default_cli_is_runtime_free_and_train_fails_closed(tmp_path):
    script = str(Path(y.__file__).resolve())
    result = subprocess.run([sys.executable, script], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["execution_ready"] is False
    code = ("import sys; from scripts.carrot_disease import yolo_development as y; "
            "y.main([]); assert 'torch' not in sys.modules; assert 'ultralytics' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    # Never exercise a real, possibly approved training recipe from a unit test.
    # An unregistered copy must stop before touching existing runs or the GPU.
    unapproved = tmp_path / y.RECIPE.name
    unapproved.write_text(json.dumps(y.load_json(y.RECIPE)), encoding="utf8")
    result = subprocess.run([sys.executable, script, "train", "--recipe", str(unapproved)],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "Training disabled" in result.stderr
    assert "identity-matched config" in result.stderr


def test_validator_selects_exact_coco_ap50_and_keeps_prediction_hash(tmp_path):
    class Validator:
        def get_stats(self):
            return {"fitness": .99, "metrics/mAP50(B)": .88}

        def __call__(self):
            return {k: round(v, 5) for k, v in self.get_stats().items()}

    recipe = y.load_json(y.RECIPE)
    _, validator_type = y.make_runtime_classes(object, object, Validator, rows(), recipe,
        tmp_path, lambda path, predictions, *, model_output_cap: {"AP50": .2, "AP50_95": .1, "model_output_cap": model_output_cap})
    validator = validator_type()
    validator.original_predictions = [{"image_id": 2, "boxes": [], "scores": []}]
    stats = validator.get_stats()
    assert stats["fitness"] == .2
    assert stats["metrics/mAP50(B)"] == .2
    assert validator.exact_coco_metrics["model_output_cap"] == 100
    metrics = json.loads((tmp_path / "val-001-metrics.json").read_text())
    assert metrics["predictions_sha256"] == y.sha256(tmp_path / "val-001-predictions.json")


def test_base_validator_rounding_does_not_change_coco_fitness(tmp_path):
    class Validator:
        def __call__(self):
            return {"fitness": .12346}

    _, validator_type = y.make_runtime_classes(object, object, Validator, rows(),
        y.load_json(y.RECIPE), tmp_path, None)
    validator = validator_type()
    validator.exact_coco_metrics = {"AP50": .123456789, "AP50_95": .0987654321}
    assert validator()["fitness"] == .123456789
