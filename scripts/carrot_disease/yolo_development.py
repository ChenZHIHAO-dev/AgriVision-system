"""Reviewable fixed-manifest YOLO preparation. Default plan never imports a ML runtime.

The train entry requires an independently signed implementation closure and invokes
the external hard-timeout supervisor. Plan/preflight never load a ML runtime.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RECIPE = ROOT / "configs/experiments/carrot-yolo-20261206-bf16-resume1.json"
PROPOSAL = ROOT / "docs/local/r07-2026-12-06/yolo-method-proposal.json"
FLAGS = {"development_only": True, "validated": False, "field_verified": False,
         "development_ready": False, "internal_acceptance_passed": False}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rooted_path(root, value):
    path = (Path(root) / value).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Path escapes declared root")
    return path


def image_path(row, data_root):
    if row["split"] not in ("train", "val"):
        raise ValueError("Final image access prohibited")
    return rooted_path(data_root, row["path"])


def validate_rows(rows, data_root, counts=None):
    """Metadata only, including final identities; never opens an image file."""
    if counts is not None and Counter(r["split"] for r in rows) != Counter(counts):
        raise ValueError("Fixed split identity changed")
    seen_ids, seen_paths, hashes, groups = set(), set(), {}, {}
    for row in rows:
        split = row["split"]
        if split not in ("train", "val", "test"):
            raise ValueError("Unknown split")
        if row["id"] in seen_ids or row["path"] in seen_paths:
            raise ValueError("Duplicate image identity")
        seen_ids.add(row["id"])
        seen_paths.add(row["path"])
        rooted_path(data_root, row["path"])
        for mapping, key in ((hashes, row["sha256"]), (groups, row["group_id"])):
            if key in mapping and mapping[key] != split:
                raise ValueError("SHA/group overlap across splits")
            mapping[key] = split
        if row["label"] != "carrot_alternaria_leaf_blight":
            raise ValueError("Class contract changed")
        width, height = row["width"], row["height"]
        if not all(isinstance(v, int) and v > 0 for v in (width, height)):
            raise ValueError("Invalid dimensions")
        for box in row["boxes_xyxy"]:
            if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
                raise ValueError("Invalid box values")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("Invalid box bounds")
    return {"counts": dict(Counter(r["split"] for r in rows)),
            "image_files_opened": 0, "final_pixels_read": 0,
            "capture_independence": "Unverified beyond declared group_id and byte SHA"}


def normalized_xywh(row):
    width, height = row["width"], row["height"]
    return [[(x1+x2)/(2*width), (y1+y2)/(2*height),
             (x2-x1)/width, (y2-y1)/height]
            for x1, y1, x2, y2 in row["boxes_xyxy"]]


def make_manifest_dataset(base_class, rows, data_root, numpy):
    """Inject the pinned YOLODataset only after runtime approval; testable with fakes.

    Override enumeration as well as labels, so no author label tree or .cache file
    is read/written. Base dataset applies its ordinary letterbox/online transforms.
    """
    mapping = {str(image_path(r, data_root)): r for r in rows if r["split"] in ("train", "val")}

    class ManifestDataset(base_class):
        def __init__(self, *args, manifest_split, **kwargs):
            if manifest_split not in ("train", "val"):
                raise ValueError("Dataset may only use train/val")
            self.manifest_split = manifest_split
            if kwargs.get("cache"):
                raise ValueError("Image caches forbidden")
            super().__init__(*args, **kwargs)

        def get_img_files(self, img_path):
            # img_path must be a small absolute-path filelist, never a folder.
            path = Path(img_path)
            if not path.is_file() or path.suffix != ".txt":
                raise ValueError("Expected explicit development path filelist")
            files = [str(Path(p).resolve()) for p in path.read_text(encoding="utf-8").splitlines() if p]
            expected = {p for p, r in mapping.items() if r["split"] == self.manifest_split}
            if len(files) != len(set(files)) or set(files) != expected:
                raise ValueError("Path filelist differs from exact manifest split")
            return files

        def get_labels(self):
            labels = []
            for file in self.im_files:
                row = mapping[str(Path(file).resolve())]
                if row["split"] != self.manifest_split:
                    raise ValueError("Split mismatch")
                labels.append({"im_file": file, "shape": (row["height"], row["width"]),
                               "cls": numpy.zeros((len(row["boxes_xyxy"]), 1), dtype=numpy.float32),
                               "bboxes": numpy.asarray(normalized_xywh(row), dtype=numpy.float32).reshape(-1, 4),
                               "segments": [], "keypoints": None, "normalized": True,
                               "bbox_format": "xywh"})
            return labels

        def load_image(self, i, rect_mode=True):
            if self.npy_files[i].exists():
                raise ValueError("Refuse unapproved image sidecar cache")
            return super().load_image(i, rect_mode)

    return ManifestDataset


def assert_prediction_coverage(rows, predictions):
    ids = [p["image_id"] for p in predictions]
    expected = {r["id"] for r in rows if r["split"] == "val"}
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("Validation predictions must cover exact original val IDs once")
    for pred in predictions:
        if len(pred["scores"]) != len(pred["boxes"]) or len(pred["boxes"]) > 100:
            raise ValueError("Prediction score/box cap mismatch")
        if any(not math.isfinite(float(s)) or not .001 <= s <= 1 for s in pred["scores"]):
            raise ValueError("Invalid confidence")
        if any(len(b) != 4 or not all(math.isfinite(float(v)) for v in b)
               or b[2] <= b[0] or b[3] <= b[1] for b in pred["boxes"]):
            raise ValueError("Invalid predicted box")
    return sorted(predictions, key=lambda p: p["image_id"])


def make_runtime_classes(dataset_type, trainer_base, validator_base, rows, recipe, output,
                         coco_metrics):
    """Pinned 8.3.236 integration factory; imports/construction left to approved worker.

    This preparation has NOT run these classes against Ultralytics. Worker must
    enforce offline import, no optional integrations, timeout and source hashes.
    """
    from copy import copy
    root = ROOT
    by_path = {str(image_path(r, root / recipe["data_root"])): r
               for r in rows if r["split"] in ("train", "val")}
    output = Path(output)

    def dataset(args, path, mode, batch, data):
        return dataset_type(img_path=path, manifest_split=mode,
                            imgsz=recipe["train"]["imgsz"] if mode == "train" else 1280,
                            batch_size=batch, augment=mode == "train", hyp=args,
                            rect=mode == "val", cache=False, single_cls=False,
                            stride=32, pad=0.0, data=data, task="detect")

    class ManifestValidator(validator_base):
        def __call__(self, *args, **kwargs):
            stats = super().__call__(*args, **kwargs)
            # BaseValidator rounds training metrics to5 decimal places on return.
            # Restore exact COCO values AFTER that return, before trainer selects.
            stats["fitness"] = self.exact_coco_metrics["AP50"]
            stats["metrics/mAP50(B)"] = self.exact_coco_metrics["AP50"]
            stats["metrics/mAP50-95(B)"] = self.exact_coco_metrics["AP50_95"]
            return stats

        def build_dataset(self, img_path, mode="val", batch=None):
            if mode != "val":
                raise ValueError("Only fixed validation permitted")
            return dataset(self.args, img_path, "val", batch or 1, self.data)

        def init_metrics(self, model):
            super().init_metrics(model)
            self.original_predictions = []

        def update_metrics(self, preds, batch):
            if tuple(batch["img"].shape) != (1, 3, 960, 1280):
                raise ValueError("Validation preprocessing differs from native1280x960")
            for si, pred in enumerate(preds):
                path = str(Path(batch["im_file"][si]).resolve())
                row = by_path[path]
                if row["split"] != "val" or tuple(batch["ori_shape"][si]) != (960, 1280):
                    raise ValueError("Non-validation/native frame reached validator")
                ratio, pad = batch["ratio_pad"][si]
                if tuple(ratio) != (1.0, 1.0) or tuple(pad) != (0, 0):
                    raise ValueError("Validation must have identity scale and zero padding")
                native = self.scale_preds(pred, self._prepare_batch(si, batch))
                if any(int(c) != 0 for c in native["cls"].tolist()):
                    raise ValueError("Class mapping mismatch")
                self.original_predictions.append({"image_id": row["id"],
                    "boxes": native["bboxes"].cpu().tolist(),
                    "scores": native["conf"].cpu().tolist(),
                    "labels": [1] * len(native["conf"])})
            super().update_metrics(preds, batch)

        def get_stats(self):
            stats = super().get_stats()
            predictions = assert_prediction_coverage(rows, self.original_predictions)
            metrics = coco_metrics(root / recipe["manifest"].replace("manifest.json", "coco-val.json"), predictions)
            metrics["model_output_cap"] = 100  # historical helper has hardcoded50 metadata
            metrics["images_at_output_cap"] = sum(len(p["boxes"]) == 100 for p in predictions)
            iteration = getattr(self, "validation_iteration", 0) + 1
            self.validation_iteration = iteration
            prediction_file = output / f"val-{iteration:03d}-predictions.json"
            with prediction_file.open("x", encoding="utf-8") as f:
                json.dump(predictions, f, allow_nan=False)
            with (output / f"val-{iteration:03d}-metrics.json").open("x", encoding="utf-8") as f:
                json.dump({**metrics, "predictions_sha256": sha256(prediction_file)}, f, allow_nan=False)
            self.exact_coco_metrics = metrics
            # BaseTrainer.validate pops fitness for checkpoint selection.
            stats["fitness"] = metrics["AP50"]
            stats["metrics/mAP50(B)"] = metrics["AP50"]
            stats["metrics/mAP50-95(B)"] = metrics["AP50_95"]
            return stats

    class ManifestTrainer(trainer_base):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            # BaseTrainer normally uses double train batch for validation.
            return super().get_dataloader(dataset_path, 1 if mode == "val" else batch_size,
                                          rank, mode)

        def build_dataset(self, img_path, mode="train", batch=None):
            if mode not in ("train", "val"):
                raise ValueError("Only development datasets permitted")
            return dataset(self.args, img_path, mode, batch or 1, self.data)

        def get_validator(self):
            self.loss_names = ("box_loss", "cls_loss", "dfl_loss")
            args = copy(self.args)
            for key in ("imgsz", "conf", "iou", "max_det", "half", "augment", "rect"):
                setattr(args, key, recipe["validation"][key])
            args.batch = 1
            args.save_json = False
            return ManifestValidator(self.test_loader, save_dir=self.save_dir, args=args,
                                     _callbacks=self.callbacks)

        def final_eval(self):
            # Native final_eval strips/revalidates checkpoints and could select a
            # different route. Approved worker separately replays exact best val.
            return None

    return ManifestTrainer, ManifestValidator


class Selection:
    """COCO AP50, earliest ties; minimum applies only to patience, never wall cap."""
    def __init__(self, minimum=12, patience=8):
        self.minimum, self.patience = minimum, patience
        self.best, self.best_epoch, self.last_epoch = -1.0, 0, 0

    def update(self, completed_epoch, ap50):
        if completed_epoch != self.last_epoch + 1 or not math.isfinite(ap50) or not 0 <= ap50 <= 1:
            raise ValueError("Invalid epoch or AP50")
        self.last_epoch = completed_epoch
        improved = ap50 > self.best
        if improved:
            self.best, self.best_epoch = ap50, completed_epoch
        return {"save_best": improved, "stop": completed_epoch >= self.minimum
                and completed_epoch - self.best_epoch >= self.patience}


def metadata_preflight(recipe, root=ROOT):
    """Checks only JSON, source files, package metadata and archive directory."""
    root = Path(root)
    manifest = rooted_path(root, recipe["manifest"])
    if sha256(manifest) != recipe["manifest_sha256"]:
        raise ValueError("Manifest SHA changed")
    rows = load_json(manifest)
    report = validate_rows(rows, rooted_path(root, recipe["data_root"]), recipe["counts"])
    coco = manifest.parent / "coco-val.json"
    if sha256(coco) != recipe["validation"]["coco_sha256"]:
        raise ValueError("COCO validation SHA changed")
    output = rooted_path(root, recipe["run_dir"])
    if output.exists():
        raise ValueError("Refuse existing experiment output")
    archive = root / "artifacts/history.zip"
    if not archive.is_file():
        raise ValueError("History archive unavailable")
    with zipfile.ZipFile(archive) as z:
        hits = [name for name in z.namelist() if recipe["experiment_id"] in name]
    if hits:
        raise ValueError("Experiment identity already in historical archive")
    packages = {}
    for name in ("torch", "torchvision", "numpy", "ultralytics", "opencv-python-headless", "psutil", "polars", "ultralytics-thop"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {**report, "flags": FLAGS, "python": platform.python_version(),
            "packages_metadata_only": packages, "manifest_sha256": sha256(manifest),
            "coco_val_sha256": sha256(coco), "source_sha256": sha256(__file__),
            "history_collisions": hits, "runtime_imported": False,
            "execution_ready": False, "pending": ["independent judgment", "isolated runtime integration",
            "approved fixed weight SHA", "resource gate", "offline timeout-supervised worker"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("plan", "preflight", "train"), default="plan")
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    args = parser.parse_args(argv)
    recipe = load_json(args.recipe)
    if args.stage == "plan":
        result = {"recipe": recipe, "source_sha256": sha256(__file__), "flags": FLAGS,
                  "execution_ready": False, "side_effects": "none; recipe/source text only"}
    elif args.stage == "preflight":
        result = metadata_preflight(recipe)
    else:
        from scripts.carrot_disease import yolo_worker
        try:
            yolo_worker.configure_recipe(args.recipe)
            yolo_worker.check_closure(recipe)
        except (OSError, ValueError, KeyError) as exc:
            parser.error("Training disabled: independent implementation closure not satisfied: " + str(exc))
        return yolo_worker.supervise()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
