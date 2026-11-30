"""Configurable TRAIN/VAL-only carrot development; never runs final evaluation.

plan is read-only. preflight discards its TRAIN-only model; lock binds that
probe and all inputs; train consumes the lock once and always exports a
development_only bundle. The historical training scripts remain unchanged.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LOSSES = ("loss_objectness", "loss_rpn_box_reg", "loss_classifier", "loss_box_reg")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value, *, exclusive=False):
    with Path(path).open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def project_path(value, root=ROOT):
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path escapes project: " + str(value))
    return path


def load_plan(recipe_path, *, root=ROOT):
    """Read metadata and input hashes, never decode/forward a final image."""
    root = Path(root).resolve()
    recipe_path = project_path(recipe_path, root)
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if recipe.get("schema_version") != 1 or recipe.get("development_only") is not True:
        raise ValueError("A versioned development-only recipe is required")
    if recipe.get("architecture") != "fasterrcnn_resnet50_fpn_v2" or (recipe.get("min_size"), recipe.get("max_size")) != (960, 1280):
        raise ValueError("This control reuses the fixed historical ResNet 960/1280 factory")
    if recipe.get("data_root") != "data" or recipe.get("pretrained") != "artifacts/pretrained/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth":
        raise ValueError("Data root and pretrained location must match the reused historical factory")
    if not isinstance(recipe.get("experiment_id"), str) or not recipe["experiment_id"].strip():
        raise ValueError("experiment_id is required")
    steps = recipe["lr_steps"]
    if (not steps or steps != sorted(set(steps)) or any(type(x) is not int or x < 1 for x in steps)
            or not (max(steps) < recipe["min_epochs"] <= recipe["max_epochs"])):
        raise ValueError("All LR drops must precede the earliest allowed stopping epoch")
    for name in ("batch_size", "patience", "torch_threads", "preflight_batches", "min_epochs", "max_epochs"):
        if type(recipe[name]) is not int or recipe[name] < 1:
            raise ValueError("Invalid positive integer: " + name)
    if recipe["preflight_batches"] < 2:
        raise ValueError("Preflight needs warm-up and measured batches")
    for name in ("learning_rate", "lr_gamma", "warmup_start_factor", "momentum", "weight_decay"):
        if not isinstance(recipe[name], (int, float)) or not math.isfinite(recipe[name]) or recipe[name] < 0:
            raise ValueError("Invalid finite optimizer value: " + name)
    if not 0 < recipe["lr_gamma"] < 1 or not 0 < recipe["warmup_start_factor"] <= 1 or recipe["learning_rate"] <= 0:
        raise ValueError("Invalid learning rate, decay or warm-up")
    inputs = {}
    for key in ("manifest", "validation_coco", "pretrained"):
        path = project_path(recipe[key], root)
        actual = sha(path)
        if actual != recipe[key + "_sha256"]:
            raise ValueError("Input SHA changed: " + key)
        inputs[key] = {"path": path.relative_to(root).as_posix(), "sha256": actual}
    rows = json.loads(project_path(recipe["manifest"], root).read_text(encoding="utf-8"))
    selected = {split: [row for row in rows if row["split"] == split] for split in ("train", "val")}
    if any(row["split"] not in {"train", "val", "test"} for row in rows) or not all(selected.values()):
        raise ValueError("Expected nonempty TRAIN/VAL and known splits")
    data_root = project_path(recipe["data_root"], root)
    seen = {"id": {}, "group_id": {}, "sha256": {}, "path": {}}
    for split, subset in selected.items():
        for row in subset:
            path = (data_root / row["path"]).resolve()
            if not path.is_relative_to(data_root):
                raise ValueError("Frame escapes data_root")
            if row["date"] != recipe["split_dates"][split]:
                raise ValueError("Fixed source date changed")
            for key, identities in seen.items():
                value = row[key]
                if not value or (value in identities and identities[value] != split):
                    raise ValueError("Missing or cross-split identity: " + key)
                if key == "id" and value in identities:
                    raise ValueError("Duplicate image id")
                identities[value] = split
    # Metadata-only isolation check: never open or forward these final images.
    for row in rows:
        if row["split"] == "test" and any(row.get(key) in identities for key, identities in seen.items()):
            raise ValueError("Final-source identity overlaps the development pool")
    validation = json.loads(project_path(recipe["validation_coco"], root).read_text(encoding="utf-8"))
    if {row["id"] for row in selected["val"]} != {row["id"] for row in validation["images"]}:
        raise ValueError("Validation COCO image identity differs from manifest")
    source_files = [Path(__file__), HERE / "train_optima_resnet_detector.py", HERE / "detection_metrics.py"]
    plan = {"recipe": recipe, "recipe_sha256": sha(recipe_path), "inputs": inputs,
            "source_sha256": {p.name: sha(p) for p in source_files},
            "frames": {split: len(subset) for split, subset in selected.items()},
            "groups": {split: len({row["group_id"] for row in subset}) for split, subset in selected.items()},
            "final_frames_excluded": sum(row["split"] == "test" for row in rows),
            "development_only": True, "final_evaluation_available": False}
    return plan, selected


def output_path(value, *, root=ROOT):
    root = Path(root).resolve()
    path = project_path(value, root)
    base = root / "artifacts/experiments/carrot-disease"
    if path == base or not path.is_relative_to(base):
        raise ValueError("Output must be a new carrot-disease experiment directory")
    return path


def archive_name_used(output, *, root=ROOT):
    archive = Path(root) / "artifacts/history.zip"
    if not archive.exists():
        return False
    prefix = output.relative_to(Path(root).resolve()).as_posix() + "/"
    with zipfile.ZipFile(archive) as stream:
        return any(name.startswith(prefix) for name in stream.namelist())


def prepare_stage(output, plan, stage, *, root=ROOT):
    """Allow only the same preflight -> lock -> train state; never resume a run."""
    digest = fingerprint(plan)
    if archive_name_used(output, root=root):
        raise ValueError("Experiment name already exists in historical archive")
    if stage == "preflight":
        if output.exists():
            raise FileExistsError("Preflight refuses an existing output")
        return digest
    required = {"preflight.json"} if stage == "lock" else {"preflight.json", "lock.json"}
    if not output.is_dir() or {p.name for p in output.iterdir()} != required:
        raise FileExistsError("Unexpected/existing output; use a new experiment directory")
    probe = json.loads((output / "preflight.json").read_text(encoding="utf-8"))
    if probe.get("plan_sha256") != digest or probe.get("passed") is not True:
        raise ValueError("Preflight identity changed or probe failed")
    if stage == "train":
        lock = json.loads((output / "lock.json").read_text(encoding="utf-8"))
        if lock.get("plan_sha256") != digest or lock.get("preflight_sha256") != sha(output / "preflight.json"):
            raise ValueError("Lock or inputs changed")
    return digest


def legacy_module():
    # Old scripts use a sibling import. Restore sys.path immediately after import.
    previous = list(sys.path)
    try:
        sys.path.insert(0, str(HERE))
        spec = importlib.util.spec_from_file_location("_carrot_resnet_history", HERE / "train_optima_resnet_detector.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = previous


def verify_frames(rows, data_root):
    for row in rows:
        path = (data_root / row["path"]).resolve()
        if not path.is_relative_to(data_root) or sha(path) != row["sha256"]:
            raise ValueError("TRAIN/VAL frame identity changed: " + str(row["id"]))


def loss_values(losses):
    if set(losses) != set(LOSSES):
        raise ValueError("Unexpected detector loss stages")
    values = {key: float(value.detach()) if hasattr(value, "detach") else float(value) for key, value in losses.items()}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Nonfinite detector loss stage")
    return values


def should_stop(epoch, stale, recipe):
    return epoch >= recipe["min_epochs"] and stale >= recipe["patience"]


def validation_metrics(coco_path, predictions):
    """COCO uses original-coordinate area bins; absent bins are null, not zero."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(coco_path))
        results = [{"image_id": p["image_id"], "category_id": 1,
                    "bbox": [b[0], b[1], b[2]-b[0], b[3]-b[1]], "score": s}
                   for p in predictions for b, s in zip(p["boxes"], p["scores"], strict=True)]
        if results:
            dt = gt.loadRes(results)
        else:
            dt = COCO()
            dt.dataset = {"images": gt.dataset["images"], "categories": gt.dataset["categories"], "annotations": []}
            dt.createIndex()
        evaluation = COCOeval(gt, dt, "bbox")
        evaluation.params.imgIds = sorted(p["image_id"] for p in predictions)
        if set(evaluation.params.imgIds) != set(gt.getImgIds()):
            raise ValueError("Predictions must cover the full validation date exactly")
        if len(evaluation.params.imgIds) != len(set(evaluation.params.imgIds)):
            raise ValueError("Duplicate validation prediction image")
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    names = ("AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large")
    values = {name: None if value < 0 else float(value) for name, value in zip(names, evaluation.stats, strict=True)}
    counts = {"small": 0, "medium": 0, "large": 0}
    for annotation in gt.dataset["annotations"]:
        area = annotation["area"]
        counts["small" if area < 32**2 else "medium" if area < 96**2 else "large"] += 1
    return {**values, "area_ground_truth_counts": counts, "coco_max_dets": [1, 10, 100], "model_output_cap": 50}


def configure_runtime(recipe):
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("This development recipe requires CUDA; no CPU training fallback")
    random.seed(recipe["seed"])
    np.random.seed(recipe["seed"])
    torch.manual_seed(recipe["seed"])
    torch.cuda.manual_seed_all(recipe["seed"])
    torch.set_num_threads(recipe["torch_threads"])
    torch.cuda.reset_peak_memory_stats()
    return torch, torch.device("cuda")


def optimizer_for(model, recipe, torch):
    return torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=recipe["learning_rate"],
                           momentum=recipe["momentum"], weight_decay=recipe["weight_decay"])


def preflight(plan, rows, output, *, root=ROOT):
    digest = prepare_stage(output, plan, "preflight", root=root)
    recipe = plan["recipe"]
    torch, device = configure_runtime(recipe)
    verify_frames(rows["train"] + rows["val"], project_path(recipe["data_root"], root))
    legacy = legacy_module()
    model = legacy.model().to(device).train()
    optimizer = optimizer_for(model, recipe, torch)
    scaler = torch.amp.GradScaler("cuda")
    count = recipe["batch_size"] * recipe["preflight_batches"]
    loader = torch.utils.data.DataLoader(legacy.Frames(rows["train"][:count]), batch_size=recipe["batch_size"], collate_fn=legacy.collate)
    times, losses, image_ids = [], [], []
    for images, targets in loader:
        torch.cuda.synchronize()
        began = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            stages = model([image.to(device) for image in images], [{k:v.to(device) for k,v in target.items()} for target in targets])
            total = sum(stages.values())
        losses.append(loss_values(stages))
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - began)
        image_ids.extend(int(t["image_id"]) for t in targets)
    if len(times) < 2:
        raise ValueError("Insufficient TRAIN batches for preflight")
    median = statistics.median(times[1:])
    report = {"passed": True, "plan_sha256": digest, "train_image_ids": image_ids,
              "batch_seconds": times, "median_batch_seconds_after_warmup": median, "loss_stages": losses,
              "cuda_device": torch.cuda.get_device_name(), "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "cuda_total_bytes": torch.cuda.get_device_properties(0).total_memory,
              "train_only_max_epoch_seconds_estimate": median * math.ceil(len(rows["train"])/recipe["batch_size"]),
              "estimate_excludes_validation_and_io_variation": True, "torch_version": torch.__version__,
              "note": "Discarded TRAIN-only optimizer/model. No checkpoint, VAL or final image inference."}
    output.mkdir(parents=True, exist_ok=False)
    write(output / "preflight.json", report, exclusive=True)
    print(json.dumps(report), flush=True)


def train(plan, rows, output, *, root=ROOT):
    digest = prepare_stage(output, plan, "train", root=root)
    recipe = plan["recipe"]
    torch, device = configure_runtime(recipe)
    verify_frames(rows["train"] + rows["val"], project_path(recipe["data_root"], root))
    legacy = legacy_module()
    model = legacy.model().to(device)
    optimizer = optimizer_for(model, recipe, torch)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=recipe["lr_steps"], gamma=recipe["lr_gamma"])
    scaler = torch.amp.GradScaler("cuda")
    loader = torch.utils.data.DataLoader(legacy.Frames(rows["train"], True), batch_size=recipe["batch_size"], shuffle=True, collate_fn=legacy.collate)
    write(output / "training-started.json", {"plan_sha256": digest, "started_unix": time.time()}, exclusive=True)
    best, stale, history, began = -1., 0, [], time.time()
    for epoch in range(1, recipe["max_epochs"]+1):
        model.train()
        totals = dict.fromkeys(LOSSES, 0.)
        samples, first_lr, epoch_start = 0, None, time.time()
        for step, (images, targets) in enumerate(loader):
            if epoch == 1:
                factor = recipe["warmup_start_factor"] + (1-recipe["warmup_start_factor"])*(step+1)/len(loader)
                for group in optimizer.param_groups:
                    group["lr"] = recipe["learning_rate"] * factor
            actual_lr = optimizer.param_groups[0]["lr"]
            if first_lr is None:
                first_lr = actual_lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                stages = model([x.to(device) for x in images], [{k:v.to(device) for k,v in t.items()} for t in targets])
                total = sum(stages.values())
            for key, value in loss_values(stages).items():
                totals[key] += value * len(images)
            samples += len(images)
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        predictions = legacy.predict(model, rows["val"], device)
        metrics = validation_metrics(project_path(recipe["validation_coco"], root), predictions)
        means = {key: value/samples for key,value in totals.items()}
        record = {"epoch": epoch, "loss_stages": means, "mean_loss": sum(means.values()),
                  "learning_rate_first_step": first_lr, "learning_rate_last_step": actual_lr,
                  "next_epoch_learning_rate": optimizer.param_groups[0]["lr"], "seconds": time.time()-epoch_start,
                  "validation": metrics}
        history.append(record)
        write(output / "history.json", history)
        print(json.dumps(record), flush=True)
        if metrics["AP50"] is None or not math.isfinite(metrics["AP50"]):
            raise ValueError("Validation metric is undefined")
        if metrics["AP50"] > best:
            best, stale = metrics["AP50"], 0
            torch.save(model.state_dict(), output / "weights.pt")
            write(output / "best-validation-predictions.json", predictions)
            write(output / "selection.json", {"best_epoch": epoch, "validation": metrics, "plan_sha256": digest,
                                               "weights_sha256": sha(output / "weights.pt")})
        else:
            stale += 1
        if should_stop(epoch, stale, recipe):
            break
    predictions = json.loads((output / "best-validation-predictions.json").read_text(encoding="utf-8"))
    point = legacy.select_threshold(rows["val"], predictions)
    write(output / "validation-operating-point.json", point)
    metadata = {"task": "disease_detection", "crop": "carrot", "architecture": recipe["architecture"],
                "labels": ["carrot_alternaria_leaf_blight"], "label_names": {"carrot_alternaria_leaf_blight": "胡萝卜链格孢叶枯病"},
                "version": recipe["experiment_id"], "input_size": recipe["min_size"], "threshold": point["threshold"],
                "detector": {"min_size": 960, "max_size": 1280, "max_detections": 50, "nms_iou_threshold": .5,
                             "box_format": "normalized_xyxy", "normalization": "frozen_batch_norm"},
                "development_only": True, "development_ready": False, "validated": False, "field_verified": False,
                "plan_sha256": digest, "training_manifest_sha256": plan["inputs"]["manifest"]["sha256"],
                "weights_sha256": sha(output / "weights.pt"), "final_evaluated": False,
                "limitations": ["Single supported lesion foreground; no detection does not mean healthy.",
                                "Validation-only development result; no production promotion or new disease coverage."]}
    write(output / "metadata.json", metadata)
    write(output / "training-complete.json", {"epochs_run": len(history), "seconds": time.time()-began,
                                               "plan_sha256": digest, "weights_sha256": metadata["weights_sha256"],
                                               "metadata_sha256": sha(output / "metadata.json"), "final_evaluated": False,
                                               "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", default="configs/experiments/carrot-lr-earlystop.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", choices=("plan", "preflight", "lock", "train"), default="plan")
    args = parser.parse_args(argv)
    plan, rows = load_plan(args.recipe)
    output = output_path(args.output)
    if args.stage == "plan":
        print(json.dumps({**plan, "plan_sha256": fingerprint(plan), "output": str(output), "output_exists": output.exists()}), flush=True)
    elif args.stage == "preflight":
        preflight(plan, rows, output)
    elif args.stage == "lock":
        digest = prepare_stage(output, plan, "lock")
        write(output / "lock.json", {"plan_sha256": digest, "plan": plan, "preflight_sha256": sha(output / "preflight.json")}, exclusive=True)
        print(json.dumps({"locked": True, "output": str(output), "plan_sha256": digest}))
    else:
        train(plan, rows, output)


if __name__ == "__main__":
    main()
