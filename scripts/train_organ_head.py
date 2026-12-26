"""Reviewed auxiliary organ head on frozen crop features; default is metadata-only."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
import os
import sys
from pathlib import Path
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ml.agrivision_ml.training_support import require_training_support, require_index_support

LABELS = ("leaf", "edible_organ", "whole_plant")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def inside(root, value):
    path = (Path(root) / value).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Path escapes workspace")
    return path


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def preflight(root, config_path):
    config = load(config_path)
    for name, expected in config["inputs"].items():
        if digest(inside(root, name)) != expected:
            raise ValueError("Pinned input changed: " + name)
    manifest = inside(root, config["manifest"])
    if digest(manifest) != config["manifest_sha256"]:
        raise ValueError("Organ manifest changed")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if Counter(row["split"] for row in rows) != config["expected_counts"]:
        raise ValueError("Fixed train/val count differs")
    require_training_support(rows, config["labels"], context="organ preflight train rows")
    if set(row["label"] for row in rows) != set(LABELS) or tuple(config["labels"]) != LABELS:
        raise ValueError("Organ labels differ")
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate identities in organ manifest")
    for field in ("group", "source_group"):
        train = {row[field] for row in rows if row["split"] == "train" and row[field]}
        val = {row[field] for row in rows if row["split"] == "val" and row[field]}
        if train & val:
            raise ValueError("Cross-split source/group relation")
    for row in rows:
        if row["auto_screened_pending_human"] != "true" or row["health_status"] != "not_assessed":
            raise ValueError("Pending source/health flags changed")
        if row["archive"]:
            inside(root, row["archive"])
            member = Path(row["member"])
            if member.is_absolute() or ".." in member.parts or "\\" in row["member"]:
                raise ValueError("Unsafe virtual ZIP member")
        else:
            inside(root, row["path"])
    dependency = "ml/agrivision_ml/training_support.py"
    if config["inputs"].get(dependency) != digest(ROOT / dependency):
        raise ValueError("Organ recipe must pin actual training-support dependency")
    parent = load(inside(root, config["parent_bundle"]) / "metadata.json")
    if (parent["task"] != "crop_identification" or parent["architecture"] != "dinov2_vitb14_reg4"
            or parent["labels"] != config["parent_crop_labels"] or parent["input_size"] != 224
            or parent.get("resize") != "letterbox" or "organ_head" in parent):
        raise ValueError("Parent crop architecture/labels/transform/head differs")
    if tuple(config["c_grid"]) != (0.1, 1.0, 10.0):
        raise ValueError("Fixed linear search differs")
    validate_feature_source(root, config)
    return config, rows, parent, digest(config_path)


def validate_feature_source(root, config):
    if config.get("feature_source") and config.get("base_feature_source"):
        raise ValueError("Choose either exact-cache fitting or appended-train extraction")
    appended = bool(config.get("base_feature_source"))
    source = config.get("feature_source") or config.get("base_feature_source")
    if source is None:
        return
    parent_weights = config["parent_bundle"].rstrip("/") + "/weights.pt"
    parent_metadata = config["parent_bundle"].rstrip("/") + "/metadata.json"
    if ((not appended and source["manifest_sha256"] != config["manifest_sha256"])
            or source["parent_weights_sha256"] != config["inputs"][parent_weights]
            or source["parent_metadata_sha256"] != config["inputs"][parent_metadata]):
        raise ValueError("Frozen feature manifest/parent model identity differs")
    snapshot = inside(root, source["recipe_snapshot"])
    if digest(snapshot) != source["recipe_snapshot_sha256"]:
        raise ValueError("Frozen extraction recipe snapshot changed")
    with zipfile.ZipFile(snapshot) as archive:
        original_config = archive.read("configs/experiments/organ-head.json")
        original_script = archive.read("scripts/train_organ_head.py")
    if (hashlib.sha256(original_config).hexdigest() != source["config_sha256"]
            or hashlib.sha256(original_script).hexdigest() != source["script_sha256"]):
        raise ValueError("Frozen extraction config/code identity differs")
    original = json.loads(original_config)
    if original["manifest_sha256"] != source["manifest_sha256"]:
        raise ValueError("Original frozen manifest identity differs")
    for field in (["manifest_sha256", "manifest"] if not appended else []) + ["parent_bundle", "parent_crop_labels", "labels", "batch_size",
                  "max_image_pixels", "max_image_bytes"]:
        if original[field] != config[field]:
            raise ValueError("Frozen extraction semantics differ: " + field)
    for name in [parent_weights, parent_metadata, "ml/agrivision_ml/model.py", "ml/agrivision_ml/augmentation.py",
                 "ml/agrivision_ml/preprocessing/images.py", "scripts/crop20_development.py"]:
        if original["inputs"][name] != config["inputs"][name]:
            raise ValueError("Frozen extraction dependency differs: " + name)
    feature_path = inside(root, source["features"] if appended else config["features"])
    if (digest(feature_path) != source["feature_sha256"]
            or digest(feature_path.with_suffix(".json")) != source["sidecar_sha256"]):
        raise ValueError("Frozen feature payload/sidecar bytes differ")
    if appended:
        base_manifest = inside(root, source["manifest"])
        if digest(base_manifest) != source["manifest_sha256"]:
            raise ValueError("Base manifest bytes changed")
        with base_manifest.open(encoding="utf-8-sig", newline="") as stream:
            base_rows = list(csv.DictReader(stream))
        with inside(root, config["manifest"]).open(encoding="utf-8-sig", newline="") as stream:
            full_rows = list(csv.DictReader(stream))
        with inside(root, config["replay_audit"]).open(encoding="utf-8-sig", newline="") as stream:
            allowed = {row["id"]: row["sha256"] for row in csv.DictReader(stream)
                       if row["proposed_replay_status"] == "eligible_for_review_only"}
        additional = full_rows[len(base_rows):]
        if (full_rows[:len(base_rows)] != base_rows or len(additional) != source["added_train_count"]
                or {row["id"]: row["sha256"] for row in additional} != allowed
                or any(row["split"] != "train" or row["original_source_role"] != "train" or row["label"] != "leaf"
                       for row in additional)):
            raise ValueError("Appended train rows or frozen base/val rows differ from approved replay")


def approve(root, path, config, config_hash, stage):
    approval = load(inside(root, path)) if path else {}
    scope = ("organ_head_feature_extraction" if stage == "features" else "organ_head_linear_fit"
             if stage == "fit" else "organ_head_shadow_reproduction_and_joint_evaluation")
    if (approval.get("decision") != "approved" or approval.get("scope") not in {scope, "organ_head_development_pipeline"}
            or approval.get("config_sha256") != config_hash
            or approval.get("script_sha256") != digest(Path(__file__))
            or approval.get("development_proxy_data_approved") is not True):
        raise ValueError("Independent exact stage/data/method approval is missing")
    if (stage in {"fit", "shadow"} and approval["scope"] != "organ_head_development_pipeline"
            and approval.get("feature_sha256") != digest(inside(root, config["features"]))):
        raise ValueError("Independent fit approval does not bind the extracted feature bytes")
    if stage == "shadow" and (approval.get("fixed_C_reproduction_allowed") is not True
                               or approval.get("source_result_sha256") != config["shadow"]["source_result_sha256"]):
        raise ValueError("Shadow export needs explicit fixed-C reproduction and original-result approval")


def tensor_identities(state):
    import torch

    return {name: dict(shape=list(value.shape), dtype=str(value.dtype), sha256=hashlib.sha256(
        value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
            for name, value in state.items()}


def features(root, config, rows, parent, config_hash, guard):
    import torch
    from PIL import Image
    from ml.agrivision_ml.gpu_queue import gpu_lease
    from ml.agrivision_ml.model import build_model, preprocessing
    from ml.agrivision_ml.preprocessing.images import decode_rgb
    from scripts.crop20_development import ZipDataset

    require_training_support(rows, config["labels"], context="organ fit before cache")
    torch.set_num_threads(config["cpu_threads"])
    target = inside(root, config["features"])
    if target.exists() or target.with_suffix(".json").exists():
        raise ValueError("Refusing existing organ feature cache")
    weights = inside(root, config["parent_bundle"]) / "weights.pt"
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    identities = tensor_identities(state)
    model = build_model(parent["architecture"], len(parent["labels"]), input_size=224).eval().requires_grad_(False)
    model.load_state_dict(state, strict=True)
    transform = preprocessing(224, resize="letterbox")
    reader = ZipDataset([], root=root)
    matrix = torch.empty((len(rows), 768), dtype=torch.float32)
    base_rows = 0
    if config.get("base_feature_source"):
        source = config["base_feature_source"]
        base = torch.load(inside(root, source["features"]), map_location="cpu", weights_only=True)
        base_rows = len(base["row_ids"])
        if (base["config_sha256"] != source["config_sha256"]
                or base["manifest_sha256"] != source["manifest_sha256"]
                or base["row_ids"] != [row["id"] for row in rows[:base_rows]]
                or base["features"].shape != (base_rows, 768) or base["features"].dtype != torch.float32
                or base["parent_tensors"] != identities or not torch.isfinite(base["features"]).all()):
            raise ValueError("Base feature rows/parent/shape/dtype identity differs")
        matrix[:base_rows] = base["features"]
    try:
        with gpu_lease(inside(root, ".cache/gpu-queue.lock"), "organ-routing/features", timeout=30,
                       receipt=inside(root, config["gpu_receipt"])):
            if not torch.cuda.is_available():
                raise RuntimeError("Approved CUDA extraction is unavailable")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            model.to("cuda")
            torch.cuda.reset_peak_memory_stats()
            for offset in range(base_rows, len(rows), config["batch_size"]):
                guard()
                batch = []
                for row in rows[offset:offset + config["batch_size"]]:
                    if not row["archive"] and inside(root, row["path"]).stat().st_size != int(row["bytes"]):
                        raise ValueError("Original image byte size changed")
                    content = reader.read_bytes(row)
                    if len(content) > config["max_image_bytes"]:
                        raise ValueError("Organ image exceeds approved byte guard")
                    with Image.open(BytesIO(content)) as raw:
                        if raw.width * raw.height > config["max_image_pixels"]:
                            raise ValueError("Organ image exceeds approved pixel guard")
                    with decode_rgb(content, review_formats=True) as image:
                        batch.append(transform(image))
                captured = []
                hook = model.head.register_forward_pre_hook(lambda _layer, inputs: captured.append(inputs[0]))
                try:
                    with torch.inference_mode():
                        logits = model(torch.stack(batch).to("cuda"))
                        if len(captured) != 1 or captured[0].shape != (len(batch), 768):
                            raise ValueError("Final crop input feature shape changed")
                        if not torch.allclose(logits, torch.nn.functional.linear(
                                captured[0], model.head.weight, model.head.bias), rtol=1e-4, atol=1e-5):
                            raise ValueError("Captured layer is not the final affine crop classifier")
                        matrix[offset:offset + len(batch)] = captured[0].float().cpu()
                finally:
                    hook.remove()
                if torch.cuda.max_memory_allocated() > config["limits"]["features"]["gpu_max_allocated_bytes"]:
                    raise MemoryError("Approved CUDA allocated-memory cap exceeded")
                if torch.cuda.max_memory_reserved() > config["limits"]["features"]["gpu_max_reserved_bytes"]:
                    raise MemoryError("Approved CUDA reserved-memory cap exceeded")
                if (offset - base_rows) % 128 == 0:
                    print(json.dumps(dict(stage="features", completed=min(offset + len(batch), len(rows)), reused=base_rows)), flush=True)
            if tensor_identities(model.state_dict()) != identities:
                raise ValueError("Frozen crop tensors changed during extraction")
            if matrix.shape != (len(rows), 768) or not torch.isfinite(matrix).all():
                raise ValueError("Invalid organ feature matrix")
            if base_rows and not torch.equal(matrix[:base_rows], base["features"]):
                raise ValueError("Previously frozen feature values changed during append")
            target.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(features=matrix, row_ids=[row["id"] for row in rows], config_sha256=config_hash,
                            manifest_sha256=config["manifest_sha256"], parent_tensors=identities,
                            reused_base_rows=base_rows, new_pixel_rows=len(rows) - base_rows), target)
            save(target.with_suffix(".json"), dict(sha256=digest(target), rows=len(rows), dimension=768,
                                                   config_sha256=config_hash, manifest_sha256=config["manifest_sha256"],
                                                   reused_base_rows=base_rows, new_pixel_rows=len(rows) - base_rows,
                                                   gpu_max_allocated_bytes=torch.cuda.max_memory_allocated(),
                                                   gpu_max_reserved_bytes=torch.cuda.max_memory_reserved()))
    finally:
        reader.close()
    guard()


def fit_linear(matrix, rows, c_grid, guard=lambda: None):
    """Fit/scaling use train only. Validation chooses C and reports all points."""
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    require_training_support(rows, LABELS, context="organ head final training rows")
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(rows) or not np.isfinite(x).all():
        raise ValueError("Feature matrix is invalid")
    y = np.array([LABELS.index(row["label"]) for row in rows])
    train = np.array([row["split"] == "train" for row in rows])
    val = np.array([row["split"] == "val" for row in rows])
    if not train.any() or not val.any() or not np.all(train | val):
        raise ValueError("Only nonempty train/val roles are allowed")
    require_index_support(y[train], len(LABELS), context="organ head effective targets")
    scaler = StandardScaler().fit(x[train])
    points = []
    with threadpool_limits(limits=2):
        for c in c_grid:
            guard()
            model = LogisticRegression(C=c, class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=42)
            model.fit(scaler.transform(x[train]), y[train])
            if tuple(model.classes_) != (0, 1, 2):
                raise ValueError("Missing organ training class")
            # Fold the train-fitted scaler into the one deployed affine layer.
            folded = model.coef_ / scaler.scale_[None, :]
            weight = folded.astype(np.float32)
            bias = (model.intercept_ - folded @ scaler.mean_).astype(np.float32)
            with torch.inference_mode():
                probabilities = torch.nn.functional.linear(
                    torch.from_numpy(x[val].astype(np.float32)), torch.from_numpy(weight),
                    torch.from_numpy(bias)).softmax(1).numpy()
            prediction = probabilities.argmax(1)
            points.append(dict(c=float(c), macro_f1=float(f1_score(y[val], prediction, average="macro", labels=[0, 1, 2])),
                               weight=weight, bias=bias, probabilities=probabilities,
                               confusion_matrix=confusion_matrix(y[val], prediction, labels=[0, 1, 2]).tolist(),
                               iterations=model.n_iter_.tolist()))
    best = max(points, key=lambda point: (point["macro_f1"], -point["c"]))
    return best, points, y[val]


def threshold_grid(probabilities, truth, thresholds, margins):
    import numpy as np

    order = probabilities.argsort(1)
    predictions = order[:, -1]
    top = probabilities[np.arange(len(truth)), predictions]
    difference = top - probabilities[np.arange(len(truth)), order[:, -2]]
    nonleaf = truth != 0
    leaf = truth == 0
    values = []
    for threshold in thresholds:
        for margin in margins:
            accepted = (top >= threshold) & (difference >= margin)
            leaf_accepted = accepted & (predictions == 0)
            bad = int((nonleaf & leaf_accepted).sum())
            correct_leaf = int((leaf & leaf_accepted).sum())
            values.append(dict(threshold=threshold, margin=margin, accepted=int(accepted.sum()),
                               accepted_correct=int((accepted & (predictions == truth)).sum()),
                               coverage=float(accepted.mean()), nonleaf_support=int(nonleaf.sum()),
                               nonleaf_to_leaf=bad, nonleaf_to_leaf_rate=bad / int(nonleaf.sum()),
                               leaf_support=int(leaf.sum()), leaf_accepted_correct=correct_leaf,
                               leaf_recall=correct_leaf / int(leaf.sum())))
    feasible = [value for value in values if value["nonleaf_to_leaf"] == 0 and value["leaf_recall"] >= .8]
    chosen = max(feasible, key=lambda value: (value["accepted_correct"], -value["threshold"], -value["margin"])) if feasible else None
    return chosen, values


def package(root, config, parent, weight, bias, chosen, result, expected_parent_tensors=None, *, shadow=False):
    import torch
    from ml.agrivision_ml.model import build_model
    from ml.agrivision_ml.organ import load_organ_head

    parent_weights = inside(root, config["parent_bundle"]) / "weights.pt"
    state = torch.load(parent_weights, map_location="cpu", weights_only=True, mmap=True)
    before = tensor_identities(state)
    if expected_parent_tensors is not None and before != expected_parent_tensors:
        raise ValueError("Feature cache was extracted from different parent tensors")
    if any(name.startswith("organ_head.") for name in state):
        raise ValueError("Parent already has an organ head")
    if chosen is None and not shadow:
        result["package_emitted"] = False
        result["package_block_reason"] = "No val operating point meets zero-observed-nonleaf-to-leaf and leafrecall>=0.8"
        return
    qualified = chosen is not None and not shadow
    settings = chosen if chosen is not None else config["shadow"]["inactive_schema_defaults"]
    candidate = dict(state)
    candidate["organ_head.weight"] = torch.as_tensor(weight.copy(), dtype=state["head.weight"].dtype)
    candidate["organ_head.bias"] = torch.as_tensor(bias.copy(), dtype=state["head.bias"].dtype)
    metadata = {**parent, "version": parent["version"] + "-organ-routing-development",
                "validated": False, "development_only": True, "field_verified": False,
                "quality_gate_passed": qualified,
                "release_stage": "development_shadow_nonrouting" if shadow else "development_candidate", "organ_head": dict(
                    labels=list(LABELS), feature_layer="head", in_features=768,
                    threshold=settings["threshold"], margin=settings["margin"], temperature=1.0,
                    validated=False, development_only=True, calibration_split="val",
                    auto_screened_pending_human=True, health_status="not_assessed",
                    quality_gate_passed=qualified, calibrated_operating_point=chosen if qualified else None,
                    inactive_schema_defaults=shadow,
                    standalone_nonleaf_to_leaf_errors=result["standalone_nonleaf_to_leaf"] if shadow else None,
                    standalone_nonleaf_support=result["standalone_nonleaf_support"] if shadow else None,
                    training_manifest_sha256=config["manifest_sha256"], validation_manifest_sha256=config["manifest_sha256"])}
    model = build_model(parent["architecture"], len(parent["labels"]), input_size=224).eval()
    load_organ_head(model, metadata, candidate)
    model.load_state_dict(candidate, strict=True)
    reloaded = {name: value for name, value in model.state_dict().items() if not name.startswith("organ_head.")}
    if tensor_identities(reloaded) != before:
        raise ValueError("Candidate changed an existing parent tensor")
    destination = inside(root, config["output"]) / "candidate"
    destination.mkdir()
    torch.save(candidate, destination / "weights.pt")
    emitted_weights_sha256 = digest(destination / "weights.pt")
    metadata["weights_sha256"] = emitted_weights_sha256
    save(destination / "metadata.json", metadata)
    saved = torch.load(destination / "weights.pt", map_location="cpu", weights_only=True, mmap=True)
    if tensor_identities({name: saved[name] for name in before}) != before:
        raise ValueError("Saved candidate changed an existing parent tensor")
    if digest(parent_weights) != config["inputs"][str(parent_weights.relative_to(root)).replace("\\", "/")]:
        raise ValueError("Original parent weights file changed")
    result.update(package_emitted=True, parent_tensors_unchanged=True,
                  parent_tensor_count=len(before), weights_sha256=emitted_weights_sha256,
                  old16_crop_labels_unchanged=metadata["labels"] == parent["labels"],
                  organ_validated=False, development_only=True)


def joint_evaluation(features, rows, organ_probabilities, crop_weight, crop_bias, parent, thresholds, margins):
    """Read-only parent crop + all original organ points; no new threshold selection."""
    import numpy as np
    import torch

    x = torch.as_tensor(features, dtype=torch.float32)
    with torch.inference_mode():
        scores = (torch.nn.functional.linear(x, crop_weight, crop_bias) / float(parent["temperature"])).softmax(1).numpy()
    ranking = scores.argsort(1)
    crop_index = ranking[:, -1]
    crop_top = scores[np.arange(len(rows)), crop_index]
    crop_gap = crop_top - scores[np.arange(len(rows)), ranking[:, -2]]
    predicted_crop = np.array([parent["labels"][index] for index in crop_index])
    crop_accepted = (crop_top >= parent["threshold"]) & (crop_gap >= parent["margin"])
    truth = np.array([LABELS.index(row["label"]) for row in rows])
    order = organ_probabilities.argsort(1)
    organ_index = order[:, -1]
    organ_top = organ_probabilities[np.arange(len(rows)), organ_index]
    organ_gap = organ_top - organ_probabilities[np.arange(len(rows)), order[:, -2]]
    known = np.array([row["crop_id"] in parent["labels"] for row in rows])
    unknown = np.array([row["crop_id"] in {"Fragaria vesca", "Cucurbita pepo", "Cucurbita maxima", "Lactuca sativa"} for row in rows])
    crop_correct = np.array([predicted_crop[index] == row["crop_id"] for index, row in enumerate(rows)])
    points = []
    for threshold in thresholds:
        for margin in margins:
            organ_accept = (organ_top >= threshold) & (organ_gap >= margin)
            leaf_route = crop_accepted & organ_accept & (organ_index == 0)
            nonleaf_error = leaf_route & (truth != 0)
            wrong_expert = leaf_route & ((truth != 0) | unknown | (known & ~crop_correct))
            per_crop = []
            for value in sorted({row["crop_id"] for row in rows}):
                group = np.array([row["crop_id"] == value for row in rows])
                per_crop.append(dict(crop=value, support=int(group.sum()), crop_accepted=int((group & crop_accepted).sum()),
                                     leaf_route=int((group & leaf_route).sum()), nonleaf_wrong_leaf=int((group & nonleaf_error).sum()),
                                     wrong_expert_route=int((group & wrong_expert).sum())))
            points.append(dict(threshold=threshold, margin=margin, crop_accepted=int(crop_accepted.sum()),
                               joint_any_organ_coverage=float((crop_accepted & organ_accept).mean()),
                               leaf_route_count=int(leaf_route.sum()), nonleaf_wrong_leaf=int(nonleaf_error.sum()),
                               known_crop_correct_leaf_routes=int((leaf_route & known & crop_correct & (truth == 0)).sum()),
                               unsupported_crop_leaf_routes=int((leaf_route & unknown).sum()),
                               wrong_expert_route_count=int(wrong_expert.sum()), per_crop=per_crop))
    predictions = [dict(id=row["id"], source_crop=row["crop_id"], organ_true=row["label"],
                        crop_predicted=str(predicted_crop[index]), crop_score=float(crop_top[index]),
                        crop_margin=float(crop_gap[index]), crop_accepted=bool(crop_accepted[index]),
                        all_crop_probabilities=scores[index].tolist(),
                        crop_truth_status="source_label_supported_old16" if known[index] else
                        "unsupported_old16_species" if unknown[index] else "species_only_cultivar_not_certified")
                   for index, row in enumerate(rows)]
    return dict(parent_settings={key: parent[key] for key in ["labels", "temperature", "threshold", "margin"]},
                points=points, predictions=predictions, threshold_selection_performed=False,
                scope="Logical crop+organ gate on cached val features, before M1/M4/expert availability; not live API acceptance",
                standalone_organ_failure_preserved=dict(errors=int(((truth != 0) & (organ_index == 0)).sum()),
                                                        nonleaf_support=int((truth != 0).sum()), quality_gate_passed=False))


def shadow_export(root, config, rows, parent, config_hash, guard):
    import numpy as np
    import torch

    torch.set_num_threads(config["cpu_threads"])
    spec = config["shadow"]
    prior_path = inside(root, spec["source_result"])
    if digest(prior_path) != spec["source_result_sha256"]:
        raise ValueError("Original failed result changed")
    prior = load(prior_path)
    if prior["operating_point"] is not None or prior["raw_nonleaf_to_leaf"] != 1:
        raise ValueError("Shadow request is not the frozen gate-failed candidate")
    feature_path = inside(root, config["features"])
    cache = torch.load(feature_path, map_location="cpu", weights_only=True)
    if (cache["row_ids"] != [row["id"] for row in rows] or cache["manifest_sha256"] != config["manifest_sha256"]
            or cache["config_sha256"] != config["feature_source"]["config_sha256"]):
        raise ValueError("Shadow feature identity differs")
    # The original implementation did not persist rejected coefficients. This is
    # an explicitly approved fixed-C reconstruction, never described as a load.
    best, _, truth = fit_linear(cache["features"].numpy(), rows, [prior["selected_C"]], guard)
    original_probs = np.array([row["probabilities"] for row in prior["val_predictions"]], dtype=np.float32)
    val_rows = [row for row in rows if row["split"] == "val"]
    if ([row["id"] for row in val_rows] != [row["id"] for row in prior["val_predictions"]]
            or not np.allclose(best["probabilities"], original_probs, rtol=0, atol=spec["probability_atol"])
            or best["confusion_matrix"] != prior["confusion_matrix"]):
        raise ValueError("Fixed-C reconstruction does not reproduce original probabilities/metrics")
    chosen, points = threshold_grid(best["probabilities"], truth, config["thresholds"], config["margins"])
    if chosen is not None or points != prior["threshold_comparison"]:
        raise ValueError("Original quality gate outcome changed")
    destination = inside(root, spec["output"])
    if destination.exists():
        raise ValueError("Refusing existing shadow evidence")
    destination.mkdir(parents=True)
    torch.save(dict(weight=torch.from_numpy(best["weight"]), bias=torch.from_numpy(best["bias"]),
                    selected_C=prior["selected_C"], source_result_sha256=spec["source_result_sha256"],
                    reconstruction=True), destination / "head-state.pt")
    parent_state = torch.load(inside(root, config["parent_bundle"]) / "weights.pt", map_location="cpu", weights_only=True, mmap=True)
    validation = cache["features"][[index for index, row in enumerate(rows) if row["split"] == "val"]]
    joint = joint_evaluation(validation, val_rows, original_probs, parent_state["head.weight"], parent_state["head.bias"],
                             parent, config["thresholds"], config["margins"])
    save(destination / "joint-evaluation.json", joint)
    result = dict(config_sha256=config_hash, feature_sha256=digest(feature_path),
                  source_result_sha256=spec["source_result_sha256"], purpose="Nonrouting shadow artifact only",
                  fixed_C_reconstruction=True, selected_C=prior["selected_C"],
                  original_head_arrays_were_not_persisted=True, probability_reproduction_atol=spec["probability_atol"],
                  probability_max_abs_difference=float(np.max(np.abs(best["probabilities"] - original_probs))),
                  quality_gate_passed=False, standalone_nonleaf_to_leaf=prior["raw_nonleaf_to_leaf"],
                  standalone_nonleaf_support=prior["nonleaf_val_support"],
                  operating_point=None, inactive_schema_defaults=spec["inactive_schema_defaults"],
                  validated=False, development_only=True, release_authorized=False, API_activated=False)
    package(root, {**config, "output": spec["output"]}, parent, best["weight"], best["bias"], None, result,
            cache["parent_tensors"], shadow=True)
    save(destination / "result.json", result)
    guard()


def fit(root, config, rows, parent, config_hash, guard):
    import torch

    require_training_support(rows, config["labels"], context="organ fit before cache")
    torch.set_num_threads(config["cpu_threads"])
    target = inside(root, config["features"])
    source_config_hash = config.get("feature_source", {}).get("config_sha256", config_hash)
    sidecar = load(target.with_suffix(".json"))
    if digest(target) != sidecar["sha256"] or sidecar["config_sha256"] != source_config_hash:
        raise ValueError("Feature file identity differs")
    cache = torch.load(target, map_location="cpu", weights_only=True)
    if (cache["config_sha256"] != source_config_hash or cache["manifest_sha256"] != config["manifest_sha256"]
            or cache["row_ids"] != [row["id"] for row in rows]
            or cache["features"].shape != (len(rows), 768)):
        raise ValueError("Feature rows/config/manifest identity differs")
    output = inside(root, config["output"])
    if output.exists():
        raise ValueError("Refusing previous organ experiment output")
    with zipfile.ZipFile(inside(root, "artifacts/history.zip")) as archive:
        if any(name.startswith(config["output"].rstrip("/") + "/") for name in archive.namelist()):
            raise ValueError("Archived organ experiment name collision")
    best, points, truth = fit_linear(cache["features"].numpy(), rows, config["c_grid"], guard)
    chosen, values = threshold_grid(best["probabilities"], truth, config["thresholds"], config["margins"])
    support = int((truth != 0).sum())
    import numpy as np
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    predictions = best["probabilities"].argmax(1)
    val_rows = [row for row in rows if row["split"] == "val"]
    groups = {}
    for field in ["source_id", "crop_id"]:
        groups[field] = []
        for value in sorted({row[field] for row in val_rows}):
            mask = np.array([row[field] == value for row in val_rows])
            groups[field].append(dict(value=value, support=int(mask.sum()),
                                      macro_f1=float(f1_score(truth[mask], predictions[mask], average="macro", zero_division=0)),
                                      confusion_matrix=confusion_matrix(truth[mask], predictions[mask], labels=[0, 1, 2]).tolist()))
    result = dict(task="auxiliary_organ_routing", config_sha256=config_hash,
                  feature_source_config_sha256=source_config_hash,
                  manifest_sha256=config["manifest_sha256"], feature_sha256=sidecar["sha256"],
                  selected_C=best["c"], val_macro_f1=best["macro_f1"],
                  confusion_matrix=best["confusion_matrix"],
                  per_class=classification_report(truth, predictions, labels=[0, 1, 2], target_names=list(LABELS),
                                                  zero_division=0, output_dict=True),
                  source_and_crop_validation=groups,
                  raw_nonleaf_to_leaf=int(((truth != 0) & (predictions == 0)).sum()),
                  val_predictions=[dict(id=row["id"], true_label=row["label"], predicted_label=LABELS[int(predictions[index])],
                                        probabilities=best["probabilities"][index].tolist()) for index, row in enumerate(val_rows)],
                  C_comparison=[{key: point[key] for key in ["c", "macro_f1", "confusion_matrix", "iterations"]} for point in points],
                  threshold_comparison=values, operating_point=chosen, labels=list(LABELS),
                  nonleaf_val_support=support, zero_error_one_sided95_upper_bound=1 - .05 ** (1 / support),
                  limitations=config["limitations"], pending_human=True, development_only=True,
                  release_authorized=False, backbone_or_crop_head_fitted=False)
    output.mkdir(parents=True)
    package(root, config, parent, best["weight"], best["bias"], chosen, result, cache["parent_tensors"])
    save(output / "result.json", result)
    guard()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=["preflight", "features", "fit", "shadow"], default="preflight")
    parser.add_argument("--approval")
    args = parser.parse_args()
    config, rows, parent, identity = preflight(ROOT, inside(ROOT, args.config))
    print(json.dumps(dict(stage=args.stage, config_sha256=identity, rows=len(rows), counts=dict(Counter(row["split"] for row in rows)))), flush=True)
    if args.stage == "preflight":
        return
    if args.stage == "features" and config.get("feature_source"):
        raise ValueError("This recipe binds existing reviewed features; GPU extraction is disabled")
    approve(ROOT, args.approval, config, identity, args.stage)
    receipt_path = inside(ROOT, config["process_receipts"][args.stage])
    save(receipt_path, dict(worker_pid=os.getpid(), stage=args.stage, status="running", config_sha256=identity))
    begun = time.monotonic()
    limits = config["limits"][args.stage]
    from scripts.audit_training_overlap import peak_resident_bytes

    def guard():
        if time.monotonic() - begun > limits["wall_seconds"]:
            raise TimeoutError("Approved organ stage wall time exceeded")
        if peak_resident_bytes() > limits["max_rss_bytes"]:
            raise MemoryError("Approved organ stage RSS exceeded")

    try:
        if args.stage == "features":
            features(ROOT, config, rows, parent, identity, guard)
        elif args.stage == "fit":
            fit(ROOT, config, rows, parent, identity, guard)
        else:
            shadow_export(ROOT, config, rows, parent, identity, guard)
        save(receipt_path, dict(worker_pid=os.getpid(), stage=args.stage, status="completed", config_sha256=identity,
                                elapsed_seconds=time.monotonic() - begun, peak_rss_bytes=peak_resident_bytes()))
    except BaseException as error:
        save(receipt_path, dict(worker_pid=os.getpid(), stage=args.stage, status="failed", config_sha256=identity,
                                error=str(error), elapsed_seconds=time.monotonic() - begun, peak_rss_bytes=peak_resident_bytes()))
        raise


if __name__ == "__main__":
    main()
