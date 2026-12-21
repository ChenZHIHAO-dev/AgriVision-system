"""Approved val-only Maize weight interpolation and folded affine-bias calibration.

Printing an identity is read-only. Real calibration/forward/export requires an
exact independent approval; the GPU phase always acquires the shared lease.
"""
import argparse
import copy
import gc
import hashlib
import importlib.util
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ml.agrivision_ml.adaptation import assert_fusion_compatible, average_state_dicts
from ml.agrivision_ml.teacher_features import rows_for_plan, validation_metrics
from ml.agrivision_ml.review import has_accepted_reviewer

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contained(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Calibration path escapes repository")
    return path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def projected_zero_sum_box(value, limit=2.0):
    """Euclidean projection onto sum(b)=0 intersect [-limit,limit]^C."""
    value = torch.as_tensor(value, dtype=torch.float64, device="cpu")
    if value.ndim != 1 or len(value) < 2 or not torch.isfinite(value).all() or not math.isfinite(limit) or limit <= 0:
        raise ValueError("A finite class vector and positive bound are required")
    lo, hi = float(value.min() - limit), float(value.max() + limit)
    for _ in range(80):
        midpoint = (lo + hi) / 2
        if float((value - midpoint).clamp(-limit, limit).sum()) > 0:
            lo = midpoint
        else:
            hi = midpoint
    return (value - (lo + hi) / 2).clamp(-limit, limit)


def fit_class_balanced_bias(logits, targets, *, steps=200, learning_rate=0.5, l2=0.1, limit=2.0):
    """Fixed-step projected optimization of empirical validation intercepts.

    This is not a training-prior correction: the parent sampler was class-equal.
    Every class has equal total calibration mass, irrespective of field support.
    """
    z = torch.as_tensor(logits, dtype=torch.float64, device="cpu")
    y = torch.as_tensor(targets, device="cpu")
    if (z.ndim != 2 or z.shape[1] != 4 or not len(z) or y.shape != (len(z),)
            or y.dtype not in (torch.int32, torch.int64) or not torch.isfinite(z).all()
            or int(y.min()) < 0 or int(y.max()) >= 4):
        raise ValueError("Calibration needs aligned finite four-class logits and integer targets")
    if (steps != 200 or learning_rate != 0.5 or l2 != 0.1 or limit != 2.0):
        raise ValueError("Only the fixed reviewed 200-step bias recipe is implemented")
    y = y.long()
    support = torch.bincount(y, minlength=4)
    if (support == 0).any():
        raise ValueError("Every class must have field calibration support")
    sample_weights = 1.0 / (4 * support[y].double())

    def objective(bias):
        return (F.cross_entropy(z + bias, y, reduction="none") * sample_weights).sum() + l2 / 2 * bias.square().sum()

    bias = torch.zeros(4, dtype=torch.float64)
    before = float(objective(bias))
    for _ in range(steps):
        bias.requires_grad_(True)
        gradient, = torch.autograd.grad(objective(bias), bias)
        bias = projected_zero_sum_box(bias.detach() - learning_rate * gradient.detach(), limit)
    if abs(float(bias.sum())) > 1e-10 or float(bias.abs().max()) > limit + 1e-10:
        raise ValueError("Bias projection violated its constraints")
    return bias, {"steps": steps, "learning_rate": learning_rate, "l2": l2, "box_limit": limit,
                  "support": support.tolist(), "objective_before": before, "objective_after": float(objective(bias)),
                  "objective": "mean_of_four_per_class_NLLs + 0.1/2 * sum(bias**2)",
                  "class_mass": [0.25] * 4, "training_prior_claim": False,
                  "scope": "seen field-val intercept calibration, not independent generalization"}


def interpolate_states(old_state, new_state, old_metadata, new_metadata, alpha):
    assert_fusion_compatible([old_metadata, new_metadata])
    if alpha not in ALPHAS:
        raise ValueError("Interpolation alpha is outside the five fixed points")
    return average_state_dicts([old_state, new_state], [1.0 - alpha, alpha])


def fold_linear_bias(state, bias, key="classifier.2.bias"):
    if key not in state or state[key].ndim != 1 or state[key].shape != (4,):
        raise ValueError("Expected the registered four-output final Linear bias")
    bias = torch.as_tensor(bias, dtype=torch.float64, device="cpu")
    if bias.shape != (4,) or not torch.isfinite(bias).all() or abs(float(bias.sum())) > 1e-8 or float(bias.abs().max()) > 2 + 1e-8:
        raise ValueError("Only the finite zero-sum bounded bias can be folded")
    result = {name: value.detach().cpu().clone() for name, value in state.items()}
    result[key] = result[key] + bias.to(result[key].dtype)
    return result


def validate_val_evidence(arrays, rows, labels):
    required = {"val_x", "val_logits", "val_y", "val_sha256"}
    if not required.issubset(arrays):
        raise ValueError("Cached final-affine validation evidence is incomplete")
    n = len(rows)
    z, x, y, hashes = (np.asarray(arrays[name]) for name in ("val_logits", "val_x", "val_y", "val_sha256"))
    if (not n or any(row.get("split") != "val" for row in rows) or z.shape != (n, 4)
            or x.shape != (n, 768) or y.shape != (n,) or y.dtype.kind not in "iu"
            or not np.isfinite(z).all() or not np.isfinite(x).all()
            or hashes.shape != (n,) or hashes.astype(str).tolist() != [r["sha256"] for r in rows]
            or y.tolist() != [labels.index(row["label"]) for row in rows]):
        raise ValueError("Validation cache and exact val row/class coordinates differ")
    return x.astype(np.float32), z.astype(np.float32), y.astype(np.int64), hashes.astype(str)


def report_logits(rows, targets, logits, labels):
    logits = np.asarray(logits)
    if logits.shape != (len(rows), 4) or not np.isfinite(logits).all():
        raise ValueError("All four logits must be finite and scored together")
    return validation_metrics(rows, np.asarray(targets), logits.argmax(1).astype(np.int64), labels)


def qualifies(metrics, old_metrics, policy, labels):
    """Practical seen-val gain gate, not a statistical significance claim."""
    field = metrics["per_role"]["field"]
    return (metrics["per_source"][policy["pv_source"]]["macro_f1"] >= policy["pv_floor"]
            and metrics["per_source"][policy["pretoria_source"]]["macro_f1"] >= policy["pretoria_floor"]
            and metrics["per_source"][policy["pretoria_source"]]["recall"][labels.index("maize_common_rust")] >= policy["pretoria_rust_recall_floor"]
            and field["macro_f1"] >= old_metrics["per_role"]["field"]["macro_f1"] + policy["minimum_field_gain"])


def validation_rows(config):
    plan = load(contained(config["source_plan"]))
    rows = [row for row in rows_for_plan(ROOT, plan) if row["split"] == "val"]
    counts = {"val": len(rows), "field": sum(r["role"] == "field" for r in rows),
              "pretoria": sum(r["source"] == config["policy"]["pretoria_source"] for r in rows)}
    if counts != {"val": 1748, "field": 391, "pretoria": 370} or plan["labels"] != config["labels"]:
        raise ValueError("Only the same1748val /391field /370Pretoria coordinates are authorized")
    return rows, plan


def identity(config_path, config, phase):
    if phase not in {"wise", "bias", "choose"}:
        raise ValueError("Unknown calibration phase")
    inputs = dict(config["pins"])
    if phase != "wise":
        inputs.pop(config["image_cache"]["data"], None)
    if phase == "choose":
        for dependency in ("wise", "bias"):
            path = contained(config["output"]) / dependency / "result.json"
            inputs[path.relative_to(ROOT).as_posix()] = digest(path)
    environment = {name: importlib.metadata.version(name) for name in config["environment"]}
    if environment != config["environment"]:
        raise ValueError("Calibration environment differs from the pinned recipe")
    return {"scope": "maize_val_only_calibration_" + phase, "phase": phase,
            "worker_sha256": digest(__file__), "config_sha256": digest(config_path),
            "review_sha256": digest(ROOT / "ml/agrivision_ml/review.py"),
            "inputs": inputs, "labels": config["labels"], "val_images": 1748,
            "field_images": 391, "pretoria_images": 370, "GPU": phase == "wise",
            "resources": config["resources"][phase], "policy": config["policy"],
            "environment": environment, "executable": str(Path(sys.executable).resolve()),
            "output": (Path(config["output"]) / phase).as_posix()}


def checked_parent(config, name):
    bundle = contained(config["parents"][name])
    metadata = load(bundle / "metadata.json")
    if metadata["architecture"] != "convnext_tiny" or metadata["labels"] != config["labels"]:
        raise ValueError("Unexpected parent architecture/class coordinates")
    if digest(bundle / "weights.pt") != metadata["weights_sha256"]:
        raise ValueError("Parent weights disagree with actual metadata identity")
    return metadata, torch.load(bundle / "weights.pt", map_location="cpu", weights_only=True)


def export_bundle(output, state, parent, metrics, method):
    from ml.agrivision_ml.model import build_model
    bundle = output / "bundle"
    bundle.mkdir()
    model = build_model("convnext_tiny", 4, pretrained=False, input_size=224)
    model.load_state_dict(state, strict=True)
    torch.save(state, bundle / "weights.pt")
    reloaded = torch.load(bundle / "weights.pt", map_location="cpu", weights_only=True)
    if reloaded.keys() != state.keys() or any(not torch.equal(state[k], reloaded[k]) for k in state):
        raise ValueError("Serialized standard weights differ from the candidate")
    # Carry inference coordinates, not stale training metrics/optimizer/OOD state.
    keep = ("schema_version", "task", "crop", "architecture", "labels", "label_names", "input_size",
            "normalization", "resize", "temperature", "threshold", "margin", "organ")
    metadata = {key: copy.deepcopy(parent[key]) for key in keep if key in parent}
    metadata.update(weights_sha256=digest(bundle / "weights.pt"), validation=metrics,
                    posthoc_adaptation=method, validated=False, field_verified=False,
                    experimental=True, development_only=True, release_stage="development",
                    low_group_warning=True, rejection_calibrated=False,
                    parent_weights_sha256=parent["weights_sha256"],
                    parent_manifest_sha256=parent.get("manifest_sha256"),
                    manifest_sha256=method["manifest_sha256"],
                    manifest_role="fixed union-cohort validation; original training identities are preserved as parents",
                    version="maize-multisource-" + output.name)
    save(bundle / "metadata.json", metadata)
    return {"bundle": bundle.relative_to(ROOT).as_posix(), "weights_sha256": metadata["weights_sha256"],
            "metadata_sha256": digest(bundle / "metadata.json")}


def execute_bias(config, output, guard):
    rows, _ = validation_rows(config)
    metadata, state = checked_parent(config, "new")
    mass = metadata["sampling"]["expected_class_probability"]
    if any(not math.isclose(mass[label], 0.25, abs_tol=1e-10) for label in config["labels"]):
        raise ValueError("Training sampler identity no longer has equal class mass")
    with np.load(contained(config["new_predictions"]), allow_pickle=False) as cache:
        # Never touch train_* arrays, even though the source NPZ also contains them.
        arrays = {name: cache[name] for name in ("val_x", "val_logits", "val_y", "val_sha256")}
    x, logits, targets, hashes = validate_val_evidence(arrays, rows, config["labels"])
    field = np.array([r["role"] == "field" for r in rows])
    guard()
    bias, fit = fit_class_balanced_bias(logits[field], targets[field], **config["bias_recipe"])
    changed = fold_linear_bias(state, bias)
    if any(not torch.equal(state[k], changed[k]) for k in state if k != "classifier.2.bias"):
        raise ValueError("Bias calibration changed a non-bias tensor")
    features = torch.from_numpy(x)
    original_affine = F.linear(features, state["classifier.2.weight"], state["classifier.2.bias"]).numpy()
    folded_logits = F.linear(features, changed["classifier.2.weight"], changed["classifier.2.bias"]).numpy()
    shifted = logits + bias.numpy().astype(np.float32)
    if (not np.allclose(original_affine, logits, atol=1e-5, rtol=1e-4)
            or not np.allclose(folded_logits, shifted, atol=1e-5, rtol=1e-4)):
        raise ValueError("Cached logits and the actual folded final Linear disagree")
    before = report_logits(rows, targets, logits, config["labels"])
    metrics = report_logits(rows, targets, folded_logits, config["labels"])
    bundle = export_bundle(output, changed, metadata, metrics,
        {"method": "field_val_intercept_bias", "bias": bias.tolist(), "folded_key": "classifier.2.bias",
         "fit": fit, "manifest_sha256": config["manifest_sha256"], "seen_calibration": True})
    np.savez_compressed(output / "predictions.npz", val_logits=folded_logits, val_y=targets,
                        val_sha256=hashes, bias=bias.numpy())
    guard()
    return {"method": "B-folded-val-bias", "before": before, "validation": metrics, "fit": fit,
            "bias": bias.tolist(), "bias_folded_into_standard_weights": True,
            "max_affine_error": float(np.abs(folded_logits - shifted).max()), **bundle}


def execute_wise(config, output, guard, resources):
    from torch.utils.data import DataLoader
    from ml.agrivision_ml import train
    from ml.agrivision_ml.gpu_queue import gpu_lease
    from ml.agrivision_ml.model import build_model
    rows, plan = validation_rows(config)
    old_metadata, old_state = checked_parent(config, "old")
    new_metadata, new_state = checked_parent(config, "new")
    assert_fusion_compatible([old_metadata, new_metadata])
    spec = config["image_cache"]
    loader_spec = importlib.util.spec_from_file_location("maize_calibration_pixels", contained(spec["loader"]))
    pixel_module = importlib.util.module_from_spec(loader_spec)
    loader_spec.loader.exec_module(pixel_module)
    pixel_proof = pixel_module.install_pixel_dataset(train, ROOT, spec, config["pins"])
    dataset = train.Images(ROOT, rows, config["labels"], 224, False, resize="letterbox")
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    reports, arrays = [], {}
    with gpu_lease(ROOT / ".cache/gpu-queue.lock", "maize-calibration-wise", timeout=1,
                   receipt=output / "gpu-lease.json"):
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2 * 1024**3:
            raise RuntimeError("Sequential GPU worker needs2GiB free before initialization")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.reset_peak_memory_stats()
        model = build_model("convnext_tiny", 4, pretrained=False, input_size=224).cuda().eval()
        for alpha in ALPHAS:
            state = interpolate_states(old_state, new_state, old_metadata, new_metadata, alpha)
            model.load_state_dict(state, strict=True)
            zs, ys = [], []
            with torch.inference_mode():
                for images, targets in loader:
                    guard()
                    logits = model(images.cuda()).float()
                    if (torch.cuda.max_memory_allocated() > resources["max_cuda_allocated_bytes"]
                            or torch.cuda.max_memory_reserved() > resources["max_cuda_reserved_bytes"]):
                        raise MemoryError("Five-point GPU memory budget exceeded")
                    zs.append(logits.cpu().numpy()); ys.append(targets.numpy())
            logits, targets = np.concatenate(zs), np.concatenate(ys)
            metrics = report_logits(rows, targets, logits, config["labels"])
            reports.append({"alpha": alpha, "validation": metrics})
            arrays["alpha_" + str(alpha)] = logits
            del state
        old_metrics = reports[0]["validation"]
        eligible = [r for r in reports[1:] if qualifies(r["validation"], old_metrics, config["policy"], config["labels"])]
        best = max(eligible, key=lambda r: (r["validation"]["per_role"]["field"]["macro_f1"],
            r["validation"]["per_source"][config["policy"]["pv_source"]]["macro_f1"], -r["alpha"])) if eligible else None
        gpu_report = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        del model
        gc.collect(); torch.cuda.empty_cache()
    exported = None
    if best is not None:
        state = interpolate_states(old_state, new_state, old_metadata, new_metadata, best["alpha"])
        exported = export_bundle(output, state, old_metadata, best["validation"],
            {"method": "true_weight_interpolation", "alpha_new": best["alpha"], "alphas_scored": list(ALPHAS),
             "old_weights_sha256": old_metadata["weights_sha256"], "new_weights_sha256": new_metadata["weights_sha256"],
             "old_training_manifest_sha256": old_metadata["manifest_sha256"],
             "new_training_manifest_sha256": new_metadata["manifest_sha256"],
             "manifest_sha256": config["manifest_sha256"], "seen_validation_selection": True})
    np.savez_compressed(output / "predictions.npz", **arrays, val_y=targets,
                        val_sha256=np.array([r["sha256"] for r in rows]))
    return {"method": "A-five-point-true-weight-interpolation", "alphas": reports,
            "selected_alpha": best["alpha"] if best else None, "selected_bundle": exported,
            "old_baseline_recomputed_on_same1748": old_metrics, "image_cache": pixel_proof, **gpu_report}


def execute_choose(config):
    base = contained(config["output"])
    a, b = load(base / "wise/result.json"), load(base / "bias/result.json")
    for phase, result in (("wise", a), ("bias", b)):
        if (result["identity"]["phase"] != phase or result["identity"]["worker_sha256"] != digest(__file__)
                or result["identity"]["labels"] != config["labels"] or result["final_test_images"] != 0):
            raise ValueError("A/B result does not belong to this reviewed worker/cohort")
    old_metrics = a["old_baseline_recomputed_on_same1748"]
    choices = []
    if a["selected_alpha"] is not None:
        row = next(r for r in a["alphas"] if r["alpha"] == a["selected_alpha"])
        choices.append({"method": "A", "validation": row["validation"], **a["selected_bundle"]})
    if qualifies(b["validation"], old_metrics, config["policy"], config["labels"]):
        choices.append({"method": "B", "validation": b["validation"], "bundle": b["bundle"],
                        "weights_sha256": b["weights_sha256"], "metadata_sha256": b["metadata_sha256"]})
    choices.sort(key=lambda r: (-r["validation"]["per_role"]["field"]["macro_f1"],
        -r["validation"]["per_source"][config["policy"]["pv_source"]]["macro_f1"], r["method"]))
    for candidate in choices:
        bundle = contained(candidate["bundle"])
        if (digest(bundle / "weights.pt") != candidate["weights_sha256"]
                or digest(bundle / "metadata.json") != candidate["metadata_sha256"]):
            raise ValueError("Candidate bundle changed after its A/B result")
    return {"winner": choices[0] if choices else {"method": "retain-old", "bundle": config["parents"]["old"]},
            "eligible_new_methods": len(choices), "seen_validation_selection_not_independent_gain": True,
            "statistical_significance_claim": False, "promotion": "not_authorized"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--phase", required=True, choices=("wise", "bias", "choose"))
    parser.add_argument("--approval")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config_path = contained(args.config)
    config = load(config_path)
    expected = identity(config_path, config, args.phase)
    if not args.execute:
        print(json.dumps(expected, indent=2)); return
    approval = load(contained(args.approval)) if args.approval else {}
    if (approval.get("decision") != "approved" or not has_accepted_reviewer(approval)
            or approval.get("conditions_satisfied") is not True or approval.get("identity") != expected):
        raise ValueError("Exact independent calibration phase approval required")
    if args.phase != "wise":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    torch.set_num_threads(2)
    resources = expected["resources"]
    process_receipt = contained(config["process_receipts"][args.phase])
    if process_receipt.exists():
        raise ValueError("Refusing to overwrite phase evidence")
    started = time.monotonic()
    save(process_receipt, {"worker_pid": os.getpid(), "status": "running", "identity": expected})
    from scripts.audit_training_overlap import peak_resident_bytes

    def guard():
        if time.monotonic() - started > resources["wall_seconds"]:
            raise TimeoutError("Calibration phase deadline exceeded")
        if peak_resident_bytes() > resources["max_rss_bytes"]:
            raise MemoryError("Calibration phase RSS budget exceeded")

    try:
        for name, wanted in expected["inputs"].items():
            # The reviewed shared pixel installer checks this large file once,
            # plus every row's pixel digest, before any CUDA initialization.
            if args.phase == "wise" and name == config["image_cache"]["data"]:
                continue
            if digest(contained(name)) != wanted:
                raise ValueError("Pinned calibration input changed: " + name)
            guard()
        output = contained(expected["output"])
        if not output.is_relative_to(ROOT / "artifacts/experiments") or output.exists():
            raise ValueError("Fresh experiment output is required")
        with zipfile.ZipFile(ROOT / "artifacts/history.zip") as history:
            prefix = output.relative_to(ROOT).as_posix()
            if any(name.rstrip("/") == prefix or name.startswith(prefix + "/") for name in history.namelist()):
                raise ValueError("Experiment identity already archived")
        output.mkdir(parents=True)
        save(output / "identity.json", expected); save(output / "approval.json", approval)
        with zipfile.ZipFile(output / "source.zip", "x", compression=zipfile.ZIP_DEFLATED) as snapshot:
            snapshot.write(__file__, "scripts/maize_calibration.py")
            snapshot.write(ROOT / "ml/agrivision_ml/review.py", "ml/agrivision_ml/review.py")
            snapshot.write(config_path, config_path.relative_to(ROOT).as_posix())
            for name in expected["inputs"]:
                if name.endswith(".py"):
                    snapshot.write(contained(name), name)
        if args.phase == "wise":
            result = execute_wise(config, output, guard, resources)
        elif args.phase == "bias":
            result = execute_bias(config, output, guard)
        else:
            result = execute_choose(config)
        guard()
        result.update(identity=expected, elapsed_seconds=time.monotonic() - started,
            peak_rss_bytes=peak_resident_bytes(), final_test_images=0, field_verified=False,
            development_only=True, promotion="not_authorized", source_sha256=digest(output / "source.zip"))
        save(output / "result.json", result)
        save(process_receipt, {"worker_pid": os.getpid(), "status": "completed",
             "elapsed_seconds": time.monotonic() - started, "peak_rss_bytes": peak_resident_bytes(),
             "result_sha256": digest(output / "result.json")})
        print(json.dumps({"phase": args.phase, "completed": True, "output": expected["output"]}), flush=True)
    except BaseException as error:
        save(process_receipt, {"worker_pid": os.getpid(), "status": "failed", "error": str(error),
             "elapsed_seconds": time.monotonic() - started, "peak_rss_bytes": peak_resident_bytes()})
        raise


if __name__ == "__main__":
    main()
