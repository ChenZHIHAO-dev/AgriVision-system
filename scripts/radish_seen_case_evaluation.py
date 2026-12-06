"""Compare fixed radish candidates on explicitly seen development cohorts.

Default is metadata-only planning. Execution needs an independent SHA-bound
closure and a single timeout-supervised GPU worker. Existing bundles are read-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROPOSAL = ROOT / "docs/local/r07-2026-12-06/radish-evaluation-proposal.json"
OUTPUT = ROOT / "artifacts/experiments/disease_classification/radish/v2-20261206-seen-case-comparison"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, value):
    with Path(path).open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write("\n")


def environment():
    return {"python": sys.version, "executable": sys.executable,
            "packages": {n: importlib.metadata.version(n) for n in
                         ("torch", "torchvision", "numpy", "Pillow", "scikit-learn")}}


def path_in_source(value, root=ROOT):
    path = (Path(root) / value).resolve()
    if not path.is_relative_to((Path(root) / "data/radish").resolve()):
        raise ValueError("Radish image leaves declared source root")
    return path


def validate_cohorts(rows, unknown):
    cohorts = {k: [r for r in rows if r["split"] == k] for k in ("val", "test")}
    if {k: len(v) for k, v in cohorts.items()} != {"val": 601, "test": 678}:
        raise ValueError("Fixed supported cohort counts changed")
    if len(unknown) != 548 or any(r["label"] != "radish_mosaic" or r["split"] != "test" for r in unknown):
        raise ValueError("Fixed unsupported symptom cohort changed")
    cohorts["unsupported_mosaic"] = unknown
    seen = {}
    for name, subset in cohorts.items():
        for row in subset:
            if not row["sha256"] or row["sha256"] in seen:
                raise ValueError("Missing or repeated photo across diagnostic cohorts")
            seen[row["sha256"]] = name
            path_in_source(row["path"])
    return cohorts


def plan():
    proposal = json.loads(PROPOSAL.read_text(encoding="utf8"))
    manifest = ROOT / proposal["data"]["manifest"]
    if sha(manifest) != proposal["data"]["manifest_sha256"]:
        raise ValueError("Fixed manifest SHA changed")
    unknown = ROOT / "data/radish/prepared/unsupported-mosaic.csv"
    cohorts = validate_cohorts(read_csv(manifest), read_csv(unknown))
    files = {"manifest": manifest, "unknown": unknown,
             "labels": manifest.with_name("labels.json"), "sources": manifest.with_name("sources.csv"),
             "review": ROOT / "data/radish/review/visual-groups.json",
             "historical_calibration_code": ROOT / "scripts/train_radish_pilot.py"}
    for relative in ("__init__.py", "model.py", "inference.py", "preprocessing/images.py", "linear_probe.py", "augmentation.py", "train.py"):
        files[relative] = ROOT / "ml/agrivision_ml" / relative
    for i, candidate in enumerate(proposal["candidate_bundles"]):
        bundle = ROOT / candidate["path"]
        for filename, field in [("weights.pt", "weights_sha256"), ("metadata.json", "metadata_sha256")]:
            p = bundle / filename
            if sha(p) != candidate[field]:
                raise ValueError("Fixed candidate identity changed")
            files[f"candidate_{i}_{filename}"] = p
    if OUTPUT.exists():
        raise FileExistsError("Output identity already exists")
    prefix = OUTPUT.relative_to(ROOT).as_posix() + "/"
    with zipfile.ZipFile(ROOT / "artifacts/history.zip") as archive:
        if any(n.startswith(prefix) for n in archive.namelist()):
            raise FileExistsError("Output identity already used in history")
    return {"proposal_sha256": sha(PROPOSAL), "code_sha256": sha(__file__),
            "inputs": {k: {"path": str(p), "sha256": sha(p)} for k, p in files.items()},
            "counts": {k: len(v) for k, v in cohorts.items()},
            "roles": {"val": "existing fixed selection/calibration validation",
                      "test": "historically observed test, now seen diagnostic development",
                      "unsupported_mosaic": "historically observed unsupported-symptom diagnostic, never calibration/training"},
            "original_split_fields_preserved": True, "pixels_opened": 0,
            "output": str(OUTPUT), "budget_seconds": 600, "environment": environment()}


def check_closure(path, identity):
    closure = json.loads(Path(path).read_text(encoding="utf8"))
    for key in ("proposal_sha256", "code_sha256", "inputs", "output", "budget_seconds", "environment"):
        if closure.get(key) != identity[key]:
            raise ValueError("Independent execution closure mismatch: " + key)
    if closure.get("execution_allowed") is not True:
        raise ValueError("Independent execution closure does not permit execution")
    judgment = Path(closure["judgment_path"])
    if sha(judgment) != closure["judgment_sha256"]:
        raise ValueError("Method judgment identity changed")
    return closure


def calibrate_validation(values, rows, labels):
    import numpy as np
    from scripts.train_radish_pilot import accepted, calibrate_logits, probabilities

    if len(rows) != 601 or len(values) != 601 or any(r["split"] != "val" for r in rows):
        raise ValueError("Calibration permits only complete601 fixed validation rows")
    truth = np.asarray([labels.index(r["label"]) for r in rows])
    gate = calibrate_logits(values, truth)
    gate["feasible_grid_found"] = gate["accepted_supported"] >= 30 and gate["accepted_accuracy"] >= .98
    gate["historical_returned_accepted_supported"] = gate["accepted_supported"]
    prob = probabilities(values, gate)
    keep = accepted(prob, gate)
    gate["accepted_supported"] = int(keep.sum())
    gate["coverage"] = float(keep.mean())
    gate["accepted_accuracy"] = float((prob.argmax(1)[keep] == truth[keep]).mean()) if keep.any() else None
    return gate


def per_group(values, rows, labels, gate, *, unknown=False):
    import numpy as np
    from scripts.train_radish_pilot import accepted, probabilities

    prob = probabilities(values, gate)
    pred, keep = prob.argmax(1), accepted(prob, gate)
    result = {}
    for group in sorted({r["group"] for r in rows}):
        ids = np.asarray([i for i, r in enumerate(rows) if r["group"] == group])
        entry = {"images": len(ids), "accepted": int(keep[ids].sum()), "coverage": float(keep[ids].mean())}
        if unknown:
            entry["unsupported_false_accept_rate"] = entry["coverage"]
        else:
            correct = np.asarray([pred[i] == labels.index(rows[i]["label"]) for i in ids])
            entry["accuracy"] = float(correct.mean())
            entry["accepted_accuracy"] = float(correct[keep[ids]].mean()) if keep[ids].any() else None
        result[group] = entry
    return result


def worker(output):
    # Only the supervised worker imports ML code and touches the GPU.
    import numpy as np
    import torch
    from PIL import Image
    from ml.agrivision_ml.inference import Predictor
    from ml.agrivision_ml.preprocessing.images import decode_rgb
    from scripts.train_radish_pilot import evaluate_logits

    torch.set_num_threads(4)
    identity = json.loads((output / "execution-plan.json").read_text(encoding="utf8"))
    if identity["environment"] != environment():
        raise ValueError("Worker environment changed")
    for entry in identity["inputs"].values():
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Input changed after approved launch")
    proposal = json.loads(PROPOSAL.read_text(encoding="utf8"))
    cohorts = validate_cohorts(read_csv(identity["inputs"]["manifest"]["path"]),
                                read_csv(identity["inputs"]["unknown"]["path"]))
    all_results, arrays, gates = {}, {}, {}
    started = time.monotonic()
    for candidate in proposal["candidate_bundles"]:
        bundle = ROOT / candidate["path"]
        name = bundle.name
        target = output / name
        target.mkdir()
        predictor = Predictor(bundle, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        arrays[name] = {}
        for split, rows in cohorts.items():
            logits, paths = [], []
            for first in range(0, len(rows), 8):
                batch = []
                for row in rows[first:first + 8]:
                    path = path_in_source(row["path"])
                    content = path.read_bytes()
                    if hashlib.sha256(content).hexdigest() != row["sha256"]:
                        raise ValueError("Original photo SHA changed")
                    from io import BytesIO
                    with Image.open(BytesIO(content)) as header:
                        if header.width * header.height > 25_000_000:
                            raise ValueError("Photo exceeds 25MP reviewed limit")
                    with decode_rgb(content) as image:
                        batch.append(predictor.transform(image))
                    paths.append(row["path"])
                with torch.inference_mode():
                    result = predictor.model(torch.stack(batch).to(predictor.device)).cpu().numpy()
                if not np.isfinite(result).all():
                    raise ValueError("Nonfinite model output")
                logits.append(result)
            values = np.concatenate(logits)
            arrays[name][split] = values
            raw_prob = np.exp(values - values.max(1, keepdims=True))
            raw_prob /= raw_prob.sum(1, keepdims=True)
            np.savez(target / (split + "-raw-logits.npz"), logits=values, raw_probabilities=raw_prob,
                     paths=np.asarray(paths), sha256=np.asarray([r["sha256"] for r in rows]))
            if split == "val":
                gate = calibrate_validation(values, rows, predictor.labels)
                gates[name] = gate
                write(target / "calibration-before-seen-cohorts.json", {"calibration": gate,
                      "val_raw_logits_sha256": sha(target / "val-raw-logits.npz"),
                      "test_or_mosaic_used_for_gate": False})
            print(json.dumps({"candidate": name, "cohort": split, "frames": len(rows),
                              "raw_predictions_saved": True}), flush=True)
        torch.cuda.synchronize()
        all_results[name] = {"labels": predictor.labels, "weights_sha256": candidate["weights_sha256"],
            "metadata_sha256": candidate["metadata_sha256"],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        del predictor
        torch.cuda.empty_cache()
    # Freeze every candidate's raw predictions before calculating the new
    # seen-test/mosaic summary. Neither cohort can alter a gate or checkpoint.
    hashes = {str(p.relative_to(output)): sha(p) for p in sorted(output.glob("*/*-raw-logits.npz"))}
    write(output / "all-predictions-before-comparison.json", hashes)
    for name, result in all_results.items():
        result["calibration"] = gates[name]
        for split, rows in cohorts.items():
            unknown = split == "unsupported_mosaic"
            truth = None if unknown else np.asarray([result["labels"].index(r["label"]) for r in rows])
            result[split] = evaluate_logits(arrays[name][split], truth, gates[name], result["labels"],
                                            rows, output / name / (split + "-predictions.csv"), unsupported=unknown)
            result[split]["per_declared_group"] = per_group(arrays[name][split], rows, result["labels"], gates[name], unknown=unknown)
        result["groups"] = {k: len({r["group"] for r in v}) for k, v in cohorts.items()}
    write(output / "result.json", {"scope": identity["roles"], "candidates": all_results,
        "elapsed_worker_seconds": time.monotonic() - started,
        "no_weight_updates": True, "existing_bundles_modified": False,
        "fresh_independent_final_validation": False, "normal_api_promotion": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=["plan", "execute", "_worker"], default="plan")
    parser.add_argument("--closure", type=Path)
    args = parser.parse_args()
    if args.stage == "_worker":
        if os.environ.get("AGRIVISION_R07_RADISH_WORKER") != "1":
            parser.error("Worker only starts under its reviewed supervisor")
        try:
            worker(OUTPUT)
        except Exception as exc:
            import traceback
            write(OUTPUT / "failure.json", {"error": type(exc).__name__, "traceback": traceback.format_exc()})
            raise
        return
    identity = plan()
    if args.stage == "plan":
        print(json.dumps(identity, ensure_ascii=True))
        return
    if args.closure is None:
        parser.error("execute requires an independent closure")
    approved_closure = check_closure(args.closure, identity)
    gpu_lock = ROOT / ".cache/r07-gpu-owner.lock"
    with gpu_lock.open("x", encoding="utf8") as f:
        json.dump({"owner_pid": os.getpid(), "task": "r07-radish-seen-case"}, f)
    started = time.monotonic()
    try:
        OUTPUT.mkdir(parents=True)
        write(OUTPUT / "execution-plan.json", identity)
        write(OUTPUT / "approved-execution-closure.json", approved_closure)
        write(OUTPUT / "review-source-identities.json", {
            "proposal_path": str(PROPOSAL), "proposal_sha256": sha(PROPOSAL),
            "closure_path": str(args.closure.resolve()), "closure_sha256": sha(args.closure),
            "judgment_path": approved_closure["judgment_path"],
            "judgment_sha256": approved_closure["judgment_sha256"]})
        result = subprocess.run([sys.executable, "-m", "scripts.radish_seen_case_evaluation", "_worker"],
            cwd=ROOT, env={**os.environ, "AGRIVISION_R07_RADISH_WORKER": "1"}, timeout=600, check=False)
        write(OUTPUT / "process-receipt.json", {"exit_code": result.returncode,
            "supervised_seconds": time.monotonic() - started, "timeout": False})
        if result.returncode:
            raise SystemExit(result.returncode)
    except subprocess.TimeoutExpired:
        write(OUTPUT / "process-receipt.json", {"timeout": True,
            "supervised_seconds": time.monotonic() - started, "status": "resource_incomplete"})
        raise
    finally:
        gpu_lock.unlink()


if __name__ == "__main__":
    main()
