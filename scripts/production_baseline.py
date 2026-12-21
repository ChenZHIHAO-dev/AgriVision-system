"""Local proxy baseline for the packages that match the production model versions.

Freezes an evaluation protocol, then measures existing model packages on a CPU with the same
image-entry processing as the API. Every class score of every image is kept. The script never
trains, uploads, deploys, activates or modifies a model package, and it never opens a sealed
test split: pools are fixed in the configuration and a sealed pool is only counted.

Protocol -> measure -> report, each step explicit:

    python scripts/production_baseline.py plan --assets-root <checkout with artifacts/ and data/>
    python scripts/production_baseline.py freeze --assets-root ... --output <new directory>
    python scripts/production_baseline.py measure --protocol <directory>/protocol.json
    python scripts/production_baseline.py report --protocol <directory>/protocol.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
# Run as a script, the interpreter puts scripts/ first; the shared model and API modules live under the root.
for folder in (ROOT, ROOT / "services/api"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

SCORING_FILES = [
    "scripts/production_baseline.py",
    "ml/agrivision_ml/inference.py",
    "ml/agrivision_ml/augmentation.py",
    "ml/agrivision_ml/model.py",
    "ml/agrivision_ml/preprocessing/images.py",
    "ml/agrivision_ml/train.py",
    "services/api/app/imaging.py",
]
MEASURED_POOLS = {"A", "B"}
COUNTED_POOLS = {"T"}
UNKNOWN = "unknown"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def peak_rss_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        # Declared types keep the 64-bit process handle from being truncated.
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        get_process = ctypes.windll.psapi.GetProcessMemoryInfo
        get_process.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        get_process.restype = wintypes.BOOL
        ok = get_process(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return int(counters.PeakWorkingSetSize) if ok else None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def package_identity(folder):
    metadata = load_json(folder / "metadata.json")
    return {
        "version": metadata["version"], "labels": metadata["labels"], "architecture": metadata["architecture"],
        "input_size": metadata["input_size"], "resize": metadata.get("resize", "stretch"),
        "temperature": metadata.get("temperature", 1.0), "threshold": metadata["threshold"],
        "margin": metadata["margin"], "validated": metadata.get("validated"),
        "development_only": metadata.get("development_only"),
        "weights_sha256": digest(folder / "weights.pt"),
        "metadata_sha256": digest(folder / "metadata.json"),
    }


def load_config(path, assets_root):
    config = load_json(path)
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported production-baseline configuration")
    config["config_path"] = Path(path)
    config["config_sha256"] = digest(path)
    config["assets_root"] = Path(assets_root).resolve()
    return config


def package_folder(config, name):
    return config["assets_root"] / config["packages"][name]["bundle"]


def check_packages(config):
    """Refuse a package whose version or weights differ from the recorded production-matched package."""
    identities = {}
    for name, package in config["packages"].items():
        identity = package_identity(package_folder(config, name))
        expected = package["matched_package"]
        if (identity["version"] != expected["version"]
                or identity["weights_sha256"] != expected["weights_sha256"]):
            raise ValueError(f"Package {name} does not match the recorded production-matched package")
        metadata = load_json(package_folder(config, name) / "metadata.json")
        manifest = config.get("exposure_manifests", {}).get(name)
        if manifest and metadata.get("manifest_sha256") != digest(config["assets_root"] / manifest):
            raise ValueError(f"Training manifest does not match the package metadata: {name}")
        identities[name] = identity
    return identities


def select_rows(config, run):
    """Choose the manifest rows of one run and carry the declared strata columns, without opening images."""
    path = config["assets_root"] / run["manifest"]
    strata = {}
    if run.get("strata_from"):
        with (config["assets_root"] / run["strata_from"]).open(encoding="utf-8-sig", newline="") as stream:
            for extra in csv.DictReader(stream):
                strata.setdefault(extra["path"], {key: extra.get(key, "") for key in run["strata"]})
    rights = {}
    if run.get("rights_from"):
        rights = {row["path"]: row for row in read_rows(config["assets_root"] / run["rights_from"])}
    rows = [{**row, "strata": strata.get(row["path"], {}),
             "rights": rights.get(row["path"], row)}
            for row in read_rows(path) if run.get("split") is None or row["split"] == run["split"]]
    if run.get("where"):
        # A stratum value that the manifest does not record is kept only when it is the required value.
        rows = [row for row in rows if all(row["strata"].get(key) == value for key, value in run["where"].items())]
    if run.get("limit"):
        rows = sorted(rows, key=lambda row: row["sha256"])[:run["limit"]]
    return path, rows


def input_hashes(config):
    paths = set(config["exposure_manifests"].values())
    for manifest in config["exposure_manifests"].values():
        sources = Path(manifest).with_name("sources.csv").as_posix()
        if (config["assets_root"] / sources).is_file():
            paths.add(sources)
    for run in config["runs"]:
        paths.add(run["manifest"])
        paths.update(run[key] for key in ("strata_from", "rights_from") if run.get(key))
    paths.update(config.get("evaluation_evidence", []))
    return {name: digest(config["assets_root"] / name) for name in sorted(paths)}


def validate_truth(run, rows, labels):
    if run.get("truth") != UNKNOWN:
        missing = sorted({row["label"] for row in rows} - set(labels))
        if missing:
            raise ValueError(f"Task labels do not match {run['id']}: {missing}")


def evaluation_authorized(config, row):
    rights = row["rights"]
    return (rights.get("license") in config.get("evaluation_licenses", [])
            and rights.get("rights_status", "").lower() not in {"unknown", "pending", "pending_review"}
            and str(rights.get("auto_screened_pending_human", "")).lower() != "true")


def environment_identity():
    import numpy
    import PIL
    import torch

    return {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": numpy.__version__, "pillow": PIL.__version__}


def class_counts(rows):
    images, groups = Counter(), defaultdict(set)
    for row in rows:
        images[row["label"]] += 1
        groups[row["label"]].add(row["group"])
    return [{"label": label, "images": images[label], "groups": len(groups[label])} for label in sorted(images)]


def train_exposure(config):
    """Image hashes that appear in the train split of any measured model's training manifest."""
    exposed = defaultdict(set)
    for model, manifest in config["exposure_manifests"].items():
        sources_path = (config["assets_root"] / manifest).with_name("sources.csv")
        sources = {row["path"]: row for row in read_rows(sources_path)} if sources_path.is_file() else {}
        for row in read_rows(config["assets_root"] / manifest):
            if row["split"] == "train":
                for value in (row["sha256"], row.get("source_sha256"),
                              sources.get(row["path"], {}).get("source_sha256")):
                    if value:
                        exposed[value].add(model)
    return exposed


def decide(scores, labels, metadata):
    """The API acceptance rule of the production build: threshold, margin and rejection labels."""
    from ml.agrivision_ml.inference import rejection_indices

    if metadata.get("ood") is not None:
        raise ValueError("This baseline does not score packages with an OOD configuration")
    rejected = {labels[index] for index in rejection_indices(metadata)}
    first, second = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:2]
    accepted = scores[first] >= metadata["threshold"] and scores[first] - scores[second] >= metadata["margin"]
    reason = None
    if labels[first] in rejected:
        accepted, reason = False, "rejection_label"
    elif not accepted:
        reason = "confidence"
    return {"predicted": labels[first], "top": scores[first], "second": scores[second],
            "accepted": accepted, "rejection_reason": reason}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def slice_summary(records):
    """Descriptive counts of one stratum: images, groups, top-1 result, coverage and per-label recall."""
    accepted = [record for record in records if record["accepted"]]
    correct = [record for record in accepted if record["correct"]]
    known = [record for record in records if record["truth"] != UNKNOWN]
    recall = defaultdict(lambda: [0, 0])
    for record in known:
        recall[record["truth"]][1] += 1
        recall[record["truth"]][0] += record["correct"]
    return {
        "images": len(records), "groups": len({record["group"] for record in records}),
        "known_images": len(known),
        "top1_correct": sum(record["correct"] for record in known),
        "top1_accuracy": ratio(sum(record["correct"] for record in known), len(known)),
        "accepted": len(accepted), "coverage": ratio(len(accepted), len(records)),
        "accepted_correct": len(correct), "accepted_accuracy": ratio(len(correct), len(accepted)),
        "recall_by_label": {label: ratio(values[0], values[1]) for label, values in sorted(recall.items())},
    }


def score(records, labels, truth_kind):
    """Metrics over the full model label list; a class without truth images is reported as absent."""
    import numpy as np

    from ml.agrivision_ml.train import metrics as confusion_metrics

    groups = None  # A manifest grouping key alone does not establish capture identity.
    if truth_kind == UNKNOWN:
        # An unknown input has no truth class, so it has no confusion matrix.
        accepted = [record for record in records if record["accepted"]]
        return {"images": len(records), "groups": groups,
                "accepted_as_known": len(accepted), "false_accept_rate": ratio(len(accepted), len(records)),
                "accepted_as": dict(Counter(record["predicted"] for record in accepted))}
    index = {label: position for position, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for record in records:
        matrix[index[record["truth"]]][index[record["predicted"]]] += 1
    result = confusion_metrics(matrix)
    present = [label for label, count in zip(labels, result["counts"]) if count]
    absent = [label for label, count in zip(labels, result["counts"]) if not count]
    healthy = [label for label in labels if label == "healthy"]
    diseased = [record for record in records if healthy and record["truth"] != "healthy"]
    healthy_records = [record for record in records if record["truth"] == "healthy"]
    return {
        "images": len(records), "groups": groups,
        "top1_accuracy": result["accuracy"],
        "macro_f1_all_model_classes": result["macro_f1"] if not absent else None,
        "classes_with_truth": present, "classes_without_truth": absent,
        "macro_f1_classes_with_truth": float(np.mean([result["f1"][index[label]] for label in present])) if present else None,
        "per_class": [{"label": label, "images": result["counts"][position],
                       "recall": result["recall"][position] if result["counts"][position] else None,
                       "precision": result["precision"][position] if result["counts"][position] else None}
                      for position, label in enumerate(labels)],
        "confusion_matrix": result["confusion_matrix"],
        "rejected": sum(not record["accepted"] for record in records),
        "rejected_rate": ratio(sum(not record["accepted"] for record in records), len(records)),
        "coverage": ratio(sum(record["accepted"] for record in records), len(records)),
        "accepted_correct": sum(record["accepted"] and record["correct"] for record in records),
        "accepted_accuracy": ratio(sum(record["accepted"] and record["correct"] for record in records),
                                   sum(record["accepted"] for record in records)),
        "error_accept_rate": ratio(sum(record["accepted"] and not record["correct"] for record in records), len(records)),
        "diseased_top1_healthy": sum(record["predicted"] == "healthy" for record in diseased) if healthy else None,
        "diseased_accepted_healthy": sum(record["predicted"] == "healthy" and record["accepted"] for record in diseased) if healthy else None,
        "diseased_accepted_healthy_rate": ratio(
            sum(record["predicted"] == "healthy" and record["accepted"] for record in diseased), len(diseased)) if healthy else None,
        "healthy_top1_diseased": sum(record["predicted"] != "healthy" for record in healthy_records) if healthy else None,
        "healthy_accepted_diseased": sum(record["predicted"] != "healthy" and record["accepted"] for record in healthy_records) if healthy else None,
        "healthy_accepted_diseased_rate": ratio(
            sum(record["predicted"] != "healthy" and record["accepted"] for record in healthy_records),
            len(healthy_records)) if healthy else None,
    }


def protocol_content(config):
    identities = check_packages(config)
    runs = []
    for run in config["runs"]:
        path, rows = select_rows(config, run)
        if run["pool"] in MEASURED_POOLS:
            validate_truth(run, rows, identities[run["model"]]["labels"])
        eligible = [row for row in rows if evaluation_authorized(config, row)]
        runs.append({**run, "manifest_sha256": digest(path), "images": len(rows),
                     "rights_eligible_images": len(eligible), "classes": class_counts(rows)})
    config_name = config["config_path"].resolve().relative_to(ROOT).as_posix()
    scoring = {name: digest(ROOT / name) for name in [*SCORING_FILES, config_name]}
    return {
        "schema_version": 2,
        "scope": ("Local proxy diagnostic on a CPU. It is not a production measurement, not a formal acceptance "
                  "and not a release decision. Sealed pools are counted only."),
        "assets_root": str(config["assets_root"]), "threads": config["threads"], "warmup": config["warmup"],
        "packages": identities,
        "preprocessing": ("API entry first (EXIF orientation, RGB, quality check, longest side 2400, JPEG quality 90); "
                          "images failing the quality check are not sent to the model. Then each package's own "
                          "input_size, resize and ImageNet normalisation from its metadata.json."),
        "decision_rule": "Accept when the top score reaches threshold and leads the second score by margin, "
                         "and the top label is not a rejection label. No OOD score is used.",
        "exposure_rule": "An image whose bytes appear in the train split of any measured model's training "
                         "manifest is excluded from the scored set and counted.",
        "config": config_name, "scoring_files_sha256": scoring,
        "input_files_sha256": input_hashes(config), "environment": environment_identity(),
        "runs": runs,
    }


def freeze(config, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Refusing to write a protocol into a non-empty directory")
    state = subprocess.run(["git", "status", "--porcelain", "--", *SCORING_FILES, str(config["config_path"])],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if state:
        raise ValueError("Commit the scoring files before freezing the protocol")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    protocol = {"scoring_commit": commit, **protocol_content(config)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    return protocol


def load_protocol(path):
    protocol = load_json(path)
    if protocol.get("config") is None or protocol.get("assets_root") is None:
        raise ValueError("Protocol is missing its configuration or assets root")
    config = load_config(ROOT / protocol["config"], protocol["assets_root"])
    if protocol.get("schema_version") != 2:
        raise ValueError("Legacy protocol is audit-only; freeze a new protocol before measuring")
    for name, expected in protocol["scoring_files_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Scoring file changed since the protocol was frozen: {name}")
    identities = check_packages(config)
    for run in protocol["runs"]:
        if digest(config["assets_root"] / run["manifest"]) != run["manifest_sha256"]:
            raise ValueError(f"Manifest changed since the protocol was frozen: {run['id']}")
    if identities != protocol["packages"]:
        raise ValueError("A model package changed since the protocol was frozen")
    if input_hashes(config) != protocol["input_files_sha256"]:
        raise ValueError("An exposure, source, rights or evaluation evidence input changed")
    if environment_identity() != protocol["environment"]:
        raise ValueError("The CPU or software environment changed since freezing")
    return protocol, config


def measure_run(protocol, config, run_id, output):
    run = next(item for item in protocol["runs"] if item["id"] == run_id)
    if run["pool"] not in MEASURED_POOLS:
        raise ValueError(f"Pool {run['pool']} is counted only and cannot be measured")
    import torch

    from ml.agrivision_ml.inference import Predictor

    from app.imaging import prepare_image

    torch.set_num_threads(config["threads"])
    torch.manual_seed(0)
    folder = output / run_id
    folder.mkdir(parents=True, exist_ok=False)
    rss_before = peak_rss_bytes()
    predictor = Predictor(package_folder(config, run["model"]), "cpu")
    rss_loaded = peak_rss_bytes()
    _, rows = select_rows(config, run)
    validate_truth(run, rows, predictor.labels)
    exposed = train_exposure(config)
    data_root = (config["assets_root"] / run["data_root"]).resolve()
    records, failed, retaken, warmed = [], 0, 0, 0
    started = perf_counter()
    for row in rows:
        source = (data_root / row["path"]).resolve()
        identity = row.get(run.get("identity", "sha256"), "")
        record = {"identity": identity, "path": row["path"], "group": row["group"], "label": row["label"],
                  "truth": UNKNOWN if run.get("truth") == UNKNOWN else row["label"], "strata": row["strata"],
                  "exposed_to": sorted(exposed.get(identity, ()))}
        if not evaluation_authorized(config, row):
            record["status"] = "rights_not_authorized"
            records.append(record)
            continue
        if record["exposed_to"]:
            record["status"] = "training_exposed"
            records.append(record)
            continue
        entry = perf_counter()
        try:
            if not source.is_relative_to(data_root) or not source.is_file():
                raise ValueError("Image missing or outside the declared data root")
            if digest(source) != identity:
                raise ValueError("Image bytes do not match the manifest SHA256")
            raw_content = source.read_bytes()
            content, quality = prepare_image(raw_content)
        except (ValueError, OSError):
            failed += 1
            record["status"] = "unreadable"
            records.append(record)
            continue
        record["entry_ms"] = (perf_counter() - entry) * 1000
        if quality["issues"]:
            retaken += 1
            record["status"] = "needs_retake"
            records.append(record)
            continue
        if warmed < config["warmup"]:
            # Warm up on authorized bytes, then measure the same image and keep its full vector.
            for _ in range(config["warmup"]):
                predictor.probabilities(BytesIO(content))
                warmed += 1
            entry = perf_counter()
            content, quality = prepare_image(source.read_bytes())
            record["entry_ms"] = (perf_counter() - entry) * 1000
        begin = perf_counter()
        try:
            scores = predictor.probabilities(BytesIO(content))
        except (RuntimeError, ValueError, OSError):
            failed += 1
            record["status"] = "model_error"
            records.append(record)
            continue
        record["model_ms"] = (perf_counter() - begin) * 1000
        record["total_ms"] = record["entry_ms"] + record["model_ms"]
        record.update(scores=scores, status="scored", **decide(scores, predictor.labels, predictor.metadata))
        # An unknown input is correct when it is not accepted; a known one when the top label is its truth.
        record["correct"] = not record["accepted"] if record["truth"] == UNKNOWN else record["predicted"] == record["label"]
        records.append(record)
    elapsed = perf_counter() - started
    scored = [record for record in records if record["status"] == "scored"]
    independent = [record for record in scored if not record["exposed_to"]]
    slices = defaultdict(list)
    for record in independent:
        slices[record["strata"].get(run["strata"][0], "") if run.get("strata") else "all"].append(record)
    summary = {
        "run": run["id"], "model": run["model"], "pool": run["pool"], "truth": run.get("truth", "known"),
        "basis": run.get("basis"),
        "group_identity": run.get("group_identity", "unverified"),
        "package": {key: protocol["packages"][run["model"]][key] for key in ("version", "weights_sha256", "labels")},
        "manifest": run["manifest"], "manifest_sha256": run["manifest_sha256"],
        "scoring_commit": protocol["scoring_commit"], "threads": config["threads"],
        "device": "cpu", "torch": torch.__version__,
        "listed_images": len(rows), "measured_images": len(scored),
        "excluded_in_train_split": sum(r["status"] == "training_exposed" for r in records),
        "needs_retake": retaken, "failed_requests": failed,
        "statuses": dict(Counter(record["status"] for record in records)),
        "elapsed_seconds": elapsed,
        "latency_ms": {name: {"p50": quantile([record[name] for record in independent], .5),
                              "p95": quantile([record[name] for record in independent], .95)}
                       for name in ("entry_ms", "model_ms", "total_ms")},
        "peak_rss_bytes": {"before_model_load": rss_before, "after_model_load": rss_loaded,
                           "peak": peak_rss_bytes()},
        "all_measured": slice_summary(scored),
        "score": score(independent, predictor.labels, run.get("truth", "known")),
        "slices": {name: slice_summary(items) for name, items in sorted(slices.items())},
    }
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def measure(protocol_path, run_id):
    protocol, config = load_protocol(protocol_path)
    output = Path(protocol_path).resolve().parent
    ids = [run["id"] for run in protocol["runs"] if run["pool"] in MEASURED_POOLS and (run_id is None or run["id"] == run_id)]
    if not ids:
        raise ValueError("No measured run matches")
    if run_id is None:
        # One process per run keeps the peak memory of each model separate.
        for name in ids:
            subprocess.run([sys.executable, __file__, "measure", "--protocol", str(protocol_path), "--run", name], check=True)
        return None
    summary = measure_run(protocol, config, run_id, output)
    print(json.dumps({key: summary[key] for key in ("run", "measured_images", "excluded_in_train_split", "needs_retake",
                                                    "failed_requests", "latency_ms")}, ensure_ascii=False))
    return summary


def report(protocol_path):
    protocol, _ = load_protocol(protocol_path)
    output = Path(protocol_path).resolve().parent
    lines = ["# 代理基线测量输出", "", f"评分提交：`{protocol['scoring_commit']}`", "",
             "| 运行 | 模型 | 包版本 | 池 | 清单图片 | 实测 | 训练暴露剔除 | 补拍 | 失败 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    counted = []
    for run in protocol["runs"]:
        if run["pool"] in COUNTED_POOLS:
            counted.append(run)
            continue
        path = output / run["id"] / "summary.json"
        if not path.is_file():
            lines.append(f"| {run['id']} | {run['model']} | - | {run['pool']} | {run['images']} | 未测 | - | - | - |")
            continue
        summary = load_json(path)
        lines.append(f"| {run['id']} | {run['model']} | {summary['package']['version']} | {run['pool']} | "
                     f"{summary['listed_images']} | {summary['measured_images']} | {summary['excluded_in_train_split']} | "
                     f"{summary['needs_retake']} | {summary['failed_requests']} |")
    lines += ["", "## 只计数的池", "", "| 运行 | 清单 | 图片 | 类别数 |", "| --- | --- | --- | --- |"]
    lines += [f"| {run['id']} | {run['manifest']} | {run['images']} | {len(run['classes'])} |" for run in counted]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def plan(config):
    planned = []
    for run in config["runs"]:
        rows = select_rows(config, run)[1]
        planned.append({key: run[key] for key in ("id", "model", "pool")} | {"images": len(rows), "classes": class_counts(rows)})
    return planned


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("plan", "freeze", "measure", "report"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/models/production-baseline.json")
    parser.add_argument("--assets-root", help="Checkout that holds artifacts/ and data/; read only")
    parser.add_argument("--output", type=Path, help="New directory for the frozen protocol")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--run", help="One run id; omitted, every measured run in its own process")
    args = parser.parse_args(argv)
    if args.stage in ("plan", "freeze"):
        if not args.assets_root:
            parser.error("--assets-root is required")
        config = load_config(args.config, args.assets_root)
        if args.stage == "plan":
            print(json.dumps(plan(config), ensure_ascii=False, indent=2))
        else:
            if not args.output:
                parser.error("--output is required")
            protocol = freeze(config, args.output)
            print(json.dumps({"scoring_commit": protocol["scoring_commit"], "runs": len(protocol["runs"])}, ensure_ascii=False))
    elif args.stage == "measure":
        measure(args.protocol, args.run)
    else:
        print(report(args.protocol))


if __name__ == "__main__":
    main()
