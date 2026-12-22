"""Local proxy baseline for the packages that match the production model versions.

Freezes an evaluation protocol, then measures existing model packages on a CPU with the same
image-entry processing as the API. Every class score of every image is kept. The script never
trains, uploads, deploys, activates or modifies a model package, and it never opens a sealed
test split: pools are fixed in the configuration and a sealed pool is only counted.

Real input operations remain paused until separately approved. Authorized interface only:
No configuration read is permitted without the paired, admitted access receipt.

    python scripts/production_baseline.py plan --assets-root <approved checkout> --access-approval <approved receipt> --access-approval-sha256 <fixed digest>
    python scripts/production_baseline.py freeze --assets-root ... --access-approval ... --access-approval-sha256 ... --output <exact approved new directory>
    python scripts/production_baseline.py measure --protocol <exact approved protocol.json> --access-approval ... --access-approval-sha256 ...
    python scripts/production_baseline.py report --protocol <exact approved protocol.json> --access-approval ... --access-approval-sha256 ...
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, namedtuple
import csv
from contextlib import contextmanager
import hashlib
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
# Run as a script, the interpreter puts scripts/ first; the shared model and API modules live under the root.
for folder in (ROOT, ROOT / "services/api"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from scripts.production_baseline_access import (
    AccessApproval, AccessBoundaryError, ReceiptSnapshot, approval, bounded_input_content, counted_run,
    input_content, input_entry, input_hash,
    protocol_path_scope, read_access_reference, valid_sha,
)

SCORING_FILES = [
    "scripts/production_baseline.py",
    "scripts/production_baseline_access.py",
    "ml/agrivision_ml/inference.py",
    "ml/agrivision_ml/augmentation.py",
    "ml/agrivision_ml/model.py",
    "ml/agrivision_ml/preprocessing/images.py",
    "ml/agrivision_ml/train.py",
    "services/api/app/imaging.py",
    "services/api/app/models.py",
    "services/api/app/crop_recognition.py",
]
MEASURED_POOLS = {"A", "B"}
COUNTED_POOLS = {"T"}
UNKNOWN = "unknown"
PackageSnapshot = namedtuple("PackageSnapshot", "metadata weights")
MODEL_METADATA_LIMIT_BYTES = 1024 * 1024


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


def read_table_identity(path):
    """Parse and identify exactly the same table bytes."""
    raw = Path(path).read_bytes()
    return list(csv.DictReader(StringIO(raw.decode("utf-8-sig")))), hashlib.sha256(raw).hexdigest()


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


def package_identity_from_metadata(metadata, metadata_sha, weights_sha):
    return {
        "version": metadata["version"], "labels": metadata["labels"], "architecture": metadata["architecture"],
        "input_size": metadata["input_size"], "resize": metadata.get("resize", "stretch"),
        "temperature": metadata.get("temperature", 1.0), "threshold": metadata["threshold"],
        "margin": metadata["margin"], "validated": metadata.get("validated"),
        "development_only": metadata.get("development_only"),
        "weights_sha256": weights_sha, "metadata_sha256": metadata_sha,
    }


def package_identity_from_bytes(snapshot):
    return package_identity_from_metadata(json.loads(snapshot.metadata), hashlib.sha256(snapshot.metadata).hexdigest(),
                                          hashlib.sha256(snapshot.weights).hexdigest())


def checked_package(config, name):
    """Bounded inspection only: no full weights buffer or raw metadata is retained in this cache."""
    checks = config.setdefault("_package_checks", {})
    if name not in checks:
        bundle = config["packages"][name]["bundle"]
        raw = bounded_input_content(config, bundle + "/metadata.json", "metadata", MODEL_METADATA_LIMIT_BYTES)
        metadata = json.loads(raw)
        weights_sha = input_hash(config, bundle + "/weights.pt", "weights")
        checks[name] = {"identity": package_identity_from_metadata(metadata, hashlib.sha256(raw).hexdigest(), weights_sha),
                        "lineage_sha256": metadata.get("manifest_sha256")}
    return checks[name]


def package_snapshot(config, name):
    if config.get("_active_model") != name:
        raise AccessBoundaryError("unknown: a non-active model cannot retain or reopen a full package snapshot")
    snapshot = config.get("_active_package_snapshot")
    if (type(snapshot) is not PackageSnapshot or type(snapshot.metadata) is not bytes
            or type(snapshot.weights) is not bytes):
        raise AccessBoundaryError("unknown: validated package snapshot is missing or invalid; reopening is forbidden")
    return snapshot


def capture_run_snapshot(protocol, config, run_id):
    """Explicitly capture only the admitted positive run after complete protocol validation/preflight."""
    if (config.get("_snapshot_protocol_fingerprint") != protocol_fingerprint(protocol)
            or config.get("_active_run_id") != run_id):
        raise AccessBoundaryError("unknown: snapshot capture requires the active validated run")
    run = next(item for item in protocol["runs"] if item["id"] == run_id)
    if (run["pool"] not in MEASURED_POOLS or frozen_authorization_count(run) == 0
            or config.get("_active_model") != run["model"]):
        raise AccessBoundaryError("unknown: count-only or non-active run cannot capture a full package")
    if config.get("_active_package_snapshot") is None:
        bundle = config["packages"][run["model"]]["bundle"]
        metadata = bounded_input_content(config, bundle + "/metadata.json", "metadata", MODEL_METADATA_LIMIT_BYTES)
        weights = input_content(config, bundle + "/weights.pt", "weights")
        if type(metadata) is not bytes or type(weights) is not bytes:
            raise AccessBoundaryError("unknown: immutable package bytes required")
        snapshot = PackageSnapshot(metadata, weights)
        if (package_identity_from_bytes(snapshot) != protocol["packages"][run["model"]]
                or package_identity_from_bytes(snapshot) != checked_package(config, run["model"])["identity"]):
            raise AccessBoundaryError("unknown: captured bytes differ from the validated package identity")
        config["_active_package_snapshot"] = snapshot
    return validated_package_snapshot(protocol, config, run["model"])


def package_identity(config, name):
    return checked_package(config, name)["identity"]


def approved_input_bytes(config, path, role):
    if role not in {"metadata", "weights"}:
        return input_content(config, path, role)
    matched = [name for name in measured_models(config)
               if path == config["packages"][name]["bundle"] + ("/metadata.json" if role == "metadata" else "/weights.pt")]
    if len(matched) != 1:
        raise AccessBoundaryError("unknown: model input has no unique package binding")
    entry = input_entry(config, path, role)
    if config.get("_active_model") == matched[0] and config.get("_active_package_snapshot") is not None:
        raw = getattr(package_snapshot(config, matched[0]), role)
    elif role == "metadata":
        raw = bounded_input_content(config, path, role, MODEL_METADATA_LIMIT_BYTES)
    else:
        raise AccessBoundaryError("unknown: non-active weights may be streamed but not returned as full bytes")
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise AccessBoundaryError("unknown: package snapshot differs from the approved input identity")
    return raw


def approved_input_hash(config, path, role):
    if role not in {"metadata", "weights"}:
        return hashlib.sha256(input_content(config, path, role)).hexdigest()
    matched = [name for name in measured_models(config)
               if path == config["packages"][name]["bundle"] + ("/metadata.json" if role == "metadata" else "/weights.pt")]
    if len(matched) != 1:
        raise AccessBoundaryError("unknown: model input has no unique identity binding")
    actual = checked_package(config, matched[0])["identity"][role + "_sha256"]
    if actual != input_entry(config, path, role)["sha256"]:
        raise AccessBoundaryError("unknown: cached streamed identity differs from the approved role")
    return actual


def validated_package_snapshot(protocol, config, name):
    if config.get("_snapshot_protocol_fingerprint") != protocol_fingerprint(protocol):
        raise AccessBoundaryError("unknown: package snapshot is not bound to this validated protocol")
    snapshot = package_snapshot(config, name)
    bundle = config["packages"][name]["bundle"]
    for role, suffix in (("metadata", "/metadata.json"), ("weights", "/weights.pt")):
        approved_input_bytes(config, bundle + suffix, role)
    identity = package_identity_from_bytes(snapshot)
    expected = config["packages"][name]["matched_package"]
    if (identity != protocol.get("packages", {}).get(name) or identity["version"] != expected["version"]
            or identity["weights_sha256"] != expected["weights_sha256"]):
        raise AccessBoundaryError("unknown: protocol or package identity differs from the captured bytes")
    return snapshot


def predictor_from_snapshot(protocol, config, name):
    snapshot = validated_package_snapshot(protocol, config, name)
    from ml.agrivision_ml.inference import Predictor

    return Predictor.from_package_bytes(snapshot.metadata, snapshot.weights, "cpu")


def load_config(path, assets_root, access_reference=None, access_snapshot=None):
    if access_reference is None or (access_snapshot is not None and not isinstance(access_snapshot, ReceiptSnapshot)):
        raise AccessBoundaryError("unknown: configuration requires an explicit admitted receipt before any read")
    receipt = access_snapshot if access_snapshot is not None else read_access_reference(access_reference)
    if (not isinstance(receipt, ReceiptSnapshot)
            or receipt.reference != (str(Path(access_reference[0]).resolve()), access_reference[1])):
        raise AccessBoundaryError("unknown: an admitted external receipt snapshot is required")
    path = Path(path).resolve()
    if receipt.get("config_path") != str(path) or receipt.get("assets_root") != str(Path(assets_root).resolve()):
        raise AccessBoundaryError("unknown: configuration path/root is not independently approved")
    raw = path.read_bytes()
    config_sha = hashlib.sha256(raw).hexdigest()
    if config_sha != receipt["config_sha256"]:
        raise AccessBoundaryError("unknown: configuration bytes differ from the approved snapshot identity")
    config = json.loads(raw)
    if config.get("schema_version") != 2:
        raise ValueError("Unsupported production-baseline configuration")
    config["config_path"] = Path(path)
    config["config_sha256"] = config_sha
    config["_config_bytes"] = raw
    config["assets_root"] = Path(assets_root).resolve()
    config.pop("_package_snapshots", None)
    config["_package_checks"] = {}
    config["_active_package_snapshot"] = None
    config["_active_run_id"] = config["_active_model"] = None
    config.pop("_snapshot_protocol_fingerprint", None)
    config["_access_approval"] = AccessApproval(receipt, config_sha, config["assets_root"])
    return config


def measured_models(config):
    return {run["model"] for run in config["runs"] if run["pool"] in MEASURED_POOLS}


def input_dependencies(config):
    """Declared roles only; never discover neighbouring tables or inspect a protected source."""
    runs = [run for run in config["runs"] if run["pool"] in MEASURED_POOLS]
    ids = {run["id"] for run in runs}
    for run in runs:
        if run.get("split") in {"test", "sealed"}:
            raise AccessBoundaryError("unknown: A/B cannot select a protected split")
        yield run["manifest"], "manifest"
        for key, role in (("rights_from", "rights"), ("strata_from", "strata")):
            if run.get(key):
                yield run[key], role
    for model in measured_models(config):
        bundle = config["packages"][model]["bundle"]
        yield bundle + "/metadata.json", "metadata"
        yield bundle + "/weights.pt", "weights"
        if model not in config.get("exposure_manifests", {}):
            raise AccessBoundaryError("unknown: missing approved train-only model-lineage projection")
        yield config["exposure_manifests"][model], "exposure"
        if model in config.get("exposure_sources", {}):
            yield config["exposure_sources"][model], "exposure_sources"
    for binding in config.get("evaluation_authorizations", []):
        if not ids.intersection(binding.get("scope", {}).get("run_ids", [])):
            continue
        for record in [binding.get("source", {}).get("record", {}), *binding.get("evidence", [])]:
            if record.get("path"):
                yield record["path"], "evidence"
        for key, role in (("manifest", "manifest"), ("rights_table", "rights")):
            record = binding.get("scope", {}).get(key, {})
            if record.get("path"):
                yield record["path"], role


def preflight_inputs(config):
    """All-or-nothing role admission before package, table, lineage or evidence content reads."""
    approval(config)
    if len({run["id"] for run in config["runs"]}) != len(config["runs"]):
        raise AccessBoundaryError("unknown: duplicate run identities")
    for run in config["runs"]:
        if run["pool"] in COUNTED_POOLS:
            counted_run(config, run)
        elif run["pool"] not in MEASURED_POOLS:
            raise AccessBoundaryError("unknown: unsupported input pool")
    for name, role in input_dependencies(config):
        entry = input_entry(config, name, role)
        protected = {item[key] for item in config["runs"] if item["pool"] in COUNTED_POOLS
                     for key in ("manifest", "rights_from", "strata_from") if item.get(key)}
        if entry["path"] in protected or (role == "exposure" and not valid_sha(entry.get("lineage_sha256"))):
            raise AccessBoundaryError("unknown: protected source or missing prior model-lineage identity")


def approved_table(config, name, role):
    raw = input_content(config, name, role)
    rows = list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))
    if role in {"manifest", "rights", "strata"} and any(row.get("split") in {"test", "sealed"} for row in rows):
        raise AccessBoundaryError("unknown: approved open projection contradicts its scope")
    if role in {"exposure", "exposure_sources"} and any(row.get("split") != "train" for row in rows):
        raise AccessBoundaryError("unknown: exposure projection must contain train rows only")
    return rows, hashlib.sha256(raw).hexdigest()


def package_folder(config, name):
    return config["assets_root"] / config["packages"][name]["bundle"]


def check_packages(config):
    """Refuse a package whose version or weights differ from the recorded production-matched package."""
    identities = {}
    preflight_inputs(config)
    for name in sorted(measured_models(config)):
        package = config["packages"][name]
        identity = package_identity(config, name)
        expected = package["matched_package"]
        if (identity["version"] != expected["version"]
                or identity["weights_sha256"] != expected["weights_sha256"]):
            raise ValueError(f"Package {name} does not match the recorded production-matched package")
        manifest = config.get("exposure_manifests", {}).get(name)
        # The lineage of an old mixed manifest is a pre-existing approved identity, never freshly hashed.
        if manifest and checked_package(config, name)["lineage_sha256"] != input_entry(config, manifest, "exposure").get("lineage_sha256"):
            raise ValueError(f"Training manifest does not match the package metadata: {name}")
        identities[name] = identity
    return identities


def select_rows(config, run):
    """Choose the manifest rows of one run and carry the declared strata columns, without opening images."""
    if run["pool"] not in MEASURED_POOLS or run.get("split") in {"test", "sealed"}:
        raise AccessBoundaryError("unknown: counted/protected pools have no row-selection path")
    preflight_inputs(config)
    # Admit every dependency of this row operation before opening even an otherwise permitted table.
    refs = [(run["manifest"], "manifest")]
    refs += [(run[key], role) for key, role in (("strata_from", "strata"), ("rights_from", "rights")) if run.get(key)]
    for name, role in refs:
        input_entry(config, name, role)
    path = config["assets_root"] / run["manifest"]
    strata = {}
    if run.get("strata_from"):
        for extra in approved_table(config, run["strata_from"], "strata")[0]:
            strata.setdefault(extra["path"], {key: extra.get(key, "") for key in run["strata"]})
    manifest_rows, manifest_sha = approved_table(config, run["manifest"], "manifest")
    rights, rights_sha = defaultdict(list), None
    if run.get("rights_from"):
        rights_rows, rights_sha = approved_table(config, run["rights_from"], "rights")
        for row in rights_rows:
            rights[row.get("path")].append(row)
    bindings = load_evaluation_bindings(config)
    rows = []
    for row in manifest_rows:
        if run.get("split") is not None and row["split"] != run["split"]:
            continue
        matches = rights.get(row["path"], [])
        associated = matches[0] if len(matches) == 1 else None
        reason = "ambiguous_rights_association" if len(matches) > 1 else "missing_rights_association"
        if associated is not None:
            reason = authorize_evaluation(run, row, associated, manifest_sha, rights_sha, bindings)
        rows.append({**row, "strata": strata.get(row["path"], {}), "rights": associated,
                     "evaluation_authorization": reason})
    if run.get("where"):
        # A stratum value that the manifest does not record is kept only when it is the required value.
        rows = [row for row in rows if all(row["strata"].get(key) == value for key, value in run["where"].items())]
    if run.get("limit"):
        rows = sorted(rows, key=lambda row: row["sha256"])[:run["limit"]]
    return path, rows


def input_hashes(config):
    preflight_inputs(config)
    return {role + ":" + name: approved_input_hash(config, name, role)
            for name, role in sorted(set(input_dependencies(config)))}


def validate_truth(run, rows, labels):
    if run.get("truth") != UNKNOWN:
        missing = sorted({row["label"] for row in rows} - set(labels))
        if missing:
            raise ValueError(f"Task labels do not match {run['id']}: {missing}")


def bound_content(config, record, role="evidence"):
    """A declared file is evidence only when its exact bytes match the binding."""
    raw = approved_input_bytes(config, record["path"], role)
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Evidence identity changed")
    return raw


def load_evaluation_bindings(config):
    """Resolve pre-existing source decisions; this does not issue an authorization."""
    bindings = []
    ids = Counter(item.get("id") for item in config.get("evaluation_authorizations", []))
    for item in config.get("evaluation_authorizations", []):
        scope_ids = item.get("scope", {}).get("run_ids", [])
        if "runs" in config and scope_ids and not set(scope_ids).intersection(
                run["id"] for run in config["runs"] if run["pool"] in MEASURED_POOLS):
            continue
        verified = False
        try:
            source = item["source"]
            scope = item["scope"]
            if (not item["id"] or ids[item["id"]] != 1 or item["decision"] != "allowed"
                    or item["purpose"] != "evaluation" or not source["id"] or not source["version"]
                    or not source["identity"] or not item["evidence"]
                    or not scope["run_ids"] or not scope["labels"]
                    or scope["pool"] not in MEASURED_POOLS):
                raise ValueError("Missing affirmative evaluation decision or scope")
            record = json.loads(bound_content(config, source["record"]))
            if ("rights_status" in record
                    and str(record["rights_status"]).strip().lower() not in {"allowed", "evaluation_allowed"}):
                raise ValueError("Source record does not affirm evaluation rights")
            if str(record[source["version_field"]]) != source["version"]:
                raise ValueError("Declared source version does not match the record")
            if any(record.get(key) != value for key, value in source["identity"].items()):
                raise ValueError("Source version identity does not match")
            for evidence in item["evidence"]:
                bound_content(config, evidence)
            # Scope files must also exist and retain their bound identities.
            for key, role in (("manifest", "manifest"), ("rights_table", "rights")):
                bound_content(config, scope[key], role)
            verified = True
        except (AttributeError, KeyError, TypeError, ValueError, OSError):
            pass
        bindings.append({"binding": item, "verified": verified})
    return bindings


def authorize_evaluation(run, row, rights, manifest_sha, rights_sha, bindings):
    """Fail closed on missing, conflicting or out-of-scope source authorization."""
    for key in ("path", "label", "sha256", "group", "split", "source", "source_version", "revision"):
        if key in row and key in rights and row[key] != rights[key]:
            return "conflicting_rights_association"
    # A licence name is never an affirmative evaluation status.
    if str(rights.get("rights_status", "")).strip().lower() not in {"allowed", "evaluation_allowed"}:
        return "rights_status_not_allowed"
    if ("rights_status" in row
            and str(row["rights_status"]).strip().lower() not in {"allowed", "evaluation_allowed"}):
        return "conflicting_rights_status"
    if any(str(item.get("auto_screened_pending_human", "")).strip().lower() not in {"", "false", "0"}
           for item in (row, rights)):
        return "pending_review"
    relevant = [entry for entry in bindings
                if entry["binding"].get("source", {}).get("id") == rights.get("source")
                and (not entry["binding"].get("scope", {}).get("run_ids")
                     or run["id"] in entry["binding"].get("scope", {}).get("run_ids", []))]
    if len(relevant) != 1:
        return "missing_or_conflicting_source_decision"
    entry = relevant[0]
    if not entry["verified"]:
        return "unverified_source_decision"
    binding, scope = entry["binding"], entry["binding"]["scope"]
    if (scope.get("manifest") != {"path": run["manifest"], "sha256": manifest_sha}
            or scope.get("rights_table") != {"path": run.get("rights_from"), "sha256": rights_sha}
            or scope.get("pool") != run["pool"] or scope.get("model") != run["model"]
            or "split" not in scope or scope["split"] != row.get("split")
            or scope.get("data_root") != run["data_root"]
            or scope.get("truth") != run.get("truth", "known") or row["label"] not in scope["labels"]
            or ("source_version" in rights and rights["source_version"] != binding["source"]["version"])):
        return "outside_evaluation_scope"
    version_field = binding["source"]["version_field"]
    if version_field in rights and str(rights[version_field]) != binding["source"]["version"]:
        return "conflicting_source_version"
    return "allowed"


def evaluation_authorized(config, row):
    return row.get("evaluation_authorization") == "allowed"


def read_verified_image(source, data_root, identity, config=None):
    """Read once, verify those bytes, and retain them for preprocessing and warmup."""
    source, data_root = source.resolve(), data_root.resolve()
    if (not source.is_relative_to(data_root) or len(identity) != 64
            or any(char not in "0123456789abcdef" for char in identity)):
        raise ValueError("Image path or SHA256 identity is invalid")
    if config is None:
        raise AccessBoundaryError("unknown: image access requires an approved input context")
    raw = input_content(config, source.relative_to(config["assets_root"]).as_posix(), "image")
    if hashlib.sha256(raw).hexdigest() != identity:
        raise ValueError("Image bytes do not match the manifest SHA256")
    return raw


def probabilities_from_content(content, probabilities, warmup):
    """All calls receive buffers over one immutable, already-prepared byte string."""
    content = bytes(content)
    for _ in range(warmup):
        probabilities(BytesIO(content))
    started = perf_counter()
    scores = probabilities(BytesIO(content))
    return scores, (perf_counter() - started) * 1000


def environment_identity():
    import numpy
    import PIL
    import torch

    dependencies = {}
    for name in ("torchvision", "timm"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": numpy.__version__, "pillow": PIL.__version__, **dependencies,
            "execution_device": "cpu", "torch_interop_threads": torch.get_num_interop_threads()}


def class_counts(rows):
    images, groups = Counter(), defaultdict(set)
    for row in rows:
        images[row["label"]] += 1
        groups[row["label"]].add(row["group"])
    return [{"label": label, "images": images[label], "groups": len(groups[label])} for label in sorted(images)]


def train_exposure(config):
    """Image hashes that appear in the train split of any measured model's training manifest."""
    exposed = defaultdict(set)
    preflight_inputs(config)
    for model, manifest in config.get("exposure_manifests", {}).items():
        if model not in measured_models(config):
            continue
        source_name = config.get("exposure_sources", {}).get(model)
        sources = ({row["path"]: row for row in approved_table(config, source_name, "exposure_sources")[0]}
                   if source_name else {})
        for row in approved_table(config, manifest, "exposure")[0]:
            for value in (row["sha256"], row.get("source_sha256"), sources.get(row["path"], {}).get("source_sha256")):
                if value:
                    exposed[value].add(model)
    return exposed


def population_identity(config, rows, exposed):
    """Bind the selected development rows and pre-image denominators, not a result's claims."""
    selected = [{key: row[key] for key in ("path", "label", "group", "sha256")} | {
        "split": row.get("split"), "strata": row["strata"],
        "authorization": row["evaluation_authorization"], "exposed_to": sorted(exposed.get(row["sha256"], ()))}
        for row in rows]
    allowed = [row for row in rows if evaluation_authorized(config, row)]
    training = sum(bool(exposed.get(row["sha256"])) for row in allowed)
    return {"selection_sha256": hashlib.sha256(json.dumps(selected, sort_keys=True).encode("utf-8")).hexdigest(),
            "development_denominators": {"listed_images": len(rows), "rights_eligible_images": len(allowed),
                "rights_not_authorized": len(rows) - len(allowed), "training_exposed": training,
                "scoring_eligible_images": len(allowed) - training}}


def decide(scores, labels, metadata):
    """The API acceptance rule of the production build: threshold, margin and rejection labels."""
    from ml.agrivision_ml.inference import candidates_from_probabilities, rejection_indices

    if metadata.get("ood") is not None:
        raise ValueError("This baseline does not score packages with an OOD configuration")
    rejected = {labels[index] for index in rejection_indices(metadata)}
    first, second = candidates_from_probabilities(scores, labels)[:2]
    accepted = first["score"] >= metadata["threshold"] and first["score"] - second["score"] >= metadata["margin"]
    reason = None
    if first["id"] in rejected:
        accepted, reason = False, "rejection_label"
    elif not accepted:
        reason = "confidence"
    return {"predicted": first["id"], "top": first["score"], "second": second["score"],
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
        "top1_accuracy": result["accuracy"] if records else None,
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
    preflight_inputs(config)
    identities = check_packages(config)
    exposed = train_exposure(config)
    runs = []
    for run in config["runs"]:
        if run["pool"] in COUNTED_POOLS:
            runs.append(counted_run(config, run))
            continue
        path, rows = select_rows(config, run)
        if run["pool"] in MEASURED_POOLS:
            validate_truth(run, rows, identities[run["model"]]["labels"])
        eligible = [row for row in rows if evaluation_authorized(config, row)]
        runs.append({**run, "manifest_sha256": hashlib.sha256(input_content(config, run["manifest"], "manifest")).hexdigest(),
                     "images": len(rows),
                     "rights_eligible_images": len(eligible), "classes": class_counts(rows),
                     "authorization_reasons": dict(Counter(row["evaluation_authorization"] for row in rows)),
                     **population_identity(config, rows, exposed)})
    config_name = config["config_path"].resolve().relative_to(ROOT).as_posix()
    scoring = {name: config["config_sha256"] if name == config_name else digest(ROOT / name)
               for name in [*SCORING_FILES, config_name]}
    return {
        "schema_version": 5,
        "access_receipt_sha256": approval(config).sha256,
        "scope": ("Local proxy diagnostic on a CPU. It is not a production measurement, not a formal acceptance "
                  "and not a release decision. Sealed pools are counted only."),
        "assets_root": str(config["assets_root"]), "threads": config["threads"], "warmup": config["warmup"],
        "packages": identities,
        "preprocessing": ("API entry first (EXIF orientation, RGB, quality check, longest side 2400, JPEG quality 90); "
                          "images failing the quality check are not sent to the model. Then each package's own "
                          "input_size, resize and ImageNet normalisation from its metadata.json."),
        "decision_rule": "Keep all raw scores, but round candidates to six decimals and sort with stable label-order "
                         "ties exactly as Predictor/API; accept when the top rounded score reaches threshold, "
                         "leads the second rounded score by margin and is not a rejection label. No OOD score is used.",
        "exposure_rule": "An image whose bytes appear in the train split of any measured model's training "
                         "manifest is excluded from the scored set and counted.",
        "config": config_name, "scoring_files_sha256": scoring,
        "input_files_sha256": input_hashes(config), "environment": environment_identity(),
        "runs": runs,
    }


def freeze(config, output):
    preflight_inputs(config)
    output = Path(output)
    access = approval(config)
    protocol_path_scope({"output_root": str(access.output_root), "protocol_access": access.protocol_access}, output, create=True)
    if output.exists():
        raise ValueError("Refusing to claim an existing protocol directory")
    state = subprocess.run(["git", "status", "--porcelain", "--", *SCORING_FILES, str(config["config_path"])],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if state:
        raise ValueError("Commit the scoring files before freezing the protocol")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    protocol = {"scoring_commit": commit, **protocol_content(config)}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "protocol.json").open("x", encoding="utf-8") as stream:
        json.dump(protocol, stream, ensure_ascii=False, indent=2)
    return protocol


def load_protocol(path, access_reference=None, active_run=None):
    if access_reference is None:
        raise AccessBoundaryError("unknown: explicit owner-authorized access-receipt reference required")
    receipt = read_access_reference(access_reference)
    protocol_path_scope(receipt, path)
    protocol = load_json(path)
    if protocol.get("schema_version") != 5:
        raise AccessBoundaryError("Legacy protocol is audit-only; never reopen its inputs")
    if protocol.get("config") is None or protocol.get("assets_root") is None:
        raise ValueError("Protocol is missing its configuration or assets root")
    config = load_config(ROOT / protocol["config"], protocol["assets_root"], access_reference, receipt)
    preflight_inputs(config)
    if approval(config).sha256 != protocol.get("access_receipt_sha256"):
        raise AccessBoundaryError("unknown: access receipt changed since freezing")
    declared = {run["id"]: run for run in config["runs"]}
    if {run["id"] for run in protocol["runs"]} != set(declared):
        raise AccessBoundaryError("unknown: frozen run scope changed")
    if set(protocol["scoring_files_sha256"]) != {*SCORING_FILES, protocol["config"]}:
        raise AccessBoundaryError("unknown: protocol scoring paths are not the fixed source-code set")
    for name, expected in protocol["scoring_files_sha256"].items():
        actual = config["config_sha256"] if name == protocol["config"] else digest(ROOT / name)
        if actual != expected:
            raise ValueError(f"Scoring file changed since the protocol was frozen: {name}")
    identities = check_packages(config)
    for run in protocol["runs"]:
        if declared[run["id"]]["pool"] != run["pool"]:
            raise AccessBoundaryError("unknown: frozen pool changed")
        if run["pool"] in COUNTED_POOLS:
            if run != counted_run(config, declared[run["id"]]):
                raise AccessBoundaryError("unknown: aggregate receipt identity changed")
            continue
        if hashlib.sha256(input_content(config, run["manifest"], "manifest")).hexdigest() != run["manifest_sha256"]:
            raise ValueError(f"Manifest changed since the protocol was frozen: {run['id']}")
    if identities != protocol["packages"]:
        raise ValueError("A model package changed since the protocol was frozen")
    if input_hashes(config) != protocol["input_files_sha256"]:
        raise ValueError("An exposure, source, rights or evaluation evidence input changed")
    if environment_identity() != protocol["environment"]:
        raise ValueError("The CPU or software environment changed since freezing")
    config["_snapshot_protocol_fingerprint"] = protocol_fingerprint(protocol)
    if active_run is not None:
        selected = [run for run in protocol["runs"] if run["id"] == active_run and run["pool"] in MEASURED_POOLS]
        if len(selected) == 1 and frozen_authorization_count(selected[0]) > 0:
            config["_active_run_id"], config["_active_model"] = active_run, selected[0]["model"]
    return protocol, config


def preflight_run(protocol, config, run):
    """Shared live authorization/population gate; no model or execution evidence is created."""
    if run["pool"] not in MEASURED_POOLS:
        raise ValueError(f"Pool {run['pool']} is counted only and cannot be measured")
    _, rows = select_rows(config, run)
    if not any(evaluation_authorized(config, row) for row in rows):
        raise ValueError("No explicitly authorized evaluation rows; this pool is count-only")
    validate_truth(run, rows, protocol["packages"][run["model"]]["labels"])
    exposed = train_exposure(config)
    population = population_identity(config, rows, exposed)
    if any(run.get(key) != value for key, value in population.items()):
        raise ValueError("The frozen development population or denominator changed")
    for row in rows:
        if evaluation_authorized(config, row) and not exposed.get(row["sha256"]):
            source = (config["assets_root"] / run["data_root"] / row["path"]).resolve()
            input_entry(config, source.relative_to(config["assets_root"]).as_posix(), "image")
    return rows, exposed, population


def measure_run(protocol, config, run_id, output):
    run = next(item for item in protocol["runs"] if item["id"] == run_id)
    rows, exposed, population = preflight_run(protocol, config, run)
    import torch

    from app.imaging import prepare_image

    torch.set_num_threads(config["threads"])
    torch.manual_seed(0)
    folder = output / run_id
    folder.mkdir(parents=True, exist_ok=False)
    rss_before_snapshot = peak_rss_bytes()
    capture_run_snapshot(protocol, config, run_id)
    rss_after_snapshot = peak_rss_bytes()
    rss_before = peak_rss_bytes()
    predictor = predictor_from_snapshot(protocol, config, run["model"])
    rss_loaded = peak_rss_bytes()
    data_root = (config["assets_root"] / run["data_root"]).resolve()
    records, failed, retaken, warmed = [], 0, 0, 0
    started = perf_counter()
    for row in rows:
        source = (data_root / row["path"]).resolve()
        identity = row.get(run.get("identity", "sha256"), "")
        record = {"identity": identity, "path": row["path"], "group": row["group"], "label": row["label"],
                  "run": run_id, "model": run["model"], "scoring_commit": protocol["scoring_commit"],
                  "protocol_fingerprint": protocol_fingerprint(protocol),
                  "truth": UNKNOWN if run.get("truth") == UNKNOWN else row["label"], "strata": row["strata"],
                  "exposed_to": sorted(exposed.get(identity, ()))}
        if not evaluation_authorized(config, row):
            record["status"] = "rights_not_authorized"
            record["authorization_reason"] = row["evaluation_authorization"]
            records.append(record)
            continue
        if record["exposed_to"]:
            record["status"] = "training_exposed"
            records.append(record)
            continue
        entry = perf_counter()
        try:
            raw_content = read_verified_image(source, data_root, identity, config)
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
        try:
            scores, model_ms = probabilities_from_content(
                content, predictor.probabilities, max(0, config["warmup"] - warmed))
            warmed = config["warmup"]
        except (RuntimeError, ValueError, OSError):
            failed += 1
            record["status"] = "model_error"
            records.append(record)
            continue
        record["model_ms"] = model_ms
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
        "output_schema_version": 1, "protocol_fingerprint": protocol_fingerprint(protocol), **population,
        "run": run["id"], "model": run["model"], "pool": run["pool"], "truth": run.get("truth", "known"),
        "basis": run.get("basis"),
        "group_identity": run.get("group_identity", "unverified"),
        "package": protocol["packages"][run["model"]],
        "manifest": run["manifest"], "manifest_sha256": run["manifest_sha256"],
        "scoring_commit": protocol["scoring_commit"], "threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "device": "cpu", "torch": torch.__version__,
        "listed_images": len(rows), "measured_images": len(scored),
        "excluded_in_train_split": sum(r["status"] == "training_exposed" for r in records),
        "needs_retake": retaken, "failed_requests": failed,
        "statuses": dict(Counter(record["status"] for record in records)),
        "elapsed_seconds": elapsed,
        "latency_ms": {name: {"p50": quantile([record[name] for record in independent], .5),
                              "p95": quantile([record[name] for record in independent], .95)}
                       for name in ("entry_ms", "model_ms", "total_ms")},
        "peak_rss_bytes": {"before_package_snapshot": rss_before_snapshot, "after_package_snapshot": rss_after_snapshot,
                           "before_model_load": rss_before, "after_model_load": rss_loaded,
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


def frozen_authorization_count(run):
    count = run.get("rights_eligible_images")
    if type(count) is not int or count < 0 or count > run["images"]:
        raise ValueError(f"Invalid frozen authorization count: {run['id']}")
    return count


def count_only_reason(run):
    if run["pool"] not in MEASURED_POOLS:
        return "封存或非测量池，只计数"
    reasons = run.get("authorization_reasons", {})
    return "冻结授权计数为0；" + (json.dumps(reasons, ensure_ascii=False, sort_keys=True)
                               if reasons else "协议未记录逐项授权原因")


def protocol_fingerprint(protocol):
    return hashlib.sha256(json.dumps(protocol, sort_keys=True).encode("utf-8")).hexdigest()


def standalone_record_path(output, run_id):
    return output / ("run-execution-" + hashlib.sha256(run_id.encode("utf-8")).hexdigest() + ".json")


@contextmanager
def execution_registration(output):
    """Serialize only admission decisions, so a batch cannot race a standalone claim."""
    path = output / "execution-registration.lock"
    with path.open("x", encoding="utf-8"):
        pass
    try:
        yield
    finally:
        path.unlink()


def standalone_may_coexist_with_legacy_global(protocol_path, protocol, run_id, state):
    owner = state.get("owner", {})
    entry = state.get("runs", {}).get(run_id)
    return (state.get("protocol_fingerprint") == protocol_fingerprint(protocol)
            and owner.get("mode") == "standalone" and bool(owner.get("id"))
            and owner.get("protocol_path") == str(Path(protocol_path).resolve())
            and (entry is None or entry == {"status": "not_started"}))


def create_execution_record(protocol_path, protocol, managed_runs, mode):
    output = Path(protocol_path).resolve().parent
    if len({run["id"] for run in protocol["runs"]}) != len(protocol["runs"]):
        raise ValueError("Ambiguous run ids in the protocol")
    ids = {run["id"] for run in managed_runs}
    if any((output / run["id"]).exists() for run in managed_runs):
        raise FileExistsError("Refusing to attach new execution identity to an existing output directory")
    owner_id = uuid4().hex
    state = {"protocol_fingerprint": protocol_fingerprint(protocol),
             "owner": {"mode": mode, "id": owner_id, "pid": os.getpid(),
                       "protocol_path": str(Path(protocol_path).resolve())},
             "runs": {run["id"]: ({"status": "not_started", "run": run["id"], "owner_id": owner_id}
                     if run["id"] in ids else {"status": "count_only", "reason": count_only_reason(run)}
                     if run["pool"] not in MEASURED_POOLS or frozen_authorization_count(run) == 0
                     else {"status": "not_started"}) for run in protocol["runs"]
                      if mode == "batch" or run["id"] in ids}}
    global_path = output / "execution-state.json"
    if mode == "standalone" and len(managed_runs) != 1:
        raise ValueError("Standalone ownership requires exactly one run")
    path = global_path if mode == "batch" else standalone_record_path(output, managed_runs[0]["id"])
    with execution_registration(output):
        # Recheck inside the admission lock; neither another owner nor orphan outputs are reusable.
        if any((output / run["id"]).exists() for run in managed_runs):
            raise FileExistsError("Refusing to attach new execution identity to an existing output directory")
        if mode == "batch":
            if any(standalone_record_path(output, run["id"]).exists() for run in managed_runs):
                raise FileExistsError("A requested run already has standalone execution evidence")
        elif global_path.exists():
            try:
                available = standalone_may_coexist_with_legacy_global(
                    protocol_path, protocol, managed_runs[0]["id"], load_json(global_path))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                available = False
            if not available:
                raise FileExistsError("The global record owns or cannot release this run; it will not be overwritten")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(state, stream, ensure_ascii=False, indent=2)
    return path, state


def execute_owned_run(state_path, state, run, action):
    """The sole record owner handles success, failure and interruption in both entry modes."""
    item = state["runs"][run["id"]]
    item["status"] = "running"
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        result = action()
        outputs = {name: digest(state_path.parent / run["id"] / name)
                   if (state_path.parent / run["id"] / name).is_file() else None
                   for name in ("summary.json", "predictions.jsonl")}
    except KeyboardInterrupt:
        item["status"] = "interrupted"
        raise
    except Exception as exc:
        item.update(status="failed", error=type(exc).__name__, exit_code=getattr(exc, "returncode", None))
        raise
    else:
        item.update(status="completed", outputs=outputs)
        return result
    finally:
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def verify_parent_ownership(protocol_path, protocol, run_id, token):
    if len(token) != 32 or any(char not in "0123456789abcdef" for char in token):
        raise ValueError("Invalid parent token")
    state = load_json(Path(protocol_path).resolve().parent / "execution-state.json")
    owner = state.get("owner", {})
    item = state.get("runs", {}).get(run_id, {})
    if (state.get("protocol_fingerprint") != protocol_fingerprint(protocol) or owner.get("mode") != "batch"
            or owner.get("protocol_path") != str(Path(protocol_path).resolve()) or not owner.get("id")
            or item.get("run") != run_id or item.get("owner_id") != owner["id"]
            or item.get("status") != "running" or item.get("parent_token") != token):
        raise ValueError("Child does not match the active parent protocol/run ownership")
    return owner["id"]


def measure(protocol_path, run_id, parent_token=None, access_reference=None):
    protocol, config = (load_protocol(protocol_path, active_run=run_id) if access_reference is None else
                        load_protocol(protocol_path, access_reference, active_run=run_id))
    output = Path(protocol_path).resolve().parent
    if parent_token is not None and run_id is None:
        raise ValueError("Parent-managed mode requires one explicit run")
    if run_id is None:
        # This is a scheduling decision from the frozen protocol, never an authorization grant.
        eligible = [run for run in protocol["runs"]
                    if run["pool"] in MEASURED_POOLS and frozen_authorization_count(run) > 0]
        ids = {run["id"] for run in eligible}
        counted = [run for run in protocol["runs"] if run["id"] not in ids]
        result = {"status": "completed" if eligible else "count_only",
                  "scheduled_runs": [run["id"] for run in eligible],
                  "count_only_runs": [{"run": run["id"], "reason": count_only_reason(run)} for run in counted]}
        if not eligible:
            print(json.dumps(result, ensure_ascii=False))
            return result
        state_path, state = create_execution_record(protocol_path, protocol, eligible, "batch")
        # One process per run keeps the peak memory of each model separate.
        for run in eligible:
            token = uuid4().hex
            state["runs"][run["id"]]["parent_token"] = token
            execute_owned_run(state_path, state, run, lambda: subprocess.run(
                [sys.executable, __file__, "measure", "--protocol", str(protocol_path),
                 "--parent-token", token, "--run", run["id"], *access_arguments(config)], check=True))
        print(json.dumps(result, ensure_ascii=False))
        return result
    selected = [run for run in protocol["runs"] if run["pool"] in MEASURED_POOLS and run["id"] == run_id]
    if not selected:
        raise ValueError("No measured run matches")
    if len(selected) != 1:
        raise ValueError("Ambiguous run id in the protocol")
    if frozen_authorization_count(selected[0]) == 0:
        raise ValueError("Frozen protocol has no authorized evaluation rows; this run is count-only")
    run = selected[0]
    if parent_token is not None:
        owner_id = verify_parent_ownership(protocol_path, protocol, run_id, parent_token)
    preflight_run(protocol, config, run)

    def single_action():
        summary = measure_run(protocol, config, run_id, output)
        print(json.dumps({key: summary[key] for key in ("run", "measured_images", "excluded_in_train_split", "needs_retake",
                                                        "failed_requests", "latency_ms")}, ensure_ascii=False))
        return summary

    if parent_token is not None:
        # A one-use claim prevents concurrent/replayed children, without writing the parent's execution record.
        claim = output / f"parent-claim-{parent_token}.json"
        with claim.open("x", encoding="utf-8") as stream:
            json.dump({"protocol_fingerprint": protocol_fingerprint(protocol), "run": run_id, "owner_id": owner_id}, stream)
        verify_parent_ownership(protocol_path, protocol, run_id, parent_token)
        return single_action()
    state_path, state = create_execution_record(protocol_path, protocol, [run], "standalone")
    return execute_owned_run(state_path, state, run, single_action)


def validate_completed_outputs(protocol, config, run, folder, execution):
    """Validate result bytes against execution evidence and the frozen input population."""
    preflight_inputs(config)
    if run["pool"] not in MEASURED_POOLS:
        raise AccessBoundaryError("unknown: counted pools cannot have per-image output validation")
    payloads = {name: (folder / name).read_bytes() for name in ("summary.json", "predictions.jsonl")}
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in payloads.items()}
    if execution.get("outputs") != hashes:
        raise ValueError("Output hashes are missing or differ from the completed execution record")
    summary = json.loads(payloads["summary.json"].decode("utf-8-sig"))
    records = [json.loads(line) for line in payloads["predictions.jsonl"].decode("utf-8-sig").splitlines()]
    bound_content(config, {"path": run["manifest"], "sha256": run["manifest_sha256"]}, "manifest")
    _, rows = select_rows(config, run)
    exposed = train_exposure(config)
    population = population_identity(config, rows, exposed)
    if (any(run.get(key) != value for key, value in population.items())
            or len(rows) != run["images"] or class_counts(rows) != run["classes"]
            or population["development_denominators"]["rights_eligible_images"] != frozen_authorization_count(run)):
        raise ValueError("Frozen development population or denominator does not match its inputs")
    package = protocol["packages"][run["model"]]
    context = {"run": run["id"], "model": run["model"], "scoring_commit": protocol["scoring_commit"],
               "protocol_fingerprint": protocol_fingerprint(protocol)}
    identity = {**context, **population, "output_schema_version": 1, "package": package,
                "pool": run["pool"], "truth": run.get("truth", "known"), "manifest": run["manifest"],
                "manifest_sha256": run["manifest_sha256"], "threads": protocol["threads"],
                "torch_interop_threads": protocol["environment"]["torch_interop_threads"],
                "device": "cpu", "torch": protocol["environment"]["torch"]}
    for key, value in identity.items():
        if key not in summary or json.dumps(summary[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"Missing or foreign result identity: {key}")
    expected = {(row["path"], row["sha256"]): row for row in rows}
    if len(expected) != len(rows) or len(records) != len(rows):
        raise ValueError("Output row count or unique sample identities do not match the frozen population")
    metadata_record = {"path": config["packages"][run["model"]]["bundle"] + "/metadata.json",
                       "sha256": package["metadata_sha256"]}
    metadata = json.loads(bound_content(config, metadata_record, "metadata"))
    seen = set()
    for record in records:
        key = (record["path"], record["identity"])
        if key not in expected or key in seen:
            raise ValueError("Foreign or duplicate prediction sample")
        seen.add(key)
        row = expected[key]
        expected_record = {**context, "label": row["label"], "group": row["group"], "strata": row["strata"],
                           "truth": UNKNOWN if run.get("truth") == UNKNOWN else row["label"],
                           "exposed_to": sorted(exposed.get(row["sha256"], ()))}
        if any(record.get(name) != value for name, value in expected_record.items()):
            raise ValueError("Prediction identity differs from the frozen run/sample")
        if not evaluation_authorized(config, row):
            valid_status = record["status"] == "rights_not_authorized" and (
                record.get("authorization_reason") == row["evaluation_authorization"])
        elif expected_record["exposed_to"]:
            valid_status = record["status"] == "training_exposed"
        else:
            valid_status = record["status"] in {"scored", "needs_retake", "unreadable", "model_error"}
        if not valid_status:
            raise ValueError("Prediction status contradicts the frozen authorization/exposure population")
        if record["status"] == "scored":
            scores = record["scores"]
            if (len(scores) != len(package["labels"])
                    or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in scores)
                    or not math.isclose(sum(scores), 1, abs_tol=1e-5)):
                raise ValueError("Incomplete or invalid class score vector")
            decision = decide(scores, package["labels"], metadata)
            correct = not decision["accepted"] if record["truth"] == UNKNOWN else decision["predicted"] == row["label"]
            if any(name not in record or json.dumps(record[name], sort_keys=True) != json.dumps(value, sort_keys=True)
                   for name, value in {**decision, "correct": correct}.items()):
                raise ValueError("Prediction decision differs from the saved raw vector")
            if (any(type(record.get(name)) not in (int, float) or not math.isfinite(record[name]) or record[name] < 0
                    for name in ("entry_ms", "model_ms", "total_ms"))
                    or record["total_ms"] != record["entry_ms"] + record["model_ms"]):
                raise ValueError("Prediction timing fields are missing or inconsistent")
    scored = [record for record in records if record["status"] == "scored"]
    statuses = dict(Counter(record["status"] for record in records))
    counts = {"listed_images": len(rows), "measured_images": len(scored),
              "excluded_in_train_split": statuses.get("training_exposed", 0),
              "needs_retake": statuses.get("needs_retake", 0),
              "failed_requests": statuses.get("unreadable", 0) + statuses.get("model_error", 0)}
    if any(type(summary.get(key)) is not int or summary[key] != value for key, value in counts.items()):
        raise ValueError("Output counts/denominators disagree with the prediction rows")
    slices = defaultdict(list)
    for record in scored:
        slices[record["strata"].get(run["strata"][0], "") if run.get("strata") else "all"].append(record)
    statistics = {"statuses": statuses, "all_measured": slice_summary(scored),
                  "score": score(scored, package["labels"], run.get("truth", "known")),
                  "slices": {name: slice_summary(items) for name, items in sorted(slices.items())},
                  "latency_ms": {name: {"p50": quantile([record[name] for record in scored], .5),
                                        "p95": quantile([record[name] for record in scored], .95)}
                                 for name in ("entry_ms", "model_ms", "total_ms")}}
    if any(key not in summary or json.dumps(summary[key], sort_keys=True) != json.dumps(value, sort_keys=True)
           for key, value in statistics.items()):
        raise ValueError("Output counts/denominators, slices or metrics disagree with the prediction rows")
    return summary


def report_execution_status(protocol, config, run, folder, execution):
    """Execution state takes precedence over files; only verified completed results get metrics."""
    known = {"not_started": "未启动（执行记录）", "failed": "失败（执行记录）",
             "interrupted": "中断（执行记录）", "running": "已调度，完成状态未知"}
    status = execution.get("status") if isinstance(execution, dict) else None
    if status in known:
        return known[status], None
    if status != "completed":
        present = any((folder / name).is_file() for name in ("summary.json", "predictions.jsonl"))
        return ("输出存在，执行状态未知（仅审计）" if present else
                "状态未知（无运行记录；不根据目录推定未启动、失败或中断）"), None
    try:
        return "完成", validate_completed_outputs(protocol, config, run, folder, execution)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return f"输出校验未通过（仅审计）：{exc}", None


def execution_states_for_report(protocol_path, protocol):
    """Read immutable independent run records without merging them back into a global file."""
    output = Path(protocol_path).resolve().parent
    candidates = defaultdict(list)
    try:
        execution = load_json(output / "execution-state.json")
        if execution["protocol_fingerprint"] == protocol_fingerprint(protocol) and isinstance(execution["runs"], dict):
            owner = execution.get("owner", {})
            for run_id, item in execution["runs"].items():
                if not isinstance(item, dict):
                    continue
                if owner.get("mode") == "standalone" and (
                        item.get("owner_id") != owner.get("id") or item.get("run") != run_id):
                    continue  # Old standalone files contain unowned not_started placeholders for other runs.
                candidates[run_id].append(item)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    for run in protocol["runs"]:
        try:
            execution = load_json(standalone_record_path(output, run["id"]))
            owner = execution["owner"]
            item = execution["runs"][run["id"]]
            if (execution["protocol_fingerprint"] == protocol_fingerprint(protocol)
                    and owner["mode"] == "standalone" and owner.get("id")
                    and owner["protocol_path"] == str(Path(protocol_path).resolve())
                    and set(execution["runs"]) == {run["id"]}
                    and item.get("run") == run["id"] and item.get("owner_id") == owner["id"]):
                candidates[run["id"]].append(item)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    states = {}
    for run_id, items in candidates.items():
        if len(items) == 1:
            states[run_id] = items[0]
        else:
            blocking = next((item for item in items if item.get("status") in {"failed", "interrupted", "running"}), None)
            states[run_id] = blocking if blocking is not None else {"status": "ownership_conflict"}
    return states


def report(protocol_path, access_reference=None):
    protocol, config = (load_protocol(protocol_path) if access_reference is None else
                        load_protocol(protocol_path, access_reference))
    output = Path(protocol_path).resolve().parent
    states = execution_states_for_report(protocol_path, protocol)
    lines = ["# 代理基线测量输出", "", f"评分提交：`{protocol['scoring_commit']}`", "",
             "| 运行 | 模型 | 包版本 | 池 | 清单图片 | 实测 | 运行状态 | 训练暴露剔除 | 补拍 | 失败 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    counted = []
    for run in protocol["runs"]:
        if run["pool"] in COUNTED_POOLS:
            counted.append(run)
            continue
        if frozen_authorization_count(run) == 0:
            lines.append(f"| {run['id']} | {run['model']} | - | {run['pool']} | {run['images']} | 0 | "
                         f"只计数：{count_only_reason(run)} | - | - | - |")
            continue
        state, summary = report_execution_status(protocol, config, run, output / run["id"], states.get(run["id"]))
        if summary is None:
            lines.append(f"| {run['id']} | {run['model']} | - | {run['pool']} | {run['images']} | 未测 | {state} | - | - | - |")
            continue
        lines.append(f"| {run['id']} | {run['model']} | {summary['package']['version']} | {run['pool']} | "
                     f"{summary['listed_images']} | {summary['measured_images']} | 完成 | {summary['excluded_in_train_split']} | "
                     f"{summary['needs_retake']} | {summary['failed_requests']} |")
    lines += ["", "## 只引用批准聚合身份的池", "", "| 运行 | 批准总数 | 聚合收据版本 |", "| --- | --- | --- |"]
    lines += [f"| {run['id']} | {run['images']} | {run.get('aggregate_identity', {}).get('version', UNKNOWN)} |"
              for run in counted]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def plan(config):
    try:
        preflight_inputs(config)
    except (AccessBoundaryError, KeyError, TypeError) as exc:
        planned = []
        for run in config["runs"]:
            if run["pool"] in COUNTED_POOLS:
                try:
                    planned.append(counted_run(config, run))
                    continue
                except (AccessBoundaryError, KeyError, TypeError):
                    pass
            planned.append({"id": run["id"], "pool": run["pool"], "images": None,
                            "status": UNKNOWN, "reason": str(exc)})
        return planned
    planned = []
    for run in config["runs"]:
        if run["pool"] in COUNTED_POOLS:
            planned.append(counted_run(config, run))
            continue
        rows = select_rows(config, run)[1]
        planned.append({key: run[key] for key in ("id", "model", "pool")} | {
            "images": len(rows), "classes": class_counts(rows),
            "rights_eligible_images": sum(evaluation_authorized(config, row) for row in rows),
            "authorization_reasons": dict(Counter(row["evaluation_authorization"] for row in rows)),
        })
    return planned


def access_arguments(config):
    reference = getattr(config.get("_access_approval"), "reference", None)
    return ["--access-approval", reference[0], "--access-approval-sha256", reference[1]] if reference else []


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("plan", "freeze", "measure", "report"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/models/production-baseline.json")
    parser.add_argument("--assets-root", help="Checkout that holds artifacts/ and data/; read only")
    parser.add_argument("--output", type=Path, help="New directory for the frozen protocol")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--run", help="One authorized run; omitted, dispatch only frozen A/B runs with a positive authorized count")
    parser.add_argument("--parent-token", help="Internal batch child ownership token; requires measure and --run")
    parser.add_argument("--access-approval", type=Path, help="Owner/custodian receipt required before any configuration read; not granted by the config")
    parser.add_argument("--access-approval-sha256", help="Previously approved fixed receipt digest; never discovered or refreshed")
    args = parser.parse_args(argv)
    if (args.access_approval is None) != (args.access_approval_sha256 is None):
        parser.error("--access-approval and --access-approval-sha256 must be supplied together")
    reference = (args.access_approval, args.access_approval_sha256) if args.access_approval is not None else None
    if args.stage in ("plan", "freeze") and reference is None:
        parser.error("plan/freeze require the paired access receipt before reading any configuration")
    if args.parent_token is not None and (args.stage != "measure" or args.run is None):
        parser.error("--parent-token requires measure with --run")
    if args.stage in ("plan", "freeze"):
        if not args.assets_root:
            parser.error("--assets-root is required")
        config = load_config(args.config, args.assets_root, reference)
        if args.stage == "plan":
            print(json.dumps(plan(config), ensure_ascii=False, indent=2))
        else:
            if not args.output:
                parser.error("--output is required")
            protocol = freeze(config, args.output)
            print(json.dumps({"scoring_commit": protocol["scoring_commit"], "runs": len(protocol["runs"])}, ensure_ascii=False))
    elif args.stage == "measure":
        if reference is None:
            measure(args.protocol, args.run, args.parent_token)
        else:
            measure(args.protocol, args.run, args.parent_token, reference)
    else:
        print(report(args.protocol) if reference is None else report(args.protocol, reference))


if __name__ == "__main__":
    main()
