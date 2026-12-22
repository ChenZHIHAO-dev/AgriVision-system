"""Closed-world input access from an explicitly supplied custodian receipt.

The caller/owner must independently authorize the receipt path and fixed digest. A config,
protocol, dataset licence or self-described custodian name cannot supply that trust root.
No receipt discovery, approval issuance, raw-table fallback or protected-input hashing.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


class AccessBoundaryError(ValueError):
    pass


SCOPES = {"manifest": "open_development", "rights": "open_development", "strata": "open_development",
          "exposure": "train_only", "exposure_sources": "train_only", "evidence": "non_sample_evidence",
          "metadata": "model_metadata", "weights": "model_weights", "image": "open_evaluation_image"}


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def inside(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise AccessBoundaryError("unknown: input path must be relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise AccessBoundaryError("unknown: input path leaves the approved root")
    return path


def read_access_reference(reference):
    path, expected = reference
    if not valid_sha(expected):
        raise AccessBoundaryError("unknown: missing fixed access-receipt digest")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise AccessBoundaryError("unknown: access-receipt identity mismatch")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise AccessBoundaryError("unknown: access receipt must be metadata")
    return record


class AccessApproval:
    """Only built from an external, caller-pinned approval; configuration never constructs it."""

    def __init__(self, reference, config_sha, assets_root):
        path, expected = reference
        receipt = read_access_reference(reference)
        required = {"schema_version", "decision", "purpose", "custodian", "version", "config_sha256",
                    "config_path", "output_root", "assets_root", "files", "aggregates"}
        if (set(receipt) != required or receipt["schema_version"] != 1 or receipt["decision"] != "allowed"
                or receipt["purpose"] != "production_baseline_local"
                or not isinstance(receipt["custodian"], str) or not receipt["custodian"].strip()
                or not isinstance(receipt["version"], str) or not receipt["version"].strip()
                or receipt["config_sha256"] != config_sha
                or receipt["assets_root"] != str(Path(assets_root).resolve())
                or not isinstance(receipt["files"], list) or not isinstance(receipt["aggregates"], list)):
            raise AccessBoundaryError("unknown: missing or mismatched custodian access scope")
        self.root = Path(assets_root).resolve()
        self.output_root = Path(receipt["output_root"]).resolve()
        self.sha256 = expected
        self.reference = (str(Path(path).resolve()), expected)
        self.files = {}
        for entry in receipt["files"]:
            if (set(entry) - {"logical_path", "path", "sha256", "roles", "content_scope", "source_identity",
                              "version", "lineage_sha256"}
                    or not {"logical_path", "path", "sha256", "roles", "content_scope", "source_identity", "version"} <= set(entry)
                    or not valid_sha(entry["sha256"])
                    or not isinstance(entry["source_identity"], str) or not entry["source_identity"].strip()
                    or not isinstance(entry["version"], str) or not entry["version"].strip()
                    or not isinstance(entry["roles"], list) or not entry["roles"]):
                raise AccessBoundaryError("unknown: incomplete approved input identity")
            inside(self.root, entry["logical_path"])
            inside(self.root, entry["path"])
            for role in entry["roles"]:
                key = (entry["logical_path"], role)
                if role not in SCOPES or SCOPES[role] != entry["content_scope"] or key in self.files:
                    raise AccessBoundaryError("unknown: conflicting or mixed/protected input scope")
                if role in {"metadata", "weights"} and entry["path"] != entry["logical_path"]:
                    raise AccessBoundaryError("unknown: model packages require an explicitly approved bundle path")
                self.files[key] = deepcopy(entry)
        self.aggregates = deepcopy(receipt["aggregates"])

    def entry(self, logical_path, role):
        if (logical_path, role) not in self.files:
            raise AccessBoundaryError("unknown: no approved open projection for requested input role")
        return deepcopy(self.files[(logical_path, role)])

    def content(self, logical_path, role):
        entry = self.entry(logical_path, role)  # Decide before any open/hash/stat of the requested source.
        raw = inside(self.root, entry["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise AccessBoundaryError("unknown: approved projection bytes changed")
        return raw

    def aggregate(self, run):
        entries = [entry for entry in self.aggregates if entry.get("run_id") == run["id"]]
        fields = {"run_id", "pool", "version", "split", "approved_count", "source_identity", "purpose"}
        if len(entries) != 1:
            raise AccessBoundaryError("unknown: missing or ambiguous aggregate receipt")
        entry = entries[0]
        if (set(entry) != fields or entry["pool"] != "T" or run["pool"] != "T"
                or entry["split"] != run.get("split")
                or not isinstance(entry["version"], str) or not entry["version"].strip()
                or not isinstance(entry["source_identity"], str) or not entry["source_identity"].strip()
                or entry["purpose"] != "aggregate_count_only" or type(entry["approved_count"]) is not int
                or entry["approved_count"] < 0):
            raise AccessBoundaryError("unknown: mismatched aggregate-only scope")
        return {key: deepcopy(entry[key]) for key in ("pool", "version", "split", "approved_count", "source_identity")} | {
            "receipt_sha256": self.sha256}


def approval(config):
    value = config.get("_access_approval")
    if not isinstance(value, AccessApproval):
        raise AccessBoundaryError("unknown: independently authorized, pinned custodian receipt required")
    return value


def input_content(config, path, role):
    input_entry(config, path, role)
    return approval(config).content(path, role)


def input_entry(config, path, role):
    access = approval(config)
    entry = access.entry(path, role)
    protected = {inside(access.root, run[key]) for run in config.get("runs", []) if run["pool"] == "T"
                 for key in ("manifest", "rights_from", "strata_from") if run.get(key)}
    if inside(access.root, entry["path"]) in protected:
        raise AccessBoundaryError("unknown: declared protected source cannot be accessed through another role")
    return entry


def counted_run(config, run):
    identity = approval(config).aggregate(run)
    return {"id": run["id"], "pool": "T", "images": identity["approved_count"],
            "count_status": "approved_aggregate", "aggregate_identity": identity}
