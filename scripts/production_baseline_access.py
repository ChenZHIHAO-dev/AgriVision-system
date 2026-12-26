"""Closed-world input access from an explicitly supplied custodian receipt.

The caller/owner must independently authorize the receipt path and fixed digest. A config,
protocol, dataset licence or self-described custodian name cannot supply that trust root.
No receipt discovery, approval issuance, raw-table fallback or protected-input hashing.
"""
from copy import deepcopy
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path


class AccessBoundaryError(ValueError):
    pass


SCOPES = {"manifest": "open_development", "rights": "open_development", "strata": "open_development",
          "exposure": "train_only", "exposure_sources": "train_only", "evidence": "non_sample_evidence",
          "metadata": "model_metadata", "weights": "model_weights", "image": "open_evaluation_image"}
STREAM_CHUNK_BYTES = 64 * 1024


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def inside(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise AccessBoundaryError("unknown: input path must be relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise AccessBoundaryError("unknown: input path leaves the approved root")
    return path


def text(value):
    return isinstance(value, str) and bool(value.strip())


def protocol_path_scope(receipt, path, *, create=False):
    """Admit one exact current protocol before touching its file, never a directory-wide read grant."""
    scope = receipt.get("protocol_access")
    if (not isinstance(scope, dict) or set(scope) != {"purpose", "new_directory", "read_path"}
            or scope["purpose"] != "current_baseline_protocol"
            or not isinstance(receipt.get("output_root"), str) or not Path(receipt["output_root"]).is_absolute()
            or not isinstance(scope["read_path"], str) or not Path(scope["read_path"]).is_absolute()):
        raise AccessBoundaryError("unknown: exact current-protocol scope required")
    root = Path(receipt["output_root"]).resolve()
    admitted = Path(scope["read_path"]).resolve()
    if (Path(scope["read_path"]) != admitted or admitted.name != "protocol.json"
            or not admitted.is_relative_to(root)):
        raise AccessBoundaryError("unknown: current protocol path is outside its declared scope")
    directory = scope["new_directory"]
    if directory is not None:
        if (not isinstance(directory, str) or not Path(directory).is_absolute()
                or Path(directory) != Path(directory).resolve() or Path(directory).resolve() != admitted.parent):
            raise AccessBoundaryError("unknown: new directory and exact protocol path disagree")
    if create:
        if directory is None or Path(path).resolve() != admitted.parent:
            raise AccessBoundaryError("unknown: only the exact new protocol directory may be created")
    elif Path(path).resolve() != admitted:
        raise AccessBoundaryError("unknown: protocol path was not explicitly admitted")
    return admitted


def validate_access_receipt(receipt):
    """Complete self-contained admission before following config, protocol or input pointers."""
    required = {"schema_version", "decision", "purpose", "custodian", "version", "config_sha256",
                "config_path", "output_root", "protocol_access", "assets_root", "files", "aggregates"}
    if (not isinstance(receipt, dict) or set(receipt) != required
            or type(receipt["schema_version"]) is not int or receipt["schema_version"] != 1
            or receipt["decision"] != "allowed" or receipt["purpose"] != "production_baseline_local"
            or not text(receipt["custodian"]) or not text(receipt["version"])
            or not valid_sha(receipt["config_sha256"])
            or not isinstance(receipt["files"], list) or not isinstance(receipt["aggregates"], list)):
        raise AccessBoundaryError("unknown: invalid custodian receipt admission or purpose")
    for key in ("config_path", "output_root", "assets_root"):
        value = receipt[key]
        if not text(value) or not Path(value).is_absolute() or Path(value) != Path(value).resolve():
            raise AccessBoundaryError("unknown: invalid canonical receipt metadata path")
    scope = receipt["protocol_access"]
    protocol_path_scope(receipt, scope.get("read_path", "") if isinstance(scope, dict) else "")
    root = Path(receipt["assets_root"])
    keys = set()
    for entry in receipt["files"]:
        required_file = {"logical_path", "path", "sha256", "roles", "content_scope", "source_identity", "version"}
        if (not isinstance(entry, dict) or not required_file <= set(entry)
                or set(entry)-required_file-{"lineage_sha256"} or not valid_sha(entry["sha256"])
                or not text(entry["source_identity"]) or not text(entry["version"])
                or not isinstance(entry["roles"], list) or not entry["roles"]):
            raise AccessBoundaryError("unknown: incomplete approved input identity")
        inside(root, entry["logical_path"])
        inside(root, entry["path"])
        for role in entry["roles"]:
            if (not isinstance(role, str) or role not in SCOPES or SCOPES[role] != entry["content_scope"]
                    or (entry["logical_path"], role) in keys):
                raise AccessBoundaryError("unknown: conflicting or mixed/protected input scope")
            if role in {"metadata", "weights"} and entry["path"] != entry["logical_path"]:
                raise AccessBoundaryError("unknown: model packages require an explicitly approved bundle path")
            if role == "exposure" and not valid_sha(entry.get("lineage_sha256")):
                raise AccessBoundaryError("unknown: missing prior model-lineage identity")
            keys.add((entry["logical_path"], role))
    ids = set()
    fields = {"run_id", "pool", "version", "split", "approved_count", "source_identity", "purpose"}
    for entry in receipt["aggregates"]:
        if (not isinstance(entry, dict) or set(entry) != fields or not text(entry["run_id"])
                or entry["run_id"] in ids or entry["pool"] != "T"
                or not text(entry["split"]) or entry["split"] not in {"test", "sealed"}
                or not text(entry["version"]) or not text(entry["source_identity"])
                or entry["purpose"] != "aggregate_count_only" or type(entry["approved_count"]) is not int
                or entry["approved_count"] < 0):
            raise AccessBoundaryError("unknown: invalid aggregate-only receipt identity or scope")
        ids.add(entry["run_id"])


class ReceiptSnapshot(Mapping):
    """One pinned metadata read, semantically admitted before exposing any dependent paths."""
    def __init__(self, reference, raw):
        path, expected = reference
        if type(raw) is not bytes or not valid_sha(expected) or hashlib.sha256(raw).hexdigest() != expected:
            raise AccessBoundaryError("unknown: access-receipt identity mismatch")
        record = json.loads(raw)
        validate_access_receipt(record)
        self._record = record
        self.reference = (str(Path(path).resolve()), expected)
        self.sha256 = expected

    def __getitem__(self, key):
        return deepcopy(self._record[key])

    def __iter__(self):
        return iter(self._record)

    def __len__(self):
        return len(self._record)


def read_access_reference(reference):
    path, expected = reference
    if not valid_sha(expected):
        raise AccessBoundaryError("unknown: missing fixed access-receipt digest")
    return ReceiptSnapshot(reference, Path(path).read_bytes())


class AccessApproval:
    """Only built from an external, caller-pinned approval; configuration never constructs it."""

    def __init__(self, receipt, config_sha, assets_root):
        if (not isinstance(receipt, ReceiptSnapshot) or receipt["config_sha256"] != config_sha
                or receipt["assets_root"] != str(Path(assets_root).resolve())):
            raise AccessBoundaryError("unknown: missing or mismatched custodian access scope")
        self.root = Path(assets_root).resolve()
        self.output_root = Path(receipt["output_root"]).resolve()
        self.protocol_access = deepcopy(receipt["protocol_access"])
        protocol_path_scope(receipt, self.protocol_access.get("read_path", "") if isinstance(self.protocol_access, dict) else "")
        self.sha256 = receipt.sha256
        self.reference = receipt.reference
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

    def content_hash(self, logical_path, role):
        entry = self.entry(logical_path, role)
        value = hashlib.sha256()
        with inside(self.root, entry["path"]).open("rb") as stream:
            while chunk := stream.read(STREAM_CHUNK_BYTES):
                value.update(chunk)
        actual = value.hexdigest()
        if actual != entry["sha256"]:
            raise AccessBoundaryError("unknown: approved streamed input identity changed")
        return actual

    def bounded_content(self, logical_path, role, limit):
        entry = self.entry(logical_path, role)
        value, chunks, total = hashlib.sha256(), [], 0
        with inside(self.root, entry["path"]).open("rb") as stream:
            while chunk := stream.read(STREAM_CHUNK_BYTES):
                total += len(chunk)
                if total > limit:
                    raise AccessBoundaryError("unknown: model metadata exceeds its bounded inspection limit")
                value.update(chunk)
                chunks.append(chunk)
        if value.hexdigest() != entry["sha256"]:
            raise AccessBoundaryError("unknown: approved bounded input identity changed")
        return b"".join(chunks)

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


def input_hash(config, path, role):
    input_entry(config, path, role)
    return approval(config).content_hash(path, role)


def bounded_input_content(config, path, role, limit):
    input_entry(config, path, role)
    return approval(config).bounded_content(path, role, limit)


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
