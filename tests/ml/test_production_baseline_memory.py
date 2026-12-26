"""Temp dual-model retention checks, bounded-read sentinels, and receipt-zero-read entries."""
import builtins
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_production_baseline_boundary import (
    authorize_a, baseline, boundary as boundary, fake_predictor_runtime as fake_predictor_runtime, freeze_cli, sha,
)
from scripts.production_baseline_access import STREAM_CHUNK_BYTES


@pytest.fixture
def dual(boundary, monkeypatch):
    case = boundary
    authorize_a(case)
    weights = b"SYNTHETIC-Y-WEIGHTS-" * (STREAM_CHUNK_BYTES // 4)
    metadata = {"version": "synthetic-y", "labels": ["open_label", "healthy"], "architecture": "synthetic",
                "input_size": 64, "threshold": .5, "margin": .1, "manifest_sha256": "c"*64,
                "unused_metadata_payload": "bounded-and-not-cached" * 100}
    (case.assets/"bundle-y").mkdir()
    for name, raw, role, scope in (("metadata.json", json.dumps(metadata).encode(), "metadata", "model_metadata"),
                                    ("weights.pt", weights, "weights", "model_weights")):
        path = "bundle-y/"+name
        (case.assets/path).write_bytes(raw)
        case.receipt["files"].append({"logical_path": path, "path": path, "sha256": sha(raw), "roles": [role],
                                      "content_scope": scope, "source_identity": "synthetic-y-only", "version": "1"})
    case.config["packages"]["y"] = {"bundle": "bundle-y", "matched_package": {"version": "synthetic-y", "weights_sha256": sha(weights)}}
    case.config["runs"][1]["model"] = "y"
    case.config["exposure_manifests"]["y"] = case.config["exposure_manifests"]["x"]
    case.config["exposure_sources"]["y"] = case.config["exposure_sources"]["x"]
    rights = (case.assets/"rights-a.csv").read_bytes()  # Synthetic setup only, before model-read sentinel installation.
    (case.assets/"rights-b.csv").write_bytes(rights)
    next(item for item in case.receipt["files"] if item["logical_path"] == "rights-b.csv")["sha256"] = sha(rights)
    binding = deepcopy(case.config["evaluation_authorizations"][0])
    binding["id"] = "fixture-b"
    binding["scope"].update(run_ids=["b"], model="y", pool="B",
                            manifest={"path": "protected-b.csv", "sha256": next(
                                item["sha256"] for item in case.receipt["files"] if item["logical_path"] == "protected-b.csv")},
                            rights_table={"path": "rights-b.csv", "sha256": sha(rights)})
    case.config["evaluation_authorizations"].append(binding)
    case.config_path.write_text(json.dumps(case.config), encoding="utf-8")
    case.receipt["config_sha256"] = sha(case.config_path.read_bytes())
    case.full_allowed, case.full_reads, case.stream_reads, case.phase = set(), [], [], "setup"
    model_paths = {(case.assets/bundle/name).resolve(): (model, name)
                   for model, bundle in (("x", "bundle"), ("y", "bundle-y")) for name in ("metadata.json", "weights.pt")}
    original_open = Path.open

    class ReadSentinel:
        def __init__(self, file, path):
            self.file, self.path = file, path

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def read(self, size=-1):
            if self.path not in case.full_allowed:
                assert type(size) is int and 0 < size <= STREAM_CHUNK_BYTES, "non-active package made an unbounded read"
                case.stream_reads.append((case.phase, model_paths[self.path], size))
            elif size < 0:
                case.full_reads.append((case.phase, model_paths[self.path]))
            return self.file.read(size)

        def __getattr__(self, name):
            return getattr(self.file, name)

    def sentinel_open(path, *args, **kwargs):
        file = original_open(path, *args, **kwargs)
        actual = path.resolve()
        mode = args[0] if args else kwargs.get("mode", "r")
        return ReadSentinel(file, actual) if actual in model_paths and not any(flag in mode for flag in "wax+") else file

    monkeypatch.setattr(Path, "open", sentinel_open)

    def capture(protocol, config, run_id):
        run = next(run for run in protocol["runs"] if run["id"] == run_id)
        baseline.preflight_run(protocol, config, run)
        case.full_allowed.add((case.assets/case.config["packages"][run["model"]]["bundle"]/"weights.pt").resolve())
        try:
            return baseline.capture_run_snapshot(protocol, config, run_id)
        finally:
            case.full_allowed.clear()

    case.capture = capture
    return case


def assert_bounded_identity_cache(config):
    assert "_package_snapshots" not in config
    assert set(config["_package_checks"]) == {"x", "y"}

    def inspect(value):
        assert not isinstance(value, (bytes, bytearray, memoryview)), "identity cache retained package content"
        if isinstance(value, dict):
            assert "unused_metadata_payload" not in value
            for item in value.values():
                inspect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                inspect(item)

    inspect(config["_package_checks"])


@pytest.mark.parametrize("stage", ["plan", "freeze", "load", "report"])
def test_nonmeasurement_entries_never_capture_full_model_weights(dual, monkeypatch, stage):
    case = dual
    loaded = []
    original = baseline.load_config

    def observe(*args, **kwargs):
        config = original(*args, **kwargs)
        loaded.append(config)
        return config

    monkeypatch.setattr(baseline, "load_config", observe)
    path = freeze_cli(case) if stage in {"load", "report"} else case.output/"protocol.json"
    case.phase = stage
    flags = case.pin()
    if stage in {"plan", "freeze"}:
        argv = [stage, "--config", str(case.config_path), "--assets-root", str(case.assets), *flags]
        if stage == "freeze":
            argv += ["--output", str(case.output)]
        baseline.main(argv)
    elif stage == "load":
        baseline.load_protocol(path, (case.receipt_path, flags[-1]))
    else:
        baseline.main(["report", "--protocol", str(path), *flags])
    assert loaded and not case.full_reads
    for config in loaded:
        assert config["_active_package_snapshot"] is None and config["_active_model"] is None
        if stage != "plan":
            assert_bounded_identity_cache(config)


def test_x_run_retains_only_x_snapshot_and_y_has_only_bounded_identity_checks(dual, fake_predictor_runtime):
    case = dual
    path = freeze_cli(case)
    protocol, config = baseline.load_protocol(path, (case.receipt_path, case.pin()[-1]), active_run="a")
    assert not case.full_reads and config["_active_package_snapshot"] is None
    assert_bounded_identity_cache(config)
    case.phase = "capture-x"
    snapshot = case.capture(protocol, config, "a")
    assert snapshot is config["_active_package_snapshot"] and config["_active_model"] == "x"
    assert case.full_reads == [("capture-x", ("x", "weights.pt"))]
    assert any(model == ("y", "weights.pt") for _, model, _ in case.stream_reads)
    assert_bounded_identity_cache(config)
    with pytest.raises(ValueError, match="non-active"):
        baseline.package_snapshot(config, "y")
    with pytest.raises(ValueError, match="non-active weights"):
        baseline.approved_input_bytes(config, "bundle-y/weights.pt", "weights")
    baseline.predictor_from_snapshot(protocol, config, "x")
    assert ("memory-load-stub", snapshot.weights) in fake_predictor_runtime[1]


def test_parent_keeps_no_complete_weights_and_each_child_captures_only_its_run(dual, fake_predictor_runtime, monkeypatch):
    case = dual
    path = freeze_cli(case)
    loaded = []
    original = baseline.load_protocol

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        loaded.append(result[1])
        return result

    def synthetic_run(protocol, config, run_id, output):
        case.capture(protocol, config, run_id)
        baseline.predictor_from_snapshot(protocol, config, config["_active_model"])
        assert_bounded_identity_cache(config)
        return {"run": run_id, "measured_images": 0, "excluded_in_train_split": 0,
                "needs_retake": 0, "failed_requests": 0, "latency_ms": {}}

    def child(argv, **kwargs):
        parent = loaded[0]
        assert parent["_active_package_snapshot"] is None and parent["_active_model"] is None
        assert_bounded_identity_cache(parent)
        case.phase = "child-"+argv[argv.index("--run")+1]
        baseline.main(argv[2:])
        case.phase = "parent"
        assert parent["_active_package_snapshot"] is None
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(baseline, "load_protocol", observe)
    monkeypatch.setattr(baseline, "measure_run", synthetic_run)
    monkeypatch.setattr(baseline.subprocess, "run", child)
    case.phase = "parent"
    baseline.main(["measure", "--protocol", str(path), *case.pin()])
    assert len(loaded) == 3 and loaded[0]["_active_package_snapshot"] is None
    assert [config["_active_model"] for config in loaded[1:]] == ["x", "y"]
    assert case.full_reads == [("child-a", ("x", "weights.pt")), ("child-b", ("y", "weights.pt"))]


@pytest.mark.parametrize("fault", ["x_bytes", "y_bytes", "y_protocol"])
def test_any_model_identity_mismatch_refuses_before_construction_without_full_reads(dual, fake_predictor_runtime, fault):
    case = dual
    path = freeze_cli(case)
    if fault == "y_protocol":
        protocol = json.loads(path.read_text(encoding="utf-8"))
        protocol["packages"]["y"]["version"] = "foreign"
        path.write_text(json.dumps(protocol), encoding="utf-8")
    else:
        bundle = "bundle" if fault == "x_bytes" else "bundle-y"
        (case.assets/bundle/"weights.pt").write_bytes(b"unapproved")
    with pytest.raises(ValueError):
        baseline.load_protocol(path, (case.receipt_path, case.pin()[-1]), active_run="a")
    assert not case.full_reads and not fake_predictor_runtime[1]


@pytest.mark.parametrize("change", ["replace", "deny_open"])
def test_active_only_snapshot_survives_fake_path_change_and_model_never_reopens(dual, fake_predictor_runtime, change):
    case = dual
    path = freeze_cli(case)
    protocol, config = baseline.load_protocol(path, (case.receipt_path, case.pin()[-1]), active_run="a")
    snapshot = case.capture(protocol, config, "a")
    if change == "replace":
        for name in ("metadata.json", "weights.pt"):
            (case.assets/"bundle"/name).write_bytes(b"changed-after-approved-snapshot")
    case.blocked.update((case.assets/"bundle"/name).resolve() for name in ("metadata.json", "weights.pt"))
    baseline.predictor_from_snapshot(protocol, config, "x")
    assert ("memory-load-stub", snapshot.weights) in fake_predictor_runtime[1]
    baseline.input_hashes(config)
    assert len(case.full_reads) == 1 and config["_active_model"] == "x"
    assert_bounded_identity_cache(config)


def test_inspection_mode_cannot_implicitly_acquire_a_snapshot(dual):
    case = dual
    path = freeze_cli(case)
    protocol, config = baseline.load_protocol(path, (case.receipt_path, case.pin()[-1]))
    with pytest.raises(ValueError, match="active validated run"):
        case.capture(protocol, config, "a")
    assert config["_active_package_snapshot"] is None and not case.full_reads


@pytest.mark.parametrize("file", ["metadata.json", "weights.pt"])
def test_active_bytes_changed_between_identity_check_and_capture_refuse_before_build(dual, fake_predictor_runtime, file):
    case = dual
    path = freeze_cli(case)
    protocol, config = baseline.load_protocol(path, (case.receipt_path, case.pin()[-1]), active_run="a")
    (case.assets/"bundle"/file).write_bytes(b"changed-before-capture")
    with pytest.raises(ValueError, match="unknown"):
        case.capture(protocol, config, "a")
    assert config["_active_package_snapshot"] is None and not fake_predictor_runtime[1]


def test_nonactive_metadata_inspection_has_a_fixed_size_bound(dual):
    case = dual
    raw = b" " * (baseline.MODEL_METADATA_LIMIT_BYTES + STREAM_CHUNK_BYTES)
    (case.assets/"bundle-y/metadata.json").write_bytes(raw)
    next(item for item in case.receipt["files"] if item["logical_path"] == "bundle-y/metadata.json")["sha256"] = sha(raw)
    with pytest.raises(ValueError, match="bounded inspection limit"):
        freeze_cli(case)
    assert not case.full_reads


@pytest.mark.parametrize("stage", ["plan", "freeze"])
@pytest.mark.parametrize("flags_kind", ["none", "path_only", "digest_only"])
def test_missing_paired_receipt_is_rejected_before_any_config_or_other_read(boundary, monkeypatch, stage, flags_kind):
    case = boundary
    flags = case.pin()
    supplied = [] if flags_kind == "none" else flags[:2] if flags_kind == "path_only" else flags[2:]
    argv = [stage, "--config", str(case.config_path), "--assets-root", str(case.assets), *supplied]
    if stage == "freeze":
        argv += ["--output", str(case.output)]
    attempts = []

    def forbid(*args, **kwargs):
        attempts.append("unexpected read/open")
        pytest.fail("missing receipt must not open config/protocol/data/model/receipt")

    with monkeypatch.context() as guard:
        guard.setattr(builtins, "open", forbid)
        guard.setattr(io, "open", forbid)
        with pytest.raises(SystemExit) as error:
            baseline.main(argv)
    assert error.value.code == 2 and not attempts


@pytest.mark.parametrize("kind", ["none", "invalid_snapshot", "snapshot_without_reference", "mismatched_reference"])
def test_load_config_requires_corresponding_admitted_snapshot_before_any_io(boundary, monkeypatch, kind):
    case = boundary
    flags = case.pin()
    reference = (case.receipt_path, flags[-1])
    snapshot = baseline.read_access_reference(reference)
    if kind == "none":
        reference, snapshot = None, None
    elif kind == "invalid_snapshot":
        snapshot = {"decision": "allowed"}
    elif kind == "snapshot_without_reference":
        reference = None
    else:
        reference = (case.receipt_path, "0"*64)

    def forbid(*args, **kwargs):
        pytest.fail("invalid receipt context must not open any metadata or input")

    with monkeypatch.context() as guard:
        guard.setattr(builtins, "open", forbid)
        guard.setattr(io, "open", forbid)
        with pytest.raises(ValueError, match="unknown"):
            baseline.load_config(case.config_path, case.assets, reference, snapshot)
