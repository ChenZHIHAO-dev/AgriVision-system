"""Only temp inputs/receipts. Exercise the real access gate and public argv dispatcher."""
import builtins
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/production_baseline.py"
spec = importlib.util.spec_from_file_location("boundary_baseline", SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def boundary(tmp_path, monkeypatch):
    project, assets = tmp_path/"project", tmp_path/"assets"
    project.mkdir()
    assets.mkdir()
    protected = assets/"protected-mixed.csv"
    protected.write_text("path,label,split\nsecret-id,SEALED_LABEL_SENTINEL,test\n", encoding="utf-8")
    config = {"schema_version": 2, "threads": 2, "warmup": 0,
              "packages": {"x": {"bundle": "bundle", "matched_package": {"version": "synthetic", "weights_sha256": sha(b'fake')}}},
              "exposure_manifests": {"x": "protected-train-mixed.csv"}, "exposure_sources": {"x": "protected-sources.csv"},
              "runs": [{"id": name, "pool": pool, "model": "x", "manifest": "protected-"+name+".csv",
                        "rights_from": "rights-"+name+".csv", "strata_from": "strata-"+name+".csv",
                        "strata": ["organ"], "split": "val", "data_root": "."}
                       for name, pool in (("a", "A"), ("b", "B"))] + [
                           {"id": "t", "pool": "T", "split": "test", "model": "unused",
                            "manifest": protected.name, "rights_from": protected.name, "strata_from": protected.name}],
              "evaluation_authorizations": []}
    files = []

    def add(logical, path, role, raw, scope, **extra):
        destination = assets/path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        files.append({"logical_path": logical, "path": path, "sha256": sha(raw), "roles": [role],
                      "content_scope": scope, "source_identity": "synthetic-only", "version": "fixture-v1", **extra})

    for name in ("a", "b"):
        raw = b"path,label,group,sha256,split\nopen.jpg,open_label,g,"+b'a'*64+b",val\n"
        add("protected-"+name+".csv", "open-"+name+".csv", "manifest", raw, "open_development")
        add("rights-"+name+".csv", "rights-"+name+".csv", "rights", b"path,rights_status\nopen.jpg,denied\n", "open_development")
        add("strata-"+name+".csv", "strata-"+name+".csv", "strata", b"path,organ\nopen.jpg,leaf\n", "open_development")
    add("protected-train-mixed.csv", "train-only.csv", "exposure",
        b"path,label,sha256,split\nold.jpg,open_label,"+b'b'*64+b",train\n", "train_only", lineage_sha256="c"*64)
    add("protected-sources.csv", "train-sources-only.csv", "exposure_sources",
        b"path,source_sha256,split\nold.jpg,"+b'b'*64+b",train\n", "train_only")
    metadata = {"version": "synthetic", "labels": ["open_label", "healthy"], "architecture": "synthetic",
                "input_size": 64, "threshold": .5, "margin": .1, "manifest_sha256": "c"*64}
    add("bundle/metadata.json", "bundle/metadata.json", "metadata", json.dumps(metadata).encode(), "model_metadata")
    add("bundle/weights.pt", "bundle/weights.pt", "weights", b"fake", "model_weights")
    config_path, receipt_path = project/"config.json", project/"approved-access.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    receipt = {"schema_version": 1, "decision": "allowed", "purpose": "production_baseline_local",
               "custodian": "SYNTHETIC TEST FIXTURE ONLY", "version": "fixture-v1",
               "config_path": str(config_path.resolve()), "output_root": str(project.resolve()),
               "protocol_access": {"purpose": "current_baseline_protocol",
                                   "new_directory": str((project/"new-synthetic-protocol").resolve()),
                                   "read_path": str((project/"new-synthetic-protocol/protocol.json").resolve())},
               "config_sha256": sha(config_path.read_bytes()), "assets_root": str(assets.resolve()), "files": files,
               "aggregates": [{"run_id": "t", "pool": "T", "version": "aggregate-fixture-v1", "split": "test",
                               "approved_count": 7, "source_identity": "synthetic-source-version", "purpose": "aggregate_count_only"}]}
    reads = []
    real_open, real_builtin, real_io = Path.open, builtins.open, io.open
    blocked = {protected.resolve(), *(assets/name for name in ("protected-a.csv", "protected-b.csv",
                                                               "protected-train-mixed.csv", "protected-sources.csv"))}

    def check(path, mode):
        if isinstance(path, (str, Path)) and not any(character in mode for character in "wax+"):
            actual = Path(path).resolve()
            assert actual not in blocked, "restricted synthetic source was opened"
            if actual.is_relative_to(assets):
                reads.append(actual)

    def guarded_open(path, mode="r", *args, **kwargs):
        check(path, mode)
        return real_open(path, mode, *args, **kwargs)

    def guarded_builtin(path, mode="r", *args, **kwargs):
        check(path, mode)
        return real_builtin(path, mode, *args, **kwargs)

    def guarded_io(path, mode="r", *args, **kwargs):
        check(path, mode)
        return real_io(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(builtins, "open", guarded_builtin)
    monkeypatch.setattr(io, "open", guarded_io)
    monkeypatch.setattr(baseline, "ROOT", project)
    monkeypatch.setattr(baseline, "SCORING_FILES", ["score.py"])
    (project/"score.py").write_text("# synthetic scoring source\n")
    monkeypatch.setattr(baseline, "environment_identity", lambda: {"execution_device": "cpu", "torch": "fake", "torch_interop_threads": 1})
    git_calls = []

    def git_stub(argv, **kwargs):
        assert argv[0] == "git", "no OS measurement/model subprocess may run"
        git_calls.append(argv)
        return SimpleNamespace(stdout="synthetic-commit" if argv[1] == "rev-parse" else "")

    monkeypatch.setattr(baseline.subprocess, "run", git_stub)
    monkeypatch.setattr(baseline, "measure_run", lambda *args: pytest.fail("must not call model measurement"))

    def pin():
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        return ["--access-approval", str(receipt_path), "--access-approval-sha256", sha(receipt_path.read_bytes())]

    def loaded():
        flags = pin()
        return baseline.load_config(config_path, assets, (receipt_path, flags[-1]))

    return SimpleNamespace(project=project, assets=assets, config=config, config_path=config_path,
                           receipt=receipt, receipt_path=receipt_path, pin=pin, loaded=loaded, reads=reads,
                           git_calls=git_calls, blocked=blocked, output=project/"new-synthetic-protocol")


def freeze_cli(case):
    baseline.main(["freeze", "--config", str(case.config_path), "--assets-root", str(case.assets),
                   "--output", str(case.output), *case.pin()])
    return case.output/"protocol.json"


def test_public_multi_pool_plan_freeze_load_measure_report_use_only_approved_projections(boundary, capsys):
    case = boundary
    baseline.main(["plan", "--config", str(case.config_path), "--assets-root", str(case.assets), *case.pin()])
    planned = json.loads(capsys.readouterr().out)
    t = planned[-1]
    assert t["images"] == 7 and set(t) == {"id", "pool", "images", "count_status", "aggregate_identity"}
    path = freeze_cli(case)
    capsys.readouterr()
    protocol, _ = baseline.load_protocol(path, (case.receipt_path, case.pin()[-1]))
    assert protocol["schema_version"] == 5 and protocol["runs"][-1] == t
    assert all("protected" not in name for name in protocol["input_files_sha256"] if name.startswith("T:"))
    serialized_t = json.dumps(t)
    assert not any(value in serialized_t for value in ("label", "classes", "sample_id", "manifest", "sha256-original"))
    baseline.main(["measure", "--protocol", str(path), *case.pin()])
    assert json.loads(capsys.readouterr().out)["status"] == "count_only"
    assert sorted(child.name for child in case.output.iterdir()) == ["protocol.json"]
    with pytest.raises(ValueError, match="count-only"):
        baseline.main(["measure", "--protocol", str(path), "--run", "a", *case.pin()])
    baseline.main(["report", "--protocol", str(path), *case.pin()])
    result = capsys.readouterr().out
    assert "7" in result and "aggregate-fixture-v1" in result
    assert "SEALED_LABEL_SENTINEL" not in path.read_text() + result
    assert not any("protected" in path.name for path in case.reads)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong_pool", "wrong_split", "no_version", "no_source", "negative", "missing_count", "labels", "wrong_purpose"])
def test_unknown_aggregate_blocks_complete_protocol_before_any_asset_read(boundary, fault, capsys):
    case = boundary
    aggregate = case.receipt["aggregates"][0]
    if fault == "missing":
        case.receipt["aggregates"] = []
    elif fault == "duplicate":
        case.receipt["aggregates"].append(dict(aggregate))
    else:
        key, value = {"wrong_pool": ("pool", "A"), "wrong_split": ("split", "val"), "no_version": ("version", ""),
                      "no_source": ("source_identity", ""), "negative": ("approved_count", -1),
                      "missing_count": ("approved_count", None), "labels": ("labels", ["forbidden"]),
                      "wrong_purpose": ("purpose", "training")}[fault]
        aggregate[key] = value
    if fault == "missing":
        baseline.main(["plan", "--config", str(case.config_path), "--assets-root", str(case.assets), *case.pin()])
        result = json.loads(capsys.readouterr().out)
        assert result[-1]["status"] == "unknown" and result[-1]["images"] is None
    else:
        with pytest.raises(ValueError, match="unknown"):
            baseline.main(["plan", "--config", str(case.config_path), "--assets-root", str(case.assets), *case.pin()])
    with pytest.raises(ValueError, match="unknown"):
        freeze_cli(case)
    assert not case.reads and not case.git_calls and not case.output.exists()


@pytest.mark.parametrize("role", ["manifest", "rights", "strata", "exposure", "exposure_sources", "metadata", "weights", "evidence"])
@pytest.mark.parametrize("fault", ["missing", "mixed"])
def test_whole_chain_admits_dependencies_before_reading_any_other_asset(boundary, role, fault):
    case = boundary
    if role == "evidence":
        case.config["evaluation_authorizations"] = [{"scope": {"run_ids": ["a"]}, "source": {"record": {"path": "blocked-evidence"}}}]
        case.config_path.write_text(json.dumps(case.config))
        case.receipt["config_sha256"] = sha(case.config_path.read_bytes())
        if fault == "mixed":
            case.receipt["files"].append({"logical_path": "blocked-evidence", "path": "blocked-evidence", "sha256": "a"*64,
                                         "roles": [role], "content_scope": "mixed_protected", "source_identity": "test", "version": "1"})
    else:
        entry = next(item for item in case.receipt["files"] if role in item["roles"])
        if fault == "missing":
            case.receipt["files"].remove(entry)
        else:
            entry["content_scope"] = "mixed_protected"
    with pytest.raises(ValueError, match="unknown"):
        freeze_cli(case)
    assert not case.reads and not case.output.exists()


@pytest.mark.parametrize("stage", ["plan", "freeze", "measure", "report", "load"])
def test_public_entries_do_not_treat_configuration_as_an_access_approval(boundary, stage, capsys):
    case = boundary
    # An embedded claim is not a caller-pinned external receipt, even when it says allowed.
    case.config["_access_approval"] = {"decision": "allowed"}
    case.config_path.write_text(json.dumps(case.config))
    if stage in {"plan", "freeze"}:
        argv = [stage, "--config", str(case.config_path), "--assets-root", str(case.assets)]
        if stage == "freeze":
            argv += ["--output", str(case.output)]
        with pytest.raises(SystemExit) as error:
            baseline.main(argv)
        assert error.value.code == 2
    else:
        with pytest.raises(ValueError, match="unknown"):
            if stage == "load":
                baseline.load_protocol(case.assets/"protected-mixed.csv")
            else:
                baseline.main([stage, "--protocol", str(case.assets/"protected-mixed.csv")])
    assert not case.reads and not case.output.exists()


@pytest.mark.parametrize("schema", [1, 2, 3, 4])
def test_legacy_load_measure_report_never_reopens_old_configuration_or_source(boundary, schema):
    case = boundary
    (case.project/"legacy").mkdir()
    path = case.project/"legacy/protocol.json"
    path.write_text(json.dumps({"schema_version": schema, "config": str(case.assets/"protected-mixed.csv"),
                                "assets_root": str(case.assets)}))
    case.blocked.add(path.resolve())
    flags = case.pin()
    for stage in ("load", "measure", "report"):
        with pytest.raises(ValueError, match="not explicitly admitted"):
            if stage == "load":
                baseline.load_protocol(path, (case.receipt_path, flags[-1]))
            else:
                baseline.main([stage, "--protocol", str(path), *flags])
    assert not case.reads


@pytest.mark.parametrize("fault", ["digest", "config", "root", "purpose", "decision"])
def test_mismatched_external_access_receipt_is_not_used(boundary, fault):
    case = boundary
    if fault != "digest":
        key = {"config": "config_sha256", "root": "assets_root", "purpose": "purpose", "decision": "decision"}[fault]
        case.receipt[key] = "wrong"
    flags = case.pin()
    if fault == "digest":
        flags[-1] = "0"*64
    with pytest.raises(ValueError, match="unknown"):
        baseline.main(["freeze", "--config", str(case.config_path), "--assets-root", str(case.assets),
                       "--output", str(case.output), *flags])
    assert not case.reads and not case.output.exists()


def test_changed_approved_projection_never_falls_back_to_raw_mixed_source(boundary):
    case = boundary
    config = case.loaded()
    (case.assets/"open-a.csv").write_text("changed")
    with pytest.raises(ValueError, match="projection bytes changed"):
        baseline.select_rows(config, case.config["runs"][0])


def test_lineage_identity_uses_only_prior_receipt_and_never_hashes_old_training_table(boundary):
    case = boundary
    entry = next(item for item in case.receipt["files"] if "exposure" in item["roles"])
    entry.pop("lineage_sha256")
    with pytest.raises(ValueError, match="model-lineage"):
        baseline.check_packages(case.loaded())
    assert not any("protected" in path.name for path in case.reads)


def test_direct_row_selection_and_completed_validation_refuse_counted_pool_before_files(boundary):
    case = boundary
    config = case.loaded()
    with pytest.raises(ValueError, match="row-selection"):
        baseline.select_rows(config, case.config["runs"][-1])
    with pytest.raises(ValueError, match="per-image"):
        baseline.validate_completed_outputs({}, config, case.config["runs"][-1], case.assets, {})
    assert not case.reads


def authorize_a(case):
    row = {"path": "open.jpg", "label": "open_label", "group": "g", "sha256": "a"*64, "split": "val",
           "source": "synthetic-source", "source_version": "1", "rights_status": "evaluation_allowed"}
    import csv
    from io import StringIO

    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)
    raw = stream.getvalue().encode()
    (case.assets/"rights-a.csv").write_bytes(raw)
    next(item for item in case.receipt["files"] if item["logical_path"] == "rights-a.csv")["sha256"] = sha(raw)
    for name, content, role, scope in (("source.json", b'{"version":1}', "evidence", "non_sample_evidence"),
                                      ("evidence.txt", b'SYNTHETIC EVALUATION ONLY', "evidence", "non_sample_evidence"),
                                      ("open.jpg", b'NOT A REAL IMAGE', "image", "open_evaluation_image")):
        (case.assets/name).write_bytes(content)
        case.receipt["files"].append({"logical_path": name, "path": name, "sha256": sha(content), "roles": [role],
                                      "content_scope": scope, "source_identity": "fixture-only", "version": "1"})
    manifest_sha = next(item["sha256"] for item in case.receipt["files"] if item["logical_path"] == "protected-a.csv")
    case.config["evaluation_authorizations"] = [{"id": "fixture-allow", "decision": "allowed", "purpose": "evaluation",
        "source": {"id": "synthetic-source", "version": "1", "version_field": "version", "identity": {"version": 1},
                   "record": {"path": "source.json", "sha256": sha(b'{"version":1}')}},
        "evidence": [{"path": "evidence.txt", "sha256": sha(b'SYNTHETIC EVALUATION ONLY')}],
        "scope": {"run_ids": ["a"], "model": "x", "pool": "A", "split": "val", "truth": "known", "data_root": ".",
                  "labels": ["open_label"], "manifest": {"path": "protected-a.csv", "sha256": manifest_sha},
                  "rights_table": {"path": "rights-a.csv", "sha256": sha(raw)}}}]
    case.config_path.write_text(json.dumps(case.config))
    case.receipt["config_sha256"] = sha(case.config_path.read_bytes())


def test_public_positive_batch_child_keeps_external_receipt_and_strict_report_gate(boundary, monkeypatch, capsys):
    case = boundary
    authorize_a(case)
    path = freeze_cli(case)
    capsys.readouterr()
    invocations = []

    def synthetic_measure(protocol, config, run_id, output):
        invocations.append(run_id)
        run = next(item for item in protocol["runs"] if item["id"] == run_id)
        rows, _, population = baseline.preflight_run(protocol, config, run)
        row = rows[0]
        package = protocol["packages"]["x"]
        baseline.capture_run_snapshot(protocol, config, run_id)
        metadata = json.loads(baseline.approved_input_bytes(config, "bundle/metadata.json", "metadata"))
        context = {"run": run_id, "model": "x", "scoring_commit": protocol["scoring_commit"],
                   "protocol_fingerprint": baseline.protocol_fingerprint(protocol)}
        record = {**context, "identity": row["sha256"], "path": row["path"], "label": row["label"], "truth": row["label"],
                  "group": row["group"], "strata": row["strata"], "exposed_to": [], "scores": [.9, .1],
                  "status": "scored", "correct": True, "entry_ms": 1., "model_ms": 2., "total_ms": 3.,
                  **baseline.decide([.9, .1], package["labels"], metadata)}
        summary = {**context, **population, "output_schema_version": 1, "package": package, "pool": "A", "truth": "known",
                   "manifest": run["manifest"], "manifest_sha256": run["manifest_sha256"], "threads": 2,
                   "torch_interop_threads": 1, "device": "cpu", "torch": "fake", "listed_images": 1, "measured_images": 1,
                   "excluded_in_train_split": 0, "needs_retake": 0, "failed_requests": 0, "statuses": {"scored": 1},
                   "all_measured": baseline.slice_summary([record]), "score": baseline.score([record], package["labels"], "known"),
                   "slices": {"leaf": baseline.slice_summary([record])},
                   "latency_ms": {key: {"p50": record[key], "p95": record[key]} for key in ("entry_ms", "model_ms", "total_ms")}}
        folder = output/run_id
        folder.mkdir()
        (folder/"summary.json").write_text(json.dumps(summary))
        (folder/"predictions.jsonl").write_text(json.dumps(record)+"\n")
        return summary

    def child_stub(argv, **kwargs):
        assert "--access-approval" in argv and argv[-1] == case.pin()[-1]
        baseline.main(argv[2:])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(baseline, "measure_run", synthetic_measure)
    monkeypatch.setattr(baseline.subprocess, "run", child_stub)
    baseline.main(["measure", "--protocol", str(path), *case.pin()])
    assert invocations == ["a"]
    capsys.readouterr()
    baseline.main(["report", "--protocol", str(path), *case.pin()])
    report = capsys.readouterr().out
    assert report.count("| 完成 |") == 1 and "SEALED_LABEL_SENTINEL" not in report
    state = json.loads((case.output/"execution-state.json").read_text(encoding="utf-8"))
    assert state["owner"]["mode"] == "batch" and state["runs"]["a"]["status"] == "completed"


@pytest.mark.parametrize("target", ["config", "scoring", "protocol_location"])
def test_protocol_cannot_redirect_metadata_reads_or_hashes_into_a_restricted_source(boundary, target):
    case = boundary
    path = freeze_cli(case)
    if target == "protocol_location":
        path = case.assets/"protocol.json"
        case.blocked.add(path.resolve())
    else:
        value = json.loads(path.read_text())
        if target == "config":
            value["config"] = str(case.assets/"protected-mixed.csv")
        else:
            value["scoring_files_sha256"][str(case.assets/"protected-mixed.csv")] = "a"*64
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="unknown"):
        baseline.load_protocol(path, (case.receipt_path, case.pin()[-1]))


def test_missing_model_lineage_declaration_is_not_an_empty_exposure_set(boundary):
    case = boundary
    case.config["exposure_manifests"] = {}
    case.config_path.write_text(json.dumps(case.config))
    case.receipt["config_sha256"] = sha(case.config_path.read_bytes())
    with pytest.raises(ValueError, match="model-lineage"):
        freeze_cli(case)
    assert not case.reads and not case.output.exists()


def test_declared_protected_source_cannot_be_relabelled_as_an_open_projection(boundary):
    case = boundary
    entry = next(item for item in case.receipt["files"] if item["logical_path"] == "protected-a.csv")
    entry["path"] = "./protected-mixed.csv"
    with pytest.raises(ValueError, match="protected"):
        freeze_cli(case)
    assert not case.reads and not case.output.exists()


@pytest.mark.parametrize("stage", ["load", "measure", "report"])
@pytest.mark.parametrize("schema", [4, 5])
def test_same_parent_neighbour_protocol_is_denied_before_any_open(boundary, stage, schema):
    case = boundary
    current = freeze_cli(case)
    neighbour = case.project/"history/protocol.json"
    neighbour.parent.mkdir()
    neighbour.write_text(json.dumps({"schema_version": schema}))
    case.blocked.add(neighbour.resolve())
    case.reads.clear()
    flags = case.pin()
    with pytest.raises(ValueError, match="not explicitly admitted"):
        if stage == "load":
            baseline.load_protocol(neighbour, (case.receipt_path, flags[-1]))
        else:
            baseline.main([stage, "--protocol", str(neighbour), *flags])
    assert not case.reads
    # The one explicitly admitted new protocol still works under exactly the same parent root.
    if stage == "load":
        assert baseline.load_protocol(current, (case.receipt_path, flags[-1]))[0]["schema_version"] == 5
    else:
        baseline.main([stage, "--protocol", str(current), *flags])


@pytest.mark.parametrize("fault", ["missing", "purpose", "directory", "read_path", "relative"])
@pytest.mark.parametrize("stage", ["load", "measure", "report"])
def test_exact_protocol_declaration_must_agree_before_open(boundary, fault, stage):
    case = boundary
    path = freeze_cli(case)
    case.blocked.add(path.resolve())
    scope = case.receipt["protocol_access"]
    if fault == "missing":
        case.receipt.pop("protocol_access")
    elif fault == "purpose":
        scope["purpose"] = "historical_audit"
    elif fault == "directory":
        scope["new_directory"] = str(case.project/"another")
    elif fault == "read_path":
        scope["read_path"] = str(case.project/"another/protocol.json")
    else:
        scope["read_path"] = "protocol.json"
    flags = case.pin()
    case.reads.clear()
    with pytest.raises(ValueError, match="unknown"):
        if stage == "load":
            baseline.load_protocol(path, (case.receipt_path, flags[-1]))
        else:
            baseline.main([stage, "--protocol", str(path), *flags])
    assert not case.reads


@pytest.mark.parametrize("populated", [False, True])
def test_freeze_never_claims_an_existing_exact_directory(boundary, populated, monkeypatch):
    case = boundary
    case.output.mkdir()
    if populated:
        (case.output/"protocol.json").write_text("old synthetic protocol must stay unopened")
    original = Path.open

    def no_protocol_open(path, *args, **kwargs):
        assert path.resolve() != (case.output/"protocol.json").resolve(), "existing protocol must not be touched"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_protocol_open)
    with pytest.raises(ValueError, match="existing protocol directory"):
        freeze_cli(case)
    assert not case.reads and not case.git_calls


def test_freeze_requires_exact_new_directory_not_just_parent_root(boundary):
    case = boundary
    flags = case.pin()
    with pytest.raises(ValueError, match="exact new protocol directory"):
        baseline.main(["freeze", "--config", str(case.config_path), "--assets-root", str(case.assets),
                       "--output", str(case.project/"unlisted"), *flags])
    assert not case.reads and not case.git_calls


def test_explicit_read_only_protocol_scope_cannot_freeze_a_directory(boundary):
    case = boundary
    path = freeze_cli(case)
    protocol = json.loads(path.read_text(encoding="utf-8"))
    case.receipt["protocol_access"]["new_directory"] = None
    flags = case.pin()
    protocol["access_receipt_sha256"] = flags[-1]
    protocol["runs"][-1]["aggregate_identity"]["receipt_sha256"] = flags[-1]
    path.write_text(json.dumps(protocol), encoding="utf-8")  # Current synthetic protocol only, not historical material.
    assert baseline.load_protocol(path, (case.receipt_path, flags[-1]))[0]["schema_version"] == 5
    case.reads.clear()
    with pytest.raises(ValueError, match="exact new protocol directory"):
        freeze_cli(case)
    assert not case.reads


@pytest.fixture
def fake_predictor_runtime(monkeypatch):
    import ml.agrivision_ml.inference as inference

    calls = []
    state = {"synthetic": "state-only-no-tensors"}

    class FakeModel:
        def load_state_dict(self, actual):
            assert actual is state
            calls.append("state")

        def to(self, device):
            calls.append(("to", device))
            return self

        def eval(self):
            calls.append("eval")
            return self

    def build(architecture, classes, **kwargs):
        calls.append(("build-stub", architecture, classes, kwargs))
        return FakeModel()

    def load(source, **kwargs):
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        if isinstance(source, io.BytesIO):
            calls.append(("memory-load-stub", source.getvalue()))
        else:
            calls.append(("path-load-stub", source, source.read_bytes()))
        return state

    monkeypatch.setattr(inference, "build_model", build)
    monkeypatch.setattr(inference.torch, "load", load)
    monkeypatch.setattr(inference, "select_device", lambda value: value)
    monkeypatch.setattr(inference, "load_organ_head", lambda *args: None)
    monkeypatch.setattr(inference, "preprocessing", lambda *args, **kwargs: "transform-stub")
    return inference, calls


def loaded_snapshot_case(case):
    authorize_a(case)
    path = freeze_cli(case)
    case.reads.clear()
    protocol, config = baseline.load_protocol(path, (case.receipt_path, case.pin()[-1]), active_run="a")
    run = next(run for run in protocol["runs"] if run["id"] == "a")
    baseline.preflight_run(protocol, config, run)
    baseline.capture_run_snapshot(protocol, config, "a")
    return protocol, config


@pytest.mark.parametrize("change", ["replace", "deny_reads"])
def test_predictor_consumes_the_verified_package_snapshot_without_reopening_files(boundary, fake_predictor_runtime, change):
    case = boundary
    protocol, config = loaded_snapshot_case(case)
    inference, calls = fake_predictor_runtime
    snapshot = config["_active_package_snapshot"]
    paths = [case.assets/"bundle/metadata.json", case.assets/"bundle/weights.pt"]
    assert all(path in case.reads for path in paths)
    if change == "replace":
        paths[0].write_bytes(b'{"version":"unapproved-new-bytes"}')
        paths[1].write_bytes(b"unapproved-new-weights")
    case.blocked.update(path.resolve() for path in paths)
    before = list(case.reads)
    model = baseline.predictor_from_snapshot(protocol, config, "x")
    assert model.bundle is None and model.metadata == json.loads(snapshot.metadata)
    assert ("memory-load-stub", snapshot.weights) in calls
    assert not any(isinstance(call, tuple) and call[0] == "path-load-stub" for call in calls)
    assert case.reads == before
    # Hash and report metadata validation share those already admitted immutable bytes too.
    baseline.input_hashes(config)
    assert baseline.bound_content(config, {"path": "bundle/metadata.json", "sha256": protocol["packages"]["x"]["metadata_sha256"]},
                                  "metadata") is snapshot.metadata


@pytest.mark.parametrize("fault", ["metadata_bytes", "weights_bytes", "protocol", "package", "missing_snapshot", "mutable_snapshot"])
def test_snapshot_or_protocol_identity_mismatch_refuses_before_model_construction(boundary, fake_predictor_runtime, fault):
    case = boundary
    protocol, config = loaded_snapshot_case(case)
    _, calls = fake_predictor_runtime
    snapshot = config["_active_package_snapshot"]
    case.blocked.update((case.assets/"bundle"/name).resolve() for name in ("metadata.json", "weights.pt"))
    if fault == "metadata_bytes":
        config["_active_package_snapshot"] = snapshot._replace(metadata=snapshot.metadata+b" ")
    elif fault == "weights_bytes":
        config["_active_package_snapshot"] = snapshot._replace(weights=b"different")
    elif fault == "protocol":
        protocol["scoring_commit"] = "foreign"
    elif fault == "package":
        config["packages"]["x"]["matched_package"]["version"] = "foreign"
    elif fault == "missing_snapshot":
        config["_active_package_snapshot"] = None
    else:
        config["_active_package_snapshot"] = snapshot._replace(weights=bytearray(snapshot.weights))
    with pytest.raises(ValueError, match="unknown"):
        baseline.predictor_from_snapshot(protocol, config, "x")
    assert not calls


def test_default_predictor_path_entry_keeps_its_call_shape_without_a_real_model(boundary, fake_predictor_runtime):
    case = boundary
    inference, calls = fake_predictor_runtime
    instance = inference.Predictor(case.assets/"bundle")
    assert instance.bundle == (case.assets/"bundle").resolve()
    assert instance.metadata["version"] == "synthetic" and instance.transform == "transform-stub"
    assert ("path-load-stub", case.assets/"bundle/weights.pt", b"fake") in calls
    assert ("to", "auto") in calls


@pytest.mark.parametrize("fault", ["metadata_mutable", "weights_mutable", "ood"])
def test_byte_predictor_rejects_non_snapshot_or_external_inputs_before_build(boundary, fake_predictor_runtime, fault):
    case = boundary
    inference, calls = fake_predictor_runtime
    metadata = (case.assets/"bundle/metadata.json").read_bytes()
    weights = b"fake"
    if fault == "metadata_mutable":
        metadata = bytearray(metadata)
    elif fault == "weights_mutable":
        weights = bytearray(weights)
    else:
        metadata = json.dumps({**json.loads(metadata), "ood": {"method": "knn"}}).encode()
    with pytest.raises(ValueError):
        inference.Predictor.from_package_bytes(metadata, weights)
    assert not calls


@pytest.mark.parametrize("stage", ["config", "protocol"])
@pytest.mark.parametrize("fault", ["denied", "purpose", "schema", "custodian", "config_path", "file_scope", "aggregate"])
def test_entire_receipt_is_admitted_before_any_config_or_protocol_open(boundary, monkeypatch, stage, fault):
    case = boundary
    path = freeze_cli(case)
    if fault == "denied":
        case.receipt["decision"] = "denied"
    elif fault == "purpose":
        case.receipt["purpose"] = "unapproved_other_use"
    elif fault == "schema":
        case.receipt["schema_version"] = 999
    elif fault == "custodian":
        case.receipt["custodian"] = ""
    elif fault == "config_path":
        case.receipt["config_path"] = "relative-config.json"
    elif fault == "file_scope":
        case.receipt["files"][0]["content_scope"] = "mixed_protected"
    else:
        case.receipt["aggregates"][0]["approved_count"] = None
    flags = case.pin()
    real_builtin, real_io = builtins.open, io.open
    seen = []

    def allowed(file, mode):
        if isinstance(file, (str, Path)):
            assert Path(file).resolve() == case.receipt_path.resolve(), "bad receipt followed another metadata/input pointer"
            seen.append(Path(file).resolve())

    def builtin_guard(file, mode="r", *args, **kwargs):
        allowed(file, mode)
        return real_builtin(file, mode, *args, **kwargs)

    def io_guard(file, mode="r", *args, **kwargs):
        allowed(file, mode)
        return real_io(file, mode, *args, **kwargs)

    with monkeypatch.context() as strict:
        strict.setattr(builtins, "open", builtin_guard)
        strict.setattr(io, "open", io_guard)
        with pytest.raises(ValueError, match="unknown"):
            if stage == "config":
                baseline.load_config(case.config_path, case.assets, (case.receipt_path, flags[-1]))
            else:
                baseline.load_protocol(path, (case.receipt_path, flags[-1]))
    assert seen and set(seen) == {case.receipt_path.resolve()}


@pytest.mark.parametrize("stage", ["config", "plan", "freeze", "load", "measure", "report"])
def test_configuration_and_receipt_are_read_once_and_config_parse_uses_the_approved_bytes(boundary, monkeypatch, stage):
    case = boundary
    path = freeze_cli(case) if stage in {"load", "measure", "report"} else case.output/"protocol.json"
    approved = case.config_path.read_bytes()
    flags = case.pin()
    original_read = Path.read_bytes
    original_load = baseline.load_config
    reads = {case.config_path.resolve(): 0, case.receipt_path.resolve(): 0}
    loaded = []

    def read_once(file):
        actual = file.resolve()
        if actual in reads:
            reads[actual] += 1
            assert reads[actual] == 1, "configuration or receipt was reopened"
        raw = original_read(file)
        if actual == case.config_path.resolve():
            changed = json.loads(raw)
            changed["threads"] = 99
            file.write_text(json.dumps(changed), encoding="utf-8")
        return raw

    def observe(*args, **kwargs):
        config = original_load(*args, **kwargs)
        loaded.append(config)
        return config

    monkeypatch.setattr(Path, "read_bytes", read_once)
    monkeypatch.setattr(baseline, "load_config", observe)
    if stage == "config":
        baseline.load_config(case.config_path, case.assets, (case.receipt_path, flags[-1]))
    elif stage in {"plan", "freeze"}:
        argv = [stage, "--config", str(case.config_path), "--assets-root", str(case.assets), *flags]
        if stage == "freeze":
            argv += ["--output", str(case.output)]
        baseline.main(argv)
    elif stage == "load":
        baseline.load_protocol(path, (case.receipt_path, flags[-1]))
    else:
        baseline.main([stage, "--protocol", str(path), *flags])
    assert len(loaded) == 1 and loaded[0]["threads"] == 2
    assert loaded[0]["config_sha256"] == sha(approved) and loaded[0]["_config_bytes"] == approved
    assert set(reads.values()) == {1}


def test_unapproved_configuration_bytes_are_rejected_before_parse_or_access_construction(boundary, monkeypatch):
    case = boundary
    flags = case.pin()
    unapproved = b"not-json-and-not-the-approved-bytes"
    case.config_path.write_bytes(unapproved)
    original_parse = baseline.json.loads

    def guarded_parse(raw, *args, **kwargs):
        assert raw != unapproved, "unapproved configuration bytes must not reach JSON parsing"
        return original_parse(raw, *args, **kwargs)

    monkeypatch.setattr(baseline.json, "loads", guarded_parse)
    monkeypatch.setattr(baseline, "AccessApproval", lambda *args: pytest.fail("unapproved config constructed access context"))
    with pytest.raises(ValueError, match="configuration bytes"):
        baseline.load_config(case.config_path, case.assets, (case.receipt_path, flags[-1]))
