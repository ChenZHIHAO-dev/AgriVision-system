"""Synthetic checks only: no repository crop pixels or task training."""
import copy
import hashlib
import zipfile
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from PIL import Image

from scripts import radish_development as rd


def execution_lock():
    return {
        "code": {name: hashlib.sha256(name.encode()).hexdigest() for name in
                 ["scripts/radish_development.py", "configs/experiments/radish-20261206.json",
                  "ml/agrivision_ml/augmentation.py", "ml/agrivision_ml/sampling.py"]},
        "inputs": {"judgment": "a" * 64, "manifest": "b" * 64},
    }


def execution_conditions(lock):
    return {"execution_code_sha256": copy.deepcopy(lock["code"]),
            "execution_inputs_sha256": copy.deepcopy(lock["inputs"])}


def test_exact_execution_identity_accepts_complete_matching_closure():
    lock = execution_lock()
    assert rd.validate_execution_identity(execution_conditions(lock), lock) is None


@pytest.mark.parametrize("name", ["scripts/radish_development.py", "configs/experiments/radish-20261206.json",
                                 "ml/agrivision_ml/augmentation.py", "ml/agrivision_ml/sampling.py"])
def test_execution_rejects_changed_current_code_or_recipe(name):
    lock = execution_lock()
    conditions = execution_conditions(lock)
    lock["code"][name] = "c" * 64
    with pytest.raises(PermissionError, match="identity changed"):
        rd.validate_execution_identity(conditions, lock)


@pytest.mark.parametrize("field", ["execution_code_sha256", "execution_inputs_sha256"])
@pytest.mark.parametrize("mutation", ["missing", "empty", "not_dict", "extra_key", "missing_key", "changed_value"])
def test_execution_rejects_incomplete_malformed_or_changed_approved_identity(field, mutation):
    lock = execution_lock()
    conditions = execution_conditions(lock)
    if mutation == "missing":
        del conditions[field]
    elif mutation == "empty":
        conditions[field] = {}
    elif mutation == "not_dict":
        conditions[field] = ["not-an-identity-map"]
    elif mutation == "extra_key":
        conditions[field]["extra"] = "d" * 64
    else:
        key = next(iter(conditions[field]))
        if mutation == "missing_key":
            del conditions[field][key]
        else:
            conditions[field][key] = "e" * 64
    with pytest.raises(PermissionError, match="execution identity"):
        rd.validate_execution_identity(conditions, lock)


def test_empty_approved_and_actual_closures_do_not_authorize_execution():
    with pytest.raises(PermissionError, match="identity missing"):
        rd.validate_execution_identity({"execution_code_sha256": {}, "execution_inputs_sha256": {}},
                                       {"code": {}, "inputs": {}})


@pytest.mark.parametrize("matches", [False, True])
def test_run_checks_current_identity_before_cuda_or_output_creation(tmp_path, monkeypatch, matches):
    config_path = tmp_path / "configs/experiments/radish-20261206.json"
    script = tmp_path / "scripts/radish_development.py"
    paths = [script, config_path, tmp_path / "ml/agrivision_ml/augmentation.py",
             tmp_path / "ml/agrivision_ml/sampling.py"]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture source", encoding="utf8")
    rd.write_json(config_path, {"pretrained": {"convnext_tiny": {}}})
    monkeypatch.setattr(rd, "ROOT", tmp_path)
    monkeypatch.setattr(rd, "CONFIG", config_path)
    monkeypatch.setattr(rd, "__file__", str(script))
    lock = {"inputs": {"judgment": "a" * 64, "manifest": "b" * 64},
            "code": {str(p.relative_to(tmp_path)): rd.digest(p) for p in paths}}
    monkeypatch.setattr(rd, "preflight", lambda *args: (["a"], [], {"inputs": lock["inputs"]}))
    monkeypatch.setattr(rd, "historical_baseline", lambda *args:
                        {"manifest_sha256": "b" * 64, "labels": ["a"]})
    conditions = execution_conditions(lock)
    conditions.update({k: True for k in ["G1", "G2", "G3", "G4", "G5", "G6",
                                        "resource_feasible", "single_gpu_process"]})
    conditions.update(judgment_sha256="a" * 64, physical_batch=4, shared_budget_reserved_seconds=200,
                      shared_budget_used_seconds=0, estimated_paired_seconds=100,
                      estimated_architecture_seconds={"convnext_tiny": 100})
    condition_path = tmp_path / "conditions.json"
    rd.write_json(condition_path, conditions)
    if not matches:
        script.write_text("unapproved change", encoding="utf8")
    cuda_calls = []

    def no_cuda():
        cuda_calls.append(True)
        assert matches, "Stale identity must stop before querying CUDA"
        return False

    monkeypatch.setattr(rd.torch.cuda, "is_available", no_cuda)
    (tmp_path / "artifacts").mkdir()
    with zipfile.ZipFile(tmp_path / "artifacts/history.zip", "w"):
        pass
    output = tmp_path / "artifacts/experiments/disease_classification/radish/v2-20261206-identity-fixture"
    args = SimpleNamespace(output=output, execute=True, conditions=condition_path)
    with pytest.raises(RuntimeError if matches else PermissionError,
                       match="requires CUDA" if matches else "identity changed"):
        rd.run(args)
    assert cuda_calls == ([True] if matches else [])
    assert not output.exists()


class TinyStages(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*[nn.Linear(3, 3) for _ in range(8)])
        self.classifier = nn.Sequential(nn.LayerNorm(3), nn.Linear(3, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


def fixture_rows(tmp_path):
    rows = []
    for split in ("train", "val", "test"):
        for label in ("a", "b"):
            name = f"{split}-{label}.dat"
            # Test bytes intentionally absent: a guard must never open them.
            content = name.encode()
            if split != "test":
                (tmp_path / name).write_bytes(content)
            rows.append(dict(path=name, label=label, group=split+label,
                             sha256=hashlib.sha256(content).hexdigest(), split=split))
    return rows


def test_final_bytes_never_opened_and_dataset_refuses_test(tmp_path, monkeypatch):
    rows = fixture_rows(tmp_path)
    observed = []
    original = rd.digest

    def spy(path):
        observed.append(path.name)
        assert not path.name.startswith("test")
        return original(path)

    monkeypatch.setattr(rd, "digest", spy)
    dev, audit = rd.audit_allowlist(tmp_path, rows, rows, [], [], ["a", "b"], {"train":2,"val":2})
    assert len(observed) == len(dev) == audit["hashed_images"] == 4
    with pytest.raises(ValueError, match="Only explicit"):
        rd.AllowedImages(tmp_path, rows, ["a", "b"], True)


def test_confirmed_transitive_final_link_stops_before_any_hash(tmp_path, monkeypatch):
    rows = fixture_rows(tmp_path)
    middle = "unknown-intermediary-sha"
    links = [(rows[0]["sha256"], middle), (middle, rows[-1]["sha256"])]
    monkeypatch.setattr(rd, "digest", lambda _: pytest.fail("Final isolation must precede image hashing"))
    with pytest.raises(ValueError, match="Final-linked exclusion"):
        rd.audit_allowlist(tmp_path, rows, rows, [], [], ["a", "b"], confirmed_links=links)


def test_original_sha_and_review_family_propagate_across_boundary(tmp_path):
    rows = fixture_rows(tmp_path)
    source = copy.deepcopy(rows)
    source[0]["source_sha256"] = rows[-1]["sha256"]
    with pytest.raises(ValueError, match="Final-linked"):
        rd.audit_allowlist(tmp_path, rows, source, [], [], ["a", "b"])
    review = [{"sha256": rows[0]["sha256"], "final_visual_group":"same-leaf"},
              {"sha256": rows[-1]["sha256"], "final_visual_group":"same-leaf"}]
    with pytest.raises(ValueError, match="Final-linked"):
        rd.audit_allowlist(tmp_path, rows, rows, [], review, ["a", "b"])


def test_unresolved_cross_boundary_stops_and_source_mismatch(tmp_path):
    rows = fixture_rows(tmp_path)
    with pytest.raises(ValueError, match="Unresolved cross-boundary"):
        rd.audit_allowlist(tmp_path, rows, rows, [], [], ["a", "b"],
                           unresolved_links=[(rows[0]["sha256"], rows[2]["sha256"])])
    source = copy.deepcopy(rows); source[0]["group"] = "changed"
    with pytest.raises(ValueError, match="Source-table"):
        rd.audit_allowlist(tmp_path, rows, source, [], [], ["a", "b"])


def test_path_escape_support_change_and_mosaic(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        rd.contained(tmp_path, "../outside.jpg")
    rows = fixture_rows(tmp_path)
    with pytest.raises(ValueError, match="support changed"):
        rd.audit_allowlist(tmp_path, rows, rows, [], [], ["a", "b"], {"train":912,"val":601})
    mosaic = dict(rows[0], path="mosaic-absent.jpg", label="radish_mosaic", split="test")
    with pytest.raises(ValueError, match="Final-linked"):
        rd.audit_allowlist(tmp_path, rows, [*rows,mosaic], [mosaic], [], ["a", "b"])


def test_trainable_topology_and_frozen_earlier_layers():
    torch.manual_seed(42)
    model = TinyStages()
    first = {n:p.clone() for n,p in model.named_parameters()}
    warm = rd.configure_stage(model, True)
    assert warm["backbone"] == []
    assert "classifier.0.weight" in warm["head"]  # classifier normalization trains
    assert all(not module.training for module in list(model.features)[:7])
    opt = rd.optimizer_for(model)
    rd.accumulated_step(model, opt, [(torch.randn(4,3), torch.tensor([0,1,0,1]))])
    assert all(torch.equal(first[n], p) for n,p in model.named_parameters() if n.startswith("features"))
    names = rd.configure_stage(model, False)
    assert names["backbone"] == ["features.7.weight", "features.7.bias"]
    assert not model.features[6].training and model.features[7].training
    before = {n:p.clone() for n,p in model.named_parameters()}
    rd.accumulated_step(model, opt, [(torch.randn(4,3), torch.tensor([0,1,0,1]))])
    assert all(torch.equal(before[n],p) for n,p in model.named_parameters() if n.startswith(tuple(f"features.{i}." for i in range(7))))
    assert any(not torch.equal(before[n],p) for n,p in model.named_parameters() if n.startswith("features.7."))


@pytest.mark.parametrize("n", [3,4])
def test_accumulation_matches_effective_batch_including_partial(n):
    torch.manual_seed(8)
    a = nn.Linear(3,2); b = copy.deepcopy(a)
    x, y = torch.randn(n,3), torch.arange(n)%2
    oa, ob = torch.optim.SGD(a.parameters(), lr=.1), torch.optim.SGD(b.parameters(), lr=.1)
    value, count, steps = rd.accumulated_step(a, oa, [(x[:2],y[:2]),(x[2:],y[2:])])
    ref, _, _ = rd.accumulated_step(b, ob, [(x,y)])
    assert count == n and steps == 1
    assert value == pytest.approx(ref, abs=1e-6)
    for pa,pb in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(pa,pb)


def test_class_group_sampler_mass_uniform_ce_and_draws():
    rows = [dict(label="a", group="a1",split="train")]*3 + [dict(label="a",group="a2",split="train")] + [dict(label="b",group="b1",split="train")]*2
    weights, plan = rd.sampling_plan(rows, ["a","b"], "class-group", class_weight_power=0.)
    assert sum(weights[:4]) == pytest.approx(sum(weights[4:]))
    assert sum(weights[:3]) == pytest.approx(weights[3])
    assert set(plan["class_loss_weights"].values()) == {1.}
    draws = torch.multinomial(torch.tensor(weights), 912, True, generator=torch.Generator().manual_seed(42))
    assert len(draws) == 912 and len(set(draws.tolist())) <= len(rows)


def test_output_history_collision_and_existing_disk(tmp_path):
    output = tmp_path/"artifacts/experiments/disease_classification/radish/v2-20261206-fixture"
    history = tmp_path/"history.zip"
    with zipfile.ZipFile(history,"w") as z:
        z.writestr(output.relative_to(tmp_path).as_posix()+"/recipe-lock.json", "{}")
    with pytest.raises(FileExistsError, match="history"):
        rd.protect_output(tmp_path, output, history)
    with zipfile.ZipFile(history,"w"):
        pass
    assert rd.protect_output(tmp_path,output,history) == output
    output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        rd.protect_output(tmp_path,output,history)


def test_existing_letterbox_preserves_wide_image_edges():
    from ml.agrivision_ml.augmentation import Letterbox
    image = Image.new("RGB",(90,30),"white")
    for x in (0,89):
        for y in range(30):
            image.putpixel((x,y),(255,0,0))
    out = Letterbox(90)(image)
    assert out.size == (90,90)
    assert out.getpixel((0,45)) == (255,0,0)
    assert out.getpixel((89,45)) == (255,0,0)
    assert out.getpixel((45,0)) == (124,116,104)


class FakeClock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_slow_unfrozen_stage_rejects_and_protects_paired_candidate():
    warm = rd.horizon_feasibility(1, 20., {}, 2680., 1200.)
    assert warm["decision"] == "continue"
    tuned = rd.horizon_feasibility(3, 150., warm["stage_max_train_val_seconds"], 2500., 1200.)
    assert tuned["observed_stage"] == "last_stage"
    assert tuned["remaining_max_horizon_epochs"] == 9
    assert tuned["projected_remaining_seconds"] == 150*9*1.25+1200
    assert tuned["decision"] == "stop"
    # Removing the protected candidate would misleadingly pass.
    assert rd.horizon_feasibility(3,150.,{},2500.,0.)["decision"] == "continue"


def test_every_later_epoch_rechecks_slowest_current_stage():
    first = rd.horizon_feasibility(3, 30., {}, 1600., 1000.)
    assert first["decision"] == "continue"
    slower = rd.horizon_feasibility(4, 80., first["stage_max_train_val_seconds"], 1500., 1000.)
    assert slower["decision"] == "stop"
    faster = rd.horizon_feasibility(5, 25., slower["stage_max_train_val_seconds"], 1500., 1000.)
    assert faster["stage_max_train_val_seconds"]["last_stage"] == 80.
    assert faster["decision"] == "stop"
    assert first["stage_max_train_val_seconds"]["last_stage"] == 30.  # no mutation


def test_measured_step_allowance_and_candidate_deadline():
    clock = FakeClock()
    budget = rd.SharedDeadline(0.,10.,clock=clock)
    budget.protected = 4.
    budget.step("train",lambda: clock.advance(2.))
    assert budget.safety_allowance == 2.5
    clock.advance(2.)
    calls = []
    with pytest.raises(TimeoutError,match="paired reserve"):
        budget.step("validation",lambda: calls.append(True))
    assert not calls  # elapsed4+safety2.5+protected4 > reserve10
    assert budget.snapshot()["protected_candidate_seconds"] == 4.


def test_validation_expiry_prevents_next_forward_and_failure_is_charged(tmp_path):
    clock = FakeClock()
    budget = rd.SharedDeadline(0.,10.,clock=clock)

    class ClockModel(nn.Module):
        calls = 0

        def forward(self, images):
            self.calls += 1
            clock.advance(1.)
            return images

    model = ClockModel()

    def loader():
        yield torch.tensor([[2.,0.]]), torch.tensor([0])
        clock.advance(10.)  # IO/setup can consume the shared deadline too
        yield torch.tensor([[0.,2.]]), torch.tensor([1])

    (tmp_path/"comparison.pending.json").write_text("{}")
    with pytest.raises(TimeoutError,match="validation_forward") as caught:
        rd.validation(model,loader(),["a","b"],"cpu",None,budget)
    rd.record_failure(tmp_path,caught.value,[],budget,0.)
    assert model.calls == 1
    failure = rd.read_json(tmp_path/"failure.json")
    assert failure["type"] == "TimeoutError"
    assert failure["all_elapsed_seconds_conservative_budget_charge"] == 11.
    assert failure["shared_deadline_overrun_seconds"] == 1.
    assert not (tmp_path/"comparison.json").exists()
    assert not (tmp_path/"comparison.pending.json").exists()
    assert rd.read_json(tmp_path/"resources.json")["status"] == "failed"


def test_inflight_runtime_spike_overrun_is_reported_and_propagated():
    clock = FakeClock()
    budget = rd.SharedDeadline(0.,10.,clock=clock)
    budget.step("train",lambda: clock.advance(1.))
    with pytest.raises(TimeoutError,match="completion"):
        budget.step("validation",lambda: clock.advance(10.))
    report = budget.snapshot()
    assert report["shared_deadline_overrun_seconds"] == 1.
    assert report["last_nonpreemptible_step"]["exceeded_measured_allowance"]
    assert report["overrun_within_last_observed_step"]
