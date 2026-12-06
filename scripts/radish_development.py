"""Bounded p02-b paired development experiment. Default: preflight only, never test pixels.

Run as ``python -m scripts.radish_development --help``. Real fitting additionally
requires independently reviewed exact code/input conditions and a budget record;
no automatic OOM fallback.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import re
import time
import zipfile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torchvision

from ml.agrivision_ml.augmentation import preprocessing
from ml.agrivision_ml.sampling import sampling_plan

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/radish-20261206.json"
FLAGS = dict(development_only=True, validated=False, field_verified=False,
             production_validation_pass=False, activated=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class SharedDeadline:
    """Conservative wall charge, including setup/IO, with non-preemptible step accounting."""
    def __init__(self, started, reserve, *, clock=time.perf_counter, synchronize=lambda: None):
        self.started, self.reserve = started, reserve
        self.clock, self.synchronize = clock, synchronize
        self.protected = 0.
        self.max_step_seconds = {}
        self.last_step = None

    @property
    def elapsed(self):
        return self.clock() - self.started

    @property
    def safety_allowance(self):
        return max(self.max_step_seconds.values(), default=0.) * 1.25

    def check(self, where, *, use_allowance=True):
        allowance = self.safety_allowance if use_allowance else 0.
        if self.elapsed + self.protected + allowance >= self.reserve:
            raise TimeoutError(f"Shared deadline before {where}; paired reserve protected")

    def step(self, where, operation):
        self.synchronize()
        self.check(where)
        tick = self.clock()
        allowance = self.safety_allowance
        try:
            return operation()
        finally:
            self.synchronize()
            elapsed = self.clock() - tick
            self.max_step_seconds[where] = max(self.max_step_seconds.get(where, 0.), elapsed)
            self.last_step = {"kind":where, "elapsed_seconds":elapsed,
                              "pre_step_safety_allowance_seconds":allowance,
                              "first_unmeasured_step":allowance == 0.,
                              "exceeded_measured_allowance":elapsed > allowance}
            self.check("completion of " + where, use_allowance=False)

    def snapshot(self):
        elapsed = self.elapsed
        overrun = max(0., elapsed - self.reserve)
        protected_overrun = max(0., elapsed + self.protected - self.reserve)
        return {"all_elapsed_seconds_conservative_budget_charge":elapsed,
                "reserved_seconds":self.reserve, "protected_candidate_seconds":self.protected,
                "measured_max_step_seconds":dict(self.max_step_seconds),
                "measured_step_safety_allowance_seconds":self.safety_allowance,
                "last_nonpreemptible_step":self.last_step,
                "shared_deadline_overrun_seconds":overrun,
                "protected_deadline_overrun_seconds":protected_overrun,
                "overrun_within_last_observed_step": protected_overrun <= (self.last_step or {}).get("elapsed_seconds", 0.),
                "limitation":"A running operation cannot be preempted. Safety uses1.25x observed maximum; the first step and runtime spikes can exceed it. Overruns are charged, never extra authorization."}


def horizon_feasibility(epoch, observed_seconds, stage_max_seconds, remaining_reservation,
                        paired_candidate_reservation, safety_seconds=0.):
    stage = "head_only" if epoch <= 2 else "last_stage"
    maxima = dict(stage_max_seconds)
    maxima[stage] = max(maxima.get(stage, 0.), observed_seconds)
    remaining_epochs = 12 - epoch
    estimate = maxima[stage] * remaining_epochs * 1.25 + paired_candidate_reservation + safety_seconds
    return {"epoch":epoch, "observed_stage":stage, "observed_train_val_seconds":observed_seconds,
            "stage_max_train_val_seconds":maxima, "remaining_max_horizon_epochs":remaining_epochs,
            "protected_unstarted_candidate_seconds":paired_candidate_reservation,
            "measured_step_safety_allowance_seconds":safety_seconds,
            "projected_remaining_seconds":estimate, "remaining_reserved_seconds":remaining_reservation,
            "decision":"continue" if estimate <= remaining_reservation else "stop",
            "rule":"recheck each epoch; current-stage maximum synchronized train+val time x remaining fixed horizon x1.25, plus paired reservation and measured step allowance; warm-up projection is provisional until epoch3"}


def record_failure(output, exc, comparison, budget, gpu_seconds):
    # comparison is never a partial result. This run's directory is exclusively
    # created by this executor; no pre-existing experiment files are removed.
    (output / "comparison.json").unlink(missing_ok=True)
    (output / "comparison.pending.json").unlink(missing_ok=True)
    report = {"type":type(exc).__name__, "message":str(exc), "completed_candidates":comparison,
              "gpu_active_upper_bound_seconds_completed_epochs":gpu_seconds, **FLAGS}
    write_json(output / "failure.json", {**report, **budget.snapshot()})
    # Include failure serialization itself in the final conservative charge.
    charged = budget.snapshot()
    write_json(output / "failure.json", {**report, **charged})
    write_json(output / "resources.json", {**charged, "status":"failed", "charge_includes_failure_reporting":True})


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def contained(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes declared data root: {relative}")
    return path


def protect_output(root, output, history):
    output = Path(output).resolve()
    allowed = (root / "artifacts/experiments/disease_classification/radish").resolve()
    if not output.is_relative_to(allowed) or not re.fullmatch(r"v2-20261206-[A-Za-z0-9-]+", output.name):
        raise ValueError("New radish v2 run directory required")
    if output.exists():
        raise FileExistsError(output)
    if not history.is_file():
        raise FileNotFoundError("history.zip must be checked, even for absent disk outputs")
    relative = output.relative_to(root.resolve()).as_posix()
    with zipfile.ZipFile(history) as archive:
        if any(n.rstrip("/") == relative or n.startswith(relative + "/")
               or output.name in Path(n).parts for n in archive.namelist()):
            raise FileExistsError("Run name already present in history.zip")
    return output


def audit_allowlist(root, manifest, source_rows, outside, review, labels,
                    expected_counts=None, confirmed_links=(), unresolved_links=()):
    """Metadata closure FIRST. Only retained train/val bytes are hashed afterwards.

    Each prepared/original SHA, declared group, and confirmed review family joins
    a component. A final-linked component cannot enter execution. Any resulting
    support change stops this fixed-support authorization, rather than regrouping.
    Link endpoints are SHA strings, resolved transitively including metadata-only
    intermediary review records. Unresolved links across partitions always stop.
    """
    if any(x["split"] not in {"train", "val", "test"} for x in manifest):
        raise ValueError("Unexpected original split")
    if any(x["label"] not in labels for x in manifest):
        raise ValueError("Unsupported label in original manifest")
    all_rows = [*manifest, *outside]
    source_by_path = {x["path"]: x for x in source_rows}
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(keys):
        keys = list(keys)
        if keys:
            first = find(keys[0])
            for key in keys[1:]:
                parent[find(key)] = first

    def keys(row, reviewed=False):
        result = ["sha:" + row[k] for k in ("sha256", "source_sha256", "original_sha256") if row.get(k)]
        if row.get("group") and row["group"] not in {"unknown", "pending_true_leaf_review"}:
            result.append("group:" + row["group"])
        if row.get("final_visual_group"):
            result.append("review:" + row["final_visual_group"])
        if not reviewed:
            result.append("path:" + row["path"])
        return result

    for row in review:
        union(keys(row, True))
    for row in all_rows:
        contained(root, row["path"])  # lexical/resolve only, no image open/stat/hash
        if not row.get("sha256") or not row.get("group"):
            raise ValueError("Missing original SHA/group identity")
        source = source_by_path.get(row["path"])
        if source is None or any(source.get(k) != row[k] for k in ("label", "group", "sha256", "split")):
            raise ValueError("Source-table identity mismatch")
        union([*keys(row), *keys(source)])
    for left, right in confirmed_links:
        union(["sha:" + left, "sha:" + right])
    partitions = defaultdict(set)
    for row in all_rows:
        partitions[find("sha:" + row["sha256"])].add(row["split"] if row in manifest else "excluded")
    for left, right in unresolved_links:
        sides = partitions[find("sha:" + left)] | partitions[find("sha:" + right)]
        if len(sides) > 1:
            raise ValueError("Unresolved cross-boundary identity: independent review required")
    dev = []
    excluded = []
    for row in manifest:
        if row["split"] not in {"train", "val"}:
            continue
        sides = partitions[find("sha:" + row["sha256"])]
        if "test" in sides or "excluded" in sides:
            excluded.append(row["path"])
        elif sides != {row["split"]}:
            raise ValueError("Confirmed train/val component crosses original boundary")
        else:
            dev.append(row)
    if excluded:
        raise ValueError("Final-linked exclusion changes original support; pause for review: " + str(excluded))
    counts = dict(Counter(x["split"] for x in dev))
    if expected_counts is not None and counts != expected_counts:
        raise ValueError("Fixed original train/val support changed")
    for split in ("train", "val"):
        if set(x["label"] for x in dev if x["split"] == split) != set(labels):
            raise ValueError("Development split missing class")
    # No final/unsupported pixels can reach this loop.
    for row in dev:
        if digest(contained(root, row["path"])) != row["sha256"]:
            raise ValueError("Development image SHA mismatch: " + row["path"])
    return dev, {"counts": counts, "final_metadata_rows": sum(x["split"] == "test" for x in manifest),
                 "unsupported_metadata_rows": len(outside), "hashed_images": len(dev),
                 "reviewed_records": len(review), "confirmed_extra_links": len(confirmed_links),
                 "capture_independence": "unverified; declared conservative families are not plant IDs"}


def configure_stage(model, warmup):
    model.eval().requires_grad_(False)
    model.classifier.train().requires_grad_(True)
    if not warmup:
        model.features[7].train().requires_grad_(True)
    named = {"backbone": [], "head": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            bucket = "backbone" if name.startswith("features.7.") else "head"
            if bucket == "head" and not name.startswith("classifier."):
                raise ValueError("Unapproved trainable parameter: " + name)
            named[bucket].append(name)
    return named


def optimizer_for(model):
    # Include the approved future stage from the start, preserving head Adam state
    # and the fixed 12-epoch cosine horizon when it is unfrozen after epoch two.
    return torch.optim.AdamW([
        {"params": list(model.features[7].parameters()), "lr": 3e-5, "name": "backbone"},
        {"params": list(model.classifier.parameters()), "lr": 3e-4, "name": "head"},
    ], weight_decay=.05)


def accumulated_step(model, optimizer, batches, *, device="cpu", dtype=None, scaler=None,
                     observer=None, finite_guard=False):
    """One example-mean batch. Optional guarded observer leaves original default unchanged."""
    started=time.perf_counter()
    count=sum(len(y) for _,y in batches); loss_sum=0.
    state={'loss_sum':0.,'count':count,'mean_loss':None,'gradient_finite':None,
           'parameter_dtype':None,'gradient_dtypes':[],'optimizer_success':False,
           'scaler_before':None,'scaler_after':None,'scaler_status':'not_applicable' if scaler is None else 'active',
           'optimizer_state_finite':None,'optimizer_step_attempted':False,'reason':None}
    def emit(event):
        if observer is not None:
            if torch.device(device).type=='cuda': torch.cuda.synchronize()
            value=dict(state,event=event,duration_seconds=time.perf_counter()-started)
            for key in ('loss_sum','mean_loss'):
                if value[key] is not None and not math.isfinite(value[key]): value[key]=str(value[key])
            observer(value)
    def gradients():
        parameters=[p for p in model.parameters() if p.requires_grad]
        state['parameter_dtype']=sorted({str(p.dtype) for p in parameters})
        state['gradient_dtypes']=sorted({str(p.grad.dtype) for p in parameters if p.grad is not None})
        state['gradient_finite']=all(bool(torch.isfinite(p.grad).all()) for p in parameters if p.grad is not None)
        if any(p.dtype!=torch.float32 for p in parameters): raise RuntimeError('Trainable parameter dtype is not FP32')
        if any(p.grad is not None and p.grad.dtype!=torch.float32 for p in parameters): raise RuntimeError('Gradient dtype is not FP32')
        if not state['gradient_finite']: raise RuntimeError('Nonfinite gradient before optimizer.step')
    optimizer.zero_grad(set_to_none=True)
    try:
        for images,truth in batches:
            images,truth=images.to(device),truth.to(device)
            with torch.autocast(device_type=torch.device(device).type,dtype=dtype) if dtype else nullcontext():
                loss=nn.functional.cross_entropy(model(images),truth,reduction='sum')
            loss_sum+=float(loss.detach()); state.update(loss_sum=loss_sum,mean_loss=loss_sum/count)
            if finite_guard and not bool(torch.isfinite(loss)): raise RuntimeError('Nonfinite loss before backward/optimizer.step')
            normalized=loss/count
            if scaler is not None: scaler.scale(normalized).backward()
            else: normalized.backward()
            if finite_guard: gradients()
        emit('before_optimizer_step')
        state['optimizer_step_attempted']=True
        if scaler is not None:
            before=scaler.get_scale(); state['scaler_before']=before
            scaler.step(optimizer); scaler.update(); state['scaler_after']=scaler.get_scale()
            actual_step=scaler.get_scale()>=before
        else:
            optimizer.step(); actual_step=True
        state['optimizer_success']=bool(actual_step)
        if finite_guard:
            tensors=[v for group in optimizer.state.values() for v in group.values() if torch.is_tensor(v) and v.is_floating_point()]
            state['optimizer_state_finite']=all(bool(torch.isfinite(v).all()) for v in tensors)
            if not state['optimizer_state_finite']: raise RuntimeError('Nonfinite optimizer state after update')
            if any(v.dtype!=torch.float32 for v in tensors): raise RuntimeError('Optimizer floating state is not FP32')
        return loss_sum,count,int(actual_step)
    except BaseException as error:
        state['reason']=repr(error); raise
    finally:
        emit('finished')


class AllowedImages(torch.utils.data.Dataset):
    def __init__(self, root, rows, labels, training):
        if not rows or any(r["split"] != ("train" if training else "val") for r in rows):
            raise ValueError("Only explicit original train or val rows may be decoded")
        self.root, self.rows, self.labels = root, rows, labels
        self.transform = preprocessing(320, training, resize="letterbox", augmentation="field")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(contained(self.root, row["path"])) as image:
            value = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return value, self.labels.index(row["label"])


def validation(model, loader, labels, device, dtype, budget):
    model.eval()
    confusion = torch.zeros((len(labels), len(labels)), dtype=torch.int64)
    scores = []
    with torch.no_grad():
        for images, truth in loader:
            def forward():
                with torch.autocast(device_type=torch.device(device).type, dtype=dtype) if dtype else nullcontext():
                    return model(images.to(device)).float().cpu()
            # Check immediately before EVERY forward, including after loader IO.
            logits = budget.step("validation_forward", forward)
            prediction = logits.argmax(1)
            for y, pred in zip(truth, prediction):
                confusion[y, pred] += 1
            probs = logits.softmax(1).sort(descending=True).values
            scores.extend(zip(probs[:, 0].tolist(), (probs[:, 0] - probs[:, 1]).tolist()))
    tp = confusion.diag().double()
    support = confusion.sum(1)
    denom = confusion.sum(0) + support
    f1 = torch.where(denom > 0, 2 * tp / denom, 0.)
    return {"macro_f1": float(f1.mean()), "confusion_matrix": confusion.tolist(),
            "recall": (tp / support.clamp(min=1)).tolist(), "counts": support.tolist(),
            "score_diagnostics": {"mean_top_score": float(np.mean([x[0] for x in scores])),
                                  "mean_margin": float(np.mean([x[1] for x in scores])),
                                  "argmax_coverage": 1., "rejection_calibrated": False}}


def historical_baseline(history):
    prefix = "artifacts/experiments/radish-disease/frozen-pilot-20261128/"
    with zipfile.ZipFile(history) as archive:
        raw = archive.read(prefix + "result.json")
        meta_raw = archive.read(prefix + "bundle/metadata.json")
    result, meta = json.loads(raw), json.loads(meta_raw)
    return {"mode": "archived_metadata_only_no_weight_replay", "metadata_sha256": hashlib.sha256(meta_raw).hexdigest(),
            "result_sha256": hashlib.sha256(raw).hexdigest(), "manifest_sha256": meta["manifest_sha256"],
            "labels": meta["labels"], "input_size": meta["input_size"], "resize": meta["resize"],
            "raw_argmax_validation": result["selected"]["validation"],
            "archived_calibrated_val_coverage_separate": result["calibration"]["coverage"],
            "interpretation": "combined-recipe development comparison; no isolated capacity/augmentation effect; no fresh baseline replay"}


def preflight(root, config):
    identities = {}
    for name, item in config["inputs"].items():
        path = contained(root, item["path"])
        actual = digest(path)
        if actual != item["sha256"]:
            raise ValueError("Locked input changed: " + name)
        identities[name] = actual
    proposal = read_json(root / config["inputs"]["proposal"]["path"])
    judgment = read_json(root / config["inputs"]["judgment"]["path"])
    if judgment["proposal_sha256"] != identities["proposal"] or judgment["proposal_id"] != proposal["proposal_id"]:
        raise ValueError("Judge/proposal identity mismatch")
    if next(t for t in judgment["tracks"] if t["id"] == "p02-b-radish-partial-finetune")["decision"] != "conditional":
        raise ValueError("Unexpected track judgment")
    labels = list(read_json(root / config["inputs"]["labels"]["path"])["labels"])
    review = read_json(root / config["inputs"]["review"]["path"])
    dev, audit = audit_allowlist(root,
        read_csv(root / config["inputs"]["manifest"]["path"]),
        [*read_csv(root / config["inputs"]["sources"]["path"]), *read_csv(root / config["inputs"]["unsupported_sources"]["path"])],
        read_csv(root / config["inputs"]["unsupported"]["path"]), review["records"], labels,
        expected_counts={"train": 912, "val": 601})
    for architecture, spec in config["pretrained"].items():
        if digest(contained(root, spec["path"])) != spec["sha256"]:
            raise ValueError("Official local pretrained SHA mismatch: " + architecture)
    return labels, dev, {"inputs": identities, "audit": audit, "review_semantics": review["group_semantics"],
                         "near_hash_review": review["near_hash_review"]}


def validate_execution_identity(conditions, lock):
    """Reject stale approvals; identities in lock are calculated from current files."""
    for approved_key, actual_key in (("execution_code_sha256", "code"),
                                     ("execution_inputs_sha256", "inputs")):
        approved, actual = conditions.get(approved_key), lock.get(actual_key)
        if not isinstance(approved, dict) or not approved or not isinstance(actual, dict) or not actual:
            raise PermissionError("Independent execution identity missing: " + approved_key)
        if approved != actual:
            raise PermissionError("Independent execution identity changed: " + approved_key)


def run(args):
    root = ROOT
    config = read_json(CONFIG)
    history = root / "artifacts/history.zip"
    output = protect_output(root, args.output, history)
    labels, dev, lock = preflight(root, config)
    lock.update(recipe=config, flags=FLAGS, code={str(p.relative_to(root)): digest(p) for p in [
        Path(__file__), CONFIG, root / "ml/agrivision_ml/augmentation.py", root / "ml/agrivision_ml/sampling.py"]},
        environment={"python": platform.python_version(), "torch": str(torch.__version__),
                     "torchvision": str(torchvision.__version__), "numpy": np.__version__})
    baseline = historical_baseline(history)
    if baseline["manifest_sha256"] != lock["inputs"]["manifest"] or baseline["labels"] != labels:
        raise ValueError("Historical comparison identity changed")
    if not args.execute:
        print(json.dumps({"preflight": lock, "historical_baseline": baseline, "executed": False}, indent=2))
        return
    conditions = read_json(args.conditions)
    if any(conditions.get(k) is not True for k in ["G1", "G2", "G3", "G4", "G5", "G6", "resource_feasible", "single_gpu_process"]):
        raise ValueError("Coordinator must record all G1-G6 and resource feasibility")
    if conditions.get("judgment_sha256") != lock["inputs"]["judgment"]:
        raise ValueError("Conditions refer to different judgment")
    validate_execution_identity(conditions, lock)
    batch = conditions["physical_batch"]
    if batch not in (2, 4) or (batch == 2 and conditions.get("memory_requires_batch2") is not True):
        raise ValueError("Batch4 or reviewed common memory fallback batch2 required")
    reserve = conditions["shared_budget_reserved_seconds"]
    used = conditions["shared_budget_used_seconds"]
    if not 0 <= used <= 7200 or not 0 < reserve <= min(2700, 7200 - used) or not 0 < conditions["estimated_paired_seconds"] <= reserve:
        raise ValueError("Paired comparison cannot fit shared 7200-second budget")
    estimated = conditions["estimated_architecture_seconds"]
    if set(estimated) != set(config["pretrained"]) or any(not math.isfinite(v) or v <= 0 for v in estimated.values()) or sum(estimated.values()) > reserve:
        raise ValueError("Each paired candidate needs a conservative reserved full-horizon estimate")
    if not torch.cuda.is_available():
        raise RuntimeError("Approved execution requires CUDA; no silent CPU fallback")
    output.mkdir(parents=True, exist_ok=False)
    lock.update(conditions=conditions, conditions_sha256=digest(args.conditions),
                physical_batch=batch, effective_batch=4, accumulation_steps=4 // batch,
                precision="bf16" if torch.cuda.is_bf16_supported() else "fp16_scaler",
                device=torch.cuda.get_device_name(0))
    train = [r for r in dev if r["split"] == "train"]
    val = [r for r in dev if r["split"] == "val"]
    weights, plan = sampling_plan(train, labels, "class-group", class_weight_power=0.)
    lock["sampling"] = plan
    lock["named_parameters"] = {}
    for architecture in config["pretrained"]:
        topology = getattr(torchvision.models, architecture)(weights=None)
        topology.classifier[-1] = nn.Linear(topology.classifier[-1].in_features, len(labels))
        lock["named_parameters"][architecture] = {
            "head_only": configure_stage(topology, True),
            "last_stage": configure_stage(topology, False),
            "optimizer": {"backbone": {"lr":3e-5,"weight_decay":.05},
                          "head": {"lr":3e-4,"weight_decay":.05}},
        }
        del topology
    with (output / "execution-allowlist.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dev[0])); writer.writeheader(); writer.writerows(dev)
    write_json(output / "recipe-lock.json", lock)
    write_json(output / "historical-baseline.json", baseline)
    started = time.perf_counter()
    gpu_seconds = 0.
    comparison = []
    budget = SharedDeadline(started, reserve, synchronize=torch.cuda.synchronize)
    try:
        for architecture, spec in config["pretrained"].items():
            not_started = [a for a in config["pretrained"]
                           if a != architecture and a not in {x["architecture"] for x in comparison}]
            budget.protected = sum(estimated[a] for a in not_started)
            budget.check("candidate " + architecture)
            torch.manual_seed(42); torch.cuda.manual_seed_all(42); random.seed(42); np.random.seed(42)
            model = getattr(torchvision.models, architecture)(weights=None)
            model.load_state_dict(torch.load(root / spec["path"], map_location="cpu", weights_only=True), strict=True)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(labels))
            model.to("cuda")
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
            optimizer = optimizer_for(model)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)
            candidate = output / architecture; candidate.mkdir()
            warm_names = configure_stage(model, True)
            tune_names = configure_stage(model, False)
            if warm_names != lock["named_parameters"][architecture]["head_only"] or tune_names != lock["named_parameters"][architecture]["last_stage"]:
                raise ValueError("Named parameter topology differs from recipe lock")
            write_json(candidate / "parameters.json", {"head_only": warm_names, "last_stage": tune_names,
                       "optimizer_groups": [{k:v for k,v in g.items() if k != "params"} for g in optimizer.param_groups]})
            train_data = AllowedImages(root, train, labels, True)
            val_loader = torch.utils.data.DataLoader(AllowedImages(root, val, labels, False), batch_size=batch, num_workers=0)
            best = -1.; best_epoch = None; stale = 0; epochs = []
            stage_max_seconds = {}
            feasibility_records = []
            for epoch in range(1, 13):
                budget.check(f"{architecture} epoch{epoch} stage setup")
                # Architecture construction consumes different RNG amounts. Reset
                # each epoch so paired online views start from the same seed.
                torch.manual_seed(42 + epoch); torch.cuda.manual_seed_all(42 + epoch)
                random.seed(42 + epoch); np.random.seed(42 + epoch)
                configure_stage(model, epoch <= 2)
                generator = torch.Generator().manual_seed(42 + epoch)
                indices = torch.multinomial(torch.tensor(weights, dtype=torch.double), 912, True, generator=generator).tolist()
                loader = torch.utils.data.DataLoader(train_data, batch_size=batch, sampler=indices, num_workers=0)
                torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
                tick = time.perf_counter(); cpu_tick = time.process_time()
                loss = 0.; draws = 0; steps = 0; attempted = 0; window = []
                for images, truth in loader:
                    budget.check("training input batch")
                    window.append((images, truth))
                    if len(window) == 4 // batch:
                        value, n, actual = budget.step("head_train_step" if epoch <= 2 else "last_stage_train_step",
                            lambda: accumulated_step(model, optimizer, window, device="cuda", dtype=dtype, scaler=scaler))
                        loss += value; draws += n; steps += actual; attempted += 1; window = []
                if window:
                    value, n, actual = budget.step("head_train_step" if epoch <= 2 else "last_stage_train_step",
                        lambda: accumulated_step(model, optimizer, window, device="cuda", dtype=dtype, scaler=scaler))
                    loss += value; draws += n; steps += actual; attempted += 1
                budget.check("validation stage")
                metrics = validation(model, val_loader, labels, "cuda", dtype, budget)
                torch.cuda.synchronize(); elapsed = time.perf_counter() - tick; gpu_seconds += elapsed
                feasibility = horizon_feasibility(epoch, elapsed, stage_max_seconds,
                    reserve-budget.elapsed, budget.protected, budget.safety_allowance)
                stage_max_seconds = feasibility["stage_max_train_val_seconds"]
                feasibility_records.append(feasibility)
                write_json(candidate / "stage-feasibility.json", feasibility_records)
                if epoch == 1:
                    write_json(candidate / "first-epoch-feasibility.json", feasibility)
                if feasibility["decision"] != "continue":
                    raise TimeoutError("Observed stage throughput cannot complete paired fixed horizons; return for review")
                budget.check("checkpoint/report stage")
                schedule.step()
                improved = metrics["macro_f1"] > best
                if improved:
                    best = metrics["macro_f1"]; best_epoch = epoch
                    budget.step("checkpoint_save", lambda: torch.save(model.state_dict(), candidate / "weights.pt"))
                if epoch > 2:
                    stale = 0 if improved else stale + 1
                record = {"epoch": epoch, "train_loss": loss / draws, "draws": draws,
                          "sampled_class_counts": dict(Counter(train[i]["label"] for i in indices)),
                          "sampled_group_counts": dict(Counter(train[i]["group"] for i in indices)),
                          "optimizer_steps": steps, "attempted_optimizer_steps": attempted,
                          "validation": metrics, "best_epoch": best_epoch, "stale_after_warmup": stale,
                          "gpu_active_upper_bound_seconds": elapsed, "cpu_seconds": time.process_time()-cpu_tick,
                          "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
                epochs.append(record); write_json(candidate / "epochs.json", epochs)
                write_json(output / "resources.json", {"gpu_active_upper_bound_seconds": gpu_seconds,
                           "wall_seconds": time.perf_counter()-started,
                           "conservative_shared_budget_charge_seconds":time.perf_counter()-started,
                           "shared_budget_prior": used, "reserved": reserve})
                write_json(candidate / "metadata.json", {**FLAGS, "architecture": architecture, "labels": labels,
                           "input_size":320, "resize":"letterbox", "normalization":"imagenet", "augmentation":"field",
                           "best_epoch":best_epoch, "best_validation_macro_f1":best, "weights_sha256":digest(candidate/"weights.pt"),
                           "recipe_lock_sha256":digest(output/"recipe-lock.json"), "release_stage":"development", "temperature":1.,
                           "rejection_calibrated":False})
                budget.check("next epoch/candidate")
                if stale >= 5:
                    break
            comparison.append({"architecture": architecture, "best_epoch": best_epoch, "validation_macro_f1": best,
                               "completed_epochs": len(epochs), "planned_max_epochs":12, **FLAGS})
            del model, optimizer, schedule, train_data, val_loader
            gc.collect(); torch.cuda.empty_cache()
        budget.protected = 0.
        budget.check("comparison publication")
        write_json(output / "comparison.pending.json", {"candidates":comparison, "baseline":baseline, **FLAGS,
                   "interpretation":"single-seed combined-recipe fixed historical val exploration; no stable ranking or field evidence"})
        budget.check("comparison commit")
        (output / "comparison.pending.json").replace(output / "comparison.json")
        write_json(output / "resources.json", {**budget.snapshot(), "status":"complete",
                   "shared_budget_prior":used, "gpu_active_upper_bound_seconds":gpu_seconds})
        budget.check("comparison completion", use_allowance=False)
    except BaseException as exc:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except RuntimeError:
                pass
        record_failure(output, exc, comparison, budget, gpu_seconds)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--conditions", type=Path)
    args = parser.parse_args()
    if args.execute and not args.conditions:
        parser.error("--execute requires --conditions independently reviewed identity/budget record")
    run(args)


if __name__ == "__main__":
    main()
