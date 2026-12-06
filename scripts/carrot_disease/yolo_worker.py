"""Offline, single-process YOLO development worker. Never invoke outside supervisor."""
from __future__ import annotations
import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.carrot_disease import yolo_development as y

PACKET = ROOT / "docs/local/r07-2026-12-06"
DOWNLOAD_RECEIPT = ROOT / ".cache/yolo-downloads/download-receipt.json"
IMPORT_RECEIPT = PACKET / "yolo-bf16-offline-import-receipt.json"
CLOSURE = PACKET / "yolo-bf16-implementation-closure.json"
JUDGMENT = PACKET / "yolo-precision-judgment.json"
PRIOR = ROOT / "artifacts/experiments/carrot-disease/carrot-yolo-20261206/supervisor-end.json"


PRIOR_LEDGERS = (
    ("artifacts/experiments/carrot-disease/carrot-yolo-20261206/supervisor-end.json", "5786d856c02fa2cb99d84e6f75b4356d90bbf4cbb9b556fbc40cf3ea32cb5b23"),
    ("artifacts/experiments/carrot-disease/carrot-yolo-20261206-bf16/supervisor-end.json", "17fe6c0bd0ce289a79e790a84bd9352bd262d08146eceee9b0b68acf26ab4145"),
)


def configure_recipe(path):
    global IMPORT_RECEIPT, CLOSURE
    path = Path(path).resolve()
    recipe = y.load_json(path)
    expected = ROOT / "configs/experiments" / (recipe["experiment_id"] + ".json")
    if path != expected.resolve() or not path.is_relative_to((ROOT/"configs/experiments").resolve()):
        raise ValueError("Execution requires visible identity-matched config, never documentation copy")
    y.RECIPE = path
    IMPORT_RECEIPT = y.rooted_path(ROOT,recipe["review"]["offline_import"])
    CLOSURE = y.rooted_path(ROOT,recipe["review"]["closure"])


def validate_budget(recipe, ledger_root=None):
    ledger_root = ROOT if ledger_root is None else Path(ledger_root)
    budget = recipe["budget"]
    declared = budget["prior_runs"]
    if len(declared) != len(PRIOR_LEDGERS):
        raise ValueError("Exactly two immutable prior ledgers required")
    used = 0.
    for record,(relative,expected_sha) in zip(declared,PRIOR_LEDGERS,strict=True):
        prior_path = ledger_root/relative
        if record["path"] != relative or record["sha256"] != expected_sha or y.sha256(prior_path) != expected_sha:
            raise ValueError("Prior supervisor ledger SHA mismatch")
        actual = y.load_json(prior_path)["wall_seconds"]
        if record["wall_seconds"] != actual:
            raise ValueError("Prior supervisor duration mismatch")
        used += actual
    if (budget["wall_seconds"] != 3450 or budget["cumulative_original_seconds"] != 3600
            or budget["prior_supervisor_wall_seconds"] != used
            or budget["wall_seconds"] > math.floor(3600-used)):
        raise ValueError("Cumulative budget/prior ledger mismatch")
    if recipe.get("training_precision") != "bf16_autocast":
        raise ValueError("Only independently selected BF16 continuation permitted")
    if recipe["resource_gate"].get("authorization") != "preauthorised_fixed_conditions_no_runtime_llm":
        raise ValueError("Fresh preauthorised resource protocol required")
    return budget["wall_seconds"]


def check_resource_conditions(recipe, projection, elapsed, memory):
    budget = validate_budget(recipe)
    if not math.isfinite(projection) or projection <= 0 or projection >= budget-elapsed:
        raise RuntimeError("Resource incomplete: projection exceeds remaining cumulative budget")
    margin = recipe["resource_gate"]["margin_bytes"]
    if memory["free_now"] < margin or memory["total"]-memory["peak_reserved"] < margin:
        raise RuntimeError("Resource incomplete: instantaneous or reserved memory margin failed")
    return {"status":"mechanical_resource_conditions_passed","projection_seconds":projection,
            "elapsed_seconds":elapsed,"remaining_seconds":budget-elapsed,"memory":memory,
            "authorization":"fresh prestart independent SHA closure; no live LLM decision"}


def resource_projection(train_times, val_times, construction_seconds):
    if len(train_times) != 3 or len(val_times) != 3 or any(v <= 0 or not math.isfinite(v) for v in train_times+val_times):
        raise ValueError("Exactly3 finite positive train/val timings required")
    return 12*(math.ceil(291/2)*max(train_times[1:])+197*max(val_times[1:]))*1.3 + 2*(construction_seconds+train_times[0]+val_times[0])+30


def assert_fp32(torch, model, ema=None, optimizer=None, gradients=False):
    tensors = list(model.parameters()) + list(model.buffers())
    if gradients:
        tensors += [p.grad for p in model.parameters() if p.grad is not None]
    if ema is not None:
        tensors += list(ema.ema.parameters()) + list(ema.ema.buffers())
    if optimizer is not None:
        tensors += [v for state in optimizer.state.values() for v in state.values() if isinstance(v, torch.Tensor)]
    if any(t.is_floating_point() and t.dtype != torch.float32 for t in tensors):
        raise RuntimeError("Floating master/buffer/grad/AdamW/EMA state must remain FP32")


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def offline_guard():
    """Install before runtime imports; no network, child processes or optional augmentation."""
    (ROOT / ".cache/yolo-settings/Ultralytics").mkdir(parents=True, exist_ok=True)
    (ROOT / ".cache/yolo-mpl").mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", WANDB_DISABLED="true",
                      YOLO_CONFIG_DIR=str(ROOT / ".cache/yolo-settings"), MPLCONFIGDIR=str(ROOT / ".cache/yolo-mpl"))
    sys.modules["albumentations"] = None
    def audit(event, args):
        if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo", "subprocess.Popen", "os.system"}:
            raise PermissionError("Offline worker blocked " + event)
    sys.addaudithook(audit)


def load_runtime(recipe):
    sys.path.insert(0, str(ROOT / recipe["runtime_target"]))
    offline_guard()
    import numpy as np
    import cv2
    import torch
    import torchvision
    import ultralytics
    from ultralytics.utils import callbacks, SETTINGS
    callbacks.add_integration_callbacks = lambda instance: None
    SETTINGS.update({"sync": False, "hub": False, "wandb": False, "mlflow": False,
                     "tensorboard": False, "clearml": False, "comet": False,
                     "dvc": False, "neptune": False, "raytune": False})
    assert ultralytics.__version__ == recipe["runtime_version"]
    assert torch.__version__ == "2.7.1+cu126" and np.__version__ == "2.5.5"
    return np, cv2, torch, torchvision, ultralytics


def offline_import():
    recipe = y.load_json(y.RECIPE)
    np, cv2, torch, torchvision, ultralytics = load_runtime(recipe)
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    supported = set(sys_tags())
    downloads = y.load_json(DOWNLOAD_RECEIPT)
    for name, lock in recipe["runtime_lock"].items():
        wheel = lock["wheel"]
        assert supported.intersection(parse_wheel_filename(wheel["filename"])[3])
        assert downloads["wheels"][name]["sha256"] == wheel["sha256"]
        assert y.sha256(ROOT / ".cache/yolo-downloads" / wheel["filename"]) == wheel["sha256"]
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    assert cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).shape == (2, 3)
    import psutil, polars, thop, matplotlib, yaml, requests, scipy
    modules = (np, cv2, torch, torchvision, ultralytics, psutil, polars, thop, matplotlib, yaml, requests, scipy)
    receipt = {"status": "passed", "model_constructed": False, "image_files_read": 0,
               "numpy2_cv2_abi": "passed", "wheel_tags": "compatible",
               "download_receipt_sha256": y.sha256(DOWNLOAD_RECEIPT),
               "recipe_sha256": y.sha256(y.RECIPE),
               "modules": {m.__name__: {"file": m.__file__, "version": getattr(m, "__version__", None)} for m in modules}}
    write_new(IMPORT_RECEIPT, receipt)
    print(json.dumps(receipt, indent=2))


def check_closure(recipe):
    validate_budget(recipe)
    closure = y.load_json(CLOSURE)
    expected = {"source_sha256": y.sha256(__file__), "adapter_sha256": y.sha256(y.__file__),
                "recipe_sha256": y.sha256(y.RECIPE), "import_receipt_sha256": y.sha256(IMPORT_RECEIPT),
                "download_receipt_sha256": y.sha256(DOWNLOAD_RECEIPT),
                "precision_judgment_sha256": y.sha256(JUDGMENT),
                "metrics_source_sha256": y.sha256(ROOT/"scripts/carrot_disease/detection_metrics.py"),
                "resource_facts_sha256": y.sha256(PACKET/"yolo-bf16-resource-review-expired.json")}
    if closure.get("decision") != recipe["review"]["decision"]:
        raise ValueError("Independent implementation closure absent/not approved")
    for key, value in expected.items():
        if closure.get(key) != value:
            raise ValueError("Implementation closure identity mismatch: " + key)
    proposal = y.rooted_path(ROOT,recipe["review"]["proposal"])
    if closure.get("proposal_sha256") != y.sha256(proposal):
        raise ValueError("Fresh resume proposal identity mismatch")
    if closure.get("mechanical_resource_authorization") is not True:
        raise ValueError("Mechanical resource policy was not independently approved")
    receipt = y.load_json(DOWNLOAD_RECEIPT)
    if y.sha256(ROOT / recipe["weights"]["path"]) != receipt["weight"]["sha256"]:
        raise ValueError("Weight receipt SHA mismatch")
    return expected


def source_trace():
    return {"git_head": subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip(),
        "git_status": subprocess.run(["git","status","--short"],cwd=ROOT,capture_output=True,text=True,check=True).stdout,
        "source_hashes": {str(p.relative_to(ROOT)):y.sha256(p) for p in
            (Path(__file__).resolve(),Path(y.__file__).resolve(),y.RECIPE,y.PROPOSAL,
             PACKET/"yolo-method-judgment.json",JUDGMENT,
             PACKET/"yolo-precision-continuation-proposal.json",
             y.rooted_path(ROOT,y.load_json(y.RECIPE)["review"]["proposal"]),CLOSURE,IMPORT_RECEIPT,
             PACKET/"yolo-bf16-resource-review-expired.json",ROOT/"scripts/carrot_disease/detection_metrics.py")}}


def supervise():
    started = time.monotonic()
    recipe = y.load_json(y.RECIPE)
    budget = validate_budget(recipe)
    identities = check_closure(recipe)
    audit = y.metadata_preflight(recipe)
    output = ROOT / recipe["run_dir"]
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "supervisor-start.json", {"identities": identities, "audit": audit,
        "budget_seconds": budget, "started_unix": time.time(), "flags": y.FLAGS,
        **source_trace()})
    with (output / "worker.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "worker",
                                    "--started-unix", str(time.time() - (time.monotonic() - started)),
                                    "--recipe", str(y.RECIPE)],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=max(.01, budget-(time.monotonic()-started)))
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
            epochs = len(list(output.glob("val-*-metrics.json")))
            write_new(output / "timeout.json", {"status": "budget_truncated" if epochs >= 12 else "resource_incomplete",
                "completed_validations": epochs, "wall_seconds": time.monotonic()-started, "terminated_pid": process.pid})
    write_new(output / "supervisor-end.json", {"exit_code": code, "wall_seconds": time.monotonic()-started})
    return code


class MemoryWatch:
    def __init__(self, torch):
        self.torch = torch
        self.peak_used = 0
        self.peak_reserved = 0
        self.peak_allocated = 0
        self.failed = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def poll(self):
        while not self.stop.is_set():
            try:
                free, total = self.torch.cuda.mem_get_info()
                self.peak_used = max(self.peak_used, total-free)
                if free < 512*1024**2:
                    self.failed = "Whole GPU free memory below512MiB"
            except Exception as exc:
                self.failed = str(exc)
            self.stop.wait(.1)

    def check(self):
        free, total = self.torch.cuda.mem_get_info()
        self.peak_allocated = max(self.peak_allocated,self.torch.cuda.max_memory_allocated())
        self.peak_reserved = max(self.peak_reserved,self.torch.cuda.max_memory_reserved())
        allocated, reserved = self.peak_allocated, self.peak_reserved
        if self.failed or free < 512*1024**2 or reserved > total-512*1024**2:
            raise RuntimeError(self.failed or "VRAM reserve margin below512MiB")
        return {"peak_allocated": allocated, "peak_reserved": reserved,
                "whole_gpu_peak_used_sampled": self.peak_used, "total": total, "free_now": free,
                "whole_gpu_poll_seconds": .1}


def worker(started_unix):
    recipe = y.load_json(y.RECIPE)
    budget = validate_budget(recipe)
    output = ROOT / recipe["run_dir"]
    check_closure(recipe)
    started = time.monotonic() - max(0, time.time()-started_unix)
    monitor = None
    gate_timer = None
    try:
        np, cv2, torch, torchvision, ultralytics = load_runtime(recipe)
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import load_checkpoint, DetectionModel
        from ultralytics.data.dataset import YOLODataset
        from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
        from ultralytics.utils.torch_utils import ModelEMA, init_seeds
        from scripts.carrot_disease.detection_metrics import coco_metrics
        if not torch.cuda.is_available():
            raise RuntimeError("Single GPU required")
        torch.cuda.set_device(0)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Native CUDA BF16 required; no fallback")
        init_seeds(recipe["train"]["seed"], deterministic=True)
        monitor = MemoryWatch(torch)
        monitor.thread.start()
        monitor.check()
        rows = y.load_json(ROOT / recipe["manifest"])
        y.validate_rows(rows, ROOT / recipe["data_root"], recipe["counts"])
        args = get_cfg(overrides={**recipe["train"], "task": "detect", "mode": "train", "workers": 0,
                                 "device": "0", "epochs": 32, "patience": 8, "verbose": False})
        weight = ROOT / recipe["weights"]["path"]
        transfer = {}
        def new_model():
            pretrained, _ = load_checkpoint(str(weight), device="cpu", fuse=False)
            model = DetectionModel(pretrained.yaml, nc=1, ch=3, verbose=False)
            old, new = pretrained.state_dict(), model.state_dict()
            transferred = [k for k in new if k in old and old[k].shape == new[k].shape]
            transfer.update(total_keys=len(new), transferred_keys=len(transferred),
                            missing_or_shape_mismatch=[k for k in new if k not in transferred],
                            head="nc80 to nc1; unmatched class head reinitialised")
            model.load(pretrained)
            del pretrained
            model.args = args
            model.names = {0: recipe["label"]}
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(".dfl." not in name)
            return model.cuda().float()

        # One fixed bounded gate; cold+steady timings, persistent gradients/states.
        gate_started = time.monotonic()
        train_times, val_times, train_losses, val_losses, memory_phases = [], [], [], [], []
        def gate_timeout():
            try:
                write_new(output/"failure.json", {"status":"resource_incomplete", "reason":"Fixed synthetic gate exceeded120seconds", "elapsed_seconds":time.monotonic()-started,
                    "train_step_seconds":train_times,"val_frame_seconds":val_times,"memory_phases":memory_phases,
                    "whole_gpu_peak_used_sampled":monitor.peak_used,"peak_reserved_observed":monitor.peak_reserved})
            finally:
                os._exit(124)
        gate_timer = threading.Timer(120, gate_timeout)
        gate_timer.daemon = True
        gate_timer.start()
        construction_started = time.monotonic()
        model = new_model()
        ema = ModelEMA(model)
        optimizer = DetectionTrainer.build_optimizer(SimpleNamespace(), model, name="AdamW", lr=.0003,
                                                       momentum=.9, decay=.0005)
        torch.cuda.synchronize()
        construction_seconds = time.monotonic()-construction_started
        maximum_boxes = max(len(r["boxes_xyxy"]) for r in rows if r["split"] == "train")
        maximum_val_boxes = max(len(r["boxes_xyxy"]) for r in rows if r["split"] == "val")
        def synthetic_batch(batch_size, height, width, count):
            columns = math.ceil(math.sqrt(count))
            boxes = [[.1+.8*(i%columns+.5)/columns, .1+.8*(i//columns+.5)/columns,.04,.04] for i in range(count)]
            return {"img":torch.zeros((batch_size,3,height,width),device="cuda"),
                    "batch_idx":torch.arange(batch_size,device="cuda").repeat_interleave(count).float(),
                    "cls":torch.zeros((batch_size*count,1),device="cuda"),
                    "bboxes":torch.tensor(boxes,device="cuda").repeat(batch_size,1)}
        synthetic = synthetic_batch(2,960,960,maximum_boxes)
        model.train()
        for iteration in range(3):
            phase_started = time.monotonic()
            # Steps2/3 deliberately retain prior FP32 gradient tensors before forward.
            assert_fp32(torch,model,ema,optimizer,gradients=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss, items = model(synthetic)
                loss = loss.sum()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite synthetic loss")
            loss.backward()
            assert_fp32(torch,model,ema,optimizer,gradients=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            assert_fp32(torch,model,ema,optimizer,gradients=True)
            torch.cuda.synchronize()
            train_times.append(time.monotonic()-phase_started)
            train_losses.append(float(loss.detach().cpu()))
            memory_phases.append(monitor.check())
            del loss, items
        del synthetic
        ema.ema.eval()
        synthetic_val = synthetic_batch(1,960,1280,maximum_val_boxes)
        nms_validator = DetectionValidator(save_dir=output,args={"conf":.001,"iou":.5,"max_det":100,"plots":False})
        nms_validator.nc, nms_validator.end2end = 1, False
        for iteration in range(3):
            phase_started = time.monotonic()
            with torch.no_grad(), torch.autocast("cuda",enabled=False):
                prediction = ema.ema(synthetic_val["img"])
                val_loss = ema.ema.loss(synthetic_val,prediction)[1]
                detections = nms_validator.postprocess(prediction[0] if isinstance(prediction,tuple) else prediction)
            if not bool(torch.isfinite(val_loss).all()):
                raise RuntimeError("Nonfinite synthetic validation loss")
            assert_fp32(torch,model,ema,optimizer,gradients=True)
            torch.cuda.synchronize()
            val_times.append(time.monotonic()-phase_started)
            val_losses.append(val_loss.detach().cpu().tolist())
            memory_phases.append(monitor.check())
            del prediction, val_loss, detections
        del synthetic_val, nms_validator
        gate_timer.cancel()
        if time.monotonic()-gate_started > 120:
            raise RuntimeError("Fixed gate exceeded120seconds")
        projection = resource_projection(train_times,val_times,construction_seconds)
        resource_path = output/"resource-preflight.json"
        write_new(resource_path, {"status":"passed" if projection < budget-(time.monotonic()-started) else "resource_incomplete",
            "memory":monitor.check(),"memory_phases":memory_phases,"gate_seconds":time.monotonic()-gate_started,
            "train_step_seconds":train_times,"val_frame_seconds":val_times,"train_losses":train_losses,"val_losses":val_losses,
            "construction_seconds":construction_seconds,"train_boxes_per_frame":maximum_boxes,"val_boxes_per_frame":maximum_val_boxes,
            "conservative_12epoch_seconds":projection,"elapsed_seconds":time.monotonic()-started,
            "source_sha256":y.sha256(__file__),"recipe_sha256":y.sha256(y.RECIPE),"native_bf16":True,
            "transfer":transfer,"parameters":sum(p.numel() for p in model.parameters()),
            "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "selection_object":"FP32 EMA","precheck_updates_discarded":True,"train_steps":3,"full_val_iterations":3})
        if projection >= budget-(time.monotonic()-started):
            raise RuntimeError("Resource incomplete:12epoch projection exceeds remaining budget")
        # A fresh independent prestart closure approves these fixed program conditions.
        # There is no LLM/file polling or second decision window after execution starts.
        mechanical = check_resource_conditions(recipe,projection,time.monotonic()-started,monitor.check())
        mechanical["gate_receipt_sha256"] = y.sha256(resource_path)
        mechanical["prestart_execution_closure_sha256"] = y.sha256(CLOSURE)
        write_new(output/"mechanical-resource-authorization.json",mechanical)
        del model, ema, optimizer
        gc.collect()
        torch.cuda.empty_cache()
        check_resource_conditions(recipe,projection,time.monotonic()-started,monitor.check())
        # Only now hash/read development files; final paths never opened.
        identity = []
        for row in rows:
            if row["split"] not in ("train", "val"):
                continue
            path = y.image_path(row, ROOT / recipe["data_root"])
            if y.sha256(path) != row["sha256"]:
                raise ValueError("Original development SHA mismatch")
            annotation = ROOT / recipe["data_root"] / row["path"].replace("/images/", "/labels/")
            annotation = annotation.with_suffix(".txt")
            if y.sha256(annotation) != row["annotation_sha256"]:
                raise ValueError("Original development annotation SHA mismatch")
            im = cv2.imread(str(path))
            if im is None or im.shape != (row["height"], row["width"], 3):
                raise ValueError("Original development dimensions mismatch")
            identity.append({"id": row["id"], "path": row["path"], "sha256": row["sha256"],
                             "annotation_sha256": row["annotation_sha256"]})
        write_new(output / "development-identities.json", identity)
        filelists = {}
        for split in ("train", "val"):
            filelists[split] = output / f"{split}.txt"
            with filelists[split].open("x", encoding="utf-8") as f:
                f.write("\n".join(str(y.image_path(r, ROOT/recipe["data_root"])) for r in rows if r["split"] == split)+"\n")
        dataset_type = y.make_manifest_dataset(YOLODataset, rows, ROOT/recipe["data_root"], np)
        data = {"train": str(filelists["train"]), "val": str(filelists["val"]), "nc": 1,
                "names": {0: recipe["label"]}, "channels": 3, "path": output}
        train_dataset = dataset_type(str(filelists["train"]), manifest_split="train", imgsz=960,
            batch_size=2, augment=True, hyp=args, rect=False, cache=False, single_cls=False, stride=32, pad=0., data=data, task="detect")
        val_dataset = dataset_type(str(filelists["val"]), manifest_split="val", imgsz=1280,
            batch_size=1, augment=False, hyp=args, rect=True, cache=False, single_cls=False, stride=32, pad=0., data=data, task="detect")
        generator = torch.Generator().manual_seed(recipe["train"]["seed"])
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0,
            collate_fn=YOLODataset.collate_fn, generator=generator)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0,
            collate_fn=YOLODataset.collate_fn)
        _, validator_type = y.make_runtime_classes(dataset_type, DetectionTrainer, DetectionValidator,
                                                   rows, recipe, output, coco_metrics)
        val_args = {**vars(args), **{k:recipe["validation"][k] for k in ("imgsz","conf","iou","max_det","half","augment","rect")}, "batch":1,
                    "plots":False,"save_json":False,"save_txt":False}
        validator = validator_type(val_loader, save_dir=output, args=val_args, _callbacks=defaultdict(list))
        init_seeds(recipe["train"]["seed"], deterministic=True)
        model = new_model()
        ema = ModelEMA(model)
        optimizer = DetectionTrainer.build_optimizer(SimpleNamespace(), model, name="AdamW", lr=.0003, momentum=.9, decay=.0005)
        selection = y.Selection()
        last_step = -1
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        warmup = max(round(5*len(train_loader)),100)
        for epoch in range(32):
            epoch_started = time.monotonic()
            model.train()
            batch_sizes = []
            accumulations = []
            losses = []
            torch.cuda.reset_peak_memory_stats()
            epoch_optimizer_steps = 0
            factor = ((1-math.cos(math.pi*epoch/32))/2)*(.1-1)+1
            for index, batch in enumerate(train_loader):
                ni = index + len(train_loader)*epoch
                accumulate = max(1, int(round(np.interp(ni,[0,warmup],[1,8])))) if ni <= warmup else 8
                lr = .0003*factor*(min(1.,ni/warmup))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                batch = {k: (v.cuda() if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
                batch["img"] = batch["img"].float()/255
                batch_sizes.append(len(batch["img"]))
                accumulations.append(accumulate)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss, loss_items = model(batch)
                    loss = loss.sum()
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite training loss; no recovery permitted")
                loss.backward()
                assert_fp32(torch,model,ema,optimizer,gradients=True)
                if ni-last_step >= accumulate:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update(model)
                    assert_fp32(torch,model,ema,optimizer,gradients=True)
                    last_step = ni
                    steps += 1
                    epoch_optimizer_steps += 1
                losses.append(float(loss.detach().cpu()))
                monitor.check()
                del loss, batch
            train_seconds = time.monotonic()-epoch_started
            ema.update_attr(model, include=["yaml","nc","args","names","stride"])
            fake = SimpleNamespace(device=torch.device("cuda:0"),data=data,ema=ema,model=model,
                args=SimpleNamespace(compile=False),amp=False,loss_items=loss_items,world_size=1,
                stopper=SimpleNamespace(possible_stop=False),epoch=epoch,epochs=32,
                label_loss_items=lambda items,prefix: {prefix+"/loss":float(items.sum())})
            val_started = time.monotonic()
            with torch.autocast("cuda",enabled=False):
                stats = validator(fake)
            val_seconds = time.monotonic()-val_started
            selected = selection.update(epoch+1, stats["fitness"])
            if selected["save_best"]:
                best_state = {k:v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone()
                              for k,v in ema.ema.state_dict().items()}
                torch.save({"state_dict":best_state,"yaml":model.yaml,"names":model.names,
                            "epoch":epoch+1,"AP50":stats["fitness"],"precision":"FP32","selection":"EMA",
                            "development_only":True}, output/"best-ema-fp32.pt")
                del best_state
            record = {"epoch":epoch+1,"metrics":validator.exact_coco_metrics,"selection":selected,
                "best_epoch":selection.best_epoch,"train_seconds":train_seconds,"val_seconds":val_seconds,
                "elapsed_seconds":time.monotonic()-started,"memory":monitor.check(),"lr":lr,
                "batch_sizes":batch_sizes,"accumulation_each_batch":accumulations,
                "optimizer_steps":epoch_optimizer_steps,"total_optimizer_steps":steps,"mean_loss":sum(losses)/len(losses),
                "validator_ms_per_image":validator.speed}
            write_new(output/f"epoch-{epoch+1:03d}.json", record)
            if epoch == 0 and 12*(time.monotonic()-epoch_started)*1.2 > budget-(time.monotonic()-started)+(time.monotonic()-epoch_started):
                raise RuntimeError("Resource incomplete: first full epoch projection cannot finish12epochs")
            if selected["stop"]:
                break
        write_new(output/"result.json", {"status":"completed","epochs":selection.last_epoch,
            "best_epoch":selection.best_epoch,"best_AP50":selection.best,"weight_sha256":y.sha256(output/"best-ema-fp32.pt"),
            "flags":y.FLAGS,"elapsed_seconds":time.monotonic()-started,"final_pixels_read":0})
        write_new(output/"metadata.json", {"architecture":recipe["architecture"],"nc":1,"labels":[recipe["label"]],
            "selection":"EMA FP32, exact original-val COCO AP50 strict improvement, earliest ties",
            "weights":"best-ema-fp32.pt","recipe_sha256":y.sha256(y.RECIPE),
            "pretrained_sha256":y.sha256(weight),"manifest_sha256":recipe["manifest_sha256"],
            "precision":"FP32 master/EMA/val;BF16 train autocast","train_imgsz":960,"validation_geometry":[1,3,960,1280],
            "frozen_parameters":"upstream fixed DFL projection; all learnable layers fine-tuned",
            "flags":y.FLAGS})
        return 0
    except BaseException as exc:
        memory = None
        if monitor:
            try:
                memory={"peak_allocated":monitor.torch.cuda.max_memory_allocated(),
                        "peak_reserved":monitor.torch.cuda.max_memory_reserved(),
                        "whole_gpu_peak_used_sampled":monitor.peak_used,"monitor_failure":monitor.failed}
            except Exception:
                pass
        write_new(output/"failure.json", {"status":"resource_incomplete","exception":repr(exc),
            "traceback":traceback.format_exc(),"elapsed_seconds":time.monotonic()-started,"final_pixels_read":0,
            "memory":memory,"train_step_seconds":locals().get("train_times",[]),
            "val_frame_seconds":locals().get("val_times",[]),"memory_phases":locals().get("memory_phases",[])})
        traceback.print_exc()
        return 1
    finally:
        if gate_timer:
            gate_timer.cancel()
        if monitor:
            monitor.stop.set()
            monitor.thread.join(timeout=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("import", "supervise", "worker"))
    parser.add_argument("--started-unix", type=float)
    parser.add_argument("--recipe",type=Path,default=y.RECIPE)
    options = parser.parse_args()
    configure_recipe(options.recipe)
    if options.stage == "import": offline_import()
    elif options.stage == "supervise": sys.exit(supervise())
    elif options.started_unix is None: parser.error("Supervisor timestamp required")
    else: sys.exit(worker(options.started_unix))
