"""配置驱动的受控分类对照实验入口。

同一条命令加不同配置运行各项对照：先核对冻结清单、输入和执行身份，再调用共享训练器，最后输出报告。
不带 --execute 时只做前置检查并打印各来源各类别的最大抽样次数，不创建输出目录，也不使用显卡。
任何一项前置检查不满足，都在创建输出目录和加载显卡之前拒绝运行。
"""
import argparse
import csv
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import re
import subprocess
import zipfile

import numpy as np
import torch

from . import train as training
from .frozen_dataset import file_sha256, verify_frozen_manifest
from .sampling import EXPOSURE_KEYS, sampling_plan


ROOT = Path(__file__).resolve().parents[2]
# 本次运行实际执行的源码：入口、清单核对、采样、训练、推理、时延测量和审核 helper，都进入执行身份和源码快照。
CODE = (
    "ml/agrivision_ml/controlled_experiment.py", "ml/agrivision_ml/frozen_dataset.py",
    "ml/agrivision_ml/__init__.py", "ml/agrivision_ml/train.py", "ml/agrivision_ml/sampling.py",
    "ml/agrivision_ml/model.py", "ml/agrivision_ml/augmentation.py", "ml/agrivision_ml/adaptation.py",
    "ml/agrivision_ml/ood.py", "ml/agrivision_ml/organ.py", "ml/agrivision_ml/training_curves.py",
    "ml/agrivision_ml/inference.py", "ml/agrivision_ml/benchmark.py", "ml/agrivision_ml/teacher_features.py",
    "ml/agrivision_ml/review.py",
    "ml/agrivision_ml/preprocessing/images.py", "ml/agrivision_ml/preprocessing/image_sources.py",
)
CONFIG_FIELDS = frozenset({
    "schema_version", "experiment", "purpose", "task", "crop", "organ", "label_file", "labels", "data_root",
    "dataset", "pretrained", "train", "sampling", "selection", "report", "output_root",
})
# 对照中允许随分辨率变化的训练参数。
RESOLUTION_KEYS = ("input_size", "batch_size", "accumulation_steps")
# 这些训练参数由入口按配置固定给出，不能写在 train 里。
RUNNER_OWNED = frozenset({
    "data_root", "manifest", "labels", "output", "sampling", "class_weight_power", "sampling_exposure",
    "validation_sources", "development_only", "pretrained_weights", "no_pretrained",
})
# 受控对照不截断训练批次，也不叠加蒸馏或来源配方。
UNSUPPORTED_TRAINING = frozenset({"max_batches", "distillation", "source_plan", "initial_weights"})
MANIFEST_COLUMNS = ("path", "label", "group", "sha256", "split", "source")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class ExperimentRejected(PermissionError):
    """前置检查不满足；消息说明是哪一项以及原因。"""


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _inside(root, relative, name):
    """仓库内的相对路径；不接受绝对路径或越出仓库的路径。"""
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError(f"{name} 必须是仓库内的相对路径")
    candidate = Path(relative)
    resolved = (root / candidate).resolve()
    if candidate.is_absolute() or not resolved.is_relative_to(root):
        raise ValueError(f"{name} 必须是仓库内的相对路径：{relative}")
    return resolved


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} 必须是不小于 {minimum} 的整数")
    return value


def attempt_chain(train):
    """返回依次尝试的（输入边长、微批、累积步数）。

    首次按配置运行；显存不足时先在同一分辨率减小微批并增加累积步数，再退到更低的分辨率。
    每次尝试的有效批量相同，抽取次数也相同，所以每轮更新步数不随尝试变化。
    """
    initial = tuple(train[key] for key in RESOLUTION_KEYS)
    size, batch, accumulation = initial
    effective = _integer(batch, "train.batch_size", 2) * _integer(accumulation, "train.accumulation_steps", 1)
    _integer(size, "train.input_size", 64)
    fallbacks = train.get("fallbacks", [])
    if not isinstance(fallbacks, list):
        raise ValueError("train.fallbacks 必须是列表")
    chain = [initial]
    for fallback in fallbacks:
        if not isinstance(fallback, dict) or not fallback or set(fallback) - set(RESOLUTION_KEYS):
            raise ValueError("train.fallbacks 的每一项只能包含 input_size、batch_size、accumulation_steps")
        attempt = tuple({**dict(zip(RESOLUTION_KEYS, chain[-1])), **fallback}[key] for key in RESOLUTION_KEYS)
        size, batch, accumulation = attempt
        _integer(size, "fallbacks 中的 input_size", 64)
        if _integer(batch, "fallbacks 中的 batch_size", 2) * _integer(
                accumulation, "fallbacks 中的 accumulation_steps", 1) != effective:
            raise ValueError("显存回退必须保持有效批量不变")
        if not (size < chain[-1][0] or (size == chain[-1][0] and batch < chain[-1][1])):
            raise ValueError("显存回退须先在同一分辨率减小微批，再退到更低的分辨率")
        chain.append(attempt)
    return chain


def load_config(path, *, root=ROOT):
    """读取并核对实验配置，返回配置及其 SHA256。"""
    root = Path(root).resolve()
    config = _load(path)
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS:
        raise ValueError(f"实验配置必须且只能包含这些字段：{', '.join(sorted(CONFIG_FIELDS))}")
    if config["schema_version"] != 1 or config["task"] != "disease_classification":
        raise ValueError("只支持 schema_version 1 的病害分类实验")
    if not isinstance(config["experiment"], str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", config["experiment"]):
        raise ValueError("experiment 只能使用小写字母、数字和连字符")
    if any(not isinstance(config[key], str) or not config[key].strip() for key in ("purpose", "crop", "organ")):
        raise ValueError("purpose、crop、organ 必须是非空字符串")
    labels = config["labels"]
    if (not isinstance(labels, list) or len(labels) < 2
            or any(not isinstance(label, str) or not label.strip() or label.strip() != label for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("labels 必须是互不相同的非空类别 ID")
    names = _load(_inside(root, config["label_file"], "label_file"))
    if not isinstance(names, dict) or any(not isinstance(names.get("labels", {}).get(label), str) for label in labels):
        raise ValueError("label_file 必须为每个实验类别提供显示名称")
    dataset = config["dataset"]
    if (not isinstance(dataset, dict) or set(dataset) != {"task", "crop", "version", "path"}
            or dataset["crop"] != config["crop"] or not isinstance(dataset["version"], str)
            or not re.fullmatch(r"v\d{8}-\d{2}", dataset["version"])
            or dataset["path"] != f"data/datasets/{dataset['task']}/{dataset['crop']}/{dataset['version']}"):
        raise ValueError("dataset 须写明 task、crop、version，path 须为 data/datasets/<task>/<crop>/<version>")
    pretrained = config["pretrained"]
    if (not isinstance(pretrained, dict) or set(pretrained) != {"path", "sha256"}
            or not isinstance(pretrained["sha256"], str) or not HEX64.fullmatch(pretrained["sha256"])):
        raise ValueError("pretrained 须写明初始化权重的路径和 SHA256")
    train = config["train"]
    if not isinstance(train, dict):
        raise ValueError("train 必须是对象")
    parser = training.parser()
    allowed = {action.dest for action in parser._actions} - RUNNER_OWNED - UNSUPPORTED_TRAINING | {"fallbacks", *RESOLUTION_KEYS}
    if set(train) - allowed:
        raise ValueError(f"train 含有入口不接受的训练参数：{sorted(set(train) - allowed)}")
    if not {"architecture", "epochs", "seed", *RESOLUTION_KEYS} <= set(train):
        raise ValueError("train 必须写明 architecture、epochs、seed 及分辨率对照的三个参数")
    attempt_chain(train)
    sampling = config["sampling"]
    if (not isinstance(sampling, dict) or set(sampling) != {"mode", "class_weight_power", "exposure"}
            or sampling["mode"] != "class-group" or sampling["class_weight_power"] != 0
            or not isinstance(sampling["exposure"], dict) or set(sampling["exposure"]) != set(EXPOSURE_KEYS)):
        raise ValueError("sampling 须为 class-group、class_weight_power 0，并显式给出曝光上限的四个参数")
    if config["selection"] != {"split": "dev", "metric": "macro_f1"}:
        raise ValueError("选型规则固定为按开发集 Macro-F1")
    report = config["report"]
    if (not isinstance(report, dict) or set(report) != {"recall_label", "source_prefix", "cpu_latency"}
            or report["recall_label"] not in labels
            or not isinstance(report["source_prefix"], str) or not report["source_prefix"].strip()):
        raise ValueError("report 须指定 recall_label（实验类别之一）和 source_prefix")
    latency = report["cpu_latency"]
    if (not isinstance(latency, dict) or set(latency) != {"device", "threads", "repeats", "warmup", "split", "images_per_class"}
            or latency["device"] != "cpu" or latency["split"] not in ("train", "val")):
        raise ValueError("cpu_latency 须指定 CPU 以及 train 或 val 划分")
    for key, minimum in (("threads", 1), ("repeats", 1), ("warmup", 0), ("images_per_class", 0)):
        _integer(latency[key], f"cpu_latency.{key}", minimum)
    if not isinstance(config["output_root"], str) or not config["output_root"].startswith("artifacts/experiments/"):
        raise ValueError("output_root 须位于 artifacts/experiments/ 之下")
    return config, file_sha256(path)


def check_output_is_new(output, root):
    """实验目录必须是新的：磁盘上不存在，历史归档里也没有用过这个名字。"""
    experiments = root / "artifacts/experiments"
    output = Path(output).resolve()
    if output == experiments or not output.is_relative_to(experiments):
        raise ExperimentRejected("实验目录须位于 artifacts/experiments/ 之下")
    if output.exists():
        raise ExperimentRejected(f"实验目录已存在，不能复用：{output}")
    history = root / "artifacts/history.zip"
    if not history.is_file():
        raise ExperimentRejected("找不到 artifacts/history.zip，无法确认实验名没有用过")
    name = output.relative_to(root).as_posix()
    with zipfile.ZipFile(history) as archive:
        if any(entry.rstrip("/") == name or entry.startswith(name + "/") for entry in archive.namelist()):
            raise ExperimentRejected(f"实验名在历史归档中已经用过：{name}")


def _git(root, *arguments):
    result = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def source_hashes(root):
    """实际执行源码的 SHA256，键是仓库内的相对路径。"""
    return {name: file_sha256(Path(root) / name) for name in CODE}


def approval_identity(config, config_sha256, code):
    """方法审批必须覆盖的本次运行身份：实验、配置内容、清单版本、初始化权重和实际执行的源码。"""
    return {"experiment": config["experiment"], "config_sha256": config_sha256, "dataset": dict(config["dataset"]),
            "inputs": {"pretrained": dict(config["pretrained"])}, "code_sha256": code}


def preflight(config_path, output, *, root=ROOT):
    """依次完成全部前置检查并返回开跑前的计划；不创建目录，不使用显卡。"""
    root = Path(root).resolve()
    config_path = Path(config_path).resolve()
    config, config_sha256 = load_config(config_path, root=root)
    data_root = _inside(root, config["data_root"], "data_root")
    weights = _inside(root, config["pretrained"]["path"], "pretrained.path")

    def run_identity():
        """本次运行的身份；清单核对通过格式和准入标记之后才计算，并用于核对方法审批。"""
        return approval_identity(config, config_sha256, source_hashes(root))

    verified = verify_frozen_manifest(
        _inside(root, config["dataset"]["path"], "dataset.path"), version=config["dataset"]["version"],
        approval_identity=run_identity, root=root, data_root=data_root, labels=config["labels"])
    check_output_is_new(output, root)
    if not weights.is_file():
        raise ExperimentRejected(f"配置指定的初始化权重不存在：{config['pretrained']['path']}")
    if file_sha256(weights) != config["pretrained"]["sha256"]:
        raise ExperimentRejected("初始化权重的内容与配置记录的哈希不一致")
    status = _git(root, "status", "--porcelain", "--", *CODE)
    rows = verified["rows"]
    train_rows = [row for row in rows if row["split"] == "train"]
    _, sampling = sampling_plan(train_rows, config["labels"], config["sampling"]["mode"],
                                config["sampling"]["class_weight_power"], exposure=config["sampling"]["exposure"])
    chain = attempt_chain(config["train"])
    effective = chain[0][1] * chain[0][2]
    identity = {
        **verified["approval_identity"], "config_path": config_path.relative_to(root).as_posix(),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "uncommitted_sources": None if status is None else [line[3:] for line in status.splitlines()],
    }
    plan = {
        "experiment": config["experiment"], "identity": identity,
        "attempts": [dict(zip(RESOLUTION_KEYS, attempt)) for attempt in chain],
        "effective_batch": effective,
        "optimizer_updates_per_epoch": math.ceil(sampling["draws_per_epoch"] / effective),
        "classes": len(config["labels"]), "train_images": len(train_rows),
        "development_images": len(rows) - len(train_rows),
        "max_draws_per_epoch": sampling["exposure"]["cells"],
        "reduced_draws": sampling["exposure"]["reduced_draws"],
    }
    return {"config": config, "config_sha256": config_sha256, "config_path": config_path,
            "output": Path(output).resolve(), "root": root, "data_root": data_root, "weights": weights,
            "verified": verified, "rows": rows, "sampling": sampling, "plan": plan}


def training_arguments(checked, attempt, files):
    """把实验配置翻译成共享训练器的参数；路径、采样、报告和仅开发标记由入口固定给出。"""
    config = checked["config"]
    argv = []
    for key, value in config["train"].items():
        if key in RUNNER_OWNED or key == "fallbacks" or key in RESOLUTION_KEYS:
            continue
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value is not False and value is not None:
            argv += [flag, str(value)]
    argv += ["--data-root", str(checked["data_root"]), "--manifest", str(files["manifest"]),
             "--labels", str(files["labels"]), "--output", str(files["bundle"]),
             "--pretrained-weights", str(checked["weights"]), "--sampling", config["sampling"]["mode"],
             "--class-weight-power", str(config["sampling"]["class_weight_power"]),
             "--sampling-exposure", str(files["exposure"]), "--validation-sources", "--development-only"]
    for key, value in zip(RESOLUTION_KEYS, attempt):
        argv += ["--" + key.replace("_", "-"), str(value)]
    return training.parser().parse_args(argv)


def _out_of_memory(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and "out of memory" in str(error).lower())


def train_attempts(checked, output, attempts):
    """按顺序训练；显存不足时换下一组微批或分辨率，每次尝试使用各自的新子目录。

    每次尝试的结果追加到 attempts，返回成功那次训练写出的模型包元数据。
    """
    files = {"manifest": output / "manifest.csv", "labels": output / "labels.json",
             "exposure": output / "exposure.json"}
    for number, attempt in enumerate(attempt_chain(checked["config"]["train"]), 1):
        bundle = output / f"attempt-{number}"
        files["bundle"] = bundle
        record = {"attempt": number, "bundle": bundle.name, **dict(zip(RESOLUTION_KEYS, attempt))}
        try:
            metadata = training.train(training_arguments(checked, attempt, files))
        except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
            if not _out_of_memory(error):
                raise
            record.update(outcome="out_of_memory", error=str(error)[:500])
            bundle.mkdir(parents=True, exist_ok=True)  # 失败的尝试留有自己的新目录和原因
            _write(bundle / "attempt.json", record)
            attempts.append(record)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        attempts.append({**record, "outcome": "trained"})
        return metadata
    raise RuntimeError("所有尝试都因显存不足失败：" + "; ".join(
        f"{item['input_size']}/{item['batch_size']}x{item['accumulation_steps']}" for item in attempts))


def measure_latency(checked, bundle, manifest):
    """CPU 双线程端到端时延，口径与 benchmark.py 相同。"""
    from .benchmark import benchmark

    settings = checked["config"]["report"]["cpu_latency"]
    measured = benchmark(bundle, checked["data_root"], manifest, **settings)
    return {"device": "cpu", "threads": measured["threads"], "repeats": settings["repeats"],
            "warmup": settings["warmup"], "split": settings["split"], "images": measured["images"],
            "input_size": measured["input_size"], "p50_ms": measured["latency_ms"]["p50"],
            "p95_ms": measured["latency_ms"]["p95"], "scope": measured["scope"]}


def build_report(metadata, history, rows, labels, config, identity, *, attempts, latency=None):
    """按实际清单计算各项分母。开发集用于选型，报告里不称它为盲测。"""
    validation = metadata["validation"]
    sources = validation.get("per_source") or {}
    development = [row for row in rows if row["split"] == "val"]
    train = [row for row in rows if row["split"] == "train"]

    def groups(subset):
        return {label: len({row["group"] for row in subset if row["label"] == label}) for label in labels}

    recall, support, f1 = [dict(zip(labels, validation[key])) for key in ("recall", "counts", "f1")]
    worst = min(labels, key=recall.get)
    focus = config["report"]["recall_label"]
    prefix = config["report"]["source_prefix"]
    village = sorted(source for source in sources if source.startswith(prefix))
    matrix = sum((np.asarray(sources[source]["confusion_matrix"], dtype=int) for source in village),
                 np.zeros((len(labels), len(labels)), dtype=int))
    final = attempts[-1]
    return {
        "experiment": config["experiment"],
        "selection": {"split": "dev", "metric": "macro_f1", "score": validation["macro_f1"],
                      "best_epoch": validation["epoch"]},
        "development_set": {
            "images": len(development), "classes": len(labels),
            "independent_groups": len({row["group"] for row in development}), "sources": sorted(sources),
            "macro_f1": validation["macro_f1"], "accuracy": validation["accuracy"],
            "per_class": {label: {"support": support[label], "recall": recall[label], "f1": f1[label],
                                  "independent_groups": groups(development)[label]} for label in labels},
            "per_source": {source: {"images": int(sum(sources[source]["support"])),
                                    "macro_f1": sources[source]["macro_f1"],
                                    "accuracy": sources[source]["accuracy"]} for source in sorted(sources)},
        },
        "independent_groups_per_class": {"train": groups(train), "dev": groups(development)},
        "focus_class_recall": {"label": focus, "recall": recall[focus], "support": support[focus]},
        "worst_class_recall": {"label": worst, "recall": recall[worst], "support": support[worst]},
        "plantvillage": {
            "present": bool(village), "source_prefix": prefix, "sources": village,
            "images": int(matrix.sum()),
            **(training.metrics(matrix) if village else {}),
            **({} if village else {"note": f"开发集中没有以 {prefix} 开头的来源，无法计算 PlantVillage 上的表现"}),
        },
        "cpu_latency": latency,
        "sampling": {key: metadata["sampling"][key] for key in
                     ("sampler", "draws_per_epoch", "expected_class_probability")},
        "sampling_limits": {key: metadata["sampling"]["exposure"][key] for key in (*EXPOSURE_KEYS, "reduced_draws")},
        "training": {
            "input_size": final["input_size"], "batch_size": final["batch_size"],
            "accumulation_steps": final["accumulation_steps"], "attempts": attempts,
            "epochs_run": len(history),
            "optimizer_updates": sum(epoch["optimizer_updates"] for epoch in history),
        },
        "identity": identity,
        "scope": "开发集按组与训练隔离，用于选最佳轮次和方案，不是盲测。重复抽取不增加独立原图或独立组。"
                 "CPU 时延是本机预热后串行推理的成本，不含 HTTP 传输和模型加载，不是云端时延或质量指标。",
    }


def compare_with_baseline(report, baseline):
    """与基线报告比较同一批指标。清单身份或类别不同时不能比较。"""
    identity = lambda value: {key: value["identity"][key] for key in ("dataset_identity", "content_sha256")}
    if baseline["development_set"]["per_class"].keys() != report["development_set"]["per_class"].keys() \
            or identity(baseline) != identity(report):
        raise ValueError("基线报告与本次运行的清单身份或类别不同，不能比较")
    pairs = {
        "development_macro_f1": lambda r: r["development_set"]["macro_f1"],
        "focus_class_recall": lambda r: r["focus_class_recall"]["recall"],
        "worst_class_recall": lambda r: r["worst_class_recall"]["recall"],
    }
    if report["plantvillage"]["present"] and baseline["plantvillage"]["present"]:
        pairs["plantvillage_macro_f1"] = lambda r: r["plantvillage"]["macro_f1"]
    if report["cpu_latency"] and baseline["cpu_latency"]:
        pairs["cpu_p95_ms"] = lambda r: r["cpu_latency"]["p95_ms"]
    differences = {name: read(report) - read(baseline) for name, read in pairs.items()}
    return {"baseline_experiment": baseline["experiment"], "difference": differences,
            "regressed": {name: value < 0 for name, value in differences.items()},
            "scope": "差值为本次运行减去基线；为负表示该项低于基线。"}


def run(config_path, output, *, root=ROOT, baseline=None, execute=False):
    """前置检查通过后训练并输出报告；execute 为假时只返回开跑前的计划。"""
    checked = preflight(config_path, output, root=root)
    if not execute:
        return checked["plan"]
    config, verified, output = checked["config"], checked["verified"], checked["output"]
    # 前置检查期间源码可能有改动：创建目录前再核对一次执行身份。
    if any(file_sha256(checked["root"] / name) != value
           for name, value in checked["plan"]["identity"]["code_sha256"].items()):
        raise ExperimentRejected("前置检查期间源码发生了变化，请重新运行")
    output.mkdir(parents=True, exist_ok=False)
    run_record = {"experiment": config["experiment"], "identity": checked["plan"]["identity"], "status": "running",
                  "started_at_utc": datetime.now(timezone.utc).isoformat(), "attempts": []}
    _write(output / "run.json", run_record)
    labels = config["labels"]
    _write(output / "labels.json", {"crop": config["crop"], "labels": {
        label: _load(checked["root"] / config["label_file"])["labels"][label] for label in labels}})
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(verified["rows"])
    _write(output / "exposure.json", config["sampling"]["exposure"])
    with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in CODE:
            archive.write(checked["root"] / name, name)
    try:
        metadata = train_attempts(checked, output, run_record["attempts"])
        run_record["bundle"] = run_record["attempts"][-1]["bundle"]
        bundle = output / run_record["bundle"]
        latency = measure_latency(checked, bundle, output / "manifest.csv")
        report = build_report(metadata, _load(bundle / "training.json"), verified["rows"], labels, config,
                              {"experiment": config["experiment"], "config_sha256": checked["config_sha256"],
                               "dataset_identity": verified["identity"], "content_sha256": verified["files_sha256"],
                               "code_sha256": checked["plan"]["identity"]["code_sha256"]},
                              attempts=run_record["attempts"], latency=latency)
        if baseline is not None:
            try:
                report["baseline_comparison"] = compare_with_baseline(report, _load(baseline))
            except (ValueError, KeyError, TypeError) as error:
                # 基线报告不兼容不影响本次训练，只在报告里说明没有比较。
                report["baseline_comparison"] = {"error": str(error)}
        _write(output / "report.json", report)
        run_record.update(status="complete", report="report.json")
        _write(output / "run.json", run_record)
        return report
    except BaseException as error:
        run_record.update(status="failed", error=f"{type(error).__name__}: {error}"[:500])
        _write(output / "run.json", run_record)
        raise


def parser():
    result = argparse.ArgumentParser(description="Run a configured controlled classification experiment")
    result.add_argument("--config", type=Path, required=True, help="Experiment configuration under configs/experiments")
    result.add_argument("--output", type=Path, required=True,
                        help="New experiment directory under artifacts/experiments; an existing name is refused")
    result.add_argument("--execute", action="store_true",
                        help="Train and report; without it only the preflight and the sampling limits are printed")
    result.add_argument("--baseline", type=Path, help="report.json of the baseline run to compare against")
    return result


def main(argv=None, *, root=None):
    root = ROOT if root is None else root
    arguments = parser().parse_args(argv)
    try:
        report = run(arguments.config, arguments.output, root=root, baseline=arguments.baseline,
                     execute=arguments.execute)
    except (PermissionError, ValueError, OSError) as error:
        raise SystemExit(f"拒绝运行：{error}") from None
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
