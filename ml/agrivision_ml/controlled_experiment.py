"""配置驱动的受控分类对照实验入口。

同一条命令加不同配置运行各项对照：先核对冻结清单、输入和执行身份，再调用共享训练器，最后输出报告。
不带 --execute 时只做前置检查并打印每轮各类别的计划抽取次数、占比和短缺，以及训练准入状态，
不创建输出目录，也不使用显卡。带 --execute 时，清单内容、实验目录、训练准入记录任何一项不满足，
都在创建输出目录和加载显卡之前拒绝运行。

训练准入是独立于构建的一步：构建脚本只冻结版本，独立审核者对导出的身份签发后，
清单目录下的 admission.jsonl 才有一条覆盖本次运行身份的记录（见 dataset_admission.py）。
"""
import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import subprocess
import zipfile

import numpy as np
import torch

from . import train as training
from .dataset_admission import admission_status
from .development_eligibility import qualify_development, require_development, validate_development_identity
from .frozen_dataset import TRAINABLE_STATUS, file_sha256, verify_frozen_manifest
from .sampling import EXPOSURE_KEYS, sampling_plan
from .source_rights import LINES, LINE_NAMES, PRODUCTION_CANDIDATE, RESEARCH, describe, digest, source_rights, training_support


ROOT = Path(__file__).resolve().parents[2]
# 本次运行实际执行的源码：入口、清单核对、采样、训练、推理、时延测量和审核 helper，都进入执行身份和源码快照。
CODE = (
    "ml/agrivision_ml/training_support.py",
    "ml/agrivision_ml/controlled_experiment.py", "ml/agrivision_ml/frozen_dataset.py",
    "ml/agrivision_ml/__init__.py", "ml/agrivision_ml/train.py", "ml/agrivision_ml/sampling.py",
    "ml/agrivision_ml/model.py", "ml/agrivision_ml/augmentation.py", "ml/agrivision_ml/adaptation.py",
    "ml/agrivision_ml/ood.py", "ml/agrivision_ml/organ.py", "ml/agrivision_ml/training_curves.py",
    "ml/agrivision_ml/inference.py", "ml/agrivision_ml/benchmark.py", "ml/agrivision_ml/teacher_features.py",
    "ml/agrivision_ml/review.py",
    "ml/agrivision_ml/preprocessing/__init__.py", "ml/agrivision_ml/preprocessing/images.py",
    "ml/agrivision_ml/preprocessing/image_sources.py", "ml/agrivision_ml/dataset_admission.py",
    "ml/agrivision_ml/source_rights.py",
    "ml/agrivision_ml/development_eligibility.py",
    "ml/agrivision_ml/source_evidence.py",
)
CONFIG_FIELDS = frozenset({
    "schema_version", "experiment", "purpose", "task", "crop", "organ", "label_file", "labels", "data_root",
    "dataset", "pretrained", "train", "sampling", "selection", "report", "output_root", "decisions", "line",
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
# 写给共享训练器的清单列：归档、成员路径和裁剪框必须一并保留，训练器才会从归档成员读取并裁剪，
# 而不是读整张原图；sample_id、status 和 blind_reviewed 用于把逐张预测结果对回清单行。
MANIFEST_COLUMNS = ("path", "label", "group", "sha256", "split", "source", "archive", "member", "crop_box",
                    "sample_id", "status", "blind_reviewed")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
# 初始化权重的来源：公开发布的预训练权重，或本项目研究线的产物。发布候选线不接受后者。
PRETRAINED_ORIGINS = ("public_pretrained", "research_artifact")
RESEARCH_ONLY_NOTICE = "仅限研究用途，不得发布"
# 兼容历史导入；性能差值仅作附注，不再构成质量回退。
LOWER_IS_BETTER = frozenset({"cpu_p95_ms"})
PREDICTIONS_FILE = "validation-predictions.json"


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
    if (not isinstance(pretrained, dict) or set(pretrained) != {"path", "sha256", "origin", "license_evidence"}
            or not isinstance(pretrained["sha256"], str) or not HEX64.fullmatch(pretrained["sha256"])
            or pretrained["origin"] not in PRETRAINED_ORIGINS
            or not (pretrained["license_evidence"] is None
                    or isinstance(pretrained["license_evidence"], str) and pretrained["license_evidence"].strip())):
        raise ValueError("pretrained 须写明初始化权重的路径、SHA256、来源（public_pretrained 或 research_artifact）"
                         "和许可证据文件（没有就写 null）")
    if config["line"] not in LINES:
        raise ValueError("line 须声明本次运行属于哪条准入线：research 或 production_candidate")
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
    if (not isinstance(report, dict) or set(report) - {"recall_label", "source_prefix", "cpu_latency"}
            or not {"recall_label", "source_prefix"} <= set(report)
            or report["recall_label"] not in labels
            or not isinstance(report["source_prefix"], str) or not report["source_prefix"].strip()):
        raise ValueError("report 须指定 recall_label（实验类别之一）和 source_prefix")
    latency = report.get("cpu_latency")
    if latency is not None and (not isinstance(latency, dict) or set(latency) != {"device", "threads", "repeats", "warmup", "split", "images_per_class"}
            or latency["device"] != "cpu" or latency["split"] not in ("train", "val")):
        raise ValueError("cpu_latency 须指定 CPU 以及 train 或 val 划分")
    if latency is not None:
        for key, minimum in (("threads", 1), ("repeats", 1), ("warmup", 0), ("images_per_class", 0)):
            _integer(latency[key], f"cpu_latency.{key}", minimum)
    if not isinstance(config["output_root"], str) or not config["output_root"].startswith("artifacts/experiments/"):
        raise ValueError("output_root 须位于 artifacts/experiments/ 之下")
    if _inside(root, config["output_root"], "output_root") == (root / "artifacts/experiments").resolve():
        raise ValueError("output_root 须是 artifacts/experiments/ 之下的子目录")
    decisions = config["decisions"]
    if not isinstance(decisions, list) or any(not isinstance(item, str) or not item.strip() for item in decisions):
        raise ValueError("decisions 须是已确认事项的列表，每项是非空字符串")
    return config, file_sha256(path)


def check_output_is_new(output, root, output_root):
    """实验目录必须位于配置的 output_root 之内，并且是新的：磁盘上不存在，历史归档里也没有用过这个名字。"""
    experiments = (root / "artifacts/experiments").resolve()
    configured = (root / output_root).resolve()
    output = Path(output).resolve()
    if output == experiments or not output.is_relative_to(experiments):
        raise ExperimentRejected("实验目录须位于 artifacts/experiments/ 之下")
    if output == configured or not output.is_relative_to(configured):
        raise ExperimentRejected(f"实验目录须位于配置的 output_root（{output_root}）之内")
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
    # 只去掉末尾换行：git status --porcelain 每行以状态列开头，首行的前导空格不能去掉。
    return result.stdout.rstrip("\n") if result.returncode == 0 else None


def _module(source):
    parts = list(Path(source).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def executed_sources():
    """实际加载的模块文件：CODE 里的每个源码文件都对应一个已导入的模块，返回模块的 __file__。"""
    return {name: Path(importlib.import_module(_module(name)).__file__).resolve() for name in CODE}


def source_hashes(root):
    """实际执行源码的 SHA256，键是仓库内的相对路径。

    哈希按已加载模块的文件计算，并要求这些文件就是实验根目录下 CODE 列出的那一批；
    只核对根目录下另一份副本，不能说明运行的是已核验的源码。
    """
    files = executed_sources()
    elsewhere = [f"{name}（{path}）" for name, path in files.items() if path != (root / name).resolve()]
    if elsewhere:
        raise ExperimentRejected("已加载的模块与实验使用的根目录不一致，不能确认执行的是已核验的源码："
                                 + "；".join(elsewhere))
    return {name: file_sha256(path) for name, path in files.items()}


def write_source_snapshot(path, root, code):
    """把已核验的源码写进快照，再从快照读回核对每一项哈希。"""
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as archive:
        for name in CODE:
            archive.write((root / name).resolve(), name)
    verify_source_snapshot(path, code)


def verify_source_snapshot(path, code):
    """快照必须恰好包含 CODE 列出的文件，且内容与执行身份记录的哈希一致。"""
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(CODE):
            raise ExperimentRejected("源码快照的文件清单与执行身份不一致")
        changed = [name for name in CODE if hashlib.sha256(archive.read(name)).hexdigest() != code[name]]
    if changed:
        raise ExperimentRejected("源码快照与执行身份记录的哈希不一致：" + "、".join(changed))


def weights_provenance(config, root, line):
    """初始化权重的来源和许可证据，纳入准入身份。

    发布候选线不接受研究线的产物，也不接受没有许可证据文件的权重。研究线允许证据暂缺，
    但这一点如实记为 unverified，不当作已核实。这里只记录不拒绝，refusal 写明在该准入线下
    不能使用的原因；是否允许执行由导出、签发和前置检查决定。
    """
    spec = config["pretrained"]
    record = {"origin": spec["origin"], "license_evidence": spec["license_evidence"],
              "license_evidence_sha256": None, "license_status": "unverified", "refusal": None}
    if spec["license_evidence"] is not None:
        path = _inside(root, spec["license_evidence"], "pretrained.license_evidence")
        if path.is_file():
            record.update(license_evidence_sha256=file_sha256(path), license_status="evidence_recorded")
    if line == PRODUCTION_CANDIDATE:
        if spec["origin"] == "research_artifact":
            record["refusal"] = "初始化权重来自研究线的产物，不能用于发布候选线"
        elif record["license_status"] != "evidence_recorded":
            record["refusal"] = "发布候选线要求初始化权重带有许可证据文件：配置没有给出，或文件不存在"
    return record


def approval_identity(config, config_sha256, code, provenance, line, rights, development):
    """训练准入记录必须覆盖的本次运行身份。

    包括：实验、配置内容、清单版本、初始化权重及其来源和许可证据、实际执行的源码、声明的准入线，
    以及所涉及来源的使用权记录和证据内容。
    """
    return {"experiment": config["experiment"], "config_sha256": config_sha256, "dataset": dict(config["dataset"]),
            "inputs": {"pretrained": {"path": config["pretrained"]["path"], "sha256": config["pretrained"]["sha256"],
                                      **{key: value for key, value in provenance.items() if key != "refusal"}}},
            "code_sha256": code, "line": line, "source_rights": rights, "development": development}


def require_verified_sources(checked):
    """所涉及来源的使用权没有全部核实之前，不能导出、签发或执行。"""
    rights = checked["plan"]["source_rights"]
    if not rights["ok"]:
        raise ExperimentRejected(f"来源的使用权未核实，{LINE_NAMES[checked['line']]}不能用于训练："
                                 + describe(rights["problems"]))


def require_compatible_weights(checked):
    """初始化权重与声明的准入线不相容时，不能导出、签发或执行。"""
    refusal = checked["plan"]["upstream"]["pretrained"]["refusal"]
    if refusal:
        raise ExperimentRejected(refusal)


def upstream_record(checked, attempt):
    """本次运行用到的上游产物。

    只有配置指定的初始化权重。受控对照不加载教师模型、蒸馏特征或旧的任务权重：这里按实际交给
    共享训练器的参数核对一次，任何一项出现都拒绝，不默认通过。
    """
    placeholder = {name: "not-written" for name in ("manifest", "labels", "bundle", "exposure")}
    arguments = training_arguments(checked, attempt, placeholder)
    for name in ("distillation", "source_plan", "initial_weights"):
        if getattr(arguments, name, None) is not None:
            raise ExperimentRejected(f"受控对照不能读取 {name}：教师模型、蒸馏特征和旧的任务权重不在本次准入范围内")
    return {"pretrained": checked["plan"]["weights_provenance"], "teacher_models": "none",
            "distillation_features": "none", "previous_task_weights": "none"}


def class_draws(labels, train_rows, sampling):
    """每轮各类别的计划抽取次数、占比和短缺；上限约束下少抽的数量如实列出，不称为均衡。"""
    exposure, total = sampling["exposure"], sampling["draws_per_epoch"]
    planned = {label: sum(unit["allocated_draws"] for unit in exposure["units"] if unit["label"] == label)
               for label in labels}
    result = {}
    for label in labels:
        owned = [row for row in train_rows if row["label"] == label]
        units = [unit for unit in exposure["units"] if unit["label"] == label]
        budget = exposure["class_budget"][label]
        result[label] = {
            "images": len(owned), "groups": len({row["group"] for row in owned}),
            "budget_draws_per_epoch": budget, "planned_draws_per_epoch": round(planned[label], 6),
            "planned_share": planned[label] / total if total else 0.,
            "shortfall_per_epoch": round(budget - planned[label], 6),
            "max_draws_per_image": exposure["max_image_draws_per_epoch"],
            "max_draws_per_group": exposure["max_group_draws_per_epoch"],
            "units": len(units), "units_at_cap": sum(unit["allocated_draws"] >= unit["max_draws_per_epoch"] - 1e-9
                                                     for unit in units),
        }
    return result


def inspect(config_path, *, root=ROOT, line=None):
    """只读核对配置、清单内容与用途、来源定位、初始化权重和采样计划，并报告训练准入状态。

    准入线取命令行给出的 line，没有给出时取配置里的 line。不判断是否允许执行，不创建目录，
    不使用显卡；清单内容有问题，或声明的准入线与初始化权重不相容时抛出异常。
    """
    if line is not None and line not in LINES:
        raise ValueError(f"未知的准入线：{line!r}")
    root = Path(root).resolve()
    config_path = Path(config_path).resolve()
    if not config_path.is_relative_to(root):
        raise ValueError("实验配置须位于仓库内")
    config, config_sha256 = load_config(config_path, root=root)
    data_root = _inside(root, config["data_root"], "data_root")
    weights = _inside(root, config["pretrained"]["path"], "pretrained.path")
    code = source_hashes(root)
    verified = verify_frozen_manifest(
        _inside(root, config["dataset"]["path"], "dataset.path"), version=config["dataset"]["version"],
        root=root, data_root=data_root, labels=config["labels"])
    if not weights.is_file():
        raise ExperimentRejected(f"配置指定的初始化权重不存在：{config['pretrained']['path']}")
    if file_sha256(weights) != config["pretrained"]["sha256"]:
        raise ExperimentRejected("初始化权重的内容与配置记录的哈希不一致")
    line = line or config["line"]
    original_rows = verified["rows"]
    development_rows, development = qualify_development(original_rows, config["labels"], root=root,
                                                        line=line, crop=config["crop"])
    rows = [row for row in original_rows if row["split"] == "train"] + development_rows
    verified = {**verified, "rows": rows}
    # 来源的使用权按声明的准入线核对；这里只报告结果，是否允许执行由导出、签发和前置检查决定。
    provenance = weights_provenance(config, root, line)
    # 两条准入线各自核对一次来源使用权，预检查可以同时给出两条线的结果，不必为了比较分别运行。
    by_line = {name: source_rights(root, rows, name) for name in LINES}
    rights = by_line[line]
    # 本次运行的身份；准入记录必须覆盖它。
    execution = approval_identity(config, config_sha256, code, provenance, line, rights["identity"], development)
    admission = admission_status(verified["path"], verified["binding"], execution)
    train_rows = [row for row in rows if row["split"] == "train"]
    _, sampling = sampling_plan(train_rows, config["labels"], config["sampling"]["mode"],
                                config["sampling"]["class_weight_power"], exposure=config["sampling"]["exposure"])
    chain = attempt_chain(config["train"])
    effective = chain[0][1] * chain[0][2]
    status = _git(root, "status", "--porcelain", "--", *CODE)
    identity = {
        **execution, "config_path": config_path.relative_to(root).as_posix(),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "uncommitted_sources": None if status is None else [line[3:] for line in status.splitlines()],
        "dataset_identity": verified["identity"], "content_sha256": verified["binding"]["content_sha256"],
    }
    plan = {
        "experiment": config["experiment"], "identity": identity,
        "attempts": [dict(zip(RESOLUTION_KEYS, attempt)) for attempt in chain],
        "effective_batch": effective,
        "optimizer_updates_per_epoch": math.ceil(sampling["draws_per_epoch"] / effective),
        "classes": len(config["labels"]), "train_images": len(train_rows),
        "development_images": len(rows) - len(train_rows),
        "development_eligibility": development,
        "group_counting": {"basis": "group_near", "independence_status": "unverified",
                           "independent_capture_groups": None},
        "max_draws_per_epoch": sampling["exposure"]["cells"], "reduced_draws": sampling["exposure"]["reduced_draws"],
        "class_draws": class_draws(config["labels"], train_rows, sampling),
        "line": line, "line_name": LINE_NAMES[line],
        "source_rights": {"ok": rights["ok"], "problems": rights["problems"]},
        "source_rights_by_line": {name: {"ok": item["ok"], "problems": item["problems"]} for name, item in by_line.items()},
        # 两条线各自真正可以用于训练的数量，以及不考虑权利时的候选数量。
        "training_support": {
            **{name: training_support(config["labels"], train_rows, by_line[name]["items"])[name] for name in LINES},
            "candidates_ignoring_rights": training_support(config["labels"], train_rows, rights["items"])["candidates_ignoring_rights"],
        },
        "weights_provenance": provenance,
        "usage_restriction": RESEARCH_ONLY_NOTICE if line == RESEARCH else "发布候选，未经质量验收不得发布",
        # 准入状态只报告，不在这里拒绝；是否允许执行由 preflight 决定。
        "admission": admission,
    }
    checked = {"config": config, "config_sha256": config_sha256, "config_path": config_path,
               "output": None, "root": root, "data_root": data_root, "weights": weights,
               "verified": verified, "rows": rows, "sampling": sampling, "plan": plan, "execution": execution,
               "line": line, "rights": rights}
    plan["upstream"] = upstream_record(checked, chain[0])
    return checked


def preflight(config_path, output, *, root=ROOT):
    """在只读核对之上判断能否执行：来源的使用权已核实，实验目录是新的，训练准入记录覆盖本次运行身份。"""
    checked = inspect(config_path, root=root)
    require_verified_sources(checked)
    require_compatible_weights(checked)
    require_development(checked)
    check_output_is_new(output, checked["root"], checked["config"]["output_root"])
    admission = checked["plan"]["admission"]
    if not admission["admitted"]:
        raise ExperimentRejected(f"清单未获准训练：{admission['reason']}")
    checked["output"] = Path(output).resolve()
    return checked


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
    """同分辨率、同有效批量可调整微批；资源迫降分辨率则停并交A100申请。

    每次尝试的结果追加到 attempts，返回成功那次训练写出的模型包元数据。
    """
    files = {"manifest": output / "manifest.csv", "labels": output / "labels.json",
             "exposure": output / "exposure.json"}
    chain = attempt_chain(checked["config"]["train"])
    for number, attempt in enumerate(chain, 1):
        if attempt[0] != chain[0][0]:
            card = {"kind": "A100ComputeRequest", "title": "A100大算力申请卡",
                    "reason": "本地显存不足将迫使降低配置分辨率，已停止降配",
                    "configured_recipe": checked["config"]["train"],
                    "failed_attempts": attempts, "requested_gpu": "A100",
                    "dataset_identity": checked.get("plan", {}).get("identity", {}).get("dataset_identity", "unknown"),
                    "owner_approval_required": True, "rental_authorized": False,
                    "resume_condition": "owner批准算力和原质量配置；不得擅自租卡"}
            _write(output / "a100-compute-request.json", card)
            raise ExperimentRejected("资源限制禁止降配；已生成A100大算力申请卡，等待owner")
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
    per_class = settings["images_per_class"]
    return {"device": "cpu", "threads": measured["threads"], "repeats": settings["repeats"],
            "warmup": settings["warmup"], "split": settings["split"], "images": measured["images"],
            "images_per_class": per_class,
            # 计时用的图片很少，只取每个类别在清单里最靠前的几张，不代表整个划分的图片分布。
            "selection": (f"{settings['split']} 划分中每个类别按清单顺序最前的 {per_class} 张图片，共 {measured['images']} 张"
                          if per_class else f"{settings['split']} 划分的全部图片，共 {measured['images']} 张"),
            "input_size": measured["input_size"], "p50_ms": measured["latency_ms"]["p50"],
            "p95_ms": measured["latency_ms"]["p95"], "scope": measured["scope"]}


def _subset(predictions, labels, chosen):
    """按选中的开发行计算指标；逐张预测结果按 sample_id 对应到开发行。"""
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for row in chosen:
        item = predictions[row["sample_id"]]
        matrix[labels.index(row["label"]), item["predicted"]] += 1
    metrics = training.metrics(matrix)
    return {"images": len(chosen), "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
            "per_class": {label: {"support": int(matrix[index].sum()), "recall": metrics["recall"][index]}
                          for index, label in enumerate(labels)}}


def _development_predictions(predictions, development, labels, label_index, epoch):
    """逐张开发图片的预测结果，供后续对同一批图片做配对检验。"""
    return {
        "split": "dev", "epoch": epoch, "labels": list(labels),
        "scope": "开发集按组与训练隔离，用于选型；逐张结果供配对检验使用，不是盲测。",
        "rows": [{"sample_id": row["sample_id"], "path": row["path"], "source": row["source"], "group": row["group"],
                  "label": row["label"], "status": row["status"], "blind_reviewed": row["blind_reviewed"],
                  "truth": label_index[row["label"]], "predicted": predictions[row["sample_id"]]["predicted"],
                  "probabilities": predictions[row["sample_id"]]["probabilities"]}
                 for row in development],
    }


def _class_draws_report(labels, history, sampling, plan):
    """各类别每轮实际被抽到的次数和占比，以及相对类别预算的短缺。"""
    epochs = [epoch["train_draws_by_class"] for epoch in history]
    totals = {label: sum(epoch[label] for epoch in epochs) for label in labels}
    grand = sum(totals.values())
    return {label: {
        **{key: plan[label][key] for key in ("images", "groups", "budget_draws_per_epoch", "planned_draws_per_epoch",
                                             "planned_share", "shortfall_per_epoch")},
        "drawn_per_epoch": [epoch[label] for epoch in epochs],
        "mean_drawn_per_epoch": totals[label] / len(epochs) if epochs else 0.,
        "drawn_total": totals[label], "actual_share": totals[label] / grand if grand else 0.,
        "shortfall_actual_per_epoch": sampling["exposure"]["class_budget"][label]
        - (totals[label] / len(epochs) if epochs else 0.),
    } for label in labels}


def resolution_results(attempts, configured):
    final = attempts[-1]
    return {
        "configured_input_size": configured, "trained_input_size": final["input_size"],
        "fell_back": final["input_size"] != configured,
        "lower_resolution_attempts": sorted({item["input_size"] for item in attempts
                                            if item["outcome"] == "trained" and item["input_size"] < configured}),
        "out_of_memory_attempts": [{key: item[key] for key in RESOLUTION_KEYS} for item in attempts
                                   if item["outcome"] == "out_of_memory"],
        "comparable_at_configured_resolution": final["input_size"] == configured,
    }


def _diagnostic_subset_identity(audit, sources, labels):
    """将实际来源子集绑定到合格开发身份，不从配置前缀推定旧报告的范围。"""
    if (not isinstance(sources, list) or not sources
            or any(not isinstance(source, str) or not source for source in sources)
            or len(set(sources)) != len(sources)):
        raise ValueError("缺少有效的实际诊断来源列表")
    included = [row for row in audit["rows"] if row["included"]]
    if any(not isinstance(row.get("source"), str) or not row["source"] for row in included):
        raise ValueError("合格开发身份缺少逐行来源证据")
    rows = sorted(({key: row[key] for key in ("sample_id", "label", "source")}
                   for row in included if row["source"] in sources), key=lambda row: row["sample_id"])
    if {row["source"] for row in rows} != set(sources):
        raise ValueError("实际诊断来源不属于合格开发样本")
    binding = {"development_denominator_sha256": audit["denominator_sha256"],
               "sources": sorted(sources), "rows": rows}
    return {"selected_sample_ids": [row["sample_id"] for row in rows], "denominator_sha256": digest(binding),
            "class_denominators": {label: sum(row["label"] == label for row in rows) for label in labels}}


def build_report(metadata, history, rows, labels, config, identity, *, attempts, latency=None, predictions=None):
    """只对全部合格开发验证行评分；原始分母与逐行排除另列，保守分组不代表真实独立性。"""
    validation = metadata["validation"]
    sources = validation.get("per_source") or {}
    development = [row for row in rows if row["split"] == "val"]
    train = [row for row in rows if row["split"] == "train"]
    audit = identity.get("development")
    selected_identity = validate_development_identity(audit)
    if sorted(row["sample_id"] for row in development) != selected_identity["selected_sample_ids"]:
        raise ValueError("报告的合格开发验证行与身份绑定的选入ID不一致")
    label_index = {label: index for index, label in enumerate(labels)}

    def groups(subset):
        return {label: len({row["group"] for row in subset if row["label"] == label}) for label in labels}

    recall, support, f1 = [dict(zip(labels, validation[key])) for key in ("recall", "counts", "f1")]
    if support != selected_identity["class_denominators"]:
        raise ValueError("评分的逐类分母与合格开发选入身份不一致")
    worst = min(labels, key=recall.get)
    focus = config["report"]["recall_label"]
    prefix = config["report"]["source_prefix"]
    village = sorted({row["source"] for row in development if row["source"].startswith(prefix)})
    village_identity = _diagnostic_subset_identity(audit, village, labels) if village else {}
    matrix = sum((np.asarray(sources[source]["confusion_matrix"], dtype=int) for source in village),
                 np.zeros((len(labels), len(labels)), dtype=int))
    if village and dict(zip(labels, map(int, matrix.sum(axis=1)))) != village_identity["class_denominators"]:
        raise ValueError("诊断来源逐类分母与实际选入样本不一致")
    final = attempts[-1]
    configured = config["train"]["input_size"]
    by_id = {item["sample_id"]: item for item in predictions["rows"]}
    if (predictions["labels"] != list(labels) or set(by_id) != {row["sample_id"] for row in development}
            or len(by_id) != len(predictions["rows"])
            or any(by_id[row["sample_id"]]["truth"] != label_index[row["label"]] for row in development)):
        raise ValueError("逐张预测结果与开发行不对应")
    # 已满足资格的开发行再按盲审状态分片；隔离或未满足资格的行没有进入评分。
    reviewed = [row for row in development if row["blind_reviewed"] and row["status"] in TRAINABLE_STATUS]
    rest = [row for row in development if not (row["blind_reviewed"] and row["status"] in TRAINABLE_STATUS)]
    return {
        "schema": "agrivision-controlled-report/2",
        "experiment": config["experiment"],
        "group_counting": {"basis": "group_near", "kind": "conservative_near_duplicate_groups",
                           "independence_status": "unverified", "independent_capture_groups": None},
        "selection": {"split": "dev", "metric": "macro_f1", "score": validation["macro_f1"],
                      "best_epoch": validation["epoch"]},
        "development_set": {
            "scope": "全部合格开发验证行评分；原始和排除分母只作审计，不纳入指标。",
            "images": len(development), "classes": len(labels),
            "original_images": audit["original_rows"], "qualified_images": len(development),
            "excluded_images": audit["excluded_rows"],
            "denominator_sha256": audit["denominator_sha256"],
            "selected_sample_ids": selected_identity["selected_sample_ids"],
            "exclusions": [row for row in audit["rows"] if not row["included"]],
            "conservative_groups": len({row["group"] for row in development}),
            "independent_capture_groups": None,
            "conservative_groups_by_source": {source: len({row["group"] for row in development
                                                          if row["source"] == source}) for source in sorted(sources)},
            "sources": sorted(sources),
            "macro_f1": validation["macro_f1"], "accuracy": validation["accuracy"],
            "per_class": {label: {"support": support[label], "recall": recall[label], "f1": f1[label],
                                  "conservative_groups": groups(development)[label],
                                  "independent_capture_groups": None} for label in labels},
            "per_source": {source: {"images": int(sum(sources[source]["support"])),
                                    # 只计group_near保守近重复组，不推断真实独立采集身份。
                                    "conservative_groups": len({row["group"] for row in development
                                                               if row["source"] == source}),
                                    "independent_capture_groups": None,
                                    "macro_f1": sources[source]["macro_f1"],
                                    "accuracy": sources[source]["accuracy"]} for source in sorted(sources)},
            "subsets": {
                "all_qualified_development_rows": _subset(by_id, labels, development),
                "blind_reviewed_qualified_rows": _subset(by_id, labels, reviewed),
                "other_qualified_rows": _subset(by_id, labels, rest),
                "blind_reviewed_qualified_rule": "blind_reviewed 为 true 的合格开发行",
            },
        },
        "development_predictions": _development_predictions(by_id, development, labels, label_index,
                                                             validation["epoch"]),
        "conservative_groups_per_class": {"train": groups(train), "dev": groups(development)},
        "independent_capture_groups_per_class": {split: dict.fromkeys(labels) for split in ("train", "dev")},
        "focus_class_recall": {"label": focus, "recall": recall[focus], "support": support[focus]},
        "worst_class_recall": {"label": worst, "recall": recall[worst], "support": support[worst]},
        "plantvillage": {
            "present": bool(village), "source_prefix": prefix, "sources": village,
            **village_identity,
            "images": int(matrix.sum()),
            **(training.metrics(matrix) if village else {}),
            **({} if village else {"note": f"开发集中没有以 {prefix} 开头的来源，无法计算 PlantVillage 上的表现"}),
        },
        "cpu_latency": latency,
        "sampling": {key: metadata["sampling"][key] for key in
                     ("sampler", "draws_per_epoch", "expected_class_probability")},
        "sampling_limits": {key: metadata["sampling"]["exposure"][key] for key in (*EXPOSURE_KEYS, "reduced_draws")},
        "class_draws": _class_draws_report(labels, history, metadata["sampling"],
                                           class_draws(labels, train, metadata["sampling"])),
        "training": {
            "configured_input_size": configured,
            "input_size": final["input_size"], "batch_size": final["batch_size"],
            "accumulation_steps": final["accumulation_steps"], "attempts": attempts,
            "epochs_run": len(history),
            "optimizer_updates": sum(epoch["optimizer_updates"] for epoch in history),
        },
        # 因显存不足退到更低分辨率的结果单独列出，不作为配置分辨率的对照。
        "resolution": resolution_results(attempts, configured),
        "identity": identity,
        "scope": "全部合格开发验证行按group_near与训练隔离，用于选型，不是盲测。"
                 "group_near是保守近重复分组，真实独立采集身份尚未证实，独立采集数为null；重复抽取不增加独立性。"
                 "CPU 时延是本机预热后串行推理的成本，不含 HTTP 传输和模型加载，不是云端时延或质量指标。",
    }


def _focus_comparison_scope(report):
    focus = report["focus_class_recall"]
    per_class = report["development_set"]["per_class"][focus["label"]]
    if (type(focus["support"]) is not int or focus["support"] != per_class["support"]
            or focus["recall"] != per_class["recall"]):
        raise ValueError("焦点类别召回或分母与逐类记录不一致")
    return focus["label"]


def _source_comparison_scope(report):
    subset = report["plantvillage"]
    if subset["present"] is not True:
        raise ValueError("报告未包含实际诊断来源子集")
    expected = _diagnostic_subset_identity(report["identity"]["development"], subset["sources"],
                                           sorted(report["development_set"]["per_class"]))
    if (any(subset[key] != value for key, value in expected.items())
            or type(subset["images"]) is not int or subset["images"] != len(expected["selected_sample_ids"])):
        raise ValueError("诊断来源子集的样本ID、分母或摘要与合格开发身份不一致")
    return expected


def compare_with_baseline(report, baseline):
    """先核全体有效分母，再逐指标核范围；局部不可比只省去该项并说明原因。"""
    try:
        identity = lambda value: {key: value["identity"][key] for key in ("dataset_identity", "content_sha256")}
        if (baseline["development_set"]["per_class"].keys() != report["development_set"]["per_class"].keys()
                or identity(baseline) != identity(report)):
            raise ValueError("清单身份或类别不同，不能比较")
        candidate = validate_development_identity(report["identity"].get("development"))
        reference = validate_development_identity(baseline["identity"].get("development"))
        for value, selected in ((report, candidate), (baseline, reference)):
            per_class = value["development_set"]["per_class"]
            reported = {label: item["support"] for label, item in per_class.items()}
            if (any(type(count) is not int or count <= 0 for count in reported.values())
                    or reported != selected["class_denominators"]
                    or value["development_set"]["images"] != len(selected["selected_sample_ids"])):
                raise ValueError("报告逐类分母与有效开发选入身份不一致，不能比较")
        if candidate != reference:
            raise ValueError("有效开发分母或选入样本ID不同，不能比较")
    except (KeyError, TypeError, ValueError) as error:
        detail = f"报告缺少必需字段：{error.args[0]}" if isinstance(error, KeyError) else str(error)
        return {"baseline_experiment": baseline.get("experiment"), "comparable": False,
                "reason": f"报告不可比较：{detail}"}
    pairs = {
        "development_macro_f1": lambda r: r["development_set"]["macro_f1"],
        "worst_class_recall": lambda r: r["worst_class_recall"]["recall"],
    }
    incomparable = {}
    for name, scope, field, metric in (
            ("focus_class_recall", _focus_comparison_scope, "focus_class_recall", "recall"),
            ("plantvillage_macro_f1", _source_comparison_scope, "plantvillage", "macro_f1")):
        try:
            if scope(report) != scope(baseline):
                raise ValueError("指标的实际范围身份不同")
            for value in (report, baseline):
                score = value[field][metric]
                if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("指标数值缺失或无效")
        except (KeyError, TypeError, ValueError) as error:
            detail = f"缺少局部范围证据字段：{error.args[0]}" if isinstance(error, KeyError) else str(error)
            incomparable[name] = f"该指标不可比较：{detail}"
        else:
            pairs[name] = lambda r, field=field, metric=metric: r[field][metric]
    timings = [entry.get("cpu_latency") for entry in (report, baseline)]
    timing_values = [value["p95_ms"] if isinstance(value, dict) and type(value.get("p95_ms")) in (int, float)
                     and math.isfinite(value["p95_ms"]) and value["p95_ms"] >= 0 else None for value in timings]
    if all(value is not None for value in timing_values):
        pairs["cpu_p95_ms"] = lambda r: r["cpu_latency"]["p95_ms"]
    differences = {name: read(report) - read(baseline) for name, read in pairs.items()}
    cpu_difference = differences.get("cpu_p95_ms")
    cpu_direction = ("unmeasured" if cpu_difference is None else
                     "slower" if cpu_difference > 0 else "faster" if cpu_difference < 0 else "unchanged")
    fell_back = [entry["training"]["input_size"] != entry["training"]["configured_input_size"]
                 for entry in (report, baseline)]
    return {"baseline_experiment": baseline["experiment"], "comparable": True, "difference": differences,
            "incomparable_metrics": incomparable,
            # 保留原键以兼容消费者；性能键恒False，不能被any(regressed.values())误否决。
            "regressed": {name: False if name in LOWER_IS_BETTER else value < 0
                          for name, value in differences.items()},
            "regressed_scope": "quality_veto_only; legacy performance keys are false, not a performance direction claim",
            "quality_regressed": {name: value < 0 for name, value in differences.items()
                                  if name not in LOWER_IS_BETTER},
            "performance_changes": {"cpu_p95_ms": {"difference": cpu_difference, "advisory_only": True,
                "direction": cpu_direction, "higher_cost": None if cpu_difference is None else cpu_difference > 0,
                "baseline_p95_ms": timing_values[1], "candidate_p95_ms": timing_values[0]}},
            "trained_input_sizes": {"baseline": baseline["training"]["input_size"],
                                    "candidate": report["training"]["input_size"]},
            "configured_resolution_comparison": not any(fell_back),
            "scope": "差值为本次运行减去基线。质量指标为负是回退；CPU差值仅性能附注，慢或缺测不否决质量。"
                     "焦点类别或实际诊断来源子集缺少相同范围证据时，只省去对应指标，原因列在incomparable_metrics。"
                     "有一方因显存不足退到了更低的分辨率时，这组差值不是配置分辨率的对照，须单独列出。"}


def run(config_path, output, *, root=ROOT, baseline=None, execute=False, line=None):
    """前置检查通过后训练并输出报告；execute 为假时只返回开跑前的计划（含准入状态，不拒绝未签发）。"""
    checked = inspect(config_path, root=root, line=line)
    if not execute:
        # 只做前置检查时，实验目录是否可用也只报告，不拒绝。
        try:
            check_output_is_new(output, checked["root"], checked["config"]["output_root"])
            checked["plan"]["output"] = {"path": str(Path(output).resolve()), "problem": None}
        except ExperimentRejected as error:
            checked["plan"]["output"] = {"path": str(Path(output).resolve()), "problem": str(error)}
        return checked["plan"]
    require_verified_sources(checked)
    require_compatible_weights(checked)
    require_development(checked)
    check_output_is_new(output, checked["root"], checked["config"]["output_root"])
    admission = checked["plan"]["admission"]
    if not admission["admitted"]:
        raise ExperimentRejected(f"清单未获准训练：{admission['reason']}")
    config, verified, output, line = checked["config"], checked["verified"], Path(output).resolve(), checked["line"]
    code = checked["plan"]["identity"]["code_sha256"]
    # 只读核对期间源码可能有改动：创建目录前再按已加载的模块核对一次执行身份。
    if source_hashes(checked["root"]) != code:
        raise ExperimentRejected("前置检查期间源码发生了变化，请重新运行")
    output.mkdir(parents=True, exist_ok=False)
    run_record = {"experiment": config["experiment"], "identity": checked["plan"]["identity"],
                  "admission": admission, "status": "running",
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
    write_source_snapshot(output / "source.zip", checked["root"], code)
    try:
        metadata = train_attempts(checked, output, run_record["attempts"])
        # 训练结束后再核对一次：执行期间的源码必须仍是准入记录覆盖的那一份。
        if source_hashes(checked["root"]) != code:
            raise ExperimentRejected("训练期间源码发生了变化，本次结果不能记为已核验源码的结果")
        run_record["bundle"] = run_record["attempts"][-1]["bundle"]
        bundle = output / run_record["bundle"]
        mark_bundle(bundle, line)
        if not (bundle / PREDICTIONS_FILE).is_file():
            raise ExperimentRejected("共享训练器没有写出逐张开发集预测结果，无法分开报告开发集的各个子集")
        predictions = _load(bundle / PREDICTIONS_FILE)
        latency = (measure_latency(checked, bundle, output / "manifest.csv")
                   if config["report"].get("cpu_latency") is not None else None)
        report = build_report(metadata, _load(bundle / "training.json"), verified["rows"], labels, config,
                              {"experiment": config["experiment"], "config_sha256": checked["config_sha256"],
                               "admission_line": line, "usage_restriction": checked["plan"]["usage_restriction"],
                               "dataset_identity": verified["identity"],
                               "content_sha256": verified["binding"]["content_sha256"],
                               "development": checked["execution"]["development"],
                               "code_sha256": code},
                              attempts=run_record["attempts"], latency=latency,
                              predictions=predictions)
        if "development_predictions" in report:
            _write(output / "development-predictions.json", report.pop("development_predictions"))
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


def mark_bundle(bundle, line):
    """在模型包的元数据里写明准入线；研究线的产物明确标注仅限研究用途。"""
    path = Path(bundle) / "metadata.json"
    metadata = _load(path)
    metadata["admission_line"] = line
    metadata["usage_restriction"] = RESEARCH_ONLY_NOTICE if line == RESEARCH else "发布候选，未经质量验收不得发布"
    _write(path, metadata)


def parser():
    result = argparse.ArgumentParser(description="Run a configured controlled classification experiment")
    result.add_argument("--config", type=Path, required=True, help="Experiment configuration under configs/experiments")
    result.add_argument("--output", type=Path, required=True,
                        help="New experiment directory under the configured output_root; an existing name is refused")
    result.add_argument("--execute", action="store_true",
                        help="Train and report; without it only the read-only checks, the class draws per epoch "
                             "and the admission status are printed")
    result.add_argument("--baseline", type=Path, help="report.json of the baseline run to compare against")
    result.add_argument("--line", choices=LINES,
                        help="Admission line of this run: research or production_candidate; defaults to the config's line")
    return result


def main(argv=None, *, root=None):
    root = ROOT if root is None else root
    arguments = parser().parse_args(argv)
    try:
        report = run(arguments.config, arguments.output, root=root, baseline=arguments.baseline,
                     execute=arguments.execute, line=arguments.line)
    except (PermissionError, ValueError, OSError) as error:
        raise SystemExit(f"拒绝运行：{error}") from None
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
