"""冻结清单的正式训练准入：导出待签发的身份、签发准入记录、核对准入记录。

构建脚本只冻结版本，不准入训练。准入分三步，都不改写已冻结的文件：

1. export：只读。核对清单内容之后输出“待签发身份”：清单绑定（构建身份、冻结记录列出的各文件和
   冻结记录本身的内容哈希），以及每个实验的执行身份（配置哈希、初始化权重、实际执行的源码哈希）
   和每轮各类别的计划抽取次数、占比与短缺。导出文件写在清单目录之外。
2. sign：独立审核者审阅导出文件后写一份签发凭据（决定、审核者标识、条件是否满足、导出的 identity）。
   这一步先核对导出内容仍与磁盘上的清单、配置和源码一致，再向清单目录的 admission.jsonl 追加一条记录。
   记录只追加，全部签发历史都保留；冻结记录和 provenance 里的禁止标记原样不动。
3. 训练入口运行时核对：清单绑定和执行身份都与本次运行相同、且决定为批准的记录存在，才允许执行。
   签发之后源码、配置、初始化权重或清单内容有任何变化，旧记录就不再覆盖，需要重新导出和签发。

用法（仓库根目录）：
    python -m ml.agrivision_ml.dataset_admission export --config configs/experiments/maize-c0-clean-baseline.json --out docs/local/<文件>.json
    python -m ml.agrivision_ml.dataset_admission sign --export docs/local/<文件>.json --receipt docs/local/<签发凭据>.json
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .frozen_dataset import ADMISSION_RECORD, ManifestRejected
from .source_rights import LINES, LINE_NAMES
from .teacher_features import require_approval

ROOT = Path(__file__).resolve().parents[2]
EXPORT_SCHEMA = "agrivision-training-admission-export/1"
RECORD_SCHEMA = "agrivision-training-admission-record/1"
AWAITING = "awaiting_signature"
# 执行身份的字段：与 controlled_experiment.approval_identity 的键一致。准入线、来源使用权和
# 初始化权重的来源都在其中，任何一项变化后旧记录都不再覆盖。
EXECUTION_KEYS = ("experiment", "config_sha256", "dataset", "inputs", "code_sha256", "line", "source_rights", "development")
# 清单绑定的字段：导出、准入记录和入口核对三者都比较这三项。
BINDING_KEYS = ("version", "dataset_identity", "content_sha256")


class AdmissionRefused(PermissionError):
    """导出或签发不满足要求；消息说明是哪一项以及原因。"""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _load(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise AdmissionRefused(f"{Path(path).name} 不是合法的 JSON：{error}") from None
    if not isinstance(value, dict):
        raise AdmissionRefused(f"{Path(path).name} 必须是 JSON 对象")
    return value


def execution_identity(value):
    """取出执行身份；缺少任何一项（例如旧格式的导出或记录）都拒绝，不补默认值。"""
    if not isinstance(value, dict) or any(key not in value for key in EXECUTION_KEYS):
        raise AdmissionRefused("执行身份不完整，缺少 " + "、".join(key for key in EXECUTION_KEYS
                                                                if not isinstance(value, dict) or key not in value))
    return {key: value[key] for key in EXECUTION_KEYS}


def require_verified_sources(checked):
    """所涉及来源的使用权没有全部核实之前，不能导出待签发的身份，也不能签发。"""
    rights = checked["plan"]["source_rights"]
    if not rights["ok"]:
        from .source_rights import describe

        raise AdmissionRefused(f"来源的使用权未核实，{LINE_NAMES[checked['line']]}不能导出或签发训练准入："
                               + describe(rights["problems"]))
    refusal = checked["plan"]["upstream"]["pretrained"]["refusal"]
    if refusal:
        raise AdmissionRefused(refusal)
    from .development_eligibility import require_development

    require_development(checked)


def binding(document):
    """导出文件里的清单绑定。"""
    dataset = document.get("dataset")
    if not isinstance(dataset, dict) or any(key not in dataset for key in BINDING_KEYS):
        raise AdmissionRefused("导出文件的 dataset 缺少清单绑定（version、dataset_identity、content_sha256）")
    return {key: dataset[key] for key in BINDING_KEYS}


def export_identity(document):
    """签发凭据和准入记录必须覆盖的身份：清单绑定加上每个实验的执行身份。"""
    if document.get("schema") != EXPORT_SCHEMA or document.get("kind") != AWAITING:
        raise AdmissionRefused("不是待签发的导出文件")
    experiments = document.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise AdmissionRefused("导出文件的 experiments 必须是非空列表")
    for entry in experiments:
        if not isinstance(entry, dict) or any(key not in entry for key in EXECUTION_KEYS):
            raise AdmissionRefused("导出文件的实验条目缺少执行身份字段")
    identity = {"dataset": binding(document), "experiments": [execution_identity(entry) for entry in experiments]}
    if document.get("identity") not in (None, identity):
        raise AdmissionRefused("导出文件的 identity 与它的内容不一致")
    return identity


def export(config_paths, *, root=ROOT, line=None):
    """只读导出：返回待签发的身份文件。不创建目录，不使用显卡，不写入清单目录。

    准入线取 line，没有给出时取各配置里的 line；导出的身份绑定这条准入线。
    """
    from .controlled_experiment import inspect

    root = Path(root).resolve()
    checked = [inspect(Path(path), root=root, line=line) for path in config_paths]
    for item in checked:
        require_verified_sources(item)
    first = checked[0]
    dataset = {**first["config"]["dataset"], **first["verified"]["binding"]}
    for other in checked[1:]:
        if other["verified"]["binding"] != first["verified"]["binding"]:
            raise AdmissionRefused("一份导出里的实验必须使用同一个清单版本")
    document = {
        "schema": EXPORT_SCHEMA, "kind": AWAITING, "exported_at_utc": _now(), "dataset": dataset,
        "experiments": [{
            **execution_identity(item["execution"]), "config_path": item["config_path"].relative_to(root).as_posix(),
            "plan": {key: item["plan"][key] for key in (
                "class_draws", "train_images", "development_images", "attempts", "effective_batch",
                "optimizer_updates_per_epoch", "training_support")},
        } for item in checked],
        "note": "待独立审核者签发。签发凭据须包含 decision（approved 或 conditionally_approved）、审核者标识 reviewer、"
                "conditions_satisfied 为 true，以及与本文件 identity 完全相同的 identity。",
    }
    document["identity"] = export_identity(document)
    return document


def read_records(directory):
    """读取并核对准入记录文件；任何一条记录残缺都会拒绝，不做跳过。"""
    path = Path(directory) / ADMISSION_RECORD
    if not path.is_file():
        return []
    records = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as error:
                raise ManifestRejected(f"{ADMISSION_RECORD} 第 {number} 条不是合法的 JSON：{error}") from None
            if not isinstance(record, dict) or record.get("schema") != RECORD_SCHEMA \
                    or not isinstance(record.get("export"), dict) or not isinstance(record.get("approval"), dict):
                raise ManifestRejected(f"{ADMISSION_RECORD} 第 {number} 条记录不完整")
            records.append(record)
    return records


def sign(export_path, receipt_path, *, root=ROOT):
    """核对导出文件仍与磁盘一致、签发凭据覆盖它的身份，然后追加一条准入记录。"""
    root = Path(root).resolve()
    document = _load(export_path)
    identity = export_identity(document)
    receipt = _load(receipt_path)
    try:
        require_approval(receipt, identity)
    except PermissionError:
        raise AdmissionRefused("签发凭据无效：决定不是批准、审核者标识不在接受的列表内、条件未满足，"
                               "或 identity 与导出文件不一致") from None
    from .controlled_experiment import inspect

    dataset = None
    for entry in document["experiments"]:
        current = inspect(root / entry["config_path"], root=root, line=entry.get("line"))
        require_verified_sources(current)
        if execution_identity(current["execution"]) != execution_identity(entry) \
                or current["verified"]["binding"] != binding(document):
            raise AdmissionRefused("导出之后清单、配置、初始化权重或源码发生了变化，请重新导出后再签发")
        # 记录写进这次实际核对过的清单目录。清单路径不在签发身份里，所以另外要求它与导出文件里写的一致，
        # 改写导出文件里的路径不能把记录写到别的版本目录。
        inspected = current["verified"]["path"].resolve()
        if inspected != (root / document["dataset"]["path"]).resolve():
            raise AdmissionRefused("导出文件里的清单路径与实际核对过的清单目录不一致，拒绝签发")
        dataset = inspected
    record = {"schema": RECORD_SCHEMA, "recorded_at_utc": _now(), "export": document, "approval": receipt}
    with (dataset / ADMISSION_RECORD).open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return record


def admission_status(directory, binding_, execution):
    """判断清单绑定与执行身份是否被一条有效记录覆盖；返回结论和依据。

    文件里任何一条记录不是有效批准都拒绝（记录冲突时暂停，不挑选其中一条放行）。
    """
    records = read_records(directory)
    if not records:
        return {"admitted": False, "records": 0, "record": None, "approval": None,
                "reason": f"清单目录没有训练准入记录 {ADMISSION_RECORD}，训练未获独立审核者签发"}
    for number, record in enumerate(records, 1):
        try:
            require_approval(record["approval"], export_identity(record["export"]))
        except PermissionError:
            decision = record["approval"].get("decision")
            raise ManifestRejected(
                f"{ADMISSION_RECORD} 第 {number} 条记录不是有效的批准（决定 {decision!r}），暂停") from None
    expected, wanted = {key: binding_[key] for key in BINDING_KEYS}, execution_identity(execution)
    for number, record in enumerate(records, 1):
        document = record["export"]
        if binding(document) == expected and any(execution_identity(entry) == wanted for entry in document["experiments"]):
            approval = record["approval"]
            return {"admitted": True, "records": len(records), "record": number, "reason": None, "approval": {
                "reviewer": approval.get("reviewer"), "decision": approval.get("decision"),
                "conditions_satisfied": approval.get("conditions_satisfied"),
                "conditions": approval.get("conditions"), "recorded_at_utc": record.get("recorded_at_utc")}}
    return {"admitted": False, "records": len(records), "record": None, "approval": None,
            "reason": "准入记录不覆盖本次运行的身份：没有为这个实验签发，或签发之后源码、配置、"
                      "初始化权重或清单内容发生了变化，需要重新导出和签发"}


def main(argv=None, *, root=None):
    root = ROOT if root is None else root
    parser = argparse.ArgumentParser(description="Export, sign and verify the training admission of a frozen manifest")
    commands = parser.add_subparsers(dest="command", required=True)
    outgoing = commands.add_parser("export", help="read-only: print the identity that awaits an independent signature")
    outgoing.add_argument("--config", type=Path, action="append", required=True,
                          help="experiment configuration; repeat to sign several experiments against one manifest")
    outgoing.add_argument("--out", type=Path, help="write the export here; must be outside the dataset directory")
    outgoing.add_argument("--line", choices=LINES,
                          help="admission line to sign for: research or production_candidate; defaults to each config's line")
    incoming = commands.add_parser("sign", help="append an admission record after checking the signature")
    incoming.add_argument("--export", type=Path, required=True)
    incoming.add_argument("--receipt", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "export":
            document = export([root / name for name in arguments.config], root=root, line=arguments.line)
            if arguments.out is not None:
                target = (root / arguments.out).resolve()
                if target.is_relative_to((root / document["dataset"]["path"]).resolve()):
                    raise AdmissionRefused("导出文件不能写进清单目录")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            result = document
        else:
            result = sign(root / arguments.export, root / arguments.receipt, root=root)
    except (PermissionError, ValueError, OSError) as error:
        raise SystemExit(f"拒绝：{error}") from None
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    main()
