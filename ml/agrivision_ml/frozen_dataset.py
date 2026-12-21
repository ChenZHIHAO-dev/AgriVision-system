"""冻结清单的训练准入核对。

清单目录里哪个文件表示“已冻结”和“允许训练”、方法审批如何引用，只出现在本文件的常量和一个校验函数里：
缺少任何一项都拒绝，不回退到别的清单，也不改动清单目录。
"""
import hashlib
import json
from pathlib import Path
import re

# 清单目录里必须存在的文件；冻结记录必须列出它们。
REQUIRED_FILES = ("manifest.jsonl", "splits.json", "stats.json", "provenance.json")
# 冻结记录：清单目录下的 freeze.json，列出清单目录内各文件的哈希，并记录冻结状态、是否允许训练和方法审批。
FREEZE_RECORD = "freeze.json"
FREEZE_FILES_FIELD = "files_sha256"
FROZEN_FIELD = "frozen"
TRAINING_ALLOWED_FIELD = "training_allowed"
METHOD_APPROVAL_FIELD = "method_approval"
# provenance.json 里的两个字段：是否允许训练，以及清单身份。
ADMISSION_FIELD = "training_admission"
IDENTITY_FIELD = "identity"
# 清单每一行里训练需要的字段：键是训练器使用的名称，值是清单里的字段名。path 相对于仓库根目录。
# group 取查重合并后的组 group_near，同一组的图片不跨划分；group_declared 和 collection_group 不作为训练的组。
# 用途看 usage 字段；split 字段记录的是原来的划分，不用来筛选。
ROW_FIELDS = {"path": "path", "label": "label", "group": "group_near", "sha256": "sha256",
              "source": "source_version", "split": "usage"}
# 清单用途到训练器划分的对应；reference 用途的行只核对用途本身，不读取内容。
PURPOSES = {"train": "train", "dev": "val"}
OTHER_PURPOSES = ("reference",)

HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class ManifestRejected(PermissionError):
    """清单不满足训练准入；消息说明是哪一项不满足以及原因。"""


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ManifestRejected(f"{name} 必须是非空且首尾无空白的字符串")
    return value


def _inside(root, relative, name):
    """仓库内的相对路径；不接受绝对路径或越出仓库的路径。"""
    _text(relative, name)
    candidate = Path(relative)
    resolved = (root / candidate).resolve()
    if candidate.is_absolute() or not resolved.is_relative_to(root):
        raise ManifestRejected(f"{name} 必须是仓库内的相对路径：{relative}")
    return resolved


def _admission_rows(directory, data_root, labels):
    """把清单里的 train 和 dev 行整理成训练器使用的行；标签集合必须与配置一致。"""
    names = {key: ROW_FIELDS[key] for key in ROW_FIELDS}
    rows, seen = [], {}
    with (directory / "manifest.jsonl").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except ValueError as error:
                raise ManifestRejected(f"manifest.jsonl 第 {number} 行不是合法的 JSON：{error}") from None
            if not isinstance(record, dict):
                raise ManifestRejected(f"manifest.jsonl 第 {number} 行不是对象")
            if names["split"] not in record:
                raise ManifestRejected(f"manifest.jsonl 第 {number} 行缺少 {names['split']} 字段")
            purpose = record[names["split"]]
            if purpose in OTHER_PURPOSES:
                continue  # reference 用途的行不参与训练与选型，不读取其他字段。
            if purpose not in PURPOSES:
                raise ManifestRejected(f"manifest.jsonl 第 {number} 行的用途无法识别：{purpose!r}")
            row = {"split": PURPOSES[purpose]}
            for key in ("label", "group", "sha256", "source"):
                if names[key] not in record:
                    raise ManifestRejected(f"manifest.jsonl 第 {number} 行缺少 {names[key]} 字段")
                row[key] = _text(record[names[key]], f"第 {number} 行的 {names[key]}")
            if not HEX64.match(row["sha256"]):
                raise ManifestRejected(f"manifest.jsonl 第 {number} 行的 {names['sha256']} 不是小写的 SHA256")
            if row["label"] not in labels:
                raise ManifestRejected(f"manifest.jsonl 第 {number} 行的标签不在实验配置内：{row['label']}")
            relative = record.get(names["path"])
            _inside(data_root, relative, f"第 {number} 行的 {names['path']}")
            row["path"] = relative
            for key in ("group", "sha256"):
                if (key, row[key]) in seen and seen[key, row[key]] != row["split"]:
                    raise ManifestRejected(f"{key} 同时出现在训练和开发划分中：{row[key]}")
                seen[key, row[key]] = row["split"]
            rows.append(row)
    for split in PURPOSES.values():
        if {row["label"] for row in rows if row["split"] == split} != set(labels):
            raise ManifestRejected(f"{split} 划分的标签集合与实验配置不一致")
    return rows


def verify_frozen_manifest(directory, *, version, approval_identity, root, data_root, labels):
    """核对清单已冻结、允许训练、内容与身份一致，返回训练与开发行及数据集身份。

    任何一项不满足都抛出 ManifestRejected。先核对冻结记录和 provenance 的格式与哈希，
    再判断是否允许训练，最后核对方法审批，所以拒绝原因能区分格式问题和训练未获准。
    approval_identity 是返回本次运行身份的函数，清单记录的方法审批必须覆盖它；
    内容哈希由本函数计算后并入身份。
    """
    directory, root, data_root = Path(directory), Path(root).resolve(), Path(data_root).resolve()
    if not directory.is_dir():
        raise ManifestRejected(f"清单目录不存在：{directory}。本入口不回退到其他清单")
    if directory.name != version:
        raise ManifestRejected(f"清单目录名 {directory.name} 与配置的版本 {version} 不一致")
    for name in (*REQUIRED_FILES, FREEZE_RECORD):
        if not (directory / name).is_file():
            raise ManifestRejected(f"清单目录缺少 {name}；没有它就无法确认清单已冻结并允许训练")

    def load(name):
        try:
            value = json.loads((directory / name).read_text(encoding="utf-8-sig"))
        except ValueError as error:
            raise ManifestRejected(f"{name} 不是合法的 JSON：{error}") from None
        if not isinstance(value, dict):
            raise ManifestRejected(f"{name} 必须是 JSON 对象")
        return value

    # 冻结记录以它列出的文件为准，逐一核对哈希；四个必需文件必须列出。
    record = load(FREEZE_RECORD)
    frozen = record.get(FREEZE_FILES_FIELD)
    if not isinstance(frozen, dict) or not set(REQUIRED_FILES) <= set(frozen):
        raise ManifestRejected(
            f"{FREEZE_RECORD} 的 {FREEZE_FILES_FIELD} 必须列出 {', '.join(REQUIRED_FILES)}")
    hashes = {}
    for name, expected in sorted(frozen.items()):
        if (Path(name).name != name or name in (".", "..", FREEZE_RECORD)
                or not isinstance(expected, str) or not HEX64.match(expected)):
            raise ManifestRejected(
                f"{FREEZE_RECORD} 中 {name!r} 的条目无效：须是清单目录内的文件名和小写的 SHA256")
        if not (directory / name).is_file():
            raise ManifestRejected(f"{FREEZE_RECORD} 列出的文件不存在：{name}")
        hashes[name] = file_sha256(directory / name)
        if hashes[name] != expected:
            raise ManifestRejected(f"{name} 的内容与冻结记录的哈希不一致")
    if record.get("version") != version:
        raise ManifestRejected(f"{FREEZE_RECORD} 记录的版本与配置的 {version} 不一致")

    provenance = load("provenance.json")
    dataset_identity = provenance.get(IDENTITY_FIELD)
    if not isinstance(dataset_identity, str) or not dataset_identity.strip():
        raise ManifestRejected(f"provenance.json 的 {IDENTITY_FIELD} 必须是非空字符串")
    inputs = provenance.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise ManifestRejected("provenance.json 的 inputs 必须是非空列表")
    for entry in inputs:
        if not isinstance(entry, dict):
            raise ManifestRejected("provenance.json 的 inputs 每一项必须是对象")
        _text(entry.get("role"), "inputs 的 role")
        path = _inside(root, entry.get("path"), "inputs 的 path")
        expected = entry.get("sha256")
        if not isinstance(expected, str) or not HEX64.match(expected):
            raise ManifestRejected(f"inputs 中 {entry.get('path')!r} 的 sha256 不是小写的 SHA256")
        if not path.is_file() or file_sha256(path) != expected:
            raise ManifestRejected(f"清单的输入文件与 provenance.json 记录的哈希不一致：{entry.get('path')}")

    # 格式和内容都没有问题之后，才判断这份清单是否允许训练。
    if record.get(FROZEN_FIELD) is not True:
        raise ManifestRejected(f"{FREEZE_RECORD} 没有把 {FROZEN_FIELD} 标为 true，清单未冻结")
    if record.get(TRAINING_ALLOWED_FIELD) is not True:
        raise ManifestRejected(f"{FREEZE_RECORD} 没有把 {TRAINING_ALLOWED_FIELD} 标为 true，清单未允许训练")
    if provenance.get(ADMISSION_FIELD) is not True:
        raise ManifestRejected(f"provenance.json 的 {ADMISSION_FIELD} 不是 true，清单未允许训练")

    identity = {**approval_identity(), "dataset_identity": dataset_identity, "content_sha256": hashes}
    approval = record.get(METHOD_APPROVAL_FIELD)
    if not isinstance(approval, dict):
        raise ManifestRejected(f"{FREEZE_RECORD} 没有记录方法审批（{METHOD_APPROVAL_FIELD}），清单未获准训练")
    from .teacher_features import require_approval

    try:
        # 审核者是否有效由共用的审核 helper 判断，这里不另列审核者名单。
        require_approval(approval, identity)
    except PermissionError:
        raise ManifestRejected("清单记录的方法审批与本次运行的身份不一致，或不是有效的批准") from None
    return {"version": version, "path": directory, "identity": dataset_identity,
            "approval_identity": identity, "files_sha256": hashes,
            "inputs": inputs, "rows": _admission_rows(directory, data_root, labels)}
