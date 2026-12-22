"""冻结清单的内容核对与训练准入记录的读取。

清单目录里哪个文件表示“已冻结”、训练准入如何记录，只出现在本文件的常量和校验函数里：
缺少任何一项都拒绝，不回退到别的清单，也不改动清单目录。

构建脚本写出的版本只表示“已冻结”：``freeze.json`` 的 ``training_allowed`` 固定为 false，
``method_approval`` 为空，构建本身不准入训练。训练准入是独立的一步：独立审核者对导出的
待签发身份签发后，``admission.jsonl`` 追加一条准入记录（见 dataset_admission.py）。
入口先核对冻结记录与内容，再核对覆盖本次运行身份的准入记录；两者缺一都拒绝。
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

# 清单目录里必须存在的文件；冻结记录必须列出它们。
REQUIRED_FILES = ("manifest.jsonl", "splits.json", "stats.json", "provenance.json", "rescan.json")
# 冻结记录：清单目录下的 freeze.json，列出清单目录内各文件的哈希，并记录冻结状态、是否允许训练和方法审批。
FREEZE_RECORD = "freeze.json"
FREEZE_FILES_FIELD = "files_sha256"
FROZEN_FIELD = "frozen"
TRAINING_ALLOWED_FIELD = "training_allowed"
METHOD_APPROVAL_FIELD = "method_approval"
# 构建脚本写出的两个禁止标记：冻结记录和 provenance 都不准入训练。
ADMISSION_RECORD = "admission.jsonl"
ADMISSION_FIELD = "training_admission"
DIAGNOSTIC_FIELD = "diagnostic"
IDENTITY_FIELD = "identity"
DATASET_FIELD = "dataset"
# splits.json 与 rescan.json 里必须为零的检查项；rescan.json 另按用途核对行数和被扣留的训练侧图片。
RESCAN_CHECKS = ("train_hits_protected_images", "train_internal_near_pairs_outside_one_group",
                 "original_capture_groups_split_among_training_rows", "train_dev_group_crossings",
                 "excluded_or_quarantined_rows_in_train")
# 清单每一行里训练需要的字段：键是训练器使用的名称，值是清单里的字段名。path 相对于仓库根目录。
# group 取查重合并后的组 group_near，同一组的图片不跨划分；group_declared 和 collection_group 不作为训练的组。
# 用途看 usage 字段；split 字段记录的是原来的划分，不用来筛选。
ROW_FIELDS = {"path": "path", "label": "label", "group": "group_near", "sha256": "sha256",
              "source": "source_version", "split": "usage", "sample_id": "sample_id",
              "archive": "archive", "member": "member", "crop_box": "crop_box",
              "status": "status", "blind_reviewed": "blind_reviewed"}
UNKNOWN = "unknown"
# 清单用途到训练器划分的对应；reference 用途的行只核对用途本身，不读取内容。
PURPOSES = {"train": "train", "dev": "val"}
OTHER_PURPOSES = ("reference",)
# 可训练的行必须同时满足：审核状态是这两种之一、trainable 为 true、每一项可训练检查都通过。
TRAINABLE_STATUS = ("accepted_proxy", "verified")
TRAINABLE_FIELD = "trainable"
TRAINABLE_CHECKS_FIELD = "trainable_checks"
ORIGINAL_FIELDS = ("source_path", "source_sha256", "source_group", "source_url", "archive_sha256", "parent_image_id")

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
    """根目录内的相对路径；不接受绝对路径或越出该根目录的路径。"""
    _text(relative, name)
    candidate = Path(relative)
    resolved = (root / candidate).resolve()
    if candidate.is_absolute() or not resolved.is_relative_to(root):
        raise ManifestRejected(f"{name} 必须位于 {root} 之内：{relative}")
    return resolved


def _source_location(record, number, data_root, row):
    """归档、成员路径和裁剪框：三者要么都未声明，要么一起声明并与 path 一致。

    读图时由 ImageSourceReader 按 archive 和 member 从归档成员读取，再按裁剪框裁剪。只保留 path 会丢掉这些信息，
    读图就会失败或者退回到未经审核的整张原图。
    """
    archive, member, crop = (record.get(ROW_FIELDS[key]) for key in ("archive", "member", "crop_box"))
    archive = UNKNOWN if archive in (None, "") else archive
    member = UNKNOWN if member in (None, "") else member
    crop = UNKNOWN if crop in (None, "") else crop
    if archive == UNKNOWN and member == UNKNOWN and crop == UNKNOWN:
        if "!" in row["path"]:
            raise ManifestRejected(f"manifest.jsonl 第 {number} 行的 path 指向归档成员，但没有记录归档和成员路径")
        row.update(archive="", member="", crop_box="")
        return
    if archive == UNKNOWN or member == UNKNOWN:
        raise ManifestRejected(f"manifest.jsonl 第 {number} 行须同时记录归档和成员路径")
    if (isinstance(member, str) and ("\\" in member or ":" in member or "\x00" in member
                                     or PurePosixPath(member).is_absolute() or ".." in PurePosixPath(member).parts)):
        raise ManifestRejected(f"manifest.jsonl 第 {number} 行的成员路径不安全：{member!r}")
    resolved = _inside(data_root, archive, f"第 {number} 行的 archive")
    # path 可以是 ``<archive>!/<member>`` 的写法（读图仍以 archive 和 member 为准），用了这种写法就必须与两者一致。
    if "!/" in row["path"] and row["path"] != f"{archive}!/{member}":
        raise ManifestRejected(f"manifest.jsonl 第 {number} 行的 path 与 archive、member 不一致：{row['path']}")
    if not resolved.is_file():
        raise ManifestRejected(f"manifest.jsonl 第 {number} 行的归档不存在：{archive}")
    if crop != UNKNOWN:
        try:
            box = json.loads(crop) if isinstance(crop, str) else crop
        except ValueError:
            box = None
        if (not isinstance(box, list) or len(box) != 4
                or any(isinstance(value, bool) or not isinstance(value, int) for value in box)
                or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])):
            raise ManifestRejected(f"manifest.jsonl 第 {number} 行的 crop_box 须是 [left, top, right, bottom] 整数：{crop!r}")
        crop = json.dumps(box, separators=(",", ":")) if not isinstance(crop, str) else crop
    # 裁剪框是否落在图片范围内由读图时的 ImageSourceReader 按实际尺寸核对。
    row.update(archive=archive, member=member, crop_box="" if crop == UNKNOWN else crop)


def _original_metadata_fields(record, provenance):
    fields = {key: record[key] for key in ORIGINAL_FIELDS if key in record}
    if any(record.get(key) not in (None, "", "unknown") for key in ("source_path", "source_sha256")):
        # Missing/unknown original roots stay unknown. Never substitute the working-image root.
        fields["source_root"] = provenance.get("source_root")
    return fields


def read_original_metadata(directory, *, root):
    """Read real CLI outputs for identity auditing, including diagnostic outputs, never admission.

    Uses the same original-field extraction as the production row parser. Keeps declared roots
    and original literals; no images, archives, writes, signatures or synthetic freeze records.
    Call source_rights.original_sample then verify_source_identity to check original bindings.
    A diagnostic artifact still must fail verify_frozen_manifest, even if its bindings are valid.
    """
    directory, root = Path(directory).resolve(), Path(root).resolve()
    if not directory.is_relative_to(root):
        raise ManifestRejected("原件元数据目录不在声明根内")
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8-sig"))
    if not isinstance(provenance, dict):
        raise ManifestRejected("provenance.json 必须是对象")
    rows = []
    for line in (directory / "manifest.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ManifestRejected("原件元数据行必须是对象")
        row = {"source": record.get(ROW_FIELDS["source"]), "path": record.get("path"), "sha256": record.get("sha256"),
               "usage": record.get("usage"), "status": record.get("status"), "sample_id": record.get("sample_id"),
               "diagnostic": record.get("diagnostic"), "working_root": provenance.get("data_root"),
               **{key: record[key] for key in ("archive", "member", "crop_box") if key in record},
               **_original_metadata_fields(record, provenance)}
        rows.append(row)
    return {"metadata_only": True, "admitted": False, "rows": rows,
            "data_root": provenance.get("data_root"), "source_root": provenance.get("source_root"),
            "diagnostic": provenance.get("diagnostic"),
            "manifest_sha256": file_sha256(directory / "manifest.jsonl"),
            "provenance_sha256": file_sha256(directory / "provenance.json")}


def _admission_rows(directory, data_root, labels, *, provenance=None):
    """把清单里的 train 和 dev 行整理成训练器使用的行；标签集合必须与配置一致。

    用途为 train 的行必须确实可训练：审核状态是通过的两种之一、trainable 为 true、每项可训练检查都通过。
    """
    names = {key: ROW_FIELDS[key] for key in ROW_FIELDS}
    rows, seen, trainable = [], {}, {split: set() for split in PURPOSES.values()}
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
            if record.get(DIAGNOSTIC_FIELD, False) is not False:
                raise ManifestRejected(f"manifest.jsonl 第 {number} 行带有诊断标记，诊断副本不可训练")
            row = {"split": PURPOSES[purpose]}
            for key in ("label", "group", "sha256", "source", "sample_id"):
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
            _source_location(record, number, data_root, row)
            status = record.get(names["status"])
            if not isinstance(status, str) or not status.strip():
                raise ManifestRejected(f"manifest.jsonl 第 {number} 行的 {names['status']} 缺失")
            row["status"] = status
            reviewed = record.get(names["blind_reviewed"])
            if not isinstance(reviewed, bool):
                raise ManifestRejected(f"manifest.jsonl 第 {number} 行的 {names['blind_reviewed']} 必须是布尔值")
            row["blind_reviewed"] = reviewed
            row["qualification"] = {key: record.get(key) for key in (
                "trainable_checks", "votes_oppose", "label_evidence_level", "review_ref",
                "exposure_history", "exposure_flags")}
            row.update(_original_metadata_fields(record, provenance or {}))
            if row["split"] == "train":
                checks = record.get(TRAINABLE_CHECKS_FIELD)
                if (status not in TRAINABLE_STATUS or record.get(TRAINABLE_FIELD) is not True
                        or not isinstance(checks, dict) or not checks
                        or any(value is not True for value in checks.values())):
                    raise ManifestRejected(
                        f"manifest.jsonl 第 {number} 行的用途是 train，但不可训练（审核状态 {status!r}、"
                        f"trainable {record.get(TRAINABLE_FIELD)!r}、可训练检查 {checks!r}）")
                trainable["train"].add(row["sample_id"])
            else:
                trainable["val"].add(row["sample_id"])
            for key in ("group", "sha256", "sample_id"):
                if (key, row[key]) in seen and seen[key, row[key]] != row["split"]:
                    raise ManifestRejected(f"{key} 同时出现在训练和开发划分中：{row[key]}")
                seen[key, row[key]] = row["split"]
            rows.append(row)
    for split in PURPOSES.values():
        if {row["label"] for row in rows if row["split"] == split} != set(labels):
            raise ManifestRejected(f"{split} 划分的标签集合与实验配置不一致")
    return rows, trainable


def _check_splits_and_rescan(directory, provenance, trainable):
    """splits.json 按用途列出样本，rescan.json 记录查重复扫；两者须与清单行一致且没有未解决的命中。"""
    try:
        splits = json.loads((directory / "splits.json").read_text(encoding="utf-8-sig"))
        rescan = json.loads((directory / "rescan.json").read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise ManifestRejected(f"splits.json 或 rescan.json 不是合法的 JSON：{error}") from None
    for name, value in (("splits.json", splits), ("rescan.json", rescan)):
        if not isinstance(value, dict):
            raise ManifestRejected(f"{name} 必须是 JSON 对象")
        if value.get(DIAGNOSTIC_FIELD) is not False:
            raise ManifestRejected(f"{name} 带有诊断标记，诊断副本不可训练")
    if splits.get(DATASET_FIELD) != provenance.get("dataset"):
        raise ManifestRejected("splits.json 与 provenance.json 记录的数据集不一致")
    for field, expected in ((ADMISSION_FIELD, False), (TRAINING_ALLOWED_FIELD, False)):
        if splits.get(field) is not expected:
            raise ManifestRejected(f"splits.json 的 {field} 不是构建脚本写出的 false，清单未允许训练")
    for usage, split in PURPOSES.items():
        listed = splits.get(usage)
        if (not isinstance(listed, list) or any(not isinstance(item, str) for item in listed)
                or len(set(listed)) != len(listed) or set(listed) != trainable[split]):
            raise ManifestRejected(f"splits.json 的 {usage} 与清单中用途为 {usage} 的行不一致")
    checks = rescan.get("checks")
    if not isinstance(checks, dict):
        raise ManifestRejected("rescan.json 缺少 checks")
    for name in RESCAN_CHECKS:
        if checks.get(name) != 0:
            raise ManifestRejected(f"rescan.json 的 {name} 不为 0：{checks.get(name)!r}")
    missing = checks.get("images_without_fingerprint")
    if (not isinstance(missing, dict) or missing.get("training_side") != 0 or missing.get("development") != 0
            or missing.get("protected") != {}):
        raise ManifestRejected("rescan.json 记录有图片缺少指纹，查重复扫没有覆盖全部图片")
    scans = rescan.get("scans")
    if not isinstance(scans, list) or not scans:
        raise ManifestRejected("rescan.json 缺少 scans")
    for scan in scans:
        name = scan.get("scan") if isinstance(scan, dict) else None
        left = len(trainable["train"]) if isinstance(name, str) and name.startswith("train x ") else (
            len(trainable["val"]) if isinstance(name, str) and name.startswith("dev x ") else None)
        if left is not None and scan.get("left_rows") != left:
            raise ManifestRejected(f"rescan.json 的 {name} 扫描行数与清单的用途行数不一致")
    holds = rescan.get("protection_holds")
    if not isinstance(holds, list):
        raise ManifestRejected("rescan.json 缺少 protection_holds")
    held = {hold.get("train") for hold in holds if isinstance(hold, dict)}
    if held & trainable["train"]:
        raise ManifestRejected("rescan.json 扣留的训练侧图片出现在用途为 train 的行里")


def verify_frozen_manifest(directory, *, version, root, data_root, labels):
    """核对清单已冻结、内容与身份一致、用途为 train 的行确实可训练；返回训练与开发行及数据集身份。

    任何一项不满足都抛出 ManifestRejected。这里只核对内容和构建脚本写出的禁止标记，
    不判断训练是否获准签发；准入记录由 verify_admission 另行核对，所以拒绝原因能区分
    内容问题和训练未获准。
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

    # 冻结记录以它列出的文件为准，逐一核对哈希；必需文件必须列出。
    record = load(FREEZE_RECORD)
    frozen = record.get(FREEZE_FILES_FIELD)
    if not isinstance(frozen, dict) or not set(REQUIRED_FILES) <= set(frozen):
        raise ManifestRejected(
            f"{FREEZE_RECORD} 的 {FREEZE_FILES_FIELD} 必须列出 {', '.join(REQUIRED_FILES)}")
    hashes = {}
    for name, expected in sorted(frozen.items()):
        if (Path(name).name != name or name in (".", "..", FREEZE_RECORD, ADMISSION_RECORD)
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
    if provenance.get(DIAGNOSTIC_FIELD) is not False:
        raise ManifestRejected(f"provenance.json 的 {DIAGNOSTIC_FIELD} 不是 false，带有诊断标记的清单不可训练")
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

    # 格式和内容都没有问题之后，才核对构建脚本写出的禁止标记：冻结为真，准入为假。
    # 训练准入只来自独立的准入记录，不改写这两个文件。
    if record.get(FROZEN_FIELD) is not True:
        raise ManifestRejected(f"{FREEZE_RECORD} 没有把 {FROZEN_FIELD} 标为 true，清单未冻结")
    if record.get(TRAINING_ALLOWED_FIELD) is not False or record.get(METHOD_APPROVAL_FIELD) is not None:
        raise ManifestRejected(
            f"{FREEZE_RECORD} 的 {TRAINING_ALLOWED_FIELD} 须为 false、{METHOD_APPROVAL_FIELD} 须为空，"
            "与构建脚本写出的不一致；训练准入只记录在准入记录里，不能改写冻结记录")
    if provenance.get(ADMISSION_FIELD) is not False:
        raise ManifestRejected(f"provenance.json 的 {ADMISSION_FIELD} 不是构建脚本写出的 false")

    rows, trainable = _admission_rows(directory, data_root, labels, provenance=provenance)
    for row in rows:
        row["working_root"] = data_root.relative_to(root).as_posix()
        if any(row.get(key) not in (None, "", "unknown") for key in ("source_path", "source_sha256")):
            if "source_root" not in provenance or not isinstance(provenance["source_root"], str):
                raise ManifestRejected("原件定位缺少 provenance.source_root，不能猜测原件根目录")
            # 保留source_path原字面；传递显式根，由两入口共用的原件身份校验核对解析结果。
            row["source_root"] = provenance["source_root"]
    _check_splits_and_rescan(directory, provenance, trainable)
    # 准入记录绑定的清单身份：构建身份、冻结记录列出的各文件以及冻结记录本身的内容哈希。
    binding = {"version": version, "dataset_identity": dataset_identity,
               "content_sha256": {**hashes, FREEZE_RECORD: file_sha256(directory / FREEZE_RECORD)}}
    return {"version": version, "path": directory, "identity": dataset_identity, "binding": binding,
            "files_sha256": hashes, "inputs": inputs, "rows": rows}
