"""按用途核实的来源使用权：训练准入以它为依据。

来源表 data/catalog/sources.jsonl 的每一行按 dataset_id 对应清单行的 source_version，allowed_uses 分四项记录
本地分析、训练、分发、部署的使用权。缺少字段、取值为 unknown 或证据不完整的，一律按未核实处理；
清单行上的 trainable 标记、rights_status 和许可字符串都不能代替这份证据。

准入分两条线：research（研究线）和 production_candidate（发布候选线），由运行前的声明决定，
两条线的规则见 source_rights。字段名称和结构的假设只出现在本文件的常量里，数据一侧调整字段时只改这里。
"""
import hashlib
import json
from pathlib import Path

from .source_evidence import (SourceEvidenceError, normalize_use, verify_file_reference,
                              verify_source_identity)


SOURCE_TABLE = "data/catalog/sources.jsonl"
SOURCE_MAPPING = "configs/datasets/source-bindings.json"
MAPPING_SCHEMA = "agrivision-source-bindings/1"
# 来源表里与清单行 source_version 对应的键。
SOURCE_ID_FIELD = "dataset_id"
USES_FIELD = "allowed_uses"
# 四项用途；清单里的用途与它们的对应见 USES_BY_SPLIT。
LOCAL_ANALYSIS, TRAINING, DISTRIBUTION, DEPLOYMENT = "local_analysis", "training", "distribution", "deployment"
USES = (LOCAL_ANALYSIS, TRAINING, DISTRIBUTION, DEPLOYMENT)
USE_NAMES = {LOCAL_ANALYSIS: "本地分析", TRAINING: "训练", DISTRIBUTION: "分发", DEPLOYMENT: "部署"}
# 公开路径字段与旧字段的兼容、元数据和预期摘要规则统一在 source_evidence.py，不在入口复制。
ALLOWED, NOT_ALLOWED, UNKNOWN = "allowed", "not_allowed", "unknown"
SCOPES = ("research_only", "production", "unrestricted")
UNKNOWN_SCOPE = "unknown"
# 研究线接受覆盖研究用途的范围；发布候选线和分发、部署两项要求范围覆盖生产。
RESEARCH_SCOPES = ("research_only", "production", "unrestricted")
PRODUCTION_SCOPES = ("production", "unrestricted")
# 两条准入线。
RESEARCH, PRODUCTION_CANDIDATE = "research", "production_candidate"
LINES = (RESEARCH, PRODUCTION_CANDIDATE)
LINE_NAMES = {RESEARCH: "研究线", PRODUCTION_CANDIDATE: "发布候选线"}
# 发布候选线还要核验的用途：候选模型将随服务分发和部署，训练用到的来源必须允许这两项并覆盖生产。
RELEASE_USES = (DISTRIBUTION, DEPLOYMENT)
# 本次运行涉及的用途：训练行用于更新权重；开发行在本机反复用于选型和早停，属于本地分析。
# 入口本身没有分发或部署的环节。
USES_BY_SPLIT = {"train": (TRAINING,), "val": (LOCAL_ANALYSIS,)}
PENDING, FORBIDDEN, CONTRADICTORY = "权利待核", "权利不允许", "来源表自相矛盾"


def _text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def use_item(record, use, *, root, expected_evidence):
    """复用公开证据规范；只有实际用途与该来源固定预期证据完全一致才算允许。"""
    uses = record.get(USES_FIELD) if isinstance(record, dict) else None
    item = uses.get(use) if isinstance(uses, dict) else None
    verdict = normalize_use(item, root=root, expected_evidence=expected_evidence)
    evidence = verdict["evidence"]
    files = evidence.get("evidence_file", [])
    return {"value": verdict["value"], "scope": verdict["scope"], "problem": verdict["problem"],
            **evidence, "evidence_path": files[0] if len(files) == 1 else None}


def covers(item, scopes):
    """某一项使用权是否允许使用，并且适用范围落在给定的范围里。"""
    return item["value"] == ALLOWED and item["scope"] in scopes


def load_sources(root):
    """读取来源表，按 dataset_id 索引；没有来源表时返回空表，所有来源都按未核实处理。"""
    path = Path(root) / SOURCE_TABLE
    table = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{SOURCE_TABLE} 第 {number} 行不是合法的 JSON：{error}") from None
                identifier = _text(record.get(SOURCE_ID_FIELD)) if isinstance(record, dict) else None
                if identifier:
                    if identifier in table:
                        raise ValueError(f"来源表的 dataset_id 重复：{identifier}")
                    table[identifier] = record
    return table


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def evidence_file(root, reference):
    """只接受根内文件与明确的内容哈希；不把非空路径当成已核实证据。"""
    return verify_file_reference(reference, root=root)


def mapped_sources(root, table):
    """显式一对一绑定带版本的来源标识、来源表记录和原始证据；不猜测ID别名。"""
    path = root / SOURCE_MAPPING
    if not path.is_file():
        return {}, {"path": SOURCE_MAPPING, "sha256": None}, "缺少显式来源映射"
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        if document.get("schema") != MAPPING_SCHEMA or not _text(document.get("version")):
            raise ValueError("来源映射缺少schema或version")
        entries = document.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError("来源映射entries须非空")
        mapped, identifiers, verified = {}, set(), {}
        for entry in entries:
            source, identifier = entry.get("source_version"), entry.get("dataset_id")
            if not _text(source) or not _text(identifier) or not _text(entry.get("source_release")):
                raise ValueError("来源映射缺少source_version、dataset_id或source_release")
            if source in mapped or identifier in identifiers:
                raise ValueError("来源映射存在歧义或不是一对一")
            record = table.get(identifier)
            if record is None or digest(record) != entry.get("catalog_record_sha256"):
                raise ValueError(f"来源映射与来源表记录冲突：{source}")
            references = entry.get("evidence")
            if not isinstance(references, list) or not references:
                raise ValueError(f"来源映射缺少原始证据：{source}")
            for reference in references:
                evidence_file(root, reference)
            checked = verify_source_identity(record, [], root=root, source_version=source,
                                             source_release=entry["source_release"], publication_id=entry.get("publication_id"))
            fixed = {(reference["path"], reference["sha256"]) for reference in references}
            if any((reference["path"], reference["sha256"]) not in fixed
                   for use in checked["use_evidence"].values() for reference in use):
                raise SourceEvidenceError("actual use evidence is not fixed by source mapping")
            mapped[source] = record
            verified[source] = checked
            identifiers.add(identifier)
        return mapped, {"path": SOURCE_MAPPING, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "document": document, "verified_sources": verified}, None
    except (ValueError, OSError, TypeError, AttributeError) as error:
        return {}, {"path": SOURCE_MAPPING, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, str(error)


def _problem(source, use, reason, detail):
    return {"source": source, "use": use, "use_name": USE_NAMES[use], "reason": reason, "detail": detail}


def required_uses(line, split):
    """在指定的准入线下，某一划分的来源必须核实到什么程度。"""
    if split == "train":
        return (TRAINING,) + (RELEASE_USES if line == PRODUCTION_CANDIDATE else ())
    return USES_BY_SPLIT[split]


def contradictory(items):
    """来源表自相矛盾：本地分析不允许，而其他任何一项用途允许。这样的记录不能作为依据。"""
    return items[LOCAL_ANALYSIS]["value"] != ALLOWED and any(
        items[use]["value"] == ALLOWED for use in USES if use != LOCAL_ANALYSIS)


def usable_for_training(items, line):
    """一个来源在指定准入线下能否用于训练：记录不自相矛盾，全部所需用途都允许，且范围覆盖该线的要求。"""
    scopes = PRODUCTION_SCOPES if line == PRODUCTION_CANDIDATE else RESEARCH_SCOPES
    return not contradictory(items) and all(covers(items[use], scopes) for use in required_uses(line, "train"))


def source_rights(root, rows, line):
    """按声明的准入线，核对本批清单行涉及的每个来源在所用途途上的使用权。

    返回四部分：ok 表示是否全部核实；problems 逐条列出未核实或不允许的来源、用途和原因；
    items 是每个涉及来源的规范化使用权记录；identity 是需要纳入准入身份的内容，即所需用途的
    使用权记录和证据文件的内容哈希。证据或记录在签发之后发生变化，身份就不同，旧的准入记录不再覆盖。
    """
    if line not in LINES:
        raise ValueError(f"未知的准入线：{line!r}")
    root = Path(root).resolve()
    table = load_sources(root)
    table, mapping_identity, mapping_error = mapped_sources(root, table)
    needed = {}
    for row in rows:
        needed.setdefault(row["source"], set()).add(row["split"])
    problems, records, evidence, originals = [], {}, {}, {}
    items_by_source = {}
    scopes = PRODUCTION_SCOPES if line == PRODUCTION_CANDIDATE else RESEARCH_SCOPES
    for source, splits in sorted(needed.items()):
        record = table.get(source)
        if record is None:
            items_by_source[source] = None
            for use in sorted({use for split in splits for use in required_uses(line, split)}):
                problems.append(_problem(source, use, PENDING, mapping_error or "显式来源映射里没有这个版本的记录"))
            continue
        try:
            expected = mapping_identity["verified_sources"][source]
            samples = [original_sample(row) for row in rows if row["source"] == source]
            checked = verify_source_identity(record, samples, root=root, source_version=source,
                                             source_release=expected["source_release"], publication_id=expected["publication_id"])
            originals[source] = checked
            items = {use: use_item(record, use, root=root, expected_evidence=checked["use_evidence"].get(use)) for use in USES}
        except (ValueError, OSError, TypeError, KeyError) as error:
            items_by_source[source] = None
            problems.append(_problem(source, TRAINING, PENDING, str(error)))
            continue
        items_by_source[source] = items
        if contradictory(items):
            problems.append(_problem(source, TRAINING, CONTRADICTORY, "本地分析不允许，而其他某一项用途允许"))
            continue
        for split in sorted(splits):
            for use in required_uses(line, split):
                item = items[use]
                if item["value"] == NOT_ALLOWED:
                    problems.append(_problem(source, use, FORBIDDEN, f"{USE_NAMES[use]}一项为 not_allowed"))
                    continue
                if item["value"] != ALLOWED:
                    problems.append(_problem(source, use, PENDING, f"{USE_NAMES[use]}一项为 unknown，或许可证据不完整：{item.get('problem')}"))
                    continue
                # 开发行只在本机使用，范围覆盖研究用途即可；训练行按声明的准入线要求范围。
                allowed_scopes = RESEARCH_SCOPES if use == LOCAL_ANALYSIS else scopes
                if item["scope"] not in allowed_scopes:
                    problems.append(_problem(
                        source, use, PENDING if item["scope"] == UNKNOWN_SCOPE else FORBIDDEN,
                        f"{USE_NAMES[use]}一项的适用范围为 {item['scope']}，不覆盖{LINE_NAMES[line]}要求的范围"))
                    continue
                evidence.update(item["evidence_sha256"])
                records.setdefault(source, {})[use] = item
    return {"ok": not problems, "problems": problems, "items": items_by_source,
            "identity": {"records": records, "evidence_sha256": dict(sorted(evidence.items())),
                         "source_mapping": mapping_identity, "source_identities": originals}}


def original_sample(row):
    """原件字段存在时必须成对使用；无原件字段时也须由固定原件清单精确确认工作图就是原件。"""
    explicit = row.get("source_path") not in (None, "", "unknown") or row.get("source_sha256") not in (None, "", "unknown")
    if explicit and any(row.get(key) in (None, "", "unknown") for key in ("source_path", "source_sha256")):
        raise SourceEvidenceError("original source_path/source_sha256 incomplete")
    if explicit and ("source_root" not in row or not isinstance(row["source_root"], str)
                     or row["source_root"] == "unknown" or row["source_root"] != row["source_root"].strip()):
        raise SourceEvidenceError("original source_root missing; cannot guess source_path base")
    if not explicit and row.get("parent_image_id") not in (None, "", "unknown", row["sha256"]):
        raise SourceEvidenceError("working image has a distinct parent; cannot substitute its digest for the original")
    working_root = row.get("working_root", "")
    if not explicit and (not isinstance(working_root, str) or working_root == "unknown" or working_root != working_root.strip()):
        raise SourceEvidenceError("working root missing; cannot resolve normalized original fallback")
    original_path = ((Path(row["source_root"]) / row["source_path"]).as_posix() if explicit
                     else (Path(working_root) / row["path"]).as_posix())
    sample = {"source_version": row["source"], "path": original_path,
              "sha256": row["source_sha256"] if explicit else row["sha256"]}
    sample.update({key: row[key] for key in ("archive", "member", "archive_sha256", "crop_box", "source_group", "source_url")
                   if key in row and row[key] not in (None, "", "unknown")})
    return sample


def training_support(labels, train_rows, items_by_source):
    """按两线统计权利满足的图片数与group_near保守组数；不证明真实独立采集数或完整训练准入。"""
    support = {name: {} for name in (*LINES, "candidates_ignoring_rights")}
    for label in labels:
        owned = [row for row in train_rows if row["label"] == label]
        groups = lambda usable: len({row["group"] for row in owned if usable(row["source"])})
        images = lambda usable: sum(usable(row["source"]) for row in owned)
        support[RESEARCH][label] = {
            "images": images(lambda source: source in items_by_source and items_by_source[source] is not None
                             and usable_for_training(items_by_source[source], RESEARCH)),
            "groups": groups(lambda source: source in items_by_source and items_by_source[source] is not None
                             and usable_for_training(items_by_source[source], RESEARCH))}
        support[PRODUCTION_CANDIDATE][label] = {
            "images": images(lambda source: source in items_by_source and items_by_source[source] is not None
                             and usable_for_training(items_by_source[source], PRODUCTION_CANDIDATE)),
            "groups": groups(lambda source: source in items_by_source and items_by_source[source] is not None
                             and usable_for_training(items_by_source[source], PRODUCTION_CANDIDATE))}
        support["candidates_ignoring_rights"][label] = {"images": len(owned), "groups": len({row["group"] for row in owned})}
    return support


def describe(problems):
    """把未核实的原因写成一句话，供拒绝运行的消息使用。"""
    return "；".join(f"{item['source']} 的{item['use_name']}用途{item['reason']}（{item['detail']}）"
                    for item in problems)
