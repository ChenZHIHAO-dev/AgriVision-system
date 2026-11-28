"""Summarize completed round-2 reports without importing or executing a model.

Run only after report_three.py has completed all A/B/C reports, including the
source challenge. The script checks every input before reading predictions and
writes RESULTS.md and comparison-compact.json only after all validation passes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[4]
CANDIDATES = {
    "dinov2-retain-ft": "A: DINO, conditional old14 KL",
    "convnext-retain-ft": "B: ConvNeXt, conditional old14 KL",
    "dinov2-padded-retain-ft": "C: DINO, padded16 retention ablation",
}
SPLITS = (
    "development-validation", "development-test", "seen-source-train-fit",
    "frozen-779", "new-source-challenge",
)
FIELDS = ("source", "domain", "root_variant")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_index(path):
    result = {}
    for row in read_csv(path):
        key = row.get("path", "")
        require(bool(key and row.get("group") and row.get("label")),
                f"Source identity needs path/group/label: {path}")
        require(key not in result, f"Duplicate source identity: {path}: {key}")
        result[key] = row
    return result


def statistics_for(rows, labels):
    """Keep all prediction columns; average F1 only over supported GT classes."""
    matrix = [[0] * len(labels) for _ in labels]
    positions = {label: i for i, label in enumerate(labels)}
    groups = defaultdict(list)
    for row in rows:
        matrix[positions[row["true"]]][positions[row["predicted"]]] += 1
        groups[row["group"]].append(row["correct"])
    counts = [sum(row) for row in matrix]
    predicted_counts = [sum(row[col] for row in matrix) for col in range(len(labels))]
    f1 = [2 * matrix[i][i] / (counts[i] + predicted_counts[i])
          if counts[i] + predicted_counts[i] else 0. for i in range(len(labels))]
    supported = [i for i, count in enumerate(counts) if count]
    correct = sum(matrix[i][i] for i in range(len(labels)))
    count = len(rows)
    return {
        "n": count,
        "correct": correct,
        "accuracy": correct / count if count else None,
        "groups": len(groups),
        "group_mean_accuracy": statistics.mean(
            sum(values) / len(values) for values in groups.values()
        ) if groups else None,
        "present_class_macro_f1": statistics.mean(f1[i] for i in supported) if supported else None,
        "present_labels": [labels[i] for i in supported],
        "support_by_label": {label: counts[i] for i, label in enumerate(labels)},
        "confusion_matrix": matrix,
        "f1_by_label": {label: f1[i] for i, label in enumerate(labels)},
        # This field is intentionally not used for old14/new2/domain/source comparisons.
        "macro_f1_all_output_columns": statistics.mean(f1),
    }


def join_predictions(path, sources, labels):
    joined = []
    seen = set()
    for prediction in read_csv(path):
        key = prediction.get("path", "")
        require(key not in seen, f"Repeated prediction path: {path}: {key}")
        seen.add(key)
        require(key in sources, f"Prediction missing source/group identity: {path}: {key}")
        origin = sources[key]
        truth, predicted = prediction.get("true"), prediction.get("predicted")
        require(truth in labels and predicted in labels, f"Unknown label: {path}: {key}")
        require(truth == origin["label"], f"Prediction/source GT mismatch: {path}: {key}")
        correct = int(truth == predicted)
        require(prediction.get("correct") in {"0", "1"}
                and int(prediction["correct"]) == correct, f"Wrong correct flag: {path}: {key}")
        row = {"path": key, "true": truth, "predicted": predicted,
               "correct": correct, "group": origin["group"]}
        for field in (*FIELDS, "evidence_status"):
            stated = prediction.get(field, "")
            actual = origin.get(field, "")
            require(not stated or not actual or stated == actual,
                    f"Prediction/source {field} mismatch: {path}: {key}")
            row[field] = actual or stated or "unspecified"
        joined.append(row)
    require(bool(joined), f"Empty prediction file: {path}")
    return joined


def check_close(actual, expected, message):
    require(actual is not None and expected is not None and abs(actual - expected) < 1e-9, message)


def summarize_split(report, rows, labels, where):
    overall = statistics_for(rows, labels)
    require(report.get("confusion_matrix") == overall["confusion_matrix"],
            f"JSON/CSV confusion mismatch: {where}")
    require(report.get("counts") == list(overall["support_by_label"].values()),
            f"JSON/CSV support mismatch: {where}")
    check_close(report.get("accuracy"), overall["accuracy"], f"JSON/CSV accuracy mismatch: {where}")
    check_close(report.get("present_class_macro_f1"), overall["present_class_macro_f1"],
                f"JSON/CSV present-class Macro-F1 mismatch: {where}")
    check_close(report.get("macro_f1"), overall["macro_f1_all_output_columns"],
                f"JSON/CSV full-column Macro-F1 mismatch: {where}")
    overall.pop("confusion_matrix")
    overall["old14"] = statistics_for([row for row in rows if row["true"] in labels[:14]], labels)
    overall["new2"] = statistics_for([row for row in rows if row["true"] in labels[14:]], labels)
    overall["breakdowns"] = {}
    for field in FIELDS:
        partitions = defaultdict(list)
        for row in rows:
            partitions[row[field]].append(row)
        overall["breakdowns"][field] = {
            value: statistics_for(selected, labels) for value, selected in sorted(partitions.items())
        }
    for subset in (overall["old14"], overall["new2"],
                   *(s for parts in overall["breakdowns"].values() for s in parts.values())):
        subset.pop("confusion_matrix")
        subset.pop("macro_f1_all_output_columns")
    overall["scope"] = report.get("scope", "")
    return overall


def build_summary(base, sources_path, frozen_sources_path, challenge_sources_path,
                  root_v2_sources_path=None):
    require(challenge_sources_path is not None,
            "--challenge-sources is required for the complete three-candidate summary")
    splits = SPLITS + (("root-challenge-v2",) if root_v2_sources_path is not None else ())
    paths = [base / "comparison.json", base / "selection-before-final.json",
             Path(sources_path), Path(frozen_sources_path), Path(challenge_sources_path)]
    if root_v2_sources_path is not None:
        paths.append(Path(root_v2_sources_path))
    for candidate in CANDIDATES:
        folder = base / candidate
        paths.extend([folder / "training-complete.json", folder / "bundle/metadata.json"])
        for split in splits:
            paths.extend([folder / f"evaluation-{split}.json", folder / f"predictions-{split}.csv"])
    missing = [str(path) for path in paths if not path.is_file()]
    require(not missing, "Reports are incomplete; no predictions were read and no summary written. Missing:\n"
            + "\n".join(missing))
    comparison = read_json(base / "comparison.json")
    selection = read_json(base / "selection-before-final.json")
    require(set(comparison.get("candidates", {})) == set(CANDIDATES),
            "Comparison must contain exactly the fixed A/B/C candidates")
    require(set(selection.get("candidate_sha256", {})) == set(CANDIDATES),
            "Selection must freeze exactly the fixed A/B/C candidate hashes before final reporting")
    require(comparison.get("active_model_replaced") is False
            and comparison.get("active_weights_unchanged") is True,
            "Final report does not confirm unchanged active weights")
    selected = selection.get("selected_by_development_val_only")
    require(selected == comparison.get("selected_by_development_val_only") and selected in CANDIDATES,
            "Comparison and pre-final selection disagree")
    source_maps = {
        "main": source_index(sources_path),
        "frozen": source_index(frozen_sources_path),
        "challenge": source_index(challenge_sources_path),
    }
    if root_v2_sources_path is not None:
        source_maps["root-v2"] = source_index(root_v2_sources_path)
        roots = list(source_maps["root-v2"].values())
        require(all(row["label"] in {"carrot", "radish"} and row.get("domain") == "root"
                    and row.get("sha256") for row in roots),
                "Root-v2 sources must contain only explicitly labelled carrot/radish root-domain images")
        require(len({row["sha256"] for row in roots}) == len(roots),
                "Root-v2 source image SHA identities must be distinct; duplicates cannot fill support counts")
        counts = Counter(row["label"] for row in roots)
        require(all(counts[label] >= 20 for label in ("carrot", "radish")),
                "Root-v2 needs at least 20 distinct source image paths for each of carrot/radish")
    source_keys = list(source_maps)
    for a, b in ((a, b) for i, a in enumerate(source_keys) for b in source_keys[i + 1:]):
        for field in ("path", "group", "sha256"):
            left = {r[field] for r in source_maps[a].values() if r.get(field)}
            right = {r[field] for r in source_maps[b].values() if r.get(field)}
            require(not left.intersection(right), f"Sources overlap by {field}: {a}/{b}")
    summary = {
        "scope": "Completed A/B/C development comparison; descriptive regression and challenge reporting",
        "selected_by_development_val_only": selected,
        "selection_frozen_before_final": True,
        "field_verified": False,
        "deployment_acceptance_assessed": False,
        "sixteen_class_export_approved": False,
        "root_v2_image_policy": (
            "真根v2统一使用来源站官方1024缩放真照片，源表记录实际预览文件SHA256、尺寸、thumbURL与原页面。"
            "不混入已取得的4张原尺寸文件；原图SHA1仅是来源元数据，未核验原文件或声称原尺寸SHA1已验证。"
        ) if root_v2_sources_path is not None else None,
        "metric_policy": "All subset Macro-F1 values use GT-present classes; all 16 prediction columns remain in the confusion matrix. Group mean accuracy is the unweighted mean of within-group image accuracies, a descriptive statistic, not a field confidence interval.",
        "baseline_779": {},
        "candidates": {},
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "limitations": [
            "Validation was used for epoch/architecture selection. C is a validation-informed retention ablation, not an independently preregistered confirmatory result.",
            "Development-test and frozen779 were already observed benchmarks; frozen779 measures old14 regression only.",
            "Seen-source-train-fit is resubstitution on training images, not generalization accuracy.",
            "Commons and other small source challenges are smoke tests; do not pool sources or organs into a field accuracy claim.",
            "New-class validation has few observation groups and does not establish broad root/leaf/whole-plant coverage.",
            "No 16-class export or deployment approval follows from this summary. In particular, frozen779 has no carrot/radish GT support and cannot meet a per-class >=20-image 16-class export gate.",
        ],
    }
    baseline = comparison.get("baseline_779", {})
    matrix = baseline.get("confusion_matrix", [])
    require(len(matrix) == 14 and all(len(row) == 14 for row in matrix),
            "Baseline779 must be the original 14-class confusion matrix")
    n = sum(map(sum, matrix)); correct = sum(matrix[i][i] for i in range(14))
    require(n == 779, "Baseline does not contain exactly 779 images")
    check_close(baseline.get("accuracy"), correct / n, "Baseline accuracy/count mismatch")
    summary["baseline_779"] = {"n": n, "correct": correct, "accuracy": correct / n,
                               "present_class_macro_f1": baseline.get("macro_f1"),
                               "scope": "Previously observed original old14 benchmark"}
    completed = {}
    labels_reference = None
    identity_paths = {}
    for candidate in CANDIDATES:
        folder = base / candidate
        completion = read_json(folder / "training-complete.json")
        completed[candidate] = completion
        require(completion.get("active_weights_unchanged") is True
                and completion.get("final_779_evaluated") is False,
                f"Training was not isolated from final reporting: {candidate}")
        require(completion.get("weights_sha256") == selection["candidate_sha256"][candidate],
                f"Selected weights differ from completed training: {candidate}")
        labels = read_json(folder / "bundle/metadata.json")["labels"]
        require(len(labels) == 16 and len(set(labels)) == 16 and labels[-2:] == ["carrot", "radish"],
                f"Unexpected 14+2 label order: {candidate}")
        require(labels_reference is None or labels == labels_reference, "Candidate label orders differ")
        labels_reference = labels
        reports = {}
        for split in splits:
            if split in SPLITS:
                require(split in comparison["candidates"][candidate],
                        f"Comparison missing completed report: {candidate}/{split}")
            report_path = folder / f"evaluation-{split}.json"
            report = read_json(report_path)
            require(report.get("identity", {}).get("weights_sha256") == completion["weights_sha256"],
                    f"Evaluation weights differ from fixed checkpoint: {candidate}/{split}")
            source_key = ("frozen" if split == "frozen-779" else
                          "challenge" if split == "new-source-challenge" else
                          "root-v2" if split == "root-challenge-v2" else "main")
            rows = join_predictions(folder / f"predictions-{split}.csv", source_maps[source_key], labels)
            row_paths = {r["path"] for r in rows}
            require(split not in identity_paths or row_paths == identity_paths[split],
                    f"Candidates evaluated different images: {split}")
            identity_paths[split] = row_paths
            if split in {"development-validation", "development-test", "seen-source-train-fit"}:
                expected_split = {"development-validation": "val", "development-test": "test", "seen-source-train-fit": "train"}[split]
                expected = {path for path, r in source_maps["main"].items()
                            if r.get("split") == expected_split
                            and (split != "seen-source-train-fit" or r["label"] in labels[-2:])}
                require(row_paths == expected, f"Prediction cohort differs from source split: {candidate}/{split}")
            else:
                require(row_paths == set(source_maps[source_key]),
                        f"Prediction cohort differs from frozen/challenge sources: {candidate}/{split}")
            reports[split] = summarize_split(report, rows, labels, f"{candidate}/{split}")
            if split in comparison["candidates"][candidate]:
                check_close(comparison["candidates"][candidate][split].get("accuracy"), reports[split]["accuracy"],
                            f"Comparison/evaluation accuracy mismatch: {candidate}/{split}")
            if split == "frozen-779":
                require(reports[split]["n"] == 779 and reports[split]["new2"]["n"] == 0,
                        "Frozen779 must have only its original 779 old14 images")
            if split == "development-validation":
                require(len(reports[split]["present_labels"]) == 16, "Validation must cover all 16 classes")
                check_close(completion.get("best_val_macro_f1"), reports[split]["present_class_macro_f1"],
                            f"Best validation checkpoint/report mismatch: {candidate}")
        summary["candidates"][candidate] = {
            "description": CANDIDATES[candidate], "best_epoch": completion.get("best_epoch"),
            "training_seconds": completion.get("seconds"), "weights_sha256": completion["weights_sha256"],
            "reports": reports,
        }
    require(max(CANDIDATES, key=lambda c: completed[c]["best_val_macro_f1"]) == selected,
            "Selected candidate is not the frozen best development-validation candidate")
    challenge = summary["candidates"][selected]["reports"]["new-source-challenge"]
    if challenge["n"] == 801:
        require(challenge["groups"] == 13,
                "The designated 801-image challenge must retain its 13 conservative source groups")
        summary["challenge_cohort_interpretation"] = (
            "本次801张原挑战由745张Pixel原作者GT bbox加上下文形成的株体ROI、46张田间原图和10张旧root smoke组成，"
            "合计13个保守来源组。745张仅测已定位ROI的分类细节，不代表自动定位能力或完整手机照片端到端准确率；"
            "791张plant域图片不等于791株独立植株。真根v2是单独的清晰真实根图挑战，更贴近本次根菜需求，"
            "不与原801张池化，不据此另评混植原帧或扩充新模型。"
        )
    return summary


def percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def row_table(rows):
    lines = ["| 分项 | n | correct | groups | 图像准确率 | 组均准确率 | GT-present Macro-F1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in rows:
        lines.append("| " + " | ".join(map(str, [escape(name), result["n"], result["correct"],
                     result["groups"], percent(result["accuracy"]), percent(result["group_mean_accuracy"]),
                     percent(result["present_class_macro_f1"])])) + " |")
    return "\n".join(lines)


def markdown(summary):
    baseline = summary["baseline_779"]
    lines = ["# Round 2 — 已完成实验结果", "",
             "本摘要仅整理统一最终报告，不加载模型、不重新推理，也不更改部署。", "",
             f"查看最终报告前已按开发验证集冻结选择：`{summary['selected_by_development_val_only']}`。C 为验证结果引导的保留策略消融，不能作为独立预注册确认实验。", "",
             f"旧14基线：{baseline['correct']}/{baseline['n']} = {percent(baseline['accuracy'])}，Macro-F1 {percent(baseline['present_class_macro_f1'])}。该779集已被观察，仅用于旧类回归比较。", "",
             "## 指标口径", "",
             "下表所有 Macro-F1 均取真实类别有支持的类别平均（present_class_macro_f1），保留全部16列预测以计入跨旧/新类别的错误。groups 来自来源表按 path 连接的观察组；组均准确率为各组图像准确率的等权均值，仅作描述，不代表独立田间置信区间。", "",
             "不会合并训练重代入、开发测试、779或不同挑战来源来声称整体田间准确率。", ""]
    for candidate, content in summary["candidates"].items():
        lines.extend(["## " + content["description"], "",
                      f"固定权重 `{content['weights_sha256']}`；最佳轮次 {content['best_epoch']}。", ""])
        for split, report in content["reports"].items():
            lines.extend(["### " + split, "", report["scope"], "",
                          row_table([(split, report), ("old14", report["old14"]), ("new2", report["new2"])]), ""])
            for field in FIELDS:
                lines.extend(["**" + field + "**", "", row_table(report["breakdowns"][field].items()), ""])
            if split == "seen-source-train-fit":
                lines.extend(["此项仅为训练集重代入拟合，不能估计新来源泛化。", ""])
            elif split == "new-source-challenge":
                lines.extend(["Commons及其他小样本来源只作smoke test；不同来源、根/叶与具体表型须分别查看，不作为田间准确率或品种保证。", ""])
            elif split == "root-challenge-v2":
                lines.extend(["此为独立真根v2补充挑战，两类各至少20张明确root域图片；与原plant挑战、旧root10和开发/779身份分离。仅单列描述，不池化为801或田间准确率，不据此重新选择模型或校准门限。", "",
                              summary["root_v2_image_policy"], ""])
    if summary.get("challenge_cohort_interpretation"):
        lines.extend(["## 原801张挑战的组成与解释", "",
                      summary["challenge_cohort_interpretation"], ""])
    lines.extend(["## 解释边界与发布状态", "", *["- " + item for item in summary["limitations"]], "",
                  "未评定或批准16类导出/上线；旧779没有新2类真实标签支持，不能满足每类至少20张的16类内部导出门槛。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--sources", type=Path, default=ROOT / "data/crop-identification/expansion/round2/prepared/sources.csv")
    parser.add_argument("--frozen-sources", type=Path, default=ROOT / "data/crop-identification/expansion/round2/prepared/frozen-final779-sources.csv")
    parser.add_argument("--challenge-sources", type=Path)
    parser.add_argument("--root-v2-sources", type=Path,
                        help="Optional disjoint carrot/radish root-v2 source table; requires all A/B/C root-challenge-v2 reports")
    args = parser.parse_args()
    try:
        summary = build_summary(args.base, args.sources, args.frozen_sources, args.challenge_sources,
                                args.root_v2_sources)
        text = markdown(summary)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        parser.exit(2, f"Summary refused: {error}\n")
    (args.base / "RESULTS.md").write_text(text, encoding="utf-8")
    (args.base / "comparison-compact.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary_written": True, "base": str(args.base),
                      "selected_by_development_val_only": summary["selected_by_development_val_only"],
                      "deployment_acceptance_assessed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
