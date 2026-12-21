"""Build the cleaned maize disease manifest from recorded review decisions.

The build reads the frozen parent manifest and its source table, the blind and manual review
decisions, a frozen deduplication proposal and existing fingerprint records. It writes the
data 3.0 layout under ``<root>/data``: ``reviews/maize/<version>.jsonl``,
``datasets/<task>/maize/<version>/`` and ``quarantine/maize-<version>.jsonl``. The dataset directory
holds ``manifest.jsonl`` (one row per sample), ``splits.json`` (sample ids by usage), ``stats.json``
(counts, groups per class and expected draws), ``provenance.json`` (input identities, rules and
validation results), ``rescan.json`` (the near-duplicate rescan of the result),
``evaluation-list-map.jsonl`` (how each external evaluation row maps to the manifest),
``fingerprint-gap.jsonl`` (originals without a stored fingerprint) and, in a formal build only,
``freeze.json`` (the SHA256 of every other file and the training flag).

It never opens an archive, computes an image fingerprint, moves or edits an input, and every
output keeps ``training_admission=false``. Training admission is a separate, traceable step
agreed with ``ml/agrivision_ml/dataset_admission.py``: an independent reviewer signs an exported
identity and an ``admission.jsonl`` record is appended to the dataset directory. The build never
writes that record, never lists it in ``freeze.json``, and refuses to rebuild (even with
``--force``) a version that already carries admission records; sign a new version instead. The proposal directory is an input, so a regenerated
proposal only needs the same command again. ``--allow-invalid`` builds a diagnostic copy under
``docs/local`` instead: nothing in it is trainable and nothing under ``data`` is touched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_archive_cohorts import (  # noqa: E402
    HEX64, STRICT_LABELS, Components, NearIndex, digest, phashes,
)

CROP = "maize"
# Training admission records of a frozen version, appended by the admission step; never written here.
ADMISSION_RECORD = "admission.jsonl"
# The code keeps task-specific disease adapters in ml/agrivision_ml/tasks/disease/<crop>.
TASK = "disease"
UNKNOWN = "unknown"
NEAR_RADIUS = 6
TUPLE = ("path", "label", "group", "sha256", "split")
TRAINABLE_STATUS = frozenset({"accepted_proxy", "verified"})
# Every recorded reason imposes a status; the most severe one is the final status.
# The six statuses are those of data/AGENTS.md; a row that passed automatic checks only is pending.
STATUS_RANK = {"accepted_proxy": 0, "verified": 0, "review": 1, "pending": 2, "quarantine": 3, "excluded": 4}
VOTE_TO_LABEL = {"none_or_healthy": "healthy", "gray_leaf_spot": "maize_gray_leaf_spot",
                 "northern_blight": "maize_northern_blight", "common_rust": "maize_common_rust"}
FIELD_SOURCES = frozenset({"pretoria-field-20237613-v1", "mendeley-w56xxnykcc-v1"})
AUTOMATIC_SOURCES = frozenset({"plantvillage-maize-color"})
# Sources removed wholesale this round: source id -> reason code.
EXCLUDED_SOURCES = {"leafnet2-main": "source_license_unresolved"}
# The license text each admitted source must carry, and which review admits its rows.
# pending_rights_admitted: the source table still says pending_review for this source; the
# ruling of 2026-12-22 admits it for research training all the same.
SOURCE_RULES = {
    "pretoria-field-20237613-v1": {"license": "CC BY 4.0", "review": "blind"},
    "mendeley-w56xxnykcc-v1": {"license": "CC-BY-4.0", "review": "blind"},
    "plantwild_v1": {"license": "CC BY-NC-ND 4.0", "review": "blind", "pending_rights_admitted": True},
    "fieldplant-rf-v11": {"license": "CC BY 4.0", "review": "owner", "pending_rights_admitted": True},
    # Automatic checks only: these rows stay pending until a blind review is on record.
    "plantvillage-maize-color": {"license": "CC BY-SA 3.0", "review": "none"},
}
BLOCKING_RIGHTS = frozenset({"research_only_dataset_and_upstream_pending", "unresolved", UNKNOWN})
PROTECT_CODES = frozenset({"near_duplicate_or_same_group_as_protected_image",
                           "associated_with_protected_near_duplicate", "fingerprint_missing",
                           "crop_box_fingerprint_view_missing"})
# Columns of the frozen source record that must equal the source table row for row: where the image
# comes from and which crop box was selected. A changed crop box is a different sample.
FROZEN_SOURCE_COLUMNS = ("source", "archive", "member", "crop_box")
CONFLICT_CODES = frozenset({"label_conflict_in_near_duplicate_pair",
                            "label_conflict_between_near_duplicate_training_images"})
# The alias registry of a proposal: a training original is restored only when every check
# column is true and the row is categorised as a verified alias.
ALIAS_REGISTRY = "alias-detail.csv"
ALIAS_CHECKS = ("duplicate_of_names_the_training_file", "file_bytes_and_standard_label_agree",
                "copy_not_in_single_supported_evaluation_list", "declared_group_has_no_protected_list_hit")
ALIAS_CATEGORY, ALIAS_DISPOSITION = "verified_alias", "training row restored"
PHASH_ALGORITHM = "dct_phash_64bit_4variants(original,mirror,flip,rotate180)"
AUTOMATIC_NOTE = "仅自动检查"
DIAGNOSTIC_FOLDER = "docs/local/maize-clean-manifest-diagnostic"
DEFAULTS = {
    "sources": "docs/local/overnight-20261220/data/archive-training-metadata/multisource/maize/sources.csv",
    "field_review": "docs/local/reviews/maize/field/final-decisions.json",
    "plantwild_review": "docs/local/reviews/maize/plantwild/final-decisions.json",
    "plantwild_meta": "docs/local/reviews/maize/plantwild/meta.json",
    "fieldplant_review": "docs/local/reviews/maize/fieldplant/review.csv",
    "proposal": "docs/local/reviews/maize/dedup-phash/maize-revised-proposal-v2",
    "labels": "configs/labels/maize.json",
    "sealed_test": "data/maize/prepared/manifest.csv",
    "sealed_test_root": "data/maize/prepared/images",
    "evaluation": ["data/maize/evaluation/pretoria-field.csv",
                   "data/maize/evaluation/pretoria-field-single-supported.csv"],
    "legacy_validation": ["data/maize/prepared/manifest.csv", "data/maize/prepared-archive/manifest.csv",
                          "data/maize/prepared-field/manifest.csv", "data/maize/prepared-field/manifest-admitted.csv",
                          "data/maize/prepared-field/manifest-mobile.csv"],
    "fingerprints": [".cache/archive-intake/fingerprints.jsonl",
                     ".cache/archive-intake/protected-fingerprints.jsonl",
                     "docs/local/overnight-20261220/data/maize-healthy-local-fingerprints.jsonl",
                     "docs/local/reviews/maize/dedup-phash/fingerprints-added.jsonl"],
}


class BuildError(ValueError):
    """An input contradicts another input or a frozen identity; nothing is written."""


def read_csv(path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [{key.strip(): (value or "").strip() for key, value in row.items() if key is not None}
                for row in csv.DictReader(stream)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def file_digest(path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_records(path) -> list[dict]:
    """Read a JSON array or a JSONL file; review conclusions were written in both forms."""
    text = Path(path).read_text(encoding="utf-8-sig").lstrip()
    return json.loads(text) if text.startswith("[") else [
        json.loads(line) for line in text.splitlines() if line.strip()]


def stances(votes, label) -> list[str | None]:
    """Classify each round: support, oppose, abstain, or None when the round gave no verdict.

    A vote naming another supported class opposes the label; unsure, unknown and a symptom
    outside the supported classes abstain. A round without a verdict is no review at all and
    is never counted as an abstention.
    """
    result = []
    for vote in votes:
        mapped = VOTE_TO_LABEL.get(vote or "")
        if not vote:
            result.append(None)
        else:
            result.append("abstain" if mapped is None else "support" if mapped == label else "oppose")
    return result


def index_unique(rows, key, what) -> dict:
    result = {}
    for row in rows:
        value = key(row)
        if value in result:
            raise BuildError(f"{what}: duplicate key {value!r}")
        result[value] = row
    return result


def load_labels(path) -> tuple[dict, str]:
    config = read_json(path)
    labels = config.get("labels")
    if config.get("crop") != CROP or not isinstance(labels, dict) or not labels:
        raise BuildError(f"Label table is not a {CROP} class table: {path}")
    return labels, file_digest(path)


# ---------------------------------------------------------------- review inputs
PLANTWILD_DECISION = {"保留": "accepted_proxy", "排除": "excluded", "隔离": "quarantine"}


def load_field_review(path) -> dict[str, dict]:
    """Field photos: one blind conclusion per original, keyed by the SHA256 in the source table."""
    by_sha = index_unique(read_records(path), lambda r: r["sha256"], "field review")
    for record in by_sha.values():
        if record.get("status") not in {"accepted_proxy", "quarantine"} or not record.get("why"):
            raise BuildError(f"Field review {record.get('id')}: unknown status or missing reason")
    return by_sha


def load_plantwild(decision_path, meta_path) -> dict[str, dict]:
    """PlantWild v1: review ids map to archive members through meta.json."""
    meta = index_unique(read_json(meta_path), lambda m: m["member"], "PlantWild meta")
    decisions = read_records(decision_path)
    if {d["id"] for d in decisions} != {m["id"] for m in meta.values()}:
        raise BuildError("PlantWild review ids and meta.json ids differ")
    for decision in decisions:
        if decision.get("decision") not in PLANTWILD_DECISION:
            raise BuildError(f"PlantWild review {decision.get('id')}: unknown decision")
        decision["member"] = next(m["member"] for m in meta.values() if m["id"] == decision["id"])
        decision["meta_split"] = next(m["split"] for m in meta.values() if m["id"] == decision["id"])
    return index_unique(decisions, lambda d: d["member"], "PlantWild review")


def load_fieldplant(path) -> dict[str, dict]:
    """FieldPlant: the owner's manual conclusion per archive member; older files use another column name."""
    by_member = {}
    for row in read_csv(path):
        member = row.get("原图在压缩包内的路径", "")
        conclusion = row.get("结论(健康/有病害/不确定)", "") or row.get("结论(健康/有病/不确定)", "")
        if member in by_member:
            raise BuildError(f"FieldPlant review: member reviewed twice: {member}")
        by_member[member] = {"id": row.get("编号", ""), "conclusion": conclusion, "note": row.get("看到的症状备注", ""),
                             "split": row.get("当前划分", ""), "label": row.get("当前标签", ""), "member": member}
    return by_member


def decode_check(root, sample) -> dict:
    """Automatic check of one working image: bytes match the recorded SHA256 and the file decodes."""
    from PIL import Image  # optional training dependency; imported only when images are checked

    result = {"decoded": False, "sha256_matches": None, "width": UNKNOWN, "height": UNKNOWN, "error": ""}
    try:
        content = (root / sample["path"]).read_bytes()
        result["sha256_matches"] = digest(content) == sample["sha256"]
        with Image.open(BytesIO(content)) as image:
            result["width"], result["height"] = image.size
            image.load()
        result["decoded"] = True
    except Exception as error:  # a decoder raises what it likes for a damaged file
        result["error"] = type(error).__name__  # the message can carry a memory address
    return result


def sample_from_source(row, number) -> dict:
    if any(not row.get(key) for key in TUPLE):
        raise BuildError(f"Source table line {number}: missing path, label, group, sha256 or split")
    if not HEX64.fullmatch(row["sha256"]) or row["split"] not in {"train", "val"}:
        raise BuildError(f"Source table line {number}: invalid SHA256 or split")
    box = row.get("crop_box") or ""
    crop_box = json.loads(box) if box else None
    if crop_box is not None and (not isinstance(crop_box, list) or len(crop_box) != 4):
        raise BuildError(f"Source table line {number}: invalid crop box")
    organ = row.get("organ", "")
    member = row.get("member", "")
    parent = ("fieldplant:" + member.split(".rf.", 1)[0]) if row["source"] == "fieldplant-rf-v11" and ".rf." in member else ""
    identity = f"{row['source']}_{row['sha256'][:16]}"
    if crop_box is not None:
        identity += "_" + digest(box.encode())[:8]
    return {
        "sample_id": identity, "parent_image_id": parent or row["sha256"], "line": number,
        "path": row["path"], "label": row["label"], "group_declared": row["group"],
        "sha256": row["sha256"], "split": row["split"], "source": row["source"], "member": member,
        "archive": row.get("archive", ""), "crop_box": box, "parent_token": parent,
        "source_label": row.get("source_label", ""), "source_split": row.get("source_split", ""),
        "license": row.get("license", ""), "rights_status": row.get("rights_status", ""),
        "organ": "leaf" if organ.startswith("leaf") else UNKNOWN,
        "group_near": row["group"], "base_status": "pending", "reasons": [], "review": None,
        "auto_check": None, "fingerprint": None, "exposure": [], "near_edges": set(),
        "registered_alias": False,
    }


def reason(code, status, detail, evidence) -> dict:
    return {"code": code, "status": status, "detail": detail, "evidence": evidence}


def blind_review(sample, record, ref, rounds) -> tuple[str, dict]:
    """A blind conclusion is copied, never re-decided; its rounds are counted as recorded."""
    votes = [{"round": name, "vote": vote, "stance": stance, "ref": f"{ref}#{record['id']}/{name}"}
             for name, vote, stance in zip(rounds, (record.get(name) for name in rounds), stances(
                 [record.get(name) for name in rounds], sample["label"])) if vote]
    symptoms = sorted({vote["vote"] for vote in votes if vote["vote"] != "none_or_healthy"}) or ["none"]
    return {"review_type": "blind_label_hidden_vote", "review_id": record["id"], "record": record,
            "votes": votes, "symptoms": symptoms, "reviewed_at": "2026-12-22",
            "label_evidence_level": "machine_blind_vote_proxy"}


def field_review(sample, record, ref) -> tuple[str, dict]:
    if (record["label"], record["split"], record["path"]) != (sample["label"], sample["split"], sample["path"]):
        raise BuildError(f"Field review {record['id']} does not match source line {sample['line']}")
    shot = UNKNOWN
    if record["why"].startswith("拍摄类型不是叶片"):
        shot = record["why"].split("：", 1)[1].split("/")[0]
    review = blind_review(sample, record, ref, ("vote1", "vote2", "vote3"))
    review.update(decision=record["status"], why=record["why"], capture_type=shot,
                  reviewer="GLM-5.4 subagents, source label hidden")
    if record["status"] != "accepted_proxy":
        review["label_evidence_level"] = "author_label_proxy_unresolved"
    return record["status"], review


def plantwild_review(sample, record, ref) -> tuple[str, dict]:
    if VOTE_TO_LABEL.get(record["label"]) != sample["label"] or record["split"] != sample["split"]:
        raise BuildError(f"PlantWild review {record['id']} does not match source line {sample['line']}")
    review = blind_review(sample, record, ref, ("A", "B", "C"))
    for vote in review["votes"]:
        vote["image_type"] = record.get(f"{vote['round']}type")
    types = [record.get(f"{name}type") for name in "ABC" if record.get(f"{name}type")]
    review.update(decision=record["decision"], why=record["why"],
                  capture_type=types[0] if types else UNKNOWN, shot=record.get("shot") or UNKNOWN,
                  reviewer=UNKNOWN + " (blind rounds A/B/C; model version not recorded in the review file)")
    if record["decision"] != "保留":
        review["label_evidence_level"] = "author_label_proxy_unresolved"
    return PLANTWILD_DECISION[record["decision"]], review


def fieldplant_review(sample, record, ref) -> tuple[str, dict, list[dict]]:
    """The owner's conclusion must speak about the split and label the source table carries."""
    if (record["split"], record["label"]) != (sample["split"], sample["source_label"]):
        raise BuildError(f"FieldPlant review {record['id']} names {record['split']}/{record['label']}, "
                         f"the source table line {sample['line']} carries {sample['split']}/{sample['source_label']}")
    expected = "健康" if sample["label"] == "healthy" else "有病害"
    conclusion = record["conclusion"]
    review = {"review_type": "owner_manual_check", "review_id": record["id"], "record": record, "votes": [],
              "decision": conclusion, "why": record["note"], "symptoms": UNKNOWN, "capture_type": UNKNOWN,
              "reviewer": "owner, manual check of the selected crop; not an expert diagnosis",
              "reviewed_at": "2026-12-22", "label_evidence_level": "owner_manual_check_proxy",
              "source_file": ref}
    if conclusion.startswith(expected):
        return "accepted_proxy", review, []
    if "不确定" in conclusion:
        return "review", review, [reason("fieldplant_conclusion_uncertain", "review", conclusion, record["id"])]
    if not conclusion.startswith(("健康", "有病害")):
        # The confirmation is valid for the split and label it names and for the crop that was frozen;
        # a blank or other text confirms nothing.
        return "quarantine", review, [reason("fieldplant_conclusion_missing", "quarantine", conclusion or "no conclusion", record["id"])]
    return "quarantine", review, [reason("fieldplant_conclusion_conflicts", "quarantine", conclusion, record["id"])]


def automatic_check(sample, labels, image_checker, root) -> tuple[str, dict, list[dict]]:
    """Rows without a per-image blind review get automatic checks only: label table, identity, decoding.

    Passing them leaves the row pending; it is not a review and never makes the row trainable.
    """
    problems = []
    if sample["label"] not in labels:
        problems.append("label_not_in_class_table")
    strict = STRICT_LABELS.get(sample["source"], {}).get(sample["source_label"])
    if sample["source_label"] and strict is not None and strict != (CROP, sample["label"]):
        problems.append("source_label_mapping_mismatch")
    decoded = image_checker(root, sample)
    if not decoded["decoded"]:
        problems.append("file_not_decodable")
    if decoded["sha256_matches"] is False:
        problems.append("file_bytes_differ_from_recorded_sha256")
    sample["auto_check"] = {
        "checks": ["label_in_class_table", "source_label_mapping", "file_decodes", "file_sha256_matches"],
        "decoded": decoded["decoded"], "sha256_matches": decoded["sha256_matches"],
        "width": decoded["width"], "height": decoded["height"], "error": decoded["error"],
        "problems": problems, "note": AUTOMATIC_NOTE, "checked_at": "2026-12-22"}
    review = {"review_type": "automatic_check_only", "review_id": None, "record": None, "votes": [],
              "why": AUTOMATIC_NOTE, "label_evidence_level": "author_label_auto_checked_only"}
    if problems:
        review.update(decision="quarantine", label_evidence_level="author_label_failed_automatic_check")
        return "quarantine", review, [reason("automatic_check_failed", "quarantine", "；".join(problems), sample["path"])]
    review.update(decision="pending")
    return "pending", review, [reason("automatic_checks_passed_only", "pending", AUTOMATIC_NOTE, sample["path"])]


def build_samples(sources, reviews, labels, fingerprints, image_checker=decode_check) -> list[dict]:
    """Join every source row to its recorded review; nothing is re-decided here."""
    samples, seen, used = [], set(), defaultdict(set)
    for number, row in enumerate(sources, 2):
        sample = sample_from_source(row, number)
        if {sample["path"], sample["sha256"]} & seen:
            raise BuildError(f"Source table line {number}: repeated path or SHA256")
        seen.update({sample["path"], sample["sha256"]})
        reasons = []
        if sample["source"] in EXCLUDED_SOURCES:
            reasons.append(reason(EXCLUDED_SOURCES[sample["source"]], "excluded",
                                  f"license {sample['license'] or UNKNOWN}; rights {sample['rights_status']}",
                                  "ruling of 2026-12-22"))
        strict = STRICT_LABELS.get(sample["source"], {}).get(sample["source_label"])
        if sample["source_label"] and strict is not None and strict != (CROP, sample["label"]):
            reasons.append(reason("label_mapping_mismatch", "quarantine",
                                  f"{sample['source_label']} does not map to {sample['label']}", "source table"))
        base, review, problems = apply_review(sample, reviews, labels, used)
        sample.update(base_status=base, review=review, reasons=reasons + problems,
                      fingerprint=fingerprints.lookup(sample))
        if sample["crop_box"] and not sample["fingerprint"]["crop_views"]:
            # The selected crop was never fingerprinted, so its near duplicates are unknown.
            sample["reasons"].append(reason(
                "crop_box_fingerprint_view_missing", "quarantine",
                f"no stored fingerprint of the selected crop box {sample['crop_box']}; the near-duplicate "
                "check cannot pass on the fingerprint of the whole image", "fingerprint stores"))
        sample.update(sample["fingerprint"]["meta"])
        if sample["organ"] != "leaf" and sample.pop("source_organ", "") == "leaf":
            sample["organ"], sample["organ_basis"] = "leaf", "fingerprint_record_source_organ"
        elif sample["organ"] == "leaf":
            sample["organ_basis"] = "source_table"
        elif "leaf_images/" in sample["path"] or "cornleafdiseasecollection/" in sample["path"].lower():
            sample["organ"], sample["organ_basis"] = "leaf", "source_folder_name"
        else:
            sample["organ_basis"] = UNKNOWN
        samples.append(sample)
    # Every review record must have been used for exactly one source row.
    for kind, records in (("field", reviews["field"]), ("plantwild", reviews["plantwild"]), ("fieldplant", reviews["fieldplant"])):
        unused = set(records) - used[kind]
        if unused:
            raise BuildError(f"The {kind} review has {len(unused)} record(s) that match no source row, for example {sorted(unused)[0]}")
    return samples


def apply_review(sample, reviews, labels, used) -> tuple[str, dict, list[dict]]:
    """Apply the review rule decided for the sample's source; an opposing vote waits for a ruling."""
    source, refs = sample["source"], reviews["refs"]
    unreviewed = {"review_type": "not_reviewed", "review_id": None, "record": None, "votes": [],
                  "decision": "pending", "why": "no per-image review is on record for this row",
                  "label_evidence_level": "author_label_unreviewed"}
    if source in FIELD_SOURCES:
        record = reviews["field"].get(sample["sha256"])
        if record is None:
            return "pending", unreviewed, [reason("blind_review_missing", "pending", "no blind conclusion", refs["field_review"])]
        used["field"].add(sample["sha256"])
        # opposition() hands back an empty problem list when nothing opposes; the sufficiency check follows it.
        return sufficiency(sample, *opposition(
            sample, *field_review(sample, record, refs["field_review"]), refs["field_review"]), refs["field_review"])
    if source == "plantwild_v1":
        record = reviews["plantwild"].get(sample["member"])
        if record is None:
            return "pending", unreviewed, [reason("blind_review_missing", "pending", "no blind conclusion", refs["plantwild_review"])]
        used["plantwild"].add(sample["member"])
        return sufficiency(sample, *opposition(
            sample, *plantwild_review(sample, record, refs["plantwild_review"]), refs["plantwild_review"]),
            refs["plantwild_review"])
    if source == "fieldplant-rf-v11":
        record = reviews["fieldplant"].get(sample["member"])
        if record is None:
            return "pending", unreviewed, [reason("fieldplant_review_missing", "pending", "no owner conclusion", refs["fieldplant_review"])]
        used["fieldplant"].add(sample["member"])
        return fieldplant_review(sample, record, refs["fieldplant_review"])
    if source in AUTOMATIC_SOURCES:
        return automatic_check(sample, labels, reviews["image_checker"], reviews["root"])
    return "pending", unreviewed, [reason("no_review_rule_for_source", "pending", "this source has no review rule yet", "ruling of 2026-12-22")]


def sufficiency(sample, base, review, problems, ref) -> tuple[str, dict, list[dict]]:
    """Check that the recorded evidence carries an accepting conclusion, by the rule of its source.

    A round without a verdict is no judgement and never an abstention. PlantWild v1 needs at
    least two real judgements: two supports, or one support and an explicit abstention. The field
    photo review was staged, round one covering every photo and the later rounds only those that
    disagreed or were special, so one supporting round carries a row. A kept row with less waits
    as review until it is reviewed again. An opposing vote is settled by a ruling only, which
    opposition() checks.
    """
    counted = Counter(vote["stance"] for vote in review["votes"])
    support, abstain = counted["support"], counted["abstain"]
    # PlantWild v1: two judgements at least, two supports or one support and one explicit abstention.
    enough = (support >= 2 or (support >= 1 and abstain >= 1)) if sample["source"] == "plantwild_v1" else (support >= 1)
    if base in TRAINABLE_STATUS and not enough:
        review["label_evidence_level"] = "machine_blind_vote_insufficient"
        problems.append(reason(
            "review_evidence_insufficient", "review",
            f"the recorded decision {review['decision']} rests on {support} supporting and {abstain} abstaining round(s); "
            f"this source needs {'two judgements, at least one of them supporting' if sample['source'] == 'plantwild_v1' else 'one supporting round'}",
            f"{ref}#{review['review_id']}"))
    return base, review, problems


def opposition(sample, base, review, ref) -> tuple[str, dict, list[dict]]:
    """An accepted row with an opposing vote has no settled ruling: it waits as review, not train."""
    opposing = [vote for vote in review["votes"] if vote["stance"] == "oppose"]
    if base not in TRAINABLE_STATUS or not opposing:
        return base, review, []
    review["label_evidence_level"] = "machine_blind_vote_opposed_pending_ruling"
    return base, review, [reason(
        "unresolved_opposing_vote", "review",
        f"{len(opposing)} round(s) oppose the source label while the recorded decision is {review['decision']}",
        f"{ref}#{review['review_id']}")]


# ---------------------------------------------------------------- proposal and fingerprints
def load_proposal(folder) -> dict:
    """Read a frozen deduplication proposal; only files listed in FROZEN.json are used."""
    folder = Path(folder)
    frozen_path = folder / "FROZEN.json"
    if not frozen_path.is_file():
        raise BuildError(f"Proposal is not frozen, FROZEN.json is missing: {folder}")
    frozen = read_json(frozen_path)
    outputs = frozen.get("output_sha256") or {}
    if not outputs:
        raise BuildError("FROZEN.json lists no output hashes")
    for name, sha in outputs.items():
        path = folder / name
        if not path.is_file() or file_digest(path) != sha:
            raise BuildError(f"Proposal file is missing or differs from FROZEN.json: {name}")
    if not frozen.get("parent_manifest") or not frozen.get("parent_manifest_sha256"):
        raise BuildError("FROZEN.json does not name the parent manifest and its hash")

    def table(*names):
        return next((read_csv(folder / name) for name in names if name in outputs), None)

    rows = table("sources.csv", "manifest.csv")
    if rows is None:
        raise BuildError(f"Proposal freezes neither sources.csv nor manifest.csv: {folder}")
    quarantined, merges, false_positives = table("quarantine.csv") or [], table("group-merges.csv") or [], table("adjudicated-false-positives.csv", "cross-label-review.csv") or []
    return {
        "folder": folder.as_posix(), "frozen": frozen,
        "groups": index_unique(rows, lambda r: r["sha256"], "proposal table"),
        "quarantine": index_unique(quarantined, lambda r: r["sha256"], "proposal quarantine"),
        "merges": merges,
        "false_positives": {frozenset((row.get("a_path") or row.get("a_sample_id"),
                                       row.get("b_path") or row.get("b_sample_id")))
                            for row in false_positives if row.get("decision") == "false_positive"},
        "alias_files": sorted(name for name in outputs if name == ALIAS_REGISTRY),
    }


def bind_inputs(samples, parent_rows, parent_path, proposal) -> None:
    """The source table must be the row-for-row metadata of the frozen parent manifest the proposal names."""
    frozen = proposal["frozen"]
    if file_digest(parent_path) != frozen["parent_manifest_sha256"]:
        raise BuildError(f"Parent manifest differs from the hash in FROZEN.json: {parent_path}")
    if frozen.get("parent_rows") is not None and frozen["parent_rows"] != len(parent_rows):
        raise BuildError("Parent manifest row count differs from FROZEN.json")
    parent = Counter(tuple(row.get(key, "") for key in TUPLE) for row in parent_rows)
    mine = Counter((s["path"], s["label"], s["group_declared"], s["sha256"], s["split"]) for s in samples)
    if parent != mine:
        raise BuildError("The source table is not the row-for-row metadata of the frozen parent manifest: "
                         f"{sum((parent - mine).values())} manifest row(s) and {sum((mine - parent).values())} source row(s) differ")
    by_sha = {sample["sha256"]: sample for sample in samples}
    for name, table in (("proposal table", proposal["groups"]), ("proposal quarantine", proposal["quarantine"])):
        for sha, row in table.items():
            sample = by_sha.get(sha)
            if sample is None or (row.get("path"), row.get("label"), row.get("split")) != (sample["path"], sample["label"], sample["split"]):
                raise BuildError(f"A {name} row does not match the source table: {row.get('path')}")
            # The frozen record must name the same origin and the same selected crop box. A row
            # whose crop box changed was not the image that was reviewed and frozen. A column a
            # frozen table does not carry (the held rows record no source id) cannot be compared,
            # except that a cropped row needs the frozen crop box.
            for column in FROZEN_SOURCE_COLUMNS:
                recorded = row.get(column)
                if (recorded is not None and recorded != sample[column]) or (
                        recorded is None and column == "crop_box" and sample[column]):
                    raise BuildError(f"A {name} row names another {column} than the source table: {row.get('path')}")
    for sample in samples:
        if sample["sha256"] not in proposal["groups"] and sample["sha256"] not in proposal["quarantine"]:
            raise BuildError(f"The proposal covers neither as kept nor as held: {sample['path']}")


def apply_proposal(samples, proposal) -> None:
    """Merged groups and holds come from the frozen proposal; development rows only record exposure."""
    by_sha = {sample["sha256"]: sample for sample in samples}
    by_path = {sample["path"]: sample for sample in samples}
    for sha, row in proposal["groups"].items():
        if row.get("group"):
            by_sha[sha]["group_near"] = row["group"]
    for sha, row in proposal["quarantine"].items():
        sample = by_sha[sha]
        entry = reason(row.get("reason") or "proposal_quarantine", "quarantine",
                       row.get("evidence") or UNKNOWN, f"{proposal['folder']}/quarantine.csv")
        if sample["split"] == "train":
            sample["reasons"].append(entry)
        else:
            sample["exposure"].append({"flag": "listed_in_proposal_quarantine", "reason": entry["code"], "evidence": entry["evidence"]})
    for row in proposal["merges"]:
        left, right = by_path.get(row.get("a_path")), by_path.get(row.get("b_path"))
        if left is None or right is None:
            raise BuildError(f"A merged pair names a row outside the source table: {row.get('a_path')}")
        left["near_edges"].add(right["sample_id"])
        right["near_edges"].add(left["sample_id"])
        if row.get("a_label") != row.get("b_label"):
            for sample in (left, right):
                sample["reasons"].append(reason("label_conflict_in_near_duplicate_pair", "quarantine",
                                                f"near duplicate carries {row.get('a_label')} and {row.get('b_label')}",
                                                f"{proposal['folder']}/group-merges.csv"))
    registry = registered_aliases(proposal, samples)
    for sample in samples:
        sample["registered_alias"] = registry.get(sample["sha256"])


def registered_aliases(proposal, samples) -> dict[str, dict]:
    """Rows of the frozen alias registry that pass every check, keyed by the training file's SHA256.

    A row restores its training file only when all four check columns are true and the row is a
    verified alias; any other row of the registry changes nothing. A verified row must name a
    source row as it is in the source table.
    """
    by_sha = {sample["sha256"]: sample for sample in samples}
    registry = {}
    for name in proposal["alias_files"]:
        for row in read_csv(Path(proposal["folder"]) / name):
            if any(row.get(column).lower() != "true" for column in ALIAS_CHECKS):
                continue
            if row.get("category") != ALIAS_CATEGORY or not row.get("disposition", "").startswith(ALIAS_DISPOSITION):
                continue
            sample = by_sha.get(row.get("training_sha256", ""))
            if sample is None or (sample["path"], sample["label"]) != (row.get("training_path"), row.get("training_label")):
                raise BuildError(f"{name}: a verified alias names a row outside the source table: {row.get('training_path')}")
            registry[sample["sha256"]] = {"registry": name, "evaluation_path": row.get("evaluation_path"),
                                          "evaluation_sha256": row.get("evaluation_sha256"),
                                          "evaluation_label": row.get("evaluation_label"),
                                          "training_sample_id": sample["sample_id"], "training_path": sample["path"],
                                          "training_sha256": sample["sha256"]}
    return registry


def registered_alias_hit(sample, protected_item) -> bool:
    """Whether a hit of a training row on a protected image is the registered alias pair itself.

    Isolation and the rescan share this one decision. The training row must be the one the
    registry names, the protected image must lie at the registered evaluation path, and its
    actual SHA256 must be the registered one. Any other hit of the same training row is a
    protected hit like any other.
    """
    registered = sample.get("registered_alias")
    return bool(registered) and (
        (sample["sample_id"], sample["path"], sample["sha256"]) == (
            registered["training_sample_id"], registered["training_path"], registered["training_sha256"])
        and bool(protected_item.get("sha256"))
        and (protected_item["path"], protected_item["sha256"]) == (registered["evaluation_path"], registered["evaluation_sha256"]))


class Fingerprints:
    """Existing fingerprint records only: by SHA256, archive member and path. Nothing is computed."""

    def __init__(self):
        self.by_sha, self.by_member, self.by_path = defaultdict(list), defaultdict(list), defaultdict(list)
        self.stores = []

    def add_store(self, path) -> None:
        origin = Path(path).as_posix()
        kept = 0
        with Path(path).open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("status") != "ok" or not phashes(record):
                    continue
                sha = record.get("sha256", "")
                if HEX64.fullmatch(sha):
                    known = self.by_sha[sha]
                    if known and known[0][1]["phash"] != record["phash"]:
                        raise BuildError(f"Fingerprint stores disagree for one image: {sha}")
                    self.by_sha[sha].append((origin, record))
                if record.get("archive") and record.get("member"):
                    self.by_member[(record["archive"], record["member"])].append((origin, record))
                key = record.get("key")
                paths = [key[5:]] if isinstance(key, str) and key.startswith("path:") else []
                paths += [p for p in [record.get("path"), *record.get("paths", [])] if isinstance(p, str)]
                for item in paths:
                    self.by_path[item.replace(chr(92), "/")].append((origin, record))
                kept += 1
        self.stores.append({"path": origin, "sha256": file_digest(path), "records_with_phash": kept})

    def lookup(self, sample) -> dict:
        found = list(self.by_sha.get(sample["sha256"], ()))
        if sample.get("member"):
            found += self.by_member.get((sample.get("archive", ""), sample["member"]), ())
        found += self.by_path.get(sample["path"].replace(chr(92), "/"), ())
        variants, origins, views = set(), set(), 0
        box = json.loads(sample["crop_box"]) if sample.get("crop_box") else None
        for origin, record in found:
            variants.update(phashes(record))
            origins.add(origin.rsplit("/", 1)[-1])
            if box is not None:
                for view in record.get("box_views", []):
                    if view.get("pixel_xyxy_after_exif") == box and phashes(view):
                        views += 1
                        variants.update(phashes(view))
        meta = {key: record[key] for _, record in found
                for key in ("collection_group", "region", "cultivar", "source_organ")
                if isinstance(record.get(key), str) and record[key]}
        return {"found": bool(found), "variants": sorted(variants), "origins": sorted(origins),
                "crop_views": views, "meta": meta}


def match_pairs(left, right, same_list=False) -> dict[tuple[int, int], int]:
    """Pair images with an identical SHA256 or with a near pHash, taking the smaller distance.

    The SHA256 match does not depend on any stored pHash, so it also pairs an image whose
    variants are missing with its byte copy. The near match compares every stored variant of
    both images within radius 6.
    """
    pairs, by_sha = {}, defaultdict(list)
    tree = NearIndex(NEAR_RADIUS)
    for j, item in enumerate(right):
        if item["sha"]:
            by_sha[item["sha"]].append(j)
        for value in item["variants"]:
            tree.add(value, str(j))
    for i, item in enumerate(left):
        found = {j: 0 for j in by_sha.get(item["sha"], ())}
        if item["variants"]:
            best: dict[int, int] = {}
            for value in item["variants"]:
                for other, distance in tree.query(value, NEAR_RADIUS).items():
                    best[int(other)] = min(distance, best.get(int(other), 65))
            for j, distance in best.items():
                found[j] = min(distance, found.get(j, 65))
        for j, distance in found.items():
            if not same_list or j > i:
                pairs[(i, j)] = distance
    return pairs


def items(samples) -> list[dict]:
    return [{"id": sample["sample_id"], "path": sample["path"], "sha": sample["sha256"],
             "variants": sample["fingerprint"]["variants"]} for sample in samples]


def scan(left, right, name, same_list=False) -> dict:
    pairs = match_pairs(left, right, same_list)
    return {"scan": name, "left_rows": len(left), "right_rows": len(right),
            "left_without_fingerprint": sum(not item["variants"] for item in left),
            "right_without_fingerprint": sum(not item["variants"] for item in right),
            "hit_pairs": len(pairs),
            "hits": [{"left": left[i]["id"], "right": right[j]["id"], "distance": distance,
                      "kind": "exact" if distance == 0 else "near"}
                     for (i, j), distance in sorted(pairs.items())]}


# ---------------------------------------------------------------- eligibility
def license_key(text) -> str:
    return re.sub(r"[\s-]+", "", text).upper()


def assess(sample, labels) -> None:
    """Derive training eligibility from every condition; only an eligible training row gets usage train."""
    statuses = [entry["status"] for entry in sample["reasons"]] + [sample["base_status"]]
    sample["status"] = max(statuses, key=STATUS_RANK.get)
    codes = {entry["code"] for entry in sample["reasons"]}
    rule = SOURCE_RULES.get(sample["source"])
    rights = sample["rights_status"] == "" or (
        sample["rights_status"] == "pending_review" and bool(rule and rule.get("pending_rights_admitted")))
    sample["trainable_checks"] = {
        "review_rule_passed": sample["base_status"] in TRAINABLE_STATUS,
        "review_evidence_sufficient": "review_evidence_insufficient" not in codes,
        "no_unresolved_opposition": "unresolved_opposing_vote" not in codes,
        "license_allows": sample["source"] not in EXCLUDED_SOURCES and bool(rule) and rights
                         and license_key(sample["license"]) == license_key(rule["license"]),
        "label_in_class_table": sample["label"] in labels,
        "organ_matches": sample["organ"] == "leaf",
        "quality_ok": "automatic_check_failed" not in codes,
        "no_unresolved_conflict": not bool(codes & CONFLICT_CODES),
        "not_near_protected_image": not bool(codes & PROTECT_CODES),
    }
    eligible = sample["status"] in TRAINABLE_STATUS and all(sample["trainable_checks"].values())
    if sample["split"] == "train" and eligible:
        sample["usage"] = "train"
    elif sample["split"] == "val" and sample["status"] != "excluded":
        # Development validation keeps every row that is not excluded and carries its status.
        sample["usage"] = "dev"
    else:
        sample["usage"] = "reference"
    sample["trainable"] = sample["usage"] == "train"


# ---------------------------------------------------------------- protection
DIRECT = "near_duplicate_or_same_group_as_protected_image"
ASSOCIATED = "associated_with_protected_near_duplicate"


def sample_tokens(sample) -> tuple:
    return tuple(token for token in (("group", sample["group_near"]), ("group", sample["group_declared"]),
                                     ("sha", sample["sha256"]), ("parent", sample["parent_token"])) if token[1])


def protect_training(samples, protected, proposal, report) -> None:
    """Protective holds spread over every training-side row before candidates are filtered.

    The relations are built first, over all training-side rows that are not excluded by their
    source: same parent image, identical bytes, pairs the proposal merged and near pairs found
    here (pairs adjudicated as false positives are not near relations). A row that is itself a
    near duplicate of a protected image, or that the frozen proposal holds, is a seed, and every
    row connected to a seed is held with it. A training row is not held for the registered alias
    pair it belongs to, a copy of it in an external evaluation list; it is recorded as exposed.
    Every other image it hits there is a protected hit that holds it.
    """
    side = [s for s in samples if s["split"] == "train" and s["source"] not in EXCLUDED_SOURCES]
    index = {sample["sample_id"]: n for n, sample in enumerate(side)}
    union, tokens = Components(len(side)), {}
    for n, sample in enumerate(side):
        for token in (("sha", sample["sha256"]), ("parent", sample["parent_token"])):
            if token[1]:
                union.join(n, tokens.setdefault(token, n))
        for other in sample["near_edges"]:
            if other in index:
                union.join(n, index[other])
    left = items(side)
    for i, j in match_pairs(left, left, same_list=True):
        pair = frozenset((side[i]["path"], side[j]["path"]))
        if pair in proposal["false_positives"]:
            report["adjudicated_false_positives"].append({"a": side[i]["sample_id"], "b": side[j]["sample_id"]})
            continue
        union.join(i, j)
    seeds = defaultdict(list)
    dev_tokens = {token for sample in samples if sample["usage"] == "dev" for token in sample_tokens(sample)}
    for name, right in protected:
        for (i, j), distance in match_pairs(left, right).items():
            hit = {"protected_list": name, "protected": right[j]["id"], "protected_path": right[j]["path"], "distance": distance}
            if name.startswith("external_evaluation") and registered_alias_hit(side[i], right[j]):
                side[i]["exposure"].append({"flag": "registered_alias_in_external_evaluation",
                                            **side[i]["registered_alias"], **hit})
            else:
                seeds[i].append(hit)
    for n, sample in enumerate(side):
        if any(token in dev_tokens for token in sample_tokens(sample)):
            seeds[n].append({"protected_list": "development_validation_group", "protected": UNKNOWN,
                             "protected_path": UNKNOWN, "distance": UNKNOWN})
        if any(entry["evidence"].endswith("/quarantine.csv") for entry in sample["reasons"]):
            seeds[n].append({"protected_list": "proposal_quarantine", "protected": UNKNOWN,
                             "protected_path": UNKNOWN, "distance": UNKNOWN})
        if not sample["fingerprint"]["variants"]:
            sample["reasons"].append(reason("fingerprint_missing", "quarantine",
                                            "no cached fingerprint; the near-duplicate check cannot pass",
                                            "fingerprint stores"))
    roots = {union.find(n) for n in seeds}
    for n, sample in enumerate(side):
        if n in seeds:
            hits = [hit for hit in seeds[n] if hit["protected_list"] != "proposal_quarantine"]
            if hits:
                sample["reasons"].append(reason(
                    DIRECT, "quarantine", "this image is a near duplicate of a protected image or shares a group "
                    "with the development validation set",
                    ", ".join(sorted({f"{hit['protected']} ({hit['protected_list']})" for hit in hits}))))
            report["protection_holds"].append({"train": sample["sample_id"], "kind": "direct", "hits": seeds[n]})
        elif union.find(n) in roots:
            sample["reasons"].append(reason(
                ASSOCIATED, "quarantine",
                "connected through the same parent image, identical bytes or a near pair to a held training image",
                "rescan.json protection_holds"))
            report["protection_holds"].append({"train": sample["sample_id"], "kind": "associated", "hits": []})


def expose_development(samples, protected, report) -> None:
    """Development rows keep their review status; protected images near them are recorded as exposure."""
    dev = [sample for sample in samples if sample["usage"] == "dev"]
    for name, right in protected:
        if not name.startswith(("sealed_test", "external_evaluation")):
            continue
        kind = "sealed_test" if name == "sealed_test" else "external_evaluation"
        for (i, j), distance in match_pairs(items(dev), right).items():
            entry = {"flag": f"near_or_identical_copy_in_{kind}", "protected_list": name,
                    "protected": right[j]["id"], "protected_path": right[j]["path"], "distance": distance}
            dev[i]["exposure"].append(entry)
            report["development_exposure"].append({"development": dev[i]["sample_id"], **entry})


def split_capture_groups(samples) -> list[dict]:
    """Training rows sharing an original capture group must land in a single merged group."""
    merged = defaultdict(set)
    for sample in samples:
        if sample["usage"] == "train":
            merged[sample["group_declared"]].add(sample["group_near"])
    return [{"group_declared": group, "merged_groups": sorted(groups)}
            for group, groups in sorted(merged.items()) if len(groups) > 1]


def unmerged_near_pairs(samples, proposal) -> tuple[list[dict], list[dict]]:
    """Near pairs among training rows that sit in different groups; adjudicated false positives are exempt."""
    train = [sample for sample in samples if sample["usage"] == "train"]
    left = items(train)
    unmerged, exempted = [], []
    for (i, j), distance in sorted(match_pairs(left, left, same_list=True).items()):
        pair = {"a": train[i]["sample_id"], "b": train[j]["sample_id"], "distance": distance}
        if frozenset((train[i]["path"], train[j]["path"])) in proposal["false_positives"]:
            exempted.append(pair)
        elif train[i]["group_near"] != train[j]["group_near"]:
            unmerged.append(pair)
    return unmerged, exempted


def without_fingerprints(samples, protected) -> dict:
    """Images on either side that no fingerprint store covers; a formal build cannot pass with any."""
    return {
        "training_side": [s["sample_id"] for s in samples if s["split"] == "train"
                          and s["source"] not in EXCLUDED_SOURCES and not s["fingerprint"]["variants"]],
        "development": [s["sample_id"] for s in samples if s["usage"] == "dev" and not s["fingerprint"]["variants"]],
        "protected": {name: sum(not item["variants"] for item in right) for name, right in protected
                      if name != "development_validation" and any(not item["variants"] for item in right)},
    }


def assemble(sources, reviews, proposal, labels, fingerprints, protected) -> tuple[list[dict], dict]:
    """Bound inputs, the frozen proposal and a fresh near-duplicate scan yield the final rows."""
    samples = build_samples(sources, reviews, labels, fingerprints, reviews["image_checker"])
    bind_inputs(samples, reviews["parent_rows"], reviews["parent_path"], proposal)
    apply_proposal(samples, proposal)
    for sample in samples:
        assess(sample, labels)
    report = {"protection_holds": [], "development_exposure": [], "adjudicated_false_positives": [],
              "without_fingerprint": {}}
    protected = [*protected.items(), ("development_validation", items(
        [sample for sample in samples if sample["usage"] == "dev"]))]
    protect_training(samples, protected, proposal, report)
    expose_development(samples, protected, report)
    report["without_fingerprint"] = without_fingerprints(samples, protected)
    for sample in samples:
        assess(sample, labels)
    return samples, report


# ---------------------------------------------------------------- evaluation lists and statistics
DATETIME = re.compile(r"^(\d{4}):(\d{2}):(\d{2}) (\d{2}:\d{2}:\d{2})")


def map_evaluation(lists, samples, fingerprints) -> list[dict]:
    """Say for every evaluation row whether it is a current manifest row or an unused original."""
    entries = {}
    for name, rows in lists:
        for number, row in enumerate(rows, 2):
            entry = entries.setdefault(row["path"], {
                "path": row["path"], "evaluation_lists": [], "image_id": row.get("image_id") or UNKNOWN,
                "evaluation_role": row.get("evaluation_role") or UNKNOWN, "source_labels": row.get("source_labels") or UNKNOWN,
                "pixel_sha256": row.get("pixel_sha256") or UNKNOWN, "capture_datetime": row.get("capture_datetime") or UNKNOWN,
                "duplicate_of": row.get("duplicate_of") or ""})
            entry["evaluation_lists"].append({"list": name, "line": number})
    by_path = {sample["path"]: sample for sample in samples}
    for entry in entries.values():
        sample = by_path.get(entry["path"])
        if sample is not None:
            entry.update(role="current_manifest_row", sample_id=sample["sample_id"], split=sample["split"],
                         usage=sample["usage"], status=sample["status"], review_status=sample["review"]["decision"])
            continue
        found = fingerprints.by_path.get(entry["path"].replace(chr(92), "/"), ())
        duplicate = by_path.get(entry["duplicate_of"])
        entry.update(role="not_in_current_manifest", sample_id=UNKNOWN, split=UNKNOWN, usage=UNKNOWN, status=UNKNOWN,
                     review_status=UNKNOWN, fingerprint="found_by_path" if found else "missing",
                     pixel_identical_to=(f"{duplicate['sample_id']} ({duplicate['split']}, {duplicate['usage']}, "
                                         f"{duplicate['status']})") if duplicate else UNKNOWN)
    return [entries[path] for path in sorted(entries)]


def expected_draws(train) -> dict:
    """Draws per image per epoch when classes and the groups inside each class are sampled evenly.

    An epoch keeps the training row count N. Every class receives N/K draws, every group inside a
    class an equal share of them, and every image inside a group an equal share of its group.
    """
    by_label = defaultdict(list)
    for sample in train:
        by_label[sample["label"]].append(sample)
    total, per_image, per_class = len(train), [], {}
    for label, rows in sorted(by_label.items()):
        sizes = Counter(sample["group_near"] for sample in rows)
        draws = total / len(by_label) / len(sizes)
        per_class[label] = {"rows": len(rows), "groups": len(sizes), "largest_group": max(sizes.values()),
                            "draws_per_group": round(draws, 4),
                            "most_drawn_image": round(draws / min(sizes.values()), 4),
                            "least_drawn_image": round(draws / max(sizes.values()), 4)}
        per_image.extend(draws / size for size in sizes.values() for _ in range(size))
    return {"epoch_rows": total, "classes": len(by_label), "per_class": per_class,
            "max_draws_of_one_image": round(max(per_image), 4) if per_image else 0,
            "mean_draws_of_one_image": round(sum(per_image) / len(per_image), 4) if per_image else 0}


def compute_stats(samples, report) -> dict:
    def counted(rows, *keys):
        return {"|".join(values): count for values, count in sorted(
            Counter(tuple(sample[key] for key in keys) for sample in rows).items())}

    def nested(rows):
        return {label: dict(sorted(Counter(sample["source"] for sample in rows if sample["label"] == label).items()))
                for label in sorted({sample["label"] for sample in rows})}

    usage = {name: [sample for sample in samples if sample["usage"] == name] for name in ("train", "dev", "reference")}
    by_status = {name: [sample for sample in samples if sample["status"] == name]
                 for name in ("quarantine", "excluded", "review", "pending")}
    shares = {}
    for label, sources in nested(usage["train"]).items():
        rows = sum(sources.values())
        shares[label] = {source: round(count / rows, 4) for source, count in sources.items()}
    return {
        "rows": len(samples), "trainable_rows": len(usage["train"]),
        "usage_counts": {name: len(rows) for name, rows in usage.items()},
        "status_counts": dict(sorted(Counter(sample["status"] for sample in samples).items())),
        "status_by_original_split": counted(samples, "split", "status"),
        "train_rows_by_label_source": nested(usage["train"]),
        "train_source_share_within_label": shares,
        "dev_rows_by_label_source": nested(usage["dev"]),
        "dev_status_by_source": counted(usage["dev"], "source", "status"),
        "dev_rows_with_exposure_flags": len({entry["development"] for entry in report["development_exposure"]}),
        "quarantine_rows_by_label_source": nested(by_status["quarantine"]),
        "quarantine_rows_by_source_status": counted(by_status["quarantine"], "source", "split"),
        "quarantine_reason_codes": dict(sorted(Counter(entry["code"] for sample in by_status["quarantine"]
                                                       for entry in sample["reasons"]).items())),
        "review_rows_by_label_source": nested(by_status["review"]),
        "review_reason_codes": dict(sorted(Counter(entry["code"] for sample in by_status["review"]
                                                    for entry in sample["reasons"]).items())),
        "pending_rows_by_source": dict(sorted(Counter(sample["source"] for sample in by_status["pending"]).items())),
        "excluded_rows_by_label_source": nested(by_status["excluded"]),
        "train_groups_by_label": {label: len({sample["group_near"] for sample in usage["train"] if sample["label"] == label})
                                  for label in nested(usage["train"])},
        "train_rows_with_fewer_than_two_support_votes": sum(
            sum(vote["stance"] == "support" for vote in sample["review"]["votes"]) < 2 for sample in usage["train"]),
        "group_balanced_sampling": expected_draws(usage["train"]),
        "protection_holds": dict(Counter(entry["kind"] for entry in report["protection_holds"])),
        "registered_aliases_in_training": sorted(sample["sample_id"] for sample in usage["train"] if sample["registered_alias"]),
        "automatic_checks": {"note": AUTOMATIC_NOTE, **counted(
            [sample for sample in samples if sample["source"] in AUTOMATIC_SOURCES], "split", "status")},
    }


# ---------------------------------------------------------------- output
def manifest_row(sample, context) -> dict:
    review, fingerprint = sample["review"], sample["fingerprint"]
    stances_ = Counter(vote["stance"] for vote in review["votes"])
    return {
        "sample_id": sample["sample_id"], "parent_image_id": sample["parent_image_id"],
        "source_version": sample["source"],
        "source_locator": f"{sample['archive']}::{sample['member']}" if sample["member"] else sample["path"],
        "archive": sample["archive"] or UNKNOWN, "member": sample["member"] or UNKNOWN,
        "source_label": sample["source_label"] or UNKNOWN, "source_split": sample["source_split"] or UNKNOWN,
        "license": sample["license"] or UNKNOWN, "rights_status": sample["rights_status"] or UNKNOWN,
        "path": sample["path"], "crop_box": sample["crop_box"] or UNKNOWN,
        "sha256": sample["sha256"],
        "phash": [f"{value:016x}" for value in fingerprint["variants"]] or UNKNOWN,
        "phash_algorithm": PHASH_ALGORITHM if fingerprint["variants"] else UNKNOWN,
        "phash_origins": fingerprint["origins"] or UNKNOWN,
        "group_declared": sample["group_declared"], "group_near": sample["group_near"],
        "capture_date": sample.get("capture_date", UNKNOWN), "field_location": sample.get("region", UNKNOWN),
        "collection_group": sample.get("collection_group", UNKNOWN), "cultivar": sample.get("cultivar", UNKNOWN),
        "label": sample["label"], "crop": CROP, "organ": sample["organ"], "organ_basis": sample["organ_basis"],
        "disease": "none" if sample["label"] == "healthy" else sample["label"],
        "label_mapping_version": context["label_mapping_version"],
        "capture_type": review.get("capture_type", UNKNOWN),
        "quality": ("decode_ok" if sample["auto_check"]["decoded"] else "not_decodable") if sample["auto_check"] else UNKNOWN,
        "symptoms": review.get("symptoms", UNKNOWN),
        "blind_reviewed": review["review_type"] == "blind_label_hidden_vote",
        "review_id": review.get("review_id") or UNKNOWN,
        "review_ref": f"{context['review_file']}#{sample['sample_id']}",
        "votes": review["votes"], "votes_support": stances_["support"], "votes_oppose": stances_["oppose"],
        "votes_abstain": stances_["abstain"], "reviewer": review.get("reviewer", UNKNOWN),
        "reviewed_at": review.get("reviewed_at", UNKNOWN), "decision_basis": review["review_type"],
        "decision_reason": review["why"], "label_evidence_level": review["label_evidence_level"],
        "auto_check": sample["auto_check"] or UNKNOWN,
        "status": sample["status"], "status_reasons": sample["reasons"],
        "trainable": sample["trainable"], "trainable_checks": sample["trainable_checks"],
        "split": sample["split"], "usage": sample["usage"],
        "registered_alias": sample["registered_alias"] or UNKNOWN,
        **({"usage_if_valid": sample["usage_if_valid"]} if context["diagnostic"] else {}),
        "exposure_flags": sample["exposure"],
        "exposure_history": (f"listed as a {sample['split']} row of the previous multisource manifest; "
                             "that manifest is referenced by the existing maize-archive training configurations"),
        "exposure_version": context["previous_manifest"],
        "diagnostic": context["diagnostic"],
    }


def review_row(sample, context) -> dict:
    review = sample["review"]
    stances_ = Counter(vote["stance"] for vote in review["votes"])
    return {
        "sample_id": sample["sample_id"], "source": sample["source"], "path": sample["path"],
        "sha256": sample["sha256"], "label": sample["label"], "split": sample["split"],
        **review, "votes_support": stances_["support"], "votes_oppose": stances_["oppose"],
        "votes_abstain": stances_["abstain"], "final_status": sample["status"], "final_usage": sample["usage"],
        "final_reasons": [entry["code"] for entry in sample["reasons"]],
        "review_file": context["review_file"], "source_files": context["source_files"],
        "diagnostic": context["diagnostic"],
    }


def quarantine_row(sample, context) -> dict:
    return {
        "sample_id": sample["sample_id"], "path": sample["path"], "sha256": sample["sha256"],
        "source": sample["source"], "label": sample["label"], "split": sample["split"],
        "status": sample["status"], "usage": sample["usage"], "reasons": sample["reasons"],
        "review_ref": f"{context['review_file']}#{sample['sample_id']}",
        "review_decision": sample["review"]["why"], "diagnostic": context["diagnostic"],
    }


def group_crossings(samples) -> list[dict]:
    """Tokens that put one parent image, byte copy or group on both sides of train and dev."""
    sides = {"train": defaultdict(list), "dev": defaultdict(list)}
    for sample in samples:
        if sample["usage"] in sides:
            for token in sample_tokens(sample):
                sides[sample["usage"]][token].append(sample["sample_id"])
    return [{"kind": kind, "value": value, "train": train, "dev": sides["dev"][(kind, value)]}
            for (kind, value), train in sorted(sides["train"].items()) if (kind, value) in sides["dev"]]


def rescan(samples, protected, report, proposal) -> dict:
    train = [sample for sample in samples if sample["usage"] == "train"]
    dev = [sample for sample in samples if sample["usage"] == "dev"]
    left, right = items(train), items(dev)
    by_id = {sample["sample_id"]: sample for sample in train}
    protected_by_scan = {f"train x {name}": {item["id"]: item for item in right_list} for name, right_list in protected}
    scans = [scan(left, right_list, f"train x {name}") for name, right_list in protected]
    scans.append(scan(left, left, "train x train", same_list=True))
    scans += [scan(right, right_list, f"dev x {name}") for name, right_list in protected
              if name == "sealed_test" or name.startswith("external_evaluation")]
    for entry in scans:
        # The same pair-wise decision as in protect_training(): only the registered pair is an alias hit.
        protected_by_id = protected_by_scan.get(entry["scan"], {})
        entry["registered_alias_hits"] = [
            hit for hit in entry["hits"] if hit["left"] in by_id and hit["right"] in protected_by_id
            and entry["scan"].startswith("train x external_evaluation")
            and registered_alias_hit(by_id[hit["left"]], protected_by_id[hit["right"]])]
        entry["other_hits"] = len(entry["hits"]) - len(entry["registered_alias_hits"])
    crossings = group_crossings(samples)
    unmerged, exempted = unmerged_near_pairs(samples, proposal)
    split = split_capture_groups(samples)
    return {"radius": NEAR_RADIUS, "method": "identical SHA256, or the minimum Hamming distance over every stored pHash variant on both sides, within radius 6; the sealed test set, external evaluation lists and earlier validation lists are read only",
            "scans": scans, "adjudicated_false_positives_exempt": exempted,
            "protection_holds": report["protection_holds"], "development_exposure": report["development_exposure"],
            "checks": {
                "train_hits_protected_images": sum(entry["other_hits"] for entry in scans if entry["scan"].startswith("train x ") and entry["scan"] != "train x train"),
                "registered_alias_hits_in_external_evaluation_lists": sum(len(entry["registered_alias_hits"]) for entry in scans),
                "train_internal_near_pairs_outside_one_group": len(unmerged),
                "train_internal_near_pairs_outside_one_group_detail": unmerged,
                "original_capture_groups_split_among_training_rows": len(split),
                "original_capture_groups_split_among_training_rows_detail": split,
                "train_dev_group_crossings": len(crossings),
                "train_dev_group_crossings_detail": crossings,
                "excluded_or_quarantined_rows_in_train": sum(sample["usage"] == "train" and sample["status"] != "accepted_proxy"
                                                             and sample["status"] != "verified" for sample in samples),
                "images_without_fingerprint": {name: len(values) if isinstance(values, list) else values
                                               for name, values in report["without_fingerprint"].items()},
            }}


def to_jsonl(rows) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def to_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1) + "\n"


def external_items(pairs, fingerprints) -> list[dict]:
    """Protected images that are not manifest rows; fingerprints come from the stores by path or SHA256.

    ``sha256`` is the SHA256 the stores hold for the image, when every record of it names the
    same one; an image the stores do not agree on has none and is never a registered alias.
    """
    items_ = []
    for path, sha in pairs:
        found = list(fingerprints.by_sha.get(sha, ())) + list(fingerprints.by_path.get(path, ()))
        variants = sorted({value for _, record in found for value in phashes(record)})
        actual = {value for value in [sha, *(record.get("sha256") for _, record in found)] if HEX64.fullmatch(value or "")}
        items_.append({"id": f"{Path(path).name}@{sha[:16]}" if sha else f"{path}@path", "path": path, "sha": sha,
                       "sha256": next(iter(actual)) if len(actual) == 1 else "", "variants": variants})
    return items_


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=ROOT, help="repository holding the inputs and receiving data/")
    for key in ("sources", "field_review", "plantwild_review", "plantwild_meta", "fieldplant_review", "proposal",
                "labels", "sealed_test", "sealed_test_root"):
        parser.add_argument(f"--{key.replace('_', '-')}", default=DEFAULTS[key])
    parser.add_argument("--parent-manifest", default=None, help="default: the manifest named in FROZEN.json")
    for key in ("evaluation", "legacy_validation", "fingerprints"):
        parser.add_argument(f"--{key.replace('_', '-')}", action="append",
                            help="repeatable; given values replace the default list")
    parser.add_argument("--version", required=True, help="dataset version, vYYYYMMDD-NN")
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--allow-invalid", action="store_true",
                        help="diagnostic build: record invalid findings instead of stopping, write only under "
                             f"{DIAGNOSTIC_FOLDER} and mark every row as not trainable")
    parser.add_argument("--force", action="store_true", help="replace a formal version built from other inputs")
    options = parser.parse_args(argv)
    for key in ("evaluation", "legacy_validation", "fingerprints"):
        setattr(options, key, getattr(options, key) or DEFAULTS[key])
    if not re.fullmatch(r"v\d{8}-\d{2}", options.version):
        raise BuildError("Version must be written vYYYYMMDD-NN")
    diagnostic = options.allow_invalid
    root = Path(options.root).resolve()
    pins = []

    def pinned(role, relative):
        # Arguments may use backslashes or be absolute; the record always names the file relative to the root.
        path = root / relative
        name = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
        pins.append({"role": role, "path": name, "sha256": file_digest(path)})
        return path

    labels, label_sha = load_labels(pinned("class_table", options.labels))
    fingerprints = Fingerprints()
    for store in options.fingerprints:
        fingerprints.add_store(pinned("fingerprint_store", store))
    refs = {key: pinned(f"{key}_record", getattr(options, key)).as_posix()
            for key in ("field_review", "plantwild_review", "fieldplant_review")}
    reviews = {
        "root": root, "image_checker": decode_check, "refs": refs,
        "field": load_field_review(pinned("field_review", options.field_review)),
        "plantwild": load_plantwild(pinned("plantwild_review", options.plantwild_review),
                                    pinned("plantwild_meta", options.plantwild_meta)),
        "fieldplant": load_fieldplant(pinned("fieldplant_review", options.fieldplant_review)),
    }
    proposal = load_proposal(pinned("dedup_proposal", f"{options.proposal}/FROZEN.json").parent)
    for name in proposal["frozen"]["output_sha256"]:
        pinned("dedup_proposal_file", f"{options.proposal}/{name}")
    parent = options.parent_manifest or proposal["frozen"]["parent_manifest"]
    reviews["parent_rows"] = read_csv(pinned("parent_manifest", parent))
    reviews["parent_path"] = root / parent
    sources = read_csv(pinned("source_table", options.sources))
    used = {row["path"] for row in sources}
    protected = {"sealed_test": external_items([
        (f"{options.sealed_test_root}/{row['path']}", row["sha256"])
        for row in read_csv(pinned("sealed_test", options.sealed_test)) if row["split"] == "test"], fingerprints)}
    for path in options.evaluation:
        name = Path(path).name
        protected[f"external_evaluation:{name}"] = external_items([
            (row["path"], "") for row in read_csv(pinned("evaluation_list", path)) if row["path"] not in used], fingerprints)
    for path in options.legacy_validation:
        name = f"{Path(path).parent.name}/{Path(path).name}"
        protected[f"legacy_validation:{name}"] = external_items([
            (row["path"], row["sha256"]) for row in read_csv(pinned("legacy_validation_list", path)) if row["split"] == "val"], fingerprints)

    samples, report = assemble(sources, reviews, proposal, labels, fingerprints, protected)
    evaluation = map_evaluation([(Path(path).name, read_csv(root / path)) for path in options.evaluation], samples, fingerprints)
    by_path = {sample["path"]: sample for sample in samples}
    for entry in evaluation:
        sample, match = by_path.get(entry["path"]), DATETIME.match(entry["capture_datetime"])
        if sample is not None and match:
            sample["capture_date"] = "-".join(match.group(1, 2, 3)) + " " + match.group(4)
    gap = [entry for entry in evaluation if entry["role"] == "not_in_current_manifest" and entry["fingerprint"] == "missing"]
    errors = {"original_capture_groups_split_among_training_rows": split_capture_groups(samples),
              "train_internal_near_pairs_outside_one_group": unmerged_near_pairs(samples, proposal)[0],
              "images_without_fingerprint": {name: values for name, values in report["without_fingerprint"].items() if values}}
    if any(errors.values()) and not diagnostic:
        raise BuildError("Invalid inputs; rebuild the deduplication proposal or complete the fingerprint stores and run "
                         "again, or pass --allow-invalid for a diagnostic build:\n"
                         + json.dumps({name: {"count": len(values) if isinstance(values, (list, dict)) else values,
                                              "first": values[:5] if isinstance(values, list) else values}
                                       for name, values in errors.items() if values}, ensure_ascii=False, indent=1))
    protected_lists = [*protected.items(), ("development_validation", items(
        [sample for sample in samples if sample["usage"] == "dev"]))]
    result = rescan(samples, protected_lists, report, proposal)
    checks = result["checks"]
    fatal = {name: checks[name] for name in ("train_hits_protected_images", "train_dev_group_crossings",
                                             "excluded_or_quarantined_rows_in_train") if checks[name]}
    if fatal:
        raise BuildError(f"The built manifest fails its own rescan: {fatal}")

    script = Path(__file__).resolve()
    identity = digest(json.dumps({"inputs": pins, "script": file_digest(script), "task": options.task,
                                  "diagnostic": diagnostic}, sort_keys=True).encode())
    if diagnostic:
        folder = root / DIAGNOSTIC_FOLDER / options.version
        review_path, quarantine_path = folder / "reviews.jsonl", folder / "quarantine.jsonl"
    else:
        folder = root / "data/datasets" / options.task / CROP / options.version
        review_path = root / "data/reviews" / CROP / f"{options.version}.jsonl"
        quarantine_path = root / "data/quarantine" / f"{CROP}-{options.version}.jsonl"
        previous = folder / "provenance.json"
        if (folder / ADMISSION_RECORD).exists() and (previous.is_file() and read_json(previous).get("identity") != identity
                                                     or options.force):
            # Signed admission records bind the content of this version; rebuilding it would leave
            # records that no longer describe the files next to them.
            raise BuildError(f"{folder / ADMISSION_RECORD} holds signed admission records; a version with "
                             "admission records cannot be rebuilt, choose a new --version")
        if previous.is_file() and read_json(previous).get("identity") != identity and not options.force:
            raise BuildError(f"{previous} was built from other inputs; choose a new --version or pass --force")
    context = {
        "label_mapping_version": f"{options.labels}@{label_sha[:12]}",
        "previous_manifest": f"{Path(parent).as_posix()} ({proposal['frozen']['parent_manifest_sha256'][:12]})",
        "review_file": review_path.relative_to(root).as_posix(),
        "source_files": {pin["role"]: {"path": pin["path"], "sha256": pin["sha256"]} for pin in pins
                         if pin["role"].endswith("_record")},
        "diagnostic": diagnostic,
    }
    for sample in samples:
        if diagnostic:
            # A diagnostic copy never offers a trainable row, whatever the findings would allow.
            sample["usage_if_valid"], sample["usage"], sample["trainable"] = sample["usage"], "reference", False
    manifest = [manifest_row(sample, context) for sample in samples]
    quarantined = [quarantine_row(sample, context) for sample in samples if sample["status"] in {"quarantine", "excluded"}]
    stats = compute_stats(samples, report)
    stats["evaluation_lists"] = {
        "rows": len(evaluation),
        "current_manifest_rows": sum(entry["role"] == "current_manifest_row" for entry in evaluation),
        "not_in_current_manifest": sum(entry["role"] != "current_manifest_row" for entry in evaluation),
        "originals_without_fingerprint": len(gap)}
    if diagnostic:
        stats["note"] = "Diagnostic copy: usage_counts count the rows that would be usable if the recorded findings were resolved; no row here is trainable."
    provenance = {
        "dataset": f"{options.task}/{CROP}/{options.version}", "crop": CROP, "task": options.task,
        "diagnostic": diagnostic, "training_admission": False, "identity": identity,
        "script": {"path": script.name, "sha256": file_digest(script)},
        "inputs": pins, "fingerprint_stores": fingerprints.stores,
        "proposal": {"folder": Path(options.proposal).as_posix(), "frozen": proposal["frozen"],
                     "alias_files": proposal["alias_files"]},
        "sealed_test": {"list": Path(options.sealed_test).as_posix(), "rows": len(protected["sealed_test"]),
                        "note": "read only for the rescan; not included in the manifest and not changed"},
        "rules": [
            "usage train needs every trainable condition and an accepted review status; usage dev keeps every validation row that is not excluded, with its review status",
            "review conclusions are copied as recorded; an accepted row with an opposing vote waits as review",
            "the review evidence must carry an accepting conclusion: PlantWild v1 keeps a row on two judgements "
            "(two supports, or one support and one explicit abstention), the staged field photo review on one "
            "supporting round; a round without a verdict is no judgement and a kept row with less waits as review",
            "rows without a blind review passed automatic checks only and stay pending",
            "a cropped row must name the same source, archive, member and crop box as the frozen source record, "
            "and its selected crop box must have a stored fingerprint view; a row without it is quarantined",
            "protective holds spread over all training-side rows through the same parent image, identical bytes and near pairs; development rows only record exposure",
            "a training row is not held for the registered alias pair it belongs to, a copy of it at the registered "
            "evaluation path with the registered SHA256 in an external evaluation list; it is recorded as exposed. "
            "Any other hit there holds it like any other protected hit",
        ],
        "validation_errors": errors,
        "rescan_checks": {name: value for name, value in checks.items() if not name.endswith("_detail")},
        "limitations": [
            "accepted_proxy means a machine-supported source label, not an expert diagnosis.",
            "This build never admits training; admission is a separate decision recorded in "
            f"{ADMISSION_RECORD} by ml/agrivision_ml/dataset_admission.py after an independent signature.",
        ],
    }
    outputs = {
        review_path: to_jsonl(review_row(sample, context) for sample in samples),
        folder / "manifest.jsonl": to_jsonl(manifest),
        quarantine_path: to_jsonl(quarantined),
        folder / "evaluation-list-map.jsonl": to_jsonl(evaluation),
        folder / "fingerprint-gap.jsonl": to_jsonl(gap),
        folder / "splits.json": to_json({
            "dataset": provenance["dataset"], "diagnostic": diagnostic, "training_admission": False,
            "training_allowed": False,  # the same statement as training_admission, under the entry's name
            "sealed_test": provenance["sealed_test"],
            **{name: [row["sample_id"] for row in manifest if row["usage"] == name] for name in ("train", "dev", "reference")}}),
        folder / "stats.json": to_json(stats),
        folder / "rescan.json": to_json({**result, "diagnostic": diagnostic}),
        folder / "provenance.json": to_json(provenance),
    }
    if not diagnostic:
        # The freeze record covers every file of the dataset directory except itself; a change to
        # any of them makes these hashes stale, which is what the training entry checks.
        outputs[folder / "freeze.json"] = to_json({
            "frozen": True, "version": options.version, "training_allowed": False, "method_approval": None,
            "files_sha256": {path.name: digest(text.encode("utf-8")) for path, text in outputs.items()
                             if path.parent == folder}})
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline=chr(10))
    print(json.dumps({"dataset": provenance["dataset"], "diagnostic": diagnostic, "rows": len(manifest),
                      "usage": {name: sum(row["usage"] == name for row in manifest) for name in ("train", "dev", "reference")},
                      "status": stats["status_counts"],
                      "validation_errors": {name: len(values) if isinstance(values, (list, dict)) else values
                                            for name, values in errors.items()},
                      "rescan": provenance["rescan_checks"], "fingerprint_gap": len(gap)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BuildError as error:
        print(f"build_maize_clean_manifest: {error}", file=sys.stderr)
        sys.exit(2)
