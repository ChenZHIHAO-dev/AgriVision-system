"""Build the cleaned maize disease manifest from recorded review decisions.

The build reads the current multisource source table, the blind and manual review
decisions, a frozen deduplication proposal and existing fingerprint records. It writes
the data 3.0 layout under ``<root>/data``: ``reviews/maize/<version>.jsonl``,
``datasets/<task>/maize/<version>/`` with ``manifest.jsonl``, ``splits.json``,
``stats.json`` and ``provenance.json``, and ``quarantine/maize-<version>.jsonl``.

It never opens an archive, computes an image fingerprint, moves or edits an input, and
every output keeps ``training_admission=false``. The proposal directory is an input, so a
regenerated proposal only needs the same command again.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO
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
# The code keeps task-specific disease adapters in ml/agrivision_ml/tasks/disease/<crop>.
TASK = "disease"
UNKNOWN = "unknown"
NEAR_RADIUS = 6
TUPLE = ("path", "label", "group", "sha256", "split")
TRAINABLE_STATUS = frozenset({"accepted_proxy", "verified"})
# Every recorded reason imposes a status; the most severe one is the final status.
STATUS_RANK = {"accepted_proxy": 0, "verified": 0, "pending_review": 1, "review": 1,
               "pending": 2, "quarantine": 3, "excluded": 4}
VOTE_TO_LABEL = {"none_or_healthy": "healthy", "gray_leaf_spot": "maize_gray_leaf_spot",
                 "northern_blight": "maize_northern_blight", "common_rust": "maize_common_rust"}
# Sources removed wholesale this round: source id -> reason code.
EXCLUDED_SOURCES = {"leafnet2-main": "source_license_unresolved"}
FIELD_SOURCES = frozenset({"pretoria-field-20237613-v1", "mendeley-w56xxnykcc-v1"})
AUTO_CHECK_SOURCES = frozenset({"plantvillage-maize-color"})
PHASH_ALGORITHM = "dct_phash_64bit_4variants(original,mirror,flip,rotate180)"
AUTO_CHECK_NOTE = "仅自动检查"
DEFAULTS = {
    "sources": "docs/local/overnight-20261220/data/archive-training-metadata/multisource/maize/sources.csv",
    "field-review": "docs/local/reviews/maize/field/final-decisions.json",
    "plantwild-review": "docs/local/reviews/maize/plantwild/final-decisions.json",
    "plantwild-meta": "docs/local/reviews/maize/plantwild/meta.json",
    "fieldplant-review": "docs/local/reviews/maize/fieldplant/review.csv",
    "proposal": "docs/local/reviews/maize/dedup-phash/maize-revised-proposal",
    "labels": "configs/labels/maize.json",
    "sealed-test": "data/maize/prepared/manifest.csv",
    "sealed-test-root": "data/maize/prepared/images",
    "evaluation": ["data/maize/evaluation/pretoria-field.csv",
                   "data/maize/evaluation/pretoria-field-single-supported.csv"],
    "legacy-validation": ["data/maize/prepared/manifest.csv", "data/maize/prepared-archive/manifest.csv",
                          "data/maize/prepared-field/manifest.csv", "data/maize/prepared-field/manifest-admitted.csv",
                          "data/maize/prepared-field/manifest-mobile.csv"],
    "fingerprints": [".cache/archive-intake/fingerprints.jsonl",
                     ".cache/archive-intake/protected-fingerprints.jsonl",
                     "docs/local/overnight-20261220/data/maize-healthy-local-fingerprints.jsonl"],
}


class BuildError(ValueError):
    """An input contradicts another input or a frozen identity; nothing is written."""


def read_csv(path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_records(path) -> list[dict]:
    """Read a JSON array or a JSONL file; review conclusions were written in both forms."""
    text = Path(path).read_text(encoding="utf-8-sig").lstrip()
    return json.loads(text) if text.startswith("[") else read_jsonl(path)


def file_digest(path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tally(votes, label) -> tuple[int, int, int]:
    """Count support, opposition and abstention for a source label.

    A vote naming another supported class opposes the label; unsure, unknown, a
    symptom outside the supported classes and a round without a verdict abstain.
    """
    support = oppose = abstain = 0
    for vote in votes:
        mapped = VOTE_TO_LABEL.get(vote or "")
        if mapped is None:
            abstain += 1
        elif mapped == label:
            support += 1
        else:
            oppose += 1
    return support, oppose, abstain


def vote_list(votes, prefix, ref) -> list[dict]:
    return [{"round": f"{prefix}{number}", "vote": vote or UNKNOWN, "ref": f"{ref}#{prefix}{number}"}
            for number, vote in enumerate(votes, 1)]


def review_tally(votes, label) -> dict:
    support, oppose, abstain = tally(votes, label)
    return {"votes_support": support, "votes_oppose": oppose, "votes_abstain": abstain}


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
    return index_unique(decisions, lambda d: d["member"], "PlantWild review")


def load_fieldplant(path) -> dict[str, dict]:
    """FieldPlant: the owner's manual conclusion per archive member."""
    by_member = {}
    for row in read_csv(path):
        member = row["原图在压缩包内的路径"]
        conclusion = row["结论(健康/有病害/不确定)"] or row.get("结论(健康/有病/不确定)", "")
        if member in by_member:
            raise BuildError(f"FieldPlant review: member reviewed twice: {member}")
        by_member[member] = {"id": row["编号"], "conclusion": conclusion, "note": row["看到的症状备注"],
                             "split": row["当前划分"], "label": row["当前标签"], "member": member}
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
        "license": row.get("license", ""), "rights_status": row.get("rights_status", "") or UNKNOWN,
        "organ": "leaf" if organ.startswith("leaf") else UNKNOWN,
        "group_near": row["group"], "base_status": "pending", "reasons": [], "review": None,
        "auto_check": None, "fingerprint": None,
    }


def reason(code, status, detail, evidence) -> dict:
    return {"code": code, "status": status, "detail": detail, "evidence": evidence}


def field_review(sample, record, ref) -> tuple[str, dict]:
    if (record["label"], record["split"], record["path"]) != (sample["label"], sample["split"], sample["path"]):
        raise BuildError(f"Field review {record['id']} does not match source line {sample['line']}")
    votes = [record.get(f"vote{number}") for number in (1, 2, 3)]
    why = record["why"]
    shot = UNKNOWN
    if why.startswith("拍摄类型不是叶片"):
        shot = why.split("：", 1)[1].split("/")[0]
    symptoms = sorted({vote for vote in votes if vote and vote != "none_or_healthy"}) or ["none"]
    return record["status"], {
        "review_type": "blind_label_hidden_vote", "review_id": record["id"], "record": record,
        "votes": [{"round": f"round_{number}", "vote": vote, "stance": stance,
                   "ref": f"{ref}#{record['id']}/vote{number}"}
                  for number, vote, stance in zip((1, 2, 3), votes, stances(votes, sample["label"])) if vote],
        "decision": record["status"], "why": why, "symptoms": symptoms, "capture_type": shot,
        "reviewer": "GLM-5.4 subagents, source label hidden", "reviewed_at": "2026-12-22",
        "label_evidence_level": "machine_blind_vote_proxy" if record["status"] == "accepted_proxy" else "author_label_proxy_unresolved",
    }


def stances(votes, label) -> list[str]:
    mapped = [VOTE_TO_LABEL.get(vote or "") for vote in votes]
    return ["abstain" if vote is None else "support" if vote == label else "oppose" for vote in mapped]


def plantwild_review(sample, record, ref) -> tuple[str, dict]:
    if VOTE_TO_LABEL.get(record["label"]) != sample["label"]:
        raise BuildError(f"PlantWild review {record['id']} does not match source line {sample['line']}")
    votes = [record.get(key) for key in "ABC"]
    types = [record.get(f"{key}type") for key in "ABC" if record.get(f"{key}type")]
    return PLANTWILD_DECISION[record["decision"]], {
        "review_type": "blind_label_hidden_vote", "review_id": record["id"], "record": record,
        "votes": [{"round": f"round_{key}", "vote": vote, "stance": stance, "image_type": record.get(f"{key}type"),
                   "ref": f"{ref}#{record['id']}/{key}"}
                  for key, vote, stance in zip("ABC", votes, stances(votes, sample["label"])) if vote],
        "decision": record["decision"], "why": record["why"], "symptoms": sorted({v for v in votes if v and v != "none_or_healthy"}) or ["none"],
        "capture_type": types[0] if types else UNKNOWN, "shot": record.get("shot") or UNKNOWN,
        "reviewer": UNKNOWN + " (blind rounds A/B/C; model version not recorded in the review file)",
        "reviewed_at": "2026-12-22",
        "label_evidence_level": "machine_blind_vote_proxy" if record["decision"] == "保留" else "author_label_proxy_unresolved",
    }


def fieldplant_review(sample, record) -> tuple[str, dict, list[dict]]:
    expected = "健康" if sample["label"] == "healthy" else "有病害"
    conclusion = record["conclusion"]
    review = {"review_type": "owner_manual_check", "review_id": record["id"], "record": record, "votes": [],
              "decision": conclusion, "why": record["note"], "symptoms": UNKNOWN, "capture_type": UNKNOWN,
              "reviewer": "owner, manual check of the selected crop; not an expert diagnosis",
              "reviewed_at": "2026-12-22", "label_evidence_level": "owner_manual_check_proxy"}
    if conclusion.startswith(expected):
        return "accepted_proxy", review, []
    if "不确定" in conclusion:
        return "review", review, [reason("fieldplant_conclusion_uncertain", "review", conclusion, record["id"])]
    return "quarantine", review, [reason("fieldplant_conclusion_conflicts", "quarantine", conclusion, record["id"])]


def automatic_check(sample, labels, image_checker, root) -> tuple[str, dict, list[dict]]:
    """PlantVillage rows had no per-image blind review: label table, decoding and identity only."""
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
    sample["auto_check"] = {"checks": ["label_in_class_table", "source_label_mapping", "file_decodes", "file_sha256_matches"],
             "decoded": decoded["decoded"], "sha256_matches": decoded["sha256_matches"],
                              "width": decoded["width"], "height": decoded["height"], "error": decoded["error"],
                              "problems": problems, "note": AUTO_CHECK_NOTE, "checked_at": "2026-12-22",
                              "near_duplicate_check": "see status_reasons and rescan.json"}
    if problems:
        return "quarantine", {"review_type": "automatic_check_only", "review_id": None, "record": None, "votes": [],
                              "decision": "quarantine", "why": "；".join(problems), "note": AUTO_CHECK_NOTE,
                              "label_evidence_level": "author_label_failed_automatic_check"}, [
            reason("automatic_check_failed", "quarantine", "；".join(problems), sample["path"])]
    return "pending_review", {"review_type": "automatic_check_only", "review_id": None, "record": None, "votes": [],
                              "decision": "pending_review", "why": AUTO_CHECK_NOTE, "note": AUTO_CHECK_NOTE,
                              "label_evidence_level": "author_label_auto_checked_only"}, []


# ---------------------------------------------------------------- proposal and fingerprints
CONFLICT_CODES = frozenset({"label_conflict_in_near_duplicate_pair"})
DEDUP_CODES = frozenset({"near_duplicate_or_same_group_as_protected_image", "fingerprint_missing"})


def load_proposal(folder) -> dict:
    """Read a frozen deduplication proposal; a file that differs from FROZEN.json is rejected."""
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
    table = next((read_csv(folder / name) for name in ("sources.csv", "manifest.csv") if (folder / name).is_file()), None)
    if table is None:
        raise BuildError(f"Proposal has neither sources.csv nor manifest.csv: {folder}")
    proposal = {"folder": folder.as_posix(), "frozen": frozen,
                "groups": index_unique(table, lambda r: r["sha256"], "proposal table"),
                "quarantine": {}, "merges": []}
    if (folder / "quarantine.csv").is_file():
        proposal["quarantine"] = index_unique(read_csv(folder / "quarantine.csv"), lambda r: r["sha256"], "proposal quarantine")
    if (folder / "group-merges.csv").is_file():
        proposal["merges"] = read_csv(folder / "group-merges.csv")
    return proposal


def apply_proposal(samples, proposal) -> None:
    by_sha = {sample["sha256"]: sample for sample in samples}
    for sha, row in proposal["groups"].items():
        if sha in by_sha and row.get("group"):
            by_sha[sha]["group_near"] = row["group"]
    for sha, row in proposal["quarantine"].items():
        if sha in by_sha:
            sample = by_sha[sha]
            sample["reasons"].append(reason(row.get("reason") or "proposal_quarantine", "quarantine",
                                            row.get("evidence") or UNKNOWN, f"{proposal['folder']}/quarantine.csv"))
    for row in proposal["merges"]:
        left, right = by_path(samples, row.get("a_path")), by_path(samples, row.get("b_path"))
        if left is None or right is None:
            continue
        left.setdefault("near_edges", set()).add(right["sample_id"])
        right.setdefault("near_edges", set()).add(left["sample_id"])
        if row.get("a_label") != row.get("b_label"):
            detail = f"near duplicate carries {row.get('a_label')} and {row.get('b_label')}"
            for sample in (left, right):
                sample["reasons"].append(reason("label_conflict_in_near_duplicate_pair", "quarantine", detail,
                                                f"{proposal['folder']}/group-merges.csv"))


def by_path(samples, path):
    return next((sample for sample in samples if sample["path"] == path), None)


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
                paths = [record["key"][5:] for key in (record.get("key"),) if isinstance(key, str) and key.startswith("path:")]
                paths += [p for p in [record.get("path"), *record.get("paths", [])] if isinstance(p, str)]
                for item in paths:
                    self.by_path[item.replace("\\", "/")].append((origin, record))
                kept += 1
        self.stores.append({"path": origin, "records_with_phash": kept})

    def lookup(self, sample) -> dict:
        found = list(self.by_sha.get(sample["sha256"], ()))
        if sample.get("member"):
            found += self.by_member.get((sample.get("archive", ""), sample["member"]), ())
        found += self.by_path.get(sample["path"].replace("\\", "/"), ())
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


def near_pairs(left, right, same_list=False) -> dict[tuple[int, int], int]:
    """Minimum Hamming distance over every stored pHash variant of both images, radius 6."""
    tree = NearIndex(NEAR_RADIUS)
    for j, item in enumerate(right):
        for value in item["variants"]:
            tree.add(value, str(j))
    pairs = {}
    for i, item in enumerate(left):
        if not item["variants"]:
            continue
        best: dict[int, int] = {}
        for value in item["variants"]:
            for other, distance in tree.query(value, NEAR_RADIUS).items():
                best[int(other)] = min(distance, best.get(int(other), 65))
        for j, distance in best.items():
            if same_list and j <= i:
                continue
            pairs[(i, j)] = 0 if item["sha"] and item["sha"] == right[j]["sha"] else distance
    return pairs


def items(samples) -> list[dict]:
    return [{"id": sample["sample_id"], "path": sample["path"], "sha": sample["sha256"],
             "variants": sample["fingerprint"]["variants"]} for sample in samples]


def scan(left, right, name, same_list=False) -> dict:
    pairs = near_pairs(left, right, same_list)
    return {"scan": name, "left_rows": len(left), "right_rows": len(right),
            "left_without_fingerprint": sum(not item["variants"] for item in left),
            "right_without_fingerprint": sum(not item["variants"] for item in right),
            "hit_pairs": len(pairs),
            "hits": [{"left": left[i]["id"], "right": right[j]["id"], "distance": distance,
                      "kind": "exact" if distance == 0 else "near"}
                     for (i, j), distance in sorted(pairs.items())]}


# ---------------------------------------------------------------- assembly
def finalize(sample, labels) -> None:
    """Derive status, usage and the trainable flag; status and usage are recorded apart."""
    statuses = [entry["status"] for entry in sample["reasons"]] + [sample["base_status"]]
    sample["status"] = max(statuses, key=STATUS_RANK.get)
    if sample["status"] == "excluded" or sample["split"] not in {"train", "val"}:
        usage = "reference"
    elif sample["split"] == "train":
        usage = "train" if sample["status"] in TRAINABLE_STATUS else "reference"
    else:
        # Development validation keeps every row that is not excluded and carries its status.
        usage = "dev"
    codes = {entry["code"] for entry in sample["reasons"]}
    held = usage != "train"
    sample["usage"] = usage
    sample["trainable_checks"] = {
        "review_status_accepted": sample["status"] in TRAINABLE_STATUS,
        "license_allows": bool(sample["license"]) and sample["source"] not in EXCLUDED_SOURCES,
        "label_in_class_table": sample["label"] in labels,
        "organ_matches": sample["organ"] == "leaf",
        "no_unresolved_conflict": not bool(codes & CONFLICT_CODES),
        "dedup_and_grouping_passed": None if held else not bool(codes & DEDUP_CODES),
        "not_in_protected_set": None if held else not bool(codes & DEDUP_CODES),
        "usage_is_train": usage == "train",
    }
    sample["trainable"] = all(value is True for value in sample["trainable_checks"].values())


def protect_training(samples, protected, report) -> None:
    """Keep every protected image; hold training candidates associated with one of them.

    Association follows the proposal's merged pairs, near pairs found here, identical bytes and
    the same parent image. A candidate without a cached fingerprint cannot pass the check.
    """
    for _ in range(len(samples) + 1):
        candidates = [s for s in samples if s["split"] == "train" and not held(s)]
        index = {sample["sample_id"]: n for n, sample in enumerate(candidates)}
        union, tokens = Components(len(candidates)), {}
        for n, sample in enumerate(candidates):
            for token in (("sha", sample["sha256"]), ("parent", sample["parent_token"])):
                if token[1]:
                    union.join(n, tokens.setdefault(token, n))
            for other in sample.get("near_edges", ()):
                if other in index:
                    union.join(n, index[other])
        left = items(candidates)
        for i, j in near_pairs(left, left, same_list=True):
            union.join(i, j)
        hits = []
        for name, right in protected:
            for (i, j), distance in near_pairs(left, right).items():
                hits.append((i, {"protected_list": name, "train": candidates[i]["sample_id"],
                                 "protected": right[j]["id"], "protected_path": right[j]["path"], "distance": distance}))
        dev = [token for sample in samples if sample["split"] == "val" and sample["base_status"] != "excluded"
               for token in (("group", sample["group_near"]), ("group", sample["group_declared"]),
                             ("sha", sample["sha256"]), ("parent", sample["parent_token"])) if token[1]]
        for n, sample in enumerate(candidates):
            tokens_here = (("group", sample["group_near"]), ("group", sample["group_declared"]),
                           ("sha", sample["sha256"]), ("parent", sample["parent_token"]))
            if any(token in dev for token in tokens_here if token[1]):
                hits.append((n, {"protected_list": "development_validation_group", "train": sample["sample_id"],
                                 "protected": UNKNOWN, "protected_path": UNKNOWN, "distance": UNKNOWN}))
        missing = [n for n, sample in enumerate(candidates) if not sample["fingerprint"]["variants"]]
        if not hits and not missing:
            return
        roots = {union.find(n) for n, _ in hits}
        evidence = defaultdict(set)
        for n, hit in hits:
            report["rescan_quarantined"].append(hit)
            if hit["protected"] != UNKNOWN:
                evidence[union.find(n)].add(hit["protected"])
        for n, sample in enumerate(candidates):
            if n in missing:
                sample["reasons"].append(reason("fingerprint_missing", "quarantine",
                                                "no cached pHash; the near-duplicate check cannot pass", "fingerprint stores"))
                report["rescan_quarantined"].append({"protected_list": UNKNOWN, "train": sample["sample_id"],
                                                     "protected": UNKNOWN, "protected_path": UNKNOWN, "distance": UNKNOWN})
            elif union.find(n) in roots:
                sample["reasons"].append(reason(
                    "near_duplicate_or_same_group_as_protected_image", "quarantine",
                    "this image, or an image associated with it, is a near duplicate of an image "
                    "kept in a protected list or shares a group with the development validation set",
                    "rescan.json: " + (", ".join(sorted(evidence[union.find(n)])) or "development validation group crossing")))
    raise BuildError("Protecting the training set did not converge")


def held(sample) -> bool:
    """A training candidate is held once any reason or its review status keeps it out."""
    return sample["base_status"] not in TRAINABLE_STATUS or any(
        entry["status"] in {"quarantine", "excluded"} for entry in sample["reasons"])


def split_capture_groups(samples) -> list[dict]:
    """Training rows sharing an original capture group must land in a single merged group."""
    merged = defaultdict(set)
    for sample in samples:
        if sample["usage"] == "train":
            merged[sample["group_declared"]].add(sample["group_near"])
    return [{"group_declared": group, "merged_groups": sorted(groups)}
            for group, groups in sorted(merged.items()) if len(groups) > 1]


def unmerged_near_pairs(samples) -> list[dict]:
    train = [sample for sample in samples if sample["usage"] == "train"]
    left = items(train)
    return [{"a": train[i]["sample_id"], "b": train[j]["sample_id"], "distance": distance}
            for (i, j), distance in sorted(near_pairs(left, left, same_list=True).items())
            if train[i]["group_near"] != train[j]["group_near"]]


def build_samples(sources, reviews, labels, fingerprints, *, root, image_checker=decode_check) -> list[dict]:
    """Join every source row to its recorded review; nothing is re-decided here."""
    samples, seen = [], set()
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
        if not sample["license"]:
            reasons.append(reason("license_unknown", "pending", "the source table records no license", "source table"))
        strict = STRICT_LABELS.get(sample["source"], {}).get(sample["source_label"])
        if sample["source_label"] and strict is not None and strict != (CROP, sample["label"]):
            reasons.append(reason("label_mapping_mismatch", "quarantine",
                                  f"{sample['source_label']} does not map to {sample['label']}", "source table"))
        base, review, problems = apply_review(sample, reviews, labels, root, image_checker)
        sample.update(base_status=base, review=review, reasons=reasons + problems,
                      fingerprint=fingerprints.lookup(sample))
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
    return samples


def apply_review(sample, reviews, labels, root, image_checker) -> tuple[str, dict, list[dict]]:
    source, refs = sample["source"], reviews["refs"]
    unreviewed = {"review_type": "not_reviewed", "review_id": None, "record": None, "votes": [],
                  "decision": "pending", "why": "no per-image review is on record for this row",
                  "label_evidence_level": "author_label_unreviewed"}
    if source in FIELD_SOURCES:
        record = reviews["field"].get(sample["sha256"])
        if record is None:
            return "pending", unreviewed, [reason("blind_review_missing", "pending", "no blind conclusion", refs["field_review"])]
        return (*field_review(sample, record, refs["field_review"]), [])
    if source == "plantwild_v1":
        record = reviews["plantwild"].get(sample["member"])
        if record is None:
            return "pending", unreviewed, [reason("blind_review_missing", "pending", "no blind conclusion", refs["plantwild_review"])]
        return (*plantwild_review(sample, record, refs["plantwild_review"]), [])
    if source == "fieldplant-rf-v11":
        record = reviews["fieldplant"].get(sample["member"])
        if record is None:
            return "pending", unreviewed, [reason("fieldplant_review_missing", "pending", "no owner conclusion", refs["fieldplant_review"])]
        return fieldplant_review(sample, record)
    if source in AUTO_CHECK_SOURCES:
        return automatic_check(sample, labels, image_checker, root)
    return "pending", unreviewed, [reason("no_review_for_source", "pending", "this source has no review rule yet", "ruling of 2026-12-22")]


def assemble(sources, reviews, proposal, labels, fingerprints, protected) -> tuple[list[dict], dict]:
    """Statuses, the frozen proposal and a fresh near-duplicate scan yield the final rows."""
    protected = list(protected.items())
    samples = build_samples(sources, reviews, labels, fingerprints, root=reviews["root"],
                            image_checker=reviews["image_checker"])
    apply_proposal(samples, proposal)
    for sample in samples:
        finalize(sample, labels)
    report = {"rescan_quarantined": [], "development_near_duplicates": [], "automatic_check_near_duplicates": []}
    # The development rows of this manifest are a protected list of their own.
    protect_training(samples, [*protected, ("development_validation", items(
        [sample for sample in samples if sample["usage"] == "dev"]))], report)
    dev = [sample for sample in samples if sample["usage"] == "dev"]
    # Rows that passed only the automatic checks are not training candidates, but a near
    # duplicate across splits is part of that check and is recorded now.
    for name, right in protected:
        if not name.startswith(("sealed_test", "external_evaluation")):
            continue
        for (i, j), distance in near_pairs(items(dev), right).items():
            code = "near_duplicate_of_sealed_test_image" if name == "sealed_test" else "near_duplicate_of_external_evaluation_image"
            dev[i]["reasons"].append(reason(code, "quarantine", f"Hamming distance {distance} to {right[j]['id']}", "rescan.json"))
            report["development_near_duplicates"].append({"development": dev[i]["sample_id"], "protected_list": name,
                                                          "protected": right[j]["id"], "distance": distance})
    automatic = [sample for sample in samples if sample["source"] in AUTO_CHECK_SOURCES
                 and sample["split"] == "train" and sample["usage"] != "train"]
    for name, right in protected:
        for (i, j), distance in near_pairs(items(automatic), right).items():
            report["automatic_check_near_duplicates"].append({"train": automatic[i]["sample_id"], "protected_list": name,
                                                               "protected": right[j]["id"], "distance": distance})
            automatic[i]["reasons"].append(reason(
                "automatic_check_near_duplicate_across_split", "quarantine",
                f"Hamming distance {distance} to {right[j]['id']} in {name}", "rescan.json"))
    for sample in samples:
        finalize(sample, labels)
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
                         usage=sample["usage"], status=sample["status"], review_status=sample["base_status"])
            continue
        found = fingerprints.by_path.get(entry["path"].replace("\\", "/"), ())
        duplicate = by_path.get(entry["duplicate_of"])
        entry.update(role="not_in_current_manifest", sample_id=UNKNOWN, split=UNKNOWN, usage=UNKNOWN, status=UNKNOWN,
                     review_status=UNKNOWN, fingerprint="found_by_path" if found else "missing",
                     pixel_identical_to=current(duplicate) if duplicate else UNKNOWN)
    return [entries[path] for path in sorted(entries)]


def current(sample) -> str:
    return f"{sample['sample_id']} ({sample['split']}, {sample['usage']}, {sample['status']})"


def expected_draws(train) -> dict:
    """Draws per image per epoch when classes and the groups inside each class are sampled evenly.

    An epoch keeps the training row count N. Every class receives N/K draws, every group inside a
    class an equal share, and every image inside a group an equal share.
    """
    by_label = defaultdict(list)
    for sample in train:
        by_label[sample["label"]].append(sample)
    total, per_image = len(train), []
    per_class = {}
    for label, rows in sorted(by_label.items()):
        sizes = Counter(sample["group_near"] for sample in rows)
        draws = total / len(by_label) / len(sizes)
        per_class[label] = {"rows": len(rows), "groups": len(sizes), "largest_group": max(sizes.values()),
                            "draws_per_group": round(draws, 4), "most_drawn_image": round(draws, 4),
                            "least_drawn_image": round(draws / max(sizes.values()), 4)}
        per_image.extend(draws / size for size in sizes.values())
    return {"epoch_rows": total, "classes": len(by_label), "per_class": per_class,
            "max_draws_of_one_image": round(max(per_image), 4) if per_image else 0,
            "mean_draws_of_one_image": round(sum(per_image) / len(per_image), 4) if per_image else 0}


def compute_stats(samples) -> dict:
    def counted(rows, *keys):
        return {"|".join(values): count for values, count in sorted(
            Counter(tuple(sample[key] for key in keys) for sample in rows).items())}

    def nested(rows):
        return {label: dict(sorted(Counter(sample["source"] for sample in rows if sample["label"] == label).items()))
                for label in sorted({sample["label"] for sample in rows})}
    usage = {name: [sample for sample in samples if sample["usage"] == name] for name in ("train", "dev", "reference")}
    quarantined = [sample for sample in samples if sample["status"] == "quarantine"]
    excluded = [sample for sample in samples if sample["status"] == "excluded"]
    shares = {}
    for label, sources_ in nested(usage["train"]).items():
        rows = sum(sources_.values())
        shares[label] = {source: round(count / rows, 4) for source, count in sources_.items()}
    weak = [sample for sample in usage["train"] + usage["dev"]
            if sample["review"]["review_type"] == "blind_label_hidden_vote" and sample["review"].get("decision") in {"accepted_proxy", "保留"}
            and sum(vote["stance"] == "support" for vote in sample["review"]["votes"]) < 2]
    return {
        "rows": len(samples), "trainable_rows": len(usage["train"]),
        "usage_counts": {name: len(rows) for name, rows in usage.items()},
        "status_counts": dict(sorted(Counter(sample["status"] for sample in samples).items())),
        "status_by_original_split": counted(samples, "split", "status"),
        "train_rows_by_label_source": nested(usage["train"]), "train_rows_by_source_label": counted(usage["train"], "source", "label"),
        "dev_rows_by_label_source": nested(usage["dev"]), "dev_rows_by_source_label": counted(usage["dev"], "source", "label"),
        "quarantine_rows_by_label_source": nested(quarantined), "quarantine_rows_by_source_label": counted(quarantined, "source", "label"),
        "excluded_rows_by_label_source": nested(excluded), "excluded_rows_by_source_label": counted(excluded, "source", "label"),
        "reference_rows_by_status_source": counted(usage["reference"], "status", "source"),
        "status_reasons": dict(sorted(Counter(f"{sample['status']}:{entry['code']}" for sample in samples for entry in sample["reasons"]).items())),
        "train_source_share_within_label": shares,
        "train_groups_by_label": {label: len({sample["group_near"] for sample in usage["train"] if sample["label"] == label})
                                  for label in nested(usage["train"])},
        "dev_groups_by_label": {label: len({sample["group_near"] for sample in usage["dev"] if sample["label"] == label})
                                for label in nested(usage["dev"])},
        "group_balanced_sampling": expected_draws(usage["train"]),
        "automatic_check": {"note": AUTO_CHECK_NOTE, **counted(
            [sample for sample in samples if sample["source"] in AUTO_CHECK_SOURCES], "status")},
        "accepted_with_fewer_than_two_support_votes": len(weak),
    }


# ---------------------------------------------------------------- output
def manifest_row(sample, context) -> dict:
    review, fingerprint = sample["review"], sample["fingerprint"]
    votes = review.get("votes", [])
    stances = Counter(vote["stance"] for vote in votes)
    return {
        "sample_id": sample["sample_id"], "parent_image_id": sample["parent_image_id"],
        "source_version": sample["source"],
        "source_locator": f"{sample['archive']}::{sample['member']}" if sample["member"] else sample["path"],
        "archive": sample["archive"] or UNKNOWN, "member": sample["member"] or UNKNOWN,
        "source_label": sample["source_label"] or UNKNOWN, "source_split": sample["source_split"] or UNKNOWN,
        "license": sample["license"] or UNKNOWN, "rights_status": sample["rights_status"],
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
        "votes": votes, "votes_support": stances["support"], "votes_oppose": stances["oppose"],
        "votes_abstain": stances["abstain"], "reviewer": review.get("reviewer", UNKNOWN),
        "reviewed_at": review.get("reviewed_at", UNKNOWN), "decision_basis": review["review_type"],
        "decision_reason": review["why"], "label_evidence_level": review["label_evidence_level"],
        "auto_check": sample["auto_check"] or UNKNOWN,
        "status": sample["status"], "status_reasons": sample["reasons"],
        "trainable": sample["trainable"], "trainable_checks": sample["trainable_checks"],
        "split": sample["split"], "usage": sample["usage"],
        "exposure": (f"listed as a {sample['split']} row of the previous multisource manifest; "
                     "that manifest is referenced by the existing maize-archive training configurations"),
        "exposure_version": context["previous_manifest"],
    }


def review_row(sample, context) -> dict:
    review = sample["review"]
    stances = Counter(vote["stance"] for vote in review.get("votes", []))
    return {
        "sample_id": sample["sample_id"], "source": sample["source"], "path": sample["path"],
        "sha256": sample["sha256"], "label": sample["label"], "split": sample["split"],
        **review, "votes_support": stances["support"], "votes_oppose": stances["oppose"],
        "votes_abstain": stances["abstain"], "final_status": sample["status"], "final_usage": sample["usage"],
        "final_reasons": [entry["code"] for entry in sample["reasons"]],
        "review_file": context["review_file"], "source_files": context["source_files"],
    }


def quarantine_row(sample, context) -> dict:
    return {
        "sample_id": sample["sample_id"], "path": sample["path"], "sha256": sample["sha256"],
        "source": sample["source"], "label": sample["label"], "split": sample["split"],
        "status": sample["status"], "usage": sample["usage"], "reasons": sample["reasons"],
        "review_ref": f"{context['review_file']}#{sample['sample_id']}",
        "review_decision": sample["review"]["why"],
    }


def group_crossings(samples) -> list[dict]:
    """Tokens that put one parent image, byte copy or group on both sides of train and dev."""
    sides = {"train": defaultdict(list), "dev": defaultdict(list)}
    for sample in samples:
        if sample["usage"] in sides:
            for kind, value in (("group_near", sample["group_near"]), ("group_declared", sample["group_declared"]),
                                ("sha256", sample["sha256"]), ("parent", sample["parent_token"])):
                if value:
                    sides[sample["usage"]][(kind, value)].append(sample["sample_id"])
    return [{"kind": kind, "value": value, "train": train, "dev": sides["dev"][(kind, value)]}
            for (kind, value), train in sorted(sides["train"].items()) if (kind, value) in sides["dev"]]


def rescan(samples, protected, report) -> dict:
    train = [sample for sample in samples if sample["usage"] == "train"]
    dev = [sample for sample in samples if sample["usage"] == "dev"]
    left, right = items(train), items(dev)
    scans = [scan(left, right_list, f"train x {name}") for name, right_list in protected]
    scans.append(scan(left, left, "train x train", same_list=True))
    scans += [scan(right, right_list, f"dev x {name}") for name, right_list in protected
              if name == "sealed_test" or name.startswith("external_evaluation")]
    crossings = group_crossings(samples)
    unmerged = unmerged_near_pairs(samples)
    checks = {
        "train_hits_protected_images": sum(entry["hit_pairs"] for entry in scans if entry["scan"].startswith("train x ") and entry["scan"] != "train x train"),
        "train_internal_near_pairs_outside_one_group": len(unmerged),
        "train_internal_near_pairs_outside_one_group_detail": unmerged,
        "original_capture_groups_split_among_training_rows": len(split_capture_groups(samples)),
        "original_capture_groups_split_among_training_rows_detail": split_capture_groups(samples),
        "train_dev_group_crossings": len(crossings),
        "train_dev_group_crossings_detail": crossings,
        "excluded_or_quarantined_rows_in_train": sum(sample["usage"] == "train" and sample["status"] in {"quarantine", "excluded"} for sample in samples),
        "training_rows_without_fingerprint": sum(not sample["fingerprint"]["variants"] for sample in train),
        "protected_images_without_fingerprint": sum(entry["right_without_fingerprint"] for entry in scans if entry["scan"].startswith("train x ") and entry["scan"] != "train x train"),
    }
    unsealed = [name for name, right_list in protected if any(entry["right_without_fingerprint"] for entry in scans if entry["scan"] == f"train x {name}")]
    return {"radius": NEAR_RADIUS, "method": "minimum Hamming distance over every stored pHash variant on both sides; identical SHA256 counts as an exact hit; the sealed test set, external evaluation lists and earlier validation lists are read only",
            "scans": scans, "checks": checks,
            "protected_lists_with_unscanned_images": {name: next(entry["right_without_fingerprint"] for entry in scans if entry["scan"] == f"train x {name}") for name in unsealed},
            "rescan_quarantined": report["rescan_quarantined"],
            "development_near_duplicates": report["development_near_duplicates"],
            "automatic_check_near_duplicates": report["automatic_check_near_duplicates"]}


def to_jsonl(rows) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def to_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=ROOT, help="repository holding the inputs and receiving data/")
    for key in ("sources", "field-review", "plantwild-review", "plantwild-meta", "fieldplant-review", "proposal",
                "labels", "sealed-test", "sealed-test-root"):
        parser.add_argument(f"--{key}", default=DEFAULTS[key])
    for key in ("evaluation", "legacy-validation", "fingerprints"):
        parser.add_argument(f"--{key}", action="append", help="repeatable; defaults to the recorded layout")
    parser.add_argument("--version", required=True, help="dataset version, vYYYYMMDD-NN")
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--allow-invalid", action="store_true",
                        help="diagnostic build: record split capture groups or unmerged near pairs instead of stopping")
    parser.add_argument("--force", action="store_true", help="replace an existing version built from other inputs")
    options = parser.parse_args(argv)
    for key in ("evaluation", "legacy_validation", "fingerprints"):
        setattr(options, key, getattr(options, key) or DEFAULTS[key.replace("_", "-")])
    if not re.fullmatch(r"v\d{8}-\d{2}", options.version):
        raise BuildError("Version must be written vYYYYMMDD-NN")
    root = Path(options.root).resolve()
    pins = []

    def pinned(role, relative):
        path = root / relative
        pins.append({"role": role, "path": Path(relative).as_posix(), "sha256": file_digest(path)})
        return path

    labels, label_sha = load_labels(pinned("class_table", options.labels))
    sources = read_csv(pinned("source_table", options.sources))
    fingerprints = Fingerprints()
    for store in options.fingerprints:
        fingerprints.add_store(pinned("fingerprint_store", store))
    refs = {key: getattr(options, key) for key in ("field_review", "plantwild_review", "fieldplant_review")}
    reviews = {
        "root": root, "image_checker": decode_check, "refs": refs,
        "field": load_field_review(pinned("field_review", options.field_review)),
        "plantwild": load_plantwild(pinned("plantwild_review", options.plantwild_review), pinned("plantwild_meta", options.plantwild_meta)),
        "fieldplant": load_fieldplant(pinned("fieldplant_review", options.fieldplant_review)),
    }
    proposal = load_proposal(pinned("dedup_proposal", f"{options.proposal}/FROZEN.json").parent)
    for name in proposal["frozen"]["output_sha256"]:
        pinned("dedup_proposal_file", f"{options.proposal}/{name}")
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
        sample, match = by_path.get(entry["path"]), DATETIME.match(str(entry["capture_datetime"]))
        if sample is not None and match:
            sample["capture_date"] = "-".join(match.group(1, 2, 3)) + " " + match.group(4)
    gap = [entry for entry in evaluation if entry["role"] == "not_in_current_manifest" and entry["fingerprint"] == "missing"]
    errors = {"original_capture_groups_split_among_training_rows": split_capture_groups(samples),
              "train_internal_near_pairs_outside_one_group": unmerged_near_pairs(samples)}
    if any(errors.values()) and not options.allow_invalid:
        raise BuildError("Invalid deduplication proposal; rebuild it and run again, or pass --allow-invalid for a diagnostic build:\n"
                         + json.dumps({name: {"count": len(items), "first": items[:10]} for name, items in errors.items() if items},
                                       ensure_ascii=False, indent=1))
    protected_lists = [*protected.items(), ("development_validation", items(
        [sample for sample in samples if sample["usage"] == "dev"]))]
    result = rescan(samples, protected_lists, report)
    checks = result["checks"]
    fatal = {name: checks[name] for name in ("train_hits_protected_images", "train_dev_group_crossings",
                                             "excluded_or_quarantined_rows_in_train") if checks[name]}
    if fatal:
        raise BuildError(f"The built manifest fails its own rescan: {fatal}")

    context = {
        "label_mapping_version": f"{options.labels}@{label_sha[:12]}",
        "previous_manifest": "data/maize/prepared-multisource/manifest.csv (source table "
                             f"{options.sources}@{pins[1]['sha256'][:12]})",
        "review_file": f"data/reviews/{CROP}/{options.version}.jsonl",
        "source_files": {role: {"path": getattr(options, key), "sha256": next(
            pin["sha256"] for pin in pins if pin["path"] == getattr(options, key))}
            for role, key in (("field_review", "field_review"), ("plantwild_review", "plantwild_review"),
                              ("plantwild_meta", "plantwild_meta"), ("fieldplant_review", "fieldplant_review"))},
    }
    dataset = root / "data/datasets" / options.task / CROP / options.version
    script = Path(__file__).resolve()
    identity = digest(json.dumps({"inputs": pins, "script": file_digest(script), "task": options.task}, sort_keys=True).encode())
    previous = dataset / "provenance.json"
    if previous.is_file():
        old = read_json(previous).get("identity")
        if old != identity and not options.force:
            raise BuildError(f"{previous} was built from other inputs; choose a new --version or pass --force")
    review_rows = [review_row(sample, context) for sample in samples]
    manifest = [manifest_row(sample, context) for sample in samples]
    quarantined = [quarantine_row(sample, context) for sample in samples if sample["status"] in {"quarantine", "excluded"}]
    stats = compute_stats(samples)
    stats["evaluation_lists"] = {
        "rows": len(evaluation),
        "current_manifest_rows": sum(entry["role"] == "current_manifest_row" for entry in evaluation),
        "not_in_current_manifest": sum(entry["role"] != "current_manifest_row" for entry in evaluation),
        "originals_without_fingerprint": len(gap)}
    provenance = {
        "dataset": f"{options.task}/{CROP}/{options.version}", "crop": CROP, "task": options.task,
        "training_admission": False, "identity": identity,
        "script": {"path": script.relative_to(ROOT).as_posix(), "sha256": file_digest(script)},
        "inputs": pins, "fingerprint_stores": fingerprints.stores,
        "sealed_test": {"list": options.sealed_test, "rows": len(protected["sealed_test"]),
                        "note": "read only for the rescan; not included in the manifest and not changed"},
        "rules": [
            "usage is what this version permits: train = rows passing every trainable condition; dev = development validation rows, kept with their status; reference = everything else",
            "status comes from the recorded review conclusions and is never rewritten here",
            "PlantVillage rows passed automatic checks only and stay pending_review until a blind review",
            "development validation keeps every row that is not excluded, including quarantined ones, so results can be grouped by status",
            "a training row is held when it, or an image associated with it, is a near duplicate of a protected image",
        ],
        "validation_errors": errors, "rescan_checks": {name: value for name, value in checks.items() if not name.endswith("_detail")},
        "limitations": [
            "The deduplication proposal is an input under revision; this manifest depends on its current frozen state.",
            f"{len(gap)} evaluation originals have no cached fingerprint, so they are not compared with training images.",
            "accepted_proxy means a machine-supported source label, not an expert diagnosis.",
        ],
    }
    outputs = {
        root / context["review_file"]: to_jsonl(review_rows),
        dataset / "manifest.jsonl": to_jsonl(manifest),
        root / "data/quarantine" / f"{CROP}-{options.version}.jsonl": to_jsonl(quarantined),
        dataset / "evaluation-list-map.jsonl": to_jsonl(evaluation),
        dataset / "fingerprint-gap.jsonl": to_jsonl(gap),
        dataset / "splits.json": to_json({
        "dataset": provenance["dataset"], "training_admission": False, "sealed_test": provenance["sealed_test"],
        **{name: [sample["sample_id"] for sample in samples if sample["usage"] == name] for name in ("train", "dev", "reference")},
        "original_split_of_dev_rows": dict(sorted(Counter(sample["split"] for sample in samples if sample["usage"] == "dev").items()))}),
        dataset / "stats.json": to_json(stats),
        dataset / "rescan.json": to_json(result),
        dataset / "provenance.json": to_json(provenance),
    }
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    print(json.dumps({"dataset": provenance["dataset"], "rows": len(manifest), "usage": stats["usage_counts"],
                      "status": stats["status_counts"], "validation_errors": {name: len(items) for name, items in errors.items()},
                      "rescan": provenance["rescan_checks"], "fingerprint_gap": len(gap)}, ensure_ascii=False, indent=1))
    return 0


def external_items(pairs, fingerprints) -> list[dict]:
    """Protected images that are not manifest rows; fingerprints come from the stores by path or SHA256."""
    items_ = []
    for path, sha in pairs:
        found = list(fingerprints.by_sha.get(sha, ())) + list(fingerprints.by_path.get(path, ()))
        variants = sorted({value for _, record in found for value in phashes(record)})
        items_.append({"id": f"{Path(path).name}@{sha[:16]}" if sha else f"{path}@path", "path": path, "sha": sha,
                       "variants": variants})
    return items_


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BuildError as error:
        print(f"build_maize_clean_manifest: {error}", file=sys.stderr)
        sys.exit(2)
