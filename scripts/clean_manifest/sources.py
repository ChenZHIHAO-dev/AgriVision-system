"""Source tables and review strategies: every row becomes a sample with its recorded review.

Nothing here re-decides a review. A strategy copies the conclusion that is on record for a row
and checks, by the rule the crop configuration names, that the recorded evidence carries it.
"""
from __future__ import annotations

from collections import Counter
import json

from scripts.prepare_archive_cohorts import HEX64, digest

from .config import FIELDS
from .shared import (
    UNKNOWN, BuildError, decode_check, fieldplant_review, index_unique, load_fieldplant, opposition, read_csv,
    read_json, read_records, reason,
)

# How an organ value of the source table is matched against the configured organ names.
ORGAN_MATCHES = ("exact", "prefix")
BLIND_REVIEW_TYPE = "blind_label_hidden_vote"


def load_source_table(path, spec, resolve) -> list[dict]:
    """Read the table through its column map; a joined table supplies the columns a row leaves empty."""
    columns = {field: spec.get("columns", {}).get(field, field) for field in FIELDS}
    rows = [{field: (row.get(column) or "").strip() for field, column in columns.items()}
            for row in read_csv(path)]
    for join in spec.get("joins", []):
        on = join.get("on", "path")
        joined = index_unique(read_csv(resolve(join["path"])), lambda row: row.get(on, ""), f"joined table {join['path']}")
        for number, row in enumerate(rows, 2):
            other = joined.get(row[on])
            if other is None:
                raise BuildError(f"Source table line {number}: no row of {join['path']} for {row[on]}")
            for field, column in join["columns"].items():
                value = (other.get(column) or "").strip()
                if row[field] and row[field] != value:
                    raise BuildError(f"Source table line {number}: {field} is {row[field]} here "
                                     f"and {value} in {join['path']}")
                row[field] = value
    return rows


def organ_of(row, config) -> str:
    """The organ a row names, by the values the configuration lists for its organ column."""
    spec = config.get("organ", {})
    if spec.get("match", "prefix") not in ORGAN_MATCHES:
        raise BuildError(f"Organ rule of {config['crop']} matches by exact value or by prefix")
    value = row.get(spec.get("column", "organ"), "")
    for name, organ in spec.get("values", {}).items():
        if value == name or (spec.get("match", "prefix") == "prefix" and value.startswith(name)):
            return organ
    return UNKNOWN


def sample_from_source(row, number, config) -> dict:
    if any(not row.get(key) for key in ("path", "label", "group", "sha256", "split")):
        raise BuildError(f"Source table line {number}: missing path, label, group, sha256 or split")
    if not HEX64.fullmatch(row["sha256"]) or row["split"] not in config["splits"]:
        raise BuildError(f"Source table line {number}: invalid SHA256 or split")
    box = row.get("crop_box") or ""
    crop_box = json.loads(box) if box else None
    if crop_box is not None and (not isinstance(crop_box, list) or len(crop_box) != 4):
        raise BuildError(f"Source table line {number}: invalid crop box")
    member = row.get("member", "")
    # Rows cut from one archive member (several boxes of the same image) share a parent identity.
    parent_rule = config["sources"].get(row["source"], {}).get("parent", {})
    marker = parent_rule.get("marker", "")
    parent = f"{parent_rule['prefix']}{member.split(marker, 1)[0]}" if marker and marker in member else ""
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
        "organ": organ_of(row, config), "group_near": row["group"], "base_status": "pending",
        "reasons": [], "review": None, "auto_check": None, "fingerprint": None, "exposure": [],
        "near_edges": set(), "registered_alias": False,
    }


# ---------------------------------------------------------------- review strategies
def unreviewed():
    return {"review_type": "not_reviewed", "review_id": None, "record": None, "votes": [],
            "decision": "pending", "why": "no per-image review is on record for this row",
            "label_evidence_level": "author_label_unreviewed"}


def load_strategy(name, strategy, record_path, index_path) -> dict:
    """Read the records of one strategy as they are; each conclusion must be a known one."""
    kind, title = strategy["kind"], strategy.get("title", name)
    if kind == "automatic":
        return {}
    if kind == "owner_manual":
        return load_fieldplant(record_path)
    decisions, field = strategy["decisions"], strategy.get("decision_field", "decision")
    records = read_records(record_path)
    if strategy["key"] == "member":
        # Review ids name archive members through an index file.
        meta = index_unique(read_json(index_path), lambda m: m["member"], f"{title} meta")
        if {r["id"] for r in records} != {m["id"] for m in meta.values()}:
            raise BuildError(f"{title} review ids and the member index ids differ")
        for record in records:
            if record.get(field) not in decisions:
                raise BuildError(f"{title} review {record.get('id')}: unknown decision")
            found = [m for m in meta.values() if m["id"] == record["id"]]
            record["member"], record["meta_split"] = found[0]["member"], found[0]["split"]
    else:
        for record in records:
            if record.get(field) not in decisions or (strategy.get("require_reason") and not record.get("why")):
                raise BuildError(f"{title} review {record.get('id')}: unknown decision or missing reason")
    return index_unique(records, lambda r: r[strategy["key"]], f"{title} review")


def automatic_check(sample, config, image_root) -> tuple[str, dict, list[dict]]:
    """Rows without a per-image review get automatic checks only: label table, mapping, decoding.

    Passing them leaves the row pending; it is not a review and never makes the row trainable.
    """
    labels, mapping = config["_labels"], config["sources"].get(sample["source"], {}).get("labels", {})
    problems = []
    if sample["label"] not in labels:
        problems.append("label_not_in_class_table")
    mapped = mapping.get(sample["source_label"])
    if sample["source_label"] and mapped is not None and mapped != sample["label"]:
        problems.append("source_label_mapping_mismatch")
    decoded = decode_check(image_root, sample)
    if not decoded["decoded"]:
        problems.append("file_not_decodable")
    if decoded["sha256_matches"] is False:
        problems.append("file_bytes_differ_from_recorded_sha256")
    note = config.get("automatic_checks", {}).get("note", "")
    sample["auto_check"] = {
        "checks": ["label_in_class_table", "source_label_mapping", "file_decodes", "file_sha256_matches"],
        "decoded": decoded["decoded"], "sha256_matches": decoded["sha256_matches"],
        "width": decoded["width"], "height": decoded["height"], "error": decoded["error"],
        "problems": problems, "note": note, "checked_at": config["automatic_checks"]["checked_at"]}
    review = {"review_type": "automatic_check_only", "review_id": None, "record": None, "votes": [],
              "why": note, "label_evidence_level": "author_label_auto_checked_only"}
    if problems:
        review.update(decision="quarantine", label_evidence_level="author_label_failed_automatic_check")
        return "quarantine", review, [reason("automatic_check_failed", "quarantine", "；".join(problems), sample["path"])]
    review.update(decision="pending")
    return "pending", review, [reason("automatic_checks_passed_only", "pending", note, sample["path"])]


def blind_vote(sample, record, ref, strategy) -> tuple[str, dict]:
    """A blind conclusion is copied, never re-decided; its rounds are counted as recorded."""
    vocabulary, title = strategy["votes"], strategy.get("title", "")
    label = record.get("label")
    named = label if strategy.get("label_check", "standard") == "standard" else vocabulary.get(label)
    if (named != sample["label"] or record.get("split") != sample["split"]
            or (strategy.get("check_path") and record.get("path") != sample["path"])):
        raise BuildError(f"{title} review {record.get('id')} does not match source line {sample['line']}")
    rounds = strategy["rounds"]
    given = [record.get(name) for name in rounds]
    stances = [None if not vote else "abstain" if vocabulary.get(vote) is None
               else "support" if vocabulary[vote] == sample["label"] else "oppose" for vote in given]
    votes = [{"round": name, "vote": vote, "stance": stance, "ref": f"{ref}#{record['id']}/{name}"}
             for name, vote, stance in zip(rounds, given, stances) if vote]
    symptoms = sorted({vote["vote"] for vote in votes if vote["vote"] != strategy["healthy_vote"]}) or ["none"]
    review = {"review_type": BLIND_REVIEW_TYPE, "review_id": record["id"], "record": record,
              "votes": votes, "symptoms": symptoms, "reviewed_at": strategy["reviewed_at"],
              "label_evidence_level": "machine_blind_vote_proxy"}
    if strategy.get("vote_types"):
        for vote in review["votes"]:
            vote["image_type"] = record.get(f"{vote['round']}type")
    if strategy.get("capture_type") == "reason_prefix":
        why, shot = record["why"], UNKNOWN
        if why.startswith(strategy["reason_prefix"]):
            shot = why.split("：", 1)[1].split("/")[0]
        extra = {"capture_type": shot}
    else:
        types = [record.get(f"{name}type") for name in rounds if record.get(f"{name}type")]
        extra = {"capture_type": types[0] if types else UNKNOWN}
        if strategy.get("shot"):
            extra["shot"] = record.get("shot") or UNKNOWN
    review.update(decision=record[strategy.get("decision_field", "decision")], why=record["why"],
                  **extra, reviewer=strategy["reviewer"])
    if review["decision"] != strategy["accepted"]:
        review["label_evidence_level"] = "author_label_proxy_unresolved"
    return strategy["decisions"][review["decision"]], review


def sufficiency(sample, base, review, problems, strategy, ref) -> tuple[str, dict, list[dict]]:
    """The recorded evidence must carry an accepting conclusion, by the rule of its review.

    A round without a verdict is no judgement and never an abstention. ``min_judgements`` real
    judgements are needed, ``min_support`` of them supporting. A kept row with less waits as
    review until it is reviewed again.
    """
    counted = Counter(vote["stance"] for vote in review["votes"])
    support, abstain = counted["support"], counted["abstain"]
    rule = strategy["evidence"]
    enough = support >= rule["min_support"] and support + abstain >= rule["min_judgements"]
    if base in ("accepted_proxy", "verified") and not enough:
        review["label_evidence_level"] = "machine_blind_vote_insufficient"
        problems.append(reason(
            "review_evidence_insufficient", "review",
            f"the recorded decision {review['decision']} rests on {support} supporting and {abstain} abstaining round(s); "
            f"this source needs {rule['need']}", f"{ref}#{review['review_id']}"))
    return base, review, problems


def apply_review(sample, config, strategies, used, image_root) -> tuple[str, dict, list[dict]]:
    """Apply the review rule the configuration names for the sample's source."""
    source = sample["source"]
    rule = config["sources"].get(source, {})
    strategy = config.get("reviews", {}).get(rule.get("review")) if rule.get("review") else None
    if strategy is None:
        return "pending", unreviewed(), [reason(
            "no_review_rule_for_source", "pending", "this source has no review rule yet",
            config.get("ruling", "crop configuration"))]
    kind = strategy["kind"]
    if kind == "automatic":
        return automatic_check(sample, config, image_root)
    loaded = strategies[rule["review"]]
    if kind == "owner_manual":
        record = loaded.get(sample["member"])
        if record is None:
            missing = strategy["missing"]
            return "pending", unreviewed(), [reason(
                missing["code"], "pending", missing["detail"], strategy["ref"])]
        used[rule["review"]].add(sample["member"])
        status, review, problems = fieldplant_review(sample, record, strategy["ref"])
        if strategy.get("reviewed_at"):
            review["reviewed_at"] = strategy["reviewed_at"]
        return status, review, problems
    record = loaded.get(sample[strategy["key"]])
    missing = strategy["missing"]
    if record is None:
        return "pending", unreviewed(), [reason(missing["code"], "pending", missing["detail"], strategy["ref"])]
    used[rule["review"]].add(sample[strategy["key"]])
    base, review, problems = opposition(
        sample, *blind_vote(sample, record, strategy["ref"], strategy), strategy["ref"])
    return sufficiency(sample, base, review, problems, strategy, strategy["ref"])
