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
    if row.get("source_sha256") not in (None, "", UNKNOWN) and not HEX64.fullmatch(row["source_sha256"]):
        raise BuildError(f"Source table line {number}: invalid original source SHA256")
    box = row.get("crop_box") or ""
    crop_box = json.loads(box) if box else None
    if crop_box is not None and (not isinstance(crop_box, list) or len(crop_box) != 4):
        raise BuildError(f"Source table line {number}: invalid crop box")
    member = row.get("member", "")
    # Rows cut from one archive member (several boxes of the same image) share a parent identity.
    parent_rule = config["sources"].get(row["source"], {}).get("parent", {})
    marker = parent_rule.get("marker", "")
    parent = f"{parent_rule['prefix']}{member.split(marker, 1)[0]}" if marker and marker in member else ""
    current = config.get("_rule_mode") != "legacy"
    original_sha = row.get("source_sha256", "") if current else ""
    original_sha = original_sha if HEX64.fullmatch(original_sha) else ""
    derived_original = current and any(row.get(key) not in (None, "", UNKNOWN) for key in ("source_path", "source_sha256"))
    recorded_parent = row.get("parent_image_id", "") if current else ""
    recorded_parent = recorded_parent if recorded_parent not in (None, "", UNKNOWN) else ""
    identity = f"{row['source']}_{row['sha256'][:16]}"
    if crop_box is not None:
        identity += "_" + digest(box.encode())[:8]
    return {
        "sample_id": identity, "parent_image_id": parent or original_sha or recorded_parent or (UNKNOWN if derived_original else row["sha256"]), "line": number,
        "path": row["path"], "label": row["label"], "group_declared": row["group"],
        "sha256": row["sha256"], "split": row["split"], "source": row["source"], "member": member,
        "archive": row.get("archive", ""), "crop_box": box, "parent_token": parent or original_sha or recorded_parent,
        "source_label": row.get("source_label", ""), "source_split": row.get("source_split", ""),
        **{key: row.get(key, "") for key in ("source_path", "source_sha256", "source_group", "source_url", "archive_sha256")},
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


def sufficiency(sample, base, review, problems, strategy, ref, *, legacy=False) -> tuple[str, dict, list[dict]]:
    """The recorded evidence must carry an accepting conclusion, by the rule of its review.

    Current builds need two distinct recorded models explicitly supporting the label with
    their label-hidden flag set. Round names and a shared reviewer description prove neither
    model identity nor independence. Historical round-count rules apply only to legacy diagnostics.
    """
    counted = Counter(vote["stance"] for vote in review["votes"])
    support, abstain = counted["support"], counted["abstain"]
    if legacy:
        rule = strategy["legacy_evidence"]
        enough = support >= rule["min_support"] and support + abstain >= rule["min_judgements"]
        detail = f"{support} supporting and {abstain} abstaining rounds; this source needs {rule['need']}"
    else:
        metadata = (review.get("record") or {}).get("vote_metadata", {})
        models = set()
        for vote in review["votes"]:
            identity = metadata.get(vote["round"], {}) if isinstance(metadata, dict) else {}
            valid = (isinstance(identity, dict) and identity.get("label_hidden") is True
                     and all(isinstance(identity.get(key), str) and identity[key].strip()
                             and identity[key].strip().lower() != UNKNOWN for key in ("model_id", "model_version")))
            if valid:
                vote.update({key: identity[key] for key in ("model_id", "model_version", "label_hidden")})
                if vote["stance"] == "support":
                    models.add(identity["model_id"].strip().casefold())
        minimum = max(2, strategy.get("evidence", {}).get("min_support", 2))
        enough = len(models) >= minimum
        detail = f"{len(models)} distinct identified label-hidden supporting models; at least {minimum} required"
    if base in ("accepted_proxy", "verified") and not enough:
        review["label_evidence_level"] = "machine_blind_vote_insufficient"
        problems.append(reason(
            "review_evidence_insufficient", "review",
            f"the recorded decision {review['decision']} rests on {detail}", f"{ref}#{review['review_id']}"))
    return base, review, problems


def quality_evidence(sample, review) -> dict | None:
    """A positive, attributed quality record must identify the actual sample (and selected crop)."""
    evidence = (review.get("record") or {}).get("quality")
    if not isinstance(evidence, dict) or evidence.get("value") != "passed" or evidence.get("sha256") != sample["sha256"]:
        return None
    if any(not isinstance(evidence.get(key), str) or not evidence[key].strip()
           or evidence[key].strip().lower() == UNKNOWN for key in ("ref", "reviewer", "reviewed_at")):
        return None
    if sample["crop_box"] and evidence.get("crop_box") != json.loads(sample["crop_box"]):
        return None
    return evidence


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
    legacy = config.get("_rule_mode") == "legacy"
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
        return (status, review, problems) if legacy else sufficiency(
            sample, status, review, problems, strategy, strategy["ref"])
    record = loaded.get(sample[strategy["key"]])
    missing = strategy["missing"]
    if record is None:
        return "pending", unreviewed(), [reason(missing["code"], "pending", missing["detail"], strategy["ref"])]
    used[rule["review"]].add(sample[strategy["key"]])
    base, review, problems = opposition(
        sample, *blind_vote(sample, record, strategy["ref"], strategy), strategy["ref"])
    return sufficiency(sample, base, review, problems, strategy, strategy["ref"], legacy=legacy)
