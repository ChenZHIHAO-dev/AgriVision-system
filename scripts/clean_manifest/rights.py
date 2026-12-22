"""Usage rights of one source, read from the catalog row; nothing here edits the catalog.

A catalog row of ``data/catalog/sources.jsonl`` may carry ``allowed_uses`` with one item for each
use. The task names four uses (local analysis, training, distribution, deployment); the data
side's proposal also records evaluation, so a fifth item is read when present. An item names a
value (``allowed``, ``not_allowed``, ``unknown``), a scope and all five evidence fields. A row that is
trainable under a purpose must carry ``allowed`` for training, with a scope that covers the
purpose and evidence files that exist; anything less is ``unknown`` or ``not_allowed`` and is
never trainable. The data curator fills the field; the build reads and checks it.

The field names below are what this build reads. They are constants so that they can be aligned
in one place if the catalog settles on other names.
"""
from __future__ import annotations

import json
from pathlib import Path

from ml.agrivision_ml.source_evidence import METADATA_KEYS, SCOPES, SourceEvidenceError, normalize_use, verify_source_identity
from scripts.build_maize_clean_manifest import UNKNOWN, BuildError, license_key

RIGHTS_RULE = "allowed-uses-v1"
LEGACY_RULE = "legacy"
# The catalog field, the uses it records and the name of the key each source is found by.
CATALOG_FIELD = "allowed_uses"
CATALOG_KEY = "dataset_id"
LOCAL_ANALYSIS_USE, TRAINING_USE = "local_analysis", "training"
USES = (LOCAL_ANALYSIS_USE, TRAINING_USE, "distribution", "deployment")
EXTRA_USES = ("evaluation",)
VALUES = ("allowed", "not_allowed", "unknown")
# Every item supplies its own scope and evidence metadata; a prose attachment cannot fill
# missing structured fields. The original catalog fields are never rewritten.
VALUE_KEY, SCOPE_KEY, NOTE_KEY = "value", "scope", "note"
EVIDENCE_KEYS = METADATA_KEYS
# Which scopes cover each admission line. A production grant covers research; a research-only
# grant does not make a release candidate.
PURPOSE_SCOPES = {"research": SCOPES, "production_candidate": ("production", "unrestricted")}
# A row may state each line once for the whole source; a refused line blocks it.
PURPOSE_KEYS = {"research": "research_use", "production_candidate": "production_use"}
DEFAULT_PURPOSE = "research"
# Reason codes of a row whose training use is not allowed for the build's purpose, and the status
# each one imposes. An unresolved right waits as pending; a refused right excludes the row.
PENDING_CODE, REFUSED_CODE = "权利待核", "权利不允许"
CODE_STATUS = {PENDING_CODE: "pending", REFUSED_CODE: "excluded"}
# What is left when the catalog says nothing usable.
MISSING_FIELD, MISSING_USE, INVALID_VALUE, INVALID_SCOPE, MISSING_EVIDENCE = (
    "catalog_row_has_no_allowed_uses", "use_not_recorded", "value_not_recognised",
    "scope_not_recognised", "evidence_incomplete")
OUT_OF_SCOPE, REFUSED_LINE, NOT_ALLOWED, HELD = (
    "scope_does_not_cover_purpose", "refused_for_this_purpose", "not_allowed_by_the_rights_holder",
    "held_by_the_crop_configuration")


def explicit_source_root(config) -> str | None:
    """Preserve an explicit valid root (including the repository root ""); unknown stays None."""
    value = config.get("source_root")
    return value if (isinstance(value, str) and value == value.strip() and value.lower() != UNKNOWN) else None


def original_identity(row, config, root) -> dict:
    """Translate the explicitly recorded original locator, keeping working-image bytes separate.

    An incomplete derived-original pair stays incomplete; a working hash cannot fill a
    missing source_sha256. This function never opens the original or an archive member.
    """
    root = Path(root).resolve()
    derived = any(row.get(key) not in (None, "", UNKNOWN) for key in ("source_path", "source_sha256"))
    explicit_root = explicit_source_root(config)
    root_known = explicit_root is not None
    base = explicit_root if derived and root_known else config.get("data_root", "")
    original = row.get("source_path") if derived else row.get("path")
    if original == UNKNOWN:
        original = None
    if derived and not root_known:
        original = None  # never guess an original's root from the working-image root
    path = (root / base / original).resolve() if original else None
    archive = (root / row["archive"]).resolve() if row.get("archive") else None
    original_sha = row.get("source_sha256", "") if derived else row.get("sha256", "")
    if not derived and row.get("parent_image_id") not in (None, "", UNKNOWN, row.get("sha256")):
        original_sha = ""  # a known different parent rules out treating these working bytes as original
    result = {
        "source_version": row["source"],
        "path": path.relative_to(root).as_posix() if path and path.is_relative_to(root) else "",
        "sha256": original_sha,
        "archive": archive.relative_to(root).as_posix() if archive and archive.is_relative_to(root) else "",
        "member": row.get("member", ""), "archive_sha256": row.get("archive_sha256", ""),
        "crop_box": json.loads(row["crop_box"]) if row.get("crop_box") else None,
    }
    result.update({key: row[key] for key in ("source_group", "source_url") if row.get(key) not in (None, "", UNKNOWN)})
    return result


def _unknown(problem: str) -> dict:
    return {"value": UNKNOWN, "scope": UNKNOWN, "problem": problem, "evidence": {}}


def use_verdict(item, row, root, expected_evidence=None) -> dict:
    """Judge one use item as recorded; anything short of a complete ``allowed`` is downgraded."""
    try:
        return normalize_use(item, root=root, expected_evidence=expected_evidence)
    except SourceEvidenceError as error:
        if "conflicting" in str(error) or "ambiguous" in str(error):
            raise BuildError(f"Conflicting source evidence: {error}") from error
        return _unknown(str(error))


def validate_declarations(row):
    """An explicit contradiction is an error even when the identity binding is missing."""
    uses = row.get(CATALOG_FIELD) or {}
    uses = uses if isinstance(uses, dict) else {}
    declared = {use: item.get(VALUE_KEY) for use, item in uses.items() if isinstance(item, dict)}
    granted = sorted(use for use, value in declared.items() if use != LOCAL_ANALYSIS_USE and value == "allowed")
    if declared.get(LOCAL_ANALYSIS_USE) != "allowed" and granted:
        raise BuildError(f"catalog row {row.get(CATALOG_KEY)} contradicts itself: local analysis is "
                         f"{declared.get(LOCAL_ANALYSIS_USE) or 'not recorded'} while {', '.join(granted)} is allowed")


def source_rights(row, root, *, expected_evidence=None) -> dict:
    """The verdicts of one catalog row; a row that contradicts itself stops the build."""
    validate_declarations(row)
    uses = row.get(CATALOG_FIELD) if isinstance(row, dict) else None
    uses = uses if isinstance(uses, dict) else {}
    expected_evidence = expected_evidence or {}
    verdicts = {use: use_verdict(uses.get(use), row, root, expected_evidence.get(use)) for use in USES}
    verdicts.update({use: use_verdict(uses[use], row, root, expected_evidence.get(use)) for use in EXTRA_USES if use in uses})
    if not uses:
        for verdict in verdicts.values():
            verdict["problem"] = MISSING_FIELD
    # A use the field records under a name this build does not read still counts as a granted use.
    declared = {use: item.get(VALUE_KEY) for use, item in uses.items() if isinstance(item, dict)}
    granted = [use for use, value in declared.items() if value == "allowed" and use != LOCAL_ANALYSIS_USE]
    if verdicts[LOCAL_ANALYSIS_USE]["value"] != "allowed" and granted:
        raise BuildError(f"catalog row {row.get(CATALOG_KEY)} contradicts itself: local analysis is "
                         f"{declared.get(LOCAL_ANALYSIS_USE) or 'not recorded'} while {', '.join(sorted(granted))} is allowed")
    verdicts["lines"] = {purpose: row.get(key) for purpose, key in PURPOSE_KEYS.items()}
    return verdicts


def bound_source_rights(record, samples, root, **expected) -> tuple[dict, dict]:
    """The public contract shared with PR6, applied to an explicitly bound source batch."""
    identity = verify_source_identity(record, samples, root=root, **expected)
    return source_rights(record, root, expected_evidence=identity["use_evidence"]), identity


def held_rights(verdicts: dict, hold: dict) -> dict:
    """The same verdicts with training kept unknown: the configuration holds a source whose
    evidence a person has not checked yet, whatever the catalog already says."""
    training = verdicts[TRAINING_USE]
    if training["value"] != "not_allowed":
        training = {**training, "value": UNKNOWN, "problem": HELD}
    return {**verdicts, TRAINING_USE: training, "held": hold}


def required_uses(purpose):
    return (TRAINING_USE, "distribution", "deployment") if purpose == "production_candidate" else (TRAINING_USE,)


def allows_training(verdicts: dict, purpose: str) -> bool:
    """The admission line of a purpose: training allowed, with a scope that covers the purpose
    and no refusal recorded for that line."""
    return (verdicts.get("lines", {}).get(purpose) != "not_allowed" and all(
        verdicts[use]["value"] == "allowed" and verdicts[use]["scope"] in PURPOSE_SCOPES[purpose]
        for use in required_uses(purpose)))


def training_reason(verdicts: dict, purpose: str) -> dict | None:
    """The reason a row carries when its source may not be trained on for the purpose; None if it may."""
    if allows_training(verdicts, purpose):
        return None
    use = next((use for use in required_uses(purpose) if verdicts[use]["value"] != "allowed"
                or verdicts[use]["scope"] not in PURPOSE_SCOPES[purpose]), TRAINING_USE)
    training = verdicts[use]
    evidence = training["evidence"]
    files = evidence.get("evidence_file") or []
    if training["value"] == "allowed" and verdicts.get("lines", {}).get(purpose) == "not_allowed":
        code, problem = REFUSED_CODE, REFUSED_LINE
        detail = f"the catalog refuses {purpose} use of this source"
    elif training["value"] == "allowed":
        code, problem = REFUSED_CODE, OUT_OF_SCOPE
        detail = f"{use} is allowed for {training['scope']} use, which does not cover {purpose}"
    elif training["value"] == "not_allowed":
        code, problem = REFUSED_CODE, NOT_ALLOWED
        detail = f"{use} is not allowed for this source"
    else:
        code, problem = PENDING_CODE, training["problem"]
        detail = f"the {use} use of this source is not settled"
    return {"code": code, "status": CODE_STATUS[code],
            "detail": f"{detail} ({problem}); evidence {', '.join(files) or UNKNOWN}",
            "evidence": files[0] if files else UNKNOWN,
            "rights": {"use": use, "value": training["value"], "scope": training["scope"],
                       "purpose": purpose, "problem": problem,
                       **({"hold": verdicts["held"]} if "held" in verdicts else {})}}


def legacy_allowed(sample, rule) -> bool:
    """The rule of the maize versions up to v20261222-04: the license text of the source table row
    must equal the one recorded for the source, and its rights status must be empty or admitted."""
    if not rule:
        return False
    status = sample["rights_status"]
    settled = status == "" or (status == "pending_review" and bool(rule.get("pending_rights_admitted")))
    return settled and license_key(sample["license"]) == license_key(rule["license"])
