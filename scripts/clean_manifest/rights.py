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

from pathlib import Path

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
SCOPES = ("research_only", "production", "unrestricted")
# Every item supplies its own scope and evidence metadata; a prose attachment cannot fill
# missing structured fields. The original catalog fields are never rewritten.
VALUE_KEY, SCOPE_KEY, NOTE_KEY = "value", "scope", "note"
EVIDENCE_FILE_KEYS = ("evidence_file", "evidence")
EVIDENCE_KEYS = ("clause_location", "rights_holder", "conditions", "evidence_date")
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


def _unknown(problem: str) -> dict:
    return {"value": UNKNOWN, "scope": UNKNOWN, "problem": problem, "evidence": {}}


def evidence_files(item: dict) -> list[str]:
    """The evidence files an item names, as paths relative to the repository root."""
    files = []
    for key in EVIDENCE_FILE_KEYS:
        value = item.get(key)
        files += [name for name in (value if isinstance(value, list) else [value])
                  if isinstance(name, str) and name.strip()]
    return files


def use_verdict(item, row, root) -> dict:
    """Judge one use item as recorded; anything short of a complete ``allowed`` is downgraded."""
    if not isinstance(item, dict):
        return _unknown(MISSING_USE)
    value = item.get(VALUE_KEY)
    if value not in VALUES:
        return _unknown(INVALID_VALUE if value else MISSING_USE)
    scope = item.get(SCOPE_KEY) if item.get(SCOPE_KEY) in SCOPES else UNKNOWN
    files = evidence_files(item)
    evidence = {"evidence_file": files, **{key: item.get(key) for key in (*EVIDENCE_KEYS, NOTE_KEY)}}
    if value != "allowed":
        return {"value": value, "scope": scope, "problem": None, "evidence": evidence}
    verdict = {"value": UNKNOWN, "scope": scope, "problem": None, "evidence": {}}
    if scope == UNKNOWN:
        return {**verdict, "problem": INVALID_SCOPE}
    blank = [key for key in EVIDENCE_KEYS if not isinstance(item.get(key), str) or not item[key].strip()]
    absent = sorted({name for name in files if not (Path(root) / name).is_file()})
    if not files or blank or absent:
        missing = [MISSING_EVIDENCE] + ([] if files else ["no evidence file"]) + blank + [
            f"file not found: {name}" for name in absent]
        return {**verdict, "problem": "; ".join(missing)}
    return {**verdict, "value": "allowed", "evidence": evidence}


def source_rights(row, root) -> dict:
    """The verdicts of one catalog row; a row that contradicts itself stops the build."""
    uses = row.get(CATALOG_FIELD) if isinstance(row, dict) else None
    uses = uses if isinstance(uses, dict) else {}
    verdicts = {use: use_verdict(uses.get(use), row, root) for use in USES}
    verdicts.update({use: use_verdict(uses[use], row, root) for use in EXTRA_USES if use in uses})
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


def held_rights(verdicts: dict, hold: dict) -> dict:
    """The same verdicts with training kept unknown: the configuration holds a source whose
    evidence a person has not checked yet, whatever the catalog already says."""
    training = verdicts[TRAINING_USE]
    if training["value"] != "not_allowed":
        training = {**training, "value": UNKNOWN, "problem": HELD}
    return {**verdicts, TRAINING_USE: training, "held": hold}


def allows_training(verdicts: dict, purpose: str) -> bool:
    """The admission line of a purpose: training allowed, with a scope that covers the purpose
    and no refusal recorded for that line."""
    training = verdicts[TRAINING_USE]
    return (training["value"] == "allowed" and training["scope"] in PURPOSE_SCOPES[purpose]
            and verdicts.get("lines", {}).get(purpose) != "not_allowed")


def training_reason(verdicts: dict, purpose: str) -> dict | None:
    """The reason a row carries when its source may not be trained on for the purpose; None if it may."""
    training = verdicts[TRAINING_USE]
    if allows_training(verdicts, purpose):
        return None
    evidence = training["evidence"]
    files = evidence.get("evidence_file") or []
    if training["value"] == "allowed" and verdicts.get("lines", {}).get(purpose) == "not_allowed":
        code, problem = REFUSED_CODE, REFUSED_LINE
        detail = f"the catalog refuses {purpose} use of this source"
    elif training["value"] == "allowed":
        code, problem = REFUSED_CODE, OUT_OF_SCOPE
        detail = f"training is allowed for {training['scope']} use, which does not cover {purpose}"
    elif training["value"] == "not_allowed":
        code, problem = REFUSED_CODE, NOT_ALLOWED
        detail = "training is not allowed for this source"
    else:
        code, problem = PENDING_CODE, training["problem"]
        detail = "the training use of this source is not settled"
    return {"code": code, "status": CODE_STATUS[code],
            "detail": f"{detail} ({problem}); evidence {', '.join(files) or UNKNOWN}",
            "evidence": files[0] if files else UNKNOWN,
            "rights": {"use": TRAINING_USE, "value": training["value"], "scope": training["scope"],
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
