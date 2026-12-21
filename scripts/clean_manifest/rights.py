"""Usage rights of one source, read from the catalog row; nothing here edits the catalog.

A catalog row of ``data/catalog/sources.jsonl`` may carry ``allowed_uses`` with one item for each
of the four uses. An item names a value (``allowed``, ``not_allowed``, ``unknown``), a scope
(``research_only``, ``production``, ``unrestricted``) and its evidence. A row that is trainable
under a purpose must carry ``allowed`` for training with a scope that covers the purpose and
every evidence field filled; anything less is ``unknown`` or ``not_allowed`` and is never
trainable. The data curator fills the field; the build reads and checks it.

The field names below are what this build reads. They are constants so that they can be aligned
in one place if the catalog settles on other names.
"""
from __future__ import annotations

from scripts.build_maize_clean_manifest import UNKNOWN, BuildError, license_key

RIGHTS_RULE = "allowed-uses-v1"
LEGACY_RULE = "legacy"
# The catalog field, its four uses, and the name of the row each source is found by.
CATALOG_FIELD = "allowed_uses"
CATALOG_KEY = "dataset_id"
USES = ("local_analysis", "training", "distribution", "deployment")
TRAINING_USE = "training"
LOCAL_ANALYSIS_USE = "local_analysis"
VALUES = ("allowed", "not_allowed", "unknown")
SCOPES = ("research_only", "production", "unrestricted")
# Keys of one use item: the value, the scope, five evidence fields and a free note.
VALUE_KEY, SCOPE_KEY, NOTE_KEY = "value", "scope", "note"
EVIDENCE_KEYS = ("evidence_file", "clause_location", "rights_holder", "conditions", "evidence_date")
# Which scopes cover each admission line. Research is covered by a research-only or an unrestricted
# grant; ``production`` alone is read as not naming research.
PURPOSE_SCOPES = {"research": ("research_only", "unrestricted"),
                  "production_candidate": ("production", "unrestricted")}
DEFAULT_PURPOSE = "research"
# Reason codes of a row whose training use is not allowed for the build's purpose, and the status
# each one imposes. An unresolved right waits as pending; a refused right excludes the row.
PENDING_CODE, REFUSED_CODE = "权利待核", "权利不允许"
CODE_STATUS = {PENDING_CODE: "pending", REFUSED_CODE: "excluded"}
# What is left when the catalog says nothing usable.
MISSING_FIELD, MISSING_USE, INVALID_VALUE, INVALID_SCOPE, MISSING_EVIDENCE, OUT_OF_SCOPE = (
    "catalog_row_has_no_allowed_uses", "use_not_recorded", "value_not_recognised",
    "scope_not_recognised", "evidence_incomplete", "scope_does_not_cover_purpose")


def use_verdict(item) -> dict:
    """Judge one use item as recorded; anything short of a complete ``allowed`` is downgraded."""
    if not isinstance(item, dict):
        return {"value": UNKNOWN, "scope": UNKNOWN, "problem": MISSING_USE, "evidence": {}}
    value, scope = item.get(VALUE_KEY), item.get(SCOPE_KEY)
    verdict = {"value": UNKNOWN, "scope": UNKNOWN, "problem": None, "evidence": {}}
    if value not in VALUES:
        return {**verdict, "problem": INVALID_VALUE if value else MISSING_USE}
    if value == "allowed":
        verdict.update(scope=scope if scope in SCOPES else UNKNOWN)
        if verdict["scope"] == UNKNOWN:
            return {**verdict, "problem": INVALID_SCOPE}
        evidence = {key: item.get(key) for key in (*EVIDENCE_KEYS, NOTE_KEY)}
        missing = [key for key in EVIDENCE_KEYS if not isinstance(evidence[key], str) or not evidence[key].strip()]
        if missing:
            return {**verdict, "problem": f"{MISSING_EVIDENCE}: {', '.join(missing)}"}
        return {**verdict, "evidence": evidence}
    # A refused or unknown use is recorded as such; its scope and evidence are kept when present.
    return {**verdict, "value": value, "scope": scope if scope in SCOPES else UNKNOWN, "problem": None,
            "evidence": {key: item.get(key) for key in (*EVIDENCE_KEYS, NOTE_KEY) if item.get(key) not in (None, "")}}


def source_rights(row) -> dict:
    """The four verdicts of one catalog row; a row that contradicts itself stops the build."""
    uses = (row or {}).get(CATALOG_FIELD)
    verdicts = {use: use_verdict(uses.get(use) if isinstance(uses, dict) else None) for use in USES}
    if not isinstance(uses, dict):
        for verdict in verdicts.values():
            verdict["problem"] = MISSING_FIELD
    declared = {use: (uses.get(use) or {}).get(VALUE_KEY) if isinstance(uses, dict) and isinstance(uses.get(use), dict)
                else None for use in USES}
    if declared[LOCAL_ANALYSIS_USE] != "allowed" and any(declared[use] == "allowed" for use in USES
                                                        if use != LOCAL_ANALYSIS_USE):
        raise BuildError(f"catalog row {row.get(CATALOG_KEY)} contradicts itself: local analysis is "
                         f"{declared[LOCAL_ANALYSIS_USE] or 'not recorded'} while "
                         f"{', '.join(use for use in USES if use != LOCAL_ANALYSIS_USE and declared[use] == 'allowed')} is allowed")
    return verdicts


def allows_training(verdicts: dict, purpose: str) -> bool:
    """The admission line of a purpose: training allowed, with a scope that covers the purpose."""
    training = verdicts[TRAINING_USE]
    return training["value"] == "allowed" and training["scope"] in PURPOSE_SCOPES[purpose]


def training_reason(verdicts: dict, purpose: str) -> dict | None:
    """The reason a row carries when its source may not be trained on for the purpose; None if it may."""
    training = verdicts[TRAINING_USE]
    if allows_training(verdicts, purpose):
        return None
    evidence = training["evidence"]
    if training["value"] == "allowed":
        code, problem = REFUSED_CODE, OUT_OF_SCOPE
        detail = (f"training is allowed for {training['scope']} use, which does not cover {purpose}")
    elif training["value"] == "not_allowed":
        code, problem = REFUSED_CODE, None
        detail = "training is not allowed for this source"
    else:
        code, problem = PENDING_CODE, training["problem"]
        detail = "the training use of this source is not settled"
    clause = evidence.get("clause_location") or UNKNOWN
    holder = evidence.get("rights_holder") or UNKNOWN
    return {"code": code, "status": CODE_STATUS[code],
            "detail": f"{detail} ({problem}); clause {clause}; rights holder {holder}",
            "evidence": evidence.get("evidence_file") or UNKNOWN,
            "rights": {"use": TRAINING_USE, "value": training["value"], "scope": training["scope"],
                       "purpose": purpose, "problem": problem}}


def legacy_allowed(sample, rule) -> bool:
    """The rule of the maize versions up to v20261222-04: the license text of the source table row
    must equal the one recorded for the source, and its rights status must be empty or admitted."""
    if not rule:
        return False
    status = sample["rights_status"]
    settled = status == "" or (status == "pending_review" and bool(rule.get("pending_rights_admitted")))
    return settled and license_key(sample["license"]) == license_key(rule["license"])
