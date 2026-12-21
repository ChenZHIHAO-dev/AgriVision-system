"""Shared, metadata-only source contract. This module grants no permission and reads no media.

Expected release/publication identities and hashes are supplied by prior source review. Neither
entry may infer them from filenames, current bytes, a license string or a working image digest.
"""
import hashlib
import json
from pathlib import Path
import re


CONTRACT = "agrivision-source-evidence/1"
PUBLICATION_SCHEMA = "agrivision-source-publication/1"
PATH_KEYS = ("evidence_file", "evidence", "evidence_path")
METADATA_KEYS = ("clause_location", "rights_holder", "conditions", "evidence_date")
SCOPES = ("research_only", "production", "unrestricted")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class SourceEvidenceError(ValueError):
    """Missing, ambiguous or conflicting metadata. Callers must fail closed for the source."""


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise SourceEvidenceError(f"{name} missing or invalid")
    return value


def _path(root, relative):
    _text(relative, "path")
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise SourceEvidenceError(f"path escapes source root: {relative}")
    return path.relative_to(root).as_posix(), path


def _hash(value):
    if not isinstance(value, str) or not HEX64.fullmatch(value):
        raise SourceEvidenceError("expected SHA256 missing or invalid")
    return value


def verify_file_reference(reference, *, root):
    """Verify only a metadata/evidence file against an already expected hash, never an image."""
    root = Path(root).resolve()
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise SourceEvidenceError("evidence reference requires path and expected sha256")
    relative, path = _path(root, reference["path"])
    expected = _hash(reference["sha256"])
    if not path.is_file():
        raise SourceEvidenceError(f"evidence file not found: {relative}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise SourceEvidenceError(f"evidence SHA256 mismatch: {relative}")
    return {"path": relative, "sha256": expected}


def _references(references, root):
    if not isinstance(references, list) or not references:
        raise SourceEvidenceError("fixed evidence references missing")
    result = [verify_file_reference(entry, root=root) for entry in references]
    if len({entry["path"] for entry in result}) != len(result):
        raise SourceEvidenceError("ambiguous duplicate evidence path")
    return sorted(result, key=lambda entry: entry["path"])


def normalize_use(item, *, root, expected_evidence=None):
    """Return {value, scope, problem, evidence}; unknown never authorizes use.

    evidence contains canonical evidence_file (paths), evidence_sha256 and the four metadata
    fields plus note. Public evidence_file/evidence and legacy evidence_path must describe the
    same complete path set if present together. Conflicts raise SourceEvidenceError; missing
    evidence returns unknown with a reason. expected_evidence comes from verified publication.
    """
    root = Path(root).resolve()
    unknown = {"value": "unknown", "scope": "unknown", "problem": "use_not_recorded", "evidence": {}}
    if not isinstance(item, dict):
        return unknown
    value, scope = item.get("value"), item.get("scope")
    if value not in ("allowed", "not_allowed", "unknown"):
        return {**unknown, "problem": "value_not_recognised"}
    if value != "allowed":
        return {**unknown, "value": value, "scope": scope if scope in SCOPES else "unknown", "problem": None}
    try:
        if scope not in SCOPES:
            raise SourceEvidenceError("scope_not_recognised")
        declared = []
        for key in PATH_KEYS:
            if key not in item:
                continue
            paths = item[key] if isinstance(item[key], list) else [item[key]]
            if not paths:
                raise SourceEvidenceError("evidence_incomplete: no evidence file")
            paths = [_path(root, path)[0] for path in paths]
            if len(set(paths)) != len(paths):
                raise SourceEvidenceError("conflicting duplicate evidence paths")
            declared.append(sorted(paths))
        if not declared:
            raise SourceEvidenceError("evidence_incomplete: no evidence file")
        if any(paths != declared[0] for paths in declared[1:]):
            raise SourceEvidenceError("conflicting evidence_file/evidence/evidence_path declarations")
        metadata = {key: _text(item.get(key), key) for key in METADATA_KEYS}
        expected = item.get("evidence_sha256")
        if not isinstance(expected, dict) or set(expected) != set(declared[0]):
            raise SourceEvidenceError("evidence_incomplete: expected evidence_sha256 missing")
        actual = _references([{"path": path, "sha256": expected[path]} for path in declared[0]], root)
        fixed = _references(expected_evidence, root)
        if actual != fixed:
            raise SourceEvidenceError("conflicting evidence: use does not match fixed source publication")
    except SourceEvidenceError as error:
        if "conflicting" in str(error) or "ambiguous" in str(error):
            raise
        return {**unknown, "scope": scope if scope in SCOPES else "unknown", "problem": str(error)}
    return {"value": "allowed", "scope": scope, "problem": None,
            "evidence": {"evidence_file": declared[0], "evidence_sha256": {entry["path"]: entry["sha256"] for entry in actual},
                         **metadata, "note": item.get("note")}}


def _original(sample, root):
    if not isinstance(sample, dict):
        raise SourceEvidenceError("original identity must be an object")
    result = {"source_version": _text(sample.get("source_version"), "source_version"),
              "path": _path(root, sample.get("path"))[0], "sha256": _hash(sample.get("sha256"))}
    archive, member = sample.get("archive"), sample.get("member")
    absent = (None, "", "unknown")
    if archive not in absent or member not in absent:
        if archive in absent or member in absent:
            raise SourceEvidenceError("archive/member original identity incomplete")
        member = _text(member, "member")
        if "\\" in member or ":" in member or Path(member).is_absolute() or ".." in Path(member).parts:
            raise SourceEvidenceError("archive member path invalid")
        result.update(archive=_path(root, archive)[0], member=member,
                      archive_sha256=_hash(sample.get("archive_sha256")))
    crop = sample.get("crop_box")
    if crop not in absent:
        if isinstance(crop, str):
            try:
                crop = json.loads(crop)
            except ValueError:
                raise SourceEvidenceError("crop_box invalid") from None
        if (not isinstance(crop, list) or len(crop) != 4 or any(type(value) is not int for value in crop)
                or not (0 <= crop[0] < crop[2] and 0 <= crop[1] < crop[3])):
            raise SourceEvidenceError("crop_box invalid")
        result["crop_box"] = crop
    for key in ("source_group", "source_url"):
        if key in sample:
            result[key] = _text(sample[key], key)
    return result


def verify_source_identity(record, samples, *, root, source_version, source_release, publication_id):
    """Verify a source batch against fixed publication and original metadata, no media I/O.

    Returns contract/source_version/source_release/publication_id, verified publication and
    originals_manifest references, use_evidence, matched originals and identity_sha256.
    Any missing/conflicting source or sample raises SourceEvidenceError for the entire source.
    Expected release/publication IDs must come from explicit entry configuration/mapping.
    """
    root = Path(root).resolve()
    expected = {"source_version": _text(source_version, "expected source_version"),
                "source_release": _text(source_release, "expected source_release"),
                "publication_id": _text(publication_id, "expected publication_id")}
    identity = record.get("source_identity") if isinstance(record, dict) else None
    if not isinstance(identity, dict) or any(identity.get(key) != value for key, value in expected.items()):
        raise SourceEvidenceError("source version/release/publication identity missing or conflicting")
    publication = verify_file_reference(identity.get("publication"), root=root)
    document = json.loads((root / publication["path"]).read_text(encoding="utf-8-sig"))
    if (not isinstance(document, dict) or document.get("schema") != PUBLICATION_SCHEMA
            or any(document.get(key) != value for key, value in expected.items())):
        raise SourceEvidenceError("verified publication conflicts with expected source version/release/identity")
    originals = verify_file_reference(identity.get("originals_manifest"), root=root)
    if document.get("originals_manifest") != originals:
        raise SourceEvidenceError("originals manifest conflicts with fixed publication")
    uses = document.get("use_evidence")
    if not isinstance(uses, dict) or not uses:
        raise SourceEvidenceError("publication has no fixed use evidence")
    use_evidence = {use: _references(references, root) for use, references in uses.items()}
    indexed = {}
    for line in (root / originals["path"]).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        entry = _original(json.loads(line), root)
        if entry["source_version"] != source_version:
            raise SourceEvidenceError("original inventory crosses source versions")
        key = (entry["path"], entry.get("archive"), entry.get("member"), json.dumps(entry.get("crop_box")))
        if key in indexed:
            raise SourceEvidenceError("ambiguous duplicate original identity")
        indexed[key] = entry
    if not indexed:
        raise SourceEvidenceError("original inventory empty")
    matched = []
    for sample in samples:
        normalized = _original(sample, root)
        key = (normalized["path"], normalized.get("archive"), normalized.get("member"), json.dumps(normalized.get("crop_box")))
        entry = indexed.get(key)
        if entry is None or any(entry.get(key) != value for key, value in normalized.items()):
            raise SourceEvidenceError("original sample identity missing or conflicting with fixed inventory")
        matched.append(entry)
    binding = {"contract": CONTRACT, **expected, "publication": publication, "originals_manifest": originals,
               "use_evidence": use_evidence, "originals": matched}
    return {**binding, "identity_sha256": canonical_sha256(binding)}
