import copy

import pytest

from ml.agrivision_ml.source_evidence import SourceEvidenceError, normalize_use, verify_source_identity
from source_evidence_fixtures import source_evidence_fixture


def test_shared_source_contract_binds_publication_originals_and_expected_use_hash(tmp_path):
    fixture = source_evidence_fixture(tmp_path)
    identity = verify_source_identity(fixture["record"], fixture["samples"], root=tmp_path, **fixture["expected"])
    verdict = normalize_use(fixture["record"]["allowed_uses"]["training"], root=tmp_path,
                            expected_evidence=identity["use_evidence"]["training"])
    assert verdict["value"] == "allowed" and identity["originals"] == fixture["samples"]


@pytest.mark.parametrize("field", ["evidence_file", "evidence", "evidence_path"])
def test_public_and_legacy_paths_share_one_strict_contract(tmp_path, field):
    fixture = source_evidence_fixture(tmp_path)
    item = fixture["record"]["allowed_uses"]["training"]
    paths = item.pop("evidence_file")
    item[field] = paths[0] if field != "evidence" else paths
    assert normalize_use(item, root=tmp_path, expected_evidence=[fixture["evidence"]])["value"] == "allowed"


@pytest.mark.parametrize("fault", ["release", "source", "publication", "original", "hash", "alias", "wrong_use", "no_hash"])
def test_shared_contract_refuses_cross_source_version_original_and_evidence_conflicts(tmp_path, fault):
    fixture = source_evidence_fixture(tmp_path)
    record, expected = fixture["record"], fixture["expected"]
    if fault in ("release", "source", "publication"):
        key = {"release": "source_release", "source": "source_version", "publication": "publication_id"}[fault]
        expected[key] = "wrong-identity"
    elif fault == "original":
        fixture["samples"][0]["sha256"] = "0" * 64
    elif fault == "hash":
        (tmp_path / fixture["evidence"]["path"]).write_text("changed bytes", encoding="utf-8")
    elif fault in ("alias", "wrong_use"):
        item = record["allowed_uses"]["training"]
        (tmp_path / "other.txt").write_text("other evidence", encoding="utf-8")
        if fault == "alias":
            item["evidence_path"] = "other.txt"
        else:
            import hashlib

            item["evidence_file"] = "other.txt"
            item["evidence_sha256"] = {"other.txt": hashlib.sha256(b"other evidence").hexdigest()}
    else:
        del record["allowed_uses"]["training"]["evidence_sha256"]
    try:
        identity = verify_source_identity(record, fixture["samples"], root=tmp_path, **expected)
        verdict = normalize_use(record["allowed_uses"]["training"], root=tmp_path,
                                expected_evidence=identity["use_evidence"]["training"])
    except SourceEvidenceError:
        return
    assert verdict["value"] == "unknown"


def test_same_alias_set_is_compatible_but_duplicate_paths_are_ambiguous(tmp_path):
    fixture = source_evidence_fixture(tmp_path)
    item = copy.deepcopy(fixture["record"]["allowed_uses"]["training"])
    item["evidence"] = list(item["evidence_file"])
    assert normalize_use(item, root=tmp_path, expected_evidence=[fixture["evidence"]])["value"] == "allowed"
    item["evidence"].append(item["evidence"][0])
    with pytest.raises(SourceEvidenceError, match="duplicate"):
        normalize_use(item, root=tmp_path, expected_evidence=[fixture["evidence"]])


def test_nonempty_release_cannot_override_verified_publication(tmp_path):
    fixture = source_evidence_fixture(tmp_path)
    fixture["record"]["source_identity"]["source_release"] = "invented-v2"
    fixture["expected"]["source_release"] = "invented-v2"
    with pytest.raises(SourceEvidenceError, match="publication conflicts"):
        verify_source_identity(fixture["record"], fixture["samples"], root=tmp_path, **fixture["expected"])


@pytest.mark.parametrize("value", ["not_allowed", "unknown"])
@pytest.mark.parametrize("fault", ["conflict", "duplicate"])
def test_non_allowed_values_still_reject_ambiguous_evidence_aliases(tmp_path, value, fault):
    fixture = source_evidence_fixture(tmp_path)
    item = fixture["record"]["allowed_uses"]["training"]
    item["value"] = value
    item["evidence"] = ["other.txt"] if fault == "conflict" else item["evidence_file"] * 2
    with pytest.raises(SourceEvidenceError, match="conflicting"):
        normalize_use(item, root=tmp_path)
