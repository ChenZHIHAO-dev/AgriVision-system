"""One synthetic source row consumed unchanged by PR6 and PR11; no media is read/written."""
import hashlib
import json

from ml.agrivision_ml.source_evidence import PUBLICATION_SCHEMA


def source_evidence_fixture(root):
    def write(path, value):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value, encoding="utf-8")
        return {"path": path, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}

    license_ref = write("evidence/source-a-license.txt", "synthetic source-a v1 license evidence")
    sample = {"source_version": "source-a-v1", "path": "originals/source-a.jpg",
              "sha256": hashlib.sha256(b"synthetic original source-a bytes").hexdigest(),
              "source_group": "declared-session-a", "source_url": "https://example.invalid/source-a/v1"}
    inventory = write("evidence/source-a-originals.jsonl", json.dumps(sample) + "\n")
    expected = {"source_version": "source-a-v1", "source_release": "v1", "publication_id": "example.invalid/source-a/1"}
    uses = ("local_analysis", "training", "distribution", "deployment")
    publication = write("evidence/source-a-publication.json", json.dumps({
        "schema": PUBLICATION_SCHEMA, **expected, "originals_manifest": inventory,
        "use_evidence": {use: [license_ref] for use in uses}}))
    allowed = {"value": "allowed", "scope": "production", "evidence_file": [license_ref["path"]],
               "evidence_sha256": {license_ref["path"]: license_ref["sha256"]}, "clause_location": "fixture clause 1",
               "rights_holder": "synthetic source-a holder", "conditions": "synthetic test only",
               "evidence_date": "2026-12-22", "note": "not a real license"}
    record = {"dataset_id": "source_a_catalog", "source_identity": {**expected, "publication": publication,
                                                                               "originals_manifest": inventory},
              "allowed_uses": {use: dict(allowed) for use in uses}}
    return {"record": record, "samples": [sample], "expected": expected,
            "evidence": license_ref, "publication": publication, "inventory": inventory}
