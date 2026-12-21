"""Synthetic evidence bindings for admission entry regression fixtures."""
import hashlib
import json

from ml.agrivision_ml.source_evidence import PUBLICATION_SCHEMA, canonical_sha256


def bind_fixture_sources(root, records, samples, evidence, *, release="fixture-v1"):
    """Explicit synthetic publication/inventory records for existing metadata-only entry fixtures."""
    def write(relative, value):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value, encoding="utf-8")
        return {"path": relative, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}

    entries = []
    for record in records:
        source = record["dataset_id"]
        expected = {"source_version": source, "source_release": release,
                    "publication_id": f"example.invalid/fixture/{source}/{release}"}
        owned = [sample for sample in samples if sample["source_version"] == source]
        inventory = write(f"docs/local/source-contract/{source}-originals.jsonl", "".join(json.dumps(row) + "\n" for row in owned))
        publication = write(f"docs/local/source-contract/{source}-publication.json", json.dumps({
            "schema": PUBLICATION_SCHEMA, **expected, "originals_manifest": inventory,
            "use_evidence": {use: [evidence] for use in ("local_analysis", "training", "distribution", "deployment")}}))
        record["source_identity"] = {**expected, "publication": publication, "originals_manifest": inventory}
        entries.append({**expected, "dataset_id": source, "catalog_record_sha256": canonical_sha256(record),
                        "evidence": [evidence]})
    return entries
