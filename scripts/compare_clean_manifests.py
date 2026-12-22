"""Compare a rebuilt cleaned manifest with a reference version, row by row.

Usage (repository root)::

    python scripts/compare_clean_manifests.py --reference data/datasets/disease/maize/v20261222-04 \\
        --candidate docs/local/clean-manifest-diagnostic/maize/v20261222-04

Both directories are read only. Every manifest row must be identical after the fields a rebuild
may legitimately change are set aside (``label_mapping_version``, ``review_ref``, and the
``diagnostic`` marker and ``usage_if_valid`` of a diagnostic copy), and so must the sample lists
of ``splits.json``, every count of the reference ``stats.json``, the evaluation list map, the
fingerprint gap and the rescan. The exit code is 0 when the two agree and 1 when they differ.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Fields a rebuild may write differently: they name the label table file, the review file of the
# version, and the kind of copy. Everything else is the content of the dataset.
SET_ASIDE = ("label_mapping_version", "review_ref", "diagnostic", "usage_if_valid")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalise(row: dict) -> dict:
    """Read a diagnostic copy as the build judged it before it withdrew every trainable usage."""
    row = dict(row)
    if "usage_if_valid" in row:
        row["usage"], row["trainable"] = row["usage_if_valid"], row["usage_if_valid"] == "train"
    return row


def compare(reference: Path, candidate: Path) -> dict:
    result = {"reference": reference.as_posix(), "candidate": candidate.as_posix(), "differences": {}}
    documents = [read_jsonl(folder / "manifest.jsonl") for folder in (reference, candidate)]
    for side, rows in zip(("reference", "candidate"), documents):
        duplicates = [key for key, count in Counter(row["sample_id"] for row in rows).items() if count > 1]
        if duplicates:
            result["differences"][f"{side}_duplicate_sample_ids"] = duplicates
    left, right = [{row["sample_id"]: normalise(row) for row in rows} for rows in documents]
    differing = Counter()
    examples = []
    for key in sorted(set(left) | set(right)):
        if key not in left or key not in right:
            differing["row missing on one side"] += 1
            examples.append({"sample_id": key, "side": "reference" if key in left else "candidate"})
            continue
        fields = sorted(name for name in set(left[key]) | set(right[key])
                        if name not in SET_ASIDE and left[key].get(name) != right[key].get(name))
        differing.update(fields)
        if fields and len(examples) < 10:
            name = fields[0]
            examples.append({"sample_id": key, "fields": fields, "field": name,
                             "reference": left[key].get(name), "candidate": right[key].get(name)})
    result["rows"] = {"reference": len(left), "candidate": len(right), "identical": sum(
        key in right and {k: v for k, v in left[key].items() if k not in SET_ASIDE}
        == {k: v for k, v in right[key].items() if k not in SET_ASIDE} for key in left)}
    if differing:
        result["differences"]["manifest_rows"] = {"by_field": dict(sorted(differing.items())), "examples": examples}
    result["label_mapping_version"] = {"reference": sorted({row.get("label_mapping_version", "") for row in left.values()}),
                                       "candidate": sorted({row.get("label_mapping_version", "") for row in right.values()})}
    for name in ("splits.json", "rescan.json"):
        a, b = json.loads((reference / name).read_text(encoding="utf-8")), json.loads((candidate / name).read_text(encoding="utf-8"))
        if name == "splits.json" and b.get("diagnostic"):
            # A diagnostic copy lists every row as reference; compare the usage the build judged.
            b.update({usage: [row["sample_id"] for row in right.values() if row["usage"] == usage]
                      for usage in ("train", "dev", "reference")})
        for document in (a, b):
            document.pop("diagnostic", None)
            document.pop("dataset", None)
        if a != b:
            result["differences"][name] = {"fields": sorted(key for key in set(a) | set(b) if a.get(key) != b.get(key))}
    a, b = json.loads((reference / "stats.json").read_text(encoding="utf-8")), json.loads((candidate / "stats.json").read_text(encoding="utf-8"))
    missing = [key for key in a if key not in b]
    changed = sorted(key for key in a if key in b and a[key] != b[key])
    if missing or changed:
        result["differences"]["stats.json"] = {"changed": changed, "missing": missing}
    for name in ("evaluation-list-map.jsonl", "fingerprint-gap.jsonl"):
        if (reference / name).read_text(encoding="utf-8") != (candidate / name).read_text(encoding="utf-8"):
            result["differences"][name] = {"reference_rows": len(read_jsonl(reference / name)),
                                           "candidate_rows": len(read_jsonl(candidate / name))}
    result["identical"] = not result["differences"]
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, help="dataset directory of the version to compare with")
    parser.add_argument("--candidate", required=True, help="dataset directory of the rebuilt version")
    parser.add_argument("--json", help="also write the comparison here; must not lie under data/")
    options = parser.parse_args(argv)
    if options.json:
        target = Path(options.json).resolve()
        if any(path.parent.name == "data" and path.name in {"datasets", "reviews", "quarantine"} for path in target.parents):
            print(f"compare_clean_manifests: {target} lies in a formal location", file=sys.stderr)
            return 2
    result = compare(Path(options.reference).resolve(), Path(options.candidate).resolve())
    if options.json:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline=chr(10))
    print(json.dumps({key: value for key, value in result.items() if key != "differences"}, ensure_ascii=False, indent=1))
    print(json.dumps(result["differences"], ensure_ascii=False, indent=1) if result["differences"] else "identical")
    return 0 if result["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
