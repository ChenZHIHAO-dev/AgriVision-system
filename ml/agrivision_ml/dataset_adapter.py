"""Metadata normalization only; input claims cannot grant admission or verification."""
import argparse
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re

SPLITS = frozenset({"train", "val", "dev", "calibration", "test", "reference"})
ORGANS = frozenset({"leaf", "edible_organ", "whole_plant", "unknown"})
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or any(ord(char) < 32 for char in value):
        raise ValueError(f"Nonempty {name} string required")
    return value.strip()


def _relative_path(value):
    if not isinstance(value, str) or value != value.strip():
        raise ValueError("Relative path must not contain surrounding whitespace")
    value = _text(value, "relative path")
    windows = PureWindowsPath(value)
    if windows.drive or windows.root or PurePosixPath(value).is_absolute():
        raise ValueError("Absolute, UNC and drive-relative paths are forbidden")
    parts = value.replace("\\", "/").split("/")
    if any(part in {"", ".", ".."} or part.endswith((".", " "))
           or any(char in part for char in ':*?"<>|')
           or part.split(".", 1)[0].upper() in RESERVED for part in parts):
        raise ValueError("Escaping or ambiguous relative path")
    return "/".join(parts)


def adapt_rows(adapter_file, rows):
    adapter = json.loads(Path(adapter_file).read_text(encoding="utf-8"))
    if not isinstance(adapter, dict) or type(adapter.get("schema_version")) is not int or adapter["schema_version"] != 1:
        raise ValueError("Unsupported dataset adapter schema")
    if adapter.get("training_allowed") is not False:
        raise ValueError("Adapter must explicitly declare training_allowed=false")
    organ = adapter.get("organ")
    if not isinstance(organ, str) or organ not in ORGANS:
        raise ValueError("Explicit adapter organ required")
    columns = adapter.get("columns")
    class_map = adapter.get("class_map")
    if not isinstance(columns, dict) or any(not isinstance(columns.get(name), str) or not columns[name].strip()
                                            for name in ("path", "label", "sha256", "group", "split")):
        raise ValueError("Explicit manifest columns required")
    if not isinstance(class_map, dict) or not class_map or any(
            not isinstance(key, str) or not key.strip() or not isinstance(value, str) or not value.strip()
            for key, value in class_map.items()):
        raise ValueError("Explicit nonempty author-label mapping required")
    organ_column = columns.get("organ", "organ")
    if not isinstance(organ_column, str) or not organ_column.strip():
        raise ValueError("Invalid organ column")
    converted = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Manifest row must be an object")
        label = row.get(columns["label"])
        if not isinstance(label, str) or label not in class_map:
            raise ValueError("Unmapped source label")
        digest = row.get(columns["sha256"])
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError("Exact lowercase SHA256 string required")
        source = _text(row.get("source_release"), "source release")
        if source.lower() in {"unknown", "must-be-bound-per-manifest", "pending", "unverified", "none", "null", "n/a", "tbd"}:
            raise ValueError("Actual source release must be bound")
        actual_organ = row.get(organ_column)
        if not isinstance(actual_organ, str) or actual_organ not in ORGANS or actual_organ != organ:
            raise ValueError("Row organ must explicitly match adapter organ; migrate legacy rows/columns.organ without inferring organ")
        split = row.get(columns["split"])
        if not isinstance(split, str) or split not in SPLITS:
            raise ValueError("Explicit legal split required; migrate legacy rows without a default split")
        group = row.get(columns["group"])
        if group is None or group == "":
            group = "unknown"
        else:
            group = _text(group, "declared group")
        # Construct a whitelist. Do not copy arbitrary input flags, statuses,
        # votes, proof claims or nested objects into a reusable manifest.
        converted.append({"path": _relative_path(row.get(columns["path"])), "sha256": digest,
                          "label": class_map[label], "author_label": label, "source_release": source,
                          "organ": actual_organ, "group": group, "split": split,
                          "training_allowed": False, "verification_status": "unverified",
                          "protection_receipt_status": "unverified", "admission_status": "not_admitted"})
    return converted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True, type=Path)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    from scripts.audit_dataset_layout import read_rows
    if args.input.suffix not in {'.csv', '.json', '.jsonl'}:
        parser.error('Input must be CSV, a JSON row array, or JSONL')
    rows = adapt_rows(args.adapter, read_rows(args.input))
    with args.output.open('x', encoding='utf8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
