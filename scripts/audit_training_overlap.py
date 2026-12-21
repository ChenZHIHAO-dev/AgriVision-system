"""Audit explicit training inputs against frozen evaluation identities.

The default command reads manifests only. ``--execute --approval`` additionally
computes machine-only SHA256 and DCT pHash fingerprints; it never changes a split,
deletes an image, displays evaluation images or selects a model. All input roots,
manifest hashes, image bounds and the output directory belong to the reviewed plan.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image, ImageOps
from scipy.fftpack import dct


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("original", "mirror", "flip", "rotate180")


def peak_resident_bytes() -> int:
    """Read the OS memory counter without adding a monitoring dependency."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ["peak_working_set", "working_set", "peak_paged",
                                                   "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile"]]

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        result = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb)
        if not result:
            raise OSError(ctypes.get_last_error(), "Cannot read process memory counter")
        return counters.peak_working_set
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@lru_cache(maxsize=200_000)
def inside(root: Path, value: str | Path) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path outside repository: {value}")
    return path


def read_manifest(root: Path, spec: dict) -> list[dict]:
    """Read a pinned CSV/JSON or a small pinned member of an existing archive."""
    path = inside(root, spec.get("archive") or spec["manifest"])
    if "archive" in spec:
        member = spec["manifest"]
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(member)
            if info.file_size > 32 * 1024 * 1024:
                raise ValueError("Manifest archive member exceeds 32 MiB")
            content = archive.read(member)
    else:
        content = path.read_bytes()
    if digest(content) != spec["sha256"]:
        raise ValueError(f"Manifest identity changed: {spec['manifest']}")
    text = content.decode("utf-8-sig")
    if spec["manifest"].endswith(".json"):
        rows = json.loads(text)
        if isinstance(rows, dict):
            rows = rows.get("rows", rows.get("images"))
        if not isinstance(rows, list):
            raise ValueError("JSON manifest must contain a row list")
        return rows
    return list(csv.DictReader(StringIO(text)))


def inventory(root: Path, specs: list[dict]) -> dict[str, dict]:
    root = root.resolve()
    entries: dict[str, dict] = {}
    for spec in specs:
        image_root = inside(root, spec["data_root"])
        for line, row in enumerate(read_manifest(root, spec), 2):
            if row.get("split", "").lower() not in spec["splits"]:
                continue
            value = row.get("path") or row.get("work_path")
            if not value:
                raise ValueError(f"Selected row has no image path: {spec['manifest']}:{line}")
            # Metadata plans do not resolve every image/symlink. The real read in
            # fingerprint() resolves it and checks the repository boundary again.
            path = Path(os.path.abspath(image_root / value))
            if not path.is_relative_to(image_root) or not path.is_relative_to(root):
                raise ValueError("Image root is outside repository")
            sha = row.get("sha256", "").strip().lower()
            if sha and (len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)):
                raise ValueError("Invalid declared SHA256")
            relative = path.relative_to(root).as_posix()
            key = sha or "path:" + relative
            item = entries.setdefault(key, {"declared_sha256": sha, "paths": [], "references": []})
            if relative not in item["paths"]:
                item["paths"].append(relative)
            item["references"].append({
                "manifest": spec["manifest"], "archive": spec.get("archive"),
                "manifest_sha256": spec["sha256"], "line": line,
                "split": row["split"], "role": spec.get("role", "evaluation"),
                "label": row.get("label", ""),
                "group": row.get("group", row.get("group_id", "")),
            })
    return entries


def phash(image: Image.Image) -> int:
    """64-bit DCT pHash (32x32 grayscale; 8x8 low frequencies, median including DC).

    This is pHash, not the adjacent-pixel dHash in older preprocessing tools.
    The unnormalised type-II cosine transform matches the usual ImageHash pHash.
    """
    values = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = dct(dct(values, axis=0), axis=1)[:8, :8]
    bits = (low > np.median(low)).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def fingerprint(root: Path, key: str, entry: dict, limits: dict) -> dict:
    path = next((inside(root, value) for value in entry["paths"] if inside(root, value).is_file()), None)
    if path is None:
        return {"key": key, "status": "missing", "paths": entry["paths"]}
    try:
        if path.stat().st_size > limits["max_image_bytes"]:
            raise ValueError("Image exceeds reviewed byte limit")
        content = path.read_bytes()
        sha = digest(content)
        if entry["declared_sha256"] and sha != entry["declared_sha256"]:
            raise ValueError("Image bytes differ from declared SHA256")
        with Image.open(BytesIO(content)) as raw:
            if raw.width * raw.height > limits["max_image_pixels"]:
                raise ValueError("Image exceeds reviewed pixel limit")
            if getattr(raw, "is_animated", False):
                raise ValueError("Animated evaluation input is unsupported")
            image = ImageOps.exif_transpose(raw).convert("RGB")
        variants = (image, ImageOps.mirror(image), ImageOps.flip(image), image.transpose(Image.Transpose.ROTATE_180))
        return {"key": key, "status": "ok", "path": path.relative_to(root).as_posix(),
                "sha256": sha, "phash": [f"{phash(view):016x}" for view in variants],
                "width": image.width, "height": image.height}
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return {"key": key, "status": "error", "path": path.relative_to(root).as_posix(), "error": str(error)}


class HammingTree:
    """BK tree over integer pHashes; retain every identity for colliding hashes."""

    def __init__(self):
        self.tree = None

    def add(self, value: int, key: str):
        if self.tree is None:
            self.tree = [value, [key], {}]
            return
        node = self.tree
        while True:
            distance = (node[0] ^ value).bit_count()
            if distance == 0:
                node[1].append(key)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [key], {}]
                return
            node = node[2][distance]

    def query(self, value: int, radius: int) -> dict[str, int]:
        result = {}
        pending = [self.tree] if self.tree is not None else []
        while pending:
            current, keys, children = pending.pop()
            distance = (current ^ value).bit_count()
            if distance <= radius:
                # One identity is stored under every variant, so it can be reached
                # through several nodes: keep the closest of those hits.
                for key in keys:
                    result[key] = min(distance, result.get(key, radius + 1))
            pending.extend(child for edge, child in children.items() if distance - radius <= edge <= distance + radius)
        return result


def compare(protected: dict, candidates: dict, fingerprints: dict, radius: int, deadline: float | None = None) -> list[dict]:
    tree = HammingTree()
    exact = {}
    for key in protected:
        record = fingerprints[key]
        sha = record.get("sha256") or protected[key]["declared_sha256"]
        if sha:
            exact.setdefault(sha, []).append(key)
        if record["status"] == "ok":
            # Every distinct variant is indexed; the candidate side already queries all of its own.
            for value in dict.fromkeys(record["phash"]):
                tree.add(int(value, 16), key)
    hits = []
    for key in candidates:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("Reviewed fingerprint/lookup time budget exceeded")
        record = fingerprints[key]
        sha = record.get("sha256") or candidates[key]["declared_sha256"]
        matched = {other: 0 for other in exact.get(sha, [])}
        if record["status"] == "ok":
            for value in record["phash"]:
                for other, distance in tree.query(int(value, 16), radius).items():
                    matched[other] = min(distance, matched.get(other, 65))
        if matched:
            hits.append({"candidate_key": key, "candidate_path": record.get("path"),
                         "candidate_sha256": sha, "exact_sha256_match": bool(exact.get(sha)),
                         "action": "quarantine_candidate_without_editing_manifest",
                         "protected_matches": [{"key": other, "phash_distance": distance,
                                                "references": protected[other]["references"]}
                                               for other, distance in sorted(matched.items())]})
    return hits


def checked_approval(approval_path: Path | None, config_hash: str, script_hash: str) -> dict:
    if approval_path is None:
        raise ValueError("Machine image reads require --approval")
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if (approval.get("decision") != "approved" or approval.get("config_sha256") != config_hash
            or approval.get("script_sha256") != script_hash
            or approval.get("scope") != "machine_fingerprints_only"):
        raise ValueError("Independent approval does not match this script, config and fingerprint-only scope")
    return approval


def execute(root: Path, plan: dict, protected: dict, candidates: dict, identity: dict) -> dict:
    combined = dict(protected)
    for key, entry in candidates.items():
        if key in combined:
            combined[key] = {**combined[key], "paths": list(dict.fromkeys(combined[key]["paths"] + entry["paths"]))}
        else:
            combined[key] = entry
    limits = plan["limits"]
    if len(combined) > limits["max_images"] or not 1 <= limits["workers"] <= 2:
        raise ValueError("Image count or worker count exceeds reviewed bounds")
    cache = inside(root, plan["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    identity_path = cache / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Output cache belongs to a different reviewed input identity")
    else:
        identity_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    checkpoint = cache / "fingerprints.jsonl"
    records = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["key"] not in combined:
                raise ValueError("Cached identity is outside this plan")
            # Reuse only successful records whose current physical bytes still match.
            if record["status"] == "ok":
                path = inside(root, record["path"])
                if not path.is_file() or digest(path.read_bytes()) != record["sha256"]:
                    raise ValueError("Cached image bytes changed")
            records[record["key"]] = record
    started = time.monotonic()
    pending = [(key, entry) for key, entry in combined.items() if key not in records]
    pool = ThreadPoolExecutor(max_workers=limits["workers"])
    jobs = deque()
    pending_items = iter(pending)
    try:
        for key, entry in [next(pending_items, None) for _ in range(min(limits["workers"], len(pending)))]:
            jobs.append(pool.submit(fingerprint, root, key, entry, limits))
        with checkpoint.open("a", encoding="utf-8") as stream:
            number = 0
            while jobs:
                remaining = limits["timeout_seconds"] - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Reviewed fingerprint time budget exceeded; checkpoint retained")
                record = jobs.popleft().result(timeout=remaining)
                number += 1
                records[record["key"]] = record
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                if number % 250 == 0:
                    stream.flush()
                    print(json.dumps({"fingerprinted": number, "pending": len(pending)}), flush=True)
                    if peak_resident_bytes() > limits["max_rss_bytes"]:
                        raise MemoryError("Reviewed fingerprint RSS budget exceeded")
                pair = next(pending_items, None)
                if pair is not None:
                    jobs.append(pool.submit(fingerprint, root, pair[0], pair[1], limits))
    finally:
        # No eager queue: only two bounded local reads may remain at the deadline.
        pool.shutdown(wait=True, cancel_futures=True)
    hits = compare(protected, candidates, records, plan["phash_hamming_radius"], started + limits["timeout_seconds"])
    failures = [row for row in records.values() if row["status"] != "ok"]
    return {**identity, "machine_fingerprints_only": True, "variants": list(VARIANTS),
            "phash_algorithm": "type_II_DCT_32x32_low8x8_median_including_DC",
            "phash_hamming_radius": plan["phash_hamming_radius"],
            "protected_identities": len(protected), "candidate_identities": len(candidates),
            "fingerprint_status_counts": dict(Counter(row["status"] for row in records.values())),
            "coverage_complete": not failures, "failures": failures, "candidate_overlap_hits": hits,
            "quarantined_candidates": len(hits), "elapsed_seconds": time.monotonic() - started,
            "peak_rss_bytes": peak_resident_bytes(),
            "limits": ["pHash matches are conservative duplicate candidates, not proof of the same plant.",
                       "The report does not grant training admission or change frozen evaluation roles.",
                       "Historical CV roles are retained in references, not silently treated as fresh final tests.",
                       "No images are displayed or copied; no model inference or fitting is performed."]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args(argv)
    root = ROOT.resolve()
    content = args.config.read_bytes()
    plan = json.loads(content)
    if tuple(plan["variants"]) != VARIANTS or not 0 <= plan["phash_hamming_radius"] <= 64:
        raise ValueError("Unsupported fingerprint variants or Hamming radius")
    protected = inventory(root, plan["protected_manifests"])
    candidates = inventory(root, plan.get("candidate_manifests", []))
    identity = {"schema_version": 1, "run_id": plan["run_id"], "config_sha256": digest(content),
                "script_sha256": digest(Path(__file__).read_bytes())}
    if not args.execute:
        print(json.dumps({**identity, "mode": "manifest_only_plan", "protected_identities": len(protected),
                          "candidate_identities": len(candidates),
                          "unresolved_protected": sum(not any((root / p).is_file() for p in row["paths"])
                                                      for row in protected.values())}, indent=2))
        return 0
    checked_approval(args.approval, identity["config_sha256"], identity["script_sha256"])
    report = execute(root, plan, protected, candidates, identity)
    report_path = inside(root, plan["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ["run_id", "coverage_complete", "protected_identities",
                                                 "candidate_identities", "quarantined_candidates", "elapsed_seconds"]}))
    return 0 if report["coverage_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
