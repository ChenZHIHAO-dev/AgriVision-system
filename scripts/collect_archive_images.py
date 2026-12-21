"""Acquire a pinned small image subset from public ZIP ranges, without training."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import struct
import time
import zlib
from urllib.parse import urlsplit

import httpx

from scripts.audit_training_overlap import HammingTree, inside, inventory, peak_resident_bytes
from scripts.collect_reviewed_images import contact_sheets, digest, image_facts, save_json
from scripts.crop20_development import safe_member
from scripts.pixelcrop_archive import RangeReader


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_plan(root, path):
    plan = load(path)
    for name, expected in plan["inputs"].items():
        if digest(inside(root, name).read_bytes()) != expected:
            raise ValueError("Pinned input changed: " + name)
    reference_inputs = [plan["protected_fingerprints"], plan["protected_plan"],
                        *plan.get("additional_fingerprint_caches", []), *plan["additional_intakes"]]
    if any(name not in plan["inputs"] for name in reference_inputs):
        raise ValueError("Every fingerprint/reference input must have a pinned hash")
    candidates = inside(root, plan["candidates"])
    if digest(candidates.read_bytes()) != plan["candidates_sha256"]:
        raise ValueError("Pinned candidates changed")
    rows = load(candidates)
    if not 0 < len(rows) <= plan["limits"]["max_images"]:
        raise ValueError("Candidate count exceeds plan")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate candidate id")
    indices = {name: {row["name"]: row for row in load(inside(root, spec["index"]))["entries"]}
               for name, spec in plan["archives"].items()}
    for spec in plan["archives"].values():
        parsed = urlsplit(spec["url"])
        if (parsed.scheme != "https" or parsed.username or parsed.password
                or parsed.hostname not in plan["allowed_hosts"]):
            raise ValueError("Archive URL is outside reviewed public HTTPS hosts")
    for row in rows:
        safe_member(row["member"])
        if row["source_split"] not in {"train", "not_provided"}:
            raise ValueError("Only source train or explicitly unassigned intake is approved")
        entry = indices[row["source_version"]][row["member"]]
        for key in ["bytes", "compressed_bytes", "compression", "header_offset", "crc32", "extra_length"]:
            if row[key] != entry[key]:
                raise ValueError("Candidate differs from pinned central directory")
        if row["bytes"] > plan["limits"]["max_image_bytes"] or row["compression"] not in {0, 8}:
            raise ValueError("Unsupported member bound/compression")
        if row["license_code"] != plan["license_code"] or not row["author"]:
            raise ValueError("Source attribution/rights hold differs from plan")
    destination = inside(root, plan["source_root"])
    if not destination.is_relative_to(inside(root, "data")):
        raise ValueError("Original store must stay inside data")
    return plan, rows, digest(path.read_bytes())


def decode_member(entry, body):
    """Validate a fixed local ZIP header and bounded DEFLATE output."""
    if len(body) < 30:
        raise ValueError("Truncated ZIP header")
    header = struct.unpack_from("<4s5H3L2H", body)
    if header[0] != b"PK\x03\x04" or header[2] & 1 or header[3] != entry["compression"]:
        raise ValueError("Invalid/encrypted/mismatched ZIP header")
    filename_bytes, extra_bytes = header[-2:]
    raw_name = body[30:30 + filename_bytes]
    name = raw_name.decode("utf-8" if header[2] & 0x800 else "cp437")
    if name != entry["member"]:
        raise ValueError("ZIP member name differs")
    start = 30 + filename_bytes + extra_bytes
    packed = body[start:start + entry["compressed_bytes"]]
    if len(packed) != entry["compressed_bytes"]:
        raise ValueError("ZIP payload exceeds fixed range")
    if entry["compression"] == 0:
        content = packed
    else:
        decoder = zlib.decompressobj(-15)
        content = decoder.decompress(packed, entry["bytes"] + 1)
        if len(content) > entry["bytes"] or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("ZIP DEFLATE exceeds declared bound or has trailing/incomplete data")
    if len(content) != entry["bytes"] or zlib.crc32(content) != entry["crc32"]:
        raise ValueError("ZIP member size/CRC differs")
    return content


class MeasuredClient:
    """Keep RangeReader transport while accounting every received byte, including failures."""
    def __init__(self, client, check):
        self.client, self.check = client, check
        self.transferred_bytes = 0

    @contextmanager
    def stream(self, *args, **kwargs):
        with self.client.stream(*args, **kwargs) as response:
            owner = self

            class MeasuredResponse:
                status_code, headers = response.status_code, response.headers

                def iter_bytes(self, chunk_size):
                    for part in response.iter_bytes(chunk_size):
                        owner.transferred_bytes += len(part)
                        owner.check()
                        yield part

            yield MeasuredResponse()


def existing_fingerprints(root, plan):
    cache, by_sha = {}, {}
    names = [plan["protected_fingerprints"], *plan.get("additional_fingerprint_caches", [])]
    for name in dict.fromkeys(names):
        with inside(root, name).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                cache[row["key"]] = row
                if row["status"] == "ok":
                    key = row["sha256"]
                    if key in by_sha and by_sha[key]["phash"] != row["phash"]:
                        raise ValueError("Cached byte identity has inconsistent fingerprints")
                    by_sha[key] = row
    previous = load(inside(root, plan["protected_plan"]))
    protected = inventory(root, previous["protected_manifests"])
    for key, entry in inventory(root, plan.get("additional_protected_manifests", [])).items():
        if key in protected:
            protected[key]["references"].extend(entry["references"])
        else:
            protected[key] = entry
    locations = {row["sha256"]: row["path"] for row in by_sha.values()
                 if row["status"] == "ok" and row.get("path") and "::" not in row["path"]}
    for name in plan["additional_intakes"]:
        for row in load(inside(root, name))["records"]:
            if row["status"] != "downloaded":
                continue
            key = row["sha256"]
            cache[key] = {**row, "key": key, "status": "ok"}
            if key in by_sha and by_sha[key]["phash"] != row["phash"]:
                raise ValueError("Intake and cache fingerprints disagree")
            by_sha[key] = cache[key]
            locations[key] = row["path"]
            # Preserve all new source val, including semantically held PN photos.
            if row["source_split"] == "val" or plan.get("protect_all_additional_intakes", False):
                protected.setdefault(key, {"declared_sha256": key, "paths": [row["path"]], "references": []})
    if plan.get("protect_all_cached_fingerprints", False):
        # Conservative protection view only; this does not change any source role.
        for key, row in by_sha.items():
            protected.setdefault(key, {"declared_sha256": key, "paths": [row["path"]], "references": []})
    tree, exact, statuses, required_missing = HammingTree(), set(), Counter(), []
    required = set(plan.get("required_fingerprint_roles", []))
    for key, entry in protected.items():
        row = by_sha.get(entry["declared_sha256"]) or cache.get(key)
        value = (row.get("sha256") if row else None) or entry["declared_sha256"]
        if value:
            exact.add(value)
        available = row is not None and row["status"] == "ok"
        statuses["ok" if available else "unavailable"] += 1
        if available:
            # Every distinct variant is indexed; downloaded and resumed images query all of theirs.
            for value in dict.fromkeys(row["phash"]):
                tree.add(int(value, 16), key)
        elif any(ref["role"] in required for ref in entry["references"]):
            required_missing.append(key)
    if required_missing:
        raise ValueError(f"Required current-reference fingerprints missing: {len(required_missing)}")
    scope = {"protected_identities": len(protected), "fingerprint_status_counts": dict(statuses),
             "required_current_reference_missing": len(required_missing),
             "additional_intake_roles_changed": False,
             "all_known_cached_fingerprints_protected": plan.get("protect_all_cached_fingerprints", False),
             "original_views_only": True, "masked_or_crop_variants_checked": False}
    return tree, exact, locations, scope


def original_suffix(content):
    """Name retained original bytes according to their verified container format."""
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if content.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return ".webp"
    raise ValueError("Unsupported original image container")


def collect(root, plan, rows, plan_hash):
    approval = load(inside(root, plan["approval"]))
    if (approval.get("decision") != "approved" or approval.get("scope") != "bounded_archive_image_intake"
            or approval.get("plan_sha256") != plan_hash
            or approval.get("script_sha256") != digest(Path(__file__).read_bytes())):
        raise ValueError("Independent approval does not match code/plan/intake scope")
    begun = time.monotonic()
    limits = plan["limits"]
    save_json(inside(root, plan["process_receipt"]), dict(worker_pid=os.getpid(), status="running", plan_sha256=plan_hash))
    transport = None

    def check():
        if time.monotonic() - begun > limits["wall_seconds"]:
            raise TimeoutError("Reviewed archive intake wall time exceeded")
        if peak_resident_bytes() > limits["max_rss_bytes"]:
            raise MemoryError("Reviewed archive intake RSS exceeded")
        if transport is not None and transport.transferred_bytes > limits["max_total_bytes"]:
            raise ValueError("Actual received bytes exceed plan")

    tree, protected_exact, locations, protection_scope = existing_fingerprints(root, plan)
    original_root = inside(root, plan["source_root"])
    state_path = original_root / "intake.json"
    state = load(state_path) if state_path.exists() else {"records": []}
    previous = {row["id"]: row for row in state["records"]}
    records, failures = [], 0
    try:
        with httpx.Client(trust_env=False, follow_redirects=True, timeout=30,
                          headers={"Accept-Encoding": "identity", "User-Agent": "AgriVision-bounded-source-intake/1.0"}) as client:
            transport = MeasuredClient(client, check)
            readers = {name: RangeReader(spec["url"], spec["bytes"], transport) for name, spec in plan["archives"].items()}
            for row in rows:
                check()
                record = {**row, "health_status": "not_assessed", "auto_screened_pending_human": True,
                          "training_admission": False, "full_archive_sha256_verified": False}
                if row["id"] in previous and previous[row["id"]]["status"] == "downloaded":
                    old = previous[row["id"]]
                    if digest(inside(root, old["path"]).read_bytes()) != old["sha256"]:
                        raise ValueError("Existing original byte identity changed")
                    matches = {old["sha256"]: 0} if old["sha256"] in protected_exact else {}
                    for hashed in old["phash"]:
                        for key, distance in tree.query(int(hashed, 16), plan["phash_hamming_radius"]).items():
                            matches[key] = min(distance, matches.get(key, 65))
                    record = {**old, "protected_matches": matches}
                elif failures >= limits["source_failures"]:
                    record.update(status="not_attempted_source_blocked")
                else:
                    try:
                        archive = plan["archives"][row["source_version"]]
                        reader = readers[row["source_version"]]
                        length = 30 + len(row["member"].encode("utf-8")) + row["extra_length"] + row["compressed_bytes"] + 1024
                        length = min(length, archive["bytes"] - row["header_offset"])
                        if length > limits["max_range_bytes"]:
                            raise ValueError("Member range exceeds plan")
                        reader.seek(row["header_offset"])
                        content = decode_member(row, reader.read(length))
                        facts = image_facts(content, limits)
                        matches = {key: 0 for key in [facts["sha256"]] if key in protected_exact}
                        for hashed in facts["phash"]:
                            for key, distance in tree.query(int(hashed, 16), plan["phash_hamming_radius"]).items():
                                matches[key] = min(distance, matches.get(key, 65))
                        alias = locations.get(facts["sha256"])
                        if alias and not inside(root, alias).is_file():
                            alias = None
                        path = (inside(root, alias) if alias else original_root / "images" /
                                (facts["sha256"] + original_suffix(content)))
                        path.parent.mkdir(parents=True, exist_ok=True)
                        if path.exists():
                            if digest(path.read_bytes()) != facts["sha256"]:
                                raise ValueError("Refusing different existing original bytes")
                        else:
                            with path.open("xb") as stream:
                                stream.write(content)
                        locations[facts["sha256"]] = path.relative_to(root).as_posix()
                        record.update(status="downloaded", path=path.relative_to(root).as_posix(), **facts,
                                      protected_matches=matches, reused_existing_original=bool(alias))
                    except (httpx.HTTPError, OSError, ValueError, zlib.error) as error:
                        failures += 1
                        record.update(status="failed", error=type(error).__name__ + ": " + str(error))
                records.append(record)
                previous[record["id"]] = record
                save_json(state_path, dict(source=plan["source_record"], source_license=plan["license_code"],
                                           full_archive_sha256_verified=False, records=list(previous.values())))
                if len(records) % 16 == 0:
                    print(json.dumps(dict(processed=len(records), transferred_bytes=transport.transferred_bytes, source_failures=failures)), flush=True)
                time.sleep(limits["request_interval_seconds"])
        check()
        safe_contacts = [{**row, "source_organ": "leaf_proxy",
                          "license_code": plan.get("contact_license_label", "NCND+rights-hold")}
                         for row in records if row["status"] == "downloaded" and not row["protected_matches"]]
        contacts = contact_sheets(root, plan, safe_contacts)
        result = dict(plan_sha256=plan_hash, script_sha256=digest(Path(__file__).read_bytes()), records=records,
                      transferred_bytes=transport.transferred_bytes, source_failures=failures,
                      elapsed_seconds=time.monotonic() - begun, peak_rss_bytes=peak_resident_bytes(),
                      contact_sheets=contacts, protected_coverage_complete=False,
                      fingerprint_protection_scope=protection_scope,
                      legacy_wheat_missing_with_sha=2909, legacy_wheat_missing_path_only_no_sha=5017,
                      training_admission=False, full_archive_sha256_verified=False)
        save_json(inside(root, plan["report"]), result)
        save_json(inside(root, plan["process_receipt"]), dict(worker_pid=os.getpid(), status="completed", plan_sha256=plan_hash))
    except BaseException as error:
        save_json(inside(root, plan["process_receipt"]), dict(worker_pid=os.getpid(), status="failed", error=str(error), plan_sha256=plan_hash))
        raise
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan, rows, identity = read_plan(ROOT, inside(ROOT, args.plan))
    print(json.dumps(dict(metadata_only=not args.execute, candidates=len(rows), plan_sha256=identity)), flush=True)
    if args.execute:
        collect(ROOT, plan, rows, identity)


if __name__ == "__main__":
    main()
