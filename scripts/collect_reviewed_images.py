"""Collect a bounded, independently reviewed list of public photo URLs.

The default command reads the plan only. Originals have one physical source
store; the source receipt retains author labels, permissions and observation
groups. This entry point does not admit training data or invent healthy labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont, ImageOps
import requests

from scripts.audit_training_overlap import inside, peak_resident_bytes, phash


ROOT = Path(__file__).resolve().parents[1]


def digest(content):
    return hashlib.sha256(content).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_plan(root, path):
    content = path.read_bytes()
    plan = json.loads(content)
    for name, expected in plan["inputs"].items():
        if digest(inside(root, name).read_bytes()) != expected:
            raise ValueError(f"Input changed: {name}")
    table = inside(root, plan["candidates"])
    if digest(table.read_bytes()) != plan["candidates_sha256"]:
        raise ValueError("Candidate list changed")
    rows = list(csv.DictReader(StringIO(table.read_text(encoding="utf-8-sig"))))
    if not 0 < len(rows) <= plan["limits"]["max_images"]:
        raise ValueError("Candidate count exceeds reviewed bound")
    seen = set()
    for row in rows:
        source = plan["sources"][row["source_id"]]
        if row["id"] in seen:
            raise ValueError("Duplicate candidate ID")
        seen.add(row["id"])
        parsed = urlsplit(row["download_url"])
        if (parsed.scheme != "https" or parsed.username or parsed.password
                or parsed.hostname not in source["allowed_hosts"]):
            raise ValueError("Photo URL is outside the reviewed public hosts")
        if row["license_code"] not in source["allowed_license_codes"] or not row["author"]:
            raise ValueError("Per-photo author/license is missing or outside the plan")
        if row["source_split"] not in {"train", "val"} or not row["observation_id"]:
            raise ValueError("Only explicit train/val observations may be collected")
        if Path(row["filename"]).name != row["filename"] or row["filename"] in {".", ".."}:
            raise ValueError("Unsafe original filename")
        source_root = inside(root, source["root"])
        if not source_root.is_relative_to(inside(root, "data")):
            raise ValueError("Photo originals must stay in the declared data source store")
    return plan, rows, digest(content)


def checked_approval(path, plan_hash):
    if path is None:
        raise ValueError("Image acquisition requires independent --approval")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if (receipt.get("decision") != "approved" or receipt.get("scope") != "bounded_original_image_intake"
            or receipt.get("plan_sha256") != plan_hash
            or receipt.get("script_sha256") != digest(Path(__file__).read_bytes())):
        raise ValueError("Independent approval does not match this code/plan/intake scope")


def image_facts(content, limits):
    with Image.open(BytesIO(content)) as raw:
        if (raw.format not in {"JPEG", "PNG", "WEBP"} or getattr(raw, "is_animated", False)
                or raw.width * raw.height > limits["max_image_pixels"]):
            raise ValueError("Unsupported image format, animation or pixel bound")
        raw.verify()
    with Image.open(BytesIO(content)) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    views = (image, ImageOps.mirror(image), ImageOps.flip(image), image.transpose(Image.Transpose.ROTATE_180))
    return {"sha256": digest(content), "sha1": hashlib.sha1(content).hexdigest(),
            "width": image.width, "height": image.height,
            "phash": [f"{phash(view):016x}" for view in views],
            "quality_status": "pending_visual_review" if min(image.size) >= 64 else "hold_tiny_image"}


def contact_sheets(root, plan, records):
    good = [row for row in records if row["status"] == "downloaded"]
    output = inside(root, plan["contact_sheet_dir"])
    output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    receipts = []
    for page, offset in enumerate(range(0, len(good), 48), 1):
        batch = good[offset:offset + 48]
        sheet = Image.new("RGB", (960, 200 * ((len(batch) + 5) // 6)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(batch):
            with Image.open(inside(root, row["path"])) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            image.thumbnail((156, 140))
            x, y = (index % 6) * 160, (index // 6) * 200
            sheet.paste(image, (x, y))
            # Full author and source/license remain in the accompanying source manifest.
            text = f"{offset + index + 1} {row['source_organ']} {row['source_split']}\n{row['author'][:24]}\n{row['license_code']} | pending human"
            draw.text((x + 2, y + 141), text, fill="black", font=font)
        path = output / f"contact-{page:02}.jpg"
        sheet.save(path, quality=90)
        receipts.append({"path": path.relative_to(root).as_posix(), "sha256": digest(path.read_bytes()),
                         "candidate_ids": [row["id"] for row in batch]})
    return receipts


def collect(root, plan, rows, plan_hash, session=None):
    session = session or requests.Session()
    session.trust_env = False  # Per-process transport only; never change system proxy settings.
    session.headers["User-Agent"] = "AgriVision-local-research/1.0 bounded-licensed-photo-intake"
    started = time.monotonic()
    transferred = 0
    failures = Counter()
    blocked = set()
    records = []
    states = {}
    canonical_bytes = {}
    limits = plan["limits"]
    for source_id, source in plan["sources"].items():
        state_path = inside(root, source["root"]) / "intake.json"
        previous = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        states[source_id] = {"path": state_path, "records": {r["id"]: r for r in previous.get("records", [])}}
        for record in previous.get("records", []):
            if record["status"] == "downloaded":
                canonical_bytes.setdefault(record["sha256"], record)
    process_receipt = inside(root, plan["process_receipt"])
    save_json(process_receipt, {"worker_pid": os.getpid(), "status": "running", "plan_sha256": plan_hash,
                               "script_sha256": digest(Path(__file__).read_bytes()), "limits": limits})
    print(json.dumps({"actual_python_worker_pid": os.getpid(), "candidates": len(rows)}), flush=True)
    for row in rows:
        if time.monotonic() - started > limits["wall_seconds"]:
            raise TimeoutError("Reviewed intake wall-time budget exceeded")
        if peak_resident_bytes() > limits["max_rss_bytes"]:
            raise MemoryError("Reviewed intake memory budget exceeded")
        source_id = row["source_id"]
        source = plan["sources"][source_id]
        state = states[source_id]
        previous = state["records"].get(row["id"])
        if previous and previous["status"] == "downloaded":
            original = inside(root, previous["path"])
            if previous["download_url"] != row["download_url"] or digest(original.read_bytes()) != previous["sha256"]:
                raise ValueError("Existing original URL/bytes changed; refusing to overwrite")
            records.append(previous)
            continue
        record = {**row, "auto_screened_pending_human": True, "health_status": "not_assessed",
                  "training_admission": False, "screening": "decode_and_machine_fingerprints_only_no_VLM"}
        if source_id in blocked:
            record.update(status="not_attempted_source_blocked")
        else:
            try:
                with session.get(row["download_url"], stream=True, timeout=(10, 30), allow_redirects=False) as response:
                    if response.status_code != 200:
                        raise ValueError(f"HTTP {response.status_code}; no automatic retry")
                    if not response.headers.get("Content-Type", "").lower().startswith("image/"):
                        raise ValueError("Response is not an image")
                    content = bytearray()
                    for block in response.iter_content(65536):
                        transferred += len(block)
                        content.extend(block)
                        if len(content) > limits["max_image_bytes"] or transferred > limits["max_total_bytes"]:
                            raise ValueError("Reviewed image/total transfer byte budget exceeded")
                        if time.monotonic() - started > limits["wall_seconds"]:
                            raise TimeoutError("Reviewed intake wall-time budget exceeded")
                content = bytes(content)
                facts = image_facts(content, limits)
                same_bytes = canonical_bytes.get(facts["sha256"])
                original = (inside(root, same_bytes["path"]) if same_bytes else
                            inside(root, source["root"]) / "images" / row["filename"])
                original.parent.mkdir(parents=True, exist_ok=True)
                if original.exists():
                    if digest(original.read_bytes()) != facts["sha256"]:
                        raise ValueError("Refusing to overwrite different original bytes")
                else:
                    with original.open("xb") as stream:
                        stream.write(content)
                record.update(status="downloaded", path=original.relative_to(root).as_posix(), bytes=len(content), **facts)
                if same_bytes:
                    record.update(exact_duplicate_of=same_bytes["id"],
                                  annotation_conflict_hold=any(row.get(key) != same_bytes.get(key)
                                                               for key in ["proposed_organ", "source_split"]))
                canonical_bytes.setdefault(facts["sha256"], record)
                failures[source_id] = 0
            except (requests.RequestException, OSError, ValueError, Image.DecompressionBombError) as error:
                record.update(status="failed", error=str(error))
                failures[source_id] += 1
                if failures[source_id] >= limits["source_consecutive_failures"]:
                    blocked.add(source_id)
        state["records"][row["id"]] = record
        records.append(record)
        save_json(state["path"], {"source_id": source_id, "latest_plan_sha256": plan_hash,
                                 "records": list(state["records"].values())})
        if len(records) % 20 == 0:
            print(json.dumps({"processed": len(records), "downloaded": sum(r["status"] == "downloaded" for r in records),
                              "transferred_bytes": transferred, "blocked_sources": sorted(blocked)}), flush=True)
        if transferred > limits["max_total_bytes"]:
            raise ValueError("Total transfer budget exhausted")
        time.sleep(limits["request_interval_seconds"])
    sheets = contact_sheets(root, plan, records)
    report = {"plan_sha256": plan_hash, "script_sha256": digest(Path(__file__).read_bytes()),
              "worker_pid": os.getpid(), "elapsed_seconds": time.monotonic() - started,
              "peak_rss_bytes": peak_resident_bytes(), "transferred_bytes": transferred,
              "status_counts": dict(Counter(r["status"] for r in records)), "blocked_sources": sorted(blocked),
              "unique_photo_sha256": len({r["sha256"] for r in records if r["status"] == "downloaded"}),
              "exact_byte_alias_records": sum("exact_duplicate_of" in r for r in records),
              "records": records, "contact_sheets": sheets, "new_training_admission": False}
    save_json(inside(root, plan["report"]), report)
    save_json(process_receipt, {"worker_pid": os.getpid(), "status": "completed", "plan_sha256": plan_hash,
                               "elapsed_seconds": report["elapsed_seconds"], "peak_rss_bytes": report["peak_rss_bytes"]})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args(argv)
    root = ROOT.resolve()
    plan, rows, plan_hash = read_plan(root, args.plan)
    if not args.execute:
        print(json.dumps({"plan_sha256": plan_hash, "metadata_only": True, "candidates": len(rows),
                          "roles": dict(Counter(r["source_split"] for r in rows))}, indent=2))
        return 0
    checked_approval(args.approval, plan_hash)
    try:
        result = collect(root, plan, rows, plan_hash)
    except Exception as error:
        save_json(inside(root, plan["process_receipt"]), {"worker_pid": os.getpid(), "status": "failed",
                                                        "plan_sha256": plan_hash, "error": str(error)})
        raise
    print(json.dumps({key: result[key] for key in ["status_counts", "transferred_bytes", "elapsed_seconds", "peak_rss_bytes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
