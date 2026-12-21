import csv
import hashlib
from io import BytesIO
import json

from PIL import Image
import pytest

from scripts.collect_reviewed_images import collect, read_plan


class Response:
    def __init__(self, status=200):
        self.status_code = status
        self.headers = {"Content-Type": "image/jpeg"}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_content(self, _):
        stream = BytesIO()
        Image.new("RGB", (80, 80), "green").save(stream, "JPEG")
        yield stream.getvalue()


class Session:
    def __init__(self, status=200):
        self.status = status
        self.headers = {}
        self.calls = 0

    def get(self, *_args, **_kwargs):
        self.calls += 1
        return Response(self.status)


def fixture_plan(tmp_path, count=3):
    rows = [{"id": f"id{i}", "source_id": "s", "download_url": f"https://example.com/{i}.jpg",
             "filename": f"{i}.jpg", "author": "Photo Author", "license_code": "cc-by-sa",
             "source_split": "train", "source_organ": "leaf", "observation_id": str(i)} for i in range(count)]
    table = tmp_path / "list.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plan = {"inputs": {}, "candidates": "list.csv", "candidates_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
            "sources": {"s": {"root": "data/source", "allowed_hosts": ["example.com"], "allowed_license_codes": ["cc-by-sa"]}},
            "limits": {"max_images": 10, "max_image_bytes": 1_000_000, "max_total_bytes": 10_000_000,
                       "max_image_pixels": 100_000, "wall_seconds": 60, "max_rss_bytes": 2**40,
                       "source_consecutive_failures": 2, "request_interval_seconds": 0},
            "contact_sheet_dir": "review", "process_receipt": "process.json", "report": "report.json"}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    return plan, rows


def test_two_failed_requests_block_source_without_retries_or_originals(tmp_path):
    plan, rows = fixture_plan(tmp_path)
    session = Session(403)
    report = collect(tmp_path, plan, rows, "pinned", session)
    assert session.calls == 2
    assert report["status_counts"] == {"failed": 2, "not_attempted_source_blocked": 1}
    assert not (tmp_path / "data/source/images").exists()


def test_intake_preserves_organs_groups_and_does_not_invent_health_truth(tmp_path):
    plan, rows = fixture_plan(tmp_path, 1)
    report = collect(tmp_path, plan, rows, "pinned", Session())
    record = report["records"][0]
    assert record["observation_id"] == "0"
    assert record["source_organ"] == "leaf"
    assert record["health_status"] == "not_assessed"
    assert record["auto_screened_pending_human"] is True
    assert record["training_admission"] is False
    assert report["contact_sheets"]
    original = tmp_path / record["path"]
    before = original.read_bytes()
    session = Session()
    collect(tmp_path, plan, rows, "pinned", session)
    assert session.calls == 0
    assert original.read_bytes() == before


def test_exact_byte_aliases_use_one_physical_original(tmp_path):
    plan, rows = fixture_plan(tmp_path, 2)
    report = collect(tmp_path, plan, rows, "pinned", Session())
    assert report["unique_photo_sha256"] == 1
    assert report["exact_byte_alias_records"] == 1
    assert len(list((tmp_path / "data/source/images").iterdir())) == 1
    assert report["records"][0]["path"] == report["records"][1]["path"]


@pytest.mark.parametrize("field,value", [("filename", "../escape.jpg"), ("download_url", "https://unreviewed.example/photo.jpg"),
                                          ("license_code", "unknown"), ("source_split", "test")])
def test_plan_rejects_unreviewed_url_license_path_or_test_role(tmp_path, field, value):
    plan, rows = fixture_plan(tmp_path, 1)
    rows[0][field] = value
    table = tmp_path / "list.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plan["candidates_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError):
        read_plan(tmp_path, tmp_path / "plan.json")
