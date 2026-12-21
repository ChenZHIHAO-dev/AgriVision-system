from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import struct
import zipfile

import pytest

from scripts.collect_archive_images import (
    MeasuredClient, collect, decode_member, digest, existing_fingerprints, original_suffix,
)


def member(content=b"original photo bytes", compression=zipfile.ZIP_DEFLATED):
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w", compression=compression) as archive:
        archive.writestr("images/leaf.jpg", content)
        info = archive.getinfo("images/leaf.jpg")
    return ({"member": info.filename, "bytes": info.file_size, "compressed_bytes": info.compress_size,
             "compression": info.compress_type, "crc32": info.CRC}, stream.getvalue())


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_decodes_only_fixed_member_and_checks_identity(compression):
    entry, body = member(compression=compression)
    assert decode_member(entry, body) == b"original photo bytes"
    with pytest.raises(ValueError, match="size/CRC"):
        decode_member({**entry, "crc32": entry["crc32"] ^ 1}, body)
    with pytest.raises(ValueError, match="name differs"):
        decode_member({**entry, "member": "images/other.jpg"}, body)


def test_deflate_cannot_expand_past_reviewed_uncompressed_bound():
    entry, body = member(b"a" * 1_000_000)
    with pytest.raises(ValueError, match="declared bound"):
        decode_member({**entry, "bytes": 10}, body)


def test_encrypted_or_short_zip_header_is_rejected():
    entry, body = member()
    encrypted = body[:6] + struct.pack("<H", 1) + body[8:]
    with pytest.raises(ValueError, match="encrypted"):
        decode_member(entry, encrypted)
    with pytest.raises(ValueError, match="Truncated"):
        decode_member(entry, body[:20])


def test_measured_transport_counts_bytes_even_on_failed_range_consumption():
    class Response:
        status_code, headers = 206, {"content-range": "bytes 0-9/10"}

        def iter_bytes(self, _chunk_size):
            yield b"12345"
            yield b"67890"

    class Client:
        @contextmanager
        def stream(self, *_args, **_kwargs):
            yield Response()

    def check():
        if measured.transferred_bytes > 6:
            raise ValueError("actual transfer bound")

    measured = MeasuredClient(Client(), check)
    with pytest.raises(ValueError, match="transfer bound"):
        with measured.stream("GET", "https://example.test") as response:
            list(response.iter_bytes(5))
    assert measured.transferred_bytes == 10


@pytest.mark.parametrize("content,suffix", [
    (b"\x89PNG\r\n\x1a\ncontent", ".png"), (b"\xff\xd8\xffcontent", ".jpg"),
    (b"RIFF1234WEBPcontent", ".webp"),
])
def test_original_image_filename_preserves_container_format(content, suffix):
    assert original_suffix(content) == suffix


def test_unknown_original_container_is_not_named_jpeg():
    with pytest.raises(ValueError, match="container"):
        original_suffix(b"not an image")


def protected_plan(tmp_path, monkeypatch, *, additional=True, inconsistent=False):
    key = "a" * 64
    (tmp_path / "base.jsonl").write_text(json.dumps({"key": key, "status": "missing"}) + "\n", encoding="utf-8")
    row = {"key": key, "status": "ok", "sha256": key, "path": "current/source.png", "phash": ["0" * 16] * 4}
    extra = [row, {**row, "phash": ["1" * 16] * 4}] if inconsistent else [row]
    (tmp_path / "extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in extra), encoding="utf-8")
    (tmp_path / "protected.json").write_text(json.dumps({"protected_manifests": [{}]}), encoding="utf-8")
    record = {key: {"declared_sha256": key, "paths": ["current/source.png"],
                    "references": [{"role": "current_train_reference"}]}}
    monkeypatch.setattr("scripts.collect_archive_images.inventory", lambda _root, specs: record if specs else {})
    return {"protected_fingerprints": "base.jsonl", "protected_plan": "protected.json", "additional_intakes": [],
            "additional_fingerprint_caches": ["extra.jsonl"] if additional else [],
            "required_fingerprint_roles": ["current_train_reference"]}, key


def test_additional_current_train_cache_prevents_false_clearance(tmp_path, monkeypatch):
    plan, key = protected_plan(tmp_path, monkeypatch)
    tree, exact, _locations, scope = existing_fingerprints(tmp_path, plan)
    assert key in exact and tree.query(0, 0) == {key: 0}
    assert scope["required_current_reference_missing"] == 0


def test_every_protected_variant_is_indexed_for_the_non_first_variant_of_a_new_image(tmp_path, monkeypatch):
    plan, key = protected_plan(tmp_path, monkeypatch)
    variants = [f"{k * 0x1111111111111111:016x}" for k in range(4)]
    (tmp_path / "extra.jsonl").write_text(json.dumps({"key": key, "status": "ok", "sha256": key, "path": "current/source.png",
                                                      "phash": variants}) + "\n", encoding="utf-8")
    tree, _exact, _locations, _scope = existing_fingerprints(tmp_path, plan)
    for number, value in enumerate(variants):
        assert tree.query(int(value, 16), 0) == {key: 0}
        assert tree.query(int(variants[number], 16) ^ (1 << (63 - number)), 1) == {key: 1}
    assert tree.query(int(variants[3], 16) ^ 0b111111, 6) == {key: 6}


def test_protected_tree_keeps_the_closest_hit_when_variants_of_one_image_both_match(tmp_path, monkeypatch):
    plan, key = protected_plan(tmp_path, monkeypatch)
    variants = [f"{v:016x}" for v in (0, 1, 3, 7)]
    (tmp_path / "extra.jsonl").write_text(json.dumps({"key": key, "status": "ok", "sha256": key, "path": "current/source.png",
                                                      "phash": variants}) + "\n", encoding="utf-8")
    tree, _exact, _locations, _scope = existing_fingerprints(tmp_path, plan)
    for probe in (0, 1, 3, 7, 2, 5):
        closest = min((probe ^ value).bit_count() for value in (0, 1, 3, 7))
        assert tree.query(probe, 6) == ({key: closest} if closest <= 6 else {})


def test_missing_required_current_train_fingerprint_blocks_intake(tmp_path, monkeypatch):
    plan, _key = protected_plan(tmp_path, monkeypatch, additional=False)
    with pytest.raises(ValueError, match="Required current-reference fingerprints missing"):
        existing_fingerprints(tmp_path, plan)


def test_conflicting_fingerprints_for_identical_bytes_block_intake(tmp_path, monkeypatch):
    plan, _key = protected_plan(tmp_path, monkeypatch, inconsistent=True)
    with pytest.raises(ValueError, match="inconsistent fingerprints"):
        existing_fingerprints(tmp_path, plan)


def test_explicit_conservative_view_also_protects_cached_non_manifest_sources(tmp_path, monkeypatch):
    plan, _key = protected_plan(tmp_path, monkeypatch)
    second = {"key": "b" * 64, "status": "ok", "sha256": "b" * 64,
              "path": "another/source.png", "phash": ["1" * 16] * 4}
    with (tmp_path / "extra.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(second) + "\n")
    plan["protect_all_cached_fingerprints"] = True
    tree, exact, _locations, scope = existing_fingerprints(tmp_path, plan)
    assert tree.query(int("1" * 16, 16), 0) == {"b" * 64: 0}
    assert "b" * 64 in exact
    assert scope["all_known_cached_fingerprints_protected"] is True


def test_resumed_original_rechecks_new_protection_before_contact_display(tmp_path, monkeypatch):
    original = tmp_path / "source/original.png"
    original.parent.mkdir()
    original.write_bytes(b"already verified original bytes")
    identity = digest(original.read_bytes())
    old = {"id": "photo", "status": "downloaded", "path": "source/original.png", "sha256": identity,
           "phash": ["0" * 16] * 4, "protected_matches": {}}
    (original.parent / "intake.json").write_text(json.dumps({"records": [old]}), encoding="utf-8")

    class EmptyTree:
        def query(self, _value, _radius):
            return {}

    monkeypatch.setattr("scripts.collect_archive_images.existing_fingerprints",
                        lambda _root, _plan: (EmptyTree(), {identity}, {}, {}))
    shown = []
    monkeypatch.setattr("scripts.collect_archive_images.contact_sheets", lambda _root, _plan, rows: shown.extend(rows) or [])
    monkeypatch.setattr("scripts.collect_archive_images.peak_resident_bytes", lambda: 0)
    approval = {"decision": "approved", "scope": "bounded_archive_image_intake", "plan_sha256": "testplan",
                "script_sha256": digest(Path(collect.__code__.co_filename).read_bytes())}
    (tmp_path / "approval.json").write_text(json.dumps(approval), encoding="utf-8")
    plan = {"approval": "approval.json", "process_receipt": "process.json", "source_root": "source",
            "source_record": "https://example.test/source", "license_code": "CC-BY-4.0", "archives": {},
            "report": "report.json", "phash_hamming_radius": 6,
            "limits": {"wall_seconds": 30, "max_rss_bytes": 1_500_000_000, "max_total_bytes": 0,
                       "source_failures": 2, "request_interval_seconds": 0}}
    result = collect(tmp_path, plan, [{"id": "photo"}], "testplan")
    assert result["records"][0]["protected_matches"] == {identity: 0}
    assert shown == []
    assert original.read_bytes() == b"already verified original bytes"
