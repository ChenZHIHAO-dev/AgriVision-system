import hashlib
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from scripts.audit_training_overlap import HammingTree, checked_approval, compare, fingerprint, inventory, phash


def test_phash_is_dct_not_adjacent_pixel_hash():
    from scipy.fftpack import dct

    values = np.random.default_rng(8).integers(0, 256, (53, 71), dtype=np.uint8)
    image = Image.fromarray(values)
    resized = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    low = dct(dct(resized, axis=0), axis=1)[:8, :8]
    expected = int.from_bytes(np.packbits((low > np.median(low)).ravel()).tobytes(), "big")
    assert phash(image) == expected


def test_hamming_tree_matches_exhaustive_radius_query():
    rng = np.random.default_rng(5)
    values = [int(value) for value in rng.integers(0, 2**64 - 1, size=100, dtype=np.uint64)]
    values.extend([values[0], values[0] ^ 7])
    tree = HammingTree()
    for index, value in enumerate(values):
        tree.add(value, str(index))
    for query in [*values[:3], 0, 2**64 - 1]:
        assert tree.query(query, 6) == {str(i): (query ^ v).bit_count() for i, v in enumerate(values)
                                      if (query ^ v).bit_count() <= 6}


def test_pinned_archive_and_path_boundaries(tmp_path):
    content = b"path,label,group,sha256,split\nleaf.jpg,healthy,g,,val\n"
    archive = tmp_path / "history.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("prior/manifest.csv", content)
    spec = {"archive": "history.zip", "manifest": "prior/manifest.csv",
            "sha256": hashlib.sha256(content).hexdigest(), "data_root": ".", "splits": ["val"]}
    rows = inventory(tmp_path, [spec])
    assert list(rows) == ["path:leaf.jpg"]
    with pytest.raises(ValueError, match="outside repository"):
        inventory(tmp_path, [{**spec, "data_root": "../escape"}])
    with pytest.raises(ValueError, match="identity changed"):
        inventory(tmp_path, [{**spec, "sha256": "0" * 64}])


def test_reencoded_mirrored_image_is_quarantined_without_mutation(tmp_path):
    values = np.random.default_rng(88).integers(0, 256, (90, 90, 3), dtype=np.uint8)
    image = Image.fromarray(values)
    image.save(tmp_path / "protected.png")
    image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(tmp_path / "candidate.png")
    protected = {"p": {"declared_sha256": "", "paths": ["protected.png"], "references": [{"role": "final"}]}}
    candidates = {"c": {"declared_sha256": "", "paths": ["candidate.png"], "references": []}}
    limits = {"max_image_bytes": 1_000_000, "max_image_pixels": 100_000}
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    fingerprints = {key: fingerprint(tmp_path, key, entry, limits) for key, entry in {**protected, **candidates}.items()}
    hits = compare(protected, candidates, fingerprints, 0)
    assert len(hits) == 1
    assert hits[0]["exact_sha256_match"] is False
    assert hits[0]["protected_matches"][0]["phash_distance"] == 0
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def spaced(family):
    return [f"{family ^ (k * 0x1111111111111111):016x}" for k in range(4)]


def test_candidate_matching_only_a_non_first_protected_variant_is_reported_once():
    protected = {"p": {"declared_sha256": "a" * 64, "references": [{"role": "final"}]}}
    candidates = {"c": {"declared_sha256": "b" * 64, "references": []}}
    records = {"p": {"status": "ok", "sha256": "a" * 64, "phash": spaced(0)},
               "c": {"status": "ok", "sha256": "b" * 64, "phash": spaced((1 << 64) - 1)}}
    # The six lowest bits: four in the lowest nibble and two in the next one.
    records["c"]["phash"][2] = f"{int(records['p']['phash'][3], 16) ^ 0b111111:016x}"
    hits = compare(protected, candidates, records, 6)
    assert [(hit["candidate_key"], [(m["key"], m["phash_distance"]) for m in hit["protected_matches"]]) for hit in hits] == [("c", [("p", 6)])]
    assert compare(protected, candidates, records, 5) == []
    # Four matching variant pairs are still one protected match at its closest distance.
    records["c"]["phash"] = [f"{int(value, 16) ^ 3:016x}" for value in records["p"]["phash"]]
    hits = compare(protected, candidates, records, 6)
    assert [(m["key"], m["phash_distance"]) for m in hits[0]["protected_matches"]] == [("p", 2)]


def tree_with(protected, order=None):
    tree = HammingTree()
    for number in (order or range(len(protected))):
        for value in dict.fromkeys(protected[number]):  # a repeated hash of one image is stored once
            tree.add(value, f"p{number}")
    return tree


@pytest.mark.parametrize("order", [None, [2, 0, 1], [1, 2, 0]])
def test_hamming_tree_keeps_the_closest_hit_per_identity(order):
    ones, odd, even = (1 << 64) - 1, 0x5555555555555555, 0xAAAAAAAAAAAAAAAA
    protected = [[0, 1, 3, 7], [ones, odd, even, 5], [odd, even, 9, 11]]
    candidates = [[0, ones, odd, even], [3, 7, odd ^ 3, even ^ 3], [even, even ^ 1, 4096, 4097]]
    tree = tree_with(protected, order)
    assert min((value ^ probe).bit_count() for value in protected[0] for probe in candidates[0]) == 0
    for candidate in candidates:
        closest = {f"p{n}": min((value ^ probe).bit_count() for value in protected[n] for probe in candidate) for n in range(len(protected))}
        expected = {key: distance for key, distance in closest.items() if distance <= 6}
        found = {}
        for probe in candidate:
            # One query can meet the same identity at two distances: it keeps the smaller one.
            for key, distance in tree.query(probe, 6).items():
                assert distance <= min((value ^ probe).bit_count() for value in protected[int(key[1:])])
                found[key] = min(distance, found.get(key, 65))
        assert found == expected


def test_compare_reports_the_closest_distance_for_an_identity_hit_through_several_variants():
    ones, odd, even = (1 << 64) - 1, 0x5555555555555555, 0xAAAAAAAAAAAAAAAA
    protected = {"p": {"declared_sha256": "a" * 64, "references": [{"role": "final"}]}}
    candidates = {"c": {"declared_sha256": "b" * 64, "references": []}}
    records = {"p": {"status": "ok", "sha256": "a" * 64, "phash": [f"{v:016x}" for v in (0, 1, 3, 7)]},
               "c": {"status": "ok", "sha256": "b" * 64, "phash": [f"{v:016x}" for v in (0, ones, odd, even)]}}
    assert [(m["key"], m["phash_distance"]) for m in compare(protected, candidates, records, 6)[0]["protected_matches"]] == [("p", 0)]


def test_exact_hash_remains_protected_when_pixels_are_unavailable():
    protected = {"p": {"declared_sha256": "a" * 64, "references": [{"role": "final"}]}}
    candidates = {"c": {"declared_sha256": "a" * 64, "references": []}}
    records = {"p": {"status": "missing"}, "c": {"status": "missing"}}
    assert compare(protected, candidates, records, 6)[0]["exact_sha256_match"] is True


def test_execution_rejects_unapproved_changed_recipe(tmp_path):
    approval = tmp_path / "approval.json"
    approval.write_text(json.dumps({"decision": "approved", "scope": "machine_fingerprints_only",
                                    "config_sha256": "recipe", "script_sha256": "code"}), encoding="utf-8")
    assert checked_approval(approval, "recipe", "code")["decision"] == "approved"
    with pytest.raises(ValueError, match="does not match"):
        checked_approval(approval, "changed", "code")


def test_fingerprint_rejects_changed_image_identity_and_oversize(tmp_path):
    Image.new("RGB", (20, 20)).save(tmp_path / "leaf.png")
    entry = {"paths": ["leaf.png"], "declared_sha256": "0" * 64}
    limits = {"max_image_bytes": 100_000, "max_image_pixels": 1_000}
    assert fingerprint(tmp_path, "x", entry, limits)["status"] == "error"
    entry["declared_sha256"] = ""
    assert fingerprint(tmp_path, "x", entry, {**limits, "max_image_pixels": 100})["status"] == "error"
