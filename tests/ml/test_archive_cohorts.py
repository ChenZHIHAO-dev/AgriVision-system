import csv
import hashlib
import json
import random

import pytest

from scripts.prepare_archive_cohorts import (
    Components, NearIndex, build_proposal, check_mappings, digest, field_view, hash_role, pinned_jsonl, write_proposal,
)


def write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(value, encoding="utf-8")
    return {"path": name, "sha256": digest(path.read_bytes())}


def rows_csv(rows):
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def image(number, *, source="plantwild_v2", raw="corn northern leaf blight", split=None, parent=None):
    sha = digest(f"encoded-{number}".encode())
    phash = hashlib.sha256(f"phash-{number}".encode()).hexdigest()[:16]
    meta = {"source": source, "archive": "data/a.zip", "member": f"images/{number}.jpg",
            "source_label": raw, "source_split": split, "parent_frame_id": parent or f"parent-{number}",
            "uncompressed_bytes": 100, "license_as_packaged": "fixture only"}
    fp = {"archive": meta["archive"], "member": meta["member"], "status": "ok", "sha256": sha,
          "phash": [phash] * 4, "width": 800, "height": 600, "reported_sha_matches": True,
          "overlap_check_complete": True, "possible_protected_overlap": False,
          "box_views": [], "all_box_overlap_checks_complete": True, "any_box_possible_protected_overlap": False}
    return meta, fp


def make_plan(root, images, *, old_rows=None, old_sources=None, old_cache=None, mapping=None):
    old_rows = old_rows or [{"path": "data/legacy.jpg", "label": "healthy", "group": "old-group",
                             "sha256": digest(b"old image"), "split": "train"}]
    manifest = write(root, "data/base.csv", rows_csv(old_rows))
    sources = write(root, "data/sources.csv", rows_csv(old_sources or old_rows))
    labels = ["healthy", "maize_gray_leaf_spot", "maize_northern_blight", "maize_common_rust"]
    config = write(root, "configs/base.json", json.dumps({
        "manifest": manifest["path"], "manifest_sha256": manifest["sha256"],
        "source_metadata": sources, "labels": labels, "data_root": ".",
    }))
    index = write(root, ".cache/index.jsonl", "".join(json.dumps(m) + "\n" for m, _ in images))
    fp = write(root, ".cache/fp.jsonl", "".join(json.dumps(f) + "\n" for _, f in images))
    fp.update(prefix_bytes=(root / fp["path"]).stat().st_size, records=len(images), complete=True,
              index_sha256=index["sha256"])
    if old_cache is None:
        old_cache = [{"sha256": row["sha256"], "status": "ok", "phash": ["123456789abcdef0"] * 4}
                     for row in old_rows]
    cache = write(root, ".cache/old.jsonl", "".join(json.dumps(r) + "\n" for r in old_cache))
    return {"base_configs": {"maize": config}, "image_index": index, "fingerprint_segments": [fp],
            "old_train_fingerprints": [cache], "seed": 42, "phash_radius": 0,
            "author_split_sources": ["plantwild_v1"],
            "source_domains": {"plantwild_v1": "field", "plantwild_v2": "field", "fieldplant-rf-v11": "field"},
            "mappings": {"maize": mapping or {
                "plantwild_v1": {"corn northern leaf blight": "maize_northern_blight", "corn gray leaf spot": "maize_gray_leaf_spot"},
                "plantwild_v2": {"corn northern leaf blight": "maize_northern_blight", "corn gray leaf spot": "maize_gray_leaf_spot"},
                "leafnet2-main": {"Maize___Healthy": "healthy"},
                "fieldplant-rf-v11": {"Corn Healthy": "healthy", "Corn Gray leaf spot": "maize_gray_leaf_spot"},
            }}}


def clear_rows(result):
    return [r for r in result["candidates"]["maize"] if r["proposal_status"] != "hold"]


def box_record(boxes):
    _, record = image(1, source="fieldplant-rf-v11", raw="Corn Healthy")
    record["box_views"] = [{"box_index": i, "source_label": raw, "pixel_xyxy_after_exif": box,
                            "status": "ok", "overlap_check_complete": True,
                            "possible_protected_overlap": False, "clipped_to_parent": False,
                            "phash": [f"{100 + i:016x}"] * 4, "view_id": f"view-{i}"}
                           for i, (raw, box) in enumerate(boxes)]
    return record


def test_sealed_prefix_ignores_even_malformed_appended_tail(tmp_path):
    prefix = b'{"member":"one"}\n'
    spec = write(tmp_path, "append.jsonl", prefix + b"not complete JSON yet")
    spec.update(prefix_bytes=len(prefix), sha256=digest(prefix), records=1)
    assert list(pinned_jsonl(tmp_path, spec)) == [{"member": "one"}]
    (tmp_path / "append.jsonl").write_bytes(prefix + b"more different tail")
    assert list(pinned_jsonl(tmp_path, spec)) == [{"member": "one"}]
    spec["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        list(pinned_jsonl(tmp_path, spec))


def test_prefix_cannot_end_inside_record_or_escape_root(tmp_path):
    spec = write(tmp_path, "a.jsonl", b'{"x":1}\n')
    spec.update(prefix_bytes=7, sha256=digest(b'{"x":1}'))
    with pytest.raises(ValueError, match="inside a record"):
        list(pinned_jsonl(tmp_path, spec))
    with pytest.raises(ValueError, match="outside repository"):
        list(pinned_jsonl(tmp_path, {"path": "../outside", "sha256": "0" * 64}))


def test_largest_author_box_is_selected_before_label_mapping():
    record = box_record([("Corn Healthy", [100, 100, 300, 300]), ("Corn rust leaf", [350, 100, 700, 450])])
    selected, reasons = field_view(record)
    assert reasons == set()
    assert selected["source_label"] == "Corn rust leaf"


@pytest.mark.parametrize("box", [[100, 100, 195, 400], [0, 100, 400, 400], [100, 100, 900, 400]])
def test_small_border_and_outside_boxes_cannot_enter_crop(tmp_path, box):
    selected, reasons = field_view(box_record([("Corn Healthy", box)]))
    assert selected is None
    assert reasons


def test_disjoint_leaf_labels_do_not_conflict_but_overlapping_labels_do():
    _, reasons = field_view(box_record([("Corn Healthy", [100, 100, 300, 300]),
                                      ("Corn Gray leaf spot", [400, 100, 600, 300])]))
    assert not reasons
    _, reasons = field_view(box_record([("Corn Healthy", [100, 100, 300, 300]),
                                      ("Corn Gray leaf spot", [101, 101, 301, 301])]))
    assert "conflicting_author_boxes_iou_gt_085" in reasons


@pytest.mark.parametrize("field,value", [("status", None), ("possible_protected_overlap", None), ("overlap_check_complete", False)])
def test_unresolved_box_status_or_comparison_is_not_cleared(field, value):
    record = box_record([("Corn Healthy", [100, 100, 300, 300])])
    record["box_views"][0][field] = value
    _, reasons = field_view(record)
    assert reasons


@pytest.mark.parametrize("source,raw,label", [
    ("fieldplant-rf-v11", "Corn rust leaf", "maize_common_rust"),
    ("plantwild_v1", "corn leaf", "healthy"),
    ("leafnet2-main", "Maize___Rust", "maize_common_rust"),
    ("pdr2018-packaged", "7", "healthy"),
])
def test_unverified_finer_mappings_cannot_be_enabled_by_plan(source, raw, label):
    with pytest.raises(ValueError):
        check_mappings({"mappings": {"maize": {source: {raw: label}}}}, {"maize": [label]})


def test_different_leaves_in_one_capture_share_role_without_label_conflict(tmp_path):
    images = [image(1, parent="capture"), image(2, parent="capture", raw="corn gray leaf spot")]
    plan = make_plan(tmp_path, images)
    result, summary, _ = build_proposal(tmp_path, plan)
    rows = clear_rows(result)
    assert len(rows) == 2
    assert len({r["group"] for r in rows}) == len({r["split"] for r in rows}) == 1
    assert len({r["physical_component"] for r in rows}) == 2
    assert summary["tasks"]["maize"]["structurally_clear_pending_review"] == 2


def test_same_webpage_different_leaf_labels_share_role_without_label_conflict(tmp_path):
    first, second = image(1), image(2, raw="corn gray leaf spot")
    first[0]["source_url"] = "https://example.invalid/article?id=7#leaf-one"
    second[0]["source_url"] = "http://example.invalid/article?id=7#leaf-two"
    result, _summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [first, second]))
    rows = clear_rows(result)
    assert len(rows) == 2
    assert len({r["group"] for r in rows}) == 1
    assert len({r["physical_component"] for r in rows}) == 2


def test_old_training_webpage_ancestor_also_protects_different_leaf_on_same_page(tmp_path):
    new = image(1)
    new[0]["source_url"] = "http://example.invalid/article/42"
    old = {"path": "data/legacy.jpg", "label": "healthy", "group": "old", "sha256": digest(b"work"), "split": "train"}
    source = {**old, "original_url": "https://example.invalid/article/42#caption"}
    result, _summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [new], old_rows=[old], old_sources=[source]))
    assert not clear_rows(result)
    assert "legacy_train" in result["candidates"]["maize"][0]["lineage_roles"]


def test_exact_or_near_label_conflict_holds_entire_physical_component(tmp_path):
    first, second = image(1), image(2, raw="corn gray leaf spot")
    second[1]["phash"] = first[1]["phash"]
    result, _summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [first, second]))
    assert not clear_rows(result)
    assert all("physical_or_near_component_label_conflict" in r["exclusion_reasons"] for r in result["candidates"]["maize"])


def test_v2_same_image_inherits_author_v1_test_and_only_one_raw_view_survives(tmp_path):
    first, second = image(1, source="plantwild_v1", split="test"), image(2)
    second[1].update(sha256=first[1]["sha256"], phash=first[1]["phash"])
    result, summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [first, second]))
    rows = result["candidates"]["maize"]
    assert {r["split"] for r in rows} == {"test"}
    assert len(clear_rows(result)) == 1
    assert clear_rows(result)[0]["source"] == "plantwild_v1"
    assert summary["tasks"]["maize"]["new_val_is_partial_label_coverage"]


def test_author_split_conflict_is_held_instead_of_randomly_resplit(tmp_path):
    first, second = image(1, source="plantwild_v1", split="train"), image(2, source="plantwild_v1", split="val")
    second[1].update(sha256=first[1]["sha256"], phash=first[1]["phash"])
    result, _summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [first, second]))
    assert not clear_rows(result)
    assert all("author_split_component_conflict" in r["exclusion_reasons"] for r in result["candidates"]["maize"])


def test_exact_old_train_raw_source_alias_protects_descendant_and_legacy_tuple(tmp_path):
    new = image(1)
    old = {"path": "data/legacy.jpg", "label": "healthy", "group": "old", "sha256": digest(b"work"), "split": "train"}
    source = {**old, "source_sha256": new[1]["sha256"]}
    plan = make_plan(tmp_path, [new], old_rows=[old], old_sources=[source])
    result, _summary, _ = build_proposal(tmp_path, plan)
    assert result["bases"]["maize"]["rows"] == [old]
    assert not clear_rows(result)
    assert "legacy_train" in result["candidates"]["maize"][0]["lineage_roles"]
    write_proposal(tmp_path, "docs/local/proposal", result, _summary, plan)
    with (tmp_path / "docs/local/proposal/maize-base-preserved.csv").open(newline="", encoding="utf-8") as stream:
        assert list(csv.DictReader(stream)) == [old]


def test_old_train_near_ancestor_is_held_without_reading_images(tmp_path):
    new = image(1)
    old = {"sha256": digest(b"old image"), "status": "ok", "phash": new[1]["phash"]}
    result, summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [new], old_cache=[old]))
    assert summary["old_train_cached_phash_coverage"]["maize"]["complete"]
    assert not clear_rows(result)
    assert "old_base_exact_uuid_or_near_ancestor" in result["candidates"]["maize"][0]["exclusion_reasons"]


def test_missing_old_train_phash_does_not_certify_new_author_validation(tmp_path):
    new = image(1, source="plantwild_v1", split="val")
    result, summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [new], old_cache=[]))
    assert not summary["old_train_cached_phash_coverage"]["maize"]["complete"]
    assert "old_supervised_train_ancestry_not_cleared" in result["candidates"]["maize"][0]["exclusion_reasons"]


@pytest.mark.parametrize("field,value", [("status", "hold"), ("possible_protected_overlap", None),
                                         ("overlap_check_complete", None), ("reported_sha_matches", None)])
def test_non_ok_null_comparisons_never_become_clear(tmp_path, field, value):
    new = image(1)
    new[1][field] = value
    result, _summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [new]))
    assert not clear_rows(result)


def test_leafnet_transport_train_is_not_author_split_or_field_and_caption_is_protected(tmp_path):
    new = image(1, source="leafnet2-main", raw="Maize___Healthy", split="train")
    new[0]["published_caption_eval_membership"] = True
    plan = make_plan(tmp_path, [new])
    plan["source_domains"]["leafnet2-main"] = "field"
    result, _summary, _ = build_proposal(tmp_path, plan)
    row = result["candidates"]["maize"][0]
    assert row["domain"] == "context_unknown"
    assert row["role_basis"] == "global_component_seed42_sha80_10_10"
    assert row["proposal_status"] == "hold"
    assert "published_caption_eval_protected" in row["exclusion_reasons"]


def test_pdr_has_lineage_and_exclusion_counts_even_without_any_mapped_labels(tmp_path):
    result, summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [image(1, source="pdr2018-packaged", raw=None)]))
    assert not result["candidates"]["maize"]
    assert result["lineage"][0]["training_admission"] is False
    assert summary["exclusion_reason_counts"]["pdr2018_author_taxonomy_unverified"] == 1


def test_rf_siblings_get_only_one_author_view_and_never_hash_by_label(tmp_path):
    first, second = image(1, source="fieldplant-rf-v11", raw="Corn Healthy", parent="rf-parent"), image(2, source="fieldplant-rf-v11", raw="Corn Healthy", parent="rf-parent")
    for item in [first, second]:
        item[1].update(box_views=box_record([("Corn Healthy", [100, 100, 300, 300])])["box_views"])
    result, _summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [first, second]))
    rows = result["candidates"]["maize"]
    assert len({r["split"] for r in rows}) == 1
    assert len(clear_rows(result)) == 1
    assert clear_rows(result)[0]["crop_box"] == "[100,100,300,300]"
    assert clear_rows(result)[0]["sha256"] in {first[1]["sha256"], second[1]["sha256"]}
    assert "!/" in clear_rows(result)[0]["path"]


def test_output_refuses_canonical_data_directory_or_overwrite(tmp_path):
    plan = make_plan(tmp_path, [image(1)])
    result, summary, _ = build_proposal(tmp_path, plan)
    with pytest.raises(ValueError, match="docs/local"):
        write_proposal(tmp_path, "data/prepared", result, summary, plan)
    write_proposal(tmp_path, "docs/local/fresh", result, summary, plan)
    with pytest.raises(FileExistsError):
        write_proposal(tmp_path, "docs/local/fresh", result, summary, plan)


def test_partial_or_unbound_segment_is_rejected(tmp_path):
    plan = make_plan(tmp_path, [image(1)])
    plan["fingerprint_segments"][0]["complete"] = False
    with pytest.raises(ValueError, match="sealed"):
        build_proposal(tmp_path, plan)
    plan["fingerprint_segments"][0].update(complete=True, index_sha256="0" * 64)
    with pytest.raises(ValueError, match="sealed"):
        build_proposal(tmp_path, plan)


def test_role_is_global_and_deterministic_not_crop_label_dependent():
    identity = digest(b"same physical component")
    assert hash_role(identity) == hash_role(identity, seed=42)
    assert hash_role(identity) in {"train", "val", "test"}


@pytest.mark.parametrize("relation", ["exact", "near", "uuid", "webpage"])
def test_whole_plantdoc_reference_protects_other_source_aliases_without_fake_physical_merges(tmp_path, relation):
    doc = image(1, source="plantdoc-github", raw="Corn leaf blight")
    alias, unrelated = image(2), image(3, raw="corn gray leaf spot")
    if relation == "exact":
        alias[1].update(sha256=doc[1]["sha256"], phash=doc[1]["phash"])
    elif relation == "near":
        alias[1]["phash"] = doc[1]["phash"]
    elif relation == "uuid":
        identity = "12345678-1234-1234-1234-123456789abc"
        for item, prefix in [(doc, "doc"), (alias, "rerelease")]:
            item[0]["member"] = prefix + "/" + identity + ".jpg"
            item[1]["member"] = item[0]["member"]
    else:
        doc[0]["source_url"] = "https://example.invalid/reference/article#leaf-one"
        alias[0]["source_url"] = "http://example.invalid/reference/article#leaf-two"
    baseline, _baseline_summary, _ = build_proposal(tmp_path / "baseline", make_plan(tmp_path / "baseline", [alias, unrelated]))
    result, summary, _ = build_proposal(tmp_path, make_plan(tmp_path, [doc, alias, unrelated]))
    rows = result["candidates"]["maize"]
    held_alias = next(r for r in rows if r["member"] == alias[0]["member"])
    assert held_alias["proposal_status"] == "hold"
    assert "whole_source_reference_only" in json.loads(held_alias["exclusion_reasons"])
    assert [r["member"] for r in clear_rows(result)] == [unrelated[0]["member"]]
    assert result["bases"]["maize"]["rows"] == baseline["bases"]["maize"]["rows"]
    assert summary["reference_only_sources"] == ["plantdoc-github"]
    doc_lineage = next(r for r in result["lineage"] if r["source"] == "plantdoc-github")
    assert held_alias["role_component"] == doc_lineage["role_component"]
    if relation == "webpage":
        before = next(r for r in baseline["candidates"]["maize"] if r["member"] == alias[0]["member"])
        assert held_alias["physical_component"] == before["physical_component"]
        assert held_alias["near_candidate"] is False
        # Source-only holds must not change the physical grouping of the other
        # independent leaf either.
        unrelated_before = next(r for r in baseline["candidates"]["maize"] if r["member"] == unrelated[0]["member"])
        unrelated_after = next(r for r in rows if r["member"] == unrelated[0]["member"])
        assert unrelated_after["physical_component"] == unrelated_before["physical_component"]


@pytest.mark.parametrize("author_role", ["train", "val", "test"])
def test_reference_source_holds_all_new_roles_and_keeps_author_split_and_old_tuple(tmp_path, author_role):
    doc = image(1, source="plantdoc-github", raw="Corn leaf blight")
    alias = image(2, source="plantwild_v1", split=author_role)
    alias[1].update(sha256=doc[1]["sha256"], phash=doc[1]["phash"])
    plan = make_plan(tmp_path, [doc, alias])
    plan["reference_only_sources"] = []  # the mandatory reference source cannot be opted out
    original = list(csv.DictReader((tmp_path / "data/base.csv").open(encoding="utf-8", newline="")))
    result, _summary, _ = build_proposal(tmp_path, plan)
    row = result["candidates"]["maize"][0]
    assert row["split"] == row["source_split"] == author_role
    assert "whole_source_reference_only" in json.loads(row["exclusion_reasons"])
    assert clear_rows(result) == []
    assert result["bases"]["maize"]["rows"] == original


def test_even_an_explicit_plantdoc_label_mapping_does_not_admit_reference_images(tmp_path):
    doc = image(1, source="plantdoc-github", raw="Corn leaf blight")
    plan = make_plan(tmp_path, [doc])
    plan["mappings"]["maize"]["plantdoc-github"] = {"Corn leaf blight": "maize_northern_blight"}
    result, _summary, _ = build_proposal(tmp_path, plan)
    assert not clear_rows(result)
    assert "whole_source_reference_only" in result["candidates"]["maize"][0]["exclusion_reasons"]


@pytest.mark.parametrize("radius", [0, 1, 6, 8])
def test_fast_near_lookup_matches_exhaustive_hamming_including_band_boundaries(radius):
    rng = random.Random(42)
    values = [rng.getrandbits(64) for _ in range(300)]
    origin = values[0]
    # Force changes spanning different bands, including the extreme bits.
    values += [origin ^ sum(1 << bit for bit in rng.sample(range(64), n)) for n in range(10)]
    values += [origin, origin ^ (1 << 63), origin ^ 1]
    index = NearIndex(radius)
    for number, value in enumerate(values):
        index.add(value, str(number))
    for probe in values[:20] + values[-13:]:
        expected = {str(i): (value ^ probe).bit_count() for i, value in enumerate(values)
                    if (value ^ probe).bit_count() <= radius}
        assert index.query(probe, radius) == expected


ZERO, ONES = 0, (1 << 64) - 1
ODD, EVEN = 0x5555555555555555, 0xAAAAAAAAAAAAAAAA
SIX_BITS, SEVEN_BITS = 0b00111111, 0b00111111 ^ (1 << 6)


def spaced_variants(base):
    """Four variants spaced at Hamming distance 16 or more from every other family."""
    return [f"{base ^ (k * 0x1111111111111111):016x}" for k in range(4)]


def single_near_pair(left, right, bits):
    """Variants whose only close pair is (left, right), at `bit_count(bits)`."""
    first = spaced_variants(ZERO)
    second = spaced_variants(ONES)
    second[right] = f"{int(first[left], 16) ^ bits:016x}"
    return first, second


def radius(plan):
    plan["phash_radius"] = 6
    return plan


def renamed(item, member):
    return ({**item[0], "member": member}, {**item[1], "member": member})


def indexed_in_order(first, second, reverse):
    """Name two images so that the generator, which sorts by member name, indexes them in the asked order."""
    names = ["images/001.jpg", "images/002.jpg"]
    if reverse:
        names.reverse()
    return [renamed(first, names[0]), renamed(second, names[1])]


def assert_indexed_order(entries, first, second, reverse):
    # Entries are indexed in member-name order: assert the swap really took effect.
    expected = [second, first] if reverse else [first, second]
    assert [entry["key"][1] for entry in entries] == ["images/001.jpg", "images/002.jpg"]
    assert [entry["sha"] for entry in entries] == [item[1]["sha256"] for item in expected]


def near_pairs_of(entries):
    """Unordered pairs with their minimum distance, read back from the generator's per-entry peers."""
    return {frozenset((index, peer)): distance for index, entry in enumerate(entries) for peer, distance in entry["near_peers"].items()}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("left,right", [(i, j) for i in range(4) for j in range(4)])
def test_every_variant_pair_joins_regardless_of_which_image_is_indexed_first(tmp_path, left, right, reverse):
    first, second = image(1), image(2)
    first[1]["phash"], second[1]["phash"] = single_near_pair(left, right, SIX_BITS)
    result, summary, entries = build_proposal(tmp_path, radius(make_plan(tmp_path, indexed_in_order(first, second, reverse))))
    assert_indexed_order(entries, first, second, reverse)
    rows = result["candidates"]["maize"]
    assert len({r["physical_component"] for r in rows}) == len({r["group"] for r in rows}) == 1
    assert all(r["near_candidate"] for r in rows)
    assert near_pairs_of(entries) == {frozenset((0, 1)): SIX_BITS.bit_count()}
    assert summary["near_candidate_edges"] == 1


@pytest.mark.parametrize("bits,joined", [(SIX_BITS, True), (SEVEN_BITS, False)])
@pytest.mark.parametrize("side", ["new", "old"])
def test_near_threshold_is_inclusive_at_six_and_exclusive_at_seven_on_non_first_variants(tmp_path, bits, joined, side):
    new = image(1)
    new[1]["phash"], old_variants = single_near_pair(2, 3, bits)
    if side == "new":
        near = image(2)
        near[1]["phash"] = old_variants
        result, _summary, _ = build_proposal(tmp_path, radius(make_plan(tmp_path, [new, near])))
        rows = result["candidates"]["maize"]
        assert (len({r["physical_component"] for r in rows}) == 1) is joined
        assert all(r["near_candidate"] for r in rows) is joined
    else:
        old = {"sha256": digest(b"old image"), "status": "ok", "phash": old_variants}
        result, _summary, _ = build_proposal(tmp_path, radius(make_plan(tmp_path, [new], old_cache=[old])))
        reasons = json.loads(result["candidates"]["maize"][0]["exclusion_reasons"])
        assert ("old_base_exact_uuid_or_near_ancestor" in reasons) is joined
        assert ("legacy_train" in result["candidates"]["maize"][0]["lineage_roles"]) is joined


@pytest.mark.parametrize("left,right", [(i, j) for i in range(4) for j in range(4)])
def test_old_training_near_ancestor_is_found_for_every_variant_pair(tmp_path, left, right):
    new = image(1)
    new[1]["phash"], old_variants = single_near_pair(left, right, SIX_BITS)
    old = {"sha256": digest(b"old image"), "status": "ok", "phash": old_variants}
    result, _summary, _ = build_proposal(tmp_path, radius(make_plan(tmp_path, [new], old_cache=[old])))
    row = result["candidates"]["maize"][0]
    assert not clear_rows(result)
    assert "old_base_exact_uuid_or_near_ancestor" in json.loads(row["exclusion_reasons"])
    assert "legacy_train" in row["lineage_roles"]


def field_image(number, view_variants, full_variants):
    meta, fp = image(number, source="fieldplant-rf-v11", raw="Corn Healthy")
    fp["phash"] = full_variants
    fp["box_views"] = [{"box_index": 0, "source_label": "Corn Healthy", "pixel_xyxy_after_exif": [100, 100, 300, 300],
                        "status": "ok", "overlap_check_complete": True, "possible_protected_overlap": False,
                        "clipped_to_parent": False, "phash": list(view_variants), "view_id": "view-0"}]
    return meta, fp


def exhaustive_pairs(images):
    """Minimum distance over all variant pairs for every pair of images."""
    variants = [[int(v, 16) for v in fp["phash"]] + [int(v, 16) for view in fp["box_views"] for v in view["phash"]]
                for _meta, fp in images]
    return {frozenset((a, b)): min((x ^ y).bit_count() for x in variants[a] for y in variants[b])
            for a in range(len(images)) for b in range(a + 1, len(images))
            if min((x ^ y).bit_count() for x in variants[a] for y in variants[b]) <= 6}


@pytest.mark.parametrize("reverse", [False, True])
def test_fieldplant_box_crop_variants_join_when_full_images_are_far(tmp_path, reverse):
    # Full images of different families are far apart, and every crop variant
    # but one is far from the other image: only the crop-to-full path can join them.
    crop = field_image(1, spaced_variants(ODD), spaced_variants(ZERO))
    full = image(2)
    full[1]["phash"] = spaced_variants(ONES)
    crop[1]["box_views"][0]["phash"][3] = f"{int(full[1]['phash'][2], 16) ^ SIX_BITS:016x}"
    exhaustive = exhaustive_pairs([crop, full])
    assert set(exhaustive) == {frozenset((0, 1))}
    for broken in (crop, full):
        without_crop = [renamed(broken, broken[0]["member"]), renamed(full if broken is crop else crop, "images/x.jpg")]
        # Removing the crop from both the index and the query must remove the only path.
        if broken is crop:
            without_crop[0][1]["box_views"] = []
            assert exhaustive_pairs(without_crop) == {}
    result, summary, entries = build_proposal(tmp_path, radius(make_plan(tmp_path, indexed_in_order(crop, full, reverse))))
    assert_indexed_order(entries, crop, full, reverse)
    assert near_pairs_of(entries) == {frozenset((0, 1)): SIX_BITS.bit_count()}
    assert summary["near_candidate_edges"] == 1
    assert len({r["physical_component"] for r in result["candidates"]["maize"]}) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_fieldplant_box_crop_variants_join_two_box_crops(tmp_path, reverse):
    # Full images and crops each come from their own family; only two crop variants are close.
    left = field_image(1, spaced_variants(ODD), spaced_variants(ZERO))
    right = field_image(2, spaced_variants(EVEN), spaced_variants(ONES))
    right[1]["box_views"][0]["phash"][2] = f"{int(left[1]['box_views'][0]['phash'][1], 16) ^ SIX_BITS:016x}"
    assert set(exhaustive_pairs([left, right])) == {frozenset((0, 1))}
    result, summary, entries = build_proposal(tmp_path, radius(make_plan(tmp_path, indexed_in_order(left, right, reverse))))
    assert_indexed_order(entries, left, right, reverse)
    assert near_pairs_of(entries) == {frozenset((0, 1)): SIX_BITS.bit_count()}
    assert summary["near_candidate_edges"] == 1
    assert len({r["physical_component"] for r in result["candidates"]["maize"]}) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_one_edge_per_image_pair_however_many_variants_match(tmp_path, reverse):
    first, second = image(1), image(2)
    # All four variant pairs are within the radius, one for each variant of the first image.
    first[1]["phash"] = spaced_variants(ZERO)
    second[1]["phash"] = [f"{int(v, 16) ^ 3:016x}" for v in spaced_variants(ZERO)]
    result, summary, entries = build_proposal(tmp_path, radius(make_plan(tmp_path, indexed_in_order(first, second, reverse))))
    assert_indexed_order(entries, first, second, reverse)
    assert near_pairs_of(entries) == {frozenset((0, 1)): 2}
    assert summary["near_candidate_edges"] == 1


def clustered_images(rng):
    images = []
    for number in range(1, 45):
        centre = rng.choice([ZERO, ONES, ODD, EVEN, rng.getrandbits(64)])
        masks = [sum(1 << bit for bit in rng.sample(range(64), rng.choice([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])))
                 for _ in range(4)]
        if number % 3:
            meta, fp = image(number, raw=rng.choice(["corn northern leaf blight", "corn gray leaf spot"]))
            fp["phash"] = [f"{centre ^ mask:016x}" for mask in masks]
        else:
            meta, fp = field_image(number, [f"{centre ^ mask:016x}" for mask in masks],
                                   [f"{rng.getrandbits(64) ^ mask:016x}" for mask in masks])
        images.append((meta, fp))
    return images


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_every_pair_matches_exhaustive_minimum_distance_and_ignores_insertion_order(tmp_path, seed):
    images = clustered_images(random.Random(seed))
    expected = exhaustive_pairs(images)
    assert expected and any(len(p) == 2 for p in expected)
    reference = None
    for permutation_seed in [-1, 0, 1, 2]:
        order = list(range(len(images)))
        if permutation_seed >= 0:
            random.Random(permutation_seed).shuffle(order)
        shuffled = [renamed(images[number], f"images/{position:03d}.jpg") for position, number in enumerate(order)]
        result, summary, entries = build_proposal(tmp_path, radius(make_plan(tmp_path, shuffled)))
        assert [entry["key"][1] for entry in entries] == sorted(entry["key"][1] for entry in entries)
        # Entry indexes follow member names, so they map back to the shuffled image numbers.
        pairs = {frozenset(order[int(entries[entry]["key"][1][7:10])] for entry in pair): distance
                 for pair, distance in near_pairs_of(entries).items()}
        rows = result["candidates"]["maize"]
        components = {tuple(sorted(order[int(r["member"][7:10])] for r in rows if r["physical_component"] == component))
                      for component in {r["physical_component"] for r in rows}}
        joined = Components(len(images))
        for pair in pairs:
            joined.join(*pair)
        assert components == {tuple(sorted(b for b in range(len(images)) if joined.find(b) == joined.find(a))) for a in range(len(images))}
        # Representative selection inside a component is by member name, so only
        # hit pairs, minimum distances, components and roles must be order-invariant.
        roles = {order[int(r["member"][7:10])]: (r["group"], r["split"]) for r in rows}
        if reference is None:
            reference = (pairs, roles)
        else:
            assert pairs == reference[0]
            assert roles == reference[1]
        assert pairs == expected
        assert summary["near_candidate_edges"] == len(expected)


def test_cross_label_pair_joined_only_on_non_first_variants_is_held(tmp_path):
    first, second = image(1), image(2, raw="corn gray leaf spot")
    first[1]["phash"], second[1]["phash"] = single_near_pair(2, 3, SIX_BITS)
    result, _summary, _ = build_proposal(tmp_path, radius(make_plan(tmp_path, [first, second])))
    rows = result["candidates"]["maize"]
    assert not clear_rows(result)
    assert all("physical_or_near_component_label_conflict" in json.loads(r["exclusion_reasons"]) for r in rows)


@pytest.mark.parametrize("crop_matches", [True, False])
def test_fieldplant_crop_non_first_variant_finds_old_training_non_first_variant(tmp_path, crop_matches):
    new = field_image(1, spaced_variants(ODD), spaced_variants(ZERO))
    old_variants = spaced_variants(ONES)
    if crop_matches:
        new[1]["box_views"][0]["phash"][3] = f"{int(old_variants[2], 16) ^ SIX_BITS:016x}"
    old = {"sha256": digest(b"old image"), "status": "ok", "phash": old_variants}
    result, _summary, _ = build_proposal(tmp_path, radius(make_plan(tmp_path, [new], old_cache=[old])))
    reasons = json.loads(result["candidates"]["maize"][0]["exclusion_reasons"])
    assert ("old_base_exact_uuid_or_near_ancestor" in reasons) is crop_matches


def test_transitive_neighbours_share_one_component_and_count_two_edges(tmp_path):
    first, bridge, last = image(1), image(2), image(3)
    first[1]["phash"], last[1]["phash"] = spaced_variants(ZERO), spaced_variants(ONES)
    # The bridge is close to `first` on one variant and to `last` on another.
    bridge[1]["phash"] = [f"{int(first[1]['phash'][0], 16) ^ SIX_BITS:016x}", f"{int(last[1]['phash'][0], 16) ^ SIX_BITS:016x}",
                          *spaced_variants(ODD)[2:]]
    assert exhaustive_pairs([first, bridge, last]) == {frozenset((0, 1)): 6, frozenset((1, 2)): 6}
    result, summary, entries = build_proposal(tmp_path, radius(make_plan(tmp_path, [first, bridge, last])))
    assert near_pairs_of(entries) == {frozenset((0, 1)): 6, frozenset((1, 2)): 6}
    assert summary["near_candidate_edges"] == 2
    assert len({r["physical_component"] for r in result["candidates"]["maize"]}) == 1
