import json
from pathlib import Path

import pytest

from scripts.review_prediction_cases import final_metadata_index, load_inputs, rank, raw_path


def case(i, *, correct=False, author="A", crop="maize"):
    return {"crop": crop, "source": "s", "source_labels": author, "true": "healthy",
            "predicted": "healthy" if correct else "rust", "confidence": str(i / 100),
            "sha256": f"{i:064x}", "path": str(i)}


def test_disagreement_ranking_and_random_controls_are_order_invariant():
    rows = [case(i, correct=i % 2 == 0) for i in range(1, 41)]
    a, b = rank(rows), rank(list(reversed(rows)))
    assert a == b
    flagged = [r for r in a if r["selection"] == "high_confidence_disagreement"]
    assert [float(r["confidence"]) for r in flagged] == [.39, .37, .35, .33, .31, .29, .27, .25]
    assert len(a) == len({r["sha256"] for r in a}) == 16
    assert all(r["sha256"] not in {f["sha256"] for f in flagged} for r in a[8:])


def test_author_labels_share_the_reviewed_mapped_label_stratum():
    rows = [case(i, author="early") for i in range(1, 18)] + [case(i, author="late") for i in range(18, 35)]
    assert len(rank(rows)) == 16
    assert {r["source_labels"] for r in rank(rows)} == {"early", "late"}


def test_exact_photo_duplicate_is_not_counted_twice_across_labels():
    first = case(1)
    second = {**first, "source_labels": "B"}
    assert len(rank([first, second])) == 1


def test_review_caps_cannot_expand_silently():
    with pytest.raises(ValueError, match="eight"):
        rank([case(1)], limit=9)
    rows = [{**case(i * 100 + j), "source": str(i)} for i in range(16) for j in range(1, 18)]
    with pytest.raises(ValueError, match="240"):
        rank(rows)


def test_source_paths_cannot_escape_or_use_another_source(tmp_path):
    with pytest.raises(ValueError, match="declared raw"):
        raw_path({"crop": "peanut", "path": "../../README.md"}, root=tmp_path)
    with pytest.raises(ValueError, match="declared raw"):
        raw_path({"crop": "maize", "path": "data/peanut/raw/a.jpg"}, root=tmp_path)
    expected = tmp_path / "data/peanut/sources/mendeley-22p2vcbxfk-v3/raw-agml/images/a.jpg"
    assert raw_path({"crop": "peanut", "path": "sources/mendeley-22p2vcbxfk-v3/raw-agml/images/a.jpg"}, root=tmp_path) == expected


def test_changed_prediction_fails_before_selection(tmp_path):
    receipts = [{"crop": crop, "local_sha256": "0" * 64, "member_sha256": "0" * 64}
                for crop in ["maize", "peanut", "tomato"]]
    (tmp_path / "provenance.json").write_text(json.dumps(receipts), encoding="utf8")
    (tmp_path / "maize.csv").write_text("path,true,predicted\na,b,c\n", encoding="utf8")
    with pytest.raises(ValueError, match="identity differs"):
        load_inputs(tmp_path)


def test_final_guard_follows_original_sha_without_treating_source_as_identity(tmp_path):
    directory = tmp_path / "data/a/prepared"
    directory.mkdir(parents=True)
    registry = tmp_path / "configs/models/workspaces.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"tasks": {"a": {"workspaces": [{
        "manifest": "data/a/prepared/manifest.csv", "data_root": "data/a/prepared/images"}]}}}), encoding="utf8")
    original = "a" * 64
    (directory / "manifest.csv").write_text("path,label,group,sha256,split\nx.jpg,A,g," + "b" * 64 + ",test\n", encoding="utf8")
    (directory / "sources.csv").write_text("path,source_sha256,source_url,source_path\nx.jpg," + original + ",https://example.org/dataset,../sources/x.jpg\n", encoding="utf8")
    hashes, paths, inputs = final_metadata_index(root=tmp_path)
    assert original in hashes
    assert str((tmp_path / "data/a/sources/x.jpg").resolve()) in paths
    assert "https://example.org/dataset" not in paths
    assert len(inputs) == 3
