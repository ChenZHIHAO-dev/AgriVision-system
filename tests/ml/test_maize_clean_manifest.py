import csv
import hashlib
import json

import pytest

from scripts import build_maize_clean_manifest as build

PRETORIA, MENDELEY = "pretoria-field-20237613-v1", "mendeley-w56xxnykcc-v1"
PLANTWILD, FIELDPLANT, PLANTVILLAGE = "plantwild_v1", "fieldplant-rf-v11", "plantvillage-maize-color"
GLS, NBL, RUST = "maize_gray_leaf_spot", "maize_northern_blight", "maize_common_rust"
FIELD_REVIEW = "docs/local/reviews/maize/field/final-decisions.json"
LABELS = {"healthy": "健康", GLS: "灰斑病", NBL: "大斑病", RUST: "锈病"}


def sha(name):
    return hashlib.sha256(f"sha-{name}".encode()).hexdigest()


def phash(value=None, name=None):
    """Four identical variants; unrelated names are far apart, an explicit value fixes the bits."""
    if value is None:
        value = int(hashlib.sha256(f"phash-{name}".encode()).hexdigest()[:16], 16)
    return [f"{value:016x}"] * 4


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class World:
    """A small stand-in for the recorded inputs: every row, review and fingerprint is known."""

    def __init__(self, root):
        self.root, self.rows, self.fingerprints, self.names, self.paths = root, [], {}, {}, {}
        self.field, self.plantwild, self.meta, self.fieldplant = [], [], [], []
        self.images = {}

    def add(self, name, source, label, split, *, group=None, value=None, member="", archive="",
            license="CC BY 4.0", source_label="", organ="", crop_box=""):
        path = f"data/images/{name}.jpg"
        row = {"path": path, "label": label, "group": group or f"group:{name}", "sha256": sha(name),
               "split": split, "archive": archive, "member": member, "crop_box": crop_box, "source": source,
               "source_label": source_label, "source_split": "", "organ": organ, "license": license,
               "rights_status": "pending_review" if license else ""}
        self.rows.append(row)
        self.fingerprints[name] = phash(value, name)
        self.names[row["sha256"]], self.paths[name] = name, path
        return row

    def field_photo(self, name, label, split, status, votes, *, value=None, why="两轮中至少一轮与来源标签一致"):
        self.add(name, PRETORIA if name.startswith("p") else MENDELEY, label, split, value=value)
        # The field source table leaves the organ empty; the folder name carries it.
        self.rows[-1]["path"] = f"data/leaf_images/{name}.jpg"
        self.field.append({"id": f"F{len(self.field) + 1:04d}", "split": split, "label": label,
                           "path": f"data/leaf_images/{name}.jpg", "sha256": sha(name), "status": status, "why": why,
                           **{f"vote{number}": vote for number, vote in enumerate(votes, 1) if vote}})

    def plantwild_photo(self, name, label, split, decision, votes=("gray_leaf_spot", "gray_leaf_spot", None)):
        member = f"plantwild/images/{name}.jpg"
        self.add(name, PLANTWILD, label, split, member=member, archive="data/p.zip", license="CC BY-NC-ND 4.0",
                 source_label="corn gray leaf spot" if label == GLS else "corn northern leaf blight", organ="leaf")
        self.meta.append({"id": f"{len(self.meta) + 1:03d}", "member": member})
        self.plantwild.append({"id": self.meta[-1]["id"], "split": split, "label": label.removeprefix("maize_"),
                               "A": votes[0], "B": votes[1], "C": votes[2], "decision": decision, "why": "测试"})

    def fieldplant_photo(self, name, label, split, conclusion):
        member = f"train/images/{name}.jpg.rf.abc123.jpg"
        self.add(name, FIELDPLANT, label, split, member=member, archive="data/f.zip",
                 source_label="Corn Healthy" if label == "healthy" else "Corn Gray leaf spot", organ="leaf")
        self.fieldplant.append({"编号": str(len(self.fieldplant) + 1), "原图在压缩包内的路径": member,
                                "当前划分": split, "当前标签": "", "看到的症状备注": "备注",
                                "结论(健康/有病/不确定)": "", "结论(健康/有病害/不确定)": conclusion})

    def village_photo(self, name, label, split, *, value=None, broken=False):
        path = self.root / f"data/maize/prepared/images/{label}/{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if broken:
            path.write_bytes(b"not an image")
        else:
            pytest.importorskip("PIL")
            from PIL import Image

            Image.new("RGB", (8, 8), (int(sha(name)[:2], 16), 120, 40)).save(path)  # distinct bytes per image
        row = self.add(name, PLANTVILLAGE, label, split, value=value, license="CC BY-SA 3.0")
        row["path"], row["sha256"] = path.relative_to(self.root).as_posix(), build.file_digest(path)
        self.names[row["sha256"]], self.paths[name] = name, row["path"]
        return row

    def finish(self, *, split_group=False):
        root = self.root
        write_csv(root / "sources.csv", self.rows)
        write_json(root / "field.json", self.field)
        write_json(root / "plantwild.json", self.plantwild)
        write_json(root / "meta.json", self.meta)
        write_csv(root / "fieldplant.csv", self.fieldplant)
        write_json(root / "labels.json", {"crop": "maize", "labels": LABELS})
        # Village working images are stored under a path key only, as the protected store does.
        records = [{"status": "ok", "phash": self.fingerprints[name], "sha256": sha(name)} for name in self.fingerprints
                   if name not in {"v_pending", "v_broken", "v_dev", "v_hit", "v_assoc"}]
        records += [{"status": "ok", "phash": self.fingerprints[name], "key": "path:" + self.paths[name]} for name in self.paths
                    if name in {"v_pending", "v_broken", "v_dev", "v_hit", "v_assoc"}]
        write_jsonl(root / "fingerprints.jsonl", records)
        write_csv(root / "sealed.csv", [
            {"path": f"{label}/sealed_{name}.png", "label": label, "group": "sealed", "sha256": sha(name), "split": "test"}
            for name, label in (("sealed", "healthy"),)])
        write_csv(root / "evaluation.csv", [
            {"path": "data/leaf_images/p_dev.jpg", "evaluation_role": "single_supported", "pixel_sha256": "a",
             "duplicate_of": "", "capture_datetime": "2019:03:16 08:25:01"},
            {"path": "data/images/unused.jpg", "evaluation_role": "multi_label", "pixel_sha256": "b",
             "duplicate_of": "data/leaf_images/p_dev.jpg", "capture_datetime": ""},
            {"path": "data/images/fingerprinted.jpg", "evaluation_role": "single_supported", "pixel_sha256": "c",
             "duplicate_of": "", "capture_datetime": ""}])
        # The sealed image sits at Hamming distance 6 from v_hit and v_dev, which are 12 apart.
        write_jsonl(root / "protected.jsonl", [
            {"status": "ok", "phash": phash(0), "sha256": sha("sealed")},
            {"status": "ok", "phash": phash(1 << 41), "key": "path:data/images/fingerprinted.jpg"}])
        write_csv(root / "legacy.csv", [{"path": "old/x.jpg", "label": "healthy", "group": "g", "sha256": sha("sealed"), "split": "val"}])
        proposal = root / "proposal"
        groups = {row["sha256"]: row["group"] for row in self.rows}
        merges = []
        # A valid proposal keeps a1 and a2 (one capture group) together with their new partner b1;
        # the split variant of the proposal moves a1 alone, which tears the capture group apart.
        groups[sha("a1")], groups[sha("b1")] = "near:ab", "near:ab"
        groups[sha("a2")] = "group:a2" if split_group else "near:ab"
        merges.append({"a_path": "data/leaf_images/a1.jpg", "b_path": "data/leaf_images/b1.jpg",
                       "a_label": "healthy", "b_label": "healthy", "group_after": "near:ab"})
        merges.append({"a_path": "data/leaf_images/c1.jpg", "b_path": "data/leaf_images/c2.jpg", "a_label": GLS,
                       "b_label": "healthy", "group_after": "near:conflict"})
        groups[sha("c1")] = groups[sha("c2")] = "near:conflict"
        write_csv(proposal / "sources.csv", [{"path": row["path"], "sha256": row["sha256"], "split": row["split"],
                                              "label": row["label"], "group": groups[row["sha256"]]} for row in self.rows])
        write_csv(proposal / "group-merges.csv", merges)
        (proposal / "quarantine.csv").write_text("path,sha256,reason,evidence\n", encoding="utf-8")
        write_json(proposal / "FROZEN.json", {"output_sha256": {
            name: build.file_digest(proposal / name) for name in ("sources.csv", "group-merges.csv", "quarantine.csv")}})
        return ["--root", str(root), "--sources", "sources.csv", "--field-review", "field.json",
                "--plantwild-review", "plantwild.json", "--plantwild-meta", "meta.json",
                "--fieldplant-review", "fieldplant.csv", "--proposal", "proposal", "--labels", "labels.json",
                "--sealed-test", "sealed.csv", "--sealed-test-root", "data/maize/prepared/images",
                "--evaluation", "evaluation.csv", "--legacy-validation", "legacy.csv",
                "--fingerprints", "fingerprints.jsonl", "--fingerprints", "protected.jsonl",
                "--version", "v20261222-01"]


@pytest.fixture
def world(tmp_path):
    world = World(tmp_path)
    world.field_photo("p_ok", GLS, "train", "accepted_proxy", ["gray_leaf_spot", "gray_leaf_spot"])
    world.field_photo("p_q", GLS, "train", "quarantine", ["other_or_unknown", "unsure"],
                      why="有病症但三轮意见不一，病种未能确定")
    world.field_photo("p_dev", "healthy", "val", "accepted_proxy", ["none_or_healthy"], value=0x123456789ABCDEF0)
    # Distance 4 from the development image above: the review accepted it, the rescan must hold it.
    world.field_photo("p_near_dev", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x123456789ABCDEF0 ^ 0xF)
    # Distance 3 from the held image above and 7 from the development image: associated, so held too.
    world.field_photo("p_assoc", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x123456789ABCDEF0 ^ 0x7F)
    world.field_photo("m_one", "healthy", "train", "accepted_proxy", ["none_or_healthy"])
    world.field_photo("a1", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x5555555555555555)
    world.field_photo("a2", "healthy", "train", "accepted_proxy", ["none_or_healthy"])
    world.rows[-1]["group"] = world.rows[-2]["group"]
    world.field_photo("b1", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x5555555555555555 ^ 0x3)
    # Near duplicates that carry two labels: the pair has no ruling yet, so both rows wait.
    world.field_photo("c1", GLS, "train", "accepted_proxy", ["gray_leaf_spot", "gray_leaf_spot"])
    world.field_photo("c2", "healthy", "train", "accepted_proxy", ["none_or_healthy"])
    world.add("l1", "leafnet2-main", "healthy", "train", license="mirror CC BY4; unresolved")
    world.plantwild_photo("pw_keep", NBL, "train", "保留", ("northern_blight", "northern_blight", None))
    world.plantwild_photo("pw_drop", GLS, "train", "排除", ("northern_blight", "unsure", None))
    world.plantwild_photo("pw_hold", NBL, "train", "隔离", ("common_rust", "unsure", "northern_rust"))
    world.plantwild_photo("pw_dev_hold", GLS, "val", "隔离")
    world.fieldplant_photo("fp_ok", "healthy", "train", "健康")
    world.fieldplant_photo("fp_bad", GLS, "train", "健康")
    world.add("w1", "plantwild", GLS, "train", license="")
    world.village_photo("v_pending", "healthy", "train")
    world.village_photo("v_broken", "healthy", "train", broken=True)
    world.village_photo("v_dev", "healthy", "val", value=63 << 8)
    world.village_photo("v_hit", "healthy", "train", value=63)
    # Not near the sealed image itself (distance 8) but near v_hit (distance 6).
    world.village_photo("v_assoc", "healthy", "train", value=0xF3C)
    return world


def run(arguments, *extra):
    return build.main([*arguments, *extra])


def manifest(world):
    path = world.root / "data/datasets/disease/maize/v20261222-01/manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {world.names[row["sha256"]]: row for row in rows}


def codes(row):
    return {entry["code"] for entry in row["status_reasons"]}


def test_status_and_usage_follow_the_recorded_decisions(world):
    arguments = world.finish()
    assert run(arguments) == 0
    rows = manifest(world)
    assert {name: row["usage"] for name, row in rows.items() if row["usage"] == "train"} == {
        name: "train" for name in ("p_ok", "m_one", "pw_keep", "fp_ok", "a1", "a2", "b1")}
    assert rows["p_ok"]["status"] == "accepted_proxy" and rows["p_ok"]["votes_support"] == 2
    assert rows["p_q"]["status"] == "quarantine" and rows["p_q"]["usage"] == "reference"
    assert rows["l1"]["status"] == "excluded" and "source_license_unresolved" in codes(rows["l1"])
    assert rows["pw_keep"]["status"] == "accepted_proxy" and rows["pw_keep"]["votes_support"] == 2
    assert rows["pw_drop"]["status"] == "excluded" and rows["pw_hold"]["status"] == "quarantine"
    assert rows["fp_ok"]["status"] == "accepted_proxy" and rows["fp_ok"]["label_evidence_level"] == "owner_manual_check_proxy"
    assert rows["fp_bad"]["status"] == "quarantine" and "fieldplant_conclusion_conflicts" in codes(rows["fp_bad"])
    assert rows["w1"]["status"] == "pending" and rows["w1"]["trainable"] is False
    assert rows["m_one"]["votes_support"] == 1 and rows["m_one"]["status"] == "accepted_proxy"


def test_village_rows_pass_automatic_checks_only_and_stay_pending(world):
    run(world.finish())
    rows = manifest(world)
    assert rows["v_pending"]["status"] == "pending_review" and rows["v_pending"]["blind_reviewed"] is False
    assert rows["v_pending"]["auto_check"]["note"] == "仅自动检查" and rows["v_pending"]["auto_check"]["problems"] == []
    assert rows["v_pending"]["usage"] == "reference" and rows["v_dev"]["usage"] == "dev"
    assert "automatic_check_near_duplicate_across_split" not in codes(rows["v_pending"])
    assert rows["v_broken"]["status"] == "quarantine" and "file_not_decodable" in rows["v_broken"]["auto_check"]["problems"]


def test_development_validation_keeps_quarantined_rows_with_their_status(world):
    run(world.finish())
    rows = manifest(world)
    assert rows["p_dev"]["usage"] == "dev" and rows["p_dev"]["capture_date"] == "2019-03-16 08:25:01"
    assert rows["pw_dev_hold"]["usage"] == "dev" and rows["pw_dev_hold"]["status"] == "quarantine"
    assert rows["pw_drop"]["usage"] == "reference" and rows["pw_drop"]["split"] == "train"


def test_rescan_holds_training_images_near_protected_images_and_their_associates(world):
    run(world.finish())
    rows = manifest(world)
    held = "near_duplicate_or_same_group_as_protected_image"
    assert {name: row["usage"] for name, row in rows.items() if held in codes(row)} == {
        name: "reference" for name in ("p_near_dev", "p_assoc")}
    assert rows["p_assoc"]["phash"] != rows["p_near_dev"]["phash"]
    # Automatic checks also cover near duplicates across splits for rows that are not training candidates.
    assert "automatic_check_near_duplicate_across_split" in codes(rows["v_hit"]) and rows["v_hit"]["status"] == "quarantine"
    assert "automatic_check_near_duplicate_across_split" not in codes(rows["v_assoc"])
    rescan = json.loads((world.root / "data/datasets/disease/maize/v20261222-01/rescan.json").read_text(encoding="utf-8"))
    assert {entry["train"]: entry["protected_list"] for entry in rescan["rescan_quarantined"]} == {
        rows["p_near_dev"]["sample_id"]: "development_validation"}
    # The sealed image also appears in the earlier validation list, so both lists report it.
    assert set(entry["protected_list"] for entry in rescan["automatic_check_near_duplicates"]) == {"sealed_test", "legacy_validation:/legacy.csv"}
    assert next(entry for entry in rescan["scans"] if entry["scan"] == "train x development_validation")["hit_pairs"] == 0


def test_development_image_near_the_sealed_test_stays_in_dev_and_is_flagged(world):
    run(world.finish())
    row = manifest(world)["v_dev"]
    assert row["usage"] == "dev" and row["status"] == "quarantine"
    assert "near_duplicate_of_sealed_test_image" in codes(row)


def test_near_duplicate_pair_with_two_labels_waits_for_a_ruling(world):
    run(world.finish())
    rows = manifest(world)
    for name in ("c1", "c2"):
        assert rows[name]["status"] == "quarantine" and rows[name]["trainable"] is False
        assert "label_conflict_in_near_duplicate_pair" in codes(rows[name])
        assert rows[name]["trainable_checks"]["no_unresolved_conflict"] is False


def test_split_capture_group_stops_the_build_and_names_the_group(world):
    arguments = world.finish(split_group=True)
    with pytest.raises(build.BuildError, match="group:a1"):
        run(arguments)
    assert not (world.root / "data/datasets").exists()
    run(arguments, "--allow-invalid")
    folder = world.root / "data/datasets/disease/maize/v20261222-01"
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    split = provenance["validation_errors"]["original_capture_groups_split_among_training_rows"]
    assert [(entry["group_declared"], entry["merged_groups"]) for entry in split] == [("group:a1", ["group:a2", "near:ab"])]
    assert provenance["training_admission"] is False


def test_proposal_file_differing_from_its_frozen_record_is_rejected(world):
    arguments = world.finish()
    (world.root / "proposal/group-merges.csv").write_text("changed\n", encoding="utf-8")
    with pytest.raises(build.BuildError, match="FROZEN"):
        run(arguments)


def test_evaluation_rows_are_mapped_and_the_fingerprint_gap_is_listed(world):
    run(world.finish())
    folder = world.root / "data/datasets/disease/maize/v20261222-01"
    mapped = {row["path"]: row for row in map(json.loads, (folder / "evaluation-list-map.jsonl").read_text(encoding="utf-8").splitlines())}
    current = mapped["data/leaf_images/p_dev.jpg"]
    assert (current["role"], current["split"], current["usage"], current["status"]) == (
        "current_manifest_row", "val", "dev", "accepted_proxy")
    assert mapped["data/images/fingerprinted.jpg"]["fingerprint"] == "found_by_path"
    gap = [json.loads(line) for line in (folder / "fingerprint-gap.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["path"] for row in gap] == ["data/images/unused.jpg"]
    assert gap[0]["pixel_identical_to"].startswith(manifest(world)["p_dev"]["sample_id"])


def test_outputs_keep_every_row_once_and_never_train_a_held_row(world):
    arguments = world.finish()
    run(arguments)
    folder = world.root / "data/datasets/disease/maize/v20261222-01"
    rows = list(manifest(world).values())
    splits = json.loads((folder / "splits.json").read_text(encoding="utf-8"))
    assert len(rows) == len(world.rows) == sum(len(splits[name]) for name in ("train", "dev", "reference"))
    assert all(row["trainable"] == (row["usage"] == "train") for row in rows)
    assert not [row for row in rows if row["usage"] == "train" and row["status"] != "accepted_proxy"]
    reviews = [json.loads(line) for line in (world.root / "data/reviews/maize/v20261222-01.jsonl").read_text(encoding="utf-8").splitlines()]
    quarantined = [json.loads(line) for line in (world.root / "data/quarantine/maize-v20261222-01.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(reviews) == len(rows) and {row["status"] for row in quarantined} == {"quarantine", "excluded"}
    stats = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
    assert stats["usage_counts"] == {"train": 7, "dev": 3, "reference": len(rows) - 10}
    # Seven training rows in three classes; the classes with a single group draw 7/3 per image at most.
    assert stats["group_balanced_sampling"]["max_draws_of_one_image"] == pytest.approx(7 / 3, abs=1e-4)


def test_rerun_needs_the_same_inputs_or_an_explicit_force(world):
    arguments = world.finish()
    run(arguments)
    folder = world.root / "data/datasets/disease/maize/v20261222-01"
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert run(arguments) == 0
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    world.field[0]["why"] = "改过的结论"
    write_json(world.root / "field.json", world.field)
    with pytest.raises(build.BuildError, match="other inputs"):
        run(arguments)
    assert run(arguments, "--force") == 0


def test_vote_tally_counts_support_opposition_and_abstention():
    assert build.tally(["gray_leaf_spot", "", "unsure"], GLS) == (1, 0, 2)
    assert build.tally(["none_or_healthy", "common_rust", "mosaic_or_virus_like"], GLS) == (0, 2, 1)
    assert build.tally(["other_or_unknown", None], "healthy") == (0, 0, 2)
