import csv
import hashlib
import json

import pytest

from scripts import build_maize_clean_manifest as build

PRETORIA, MENDELEY = "pretoria-field-20237613-v1", "mendeley-w56xxnykcc-v1"
PLANTWILD, FIELDPLANT, PLANTVILLAGE = "plantwild_v1", "fieldplant-rf-v11", "plantvillage-maize-color"
GLS, NBL, RUST = "maize_gray_leaf_spot", "maize_northern_blight", "maize_common_rust"
LABELS = {"healthy": "健康", GLS: "灰斑病", NBL: "大斑病", RUST: "锈病"}
VERSION = "v20261222-01"
FORMAL = f"data/datasets/disease/maize/{VERSION}"
DIAGNOSTIC = f"{build.DIAGNOSTIC_FOLDER}/{VERSION}"
VILLAGE = {"v_pending", "v_broken", "v_dev", "v_hit", "v_assoc"}
CONFLICT = "label_conflict_between_near_duplicate_training_images"


def sha(name):
    return hashlib.sha256(f"sha-{name}".encode()).hexdigest()


def phash(value=None, name=None):
    """Four identical variants; unrelated names are far apart, an explicit value fixes the bits."""
    if value is None:
        value = int(hashlib.sha256(f"phash-{name}".encode()).hexdigest()[:16], 16)
    return [f"{value:016x}"] * 4


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class World:
    """A small stand-in for the recorded inputs: every row, review and fingerprint is known."""

    def __init__(self, root):
        self.root, self.rows, self.fingerprints, self.names, self.paths = root, [], {}, {}, {}
        self.field, self.plantwild, self.meta, self.fieldplant = [], [], [], []

    def add(self, name, source, label, split, *, group=None, value=None, member="", archive="",
            license="CC BY 4.0", source_label="", organ="", path=None):
        path = path or f"data/images/{name}.jpg"
        row = {"path": path, "label": label, "group": group or f"group:{name}", "sha256": sha(name),
               "split": split, "archive": archive, "member": member, "crop_box": "", "source": source,
               "source_label": source_label, "source_split": "", "organ": organ, "license": license,
               "rights_status": "pending_review" if source in {PLANTWILD, FIELDPLANT} else ""}
        self.rows.append(row)
        self.fingerprints[name] = phash(value, name)
        self.names[row["sha256"]], self.paths[name] = name, path
        return row

    def field_photo(self, name, label, split, status, votes, *, value=None, why="第一轮盲审与来源标签一致", **options):
        # The field source table leaves the organ empty; the folder name carries it.
        options.setdefault("path", f"data/leaf_images/{name}.jpg")
        self.add(name, PRETORIA if name.startswith("p") else MENDELEY, label, split, value=value, **options)
        self.field.append({"id": f"F{len(self.field) + 1:04d}", "split": split, "label": label,
                           "path": f"data/leaf_images/{name}.jpg", "sha256": sha(name), "status": status, "why": why,
                           **{f"vote{number}": vote for number, vote in enumerate(votes, 1) if vote}})

    def plantwild_photo(self, name, label, split, decision, votes=("gray_leaf_spot", "gray_leaf_spot", None)):
        member = f"plantwild/images/{name}.jpg"
        self.add(name, PLANTWILD, label, split, member=member, archive="data/p.zip", license="CC BY-NC-ND 4.0",
                 source_label="corn gray leaf spot" if label == GLS else "corn northern leaf blight", organ="leaf")
        self.meta.append({"id": f"{len(self.meta) + 1:03d}", "member": member, "split": split})
        self.plantwild.append({"id": self.meta[-1]["id"], "split": split, "label": label.removeprefix("maize_"),
                               "A": votes[0], "B": votes[1], "C": votes[2], "decision": decision, "why": "测试"})

    def fieldplant_photo(self, name, label, split, conclusion):
        member = f"train/images/{name}.jpg.rf.abc123.jpg"
        source_label = "Corn Healthy" if label == "healthy" else "Corn Gray leaf spot"
        self.add(name, FIELDPLANT, label, split, member=member, archive="data/f.zip", source_label=source_label, organ="leaf")
        self.fieldplant.append({"编号": str(len(self.fieldplant) + 1), "原图在压缩包内的路径": member,
                                "当前划分": split, "当前标签": source_label, "看到的症状备注": "备注",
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
        self.paths[name] = row["path"]
        self.names[row["sha256"]] = name
        return row

    def freeze(self, *, split_group=False, aliases=True, false_positives=True):
        """Write every input, including a frozen proposal bound to the parent manifest."""
        root, proposal = self.root, self.root / "proposal"
        write_csv(root / "sources.csv", self.rows)
        write_csv(root / "parent/manifest.csv", [
            {key: row[key] for key in build.TUPLE} for row in self.rows])
        write_json(root / "field.json", self.field)
        write_json(root / "plantwild.json", self.plantwild)
        write_json(root / "meta.json", self.meta)
        write_csv(root / "fieldplant.csv", self.fieldplant)
        write_json(root / "labels.json", {"crop": "maize", "labels": LABELS})
        records = [{"status": "ok", "phash": self.fingerprints[name], "sha256": sha(name)} for name in self.fingerprints
                   if name not in VILLAGE]
        # Village working images are stored under a path key only, as the protected store does.
        records += [{"status": "ok", "phash": self.fingerprints[name], "key": "path:" + self.paths[name]}
                    for name in self.fingerprints if name in VILLAGE]
        write_jsonl(root / "fingerprints.jsonl", records)
        # The sealed image is at distance 6 from 0x3f and from 0x3f00, which are 12 apart.
        write_csv(root / "sealed.csv", [{"path": "healthy/sealed.png", "label": "healthy", "group": "sealed",
                                         "sha256": sha("sealed"), "split": "test"}])
        write_jsonl(root / "protected.jsonl", [
            {"status": "ok", "phash": phash(0), "sha256": sha("sealed")},
            {"status": "ok", "phash": phash(1 << 41), "key": "path:data/images/fingerprinted.jpg"},
            {"status": "ok", "phash": phash(1 << 42), "key": "path:data/images/unused.jpg"},
            # A byte copy of the training original p_ok under another name in the evaluation list.
            {"status": "ok", "phash": self.fingerprints["p_ok"], "sha256": sha("p_ok"), "key": "path:data/images/copy_of_train.jpg"},
            {"status": "ok", "phash": self.fingerprints["p_dev"], "key": "path:data/images/copy_of_dev.jpg"}])
        write_csv(root / "evaluation.csv", [
            {"path": "data/leaf_images/p_dev.jpg", "evaluation_role": "single_supported", "pixel_sha256": "a",
             "duplicate_of": "", "capture_datetime": "2019:03:16 08:25:01"},
            {"path": "data/images/copy_of_train.jpg", "evaluation_role": "multi_label", "pixel_sha256": "b",
             "duplicate_of": "data/leaf_images/p_ok.jpg", "capture_datetime": ""},
            {"path": "data/images/copy_of_dev.jpg", "evaluation_role": "multi_label", "pixel_sha256": "c",
             "duplicate_of": "", "capture_datetime": ""},
            {"path": "data/images/unused.jpg", "evaluation_role": "multi_label", "pixel_sha256": "d",
             "duplicate_of": "", "capture_datetime": ""},
            {"path": "data/images/fingerprinted.jpg", "evaluation_role": "single_supported", "pixel_sha256": "e",
             "duplicate_of": "", "capture_datetime": ""}])
        write_csv(root / "legacy.csv", [{"path": "old/x.jpg", "label": "healthy", "group": "g",
                                         "sha256": sha("sealed"), "split": "val"}])
        # A valid proposal keeps a1 and a2 (one capture group) together with their new partner b1;
        # the split variant moves a1 alone, which tears the capture group apart.
        groups = {row["sha256"]: row["group"] for row in self.rows}
        groups[sha("a1")], groups[sha("b1")] = "near:ab", "near:ab"
        groups[sha("a2")] = "group:a2" if split_group else "near:ab"
        quarantined = [{"path": self.paths[name], "sha256": sha(name), "split": "train", "label": label,
                        "reason": CONFLICT, "evidence": "group-merges.csv"} for name, label in (("c1", GLS), ("c2", "healthy"))]
        write_csv(proposal / "sources.csv", [{"path": row["path"], "sha256": row["sha256"], "split": row["split"],
                                              "label": row["label"], "group": groups[row["sha256"]]}
                                             for row in self.rows if row["sha256"] not in {sha("c1"), sha("c2")}])
        write_csv(proposal / "group-merges.csv", [{"a_path": self.paths["a1"], "b_path": self.paths["b1"],
                                                   "a_label": "healthy", "b_label": "healthy", "group_after": "near:ab"}])
        write_csv(proposal / "quarantine.csv", quarantined,
                  ["path", "sha256", "split", "label", "reason", "evidence"])
        if false_positives:
            write_csv(proposal / "adjudicated-false-positives.csv", [
                {"pair": "1", "a_path": self.paths["fp1"], "b_path": self.paths["fp2"], "decision": "false_positive"}])
        for name, wanted in (("adjudicated-false-positives.csv", false_positives), ("training-original-aliases.csv", aliases)):
            if not wanted and (proposal / name).exists():
                (proposal / name).unlink()
        if aliases:
            write_csv(proposal / "training-original-aliases.csv", [
                {"path": self.paths["p_ok"], "sha256": sha("p_ok"), "copy": "data/images/copy_of_train.jpg"}])
        self.refreeze()
        return self.arguments()

    def refreeze(self):
        """Recompute the frozen identities from the files as they are now."""
        proposal = self.root / "proposal"
        names = sorted(path.name for path in proposal.glob("*.csv"))
        write_json(proposal / "FROZEN.json", {
            "parent_manifest": "parent/manifest.csv",
            "parent_manifest_sha256": build.file_digest(self.root / "parent/manifest.csv"),
            "parent_rows": len(read_csv(self.root / "parent/manifest.csv")),
            "output_sha256": {name: build.file_digest(proposal / name) for name in names}})

    def arguments(self):
        return ["--root", str(self.root), "--sources", "sources.csv", "--field-review", "field.json",
                "--plantwild-review", "plantwild.json", "--plantwild-meta", "meta.json",
                "--fieldplant-review", "fieldplant.csv", "--proposal", "proposal", "--labels", "labels.json",
                "--sealed-test", "sealed.csv", "--sealed-test-root", "data/maize/prepared/images",
                "--evaluation", "evaluation.csv", "--legacy-validation", "legacy.csv",
                "--fingerprints", "fingerprints.jsonl", "--fingerprints", "protected.jsonl",
                "--version", VERSION]


@pytest.fixture
def world(tmp_path):
    world = World(tmp_path)
    world.field_photo("p_ok", GLS, "train", "accepted_proxy", ["gray_leaf_spot", "gray_leaf_spot"])
    world.field_photo("p_q", GLS, "train", "quarantine", ["other_or_unknown", "unsure"],
                      why="有病症但三轮意见不一，病种未能确定")
    world.field_photo("p_dev", "healthy", "val", "accepted_proxy", ["none_or_healthy"], value=0x123456789ABCDEF0)
    # Distance 4 from the development image above: the review accepted it, the protection must hold it.
    world.field_photo("p_near_dev", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x123456789ABCDEF0 ^ 0xF)
    # Distance 3 from the held image above and 7 from the development image: associated, so held too.
    world.field_photo("p_assoc", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x123456789ABCDEF0 ^ 0x7F)
    # The recorded decision accepts it, but one round calls the leaf healthy: no settled ruling.
    world.field_photo("p_opposed", GLS, "train", "accepted_proxy", ["gray_leaf_spot", "none_or_healthy"],
                      why="两轮中至少一轮与来源标签一致，另一轮无明确矛盾")
    world.field_photo("m_one", "healthy", "train", "accepted_proxy", ["none_or_healthy"])
    world.field_photo("a1", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x5555555555555555)
    world.field_photo("a2", "healthy", "train", "accepted_proxy", ["none_or_healthy"])
    world.rows[-1]["group"] = world.rows[-2]["group"]
    world.field_photo("b1", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x5555555555555555 ^ 0x3)
    # A near pair that carries two labels: the proposal holds both rows under its own conflict code.
    world.field_photo("c1", GLS, "train", "accepted_proxy", ["gray_leaf_spot", "gray_leaf_spot"])
    world.field_photo("c2", "healthy", "train", "accepted_proxy", ["none_or_healthy"])
    world.field_photo("no_organ", "healthy", "train", "accepted_proxy", ["none_or_healthy"], path="data/images/no_organ.jpg")
    world.field[-1]["path"] = "data/images/no_organ.jpg"
    world.field_photo("bad_license", "healthy", "train", "accepted_proxy", ["none_or_healthy"], license="CC BY-NC 4.0")
    world.field_photo("fp1", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x0F0F0F0F0F0F0F0F)
    world.field_photo("fp2", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0x0F0F0F0F0F0F0F0F ^ 0x3)
    # Regression for protective holds: the sealed image is 0, a review-quarantined row is 0x3f and
    # an accepted row next to it is 0xff, which is 8 bits away from the sealed image itself.
    world.field_photo("q_bridge", "healthy", "train", "quarantine", ["other_or_unknown"], value=0x3F)
    world.field_photo("ok_bridge", "healthy", "train", "accepted_proxy", ["none_or_healthy"], value=0xFF)
    world.add("l1", "leafnet2-main", "healthy", "train", license="mirror CC BY4; unresolved")
    world.add("l_val", "leafnet2-main", "healthy", "val", license="mirror CC BY4; unresolved")
    world.plantwild_photo("pw_keep", NBL, "train", "保留", ("northern_blight", "unsure", None))
    world.plantwild_photo("pw_drop", GLS, "train", "排除", ("northern_blight", "unsure", None))
    world.plantwild_photo("pw_hold", NBL, "train", "隔离", ("common_rust", "unsure", "southern_rust"))
    world.plantwild_photo("pw_dev_hold", GLS, "val", "隔离")
    world.fieldplant_photo("fp_ok", "healthy", "train", "健康")
    world.fieldplant_photo("fp_dev", "healthy", "val", "健康")
    world.fieldplant_photo("fp_bad", GLS, "train", "健康")
    world.add("w1", "plantwild", GLS, "train", license="")
    world.rows[-1]["rights_status"] = "research_only_dataset_and_upstream_pending"
    world.village_photo("v_pending", "healthy", "train")
    world.village_photo("v_broken", "healthy", "train", broken=True)
    world.village_photo("v_dev", "healthy", "val", value=0x3F << 20)
    world.village_photo("v_hit", "healthy", "train", value=0x3F)
    world.village_photo("v_assoc", "healthy", "train", value=0xF3C)
    return world


def run(arguments, *extra):
    return build.main([*arguments, *extra])


def manifest(world, folder=FORMAL):
    path = world.root / folder / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {world.names[row["sha256"]]: row for row in rows}


def load(world, name, folder=FORMAL):
    return json.loads((world.root / folder / name).read_text(encoding="utf-8"))


def codes(row):
    return {entry["code"] for entry in row["status_reasons"]}


def train_names(rows):
    return {name for name, row in rows.items() if row["usage"] == "train"}


def formal_files(world):
    """Files a formal build owns; the fixture keeps its input images under data as well."""
    files = [path for path in (world.root / "data").rglob("*") if path.is_file()]
    return {path.relative_to(world.root).as_posix(): path.read_bytes() for path in files
            if path.relative_to(world.root).as_posix().startswith((FORMAL, "data/reviews/", "data/quarantine/"))}


def test_usage_train_needs_every_trainable_condition(world):
    assert run(world.freeze()) == 0
    rows = manifest(world)
    assert train_names(rows) == {"p_ok", "m_one", "a1", "a2", "b1", "fp_ok", "pw_keep", "fp1", "fp2"}
    assert all(row["trainable"] == (row["usage"] == "train") for row in rows.values())
    assert rows["p_q"]["status"] == "quarantine" and rows["p_q"]["votes_support"] == 0
    assert rows["no_organ"]["organ"] == "unknown" and rows["no_organ"]["trainable_checks"]["organ_matches"] is False
    assert rows["bad_license"]["trainable_checks"]["license_allows"] is False
    assert rows["l1"]["status"] == "excluded" and rows["l_val"]["usage"] == "reference"
    assert rows["w1"]["status"] == "pending" and rows["w1"]["trainable_checks"]["license_allows"] is False
    assert rows["fp_bad"]["status"] == "quarantine" and "fieldplant_conclusion_conflicts" in codes(rows["fp_bad"])
    assert rows["pw_drop"]["status"] == "excluded" and rows["pw_hold"]["status"] == "quarantine"


def test_an_opposing_vote_waits_for_a_ruling_but_one_supporting_vote_is_enough(world):
    run(world.freeze())
    rows = manifest(world)
    opposed = rows["p_opposed"]
    assert opposed["status"] == "review" and opposed["trainable"] is False
    assert opposed["trainable_checks"]["no_unresolved_opposition"] is False and "unresolved_opposing_vote" in codes(opposed)
    # One round supports and one abstains, with nothing against: the recorded rule keeps the row.
    kept = rows["pw_keep"]
    assert (kept["votes_support"], kept["votes_oppose"], kept["votes_abstain"]) == (1, 0, 1) and kept["usage"] == "train"
    # A source row without any review is pending, not an abstention.
    assert rows["w1"]["votes_abstain"] == 0 and rows["w1"]["votes"] == []
    assert rows["m_one"]["votes_support"] == 1 and rows["m_one"]["usage"] == "train"


def test_village_rows_pass_automatic_checks_only_and_stay_pending(world):
    run(world.freeze())
    rows = manifest(world)
    assert rows["v_pending"]["status"] == "pending" and rows["v_pending"]["blind_reviewed"] is False
    assert "automatic_checks_passed_only" in codes(rows["v_pending"]) and rows["v_pending"]["auto_check"]["note"] == "仅自动检查"
    assert rows["v_pending"]["usage"] == "reference" and rows["v_pending"]["trainable_checks"]["review_rule_passed"] is False
    assert "file_not_decodable" in rows["v_broken"]["auto_check"]["problems"] and rows["v_broken"]["status"] == "quarantine"


def test_development_rows_keep_their_review_status_and_record_exposure(world):
    run(world.freeze())
    rows, rescan = manifest(world), load(world, "rescan.json")
    dev = {name for name, row in rows.items() if row["usage"] == "dev"}
    assert dev == {"p_dev", "pw_dev_hold", "fp_dev", "v_dev"}
    assert "l_val" not in dev  # its source is excluded only through a reason, not through its review status
    # Copies in an external evaluation list or a near sealed test image do not quarantine a validation row.
    assert rows["p_dev"]["status"] == "accepted_proxy" and rows["p_dev"]["capture_date"] == "2019-03-16 08:25:01"
    assert {flag["flag"] for flag in rows["p_dev"]["exposure_flags"]} == {"near_or_identical_copy_in_external_evaluation"}
    assert rows["v_dev"]["status"] == "pending" and rows["v_dev"]["trainable"] is False
    assert {flag["flag"] for flag in rows["v_dev"]["exposure_flags"]} == {"near_or_identical_copy_in_sealed_test"}
    assert rows["pw_dev_hold"]["status"] == "quarantine" and rows["pw_dev_hold"]["usage"] == "dev"
    assert rows["pw_drop"]["usage"] == "reference"
    assert {entry["development"] for entry in rescan["development_exposure"]} == {
        rows["p_dev"]["sample_id"], rows["v_dev"]["sample_id"]}


def test_protective_holds_spread_through_rows_that_are_already_held(world):
    run(world.freeze())
    rows = manifest(world)
    held = "near_duplicate_or_same_group_as_protected_image"
    # The sealed image (0) hits the review-quarantined row (0x3f); the accepted row (0xff) is 8 bits
    # away from the sealed image and reaches it only through the held row.
    assert held in codes(rows["q_bridge"]) and "associated_with_protected_near_duplicate" in codes(rows["ok_bridge"])
    assert held in codes(rows["v_hit"]) and "associated_with_protected_near_duplicate" in codes(rows["v_assoc"])
    assert {name for name, row in rows.items() if row["split"] == "train" and "associated_with_protected_near_duplicate" in codes(row)} == {
        "ok_bridge", "v_assoc", "p_assoc"}
    assert all(rows[name]["usage"] == "reference" and rows[name]["trainable"] is False
               for name in ("q_bridge", "ok_bridge", "v_hit", "v_assoc", "p_near_dev", "p_assoc"))
    kinds = {(entry["kind"], entry["train"]) for entry in load(world, "rescan.json")["protection_holds"]}
    assert ("associated", rows["ok_bridge"]["sample_id"]) in kinds and ("direct", rows["q_bridge"]["sample_id"]) in kinds


def test_registered_alias_of_a_training_original_is_classified_row_by_row(world):
    arguments = world.freeze()
    run(arguments)
    rows = manifest(world)
    # Registered in the frozen proposal: kept, and recorded as exposed for its evaluation copy.
    assert rows["p_ok"]["usage"] == "train"
    assert [flag["flag"] for flag in rows["p_ok"]["exposure_flags"]] == ["registered_alias_in_external_evaluation"]
    assert load(world, "rescan.json")["checks"]["registered_alias_hits_in_external_evaluation_lists"] == 1
    # Without a registry the same copy holds the training row like any other protected hit.
    run(world.freeze(aliases=False), "--force")
    rows = manifest(world)
    assert rows["p_ok"]["usage"] == "reference" and rows["p_ok"]["trainable"] is False
    assert "near_duplicate_or_same_group_as_protected_image" in codes(rows["p_ok"])


def test_label_conflict_code_of_the_proposal_fails_the_conflict_check(world):
    run(world.freeze())
    rows = manifest(world)
    for name in ("c1", "c2"):
        assert rows[name]["status"] == "quarantine" and rows[name]["trainable"] is False
        assert CONFLICT in codes(rows[name]) and rows[name]["trainable_checks"]["no_unresolved_conflict"] is False


def test_adjudicated_false_positive_is_exempt_and_recorded(world):
    run(world.freeze())
    rows, rescan = manifest(world), load(world, "rescan.json")
    assert rows["fp1"]["usage"] == "train" and rows["fp2"]["usage"] == "train"
    assert rows["fp1"]["group_near"] != rows["fp2"]["group_near"]
    assert [(entry["a"], entry["b"]) for entry in rescan["adjudicated_false_positives_exempt"]] == [
        (rows["fp1"]["sample_id"], rows["fp2"]["sample_id"])]
    # The same pair without an adjudication is a near pair outside one group and stops the build.
    with pytest.raises(build.BuildError, match="train_internal_near_pairs_outside_one_group"):
        run(world.freeze(false_positives=False))


def test_diagnostic_copy_is_isolated_and_never_trainable(world):
    arguments = world.freeze(split_group=True)
    with pytest.raises(build.BuildError, match="group:a1"):
        run(arguments)
    assert formal_files(world) == {} and not (world.root / "docs").exists()
    assert run(arguments, "--allow-invalid") == 0
    assert formal_files(world) == {}  # a diagnostic copy never takes the formal locations
    assert sorted(path.name for path in (world.root / DIAGNOSTIC).iterdir()) == sorted([
        "manifest.jsonl", "splits.json", "stats.json", "provenance.json", "rescan.json",
        "evaluation-list-map.jsonl", "fingerprint-gap.jsonl", "reviews.jsonl", "quarantine.jsonl"])
    rows = manifest(world, DIAGNOSTIC)
    assert rows and all(row["diagnostic"] is True and row["trainable"] is False for row in rows.values())
    assert {row["usage"] for row in rows.values()} == {"reference"}
    assert {row["usage_if_valid"] for row in rows.values()} == {"train", "dev", "reference"}
    provenance = load(world, "provenance.json", DIAGNOSTIC)
    assert provenance["diagnostic"] is True and provenance["training_admission"] is False
    split = provenance["validation_errors"]["original_capture_groups_split_among_training_rows"]
    assert [(entry["group_declared"], entry["merged_groups"]) for entry in split] == [("group:a1", ["group:a2", "near:ab"])]
    splits = load(world, "splits.json", DIAGNOSTIC)
    assert splits["train"] == [] and len(splits["reference"]) == len(rows)


def test_diagnostic_run_leaves_a_formal_build_untouched(world):
    arguments = world.freeze()
    run(arguments)
    formal = formal_files(world)
    assert len(formal) == 9
    assert run(arguments, "--allow-invalid") == 0
    assert formal_files(world) == formal and len(list((world.root / DIAGNOSTIC).iterdir())) == 9
    assert load(world, "provenance.json")["diagnostic"] is False
    assert load(world, "provenance.json", DIAGNOSTIC)["identity"] != load(world, "provenance.json")["identity"]


def test_source_table_is_bound_to_the_frozen_parent_manifest_and_the_reviews(world):
    arguments = world.freeze()
    moved = world.paths["l1"]  # a row without any review record: only the parent binding can catch it
    sources = read_csv(world.root / "sources.csv")
    next(row for row in sources if row["path"] == moved)["split"] = "val"
    write_csv(world.root / "sources.csv", sources)
    # The source table alone no longer matches the frozen parent manifest.
    with pytest.raises(build.BuildError, match="row-for-row"):
        run(arguments)
    parent = read_csv(world.root / "parent/manifest.csv")
    next(row for row in parent if row["path"] == moved)["split"] = "val"
    write_csv(world.root / "parent/manifest.csv", parent)
    # Changing the manifest as well breaks the hash the proposal froze.
    with pytest.raises(build.BuildError, match="Parent manifest differs"):
        run(arguments)
    assert formal_files(world) == {}


def test_review_record_still_names_the_old_split_after_a_new_freeze(world):
    arguments = world.freeze()
    moved = world.paths["fp_dev"]
    for name in ("sources.csv", "parent/manifest.csv"):
        rows = read_csv(world.root / name)
        next(row for row in rows if row["path"] == moved)["split"] = "train"
        write_csv(world.root / name, rows)
    world.refreeze()
    # The owner's review still says validation for this row: a conflict, never a training row.
    with pytest.raises(build.BuildError, match="FieldPlant review"):
        run(arguments)
    assert formal_files(world) == {}


def test_review_record_outside_the_source_table_is_rejected(world):
    arguments = world.freeze()
    world.field.append({"id": "F9999", "split": "train", "label": "healthy", "path": "data/leaf_images/nowhere.jpg",
                        "sha256": sha("nowhere"), "status": "accepted_proxy", "why": "stale", "vote1": "none_or_healthy"})
    write_json(world.root / "field.json", world.field)
    with pytest.raises(build.BuildError, match="match no source row"):
        run(arguments)


def test_only_files_listed_in_the_frozen_record_are_used(world):
    arguments = world.freeze()
    (world.root / "proposal/extra-merges.csv").write_text("a_path,b_path\nx,y\n", encoding="utf-8")
    assert run(arguments) == 0  # an unlisted file is not an input
    (world.root / "proposal/group-merges.csv").write_text("changed\n", encoding="utf-8")
    with pytest.raises(build.BuildError, match="FROZEN"):
        run(arguments, "--force")


def test_missing_fingerprints_on_either_side_block_a_formal_build(world):
    arguments = world.freeze()
    records = [json.loads(line) for line in (world.root / "fingerprints.jsonl").read_text(encoding="utf-8").splitlines()]
    write_jsonl(world.root / "fingerprints.jsonl", [row for row in records if row.get("sha256") != sha("m_one")])
    with pytest.raises(build.BuildError, match="images_without_fingerprint"):
        run(arguments)
    recorded = manifest(world, DIAGNOSTIC) if run(arguments, "--allow-invalid") == 0 else None
    provenance = load(world, "provenance.json", DIAGNOSTIC)
    assert provenance["validation_errors"]["images_without_fingerprint"] == {
        "training_side": [recorded["m_one"]["sample_id"]]}
    arguments = world.freeze()
    protected = [json.loads(line) for line in (world.root / "protected.jsonl").read_text(encoding="utf-8").splitlines()]
    write_jsonl(world.root / "protected.jsonl", [row for row in protected if row.get("sha256") != sha("sealed")])
    with pytest.raises(build.BuildError, match="images_without_fingerprint"):
        run(arguments)
    assert formal_files(world) == {}


def test_default_fingerprint_stores_include_the_added_records():
    assert "docs/local/reviews/maize/dedup-phash/fingerprints-added.jsonl" in build.DEFAULTS["fingerprints"]


def test_identical_sha256_pairs_an_image_without_stored_variants():
    left = [{"id": "a", "sha": "same", "variants": []},
            {"id": "b", "sha": "other", "variants": [0xFFFFFFFFFFFFFFF0] * 4}]
    right = [{"id": "c", "sha": "same", "variants": [1, 1, 1, 1]}, {"id": "d", "sha": "third", "variants": []}]
    assert build.match_pairs(left, right) == {(0, 0): 0}
    same = [{"id": "a", "sha": "same", "variants": []}, {"id": "c", "sha": "same", "variants": [1, 1, 1, 1]},
            {"id": "d", "sha": "third", "variants": []}]
    assert build.match_pairs(same, same, same_list=True) == {(0, 1): 0}


def test_expected_draws_per_image():
    rows = [{"label": "a", "group_near": "g1"}, {"label": "a", "group_near": "g2"}, {"label": "a", "group_near": "g2"},
            {"label": "a", "group_near": "g2"}, {"label": "b", "group_near": "h1"}, {"label": "b", "group_near": "h2"}]
    result = build.expected_draws(rows)
    assert result["per_class"]["a"] == {"rows": 4, "groups": 2, "largest_group": 3, "draws_per_group": 1.5,
                                        "most_drawn_image": 1.5, "least_drawn_image": 0.5}
    assert result["per_class"]["b"] == {"rows": 2, "groups": 2, "largest_group": 1, "draws_per_group": 1.5,
                                        "most_drawn_image": 1.5, "least_drawn_image": 1.5}
    assert result["max_draws_of_one_image"] == 1.5 and result["mean_draws_of_one_image"] == 1.0
    # One class, one group of two images: an epoch of two rows draws each image once.
    assert build.expected_draws([{"label": "a", "group_near": "g"}] * 2)["per_class"]["a"]["most_drawn_image"] == 1.0


def test_windows_paths_are_accepted(world):
    arguments = world.freeze()
    index = arguments.index("--field-review") + 1
    arguments[index] = str(world.root / "field.json")  # backslashes on Windows
    assert run(arguments) == 0
    # The pinned path is stored in posix form whatever the argument looked like.
    assert [pin["path"] for pin in load(world, "provenance.json")["inputs"] if pin["role"] == "field_review_record"] == ["field.json"]


def test_evaluation_rows_are_mapped_and_the_fingerprint_gap_is_listed(world):
    run(world.freeze())
    mapped = {row["path"]: row for row in map(json.loads, (world.root / FORMAL / "evaluation-list-map.jsonl").read_text(encoding="utf-8").splitlines())}
    current = mapped["data/leaf_images/p_dev.jpg"]
    assert (current["role"], current["split"], current["usage"], current["status"]) == (
        "current_manifest_row", "val", "dev", "accepted_proxy")
    assert mapped["data/images/fingerprinted.jpg"]["fingerprint"] == mapped["data/images/unused.jpg"]["fingerprint"] == "found_by_path"
    assert (world.root / FORMAL / "fingerprint-gap.jsonl").read_text(encoding="utf-8") == ""


def test_outputs_keep_every_row_once(world):
    run(world.freeze())
    rows = list(manifest(world).values())
    splits = load(world, "splits.json")
    assert len(rows) == len(world.rows) == sum(len(splits[name]) for name in ("train", "dev", "reference"))
    reviews = [json.loads(line) for line in (world.root / "data/reviews/maize" / f"{VERSION}.jsonl").read_text(encoding="utf-8").splitlines()]
    quarantined = [json.loads(line) for line in (world.root / "data/quarantine" / f"maize-{VERSION}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(reviews) == len(rows) and {row["status"] for row in quarantined} == {"quarantine", "excluded"}
    stats = load(world, "stats.json")
    assert stats["usage_counts"] == {"train": 9, "dev": 4, "reference": len(rows) - 13}
    assert stats["group_balanced_sampling"]["classes"] == 3
    # A registered alias is exposed, not quarantined.
    assert "p_ok" not in {row["sample_id"] for row in quarantined}


def test_rerun_needs_the_same_inputs_or_an_explicit_force(world):
    arguments = world.freeze()
    run(arguments)
    folder = world.root / FORMAL
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert run(arguments) == 0
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    world.field[0]["why"] = "改过的结论"
    write_json(world.root / "field.json", world.field)
    with pytest.raises(build.BuildError, match="other inputs"):
        run(arguments)
    assert run(arguments, "--force") == 0


def test_vote_stances_count_only_rounds_that_gave_a_verdict():
    # A round without a verdict is no review, never an abstention.
    assert build.stances(["gray_leaf_spot", "", None], GLS) == ["support", None, None]
    assert build.stances(["unsure", "common_rust", "other_or_unknown"], GLS) == ["abstain", "oppose", "abstain"]
    assert build.stances(["none_or_healthy", "gray_leaf_spot"], "healthy") == ["support", "oppose"]
    assert build.stances(["mosaic_or_virus_like"], "healthy") == ["abstain"]
