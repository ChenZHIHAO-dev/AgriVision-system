import csv
import hashlib
import json
import shutil
import zipfile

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
# The crop box a FieldPlant row selects, as the source table writes it.
CROP_BOX = [10, 20, 30, 40]
CROP_MISSING = "crop_box_fingerprint_view_missing"
DISPOSITION = "training row restored; the evaluation row stays as a registered copy"
ALIAS_COLUMNS = ("training_path",
    "training_sha256",
    "training_label",
    "evaluation_path",
    "evaluation_sha256",
    "evaluation_role",
    "evaluation_label",
    "duplicate_of",
    "hamming_distance",
    "duplicate_of_names_the_training_file",
    "file_bytes_and_standard_label_agree",
    "copy_not_in_single_supported_evaluation_list",
    "declared_group_has_no_protected_list_hit",
    "category",
    "disposition")
# The fifteen rows of the frozen alias registry of proposal v2, as recorded on 2026-12-22.
ALIAS_ROWS = (
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC1723_maize_diverse (1)-C-AC-DK-273.JPG", "ebd0767fb3663117eb8773e60fa9aa79ee91ffb2e5befde0f3a11ad7e886c9f2", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC1723_maize_diverse-C-AC-DK-273.JPG", "ebd0767fb3663117eb8773e60fa9aa79ee91ffb2e5befde0f3a11ad7e886c9f2", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6508_maize_diverse JM (1)-R-Pn.JPG", "c31316eeb9233435084ea45d13b92716b8af7de350dfcf57bf79231a26dbcf23", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6508_maize_diverse JM-R-Pn.JPG", "c31316eeb9233435084ea45d13b92716b8af7de350dfcf57bf79231a26dbcf23", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6543_maize_diverse JM (1)-R-Pn.JPG", "44eedc5f94a5dbd0911f04b2dc17a59db0a8c58287abe90aeb4f39e3aa7e2d23", "healthy", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6543_maize_diverse JM-R-Pn.JPG", "44eedc5f94a5dbd0911f04b2dc17a59db0a8c58287abe90aeb4f39e3aa7e2d23", "single_supported", "healthy"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6550_maize_diverse JM (1)-R-Pn.JPG", "0d629e4e26425ca01e1573e5895f5fd1aac7ac39e7e429fb5da9554074429c88", "healthy", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6550_maize_diverse JM-R-Pn.JPG", "0d629e4e26425ca01e1573e5895f5fd1aac7ac39e7e429fb5da9554074429c88", "single_supported", "healthy"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6579_maize_diverse JM (1)-R-Pn.JPG", "2e5642fac862fab386e7bd3b44dd4f5a55e43a0b1c0c4863122df8b0180c4785", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6579_maize_diverse JM-R-Pn.JPG", "2e5642fac862fab386e7bd3b44dd4f5a55e43a0b1c0c4863122df8b0180c4785", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6582_maize_diverse JM (1)-R-Pn.JPG", "a3be8a9b4f294a896e3ac1a9fc82274738fa7dd2b1deb2c7a3f1609b5629971e", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6582_maize_diverse JM-R-Pn.JPG", "a3be8a9b4f294a896e3ac1a9fc82274738fa7dd2b1deb2c7a3f1609b5629971e", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6293_maize_diverse JM (1)-C-Ac.JPG", "4cfc3cb4bdff3553f869446397d48e0b2b46d969b580cea63035ec1c47d75d6e", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6293_maize_diverse JM-C-Ac.JPG", "4cfc3cb4bdff3553f869446397d48e0b2b46d969b580cea63035ec1c47d75d6e", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6348_maize_diverse JM (1)-C-Ac.JPG", "b0893566eeb1b1eaccd1f8d7ff8eaea8b1401acb2d16b788f83e8dd06d693b92", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6348_maize_diverse JM-C-Ac.JPG", "b0893566eeb1b1eaccd1f8d7ff8eaea8b1401acb2d16b788f83e8dd06d693b92", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6365_maize_diverse JM (1)-C-Ac.JPG", "587ec39cb9b9a93125266dbc48af9aab070aec09e4eb5b51989290732bef156c", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6365_maize_diverse JM-C-Ac.JPG", "587ec39cb9b9a93125266dbc48af9aab070aec09e4eb5b51989290732bef156c", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6377_maize_diverse JM (1)-C-Ac.JPG", "3bffae2bf5b69e31106e933622d0f6641c8fa9cb9cb9f45fd1853050134926dc", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6377_maize_diverse JM-C-Ac.JPG", "3bffae2bf5b69e31106e933622d0f6641c8fa9cb9cb9f45fd1853050134926dc", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6385_maize_diverse JM (1)-C-Ac.JPG", "f2dfbd16acb283ca571250f1b3ce564968653b1efd9714ae37b0e4455385731b", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_IMG_6385_maize_diverse JM-C-Ac.JPG", "f2dfbd16acb283ca571250f1b3ce564968653b1efd9714ae37b0e4455385731b", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC1919_maize_diverse (1)-R-Pn-DK-28.JPG", "ffab4de52fb544cc7fe1a6c1505e68d6579828b35c8e3913662e1eb643bc5f2a", "healthy", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC1919_maize_diverse-R-Pn-DK-28.JPG", "ffab4de52fb544cc7fe1a6c1505e68d6579828b35c8e3913662e1eb643bc5f2a", "single_supported", "healthy"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC1978_maize_diverse (1)-R-Pn-DK-28.JPG", "310f2d0842dc15c5a60d3722c4f2c14de46ffb0cee7fbfeae8cafdf29839f67c", "maize_gray_leaf_spot", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC1978_maize_diverse-R-Pn-DK-28.JPG", "310f2d0842dc15c5a60d3722c4f2c14de46ffb0cee7fbfeae8cafdf29839f67c", "single_supported", "maize_gray_leaf_spot"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC1983_maize_diverse (1)-R-Pn-DK-28.JPG", "8f12094d46c211297fbd01488afd1ed244e8ef727c6a5c4cfac7c8973241c489", "healthy", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC1983_maize_diverse-R-Pn-DK-28.JPG", "8f12094d46c211297fbd01488afd1ed244e8ef727c6a5c4cfac7c8973241c489", "single_supported", "healthy"),
    ("data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC2007_maize_diverse (1)-R-Pn-DK-28.JPG", "96dd6395573e92c02249282e6cefdaa0f0f0cd22d323b02fdae095df6509e10d", "healthy", "data/maize/sources/pretoria-field-20237613-v1/raw/leaf_images/2012_03_DSC2007_maize_diverse-R-Pn-DK-28.JPG", "96dd6395573e92c02249282e6cefdaa0f0f0cd22d323b02fdae095df6509e10d", "single_supported", "healthy"),
)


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
        self.extra, self.field, self.plantwild, self.meta, self.fieldplant = {}, [], [], [], []

    def add(self, name, source, label, split, *, group=None, value=None, member="", archive="",
            license="CC BY 4.0", source_label="", organ="", path=None, crop_box=None):
        path = path or f"data/images/{name}.jpg"
        row = {"path": path, "label": label, "group": group or f"group:{name}", "sha256": sha(name),
               "split": split, "archive": archive, "member": member, "crop_box": "", "source": source,
               "source_label": source_label, "source_split": "", "organ": organ, "license": license,
               "rights_status": "pending_review" if source in {PLANTWILD, FIELDPLANT} else ""}
        if crop_box is not None:
            # A cropped sample selects one author box of the archive member; the store keeps a view of it.
            row["crop_box"] = json.dumps(crop_box)
            self.extra[name] = {"archive": archive, "member": member, "box_views": [
                {"status": "ok", "pixel_xyxy_after_exif": crop_box, "phash": phash(name=f"crop-{name}"), "view_id": name}]}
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

    def fieldplant_photo(self, name, label, split, conclusion, crop_box=CROP_BOX):
        member = f"train/images/{name}.jpg.rf.abc123.jpg"
        source_label = "Corn Healthy" if label == "healthy" else "Corn Gray leaf spot"
        self.add(name, FIELDPLANT, label, split, member=member, archive="data/f.zip", source_label=source_label,
                 organ="leaf", crop_box=crop_box)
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

    def freeze(self, *, split_group=False, aliases=True, false_positives=True, alias_check="True", alias_sha256=None):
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
        records = [{"status": "ok", "phash": self.fingerprints[name], "sha256": sha(name), **self.extra.get(name, {})}
                   for name in self.fingerprints if name not in VILLAGE]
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
        # The frozen proposal tables carry the origin of every row, as the real ones do.
        origin = ("archive", "member", "crop_box", "source")
        quarantined = [{"path": self.paths[name], "sha256": sha(name), "split": "train", "label": label,
                        "reason": CONFLICT, "evidence": "group-merges.csv",
                        **{key: row[key] for row in self.rows if row["sha256"] == sha(name) for key in origin}}
                       for name, label in (("c1", GLS), ("c2", "healthy"))]
        write_csv(proposal / "sources.csv", [{"path": row["path"], "sha256": row["sha256"], "split": row["split"],
                                              "label": row["label"], "group": groups[row["sha256"]],
                                              **{key: row[key] for key in origin}}
                                             for row in self.rows if row["sha256"] not in {sha("c1"), sha("c2")}])
        write_csv(proposal / "group-merges.csv", [{"a_path": self.paths["a1"], "b_path": self.paths["b1"],
                                                   "a_label": "healthy", "b_label": "healthy", "group_after": "near:ab"}])
        write_csv(proposal / "quarantine.csv", quarantined,
                  ["path", "sha256", "split", "label", "reason", "evidence", *origin])
        if false_positives:
            write_csv(proposal / "cross-label-review.csv", [
                {"pair": "1", "a_sample_id": self.paths["fp1"], "b_sample_id": self.paths["fp2"], "decision": "false_positive"}])
        for name, wanted in (("cross-label-review.csv", false_positives), ("alias-detail.csv", aliases)):
            if not wanted and (proposal / name).exists():
                (proposal / name).unlink()
        if aliases:
            write_csv(proposal / "alias-detail.csv", [dict(zip(ALIAS_COLUMNS, [
                self.paths["p_ok"], sha("p_ok"), GLS, "data/images/copy_of_train.jpg", alias_sha256 or sha("p_ok"),
                "single_supported", GLS, self.paths["p_ok"], "0", alias_check, "True", "True", "True", "verified_alias", DISPOSITION]))], ALIAS_COLUMNS)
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
    assert rows["p_ok"]["registered_alias"]["evaluation_path"] == "data/images/copy_of_train.jpg"
    # Without a registry the same copy holds the training row like any other protected hit, and so
    # does a registry row that fails one of the four checks.
    for build_arguments in (world.freeze(aliases=False), world.freeze(alias_check="False")):
        run(build_arguments, "--force")
        rows = manifest(world)
        assert rows["p_ok"]["usage"] == "reference" and rows["p_ok"]["trainable"] is False
        assert "near_duplicate_or_same_group_as_protected_image" in codes(rows["p_ok"])
        assert rows["p_ok"]["registered_alias"] == "unknown"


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
    assert len(formal) == 10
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


def alias_world(world, name, rows=ALIAS_ROWS, changes=None):
    """A proposal directory holding the given alias registry rows, frozen like the real one."""
    proposal = world.root / name
    table = [dict(zip(ALIAS_COLUMNS, [*row, *row[:1], "0", "True", "True", "True", "True", "verified_alias", DISPOSITION]))
             for row in rows]
    for index, (column, value) in (changes or {}).items():
        table[index][column] = value
    write_csv(proposal / "alias-detail.csv", table, ALIAS_COLUMNS)
    (proposal / "sources.csv").write_text("path,sha256,split,label,group" + chr(10), encoding="utf-8")
    write_json(proposal / "FROZEN.json", {
        "parent_manifest": "parent/manifest.csv", "parent_manifest_sha256": sha("parent"),
        "output_sha256": {name: build.file_digest(proposal / name) for name in ("sources.csv", "alias-detail.csv")}})
    return build.load_proposal(proposal)


def test_real_alias_registry_of_proposal_v2_restores_only_rows_that_pass_every_check(world):
    samples = [{"sha256": row[1], "path": row[0], "label": row[2], "sample_id": f"row-{n}"}
               for n, row in enumerate(ALIAS_ROWS)]
    proposal = alias_world(world, "as-recorded")
    registry = build.registered_aliases(proposal, samples)
    # All fifteen registered originals are byte copies under another name in the evaluation list.
    assert len(ALIAS_ROWS) == 15 and set(registry) == {sample["sha256"] for sample in samples}
    assert all(entry["evaluation_path"] != samples[index]["path"] and entry["evaluation_sha256"] == samples[index]["sha256"]
               for index, entry in enumerate(registry.values()))
    # Each entry is bound to the training row it restores.
    assert all(entry["training_sample_id"] == sample["sample_id"] and entry["training_path"] == sample["path"]
               for sample, entry in zip(samples, registry.values()))
    assert sorted(sample["label"] for sample in samples) == ["healthy"] * 5 + [GLS] * 10
    # A failed check or another category leaves the training file out, one row at a time.
    registry = build.registered_aliases(alias_world(world, "changed", changes={
        0: ("declared_group_has_no_protected_list_hit", "False"), 1: ("category", "diagnostic_overlap_held")}), samples)
    assert set(registry) == {sample["sha256"] for sample in samples[2:]}
    with pytest.raises(build.BuildError, match="outside the source table"):
        build.registered_aliases(proposal, samples[1:])


def test_formal_output_carries_a_freeze_record_that_never_allows_training(world):
    arguments = world.freeze()
    assert run(arguments) == 0
    folder = world.root / FORMAL
    freeze = load(world, "freeze.json")
    assert freeze["frozen"] is True and freeze["version"] == VERSION
    assert freeze["training_allowed"] is False and freeze["method_approval"] is None
    # Every file of the dataset directory except the record itself is covered, and the hashes hold.
    assert set(freeze["files_sha256"]) == {path.name for path in folder.iterdir()} - {"freeze.json"}
    assert all(build.file_digest(folder / name) == value for name, value in freeze["files_sha256"].items())
    splits, provenance = load(world, "splits.json"), load(world, "provenance.json")
    assert splits["training_allowed"] is False and splits["training_admission"] is False
    assert provenance["training_admission"] is False
    # There is no command-line switch that would allow training.
    with pytest.raises(SystemExit):
        run(arguments, "--training-allowed")
    # A diagnostic copy is not a frozen dataset.
    assert run(arguments, "--allow-invalid") == 0
    assert not (world.root / DIAGNOSTIC / "freeze.json").exists()


def add_fingerprint(path, record):
    write_jsonl(path, [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] + [record])


def test_registered_alias_does_not_exempt_another_hit_of_the_same_training_row(world):
    arguments = world.freeze()
    # The registered copy of the training original p_ok, and a second evaluation image one bit away
    # from p_ok that the registry does not name.
    write_csv(world.root / "evaluation.csv", read_csv(world.root / "evaluation.csv") + [
        {"path": "data/images/near_copy_of_train.jpg", "evaluation_role": "multi_label", "pixel_sha256": "f",
         "duplicate_of": "", "capture_datetime": ""}])
    add_fingerprint(world.root / "protected.jsonl", {
        "status": "ok", "phash": phash(int(world.fingerprints["p_ok"][0], 16) ^ 1), "sha256": sha("near_copy"),
        "key": "path:data/images/near_copy_of_train.jpg"})
    assert run(arguments) == 0
    rows, rescan = manifest(world), load(world, "rescan.json")
    exposed = "registered_alias_in_external_evaluation"
    # The registered copy is an exposure of the training row ...
    assert [flag["protected_path"] for flag in rows["p_ok"]["exposure_flags"] if flag["flag"] == exposed] == [
        "data/images/copy_of_train.jpg"]
    # ... and the other image holds the row like any other protected hit.
    assert rows["p_ok"]["usage"] == "reference" and rows["p_ok"]["trainable"] is False
    assert "near_duplicate_or_same_group_as_protected_image" in codes(rows["p_ok"])
    assert rows["p_ok"]["trainable_checks"]["not_near_protected_image"] is False
    assert [(entry["kind"], [hit["protected_path"] for hit in entry["hits"]])
            for entry in rescan["protection_holds"] if entry["train"] == rows["p_ok"]["sample_id"]] == [
        ("direct", ["data/images/near_copy_of_train.jpg"])]
    assert rescan["checks"]["registered_alias_hits_in_external_evaluation_lists"] == 0
    # A registry row is the alias pair only as long as the evaluation image has the registered SHA256.
    assert run(world.freeze(alias_sha256=sha("another_file")), "--force") == 0
    rows = manifest(world)
    assert rows["p_ok"]["usage"] == "reference" and rows["p_ok"]["trainable"] is False
    assert "near_duplicate_or_same_group_as_protected_image" in codes(rows["p_ok"])


def test_registered_alias_hit_needs_the_row_the_registered_path_and_the_actual_hash():
    registered = {"training_sample_id": "row-1", "training_path": "data/train.jpg", "training_sha256": "a" * 64,
                  "evaluation_path": "data/eval.jpg", "evaluation_sha256": "b" * 64}
    sample = {"sample_id": "row-1", "path": "data/train.jpg", "sha256": "a" * 64, "registered_alias": registered}
    hit = {"path": "data/eval.jpg", "sha256": "b" * 64}
    assert build.registered_alias_hit(sample, hit)
    assert not build.registered_alias_hit(sample, {"path": "data/eval-near.jpg", "sha256": "b" * 64})
    assert not build.registered_alias_hit(sample, {"path": "data/eval.jpg", "sha256": "c" * 64})
    assert not build.registered_alias_hit(sample, {"path": "data/eval.jpg", "sha256": ""})
    assert not build.registered_alias_hit({**sample, "sample_id": "row-2"}, hit)
    assert not build.registered_alias_hit({**sample, "sha256": "d" * 64}, hit)
    assert not build.registered_alias_hit({**sample, "registered_alias": None}, hit)


def test_crop_box_is_bound_to_the_frozen_source_and_needs_its_own_fingerprint_view(world):
    arguments = world.freeze()
    assert run(arguments) == 0
    built = (world.root / FORMAL / "manifest.jsonl").read_bytes()
    assert manifest(world)["fp_ok"]["usage"] == "train"  # the frozen box, with a stored view of it
    # The source table now selects another box of the same member. The owner confirmed, and the
    # proposal froze, the original box; no fingerprint of the new one exists.
    sources = read_csv(world.root / "sources.csv")
    next(row for row in sources if row["path"] == world.paths["fp_ok"])["crop_box"] = "[0,0,1,1]"
    write_csv(world.root / "sources.csv", sources)
    with pytest.raises(build.BuildError, match="another crop_box"):
        run(arguments, "--force")
    assert (world.root / FORMAL / "manifest.jsonl").read_bytes() == built
    # The same holds for the archive member the frozen record names.
    frozen = read_csv(world.root / "proposal/sources.csv")
    next(row for row in frozen if row["path"] == world.paths["fp_ok"])["member"] = "train/images/another.jpg"
    write_csv(world.root / "proposal/sources.csv", frozen)
    world.refreeze()
    with pytest.raises(build.BuildError, match="another member"):
        run(arguments, "--force")
    assert (world.root / FORMAL / "manifest.jsonl").read_bytes() == built
    # A box that was frozen with its row but has no fingerprint view of its own cannot pass on the
    # fingerprint of the whole image.
    del world.extra["fp_ok"]
    assert run(world.freeze(), "--force") == 0
    row = manifest(world)["fp_ok"]
    assert row["crop_box"] == json.dumps(CROP_BOX)
    assert row["usage"] == "reference" and row["trainable"] is False and row["status"] == "quarantine"
    assert CROP_MISSING in codes(row) and row["trainable_checks"]["not_near_protected_image"] is False


def test_a_kept_row_needs_review_evidence_that_carries_the_decision(world):
    # The recorded decision stays as it was; only the votes behind it are missing.
    world.plantwild_photo("pw_one_vote", NBL, "train", "保留", ("northern_blight", None, None))
    world.plantwild_photo("pw_no_vote", NBL, "train", "保留", ("", "", ""))
    world.plantwild_photo("pw_unsure_only", NBL, "train", "保留", ("unsure", "unsure", None))
    world.field_photo("p_no_vote", GLS, "train", "accepted_proxy", [])
    world.field_photo("p_unsure_only", GLS, "train", "accepted_proxy", ["unsure", "unsure"])
    run(world.freeze())
    rows = manifest(world)
    for name in ("pw_one_vote", "pw_no_vote", "pw_unsure_only", "p_no_vote", "p_unsure_only"):
        assert rows[name]["usage"] == "reference" and rows[name]["trainable"] is False, name
        assert rows[name]["status"] == "review" and "review_evidence_insufficient" in codes(rows[name]), name
        assert rows[name]["trainable_checks"]["review_evidence_sufficient"] is False, name
    # A round without a verdict is no judgement, not an abstention.
    assert rows["pw_no_vote"]["votes"] == [] and rows["pw_no_vote"]["votes_abstain"] == 0
    assert rows["pw_keep"]["usage"] == "train"  # one support and one explicit abstention
    assert rows["m_one"]["usage"] == "train"  # the staged field review: one supporting round carries a photo


# ---------------------------------------------------------------- 正式训练准入（与训练入口的往返）
def admission_world(world):
    """A formal build whose train and dev rows share one label set, ready for the training entry."""
    world.field_photo("n_dev", NBL, "val", "accepted_proxy", ["northern_blight"])
    world.field_photo("g_dev", GLS, "val", "accepted_proxy", ["gray_leaf_spot"])
    world.field_photo("h_dev", "healthy", "val", "accepted_proxy", ["healthy"])
    return world.freeze()


def entry_config(world):
    config = json.loads((build.ROOT / "configs/experiments/maize-c0-clean-baseline.json").read_text(encoding="utf-8"))
    config.update(label_file="labels.json", labels=[NBL, GLS, "healthy"], data_root=".", line="research")
    config["dataset"] = {"task": "disease", "crop": "maize", "version": VERSION, "path": FORMAL}
    (world.root / "weights.pth").write_bytes(b"initialization")
    config["pretrained"] = {**config["pretrained"], "path": "weights.pth",
                            "sha256": build.file_digest(world.root / "weights.pth")}
    config["train"].update(input_size=64, batch_size=2, accumulation_steps=2, device="cpu", epochs=1, fallbacks=[])
    config["report"]["recall_label"] = NBL
    write_json(world.root / "configs/experiments/entry.json", config)
    return "configs/experiments/entry.json"


def test_signed_admission_of_a_built_version_reaches_the_training_entry(world, monkeypatch):
    from ml.agrivision_ml import controlled_experiment as experiments, dataset_admission as admissions
    from ml.agrivision_ml.source_rights import SOURCE_MAPPING, MAPPING_SCHEMA
    from ml.agrivision_ml.source_rights import original_sample
    from admission_source_fixtures import bind_fixture_sources

    monkeypatch.setenv("AGRIVISION_REVIEWER_IDS", "maize-manifest-test-reviewer")
    arguments = admission_world(world)
    assert run(arguments) == 0
    root = world.root
    # Training admission rests on usage-verified source rights: give every source of the built manifest a record
    # that allows each use for research, with a complete evidence reference.
    use = {"value": "allowed", "scope": "research_only", "evidence_path": "rights.json", "clause_location": "clause 1",
           "rights_holder": "fixture", "conditions": "research", "evidence_date": "2026-12-22", "note": ""}
    write_json(root / "rights.json", {"licence": "fixture"})
    use["evidence_sha256"] = {"rights.json": build.file_digest(root / "rights.json")}
    (root / "data/catalog").mkdir(parents=True, exist_ok=True)
    sources = [
        {"dataset_id": source, "allowed_uses": {name: use for name in (
            "local_analysis", "training", "distribution", "deployment")}}
        for source in sorted({row["source_version"] for row in manifest(world).values() if row["usage"] in ("train", "dev")})]
    # The entry hashes the modules it executes; point them at a copy of the package inside this repository.
    shutil.copytree(build.ROOT / "ml/agrivision_ml", root / "ml/agrivision_ml", ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(experiments, "executed_sources", lambda: {name: (root / name).resolve() for name in experiments.CODE})
    (root / "artifacts/experiments").mkdir(parents=True)
    with zipfile.ZipFile(root / "artifacts/history.zip", "w"):
        pass
    for name in ("data/p.zip", "data/f.zip"):  # archive members the manifest rows name
        with zipfile.ZipFile(root / name, "w"):
            pass
    records = list(manifest(world).values())
    for row in records:
        if row["archive"] not in ("", "unknown"):
            row["archive_sha256"] = build.file_digest(root / row["archive"])
        if row.get("parent_image_id") not in (None, "", "unknown", row["sha256"]):
            # Legacy parent tokens alone do not identify original bytes. This temporary test
            # supplies an explicitly distinct synthetic parent and a fixed reviewed inventory.
            with pytest.raises(ValueError, match="distinct parent"):
                original_sample({**row, "source": row["source_version"]})
            row["source_path"] = row["path"]
            row["source_sha256"] = sha("synthetic-original-" + row["sample_id"])
    write_jsonl(root / FORMAL / "manifest.jsonl", records)
    provenance = load(world, "provenance.json")
    provenance["source_root"] = ""  # explicit repository root, not a guessed working-image root
    write_json(root / FORMAL / "provenance.json", provenance)
    frozen = load(world, "freeze.json")
    frozen["files_sha256"]["manifest.jsonl"] = build.file_digest(root / FORMAL / "manifest.jsonl")
    frozen["files_sha256"]["provenance.json"] = build.file_digest(root / FORMAL / "provenance.json")
    write_json(root / FORMAL / "freeze.json", frozen)
    samples = [original_sample({**row, "source": row["source_version"], "source_root": ""}) for row in records if row["usage"] in ("train", "dev")]
    entries = bind_fixture_sources(root, sources, samples, {"path": "rights.json", "sha256": build.file_digest(root / "rights.json")})
    write_jsonl(root / "data/catalog/sources.jsonl", sources)
    write_json(root / SOURCE_MAPPING, {"schema": MAPPING_SCHEMA, "version": "fixture-v1", "entries": entries})
    config = entry_config(world)
    folder = root / FORMAL
    freeze = (folder / "freeze.json").read_bytes()
    assert build.ADMISSION_RECORD == admissions.ADMISSION_RECORD == "admission.jsonl"
    assert not (folder / build.ADMISSION_RECORD).exists()

    # 1. The frozen candidate: the read-only check reports the class draws and refuses to execute.
    plan = experiments.run(root / config, root / "artifacts/experiments/disease_classification/maize/run-0", root=root)
    assert plan["train_images"] == 9 and plan["admission"]["admitted"] is False
    assert set(plan["class_draws"]) == {NBL, GLS, "healthy"}
    with pytest.raises(experiments.ExperimentRejected, match="清单未获准训练：.*没有训练准入记录"):
        experiments.run(root / config, root / "artifacts/experiments/disease_classification/maize/run-0", root=root, execute=True)

    # 2. Export, sign by an accepted reviewer, append the record: nothing frozen is rewritten.
    document = admissions.export([root / config], root=root)
    exported, receipt = root / "export.json", root / "receipt.json"
    write_json(exported, document)
    write_json(receipt, {"decision": "approved", "reviewer": "maize-manifest-test-reviewer", "conditions_satisfied": True,
                         "identity": document["identity"]})
    record = admissions.sign(exported, receipt, root=root)
    assert (folder / "freeze.json").read_bytes() == freeze
    assert load(world, "provenance.json")["training_admission"] is False
    assert load(world, "splits.json")["training_allowed"] is False
    assert json.loads((folder / build.ADMISSION_RECORD).read_text(encoding="utf-8")) == record
    assert record["export"]["dataset"]["version"] == VERSION
    assert set(record["export"]["dataset"]["content_sha256"]) == {path.name for path in folder.iterdir()} - {build.ADMISSION_RECORD}
    plan = experiments.run(root / config, root / "artifacts/experiments/disease_classification/maize/run-0", root=root)
    assert plan["admission"] == {**plan["admission"], "admitted": True, "record": 1}

    # 3. Execution reaches the shared trainer with the admitted manifest.
    reached = []

    def train_attempts(checked, output, attempts):
        reached.append(checked["verified"]["path"])
        attempts.append({"attempt": 1, "bundle": "attempt-1", "input_size": 64, "batch_size": 2,
                         "accumulation_steps": 2, "outcome": "trained"})
        (output / "attempt-1").mkdir()
        (output / "attempt-1/training.json").write_text("[]", encoding="utf-8")
        (output / "attempt-1/validation-predictions.json").write_text("{}", encoding="utf-8")
        (output / "attempt-1/metadata.json").write_text("{}", encoding="utf-8")
        return {"validation": {}}

    monkeypatch.setattr(experiments, "train_attempts", train_attempts)
    monkeypatch.setattr(experiments, "measure_latency", lambda *_args: None)
    monkeypatch.setattr(experiments, "build_report", lambda *_args, **keywords: keywords)
    experiments.run(root / config, root / "artifacts/experiments/disease_classification/maize/run-1", root=root, execute=True)
    assert reached == [folder]

    # 4. A version with signed records is not rebuilt: neither from other inputs with --force nor through --force
    #    with the same inputs; a new version is signed instead.
    with pytest.raises(build.BuildError, match="admission records"):
        run(arguments, "--force")
    world.field[0]["why"] = "改过的结论"
    write_json(world.root / "field.json", world.field)
    with pytest.raises(build.BuildError, match="admission records"):
        run(arguments, "--force")
    assert (folder / "freeze.json").read_bytes() == freeze
    assert len((folder / build.ADMISSION_RECORD).read_text(encoding="utf-8").splitlines()) == 1
    # 5. Changed content is refused by the read-only check even though a record exists.
    with (folder / "manifest.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"usage": "reference", "path": "images/extra.png", "sample_id": "extra"}) + "\n")
    with pytest.raises(PermissionError, match="哈希不一致"):
        experiments.run(root / config, root / "artifacts/experiments/disease_classification/maize/run-0", root=root)
