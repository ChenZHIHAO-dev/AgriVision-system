import json
from pathlib import Path
import shutil

import pytest

from scripts import build_clean_manifest as generic
from scripts import build_maize_clean_manifest as maize
from scripts.clean_manifest import builder, rights
from scripts.compare_clean_manifests import compare

# ``maize_world`` is the fixture of the maize tests: every recorded input of a small maize build.
from test_maize_clean_manifest import (  # noqa: F401
    LABELS, formal_files, load, manifest, phash, read_csv, sha, train_names, write_csv, write_json, write_jsonl, world as maize_world,
)

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs/datasets/clean-manifest"
VERSION, NEXT = "v20261222-01", "v20261222-02"
FORMAL = f"data/datasets/disease/maize/{VERSION}"
DIAGNOSTIC = f"{builder.DIAGNOSTIC_FOLDER}/maize"
VERSION_FILES = ["manifest.jsonl", "splits.json", "stats.json", "provenance.json", "rescan.json",
                 "evaluation-list-map.jsonl", "fingerprint-gap.jsonl"]
CATALOG = {"pretoria-field-20237613-v1": "pretoria_field_20237613_v1", "mendeley-w56xxnykcc-v1": "mendeley_w56xxnykcc_v1",
           "plantwild_v1": "plantwild_v1_v2", "fieldplant-rf-v11": "fieldplant_rf_v11",
           "plantvillage-maize-color": "plantvillage_maize_color", "leafnet2-main": "leafnet2_0"}
WHEAT_CATALOG = {"henan-yuanyang-15621359": "zenodo_15621359_henan_yuanyang_wheat", "mswdd2022": "mswdd2022",
                 "jic-7307816": "zenodo_7307816_jic_wheat"}
EVIDENCE = "licenses/source-record.md"
TRAINED = {"p_ok", "m_one", "a1", "a2", "b1", "fp_ok", "pw_keep", "fp1", "fp2"}
# Under the usage-rights rule the license text of the source table decides nothing: a row the
# old rule refused for its license text is trainable once the catalog allows the source.
TRAINED_BY_RIGHTS = TRAINED | {"bad_license"}


def allowed(scope="unrestricted", **changes):
    """A complete record of an allowed use."""
    return {"value": "allowed", "scope": scope, "evidence_file": EVIDENCE, "clause_location": "section 3",
            "rights_holder": "the authors", "conditions": "attribution", "evidence_date": "2026-12-22", **changes}


def grant(**uses) -> dict:
    """The allowed_uses of a source that allows local analysis and the named uses."""
    return {"local_analysis": allowed(), **{use: allowed(scope) for use, scope in uses.items()}}


def write_catalog(world, uses, ids=CATALOG):
    """A catalog with one row per source; ``uses`` names the allowed_uses of a source-table source id."""
    write_jsonl((world if isinstance(world, Path) else world.root) / "catalog.jsonl", [
        {"dataset_id": catalog_id, "title": catalog_id,
         **({"allowed_uses": {key: value for key, value in uses[source].items() if key not in rights.PURPOSE_KEYS.values()},
             **{key: value for key, value in uses[source].items() if key in rights.PURPOSE_KEYS.values()}}
            if source in uses else {})}
        for source, catalog_id in ids.items()])


def configure(world, crop="maize", **overrides):
    """The repository configuration of a crop, with every input placed in the test root."""
    config = json.loads((CONFIGS / f"{crop}.json").read_text(encoding="utf-8"))
    root = world if isinstance(world, Path) else world.root
    if crop == "maize":
        config["rights_hold"] = overrides.get("rights_hold", {})  # the hold of the repository configuration is tested on its own
        config.update(labels="labels.json", catalog="catalog.jsonl", proposal="proposal",
                      source_table={"path": "sources.csv"},
                      protected={"sealed_test": {"list": "sealed.csv", "root": "data/maize/prepared/images"},
                                 "evaluation": ["evaluation.csv"], "legacy_validation": ["legacy.csv"]},
                      fingerprints=["fingerprints.jsonl", "protected.jsonl"])
        config["reviews"]["field"].update(record="field.json")
        config["reviews"]["plantwild"].update(record="plantwild.json", member_index="meta.json")
        config["reviews"]["fieldplant"]["record"] = "fieldplant.csv"
    config.update(overrides)
    write_json(root / "config.json", config)
    return ["--config", str(root / "config.json"), "--root", str(root), "--labels", str(root / "labels.json")]


def run(arguments, *extra):
    return generic.main([*arguments, *extra])


def codes(row):
    return {entry["code"] for entry in row["status_reasons"]}


def report_of(captured):
    """The availability report a run prints before anything else."""
    return json.JSONDecoder().raw_decode(captured.out)[0]["availability"]


@pytest.fixture
def world(maize_world):
    maize_world.freeze()
    world = maize_world
    (world.root / EVIDENCE).parent.mkdir(parents=True)
    (world.root / EVIDENCE).write_text("# licence record\n", encoding="utf-8")
    write_catalog(world, {})
    return world


# ---------------------------------------------------------------- 玉米：与玉米脚本等价
def test_maize_configuration_under_the_old_rule_rebuilds_what_the_maize_script_writes(world):
    assert maize.main(world.arguments()) == 0
    arguments = configure(world)
    assert run(arguments, "--allow-invalid", "--rights-rule", "legacy", "--version", VERSION) == 0
    result = compare(world.root / FORMAL, world.root / DIAGNOSTIC / VERSION)
    # Every row, the judged split lists, every count, the rescan and the evaluation map agree.
    assert result["identical"] is True and result["rows"] == {"reference": 33, "candidate": 33, "identical": 33}
    assert sorted(path.name for path in (world.root / DIAGNOSTIC / VERSION).iterdir()) == sorted(
        VERSION_FILES + ["reviews.jsonl", "quarantine.jsonl"])
    # The rule of the earlier versions builds no new one.
    with pytest.raises(generic.BuildError, match="legacy rights rule"):
        run(arguments, "--rights-rule", "legacy", "--version", NEXT)
    assert not (world.root / f"data/datasets/disease/maize/{NEXT}").exists()


def test_report_reads_a_crop_and_writes_nothing(world, capsys):
    for crop in ("maize", "wheat"):
        config = json.loads((CONFIGS / f"{crop}.json").read_text(encoding="utf-8"))
        assert config["crop"] == crop and config["rights_rule"] == rights.RIGHTS_RULE
    assert run(configure(world), "--report-only") == 0
    found = report_of(capsys.readouterr())
    assert found["rows"] == 33 and found["rows_by_source"]["leafnet2-main"] == 2
    assert found["rows_by_label"]["maize_gray_leaf_spot"] == 8 and found["status_counts"]["excluded"] == 3
    # The catalog records no allowed_uses: nothing is trainable on either line and every training-side row says why.
    assert found["trainable_rows"] == {"research": 0, "production_candidate": 0}
    # Ten rows pass their review and every other condition; the unset rights are what keeps them from training.
    assert found["review_accepted_training_side_rows"] == 17 and found["review_accepted_rows_blocked_by_usage_right"] == {
        "research": 10, "production_candidate": 10}
    assert found["reason_codes"][rights.PENDING_CODE] == found["rows_by_split"]["train"]  # the training side only
    assert not (world.root / "docs").exists() and formal_files(world) == {}


# ---------------------------------------------------------------- 使用权
def test_an_allowed_source_trains_the_rows_the_review_accepted(world):
    write_catalog(world, {source: grant(training="unrestricted", deployment="unrestricted") for source in CATALOG})
    arguments = configure(world)
    assert run(arguments, "--version", VERSION) == 0
    rows = manifest(world)
    assert train_names(rows) == TRAINED_BY_RIGHTS and all(row["trainable"] == (row["usage"] == "train") for row in rows.values())
    assert all(rights.PENDING_CODE not in codes(rows[name]) and rights.REFUSED_CODE not in codes(rows[name]) for name in TRAINED_BY_RIGHTS)
    # The one row of a source the configuration does not name has no rights record and no review rule.
    assert rights.PENDING_CODE in codes(rows["w1"]) and rows["w1"]["status"] == "pending"
    provenance = load(world, "provenance.json")
    assert provenance["rights_rule"]["version"] == rights.RIGHTS_RULE == "allowed-uses-v1"
    assert provenance["rights_rule"]["purpose"] == "research" and provenance["rights_rule"]["sources"]["pretoria-field-20237613-v1"][
        "training"]["value"] == "allowed"
    assert load(world, "stats.json")["usage_rights"] == {
        "rule": rights.RIGHTS_RULE, "purpose": "research", "trainable_rows": {"research": 10, "production_candidate": 10},
        "trainable_rows_by_label": {line: {"healthy": 8, "maize_gray_leaf_spot": 1, "maize_northern_blight": 1,
                                          "maize_common_rust": 0} for line in rights.PURPOSE_SCOPES},
        "rows_by_training_use": {"allowed": 30, "unknown": 3}}
    # freeze.json covers every file of the version; the build never admits training.
    freeze = load(world, "freeze.json")
    assert freeze["training_allowed"] is False and set(freeze["files_sha256"]) == set(VERSION_FILES)


def test_refused_and_unset_rights_keep_their_rows_out_of_training(world, capsys):
    write_catalog(world, {
        "pretoria-field-20237613-v1": grant(training="production") | {"training": allowed("production", value="not_allowed")},
        "mendeley-w56xxnykcc-v1": grant(training="production") | {"training": allowed("production", value="unknown")}})
    assert run(configure(world), "--version", VERSION) == 0
    rows = manifest(world)
    # A refused right excludes the training-side rows; the validation row keeps its review status and use.
    pretoria = [row for row in rows.values() if row["source_version"] == "pretoria-field-20237613-v1"]
    assert {row["status"] for row in pretoria if row["split"] == "train"} == {"excluded"}
    assert all(row["trainable_checks"]["license_allows"] is False for row in pretoria)
    assert all(rights.REFUSED_CODE in codes(row) for row in pretoria if row["split"] == "train")
    assert rows["p_dev"]["status"] == "accepted_proxy" and rows["p_dev"]["usage"] == "dev"
    assert rights.REFUSED_CODE not in codes(rows["p_dev"])
    # An unset right waits as pending; the recorded review conclusion itself is not changed.
    mendeley = rows["m_one"]
    assert rights.PENDING_CODE in codes(mendeley) and mendeley["status"] == "pending" and mendeley["usage"] == "reference"
    assert mendeley["decision_basis"] == "blind_label_hidden_vote" and mendeley["votes_support"] == 1
    assert train_names(rows) == set()
    assert "source_license_unresolved" in codes(rows["l1"])  # the wholesale exclusion of the configuration stands
    # The existing rights_status of the source table is copied and never read as a permission.
    assert rows["pw_keep"]["rights_status"] == "pending_review" and rights.PENDING_CODE in codes(rows["pw_keep"])


@pytest.mark.parametrize("item, problem", [
    (None, rights.MISSING_USE),
    ({"value": "permitted", "scope": "production"}, rights.INVALID_VALUE),
    ({"value": "allowed"}, rights.INVALID_SCOPE),
    ({"value": "allowed", "scope": "worldwide"}, rights.INVALID_SCOPE),
    ({"value": "allowed", "scope": "production"}, rights.MISSING_EVIDENCE),
    ({"value": "allowed", "scope": "production", "evidence_file": "licenses/missing.md"}, "file not found"),
    ({"value": "allowed", "scope": "production", "evidence_file": EVIDENCE, "clause_location": " "}, "clause_location"),
])
def test_an_allowed_use_without_complete_evidence_is_unknown(world, item, problem):
    row = {"dataset_id": "d", "allowed_uses": {"local_analysis": allowed(), "training": item}}
    verdict = rights.source_rights(row, world.root)["training"]
    assert verdict["value"] == "unknown" and problem in verdict["problem"]
    assert rights.training_reason(rights.source_rights(row, world.root), "research")["code"] == rights.PENDING_CODE


def test_a_use_recorded_as_unknown_or_refused_is_kept_as_recorded(world):
    row = {"dataset_id": "d", "scope": "production", "allowed_uses": {
        "local_analysis": allowed(),
        "training": {"value": "unknown", "evidence": [EVIDENCE]},
        "distribution": {"value": "not_allowed", "evidence": [EVIDENCE], "note": "no derivative works"}}}
    verdicts = rights.source_rights(row, world.root)
    # Unknown and refused values are preserved without inferring permission from their attachments.
    assert verdicts["local_analysis"]["value"] == "allowed" and verdicts["training"]["value"] == "unknown"
    assert verdicts["distribution"]["value"] == "not_allowed" and verdicts["distribution"]["problem"] is None
    assert verdicts["distribution"]["evidence"]["note"] == "no derivative works"
    assert not rights.allows_training(verdicts, "research")
    assert rights.training_reason(verdicts, "research")["code"] == rights.PENDING_CODE
    assert rights.training_reason(verdicts, "research")["status"] == "pending"
    refused = rights.source_rights({**row, "allowed_uses": {"local_analysis": allowed(), "training": {"value": "not_allowed"}}}, world.root)
    assert rights.training_reason(refused, "research")["code"] == rights.REFUSED_CODE
    assert rights.training_reason(refused, "research")["status"] == "excluded"


def test_a_catalog_row_that_refuses_local_analysis_and_grants_another_use_stops_the_build(world):
    write_catalog(world, {"mendeley-w56xxnykcc-v1": {
        "local_analysis": {"value": "not_allowed"}, "training": allowed("production"), "evaluation": allowed("production")}})
    with pytest.raises(generic.BuildError, match="contradicts itself.*evaluation, training is allowed"):
        run(configure(world), "--report-only")
    assert formal_files(world) == {}
    # The rows of sources a build does not read are not judged.
    write_catalog(world, {"leafnet2-main": {"local_analysis": {"value": "unknown"}, "distribution": allowed("production")}})
    assert run(configure(world), "--report-only") == 0


def test_each_admission_line_counts_the_rows_its_scope_covers(world, capsys):
    write_catalog(world, {
        "pretoria-field-20237613-v1": grant(training="research_only"),
        "mendeley-w56xxnykcc-v1": grant(training="production") | {"production_use": "not_allowed"},
        "fieldplant-rf-v11": grant(training="production"), "plantwild_v1": grant(training="unrestricted")})
    arguments = configure(world)
    assert run(arguments, "--version", VERSION) == 0
    found = report_of(capsys.readouterr())
    # Research is covered by every scope, a release candidate by production or unrestricted only, and a
    # line refused for the whole source is closed even where training is allowed.
    assert found["trainable_rows"] == {"research": 10, "production_candidate": 2}
    assert found["trainable_rows_by_label_source"]["production_candidate"] == {
        "healthy": {"fieldplant-rf-v11": 1},
        "maize_northern_blight": {"plantwild_v1": 1}}
    assert found["review_accepted_rows_blocked_by_usage_right"] == {"research": 0, "production_candidate": 8}
    assert load(world, "stats.json")["usage_rights"]["trainable_rows"] == {"research": 10, "production_candidate": 2}
    assert train_names(manifest(world)) == TRAINED_BY_RIGHTS
    assert run(arguments, "--version", NEXT, "--purpose", "production_candidate") == 0
    rows = manifest(world, f"data/datasets/disease/maize/{NEXT}")
    assert train_names(rows) == {"fp_ok", "pw_keep"} and load(world, "provenance.json", f"data/datasets/disease/maize/{NEXT}")[
        "rights_rule"]["purpose"] == "production_candidate"
    assert rights.REFUSED_CODE in codes(rows["p_ok"])
    assert rows["p_ok"]["status"] == "excluded" and rights.REFUSED_CODE in codes(rows["m_one"])


def test_a_source_held_by_the_configuration_waits_until_the_hold_is_lifted(world, capsys):
    write_catalog(world, {"fieldplant-rf-v11": grant(training="production")})
    arguments = configure(world, rights_hold={"fieldplant-rf-v11": {"reason": "the project page is not checked", "evidence": "record.md"}})
    assert run(arguments, "--version", VERSION) == 0
    rows = manifest(world)
    assert "fp_ok" not in train_names(rows) and rights.PENDING_CODE in codes(rows["fp_ok"])
    assert load(world, "provenance.json")["rights_rule"]["sources"]["fieldplant-rf-v11"]["held"]["reason"] == "the project page is not checked"
    assert run(configure(world), "--version", NEXT) == 0
    assert "fp_ok" in train_names(manifest(world, f"data/datasets/disease/maize/{NEXT}"))


# ---------------------------------------------------------------- 哈希、位置与已签发的版本
def test_tracked_text_inputs_hash_the_same_with_lf_and_crlf_line_ends(world):
    arguments = configure(world)
    table = json.dumps({"crop": "maize", "labels": LABELS}, ensure_ascii=False, indent=1)
    for line_end, version in (("\n", VERSION), ("\r\n", NEXT)):
        (world.root / "labels.json").write_bytes(table.replace("\n", line_end).encode("utf-8"))
        assert run(arguments, "--version", version) == 0
    assert (world.root / "labels.json").read_bytes().count(b"\r\n") > 0
    left, right = [next(pin for pin in load(world, "provenance.json", folder)["inputs"] if pin["role"] == "class_table")
                   for folder in (FORMAL, f"data/datasets/disease/maize/{NEXT}")]
    assert left["lf_content_sha256"] == right["lf_content_sha256"]
    assert left["sha256"] != right["sha256"] == maize.file_digest(world.root / "labels.json")
    assert load(world, "provenance.json")["identity"] != load(world, "provenance.json", f"data/datasets/disease/maize/{NEXT}")["identity"]
    assert {row["label_mapping_version"] for row in manifest(world).values()} == {
        row["label_mapping_version"] for row in manifest(world, f"data/datasets/disease/maize/{NEXT}").values()}
    # The rows differ only in the review file each version names.
    def without_review_ref(folder):
        return [{k: v for k, v in row.items() if k != "review_ref"} for row in manifest(world, folder).values()]
    assert without_review_ref(FORMAL) == without_review_ref(f"data/datasets/disease/maize/{NEXT}")
    # Other inputs keep the hash of their actual bytes.
    provenance = load(world, "provenance.json")
    assert next(pin for pin in provenance["inputs"] if pin["role"] == "source_table")["sha256"] == maize.file_digest(world.root / "sources.csv")


def test_a_signed_version_is_never_rebuilt(world):
    arguments = configure(world)
    assert run(arguments, "--version", VERSION) == 0
    folder = world.root / FORMAL
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    (folder / "admission.jsonl").write_text('{"schema": "agrivision-training-admission-record/1"}\n', encoding="utf-8")
    # Neither from other inputs with --force, nor with --force on the same inputs.
    world.field[0]["why"] = "改过的结论"
    write_json(world.root / "field.json", world.field)
    with pytest.raises(generic.BuildError, match="admission records"):
        run(arguments, "--force", "--version", VERSION)
    world.field[0]["why"] = "第一轮盲审与来源标签一致"
    write_json(world.root / "field.json", world.field)
    with pytest.raises(generic.BuildError, match="admission records"):
        run(arguments, "--force", "--version", VERSION)
    with pytest.raises(generic.BuildError, match="admission records"):
        run(arguments, "--force", "--purpose", "production_candidate", "--version", VERSION)
    assert {path.name: path.read_bytes() for path in folder.iterdir() if path.name != "admission.jsonl"} == before
    assert len((folder / "admission.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    # A new version is built instead.
    assert run(arguments, "--version", NEXT) == 0 and not (world.root / f"data/datasets/disease/maize/{NEXT}/admission.jsonl").exists()


def test_a_diagnostic_copy_is_isolated_and_never_takes_a_formal_location(world):
    arguments = configure(world)
    with pytest.raises(generic.BuildError, match="never takes a formal location"):
        run(arguments, "--allow-invalid", "--out-root", str(world.root / "data/datasets/disease"), "--version", VERSION)
    with pytest.raises(generic.BuildError, match="never takes a formal location"):
        run(arguments, "--allow-invalid", "--out-root", str(world.root / "data/reviews"), "--version", VERSION)
    with pytest.raises(generic.BuildError, match="diagnostic build"):
        run(arguments, "--out-root", str(world.root / "elsewhere"), "--version", VERSION)
    assert formal_files(world) == {} and not (world.root / "docs").exists()
    # A diagnostic copy may be placed under the docs/local of another root; nothing lands under data/.
    elsewhere = world.root / "elsewhere"
    assert run(arguments, "--allow-invalid", "--out-root", str(elsewhere), "--version", VERSION) == 0
    folder = elsewhere / DIAGNOSTIC / VERSION
    assert sorted(path.name for path in folder.iterdir()) == sorted(VERSION_FILES + ["reviews.jsonl", "quarantine.jsonl"])
    assert not (folder / "freeze.json").exists() and not (elsewhere / "data").exists() and formal_files(world) == {}
    provenance = load(world, "provenance.json", folder.relative_to(world.root).as_posix())
    assert provenance["diagnostic"] is True and provenance["training_admission"] is False
    assert provenance["rights_rule"]["version"] == rights.RIGHTS_RULE


# ---------------------------------------------------------------- 小麦
def wheat_world(root):
    rows = [("henan-leaf", "henan-yuanyang-15621359", "wheat_stripe_rust", "train", "叶片"),
            ("henan-ear", "henan-yuanyang-15621359", "wheat_head_blight", "train", "麦穗"),
            ("mswdd-leaf", "mswdd2022", "wheat_powdery_mildew", "train", "叶片"),
            ("jic-val", "jic-7307816", "healthy", "val", "叶片"),
            ("henan-test", "henan-yuanyang-15621359", "wheat_leaf_rust", "test", "叶片")]
    # The wheat tables are separate: the source table carries the origin, the manifest the identity.
    write_csv(root / "sources.csv", [{"path": f"images/{name}.jpg", "label": label, "source": source, "split": split,
                                      "part": part, "license": "CC BY 4.0"} for name, source, label, split, part in rows])
    write_csv(root / "manifest.csv", [{"path": f"images/{name}.jpg", "label": label, "group": f"group:{name}",
                                       "sha256": sha(name), "split": split} for name, source, label, split, part in rows])
    write_csv(root / "parent/manifest.csv", [{"path": f"images/{name}.jpg", "label": label, "group": f"group:{name}",
                                              "sha256": sha(name), "split": split}
                                             for name, source, label, split, part in rows])
    write_csv(root / "proposal/sources.csv", [{"path": f"images/{name}.jpg", "label": label, "group": f"group:{name}",
                                               "sha256": sha(name), "split": split}
                                              for name, source, label, split, part in rows])
    write_json(root / "proposal/FROZEN.json", {
        "parent_manifest": "parent/manifest.csv", "parent_manifest_sha256": maize.file_digest(root / "parent/manifest.csv"),
        "output_sha256": {"sources.csv": maize.file_digest(root / "proposal/sources.csv")}})
    write_jsonl(root / "fingerprints.jsonl", [{"status": "ok", "phash": phash(name=name), "sha256": sha(name)}
                                               for n, (name, *_rest) in enumerate(rows, 1)])
    shutil.copyfile(REPO / "configs/labels/wheat-review.json", root / "labels.json")
    (root / EVIDENCE).parent.mkdir(parents=True)
    (root / EVIDENCE).write_text("# licence record\n", encoding="utf-8")
    return root


def configure_wheat(root, **overrides):
    write_catalog(root, {
        "henan-yuanyang-15621359": grant(training="production"),
        "jic-7307816": grant(training="research_only")}, WHEAT_CATALOG)
    return configure(root, "wheat", **dict(dict(labels="labels.json", catalog="catalog.jsonl", proposal="proposal",
                     source_table={"path": "sources.csv", "columns": {"organ": "part"}, "joins": [{"path": "manifest.csv", "on": "path",
                                                                     "columns": {"sha256": "sha256", "group": "group", "split": "split"}}]},
                     protected={"sealed_test": {"list": "manifest.csv", "root": "", "split": "test"}},
                     fingerprints=["fingerprints.jsonl"]), **overrides))


def test_wheat_tables_are_read_joined_and_reported(tmp_path, capsys):
    root = wheat_world(tmp_path)
    arguments = configure_wheat(root)
    assert run(arguments, "--report-only") == 0
    found = report_of(capsys.readouterr())
    assert found["rows"] == 5 and found["rows_by_source"] == {"henan-yuanyang-15621359": 3, "jic-7307816": 1, "mswdd2022": 1}
    assert found["rows_by_label"] == {"healthy": 1, "wheat_head_blight": 1, "wheat_leaf_rust": 1, "wheat_powdery_mildew": 1,
                                      "wheat_stripe_rust": 1}
    assert found["rows_by_split"] == {"test": 1, "train": 3, "val": 1}
    # No wheat source has a review rule yet: every row waits, whatever its rights.
    assert found["trainable_rows"] == {"research": 0, "production_candidate": 0}
    assert found["sources"]["mswdd2022"]["training"]["value"] == "unknown"  # its licence is not settled
    assert found["sources"]["henan-yuanyang-15621359"]["training"] == {"value": "allowed", "scope": "production", "problem": None}
    assert found["reason_codes"] == {"no_review_rule_for_source": 5, rights.PENDING_CODE: 1}
    assert not (root / "docs").exists() and not (root / "data").exists()


def test_wheat_diagnostic_copy_keeps_the_unset_source_out_of_training(tmp_path):
    root = wheat_world(tmp_path)
    arguments = configure_wheat(root)
    with pytest.raises(generic.BuildError, match="frozen deduplication proposal"):
        run(configure_wheat(root, proposal=None), "--version", VERSION)
    arguments = configure_wheat(root)
    assert run(arguments, "--allow-invalid", "--version", VERSION) == 0
    folder = root / f"{builder.DIAGNOSTIC_FOLDER}/wheat/{VERSION}"
    assert sorted(path.name for path in folder.iterdir()) == sorted(VERSION_FILES + ["reviews.jsonl", "quarantine.jsonl"])
    assert not (root / "data").exists() and not (folder / "freeze.json").exists()
    rows = list(map(json.loads, (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()))
    mswdd = next(row for row in rows if row["source_version"] == "mswdd2022")
    assert mswdd["crop"] == "wheat" and rights.PENDING_CODE in codes(mswdd)
    assert all(rights.PENDING_CODE not in codes(row) for row in rows if row["source_version"] == "henan-yuanyang-15621359")
    assert all(row["trainable"] is False and row["usage"] == "reference" and row["status"] == "pending" for row in rows)
    assert {row["usage_if_valid"] for row in rows} == {"reference", "dev"}
    assert {row["organ"] for row in rows} == {"leaf", "unknown"}
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["dataset"] == f"disease/wheat/{VERSION}" and provenance["rights_rule"]["version"] == rights.RIGHTS_RULE
    # The sealed test rows are listed as reference rows and are the protected list of the rescan.
    assert provenance["sealed_test"]["rows"] == 1


@pytest.mark.parametrize("field", ("evidence_file", *rights.EVIDENCE_KEYS))
@pytest.mark.parametrize("missing", (True, False))
def test_every_required_evidence_field_must_be_present_and_nonempty(world, field, missing):
    item = allowed()
    if missing:
        item.pop(field)
    else:
        item[field] = " "
    verdicts = rights.source_rights({"allowed_uses": {"local_analysis": allowed(), "training": item}}, world.root)
    assert verdicts["training"]["value"] == "unknown"
    assert not any(rights.allows_training(verdicts, purpose) for purpose in rights.PURPOSE_SCOPES)


def test_incomplete_local_permission_cannot_support_an_allowed_training_use(world):
    with pytest.raises(generic.BuildError, match="contradicts itself"):
        rights.source_rights({"allowed_uses": {"local_analysis": {"value": "allowed"}, "training": allowed()}}, world.root)


@pytest.mark.parametrize("old_status", ("unknown", "pending_review", "research_only_dataset_and_upstream_pending"))
def test_legacy_rights_status_never_grants_a_missing_use(world, old_status):
    verdicts = rights.source_rights({"rights_status": old_status}, world.root)
    assert all(verdicts[use]["value"] == "unknown" for use in rights.USES)
    assert not rights.allows_training(verdicts, "research")


@pytest.mark.parametrize("force", (False, True))
def test_signed_guard_rejects_even_the_identical_build(tmp_path, force):
    write_json(tmp_path / "provenance.json", {"identity": "same"})
    (tmp_path / "admission.jsonl").write_bytes(b"")
    with pytest.raises(generic.BuildError, match="admission records"):
        builder.guard_formal(tmp_path, "same", force)


def test_diagnostic_path_cannot_escape_docs_local(world):
    arguments = configure(world, diagnostic_folder="docs/local/../../data/datasets")
    with pytest.raises(generic.BuildError, match="docs/local only"):
        run(arguments, "--allow-invalid", "--version", VERSION)
    assert formal_files(world) == {}


def test_missing_owner_record_stays_pending(world):
    write_csv(world.root / "fieldplant.csv", world.fieldplant[1:])
    assert run(configure(world), "--allow-invalid", "--version", VERSION) == 0
    row = manifest(world, f"{DIAGNOSTIC}/{VERSION}")["fp_ok"]
    assert "fieldplant_review_missing" in codes(row) and row["trainable"] is False


def test_unfrozen_wheat_evidence_is_diagnostic_only(tmp_path):
    root = wheat_world(tmp_path)
    write_json(root / "inventory.json", {"prepared_rows": 5})
    write_json(root / "components.json", {sha("henan-leaf"): "candidate-component"})
    write_jsonl(root / "holds.jsonl", [{"path": "images/henan-leaf.jpg", "sha256": sha("henan-leaf"),
                                        "current_split": "train", "reason": "stored_candidate"}])
    arguments = configure_wheat(root, proposal=None, diagnostic_evidence={
        "inventory": "inventory.json", "components": "components.json", "holds": "holds.jsonl"})
    with pytest.raises(generic.BuildError, match="frozen deduplication proposal"):
        run(arguments, "--version", VERSION)
    assert run(arguments, "--allow-invalid", "--version", VERSION) == 0
    folder = root / f"{builder.DIAGNOSTIC_FOLDER}/wheat/{VERSION}"
    rows = list(map(json.loads, (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()))
    row = next(row for row in rows if row["sha256"] == sha("henan-leaf"))
    assert row["status"] == "quarantine" and row["group_near"] == "candidate-component"
    assert all(not row["trainable"] and row["usage"] == "reference" for row in rows)
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["proposal"] is None and provenance["validation_errors"]["unfrozen_diagnostic_evidence"]
    assert not (folder / "freeze.json").exists() and not (root / "data").exists()


def test_availability_never_counts_a_quarantined_row_even_with_allowed_rights(world, capsys):
    write_catalog(world, {source: grant(training="unrestricted") for source in CATALOG})
    held = read_csv(world.root / "proposal/quarantine.csv")
    held.append({**{key: value for key, value in world.rows[0].items() if key in held[0]},
                 "reason": "awaiting_adjudication", "evidence": "recorded_hold"})
    write_csv(world.root / "proposal/quarantine.csv", held, list(held[0]))
    world.refreeze()
    assert run(configure(world), "--report-only") == 0
    found = report_of(capsys.readouterr())
    assert found["trainable_rows"] == {"research": 9, "production_candidate": 9}


def test_equivalence_check_rejects_duplicate_rows(world):
    assert maize.main(world.arguments()) == 0
    assert run(configure(world), "--allow-invalid", "--rights-rule", "legacy", "--version", VERSION) == 0
    folder = world.root / DIAGNOSTIC / VERSION
    path = folder / "manifest.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(path.read_text(encoding="utf-8").splitlines()[0] + "\n")
    result = compare(world.root / FORMAL, folder)
    assert result["identical"] is False and result["differences"]["candidate_duplicate_sample_ids"]


def test_a_configured_hold_never_weakens_an_explicit_refusal(world):
    verdicts = rights.source_rights({"allowed_uses": {"training": {"value": "not_allowed"}}}, world.root)
    held = rights.held_rights(verdicts, {"reason": "awaiting_check"})
    assert held["training"]["value"] == "not_allowed"
    assert rights.training_reason(held, "research")["code"] == rights.REFUSED_CODE
