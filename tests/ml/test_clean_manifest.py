import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import build_clean_manifest as generic
from scripts import build_maize_clean_manifest as maize
from scripts.clean_manifest import builder, rights
from scripts.clean_manifest.sources import sample_from_source
from scripts.compare_clean_manifests import compare
from ml.agrivision_ml.source_evidence import PUBLICATION_SCHEMA, canonical_sha256
from ml.agrivision_ml.source_evidence import SourceEvidenceError
from source_evidence_fixtures import source_evidence_fixture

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
EVIDENCE_BYTES = b"# licence record\n"
EVIDENCE_SHA = hashlib.sha256(EVIDENCE_BYTES).hexdigest()
TRAINED = {"p_ok", "m_one", "a1", "a2", "b1", "fp_ok", "pw_keep", "fp1", "fp2"}
# Under the usage-rights rule the license text of the source table decides nothing: a row the
# old rule refused for its license text is trainable once the catalog allows the source.
TRAINED_BY_RIGHTS = (TRAINED | {"bad_license"}) - {"fp_ok"}  # an owner-only record is no independent model pair


def allowed(scope="unrestricted", **changes):
    """A complete record of an allowed use."""
    return {"value": "allowed", "scope": scope, "evidence_file": EVIDENCE, "clause_location": "section 3",
            "evidence_sha256": {EVIDENCE: EVIDENCE_SHA},
            "rights_holder": "the authors", "conditions": "attribution", "evidence_date": "2026-12-22", **changes}


def grant(**uses) -> dict:
    """The allowed_uses of a source that allows local analysis and the named uses."""
    return {"local_analysis": allowed(), "distribution": allowed("production"), "deployment": allowed("production"),
            **{use: allowed(scope) for use, scope in uses.items()}}


def write_catalog(world, uses, ids=CATALOG, *, identity_config=None):
    """A catalog with one row per source; ``uses`` names the allowed_uses of a source-table source id."""
    root = world if isinstance(world, Path) else world.root
    records = [
        {"dataset_id": catalog_id, "title": catalog_id,
         **({"allowed_uses": {key: value for key, value in uses[source].items() if key not in rights.PURPOSE_KEYS.values()},
             **{key: value for key, value in uses[source].items() if key in rights.PURPOSE_KEYS.values()}}
            if source in uses else {})}
        for source, catalog_id in ids.items()]
    rows = read_csv(root / "sources.csv")
    if isinstance(world, Path):
        joined = {row["path"]: row for row in read_csv(root / "manifest.csv")}
        rows = [{**row, **joined[row["path"]]} for row in rows]
        spec = {"data_root": "data/wheat/prepared/images", "source_root": "data/wheat/prepared"}
    else:
        spec = {"data_root": ""}
        for row in rows:
            row["archive_sha256"] = sha("archive:" + row["archive"]) if row.get("archive") else ""
        write_csv(root / "sources.csv", rows)
    if identity_config is not None:
        spec = identity_config
    for source, record in zip(ids, records):
        inventory = root / f"rights/{source}-originals.jsonl"
        write_jsonl(inventory, [rights.original_identity(row, spec, root) for row in rows if row["source"] == source])
        original_ref = {"path": inventory.relative_to(root).as_posix(), "sha256": maize.file_digest(inventory)}
        expected = {"source_version": source, "source_release": "synthetic-release", "publication_id": f"synthetic:{source}"}
        publication = root / f"rights/{source}-publication.json"
        write_json(publication, {"schema": PUBLICATION_SCHEMA, **expected, "originals_manifest": original_ref,
                                 "use_evidence": {use: [{"path": EVIDENCE, "sha256": EVIDENCE_SHA}]
                                                  for use in (*rights.USES, *rights.EXTRA_USES)}})
        record["source_identity"] = {**expected, "originals_manifest": original_ref,
                                     "publication": {"path": publication.relative_to(root).as_posix(),
                                                     "sha256": maize.file_digest(publication)}}
    write_jsonl(root / "catalog.jsonl", records)


def unit_rights(record, root):
    return rights.source_rights(record, root, expected_evidence={
        use: [{"path": EVIDENCE, "sha256": EVIDENCE_SHA}] for use in (*rights.USES, *rights.EXTRA_USES)})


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
    catalog = {row["dataset_id"]: row for row in map(json.loads, (root / "catalog.jsonl").read_text(encoding="utf-8").splitlines())}
    for rule in config["sources"].values():
        record = catalog[rule["catalog_id"]]
        rule.update({key: record["source_identity"][key] for key in ("source_release", "publication_id")})
        rule["catalog_record_sha256"] = canonical_sha256(record)
    write_json(root / "config.json", config)
    return ["--config", str(root / "config.json"), "--root", str(root), "--labels", str(root / "labels.json")]


def run(arguments, *extra):
    return generic.main([*arguments, *extra])


def codes(row):
    return {entry["code"] for entry in row["status_reasons"]}


def report_of(captured):
    """The availability report a run prints before anything else."""
    return json.JSONDecoder().raw_decode(captured.out)[0]["availability"]


def positive_evidence(world, record, rounds, name):
    """Synthetic positive controls only; no on-disk historical source or review is changed."""
    record["vote_metadata"] = {round_name: {"model_id": f"synthetic_model_{number}", "model_version": "test-version",
                                          "label_hidden": True} for number, round_name in enumerate(rounds)}
    record["quality"] = {"value": "passed", "sha256": sha(name), "ref": "synthetic-quality-record",
                         "reviewer": "synthetic_quality_checker", "reviewed_at": "2026-12-22"}


def complete_model_evidence(world):
    # Give the temporary rights-test controls sufficient evidence so those tests isolate usage rights.
    for record in world.field:
        if record["status"] == "accepted_proxy" and not record.get("vote2"):
            record["vote2"] = record["vote1"]
        positive_evidence(world, record, ("vote1", "vote2", "vote3"), world.names[record["sha256"]])
    for record, meta in zip(world.plantwild, world.meta):
        if record["decision"] == "保留":
            record["C"] = record["A"]
        positive_evidence(world, record, ("A", "B", "C"), Path(meta["member"]).stem)
    write_json(world.root / "field.json", world.field)
    write_json(world.root / "plantwild.json", world.plantwild)


@pytest.fixture
def world(maize_world):
    maize_world.freeze()
    world = maize_world
    (world.root / EVIDENCE).parent.mkdir(parents=True)
    (world.root / EVIDENCE).write_bytes(EVIDENCE_BYTES)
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
    # Historical rounds have no per-model identities or positive quality record, independently of rights.
    assert found["review_accepted_training_side_rows"] == 17 and found["review_accepted_rows_blocked_by_usage_right"] == {
        "research": 0, "production_candidate": 0}
    assert found["reason_codes"][rights.PENDING_CODE] == found["rows_by_split"]["train"]  # the training side only
    assert not (world.root / "docs").exists() and formal_files(world) == {}


# ---------------------------------------------------------------- 使用权
def test_an_allowed_source_trains_the_rows_the_review_accepted(world):
    complete_model_evidence(world)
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
        "rule": rights.RIGHTS_RULE, "purpose": "research", "trainable_rows": {"research": 9, "production_candidate": 9},
        "trainable_rows_by_label": {line: {"healthy": 7, "maize_gray_leaf_spot": 1, "maize_northern_blight": 1,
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
    assert rows["p_dev"]["status"] == "pending" and rows["p_dev"]["usage"] == "dev"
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
    (allowed("production", evidence_file="licenses/missing.md", evidence_sha256={"licenses/missing.md": EVIDENCE_SHA}), "file not found"),
    ({"value": "allowed", "scope": "production", "evidence_file": EVIDENCE, "clause_location": " "}, "clause_location"),
])
def test_an_allowed_use_without_complete_evidence_is_unknown(world, item, problem):
    row = {"dataset_id": "d", "allowed_uses": {"local_analysis": allowed(), "training": item}}
    verdict = unit_rights(row, world.root)["training"]
    assert verdict["value"] == "unknown" and problem in verdict["problem"]
    assert rights.training_reason(unit_rights(row, world.root), "research")["code"] == rights.PENDING_CODE


def test_a_use_recorded_as_unknown_or_refused_is_kept_as_recorded(world):
    row = {"dataset_id": "d", "scope": "production", "allowed_uses": {
        "local_analysis": allowed(),
        "training": {"value": "unknown", "evidence": [EVIDENCE]},
        "distribution": {"value": "not_allowed", "evidence": [EVIDENCE], "note": "no derivative works"}}}
    verdicts = unit_rights(row, world.root)
    # Unknown and refused values are preserved without inferring permission from their attachments.
    assert verdicts["local_analysis"]["value"] == "allowed" and verdicts["training"]["value"] == "unknown"
    assert verdicts["distribution"]["value"] == "not_allowed" and verdicts["distribution"]["problem"] is None
    assert row["allowed_uses"]["distribution"]["note"] == "no derivative works"
    assert not rights.allows_training(verdicts, "research")
    assert rights.training_reason(verdicts, "research")["code"] == rights.PENDING_CODE
    assert rights.training_reason(verdicts, "research")["status"] == "pending"
    refused = unit_rights({**row, "allowed_uses": {"local_analysis": allowed(), "training": {"value": "not_allowed"}}}, world.root)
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
    complete_model_evidence(world)
    write_catalog(world, {
        "pretoria-field-20237613-v1": grant(training="research_only"),
        "mendeley-w56xxnykcc-v1": grant(training="production") | {"production_use": "not_allowed"},
        "fieldplant-rf-v11": grant(training="production"), "plantwild_v1": grant(training="unrestricted")})
    arguments = configure(world)
    assert run(arguments, "--version", VERSION) == 0
    found = report_of(capsys.readouterr())
    # Research is covered by every scope, a release candidate by production or unrestricted only, and a
    # line refused for the whole source is closed even where training is allowed.
    assert found["trainable_rows"] == {"research": 9, "production_candidate": 1}
    assert found["trainable_rows_by_label_source"]["production_candidate"] == {
        "maize_northern_blight": {"plantwild_v1": 1}}
    assert found["review_accepted_rows_blocked_by_usage_right"] == {"research": 0, "production_candidate": 8}
    assert load(world, "stats.json")["usage_rights"]["trainable_rows"] == {"research": 9, "production_candidate": 1}
    assert train_names(manifest(world)) == TRAINED_BY_RIGHTS
    assert run(arguments, "--version", NEXT, "--purpose", "production_candidate") == 0
    rows = manifest(world, f"data/datasets/disease/maize/{NEXT}")
    assert train_names(rows) == {"pw_keep"} and load(world, "provenance.json", f"data/datasets/disease/maize/{NEXT}")[
        "rights_rule"]["purpose"] == "production_candidate"
    assert rights.REFUSED_CODE in codes(rows["p_ok"])
    assert rows["p_ok"]["status"] == "excluded" and rights.REFUSED_CODE in codes(rows["m_one"])


def test_lifting_a_rights_hold_does_not_replace_missing_model_review(world, capsys):
    write_catalog(world, {"fieldplant-rf-v11": grant(training="production")})
    arguments = configure(world, rights_hold={"fieldplant-rf-v11": {"reason": "the project page is not checked", "evidence": "record.md"}})
    assert run(arguments, "--version", VERSION) == 0
    rows = manifest(world)
    assert "fp_ok" not in train_names(rows) and rights.PENDING_CODE in codes(rows["fp_ok"])
    assert load(world, "provenance.json")["rights_rule"]["sources"]["fieldplant-rf-v11"]["held"]["reason"] == "the project page is not checked"
    assert run(configure(world), "--version", NEXT) == 0
    lifted = manifest(world, f"data/datasets/disease/maize/{NEXT}")["fp_ok"]
    assert rights.PENDING_CODE not in codes(lifted)
    assert "review_evidence_insufficient" in codes(lifted) and not lifted["trainable"]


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
                                      "part": part, "license": "CC BY 4.0", "source_path": f"../raw/{name}.jpg",
                                      "source_sha256": sha(f"original-{name}"), "source_group": f"author:{name}",
                                      "source_url": f"https://example.test/{name}"} for name, source, label, split, part in rows])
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
    (root / EVIDENCE).write_bytes(EVIDENCE_BYTES)
    return root


def configure_wheat(root, *, catalog_identity_config=None, **overrides):
    write_catalog(root, {
        "henan-yuanyang-15621359": grant(training="production"),
        "jic-7307816": grant(training="research_only")}, WHEAT_CATALOG, identity_config=catalog_identity_config)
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
    assert found["reason_codes"] == {"no_review_rule_for_source": 5, "quality_evidence_missing": 5, rights.PENDING_CODE: 1}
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
    jic = next(row for row in rows if row["source_version"] == "jic-7307816")
    assert jic["source_path"] == "../raw/jic-val.jpg" and jic["source_url"] == "https://example.test/jic-val"
    assert jic["sha256"] == sha("jic-val") and jic["source_sha256"] == jic["parent_image_id"] == sha("original-jic-val")
    assert jic["source_group"] == "author:jic-val" and jic["group_declared"] == "group:jic-val"
    assert jic["split"] == "val" and jic["source_split"] == "unknown"  # no author split was supplied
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
    verdicts = unit_rights({"allowed_uses": {"local_analysis": allowed(), "training": item}}, world.root)
    assert verdicts["training"]["value"] == "unknown"
    assert not any(rights.allows_training(verdicts, purpose) for purpose in rights.PURPOSE_SCOPES)


def test_incomplete_local_permission_cannot_support_an_allowed_training_use(world):
    with pytest.raises(generic.BuildError, match="contradicts itself"):
        unit_rights({"allowed_uses": {"local_analysis": {"value": "allowed"}, "training": allowed()}}, world.root)


@pytest.mark.parametrize("old_status", ("unknown", "pending_review", "research_only_dataset_and_upstream_pending"))
def test_legacy_rights_status_never_grants_a_missing_use(world, old_status):
    verdicts = unit_rights({"rights_status": old_status}, world.root)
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
    complete_model_evidence(world)
    write_catalog(world, {source: grant(training="unrestricted") for source in CATALOG})
    held = read_csv(world.root / "proposal/quarantine.csv")
    held.append({**{key: value for key, value in world.rows[0].items() if key in held[0]},
                 "reason": "awaiting_adjudication", "evidence": "recorded_hold"})
    write_csv(world.root / "proposal/quarantine.csv", held, list(held[0]))
    world.refreeze()
    assert run(configure(world), "--report-only") == 0
    found = report_of(capsys.readouterr())
    assert found["trainable_rows"] == {"research": 8, "production_candidate": 8}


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
    verdicts = unit_rights({"allowed_uses": {"training": {"value": "not_allowed"}}}, world.root)
    held = rights.held_rights(verdicts, {"reason": "awaiting_check"})
    assert held["training"]["value"] == "not_allowed"
    assert rights.training_reason(held, "research")["code"] == rights.REFUSED_CODE


@pytest.mark.parametrize("votes, models, quality, eligible", [
    (("gray_leaf_spot", None, None), ("model_a", None, None), "passed", False),
    (("gray_leaf_spot", "unsure", None), ("model_a", "model_b", None), "passed", False),
    (("gray_leaf_spot", "gray_leaf_spot", None), ("model_a", "model_b", None), "passed", True),
    (("gray_leaf_spot", "gray_leaf_spot", None), ("model_a", "model_a", None), "passed", False),
    (("gray_leaf_spot", "gray_leaf_spot", None), (None, None, None), "passed", False),
    (("gray_leaf_spot", "gray_leaf_spot", "none_or_healthy"), ("model_a", "model_b", "model_c"), "passed", False),
    (("gray_leaf_spot", "gray_leaf_spot", None), ("model_a", "model_b", None), "unknown", False),
])
@pytest.mark.parametrize("diagnostic", (False, True))
def test_current_eligibility_requires_independent_support_and_positive_quality(world, votes, models, quality, eligible, diagnostic):
    record = world.field[0]
    for name, vote in zip(("vote1", "vote2", "vote3"), votes):
        record[name] = vote
    positive_evidence(world, record, ("vote1", "vote2", "vote3"), "p_ok")
    record["vote_metadata"] = {name: {"model_id": model, "model_version": f"recorded-version-{number}", "label_hidden": True}
                               for number, (name, model) in enumerate(zip(("vote1", "vote2", "vote3"), models)) if model}
    record["quality"]["value"] = quality
    write_json(world.root / "field.json", world.field)
    write_catalog(world, {source: grant(training="unrestricted") for source in CATALOG})
    args = ("--allow-invalid",) if diagnostic else ()
    assert run(configure(world), "--version", VERSION, *args) == 0
    folder = f"{DIAGNOSTIC}/{VERSION}" if diagnostic else FORMAL
    row = manifest(world, folder)["p_ok"]
    assert (row.get("usage_if_valid", row["usage"]) == "train") is eligible
    assert row["trainable_checks"]["quality_ok"] is (quality == "passed")
    assert row["quality"] == quality
    if eligible:
        assert {vote["model_id"] for vote in row["votes"]} == {"model_a", "model_b"}
    else:
        assert row["status"] in {"pending", "review"} and row["usage"] == "reference"
    assert load(world, "provenance.json", folder)["review_rule"] == "independent-models-v1"


@pytest.mark.parametrize("field, value", [("model_version", "unknown"), ("label_hidden", False), ("model_id", " ")])
def test_incomplete_per_vote_identity_is_not_independent_support(world, field, value):
    record = world.field[0]
    positive_evidence(world, record, ("vote1", "vote2"), "p_ok")
    record["vote_metadata"]["vote2"][field] = value
    write_json(world.root / "field.json", world.field)
    write_catalog(world, {source: grant(training="production") for source in CATALOG})
    assert run(configure(world), "--version", VERSION) == 0
    assert "review_evidence_insufficient" in codes(manifest(world)["p_ok"])
    assert not manifest(world)["p_ok"]["trainable"]


@pytest.mark.parametrize("field, value", [("sha256", "different"), ("ref", ""), ("reviewer", "unknown"), ("reviewed_at", "")])
def test_quality_evidence_must_be_positive_attributed_and_bound(world, field, value):
    record = world.field[0]
    positive_evidence(world, record, ("vote1", "vote2"), "p_ok")
    record["quality"][field] = value
    write_json(world.root / "field.json", world.field)
    write_catalog(world, {source: grant(training="production") for source in CATALOG})
    assert run(configure(world), "--version", VERSION) == 0
    row = manifest(world)["p_ok"]
    assert "quality_evidence_missing" in codes(row) and row["quality"] == "unknown" and not row["trainable"]


def test_current_config_cannot_select_the_historical_one_support_threshold(world):
    arguments = configure(world)
    config = json.loads((world.root / "config.json").read_text(encoding="utf-8"))
    config["reviews"]["field"]["evidence"]["min_support"] = 1
    write_json(world.root / "config.json", config)
    with pytest.raises(generic.BuildError, match="at least two independent"):
        run(arguments, "--version", VERSION)
    assert formal_files(world) == {}


@pytest.mark.parametrize("force", (False, True))
@pytest.mark.parametrize("identity", ("same", "different"))
def test_frozen_unsigned_version_is_immutable_even_with_force(tmp_path, force, identity):
    write_json(tmp_path / "provenance.json", {"identity": "same"})
    write_json(tmp_path / "freeze.json", {"frozen": True, "training_allowed": False})
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(generic.BuildError, match="immutable frozen version.*new --version"):
        builder.guard_formal(tmp_path, identity, force)
    assert not (tmp_path / "admission.jsonl").exists()
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("force", (False, True))
def test_formal_entry_never_rewrites_a_frozen_unsigned_version(world, force):
    arguments = configure(world)
    assert run(arguments, "--version", VERSION) == 0
    before = formal_files(world)
    world.field[0]["why"] = "synthetic changed input"
    write_json(world.root / "field.json", world.field)
    with pytest.raises(generic.BuildError, match="immutable frozen version"):
        run(arguments, "--version", VERSION, *(("--force",) if force else ()))
    assert formal_files(world) == before and not (world.root / FORMAL / "admission.jsonl").exists()


@pytest.mark.parametrize("force", (False, True))
@pytest.mark.parametrize("collision", (f"{FORMAL}/manifest.jsonl", f"data/reviews/maize/{VERSION}.jsonl",
                                       f"data/quarantine/maize-{VERSION}.jsonl"))
def test_existing_formal_or_derived_output_without_provenance_is_never_overwritten(world, force, collision):
    target = world.root / collision
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"existing historical evidence\r\n")
    before = {path.relative_to(world.root): path.read_bytes() for path in (world.root / "data").rglob("*") if path.is_file()}
    with pytest.raises(generic.BuildError, match="Existing .* output.*new --version"):
        run(configure(world), "--version", VERSION, *(("--force",) if force else ()))
    assert {path.relative_to(world.root): path.read_bytes() for path in (world.root / "data").rglob("*") if path.is_file()} == before


def test_original_identity_does_not_substitute_the_working_image_hash(tmp_path):
    row = {"source": "jic-7307816", "path": "images/working.jpg", "sha256": sha("working"),
           "source_path": "../raw/original.jpg", "source_sha256": sha("original"),
           "source_group": "author-group", "source_url": "https://example.test/original"}
    config = {"data_root": "data/wheat/prepared/images", "source_root": "data/wheat/prepared"}
    identity = rights.original_identity(row, config, tmp_path)
    assert identity["path"] == "data/wheat/raw/original.jpg" and identity["sha256"] == sha("original")
    assert identity["source_group"] == "author-group" and identity["source_url"] == row["source_url"]
    assert rights.original_identity({**row, "source_sha256": ""}, config, tmp_path)["sha256"] == ""
    assert rights.original_identity({**row, "source_path": "../../../../../outside.jpg"}, config, tmp_path)["path"] == ""


def test_generic_rights_entry_consumes_the_shared_contract_fixture_unchanged(tmp_path):
    fixture = source_evidence_fixture(tmp_path)
    verdicts, identity = rights.bound_source_rights(fixture["record"], fixture["samples"], tmp_path, **fixture["expected"])
    assert identity["originals"] == fixture["samples"]
    assert all(rights.allows_training(verdicts, line) for line in rights.PURPOSE_SCOPES)
    source = fixture["expected"]["source_version"]
    config = {"catalog": "catalog.jsonl", "sources": {source: {"catalog_id": fixture["record"]["dataset_id"],
              **{key: fixture["expected"][key] for key in ("source_release", "publication_id")},
              "catalog_record_sha256": canonical_sha256(fixture["record"])}}}
    rows = [{**sample, "source": source} for sample in fixture["samples"]]
    result = builder.read_rights(config, {fixture["record"]["dataset_id"]: fixture["record"]}, tmp_path, rows)
    assert config["_source_bindings"][source]["ok"] and rights.allows_training(result[source], "research")


@pytest.mark.parametrize("fault", ("source_version", "source_release", "publication_id", "original", "parent", "catalog_hash",
                                   "missing_hash", "evidence_bytes", "wrong_use", "conflicting_alias"))
def test_generic_entry_rejects_shared_fixture_source_original_and_use_misbinding(tmp_path, fault):
    fixture = source_evidence_fixture(tmp_path)
    record, samples, expected = fixture["record"], fixture["samples"], dict(fixture["expected"])
    if fault in expected:
        expected[fault] = "wrong-identity"
    elif fault == "original":
        samples[0]["sha256"] = "0" * 64
    elif fault == "parent":
        samples[0]["parent_image_id"] = "0" * 64
    elif fault == "evidence_bytes":
        (tmp_path / fixture["evidence"]["path"]).write_bytes(b"changed evidence")
    elif fault in ("wrong_use", "conflicting_alias"):
        (tmp_path / "other.txt").write_bytes(b"different evidence")
        item = record["allowed_uses"]["training"]
        if fault == "conflicting_alias":
            item["evidence_path"] = "other.txt"
        else:
            item["evidence_file"] = "other.txt"
            item["evidence_sha256"] = {"other.txt": hashlib.sha256(b"different evidence").hexdigest()}
    source = expected["source_version"]
    rule = {"catalog_id": record["dataset_id"], **{key: expected[key] for key in ("source_release", "publication_id")},
            "catalog_record_sha256": canonical_sha256(record)}
    if fault == "catalog_hash":
        rule["catalog_record_sha256"] = "0" * 64
    elif fault == "missing_hash":
        rule.pop("catalog_record_sha256")
    config = {"catalog": "catalog.jsonl", "sources": {source: rule}}
    rows = [{**sample, "source": source} for sample in samples]
    try:
        result = builder.read_rights(config, {record["dataset_id"]: record}, tmp_path, rows)
    except (SourceEvidenceError, generic.BuildError):
        return
    assert result[source]["training"]["value"] == "unknown"
    assert not any(rights.allows_training(result[source], line) for line in rights.PURPOSE_SCOPES)


@pytest.mark.parametrize("field", ("evidence_file", "evidence", "evidence_path"))
def test_generic_entry_accepts_each_shared_public_path_alias(tmp_path, field):
    fixture = source_evidence_fixture(tmp_path)
    for item in fixture["record"]["allowed_uses"].values():
        paths = item.pop("evidence_file")
        item[field] = paths if field == "evidence" else paths[0]
    verdicts, _ = rights.bound_source_rights(fixture["record"], fixture["samples"], tmp_path, **fixture["expected"])
    assert rights.allows_training(verdicts, "research")


@pytest.mark.parametrize("use", ("distribution", "deployment"))
@pytest.mark.parametrize("value, scope, code", (("unknown", "production", rights.PENDING_CODE),
                                              ("not_allowed", "production", rights.REFUSED_CODE),
                                              ("allowed", "research_only", rights.REFUSED_CODE)))
def test_release_candidate_requires_distribution_and_deployment_with_production_scope(tmp_path, use, value, scope, code):
    fixture = source_evidence_fixture(tmp_path)
    fixture["record"]["allowed_uses"][use].update(value=value, scope=scope)
    verdicts, _ = rights.bound_source_rights(fixture["record"], fixture["samples"], tmp_path, **fixture["expected"])
    assert rights.allows_training(verdicts, "research") and not rights.allows_training(verdicts, "production_candidate")
    blocked = rights.training_reason(verdicts, "production_candidate")
    assert blocked["code"] == code and blocked["rights"]["use"] == use


@pytest.mark.parametrize("fault", ("archive", "member", "archive_sha256", "crop_box"))
def test_fixed_original_inventory_binds_archive_member_digest_and_selected_crop(tmp_path, fault):
    fixture = source_evidence_fixture(tmp_path)
    sample = fixture["samples"][0]
    sample.update(archive="raw/source-a.zip", member="images/original.jpg", archive_sha256=sha("archive"), crop_box=[1, 2, 8, 9])
    write_jsonl(tmp_path / fixture["inventory"]["path"], [sample])
    inventory = {**fixture["inventory"], "sha256": maize.file_digest(tmp_path / fixture["inventory"]["path"])}
    publication = json.loads((tmp_path / fixture["publication"]["path"]).read_text(encoding="utf-8"))
    publication["originals_manifest"] = inventory
    write_json(tmp_path / fixture["publication"]["path"], publication)
    fixture["record"]["source_identity"].update(originals_manifest=inventory, publication={
        **fixture["publication"], "sha256": maize.file_digest(tmp_path / fixture["publication"]["path"])})
    verdicts, _ = rights.bound_source_rights(fixture["record"], fixture["samples"], tmp_path, **fixture["expected"])
    assert rights.allows_training(verdicts, "research")
    sample[fault] = [2, 2, 8, 9] if fault == "crop_box" else ("0" * 64 if fault == "archive_sha256" else "wrong-identity")
    with pytest.raises(SourceEvidenceError, match="original sample identity"):
        rights.bound_source_rights(fixture["record"], fixture["samples"], tmp_path, **fixture["expected"])


def test_catalog_record_anchor_is_not_recomputed_after_a_self_consistent_substitution(tmp_path):
    fixture = source_evidence_fixture(tmp_path)
    record, expected = fixture["record"], fixture["expected"]
    source = expected["source_version"]
    rule = {"catalog_id": record["dataset_id"], **{key: expected[key] for key in ("source_release", "publication_id")},
            "catalog_record_sha256": canonical_sha256(record)}
    record["allowed_uses"]["training"]["note"] = "changed source claim"
    config = {"catalog": "catalog.jsonl", "sources": {source: rule}}
    result = builder.read_rights(config, {record["dataset_id"]: record}, tmp_path,
                                 [{**sample, "source": source} for sample in fixture["samples"]])
    assert result[source]["training"]["value"] == "unknown"
    assert "catalog_record_sha256" in config["_source_bindings"][source]["problem"]


@pytest.mark.parametrize("original_sha", ("", "unknown"))
def test_missing_original_sha_is_not_a_working_hash_or_a_shared_unknown_parent(world, original_sha):
    config = json.loads((CONFIGS / "maize.json").read_text(encoding="utf-8"))
    row = {**world.rows[0], "source_path": "raw/original.jpg", "source_sha256": original_sha}
    sample = sample_from_source(row, 2, config)
    assert sample["parent_image_id"] == "unknown" and sample["parent_token"] == ""
    assert sample["sha256"] == row["sha256"] and sample["source_sha256"] == original_sha


def test_missing_binding_does_not_hide_explicitly_contradictory_permissions(tmp_path):
    fixture = source_evidence_fixture(tmp_path)
    fixture["record"]["allowed_uses"]["local_analysis"]["value"] = "not_allowed"
    source = fixture["expected"]["source_version"]
    config = {"catalog": "catalog.jsonl", "sources": {source: {"catalog_id": fixture["record"]["dataset_id"]}}}
    with pytest.raises(generic.BuildError, match="contradicts itself"):
        builder.read_rights(config, {fixture["record"]["dataset_id"]: fixture["record"]}, tmp_path,
                            [{**sample, "source": source} for sample in fixture["samples"]])


@pytest.mark.parametrize("present, source_root", ((False, None), (True, None), (True, "unknown"), (True, " ")))
def test_derived_original_requires_an_explicit_source_root_even_when_paths_would_match(tmp_path, present, source_root):
    fixture = source_evidence_fixture(tmp_path)
    record, expected = fixture["record"], fixture["expected"]
    source = expected["source_version"]
    config = {"catalog": "catalog.jsonl", "data_root": "", "sources": {source: {
        "catalog_id": record["dataset_id"], "catalog_record_sha256": canonical_sha256(record),
        **{key: expected[key] for key in ("source_release", "publication_id")}}}}
    if present:
        config["source_root"] = source_root
    rows = [{**sample, "source": source, "source_path": sample["path"], "source_sha256": sample["sha256"]}
            for sample in fixture["samples"]]
    result = builder.read_rights(config, {record["dataset_id"]: record}, tmp_path, rows)
    assert result[source]["training"]["value"] == "unknown" and not config["_source_bindings"][source]["ok"]
    config["source_root"] = ""  # explicit repository root is allowed; an omitted root is not
    result = builder.read_rights(config, {record["dataset_id"]: record}, tmp_path, rows)
    assert rights.allows_training(result[source], "research") and config["_source_bindings"][source]["ok"]


CLI_ROOT_CASES = ("missing", "null", "unknown", "blank", "tab", "empty", "valid",
                  "missing-original", "wrong-original", "wrong-evidence", "legacy-evidence-path", "conflicting-evidence-path")


def cli_root_fixture(root, case):
    """Create prior synthetic receipts, then invoke the real CLI; no media or freeze is created."""
    wheat_world(root)
    context = {"data_root": "data/wheat/prepared/images", "source_root": "data/wheat/prepared"}
    if case == "empty":
        rows = read_csv(root / "sources.csv")
        for row in rows:
            row["source_path"] = rights.original_identity(row, context, root)["path"]
        write_csv(root / "sources.csv", rows)
        context["source_root"] = ""
    arguments = configure_wheat(root, catalog_identity_config=context)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    values = {"null": None, "unknown": "unknown", "blank": " ", "tab": "\t", "empty": ""}
    if case == "missing":
        config.pop("source_root")
    elif case in values:
        config["source_root"] = values[case]
    else:
        config["source_root"] = context["source_root"]
    # The receiver's source table and mapping are fixed before CLI output exists.
    records = [json.loads(line) for line in (root / "catalog.jsonl").read_text(encoding="utf-8").splitlines()]
    if case == "legacy-evidence-path":
        for record in records:
            for item in record.get("allowed_uses", {}).values():
                if "evidence_file" in item:
                    item["evidence_path"] = item.pop("evidence_file")
    elif case == "conflicting-evidence-path":
        (root / "licenses/different.txt").write_bytes(b"another synthetic source claim")
        next(record for record in records if record["dataset_id"] == WHEAT_CATALOG["henan-yuanyang-15621359"])[
            "allowed_uses"]["training"]["evidence_path"] = "licenses/different.txt"
    if case in {"legacy-evidence-path", "conflicting-evidence-path"}:
        by_id = {record["dataset_id"]: record for record in records}
        for rule in config["sources"].values():
            rule["catalog_record_sha256"] = canonical_sha256(by_id[rule["catalog_id"]])
    write_jsonl(root / "data/catalog/sources.jsonl", records)
    config["catalog"] = "data/catalog/sources.jsonl"
    entries = []
    for record in records:
        identity = record["source_identity"]
        entries.append({**{key: identity[key] for key in ("source_version", "source_release", "publication_id")},
                        "dataset_id": record["dataset_id"], "catalog_record_sha256": canonical_sha256(record),
                        "evidence": [identity["publication"], identity["originals_manifest"],
                                     {"path": EVIDENCE, "sha256": EVIDENCE_SHA}]})
    write_json(root / "configs/datasets/source-bindings.json", {
        "schema": "agrivision-source-bindings/1", "version": "synthetic-cli-roundtrip", "entries": entries})
    if case in ("missing-original", "wrong-original"):
        rows = read_csv(root / "sources.csv")
        next(row for row in rows if row["source"] == "jic-7307816")["source_sha256"] = "" if case == "missing-original" else "0" * 64
        write_csv(root / "sources.csv", rows)
    elif case == "wrong-evidence":
        (root / EVIDENCE).write_bytes(b"independent synthetic evidence mismatch")
    write_json(root / "config.json", config)
    command = [sys.executable, str(REPO / "scripts/build_clean_manifest.py"), *arguments,
               "--allow-invalid", "--version", VERSION]
    completed = subprocess.run(command, cwd=REPO, capture_output=True)
    (root / "cli.stdout.log").write_bytes(completed.stdout)
    (root / "cli.stderr.log").write_bytes(completed.stderr)
    write_json(root / "cli-command.json", {"argv": command, "cwd": str(REPO), "returncode": completed.returncode})
    expected_exit = 2 if case == "conflicting-evidence-path" else 0
    assert completed.returncode == expected_exit, completed.stderr.decode("utf-8", errors="replace")
    directory = root / builder.DIAGNOSTIC_FOLDER / "wheat" / VERSION
    return {"root": root, "directory": directory, "config": config, "records": records,
            "mapping": entries, "command": command, "returncode": completed.returncode}


@pytest.mark.parametrize("case", CLI_ROOT_CASES)
def test_cli_source_root_survives_written_provenance_without_inventing_original_locations(tmp_path, case):
    fixture = cli_root_fixture(tmp_path, case)
    directory = fixture["directory"]
    if case == "conflicting-evidence-path":
        assert fixture["returncode"] == 2 and not directory.exists()
        assert "conflicting" in (tmp_path / "cli.stderr.log").read_text(encoding="utf-8")
        assert not (tmp_path / "data/datasets").exists()
        return
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (directory / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    invalid_root = case in {"missing", "null", "unknown", "blank", "tab"}
    expected_root = None if invalid_root else ("" if case == "empty" else "data/wheat/prepared")
    assert ("source_root" in fixture["config"]) is (case != "missing")
    if case == "null":
        assert fixture["config"]["source_root"] is None  # a real JSON null, not an omitted key
    assert provenance["source_root"] == expected_root
    assert provenance["data_root"] == "data/wheat/prepared/images"
    assert provenance["diagnostic"] is True and provenance["training_admission"] is False
    assert len(rows) == 5 and all(row["diagnostic"] and not row["trainable"] and row["usage"] == "reference" for row in rows)
    assert not (directory / "freeze.json").exists() and not (directory / "admission.jsonl").exists()
    assert not (tmp_path / "data/datasets").exists()
    statuses = {source: item["source_identity"]["ok"] for source, item in provenance["availability"]["sources"].items()}
    if invalid_root or case == "wrong-evidence":
        assert not any(statuses.values())
    elif case in {"missing-original", "wrong-original"}:
        assert statuses == {source: source != "jic-7307816" for source in WHEAT_CATALOG}
    else:
        assert all(statuses.values())
    # Read the actual written rows and root together; placeholders are not repaired into locators.
    for row in rows:
        original = rights.original_identity({**row, "source": row["source_version"], "archive": "", "member": "", "crop_box": ""},
                                           provenance, tmp_path)
        assert bool(original["path"]) is not invalid_root
