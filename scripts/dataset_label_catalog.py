"""Read-only label/source catalog. No pixel decoder, training, admission or role assignment.

Only JSON/CSV metadata are read; image paths are checked with stat/is_file.
Dynamic output belongs in docs/local or data/review, never canonical prepared.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CROPS = ("wheat", "maize", "peanut", "tomato", "cucumber", "radish", "carrot")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def labels_of(value):
    labels = value.get("labels", [])
    return list(labels) if isinstance(labels, (list, dict)) else []


def within(root, value):
    path = (root / value.replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path outside repository: " + value)
    return path


class Catalog:
    def __init__(self, root):
        self.root = root.resolve()
        self.rows = []
        self.evidence = {}
        self.notes = []

    def metadata(self, relative, csv_file=False):
        path = within(self.root, relative)
        if not path.is_file():
            self.notes.append({"missing_metadata": relative})
            return [] if csv_file else {}
        self.evidence[relative] = {"bytes": path.stat().st_size,
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        return read_csv(path) if csv_file else read_json(path)

    def add(self, task, crop, source, label, layer, **facts):
        semantics = "crop_identity" if task == "crop_identity" else "author_condition_not_pathology_confirmation"
        if label in {"healthy", "healthy leaf"}:
            semantics = "task_specific_healthy_reference"
        elif label == "nutrition deficiency":
            semantics = "abiotic_author_category_not_pathogen_or_healthy"
        elif label in {"radish_flea_beetle", "tomato_spider_mites"}:
            semantics = "pest_damage_reference"
        self.rows.append({"namespace": f"{task}/{crop}/{source}", "task": task, "crop": crop,
                          "source": source, "label": label, "layer": layer,
                          "label_semantics":semantics,
                          "training_admission": "not_decided_by_catalog", **facts})

    def model(self, crop, bundle, *, reference_role):
        meta = self.metadata(bundle + "/metadata.json")
        if not meta:
            self.notes.append({"model_absent": crop, "bundle": bundle,
                               "meaning": "No installed package labels inferred from collection targets"})
            return
        task = "crop_identity" if crop == "all" else ("lesion_detection" if "detection" in str(meta.get("task")) else "disease_reference")
        weight_exists = within(self.root, bundle + "/weights.pt").is_file()
        for label in labels_of(meta):
            self.add(task, crop, bundle, label, "model_label", model_package_label=True,
                     model_weight_exists=weight_exists, reference_role=reference_role,
                     version=meta.get("version"), architecture=meta.get("architecture"),
                     flags={k: meta.get(k) for k in ("validated", "development_only", "development_ready", "field_verified", "release_stage")},
                     live_service_verified=False, organ="package scope; not inferred from label name",
                     count=None, count_unit="output_column", evidence=bundle + "/metadata.json")

    def prepared(self, crop, *, base=None, task="disease_reference"):
        base = base or f"data/{crop}/prepared"
        manifest = self.metadata(base + "/manifest.csv", True)
        sources = self.metadata(base + "/sources.csv", True)
        by = {r["path"]: r for r in sources}
        grouped = defaultdict(list)
        for r in manifest:
            merged = {**by.get(r["path"], {}), **r}
            grouped[r["label"]].append(merged)
        for label, rows in grouped.items():
            self.add(task, crop, base, label, "prepared_label", count=len(rows),
                     count_unit="existing_manifest_rows_not_independent_originals", model_package_label=False,
                     split_counts=dict(Counter(r["split"] for r in rows)),
                     source_counts=dict(Counter(r.get("source", "missing") for r in rows)),
                     licenses=sorted({r.get("license", "unknown") for r in rows}),
                     declared_groups=len({r["group"] for r in rows}), biological_groups=None,
                     organ_counts=dict(Counter(r.get("part") or r.get("organ") or r.get("domain") or "unknown" for r in rows)),
                     group_status="existing declared grouping; no new biological verification",
                     evidence=[base + "/manifest.csv", base + "/sources.csv"])
        # Keep author-label text when present; mapped project labels are explicitly
        # marked rather than being presented as recovered original diagnoses.
        author = defaultdict(list)
        for row in sources:
            label = row.get("source_label") or row.get("label", "unknown")
            author[row.get("source", "unknown"), label, bool(row.get("source_label"))].append(row)
        for (source, label, original_text), rows in author.items():
            self.add(task, crop, source, label, "prepared_source_label",
                     label_origin="author_text_in_source_table" if original_text else "project_mapping_author_text_missing",
                     count=len(rows), count_unit="prepared_source_table_rows_not_full_raw_source",
                     organ_counts=dict(Counter(r.get("part") or r.get("organ") or "unknown" for r in rows)),
                     licenses=sorted({r.get("license", "unknown") for r in rows}),
                     group_status="inherited source table; original/raw/member/specimen counts not interchangeable",
                     biological_groups=None, model_package_label=False, evidence=base+"/sources.csv")

    def author_rows(self, rows, *, task, crop, source, label_key, organ, licenses, evidence,
                    availability, hash_key="sha256", group_status="unknown specimen identity"):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row[label_key]].append(row)
        for label, members in grouped.items():
            hashes = {r.get(hash_key) for r in members if r.get(hash_key)}
            paths = [r.get("path") for r in members if r.get("path")]
            self.add(task, crop, source, label, "author_label", count=len(members),
                     count_unit="source_members_not_independent_specimens", organ=organ,
                     availability=availability, licenses=licenses, biological_groups=None,
                     recorded_unique_file_sha256=len(hashes) if hashes else None,
                     path_stat_present=sum(within(self.root, p).is_file() for p in paths) if paths else None,
                     group_status=group_status, model_package_label=False, evidence=evidence)


def build_catalog(root=ROOT):
    cat = Catalog(root)
    for crop in CROPS:
        cat.model(crop, f"artifacts/models/{crop}", reference_role="local_api_package_not_live_verification")
        if crop != "carrot":
            cat.prepared(crop)
        audit_path = f"data/{crop}/review/source-audit.json"
        if within(cat.root, audit_path).is_file():
            for summary in cat.metadata(audit_path).get("sources", []):
                source = summary.get("source", {})
                for label, count in summary.get("class_counts", {}).items():
                    cat.add("disease_reference", crop, source.get("id", "unknown"), label,
                            "review_indexed_author_label", count=count,
                            count_unit="source_audit_members_may_include_derived_or_unsupported",
                            organ=source.get("part", "unknown"), licenses=[source.get("license", "unknown")],
                            source_url=source.get("url"), group_status="as existing source review; no new grouping",
                            prior_source_review=source.get("hold_reason"), source_notes=source.get("notes", []),
                            model_package_label=False, availability="review_index_current_presence_not_rechecked",
                            biological_groups=None, evidence=audit_path)
    cat.model("all", "artifacts/experiments/crop-expansion/round2/internal-preview",
              reference_role="documented_current16_internal_preview_local_counterpart")
    cat.model("all", "artifacts/models/crop-identification", reference_role="old14_teacher_regression_not_current16")
    cat.prepared("all", base="data/crop-identification/expansion/round2/prepared", task="crop_identity")
    cat.model("carrot", "artifacts/experiments/carrot-disease/lr-earlystop-v2-20261130b",
              reference_role="development_detector_not_installed")
    # Seven disease tasks include two inactive tasks; prepared labels never imply deployment.
    carrot_path = "data/carrot/optima-detection/prepared/manifest.json"
    frames = cat.metadata(carrot_path)
    if frames:
        for label in sorted({r["label"] for r in frames}):
            members = [r for r in frames if r["label"] == label]
            cat.add("lesion_detection", "carrot", "optima-prepared", label, "prepared_label",
                    count=len(members), count_unit="annotated_frames", organ="leaf lesions",
                    split_counts=dict(Counter(r["split"] for r in members)),
                    licenses=sorted({r.get("license", "unknown") for r in members}),
                    model_package_label=False, biological_groups=None, evidence=carrot_path)
    # DC5 archived original members and augmented members must stay separate.
    qc = "data/crop-identification/review/mendeley-dc5r4jhbd3-v1/archive-qc/images.csv"
    dc = cat.metadata(qc, True)
    receipt_path = "data/crop-identification/sources/mendeley-dc5r4jhbd3-v1/original-intake.json"
    receipt = cat.metadata(receipt_path)
    archive_exists = bool(receipt.get("archive") and within(cat.root, receipt["archive"]).is_file())
    for kind, token in (("archive_original_members", "/Original dataset/"), ("archive_augmented_members", "/Augmented dataset/")):
        rows = [r for r in dc if token in r["member"]]
        cat.author_rows(rows, task="crop_identity", crop="multi", source="mendeley-dc5r4jhbd3-v1:"+kind,
                        label_key="source_label", organ="detached edible organ; Beans/PointedGourd taxonomy unresolved",
                        licenses=["CC BY4.0 publisher declaration"], evidence=[qc, receipt_path],
                        availability=kind if archive_exists else "metadata_archive_missing", hash_key="byte_sha256",
                        group_status="specimen IDs absent; repeated objects/size siblings and duplicate pairs retained in review")
    if not any("/Augmented dataset/" in r["member"] for r in dc):
        for directory, count in receipt.get("member_counts_by_author_directory", {}).items():
            if "/Augmented dataset/" in directory:
                cat.add("crop_identity", "multi", "mendeley-dc5r4jhbd3-v1:archive_augmented_members",
                        directory.rsplit("/",1)[-1], "author_label", count=count,
                        count_unit="derived_archive_members_not_new_observations", availability="archive_members_present" if archive_exists else "metadata_only",
                        organ="inherits original edible-organ source; no new crop class",
                        licenses=["CC BY4.0 publisher declaration"], model_package_label=False,
                        biological_groups=None, group_status="augmentation mother map unresolved; do not add to originals",
                        evidence=receipt_path)
    # Raw and resized author indexes share a lineage; target members are not new classes.
    idx_path = "data/crop-identification/sources/expansion-audit-20261127/rtx9ngb68j-inventory.json"
    idx = cat.metadata(idx_path)
    for bucket in ("Actual_dataset", "resized_images_224x224"):
        grouped = defaultdict(list)
        for f in idx.get("files", []):
            folder = idx["folders"].get(f.get("folder_id"), "").replace("\\", "/")
            if "/" + bucket + "/" in folder:
                grouped[folder.split("/")[-1]].append(f)
        for label, files in grouped.items():
            target = {"Eggplant":"eggplant", "Onion":"onion", "Potato":"potato", "Okra":"okra"}.get(label)
            local_label = target or {"Carrots":"carrot", "Radish":"radish"}.get(label)
            present = sum(within(cat.root, f"data/crop-identification/expansion/sources/mendeley-42class-v2/{local_label}/{f['filename']}").is_file() for f in files) if local_label and bucket == "Actual_dataset" else 0
            cat.add("crop_identity", "multi", "mendeley-rtx9ngb68j-v2:"+bucket, label, "author_label",
                    count=len(files), count_unit="official_index_members", original_or_derived=bucket,
                    four_target_mapping_candidate=target, path_stat_present=present,
                    availability="local_original_paths_present" if present else "metadata_only",
                    licenses=["CC BY4.0"], organ="harvested edible organ author label",
                    biological_groups=None, group_status="fileUUID is not specimenID; raw/resize related; VegNet40 overlap unresolved",
                    model_package_label=False, evidence=idx_path)
    # Pinned raw peanut mirror: path root explicit, no augmentations mixed in.
    peanut = "data/peanut/sources/mendeley-22p2vcbxfk-v3/raw-agml"
    records = cat.metadata(peanut + "/images.csv", True)
    records = [{**r, "path": peanut + "/" + r["path"]} for r in records]
    cat.author_rows(records, task="disease_reference", crop="peanut", source="22p2vcbxfk-v3:raw-agml",
                    label_key="author_label", organ="leaf reference; nutrition is abiotic, not pathogen/healthy",
                    licenses=sorted({r.get("license", "unknown") for r in records}),
                    evidence=[peanut+"/images.csv", peanut+"/source.json", peanut+"/review-group-links.csv"],
                    availability="raw_paths", group_status="manual confirmed burst links exist; unlinked files are NOT independent plants; early/late ontology/provenance hold retained")
    radish_review = "data/radish/review/visual-groups.json"
    radish = cat.metadata(radish_review)
    cat.author_rows(radish.get("records", []), task="disease_reference", crop="radish",
                    source="s973cz2jcd-v1:author-records", label_key="source_label", organ="detached leaf",
                    licenses=sorted({r.get("license", "unknown") for r in radish.get("records", [])}),
                    evidence=radish_review, availability="raw_paths",
                    group_status="author records include exact duplicates; uniqueSHA differs from member count; conservative review groups not plantIDs; mosaic not automatically a training class")
    maize = "data/maize/review/class-expansion-existing.csv"
    records = [r for r in cat.metadata(maize, True) if r.get("source") == "mendeley-w56xxnykcc-v1" and r.get("source_label") == "bipolaris"]
    cat.author_rows(records, task="disease_reference", crop="maize", source="w56xxnykcc-v1:bipolaris",
                    label_key="source_label", organ="leaf", licenses=["CC BY4.0"], evidence=maize,
                    availability="raw_paths", hash_key="pixel_sha256", group_status="author fieldN1/N3; no specimenIDs; member and unique file counts reported separately from provider metadata, not independent leaves")
    provider = cat.metadata("data/maize/sources/mendeley-w56xxnykcc-v1/source.json")
    for row in cat.rows:
        if row["source"] == "w56xxnykcc-v1:bipolaris":
            files = [f for f in provider.get("files", []) if f["filename"].startswith("bipolaris_")]
            row["recorded_unique_file_sha256"] = len({f["content_details"]["sha256_hash"] for f in files})
            row["author_disease_name"] = "Bipolaris maydis; mapping is nomenclature, not pathology confirmation"
    # PlantSeg labels, raw availability and prior conflict decisions; never count masks as photos.
    ps = "data/carrot/sources/plantseg"
    metadata = ps + "/original/plantseg/Metadata.csv"
    records = [r for r in cat.metadata(metadata, True) if r.get("Plant") == "Carrot"]
    index = cat.metadata(ps + "/zip-index.json")
    by_name = {Path(e["name"]).name:e["name"] for e in index.get("entries", []) if "/images/" in e["name"]}
    records = [{**r, "path":ps + "/original/" + by_name[r["Name"]]} for r in records if r["Name"] in by_name]
    cat.author_rows(records, task="lesion_segmentation", crop="carrot", source="plantseg-17719108",
                    label_key="Disease", organ="leaf for blights; root for cavity; metadata inference, not fresh visual verification",
                    licenses=["CC BY-NC4.0 dataset declaration; upstream per-image rights unresolved"], evidence=[metadata, ps+"/zip-index.json"],
                    availability="extracted_paths_or_index", group_status="internet origins; sourceURL and authorSplit preserved; no specimenIDs; masks are not independent images")
    visual = cat.metadata("docs/local/v2-2026-12-06-iteration/p03-source-visual-facts.json")
    cat.notes.append({"plantseg_existing_conflicts": {k:visual.get(k) for k in ["metadata_conflict_hold_count", "important_fact_holds", "upstream_rights_verified", "independent_plants_or_leaves"]}, "evidence":"docs/local/v2-2026-12-06-iteration/p03-source-visual-facts.json"})
    # Collection targets remain a separate layer, even when names coincide with package labels.
    for crop in CROPS:
        relative = f"configs/datasets/targets-v2/{crop}.json"
        for target in cat.metadata(relative).get("targets", []):
            cat.add("collection_target", crop, relative, target["target_id"], "collection_target",
                    model_package_label=False, count=None, kind=target.get("kind"),
                    organ=target.get("organ_scope"), evidence=relative,
                    status="target_only_not_support", label_name=target.get("name_zh"))
    # Accessible metadata-only sources do not imply that all advertised classes
    # exist locally. Preserve the known empty target query as a separate fact.
    candidate_registry = cat.metadata("configs/datasets/v2-candidates.json")
    for source in candidate_registry.get("sources", []):
        cat.notes.append({"candidate_registry_record":source, "meaning":"registry only; not image presence or training admission"})
    species_path = "data/crop-identification/sources/plantnet-300k-v2/species_metadata.csv"
    species = cat.metadata(species_path, True)
    for crop, aliases in {"eggplant":["Solanum melongena"], "onion":["Allium cepa"],
                          "potato":["Solanum tuberosum"], "okra":["Abelmoschus esculentus","Hibiscus esculentus"]}.items():
        found = [r for r in species if any(a.casefold() in r.get("full_species", "").casefold() for a in aliases)]
        cat.add("crop_identity", crop, "plantnet300K-v2", crop, "metadata_target_query",
                count=len(found), count_unit="matching_species_metadata_rows_not_images",
                status="metadata_match" if found else "not_found_in_fixed_species_table",
                queried_names=aliases, model_package_label=False, evidence=species_path)
    models = [r for r in cat.rows if r["layer"] == "model_label"]
    local_disease = {crop:[r["label"] for r in models if r["crop"] == crop and r["reference_role"] == "local_api_package_not_live_verification"] for crop in CROPS}
    return {"schema_version":1, "generated_at_utc":datetime.now(timezone.utc).isoformat(),
            "policy":"Facts only. Original/derived/member/group counts differ. No admission, cleaning, relabel, split, training, download or live deployment claim. Healthy is task-scoped; organ is not a crop class.",
            "rows":cat.rows, "evidence":cat.evidence, "notes":cat.notes,
            "model_scope_summary":{"local_disease_package_labels":local_disease,
                "current16_reference_labels":[r["label"] for r in models if r["reference_role"] == "documented_current16_internal_preview_local_counterpart"],
                "interpretation":"Local reference metadata only. Old14 teacher and development detector are separately tagged; never sum all model_label rows as current service support. Missing radish/carrot installed packages do not erase prepared candidate labels."},
            "counts_by_layer":dict(Counter(r["layer"] for r in cat.rows)),
            "scope_limit":"Focused metadata adapters, not an exhaustive disk or cloud scan. Missing metadata is reported; model package labels require package metadata, never targets. No final image bytes read."}


def write_catalog(root, output, catalog):
    output = output.resolve()
    if not any(output.is_relative_to((root / p).resolve()) for p in ("docs/local", "data/review")):
        raise ValueError("Dynamic output must be under docs/local or data/review")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(catalog, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    table = output.with_name(output.stem + "-table.csv")
    fields = ["namespace", "layer", "label", "label_semantics", "count", "count_unit", "availability", "path_stat_present", "organ", "licenses", "declared_groups", "group_status"]
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in catalog["rows"]:
            writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row.get(k),(list,dict)) else row.get(k) for k in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_catalog(ROOT, args.output, build_catalog(ROOT))


if __name__ == "__main__":
    main()
