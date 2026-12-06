import csv
import json
from pathlib import Path

import pytest

from scripts.dataset_label_catalog import Catalog, build_catalog, write_catalog


def put(root, path, value):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value), encoding="utf-8")
    return target


def put_csv(root, path, rows):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def test_target_does_not_become_model_support(tmp_path):
    put(tmp_path, "configs/datasets/targets-v2/maize.json", {
        "targets":[{"target_id":"maize_new_disease", "kind":"disease", "organ_scope":["leaf"]}]})
    result = build_catalog(tmp_path)
    target = next(r for r in result["rows"] if r["label"] == "maize_new_disease")
    assert target["layer"] == "collection_target"
    assert target["model_package_label"] is False
    assert not any(r["layer"] == "model_label" for r in result["rows"])


def test_healthy_scoped_by_task_and_model_requires_metadata(tmp_path):
    cat = Catalog(tmp_path)
    for crop in ("maize", "peanut"):
        bundle = f"artifacts/models/{crop}"
        put(tmp_path, bundle+"/metadata.json", {"labels":["healthy"], "version":"fixture"})
        cat.model(crop, bundle, reference_role="fixture")
    assert len({r["namespace"] for r in cat.rows}) == 2
    assert all(r["model_weight_exists"] is False for r in cat.rows)


def test_original_and_augmented_members_never_added_together(tmp_path):
    qc = "data/crop-identification/review/mendeley-dc5r4jhbd3-v1/archive-qc/images.csv"
    put_csv(tmp_path,qc,[
        {"member":"x/Original dataset/Eggplant/a.jpg","source_label":"Eggplant","byte_sha256":"a"*64},
        {"member":"x/Augmented dataset/Augmented eggplant/a.jpg","source_label":"Augmented eggplant","byte_sha256":"b"*64}])
    put(tmp_path,"data/crop-identification/sources/mendeley-dc5r4jhbd3-v1/original-intake.json",{"archive":"source.zip"})
    (tmp_path/"source.zip").write_bytes(b"not a real archive; metadata adapter must not open it")
    result = build_catalog(tmp_path)
    original = next(r for r in result["rows"] if r["source"].endswith(":archive_original_members"))
    augmented = next(r for r in result["rows"] if r["source"].endswith(":archive_augmented_members"))
    assert original["count"] == augmented["count"] == 1
    assert original["namespace"] != augmented["namespace"]
    assert original["biological_groups"] is None


def test_no_image_decode_or_image_byte_hash(tmp_path):
    image = tmp_path/"source.jpg"
    image.write_bytes(b"deliberately invalid image")
    cat = Catalog(tmp_path)
    cat.author_rows([{"label":"leaf", "path":"source.jpg", "sha256":"a"*64}],
                    task="disease", crop="x", source="fixture", label_key="label",
                    organ="leaf", licenses=["unknown"], evidence="fixture.csv", availability="raw_paths")
    assert cat.rows[0]["path_stat_present"] == 1
    assert cat.rows[0]["recorded_unique_file_sha256"] == 1
    assert image.read_bytes() == b"deliberately invalid image"


def test_dynamic_output_cannot_modify_canonical_manifest(tmp_path):
    result = {"rows":[]}
    with pytest.raises(ValueError, match="Dynamic output"):
        write_catalog(tmp_path, tmp_path/"data/maize/prepared/manifest.json", result)
    output = tmp_path/"docs/local/catalog.json"
    write_catalog(tmp_path,output,result)
    assert output.exists() and output.with_name("catalog-table.csv").exists()


def test_augmentation_receipt_and_abiotic_category(tmp_path):
    put(tmp_path,"data/crop-identification/sources/mendeley-dc5r4jhbd3-v1/original-intake.json",{
        "member_counts_by_author_directory":{"x/Augmented dataset/Augmented Eggplant":5}})
    result = build_catalog(tmp_path)
    augmented = next(r for r in result["rows"] if r["source"].endswith(":archive_augmented_members"))
    assert augmented["count"] == 5
    assert augmented["availability"] == "metadata_only"
    cat = Catalog(tmp_path)
    cat.add("disease_reference","peanut","fixture","nutrition deficiency","author_label")
    assert cat.rows[0]["label_semantics"] == "abiotic_author_category_not_pathogen_or_healthy"
