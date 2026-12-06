"""Rank existing, already-seen predictions for blinded content review.

This does not infer, relabel, delete, admit data, or assign dataset splits.
The plan stage reads CSV metadata only; sheets opens only the selected photos.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import warnings

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOTS = {
    "maize": "data/maize/sources/pretoria-field-20237613-v1/raw",
    "peanut": "data/peanut/sources/mendeley-22p2vcbxfk-v3/raw-agml",
    "tomato": "data/tomato/sources/mendeley-ngdgg79rzb-v1-taiwan/raw",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rank(rows, *, limit=8, seed="r07-20261206"):
    """Sample each source/mapped-label, independently of row ordering."""
    if not 1 <= limit <= 8:
        raise ValueError("The reviewed per-stratum cap is eight")
    strata = {}
    for row in rows:
        key = (row["crop"], row["source"], row["true"])
        strata.setdefault(key, []).append(row)
    selected, seen = [], set()
    for key, members in sorted(strata.items()):
        members = sorted(members, key=lambda r: (r["sha256"], r["path"]))
        record_count = len(members)
        unique = {}
        for row in members:
            unique.setdefault(row["sha256"], row)
        members = list(unique.values())
        errors = [r for r in members if r["true"] != r["predicted"]]
        errors.sort(key=lambda r: (-float(r["confidence"]), r["sha256"], r["path"]))
        flagged = errors[:limit]
        flagged_sha = {r["sha256"] for r in flagged}
        remainder = [r for r in members if r["sha256"] not in flagged_sha]
        remainder.sort(key=lambda r: hashlib.sha256((seed + "|" + "|".join(key) + "|" + r["sha256"]).encode()).hexdigest())
        for kind, subset in (("high_confidence_disagreement", flagged), ("sha_seeded_random_remaining", remainder[:limit])):
            for row in subset:
                if row["sha256"] in seen:
                    continue
                seen.add(row["sha256"])
                selected.append({**row, "selection": kind, "stratum_rows": len(members),
                                 "stratum_records": record_count,
                                 "random_remaining_pool": len(remainder),
                                 "random_quota": min(limit, len(remainder)),
                                 "random_design_probability_if_hash_order_uniform": min(limit, len(remainder)) / len(remainder) if remainder else None,
                                 "case_id": f"R{len(selected) + 1:04d}"})
    if len(selected) > 240:
        raise ValueError("The reviewed total cap is 240; revise the plan explicitly")
    return selected


def raw_path(row, *, root=ROOT):
    crop = row["crop"]
    value = Path(row["path"])
    if value.is_absolute():
        raise ValueError("Prediction path must be source-relative")
    if crop == "peanut":
        value = Path("data/peanut") / value
    path = (Path(root) / value).resolve()
    expected = (Path(root) / RAW_ROOTS[crop]).resolve()
    if not path.is_relative_to(expected):
        raise ValueError("Prediction path leaves the declared raw source")
    return path


def load_inputs(base):
    base = Path(base).resolve()
    provenance_path = base / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf8"))
    if len(provenance) != 3 or {x["crop"] for x in provenance} != set(RAW_ROOTS):
        raise ValueError("Only the three reviewed existing cohorts are permitted")
    rows, inputs = [], []
    for receipt in sorted(provenance, key=lambda x: x["crop"]):
        crop = receipt["crop"]
        path = base / (crop + ".csv")
        actual = sha(path)
        if actual != receipt["local_sha256"] or actual != receipt["member_sha256"]:
            raise ValueError("Saved prediction identity differs from the archived member")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            subset = list(csv.DictReader(stream))
        if len(subset) != receipt["row_count"]:
            raise ValueError("Prediction row count changed")
        for row in subset:
            rows.append({**row, "crop": crop})
        inputs.append({"crop": crop, "sha256": actual, "rows": len(subset),
                       "parent_archive": receipt["parent_archive"], "member": receipt["member"]})
    return rows, inputs, sha(provenance_path)


def write_json(path, obj):
    with Path(path).open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write("\n")


def final_metadata_index(*, root=ROOT):
    """Index current fixed final identities, including original-photo parents.

    Dataset landing pages/source names are deliberately not photo identity.
    This reads only the fixed manifest/source tables named in the registry.
    """
    root = Path(root).resolve()
    registry = root / "configs/models/workspaces.json"
    config = json.loads(registry.read_text(encoding="utf8"))
    hashes, paths, inputs = {}, {}, [{"path": str(registry), "sha256": sha(registry)}]
    visited = set()
    for task in config["tasks"].values():
        for workspace in task["workspaces"]:
            manifest = (root / workspace["manifest"]).resolve()
            if manifest in visited:
                continue
            visited.add(manifest)
            if not manifest.is_relative_to(root) or not manifest.is_file():
                raise ValueError("Fixed final manifest missing or outside project")
            inputs.append({"path": str(manifest), "sha256": sha(manifest)})
            if manifest.suffix == ".json":
                rows = json.loads(manifest.read_text(encoding="utf8"))
            else:
                with manifest.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
            sources = manifest.with_name("sources.csv")
            source_by_path = {}
            if sources.is_file():
                inputs.append({"path": str(sources), "sha256": sha(sources)})
                with sources.open(encoding="utf-8-sig", newline="") as stream:
                    for row in csv.DictReader(stream):
                        source_by_path.setdefault(row["path"], []).append(row)
            final_groups = {r.get("group", r.get("group_id")) for r in rows if r["split"] == "test"}
            final_groups -= {None, "", "unknown"}
            for row in rows:
                is_final = row["split"] == "test" or row.get("group", row.get("group_id")) in final_groups
                if not is_final:
                    continue
                parents = [row, *source_by_path.get(row["path"], [])]
                for parent in parents:
                    for field in ("sha256", "source_sha256", "original_sha256", "pixel_sha256"):
                        identity = parent.get(field, "").strip()
                        if len(identity) == 64:
                            hashes.setdefault(identity, []).append(str(manifest.relative_to(root)))
                    for field in ("source_path", "original_source_path"):
                        value = parent.get(field)
                        if value:
                            for base in (manifest.parent, root, root / "data"):
                                candidate = (base / value).resolve()
                                if candidate.is_relative_to(root):
                                    paths.setdefault(str(candidate), []).append(str(manifest.relative_to(root)))
                direct = (root / workspace["data_root"] / row["path"]).resolve()
                if direct.is_relative_to(root):
                    paths.setdefault(str(direct), []).append(str(manifest.relative_to(root)))
    return hashes, paths, inputs


def plan(base, output):
    rows, inputs, provenance_sha = load_inputs(base)
    selected = rank(rows)
    final_hashes, final_paths, final_inputs = final_metadata_index()
    for row in selected:
        row["absolute_path"] = str(raw_path(row))
        hits = set(final_hashes.get(row["sha256"], []))
        hits.update(final_hashes.get(row.get("pixel_sha256", ""), []))
        hits.update(final_paths.get(row["absolute_path"], []))
        row["protected_final_matches"] = sorted(hits)
        row["visual_eligible"] = not hits
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    value = {"scope": "seen external development diagnostic; not new final evaluation",
             "source_prediction_inputs": inputs, "provenance_sha256": provenance_sha,
             "selection": "up to eight largest-confidence disagreements and eight SHA-seeded remaining controls per source/mapped-true-label; exact SHA deduplicated",
             "selection_bias": "Not a prevalence estimate; random controls exclude the separately selected top disagreements",
             "seed": "r07-20261206", "source_rows": len(rows), "selected_rows": len(selected),
             "fixed_final_metadata_inputs": final_inputs,
             "known_protected_matches": sum(not r["visual_eligible"] for r in selected),
             "guard_limit": "Current registered fixed finals and original-photo parents/declared groups are checked; missing retired historical identity remains unknown. Collection URL is not a plant/photo identity. No independence claim.",
             "pixels_opened": 0, "code_sha256": sha(__file__), "rows": selected}
    write_json(output / "selection.json", value)
    with (output / "selection.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    return {k: v for k, v in value.items() if k != "rows"}


def sheets(selection_path, output):
    from PIL import Image, ImageOps, ImageDraw

    selection_path = Path(selection_path)
    selection = json.loads(selection_path.read_text(encoding="utf8"))
    if selection["code_sha256"] != sha(__file__) or len(selection["rows"]) > 240:
        raise ValueError("Selection code identity or photo cap changed")
    for entry in selection["fixed_final_metadata_inputs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Fixed final metadata changed after selection")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, results, pages = selection["rows"], [], []
    tile_w, tile_h, columns, per_page = 256, 240, 4, 16
    for first in range(0, len(rows), per_page):
        page = Image.new("RGB", (tile_w * columns, tile_h * 4), "#eeeeee")
        draw = ImageDraw.Draw(page)
        for offset, row in enumerate(rows[first:first + per_page]):
            if not row["visual_eligible"]:
                results.append({"case_id": row["case_id"], "decoded": False,
                                "decode_issue": "protected_final_metadata_match"})
                continue
            path = raw_path(row)
            if str(path) != row["absolute_path"] or sha(path) != row["sha256"]:
                raise ValueError("Selected original path/hash changed: " + row["case_id"])
            x, y = (offset % columns) * tile_w, (offset // columns) * tile_h
            fact = {"case_id": row["case_id"], "photo_sha256": row["sha256"]}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(path) as im:
                        fact["original_size"] = list(im.size)
                        if im.width * im.height > 25_000_000:
                            raise ValueError("Image exceeds reviewed 25MP decode cap")
                        thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (248, 212))
                        page.paste(thumb, (x + (tile_w - thumb.width) // 2, y + (212 - thumb.height) // 2))
                fact["decoded"] = True
            except (OSError, ValueError, Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
                fact.update(decoded=False, decode_issue=type(exc).__name__)
                draw.text((x + 10, y + 80), "DECODE HOLD", fill="black")
            draw.text((x + 10, y + 218), row["case_id"], fill="black")
            results.append(fact)
        name = f"blinded-{first // per_page + 1:02d}.jpg"
        page.save(output / name, quality=92)
        pages.append({"path": str((output / name).resolve()), "sha256": sha(output / name),
                      "case_ids": [r["case_id"] for r in rows[first:first + per_page]]})
    value = {"selection_sha256": sha(selection_path), "code_sha256": sha(__file__),
             "image_pixels_read": sum(r["decoded"] for r in results), "inference": False,
             "labels_changed": 0, "files_deleted": 0, "train_admission": False,
             "blinding": "Contact sheets display case IDs only, with no true/predicted labels or model confidence",
             "review_scale_limit": "Thumbnails identify gross content/organ/quality problems, not verified pathogen truth or fine lesion absence",
             "pages": pages, "images": results}
    write_json(output / "render-receipt.json", value)
    return {k: v for k, v in value.items() if k not in {"images", "pages"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "sheets"])
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "plan":
        if args.inputs is None:
            parser.error("plan requires --inputs")
        result = plan(args.inputs, args.output)
    else:
        if args.selection is None:
            parser.error("sheets requires --selection")
        result = sheets(args.selection, args.output)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
