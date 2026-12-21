"""Propose archive-backed cohorts from pinned metadata, never admit training data.

No image/archive payload is opened here. The output is deliberately confined to
docs/local and every new row retains training_admission=false. A proposal and its
bounded fingerprint scope still need an independent admission review.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
TUPLE = ("path", "label", "group", "sha256", "split")
ROLE_RANK = {"train": 0, "val": 1, "test": 2}
REFERENCE_ONLY_SOURCES = frozenset({"plantdoc-github"})
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
FIELDS = (*TUPLE, "crop", "source", "source_label", "source_split", "archive", "member",
          "crop_box", "view_id", "bytes", "physical_component", "role_component", "role_basis",
          "domain", "proposal_status", "exclusion_reasons", "lineage_roles", "near_candidate",
          "organ", "label_truth_basis", "license", "rights_status", "auto_screened_pending_human",
          "training_admission")

# Deliberately closed author-label proxies. Generic rust/blight/leaf labels are
# absent; an input mapping cannot silently reinterpret them as a finer disease.
STRICT_LABELS = {
    "fieldplant-rf-v11": {
        "Corn Healthy": ("maize", "healthy"),
        "Corn Gray leaf spot": ("maize", "maize_gray_leaf_spot"),
        "Tomato healthy": ("tomato", "healthy"),
        "Tomato leaf mosaic virus": ("tomato", "tomato_mosaic"),
    },
    "plantwild_v1": {
        "corn gray leaf spot": ("maize", "maize_gray_leaf_spot"),
        "corn northern leaf blight": ("maize", "maize_northern_blight"),
        "tomato bacterial leaf spot": ("tomato", "tomato_bacterial_spot"),
        "tomato early blight": ("tomato", "tomato_early_blight"),
        "tomato late blight": ("tomato", "tomato_late_blight"),
        "tomato leaf mold": ("tomato", "tomato_leaf_mold"),
        "tomato mosaic virus": ("tomato", "tomato_mosaic"),
        "tomato septoria leaf spot": ("tomato", "tomato_septoria_leaf_spot"),
        "tomato yellow leaf curl virus": ("tomato", "tomato_yellow_leaf_curl"),
    },
    "leafnet2-main": {
        "Maize___Cercospora_leaf_spot Gray_leaf_spot": ("maize", "maize_gray_leaf_spot"),
        "Maize___Common_rust_": ("maize", "maize_common_rust"),
        "Maize___Healthy": ("maize", "healthy"),
        "Maize___Northern_Leaf_Blight": ("maize", "maize_northern_blight"),
        "Tomato___Bacterial_spot": ("tomato", "tomato_bacterial_spot"),
        "Tomato___Early_blight": ("tomato", "tomato_early_blight"),
        "Tomato___Late_blight": ("tomato", "tomato_late_blight"),
        "Tomato___Leaf_Mold": ("tomato", "tomato_leaf_mold"),
        "Tomato___Septoria_leaf_spot": ("tomato", "tomato_septoria_leaf_spot"),
        "Tomato___Spider_mites_Two-spotted_spider_mite": ("tomato", "tomato_spider_mites"),
        "Tomato___Target_Spot": ("tomato", "tomato_target_spot"),
        "Tomato___Yellow_Leaf_Curl_Virus": ("tomato", "tomato_yellow_leaf_curl"),
        "Tomato___mosaic_virus": ("tomato", "tomato_mosaic"),
        "Tomato___Healthy": ("tomato", "healthy"),
    },
}
STRICT_LABELS["plantwild_v2"] = STRICT_LABELS["plantwild_v1"]


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def inside(root: Path, value: str) -> Path:
    result = (root / value).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Path outside repository: {value}")
    return result


def verify_pin(root: Path, spec: dict) -> int:
    """Verify exactly a sealed prefix, ignoring a writer's append-only tail."""
    path = inside(root, spec["path"])
    size = spec.get("prefix_bytes", path.stat().st_size)
    if type(size) is not int or size < 0 or size > path.stat().st_size:
        raise ValueError("Invalid sealed prefix length")
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        remaining = size
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))
            if not block:
                raise ValueError("Pinned input was truncated")
            sha.update(block)
            remaining -= len(block)
        if "prefix_bytes" in spec and size:
            stream.seek(size - 1)
            if stream.read(1) != b"\n":
                raise ValueError("Sealed JSONL prefix ends inside a record")
    if sha.hexdigest() != spec["sha256"]:
        raise ValueError(f"Input SHA256 differs: {spec['path']}")
    return size


def pinned_jsonl(root: Path, spec: dict):
    size = verify_pin(root, spec)
    count = 0
    with inside(root, spec["path"]).open("rb") as stream:
        remaining = size
        while remaining:
            line = stream.readline(min(remaining, 8 * 1024 * 1024))
            remaining -= len(line)
            if not line or (remaining and not line.endswith(b"\n")):
                raise ValueError("Oversized or incomplete metadata record")
            if line.strip():
                count += 1
                yield json.loads(line)
    if "records" in spec and count != spec["records"]:
        raise ValueError("Pinned JSONL record count differs")


def pinned_bytes(root: Path, spec: dict) -> bytes:
    size = verify_pin(root, spec)
    with inside(root, spec["path"]).open("rb") as stream:
        return stream.read(size)


class Components:
    def __init__(self, count: int):
        self.parent = list(range(count))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def join(self, left: int, right: int):
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[max(left, right)] = min(left, right)


class NearIndex:
    """Exact Hamming-radius lookup using the pigeonhole principle.

    Radius r permits at most r changed bits. Splitting a 64-bit hash into r+1
    disjoint bands guarantees that every qualifying pair shares a whole band.
    Buckets only generate candidates; the full bit_count comparison is decisive.
    This changes the metadata lookup cost, not the pHash acceptance criterion.
    """

    def __init__(self, radius: int):
        self.radius = radius
        count = radius + 1
        self.bands = []
        offset = 0
        for index in range(count):
            width = 64 // count + (index < 64 % count)
            self.bands.append((offset, (1 << width) - 1, defaultdict(set)))
            offset += width
        self.values: list[int] = []
        self.keys: list[list[str]] = []
        self.locations: dict[int, int] = {}

    def add(self, value: int, key: str):
        if value in self.locations:
            self.keys[self.locations[value]].append(key)
            return
        ordinal = len(self.values)
        self.values.append(value)
        self.keys.append([key])
        self.locations[value] = ordinal
        for offset, mask, buckets in self.bands:
            buckets[(value >> offset) & mask].add(ordinal)

    def query(self, value: int, radius: int) -> dict[str, int]:
        if radius != self.radius:
            raise ValueError("Near index radius changed after construction")
        candidates = set()
        for offset, mask, buckets in self.bands:
            candidates.update(buckets.get((value >> offset) & mask, ()))
        result = {}
        for ordinal in candidates:
            distance = (self.values[ordinal] ^ value).bit_count()
            if distance <= radius:
                for key in self.keys[ordinal]:
                    result[key] = min(distance, result.get(key, 65))
        return result


def uuids(values) -> set[str]:
    return {match.lower() for value in values if isinstance(value, str) for match in UUID.findall(value)}


def phashes(record: dict) -> list[int]:
    values = record.get("phash")
    if not isinstance(values, list) or len(values) != 4:
        return []
    if any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-fA-F]{16}", v) for v in values):
        return []
    return [int(v, 16) for v in values]


def near_variants(record: dict, view: dict | None = None) -> set[int]:
    """All pHash variants a record contributes to near-duplicate lookup.

    Every variant is both queried and indexed on both sides of a comparison, so
    a pair is judged by its minimum Hamming distance over all variant pairs.
    """
    return set(phashes(record)) | set(phashes(view) if view else [])


def normalized_role(value) -> str:
    value = str(value or "").lower()
    return "val" if value in {"valid", "validation"} else value if value in ROLE_RANK else ""


def capture_tokens(meta: dict) -> set[str]:
    """Broader role-only relations; they are not same-leaf label evidence."""
    tokens = set()
    for field in ("parent_frame_id", "observation_id", "sequence_id", "capture_group"):
        value = meta.get(field)
        if isinstance(value, str) and value and value.lower() not in {"unknown", "unassigned"}:
            tokens.add(f"{field}:{value}")
    value = meta.get("source_capture_identity")
    if isinstance(value, str) and value and value.lower() not in {"unknown", "unassigned"}:
        tokens.add(f"capture:{meta.get('source_family', meta.get('source', ''))}:{value}")
    for field in ("original_url", "source_url"):
        value = meta.get(field)
        if not isinstance(value, str):
            continue
        parsed = urlsplit(value)
        if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
            # Keep the query: different article IDs on the same endpoint are
            # different pages. Scheme/fragment do not identify a different page.
            tokens.add("webpage:" + parsed.netloc.lower() + parsed.path.rstrip("/")
                       + ("?" + parsed.query if parsed.query else ""))
    return tokens


def hash_role(component_identity: str, seed: int = 42) -> str:
    # Intentionally contains no task, label, crop or source: M2/M3 can reuse the
    # same frozen global role ledger without choosing different splits.
    value = int(digest(f"{seed}:{component_identity}".encode())[:16], 16)
    return "train" if value < 0.8 * 2**64 else "val" if value < 0.9 * 2**64 else "test"


def iou(left: list[int], right: list[int]) -> float:
    width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / max(1, left_area + right_area - intersection)


def field_view(record: dict) -> tuple[dict | None, set[str]]:
    """Choose the largest admissible author box, before disease label mapping."""
    reasons: set[str] = set()
    views = record.get("box_views", [])
    if (record.get("all_box_overlap_checks_complete") is not True
            or record.get("any_box_possible_protected_overlap") is not False):
        reasons.add("field_box_protection_not_cleared")
    if not views:
        return None, reasons | {"no_author_leaf_box"}
    valid = []
    width, height = record.get("width", 0), record.get("height", 0)
    for view in views:
        box = view.get("pixel_xyxy_after_exif")
        if view.get("status") != "ok" or not isinstance(box, list) or len(box) != 4:
            reasons.add("field_box_status_not_cleared")
            continue
        if view.get("overlap_check_complete") is not True or view.get("possible_protected_overlap") is not False:
            reasons.add("field_box_protection_not_cleared")
        if any(type(v) is not int for v in box) or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
            reasons.add("invalid_author_box_geometry")
            continue
        short = min(box[2] - box[0], box[3] - box[1])
        area = (box[2] - box[0]) * (box[3] - box[1])
        near_border = (box[0] < width * .005 or box[1] < height * .005
                       or box[2] > width * .995 or box[3] > height * .995)
        if short < 96 or area < width * height * .005 or view.get("clipped_to_parent") is not False or near_border:
            continue
        valid.append((area, box, view))
    for index, left in enumerate(views):
        for right in views[index + 1:]:
            if (left.get("source_label") != right.get("source_label")
                    and isinstance(left.get("pixel_xyxy_after_exif"), list)
                    and isinstance(right.get("pixel_xyxy_after_exif"), list)
                    and len(left["pixel_xyxy_after_exif"]) == len(right["pixel_xyxy_after_exif"]) == 4
                    and iou(left["pixel_xyxy_after_exif"], right["pixel_xyxy_after_exif"]) > .85):
                reasons.add("conflicting_author_boxes_iou_gt_085")
    if not valid:
        return None, reasons | {"no_box_passes_96px_area_border_policy"}
    selected = min(valid, key=lambda item: (-item[0], item[1], item[2].get("box_index", 0)))[2]
    return selected, reasons


def check_mappings(plan: dict, labels: dict[str, list[str]]):
    for crop, sources in plan["mappings"].items():
        if crop not in labels:
            raise ValueError("Mapping crop has no pinned base recipe")
        for source, mapping in sources.items():
            for raw, label in mapping.items():
                if label not in labels[crop]:
                    raise ValueError("Mapping label outside pinned task taxonomy")
                if source == "pdr2018-packaged":
                    raise ValueError("PDR2018 taxonomy is unverified and cannot be mapped")
                if source in STRICT_LABELS and STRICT_LABELS[source].get(raw) != (crop, label):
                    raise ValueError(f"Forbidden fine-grained author-label mapping: {source}/{raw}")


def load_bases(root: Path, plan: dict) -> tuple[dict, dict, list[dict]]:
    bases, labels, input_pins = {}, {}, []
    for crop, config_spec in plan["base_configs"].items():
        config = json.loads(pinned_bytes(root, config_spec))
        input_pins.append(config_spec)
        labels[crop] = config["labels"]
        manifest = {"path": config["manifest"], "sha256": config["manifest_sha256"]}
        sources = config["source_metadata"]
        raw = pinned_bytes(root, manifest).decode("utf-8-sig")
        source_rows = list(csv.DictReader(StringIO(pinned_bytes(root, sources).decode("utf-8-sig"))))
        by_tuple = {tuple(row.get(k, "") for k in TUPLE): row for row in source_rows}
        reader = csv.DictReader(StringIO(raw))
        rows = list(reader)
        if len(by_tuple) != len(source_rows):
            raise ValueError("Duplicate legacy source tuple")
        for row in rows:
            if set(TUPLE) - row.keys() or row["label"] not in labels[crop] or normalized_role(row["split"]) != row["split"]:
                raise ValueError("Invalid legacy manifest tuple")
            key = tuple(row[k] for k in TUPLE)
            if key not in by_tuple:
                raise ValueError("Legacy source row does not preserve manifest tuple")
        bases[crop] = {"rows": rows, "fields": reader.fieldnames, "sources": by_tuple}
        input_pins.extend([manifest, sources])
    return bases, labels, input_pins


def cached_old_fingerprints(root: Path, specs: list[dict]) -> dict[str, dict]:
    by_sha = {}
    for spec in specs:
        if spec.get("format") == "intake_records":
            records = json.loads(pinned_bytes(root, spec))["records"]
        else:
            records = pinned_jsonl(root, spec)
        for record in records:
            allowed = {"downloaded"} if spec.get("format") == "intake_records" else {"ok"}
            sha = record.get("sha256", "")
            if record.get("status") not in allowed or not HEX64.fullmatch(sha) or not phashes(record):
                continue
            if sha in by_sha and by_sha[sha]["phash"] != record["phash"]:
                raise ValueError("Old fingerprint caches disagree for one raw SHA")
            by_sha[sha] = record
    return by_sha


def build_proposal(root: Path, plan: dict, progress=None) -> tuple[dict, dict, list[dict]]:
    """Read only sealed metadata; return proposals without any filesystem writes."""
    bases, labels, pins = load_bases(root, plan)
    check_mappings(plan, labels)
    additional_reference_sources = plan.get("reference_only_sources", [])
    if (not isinstance(additional_reference_sources, list)
            or any(not isinstance(value, str) or not value for value in additional_reference_sources)):
        raise ValueError("Reference-only sources must be an explicit list of source IDs")
    reference_only_sources = REFERENCE_ONLY_SOURCES | set(additional_reference_sources)
    for evidence in plan.get("protected_scope_evidence", []):
        verify_pin(root, evidence)
    if plan.get("seed", 42) != 42:
        raise ValueError("This proposal protocol fixes the global split seed at 42")
    radius = plan.get("phash_radius", 6)
    if type(radius) is not int or not 0 <= radius <= 8:
        raise ValueError("Invalid reviewed near-candidate radius")
    index_spec = plan["image_index"]
    fps = {}
    for segment in plan["fingerprint_segments"]:
        if segment.get("complete") is not True or segment.get("index_sha256") != index_spec["sha256"]:
            raise ValueError("Fingerprint segment is not sealed to this image index")
        for record in pinned_jsonl(root, segment):
            key = (record["archive"], record["member"])
            if key in fps and fps[key] != record:
                raise ValueError("Fingerprint segments disagree for one member")
            fps[key] = record
    if progress:
        progress("sealed_fingerprints_loaded", members=len(fps))
    indexed = defaultdict(list)
    for row in pinned_jsonl(root, index_spec):
        key = (row["archive"], row["member"])
        if key in fps:
            indexed[key].append(row)
    if set(fps) - indexed.keys():
        raise ValueError("Fingerprint member absent from pinned image index")
    if progress:
        progress("sealed_index_joined", members=len(indexed))
    entries = []
    for key, fp in sorted(fps.items()):
        for meta in indexed[key]:
            entries.append({"meta": meta, "fp": fp, "key": key, "reasons": set(), "old_roles": set()})

    # Physical proximity is kept separate from broader capture/frame groups:
    # different diseased leaves in one frame can share a role without a label conflict.
    physical, roles = Components(len(entries)), Components(len(entries))
    exact_tokens, frame_tokens, uuid_tokens = {}, {}, {}
    near_tree, near_edges = NearIndex(radius), 0
    for index, entry in enumerate(entries):
        meta, fp = entry["meta"], entry["fp"]
        sha = fp.get("sha256", "")
        entry["sha"] = sha
        source = meta["source"]
        entry["source"] = source
        if source in reference_only_sources:
            entry["reasons"].add("whole_source_reference_only")
        entry["view"], view_reasons = field_view(fp) if source == "fieldplant-rf-v11" else (None, set())
        entry["reasons"].update(view_reasons)
        raw_label = entry["view"].get("source_label") if entry["view"] else meta.get("source_label")
        entry["raw_label"] = raw_label
        entry["mapped"] = [(crop, maps[source][raw_label]) for crop, maps in plan["mappings"].items()
                           if source in maps and raw_label in maps[source]]
        if fp.get("status") != "ok" or not HEX64.fullmatch(sha) or not phashes(fp):
            entry["reasons"].add("fingerprint_status_not_cleared")
        if (fp.get("overlap_check_complete") is not True or fp.get("possible_protected_overlap") is not False
                or fp.get("reported_sha_matches") is not True or fp.get("protected_sha_matches")
                or fp.get("protected_phash_candidates") or fp.get("protected_uuid_lineage_candidates")):
            entry["reasons"].add("protected_comparison_not_cleared")
        if meta.get("published_caption_eval_membership") is True or fp.get("published_caption_eval_membership") is True:
            entry["reasons"].add("published_caption_eval_protected")
        if source == "pdr2018-packaged":
            entry["reasons"].add("pdr2018_author_taxonomy_unverified")
        if source == "leafnet2-main" and len(set(meta.get("same_bytes_raw_folder_labels", []))) > 1:
            entry["reasons"].add("leafnet_same_bytes_author_folder_conflict")
        if meta.get("organ_exclusion"):
            entry["reasons"].add("source_organ_exclusion")
        if sha:
            if sha in exact_tokens:
                physical.join(index, exact_tokens[sha])
            exact_tokens[sha] = index
        ids = uuids([meta.get("member"), *(meta.get("raw_filenames_sample") or [])])
        entry["uuids"] = ids
        for identity in ids:
            if identity in uuid_tokens:
                physical.join(index, uuid_tokens[identity])
            uuid_tokens[identity] = index
        parent = meta.get("parent_frame_id")
        if not parent and source == "fieldplant-rf-v11":
            parent = "fieldplant:" + re.split(r"\.rf\.", Path(meta["member"]).name, maxsplit=1)[0]
        entry["parent"] = parent
        entry["capture_tokens"] = capture_tokens(dict(meta, parent_frame_id=parent))
        for token in entry["capture_tokens"]:
            if token in frame_tokens:
                roles.join(index, frame_tokens[token])
            frame_tokens[token] = index
        # One edge per pair: several variant pairs of the same two entries can
        # fall inside the radius, so keep the closest distance for each peer.
        entry["near_peers"] = {}
        for variant in near_variants(fp, entry["view"]):
            for other, distance in near_tree.query(variant, radius).items():
                peer = int(other)
                if distance < entry["near_peers"].get(peer, radius + 1):
                    entry["near_peers"][peer] = distance
        for peer in entry["near_peers"]:
            physical.join(index, peer)
            near_edges += 1
        # Every variant of every view is stored. The mirror/flip family is not
        # closed under the radius: two images can agree only on a non-first
        # variant pair, and a first-variant-only tree compares asymmetrically.
        for variant in near_variants(fp, entry["view"]):
            near_tree.add(variant, str(index))

    physical_members = defaultdict(list)
    for index in range(len(entries)):
        physical_members[physical.find(index)].append(index)
        roles.join(index, physical.find(index))
    role_members = defaultdict(list)
    for index in range(len(entries)):
        role_members[roles.find(index)].append(index)
    if progress:
        progress("global_components_built", physical=len(physical_members), role_groups=len(role_members))

    old_cache = cached_old_fingerprints(root, plan.get("old_train_fingerprints", []))
    old_sha_roles, old_uuid_roles, old_capture_roles = defaultdict(set), defaultdict(set), defaultdict(set)
    old_tree = NearIndex(radius)
    old_row_roles, old_coverage = {}, {}
    for crop, base in bases.items():
        covered, total = 0, 0
        for number, row in enumerate(base["rows"]):
            source = base["sources"][tuple(row[k] for k in TUPLE)]
            aliases = {row["sha256"], source.get("source_sha256", "")} - {""}
            token = f"{crop}:{number}"
            role = f"legacy_{row['split']}"
            old_row_roles[token] = role
            for sha in aliases:
                old_sha_roles[sha].add(role)
            for identity in uuids([row["path"], source.get("source_path"), source.get("component_member_paths")]):
                old_uuid_roles[identity].add(role)
            for identity in capture_tokens(source):
                old_capture_roles[identity].add(role)
            available = [old_cache[sha] for sha in sorted(aliases) if sha in old_cache]
            if row["split"] == "train":
                total += 1
                covered += bool(available)
            for fingerprint in available:
                for variant in near_variants(fingerprint):
                    old_tree.add(variant, token)
        old_coverage[crop] = {"train_rows": total, "train_rows_with_cached_phash": covered,
                              "complete": covered == total}
    all_old_train_covered = all(item["complete"] for item in old_coverage.values())
    if progress:
        progress("legacy_fingerprint_coverage", tasks=old_coverage)
    for entry in entries:
        entry["old_roles"].update(old_sha_roles.get(entry["sha"], set()))
        for identity in entry["uuids"]:
            entry["old_roles"].update(old_uuid_roles.get(identity, set()))
        for identity in entry["capture_tokens"]:
            entry["old_roles"].update(old_capture_roles.get(identity, set()))
        for variant in near_variants(entry["fp"], entry["view"]):
            for token in old_tree.query(variant, radius):
                entry["old_roles"].add(old_row_roles[token])

    # Component-level holds propagate exact/near/UUID aliases. Broad frame groups
    # propagate protection roles, but do not turn different leaves into one label.
    for members in physical_members.values():
        mapped = {label for i in members for label in entries[i]["mapped"]}
        reasons = set().union(*(entries[i]["reasons"] for i in members))
        if len(mapped) > 1:
            reasons.add("physical_or_near_component_label_conflict")
        for i in members:
            entries[i]["reasons"].update(reasons)
    role_ledger = []
    for members in role_members.values():
        identity = min(entries[i]["sha"] or ("locator:" + "!/".join(entries[i]["key"])) for i in members)
        group = "archive-component:" + digest(identity.encode())[:24]
        authored = {normalized_role(entries[i]["meta"].get("source_split")) for i in members
                    if entries[i]["source"] in plan.get("author_split_sources", [])}
        authored.discard("")
        role = max(authored, key=ROLE_RANK.get) if authored else hash_role(identity, plan.get("seed", 42))
        basis = "author_split_more_protective_inheritance" if authored else "global_component_seed42_sha80_10_10"
        inherited = set().union(*(entries[i]["old_roles"] for i in members))
        protection = set()
        if any(entries[i]["fp"].get("possible_protected_overlap") is True for i in members):
            protection.add("protected_eval_candidate")
        if any("published_caption_eval_protected" in entries[i]["reasons"] for i in members):
            protection.add("published_caption_eval")
        group_reasons = set()
        reference_sources = {entries[i]["source"] for i in members} & reference_only_sources
        if reference_sources:
            # This is a hold on an existing role component, not a new physical
            # edge. Different leaves from the same reference webpage stay
            # separate physical components while all new aliases remain held.
            group_reasons.add("whole_source_reference_only")
        if len(authored) > 1:
            group_reasons.add("author_split_component_conflict")
        if inherited:
            group_reasons.add("old_base_exact_uuid_or_near_ancestor")
        if any("published_caption_eval_protected" in entries[i]["reasons"] for i in members):
            group_reasons.add("caption_eval_component_protected")
        if any("protected_comparison_not_cleared" in entries[i]["reasons"] for i in members):
            group_reasons.add("protected_group_not_cleared")
        for i in members:
            entries[i].update(role=role, group=group, role_basis=basis, inherited=inherited, protection_roles=protection)
            entries[i]["reasons"].update(group_reasons)
            if role in {"val", "test"} and not all_old_train_covered:
                entries[i]["reasons"].add("old_supervised_train_ancestry_not_cleared")
        role_ledger.append({"component": group, "identity": identity, "proposed_role": role,
                            "basis": basis, "author_roles": sorted(authored), "legacy_roles": sorted(inherited),
                            "protected_roles": sorted(protection),
                            "reference_only_sources": sorted(reference_sources),
                            "members": len(members), "training_admission": False})

    # A raw parent is unique even if multiple author boxes or .rf export siblings
    # exist. Pick geometry first, then select a deterministic one-view representative.
    field_parents = defaultdict(list)
    for index, entry in enumerate(entries):
        if entry["source"] == "fieldplant-rf-v11" and entry["view"]:
            field_parents[entry["parent"] or entry["key"]].append(index)
    for members in field_parents.values():
        def area_key(i):
            box = entries[i]["view"]["pixel_xyxy_after_exif"]
            return (-(box[2] - box[0]) * (box[3] - box[1]), entries[i]["key"], box)
        winner = min(members, key=area_key)
        for i in members:
            if i != winner:
                entries[i]["reasons"].add("field_parent_already_has_one_author_view")
    for members in physical_members.values():
        eligible = [i for i in members if entries[i]["mapped"] and not entries[i]["reasons"]]
        if len(eligible) > 1:
            # v1 is preferred over its re-release; selection never chooses a
            # different split to preserve extra images or balance a sparse class.
            winner = min(eligible, key=lambda i: (entries[i]["source"] != "plantwild_v1", entries[i]["key"]))
            for i in eligible:
                if i != winner:
                    entries[i]["reasons"].add("exact_uuid_or_near_representative_already_selected")

    outputs = {crop: [] for crop in bases}
    exclusion_counts = Counter()
    lineage = []
    for index, entry in enumerate(entries):
        meta, fp = entry["meta"], entry["fp"]
        crop_labels = entry["mapped"]
        inventory_reasons = set(entry["reasons"])
        if not crop_labels:
            inventory_reasons.add("source_label_not_approved_for_any_target")
        exclusion_counts.update(inventory_reasons)
        lineage.append({"archive": entry["key"][0], "member": entry["key"][1],
                        "source": entry["source"], "source_label": entry["raw_label"],
                        "sha256": entry["sha"], "role_component": entry["group"],
                        "proposed_role": entry["role"], "source_split": meta.get("source_split"),
                        "legacy_roles": sorted(entry["inherited"]), "protected_roles": sorted(entry["protection_roles"]),
                        "parent_frame_id": entry["parent"],
                        "role_relation_tokens": sorted(entry["capture_tokens"]),
                        "crop_box": entry["view"]["pixel_xyxy_after_exif"] if entry["view"] else None,
                        "fingerprint_status": fp.get("status"), "mapped_labels": crop_labels,
                        "exclusion_reasons": sorted(inventory_reasons), "training_admission": False})
        for crop, label in crop_labels:
            box = entry["view"]["pixel_xyxy_after_exif"] if entry["view"] else ""
            domain = plan.get("source_domains", {}).get(entry["source"], "context_unknown")
            if entry["source"] == "leafnet2-main":
                domain = "context_unknown"
            reasons = sorted(entry["reasons"])
            outputs[crop].append({
                "path": "!/".join(entry["key"]), "label": label, "group": entry["group"],
                "sha256": entry["sha"], "split": entry["role"], "crop": crop,
                "source": entry["source"], "source_label": entry["raw_label"],
                "source_split": meta.get("source_split") or "", "archive": entry["key"][0], "member": entry["key"][1],
                "crop_box": json.dumps(box, separators=(",", ":")) if box else "",
                "view_id": entry["view"].get("view_id", "") if entry["view"] else entry["sha"],
                "bytes": meta.get("uncompressed_bytes", ""),
                "physical_component": "physical:" + digest(min(entries[i]["sha"] or "!/".join(entries[i]["key"])
                                                                 for i in physical_members[physical.find(index)]).encode())[:24],
                "role_component": entry["group"], "role_basis": entry["role_basis"], "domain": domain,
                "proposal_status": "hold" if reasons else "pending_independent_review_bounded_scope",
                "exclusion_reasons": json.dumps(reasons),
                "lineage_roles": json.dumps(sorted(entry["inherited"] | entry["protection_roles"])),
                "near_candidate": len(physical_members[physical.find(index)]) > 1,
                "organ": "leaf_author_label_proxy", "label_truth_basis": "author_label_proxy_pending_semantic_review",
                "license": meta.get("license_as_packaged", ""), "rights_status": "pending_review",
                "auto_screened_pending_human": True, "training_admission": False,
            })
    summary = {
        "schema_version": 1, "training_admission": False, "canonical_data_written": False,
        "scope": "metadata_only_proposal_not_independent_field_acceptance",
        "image_index": index_spec, "fingerprint_segments": plan["fingerprint_segments"],
        "input_pins": pins + plan.get("old_train_fingerprints", []) + plan.get("protected_scope_evidence", []),
        "global_protected_coverage_complete": False,
        "reference_only_sources": sorted(reference_only_sources),
        "fingerprint_members": len(fps), "source_records": len(entries),
        "source_member_counts": dict(sorted(Counter(e["source"] for e in entries).items())),
        "old_train_cached_phash_coverage": old_coverage,
        "near_candidate_edges": near_edges, "exclusion_reason_counts": dict(sorted(exclusion_counts.items())),
        "caveats": [
            "Every row is a proposal; no human/rights/admission review is implied.",
            "pHash/UUID component membership is conservative candidate ancestry, not confirmed same leaf.",
            "No-match results are bounded by the pinned protected fingerprint scope; missing/hold entries are not cleared.",
            "The role ledger is snapshot-bound. A later segment can connect components and needs renewed review.",
            "LeafNet author folders are label proxies and its transport train split is not an author split or field domain.",
            "Sparse validation/test labels are not filled by moving groups.",
            "PlantDoc is whole-source reference-only: every new member of a role component touching it is held, including other-source physical and webpage aliases.",
        ], "tasks": {},
    }
    for crop, rows in outputs.items():
        selected = [r for r in rows if r["proposal_status"] != "hold"]
        cells = defaultdict(list)
        for row in selected:
            cells[(row["source"], row["split"], row["label"], row["domain"])].append(row)
        summary["tasks"][crop] = {
            "legacy_counts": dict(Counter(row["split"] for row in bases[crop]["rows"])),
            "mapped_candidates": len(rows), "structurally_clear_pending_review": len(selected),
            "proposed_new_role_counts": dict(Counter(r["split"] for r in selected)),
            "hold_count": len(rows) - len(selected),
            "cells": [{"source": key[0], "role": key[1], "label": key[2], "domain": key[3],
                       "images": len(values), "groups": len({r["group"] for r in values})}
                      for key, values in sorted(cells.items())],
            "new_val_covered_labels": sorted({r["label"] for r in selected if r["split"] == "val"}),
            "new_val_missing_labels": sorted(set(labels[crop]) - {r["label"] for r in selected if r["split"] == "val"}),
            "new_val_is_partial_label_coverage": set(labels[crop]) != {r["label"] for r in selected if r["split"] == "val"},
            "new_field_val_covered_labels": sorted({r["label"] for r in selected if r["split"] == "val" and r["domain"] == "field"}),
            "minimum_new_val_groups": min((len({r["group"] for r in selected if r["split"] == "val" and r["label"] == label})
                                           for label in labels[crop]), default=0),
        }
        legacy_cells = defaultdict(list)
        for row in bases[crop]["rows"]:
            source = bases[crop]["sources"][tuple(row[k] for k in TUPLE)].get("source") or "legacy_unspecified"
            legacy_cells[(source, row["split"], row["label"])].append(row)
        summary["tasks"][crop]["legacy_cells"] = [
            {"source": key[0], "role": key[1], "label": key[2], "images": len(values),
             "groups": len({r["group"] for r in values})} for key, values in sorted(legacy_cells.items())]
    return {"candidates": outputs, "bases": bases, "roles": role_ledger, "lineage": lineage}, summary, entries


def write_proposal(root: Path, output: str, result: dict, summary: dict, plan: dict):
    destination = inside(root, output)
    if not destination.is_relative_to(inside(root, "docs/local")) or destination == inside(root, "docs/local"):
        raise ValueError("Proposals must use a fresh docs/local subdirectory")
    destination.mkdir(parents=True, exist_ok=False)
    for crop, rows in result["candidates"].items():
        for suffix, selected in [("candidates", rows), ("role-proposal", [r for r in rows if r["proposal_status"] != "hold"])]:
            with (destination / f"{crop}-{suffix}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(selected)
        base = result["bases"][crop]
        with (destination / f"{crop}-base-preserved.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=base["fields"])
            writer.writeheader()
            writer.writerows(base["rows"])
    (destination / "global-role-ledger.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in result["roles"]), encoding="utf-8")
    (destination / "lineage-proposal.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in result["lineage"]), encoding="utf-8")
    (destination / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary["plan_sha256"] = digest(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode())
    summary["generator_sha256"] = digest(Path(__file__).read_bytes())
    summary["output_sha256"] = {path.name: digest(path.read_bytes()) for path in sorted(destination.iterdir()) if path.is_file()}
    (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = json.loads(inside(ROOT, args.plan).read_text(encoding="utf-8-sig"))
    def progress(stage, **facts):
        print(json.dumps({"stage": stage, **facts}), flush=True)
    result, summary, _entries = build_proposal(ROOT, plan, progress=progress)
    write_proposal(ROOT, args.output, result, summary, plan)
    print(json.dumps({"output": args.output, "tasks": summary["tasks"], "training_admission": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
