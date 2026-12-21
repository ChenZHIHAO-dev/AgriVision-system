"""Assemble, judge and write the cleaned manifest of the crop a configuration describes.

The steps that do not depend on the crop are the functions of the maize script (see
``shared.py``); this module adds what a configuration decides: the source table, the label
mapping, the review strategies, the usage-rights rule, the availability report and the guards on
where a build may write.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from scripts.prepare_archive_cohorts import digest
from ml.agrivision_ml.source_evidence import CONTRACT, SourceEvidenceError, canonical_sha256

from . import rights
from .config import REVIEW_RULE, read_config
from .shared import (
    ADMISSION_RECORD, CONFLICT_CODES, DATETIME, PROTECT_CODES, STATUS_RANK, TRAINABLE_STATUS, UNKNOWN,
    BuildError, Fingerprints, apply_proposal, bind_inputs, compute_stats, expose_development, external_items,
    file_digest, items, load_proposal, manifest_row, map_evaluation, protect_training, quarantine_row,
    read_csv, read_json, read_records, reason, rescan, review_row, split_capture_groups, to_json, to_jsonl,
    unmerged_near_pairs,
    without_fingerprints,
)
from .sources import apply_review, load_source_table, load_strategy, quality_evidence, sample_from_source

DIAGNOSTIC_FOLDER = "docs/local/clean-manifest-diagnostic"
# Directory names, under a directory named data, that hold the formal records of cleaned datasets.
FORMAL_DIRECTORIES = frozenset({"datasets", "reviews", "quarantine"})
VERSION = re.compile(r"v\d{8}-\d{2}\Z")
LIMITATIONS = [
    "accepted_proxy means a machine-supported source label, not an expert diagnosis.",
    "This build never admits training; admission is a separate, independently signed decision.",
]


def text_digest(path) -> str:
    """SHA256 of a text input with CRLF line ends read as LF.

    Git may check the same content out with either line ending; the identity of a tracked text
    input gets this additional content identifier. Its provenance SHA256 always hashes the
    original bytes, including their actual line endings.
    """
    return digest(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def load_labels(config, path) -> dict:
    table = read_json(path)
    labels = table.get("labels")
    if table.get("crop") != config["crop"] or not isinstance(labels, dict) or not labels:
        raise BuildError(f"Label table is not a {config['crop']} class table: {path}")
    return labels


def unset_rights(problem: str) -> dict:
    """The verdicts of a source the catalog says nothing about."""
    return {use: {"value": UNKNOWN, "scope": UNKNOWN, "problem": problem, "evidence": {}} for use in rights.USES}


def read_rights(config, catalog, root, rows) -> dict:
    """The usage rights of every source the configuration names, keyed by source-table source id.

    A source the configuration holds stays unknown until the hold is lifted from the configuration.
    """
    result, config["_source_bindings"] = {}, {}
    for source, rule in config["sources"].items():
        row = catalog.get(rule["catalog_id"])
        if row is None:
            raise BuildError(f"Catalog {config['catalog']} has no row with "
                             f"{rights.CATALOG_KEY} {rule['catalog_id']} (source {source})")
        rights.validate_declarations(row)
        expected = {"source_version": source, "source_release": rule.get("source_release"),
                    "publication_id": rule.get("publication_id")}
        try:
            if not rule.get("catalog_record_sha256") or canonical_sha256(row) != rule["catalog_record_sha256"]:
                raise SourceEvidenceError("expected catalog_record_sha256 missing or conflicting")
            originals = [rights.original_identity(row, config, root) for row in rows if row["source"] == source]
            result[source], identity = rights.bound_source_rights(row, originals, root, **expected)
            config["_source_bindings"][source] = {"ok": True, **identity}
        except (SourceEvidenceError, OSError, TypeError, ValueError) as error:
            if isinstance(error, BuildError):
                raise
            result[source] = unset_rights(f"source_identity_unverified: {error}")
            config["_source_bindings"][source] = {"ok": False, **expected, "problem": str(error)}
        if source in config.get("rights_hold", {}):
            result[source] = rights.held_rights(result[source], config["rights_hold"][source])
    return result


# ---------------------------------------------------------------- samples
def label_mapping_problem(sample, config) -> dict | None:
    """An author label the configuration knows must map to the standard label the row carries."""
    mapped = config["sources"].get(sample["source"], {}).get("labels", {}).get(sample["source_label"])
    if sample["source_label"] and mapped is not None and mapped != sample["label"]:
        return reason("label_mapping_mismatch", "quarantine",
                      f"{sample['source_label']} does not map to {sample['label']}", "source table")
    return None


def infer_organ(sample, config) -> None:
    """Name the organ of a row and the basis of that name; an unnamed organ stays unknown."""
    spec, organs = config.get("organ", {}), config["organs"]
    recorded = sample.pop("source_organ", "")
    if sample["organ"] not in organs and spec.get("fingerprint_values", {}).get(recorded) in organs:
        sample["organ"], sample["organ_basis"] = spec["fingerprint_values"][recorded], "fingerprint_record_source_organ"
    elif sample["organ"] in organs:
        sample["organ_basis"] = "source_table"
    else:
        for organ, markers in spec.get("folder_markers", {}).items():
            if organ in organs and any(marker in sample["path"] or marker in sample["path"].lower() for marker in markers):
                sample["organ"], sample["organ_basis"] = organ, "source_folder_name"
                return
        sample["organ_basis"] = UNKNOWN


def build_samples(rows, config, strategies, fingerprints, image_root, purpose, rule_mode) -> list[dict]:
    """Join every source row to its recorded review and its usage rights; nothing is re-decided."""
    samples, seen, used = [], set(), defaultdict(set)
    excluded, legacy = config.get("excluded_sources", {}), config.get("legacy_rights", {}).get("sources", {})
    for number, row in enumerate(rows, 2):
        sample = sample_from_source(row, number, config)
        source = sample["source"]
        if {sample["path"], sample["sha256"]} & seen:
            raise BuildError(f"Source table line {number}: repeated path or SHA256")
        seen.update({sample["path"], sample["sha256"]})
        reasons = []
        if source in excluded:
            entry = excluded[source]
            reasons.append(reason(entry["code"], "excluded",
                                  f"license {sample['license'] or UNKNOWN}; rights {sample['rights_status']}",
                                  entry.get("evidence", UNKNOWN)))
        entry = label_mapping_problem(sample, config)
        if entry:
            reasons.append(entry)
        verdicts = config["_rights"].get(source) or unset_rights("source_not_in_crop_configuration")
        base, review, problems = apply_review(sample, config, strategies, used, image_root)
        sample["_quality_evidence"] = quality_evidence(sample, review)
        if rule_mode != rights.LEGACY_RULE and not sample["_quality_evidence"]:
            problems.append(reason("quality_evidence_missing", "pending",
                "no positive attributed quality evidence bound to this sample and selected crop", sample["path"]))
        # A usage right decides whether a row may be trained on, so it is recorded on the training
        # side only: an unset right waits as pending, a refused one excludes the row. A validation
        # or reference row keeps the status its review gave it.
        entry = rights.training_reason(verdicts, purpose) if rule_mode == rights.RIGHTS_RULE and sample["split"] == "train" else None
        if entry:
            problems.append(entry)
        sample.update(base_status=base, review=review, reasons=reasons + problems,
                      fingerprint=fingerprints.lookup(sample))
        if sample["crop_box"] and not sample["fingerprint"]["crop_views"]:
            # The selected crop was never fingerprinted, so its near duplicates are unknown.
            sample["reasons"].append(reason(
                "crop_box_fingerprint_view_missing", "quarantine",
                f"no stored fingerprint of the selected crop box {sample['crop_box']}; the near-duplicate "
                "check cannot pass on the fingerprint of the whole image", "fingerprint stores"))
        sample.update(sample["fingerprint"]["meta"])
        if rule_mode == rights.LEGACY_RULE:
            allowed = rights.legacy_allowed(sample, legacy.get(source))
        else:
            allowed = rights.allows_training(verdicts, purpose)
        sample.update(_rights=verdicts, _license_allows=source not in excluded and allowed)
        infer_organ(sample, config)
        samples.append(sample)
    # Every review record must have been used for exactly one source row.
    for name in config.get("reviews", {}):
        unused = set(strategies[name]) - used[name]
        if unused:
            raise BuildError(f"The {name} review has {len(unused)} record(s) that match no source row, "
                             f"for example {sorted(unused)[0]}")
    return samples


def assess(sample, config) -> None:
    """Derive training eligibility from every condition; only an eligible training row gets usage train."""
    statuses = [entry["status"] for entry in sample["reasons"]] + [sample["base_status"]]
    sample["status"] = max(statuses, key=STATUS_RANK.get)
    codes = {entry["code"] for entry in sample["reasons"]}
    sample["trainable_checks"] = {
        "review_rule_passed": sample["base_status"] in TRAINABLE_STATUS,
        "review_evidence_sufficient": "review_evidence_insufficient" not in codes,
        "no_unresolved_opposition": "unresolved_opposing_vote" not in codes,
        "license_allows": sample["_license_allows"],
        "label_in_class_table": sample["label"] in config["_labels"],
        "organ_matches": sample["organ"] in config["organs"],
        "quality_ok": ("automatic_check_failed" not in codes and
                       (config.get("_rule_mode") == rights.LEGACY_RULE or bool(sample.get("_quality_evidence")))),
        "no_unresolved_conflict": not bool(codes & CONFLICT_CODES),
        "not_near_protected_image": not bool(codes & PROTECT_CODES),
    }
    eligible = sample["status"] in TRAINABLE_STATUS and all(sample["trainable_checks"].values())
    if sample["split"] == "train" and eligible:
        sample["usage"] = "train"
    elif sample["split"] == "val" and sample["status"] != "excluded":
        # Development validation keeps every row that is not excluded and carries its status.
        sample["usage"] = "dev"
    else:
        sample["usage"] = "reference"
    sample["trainable"] = sample["usage"] == "train"


def assemble(samples, inputs, config) -> dict:
    """Bound inputs, the frozen proposal and a fresh near-duplicate scan yield the final rows."""
    proposal = inputs["proposal"]
    excluded = frozenset(config.get("excluded_sources", {}))
    bind_inputs(samples, inputs["parent_rows"], inputs["parent_path"], proposal)
    apply_proposal(samples, proposal)
    for sample in samples:
        assess(sample, config)
    report = {"protection_holds": [], "development_exposure": [], "adjudicated_false_positives": [],
              "without_fingerprint": {}}
    protected = [*inputs["protected"].items(),
                 ("development_validation", items([s for s in samples if s["usage"] == "dev"]))]
    protect_training(samples, protected, proposal, report, excluded)
    expose_development(samples, protected, report)
    report["without_fingerprint"] = without_fingerprints(samples, protected, excluded)
    for sample in samples:
        assess(sample, config)
    return report


# ---------------------------------------------------------------- availability
def nested(rows, *keys) -> dict:
    counts = Counter(tuple(sample[key] for key in keys) for sample in rows)
    result = {}
    for values, count in sorted(counts.items()):
        node = result
        for key in values[:-1]:
            node = node.setdefault(key, {})
        node[values[-1]] = count
    return result


def source_rights_of(source, samples, config) -> dict:
    """What the applied rule says about training on one source, under the rule's own terms."""
    if config.get("_rule_mode") == rights.LEGACY_RULE:
        allowed = next((sample["_license_allows"] for sample in samples if sample["source"] == source), False)
        return {"value": "allowed" if allowed else "not_allowed", "scope": "research_only" if allowed else UNKNOWN}
    return {key: config["_rights"][source]["training"][key] for key in ("value", "scope", "problem")}


def availability(samples, config, purpose, rule_mode) -> dict:
    """The rows each admission line could train, by class and source, and what blocks the rest.

    A row counts for a line when its review status is accepted, every trainable condition other
    than the usage right passes, and the right allows training for that line. The legacy rule
    assessed research training only.
    """
    lines = (purpose,) if rule_mode == rights.LEGACY_RULE else tuple(rights.PURPOSE_SCOPES)
    # Rows whose review accepted them, before the usage right is consulted.
    accepted = [s for s in samples if s["split"] == "train" and s["base_status"] in TRAINABLE_STATUS]
    def status_without_rights(sample):
        return max([sample["base_status"], *(entry["status"] for entry in sample["reasons"]
                   if entry["code"] not in rights.CODE_STATUS)], key=STATUS_RANK.get)

    passed = [s for s in accepted if status_without_rights(s) in TRAINABLE_STATUS
              and all(value for name, value in s["trainable_checks"].items() if name != "license_allows")]
    blocked = Counter(name for s in accepted for name, value in s["trainable_checks"].items()
                      if name != "license_allows" and not value)
    usable = {}
    for line in lines:
        usable[line] = [s for s in samples if s["usage"] == "train"] if rule_mode == rights.LEGACY_RULE else [
            s for s in passed if rights.allows_training(s["_rights"], line)]
    labels = sorted(config["_labels"])
    by_label = {line: {label: 0 for label in labels} for line in lines}
    for line, rows in usable.items():
        for label, count in Counter(s["label"] for s in rows).items():
            by_label[line][label] = count
    return {
        "rows": len(samples), "rule": rule_mode,
        "rows_by_source": dict(sorted(Counter(s["source"] for s in samples).items())),
        "rows_by_split": dict(sorted(Counter(s["split"] for s in samples).items())),
        "rows_by_label": dict(sorted(Counter(s["label"] for s in samples).items())),
        "rows_by_label_source": nested(samples, "label", "source"),
        "status_counts": dict(sorted(Counter(s["status"] for s in samples).items())),
        "reason_codes": dict(sorted(Counter(entry["code"] for s in samples for entry in s["reasons"]).items())),
        "sources": {source: {"catalog_id": config["sources"][source]["catalog_id"],
                             "training": source_rights_of(source, samples, config),
                             "allowed_uses": {use: config["_rights"][source][use] for use in rights.USES},
                             "source_identity": config.get("_source_bindings", {}).get(source),
                             "held": config["_rights"][source].get("held"),
                             "review": config["sources"][source].get("review")} for source in sorted(config["sources"])},
        "trainable_rows": {line: len(rows) for line, rows in usable.items()},
        "trainable_rows_by_label": by_label,
        "trainable_rows_by_label_source": {line: nested(rows, "label", "source") for line, rows in usable.items()},
        "trainable_groups_by_label": {
            line: {label: len({s["group_near"] for s in rows if s["label"] == label}) for label in labels}
            for line, rows in usable.items()},
        "review_accepted_training_side_rows": len(accepted),
        "review_accepted_rows_blocked_by_check": dict(sorted(blocked.items())),
        "review_accepted_rows_blocked_by_usage_right": {
            line: sum(not rights.allows_training(s["_rights"], line) for s in passed) for line in lines},
    }


# ---------------------------------------------------------------- output
def formal_folder(root, config, version) -> Path:
    return root / "data/datasets" / config["task"] / config["crop"] / version


def diagnostic_folder(out_root, root, config, version) -> Path:
    """A diagnostic copy lives under docs/local of the output root and never in a formal location."""
    folder = (out_root / config.get("diagnostic_folder", DIAGNOSTIC_FOLDER) / config["crop"] / version).resolve()
    if not folder.is_relative_to(out_root) or folder.relative_to(out_root).parts[:2] != ("docs", "local"):
        raise BuildError(f"A diagnostic copy is written under docs/local only, not {folder}")
    for path in (folder, *folder.parents):
        if path.name in FORMAL_DIRECTORIES and path.parent.name == "data":
            raise BuildError(f"A diagnostic copy never takes a formal location: {folder}")
    return folder


def guard_formal(folder, identity, force, derived_paths=()) -> None:
    """Any existing formal or derived output is preserved, even without provenance or with --force."""
    if (folder / ADMISSION_RECORD).exists():
        raise BuildError(f"{folder / ADMISSION_RECORD} holds signed admission records; a version with "
                         "admission records cannot be rebuilt, choose a new --version")
    if (folder / "freeze.json").exists():
        raise BuildError(f"{folder / 'freeze.json'} marks an immutable frozen version; choose a new --version")
    for path in derived_paths:
        if path.exists() or path.is_symlink():
            raise BuildError(f"Existing derived output {path} cannot be overwritten; choose a new --version")
    if folder.is_symlink() or (folder.exists() and (not folder.is_dir() or any(folder.iterdir()))):
        raise BuildError(f"Existing formal output {folder} cannot be overwritten, even without provenance; choose a new --version")


def sources_with_review(config, kind) -> frozenset:
    return frozenset(source for source, rule in config["sources"].items()
                     if rule.get("review") and config["reviews"][rule["review"]]["kind"] == kind)


def run(options, code_root=Path(__file__).resolve().parents[2]) -> int:
    root = Path(options.root).resolve()
    out_root = Path(options.out_root).resolve() if options.out_root else root
    diagnostic, report_only = options.allow_invalid, options.report_only
    if options.version is not None and not VERSION.fullmatch(options.version):
        raise BuildError("Version must be written vYYYYMMDD-NN")
    if report_only and diagnostic:
        raise BuildError("--report-only writes nothing; it does not take --allow-invalid")
    if out_root != root and not diagnostic:
        raise BuildError("--out-root applies to a diagnostic build (--allow-invalid) only")
    pins = []

    def pinned(role, relative, base=None, tracked=False):
        # Arguments may use backslashes or be absolute; the record names the file relative to the
        # root it belongs to: the data root, or the code checkout for a tracked file.
        base = root if base is None else base
        path = (base / relative).resolve()
        name = path.relative_to(base).as_posix() if path.is_relative_to(base) else path.as_posix()
        pin = {"role": role, "path": name, "sha256": file_digest(path)}
        if tracked:
            pin["lf_content_sha256"] = text_digest(path)
        pins.append(pin)
        return path

    config = read_config(pinned("crop_config", options.config, base=code_root, tracked=True))
    config_pin = pins[-1]
    # The class table is versioned with the code; its hash does not depend on the line ends of the checkout.
    label_path = options.labels or config["labels"]
    config["_labels"] = load_labels(config, pinned("class_table", label_path, base=code_root if not options.labels else root, tracked=True))
    label_sha = pins[-1]["lf_content_sha256"]
    if options.purpose not in rights.PURPOSE_SCOPES:
        raise BuildError(f"Unknown purpose {options.purpose}")
    rule_mode = options.rights_rule or config.get("rights_rule", rights.RIGHTS_RULE)
    if rule_mode not in (rights.RIGHTS_RULE, rights.LEGACY_RULE):
        raise BuildError(f"Unknown rights rule {rule_mode}")
    if rule_mode == rights.LEGACY_RULE and not diagnostic:
        raise BuildError(f"The legacy rights rule is kept for comparisons with earlier versions; a new "
                         f"version applies {rights.RIGHTS_RULE}")
    catalog = {}
    catalog_pin = pinned("usage_rights_catalog", options.catalog or config["catalog"])
    for row in read_records(catalog_pin):
        if row.get(rights.CATALOG_KEY) in catalog:
            raise BuildError(f"Catalog names {row.get(rights.CATALOG_KEY)} twice")
        catalog[row.get(rights.CATALOG_KEY)] = row
    config["_rule_mode"] = rule_mode

    fingerprints = Fingerprints()
    for store in options.fingerprints or config.get("fingerprints", []):
        fingerprints.add_store(pinned("fingerprint_store", store))
    strategies = {}
    for name, strategy in config.get("reviews", {}).items():
        if strategy["kind"] == "automatic":
            strategies[name] = {}
            continue
        record = pinned(f"{name}_record", options.review.get(name) or strategy["record"])
        index = options.review_index.get(name) or strategy.get("member_index")
        if strategy["kind"] == "blind_vote" and strategy["key"] == "member" and not index:
            raise BuildError(f"Review {name} keys its records by archive member and needs member_index")
        strategy["ref"] = record.as_posix()
        strategies[name] = load_strategy(name, strategy, record, pinned(f"{name}_index", index) if index else None)
    rows = load_source_table(pinned("source_table", options.source_table or config["source_table"]["path"]),
                             config["source_table"], lambda relative: pinned("joined_table", relative))
    config["_rights"] = (read_rights(config, catalog, root, rows) if rule_mode != rights.LEGACY_RULE else
                         {source: unset_rights("historical_comparison_only") for source in config["sources"]})
    for source, verdicts in config["_rights"].items():
        for use in rights.USES:
            for name in verdicts[use]["evidence"].get("evidence_file", []):
                pinned(f"rights_evidence:{source}:{use}", name)
        binding = config.get("_source_bindings", {}).get(source, {})
        if binding.get("ok"):
            for role in ("publication", "originals_manifest"):
                pinned(f"source_identity:{source}:{role}", binding[role]["path"])
    inputs = {"protected": {}, "proposal": None}
    proposal = options.proposal or config.get("proposal")
    if proposal:
        inputs["proposal"] = load_proposal(pinned("dedup_proposal", f"{proposal}/FROZEN.json").parent)
        for name in inputs["proposal"]["frozen"]["output_sha256"]:
            pinned("dedup_proposal_file", f"{proposal}/{name}")
    elif not report_only and not (diagnostic and config.get("diagnostic_evidence")):
        raise BuildError("A version is built from a frozen deduplication proposal; name one with --proposal")
    if inputs["proposal"]:
        parent = options.parent_manifest or inputs["proposal"]["frozen"]["parent_manifest"]
        inputs["parent_rows"] = read_csv(pinned("parent_manifest", parent))
        inputs["parent_path"] = root / parent
    used_paths = {row["path"] for row in rows}
    protected_config = config.get("protected", {})
    sealed = dict(protected_config.get("sealed_test") or {})
    if options.sealed_test:
        sealed["list"] = options.sealed_test
    if sealed:
        sealed_root = options.sealed_test_root if options.sealed_test_root is not None else sealed.get("root", "")
        prefix = f"{sealed_root}/" if sealed_root else ""
        inputs["protected"]["sealed_test"] = external_items([
            (prefix + row["path"], row["sha256"]) for row in read_csv(pinned("sealed_test", sealed["list"]))
            if row["split"] == sealed.get("split", "test")], fingerprints)
    for path in options.evaluation or protected_config.get("evaluation", []):
        inputs["protected"][f"external_evaluation:{Path(path).name}"] = external_items([
            (row["path"], "") for row in read_csv(pinned("evaluation_list", path)) if row["path"] not in used_paths],
            fingerprints)
    for path in options.legacy_validation or protected_config.get("legacy_validation", []):
        name = f"{Path(path).parent.name}/{Path(path).name}"
        inputs["protected"][f"legacy_validation:{name}"] = external_items([
            (row["path"], row["sha256"]) for row in read_csv(pinned("legacy_validation_list", path))
            if row["split"] == "val"], fingerprints)

    samples = build_samples(rows, config, strategies, fingerprints, root / config.get("data_root", ""),
                            options.purpose, rule_mode)
    for sample in samples:
        assess(sample, config)
    report = {"protection_holds": [], "development_exposure": [], "adjudicated_false_positives": [],
              "without_fingerprint": {}}
    if inputs["proposal"]:
        report = assemble(samples, inputs, config)
    elif diagnostic:
        # Unfinished evidence is useful for a diagnostic copy only. It never becomes a frozen
        # proposal or an independent grouping claim and cannot reach the formal writer.
        evidence = config["diagnostic_evidence"]
        pinned("diagnostic_inventory", evidence["inventory"])
        components = read_json(pinned("diagnostic_components", evidence["components"]))
        holds = read_records(pinned("diagnostic_holds", evidence["holds"]))
        by_path = {sample["path"]: sample for sample in samples}
        for sample in samples:
            sample["group_near"] = components.get(sample["sha256"], sample["group_declared"])
            sample["reasons"].append(reason("unfrozen_diagnostic_evidence", "pending",
                "stored candidates only; grouping and review remain unapproved", evidence["components"]))
        for hold in holds:
            path = hold["path"].removeprefix(evidence.get("path_prefix", ""))
            sample = by_path.get(path)
            if sample is None or sample["sha256"] != hold["sha256"] or sample["split"] != hold["current_split"]:
                raise BuildError(f"Diagnostic hold differs from source table: {hold['path']}")
            if sample["split"] == "train":
                sample["reasons"].append(reason("proposal_quarantine", "quarantine", hold["reason"], evidence["holds"]))
        diagnostic_proposal = {"false_positives": set()}
        protected = [*inputs["protected"].items(), ("development_validation", items(
            [sample for sample in samples if sample["usage"] == "dev"]))]
        protect_training(samples, protected, diagnostic_proposal, report, frozenset(config.get("excluded_sources", {})))
        expose_development(samples, protected, report)
        report["without_fingerprint"] = without_fingerprints(samples, protected, frozenset(config.get("excluded_sources", {})))
        for sample in samples:
            assess(sample, config)
    found = availability(samples, config, options.purpose, rule_mode)
    print(to_json({"crop": config["crop"], "task": config["task"], "rights_rule": rule_mode,
                   "purpose": options.purpose, "availability": found}))
    if report_only:
        return 0

    evaluation = map_evaluation([(Path(path).name, read_csv(root / path))
                                 for path in options.evaluation or protected_config.get("evaluation", [])], samples, fingerprints)
    by_path = {sample["path"]: sample for sample in samples}
    for entry in evaluation:
        sample, match = by_path.get(entry["path"]), DATETIME.match(entry["capture_datetime"])
        if sample is not None and match:
            sample["capture_date"] = "-".join(match.group(1, 2, 3)) + " " + match.group(4)
    gap = [entry for entry in evaluation if entry["role"] == "not_in_current_manifest" and entry["fingerprint"] == "missing"]
    errors = {"original_capture_groups_split_among_training_rows": split_capture_groups(samples),
              "train_internal_near_pairs_outside_one_group": unmerged_near_pairs(samples, inputs["proposal"])[0]
              if inputs["proposal"] else [],
              "images_without_fingerprint": {name: values for name, values in report["without_fingerprint"].items() if values}}
    if not inputs["proposal"]:
        errors["unfrozen_diagnostic_evidence"] = ["No frozen parent-bound proposal; this copy cannot be frozen or admitted."]
    if any(errors.values()) and not diagnostic:
        raise BuildError("Invalid inputs; rebuild the deduplication proposal or complete the fingerprint stores and run "
                         "again, or pass --allow-invalid for a diagnostic build:\n"
                         + to_json({name: {"count": len(values) if isinstance(values, (list, dict)) else values,
                                           "first": values[:5] if isinstance(values, list) else values}
                                    for name, values in errors.items() if values}).rstrip())
    if inputs["proposal"] or diagnostic:
        protected_lists = [*inputs["protected"].items(), ("development_validation", items(
            [sample for sample in samples if sample["usage"] == "dev"]))]
        result = rescan(samples, protected_lists, report, inputs["proposal"] or diagnostic_proposal)
    else:
        result = {"scans": [], "protection_holds": [], "development_exposure": [], "adjudicated_false_positives_exempt": [],
                  "checks": {}}
    checks = result["checks"]
    fatal = {name: checks[name] for name in ("train_hits_protected_images", "train_dev_group_crossings",
                                             "excluded_or_quarantined_rows_in_train") if checks.get(name)}
    if fatal:
        raise BuildError(f"The built manifest fails its own rescan: {fatal}")

    if diagnostic:
        folder = diagnostic_folder(out_root, root, config, options.version)
        review_path, quarantine_path = folder / "reviews.jsonl", folder / "quarantine.jsonl"
    else:
        folder = formal_folder(root, config, options.version)
        review_path = root / "data/reviews" / config["crop"] / f"{options.version}.jsonl"
        quarantine_path = root / "data/quarantine" / f"{config['crop']}-{options.version}.jsonl"
    here = Path(__file__).resolve()
    scripts = {path.relative_to(here.parents[2]).as_posix(): file_digest(path) for path in sorted(here.parent.glob("*.py"))}
    entry_point = "scripts/build_clean_manifest.py"
    scripts[entry_point] = file_digest(here.parents[1] / "build_clean_manifest.py")
    # Imported implementation changes must invalidate the build identity too.
    for name in ("scripts/build_maize_clean_manifest.py", "scripts/prepare_archive_cohorts.py", "ml/agrivision_ml/source_evidence.py"):
        scripts[name] = file_digest(code_root / name)
    identity = digest(json.dumps({"inputs": pins, "scripts": scripts, "task": config["task"], "crop": config["crop"],
                                  "purpose": options.purpose, "rights_rule": rule_mode, "diagnostic": diagnostic},
                                 sort_keys=True).encode())
    if not diagnostic:
        guard_formal(folder, identity, options.force, (review_path, quarantine_path))
    parent = options.parent_manifest or (inputs["proposal"]["frozen"]["parent_manifest"] if inputs["proposal"] else None)
    context = {
        "label_mapping_version": f"{Path(label_path).as_posix()}@{label_sha[:12]}",
        "previous_manifest": f"{Path(parent).as_posix()} ({inputs['proposal']['frozen']['parent_manifest_sha256'][:12]})"
        if inputs["proposal"] else UNKNOWN,
        "review_file": (review_path.relative_to(out_root).as_posix() if review_path.is_relative_to(out_root)
                        else review_path.as_posix()),
        "source_files": {pin["role"]: {"path": pin["path"], "sha256": pin["sha256"]} for pin in pins
                         if pin["role"].endswith("_record")},
        "diagnostic": diagnostic,
    }
    automatic = sources_with_review(config, "automatic")
    # The statistics count the usage the build judged, before a diagnostic copy withdraws it.
    stats = compute_stats(samples, report, automatic)
    for sample in samples:
        if diagnostic:
            # A diagnostic copy never offers a trainable row, whatever the findings would allow.
            sample["usage_if_valid"], sample["usage"], sample["trainable"] = sample["usage"], "reference", False
    manifest = [manifest_row(sample, context) for sample in samples]
    for row, sample in zip(manifest, samples):
        # The row format is shared; the crop name and the exposure note are the crop's own.
        row["crop"], row["exposure_history"] = config["crop"], config["exposure_history"].format(split=sample["split"])
        if rule_mode != rights.LEGACY_RULE:
            row["quality"] = "passed" if sample["_quality_evidence"] else UNKNOWN
            row.update({key: sample[key] or UNKNOWN for key in ("source_path", "source_sha256", "source_group", "source_url", "archive_sha256")})
    quarantined = [quarantine_row(sample, context) for sample in samples if sample["status"] in {"quarantine", "excluded"}]
    stats["evaluation_lists"] = {
        "rows": len(evaluation),
        "current_manifest_rows": sum(entry["role"] == "current_manifest_row" for entry in evaluation),
        "not_in_current_manifest": sum(entry["role"] != "current_manifest_row" for entry in evaluation),
        "originals_without_fingerprint": len(gap)}
    stats["usage_rights"] = {"rule": rule_mode, "purpose": options.purpose,
                             "trainable_rows": found["trainable_rows"],
                             "trainable_rows_by_label": found["trainable_rows_by_label"],
                             "rows_by_training_use": dict(sorted(Counter(sample["_rights"]["training"]["value"] for sample in samples).items()))}
    if diagnostic:
        stats["note"] = ("Diagnostic copy: usage_counts count the rows that would be usable if the recorded findings "
                         "were resolved; no row of the manifest is trainable and splits.json lists every row as reference.")
    sealed_note = {"list": sealed["list"] if sealed else None,
                   "rows": len(inputs["protected"].get("sealed_test", [])),
                   "note": "read only for the rescan; not included in the manifest and not changed"} if sealed else {
        "list": None, "rows": 0, "note": "this crop configuration names no sealed test list"}
    provenance = {
        "dataset": f"{config['task']}/{config['crop']}/{options.version}", "crop": config["crop"], "task": config["task"],
        "data_root": config.get("data_root", ""),
        "source_root": config.get("source_root", config.get("data_root", "")),
        "diagnostic": diagnostic, "training_admission": False, "identity": identity,
        "review_rule": "legacy-rounds" if rule_mode == rights.LEGACY_RULE else REVIEW_RULE,
        "source_evidence_contract": None if rule_mode == rights.LEGACY_RULE else CONTRACT,
        "script": {"path": entry_point, "sha256": scripts[entry_point],
                   "modules": {path: value for path, value in scripts.items() if path != entry_point}},
        "config": config_pin, "rights_rule": {"version": rule_mode, "purpose": options.purpose,
                                             "catalog": next(pin for pin in pins if pin["role"] == "usage_rights_catalog"), "sources": found["sources"]},
        "inputs": pins, "fingerprint_stores": fingerprints.stores,
        "proposal": ({"folder": Path(proposal).as_posix(),
                      "frozen": inputs["proposal"]["frozen"], "alias_files": inputs["proposal"]["alias_files"]}
                     if inputs["proposal"] else None),
        "sealed_test": sealed_note,
        "rules": [
            "usage train needs every trainable condition and an accepted review status; usage dev keeps every validation row that is not excluded, with its review status",
            "review conclusions are copied as recorded; an accepted row with an opposing vote waits as review",
            ("historical round-count evidence applies to this legacy diagnostic only" if rule_mode == rights.LEGACY_RULE else
             "at least two distinct identified label-hidden models must explicitly support the source label, without unresolved opposition; positive attributed quality evidence must bind the sample and selected crop"),
            "rows without a blind review passed automatic checks only and stay pending",
            "a cropped row must name the same source, archive, member and crop box as the frozen source record, and its selected crop box must have a stored fingerprint view; a row without it is quarantined",
            "protective holds spread over all training-side rows through the same parent image, identical bytes and near pairs; development rows only record exposure",
            "a training row is not held for the registered alias pair it belongs to, a copy of it at the registered evaluation path with the registered SHA256 in an external evaluation list; it is recorded as exposed. Any other hit there holds it like any other protected hit",
            *config.get("rules", []),
        ],
        "availability": found,
        "validation_errors": errors, "rescan_checks": {name: value for name, value in checks.items() if not name.endswith("_detail")},
        "limitations": LIMITATIONS,
    }
    outputs = {
        review_path: to_jsonl(review_row(sample, context) for sample in samples),
        folder / "manifest.jsonl": to_jsonl(manifest),
        quarantine_path: to_jsonl(quarantined),
        folder / "evaluation-list-map.jsonl": to_jsonl(evaluation),
        folder / "fingerprint-gap.jsonl": to_jsonl(gap),
        folder / "splits.json": to_json({
            "dataset": provenance["dataset"], "diagnostic": diagnostic, "training_admission": False,
            "training_allowed": False,  # the same statement as training_admission, under the entry's name
            "sealed_test": provenance["sealed_test"],
            **{name: [row["sample_id"] for row in manifest if row["usage"] == name] for name in ("train", "dev", "reference")}}),
        folder / "stats.json": to_json(stats),
        folder / "rescan.json": to_json({**result, "diagnostic": diagnostic}),
        folder / "provenance.json": to_json(provenance),
    }
    if not diagnostic:
        # The freeze record covers every file of the dataset directory except itself; a change to
        # any of them makes these hashes stale, which is what the training entry checks.
        outputs[folder / "freeze.json"] = to_json({
            "frozen": True, "version": options.version, "training_allowed": False, "method_approval": None,
            "files_sha256": {path.name: digest(text.encode("utf-8")) for path, text in outputs.items()
                             if path.parent == folder}})
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline=chr(10))
    print(to_json({"dataset": provenance["dataset"], "diagnostic": diagnostic, "rows": len(manifest),
                   "usage": {name: sum(row["usage"] == name for row in manifest) for name in ("train", "dev", "reference")},
                   "status": stats["status_counts"],
                   "validation_errors": {name: len(values) if isinstance(values, (list, dict)) else values
                                         for name, values in errors.items()},
                   "rescan": provenance["rescan_checks"], "fingerprint_gap": len(gap), "folder": folder.as_posix()}))
    return 0
