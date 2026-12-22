"""A crop configuration: where the rows come from, how author labels map, which review rule and
which usage-rights rule apply. ``configs/datasets/clean-manifest/<crop>.json`` holds one per crop.
"""
from __future__ import annotations

import re

from .shared import BuildError, read_json

SCHEMA_VERSION = 1
REVIEW_RULE = "independent-models-v1"
STRATEGIES = ("blind_vote", "owner_manual", "automatic")
# The columns a source table supplies, by the name the build uses; a configuration maps each
# one to the column of its table.
FIELDS = ("path", "label", "group", "sha256", "split", "source", "archive", "member", "crop_box",
          "source_label", "source_split", "organ", "license", "rights_status",
          "source_path", "source_sha256", "source_group", "source_url", "archive_sha256", "parent_image_id")
NAME = re.compile(r"[a-z][a-z0-9_]*\Z")


def read_config(path) -> dict:
    config = read_json(path)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise BuildError(f"Unsupported crop configuration schema in {path}")
    if config.get("review_rule") != REVIEW_RULE:
        raise BuildError(f"Crop configuration {path}: review_rule must be {REVIEW_RULE}")
    for key in ("crop", "task"):
        if not isinstance(config.get(key), str) or not NAME.fullmatch(config[key]):
            raise BuildError(f"Crop configuration {path}: {key} must be a lower snake_case name")
    if not config.get("organs") or not isinstance(config.get("source_table"), dict) or not isinstance(config.get("sources"), dict):
        raise BuildError(f"Crop configuration {path}: organs, source_table and sources are required")
    reviews = config.setdefault("reviews", {})
    # Automatic checks only need no record file; the rule is the built-in strategy of this name.
    reviews.setdefault("automatic", {"kind": "automatic"})
    for name, strategy in reviews.items():
        if strategy.get("kind") not in STRATEGIES:
            raise BuildError(f"Crop configuration {path}: review {name} has no known kind")
        if strategy["kind"] == "blind_vote":
            minimum = strategy.get("evidence", {}).get("min_support")
            if type(minimum) is not int or minimum < 2:
                raise BuildError(f"Crop configuration {path}: review {name} needs at least two independent supporting models")
    for source, rule in config["sources"].items():
        if not isinstance(rule, dict) or not rule.get("catalog_id"):
            raise BuildError(f"Crop configuration {path}: source {source} names no catalog_id")
        if rule.get("review") is not None and rule["review"] not in reviews:
            raise BuildError(f"Crop configuration {path}: source {source} uses the unknown review {rule['review']}")
    if not isinstance(config.get("splits"), list) or not config["splits"]:
        raise BuildError(f"Crop configuration {path}: splits must list the split values of the source table")
    return config
