"""The shared part of a cleaned-manifest build, imported from the maize script.

Every name below is the one implementation of a step that does not depend on the crop: reading
inputs, binding the source table to the frozen parent manifest and the deduplication proposal,
spreading protective holds, matching fingerprints, rescanning the result and writing the row and
file formats. The maize entry script keeps its own ``main``; this package adds crop configurations
and usage rights around the same functions.
"""
from scripts.build_maize_clean_manifest import (  # noqa: F401
    AUTOMATIC_NOTE, CONFLICT_CODES, DATETIME, PROTECT_CODES, STATUS_RANK, TRAINABLE_STATUS, UNKNOWN,
    BuildError, Fingerprints,
    apply_proposal, bind_inputs, compute_stats, decode_check, expose_development, expected_draws,
    external_items, fieldplant_review, file_digest, index_unique, items, load_fieldplant, load_proposal,
    manifest_row,
    map_evaluation, match_pairs, opposition, protect_training, quarantine_row, read_csv, read_json,
    read_records,
    reason, registered_alias_hit, registered_aliases, rescan, review_row, sample_tokens,
    split_capture_groups, to_json, to_jsonl, unmerged_near_pairs, without_fingerprints,
)

# A version directory may carry training admission records, appended by the admission step after
# an independent signature (ml/agrivision_ml/dataset_admission.py). Such a version is never rebuilt.
try:  # the module that owns the name exists from the admission change on
    from ml.agrivision_ml.frozen_dataset import ADMISSION_RECORD
except ImportError:  # pragma: no cover - before that change is merged
    ADMISSION_RECORD = "admission.jsonl"
