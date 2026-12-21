"""Route declared photo organs without pretending they were visually inferred.

A declaration can only stop a photo early (the caller says it is not a leaf).
It never lets a photo through: a declared leaf or "unknown" still goes through
the crop model's organ check in `application.classify_photo` before any
disease expert is called.
"""


def organ_rejection(organ):
    if organ not in {"edible_organ", "whole_plant"}:
        return None
    return {
        "status": "uncertain",
        "title": "本版病症模型用于叶片近照，请补充清晰叶片照片",
        "candidates": [],
        "disease_id": None,
        "model_version": None,
        "rejection_reason": "organ_mismatch",
    }
