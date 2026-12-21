"""Optional crop/organ head sharing the existing classifier's final features.

No head is initialized from random weights for inference. An organ declaration
needs explicit metadata and matching trained tensors in the standard checkpoint.
"""
from dataclasses import dataclass
import math
import re

import torch
from torch import nn


ORGANS = frozenset({"leaf", "edible_organ", "whole_plant"})
HEAD_KEYS = frozenset({"organ_head.weight", "organ_head.bias"})


def unavailable_organ():
    return {"organ": "unknown", "organ_source": "unavailable", "organ_status": "unavailable",
            "organ_score": None, "organ_candidates": []}


def _number(config, key, default=None):
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"organ_head.{key} must be a finite number")
    return float(value)


def _sha256(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"organ_head.{name} must be an explicit SHA256")


@dataclass(frozen=True)
class OrganRuntime:
    labels: tuple[str, ...]
    feature_layer: nn.Linear
    head: nn.Linear
    threshold: float
    margin: float
    temperature: float
    validated: bool
    development_only: bool

    @torch.inference_mode()
    def predict(self, features, *, with_probabilities=False):
        value = torch.as_tensor(features, device=self.head.weight.device, dtype=self.head.weight.dtype)
        if value.shape != (1, self.head.in_features) or not torch.isfinite(value).all():
            raise ValueError("Organ features must be finite 1 x classifier-input-dimension")
        logits = self.head(value)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite organ logits")
        probabilities = (logits / self.temperature).softmax(1)
        if not torch.isfinite(probabilities).all():
            raise ValueError("Nonfinite organ probabilities")
        scores = probabilities[0].cpu().tolist()
        ranking = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        first, second = ranking[:2]
        valid = self.validated and not self.development_only
        accepted = valid and scores[first] >= self.threshold and scores[first] - scores[second] >= self.margin
        result = {
            "organ": self.labels[first] if accepted else "unknown", "organ_source": "model",
            "organ_status": "recognized" if accepted else ("uncertain" if valid else "unvalidated"),
            "organ_score": round(scores[first], 6),
            "organ_candidates": [{"id": self.labels[index], "score": round(scores[index], 6)} for index in ranking],
        }
        return (result, scores) if with_probabilities else result


def load_organ_head(model, metadata, state):
    """Attach only explicitly saved organ tensors before strict model loading.

    The caller still loads the entire checkpoint strictly, moves the model to
    its target device, and verifies that the captured feature layer is the
    final affine crop classifier. The model's ordinary forward stays intact.
    """
    keys = {key for key in state if key.startswith("organ_head.")}
    config = metadata.get("organ_head")
    if config is None:
        if keys:
            raise ValueError("Organ weights have no explicit organ_head metadata")
        return None
    if not isinstance(config, dict) or metadata.get("task") != "crop_identification":
        raise ValueError("organ_head requires crop_identification metadata")
    labels = config.get("labels")
    if (not isinstance(labels, list) or len(labels) != len(ORGANS)
            or any(not isinstance(label, str) for label in labels) or set(labels) != ORGANS):
        raise ValueError("organ_head.labels must contain leaf, edible_organ and whole_plant exactly once")
    name = config.get("feature_layer")
    if (not isinstance(name, str) or re.fullmatch(r"[A-Za-z_]\w*(?:\.(?:[A-Za-z_]\w*|[0-9]+))*", name) is None
            or name.split(".")[0] == "organ_head"):
        raise ValueError("organ_head.feature_layer must name the final crop Linear module")
    try:
        layer = model.get_submodule(name)
    except AttributeError as error:
        raise ValueError("organ_head.feature_layer was not found") from error
    dimension = config.get("in_features")
    if (not isinstance(layer, nn.Linear) or layer.out_features != len(metadata["labels"])
            or type(dimension) is not int or dimension < 1 or dimension != layer.in_features):
        raise ValueError("Organ feature/classifier dimensions do not match metadata")
    threshold, margin = _number(config, "threshold"), _number(config, "margin", 0.0)
    temperature = _number(config, "temperature", 1.0)
    if not 0 < threshold < 1 or not 0 <= margin < 1 or temperature <= 0:
        raise ValueError("Invalid organ threshold/margin/temperature")
    if type(config.get("validated")) is not bool or type(config.get("development_only")) is not bool:
        raise ValueError("organ_head requires explicit validated/development_only booleans")
    _sha256(config.get("training_manifest_sha256"), "training_manifest_sha256")
    if config["validated"]:
        if config.get("calibration_split") != "val":
            raise ValueError("Validated organ head requires val calibration")
        _sha256(config.get("validation_manifest_sha256"), "validation_manifest_sha256")
    if keys != HEAD_KEYS:
        raise ValueError("organ_head requires exactly the saved trained weight and bias")
    for key, shape in (("organ_head.weight", (len(labels), dimension)), ("organ_head.bias", (len(labels),))):
        tensor = state[key]
        if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                or tensor.dtype != layer.weight.dtype or not torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid saved organ tensor: {key}")
    if hasattr(model, "organ_head"):
        raise ValueError("Refusing to replace an existing organ_head module")
    # Meta construction has no random real tensors and does not advance RNG.
    # assign=True materializes exclusively the two verified checkpoint tensors.
    head = nn.Linear(dimension, len(labels), device="meta", dtype=layer.weight.dtype)
    head.load_state_dict({"weight": state["organ_head.weight"], "bias": state["organ_head.bias"]},
                         strict=True, assign=True)
    model.add_module("organ_head", head)
    return OrganRuntime(tuple(labels), layer, head, threshold, margin, temperature,
                        config["validated"], config["development_only"])
