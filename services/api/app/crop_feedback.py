"""Crop choices kept as unverified feedback.

Records live in memory for the lifetime of the service process only. They hold
no photo, account, client or record identifier and are never written to a
training manifest; review and deduplication decide later what may be used.

Not covered yet (deferred on purpose): long-term storage, a read endpoint, review
and deduplication, and the consent such storage would need.
"""

from collections import deque
from copy import deepcopy
from threading import Lock
import uuid
from .request_transaction import CURRENT

LIMIT = 500


class CropFeedback:
    def __init__(self, limit=LIMIT):
        self.events = deque(maxlen=limit)
        self._lock = Lock()

    def add(self, event):
        staged=CURRENT.get()
        if staged is not None:
            saved=deepcopy(event)
            staged.effects.append(lambda:self._append(saved))
            return deepcopy(saved)
        return self._append(event)

    def _append(self,event):
        with self._lock:
            self.events.append(deepcopy(event))
        return deepcopy(event)

    def pending(self):
        """Unverified events, oldest first."""
        with self._lock:
            return deepcopy(list(self.events))


def correction_event(*, previous_routing, new_crop, original_request_id, new_request_id, created_at,
                     crop_thresholds, expert_thresholds, prediction, original_routing=None):
    routing = previous_routing or {}
    # Across successive corrections the model's first prediction stays the
    # reference; a manual choice made earlier never stands in for it.
    model = original_routing if original_routing is not None else routing
    previous_crop = routing.get("crop_id")
    if new_crop is None:
        kind = "declined"
    elif routing.get("crop_source") == "user_confirmed":
        kind = "reconfirmed" if previous_crop == new_crop else "corrected"
    elif previous_crop is None:
        kind = "chosen"
    else:
        kind = "confirmed" if previous_crop == new_crop else "corrected"
    return {
        "event_id": uuid.uuid4().hex,
        "created_at": created_at,
        "original_request_id": original_request_id,
        "new_request_id": new_request_id,
        "kind": kind,
        "original_prediction": {
            "crop_id": model.get("crop_id"),
            "crop_name": model.get("crop_name"),
            "score": model.get("crop_score"),
            "candidates": model.get("crop_candidates") or [],
            "model_version": model.get("crop_model_version"),
        },
        "previous_selection": {"crop_id": previous_crop, "source": routing.get("crop_source")},
        "new_selection": {"crop_id": new_crop},
        "routing_reason": {"decision": routing.get("decision"), "stop_reason": routing.get("stop_reason")},
        "model_thresholds": {"crop": crop_thresholds, "expert": expert_thresholds},
        "inference": {
            "status": (prediction or {}).get("status"),
            "rejection_reason": (prediction or {}).get("rejection_reason"),
            "expert_called": bool((prediction or {}).get("expert_called")),
            "crop_ood_skipped": bool((prediction or {}).get("routing", {}).get("crop_ood_skipped")),
            "expert_version": (prediction or {}).get("model_version"),
            "experimental": bool((prediction or {}).get("experimental")),
            "organ_source": (prediction or {}).get("routing", {}).get("organ_source"),
            "organ_verified": bool((prediction or {}).get("routing", {}).get("organ_verified")),
            "validation_scope": (prediction or {}).get("validation_scope"),
        },
        "review": "unverified",
    }
