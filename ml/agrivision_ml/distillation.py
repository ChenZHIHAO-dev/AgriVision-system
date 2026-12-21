"""Offline response/feature distillation objective for the shared trainer.

Teachers see the clean original; the student may see one or two light augmented
views of that same original. This is cross-view KD, not online teacher inference.
Auxiliary projections are train-only and do not enter the deployed classifier.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .adaptation import FeatureDistillation, response_distillation_loss


class DistillationObjective(nn.Module):
    def __init__(self, student_dim, teachers, *, temperature=4., ce_weight=.5,
                 response_weight=.5, feature_weight=.1, label_smoothing=0.):
        super().__init__()
        if not teachers:
            raise ValueError('Offline distillation requires immutable teacher caches')
        first = teachers[0]
        if any(t.labels != first.labels or t.image_sha256 != first.image_sha256 for t in teachers[1:]):
            raise ValueError('Teacher caches have different class or train-row coordinates')
        values = (temperature, ce_weight, response_weight, feature_weight, label_smoothing)
        if (any(isinstance(v, bool) or not math.isfinite(v) for v in values) or temperature <= 0
                or min(ce_weight, response_weight, feature_weight) < 0 or ce_weight + response_weight <= 0
                or not 0 <= label_smoothing < 1):
            raise ValueError('Invalid finite distillation temperature or loss weights')
        self.teachers = list(teachers)  # CPU caches, not registered model buffers.
        self.labels, self.student_dim = first.labels, student_dim
        self.temperature, self.label_smoothing = temperature, label_smoothing
        self.ce_weight, self.response_weight, self.feature_weight = ce_weight, response_weight, feature_weight
        self.feature_projection = FeatureDistillation(student_dim, [t.features.shape[1] for t in teachers])

    def forward(self, logits, features, targets, row_indices):
        """Return loss sum and original-image mass for exact accumulation."""
        if (not isinstance(targets, torch.Tensor) or targets.ndim != 1 or not len(targets)
                or targets.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
            raise ValueError('Student targets must be a nonempty integer class vector')
        count = len(targets)
        if (logits.ndim != 2 or logits.shape[1] != len(self.labels) or len(logits) % count
                or len(logits) // count not in (1, 2) or features.shape != (len(logits), self.student_dim)
                or not torch.isfinite(logits).all() or not torch.isfinite(features).all()):
            raise ValueError('Student logits/features must align with one/two views and the final classifier input')
        target = targets.to(device=logits.device, dtype=torch.long)
        batches = [teacher.batch(row_indices, device=logits.device) for teacher in self.teachers]
        if any(not torch.equal(batch['targets'], target) for batch in batches):
            raise ValueError('Student image labels and cached teacher row indices do not match')
        views = len(logits) // count
        teacher_logits = [batch['logits'].repeat_interleave(views, dim=0) for batch in batches]
        teacher_features = [batch['features'].repeat_interleave(views, dim=0) for batch in batches]
        ce = F.cross_entropy(logits.float(), target.repeat_interleave(views), label_smoothing=self.label_smoothing)
        response = response_distillation_loss(logits, teacher_logits, temperature=self.temperature)
        feature = self.feature_projection(features, teacher_features)
        loss = self.ce_weight * ce + self.response_weight * response + self.feature_weight * feature
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite distillation objective')
        return loss * count, count, {'ce': ce.detach(), 'response': response.detach(),
            'feature': feature.detach(), 'original_images': count, 'student_views': views}
