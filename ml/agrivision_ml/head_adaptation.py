"""CPU adaptation of frozen feature heads, with algebraic affine export.

The contrastive arm uses two feature-dropout views. It does not augment images
or update either encoder. Its matched CE control has the same parameterization.
"""
import hashlib
import math
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .adaptation import supervised_contrastive_loss
from .ood import logit_norm_loss
from .train import metrics


METHODS = ('affine_ce', 'logitnorm', 'factorized_ce', 'supcon')


class _RetainedPrefixLinear(nn.Module):
    """Only the suffix is a Parameter; AdamW cannot decay frozen prefix rows."""

    def __init__(self, weight, bias, prefix):
        super().__init__()
        self.register_buffer('prefix_weight', weight[:prefix].detach().clone())
        self.register_buffer('prefix_bias', bias[:prefix].detach().clone())
        self.suffix_weight = nn.Parameter(weight[prefix:].detach().clone())
        self.suffix_bias = nn.Parameter(bias[prefix:].detach().clone())
        self._prefix_weight_bytes = self.prefix_weight.contiguous().view(torch.uint8).clone()
        self._prefix_bias_bytes = self.prefix_bias.contiguous().view(torch.uint8).clone()

    @property
    def weight(self):
        return torch.cat((self.prefix_weight, self.suffix_weight), dim=0)

    @property
    def bias(self):
        return torch.cat((self.prefix_bias, self.suffix_bias), dim=0)

    def forward(self, value):
        return F.linear(value, self.weight, self.bias)

    def verify_prefix(self):
        if (not torch.equal(self.prefix_weight.contiguous().view(torch.uint8), self._prefix_weight_bytes)
                or not torch.equal(self.prefix_bias.contiguous().view(torch.uint8), self._prefix_bias_bytes)):
            raise ValueError('Frozen classifier prefix changed at the byte level')


def _matrix(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or min(value.shape) < 1 or not np.isfinite(value).all():
        raise ValueError(name + ' must be a finite nonempty matrix')
    return value


def _head(weight, bias):
    weight = _matrix(weight, 'Head weight')
    bias = np.asarray(bias, dtype=np.float64)
    if bias.shape != (weight.shape[0],) or not np.isfinite(bias).all():
        raise ValueError('Head bias and class coordinates differ')
    return weight, bias


def merge_projection(weight, bias, projection_weight, projection_bias):
    """Fold H(Px+p)+h into one affine head on the original feature axes."""
    weight, bias = _head(weight, bias)
    projection_weight, projection_bias = _head(projection_weight, projection_bias)
    if weight.shape[1] != projection_weight.shape[0]:
        raise ValueError('Projection and classifier coordinates differ')
    return weight @ projection_weight, weight @ projection_bias + bias


def interpolate_heads(weight_a, bias_a, weight_b, bias_b, alpha, *, labels_a, labels_b,
                      feature_identity_a, feature_identity_b):
    """A head-only interpolation control; not heterogeneous encoder WiSE-FT."""
    left, left_bias = _head(weight_a, bias_a)
    right, right_bias = _head(weight_b, bias_b)
    if (not labels_a or tuple(labels_a) != tuple(labels_b) or len(set(labels_a)) != len(labels_a)
            or len(labels_a) != len(left) or left.shape != right.shape):
        raise ValueError('Interpolation needs identical class and feature coordinates')
    if (not isinstance(feature_identity_a, str) or re.fullmatch(r'[0-9a-f]{64}', feature_identity_a) is None
            or feature_identity_a != feature_identity_b):
        raise ValueError('Interpolation needs the identical frozen feature identity')
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('Interpolation alpha must be finite in [0, 1]')
    return (1-alpha)*left + alpha*right, (1-alpha)*left_bias + alpha*right_bias


def fit_head(train_x, train_y, val_x, val_y, initial_weight, initial_bias, *, method,
             sample_weights, score_fn, labels, epochs=20, batch_size=64, lr=1e-3, seed=42,
             weight_decay=1e-4, feature_dropout=.1, supcon_weight=.1, supcon_temperature=.1,
             logitnorm_temperature=.04, label_smoothing=0., grad_clip=1., deadline=None,
             train_split='train', validation_split='val', frozen_prefix=0):
    """Fit only original-train features; select by an explicit known-val callback.

    score_fn receives validation logits and returns the reviewed selection score.
    No unknown/test arrays or automatic pooled-score fallback enter this function.
    """
    if train_split != 'train' or validation_split != 'val':
        raise ValueError('Head fitting accepts train and known val only')
    if method not in METHODS or not callable(score_fn):
        raise ValueError('A supported method and explicit validation score function are required')
    x, vx = _matrix(train_x, 'Train features'), _matrix(val_x, 'Val features')
    weight, bias = _head(initial_weight, initial_bias)
    classes, width = weight.shape
    if (classes < 2 or x.shape[1] != width or vx.shape[1] != width
            or not isinstance(labels, (list, tuple)) or len(labels) != classes or len(set(labels)) != classes):
        raise ValueError('Frozen feature and class coordinates differ')
    if type(frozen_prefix) is not int or not 0 <= frozen_prefix < classes:
        raise ValueError('Frozen prefix must leave at least one trainable class')
    if frozen_prefix:
        if method not in ('affine_ce', 'logitnorm'):
            raise ValueError('A frozen prefix requires unchanged feature axes; projection methods are unsupported')
        if (not np.array_equal(weight[:frozen_prefix], weight[:frozen_prefix].astype(np.float32).astype(np.float64))
                or not np.array_equal(bias[:frozen_prefix], bias[:frozen_prefix].astype(np.float32).astype(np.float64))):
            raise ValueError('Frozen prefix must use exact FP32 parent classifier coordinates')
    targets, validation_targets = np.asarray(train_y), np.asarray(val_y)
    for target, count in [(targets, len(x)), (validation_targets, len(vx))]:
        if (target.shape != (count,) or target.dtype.kind not in 'iu'
                or (target < 0).any() or (target >= classes).any()):
            raise ValueError('Targets must be integer class coordinates')
    weights = np.asarray(sample_weights, dtype=np.float64)
    if (weights.shape != (len(x),) or not np.isfinite(weights).all() or (weights < 0).any()
            or not math.isfinite(float(weights.sum())) or weights.sum() <= 0
            or (np.bincount(targets, weights=weights, minlength=classes) <= 0).any()):
        raise ValueError('Train sample weights need positive finite mass for every class')
    if any(type(value) is not int or value < 1 for value in (epochs, batch_size)):
        raise ValueError('Positive integer epochs and batch size required')
    positive = (lr, supcon_temperature, logitnorm_temperature, grad_clip)
    nonnegative = (weight_decay, supcon_weight)
    if (any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in positive)
            or any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in nonnegative)
            or not 0 <= feature_dropout < 1 or not 0 <= label_smoothing < 1):
        raise ValueError('Invalid finite cached-head optimization settings')
    if deadline is not None and (isinstance(deadline, bool) or not math.isfinite(deadline)):
        raise ValueError('Deadline must be finite')
    if method == 'logitnorm' and label_smoothing != 0:
        raise ValueError('LogitNorm has no smoothing; its matched affine CE control must also use zero')

    def guard():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('Cached-head adaptation deadline exceeded')

    guard()
    factorized = method in ('factorized_ce', 'supcon')
    features = torch.from_numpy(x.astype(np.float32))
    truth = torch.from_numpy(targets.astype(np.int64))
    probabilities = torch.from_numpy(weights / weights.sum())
    started = time.monotonic()
    history = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if frozen_prefix:
            classifier = _RetainedPrefixLinear(torch.from_numpy(weight.astype(np.float32)),
                                               torch.from_numpy(bias.astype(np.float32)), frozen_prefix)
        else:
            classifier = nn.Linear(width, classes, device='cpu')
            with torch.no_grad():
                classifier.weight.copy_(torch.from_numpy(weight))
                classifier.bias.copy_(torch.from_numpy(bias))
        projection = nn.Linear(width, width, device='cpu') if factorized else None
        if projection is not None:
            with torch.no_grad():
                projection.weight.copy_(torch.eye(width))
                projection.bias.zero_()
        parameters = list(classifier.parameters()) + (list(projection.parameters()) if projection is not None else [])
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
        generator = torch.Generator(device='cpu').manual_seed(seed)

        def exported():
            if frozen_prefix:
                classifier.verify_prefix()
            current_weight = classifier.weight.detach().numpy().astype(np.float64)
            current_bias = classifier.bias.detach().numpy().astype(np.float64)
            if projection is not None:
                current_weight, current_bias = merge_projection(current_weight, current_bias,
                    projection.weight.detach().numpy(), projection.bias.detach().numpy())
            return current_weight.copy(), current_bias.copy()

        def validation():
            current_weight, current_bias = exported()
            logits = vx @ current_weight.T + current_bias
            if not np.isfinite(logits).all():
                raise ValueError('Nonfinite merged-head validation logits')
            score = score_fn(logits.copy())
            if isinstance(score, (bool, np.bool_)) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('Validation callback must return a finite score in [0, 1]')
            matrix = np.zeros((classes, classes), dtype=np.int64)
            np.add.at(matrix, (validation_targets, logits.argmax(1)), 1)
            return float(score), metrics(matrix), current_weight, current_bias

        best_score, initial_report, best_weight, best_bias = validation()
        initial_score, best_epoch, best_report = best_score, 0, initial_report
        for epoch in range(epochs):
            guard()
            indices = torch.multinomial(probabilities, len(x), replacement=True, generator=generator)
            losses, seen, contrast_total, maximum_norm = 0., 0, 0., 0.
            for offset in range(0, len(indices), batch_size):
                guard()
                selected = indices[offset:offset+batch_size]
                batch, target = features[selected], truth[selected]
                optimizer.zero_grad(set_to_none=True)
                if factorized:
                    views = torch.stack([F.dropout(batch, p=feature_dropout, training=True) for _ in range(2)], dim=1)
                    projected = projection(views)
                    logits = classifier(projected).flatten(0, 1)
                    loss = F.cross_entropy(logits, target.repeat_interleave(2), label_smoothing=label_smoothing)
                    contrast = (supervised_contrastive_loss(projected, target, temperature=supcon_temperature)
                                if method == 'supcon' else logits.new_zeros(()))
                    loss = loss + supcon_weight * contrast
                else:
                    logits = classifier(batch)
                    loss = (logit_norm_loss(logits, target, temperature=logitnorm_temperature) if method == 'logitnorm'
                            else F.cross_entropy(logits, target, label_smoothing=label_smoothing))
                    contrast = logits.new_zeros(())
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite cached-head training objective')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
                if not torch.isfinite(norm):
                    raise ValueError('Nonfinite cached-head gradient')
                optimizer.step()
                if frozen_prefix:
                    classifier.verify_prefix()
                losses += float(loss.detach()) * len(selected)
                contrast_total += float(contrast.detach()) * len(selected)
                maximum_norm = max(maximum_norm, float(norm))
                seen += len(selected)
            guard()
            score, report, current_weight, current_bias = validation()
            history.append({'epoch': epoch+1, 'loss': losses/seen, 'contrastive_loss': contrast_total/seen,
                'train_draws': seen, 'draw_indices_sha256': hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
                'selection_score': score, 'validation': report, 'max_gradient_norm': maximum_norm})
            if score > best_score:
                best_score, best_epoch, best_report = score, epoch+1, report
                best_weight, best_bias = current_weight, current_bias
    result = {'weight': best_weight, 'bias': best_bias, 'labels': list(labels), 'method': method,
        'best_epoch': best_epoch, 'selection_score': best_score, 'validation': best_report,
        'initial_selection_score': initial_score, 'initial_validation': initial_report, 'history': history,
        'epochs_completed': epochs, 'train_rows': len(x), 'val_rows': len(vx), 'device': 'cpu',
        'torch_threads': torch.get_num_threads(), 'elapsed_seconds': time.monotonic()-started,
        'replacement': True, 'encoder_updates': 0, 'input_feature_changes': False,
        'feature_augmentation': 'two dropout views' if factorized else 'none',
        'image_augmentation': False, 'supcon_scope': 'cached-feature projection, microbatch positives' if method=='supcon' else None,
        'export': 'single affine head on unchanged frozen feature axes', 'unknown_test_selection': False}
    if frozen_prefix:
        result.update(frozen_prefix=frozen_prefix, frozen_prefix_bitwise_verified=True,
                      trainable_classes=classes - frozen_prefix,
                      optimizer_scope='suffix_weight_and_bias_only')
    return result
