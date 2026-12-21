"""Fixed text logits plus train-cache affinities, following Tip-Adapter.

The BioCLIP text encoder and image encoder stay frozen. Text encoding, real
cache selection and validation searches require a separately reviewed recipe.
This module performs no I/O, model loading or network/GPU work.

Method: https://github.com/gaopengcuhk/Tip-Adapter (ECCV 2022).
Our cache uses existing clean-image features without the paper's repeated
augmentation cache averaging; report that difference when using this helper.
"""
from dataclasses import dataclass
import math

import numpy as np


def _labels(labels):
    if (not labels or len(labels) < 2 or any(not isinstance(x, str) or not x for x in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError('Explicit distinct class labels required')
    return tuple(labels)


def _finite_scalar(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not math.isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(name + ' must be finite and ' + ('positive' if positive else 'nonnegative'))
    return float(value)


def unit_rows(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or min(values.shape, default=0) < 1 or not np.isfinite(values).all():
        raise ValueError('Features must be a nonempty finite matrix')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError('Feature vectors must have finite nonzero norms')
    return values / norms


def text_prototypes(embeddings):
    """Normalize each prompt, average fixed prompts per class, normalize again.

    Input coordinates are classes x fixed templates x embedding dimensions.
    No images or class labels are used to optimize these frozen text vectors.
    """
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 3 or min(values.shape, default=0) < 1:
        raise ValueError('Text embeddings need class/template/feature coordinates')
    classes, templates, width = values.shape
    normalized = unit_rows(values.reshape(classes * templates, width)).reshape(values.shape)
    return unit_rows(normalized.mean(axis=1))


def zero_shot_logits(image_features, class_text_features, *, logit_scale):
    """A fixed positive scale times image/text cosine similarities."""
    scale = _finite_scalar(logit_scale, 'Fixed text logit scale', positive=True)
    queries, text = unit_rows(image_features), unit_rows(class_text_features)
    if queries.shape[1] != text.shape[1]:
        raise ValueError('Image/text embedding dimensions differ')
    return scale * queries @ text.T


def select_cache_rows(rows, labels, *, shots=16, seed=42, split='train'):
    """Choose equal shots/class, round-robin over declared groups without reuse.

    Each round visits currently nonempty groups in seeded random order and
    chooses one remaining row from each. A group with too few rows can exhaust;
    otherwise per-class group representation differs by at most one row.
    Returned indices reference the supplied train-only manifest row order.
    """
    labels = _labels(labels)
    if split != 'train' or not rows or any(r.get('split') != 'train' for r in rows):
        raise ValueError('Cache keys may only come from nonempty train rows')
    if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
        raise ValueError('A positive integer shots/class is required')
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('A nonnegative fixed integer seed is required')
    if any(r.get('label') not in labels or not r.get('group') or not r.get('sha256') for r in rows):
        raise ValueError('Cache rows need known labels, groups and image SHA identities')
    if len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('Cache input contains duplicate image identities')
    rng, selected = np.random.default_rng(seed), []
    for label in labels:
        members = [i for i, row in enumerate(rows) if row['label'] == label]
        if len(members) < shots:
            raise ValueError('Insufficient train rows for equal shots in class ' + label)
        groups = sorted({str(rows[i]['group']) for i in members})
        remaining = {g: [i for i in members if str(rows[i]['group']) == g] for g in groups}
        chosen = []
        while len(chosen) < shots:
            active = [g for g in groups if remaining[g]]
            for g in rng.permutation(active):
                position = int(rng.integers(len(remaining[g])))
                chosen.append(remaining[g].pop(position))
                if len(chosen) == shots:
                    break
        selected.extend(chosen)
    return np.asarray(selected, dtype=np.int64)


def _targets(targets, count, classes):
    values = np.asarray(targets)
    if (values.shape != (count,) or values.dtype.kind not in 'iu'
            or (values < 0).any() or (values >= classes).any()):
        raise ValueError('Integer targets must match declared class coordinates')
    return values.astype(np.int64, copy=False)


def cache_vote_logits(image_features, cache_features, cache_targets, *, classes, beta):
    """exp[-beta * (1 - cosine)] @ one_hot(train labels), without KNN pruning."""
    beta = _finite_scalar(beta, 'Cache beta', positive=True)
    if isinstance(classes, bool) or not isinstance(classes, int) or classes < 2:
        raise ValueError('At least two class coordinates are required')
    queries, keys = unit_rows(image_features), unit_rows(cache_features)
    if queries.shape[1] != keys.shape[1]:
        raise ValueError('Query/cache feature dimensions differ')
    targets = _targets(cache_targets, len(keys), classes)
    counts = np.bincount(targets, minlength=classes)
    if counts.min() < 1 or not (counts == counts[0]).all():
        raise ValueError('Cache must contain the same positive shots for every class')
    cosine = np.clip(queries @ keys.T, -1., 1.)
    return np.exp(-beta * (1. - cosine)) @ np.eye(classes, dtype=np.float64)[targets]


def tip_logits(text_logits, vote_logits, *, alpha):
    """Retain the text prior even when its prediction conflicts with the cache."""
    alpha = _finite_scalar(alpha, 'Cache alpha')
    text, votes = np.asarray(text_logits, dtype=np.float64), np.asarray(vote_logits, dtype=np.float64)
    if (text.ndim != 2 or min(text.shape, default=0) < 1 or votes.shape != text.shape
            or not np.isfinite(text).all() or not np.isfinite(votes).all()):
        raise ValueError('Text/cache logits must be aligned finite matrices')
    logits = text + alpha * votes
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite combined Tip-Adapter logits')
    return logits


def _metrics(targets, logits, classes):
    predicted = logits.argmax(axis=1)
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (targets, predicted), 1)
    diagonal = np.diag(matrix)
    precision = np.divide(diagonal, matrix.sum(0), out=np.zeros(classes), where=matrix.sum(0) > 0)
    recall = np.divide(diagonal, matrix.sum(1), out=np.zeros(classes), where=matrix.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(classes), where=precision + recall > 0)
    return {'accuracy': float((predicted == targets).mean()), 'macro_f1': float(f1.mean()),
            'recall': recall.tolist(), 'support': matrix.sum(1).tolist(), 'confusion_matrix': matrix.tolist()}


@dataclass
class AdapterSelection:
    alpha: float
    beta: float
    logits: np.ndarray
    metrics: dict
    search: list


def select_hyperparameters(image_features, targets, class_text_features, cache_features, cache_targets,
                           *, labels, alpha_values, beta_values, logit_scale, selection_split='val'):
    """Select the first maximum val Macro-F1 in declared alpha/beta order.

    Train-cache identities must be fixed before calling. This function accepts
    validation only and supplies no final-test selection path or release flag.
    """
    labels = _labels(labels)
    if selection_split != 'val':
        raise ValueError('Tip-Adapter hyperparameter selection uses val only')
    alphas = [_finite_scalar(a, 'Cache alpha') for a in alpha_values]
    betas = [_finite_scalar(b, 'Cache beta', positive=True) for b in beta_values]
    if not alphas or not betas or len(set(alphas)) != len(alphas) or len(set(betas)) != len(betas):
        raise ValueError('Nonempty distinct alpha and beta grids are required')
    baseline = zero_shot_logits(image_features, class_text_features, logit_scale=logit_scale)
    if baseline.shape[1] != len(labels):
        raise ValueError('Text prototypes and declared class labels differ')
    targets = _targets(targets, len(baseline), len(labels))
    votes = {b: cache_vote_logits(image_features, cache_features, cache_targets, classes=len(labels), beta=b) for b in betas}
    selected, search = None, []
    for alpha in alphas:
        for beta in betas:
            logits = tip_logits(baseline, votes[beta], alpha=alpha)
            metric = _metrics(targets, logits, len(labels))
            search.append({'alpha': alpha, 'beta': beta, **metric})
            if selected is None or metric['macro_f1'] > selected.metrics['macro_f1']:
                selected = AdapterSelection(alpha, beta, logits, metric, search)
    return selected
