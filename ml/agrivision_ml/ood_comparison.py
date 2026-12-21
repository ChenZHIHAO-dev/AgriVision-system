"""Train-only cached-feature OOD comparisons, separate from product promotion.

Known validation coverage, unknown acceptance and confidence+OOD conjunctions
are reported separately. Callers must review/pin the actual corpora and model.
"""
from dataclasses import dataclass
from copy import copy
import math

import numpy as np

from .ood import KNNIndex, ViMScorer, calibrate_threshold, energy_score, evaluate_ood, msp_score


@dataclass
class OODComparison:
    reports: dict
    scores: dict
    indexes: dict


@dataclass
class OODGridSelection:
    reports: dict
    scores: dict
    indexes: dict
    winner: str
    selection_policy: dict


def _matrix(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or min(value.shape, default=0) < 1 or not np.isfinite(value).all():
        raise ValueError(name + ' must be a nonempty finite matrix')
    return value


def _confidence(logits, threshold, margin):
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    ranked = np.sort(probabilities, axis=1)
    return (ranked[:, -1] >= threshold) & (ranked[:, -1] - ranked[:, -2] >= margin)


def _known_acceptance(mask, truth, predicted, labels):
    return {'coverage': float(mask.mean()), 'accepted_images': int(mask.sum()),
            'accuracy': float((truth[mask] == predicted[mask]).mean()) if mask.any() else None,
            'per_class': {label: {
                'images': int((truth == i).sum()), 'accepted_images': int((mask & (truth == i)).sum()),
                'coverage': float(mask[truth == i].mean()) if (truth == i).any() else None,
                'accuracy': float((predicted[mask & (truth == i)] == i).mean()) if (mask & (truth == i)).any() else None,
            } for i, label in enumerate(labels)}}


def compare_ood(train_features, train_logits, known_features, known_logits, known_targets,
                unknown_features, unknown_logits, weight, bias, *, labels,
                knn_k=50, vim_principal_dim=512, coverage=.95, temperature=1.,
                confidence_threshold=.8, confidence_margin=.2,
                train_split='train', known_split='val', unknown_role='development_unknown'):
    """Return four fitted score comparisons; never fit on unknown/known-val.

    A verified final set is not an admissible calibration input. Frozen diagnostic
    scoring later uses the returned indexes and saved threshold independently.
    Features must be the actual final affine layer inputs and logits must be raw.
    """
    if train_split != 'train' or known_split != 'val' or unknown_role not in ('development_unknown', 'seen_diagnostic'):
        raise ValueError('Only train fitting, known-val calibration and declared development diagnostics allowed')
    numeric = (temperature, coverage, confidence_threshold, confidence_margin)
    if (any(isinstance(x, bool) or not math.isfinite(x) for x in numeric) or temperature <= 0
            or not 0 < coverage <= 1 or not 0 <= confidence_threshold <= 1 or not 0 <= confidence_margin <= 1):
        raise ValueError('Invalid finite score/calibration/confidence policy')
    if not labels or len(set(labels)) != len(labels):
        raise ValueError('Explicit distinct classifier label coordinates required')
    weight = _matrix(weight, 'classifier weight')
    bias = np.asarray(bias, dtype=np.float64)
    if weight.shape[0] != len(labels) or len(labels) < 2 or bias.shape != (len(labels),) or not np.isfinite(bias).all():
        raise ValueError('Classifier coordinates differ from labels')
    pairs = []
    for features, logits, name in ((train_features, train_logits, 'train'),
                                   (known_features, known_logits, 'known_val'),
                                   (unknown_features, unknown_logits, 'unknown')):
        x, z = _matrix(features, name + ' features'), _matrix(logits, name + ' logits')
        if x.shape[1] != weight.shape[1] or z.shape != (len(x), len(labels)):
            raise ValueError(name + ' feature/logit dimensions do not match classifier')
        if not np.allclose(x @ weight.T + bias, z, rtol=1e-4, atol=1e-4):
            raise ValueError(name + ' cache is not raw logits from the declared final affine input')
        pairs.append((x, z))
    (train_x, train_z), (known_x, known_z), (unknown_x, unknown_z) = pairs
    truth = np.asarray(known_targets)
    if (truth.shape != (len(known_x),) or truth.dtype.kind not in 'iu'
            or (truth < 0).any() or (truth >= len(labels)).any()):
        raise ValueError('Known-val targets must align with classifier coordinates')
    knn = KNNIndex(k=knn_k).fit(train_x, split='train')
    vim = ViMScorer(vim_principal_dim).fit(train_x, weight, bias, split='train')
    score_pairs = {
        'msp': (msp_score(known_z, temperature=temperature), msp_score(unknown_z, temperature=temperature)),
        'energy': (energy_score(known_z, temperature=temperature), energy_score(unknown_z, temperature=temperature)),
        'knn': (knn.score(known_x), knn.score(unknown_x)),
        'vim': (vim.score(known_x, known_z), vim.score(unknown_x, unknown_z)),
    }
    confidence_known = _confidence(known_z, confidence_threshold, confidence_margin)
    confidence_unknown = _confidence(unknown_z, confidence_threshold, confidence_margin)
    reports, scores = {}, {}
    for method, (known_score, unknown_score) in score_pairs.items():
        threshold = calibrate_threshold(known_score, coverage=coverage, split='val')
        known_accept, unknown_accept = known_score <= threshold, unknown_score <= threshold
        joint_known, joint_unknown = known_accept & confidence_known, unknown_accept & confidence_unknown
        reports[method] = {
            'score_direction': 'higher_is_more_unknown', 'calibration_split': 'val',
            'calibration_policy': 'known-only ID coverage; unknown diagnostics do not set thresholds',
            'unknown_role': unknown_role, 'threshold': float(threshold),
            'metrics': evaluate_ood(known_score, unknown_score, threshold=threshold, target_tpr=coverage),
            'ood_only_known': _known_acceptance(known_accept, truth, known_z.argmax(1), labels),
            'joint_known': _known_acceptance(joint_known, truth, known_z.argmax(1), labels),
            'ood_only_unknown_false_acceptance': float(unknown_accept.mean()),
            'joint_unknown_false_acceptance': float(joint_unknown.mean()),
            'legacy_confidence': {'threshold': confidence_threshold, 'margin': confidence_margin,
                                  'known_coverage': float(confidence_known.mean())},
            'deployment_promotion': False,
        }
        scores[method] = {'known_scores': known_score, 'unknown_scores': unknown_score,
                         'known_accept': known_accept, 'unknown_accept': unknown_accept,
                         'joint_known_accept': joint_known, 'joint_unknown_accept': joint_unknown}
    return OODComparison(reports, scores, {'knn': knn, 'vim': vim})


def binomial_interval(accepted, total, *, confidence=.95):
    """Two-sided exact interval: zero observed false accepts is not zero risk."""
    from scipy.stats import binomtest

    if (type(accepted) is not int or type(total) is not int or not 0 <= accepted <= total
            or total < 1 or not 0 < confidence < 1):
        raise ValueError('Invalid binomial counts/confidence')
    interval = binomtest(accepted, total).proportion_ci(confidence_level=confidence, method='exact')
    return {'method': 'Clopper-Pearson', 'confidence_level': confidence,
            'accepted': accepted, 'total': total, 'rate': accepted / total,
            'lower': float(interval.low), 'upper': float(interval.high)}


def compare_ood_grid(train_features, train_logits, known_features, known_logits, known_targets,
                     unknown_val_pools, weight, bias, *, labels, knn_values=(5, 10, 20, 50),
                     vim_principal_dim=512, coverage=.95, temperature=1.,
                     confidence_threshold=.8, confidence_margin=.2, confidence_temperature=1.,
                     selection_order=None, pool_names=('far', 'near')):
    """Select on far/near unknown-val only; final arrays are not an argument.

    The train bank and ViM are fitted once. Thresholds remain known-val-only.
    Ranking uses OOD-only FAR at the same empirical known-val coverage count;
    confidence-gate rejection cannot make a bad OOD method appear successful.
    Ties in score can exceed that coverage count; those methods are reported but
    excluded from the comparable selection. No threshold is tuned on unknowns.
    """
    if tuple(pool_names) not in (('far', 'near'), ('far',)) or set(unknown_val_pools) != set(pool_names):
        raise ValueError('Distinct nonempty far and near unknown-val pools are required')
    if (not knn_values or any(type(k) is not int or k < 1 for k in knn_values)
            or len(set(knn_values)) != len(knn_values)):
        raise ValueError('Explicit distinct positive K values are required')
    if (isinstance(confidence_temperature, bool) or not math.isfinite(confidence_temperature)
            or confidence_temperature <= 0):
        raise ValueError('Invalid classifier confidence temperature')
    pools, offsets = {}, {}
    start = 0
    for name in pool_names:
        value = unknown_val_pools[name]
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError('Unknown-val pools need features and raw logits')
        x, z = _matrix(value[0], name + ' features'), _matrix(value[1], name + ' logits')
        if len(x) != len(z):
            raise ValueError('Unknown-val feature/logit row count differs')
        pools[name] = (x, z)
        offsets[name] = slice(start, start + len(x))
        start += len(x)
    unknown_x = np.concatenate([pools[name][0] for name in pool_names])
    unknown_z = np.concatenate([pools[name][1] for name in pool_names])
    base = compare_ood(train_features, train_logits, known_features, known_logits, known_targets,
                       unknown_x, unknown_z, weight, bias, labels=labels,
                       knn_k=max(knn_values), vim_principal_dim=vim_principal_dim, coverage=coverage,
                       temperature=temperature, confidence_threshold=confidence_threshold,
                       confidence_margin=confidence_margin, unknown_role='development_unknown')
    names = {'knn': 'knn' + str(max(knn_values)), 'vim': 'vim' + str(vim_principal_dim)}
    pairs = {names.get(method, method): (scores['known_scores'], scores['unknown_scores'])
             for method, scores in base.scores.items()}
    indexes = {names[method]: index for method, index in base.indexes.items()}
    for k in knn_values:
        key = 'knn' + str(k)
        if key in pairs:
            continue
        # A shallow copy shares the already train-fitted, normalized bank. Only
        # the kth distance changes; ViM's eigendecomposition is never repeated.
        index = copy(base.indexes['knn'])
        index.k = k
        pairs[key] = (index.score(known_features), index.score(unknown_x))
        indexes[key] = index
    methods = set(pairs)
    order = list(selection_order) if selection_order is not None else sorted(methods)
    if len(order) != len(set(order)) or set(order) != methods:
        raise ValueError('Selection tie order must predeclare every method exactly once')
    target_count = math.ceil(coverage * len(known_features))
    confidence_known = _confidence(np.asarray(known_logits) / confidence_temperature,
                                   confidence_threshold, confidence_margin)
    reports, scores = {}, {}
    for method, (known_score, unknown_score) in pairs.items():
        threshold = calibrate_threshold(known_score, coverage=coverage, split='val')
        accepted = known_score <= threshold
        pool_reports = {}
        for name, interval in offsets.items():
            values = unknown_score[interval]
            accept = values <= threshold
            confidence = _confidence(pools[name][1] / confidence_temperature, confidence_threshold, confidence_margin)
            pool_reports[name] = {
                'metrics': evaluate_ood(known_score, values, threshold=threshold, target_tpr=coverage),
                'false_acceptance': binomial_interval(int(accept.sum()), len(accept)),
                'joint_false_acceptance': binomial_interval(int((accept & confidence).sum()), len(accept)),
            }
        reports[method] = {
            'threshold': float(threshold), 'threshold_origin': 'known_val_only',
            'score_direction': 'higher_is_unknown', 'calibration_split': 'val',
            'known_coverage_comparable': int(accepted.sum()) == target_count,
            'known': _known_acceptance(accepted, np.asarray(known_targets), np.asarray(known_logits).argmax(1), labels),
            'joint_known': _known_acceptance(accepted & confidence_known, np.asarray(known_targets),
                                             np.asarray(known_logits).argmax(1), labels),
            'unknown_val': pool_reports,
            'worst_pool_false_accept_rate': max(v['false_acceptance']['rate'] for v in pool_reports.values()),
            'mean_pool_false_accept_rate': float(np.mean([v['false_acceptance']['rate'] for v in pool_reports.values()])),
            'selection_role': 'unknown_val', 'classifier_confidence_temperature': confidence_temperature,
        }
        scores[method] = {'known_scores': known_score,
                          **{name + '_scores': unknown_score[offsets[name]] for name in pool_names}}
    eligible = [method for method in order if reports[method]['known_coverage_comparable']]
    if not eligible:
        raise ValueError('No method has the predeclared comparable empirical known-val coverage')
    winner = min(eligible, key=lambda method: (reports[method]['worst_pool_false_accept_rate'],
                                             reports[method]['mean_pool_false_accept_rate'], order.index(method)))
    policy = {'threshold_fit': 'known_val_only', 'index_fit': 'train_only',
              'unknown_selection': 'unknown_val_far_and_near_only' if len(pool_names) == 2 else 'unknown_val_far_only',
              'primary': 'minimum_worst_pool_ood_only_false_accept_rate',
              'secondary': 'minimum_unweighted_mean_pool_ood_only_false_accept_rate',
              'tie_order': order, 'known_coverage_target': coverage,
              'comparable_known_accepted_count': target_count, 'known_count': len(known_features),
              'score_ties_with_excess_coverage': 'report_but_exclude_from_selection',
              'final_pool_used_for_selection': False}
    return OODGridSelection(reports, scores, indexes, winner, policy)


def score_locked_ood(method, threshold, known_features, known_logits, unknown_final_pools, *,
                     scorer=None, temperature=1., target_tpr=.95, pool_names=('far', 'near')):
    """One locked method only; no fit, tuning, alternative methods or selection."""
    if method not in {'msp', 'energy', 'knn', 'vim'} or type(threshold) not in {int, float} or not np.isfinite(threshold):
        raise ValueError('A supported method and finite locked threshold are required')
    if tuple(pool_names) not in (('far', 'near'), ('far',)) or set(unknown_final_pools) != set(pool_names):
        raise ValueError('Distinct far and near final pools are required')
    if method in {'knn', 'vim'} and (scorer is None or temperature != 1.):
        raise ValueError('Feature OOD needs its locked train-fitted scorer and raw logits')
    def score(x, z):
        if method == 'msp':
            return msp_score(z, temperature=temperature)
        if method == 'energy':
            return energy_score(z, temperature=temperature)
        return scorer.score(x) if method == 'knn' else scorer.score(x, z)
    known = score(known_features, known_logits)
    results = {}
    for name in pool_names:
        x, z = unknown_final_pools[name]
        values = score(x, z)
        results[name] = {'metrics': evaluate_ood(known, values, threshold=threshold, target_tpr=target_tpr),
                         'false_acceptance': binomial_interval(int((values <= threshold).sum()), len(values))}
    return {'method': method, 'locked_threshold': float(threshold), 'threshold_origin': 'known_val_only',
            'method_count': 1, 'final_used_for_selection': False,
            'descriptive_fpr95_does_not_change_locked_threshold': True, 'unknown_final': results}
