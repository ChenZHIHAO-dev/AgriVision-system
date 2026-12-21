import math

import numpy as np
import pytest

from ml.agrivision_ml.ood_comparison import compare_ood


@pytest.fixture
def matrices():
    rng = np.random.default_rng(23)
    train = rng.normal(size=(40, 6))
    known = rng.normal(size=(16, 6))
    unknown = rng.normal(size=(11, 6)) + np.array([0, 0, 0, 7, 0, 0])
    weight = np.array([[.01, 0, 0, 0, 0, 0], [0, .01, 0, 0, 0, 0]])
    bias = np.array([.03, .02])
    logits = [x @ weight.T + bias for x in (train, known, unknown)]
    truth = logits[1].argmax(1)
    return (train, logits[0], known, logits[1], truth, unknown, logits[2], weight, bias)


def compare(matrices, **kwargs):
    return compare_ood(*matrices, labels=['healthy', 'spot'], knn_k=3, vim_principal_dim=2, **kwargs)


def test_ood_coverage_never_masquerades_as_joint_coverage(matrices):
    result = compare(matrices)
    assert set(result.reports) == {'msp', 'energy', 'knn', 'vim'}
    for report in result.reports.values():
        assert report['ood_only_known']['coverage'] >= .95
        assert report['joint_known']['coverage'] == 0.  # low-confidence logits, independent of distance
        assert report['joint_unknown_false_acceptance'] == 0.
        assert report['joint_known']['accuracy'] is None
        assert report['deployment_promotion'] is False


def test_scores_auroc_and_acceptance_match_direct_pairwise_and_threshold_counts(matrices):
    result = compare(matrices)
    for name, report in result.reports.items():
        scores = result.scores[name]
        known, unknown = scores['known_scores'], scores['unknown_scores']
        auc = ((unknown[:, None] > known[None, :]).mean()
               + .5 * (unknown[:, None] == known[None, :]).mean())
        assert report['metrics']['auroc'] == pytest.approx(auc)
        threshold = np.sort(known)[math.ceil(.95 * len(known)) - 1]
        assert report['threshold'] == threshold
        assert report['ood_only_unknown_false_acceptance'] == pytest.approx(float((unknown <= threshold).mean()))
        per_class = report['ood_only_known']['per_class']
        assert sum(v['images'] for v in per_class.values()) == len(known)
        assert sum(v['accepted_images'] for v in per_class.values()) == int(scores['known_accept'].sum())


def test_wrong_feature_layer_or_temperature_scaled_logits_are_rejected(matrices):
    changed = list(matrices)
    changed[3] = changed[3] * 2
    with pytest.raises(ValueError, match='raw logits'):
        compare(tuple(changed))


@pytest.mark.parametrize('kwargs', [{'train_split': 'val'}, {'known_split': 'test'}, {'unknown_role': 'fresh_final'},
                                  {'confidence_threshold': float('nan')}, {'coverage': 0}])
def test_calibration_roles_and_finite_policy_are_enforced(matrices, kwargs):
    with pytest.raises(ValueError):
        compare(matrices, **kwargs)
