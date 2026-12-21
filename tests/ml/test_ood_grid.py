import math

import numpy as np
import pytest

from ml.agrivision_ml import ood_comparison as module
from ml.agrivision_ml.ood import KNNIndex, ViMScorer


@pytest.fixture
def arrays():
    rng = np.random.default_rng(17)
    train, known = rng.normal(size=(80, 6)), rng.normal(size=(40, 6))
    far, near = rng.normal(size=(25, 6)) + [0, 0, 6, 0, 0, 0], rng.normal(size=(31, 6)) + [0, 0, 0, 2, 0, 0]
    weight = np.array([[.1, 0, 0, 0, 0, 0], [0, .1, 0, 0, 0, 0]])
    bias = np.array([.3, .2])
    logits = lambda x: x @ weight.T + bias
    return train, logits(train), known, logits(known), logits(known).argmax(1), {
        'far': (far, logits(far)), 'near': (near, logits(near))}, weight, bias


def grid(arrays, **kwargs):
    return module.compare_ood_grid(*arrays, labels=['healthy', 'spot'], vim_principal_dim=2, **kwargs)


def test_grid_fits_one_train_bank_and_one_vim_then_scores_all_k(arrays, monkeypatch):
    counts = {'knn': 0, 'vim': 0}
    original_knn, original_vim = KNNIndex.fit, ViMScorer.fit
    def knn(instance, *args, **kwargs):
        counts['knn'] += 1
        return original_knn(instance, *args, **kwargs)
    def vim(instance, *args, **kwargs):
        counts['vim'] += 1
        return original_vim(instance, *args, **kwargs)
    monkeypatch.setattr(KNNIndex, 'fit', knn)
    monkeypatch.setattr(ViMScorer, 'fit', vim)
    result = grid(arrays)
    assert counts == {'knn': 1, 'vim': 1}
    assert set(result.reports) == {'msp', 'energy', 'vim2', 'knn5', 'knn10', 'knn20', 'knn50'}
    assert len({id(result.indexes['knn' + str(k)].features) for k in [5, 10, 20, 50]}) == 1
    for k in [5, 10, 20, 50]:
        np.testing.assert_allclose(result.scores['knn' + str(k)]['known_scores'],
                                   original_knn(KNNIndex(k), arrays[0]).score(arrays[2]))


def test_unknown_val_changes_cannot_change_known_only_threshold(arrays):
    first = grid(arrays)
    changed = list(arrays)
    pools = {}
    for name, (x, _z) in arrays[5].items():
        x = x + 3
        pools[name] = (x, x @ arrays[6].T + arrays[7])
    changed[5] = pools
    second = grid(tuple(changed))
    for method in first.reports:
        assert first.reports[method]['threshold'] == second.reports[method]['threshold']
        assert first.reports[method]['known'] == second.reports[method]['known']


def test_selection_minimizes_worst_far_near_at_equal_known_coverage(arrays):
    result = grid(arrays, confidence_threshold=.99)
    target = math.ceil(.95 * len(arrays[2]))
    eligible = [name for name, report in result.reports.items() if report['known_coverage_comparable']]
    for name in eligible:
        assert result.reports[name]['known']['accepted_images'] == target
    best = min(result.reports[name]['worst_pool_false_accept_rate'] for name in eligible)
    assert result.reports[result.winner]['worst_pool_false_accept_rate'] == best
    assert result.selection_policy['final_pool_used_for_selection'] is False
    assert all(report['joint_known']['coverage'] == 0 for report in result.reports.values())
    assert any(report['worst_pool_false_accept_rate'] > 0 for report in result.reports.values())


def test_tie_order_must_be_predeclared_complete_and_final_is_not_selection_input(arrays):
    with pytest.raises(ValueError, match='tie order'):
        grid(arrays, selection_order=['energy'])
    changed = list(arrays)
    changed[5] = {**arrays[5], 'final': arrays[5]['far']}
    with pytest.raises(ValueError, match='unknown-val'):
        grid(tuple(changed))


def test_raw_affine_coordinate_mismatch_is_rejected_before_fitting(arrays):
    changed = list(arrays)
    x, z = arrays[5]['far']
    changed[5] = {**arrays[5], 'far': (x, z * 2)}
    with pytest.raises(ValueError, match='raw logits'):
        grid(tuple(changed))


def test_crop_far_only_is_explicit_and_preserves_known_only_thresholds(arrays):
    original = grid(arrays)
    far_only = list(arrays)
    far_only[5] = {'far': arrays[5]['far']}
    with pytest.raises(ValueError, match='far and near'):
        grid(tuple(far_only))
    result = grid(tuple(far_only), pool_names=('far',))
    assert result.selection_policy['unknown_selection'] == 'unknown_val_far_only'
    for method, report in result.reports.items():
        assert report['threshold'] == original.reports[method]['threshold']
        assert report['unknown_val']['far'] == original.reports[method]['unknown_val']['far']
        assert set(result.scores[method]) == {'known_scores', 'far_scores'}
    assert result.reports[result.winner]['worst_pool_false_accept_rate'] == min(
        v['worst_pool_false_accept_rate'] for v in result.reports.values() if v['known_coverage_comparable'])


def test_locked_far_only_cannot_silently_add_near_or_final_tuning(arrays, monkeypatch):
    result = grid(arrays)
    def forbidden(*_args, **_kwargs):
        raise AssertionError('Locked scoring must not refit')
    monkeypatch.setattr(KNNIndex, 'fit', forbidden)
    monkeypatch.setattr(ViMScorer, 'fit', forbidden)
    pools = {'far': arrays[5]['far']}
    report = module.score_locked_ood('knn', result.reports['knn5']['threshold'], arrays[2], arrays[3],
                                    pools, scorer=result.indexes['knn5'], pool_names=('far',))
    assert set(report['unknown_final']) == {'far'}
    assert report['method_count'] == 1 and report['final_used_for_selection'] is False
    with pytest.raises(ValueError, match='final pools'):
        module.score_locked_ood('knn', 1., arrays[2], arrays[3], arrays[5],
                                scorer=result.indexes['knn5'], pool_names=('far',))


def test_final_scores_exactly_one_locked_method_without_fitting_or_threshold_selection(arrays, monkeypatch):
    fitted = grid(arrays)
    def forbidden(*_args, **_kwargs):
        raise AssertionError('Final scoring must not fit/calibrate/select again')
    monkeypatch.setattr(KNNIndex, 'fit', forbidden)
    monkeypatch.setattr(ViMScorer, 'fit', forbidden)
    monkeypatch.setattr(module, 'calibrate_threshold', forbidden)
    method = 'knn10'
    threshold = fitted.reports[method]['threshold']
    report = module.score_locked_ood('knn', threshold, arrays[2], arrays[3], arrays[5],
                                     scorer=fitted.indexes[method])
    assert report['method_count'] == 1
    assert report['locked_threshold'] == threshold
    assert report['final_used_for_selection'] is False
    for name, (x, _z) in arrays[5].items():
        accepted = int((fitted.indexes[method].score(x) <= threshold).sum())
        assert report['unknown_final'][name]['false_acceptance']['accepted'] == accepted


def test_zero_observed_unknown_acceptance_has_nonzero_binomial_upper_bound():
    small, large = module.binomial_interval(0, 15), module.binomial_interval(0, 1000)
    assert small['rate'] == large['rate'] == small['lower'] == large['lower'] == 0
    assert .2 < small['upper'] < .3
    assert 0 < large['upper'] < .004


@pytest.mark.parametrize('kwargs', [{'accepted': 1, 'total': 0}, {'accepted': -1, 'total': 10},
                                  {'accepted': True, 'total': 10}])
def test_binomial_interval_refuses_invalid_counts(kwargs):
    with pytest.raises(ValueError):
        module.binomial_interval(**kwargs)
