"""Numerical raw-axis head controls on synthetic CPU features only."""
import time
import warnings

import numpy as np
import pytest

from scripts import fit_raw_backbone_head as worker


def inputs():
    labels = ['a', 'b']
    rows = [{'path': str(i), 'label': labels[i % 2], 'group': str(i), 'sha256': f'{i:064x}',
             'split': 'train' if i < 4 else 'val', 'source': 'pv' if i < 6 else 'field',
             'role': 'baseline' if i < 6 else 'field'} for i in range(8)]
    x = np.zeros((4, 768), np.float32);x[:, 0] = [-2., 2., -1., 1.]
    data = {'train_x': x, 'train_y': np.array([0, 1, 0, 1]), 'val_x': x.copy(), 'val_y': np.array([0, 1, 0, 1])}
    plan = {'labels': labels, 'sampling': 'class-group', 'selection_metric': 'field_supported_macro_f1',
            'selection_field_labels': labels, 'source_f1_floors': {'pv': .9}}
    return plan, rows, data


def test_one_fixed_grid_keeps_raw_scale_fp32_parity_and_earliest_small_C_tie():
    plan, rows, data = inputs();original = data['train_x'].copy();progress = []
    candidates, best, _ = worker.fit_candidates(plan, rows, data, c_values=worker.C_VALUES,
        max_iter=2000, tol=1e-4, seed=42, deadline=time.monotonic()+30,
        on_candidate=lambda items: progress.append(len(items)))
    assert progress == [1, 2, 3, 4, 5]
    assert len(candidates) == 5 and best['candidate']['C'] == .1
    assert all(v['eligible'] and v['FP32_prediction_parity'] for v in candidates)
    assert best['weight'].dtype == best['bias'].dtype == np.float32
    np.testing.assert_array_equal(data['train_x'], original)
    assert np.linalg.norm(data['train_x'][0]) == 2  # No silent L2 conversion.


def test_nonconverged_candidate_is_reported_but_not_selected(monkeypatch):
    from sklearn import linear_model
    from sklearn.exceptions import ConvergenceWarning
    original = linear_model.LogisticRegression
    class WarningRegression(original):
        def fit(self, *args, **kwargs):
            result = super().fit(*args, **kwargs)
            warnings.warn('synthetic convergence warning', ConvergenceWarning)
            return result
    monkeypatch.setattr(linear_model, 'LogisticRegression', WarningRegression)
    plan, rows, data = inputs()
    candidates, best, _ = worker.fit_candidates(plan, rows, data, c_values=[.1], max_iter=2000,
        tol=1e-4, seed=42, deadline=time.monotonic()+30)
    assert candidates[0]['converged'] is False and candidates[0]['eligible'] is False and best is None


def test_expired_budget_never_starts_an_additional_classifier():
    plan, rows, data = inputs()
    with pytest.raises(TimeoutError):
        worker.fit_candidates(plan, rows, data, c_values=worker.C_VALUES, max_iter=2000,
                              tol=1e-4, seed=42, deadline=time.monotonic()-1)
