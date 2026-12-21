import time

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from ml.agrivision_ml.head_adaptation import fit_head, interpolate_heads, merge_projection


def case():
    rng = np.random.default_rng(72)
    x = rng.normal(size=(12, 4)).astype(np.float32)
    y = np.array([0, 1] * 6)
    vx = rng.normal(size=(6, 4)).astype(np.float32)
    vy = np.array([0, 1] * 3)
    weight, bias = rng.normal(size=(2, 4)), rng.normal(size=2)
    return x, y, vx, vy, weight, bias


def options(values, **changes):
    vy = values[3]
    return {'sample_weights': np.array([.1, 1.] * 6), 'score_fn': lambda logits: float(np.mean(logits.argmax(1) == vy)),
            'labels': ['healthy', 'spot'], 'epochs': 3, 'batch_size': 5, 'seed': 71, **changes}


def test_projection_merge_matches_two_affines_with_bias_and_does_not_modify_inputs():
    rng = np.random.default_rng(39)
    x, projection = rng.normal(size=(7, 4)), rng.normal(size=(3, 4))
    p_bias, weight, bias = rng.normal(size=3), rng.normal(size=(2, 3)), rng.normal(size=2)
    original = [value.copy() for value in (weight, bias, projection, p_bias)]
    merged_weight, merged_bias = merge_projection(weight, bias, projection, p_bias)
    expected = F.linear(F.linear(torch.tensor(x), torch.tensor(projection), torch.tensor(p_bias)),
                        torch.tensor(weight), torch.tensor(bias)).numpy()
    np.testing.assert_allclose(x @ merged_weight.T + merged_bias, expected, atol=1e-12)
    for value, before in zip((weight, bias, projection, p_bias), original):
        np.testing.assert_array_equal(value, before)


@pytest.mark.parametrize('method', ['affine_ce', 'logitnorm', 'factorized_ce', 'supcon'])
def test_head_adaptation_runs_all_epochs_on_cpu_without_modifying_frozen_features(method, monkeypatch):
    values = case()
    originals = [value.copy() for value in values]
    monkeypatch.setattr(torch.cuda, '_lazy_init', lambda: pytest.fail('Frozen-head adaptation must not initialize CUDA'))
    result = fit_head(*values, method=method, **options(values))
    assert result['device'] == 'cpu' and result['encoder_updates'] == 0
    assert result['epochs_completed'] == 3 and len(result['history']) == 3
    assert all(row['train_draws'] == 12 and np.isfinite(row['loss']) for row in result['history'])
    assert result['weight'].shape == (2, 4) and result['bias'].shape == (2,)
    assert result['validation']['accuracy'] == pytest.approx(result['selection_score'])
    assert np.isfinite(result['weight']).all()
    for value, before in zip(values, originals):
        np.testing.assert_array_equal(value, before)
    if method == 'supcon':
        assert all(row['contrastive_loss'] > 0 for row in result['history'])
        assert result['image_augmentation'] is False
    else:
        assert all(row['contrastive_loss'] == 0 for row in result['history'])


def test_factorized_ce_control_and_supcon_share_initial_predictions_and_sampler_draws():
    values = case()
    ce = fit_head(*values, method='factorized_ce', **options(values))
    contrast = fit_head(*values, method='supcon', **options(values))
    assert ce['initial_validation'] == contrast['initial_validation']
    assert [row['draw_indices_sha256'] for row in ce['history']] == [row['draw_indices_sha256'] for row in contrast['history']]


@pytest.mark.parametrize('change,match', [
    ({'validation_split': 'test'}, 'train and known val'),
    ({'sample_weights': [-1.] * 12}, 'sample weights'),
    ({'sample_weights': [1., 0.] * 6}, 'every class'),
    ({'labels': ['spot', 'spot']}, 'coordinates'),
    ({'score_fn': lambda logits: float('nan')}, 'finite score'),
])
def test_invalid_roles_weights_and_validation_scores_fail_closed(change, match):
    values = case()
    with pytest.raises(ValueError, match=match):
        fit_head(*values, method='affine_ce', **options(values, **change))


def test_logitnorm_cannot_silently_ignore_requested_smoothing_and_deadlines_stop():
    values = case()
    with pytest.raises(ValueError, match='no smoothing'):
        fit_head(*values, method='logitnorm', **options(values, label_smoothing=.03))
    with pytest.raises(TimeoutError, match='deadline'):
        fit_head(*values, method='affine_ce', **options(values, deadline=time.monotonic()-1))


def test_head_interpolation_preserves_logits_and_rejects_different_axes_or_labels():
    x, _, _, _, weight, bias = case()
    other, other_bias = weight * .2, bias + .7
    kwargs = dict(labels_a=['healthy', 'spot'], labels_b=['healthy', 'spot'],
                  feature_identity_a='a' * 64, feature_identity_b='a' * 64)
    merged, offset = interpolate_heads(weight, bias, other, other_bias, .25, **kwargs)
    expected = .75 * (x @ weight.T + bias) + .25 * (x @ other.T + other_bias)
    np.testing.assert_allclose(x @ merged.T + offset, expected, atol=1e-12)
    with pytest.raises(ValueError, match='feature identity'):
        interpolate_heads(weight, bias, other, other_bias, .25, **{**kwargs, 'feature_identity_b': 'b' * 64})
    with pytest.raises(ValueError, match='coordinates'):
        interpolate_heads(weight, bias, other, other_bias, .25, **{**kwargs, 'labels_b': ['spot', 'healthy']})


def expanded_case():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(96, 8)).astype(np.float32)
    vx = rng.normal(size=(48, 8)).astype(np.float32)
    weight = rng.normal(size=(24, 8)).astype(np.float32)
    bias = rng.normal(size=24).astype(np.float32)
    weight[0, 0], bias[0] = -0., -0.
    return x, np.tile(np.arange(24), 4), vx, np.tile(np.arange(24), 2), weight, bias


@pytest.mark.parametrize('method', ['affine_ce', 'logitnorm'])
def test_retained_16_prefix_is_bitwise_unchanged_under_adamw_decay_while_new8_train(method, monkeypatch):
    values = expanded_case()
    original_values = [value.copy() for value in values]
    captured = []
    adamw = torch.optim.AdamW
    def optimizer(parameters, *args, **kwargs):
        parameters = list(parameters)
        captured.extend(parameters)
        return adamw(parameters, *args, **kwargs)
    monkeypatch.setattr(torch.optim, 'AdamW', optimizer)
    monkeypatch.setattr(torch.cuda, '_lazy_init', lambda: pytest.fail('Retained head must stay on CPU'))
    scores = iter([.1, .2, .3])  # force selection of the last synthetic epoch
    result = fit_head(*values, method=method, frozen_prefix=16, sample_weights=np.ones(96),
        score_fn=lambda _logits: next(scores), labels=[f'crop-{i}' for i in range(24)],
        epochs=2, batch_size=24, lr=.01, weight_decay=.5, label_smoothing=0.)
    assert [tuple(parameter.shape) for parameter in captured] == [(8, 8), (8,)]
    for key, initial in [('weight', values[4]), ('bias', values[5])]:
        before = np.ascontiguousarray(initial[:16]).view(np.uint8)
        after = np.ascontiguousarray(result[key][:16].astype(np.float32)).view(np.uint8)
        np.testing.assert_array_equal(after, before)  # includes negative-zero sign bits
        assert not np.array_equal(result[key][16:], initial[16:])
    assert result['best_epoch'] == 2
    assert result['frozen_prefix_bitwise_verified'] is True
    assert result['trainable_classes'] == 8
    for actual, before in zip(values, original_values):
        np.testing.assert_array_equal(actual, before)


def test_zero_frozen_prefix_preserves_default_results_and_schema():
    values = case()
    default = fit_head(*values, method='affine_ce', **options(values))
    explicit = fit_head(*values, method='affine_ce', frozen_prefix=0, **options(values))
    np.testing.assert_array_equal(default['weight'], explicit['weight'])
    np.testing.assert_array_equal(default['bias'], explicit['bias'])
    assert default['history'] == explicit['history']
    assert set(default) == set(explicit)
    assert 'frozen_prefix' not in default


@pytest.mark.parametrize('method', ['factorized_ce', 'supcon'])
def test_retained_prefix_rejects_projection_methods_that_change_feature_axes(method):
    values = expanded_case()
    with pytest.raises(ValueError, match='projection methods'):
        fit_head(*values, method=method, frozen_prefix=16, sample_weights=np.ones(96),
                 score_fn=lambda _logits: .5, labels=[f'crop-{i}' for i in range(24)])


@pytest.mark.parametrize('prefix', [-1, 24, 25, True, 1.5])
def test_retained_prefix_requires_a_valid_count_and_a_trainable_suffix(prefix):
    values = expanded_case()
    with pytest.raises(ValueError, match='at least one trainable class'):
        fit_head(*values, method='affine_ce', frozen_prefix=prefix, sample_weights=np.ones(96),
                 score_fn=lambda _logits: .5, labels=[f'crop-{i}' for i in range(24)])


def test_retained_prefix_cannot_silently_round_a_non_fp32_parent():
    values = list(expanded_case())
    values[4] = values[4].astype(np.float64)
    values[4][0, 0] = 1. + 2**-40
    with pytest.raises(ValueError, match='exact FP32 parent'):
        fit_head(*values, method='affine_ce', frozen_prefix=16, sample_weights=np.ones(96),
                 score_fn=lambda _logits: .5, labels=[f'crop-{i}' for i in range(24)])
