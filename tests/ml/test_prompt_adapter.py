import numpy as np
import pytest

from ml.agrivision_ml.prompt_adapter import (cache_vote_logits, select_cache_rows,
    select_hyperparameters, text_prototypes, tip_logits, unit_rows, zero_shot_logits)


def rows():
    return [{'label': label, 'group': f'{label}-{i % groups}', 'split': 'train', 'sha256': f'{offset + i:064x}'}
            for label, offset, groups, count in [('healthy', 0, 2, 24), ('spot', 100, 3, 24)]
            for i in range(count)]


def test_cache_is_train_only_balanced_by_class_and_declared_groups_without_duplicate_keys():
    manifest = rows()
    chosen = select_cache_rows(manifest, ['healthy', 'spot'], shots=6)
    assert chosen.tolist() == select_cache_rows(manifest, ['healthy', 'spot'], shots=6).tolist()
    assert len(chosen) == len(set(chosen)) == 12
    for label, count in [('healthy', 3), ('spot', 2)]:
        values = [manifest[i]['group'] for i in chosen if manifest[i]['label'] == label]
        assert all(values.count(g) == count for g in set(values))
    contaminated = rows(); contaminated[0]['split'] = 'val'
    with pytest.raises(ValueError, match='train'):
        select_cache_rows(contaminated, ['healthy', 'spot'], shots=6)
    with pytest.raises(ValueError, match='Insufficient'):
        select_cache_rows(rows(), ['healthy', 'spot'], shots=25)


def test_small_groups_can_exhaust_without_losing_equal_class_shots():
    manifest = rows()
    manifest[0]['group'] = 'single-photo-train-group'
    chosen = select_cache_rows(manifest, ['healthy', 'spot'], shots=16)
    assert sum(manifest[i]['label'] == 'healthy' for i in chosen) == 16
    assert len(chosen) == len(set(chosen)) == 32


def test_prompt_ensemble_normalizes_each_template_then_class_mean():
    encoded = np.array([[[3., 0.], [0., 4.]], [[-3., 0.], [0., -4.]]])
    expected = unit_rows([[1., 1.], [-1., -1.]])
    np.testing.assert_allclose(text_prototypes(encoded), expected)
    np.testing.assert_allclose(zero_shot_logits([[2., 0.]], expected, logit_scale=100.), [[2**-.5 * 100, -2**-.5 * 100]])


def test_affinity_uses_all_train_keys_and_preserves_text_prior():
    query = np.array([[1., 0.]])
    keys = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    votes = cache_vote_logits(query, keys, [0, 0, 1, 1], classes=2, beta=2.)
    expected = [[1. + np.exp(-2.), np.exp(-4.) + np.exp(-2.)]]
    np.testing.assert_allclose(votes, expected)
    text = np.array([[-20., 20.]])
    assert tip_logits(text, votes, alpha=1.).argmax() == 1  # Text is not discarded for nearest key.
    np.testing.assert_array_equal(tip_logits(text, votes, alpha=0.), text)


def test_val_selection_uses_macro_f1_and_first_grid_tie_with_zero_shot_arm():
    query, prototypes = np.eye(2), np.eye(2)
    selected = select_hyperparameters(query, [0, 1], prototypes, query, [0, 1],
        labels=['healthy', 'spot'], alpha_values=[0., 1., 2.], beta_values=[1., 4.], logit_scale=100.)
    assert selected.alpha == 0. and selected.beta == 1.
    assert len(selected.search) == 6 and selected.metrics['macro_f1'] == 1.
    assert selected.metrics['confusion_matrix'] == [[1, 0], [0, 1]]
    with pytest.raises(ValueError, match='val only'):
        select_hyperparameters(query, [0, 1], prototypes, query, [0, 1], labels=['healthy', 'spot'],
            alpha_values=[0., 1.], beta_values=[1.], logit_scale=100., selection_split='test')


@pytest.mark.parametrize('values', [[[0., 0.]], [[float('nan'), 1.]], [[float('inf'), 1.]]])
def test_zero_or_nonfinite_embeddings_are_rejected(values):
    with pytest.raises(ValueError):
        unit_rows(values)


@pytest.mark.parametrize('kwargs', [{'beta': 0.}, {'beta': float('nan')}, {'classes': True}, {'classes': 3}])
def test_invalid_or_class_unbalanced_cache_is_rejected(kwargs):
    with pytest.raises(ValueError):
        cache_vote_logits(np.eye(2), np.eye(2), [0, 1], **({'classes': 2, 'beta': 1.} | kwargs))


def test_duplicate_manifest_identity_and_out_of_coordinate_target_are_rejected():
    manifest = rows(); manifest[1]['sha256'] = manifest[0]['sha256']
    with pytest.raises(ValueError, match='duplicate'):
        select_cache_rows(manifest, ['healthy', 'spot'])
    with pytest.raises(ValueError, match='targets'):
        cache_vote_logits(np.eye(2), np.eye(2), [0, 2], classes=2, beta=1.)
