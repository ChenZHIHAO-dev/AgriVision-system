import json

import pytest

from scripts.model_iteration_diagnostics import pair_exact, policy, summarize, verify_inputs


def row(**updates):
    return {'path': 'x.jpg', 'sha256': 'a' * 64, 'group': 'leaf-1', 'label': 'healthy',
            'predicted': 'healthy', 'accepted': True, **updates}


@pytest.mark.parametrize('candidate', [[], [row(), row()], [row(group='other')], [row(sha256='b' * 64)]])
def test_population_pairing_never_silently_discards_or_relabels(candidate):
    with pytest.raises(ValueError):
        pair_exact([row()], candidate)


def test_unknown_is_false_acceptance_not_supported_class_accuracy():
    report = summarize([row(label='mosaic'), row(path='y.jpg', label='mosaic', accepted=False)],
                       ['healthy', 'blight'], unknown=True)
    assert report['unknown_false_accept_rate'] == .5
    assert report['accuracy'] is None and report['accepted_accuracy'] is None
    assert report['declared_groups'] == 1


def test_abstaining_cohort_has_no_fabricated_accepted_accuracy():
    report = summarize([row(accepted=False)], ['healthy', 'blight'])
    assert report['accepted_accuracy'] is None and report['coverage'] == 0
    assert report['per_class'][1]['recall'] is None


def test_integer_confusion_and_accepted_errors():
    report = summarize([row(predicted='blight'), row(path='y.jpg', label='blight', accepted=False)], ['healthy', 'blight'])
    assert report['confusion'] == [[0, 1], [1, 0]]
    assert report['accepted_errors'] == 1 and report['accepted_accuracy'] == 0


def test_frozen_policy_checks_shape_and_numeric_values():
    assert policy([0., 10.], ['healthy', 'blight'], 1., .95, .25) == ('blight', True)
    for logits in [[0.], [0., float('nan')]]:
        with pytest.raises(ValueError):
            policy(logits, ['healthy', 'blight'], 1., .95, .25)


def test_changed_or_unavailable_input_fails_before_reporting(tmp_path, monkeypatch):
    import scripts.model_iteration_diagnostics as module
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    (tmp_path / 'predictions.json').write_text(json.dumps([]))
    with pytest.raises(ValueError, match='identity changed'):
        verify_inputs({'inputs_sha256': {'predictions.json': '0' * 64}})
