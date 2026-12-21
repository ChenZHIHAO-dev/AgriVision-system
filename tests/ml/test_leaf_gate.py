"""Synthetic contracts only: no real photos, checkpoints or validation scoring."""
import copy
import hashlib
import json

import pytest
import torch

from ml.agrivision_ml import leaf_gate as module


LABELS = ['crop' + str(i) for i in range(24)]
ORGANS = ['leaf', 'edible_organ', 'whole_plant']


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop_logits(index=0):
    values = [-10.] * 24
    values[index] = 10.
    return values


def evidence(score=0., threshold=.1):
    return {'status': 'calibrated', 'method': 'energy', 'score': score,
            'score_direction': 'higher_is_unknown', 'threshold': threshold, 'rejected': score > threshold}


def commit(bundle, metadata, report, approval=None, reviewer='independent_gpt_6_1_sol'):
    descriptors = [[r[k] for k in ('id', 'sha256', 'group', 'split', 'truth_crop', 'truth_organ')] for r in report['rows']]
    report['bindings']['validation_row_identity_sha256'] = module.canonical_sha256(descriptors)
    report['bindings']['expert_registry_snapshot_sha256'] = module.canonical_sha256(report['expert_registry_snapshot'])
    report_sha = save(bundle/'leaf-report.json', report)
    metadata['leaf_gate']['validation'] = {'file': 'leaf-report.json', 'sha256': report_sha}
    if approval is None:
        approval = {'reviewer': reviewer, 'decision': 'approved',
                    'conditions_satisfied': True, 'scope': 'selective_leaf_routing_validation',
                    'report_sha256': report_sha, 'bindings': report['bindings'],
                    'cohort': report['cohort'], 'operating_point': module.POINT}
    metadata['leaf_gate']['approval'] = {'file': 'leaf-approval.json', 'sha256': save(bundle/'leaf-approval.json', approval)}


@pytest.fixture
def fixture(tmp_path):
    # Only protocol tensors, not a trained agricultural model.
    state = {'head.weight': torch.zeros(24, 4), 'head.bias': torch.zeros(24),
             'organ_head.weight': torch.zeros(3, 4), 'organ_head.bias': torch.zeros(3)}
    torch.save(state, tmp_path/'weights.pt')
    weights_sha = hashlib.sha256((tmp_path/'weights.pt').read_bytes()).hexdigest()
    metadata = {'task': 'crop_identification', 'labels': LABELS, 'temperature': 1., 'threshold': .8,
                'margin': .2, 'experimental': True, 'validated': False, 'development_only': True,
                'field_verified': False, 'weights_sha256': weights_sha,
                'organ_head': {'labels': ORGANS, 'in_features': 4, 'feature_layer': 'head',
                               'validated': False, 'development_only': True, 'quality_gate_passed': False,
                               'temperature': 1., 'validation_manifest_sha256': 'a'*64},
                'ood': {'method': 'energy', 'score_direction': 'higher_is_unknown', 'calibrated': True,
                        'threshold': .1, 'temperature': 1., 'calibration_split': 'val', 'model_weights_sha256': weights_sha}}
    organ_sha = module.organ_tensor_sha256(state)
    crop_sha, ood_sha = module.canonical_sha256(module.crop_gate_config(metadata)), module.canonical_sha256(metadata['ood'])
    metadata['leaf_gate'] = {'schema_version': 1, 'scope': module.SCOPE, 'validated': True, 'calibration_split': 'val',
        'model_weights_sha256': weights_sha, 'organ_tensor_sha256': organ_sha, 'organ_labels': ORGANS,
        'feature_layer': 'head', 'in_features': 4, 'operating_point': module.POINT,
        'eligible_crop_labels': [LABELS[0]], 'crop_gate_sha256': crop_sha, 'ood_config_sha256': ood_sha}
    bindings = {'model_weights_sha256': weights_sha, 'organ_tensor_sha256': organ_sha, 'organ_labels': ORGANS,
                'feature_layer': 'head', 'in_features': 4, 'validation_manifest_sha256': 'a'*64,
                'crop_gate_sha256': crop_sha, 'ood_config_sha256': ood_sha, 'eligible_crop_labels': [LABELS[0]],
                'feature_cache_sha256': 'b'*64, 'selection_lock_sha256': 'c'*64, 'm1_implementation_sha256': 'd'*64}
    rows = []
    for i in range(447):
        truth = 'leaf' if i < 411 else 'edible_organ' if i < 432 else 'whole_plant'
        predicted = 'leaf' if i == 411 else 'whole_plant' if 408 <= i < 411 else 'edible_organ' if i in (432, 433) else truth
        organ_logits = [-10.] * 3
        organ_logits[ORGANS.index(predicted)] = 10.
        routed = i < 300
        rows.append({'id': 'green-fruit' if i == 411 else str(i), 'sha256': f'{i:064x}', 'group': str(i),
            'split': 'val', 'truth_crop': LABELS[23] if i == 411 else LABELS[0], 'truth_organ': truth,
            'm1_pass': i < 300 or i >= 411, 'crop_logits': crop_logits(23 if i == 411 else 0),
            'organ_logits': organ_logits, 'ood': evidence(), 'routed': routed,
            'expert_crop': LABELS[0] if routed else None})
    counts = {'validation_images': 447, 'truth_leaf_images': 411, 'truth_nonleaf_images': 36,
              'raw_nonleaf_to_leaf': 1, 'supported_ready_truth_leaf_images': 411,
              'covered_supported_ready_truth_leaf_images': 300, 'routed_truth_leaf_images': 300,
              'routed_correct_expert_truth_leaf_images': 300, 'actual_routes': 300,
              'routed_wrong_expert': 0, 'routed_nonleaf': 0}
    registry = {LABELS[0]: {'ready': True, 'version': 'synthetic', 'weights_sha256': 'e'*64, 'metadata_sha256': 'f'*64}}
    report = {'schema_version': 1, 'scope': 'selective_leaf_routing_development_validation', 'full_chain': True,
              'm1_evidence_complete': True, 'operating_point': module.POINT, 'bindings': bindings,
              'expert_registry_snapshot': registry, 'rows': rows, 'counts': counts,
              'cohort': {'images': 447, 'nonleaf_images': 36, 'raw_nonleaf_to_leaf': 1, 'retained_counterexample_ids': ['green-fruit']}}
    commit(tmp_path, metadata, report)
    return tmp_path, metadata, state, report


def test_disabled_does_not_even_read_invalid_optional_metadata_or_sidecar(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError('disabled opt-in touched evidence')
    monkeypatch.setattr(module, '_sidecar', forbidden)
    assert module.load_leaf_gate(tmp_path, {'leaf_gate': 'broken'}, {}) is None
    assert module.load_leaf_gate(tmp_path, {}, {}, allow_experimental_leaf_gate=True) is None


def test_valid_evidence_only_recognizes_selective_leaf_and_preserves_source_flags(fixture):
    bundle, metadata, state, _ = fixture
    original = copy.deepcopy(metadata)
    runtime = module.load_leaf_gate(bundle, metadata, state, allow_experimental_leaf_gate=True)
    old = {'organ': 'unknown', 'organ_status': 'unvalidated', 'organ_source': 'model',
           'organ_candidates': [{'id': 'leaf', 'score': .99}], 'organ_score': .99}
    result = runtime.apply(old, crop_logits(), [.99, .005, .005], evidence())
    assert result['organ'] == 'leaf' and result['organ_status'] == 'recognized'
    assert old['organ'] == 'unknown' and metadata == original
    assert result['organ_candidates'] is old['organ_candidates']
    assert runtime.apply(old, crop_logits(), [.01, .98, .01], evidence()) is old
    assert runtime.apply(old, crop_logits(), [.99, .005, .005], evidence(), override=LABELS[23]) is old


@pytest.mark.parametrize('reviewer, configured', [
    ('independent_gpt_6_3astra', 'independent_gpt_6_3astra'),
    ('independent_gemini_neon', 'independent_gpt_6_1_sol,independent_gemini_neon'),
])
def test_configured_reviewers_authorize_selective_leaf_evidence(fixture, monkeypatch, reviewer, configured):
    bundle, metadata, state, _ = fixture
    report = json.loads((bundle / 'leaf-report.json').read_text(encoding='utf-8'))
    commit(bundle, metadata, report, reviewer=reviewer)
    monkeypatch.setenv('AGRIVISION_REVIEWER_IDS', 'independent_gpt_6_1_sol')
    with pytest.raises(ValueError, match='approval'):
        module.load_leaf_gate(bundle, metadata, state, allow_experimental_leaf_gate=True)
    monkeypatch.setenv('AGRIVISION_REVIEWER_IDS', configured)
    assert module.load_leaf_gate(bundle, metadata, state, allow_experimental_leaf_gate=True)
    assert json.loads((bundle / 'leaf-approval.json').read_text(encoding='utf-8'))['reviewer'] == reviewer


def test_raw_boundary_full24_steals_and_real_ood_rejection(fixture):
    bundle, metadata, state, _ = fixture
    runtime = module.load_leaf_gate(bundle, metadata, state, allow_experimental_leaf_gate=True)
    assert runtime.decision(crop_logits(), [.950001, .049999, 0.], evidence())['accepted']
    assert not runtime.decision(crop_logits(), [.9499999, .0500001, 0.], evidence())['accepted']
    assert round(.9499999, 6) == .95  # Candidate display rounding cannot qualify it.
    assert not runtime.decision(crop_logits(23), [.99, .005, .005], evidence())['accepted']
    for ood in [None, {'status': 'uncalibrated'}, evidence(.2)]:
        assert not runtime.decision(crop_logits(), [.99, .005, .005], ood)['accepted']
    bad = evidence();bad['rejected'] = True
    with pytest.raises(ValueError, match='OOD evidence'):
        runtime.decision(crop_logits(), [.99, .005, .005], bad)


@pytest.mark.parametrize('change', ['whole_weights', 'organ_tensor', 'crop_gate', 'ood', 'sidecar', 'point', 'feature', 'path'])
def test_stale_bindings_and_path_escape_fail_closed(fixture, change):
    bundle, metadata, state, _ = fixture
    if change == 'whole_weights':
        (bundle/'weights.pt').write_bytes(b'changed')
    elif change == 'organ_tensor':
        state['organ_head.bias'][0] += 1
    elif change == 'crop_gate':
        metadata['threshold'] = .7
    elif change == 'ood':
        metadata['ood']['threshold'] = .2
    elif change == 'sidecar':
        with (bundle/'leaf-report.json').open('ab') as f:
            f.write(b' ')
    elif change == 'point':
        metadata['leaf_gate']['operating_point'] = {**module.POINT, 'leaf_probability_min': .94}
    elif change == 'feature':
        metadata['leaf_gate']['feature_layer'] = 'encoder'
    else:
        metadata['leaf_gate']['validation']['file'] = '../outside.json'
    with pytest.raises((ValueError, FileNotFoundError)):
        module.load_leaf_gate(bundle, metadata, state, allow_experimental_leaf_gate=True)


@pytest.mark.parametrize('change', ['no_m1', 'partial_rows', 'not_ready', 'counterexample_removed', 'nonleaf_route', 'low_coverage', 'denied_approval'])
def test_even_repinned_reports_need_complete_cohort_and_passing_joint_policy(fixture, change):
    bundle, metadata, state, report = fixture
    approval = None
    if change == 'no_m1':
        report['m1_evidence_complete'] = False
    elif change == 'partial_rows':
        report['rows'].pop()
    elif change == 'not_ready':
        report['expert_registry_snapshot'][LABELS[0]]['ready'] = False
    elif change == 'counterexample_removed':
        report['cohort']['retained_counterexample_ids'] = []
    elif change == 'nonleaf_route':
        row = report['rows'][411];row['crop_logits'] = crop_logits();row['routed'] = True;row['expert_crop'] = LABELS[0]
        report['counts'].update(actual_routes=301, routed_nonleaf=1, routed_wrong_expert=1)
    elif change == 'low_coverage':
        for row in report['rows'][240:300]:
            row.update(m1_pass=False, routed=False, expert_crop=None)
        report['counts'].update(covered_supported_ready_truth_leaf_images=240, routed_truth_leaf_images=240,
                                routed_correct_expert_truth_leaf_images=240, actual_routes=240)
    else:
        approval = {'decision': 'rejected'}
    commit(bundle, metadata, report, approval)
    with pytest.raises(ValueError):
        module.load_leaf_gate(bundle, metadata, state, allow_experimental_leaf_gate=True)
