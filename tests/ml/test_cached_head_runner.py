import json
import zipfile

import numpy as np
import pytest
import torch

from scripts import adapt_cached_heads as runner


def setup(tmp_path, monkeypatch):
    labels = ['a', 'b']; manifest_sha = '1' * 64; feature_id = '2' * 64
    plan = {'labels': labels, 'manifest_sha256': manifest_sha, 'selection_metric': 'macro_f1'}
    rows = [{'split': split, 'source': 'synthetic', 'label': labels[i % 2], 'sha256': f'{i}-{split}'}
            for split in ('train', 'val') for i in range(4)]
    x = np.array([[1., -1.], [-1., 1.], [.8, -1.2], [-1.2, .8]])
    data = {s + '_x': x.copy() for s in ('train', 'val')}
    data.update({s + '_y': np.array([0, 1, 0, 1]) for s in ('train', 'val')})
    data.update({s + '_sha256': np.array([r['sha256'] for r in rows if r['split'] == s]) for s in ('train', 'val')})
    monkeypatch.setattr(runner, 'matrices', lambda *_: (plan, rows, data, np.ones(4), {'synthetic_only': True}, feature_id))
    monkeypatch.setattr(torch, 'set_num_interop_threads', lambda _: None)
    np.savez(tmp_path / 'initial.npz', weight=np.array([[1., -1.], [-1., 1.]]), bias=np.zeros(2))
    metadata = {'labels': labels, 'manifest_sha256': manifest_sha, 'feature_identity': feature_id}
    (tmp_path / 'initial.json').write_text(json.dumps(metadata), encoding='utf-8')
    config = {'initial_head': 'initial.npz', 'initial_metadata': 'initial.json', 'output': 'arms',
              'fit': {'epochs': 2, 'batch_size': 2, 'lr': .001, 'seed': 42},
              'resources': {'fit_seconds': 60}, 'limitations': ['Synthetic matrices only']}
    return config, plan, data, feature_id


def test_cpu_runner_keeps_epoch_zero_winner_but_completes_all_fixed_epochs_without_copying_features(tmp_path, monkeypatch):
    config, _, _, _ = setup(tmp_path, monkeypatch)
    output = tmp_path / 'run'; output.mkdir()
    runner.execute(tmp_path, config, 'affine_ce', output)
    result = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    assert result['epochs_completed'] == 2 and result['best_epoch'] == 0
    assert result['sampling']['replacement'] is True and result['sampling']['draws_per_epoch'] == 4
    assert result['encoder_updates'] == result['image_pixels_read'] == 0
    assert result['device'] == 'cpu' and result['unknown_or_external_selection'] is False
    with np.load(output / 'predictions.npz', allow_pickle=False) as values:
        assert set(values.files) == {'train_logits', 'val_logits', 'train_sha256', 'val_sha256'}


def test_equal_shape_initial_head_cannot_permute_class_metadata(tmp_path, monkeypatch):
    config, _, _, _ = setup(tmp_path, monkeypatch)
    p = tmp_path / 'initial.json'; metadata = json.loads(p.read_text(encoding='utf-8')); metadata['labels'].reverse()
    p.write_text(json.dumps(metadata), encoding='utf-8')
    output = tmp_path / 'run'; output.mkdir()
    with pytest.raises(ValueError, match='class/training coordinates'):
        runner.execute(tmp_path, config, 'affine_ce', output)


def test_optimizer_callback_maps_ineligible_floor_to_zero_without_exporting_bad_head(tmp_path, monkeypatch):
    from ml.agrivision_ml import teacher_features
    config, _, _, _ = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(teacher_features, 'selection_score', lambda *_: -1.)
    output = tmp_path/'ineligible';output.mkdir()
    runner.execute(tmp_path, config, 'logitnorm', output)
    result = json.loads((output/'result.json').read_text(encoding='utf-8'))
    assert result['epochs_completed'] == 2 and result['status'] == 'no_eligible_selected_candidate'
    assert len(result['callback_history']) == 3
    assert all(r['optimizer_score'] == 0 and r['raw_selection_score'] == -1 and r['eligible'] is False
               for r in result['callback_history'])
    assert not (output/'head.npz').exists() and not (output/'predictions.npz').exists()


def test_linear_probe_phase_only_delegates_existing_c_search(tmp_path, monkeypatch):
    from ml.agrivision_ml import teacher_features
    config, plan, _, _ = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, 'source_plan', lambda *_: (tmp_path/'source.json', plan))
    monkeypatch.setattr(runner, 'matrices', lambda *_: pytest.fail('LP wrapper duplicated feature loading'))
    calls = []
    monkeypatch.setattr(teacher_features, 'fit', lambda root, recipe, output, deadline: calls.append((recipe, output)))
    output = tmp_path/'lp';output.mkdir()
    runner.execute(tmp_path, config, 'linear-probe', output)
    assert calls == [(plan, output)]


def test_knn_uses_explicit_unknown_only_cache_and_separate_joint_coverage(tmp_path, monkeypatch):
    from ml.agrivision_ml import teacher_features

    config, plan, data, feature_id = setup(tmp_path, monkeypatch)
    pool = [{'sha256': 'e' * 64}]
    monkeypatch.setattr(teacher_features, 'unknown_rows', lambda *_: pool)
    references = reference_inputs(tmp_path, plan, data)
    config.update(**references, locked_head='initial.npz',
        locked_metadata='initial.json', knn_k=1, known_coverage=.95, confidence_threshold=.7, confidence_margin=.12)
    output = tmp_path / 'knn'; output.mkdir()
    runner.run_knn(tmp_path, config, output, plan, data, feature_id,
                   val_rows=[{'source': 'synthetic', 'group': 'one-proxy'}] * len(data['val_y']))
    result = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    assert result['ood_only_unknown_accepts'] == result['joint_unknown_accepts'] == 0
    assert result['joint_known_coverage'] <= result['ood_only_known_coverage']
    assert result['known_per_source']['synthetic']['declared_groups'] == 1
    assert result['known_per_source']['synthetic']['joint_coverage'] == result['joint_known_coverage']
    assert result['model_or_threshold_selection_on_unknown'] is result['deployment_promotion'] is False


def reference_inputs(tmp_path, plan, data, *, changed_preprocessing=False):
    plan['output'] = 'known'
    known = tmp_path / 'known/extract'; known.mkdir(parents=True)
    np.savez(known / 'features.npz', train_x=data['train_x'])
    unknown = tmp_path / 'reference/unknown'; unknown.mkdir(parents=True)
    np.savez(unknown / 'features.npz', unknown_x=np.array([[1., 1.]]),
             unknown_y=np.array([-1]), unknown_sha256=np.array(['e' * 64]))
    pool = {'sha256': 'f' * 64}
    encoder = {'teacher': 'synthetic', 'weights_sha256': 'a' * 64, 'input_size': 2,
               'preprocessing': 'synthetic', 'feature_normalization': 'l2_per_image'}
    evidence = {}
    for kind, output in [('known', 'known'), ('unknown', 'reference')]:
        cfg = dict(encoder, output=output, unknown_reference=pool)
        if kind == 'unknown' and changed_preprocessing: cfg['preprocessing'] = 'different'
        path = tmp_path / (kind + '.zip')
        with zipfile.ZipFile(path, 'x') as archive:
            archive.writestr('config.json', json.dumps(cfg))
        evidence[kind + '_source'] = {'path': path.name, 'sha256': runner.sha(path), 'config_member': 'config.json'}
    return {'unknown_reference': pool, 'unknown_features': [{'path': 'reference/unknown/features.npz', **evidence}]}


def test_equal_width_unknown_features_require_identical_encoder_and_preprocessing(tmp_path, monkeypatch):
    _, plan, data, _ = setup(tmp_path, monkeypatch)
    config = reference_inputs(tmp_path, plan, data, changed_preprocessing=True)
    with pytest.raises(ValueError, match='encoders or preprocessing coordinates'):
        runner.reference_matrix(tmp_path, config, plan, [{'sha256': 'e' * 64}])


def test_reference_cache_rejects_nonfinite_values_before_any_knn_fit(tmp_path, monkeypatch):
    _, plan, data, _ = setup(tmp_path, monkeypatch)
    config = reference_inputs(tmp_path, plan, data)
    np.savez(tmp_path / 'reference/unknown/features.npz', unknown_x=np.array([[np.nan, 1.]]),
             unknown_y=np.array([-1]), unknown_sha256=np.array(['e' * 64]))
    with pytest.raises(ValueError, match='reference coordinates'):
        runner.reference_matrix(tmp_path, config, plan, [{'sha256': 'e' * 64}])


def test_export_retains_only_original_train_targets_and_validates_student_reader(tmp_path, monkeypatch):
    config, _, _, _ = setup(tmp_path, monkeypatch)
    config.update(locked_head='initial.npz', locked_metadata='initial.json',
                  source_plan={'path': 'synthetic.json', 'sha256': 'd' * 64})
    output = tmp_path / 'export'; output.mkdir()
    runner.execute(tmp_path, config, 'export', output)
    with np.load(output / 'teacher-train.npz', allow_pickle=False) as values:
        assert set(values.files) == {'train_x', 'train_logits', 'train_y', 'train_sha256'}
        assert values['train_x'].shape == (4, 2)
        assert values['train_sha256'].tolist() == [f'{i}-train' for i in range(4)]
    result = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    assert result['teacher_target_streams'] == 1 and result['reader_row_alignment_verified'] is True
    assert result['validation_targets_exported'] is False and result['head_updates'] == 0


def test_knn_identity_keeps_source_plan_separate_from_snapshot_descriptors(tmp_path, monkeypatch):
    from ml.agrivision_ml import teacher_features

    config, plan, data, _ = setup(tmp_path, monkeypatch)
    references = reference_inputs(tmp_path, plan, data)
    (tmp_path / 'pool.csv').write_text('synthetic', encoding='utf-8')
    config.update(**references, device='cpu', threads=2, locked_head='initial.npz', locked_metadata='initial.json')
    config['unknown_reference']['manifest'] = 'pool.csv'
    config['inputs'] = {name: runner.sha(tmp_path / name) for name in ('initial.npz', 'initial.json')}
    required = {'initial.npz', 'initial.json', 'pool.csv', 'reference/unknown/features.npz', 'known.zip', 'unknown.zip'}
    config['knn_inputs'] = {name: runner.sha(tmp_path / name) for name in required}
    path = tmp_path / 'config.json'; path.write_text(json.dumps(config), encoding='utf-8')
    source = {'manifest': 'pinned.csv'}
    monkeypatch.setattr(runner, 'source_plan', lambda *_: (tmp_path / 'source-plan.json', source))
    monkeypatch.setattr(runner, 'CODE', ())

    def checked_identity(root, source_path, source_config, phase):
        assert source_config == source and phase == 'fit'
        return {'manifest': source_config['manifest']}
    monkeypatch.setattr(teacher_features, 'identity', checked_identity)
    result = runner.identity(tmp_path, path, config, 'knn')
    assert result['source_identity']['manifest'] == 'pinned.csv'
