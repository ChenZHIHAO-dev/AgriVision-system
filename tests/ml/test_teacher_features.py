"""Protect split and row identities for offline teachers without loading weights."""
import csv
import hashlib
import json
import zipfile

import numpy as np
import pytest

from ml.agrivision_ml.teacher_features import (confined, feature_inputs, require_approval,
    combine_blocks, external_features, external_rows, parent_features, prepare, rows_for_plan,
    field_payloads, fit, sample_weights, score_external, selection_score, transform_for, unknown_rows, validation_metrics)


def plan(tmp_path):
    rows = [{'path': f'{split}-{label}.jpg', 'label': label, 'group': f'{split}-{label}',
             'sha256': hashlib.sha256(f'{split}-{label}'.encode()).hexdigest(), 'split': split}
            for split in ('train', 'val') for label in ('a', 'b')]
    config = {'manifest': 'manifest.csv', 'data_root': '.', 'labels': ['a', 'b'], 'counts': {'train': 2, 'val': 2}}
    save_rows(tmp_path, config, rows)
    return config, rows


def save_rows(tmp_path, config, rows):
    path = tmp_path / 'manifest.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    config['manifest_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('fault', ['final', 'group', 'duplicate', 'class', 'path', 'manifest'])
def test_manifest_rejects_identity_failures(tmp_path, fault):
    config, rows = plan(tmp_path)
    if fault == 'final':
        rows[-1]['split'] = 'test'
    elif fault == 'group':
        rows[-1]['group'] = rows[0]['group']
    elif fault == 'duplicate':
        rows[-1]['sha256'] = rows[0]['sha256']
    elif fault == 'class':
        rows[-1]['label'] = 'unmapped'
    elif fault == 'path':
        rows[0]['path'] = '../outside.jpg'
    else:
        config['manifest_sha256'] = '0' * 64
    if fault != 'manifest':
        save_rows(tmp_path, config, rows)
    with pytest.raises(ValueError):
        rows_for_plan(tmp_path, config)


def test_manifest_preserves_explicit_order_without_reading_photos(tmp_path):
    config, rows = plan(tmp_path)
    assert rows_for_plan(tmp_path, config) == rows
    assert not (tmp_path / rows[0]['path']).exists()


def test_no_eligible_teacher_preserves_failed_search_without_exporting_a_head(tmp_path):
    config, rows = plan(tmp_path)
    sources = [dict(r, source='fixed-pv', role='field') for r in rows]
    source_path = tmp_path / 'sources.csv'
    with source_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=sources[0])
        writer.writeheader()
        writer.writerows(sources)
    values = {}
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        x = np.array([[-1., 0.], [1., 0.]])
        values.update({split + '_x': x if split == 'train' else -x,
                       split + '_y': np.array([0, 1]),
                       split + '_sha256': np.array([r['sha256'] for r in selected])})
    np.savez(tmp_path / 'features.npz', **values)
    config.update(source_metadata={'path': 'sources.csv', 'sha256': hashlib.sha256(source_path.read_bytes()).hexdigest()},
        feature_input={'path': 'features.npz'}, c_values=[.1, 1.], seed=42,
        selection_metric='field_macro_f1', source_f1_floors={'fixed-pv': .9})
    output = tmp_path / 'fit'
    output.mkdir()
    with pytest.raises(RuntimeError, match='No teacher head meets'):
        fit(tmp_path, config, output, float('inf'))
    report = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    assert report['status'] == 'no_eligible_candidate'
    assert len(report['candidates']) == 2
    assert not (output / 'head.npz').exists()
    assert not (output / 'predictions.npz').exists()


@pytest.mark.parametrize('fault', ['test', 'order', 'class', 'nan', 'width'])
def test_cached_features_refuse_hidden_or_misaligned_rows(tmp_path, fault):
    config, rows = plan(tmp_path)
    values = {}
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        values.update({split + '_x': np.ones((2, 3)), split + '_y': np.array([0, 1]),
                       split + '_sha256': np.array([r['sha256'] for r in selected])})
    if fault == 'test':
        values['test_x'] = np.ones((1, 3))
    elif fault == 'order':
        values['train_sha256'] = values['train_sha256'][::-1]
    elif fault == 'class':
        values['val_y'] = np.array([1, 0])
    elif fault == 'nan':
        values['train_x'][0, 0] = np.nan
    else:
        values['val_x'] = np.ones((2, 4))
    path = tmp_path / 'features.npz'
    np.savez(path, **values)
    with pytest.raises(ValueError):
        feature_inputs(path, rows, config['labels'])


ENV = 'AGRIVISION_REVIEWER_IDS'


def configure(monkeypatch, configured):
    if configured is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, configured)


@pytest.mark.parametrize('reviewer, configured', [('independent_gpt_6_1_sol', None), ('independent_gpt_6_3astra', 'independent_gpt_6_3astra'), ('independent_gemini_neon', 'independent_gpt_6_1_sol,independent_gemini_neon')])
def test_approval_cannot_be_reused_for_changed_identity(monkeypatch, reviewer, configured):
    configure(monkeypatch, configured)
    expected = {'phase': 'profile', 'code_sha256': {'teacher': 'exact'}}
    receipt = {'decision': 'approved', 'reviewer': reviewer,
               'conditions_satisfied': True, 'identity': json.loads(json.dumps(expected))}
    require_approval(receipt, expected)
    expected['phase'] = 'extract'
    with pytest.raises(PermissionError):
        require_approval(receipt, expected)


def test_transform_uses_declared_geometry_and_no_random_augmentation():
    from PIL import Image
    import torch

    image = Image.new('RGB', (500, 200), (100, 120, 140))
    for policy in ('imagenet_letterbox', 'clip_shortest_center'):
        transform = transform_for({'preprocessing': policy, 'input_size': 224})
        a, b = transform(image), transform(image)
        assert a.shape == (3, 224, 224)
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        transform_for({'preprocessing': 'guess', 'input_size': 224})


def test_output_confinement(tmp_path):
    assert confined(tmp_path, 'features.npz').parent == tmp_path.resolve()
    with pytest.raises(ValueError):
        confined(tmp_path, '../other/features.npz')


def test_existing_ladder_cache_reads_only_explicit_train_val_features(tmp_path):
    config, rows = plan(tmp_path)
    values = {}
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        values.update({split + '_x': np.ones((2, 3)) * 5, split + '_y': np.array([0, 1]),
                       split + '_sha256': np.array([r['sha256'] for r in selected]),
                       split + '_logits': np.full((2, 2), np.nan),
                       split + '_path': np.array([r['path'] for r in selected]),
                       split + '_group': np.array([r['group'] for r in selected])})
    path = tmp_path / 'predictions.npz'
    np.savez(path, **values)
    result = feature_inputs(path, rows, config['labels'], ladder_metadata=True, normalize_l2=True)
    assert set(result) == {s + k for s in ('train', 'val') for k in ('_x', '_y', '_sha256')}
    assert np.allclose(np.linalg.norm(result['train_x'], axis=1), 1)
    values['test_x'] = np.zeros((10, 3))
    np.savez(path, **values)
    with pytest.raises(ValueError):
        feature_inputs(path, rows, config['labels'], ladder_metadata=True, normalize_l2=True)


def test_source_metadata_joins_exactly_and_is_pinned(tmp_path):
    config, rows = plan(tmp_path)
    path = tmp_path / 'sources.csv'
    sources = [dict(r, source='pv' if r['label'] == 'a' else 'field',
                    role='baseline' if r['label'] == 'a' else 'field') for r in rows]
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=sources[0].keys())
        writer.writeheader(); writer.writerows(sources)
    config['source_metadata'] = {'path': 'sources.csv', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    enriched = rows_for_plan(tmp_path, config)
    assert enriched[0]['source'] == 'pv' and enriched[1]['role'] == 'field'
    config['source_metadata']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='Source metadata changed'):
        rows_for_plan(tmp_path, config)


def test_source_aware_weights_reuse_legacy_helper_without_field_group_dilution():
    rows = [{'path': f'{label}-{role}-{i}.jpg', 'label': label, 'group': f'{label}-{role}-{i if role == "baseline" else 0}',
             'split': 'train', 'sha256': str(i), 'role': role, 'source': 'pv' if role == 'baseline' else 'field'}
            for label in ['a', 'b'] for role, count in [('baseline', 20), ('field', 2)] for i in range(count)]
    legacy, _ = sample_weights({}, rows, ['a', 'b'])
    balanced, report = sample_weights({'sampling': 'class-role-group', 'source_metadata': {'pinned': True}}, rows, ['a', 'b'])
    assert sum(w for r, w in zip(rows, legacy) if r['role'] == 'field') / sum(legacy) < .05
    assert report['expected_role_probability'] == pytest.approx({'baseline': .5, 'field': .5})
    assert report['expected_source_probability'] == pytest.approx({'pv': .5, 'field': .5})
    assert sum(balanced) == pytest.approx(1.)
    with pytest.raises(ValueError, match='Missing class-role'):
        sample_weights({'sampling': 'class-role-group', 'source_metadata': {'pinned': True}}, rows[:-2], ['a', 'b'])
    with pytest.raises(ValueError, match='source metadata'):
        sample_weights({'sampling': 'class-role-group'}, rows, ['a', 'b'])


def test_source_selection_is_unweighted_by_image_count_and_reports_missing_labels():
    rows = [{'split': 'val', 'source': source} for source in ['pv'] * 4 + ['field'] * 2]
    report = validation_metrics(rows, np.array([0, 0, 1, 1, 0, 1]), np.array([0, 0, 1, 1, 1, 0]), ['a', 'b'])
    assert selection_score({}, report) == pytest.approx(report['macro_f1'])
    assert selection_score({'selection_metric': 'mean_source_macro_f1', 'selection_sources': ['pv', 'field']}, report) == .5
    assert report['per_source']['pv']['support'] == [2, 2]
    partial = validation_metrics([{'split': 'val', 'source': 'partial'}], np.array([0]), np.array([0]), ['a', 'b'])
    assert partial['per_source']['partial']['missing_labels'] == ['b']
    assert partial['observed_class_macro_f1'] == 1. and partial['macro_f1'] == .5
    with pytest.raises(ValueError, match='Incomplete source'):
        selection_score({'selection_metric': 'mean_source_macro_f1', 'selection_sources': ['partial']}, partial)
    with pytest.raises(ValueError, match='exact declared'):
        selection_score({'selection_metric': 'mean_source_macro_f1', 'selection_sources': ['pv']}, report)
    with pytest.raises(ValueError, match='align'):
        validation_metrics([{'split': 'test'}], np.array([0]), np.array([0]), ['a', 'b'])


def test_metadata_prepare_preserves_roles_and_bytes_without_images_or_overwrite(tmp_path):
    config, rows = plan(tmp_path)
    source = tmp_path / 'sources.csv'
    sources = [dict(r, source='original-source', role='baseline') for r in rows]
    with source.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=sources[0].keys())
        writer.writeheader(); writer.writerows(sources)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    config['prepare_inputs'] = {'manifest': {'path': 'manifest.csv', 'sha256': config['manifest_sha256']},
                                'sources': {'path': 'sources.csv', 'sha256': source_sha}}
    config['manifest'] = 'data/maize/prepared-field/manifest.csv'
    config['source_metadata'] = {'path': 'data/maize/prepared-field/sources.csv', 'sha256': source_sha}
    output = tmp_path / 'result'; output.mkdir()
    prepare(tmp_path, config, output)
    assert (tmp_path / config['manifest']).read_bytes() == (tmp_path / 'manifest.csv').read_bytes()
    assert (tmp_path / config['source_metadata']['path']).read_bytes() == source.read_bytes()
    report = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    assert report['images_copied'] == 0 and report['split_roles_changed'] is False
    (tmp_path / config['manifest']).write_text('unrelated metadata', encoding='utf-8')
    with pytest.raises(FileExistsError, match='different identity'):
        prepare(tmp_path, config, output)


def test_explicit_available_role_weights_keep_missing_field_cells_visible():
    rows = [{'path': f'{label}-{role}-{i}', 'label': label, 'group': f'{role}-{i}', 'split': 'train',
             'role': role, 'source': 'pv' if role == 'baseline' else 'wild'}
            for label in ('healthy', 'a', 'b')
            for role in (('baseline',) if label == 'healthy' else ('baseline', 'field')) for i in range(2)]
    weights, report = sample_weights({'sampling': 'class-available-role-group', 'source_metadata': {'pinned': True}},
                                      rows, ['healthy', 'a', 'b'])
    assert report['expected_role_probability'] == pytest.approx({'baseline': 2/3, 'field': 1/3})
    assert report['missing_role_cells'] == [{'label': 'healthy', 'role': 'field'}]
    for label in ('healthy', 'a', 'b'):
        assert sum(w for r, w in zip(rows, weights) if r['label'] == label) == pytest.approx(1/3)


def test_weighted_feature_blocks_keep_equal_norm_or_declared_fixed_weights():
    primary, secondary = np.array([[3., 4.]]), np.array([[5., 12.]])
    expected = np.concatenate([primary / 5 * 2, secondary / 13], axis=1) / np.sqrt(5)
    np.testing.assert_allclose(combine_blocks(primary, secondary, [2., 1.]), expected)
    combined = np.concatenate([primary, secondary], axis=1)
    np.testing.assert_allclose(combine_blocks(primary, secondary), combined / np.linalg.norm(combined))
    with pytest.raises(ValueError):
        combine_blocks(primary, secondary, [1., 0.])


def test_parent_cache_only_allows_train_append_and_never_renormalizes_existing_values(tmp_path):
    config, rows = plan(tmp_path)
    values = {}
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        values.update({split + '_x': np.array([[.2, .7], [.3, .8]], dtype=np.float32),
                       split + '_y': np.array([0, 1]), split + '_sha256': np.array([r['sha256'] for r in selected])})
    cache = tmp_path / 'parent.npz'; np.savez(cache, **values)
    snapshot = tmp_path / 'source.zip'
    with zipfile.ZipFile(snapshot, 'w') as archive:
        archive.writestr('config.json', json.dumps(config))
    current_rows = rows + [dict(rows[0], path='new-a.jpg', group='new-a', sha256='f' * 64)]
    current_manifest = tmp_path / 'admitted.csv'
    with current_manifest.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(current_rows)
    current = dict(config, manifest='admitted.csv', manifest_sha256=hashlib.sha256(current_manifest.read_bytes()).hexdigest(),
        counts={'train': 3, 'val': 2}, feature_parent={
            'features': {'path': 'parent.npz', 'sha256': hashlib.sha256(cache.read_bytes()).hexdigest()},
            'manifest': {'path': 'manifest.csv', 'sha256': config['manifest_sha256']},
            'snapshot': {'path': 'source.zip', 'sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest()},
            'config_member': 'config.json'})
    data, old = parent_features(tmp_path, current)
    np.testing.assert_array_equal(data['train_x'], values['train_x'])
    assert old == rows
    current['counts']['val'] = 3
    current_rows.append(dict(rows[-1], path='new-val-b.jpg', group='new-val-b', sha256='e' * 64))
    with current_manifest.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(current_rows)
    current['manifest_sha256'] = hashlib.sha256(current_manifest.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='only append train'):
        parent_features(tmp_path, current)


def test_external_role_cannot_be_disguised_as_val_or_known_identity(tmp_path):
    config, rows = plan(tmp_path)
    path = tmp_path / 'external.csv'
    held = [dict(rows[0], path='external.jpg', split='external', group='external-group', sha256='f' * 64)]
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=held[0].keys()); writer.writeheader(); writer.writerows(held)
    config['external'] = {'manifest': 'external.csv', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'count': 1}
    assert external_rows(tmp_path, config) == held
    cache = tmp_path / 'external.npz'
    np.savez(cache, external_x=np.ones((1, 3)), external_y=np.array([0]), external_sha256=np.array(['f' * 64]))
    assert len(external_features(cache, held, config['labels'])['external_y']) == 1
    np.savez(cache, val_x=np.ones((1, 3)), external_y=np.array([0]), external_sha256=np.array(['f' * 64]))
    with pytest.raises(ValueError, match='aliases'):
        external_features(cache, held, config['labels'])
    held[0]['split'] = 'val'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=held[0].keys()); writer.writeheader(); writer.writerows(held)
    config['external']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='never val'):
        external_rows(tmp_path, config)


def test_external_scoring_reports_only_observed_class_scope_without_selection(tmp_path):
    config, rows = plan(tmp_path)
    held = [dict(rows[0], path='held.jpg', split='external', group='held', sha256='f' * 64)]
    path = tmp_path / 'external.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=held[0].keys()); writer.writeheader(); writer.writerows(held)
    config.update(crop='maize', limitations=['synthetic external, not field acceptance'],
        external={'manifest': 'external.csv', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'count': 1})
    np.savez(tmp_path / 'external.npz', external_x=np.ones((1, 3)), external_y=np.array([0]), external_sha256=np.array(['f' * 64]))
    np.savez(tmp_path / 'head.npz', weight=np.zeros((2, 3)), bias=np.array([1., -1.]))
    (tmp_path / 'metadata.json').write_text(json.dumps({'labels': config['labels'], 'manifest_sha256': config['manifest_sha256']}), encoding='utf-8')
    config['external_score'] = {k: {'path': v} for k, v in [('primary', 'external.npz'), ('head', 'head.npz'), ('metadata', 'metadata.json')]}
    output = tmp_path / 'score'; output.mkdir()
    score_external(tmp_path, config, output)
    result = json.loads((output / 'result.json').read_text(encoding='utf-8'))
    assert result['role'] == 'external_research_proxy_reference'
    assert result['observed_class_macro_f1'] == 1. and result['full_label_macro_f1_zero_for_missing_not_complete_task'] == .5
    assert result['missing_labels'] == ['b'] and result['model_selection_on_external'] is False


def test_field_recipe_plans_metadata_in_memory_before_writing_canonical_data(tmp_path):
    from ml.agrivision_ml.preprocessing.field_manifest import compose_research_cohort, metadata_csv_bytes

    config, rows = plan(tmp_path)
    sources = [dict(r, source='pv', role='baseline') for r in rows]
    extra = [dict(rows[0], path='new.jpg', group='new', sha256='f' * 64, source_id='wild', training_admission='false')]
    external = [dict(rows[0], path='held.jpg', group='held', sha256='e' * 64, split='external', source_id='doc')]
    recipe = {}
    for kind, values in [('base_manifest', rows), ('base_sources', sources), ('new_train', extra), ('external', external)]:
        path = tmp_path / (kind + '.csv'); path.write_bytes(metadata_csv_bytes(values))
        recipe[kind] = {'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    expected = compose_research_cohort(rows, sources, extra, external, config['labels'], crop='maize')
    payloads = {kind: metadata_csv_bytes(expected[kind]) for kind in ('manifest', 'sources', 'external')}
    config.update(crop='maize', manifest='data/maize/manifest.csv', field_recipe=recipe,
        counts={'train': 3, 'val': 2}, manifest_sha256=hashlib.sha256(payloads['manifest']).hexdigest(),
        source_metadata={'path': 'data/maize/sources.csv', 'sha256': hashlib.sha256(payloads['sources']).hexdigest()},
        external={'manifest': 'data/maize/external.csv', 'sha256': hashlib.sha256(payloads['external']).hexdigest(), 'count': 1})
    cohort, actual = field_payloads(tmp_path, config)
    assert cohort['report']['new_train_images'] == 1 and actual == payloads
    assert not (tmp_path / 'data').exists()


def test_capped_field_mass_and_pv_only_control_do_not_invent_missing_field_examples():
    rows = [{'label': label, 'split': 'train', 'role': 'baseline', 'source': 'pv', 'group': f'pv-{label}-{i}'}
            for label in ['a', 'b'] for i in range(20)]
    rows += [{'label': 'a', 'split': 'train', 'role': 'field', 'source': 'wild', 'group': 'one-publisher'}]
    config = {'sampling': 'class-available-role-group', 'source_metadata': {'pinned': True}, 'field_mass_reference_count': 20}
    weights, report = sample_weights(config, rows, ['a', 'b'])
    assert report['per_class_field_mass'] == {'a': .05, 'b': 0.}
    assert report['expected_role_probability']['field'] == pytest.approx(.025)
    assert weights[-1] == pytest.approx(.025)
    weights, report = sample_weights(dict(config, field_mass_max=0.), rows, ['a', 'b'])
    assert weights[-1] == 0. and report['effective_nonzero_fit_rows'] == 40
    assert report['expected_role_probability']['baseline'] == pytest.approx(1.)


def test_sources_balance_before_incomparable_date_publisher_and_plot_group_counts():
    rows = [{'label': label, 'split': 'train', 'role': role, 'source': source, 'group': source + str(i)}
            for label in ['a', 'b'] for role, source, count in [('baseline', 'pv', 20), ('field', 'dates', 10), ('field', 'plots', 2)]
            for i in range(count)]
    config = {'sampling': 'class-role-source-group', 'source_metadata': {'pinned': True}}
    _, report = sample_weights(config, rows, ['a', 'b'])
    assert report['expected_source_probability'] == pytest.approx({'pv': .5, 'dates': .25, 'plots': .25})


def test_far_unknown_rows_have_no_supervised_labels_and_cannot_enter_known_crop(tmp_path):
    config, _ = plan(tmp_path); config['crop'] = 'maize'
    pool = [{'path': 'other.jpg', 'sha256': 'e' * 64, 'role': 'development_unknown',
             'source_species_id': 'apple', 'organ': 'leaf_proxy', 'training_admission': 'false'}]
    path = tmp_path / 'unknown.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=pool[0].keys()); writer.writeheader(); writer.writerows(pool)
    config['unknown_reference'] = {'manifest': 'unknown.csv', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'count': 1}
    assert unknown_rows(tmp_path, config) == pool
    pool[0]['source_species_id'] = 'maize'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=pool[0].keys()); writer.writeheader(); writer.writerows(pool)
    config['unknown_reference']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='non-crop'):
        unknown_rows(tmp_path, config)


def fixed_source_fixture():
    rows = [{'label': label, 'split': 'train', 'role': 'baseline', 'source': 'pv', 'group': f'pv-{label}-{i}'}
            for label in ['a', 'b'] for i in range(20)]
    rows += [{'label': 'a', 'split': 'train', 'role': 'field', 'source': source, 'group': f'{source}-{i}'}
             for source, count in [('wild', 1), ('taiwan', 21)] for i in range(count)]
    config = {'sampling': 'class-role-source-group', 'source_metadata': {'pinned': True},
              'allow_missing_role_cells': True, 'field_mass_reference_count': 20}
    return rows, config


def test_fixed_metadata_source_masses_limit_single_image_influence_and_keep_default_exact():
    rows, config = fixed_source_fixture()
    original, _ = sample_weights(config, rows, ['a', 'b'])
    uniform, _ = sample_weights(dict(config, field_source_mass={'a': {'wild': .5, 'taiwan': .5}}), rows, ['a', 'b'])
    assert original == uniform
    table = {'a': {'wild': 1 / 21, 'taiwan': 20 / 21}}
    weights, report = sample_weights(dict(config, field_source_mass=table), rows, ['a', 'b'])
    assert sum(weights) == pytest.approx(1.)
    assert report['expected_source_probability'] == pytest.approx({'pv': .75, 'wild': .25 / 21, 'taiwan': .25 * 20 / 21})
    assert report['field_source_mass'] == table
    assert report['missing_role_cells'] == [{'label': 'b', 'role': 'field'}]
    weights, report = sample_weights(dict(config, field_source_mass=table, field_mass_max=0.), rows, ['a', 'b'])
    assert all(w == 0. for r, w in zip(rows, weights) if r['role'] == 'field')
    assert report['effective_nonzero_fit_rows'] == 40


@pytest.mark.parametrize('table', [{}, {'b': {'wild': 1.}}, {'a': {'wild': 1.}},
    {'a': {'wild': .1, 'taiwan': .8}}, {'a': {'wild': 0., 'taiwan': 1.}},
    {'a': {'wild': True, 'taiwan': .5}}, {'a': {'wild': float('nan'), 'taiwan': .5}}])
def test_fixed_source_table_cannot_hide_missing_or_invalid_source_cells(table):
    rows, config = fixed_source_fixture()
    with pytest.raises(ValueError, match='source'):
        sample_weights(dict(config, field_source_mass=table), rows, ['a', 'b'])


@pytest.mark.parametrize('mode', ['class-group', 'class-role-group', 'class-available-role-group'])
def test_fixed_source_table_requires_explicit_source_mode(mode):
    rows, config = fixed_source_fixture()
    with pytest.raises(ValueError, match='source-role'):
        sample_weights(dict(config, sampling=mode, field_source_mass={'a': {'wild': .5, 'taiwan': .5}}), rows, ['a', 'b'])


def role_retention_fixture(labels=('a', 'b')):
    rows = [{'split': 'val', 'role': role, 'source': source}
            for role, source in [('baseline', 'old-a'), ('baseline', 'old-b'), ('field', 'new'), ('field', 'new')]]
    report = validation_metrics(rows, np.array([0, 1, 0, 1]), np.array([0, 0, 0, 1]), list(labels))
    config = {'labels': list(labels), 'selection_metric': 'field_supported_macro_f1',
              'selection_field_labels': ['a', 'b']}
    return config, report


@pytest.mark.parametrize('labels', [{'a': 'Name A', 'b': 'Name B'}, ('a', 'b'), ['a', 'a'], ['a', 1]])
def test_class_coordinate_mapping_is_rejected_before_encoder_can_run(tmp_path, labels):
    from ml.agrivision_ml.teacher_features import checked_rows
    with pytest.raises(ValueError, match='ordered string list'):
        checked_rows(tmp_path, {'labels': labels}, [])


@pytest.mark.parametrize('key', ['role_f1_floors', 'role_accuracy_floors'])
def test_pooled_old_cohort_retention_cannot_be_hidden_by_perfect_new_field(key):
    config, report = role_retention_fixture()
    assert selection_score(config, report) == 1.
    assert selection_score(dict(config, **{key: {'baseline': .9}}), report) == -1.
    assert selection_score(dict(config, **{key: {}}), report) == 1.
    with pytest.raises(ValueError, match='reported validation cohort'):
        selection_score(dict(config, **{key: {'absent': .9}}), report)


@pytest.mark.parametrize('value', [True, -.1, 1.1, float('nan')])
def test_invalid_role_retention_policy_fails_closed(value):
    config, report = role_retention_fixture()
    with pytest.raises(ValueError, match='finite fractions'):
        selection_score(dict(config, role_f1_floors={'baseline': value}), report)


def test_supported_field_recall_floor_uses_original_output_coordinates():
    config, report = role_retention_fixture()
    assert selection_score(dict(config, field_recall_floors={'a': .5, 'b': .5}), report) == 1.
    report['per_role']['field']['recall'][1] = 0.
    assert selection_score(dict(config, field_recall_floors={'b': .5}), report) == -1.
    config, report = role_retention_fixture(('a', 'b', 'c'))
    with pytest.raises(ValueError, match='missing field class'):
        selection_score(dict(config, field_recall_floors={'c': .5}), report)
