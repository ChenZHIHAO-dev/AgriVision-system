"""Synthetic immutable-package export boundaries; no actual model or image data."""
from pathlib import Path

import pytest

from scripts import export_owner_local_trial as exporter


def setup(root):
    config = {'output': 'docs/local/test-trial/models', 'isolated_runtime': 'docs/local/test-runtime',
              'trials': {}, 'references': {}}
    for name in ('crop-identification', 'maize', 'tomato', 'cucumber'):
        folder = root / 'sources' / name
        folder.mkdir(parents=True)
        (folder / 'weights.pt').write_bytes(('synthetic-' + name).encode())
        digest = exporter.sha(folder / 'weights.pt')
        report = {'method_count': 1, 'final_used_for_selection': False, 'method': 'msp', 'locked_threshold': .25,
                  'selection_lock_sha256': 'e' * 64,
                  'unknown_final': {'far': {'false_acceptance': {'accepted': 7, 'total': 10}}}}
        report_path = root / 'sources' / (name + '-failure.json')
        report_path.write_bytes(exporter.encoded(report))
        metadata = {'architecture': 'synthetic', 'version': 'frozen',
                    'labels': ['a', 'b'], 'input_size': 224, 'resize': 'letterbox', 'normalization': 'imagenet',
                    'weights_sha256': digest, 'development_only': True, 'validated': False, 'field_verified': False,
                    'threshold': .7, 'margin': .12,
                    'ood': {'schema_version': 1, 'method': 'msp', 'threshold': .25, 'temperature': 1., 'calibrated': True,
                            'score_direction': 'higher_is_unknown', 'feature_layer': 'head',
                            'calibration_split': 'val', 'model_weights_sha256': digest},
                    'ood_attachment': {'final_report_sha256': exporter.sha(report_path), 'selection_lock_sha256': 'e' * 64}}
        if name == 'crop-identification':
            metadata.update(task='crop_identification', labels=[f'crop-{i}' for i in range(24)],
                            organ_head={'validated': False, 'quality_gate_passed': False})
        else:
            metadata['crop'] = name
        (folder / 'metadata.json').write_bytes(exporter.encoded(metadata))
        config['trials'][name] = {'source': folder.relative_to(root).as_posix(),
                                 'final_report': report_path.relative_to(root).as_posix()}
    return config


def approval(root, config, reviewer='independent_gpt_6_1_sol'):
    records = exporter.plan(root, config)
    value = {'reviewer': reviewer, 'decision': 'approved', 'conditions_satisfied': True,
             'identity': {'scope': 'owner_local_trial_export', 'trial_bindings': {
                 name: {'report_sha256': item['report_sha256'], 'runtime_sha256': item['report']['runtime_sha256'],
                        'weights_sha256': item['weights_sha256']} for name, item in records.items()}}}
    path = root / 'synthetic-approval.json'
    path.write_bytes(exporter.encoded(value))
    return path, value


@pytest.mark.parametrize('reviewer, configured', [('independent_gpt_6_1_sol', None), ('independent_gpt_6_3astra', 'independent_gpt_6_3astra'), ('independent_gemini_neon', 'independent_gpt_6_1_sol,independent_gemini_neon')])
def test_trial_export_keeps_sources_and_scientific_failure_evidence(tmp_path, monkeypatch, reviewer, configured):
    if configured is None:
        monkeypatch.delenv('AGRIVISION_REVIEWER_IDS', raising=False)
    else:
        monkeypatch.setenv('AGRIVISION_REVIEWER_IDS', configured)
    config = setup(tmp_path)
    original = {str(p): p.read_bytes() for p in (tmp_path / 'sources').rglob('*') if p.is_file()}
    path, reviewed = approval(tmp_path, config, reviewer)
    result = exporter.export(tmp_path, config, reviewed, path)
    assert not result['quality_gates_passed'] and not result['deployment_activation']
    for name in config['trials']:
        target = tmp_path / config['output'] / name
        metadata = exporter.read(target / 'metadata.json')
        assert all(metadata[k] == v for k, v in exporter.FLAGS.items())
        assert metadata['owner_local_trial']['review']['sha256'] == exporter.sha(path)
        assert metadata['owner_local_trial']['report']['sha256'] == exporter.sha(target / 'owner-trial-report.json')
        source = tmp_path / config['trials'][name]['source']
        assert (target / 'weights.pt').read_bytes() == (source / 'weights.pt').read_bytes()
        assert (target / 'source-metadata.json').read_bytes() == (source / 'metadata.json').read_bytes()
        assert not exporter.read(target / 'owner-trial-report.json')['scientific_acceptance_passed']
        from app.owner_trial import validate_trial_bundle
        assert validate_trial_bundle(target, metadata, name)
        if name == 'crop-identification':
            assert metadata['organ_head'] == {'validated': False, 'quality_gate_passed': False}
    assert all(Path(path).read_bytes() == content for path, content in original.items())


def test_exported_bundle_needs_a_separate_explicit_owner_context(tmp_path):
    from types import SimpleNamespace
    from app.owner_trial import deployment_eligible, owner_trial_context
    config = setup(tmp_path)
    path, reviewed = approval(tmp_path, config)
    exporter.export(tmp_path, config, reviewed, path)
    settings = SimpleNamespace(root=tmp_path, models=tmp_path/config['output'],
        runtime=tmp_path/config['isolated_runtime'], allow_owner_local_trial=True,
        allow_experimental_models=True, wechat_login_enabled=False)
    target = settings.models/'tomato'; metadata=exporter.read(target/'metadata.json')
    assert not deployment_eligible(settings, target, metadata, 'tomato')
    with owner_trial_context(settings):
        assert deployment_eligible(settings, target, metadata, 'tomato')
    assert not deployment_eligible(settings, target, metadata, 'tomato')


@pytest.mark.parametrize('change', ['weights', 'failure_report', 'threshold', 'source_validated'])
def test_changed_source_or_claims_fail_before_output(tmp_path, change):
    config = setup(tmp_path)
    spec = config['trials']['tomato']
    source = tmp_path / spec['source']
    metadata = exporter.read(source / 'metadata.json')
    if change == 'weights':
        (source / 'weights.pt').write_bytes(b'wrong')
    elif change == 'failure_report':
        (tmp_path / spec['final_report']).write_bytes(b'wrong report')
    elif change == 'threshold':
        metadata['ood']['threshold'] = .9
    else:
        metadata['validated'] = True
    (source / 'metadata.json').write_bytes(exporter.encoded(metadata))
    with pytest.raises(ValueError):
        exporter.plan(tmp_path, config)
    assert not (tmp_path / config['output']).exists()


def test_knn_index_is_copied_and_bound_without_inventing_an_index(tmp_path):
    config = setup(tmp_path)
    source = tmp_path / config['trials']['crop-identification']['source']
    (source / 'ood_index.npz').write_bytes(b'synthetic-index-bytes-only')
    metadata = exporter.read(source / 'metadata.json')
    metadata['ood'].update(method='knn', k=5, index_file='ood_index.npz', index_sha256=exporter.sha(source / 'ood_index.npz'))
    failure = tmp_path / config['trials']['crop-identification']['final_report']
    report = exporter.read(failure); report['method'] = 'knn'
    failure.write_bytes(exporter.encoded(report))
    metadata['ood_attachment']['final_report_sha256'] = exporter.sha(failure)
    (source / 'metadata.json').write_bytes(exporter.encoded(metadata))
    path, reviewed = approval(tmp_path, config)
    exporter.export(tmp_path, config, reviewed, path)
    assert (tmp_path / config['output'] / 'crop-identification/ood_index.npz').read_bytes() == b'synthetic-index-bytes-only'
    assert not (tmp_path / config['output'] / 'tomato/ood_index.npz').exists()


def test_trial_and_runtime_overlap_or_reuse_is_rejected(tmp_path):
    config = setup(tmp_path)
    config['isolated_runtime'] = config['output'] + '/runtime'
    with pytest.raises(ValueError, match='distinct isolated'):
        exporter.plan(tmp_path, config)
    config['isolated_runtime'] = 'docs/local/test-runtime'
    path, reviewed = approval(tmp_path, config)
    (tmp_path / config['output']).mkdir(parents=True)
    with pytest.raises(FileExistsError):
        exporter.export(tmp_path, config, reviewed, path)


def test_source_stage_is_never_promoted_twice(tmp_path):
    config = setup(tmp_path)
    source = tmp_path / config['trials']['maize']['source']
    metadata = exporter.read(source / 'metadata.json'); metadata.update(exporter.FLAGS)
    (source / 'metadata.json').write_bytes(exporter.encoded(metadata))
    with pytest.raises(ValueError, match='immutable'):
        exporter.plan(tmp_path, config)
