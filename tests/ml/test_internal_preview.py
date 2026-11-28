"""最终留出隔离与独立管理员预览发布；不改原开发折身份。"""
import csv
import json

import pytest

from ml.agrivision_ml import internal_preview as preview


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['path', 'label', 'sha256', 'group', 'split'])
        writer.writeheader()
        writer.writerows(rows)


def complete_report(labels, correct=19, count=20):
    matrix = [[0] * len(labels) for _ in labels]
    for index in range(len(labels)):
        matrix[index][index] = correct
        matrix[index][(index + 1) % len(labels)] = count - correct
    return {**preview.metrics(matrix), "labels": list(labels)}


@pytest.fixture
def candidate(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    original = []
    for index in range(8):
        original.append({'path': f'{index}.png', 'label': ['a', 'b'][index % 2],
                         'sha256': f'hash-{index}', 'group': f'group-{index}',
                         'split': 'train' if index < 4 else 'val' if index < 6 else 'test'})
    development = [{**row, 'split': ['train', 'val', 'test'][i // 2]}
                   for i, row in enumerate(original[:6])]
    original_path = tmp_path / 'original.csv'; write_rows(original_path, original)
    development_path = tmp_path / 'development.csv'; write_rows(development_path, development)
    metadata = {'task': 'crop_identification', 'labels': ['a', 'b'], 'version': 'dev-fold',
                'development_only': True, 'validated': False, 'threshold': .95, 'margin': .25,
                'temperature': .9, 'manifest_sha256': preview.digest(development_path)}
    (source / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    (source / 'weights.pt').write_bytes(b'test-only-unloaded-model')
    return source, original_path, development_path, original, development


def test_holdout_excludes_every_development_subset(candidate):
    source, original, development, *_ = candidate
    _, rows, identity = preview.audit_holdout(source, original, development)
    assert [row['path'] for row in rows] == ['6.png', '7.png']
    assert identity['holdout_images'] == 2
    assert identity['overlap_path_sha_group'] == 0
    assert identity['source_development_only'] is True


def test_holdout_cannot_be_inserted_into_outer_model_selection(candidate):
    source, original_path, development_path, original, development = candidate
    development[-2:] = [{**row, 'split': 'test'} for row in original[-2:]]
    write_rows(development_path, development)
    metadata_path = source / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata['manifest_sha256'] = preview.digest(development_path)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='交叉'):
        preview.audit_holdout(source, original_path, development_path)


def test_changed_development_manifest_rejected(candidate):
    source, original_path, development_path, _, development = candidate
    development[0]['label'] = 'b'
    # 同时更新另一张标签，保持每个子集类别齐全，仅改变清单身份。
    development[1]['label'] = 'a'
    write_rows(development_path, development)
    with pytest.raises(ValueError, match='清单'):
        preview.audit_holdout(source, original_path, development_path)


@pytest.mark.parametrize('accuracy', [.899, .90])
def test_preview_gate_and_provenance_without_mutating_source(candidate, tmp_path, accuracy):
    source, original_path, development_path, *_ = candidate
    original_bytes = (source / 'metadata.json').read_bytes()
    _, _, identity = preview.audit_holdout(source, original_path, development_path)
    report = {**complete_report(['a', 'b'], correct=round(accuracy * 1000), count=1000),
              'source_identity': identity}
    report_path = tmp_path / 'evaluation.json'
    report_path.write_text(json.dumps(report), encoding='utf-8')
    output = tmp_path / 'crop-identification'
    if accuracy < .90:
        with pytest.raises(ValueError, match='Activation requires'):
            preview.export_preview(source, output, report, report_path)
        assert not output.exists()
    else:
        metadata = preview.export_preview(source, output, report, report_path)
        assert metadata['validated'] is metadata['field_verified'] is False
        assert metadata['release_stage'] == 'admin_internal_preview'
        assert metadata['development_only'] is False
        assert metadata['source_development_only'] is metadata['development_ready'] is True
        assert metadata['preview_release']['source_identity'] == identity
        assert metadata['threshold'] == .95 and metadata['temperature'] == .9
        assert preview.digest(output / 'weights.pt') == identity['source_weights_sha256']
        assert (output / 'evaluation-holdout.json').read_bytes() == report_path.read_bytes()
        with pytest.raises(FileExistsError):
            preview.export_preview(source, output, report, report_path)
    assert (source / 'metadata.json').read_bytes() == original_bytes


def test_export_rejects_weights_changed_since_evaluation(candidate, tmp_path):
    source, original_path, development_path, *_ = candidate
    _, _, identity = preview.audit_holdout(source, original_path, development_path)
    report = {**complete_report(['a', 'b']), 'source_identity': identity}
    (source / 'weights.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='源模型改变'):
        preview.export_preview(source, tmp_path / 'export', report, tmp_path / 'report.json')
    assert not (tmp_path / 'export').exists()


def test_original_split_candidate_uses_only_final_test(candidate):
    source, original, _, *_ = candidate
    metadata_path = source / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata.update(crop='tomato', manifest_sha256=preview.digest(original))
    metadata.pop('task')
    metadata_path.write_text(json.dumps(metadata))
    _, rows, identity = preview.audit_original_split(source, original)
    assert [row['path'] for row in rows] == ['6.png', '7.png']
    assert identity['evaluation_mode'] == 'original_train_val_test'
    assert identity['overlap_path_sha_group'] == 0
    metadata['manifest_sha256'] = 'another-manifest'
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='清单'):
        preview.audit_original_split(source, original)


@pytest.fixture
def sixteen_class_candidate(tmp_path):
    """A real CPU checkpoint with 16 output rows; no images, training or downloads."""
    import torch
    from ml.agrivision_ml.model import build_model

    source = tmp_path / 'source16'
    source.mkdir()
    labels = ['wheat', 'maize', 'peanut', 'rice', 'soybean', 'sweet_potato',
              'rapeseed', 'sesame', 'tomato', 'cucumber', 'watermelon', 'pepper',
              'grape', 'peach', 'carrot', 'radish']
    model = build_model('mobilenet_v3_small', len(labels), input_size=64)
    torch.save(model.state_dict(), source / 'weights.pt')
    metadata = {'task': 'crop_identification', 'labels': labels,
                'label_names': {label: label for label in labels},
                'architecture': 'mobilenet_v3_small', 'input_size': 64,
                'version': 'unit16', 'development_only': True, 'validated': False,
                'threshold': .95, 'margin': .25, 'temperature': .9}
    (source / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    identity = {'source_bundle': str(source.resolve()),
                'source_metadata_sha256': preview.digest(source / 'metadata.json'),
                'source_weights_sha256': preview.digest(source / 'weights.pt'),
                'source_development_only': True}
    return source, {**complete_report(labels), 'source_identity': identity}


@pytest.mark.parametrize('problem', [
    'old14_report', 'missing_labels', 'reordered_labels', 'matrix_rows',
    'matrix_columns', 'counts_length', 'recall_length', 'recall_values', 'accuracy_values',
])
def test_real_sixteen_class_bundle_rejects_incomplete_or_inconsistent_report(
    sixteen_class_candidate, tmp_path, problem,
):
    source, report = sixteen_class_candidate
    if problem == 'old14_report':
        report = {**complete_report(report['labels'][:14]),
                  'source_identity': report['source_identity']}
    elif problem == 'missing_labels':
        report.pop('labels')
    elif problem == 'reordered_labels':
        report['labels'] = list(reversed(report['labels']))
    elif problem == 'matrix_rows':
        report['confusion_matrix'].pop()
    elif problem == 'matrix_columns':
        report['confusion_matrix'] = [row[:-1] for row in report['confusion_matrix']]
    elif problem == 'counts_length':
        report['counts'].pop()
    elif problem == 'recall_length':
        report['recall'].pop()
    elif problem == 'recall_values':
        report['recall'][0] = 1.
    elif problem == 'accuracy_values':
        report['accuracy'] = 1.
    original = (source / 'metadata.json').read_bytes()
    report_path = tmp_path / 'invalid-report.json'
    report_path.write_text(json.dumps(report), encoding='utf-8')
    output = tmp_path / 'rejected-preview'
    with pytest.raises(ValueError, match='Preview report'):
        preview.export_preview(source, output, report, report_path)
    assert not output.exists()
    assert (source / 'metadata.json').read_bytes() == original


def test_real_sixteen_class_bundle_exports_only_with_complete_report(sixteen_class_candidate, tmp_path):
    source, report = sixteen_class_candidate
    report_path = tmp_path / 'complete-report.json'
    report_path.write_text(json.dumps(report), encoding='utf-8')
    output = tmp_path / 'preview16'
    metadata = preview.export_preview(source, output, report, report_path)
    assert metadata['labels'] == report['labels'] and len(metadata['test_report']['counts']) == 16
    assert metadata['validated'] is metadata['field_verified'] is False
    assert metadata['development_ready'] is True
    assert preview.digest(output / 'weights.pt') == preview.digest(source / 'weights.pt')
    predictor = preview.Predictor(output, 'cpu')
    assert predictor.model.classifier[-1].out_features == 16


def test_export_rejects_a_different_report_file(candidate, tmp_path):
    source, original_path, development_path, *_ = candidate
    _, _, identity = preview.audit_holdout(source, original_path, development_path)
    report = {**complete_report(['a', 'b']), 'source_identity': identity}
    report_path = tmp_path / 'another-report.json'
    report_path.write_text(json.dumps({**report, 'labels': ['different-a', 'different-b']}),
                           encoding='utf-8')
    output = tmp_path / 'wrong-report-preview'
    original = (source / 'metadata.json').read_bytes()
    with pytest.raises(ValueError, match='report file does not match'):
        preview.export_preview(source, output, report, report_path)
    assert not output.exists()
    assert (source / 'metadata.json').read_bytes() == original


@pytest.fixture
def expansion_manifests(tmp_path):
    """Manifest-only fixtures deliberately have no image files or loaded model."""
    labels = [f'old_{index}' for index in range(14)] + ['carrot', 'radish']
    def row(role, label, split):
        return {'path': f'{role}/{label}.jpg', 'label': label, 'split': split,
                'sha256': f'{role}-sha-{label}', 'group': f'{role}-group-{label}'}
    development = [row(split, label, split) for split in ('train', 'val', 'test') for label in labels]
    old = [row('old-final', label, 'test') for label in labels[:14]]
    roots = [row('root-v2', label, 'test') for label in labels[-2:]]
    development_path = tmp_path / 'actual-development.csv'
    old_path, root_path = tmp_path / 'old-final.csv', tmp_path / 'root-v2.csv'
    for path, records in ((development_path, development), (old_path, old), (root_path, roots)):
        write_rows(path, records)
    source = tmp_path / 'expansion-source'
    source.mkdir()
    metadata = {'task': 'crop_identification', 'labels': labels, 'development_only': True,
                'manifest_sha256': preview.digest(development_path)}
    (source / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    (source / 'weights.pt').write_bytes(b'manifest-only-no-model-load')
    return {'source': source, 'development_path': development_path,
            'cohorts': {'old14': old_path, 'root-v2': root_path},
            'development': development, 'old': old, 'roots': roots, 'labels': labels}


def audit_expansion(fixture):
    return preview.audit_expansion_holdout(fixture['source'], fixture['development_path'], fixture['cohorts'])


def test_expansion_audit_preserves_real_development_roles_and_cohort_identity(expansion_manifests, monkeypatch):
    fixture = expansion_manifests
    inputs = [fixture['source'] / 'metadata.json', fixture['source'] / 'weights.pt',
              fixture['development_path'], *fixture['cohorts'].values()]
    before = {path: path.read_bytes() for path in inputs}
    def forbidden(*args, **kwargs):
        pytest.fail('Manifest audit must not load a predictor or run inference')
    monkeypatch.setattr(preview, 'Predictor', forbidden)
    metadata, final, identity = audit_expansion(fixture)
    assert metadata['labels'] == fixture['labels']
    assert final == fixture['old'] + fixture['roots']
    assert identity['evaluation_mode'] == 'label_expansion_multicohort'
    assert identity['development_manifest_sha256'] == preview.digest(fixture['development_path'])
    assert identity['development_split_counts'] == {'train': 16, 'val': 16, 'test': 16}
    assert identity['holdout_images'] == identity['holdout_groups'] == 16
    assert identity['overlap_path_sha_group'] == 0
    assert identity['final_cohorts']['old14']['counts'] == [1] * 14 + [0, 0]
    assert identity['final_cohorts']['root-v2']['counts'] == [0] * 14 + [1, 1]
    for name, path in fixture['cohorts'].items():
        assert identity['final_cohorts'][name]['manifest_sha256'] == preview.digest(path)
        assert identity['final_cohorts'][name]['groups'] == identity['final_cohorts'][name]['images']
    assert identity['source_weights_sha256'] == preview.digest(fixture['source'] / 'weights.pt')
    assert identity['source_metadata_sha256'] == preview.digest(fixture['source'] / 'metadata.json')
    assert {path: path.read_bytes() for path in inputs} == before


def test_expansion_audit_rejects_wrong_training_manifest_sha(expansion_manifests):
    path = expansion_manifests['source'] / 'metadata.json'
    metadata = json.loads(path.read_text(encoding='utf-8'))
    metadata['manifest_sha256'] = 'not-the-actual-training-manifest'
    path.write_text(json.dumps(metadata), encoding='utf-8')
    with pytest.raises(ValueError, match='training manifest SHA'):
        audit_expansion(expansion_manifests)


@pytest.mark.parametrize('kind', ['path', 'sha256', 'group'])
def test_expansion_audit_excludes_actual_dev_test_identities(expansion_manifests, kind):
    fixture = expansion_manifests
    fixture['roots'][0][kind] = next(row[kind] for row in fixture['development'] if row['split'] == 'test')
    write_rows(fixture['cohorts']['root-v2'], fixture['roots'])
    with pytest.raises(ValueError, match='overlaps actual development by ' + kind):
        audit_expansion(fixture)


@pytest.mark.parametrize('kind', ['path', 'sha256', 'group'])
def test_expansion_audit_rejects_cross_cohort_identity_overlap(expansion_manifests, kind):
    fixture = expansion_manifests
    fixture['roots'][0][kind] = fixture['old'][0][kind]
    write_rows(fixture['cohorts']['root-v2'], fixture['roots'])
    with pytest.raises(ValueError, match='overlaps old14 by ' + kind):
        audit_expansion(fixture)


@pytest.mark.parametrize('problem', ['unknown_label', 'missing_label', 'empty_cohort', 'non_test'])
def test_expansion_audit_rejects_invalid_final_cohorts(expansion_manifests, problem):
    fixture = expansion_manifests
    rows = fixture['roots']
    if problem == 'unknown_label':
        rows[0]['label'] = 'unlisted-crop'
    elif problem == 'missing_label':
        rows = rows[:1]
    elif problem == 'empty_cohort':
        rows = []
    elif problem == 'non_test':
        rows[0]['split'] = 'train'
    write_rows(fixture['cohorts']['root-v2'], rows)
    with pytest.raises(ValueError):
        audit_expansion(fixture)


@pytest.mark.parametrize('problem', ['fifteen_labels', 'duplicate_label'])
def test_expansion_audit_requires_the_complete_sixteen_label_bundle(expansion_manifests, problem):
    path = expansion_manifests['source'] / 'metadata.json'
    metadata = json.loads(path.read_text(encoding='utf-8'))
    if problem == 'fifteen_labels':
        metadata['labels'].pop()
    else:
        metadata['labels'][-1] = metadata['labels'][0]
    path.write_text(json.dumps(metadata), encoding='utf-8')
    with pytest.raises(ValueError, match='16 distinct labels'):
        audit_expansion(expansion_manifests)
